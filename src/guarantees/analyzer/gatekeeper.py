"""Stage 2 verifiable subset gatekeeper producing Outcome A with actionable hints."""

from __future__ import annotations

import ast
from collections.abc import Mapping
from dataclasses import dataclass

from guarantees.analyzer.exceptions_hierarchy import (
    BROAD_EXCEPTION_NAMES,
    BUILTIN_EXCEPTION_NAMES,
    normalize_exc_name,
)
from guarantees.analyzer.parser import ParsedFunction, ParsedModule
from guarantees.analyzer.results import Hint, ReasonCode, SourceLocation
from guarantees.analyzer.scope import ModuleScope, ResolvedRef
from guarantees.analyzer.stubs import StubRegistry, format_stub_hint

_DYNAMIC_EXEC_CANONICAL = frozenset(
    {
        "builtins.eval",
        "builtins.exec",
        "builtins.compile",
        "builtins.__import__",
        "builtins.breakpoint",
    }
)
_DYNAMIC_REFLECTION_CANONICAL = frozenset(
    {
        "builtins.globals",
        "builtins.locals",
        "builtins.vars",
        "builtins.getattr",
        "builtins.setattr",
        "builtins.delattr",
        "builtins.hasattr",
        "builtins.object.__getattribute__",
        "builtins.object.__setattr__",
        "builtins.object.__delattr__",
    }
)
_REFLECTION_DUNDER_ATTRS = frozenset(
    {
        "__dict__",
        "__class__",
        "__bases__",
        "__mro__",
        "__subclasses__",
        "__globals__",
        "__code__",
        "__closure__",
        "__builtins__",
        "__func__",
        "__self__",
        "__getattribute__",
        "__setattr__",
        "__delattr__",
    }
)
_ALLOWED_NON_GUARANTEE_DECORATORS = frozenset(
    {
        "builtins.staticmethod",
        "builtins.classmethod",
        "builtins.property",
        "typing.overload",
        "typing.final",
        "typing.override",
        "typing_extensions.overload",
        "typing_extensions.final",
        "typing_extensions.override",
        "abc.abstractmethod",
    }
)


@dataclass(frozen=True, slots=True)
class GatekeeperResult:
    """Outcome of checking whether a function stays inside the verifiable Python subset."""

    accepted: bool
    hints: tuple[Hint, ...] = ()
    missing_callees: tuple[str, ...] = ()


def _append_invalid_stub_hint(
    stubs: StubRegistry,
    canonical: str | None,
    loc: SourceLocation,
    hints: list[Hint],
) -> bool:
    """Reject calls through a malformed stub instead of trusting its surviving decorators.

    Returns ``True`` when an ``INVALID_SPEC`` hint was appended.
    """
    reason = stubs.invalid_reason(canonical)
    if reason is None:
        return False
    hints.append(
        Hint(
            code=ReasonCode.INVALID_SPEC,
            message=f"Stub contract for `{canonical}` is malformed and is not trusted: {reason}",
            location=loc,
            suggestion="Fix the reported decorator diagnostics in the `.guarantees.pyi` stub.",
        )
    )
    return True


def check_verifiable_subset(
    fn: ParsedFunction,
    module: ParsedModule,
    stubs: StubRegistry,
    workspace_funcs: dict[str, ParsedFunction],
    *,
    workspace_modules: Mapping[str, ParsedModule] | None = None,
    infer_private_helpers: bool = True,
) -> GatekeeperResult:
    """Validate ``fn`` (and auto-inferred private same-module helpers) against the subset."""
    if module.scope is None:
        return GatekeeperResult(
            accepted=False,
            hints=(
                Hint(
                    code=ReasonCode.SYNTAX_ERROR,
                    message=f"Missing scope table for module `{module.module_name}`.",
                    location=fn.location,
                    suggestion="Fix module parse errors before analyzing.",
                ),
            ),
        )
    hints: list[Hint] = []
    missing_callees: list[str] = []
    visited: set[int] = set()

    _check_fn_recursive(
        fn=fn,
        module=module,
        scope=module.scope,
        stubs=stubs,
        workspace_funcs=workspace_funcs,
        workspace_modules=workspace_modules,
        infer_private_helpers=infer_private_helpers,
        is_root=True,
        visited=visited,
        hints=hints,
        missing_callees=missing_callees,
    )
    deduped: list[Hint] = []
    seen_keys: set[tuple[ReasonCode, str, int, int, str]] = set()
    for h in hints:
        key = (h.code, h.location.file, h.location.line, h.location.col, h.message)
        if key not in seen_keys:
            seen_keys.add(key)
            deduped.append(h)
    return GatekeeperResult(
        accepted=len(deduped) == 0,
        hints=tuple(deduped),
        missing_callees=tuple(dict.fromkeys(missing_callees)),
    )


def _check_header_expressions(
    *,
    fn: ParsedFunction,
    scope: ModuleScope,
    parent_scope_id: int,
    hints: list[Hint],
) -> None:
    """Validate non-guarantee decorators, annotations, default expressions, and decorator payloads."""
    filename = fn.filename

    # Check non-guarantee wrapping decorators (unknown wrappers can arbitrarily change semantics).
    for dec in fn.node.decorator_list:
        if scope.resolve_decorator(dec, parent_scope_id) is not None:
            _check_expr_for_shadow_or_exec(dec, parent_scope_id, scope, filename, hints)
            continue
        target = dec.func if isinstance(dec, ast.Call) else dec
        ref = scope.resolve_call(target, parent_scope_id)
        if ref.canonical not in _ALLOWED_NON_GUARANTEE_DECORATORS:
            hints.append(
                Hint(
                    code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                    message=(
                        f"Unrecognized wrapping decorator `@{ast.unparse(dec)}` on `{fn.qualname}` "
                        "may alter runtime behavior."
                    ),
                    location=SourceLocation.from_node(filename, dec),
                    suggestion="Remove unverified wrapping decorators or verify the underlying undecorated function.",
                )
            )

    # Check annotations for shadowed builtin types (e.g. `int = str`).
    for param in fn.iter_arg_nodes():
        if param.annotation is not None:
            _check_annotation_shadowing(param.annotation, parent_scope_id, scope, filename, hints)
    if fn.node.returns is not None:
        _check_annotation_shadowing(fn.node.returns, parent_scope_id, scope, filename, hints)
    for g in fn.guarantees:
        if g.returns_type_ast is not None:
            _check_annotation_shadowing(g.returns_type_ast, parent_scope_id, scope, filename, hints)
        if g.memory_callable_ast is not None:
            mem_sid = (
                id(g.memory_callable_ast)
                if id(g.memory_callable_ast) in scope.scopes
                else parent_scope_id
            )
            _check_expr_for_shadow_or_exec(
                g.memory_callable_ast.body, mem_sid, scope, filename, hints
            )

    # Check default argument expressions for eval/exec/reflection/shadowing.
    for default in (*fn.node.args.defaults, *(d for d in fn.node.args.kw_defaults if d is not None)):
        _check_expr_for_shadow_or_exec(default, parent_scope_id, scope, filename, hints)


_MAX_FORWARD_REF_DEPTH = 8


def _canonical_annotation_subscript_base(
    node: ast.expr, scope: ModuleScope, scope_id: int
) -> str | None:
    ref = scope.resolve_call(node, scope_id)
    if ref.is_shadowed_builtin:
        return None
    if ref.canonical in ("typing.Literal", "typing_extensions.Literal"):
        return "Literal"
    if ref.canonical in ("typing.Annotated", "typing_extensions.Annotated"):
        return "Annotated"
    return None


def _check_annotation_shadowing(
    ann: ast.AST,
    scope_id: int,
    scope: ModuleScope,
    filename: str,
    hints: list[Hint],
    *,
    loc_node: ast.AST | None = None,
    depth: int = 0,
) -> None:
    """Validate annotation ASTs and parsed string forward references against lexical scope."""
    report_node = loc_node if loc_node is not None else ann

    if isinstance(ann, ast.Constant) and isinstance(ann.value, str):
        if depth >= _MAX_FORWARD_REF_DEPTH:
            return
        try:
            inner = ast.parse(ann.value, mode="eval").body
        except SyntaxError:
            return
        _check_annotation_shadowing(
            inner,
            scope_id,
            scope,
            filename,
            hints,
            loc_node=ann if loc_node is None else loc_node,
            depth=depth + 1,
        )
        return

    if isinstance(ann, ast.Name) and isinstance(ann.ctx, ast.Load):
        shadow = scope.is_builtin_shadowed(ann.id, scope_id)
        if shadow is not None:
            hints.append(
                Hint(
                    code=ReasonCode.SHADOWED_BUILTIN,
                    message=(
                        f"Builtin type `{ann.id}` in annotation is shadowed by a "
                        f"`{shadow.kind.value}` binding at line {shadow.location.line}."
                    ),
                    location=SourceLocation.from_node(filename, report_node),
                    suggestion=f"Rename the binding shadowing `{ann.id}`.",
                )
            )
        return

    if isinstance(ann, ast.Attribute) and ann.attr in _REFLECTION_DUNDER_ATTRS:
        hints.append(
            Hint(
                code=ReasonCode.DYNAMIC_REFLECTION,
                message=f"Dunder reflection attribute `{ann.attr}` in annotation is outside the verifiable subset.",
                location=SourceLocation.from_node(filename, report_node),
                suggestion="Avoid accessing low-level Python reflection attributes in annotations.",
            )
        )

    if isinstance(ann, ast.Call):
        ref = scope.resolve_call(ann.func, scope_id)
        call_hints: list[Hint] = []
        _check_dynamic_builtin_call(ann, ref, filename, call_hints)
        if loc_node is not None:
            fixed_loc = SourceLocation.from_node(filename, loc_node)
            call_hints = [
                Hint(code=h.code, message=h.message, location=fixed_loc, suggestion=h.suggestion)
                for h in call_hints
            ]
        hints.extend(call_hints)

    if isinstance(ann, ast.Subscript):
        _check_annotation_shadowing(
            ann.value, scope_id, scope, filename, hints, loc_node=loc_node, depth=depth
        )
        base_name = _canonical_annotation_subscript_base(ann.value, scope, scope_id)
        if base_name == "Literal":
            # Literal arguments are runtime values (e.g. Literal["int"]), not forward refs.
            return
        if base_name == "Annotated":
            elts = list(ann.slice.elts) if isinstance(ann.slice, ast.Tuple) else [ann.slice]
            if elts:
                _check_annotation_shadowing(
                    elts[0], scope_id, scope, filename, hints, loc_node=loc_node, depth=depth
                )
            for meta in elts[1:]:
                _check_expr_for_shadow_or_exec(
                    meta, scope_id, scope, filename, hints
                )
            return
        _check_annotation_shadowing(
            ann.slice, scope_id, scope, filename, hints, loc_node=loc_node, depth=depth
        )
        return

    for child in ast.iter_child_nodes(ann):
        _check_annotation_shadowing(
            child, scope_id, scope, filename, hints, loc_node=loc_node, depth=depth
        )


def _check_expr_for_shadow_or_exec(
    expr: ast.AST,
    scope_id: int,
    scope: ModuleScope,
    filename: str,
    hints: list[Hint],
) -> None:
    stack: list[tuple[ast.AST, int]] = [(expr, scope_id)]
    while stack:
        node, cur_sid = stack.pop()
        if isinstance(node, ast.Attribute) and node.attr in _REFLECTION_DUNDER_ATTRS:
            hints.append(
                Hint(
                    code=ReasonCode.DYNAMIC_REFLECTION,
                    message=f"Dunder reflection attribute `{node.attr}` is outside the verifiable subset.",
                    location=SourceLocation.from_node(filename, node),
                    suggestion="Avoid accessing low-level Python reflection attributes.",
                )
            )
        if isinstance(node, ast.Lambda):
            child_sid = id(node) if id(node) in scope.scopes else cur_sid
            children: list[tuple[ast.AST, int]] = [(d, cur_sid) for d in node.args.defaults]
            children.extend((d, cur_sid) for d in node.args.kw_defaults if d is not None)
            children.append((node.body, child_sid))
            stack.extend(reversed(children))
            continue
        if isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            child_sid = id(node) if id(node) in scope.scopes else cur_sid
            children = []
            for gi, gen in enumerate(node.generators):
                children.append((gen.iter, cur_sid if gi == 0 else child_sid))
                children.append((gen.target, child_sid))
                for cond in gen.ifs:
                    children.append((cond, child_sid))
            if isinstance(node, ast.DictComp):
                children.append((node.key, child_sid))
                children.append((node.value, child_sid))
            else:
                children.append((node.elt, child_sid))
            stack.extend(reversed(children))
            continue
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            shadow = scope.is_builtin_shadowed(node.id, cur_sid)
            if shadow is not None:
                hints.append(
                    Hint(
                        code=ReasonCode.SHADOWED_BUILTIN,
                        message=(
                            f"Builtin name `{node.id}` is shadowed by a `{shadow.kind.value}` "
                            f"binding at line {shadow.location.line}."
                        ),
                        location=SourceLocation.from_node(filename, node),
                        suggestion=f"Rename the local/module symbol `{node.id}` so builtin semantics stay unambiguous.",
                    )
                )
        if isinstance(node, ast.Call):
            ref = scope.resolve_call(node.func, cur_sid)
            _check_dynamic_builtin_call(node, ref, filename, hints)
        stack.extend((c, cur_sid) for c in reversed(list(ast.iter_child_nodes(node))))


def _check_dynamic_builtin_call(
    call: ast.Call, ref: ResolvedRef, filename: str, hints: list[Hint]
) -> bool:
    if ref.canonical is None:
        return False
    loc = SourceLocation.from_node(filename, call)
    if ref.canonical in _DYNAMIC_EXEC_CANONICAL:
        bare = ref.canonical.split(".")[-1]
        hints.append(
            Hint(
                code=ReasonCode.DYNAMIC_EXEC,
                message=f"Dynamic code execution via `{bare}()` cannot be statically verified.",
                location=loc,
                suggestion=f"Remove `{bare}()` and replace it with explicit typed Python logic.",
            )
        )
        return True
    if ref.canonical in _DYNAMIC_REFLECTION_CANONICAL:
        bare = ref.canonical.split(".")[-1]
        hints.append(
            Hint(
                code=ReasonCode.DYNAMIC_REFLECTION,
                message=f"Dynamic reflection via `{bare}()` is outside the verifiable subset.",
                location=loc,
                suggestion=f"Replace `{bare}()` with direct static attribute/variable access.",
            )
        )
        return True
    if ref.canonical == "builtins.type" and len(call.args) == 3:
        hints.append(
            Hint(
                code=ReasonCode.DYNAMIC_EXEC,
                message="Dynamic class creation via 3-argument `type()` is outside the verifiable subset.",
                location=loc,
                suggestion="Define classes statically at module scope.",
            )
        )
        return True
    return False


def _check_fn_recursive(
    *,
    fn: ParsedFunction,
    module: ParsedModule,
    scope: ModuleScope,
    stubs: StubRegistry,
    workspace_funcs: dict[str, ParsedFunction],
    workspace_modules: Mapping[str, ParsedModule] | None,
    infer_private_helpers: bool,
    is_root: bool,
    visited: set[int],
    hints: list[Hint],
    missing_callees: list[str],
) -> None:
    if id(fn.node) in visited:
        return
    visited.add(id(fn.node))

    filename = fn.filename
    fn_scope_id = id(fn.node)
    fn_sc = scope.scopes.get(fn_scope_id)
    parent_scope_id = fn_sc.parent_id if (fn_sc and fn_sc.parent_id is not None) else scope.module_scope_id

    for diag in fn.diagnostics:
        hints.append(
            Hint(
                code=diag.code,
                message=diag.message,
                location=diag.location,
                suggestion=diag.suggestion,
            )
        )

    for star_loc in scope.module_scope().star_imports:
        hints.append(
            Hint(
                code=ReasonCode.STAR_IMPORT,
                message="Wildcard import (`from ... import *`) prevents sound name resolution.",
                location=star_loc,
                suggestion="Replace wildcard imports with explicit named imports.",
            )
        )

    args = fn.node.args
    if args.vararg is not None:
        hints.append(
            Hint(
                code=ReasonCode.STAR_ARGS,
                message=f"Variadic parameter `*{args.vararg.arg}` is outside the verifiable subset.",
                location=SourceLocation.from_node(filename, args.vararg),
                suggestion="Replace `*args` with explicit typed parameters or a `list[T]`/`tuple[T, ...]`.",
            )
        )
    if args.kwarg is not None:
        hints.append(
            Hint(
                code=ReasonCode.STAR_ARGS,
                message=f"Variadic parameter `**{args.kwarg.arg}` is outside the verifiable subset.",
                location=SourceLocation.from_node(filename, args.kwarg),
                suggestion="Replace `**kwargs` with explicit typed keyword parameters.",
            )
        )

    _check_header_expressions(fn=fn, scope=scope, parent_scope_id=parent_scope_id, hints=hints)

    for ann in fn.fn_decreases:
        _check_expr_for_shadow_or_exec(ann.expr, fn_scope_id, scope, filename, hints)
    for loop_ann in fn.loop_annotations.values():
        for ann in (*loop_ann.decreases, *loop_ann.invariants):
            _check_expr_for_shadow_or_exec(ann.expr, fn_scope_id, scope, filename, hints)

    if is_root:
        for idx, param in enumerate(fn.iter_arg_nodes()):
            if fn.has_implicit_receiver() and idx == 0 and param.arg in ("self", "cls"):
                continue
            if param.annotation is None:
                hints.append(
                    Hint(
                        code=ReasonCode.UNANNOTATED_PARAM,
                        message=f"Parameter `{param.arg}` is missing a PEP 484 type annotation.",
                        location=SourceLocation.from_node(filename, param),
                        suggestion=f"Annotate parameter `{param.arg}`, e.g. `{param.arg}: int`.",
                    )
                )
        if fn.node.returns is None:
            hints.append(
                Hint(
                    code=ReasonCode.UNANNOTATED_RETURN,
                    message=f"Function `{fn.qualname}` is missing a return type annotation.",
                    location=fn.location,
                    suggestion=f"Add an explicit return annotation, e.g. `def {fn.name}(...) -> int:`.",
                )
            )

    # Walk function body in top-to-bottom source order with exact child scope IDs.
    stack: list[tuple[ast.AST, int]] = [(s, fn_scope_id) for s in reversed(fn.node.body)]
    while stack:
        node, cur_sid = stack.pop()

        if isinstance(node, ast.ClassDef):
            hints.append(
                Hint(
                    code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                    message=f"Nested class `{node.name}` inside verified function is unsupported.",
                    location=SourceLocation.from_node(filename, node),
                    suggestion="Move the class definition to module scope.",
                )
            )
            continue

        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            hints.append(
                Hint(
                    code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                    message=f"Nested function `{node.name}` inside verified function is unsupported.",
                    location=SourceLocation.from_node(filename, node),
                    suggestion=f"Extract `{node.name}` to a private module-level helper `_{node.name}`.",
                )
            )
            continue

        if isinstance(node, (ast.Yield, ast.YieldFrom)):
            hints.append(
                Hint(
                    code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                    message="Generator `yield` is outside the verifiable subset.",
                    location=SourceLocation.from_node(filename, node),
                    suggestion="Return a concrete collection such as `list[T]` instead of yielding.",
                )
            )
            continue

        if hasattr(ast, "TryStar") and isinstance(node, ast.TryStar):
            hints.append(
                Hint(
                    code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                    message="Exception-group `try ... except*` is outside the verifiable subset.",
                    location=SourceLocation.from_node(filename, node),
                    suggestion="Use standard `try ... except SpecificError:` blocks.",
                )
            )
            continue

        if isinstance(node, ast.AsyncFor):
            hints.append(
                Hint(
                    code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                    message="Asynchronous iterator `async for` relies on unverified `__aiter__`/`__anext__` protocols.",
                    location=SourceLocation.from_node(filename, node),
                    suggestion="Materialize items into a typed collection before iterating.",
                )
            )
            continue

        if isinstance(node, ast.AnnAssign):
            _check_annotation_shadowing(node.annotation, cur_sid, scope, filename, hints)

        if isinstance(node, ast.Attribute) and node.attr in _REFLECTION_DUNDER_ATTRS:
            hints.append(
                Hint(
                    code=ReasonCode.DYNAMIC_REFLECTION,
                    message=f"Dunder reflection attribute `{node.attr}` is outside the verifiable subset.",
                    location=SourceLocation.from_node(filename, node),
                    suggestion="Avoid accessing low-level Python reflection attributes.",
                )
            )

        if isinstance(node, ast.ExceptHandler):
            if _is_unspecified_broad_swallow(node, scope, cur_sid):
                label = "bare `except:`" if node.type is None else f"broad `except {ast.unparse(node.type)}:`"
                hints.append(
                    Hint(
                        code=ReasonCode.BROAD_EXCEPT,
                        message=f"Unrestricted {label} may swallow unexpected exceptions without re-raising.",
                        location=SourceLocation.from_node(filename, node),
                        suggestion="Catch specific exception types (e.g. `except ValueError:`) or unconditionally re-raise on every path.",
                    )
                )

        if isinstance(node, ast.Lambda):
            if node.args.vararg is not None or node.args.kwarg is not None:
                hints.append(
                    Hint(
                        code=ReasonCode.STAR_ARGS,
                        message="Variadic `*args`/`**kwargs` in `lambda` is outside the verifiable subset.",
                        location=SourceLocation.from_node(filename, node),
                        suggestion="Replace variadic lambda arguments with explicit parameters.",
                    )
                )
            child_sid = id(node) if id(node) in scope.scopes else cur_sid
            children: list[tuple[ast.AST, int]] = [(d, cur_sid) for d in node.args.defaults]
            children.extend((d, cur_sid) for d in node.args.kw_defaults if d is not None)
            children.append((node.body, child_sid))
            stack.extend(reversed(children))
            continue

        if isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            child_sid = id(node) if id(node) in scope.scopes else cur_sid
            children = []
            for gi, gen in enumerate(node.generators):
                if gen.is_async:
                    hints.append(
                        Hint(
                            code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                            message="Async comprehension is outside the verifiable subset.",
                            location=SourceLocation.from_node(filename, node),
                            suggestion="Use a synchronous comprehension over a typed collection.",
                        )
                    )
                children.append((gen.iter, cur_sid if gi == 0 else child_sid))
                children.append((gen.target, child_sid))
                for cond in gen.ifs:
                    children.append((cond, child_sid))
            if isinstance(node, ast.DictComp):
                children.append((node.key, child_sid))
                children.append((node.value, child_sid))
            else:
                children.append((node.elt, child_sid))
            stack.extend(reversed(children))
            continue

        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            shadow = scope.is_builtin_shadowed(node.id, cur_sid)
            if shadow is not None:
                hints.append(
                    Hint(
                        code=ReasonCode.SHADOWED_BUILTIN,
                        message=(
                            f"Builtin name `{node.id}` is shadowed by a `{shadow.kind.value}` "
                            f"binding at line {shadow.location.line}."
                        ),
                        location=SourceLocation.from_node(filename, node),
                        suggestion=f"Rename the local/module symbol `{node.id}` so builtin semantics stay unambiguous.",
                    )
                )

        if isinstance(node, ast.Call):
            _check_call(
                call=node,
                scope_id=cur_sid,
                caller=fn,
                module=module,
                scope=scope,
                stubs=stubs,
                workspace_funcs=workspace_funcs,
                workspace_modules=workspace_modules,
                infer_private_helpers=infer_private_helpers,
                visited=visited,
                hints=hints,
                missing_callees=missing_callees,
            )

        stack.extend((c, cur_sid) for c in reversed(list(ast.iter_child_nodes(node))))


def _check_call(
    *,
    call: ast.Call,
    scope_id: int,
    caller: ParsedFunction,
    module: ParsedModule,
    scope: ModuleScope,
    stubs: StubRegistry,
    workspace_funcs: dict[str, ParsedFunction],
    workspace_modules: Mapping[str, ParsedModule] | None,
    infer_private_helpers: bool,
    visited: set[int],
    hints: list[Hint],
    missing_callees: list[str],
) -> None:
    filename = caller.filename
    loc = SourceLocation.from_node(filename, call)

    for arg in call.args:
        if isinstance(arg, ast.Starred):
            hints.append(
                Hint(
                    code=ReasonCode.DYNAMIC_UNPACK,
                    message="Dynamic `*expr` call unpacking is outside the verifiable subset.",
                    location=SourceLocation.from_node(filename, arg),
                    suggestion="Pass explicit positional arguments instead of `*` unpacking.",
                )
            )
    for kw in call.keywords:
        if kw.arg is None:
            hints.append(
                Hint(
                    code=ReasonCode.DYNAMIC_UNPACK,
                    message="Dynamic `**expr` keyword call unpacking is outside the verifiable subset.",
                    location=SourceLocation.from_node(filename, kw),
                    suggestion="Pass explicit keyword arguments instead of `**` unpacking.",
                )
            )

    ref: ResolvedRef = scope.resolve_call(call.func, scope_id)

    if ref.is_shadowed_builtin and ref.shadow_binding is not None:
        raw_name = ast.unparse(call.func)
        hints.append(
            Hint(
                code=ReasonCode.SHADOWED_BUILTIN,
                message=(
                    f"Call to shadowed builtin `{raw_name}` (rebound via "
                    f"`{ref.shadow_binding.kind.value}` at line {ref.shadow_binding.location.line})."
                ),
                location=loc,
                suggestion=f"Rename the binding shadowing `{raw_name}`.",
            )
        )
        return

    if _check_dynamic_builtin_call(call, ref, filename, hints):
        return

    # Local same-module function or method
    if ref.kind == "local_func" and ref.local_func_node_id is not None:
        callee = module.functions_by_id.get(ref.local_func_node_id)
        if callee is not None:
            if callee.has_verifiable_guarantees:
                return
            if callee.has_guarantees or (infer_private_helpers and callee.is_private):
                _check_fn_recursive(
                    fn=callee,
                    module=module,
                    scope=scope,
                    stubs=stubs,
                    workspace_funcs=workspace_funcs,
                    workspace_modules=workspace_modules,
                    infer_private_helpers=infer_private_helpers,
                    is_root=False,
                    visited=visited,
                    hints=hints,
                    missing_callees=missing_callees,
                )
                return
            if stubs.lookup(callee.canonical_name) is not None:
                return
            if _append_invalid_stub_hint(stubs, callee.canonical_name, loc, hints):
                return
            missing_callees.append(callee.qualname)
            hints.append(
                Hint(
                    code=ReasonCode.MISSING_CALLEE_SPEC,
                    message=(
                        f"Calls unannotated public function `{callee.qualname}` without "
                        "guarantees or a `.guarantees.pyi` stub."
                    ),
                    location=loc,
                    suggestion=format_stub_hint(callee.qualname),
                )
            )
            return

    # Explicit stub entries can annotate either external OR unannotated workspace functions.
    if stubs.lookup(ref.canonical) is not None:
        return
    if _append_invalid_stub_hint(stubs, ref.canonical, loc, hints):
        return

    # Cross-module workspace function
    if ref.canonical and ref.canonical in workspace_funcs:
        callee = workspace_funcs[ref.canonical]
        if callee.has_verifiable_guarantees:
            return
        if callee.has_guarantees:
            callee_mod = workspace_modules.get(ref.canonical) if workspace_modules is not None else None
            if callee_mod is not None and callee_mod.scope is not None:
                _check_fn_recursive(
                    fn=callee,
                    module=callee_mod,
                    scope=callee_mod.scope,
                    stubs=stubs,
                    workspace_funcs=workspace_funcs,
                    workspace_modules=workspace_modules,
                    infer_private_helpers=infer_private_helpers,
                    is_root=False,
                    visited=visited,
                    hints=hints,
                    missing_callees=missing_callees,
                )
                return
            missing_callees.append(ref.canonical)
            hints.append(
                Hint(
                    code=ReasonCode.MISSING_CALLEE_SPEC,
                    message=(
                        f"Calls metadata-only workspace function `{ref.canonical}` without "
                        "module context to inspect its body."
                    ),
                    location=loc,
                    suggestion=format_stub_hint(ref.canonical),
                )
            )
            return
        missing_callees.append(ref.canonical)
        hints.append(
            Hint(
                code=ReasonCode.MISSING_CALLEE_SPEC,
                message=f"Calls unannotated workspace function `{ref.canonical}`.",
                location=loc,
                suggestion=format_stub_hint(ref.canonical),
            )
        )
        return

    # Builtin exception constructor call (e.g. ValueError("msg"))
    if ref.kind == "builtin" and ref.canonical is not None:
        if normalize_exc_name(ref.canonical) in BUILTIN_EXCEPTION_NAMES:
            return

    # Unresolvable indirect / dynamic call (including global function variables)
    if ref.canonical is None or ref.kind in ("param", "local", "global"):
        expr_text = ast.unparse(call.func)
        hints.append(
            Hint(
                code=ReasonCode.DYNAMIC_CALL,
                message=f"Cannot statically resolve call target `{expr_text}`.",
                location=loc,
                suggestion=(
                    "Call a statically resolved function/method with type annotations on the receiver "
                    "and declare external signatures in a `.guarantees.pyi` stub."
                ),
            )
        )
        return

    missing_callees.append(ref.canonical)
    hints.append(
        Hint(
            code=ReasonCode.MISSING_CALLEE_SPEC,
            message=f"Calls unannotated external function `{ref.canonical}` with no `.guarantees.pyi` stub.",
            location=loc,
            suggestion=format_stub_hint(ref.canonical),
        )
    )


def _flatten_exc_types(node: ast.expr) -> list[ast.expr]:
    if isinstance(node, ast.Tuple):
        out: list[ast.expr] = []
        for elt in node.elts:
            out.extend(_flatten_exc_types(elt))
        return out
    return [node]


def _always_raises(stmts: list[ast.stmt]) -> bool:
    """Return True iff every normal control-flow path through ``stmts`` executes ``raise``."""
    for stmt in stmts:
        if isinstance(stmt, ast.Raise):
            return True
        if isinstance(stmt, (ast.Return, ast.Break, ast.Continue)):
            return False
        if isinstance(stmt, ast.If):
            if stmt.orelse and _always_raises(stmt.body) and _always_raises(stmt.orelse):
                return True
            if _contains_early_exit(stmt.body) or _contains_early_exit(stmt.orelse):
                return False
        elif isinstance(stmt, ast.Match):
            if _contains_early_exit(stmt):
                return False
        elif isinstance(stmt, (ast.For, ast.AsyncFor, ast.While)):
            if _contains_return(stmt.body) or _contains_early_exit(stmt.orelse):
                return False
        elif isinstance(stmt, (ast.With, ast.AsyncWith)):
            # A context manager's __exit__/__aexit__ can suppress exceptions raised inside the body.
            if _contains_early_exit(stmt.body):
                return False
        elif isinstance(stmt, ast.Try):
            if stmt.finalbody and _always_raises(stmt.finalbody):
                return True
            if _contains_early_exit(stmt):
                return False
            if (
                _always_raises(stmt.body)
                and stmt.handlers
                and all(_always_raises(h.body) for h in stmt.handlers)
                and (not stmt.orelse or _always_raises(stmt.orelse))
            ):
                return True
    return False


def _contains_early_exit(root: ast.AST | list[ast.stmt]) -> bool:
    nodes = list(root) if isinstance(root, list) else [root]
    stack: list[ast.AST] = nodes
    while stack:
        cur = stack.pop()
        if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        if isinstance(cur, (ast.Return, ast.Break, ast.Continue)):
            return True
        if isinstance(cur, (ast.For, ast.AsyncFor, ast.While)):
            if _contains_return(cur.body) or _contains_early_exit(cur.orelse):
                return True
            continue
        stack.extend(ast.iter_child_nodes(cur))
    return False


def _contains_return(stmts: list[ast.stmt]) -> bool:
    stack: list[ast.AST] = list(stmts)
    while stack:
        cur = stack.pop()
        if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        if isinstance(cur, ast.Return):
            return True
        stack.extend(ast.iter_child_nodes(cur))
    return False


def _is_unspecified_broad_swallow(
    handler: ast.ExceptHandler, scope: ModuleScope, scope_id: int
) -> bool:
    if handler.type is None:
        is_broad = True
    else:
        is_broad = False
        for expr in _flatten_exc_types(handler.type):
            ref = scope.resolve_call(expr, scope_id)
            if ref.canonical is not None:
                short = normalize_exc_name(ref.canonical)
                if short in BROAD_EXCEPTION_NAMES:
                    is_broad = True
                    break
            if ref.kind in ("param", "local", "global", "unknown"):
                # Aliased or dynamic exception variable may hold Exception / BaseException.
                cls_name: str | None = None
                if ref.kind == "global" and ref.canonical is not None:
                    prefix = f"{scope.module_name}."
                    if scope.module_name and ref.canonical.startswith(prefix):
                        cls_name = ref.canonical[len(prefix) :]
                    elif not scope.module_name:
                        cls_name = ref.canonical
                if not (
                    cls_name is not None
                    and cls_name in scope.class_bases
                    and scope.is_class_binding_unambiguous(cls_name)
                ):
                    is_broad = True
                    break
    if not is_broad:
        return False
    return not _always_raises(handler.body)
