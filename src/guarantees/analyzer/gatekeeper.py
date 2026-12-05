"""Stage 2 verifiable subset gatekeeper producing Outcome A with actionable hints."""

from __future__ import annotations

import ast
from dataclasses import dataclass

from guarantees.analyzer.exceptions_hierarchy import BROAD_EXCEPTION_NAMES, normalize_exc_name
from guarantees.analyzer.parser import ParsedFunction, ParsedModule
from guarantees.analyzer.results import Hint, ReasonCode, SourceLocation
from guarantees.analyzer.scope import ModuleScope, ResolvedRef
from guarantees.analyzer.stubs import StubRegistry, format_stub_hint

_DYNAMIC_EXEC_BUILTINS = frozenset({"eval", "exec", "compile", "__import__"})
_DYNAMIC_REFLECTION_BUILTINS = frozenset(
    {"globals", "locals", "vars", "getattr", "setattr", "delattr"}
)


@dataclass(frozen=True)
class GatekeeperResult:
    """Outcome of checking whether a function stays inside the verifiable Python subset."""

    accepted: bool
    hints: tuple[Hint, ...] = ()
    missing_callees: tuple[str, ...] = ()


def check_verifiable_subset(
    fn: ParsedFunction,
    module: ParsedModule,
    stubs: StubRegistry,
    workspace_funcs: dict[str, ParsedFunction],
    *,
    infer_private_helpers: bool = True,
) -> GatekeeperResult:
    """Validate ``fn`` (and auto-inferred private same-module helpers) against the subset."""
    assert module.scope is not None
    hints: list[Hint] = []
    missing_callees: list[str] = []
    visited: set[int] = set()

    _check_fn_recursive(
        fn=fn,
        module=module,
        scope=module.scope,
        stubs=stubs,
        workspace_funcs=workspace_funcs,
        infer_private_helpers=infer_private_helpers,
        is_root=True,
        visited=visited,
        hints=hints,
        missing_callees=missing_callees,
    )
    deduped: list[Hint] = []
    seen_keys: set[tuple[ReasonCode, str, int, int]] = set()
    for h in hints:
        key = (h.code, h.location.file, h.location.line, h.location.col)
        if key not in seen_keys:
            seen_keys.add(key)
            deduped.append(h)
    return GatekeeperResult(
        accepted=len(deduped) == 0,
        hints=tuple(deduped),
        missing_callees=tuple(dict.fromkeys(missing_callees)),
    )


def _check_fn_recursive(
    *,
    fn: ParsedFunction,
    module: ParsedModule,
    scope: ModuleScope,
    stubs: StubRegistry,
    workspace_funcs: dict[str, ParsedFunction],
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

    # 1. Stage 1 parse diagnostics on the function itself
    for diag in fn.diagnostics:
        hints.append(
            Hint(
                code=diag.code,
                message=diag.message,
                location=diag.location,
                suggestion=diag.suggestion,
            )
        )

    # 2. Star imports in enclosing module make name resolution unsound
    for star_loc in scope.module_scope().star_imports:
        hints.append(
            Hint(
                code=ReasonCode.STAR_IMPORT,
                message="Wildcard import (`from ... import *`) prevents sound name resolution.",
                location=star_loc,
                suggestion="Replace wildcard imports with explicit named imports.",
            )
        )

    # 3. Signature checks: *args / **kwargs and PEP 484 type annotations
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

    if is_root:
        all_params = [*args.posonlyargs, *args.args, *args.kwonlyargs]
        for idx, param in enumerate(all_params):
            if fn.is_method and idx == 0 and param.arg in ("self", "cls"):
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

    # 4. Walk function body in top-to-bottom source order without descending into nested defs/classes
    stack: list[ast.AST] = list(reversed(fn.node.body))
    while stack:
        node = stack.pop()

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

        if isinstance(node, ast.ExceptHandler):
            if _is_unspecified_broad_swallow(node):
                label = "bare `except:`" if node.type is None else f"broad `except {ast.unparse(node.type)}:`"
                hints.append(
                    Hint(
                        code=ReasonCode.BROAD_EXCEPT,
                        message=f"Unrestricted {label} swallows unexpected exceptions without re-raising.",
                        location=SourceLocation.from_node(filename, node),
                        suggestion="Catch specific exception types (e.g. `except ValueError:`) or re-raise.",
                    )
                )

        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            shadow = scope.is_builtin_shadowed(node.id, fn_scope_id)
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
                caller=fn,
                module=module,
                scope=scope,
                stubs=stubs,
                workspace_funcs=workspace_funcs,
                infer_private_helpers=infer_private_helpers,
                visited=visited,
                hints=hints,
                missing_callees=missing_callees,
            )

        stack.extend(reversed(list(ast.iter_child_nodes(node))))


def _check_call(
    *,
    call: ast.Call,
    caller: ParsedFunction,
    module: ParsedModule,
    scope: ModuleScope,
    stubs: StubRegistry,
    workspace_funcs: dict[str, ParsedFunction],
    infer_private_helpers: bool,
    visited: set[int],
    hints: list[Hint],
    missing_callees: list[str],
) -> None:
    filename = caller.filename
    loc = SourceLocation.from_node(filename, call)

    # Dynamic *args / **kwargs unpacking in calls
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

    ref: ResolvedRef = scope.resolve_call(call.func, id(caller.node))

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

    if ref.canonical is not None:
        bare = ref.canonical.split(".")[-1]
        if ref.kind == "builtin" and bare in _DYNAMIC_EXEC_BUILTINS:
            hints.append(
                Hint(
                    code=ReasonCode.DYNAMIC_EXEC,
                    message=f"Dynamic code execution via `{bare}()` cannot be statically verified.",
                    location=loc,
                    suggestion=f"Remove `{bare}()` and replace it with explicit typed Python logic.",
                )
            )
            return
        if ref.kind == "builtin" and bare in _DYNAMIC_REFLECTION_BUILTINS:
            hints.append(
                Hint(
                    code=ReasonCode.DYNAMIC_REFLECTION,
                    message=f"Dynamic reflection via `{bare}()` is outside the verifiable subset.",
                    location=loc,
                    suggestion=f"Replace `{bare}()` with direct static attribute/variable access.",
                )
            )
            return

    # Local same-module function or method
    if ref.kind == "local_func" and ref.local_func_node_id is not None:
        callee = module.functions_by_id.get(ref.local_func_node_id)
        if callee is not None:
            if callee.has_guarantees:
                return
            if infer_private_helpers and callee.is_private:
                _check_fn_recursive(
                    fn=callee,
                    module=module,
                    scope=scope,
                    stubs=stubs,
                    workspace_funcs=workspace_funcs,
                    infer_private_helpers=infer_private_helpers,
                    is_root=False,
                    visited=visited,
                    hints=hints,
                    missing_callees=missing_callees,
                )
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

    # Cross-module workspace function
    if ref.canonical and ref.canonical in workspace_funcs:
        callee = workspace_funcs[ref.canonical]
        if callee.has_guarantees:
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

    # Known stub entry (includes positive contracts AND negative @io/@blocking/@sink markers)
    if stubs.lookup(ref.canonical) is not None:
        return

    # Builtin exception constructor call (e.g. ValueError("msg") inside raise ValueError("msg"))
    if ref.kind == "builtin" and ref.canonical is not None:
        short = normalize_exc_name(ref.canonical)
        from guarantees.analyzer.exceptions_hierarchy import BUILTIN_EXCEPTION_NAMES

        if short in BUILTIN_EXCEPTION_NAMES:
            return

    # Unresolvable indirect / dynamic call
    if ref.canonical is None or ref.kind in ("param", "local"):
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

    # Known symbol name lacking both decorator and .guarantees.pyi stub
    missing_callees.append(ref.canonical)
    hints.append(
        Hint(
            code=ReasonCode.MISSING_CALLEE_SPEC,
            message=f"Calls unannotated external function `{ref.canonical}` with no `.guarantees.pyi` stub.",
            location=loc,
            suggestion=format_stub_hint(ref.canonical),
        )
    )


def _is_unspecified_broad_swallow(handler: ast.ExceptHandler) -> bool:
    is_broad = handler.type is None
    if not is_broad and handler.type is not None:
        if isinstance(handler.type, ast.Tuple):
            names = [ast.unparse(e).split(".")[-1] for e in handler.type.elts]
        else:
            names = [ast.unparse(handler.type).split(".")[-1]]
        is_broad = any(n in BROAD_EXCEPTION_NAMES for n in names)
    if not is_broad:
        return False
    # Allow broad handler only if its final statement unconditionally re-raises.
    if handler.body and isinstance(handler.body[-1], ast.Raise):
        return False
    return True
