"""Stage 1 AST parser, tokenize-based loop annotation aligner, and decorator extractor."""

from __future__ import annotations

import ast
import io
import keyword
import math
import re
import tokenize
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import MappingProxyType

from guarantees.analyzer.results import ReasonCode, SourceLocation
from guarantees.analyzer.scope import (
    BindingKind,
    ModuleScope,
    build_module_scope,
    extract_attr_chain,
)
from guarantees.complexity import BigO
from guarantees.exceptions import InvalidSpecError
from guarantees.specs import GuaranteeKind

_ANNOTATION_COMMENT_RE = re.compile(r"^#\s*(decreases|invariant)\s*:(.*)$")

METADATA_ONLY_KINDS: frozenset[GuaranteeKind] = frozenset(
    {
        GuaranteeKind.INPUT_DIST,
        GuaranteeKind.SANITIZER,
        GuaranteeKind.IO,
        GuaranteeKind.IMPURE,
        GuaranteeKind.BLOCKING,
        GuaranteeKind.NONDETERMINISTIC,
        GuaranteeKind.SINK,
    }
)

_ZERO_ARG_KINDS: frozenset[GuaranteeKind] = frozenset(
    {
        GuaranteeKind.PURE,
        GuaranteeKind.READ_ONLY,
        GuaranteeKind.NO_IO,
        GuaranteeKind.NON_BLOCKING,
        GuaranteeKind.TERMINATES,
        GuaranteeKind.IDEMPOTENT,
        GuaranteeKind.MONOTONIC,
        GuaranteeKind.ANTI_MONOTONIC,
        GuaranteeKind.DETERMINISTIC,
        GuaranteeKind.NO_NAN_OR_INF,
        GuaranteeKind.BROADCAST_SAFE,
        GuaranteeKind.IO,
        GuaranteeKind.IMPURE,
        GuaranteeKind.BLOCKING,
        GuaranteeKind.NONDETERMINISTIC,
    }
)

_CONFLICTING_EFFECT_PAIRS: tuple[tuple[GuaranteeKind, GuaranteeKind], ...] = (
    (GuaranteeKind.PURE, GuaranteeKind.IO),
    (GuaranteeKind.PURE, GuaranteeKind.IMPURE),
    (GuaranteeKind.PURE, GuaranteeKind.NONDETERMINISTIC),
    (GuaranteeKind.READ_ONLY, GuaranteeKind.IO),
    (GuaranteeKind.NO_IO, GuaranteeKind.IO),
    (GuaranteeKind.NON_BLOCKING, GuaranteeKind.BLOCKING),
    (GuaranteeKind.DETERMINISTIC, GuaranteeKind.NONDETERMINISTIC),
)


@dataclass(frozen=True, slots=True)
class AnnotationComment:
    """A parsed ``# decreases:`` or ``# invariant:`` annotation extracted from tokens."""

    kind: str  # "decreases" | "invariant"
    raw_expr: str
    expr: ast.expr
    location: SourceLocation
    is_standalone: bool = True


@dataclass(frozen=True, slots=True)
class LoopAnnotations:
    """Inline loop or recursive-function ranking and invariant annotations."""

    decreases: tuple[AnnotationComment, ...] = ()
    invariants: tuple[AnnotationComment, ...] = ()


@dataclass(frozen=True, slots=True)
class ParseDiagnostic:
    """Syntax or specification error gathered during Stage 1 parsing."""

    code: ReasonCode
    message: str
    location: SourceLocation
    suggestion: str
    function: str = "<module>"


@dataclass(frozen=True, slots=True)
class ParsedGuarantee:
    """Statically extracted guarantee decorator attached to a function or stub."""

    kind: GuaranteeKind
    location: SourceLocation
    node: ast.expr
    predicate_ast: ast.Lambda | None = None
    predicate_name: str | None = None
    returns_type_ast: ast.expr | None = None
    returns_bounds: Mapping[str, int | float] = field(default_factory=lambda: MappingProxyType({}))
    returns_in_set: tuple[ast.expr, ...] | None = None
    allowed_exceptions: tuple[str, ...] = ()
    complexity_bound: BigO | None = None
    percentile: float | None = None
    dist_ast: ast.expr | None = None
    input_dist_asts: tuple[tuple[str, ast.expr], ...] = ()
    sprt_params: Mapping[str, int | float] = field(default_factory=lambda: MappingProxyType({}))
    memory_bytes: int | None = None
    memory_callable_ast: ast.Lambda | None = None
    locks: tuple[str, ...] = ()
    lock_order: tuple[str, ...] = ()
    secret_args: tuple[str, ...] = ()
    sanitized_arg: str | None = None
    sink: str | None = None
    sanitizer_arg: str | int | None = None
    inverse_fn_ast: ast.expr | None = None
    shape_arg: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.returns_bounds, MappingProxyType):
            object.__setattr__(self, "returns_bounds", MappingProxyType(dict(self.returns_bounds)))
        if not isinstance(self.sprt_params, MappingProxyType):
            object.__setattr__(self, "sprt_params", MappingProxyType(dict(self.sprt_params)))


@dataclass(frozen=True, slots=True)
class ParsedFunction:
    """Function or method extracted from a module AST with aligned annotations."""

    name: str
    qualname: str
    module_name: str
    filename: str
    node: ast.FunctionDef | ast.AsyncFunctionDef
    is_async: bool
    is_method: bool
    enclosing_class: str | None
    is_private: bool
    is_stub: bool
    guarantees: tuple[ParsedGuarantee, ...]
    loop_annotations: Mapping[int, LoopAnnotations]
    fn_decreases: tuple[AnnotationComment, ...]
    diagnostics: tuple[ParseDiagnostic, ...]
    location: SourceLocation
    is_staticmethod: bool = False
    is_classmethod: bool = False
    is_duplicate_def: bool = False
    is_rebound_def: bool = False
    rebind_location: SourceLocation | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.loop_annotations, MappingProxyType):
            object.__setattr__(self, "loop_annotations", MappingProxyType(dict(self.loop_annotations)))

    @property
    def has_guarantees(self) -> bool:
        return bool(self.guarantees)

    @property
    def has_verifiable_guarantees(self) -> bool:
        return any(g.kind not in METADATA_ONLY_KINDS for g in self.guarantees)

    @property
    def canonical_name(self) -> str:
        return f"{self.module_name}.{self.qualname}"

    def iter_arg_nodes(self) -> tuple[ast.arg, ...]:
        """Return all explicit non-variadic parameter AST nodes in signature order."""
        args = self.node.args
        return (*args.posonlyargs, *args.args, *args.kwonlyargs)

    def param_names(self) -> list[str]:
        return [a.arg for a in self.iter_arg_nodes()]

    def has_implicit_receiver(self) -> bool:
        return self.is_method and not self.is_staticmethod

    def get_guarantees(self, kind: GuaranteeKind) -> tuple[ParsedGuarantee, ...]:
        return tuple(g for g in self.guarantees if g.kind is kind)


@dataclass(frozen=True, slots=True)
class ParsedModule:
    """Immutable Stage 1 output keeping the AST alive for node-ID side-tables."""

    filename: str
    module_name: str
    source: str
    source_lines: tuple[str, ...]
    tree: ast.Module | None
    scope: ModuleScope | None
    functions: tuple[ParsedFunction, ...]
    functions_by_id: Mapping[int, ParsedFunction]
    functions_by_qualname: Mapping[str, ParsedFunction]
    diagnostics: tuple[ParseDiagnostic, ...]
    is_stub: bool = False
    is_package: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.functions_by_id, MappingProxyType):
            object.__setattr__(self, "functions_by_id", MappingProxyType(dict(self.functions_by_id)))
        if not isinstance(self.functions_by_qualname, MappingProxyType):
            object.__setattr__(
                self, "functions_by_qualname", MappingProxyType(dict(self.functions_by_qualname))
            )


def _error_module(
    *,
    filename: str,
    module_name: str,
    source: str,
    lines: tuple[str, ...],
    diag: ParseDiagnostic,
    is_stub: bool,
    is_package: bool = False,
) -> ParsedModule:
    return ParsedModule(
        filename=filename,
        module_name=module_name,
        source=source,
        source_lines=lines,
        tree=None,
        scope=None,
        functions=(),
        functions_by_id=MappingProxyType({}),
        functions_by_qualname=MappingProxyType({}),
        diagnostics=(diag,),
        is_stub=is_stub,
        is_package=is_package,
    )


def parse_file(
    path: Path,
    *,
    module_name: str | None = None,
    search_root: Path | None = None,
    is_stub: bool = False,
) -> ParsedModule:
    """Read and parse a Python source file or ``.guarantees.pyi`` stub safely."""
    resolved = path.resolve()
    is_pkg = resolved.stem == "__init__"
    mod_name = module_name or infer_module_name(resolved, search_root=search_root)
    try:
        with tokenize.open(resolved) as fh:
            text = fh.read()
    except (OSError, UnicodeDecodeError, SyntaxError, LookupError) as exc:
        diag = ParseDiagnostic(
            code=ReasonCode.SYNTAX_ERROR,
            message=f"Could not read source file ({type(exc).__name__}): {exc}",
            location=SourceLocation(file=str(resolved), line=1, col=0),
            suggestion="Ensure the file is readable and encoded as valid UTF-8 (or declares a valid PEP 263 coding cookie).",
        )
        return _error_module(
            filename=str(resolved),
            module_name=mod_name,
            source="",
            lines=(),
            diag=diag,
            is_stub=is_stub,
            is_package=is_pkg,
        )
    return parse_source(
        text, filename=str(resolved), module_name=mod_name, is_stub=is_stub, is_package=is_pkg
    )


def parse_source(
    source: str,
    *,
    filename: str = "<string>",
    module_name: str = "__main__",
    is_stub: bool = False,
    is_package: bool | None = None,
) -> ParsedModule:
    """Parse Python source into a :class:`ParsedModule` with aligned comment annotations."""
    is_pkg = Path(filename).stem == "__init__" if is_package is None else is_package
    lines = tuple(source.splitlines())
    try:
        tree = ast.parse(source, filename=filename)
        scope = build_module_scope(tree, source, filename, module_name, is_package=is_pkg)
    except SyntaxError as exc:
        loc = SourceLocation(
            file=filename,
            line=exc.lineno or 1,
            col=max(0, (exc.offset or 1) - 1),
        )
        diag = ParseDiagnostic(
            code=ReasonCode.SYNTAX_ERROR,
            message=f"SyntaxError: {exc.msg}",
            location=loc,
            suggestion="Fix the Python syntax error before running guarantees.",
        )
        return _error_module(
            filename=filename,
            module_name=module_name,
            source=source,
            lines=lines,
            diag=diag,
            is_stub=is_stub,
            is_package=is_pkg,
        )

    comments_by_line, comment_diags = _extract_annotation_comments(source, filename, lines)
    module_diags: list[ParseDiagnostic] = list(comment_diags)
    functions: list[ParsedFunction] = []
    seen_quals: dict[str, int] = {}
    _collect_functions(
        body=tree.body,
        parent_scope_id=id(tree),
        qual_prefix="",
        enclosing_class=None,
        module_name=module_name,
        filename=filename,
        is_stub=is_stub,
        scope=scope,
        source_lines=lines,
        comments_by_line=comments_by_line,
        seen_quals=seen_quals,
        out=functions,
    )

    functions = _mark_duplicate_and_rebound_functions(functions, seen_quals, scope)
    if not is_stub:
        _collect_guarantees_star_import_diags(scope, module_diags)
        _collect_nested_decorated_function_diags(functions, scope, module_diags)
        _collect_class_decorator_diags(tree, scope, module_diags)
        _collect_call_form_guarantee_diags(tree, scope, module_diags)

    by_id = {id(f.node): f for f in functions}
    by_qual = {f.qualname: f for f in functions}
    return ParsedModule(
        filename=filename,
        module_name=module_name,
        source=source,
        source_lines=lines,
        tree=tree,
        scope=scope,
        functions=tuple(functions),
        functions_by_id=by_id,
        functions_by_qualname=by_qual,
        diagnostics=tuple(module_diags),
        is_stub=is_stub,
        is_package=is_pkg,
    )


def infer_module_name(path: Path, *, search_root: Path | None = None) -> str:
    """Infer a dotted Python module name from ``path`` and optional package hierarchy."""
    name = path.name
    if name.endswith(".guarantees.pyi"):
        return name[: -len(".guarantees.pyi")]

    # Walk up contiguous __init__.py directories to build a true dotted package path.
    pkg_parts: list[str] = []
    cur = path.parent
    while (cur / "__init__.py").is_file():
        if cur.name and cur.name.isidentifier():
            pkg_parts.append(cur.name)
        else:
            break
        if cur.parent == cur:
            break
        cur = cur.parent
    if pkg_parts:
        pkg_parts.reverse()
        if path.stem != "__init__":
            pkg_parts.append(path.stem)
        return ".".join(pkg_parts)

    # Fall back to path relative to search_root when analyzing directory trees without __init__.py.
    if search_root is not None:
        try:
            rel = path.relative_to(search_root.resolve())
            parts = list(rel.with_suffix("").parts)
            if parts and parts[-1] == "__init__" and len(parts) > 1:
                parts = parts[:-1]
            if parts:
                return ".".join(parts)
        except ValueError:
            pass
    return path.stem


def _extract_annotation_comments(
    source: str, filename: str, source_lines: tuple[str, ...]
) -> tuple[dict[int, AnnotationComment], list[ParseDiagnostic]]:
    """Extract ``# decreases:`` and ``# invariant:`` strictly from COMMENT tokens."""
    comments: dict[int, AnnotationComment] = {}
    diagnostics: list[ParseDiagnostic] = []
    reader = io.StringIO(source).readline
    try:
        for tok in tokenize.generate_tokens(reader):
            if tok.type != tokenize.COMMENT:
                continue
            m = _ANNOTATION_COMMENT_RE.match(tok.string.strip())
            if m is None:
                continue
            kind = m.group(1)
            raw_expr = m.group(2).strip()
            line, col = tok.start
            loc = SourceLocation(file=filename, line=line, col=col)
            if not raw_expr:
                diagnostics.append(
                    ParseDiagnostic(
                        code=ReasonCode.INVALID_ANNOTATION_COMMENT,
                        message=f"Empty expression in `# {kind}:` annotation comment.",
                        location=loc,
                        suggestion=f"Write a valid side-effect-free expression after `# {kind}:`.",
                    )
                )
                continue
            try:
                parsed_expr = ast.parse(raw_expr, mode="eval").body
            except SyntaxError as exc:
                diagnostics.append(
                    ParseDiagnostic(
                        code=ReasonCode.INVALID_ANNOTATION_COMMENT,
                        message=f"Invalid Python expression in `# {kind}: {raw_expr}`: {exc.msg}",
                        location=loc,
                        suggestion=f"Write a valid side-effect-free expression after `# {kind}:`.",
                    )
                )
                continue
            line_text = source_lines[line - 1] if 1 <= line <= len(source_lines) else ""
            leading_ws = len(line_text) - len(line_text.lstrip(" \t"))
            is_standalone = col == leading_ws
            comments[line] = AnnotationComment(
                kind=kind,
                raw_expr=raw_expr,
                expr=parsed_expr,
                location=loc,
                is_standalone=is_standalone,
            )
    except tokenize.TokenError:
        pass
    return comments, diagnostics


def _collect_functions(
    *,
    body: list[ast.stmt],
    parent_scope_id: int,
    qual_prefix: str,
    enclosing_class: str | None,
    module_name: str,
    filename: str,
    is_stub: bool,
    scope: ModuleScope,
    source_lines: tuple[str, ...],
    comments_by_line: dict[int, AnnotationComment],
    seen_quals: dict[str, int],
    out: list[ParsedFunction],
) -> None:
    for stmt in body:
        if isinstance(stmt, ast.ClassDef):
            cls_qual = f"{enclosing_class}.{stmt.name}" if enclosing_class else stmt.name
            _collect_functions(
                body=stmt.body,
                parent_scope_id=id(stmt),
                qual_prefix=f"{qual_prefix}{stmt.name}.",
                enclosing_class=cls_qual,
                module_name=module_name,
                filename=filename,
                is_stub=is_stub,
                scope=scope,
                source_lines=source_lines,
                comments_by_line=comments_by_line,
                seen_quals=seen_quals,
                out=out,
            )
        elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            qualname = f"{qual_prefix}{stmt.name}"
            is_dup = qualname in seen_quals
            seen_quals[qualname] = seen_quals.get(qualname, 0) + 1
            diags: list[ParseDiagnostic] = []
            guarantees: list[ParsedGuarantee] = []
            for dec in stmt.decorator_list:
                resolved = scope.resolve_decorator(dec, parent_scope_id)
                if resolved is None:
                    if is_stub:
                        bare = _stub_bare_decorator_kind(dec)
                        if bare is not None:
                            pg, p_err = _extract_guarantee(
                                bare, dec, filename, qualname, scope=scope, scope_id=parent_scope_id, is_stub=True
                            )
                            if pg is not None:
                                guarantees.append(pg)
                            if p_err is not None:
                                diags.append(p_err)
                    continue
                if resolved.is_shadowed:
                    sh_line = resolved.shadow_binding.location.line if resolved.shadow_binding else "?"
                    diags.append(
                        ParseDiagnostic(
                            code=ReasonCode.SHADOWED_DECORATOR,
                            message=(
                                f"Decorator `@{resolved.name}` was shadowed by another binding "
                                f"(line {sh_line})."
                            ),
                            location=resolved.location,
                            suggestion="Do not rebind imported `guarantees` decorator names.",
                            function=qualname,
                        )
                    )
                    continue
                assert resolved.kind is not None
                pg, p_err = _extract_guarantee(
                    resolved.kind,
                    dec,
                    filename,
                    qualname,
                    scope=scope,
                    scope_id=parent_scope_id,
                    is_stub=is_stub,
                )
                if pg is not None:
                    guarantees.append(pg)
                if p_err is not None:
                    diags.append(p_err)

            _check_decorator_conflicts(guarantees, qualname, diags)
            _check_ensures_reserved_result_param(stmt, guarantees, qualname, diags)
            claimed: set[int] = set()
            loop_anns = _align_loop_annotations(stmt, source_lines, comments_by_line, claimed)
            fn_dec = _align_function_decreases(stmt, source_lines, comments_by_line, claimed)
            is_dunder = stmt.name.startswith("__") and stmt.name.endswith("__")
            fn_sc = scope.scopes.get(id(stmt))
            out.append(
                ParsedFunction(
                    name=stmt.name,
                    qualname=qualname,
                    module_name=module_name,
                    filename=filename,
                    node=stmt,
                    is_async=isinstance(stmt, ast.AsyncFunctionDef),
                    is_method=enclosing_class is not None,
                    enclosing_class=enclosing_class,
                    is_private=stmt.name.startswith("_") and not is_dunder,
                    is_stub=is_stub,
                    guarantees=tuple(guarantees),
                    loop_annotations=loop_anns,
                    fn_decreases=fn_dec,
                    diagnostics=tuple(diags),
                    location=SourceLocation.from_node(filename, stmt),
                    is_staticmethod=bool(fn_sc.is_staticmethod) if fn_sc else False,
                    is_classmethod=bool(fn_sc.is_classmethod) if fn_sc else False,
                    is_duplicate_def=is_dup,
                )
            )
        elif isinstance(stmt, (ast.If, ast.For, ast.AsyncFor, ast.While)):
            for sub_body in (stmt.body, stmt.orelse):
                _collect_functions(
                    body=sub_body,
                    parent_scope_id=parent_scope_id,
                    qual_prefix=qual_prefix,
                    enclosing_class=enclosing_class,
                    module_name=module_name,
                    filename=filename,
                    is_stub=is_stub,
                    scope=scope,
                    source_lines=source_lines,
                    comments_by_line=comments_by_line,
                    seen_quals=seen_quals,
                    out=out,
                )
        elif isinstance(stmt, (ast.With, ast.AsyncWith)):
            _collect_functions(
                body=stmt.body,
                parent_scope_id=parent_scope_id,
                qual_prefix=qual_prefix,
                enclosing_class=enclosing_class,
                module_name=module_name,
                filename=filename,
                is_stub=is_stub,
                scope=scope,
                source_lines=source_lines,
                comments_by_line=comments_by_line,
                seen_quals=seen_quals,
                out=out,
            )
        elif isinstance(stmt, ast.Try) or (hasattr(ast, "TryStar") and isinstance(stmt, ast.TryStar)):
            for sub_body in (stmt.body, *(h.body for h in stmt.handlers), stmt.orelse, stmt.finalbody):
                _collect_functions(
                    body=sub_body,
                    parent_scope_id=parent_scope_id,
                    qual_prefix=qual_prefix,
                    enclosing_class=enclosing_class,
                    module_name=module_name,
                    filename=filename,
                    is_stub=is_stub,
                    scope=scope,
                    source_lines=source_lines,
                    comments_by_line=comments_by_line,
                    seen_quals=seen_quals,
                    out=out,
                )
        elif isinstance(stmt, ast.Match):
            for case in stmt.cases:
                _collect_functions(
                    body=case.body,
                    parent_scope_id=parent_scope_id,
                    qual_prefix=qual_prefix,
                    enclosing_class=enclosing_class,
                    module_name=module_name,
                    filename=filename,
                    is_stub=is_stub,
                    scope=scope,
                    source_lines=source_lines,
                    comments_by_line=comments_by_line,
                    seen_quals=seen_quals,
                    out=out,
                )


def _find_rebind_location(
    fn: ParsedFunction,
    scope: ModuleScope,
) -> tuple[bool, SourceLocation | None]:
    """Return ``(is_rebound, rebind_location)`` when ``fn`` or an enclosing class is rebound/mutated."""
    mod_scope = scope.module_scope()
    if fn.enclosing_class is None:
        recs = mod_scope.bindings.get(fn.name, ())
        non_def = [r for r in recs if r.kind is not BindingKind.DEF]
        if non_def:
            return (True, non_def[0].location)
        if fn.name in scope.mutated_globals:
            other_defs = [r for r in recs if r.location != fn.location]
            return (True, other_defs[0].location if other_defs else None)
        return (False, None)

    fn_sc = scope.scopes.get(id(fn.node))
    cls_sid = fn_sc.parent_id if fn_sc is not None else scope.class_scope_ids.get(fn.enclosing_class)
    if cls_sid is not None and cls_sid in scope.scopes:
        cls_recs = scope.scopes[cls_sid].bindings.get(fn.name, ())
        non_def = [r for r in cls_recs if r.kind is not BindingKind.DEF]
        if non_def:
            return (True, non_def[0].location)
    if (fn.enclosing_class, fn.name) in scope.mutated_class_attr_locs:
        return (True, scope.mutated_class_attr_locs[(fn.enclosing_class, fn.name)])

    cur_sid = cls_sid
    while cur_sid is not None and cur_sid in scope.scopes:
        cur_sc = scope.scopes[cur_sid]
        if cur_sc.scope_type == "class":
            bind_sid = cur_sc.parent_id
            while bind_sid is not None and scope.scopes[bind_sid].scope_type == "type_params":
                bind_sid = scope.scopes[bind_sid].parent_id
            if bind_sid is not None:
                bind_sc = scope.scopes[bind_sid]
                cls_name = cur_sc.name
                cls_recs = bind_sc.bindings.get(cls_name, ())
                non_cls = [r for r in cls_recs if r.kind is not BindingKind.CLASS]
                if non_cls:
                    return (True, non_cls[0].location)
                if len(cls_recs) > 1:
                    return (True, cls_recs[1].location)
                if bind_sc.scope_type == "module" and cls_name in scope.mutated_globals:
                    return (True, cls_recs[-1].location if cls_recs else None)
                if (
                    bind_sc.scope_type == "class"
                    and bind_sc.qualname
                    and (bind_sc.qualname, cls_name) in scope.mutated_class_attr_locs
                ):
                    return (True, scope.mutated_class_attr_locs[(bind_sc.qualname, cls_name)])
            cur_sid = bind_sid
        else:
            cur_sid = cur_sc.parent_id
    return (False, None)


def _mark_duplicate_and_rebound_functions(
    functions: list[ParsedFunction],
    seen_quals: Mapping[str, int],
    scope: ModuleScope,
) -> list[ParsedFunction]:
    """Mark every duplicate definition and every rebound/mutated function or method."""
    rebuilt: list[ParsedFunction] = []
    for fn in functions:
        is_dup = seen_quals.get(fn.qualname, 0) > 1
        is_rebound, rebind_loc = _find_rebind_location(fn, scope)
        if (
            is_dup != fn.is_duplicate_def
            or is_rebound != fn.is_rebound_def
            or rebind_loc != fn.rebind_location
        ):
            fn = replace(
                fn,
                is_duplicate_def=is_dup,
                is_rebound_def=is_rebound,
                rebind_location=rebind_loc,
            )
        rebuilt.append(fn)
    return rebuilt


def _collect_guarantees_star_import_diags(
    scope: ModuleScope,
    module_diags: list[ParseDiagnostic],
) -> None:
    """Emit module diagnostics for ``from guarantees[.decorators] import *`` in any scope."""
    for sc in scope.scopes.values():
        for rec in sc.star_import_records:
            if rec.module in ("guarantees", "guarantees.decorators"):
                module_diags.append(
                    ParseDiagnostic(
                        code=ReasonCode.STAR_IMPORT,
                        message=(
                            f"Star-import `from {rec.module} import *` prevents static "
                            "resolution of guarantee decorators."
                        ),
                        location=rec.location,
                        suggestion=(
                            "Import guarantee decorators explicitly "
                            "(e.g. `from guarantees import no_raise, pure`)."
                        ),
                        function="<module>",
                    )
                )


def _iter_compound_stmt_bodies(stmt: ast.stmt) -> tuple[list[ast.stmt], ...]:
    """Return nested statement lists owned by a compound control-flow statement."""
    if isinstance(stmt, (ast.If, ast.For, ast.AsyncFor, ast.While)):
        return (stmt.body, stmt.orelse)
    if isinstance(stmt, (ast.With, ast.AsyncWith)):
        return (stmt.body,)
    if isinstance(stmt, ast.Try) or (hasattr(ast, "TryStar") and isinstance(stmt, ast.TryStar)):
        return (stmt.body, *(h.body for h in stmt.handlers), stmt.orelse, stmt.finalbody)
    if isinstance(stmt, ast.Match):
        return tuple(case.body for case in stmt.cases)
    return ()


def _collect_nested_decorated_function_diags(
    functions: list[ParsedFunction],
    scope: ModuleScope,
    module_diags: list[ParseDiagnostic],
) -> None:
    """Emit diagnostics for guarantee-decorated functions nested inside function bodies."""

    def _walk_body(stmts: list[ast.stmt], cur_scope_id: int, qual_prefix: str) -> None:
        for stmt in stmts:
            if isinstance(stmt, ast.ClassDef):
                next_sid = id(stmt) if id(stmt) in scope.scopes else cur_scope_id
                _walk_body(stmt.body, next_sid, f"{qual_prefix}{stmt.name}.")
            elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                nested_qual = f"{qual_prefix}{stmt.name}"
                for dec in stmt.decorator_list:
                    resolved = scope.resolve_decorator(dec, cur_scope_id)
                    if resolved is not None and (resolved.kind is not None or resolved.is_shadowed):
                        module_diags.append(
                            ParseDiagnostic(
                                code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                                message=(
                                    f"Guarantee decorator `@{resolved.name}` on nested function "
                                    f"`{nested_qual}` cannot be statically verified."
                                ),
                                location=resolved.location,
                                suggestion=(
                                    f"Move `{nested_qual}` to module scope or a top-level class "
                                    "so the static analyzer can verify it."
                                ),
                                function=nested_qual,
                            )
                        )
                next_sid = id(stmt) if id(stmt) in scope.scopes else cur_scope_id
                _walk_body(stmt.body, next_sid, f"{nested_qual}.<locals>.")
            else:
                for sub_body in _iter_compound_stmt_bodies(stmt):
                    _walk_body(sub_body, cur_scope_id, qual_prefix)

    for fn in functions:
        fn_sid = id(fn.node) if id(fn.node) in scope.scopes else scope.module_scope_id
        _walk_body(fn.node.body, fn_sid, f"{fn.qualname}.<locals>.")


def _collect_class_decorator_diags(
    tree: ast.Module,
    scope: ModuleScope,
    module_diags: list[ParseDiagnostic],
) -> None:
    """Emit INVALID_SPEC diagnostics for guarantee decorators applied directly to classes."""

    def _visit(node: ast.AST, cur_scope_id: int, qual_prefix: str) -> None:
        if isinstance(node, ast.ClassDef):
            cls_qual = f"{qual_prefix}{node.name}"
            for dec in node.decorator_list:
                resolved = scope.resolve_decorator(dec, cur_scope_id)
                if resolved is not None and resolved.kind is not None:
                    module_diags.append(
                        ParseDiagnostic(
                            code=ReasonCode.INVALID_SPEC,
                            message=(
                                f"Guarantee decorator `@{resolved.name}` cannot decorate class "
                                f"`{cls_qual}`; guarantees decorate functions or methods."
                            ),
                            location=resolved.location,
                            suggestion=f"Move `@{resolved.name}` onto individual methods of `{cls_qual}`.",
                            function=cls_qual,
                        )
                    )
            cls_sid = id(node) if id(node) in scope.scopes else cur_scope_id
            for stmt in node.body:
                _visit(stmt, cls_sid, f"{cls_qual}.")
            return
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            fn_qual = f"{qual_prefix}{node.name}"
            fn_sid = id(node) if id(node) in scope.scopes else cur_scope_id
            for stmt in node.body:
                _visit(stmt, fn_sid, f"{fn_qual}.<locals>.")
            return
        for child in ast.iter_child_nodes(node):
            _visit(child, cur_scope_id, qual_prefix)

    _visit(tree, id(tree), "")


def _collect_call_form_guarantee_diags(
    tree: ast.Module,
    scope: ModuleScope,
    module_diags: list[ParseDiagnostic],
) -> None:
    """Emit diagnostics for guarantee decorators invoked in call form outside ``@decorator`` syntax."""
    decorator_root_ids: set[int] = {
        id(dec)
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
        for dec in node.decorator_list
    }

    def _visit(node: ast.AST, cur_scope_id: int, enclosing_qual: str, qual_prefix: str) -> None:
        if isinstance(node, ast.ClassDef):
            for dec in node.decorator_list:
                _visit(dec, cur_scope_id, enclosing_qual, qual_prefix)
            for base in node.bases:
                _visit(base, cur_scope_id, enclosing_qual, qual_prefix)
            for kw in node.keywords:
                _visit(kw.value, cur_scope_id, enclosing_qual, qual_prefix)
            cls_qual = f"{qual_prefix}{node.name}"
            cls_sid = id(node) if id(node) in scope.scopes else cur_scope_id
            for stmt in node.body:
                _visit(stmt, cls_sid, cls_qual, f"{cls_qual}.")
            return

        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for dec in node.decorator_list:
                _visit(dec, cur_scope_id, enclosing_qual, qual_prefix)
            for arg in (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs):
                if arg.annotation is not None:
                    _visit(arg.annotation, cur_scope_id, enclosing_qual, qual_prefix)
            if node.args.vararg is not None and node.args.vararg.annotation is not None:
                _visit(node.args.vararg.annotation, cur_scope_id, enclosing_qual, qual_prefix)
            if node.args.kwarg is not None and node.args.kwarg.annotation is not None:
                _visit(node.args.kwarg.annotation, cur_scope_id, enclosing_qual, qual_prefix)
            for default in node.args.defaults:
                _visit(default, cur_scope_id, enclosing_qual, qual_prefix)
            for kw_default in node.args.kw_defaults:
                if kw_default is not None:
                    _visit(kw_default, cur_scope_id, enclosing_qual, qual_prefix)
            if node.returns is not None:
                _visit(node.returns, cur_scope_id, enclosing_qual, qual_prefix)
            fn_qual = f"{qual_prefix}{node.name}"
            fn_sid = id(node) if id(node) in scope.scopes else cur_scope_id
            for stmt in node.body:
                _visit(stmt, fn_sid, fn_qual, f"{fn_qual}.<locals>.")
            return

        if isinstance(node, ast.Lambda):
            for default in node.args.defaults:
                _visit(default, cur_scope_id, enclosing_qual, qual_prefix)
            for kw_default in node.args.kw_defaults:
                if kw_default is not None:
                    _visit(kw_default, cur_scope_id, enclosing_qual, qual_prefix)
            lam_sid = id(node) if id(node) in scope.scopes else cur_scope_id
            _visit(node.body, lam_sid, enclosing_qual, qual_prefix)
            return

        if isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            comp_sid = id(node) if id(node) in scope.scopes else cur_scope_id
            for gi, gen in enumerate(node.generators):
                _visit(gen.iter, cur_scope_id if gi == 0 else comp_sid, enclosing_qual, qual_prefix)
                _visit(gen.target, comp_sid, enclosing_qual, qual_prefix)
                for cond in gen.ifs:
                    _visit(cond, comp_sid, enclosing_qual, qual_prefix)
            if isinstance(node, ast.DictComp):
                _visit(node.key, comp_sid, enclosing_qual, qual_prefix)
                _visit(node.value, comp_sid, enclosing_qual, qual_prefix)
            else:
                _visit(node.elt, comp_sid, enclosing_qual, qual_prefix)
            return

        if isinstance(node, ast.Call) and id(node) not in decorator_root_ids:
            resolved = scope.resolve_decorator(node, cur_scope_id)
            if resolved is not None and resolved.kind is not None:
                call_label = ast.unparse(node.func)
                module_diags.append(
                    ParseDiagnostic(
                        code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                        message=(
                            f"Call-form guarantee decorator `{call_label}(...)` "
                            "cannot be statically verified."
                        ),
                        location=resolved.location,
                        suggestion=(
                            f"Apply `@{resolved.name}` directly with `@decorator` syntax "
                            "on a top-level function or method."
                        ),
                        function=enclosing_qual,
                    )
                )

        for child in ast.iter_child_nodes(node):
            _visit(child, cur_scope_id, enclosing_qual, qual_prefix)

    _visit(tree, id(tree), "<module>", "")


def _stub_bare_decorator_kind(dec: ast.expr) -> GuaranteeKind | None:
    target = dec.func if isinstance(dec, ast.Call) else dec
    if isinstance(target, ast.Name):
        try:
            return GuaranteeKind(target.id)
        except ValueError:
            return None
    return None


def _check_decorator_conflicts(
    guarantees: list[ParsedGuarantee],
    qualname: str,
    diags: list[ParseDiagnostic],
) -> None:
    has_input_dist = any(g.kind is GuaranteeKind.INPUT_DIST for g in guarantees)
    seen_dist_params: set[str] = set()
    kinds_present = {g.kind for g in guarantees}
    for g in guarantees:
        if g.kind is GuaranteeKind.PERCENTILE_COMPLEXITY and g.dist_ast is not None and has_input_dist:
            diags.append(
                ParseDiagnostic(
                    code=ReasonCode.INVALID_SPEC,
                    message=(
                        "Conflicting distributions: both @percentile_complexity(..., dist=...) "
                        "and @input_dist are present."
                    ),
                    location=g.location,
                    suggestion="Specify the input distribution in either @input_dist or dist=..., not both.",
                    function=qualname,
                )
            )
        if g.kind is GuaranteeKind.INPUT_DIST:
            for pname, _ in g.input_dist_asts:
                if pname in seen_dist_params:
                    diags.append(
                        ParseDiagnostic(
                            code=ReasonCode.INVALID_SPEC,
                            message=f"Duplicate @input_dist specification for parameter `{pname}`.",
                            location=g.location,
                            suggestion="Specify each parameter's distribution once.",
                            function=qualname,
                        )
                    )
                seen_dist_params.add(pname)
    for left, right in _CONFLICTING_EFFECT_PAIRS:
        if left in kinds_present and right in kinds_present:
            first_loc = next(g.location for g in guarantees if g.kind in (left, right))
            diags.append(
                ParseDiagnostic(
                    code=ReasonCode.INVALID_SPEC,
                    message=f"Contradictory guarantees @{left.value} and @{right.value} cannot be combined.",
                    location=first_loc,
                    suggestion=f"Remove either @{left.value} or @{right.value}.",
                    function=qualname,
                )
            )
    # Check contradictory stacked @returns bounds.
    lows: list[tuple[int | float, bool, SourceLocation]] = []
    highs: list[tuple[int | float, bool, SourceLocation]] = []
    for g in guarantees:
        if g.kind is GuaranteeKind.RETURNS:
            if "gt" in g.returns_bounds:
                lows.append((g.returns_bounds["gt"], True, g.location))
            if "ge" in g.returns_bounds:
                lows.append((g.returns_bounds["ge"], False, g.location))
            if "lt" in g.returns_bounds:
                highs.append((g.returns_bounds["lt"], True, g.location))
            if "le" in g.returns_bounds:
                highs.append((g.returns_bounds["le"], False, g.location))
    for lo, lo_strict, loc in lows:
        for hi, hi_strict, _ in highs:
            if lo > hi or (lo == hi and (lo_strict or hi_strict)):
                diags.append(
                    ParseDiagnostic(
                        code=ReasonCode.INVALID_SPEC,
                        message=f"Unsatisfiable @returns numeric bounds: lower={lo!r} vs upper={hi!r}.",
                        location=loc,
                        suggestion="Ensure lower return bounds are consistent with upper return bounds.",
                        function=qualname,
                    )
                )
                return


def _check_ensures_reserved_result_param(
    stmt: ast.FunctionDef | ast.AsyncFunctionDef,
    guarantees: list[ParsedGuarantee],
    qualname: str,
    diags: list[ParseDiagnostic],
) -> None:
    """Reject ``@ensures`` on functions defining a parameter named ``result``."""
    first_ensures = next((g for g in guarantees if g.kind is GuaranteeKind.ENSURES), None)
    if first_ensures is None:
        return
    all_params = (*stmt.args.posonlyargs, *stmt.args.args, *stmt.args.kwonlyargs)
    if any(param.arg == "result" for param in all_params):
        diags.append(
            ParseDiagnostic(
                code=ReasonCode.INVALID_SPEC,
                message=(
                    "@ensures cannot decorate a function with a parameter named 'result' "
                    "because 'result' is reserved for the return value."
                ),
                location=first_ensures.location,
                suggestion=(
                    "Rename the 'result' parameter so it does not collide with the "
                    "@ensures return value binding."
                ),
                function=qualname,
            )
        )


def _leading_standalone_annotations(
    header_line: int,
    source_lines: tuple[str, ...],
    comments_by_line: dict[int, AnnotationComment],
    claimed: set[int],
    *,
    stop_line: int = 1,
) -> list[AnnotationComment]:
    """Walk upward from ``header_line - 1`` over contiguous standalone comment lines only."""
    collected: list[AnnotationComment] = []
    line = header_line - 1
    while line >= stop_line:
        text = source_lines[line - 1].strip() if 1 <= line <= len(source_lines) else ""
        if not text:
            break  # Do not attach annotations separated by blank lines.
        if not text.startswith("#"):
            break  # Never steal trailing inline comments from preceding statements.
        c = comments_by_line.get(line)
        if c is not None and c.is_standalone and line not in claimed:
            collected.append(c)
        line -= 1
    collected.reverse()
    return collected


def _align_loop_annotations(
    fn: ast.FunctionDef | ast.AsyncFunctionDef,
    source_lines: tuple[str, ...],
    comments_by_line: dict[int, AnnotationComment],
    claimed: set[int],
) -> dict[int, LoopAnnotations]:
    """Attach each loop comment token to at most one loop, innermost first."""
    loops: list[tuple[int, ast.While | ast.For | ast.AsyncFor]] = []

    def _gather(stmts: list[ast.stmt], depth: int) -> None:
        for s in stmts:
            if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            if isinstance(s, (ast.While, ast.For, ast.AsyncFor)):
                loops.append((depth, s))
                _gather(s.body, depth + 1)
                _gather(s.orelse, depth + 1)
            elif isinstance(s, ast.If):
                _gather(s.body, depth)
                _gather(s.orelse, depth)
            elif isinstance(s, (ast.With, ast.AsyncWith)):
                _gather(s.body, depth)
            elif isinstance(s, ast.Try) or (hasattr(ast, "TryStar") and isinstance(s, ast.TryStar)):
                _gather(s.body, depth)
                for h in s.handlers:
                    _gather(h.body, depth)
                _gather(s.orelse, depth)
                _gather(s.finalbody, depth)
            elif isinstance(s, ast.Match):
                for case in s.cases:
                    _gather(case.body, depth)

    _gather(fn.body, 0)
    # Process innermost loops first so an inner loop's leading comments are claimed before the outer loop scans.
    loops.sort(key=lambda item: (-item[0], item[1].lineno))

    result: dict[int, LoopAnnotations] = {}
    for _, node in loops:
        found: list[AnnotationComment] = []
        # 1. Standalone comments immediately above the loop header
        for c in _leading_standalone_annotations(node.lineno, source_lines, comments_by_line, claimed):
            found.append(c)
            claimed.add(c.location.line)
        # 2. Inline comment directly on the loop header line (including single-line loops!)
        hdr_c = comments_by_line.get(node.lineno)
        if hdr_c is not None and node.lineno not in claimed:
            found.append(hdr_c)
            claimed.add(node.lineno)
        # 3. Standalone comments directly inside the loop header before first body statement
        if node.body:
            first_body_line = node.body[0].lineno
            for ln in range(node.lineno + 1, first_body_line):
                c = comments_by_line.get(ln)
                if c is not None and c.is_standalone and ln not in claimed:
                    found.append(c)
                    claimed.add(ln)
        decreases = tuple(c for c in found if c.kind == "decreases")
        invariants = tuple(c for c in found if c.kind == "invariant")
        if decreases or invariants:
            result[id(node)] = LoopAnnotations(decreases=decreases, invariants=invariants)
    return result


def _align_function_decreases(
    fn: ast.FunctionDef | ast.AsyncFunctionDef,
    source_lines: tuple[str, ...],
    comments_by_line: dict[int, AnnotationComment],
    claimed: set[int],
) -> tuple[AnnotationComment, ...]:
    """Attach function-level ``# decreases:`` comments (above decorators, between decorators & def, on def, or inside header)."""
    found: list[AnnotationComment] = []
    top_line = fn.decorator_list[0].lineno if fn.decorator_list else fn.lineno
    for c in _leading_standalone_annotations(top_line, source_lines, comments_by_line, claimed):
        if c.kind == "decreases":
            found.append(c)
            claimed.add(c.location.line)
    # Comments placed between decorators and `def`
    for ln in range(top_line, fn.lineno):
        c = comments_by_line.get(ln)
        if c is not None and c.is_standalone and c.kind == "decreases" and ln not in claimed:
            found.append(c)
            claimed.add(ln)
    # Inline comment directly on the `def` line (even when first stmt is a loop!)
    def_c = comments_by_line.get(fn.lineno)
    if def_c is not None and def_c.kind == "decreases" and fn.lineno not in claimed:
        found.append(def_c)
        claimed.add(fn.lineno)
    # Standalone comments right inside the function body (after optional docstring, before first stmt)
    scan_start = fn.lineno + 1
    first_stmt_idx = 0
    if (
        fn.body
        and isinstance(fn.body[0], ast.Expr)
        and isinstance(fn.body[0].value, ast.Constant)
        and isinstance(fn.body[0].value.value, str)
    ):
        scan_start = (fn.body[0].end_lineno or fn.body[0].lineno) + 1
        first_stmt_idx = 1
    if first_stmt_idx < len(fn.body):
        end_ln = fn.body[first_stmt_idx].lineno
        first_is_loop = isinstance(fn.body[first_stmt_idx], (ast.While, ast.For, ast.AsyncFor))
        if not first_is_loop:
            for ln in range(scan_start, end_ln):
                c = comments_by_line.get(ln)
                if c is not None and c.is_standalone and c.kind == "decreases" and ln not in claimed:
                    found.append(c)
                    claimed.add(ln)
    return tuple(found)


def _is_valid_ident(s: str | None) -> bool:
    return isinstance(s, str) and s.isidentifier() and not keyword.iskeyword(s)


def _is_valid_dotted_ident(s: str | None) -> bool:
    if not isinstance(s, str) or not s:
        return False
    return all(part.isidentifier() and not keyword.iskeyword(part) for part in s.split("."))


def _make_spec_err(loc: SourceLocation, qualname: str, msg: str, suggestion: str) -> tuple[None, ParseDiagnostic]:
    return (
        None,
        ParseDiagnostic(
            code=ReasonCode.INVALID_SPEC,
            message=msg,
            location=loc,
            suggestion=suggestion,
            function=qualname,
        ),
    )


def _validate_call_shape(
    dec: ast.expr,
    kind: GuaranteeKind,
    loc: SourceLocation,
    qualname: str,
    *,
    max_pos: int,
    allowed_kw: frozenset[str] | None,
    require_call: bool = True,
) -> tuple[list[ast.expr], dict[str, ast.expr], ParseDiagnostic | None]:
    is_call = isinstance(dec, ast.Call)
    if require_call and not is_call:
        return (
            [],
            {},
            _make_spec_err(
                loc,
                qualname,
                f"@{kind.value} must be called with arguments, e.g. @{kind.value}(...).",
                f"Pass the required arguments to @{kind.value}(...).",
            )[1],
        )
    if not is_call:
        return ([], {}, None)
    for a in dec.args:
        if isinstance(a, ast.Starred):
            return (
                [],
                {},
                _make_spec_err(
                    loc,
                    qualname,
                    f"@{kind.value} does not allow dynamic `*args` unpacking.",
                    "Pass explicit static arguments.",
                )[1],
            )
    kwargs: dict[str, ast.expr] = {}
    for kw in dec.keywords:
        if kw.arg is None:
            return (
                [],
                {},
                _make_spec_err(
                    loc,
                    qualname,
                    f"@{kind.value} does not allow dynamic `**kwargs` unpacking.",
                    "Pass explicit static keyword arguments.",
                )[1],
            )
        if allowed_kw is not None and kw.arg not in allowed_kw:
            return (
                [],
                {},
                _make_spec_err(
                    loc,
                    qualname,
                    f"@{kind.value} received unexpected keyword argument `{kw.arg}`.",
                    f"Allowed keyword arguments: {', '.join(sorted(allowed_kw)) or '(none)'}.",
                )[1],
            )
        kwargs[kw.arg] = kw.value
    if len(dec.args) > max_pos:
        return (
            [],
            {},
            _make_spec_err(
                loc,
                qualname,
                f"@{kind.value} accepts at most {max_pos} positional argument(s), got {len(dec.args)}.",
                f"Check the @{kind.value} decorator signature.",
            )[1],
        )
    return (list(dec.args), kwargs, None)


def _extract_returns(
    dec: ast.expr, loc: SourceLocation, qualname: str
) -> tuple[ParsedGuarantee | None, ParseDiagnostic | None]:
    _, kwargs, err = _validate_call_shape(
        dec,
        GuaranteeKind.RETURNS,
        loc,
        qualname,
        max_pos=0,
        allowed_kw=frozenset({"type", "lt", "le", "gt", "ge", "in_set"}),
    )
    if err is not None:
        return (None, err)
    type_ast = kwargs.get("type")
    bounds: dict[str, int | float] = {}
    for bname in ("lt", "le", "gt", "ge"):
        bnode = kwargs.get(bname)
        if bnode is not None:
            val = eval_numeric_literal(bnode)
            if val is None or (isinstance(val, float) and math.isnan(val)):
                return _make_spec_err(
                    loc, qualname, f"@returns {bname}= must be a non-NaN numeric literal.", f"Pass a constant int or float for {bname}=."
                )
            if (bname == "gt" and val == float("inf")) or (bname == "lt" and val == float("-inf")):
                return _make_spec_err(
                    loc, qualname, f"@returns {bname}={val!r} is unsatisfiable.", "Pass a satisfiable numeric bound."
                )
            bounds[bname] = val
    in_set_node = kwargs.get("in_set")
    in_set_elts: tuple[ast.expr, ...] | None = None
    if in_set_node is not None:
        if not isinstance(in_set_node, (ast.Set, ast.List, ast.Tuple)):
            return _make_spec_err(
                loc, qualname, "@returns in_set= must be a literal set, tuple, or list.", "Use e.g. @returns(in_set={-1, 0, 1})."
            )
        if not in_set_node.elts:
            return _make_spec_err(
                loc, qualname, "@returns in_set= cannot be empty.", "Supply at least one allowed return value."
            )
        for elt in in_set_node.elts:
            if isinstance(elt, ast.Starred):
                return _make_spec_err(
                    loc, qualname, "@returns in_set= cannot use `*` unpacking.", "List allowed values explicitly."
                )
        in_set_elts = tuple(in_set_node.elts)
    if type_ast is None and not bounds and in_set_elts is None:
        return _make_spec_err(
            loc,
            qualname,
            "@returns requires at least one constraint (type, lt, le, gt, ge, or in_set).",
            "Use e.g. @returns(type=int, ge=0).",
        )
    return (
        ParsedGuarantee(
            kind=GuaranteeKind.RETURNS,
            location=loc,
            node=dec,
            returns_type_ast=type_ast,
            returns_bounds=bounds,
            returns_in_set=in_set_elts,
        ),
        None,
    )


def _extract_percentile(
    dec: ast.expr,
    loc: SourceLocation,
    qualname: str,
    *,
    scope: ModuleScope,
    scope_id: int,
    is_stub: bool,
) -> tuple[ParsedGuarantee | None, ParseDiagnostic | None]:
    args, kwargs, err = _validate_call_shape(
        dec,
        GuaranteeKind.PERCENTILE_COMPLEXITY,
        loc,
        qualname,
        max_pos=3,
        allowed_kw=frozenset({"percentile", "bound", "dist", "alpha", "beta", "delta", "max_samples", "seed"}),
    )
    if err is not None:
        return (None, err)
    p_node = args[0] if len(args) >= 1 else kwargs.get("percentile")
    b_node = args[1] if len(args) >= 2 else kwargs.get("bound")
    d_node = args[2] if len(args) >= 3 else kwargs.get("dist")
    if (len(args) >= 1 and "percentile" in kwargs) or (len(args) >= 2 and "bound" in kwargs) or (len(args) >= 3 and "dist" in kwargs):
        return _make_spec_err(loc, qualname, "@percentile_complexity got duplicate positional and keyword argument.", "Pass each argument once.")
    p_val = eval_numeric_literal(p_node) if p_node is not None else None
    try:
        p_float = float(p_val) if p_val is not None else float("nan")
    except OverflowError:
        p_float = float("nan")
    if p_val is None or not math.isfinite(p_float) or not (0.0 < p_float <= 1.0):
        return _make_spec_err(
            loc,
            qualname,
            "@percentile_complexity percentile must be a finite literal in (0, 1].",
            'Use e.g. @percentile_complexity(0.95, O("n"), dist=...).',
        )
    bound = _parse_bigo_ast(b_node, scope=scope, scope_id=scope_id, is_stub=is_stub)
    if bound is None:
        return _make_spec_err(
            loc, qualname, "@percentile_complexity bound must be O('<expr>').", 'Use e.g. O("1") or O("n").'
        )
    sprt_params: dict[str, int | float] = {}
    for key in ("alpha", "beta", "delta"):
        if key in kwargs:
            num = eval_numeric_literal(kwargs[key])
            try:
                fv = float(num) if num is not None else float("nan")
            except OverflowError:
                fv = float("nan")
            if num is None or not math.isfinite(fv) or not (0.0 < fv < 1.0):
                return _make_spec_err(
                    loc,
                    qualname,
                    f"@percentile_complexity {key}= must be a finite literal in (0, 1).",
                    f"Pass a valid float for {key}=, e.g. 0.01.",
                )
            sprt_params[key] = fv
    eff_alpha = float(sprt_params.get("alpha", 0.01))
    eff_beta = float(sprt_params.get("beta", 0.01))
    if eff_alpha + eff_beta >= 1.0:
        return _make_spec_err(
            loc,
            qualname,
            "@percentile_complexity requires alpha + beta < 1.0.",
            "Lower alpha and/or beta so thresholds remain ordered.",
        )
    if "max_samples" in kwargs:
        ms = eval_numeric_literal(kwargs["max_samples"])
        if not isinstance(ms, int) or isinstance(ms, bool) or ms < 1:
            return _make_spec_err(
                loc, qualname, "@percentile_complexity max_samples= must be a positive int literal.", "Use e.g. max_samples=10000."
            )
        sprt_params["max_samples"] = ms
    if "seed" in kwargs:
        sd = eval_numeric_literal(kwargs["seed"])
        if not isinstance(sd, int) or isinstance(sd, bool):
            return _make_spec_err(
                loc, qualname, "@percentile_complexity seed= must be an int literal.", "Use e.g. seed=0."
            )
        sprt_params["seed"] = sd
    return (
        ParsedGuarantee(
            kind=GuaranteeKind.PERCENTILE_COMPLEXITY,
            location=loc,
            node=dec,
            percentile=p_float,
            complexity_bound=bound,
            dist_ast=d_node,
            sprt_params=sprt_params,
        ),
        None,
    )


def _extract_guarantee(
    kind: GuaranteeKind,
    dec: ast.expr,
    filename: str,
    qualname: str,
    *,
    scope: ModuleScope,
    scope_id: int,
    is_stub: bool = False,
) -> tuple[ParsedGuarantee | None, ParseDiagnostic | None]:
    loc = SourceLocation.from_node(filename, dec)

    if kind in _ZERO_ARG_KINDS:
        if isinstance(dec, ast.Call):
            return _make_spec_err(
                loc,
                qualname,
                f"@{kind.value} does not take arguments; write `@{kind.value}` without parentheses.",
                f"Replace `@{kind.value}(...)` with `@{kind.value}`.",
            )
        return (ParsedGuarantee(kind=kind, location=loc, node=dec), None)

    if kind in (GuaranteeKind.REQUIRES, GuaranteeKind.ENSURES):
        args, kwargs, err = _validate_call_shape(
            dec, kind, loc, qualname, max_pos=1, allowed_kw=frozenset({"predicate"})
        )
        if err is not None:
            return (None, err)
        if args and "predicate" in kwargs:
            return _make_spec_err(loc, qualname, f"@{kind.value} received duplicate predicate.", "Pass predicate once.")
        pred = args[0] if args else kwargs.get("predicate")
        if isinstance(pred, ast.Lambda):
            return (ParsedGuarantee(kind=kind, location=loc, node=dec, predicate_ast=pred), None)
        if isinstance(pred, ast.Name):
            return (ParsedGuarantee(kind=kind, location=loc, node=dec, predicate_name=pred.id), None)
        return _make_spec_err(
            loc, qualname, f"@{kind.value} requires a lambda predicate or function name.", f"Use e.g. @{kind.value}(lambda x: x >= 0)."
        )

    if kind is GuaranteeKind.RETURNS:
        return _extract_returns(dec, loc, qualname)

    if kind is GuaranteeKind.NO_RAISE:
        _, kwargs, err = _validate_call_shape(
            dec, kind, loc, qualname, max_pos=0, allowed_kw=frozenset({"allowed"}), require_call=False
        )
        if err is not None:
            return (None, err)
        allowed_node = kwargs.get("allowed")
        allowed: list[str] = []
        if allowed_node is not None:
            if not isinstance(allowed_node, ast.Tuple):
                return _make_spec_err(
                    loc, qualname, "@no_raise allowed= must be a tuple of exception classes.", "Use e.g. @no_raise(allowed=(ValueError,))."
                )
            for elt in allowed_node.elts:
                name = _expr_dotted_name(elt)
                if name is None:
                    return _make_spec_err(
                        loc, qualname, "@no_raise allowed= entries must be exception class names.", "Pass exception class names directly."
                    )
                if not is_stub:
                    ref = scope.resolve_call(elt, scope_id)
                    if ref.canonical is not None:
                        if ref.kind == "builtin" and ref.canonical.startswith("builtins."):
                            name = ref.canonical[len("builtins."):]
                        elif ref.kind == "import":
                            name = ref.canonical
                allowed.append(name)
        return (ParsedGuarantee(kind=kind, location=loc, node=dec, allowed_exceptions=tuple(allowed)), None)

    if kind is GuaranteeKind.COMPLEXITY:
        args, kwargs, err = _validate_call_shape(
            dec, kind, loc, qualname, max_pos=1, allowed_kw=frozenset({"bound"})
        )
        if err is not None:
            return (None, err)
        if args and "bound" in kwargs:
            return _make_spec_err(loc, qualname, "@complexity received duplicate bound.", "Pass bound once.")
        bnode = args[0] if args else kwargs.get("bound")
        bound = _parse_bigo_ast(bnode, scope=scope, scope_id=scope_id, is_stub=is_stub)
        if bound is None:
            return _make_spec_err(
                loc, qualname, "@complexity expects O('<expr>') with a string literal.", 'Use e.g. @complexity(O("n log n")).'
            )
        return (ParsedGuarantee(kind=kind, location=loc, node=dec, complexity_bound=bound), None)

    if kind is GuaranteeKind.PERCENTILE_COMPLEXITY:
        return _extract_percentile(dec, loc, qualname, scope=scope, scope_id=scope_id, is_stub=is_stub)

    if kind is GuaranteeKind.INPUT_DIST:
        _, kwargs, err = _validate_call_shape(dec, kind, loc, qualname, max_pos=0, allowed_kw=None)
        if err is not None:
            return (None, err)
        if not kwargs:
            return _make_spec_err(
                loc, qualname, "@input_dist requires keyword parameter distributions.", "Use e.g. @input_dist(x=DiscreteUniform(0, 99))."
            )
        for k in kwargs:
            if not _is_valid_ident(k):
                return _make_spec_err(
                    loc, qualname, f"@input_dist parameter name `{k}` is not a valid identifier.", "Use valid parameter names."
                )
        return (ParsedGuarantee(kind=kind, location=loc, node=dec, input_dist_asts=tuple(kwargs.items())), None)

    if kind is GuaranteeKind.MAX_MEMORY:
        _, kwargs, err = _validate_call_shape(
            dec, kind, loc, qualname, max_pos=0, allowed_kw=frozenset({"bytes"})
        )
        if err is not None:
            return (None, err)
        bnode = kwargs.get("bytes")
        if bnode is None:
            return _make_spec_err(
                loc, qualname, "@max_memory requires keyword argument bytes=<int or lambda>.", "Use e.g. @max_memory(bytes=1024)."
            )
        num = eval_numeric_literal(bnode)
        if isinstance(num, int) and not isinstance(num, bool) and num >= 0:
            return (ParsedGuarantee(kind=kind, location=loc, node=dec, memory_bytes=num), None)
        if isinstance(bnode, ast.Lambda):
            return (ParsedGuarantee(kind=kind, location=loc, node=dec, memory_callable_ast=bnode), None)
        return _make_spec_err(
            loc, qualname, "@max_memory bytes= must be a non-negative integer literal or lambda.", "Use e.g. @max_memory(bytes=1024)."
        )

    if kind is GuaranteeKind.THREAD_SAFE:
        _, kwargs, err = _validate_call_shape(
            dec, kind, loc, qualname, max_pos=0, allowed_kw=frozenset({"locks", "lock_order"}), require_call=False
        )
        if err is not None:
            return (None, err)
        locks = _eval_str_seq(kwargs["locks"]) if "locks" in kwargs else ()
        order = _eval_str_seq(kwargs["lock_order"]) if "lock_order" in kwargs else ()
        if locks is None or order is None:
            return _make_spec_err(
                loc, qualname, "@thread_safe locks/lock_order must be lists or tuples of string literals.", 'Use e.g. @thread_safe(lock_order=("lock_a", "lock_b")).'
            )
        if any(not _is_valid_dotted_ident(s) for s in (*locks, *order)):
            return _make_spec_err(
                loc, qualname, "@thread_safe lock names must be valid dotted Python identifiers.", 'Use e.g. locks=("LOCK",) or locks=("self.lock",).'
            )
        if len(set(order)) != len(order):
            return _make_spec_err(
                loc, qualname, "@thread_safe lock_order contains duplicate entries (cyclic order).", "List each lock at most once in lock_order."
            )
        return (ParsedGuarantee(kind=kind, location=loc, node=dec, locks=locks, lock_order=order), None)

    if kind in (GuaranteeKind.NO_LEAK, GuaranteeKind.CONSTANT_TIME):
        args, kwargs, err = _validate_call_shape(
            dec, kind, loc, qualname, max_pos=1, allowed_kw=frozenset({"secret_args"})
        )
        if err is not None:
            return (None, err)
        if args and "secret_args" in kwargs:
            return _make_spec_err(loc, qualname, f"@{kind.value} got duplicate secret_args.", "Pass secret_args once.")
        snode = args[0] if args else kwargs.get("secret_args")
        sargs = _eval_str_seq(snode)
        if not sargs or any(not _is_valid_ident(s) for s in sargs):
            return _make_spec_err(
                loc, qualname, f"@{kind.value} requires a non-empty list/tuple of valid identifier strings.", f'Use e.g. @{kind.value}(["token"]).'
            )
        return (ParsedGuarantee(kind=kind, location=loc, node=dec, secret_args=tuple(dict.fromkeys(sargs))), None)

    if kind is GuaranteeKind.SANITIZED:
        args, kwargs, err = _validate_call_shape(
            dec, kind, loc, qualname, max_pos=2, allowed_kw=frozenset({"arg", "sink"})
        )
        if err is not None:
            return (None, err)
        if (len(args) >= 1 and "arg" in kwargs) or (len(args) >= 2 and "sink" in kwargs):
            return _make_spec_err(loc, qualname, "@sanitized got duplicate arg or sink.", "Pass each argument once.")
        arg_s = _eval_str_lit(args[0] if len(args) >= 1 else kwargs.get("arg"))
        sink_raw = _eval_str_lit(args[1] if len(args) >= 2 else kwargs.get("sink"))
        sink_s = sink_raw.strip() if sink_raw is not None else ""
        if not _is_valid_ident(arg_s) or not sink_s:
            return _make_spec_err(
                loc, qualname, "@sanitized requires valid identifier `arg` and non-empty string `sink`.", 'Use e.g. @sanitized(arg="query", sink="sql").'
            )
        return (ParsedGuarantee(kind=kind, location=loc, node=dec, sanitized_arg=arg_s, sink=sink_s), None)

    if kind is GuaranteeKind.SANITIZER:
        args, kwargs, err = _validate_call_shape(
            dec, kind, loc, qualname, max_pos=1, allowed_kw=frozenset({"sink", "arg"})
        )
        if err is not None:
            return (None, err)
        if args and "sink" in kwargs:
            return _make_spec_err(loc, qualname, "@sanitizer got duplicate sink.", "Pass sink once.")
        sink_raw = _eval_str_lit(args[0] if args else kwargs.get("sink"))
        sink_s = sink_raw.strip() if sink_raw is not None else ""
        if not sink_s:
            return _make_spec_err(
                loc, qualname, "@sanitizer requires a non-empty string literal `sink`.", 'Use e.g. @sanitizer(sink="sql") or @sanitizer("sql").'
            )
        san_arg: str | int | None = None
        if "arg" in kwargs:
            anode = kwargs["arg"]
            if isinstance(anode, ast.Constant) and anode.value is None:
                san_arg = None
            elif isinstance(anode, ast.Constant) and isinstance(anode.value, int) and not isinstance(anode.value, bool) and anode.value >= 0:
                san_arg = anode.value
            elif isinstance(anode, ast.Constant) and _is_valid_ident(anode.value):
                san_arg = anode.value
            else:
                return _make_spec_err(
                    loc, qualname, "@sanitizer arg= must be a valid parameter name or non-negative int literal.", 'Use e.g. @sanitizer("sql", arg="query").'
                )
        return (ParsedGuarantee(kind=kind, location=loc, node=dec, sink=sink_s, sanitizer_arg=san_arg), None)

    if kind is GuaranteeKind.SINK:
        args, kwargs, err = _validate_call_shape(
            dec, kind, loc, qualname, max_pos=1, allowed_kw=frozenset({"sink"})
        )
        if err is not None:
            return (None, err)
        if args and "sink" in kwargs:
            return _make_spec_err(loc, qualname, "@sink got duplicate sink.", "Pass sink once.")
        sink_raw = _eval_str_lit(args[0] if args else kwargs.get("sink"))
        sink_s = sink_raw.strip() if sink_raw is not None else ""
        if not sink_s:
            return _make_spec_err(
                loc, qualname, "@sink requires a non-empty string literal `sink`.", 'Use e.g. @sink("sql") or @sink(sink="sql").'
            )
        return (ParsedGuarantee(kind=kind, location=loc, node=dec, sink=sink_s), None)

    if kind is GuaranteeKind.ROUNDTRIP:
        args, kwargs, err = _validate_call_shape(
            dec, kind, loc, qualname, max_pos=1, allowed_kw=frozenset({"inverse_fn"})
        )
        if err is not None:
            return (None, err)
        if args and "inverse_fn" in kwargs:
            return _make_spec_err(loc, qualname, "@roundtrip got duplicate inverse_fn.", "Pass inverse_fn once.")
        inv_node = args[0] if args else kwargs.get("inverse_fn")
        if inv_node is None:
            return _make_spec_err(loc, qualname, "@roundtrip requires an inverse function reference.", "Use e.g. @roundtrip(decode).")
        return (ParsedGuarantee(kind=kind, location=loc, node=dec, inverse_fn_ast=inv_node), None)

    if kind is GuaranteeKind.PRESERVES_SHAPE:
        _, kwargs, err = _validate_call_shape(
            dec, kind, loc, qualname, max_pos=0, allowed_kw=frozenset({"arg"}), require_call=False
        )
        if err is not None:
            return (None, err)
        arg_node = kwargs.get("arg")
        arg_s: str | None = None
        if arg_node is not None and not (isinstance(arg_node, ast.Constant) and arg_node.value is None):
            arg_s = _eval_str_lit(arg_node)
            if not _is_valid_ident(arg_s):
                return _make_spec_err(
                    loc, qualname, "@preserves_shape arg= must be a valid identifier string literal.", 'Use e.g. @preserves_shape(arg="x").'
                )
        return (ParsedGuarantee(kind=kind, location=loc, node=dec, shape_arg=arg_s), None)

    return (ParsedGuarantee(kind=kind, location=loc, node=dec), None)


def eval_numeric_literal(node: ast.AST) -> int | float | None:
    """Evaluate a literal signed ``int`` or ``float`` AST node (rejecting ``bool``)."""
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool):
            return None
        if isinstance(node.value, (int, float)):
            return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        inner = eval_numeric_literal(node.operand)
        if inner is not None:
            return inner if isinstance(node.op, ast.UAdd) else -inner
    return None


def _eval_str_lit(node: ast.AST | None) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    return None


def _eval_str_seq(node: ast.AST | None) -> tuple[str, ...] | None:
    if not isinstance(node, (ast.List, ast.Tuple)):
        return None
    out: list[str] = []
    for elt in node.elts:
        s = _eval_str_lit(elt)
        if s is None:
            return None
        out.append(s)
    return tuple(out)


def _expr_dotted_name(node: ast.AST) -> str | None:
    chain = extract_attr_chain(node)
    return ".".join(chain) if chain is not None else None


def _parse_bigo_ast(
    node: ast.AST | None,
    *,
    scope: ModuleScope | None = None,
    scope_id: int | None = None,
    is_stub: bool = False,
) -> BigO | None:
    if not isinstance(node, ast.Call):
        return None
    if node.keywords and (len(node.keywords) != 1 or node.keywords[0].arg != "expr" or node.args):
        return None
    if not node.keywords and len(node.args) != 1:
        return None
    if not is_stub and scope is not None and scope_id is not None:
        ref = scope.resolve_call(node.func, scope_id)
        if ref.canonical not in (
            "guarantees.O",
            "guarantees.complexity.O",
            "guarantees.BigO.parse",
            "guarantees.complexity.BigO.parse",
        ):
            return None
    else:
        fn_name = _expr_dotted_name(node.func)
        if fn_name is None or fn_name not in ("O", "BigO.parse", "guarantees.O", "guarantees.BigO.parse"):
            return None
    arg_node = node.args[0] if node.args else node.keywords[0].value
    raw = _eval_str_lit(arg_node)
    if raw is None:
        return None
    try:
        return BigO.parse(raw)
    except InvalidSpecError:
        return None


def extract_shape_from_annotation(
    node: ast.expr | None,
    *,
    scope: ModuleScope | None = None,
    scope_id: int | None = None,
) -> tuple[int | str, ...] | None:
    """Extract symbolic ``Shape(...)`` dims from ``Annotated[T, Shape(...)]`` or ``Shape(...)``."""
    if node is None:
        return None
    if isinstance(node, ast.Subscript):
        if _is_annotated_expr(node.value, scope, scope_id):
            elts = node.slice.elts if isinstance(node.slice, ast.Tuple) else [node.slice]
            for meta in elts[1:]:
                dims = _parse_shape_call(meta, scope, scope_id)
                if dims is not None:
                    return dims
    return _parse_shape_call(node, scope, scope_id)


def _is_annotated_expr(node: ast.expr, scope: ModuleScope | None, scope_id: int | None) -> bool:
    if scope is not None and scope_id is not None:
        ref = scope.resolve_call(node, scope_id)
        return ref.canonical in ("typing.Annotated", "typing_extensions.Annotated")
    base = _expr_dotted_name(node)
    return base in ("Annotated", "typing.Annotated", "typing_extensions.Annotated")


def _parse_shape_call(
    node: ast.AST, scope: ModuleScope | None, scope_id: int | None
) -> tuple[int | str, ...] | None:
    if not isinstance(node, ast.Call) or node.keywords:
        return None
    if scope is not None and scope_id is not None:
        ref = scope.resolve_call(node.func, scope_id)
        if ref.canonical not in ("guarantees.Shape", "guarantees.shapes.Shape"):
            return None
    else:
        fn = _expr_dotted_name(node.func)
        if fn not in ("Shape", "guarantees.Shape", "guarantees.shapes.Shape"):
            return None
    dims: list[int | str] = []
    for arg in node.args:
        if isinstance(arg, ast.Constant) and isinstance(arg.value, int) and not isinstance(arg.value, bool):
            dims.append(arg.value)
        elif isinstance(arg, ast.Constant) and isinstance(arg.value, str):
            dims.append(arg.value.strip())
        else:
            return None
    return tuple(dims)
