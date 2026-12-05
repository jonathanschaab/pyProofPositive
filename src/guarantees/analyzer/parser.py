"""Stage 1 AST parser, tokenize-based loop annotation aligner, and decorator extractor."""

from __future__ import annotations

import ast
import io
import re
import tokenize
from dataclasses import dataclass, field
from pathlib import Path

from guarantees.analyzer.results import ReasonCode, SourceLocation
from guarantees.analyzer.scope import ModuleScope, build_module_scope
from guarantees.complexity import BigO
from guarantees.exceptions import InvalidSpecError
from guarantees.specs import GuaranteeKind

_ANNOTATION_COMMENT_RE = re.compile(r"^#\s*(decreases|invariant)\s*:\s*(.+)$")


@dataclass(frozen=True)
class AnnotationComment:
    """A parsed ``# decreases:`` or ``# invariant:`` annotation extracted from tokens."""

    kind: str  # "decreases" | "invariant"
    raw_expr: str
    expr: ast.expr
    location: SourceLocation


@dataclass(frozen=True)
class LoopAnnotations:
    """Inline loop or recursive-function ranking and invariant annotations."""

    decreases: tuple[AnnotationComment, ...] = ()
    invariants: tuple[AnnotationComment, ...] = ()


@dataclass(frozen=True)
class ParseDiagnostic:
    """Syntax or specification error gathered during Stage 1 parsing."""

    code: ReasonCode
    message: str
    location: SourceLocation
    suggestion: str
    function: str = "<module>"


@dataclass(frozen=True)
class ParsedGuarantee:
    """Statically extracted guarantee decorator attached to a function or stub."""

    kind: GuaranteeKind
    location: SourceLocation
    node: ast.expr
    # Typed extracted payloads (all parsed statically without executing user code)
    predicate_ast: ast.Lambda | None = None
    predicate_name: str | None = None
    returns_type_ast: ast.expr | None = None
    returns_bounds: dict[str, int | float] = field(default_factory=dict)
    returns_in_set: tuple[ast.expr, ...] | None = None
    allowed_exceptions: tuple[str, ...] = ()
    complexity_bound: BigO | None = None
    percentile: float | None = None
    dist_ast: ast.expr | None = None
    input_dist_asts: tuple[tuple[str, ast.expr], ...] = ()
    sprt_params: dict[str, int | float] = field(default_factory=dict)
    memory_bytes: int | None = None
    memory_callable_ast: ast.Lambda | None = None
    locks: tuple[str, ...] = ()
    lock_order: tuple[str, ...] = ()
    secret_args: tuple[str, ...] = ()
    sanitized_arg: str | None = None
    sink: str | None = None
    inverse_fn_ast: ast.expr | None = None
    shape_arg: str | None = None


@dataclass(frozen=True)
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
    loop_annotations: dict[int, LoopAnnotations]  # id(While|For|AsyncFor) -> LoopAnnotations
    fn_decreases: tuple[AnnotationComment, ...]
    diagnostics: tuple[ParseDiagnostic, ...]
    location: SourceLocation

    @property
    def has_guarantees(self) -> bool:
        return bool(self.guarantees)

    @property
    def canonical_name(self) -> str:
        return f"{self.module_name}.{self.qualname}"

    def param_names(self) -> list[str]:
        args = self.node.args
        return [a.arg for a in (*args.posonlyargs, *args.args, *args.kwonlyargs)]

    def get_guarantees(self, kind: GuaranteeKind) -> tuple[ParsedGuarantee, ...]:
        return tuple(g for g in self.guarantees if g.kind is kind)


@dataclass(frozen=True)
class ParsedModule:
    """Immutable Stage 1 output keeping the AST alive for node-ID side-tables."""

    filename: str
    module_name: str
    source: str
    source_lines: tuple[str, ...]
    tree: ast.Module | None
    scope: ModuleScope | None
    functions: tuple[ParsedFunction, ...]
    functions_by_id: dict[int, ParsedFunction]
    functions_by_qualname: dict[str, ParsedFunction]
    diagnostics: tuple[ParseDiagnostic, ...]
    is_stub: bool = False


def parse_file(
    path: Path,
    *,
    module_name: str | None = None,
    is_stub: bool = False,
) -> ParsedModule:
    """Read and parse a Python source file or ``.guarantees.pyi`` stub."""
    resolved = path.resolve()
    text = resolved.read_text(encoding="utf-8")
    mod_name = module_name or _infer_module_name(resolved)
    return parse_source(text, filename=str(resolved), module_name=mod_name, is_stub=is_stub)


def parse_source(
    source: str,
    *,
    filename: str = "<string>",
    module_name: str = "__main__",
    is_stub: bool = False,
) -> ParsedModule:
    """Parse Python source into a :class:`ParsedModule` with aligned comment annotations."""
    lines = tuple(source.splitlines())
    try:
        tree = ast.parse(source, filename=filename)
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
        return ParsedModule(
            filename=filename,
            module_name=module_name,
            source=source,
            source_lines=lines,
            tree=None,
            scope=None,
            functions=(),
            functions_by_id={},
            functions_by_qualname={},
            diagnostics=(diag,),
            is_stub=is_stub,
        )

    scope = build_module_scope(tree, source, filename, module_name)
    comments_by_line, comment_diags = _extract_annotation_comments(source, filename)

    module_diags: list[ParseDiagnostic] = list(comment_diags)
    functions: list[ParsedFunction] = []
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
        out=functions,
    )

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
    )


def _infer_module_name(path: Path) -> str:
    name = path.name
    if name.endswith(".guarantees.pyi"):
        return name[: -len(".guarantees.pyi")]
    return path.stem


def _extract_annotation_comments(
    source: str, filename: str
) -> tuple[dict[int, AnnotationComment], list[ParseDiagnostic]]:
    """Extract ``# decreases:`` and ``# invariant:`` strictly from COMMENT tokens."""
    comments: dict[int, AnnotationComment] = {}
    diagnostics: list[ParseDiagnostic] = []
    reader = io.StringIO(source).readline
    try:
        tokens = tokenize.generate_tokens(reader)
        for tok in tokens:
            if tok.type != tokenize.COMMENT:
                continue
            m = _ANNOTATION_COMMENT_RE.match(tok.string.strip())
            if m is None:
                continue
            kind = m.group(1)
            raw_expr = m.group(2).strip()
            line, col = tok.start
            loc = SourceLocation(file=filename, line=line, col=col)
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
            comments[line] = AnnotationComment(
                kind=kind,
                raw_expr=raw_expr,
                expr=parsed_expr,
                location=loc,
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
    out: list[ParsedFunction],
) -> None:
    for stmt in body:
        if isinstance(stmt, ast.ClassDef):
            prefix = f"{qual_prefix}{stmt.name}."
            _collect_functions(
                body=stmt.body,
                parent_scope_id=id(stmt),
                qual_prefix=prefix,
                enclosing_class=stmt.name,
                module_name=module_name,
                filename=filename,
                is_stub=is_stub,
                scope=scope,
                source_lines=source_lines,
                comments_by_line=comments_by_line,
                out=out,
            )
        elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            qualname = f"{qual_prefix}{stmt.name}"
            diags: list[ParseDiagnostic] = []
            guarantees: list[ParsedGuarantee] = []
            for dec in stmt.decorator_list:
                resolved = scope.resolve_decorator(dec, parent_scope_id)
                if resolved is None:
                    # In .guarantees.pyi stub files allow bare @pure / @io without requiring imports.
                    if is_stub:
                        bare = _stub_bare_decorator_kind(dec)
                        if bare is not None:
                            pg, p_err = _extract_guarantee(bare, dec, filename, qualname)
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
                                f"Decorator `@{resolved.name}` was shadowed by a later binding "
                                f"(line {sh_line})."
                            ),
                            location=resolved.location,
                            suggestion="Do not rebind imported `guarantees` decorator names.",
                            function=qualname,
                        )
                    )
                    continue
                assert resolved.kind is not None
                pg, p_err = _extract_guarantee(resolved.kind, dec, filename, qualname)
                if pg is not None:
                    guarantees.append(pg)
                if p_err is not None:
                    diags.append(p_err)

            _check_decorator_conflicts(guarantees, filename, qualname, diags)

            loop_anns = _align_loop_annotations(stmt, source_lines, comments_by_line)
            fn_dec = _align_function_decreases(stmt, source_lines, comments_by_line)
            is_dunder = stmt.name.startswith("__") and stmt.name.endswith("__")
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
                )
            )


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
    filename: str,
    qualname: str,
    diags: list[ParseDiagnostic],
) -> None:
    has_input_dist = any(g.kind is GuaranteeKind.INPUT_DIST for g in guarantees)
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
    del filename


def _leading_annotation_lines(
    header_line: int,
    source_lines: tuple[str, ...],
    comments_by_line: dict[int, AnnotationComment],
) -> list[AnnotationComment]:
    collected: list[AnnotationComment] = []
    line = header_line - 1
    while line >= 1:
        text = source_lines[line - 1].strip() if line - 1 < len(source_lines) else ""
        if line in comments_by_line:
            collected.append(comments_by_line[line])
            line -= 1
        elif text == "" or text.startswith("#"):
            line -= 1
        else:
            break
    collected.reverse()
    return collected


def _align_loop_annotations(
    fn: ast.FunctionDef | ast.AsyncFunctionDef,
    source_lines: tuple[str, ...],
    comments_by_line: dict[int, AnnotationComment],
) -> dict[int, LoopAnnotations]:
    result: dict[int, LoopAnnotations] = {}
    for node in ast.walk(fn):
        if not isinstance(node, (ast.While, ast.For, ast.AsyncFor)):
            continue
        found = _leading_annotation_lines(node.lineno, source_lines, comments_by_line)
        first_body_line = node.body[0].lineno if node.body else node.lineno
        for ln in range(node.lineno, first_body_line):
            if ln in comments_by_line and comments_by_line[ln] not in found:
                found.append(comments_by_line[ln])
        decreases = tuple(c for c in found if c.kind == "decreases")
        invariants = tuple(c for c in found if c.kind == "invariant")
        if decreases or invariants:
            result[id(node)] = LoopAnnotations(decreases=decreases, invariants=invariants)
    return result


def _align_function_decreases(
    fn: ast.FunctionDef | ast.AsyncFunctionDef,
    source_lines: tuple[str, ...],
    comments_by_line: dict[int, AnnotationComment],
) -> tuple[AnnotationComment, ...]:
    top_line = fn.decorator_list[0].lineno if fn.decorator_list else fn.lineno
    found = [
        c
        for c in _leading_annotation_lines(top_line, source_lines, comments_by_line)
        if c.kind == "decreases"
    ]
    start_ln = fn.lineno
    first_stmt_idx = 0
    if (
        fn.body
        and isinstance(fn.body[0], ast.Expr)
        and isinstance(fn.body[0].value, ast.Constant)
        and isinstance(fn.body[0].value.value, str)
    ):
        start_ln = fn.body[0].end_lineno or fn.body[0].lineno
        first_stmt_idx = 1
    end_ln = fn.body[first_stmt_idx].lineno if first_stmt_idx < len(fn.body) else start_ln + 1
    # Don't steal comments immediately above a loop that is the very first statement!
    first_is_loop = first_stmt_idx < len(fn.body) and isinstance(
        fn.body[first_stmt_idx], (ast.While, ast.For, ast.AsyncFor)
    )
    if not first_is_loop:
        for ln in range(fn.lineno, end_ln):
            c = comments_by_line.get(ln)
            if c is not None and c.kind == "decreases" and c not in found:
                found.append(c)
    return tuple(found)


def _extract_guarantee(
    kind: GuaranteeKind,
    dec: ast.expr,
    filename: str,
    qualname: str,
) -> tuple[ParsedGuarantee | None, ParseDiagnostic | None]:
    loc = SourceLocation.from_node(filename, dec)
    is_call = isinstance(dec, ast.Call)
    args = dec.args if is_call else []
    kwargs = {kw.arg: kw.value for kw in dec.keywords if kw.arg is not None} if is_call else {}

    def _err(msg: str, suggestion: str) -> tuple[None, ParseDiagnostic]:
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

    if kind in (GuaranteeKind.REQUIRES, GuaranteeKind.ENSURES):
        pred = args[0] if args else kwargs.get("predicate")
        if isinstance(pred, ast.Lambda):
            return (ParsedGuarantee(kind=kind, location=loc, node=dec, predicate_ast=pred), None)
        if isinstance(pred, ast.Name):
            return (ParsedGuarantee(kind=kind, location=loc, node=dec, predicate_name=pred.id), None)
        return _err(
            f"@{kind.value} requires a lambda predicate or function name.",
            f"Use e.g. @{kind.value}(lambda x: x >= 0).",
        )

    if kind is GuaranteeKind.RETURNS:
        type_ast = kwargs.get("type")
        bounds: dict[str, int | float] = {}
        for bname in ("lt", "le", "gt", "ge"):
            bnode = kwargs.get(bname)
            if bnode is not None:
                val = _eval_numeric_literal(bnode)
                if val is None:
                    return _err(
                        f"@returns {bname}= must be a numeric literal.",
                        f"Pass a constant int or float for {bname}=.",
                    )
                bounds[bname] = val
        in_set_node = kwargs.get("in_set")
        in_set_elts: tuple[ast.expr, ...] | None = None
        if in_set_node is not None:
            if isinstance(in_set_node, (ast.Set, ast.List, ast.Tuple)):
                in_set_elts = tuple(in_set_node.elts)
            else:
                return _err(
                    "@returns in_set= must be a literal set, tuple, or list.",
                    "Use e.g. @returns(in_set={-1, 0, 1}).",
                )
        return (
            ParsedGuarantee(
                kind=kind,
                location=loc,
                node=dec,
                returns_type_ast=type_ast,
                returns_bounds=bounds,
                returns_in_set=in_set_elts,
            ),
            None,
        )

    if kind is GuaranteeKind.NO_RAISE:
        allowed_node = args[0] if args else kwargs.get("allowed")
        allowed: list[str] = []
        if allowed_node is not None:
            if not isinstance(allowed_node, ast.Tuple):
                return _err(
                    "@no_raise allowed= must be a tuple of exception classes.",
                    "Use e.g. @no_raise(allowed=(ValueError,)).",
                )
            for elt in allowed_node.elts:
                name = _expr_dotted_name(elt)
                if name is None:
                    return _err(
                        "@no_raise allowed= entries must be exception class names.",
                        "Pass exception class names directly without dynamic expressions.",
                    )
                allowed.append(name)
        return (
            ParsedGuarantee(kind=kind, location=loc, node=dec, allowed_exceptions=tuple(allowed)),
            None,
        )

    if kind is GuaranteeKind.COMPLEXITY:
        bnode = args[0] if args else kwargs.get("bound")
        bound = _parse_bigo_ast(bnode)
        if bound is None:
            return _err(
                "@complexity expects O('<expr>') with a string literal.",
                'Use e.g. @complexity(O("n log n")).',
            )
        return (ParsedGuarantee(kind=kind, location=loc, node=dec, complexity_bound=bound), None)

    if kind is GuaranteeKind.PERCENTILE_COMPLEXITY:
        p_node = args[0] if len(args) >= 1 else kwargs.get("percentile")
        b_node = args[1] if len(args) >= 2 else kwargs.get("bound")
        d_node = args[2] if len(args) >= 3 else kwargs.get("dist")
        p_val = _eval_numeric_literal(p_node) if p_node is not None else None
        if p_val is None or not (0.0 < float(p_val) <= 1.0):
            return _err(
                "@percentile_complexity percentile must be a literal float in (0, 1].",
                'Use e.g. @percentile_complexity(0.95, O("n"), dist=...).',
            )
        bound = _parse_bigo_ast(b_node)
        if bound is None:
            return _err(
                "@percentile_complexity bound must be O('<expr>').",
                'Use e.g. O("1") or O("n").',
            )
        sprt_params: dict[str, int | float] = {}
        for key in ("alpha", "beta", "delta", "max_samples", "seed"):
            if key in kwargs:
                num = _eval_numeric_literal(kwargs[key])
                if num is not None:
                    sprt_params[key] = num
        return (
            ParsedGuarantee(
                kind=kind,
                location=loc,
                node=dec,
                percentile=float(p_val),
                complexity_bound=bound,
                dist_ast=d_node,
                sprt_params=sprt_params,
            ),
            None,
        )

    if kind is GuaranteeKind.INPUT_DIST:
        pairs = tuple((k, v) for k, v in kwargs.items())
        if not pairs:
            return _err(
                "@input_dist requires keyword parameter distributions.",
                "Use e.g. @input_dist(x=DiscreteUniform(0, 99)).",
            )
        return (ParsedGuarantee(kind=kind, location=loc, node=dec, input_dist_asts=pairs), None)

    if kind is GuaranteeKind.MAX_MEMORY:
        bnode = kwargs.get("bytes") if "bytes" in kwargs else (args[0] if args else None)
        if bnode is None:
            return _err(
                "@max_memory requires bytes=<int or lambda>.",
                "Use e.g. @max_memory(bytes=1024) or @max_memory(bytes=lambda n: 64 * n).",
            )
        num = _eval_numeric_literal(bnode)
        if isinstance(num, int) and num >= 0:
            return (ParsedGuarantee(kind=kind, location=loc, node=dec, memory_bytes=num), None)
        if isinstance(bnode, ast.Lambda):
            return (
                ParsedGuarantee(kind=kind, location=loc, node=dec, memory_callable_ast=bnode),
                None,
            )
        return _err(
            "@max_memory bytes= must be a non-negative integer literal or lambda expression.",
            "Use e.g. @max_memory(bytes=1024) or @max_memory(bytes=lambda arr: 128 + 16 * len(arr)).",
        )

    if kind is GuaranteeKind.THREAD_SAFE:
        locks = _eval_str_seq(kwargs.get("locks")) if "locks" in kwargs else ()
        order = _eval_str_seq(kwargs.get("lock_order")) if "lock_order" in kwargs else ()
        if locks is None or order is None:
            return _err(
                "@thread_safe locks/lock_order must be sequences of string literal lock names.",
                'Use e.g. @thread_safe(lock_order=("lock_a", "lock_b")).',
            )
        return (
            ParsedGuarantee(kind=kind, location=loc, node=dec, locks=locks, lock_order=order),
            None,
        )

    if kind in (GuaranteeKind.NO_LEAK, GuaranteeKind.CONSTANT_TIME):
        snode = args[0] if args else kwargs.get("secret_args")
        sargs = _eval_str_seq(snode)
        if not sargs:
            return _err(
                f"@{kind.value} requires a non-empty list/tuple of parameter name strings.",
                f'Use e.g. @{kind.value}(["token"]).',
            )
        return (ParsedGuarantee(kind=kind, location=loc, node=dec, secret_args=sargs), None)

    if kind is GuaranteeKind.SANITIZED:
        arg_node = args[0] if len(args) >= 1 else kwargs.get("arg")
        sink_node = args[1] if len(args) >= 2 else kwargs.get("sink")
        arg_s = _eval_str_lit(arg_node)
        sink_s = _eval_str_lit(sink_node)
        if not arg_s or not sink_s:
            return _err(
                "@sanitized requires string literal arg and sink.",
                'Use e.g. @sanitized(arg="query", sink="sql").',
            )
        return (
            ParsedGuarantee(kind=kind, location=loc, node=dec, sanitized_arg=arg_s, sink=sink_s),
            None,
        )

    if kind in (GuaranteeKind.SANITIZER, GuaranteeKind.SINK):
        sink_node = args[0] if args else kwargs.get("sink") or kwargs.get("kind")
        sink_s = _eval_str_lit(sink_node)
        if not sink_s:
            return _err(
                f"@{kind.value} requires a string literal sink name.",
                f'Use e.g. @{kind.value}(sink="sql").',
            )
        return (ParsedGuarantee(kind=kind, location=loc, node=dec, sink=sink_s), None)

    if kind is GuaranteeKind.ROUNDTRIP:
        inv_node = args[0] if args else kwargs.get("inverse_fn")
        if inv_node is None:
            return _err(
                "@roundtrip requires an inverse function reference.",
                "Use e.g. @roundtrip(decode).",
            )
        return (ParsedGuarantee(kind=kind, location=loc, node=dec, inverse_fn_ast=inv_node), None)

    if kind is GuaranteeKind.PRESERVES_SHAPE:
        arg_node = kwargs.get("arg")
        arg_s = _eval_str_lit(arg_node) if arg_node is not None else None
        if arg_node is not None and not arg_s:
            return _err(
                "@preserves_shape arg= must be a string literal parameter name.",
                'Use e.g. @preserves_shape(arg="x").',
            )
        return (ParsedGuarantee(kind=kind, location=loc, node=dec, shape_arg=arg_s), None)

    # Zero-argument flag decorators (@pure, @read_only, @no_io, @non_blocking, @terminates,
    # @idempotent, @monotonic, @anti_monotonic, @deterministic, @no_nan_or_inf, @broadcast_safe,
    # @io, @impure, @blocking, @nondeterministic)
    return (ParsedGuarantee(kind=kind, location=loc, node=dec), None)


def _eval_numeric_literal(node: ast.AST) -> int | float | None:
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool):
            return None
        if isinstance(node.value, (int, float)):
            return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        inner = _eval_numeric_literal(node.operand)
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
    parts: list[str] = []
    cur: ast.AST = node
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    if isinstance(cur, ast.Name):
        parts.append(cur.id)
        parts.reverse()
        return ".".join(parts)
    return None


def _parse_bigo_ast(node: ast.AST | None) -> BigO | None:
    if not isinstance(node, ast.Call):
        return None
    fn_name = _expr_dotted_name(node.func)
    if fn_name is None or fn_name.split(".")[-1] not in ("O", "parse"):
        return None
    if len(node.args) != 1:
        return None
    raw = _eval_str_lit(node.args[0])
    if raw is None:
        return None
    try:
        return BigO.parse(raw)
    except InvalidSpecError:
        return None


def extract_shape_from_annotation(node: ast.expr | None) -> tuple[int | str, ...] | None:
    """Extract symbolic ``Shape(...)`` dims from ``Annotated[T, Shape(...)]`` or ``Shape(...)``."""
    if node is None:
        return None
    if isinstance(node, ast.Subscript):
        base = _expr_dotted_name(node.value)
        if base and base.split(".")[-1] == "Annotated":
            elts = node.slice.elts if isinstance(node.slice, ast.Tuple) else [node.slice]
            for meta in elts[1:]:
                dims = _parse_shape_call(meta)
                if dims is not None:
                    return dims
    return _parse_shape_call(node)


def _parse_shape_call(node: ast.AST) -> tuple[int | str, ...] | None:
    if not isinstance(node, ast.Call):
        return None
    fn = _expr_dotted_name(node.func)
    if not fn or fn.split(".")[-1] != "Shape":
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
