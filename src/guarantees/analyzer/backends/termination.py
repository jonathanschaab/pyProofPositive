"""Termination verification backend and shared SSA/SMT loop helpers."""

from __future__ import annotations

import ast
from collections.abc import Callable, Mapping, Sequence, Set as AbstractSet
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

from guarantees.analyzer.backends._smt_try_loop import safe_solver_check
from guarantees.analyzer.backends.smt_expr import (
    EncodeContext,
    SymVal,
    collect_symval_origins,
    conjoin,
    const_int,
    container_kinds_in_type,
    encode_expr,
    encode_lambda_predicate,
    extract_inputs,
    flatten_optional_type,
    is_mutable_container_type,
    make_solver,
    merge_symvals,
    require_z3,
    truthy_bool,
    unwrap_opt,
)
from guarantees.analyzer.backends.smt_single import _PathState, _SymRunner
from guarantees.analyzer.callgraph import CallGraph, CallSite
from guarantees.analyzer.cost_model import DEFAULT_MEMORY_MODEL, MemoryModel, callback_kwargs_for
from guarantees.analyzer.exceptions_hierarchy import BUILTIN_EXCEPTION_NAMES, normalize_exc_name
from guarantees.analyzer.ir import (
    AssignInstr,
    AttrSetInstr,
    AugAssignInstr,
    BranchInstr,
    BytesType,
    DeleteInstr,
    DictType,
    EdgeKind,
    EmptyDictType,
    EmptyListType,
    ExceptMatchInstr,
    ExprInstr,
    ForIterStepInstr,
    FrozenSetType,
    FuncOrClassDefInstr,
    GhostAlloc,
    GhostTaint,
    GhostTick,
    ImportInstr,
    IndexSetInstr,
    IntType,
    JumpInstr,
    ListType,
    LoopIR,
    MappingType,
    MatchCaseInstr,
    OptionalType,
    PhiInstr,
    RaiseInstr,
    ReturnInstr,
    SSACFG,
    SequenceType,
    SetType,
    StaticType,
    StrType,
    TryIR,
    TryPopInstr,
    TryPushInstr,
    TupleType,
    UnpackAssignInstr,
    UnsupportedStmtInstr,
    WithEnterInstr,
    parse_type_annotation,
)
from guarantees.analyzer.lowering import (
    MUTATING_CONTAINER_METHODS,
    collect_modified_vars,
    is_unbound_container_call,
    lower_to_ssa,
)
from guarantees.analyzer.parser import (
    AnnotationComment,
    ParsedFunction,
    ParsedGuarantee,
    ParsedModule,
)
from guarantees.analyzer.results import (
    CheckResult,
    Counterexample,
    Hint,
    Outcome,
    ProofBasis,
    ReasonCode,
    SourceLocation,
)
from guarantees.analyzer.scope import collect_pattern_names, collect_target_names
from guarantees.analyzer.stubs import StubRegistry
from guarantees.specs import GuaranteeKind

_TYPE_ALIAS_NODE: type[ast.AST] | None = getattr(ast, "TypeAlias", None)
_SNAPSHOT_ITER_BUILTINS: frozenset[str] = frozenset(
    {
        "builtins.list",
        "builtins.tuple",
        "builtins.sorted",
        "builtins.set",
        "builtins.frozenset",
        "builtins.dict",
    }
)
_PRIMITIVE_RETURN_NAMES: frozenset[str] = frozenset({"int", "float", "bool", "str", "bytes", "None"})
_MAX_ENTRY_STATES = 32
_MAX_ENTRY_WORK = 256


@dataclass(frozen=True, slots=True)
class LoopEntryState:
    """Symbolic state reaching a loop header along the SSA CFG."""

    path_cond: Any
    env: dict[str, SymVal]
    overapprox: bool = False


@dataclass(frozen=True, slots=True)
class GuardedCall:
    """Resolved call site paired with its symbolic guard and local environment."""

    callee_key: str
    call_node: ast.Call
    path_cond: Any
    env: dict[str, SymVal]
    overapprox: bool = False


@dataclass(frozen=True, slots=True)
class _IterInfo:
    """Finiteness and live-aliased container roots of a ``for`` iterable expression."""

    is_finite: bool
    live_roots: frozenset[str] = frozenset()
    live_root_types: Mapping[str, str] = MappingProxyType({})
    is_forward_list_iter: bool = False


# ---------------------------------------------------------------------------
# Shared CFG, solver, parameter, alias, and call-binding utilities
# ---------------------------------------------------------------------------


def fmt_inputs(inputs: Mapping[str, Any]) -> str:
    """Format concrete counterexample inputs for human-readable diagnostics."""
    return ", ".join(f"{k} = {v!r}" for k, v in inputs.items()) if inputs else "<no inputs>"


def explicit_param_nodes(fn: ParsedFunction) -> tuple[ast.arg, ...]:
    """Return explicit non-variadic parameter nodes excluding implicit ``self``/``cls``."""
    args = fn.iter_arg_nodes()
    if fn.has_implicit_receiver() and args:
        return args[1:]
    return args


def lookup_cfg(
    fn: ParsedFunction,
    mod: ParsedModule,
    cfgs: Mapping[str, SSACFG] | None,
    *,
    memory_model: MemoryModel = DEFAULT_MEMORY_MODEL,
) -> SSACFG:
    """Retrieve a cached ``SSACFG`` for ``fn`` or lower it on demand."""
    if cfgs is not None:
        unique = f"{fn.canonical_name}@{fn.filename}:{fn.location.line}:{id(fn.node)}"
        if unique in cfgs:
            return cfgs[unique]
        direct = cfgs.get(fn.canonical_name)
        if direct is not None and direct.function.node is fn.node:
            return direct
    return lower_to_ssa(fn, mod, memory_model=memory_model)


def unsupported_cfg_hints(cfg: SSACFG) -> list[Hint]:
    """Return fail-closed hints for every ``UnsupportedStmtInstr`` in ``cfg``."""
    return [
        Hint(
            code=ReasonCode.UNSUPPORTED_CONSTRUCT,
            message=f"Unsupported statement `{ins.stmt_kind}` on line {ins.location.line}: {ins.reason}",
            location=ins.location,
            suggestion="Rewrite using statements inside the verified Python subset.",
        )
        for ins in cfg.unsupported_stmts()
    ]


def root_name(node: ast.AST) -> str | None:
    """Extract the base ``ast.Name`` id under nested subscripts/attributes."""
    cur = node
    while isinstance(cur, (ast.Subscript, ast.Attribute)):
        cur = cur.value
    return cur.id if isinstance(cur, ast.Name) else None


def _loop_modified_stmts(
    stmt: ast.While | ast.For | ast.AsyncFor,
    *,
    include_orelse: bool = False,
) -> list[ast.stmt]:
    """Return all statements (including header test/iter expressions) that may modify vars in ``stmt``."""
    out: list[ast.stmt] = list(stmt.body)
    if isinstance(stmt, ast.While):
        out.append(ast.Expr(value=stmt.test))
    else:
        out.append(ast.Expr(value=stmt.iter))
        out.append(ast.Expr(value=stmt.target))
    if include_orelse and stmt.orelse:
        out.extend(stmt.orelse)
    return out


def iter_body_nodes(stmts: Sequence[ast.stmt]) -> list[ast.AST]:
    """Walk AST nodes inside ``stmts`` without descending into nested ``def``/``class`` bodies."""
    out: list[ast.AST] = []
    stack: list[ast.AST] = list(reversed(stmts))
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        out.append(node)
        stack.extend(reversed(list(ast.iter_child_nodes(node))))
    return out


def load_names(node: ast.AST) -> set[str]:
    """Return every ``ast.Load`` identifier occurring inside ``node``."""
    return {
        n.id for n in ast.walk(node) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)
    }


def has_loop_exit(stmts: Sequence[ast.stmt]) -> bool:
    """Return True if ``stmts`` contains a ``break``, ``return``, ``raise``, or ``assert`` for the current loop."""
    stack: list[ast.AST] = list(stmts)
    while stack:
        node = stack.pop()
        if isinstance(
            node, (ast.While, ast.For, ast.AsyncFor, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
        ):
            continue
        if isinstance(node, (ast.Break, ast.Return, ast.Raise, ast.Assert)):
            return True
        stack.extend(ast.iter_child_nodes(node))
    return False


def _stmts_may_exit_early(stmts: Sequence[ast.stmt]) -> bool:
    """Return True if any path inside ``stmts`` can execute ``return``, ``raise``, ``break``, or ``continue``."""
    stack: list[ast.AST] = list(stmts)
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        if isinstance(node, (ast.Return, ast.Raise, ast.Break, ast.Continue)):
            return True
        stack.extend(ast.iter_child_nodes(node))
    return False


def make_encode_context(
    fn: ParsedFunction,
    mod: ParsedModule,
    stubs: StubRegistry,
    callgraph: CallGraph,
) -> EncodeContext:
    """Construct an ``EncodeContext`` wired to workspace functions."""
    return EncodeContext(
        filename=fn.filename,
        module=mod,
        stubs=stubs,
        caller=fn,
        workspace_funcs=callgraph.functions,
    )


def build_param_pre(
    fn: ParsedFunction,
    ctx: EncodeContext,
    *,
    require_all_params: bool = False,
) -> tuple[dict[str, SymVal], Any, list[Hint]]:
    """Build symbolic parameter environment (with alias origins) and encoded ``@requires``."""
    z3 = require_z3()
    param_syms: dict[str, SymVal] = {}
    hints: list[Hint] = []

    from guarantees.analyzer.static_types import annotation_scope_id

    ann_scope = ctx.module.scope if ctx.module is not None else None
    ann_sid = annotation_scope_id(fn.node, ann_scope)
    for arg in explicit_param_nodes(fn):
        pt = flatten_optional_type(
            parse_type_annotation(arg.annotation, scope=ann_scope, scope_id=ann_sid)
        )
        origin_pref = f"param:{arg.arg}" if is_mutable_container_type(pt) else None
        sv = ctx.fresh_sym(arg.arg, pt, origin_prefix=origin_pref)
        if sv is None:
            if require_all_params:
                hints.append(
                    Hint(
                        code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                        message=f"Parameter `{arg.arg}` type cannot be encoded in Z3.",
                        location=SourceLocation.from_node(fn.filename, arg),
                        suggestion="Use int, float, bool, str, Optional[T], list[T], dict[K, V], or fixed tuple types.",
                    )
                )
                return ({}, z3.BoolVal(True), hints)
            continue
        param_syms[arg.arg] = sv

    ctx.param_container_kinds = MappingProxyType(
        {
            k: container_kinds_in_type(sv.typ)
            for k, sv in param_syms.items()
            if container_kinds_in_type(sv.typ)
        }
    )

    clauses: list[Any] = []
    for req in fn.get_guarantees(GuaranteeKind.REQUIRES):
        if req.predicate_ast is None:
            hints.append(
                Hint(
                    code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                    message="Non-lambda @requires predicate cannot be encoded into Z3.",
                    location=req.location,
                    suggestion="Write @requires using an inline lambda, e.g. `@requires(lambda x: x >= 0)`.",
                )
            )
            continue
        unsup_before = len(ctx.unsupported)
        pb = encode_lambda_predicate(req.predicate_ast, param_syms, ctx, z3.BoolVal(True))
        new_unsup = ctx.unsupported[unsup_before:]
        if pb is None or new_unsup:
            if new_unsup:
                hints.extend(Hint(c, m, l, s) for c, m, l, s in new_unsup)
            else:
                hints.append(
                    Hint(
                        code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                        message=f"Could not encode `@requires` predicate on line {req.location.line}.",
                        location=req.location,
                        suggestion="Restrict `@requires` predicates to the SMT-supported expression subset.",
                    )
                )
            continue
        clauses.append(pb)

    pre = z3.And(*clauses) if clauses else z3.BoolVal(True)
    return (param_syms, pre, hints)


def encode_expr_checked(
    expr: ast.expr,
    env: Mapping[str, SymVal],
    ctx: EncodeContext,
    path_cond: Any,
    *,
    record_checks: bool = False,
) -> tuple[SymVal | None, list[Hint]]:
    """Encode ``expr`` and report any newly appended ``ctx.unsupported`` entries."""
    unsup_before = len(ctx.unsupported)
    sv = encode_expr(expr, dict(env), ctx, path_cond, record_checks=record_checks)
    new_unsup = ctx.unsupported[unsup_before:]
    new_hints = [Hint(c, m, l, s) for c, m, l, s in new_unsup]
    if new_hints:
        return (None, new_hints)
    return (sv, [])


def run_loop_body_checked(
    *,
    fn: ParsedFunction,
    mod: ParsedModule,
    cfg: SSACFG,
    cfgs: Mapping[str, SSACFG] | None,
    loop_ir: LoopIR,
    in_state: _PathState,
    global_pre: Any,
    ctx: EncodeContext,
    stubs: StubRegistry,
    timeout_ms: int,
    bmc_depth: int,
) -> tuple[list[_PathState], list[Hint]]:
    """Execute one symbolic iteration of ``loop_ir`` over ``cfg`` checking both hints and ``ctx.unsupported``."""
    runner_hints: list[Hint] = []
    unsup_before = len(ctx.unsupported)
    runner = _SymRunner(
        fn=fn,
        mod=mod,
        stubs=stubs,
        ctx=ctx,
        global_pre=global_pre,
        mode="inductive",
        bmc_depth=bmc_depth,
        timeout_ms=timeout_ms,
        hints=runner_hints,
        cfg=cfg,
        cfgs=cfgs,
    )
    stops = {loop_ir.header_id}
    if loop_ir.exit_id is not None:
        stops.add(loop_ir.exit_id)
    if loop_ir.orelse_entry_id is not None:
        stops.add(loop_ir.orelse_entry_id)
    out, _ = runner.exec_block_region(
        cfg,
        loop_ir.body_entry_id,
        frozenset(stops),
        [in_state],
        active_loop=loop_ir,
        skip_for_step_id=loop_ir.node_id if loop_ir.kind == "for" else None,
    )
    diags: list[Hint] = list(runner.hints)
    diags.extend(Hint(c, m, l, s) for c, m, l, s in ctx.unsupported[unsup_before:])
    if not diags and (runner.path_limit_exceeded or any(st.status == "unsupported" for st in out)):
        diags.append(
            Hint(
                code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                message=f"Loop body on line {loop_ir.location.line} contains constructs outside SMT encoding.",
                location=loop_ir.location,
                suggestion="Simplify loop body expressions or add explicit helper specifications.",
            )
        )
    return (out, _dedupe_hints(diags))


def _dedupe_hints(hints: Sequence[Hint]) -> list[Hint]:
    seen: set[tuple[ReasonCode, str, int]] = set()
    out: list[Hint] = []
    for h in hints:
        k = (h.code, h.message, h.location.line)
        if k not in seen:
            seen.add(k)
            out.append(h)
    return out


def check_single_decreases(
    decreases: tuple[AnnotationComment, ...],
    owner_desc: str,
) -> Hint | None:
    """Reject multiple ``# decreases:`` comments attached to the same loop or function."""
    if len(decreases) <= 1:
        return None
    extra = decreases[1]
    return Hint(
        code=ReasonCode.INVALID_ANNOTATION_COMMENT,
        message=(
            f"Multiple `# decreases:` annotations ({len(decreases)}) attached to {owner_desc}; "
            f"extra annotation `{extra.raw_expr}` on line {extra.location.line} is ambiguous."
        ),
        location=extra.location,
        suggestion="Provide a single `# decreases: <int_expr>` ranking annotation.",
    )


def havoc_symval(ctx: EncodeContext, prefix: str, orig: SymVal) -> SymVal | None:
    """Construct a fresh unconstrained ``SymVal`` preserving type and ``alias_origins``."""
    z3 = require_z3()
    flat = flatten_optional_type(orig.typ)
    if isinstance(flat, TupleType) and not flat.homogeneous:
        elems: list[SymVal] = []
        for i, elem in enumerate(orig.tuple_elems):
            he = havoc_symval(ctx, f"{prefix}_t{i}", elem)
            if he is None:
                return None
            elems.append(he)
        origins = orig.alias_origins.union(*(e.alias_origins for e in elems))
        return SymVal(
            typ=flat,
            val=None,
            length=z3.IntVal(len(elems)),
            tuple_elems=tuple(elems),
            alias_origins=origins,
        )
    if isinstance(flat, OptionalType):
        inner_h = havoc_symval(ctx, f"{prefix}_val", unwrap_opt(orig))
        if inner_h is None:
            return None
        return SymVal(
            typ=flat,
            val=inner_h.val,
            length=inner_h.length,
            has_key=inner_h.has_key,
            is_none=z3.Bool(ctx.fresh_name(f"{prefix}_is_none")),
            tuple_elems=inner_h.tuple_elems,
            alias_origins=orig.alias_origins | inner_h.alias_origins,
        )
    return ctx.fresh_sym(ctx.fresh_name(prefix), flat, alias_origins=orig.alias_origins)


def build_alias_map(
    env: Mapping[str, SymVal],
    fn_body: Sequence[ast.stmt] | None = None,
    *,
    include_syntactic: bool = False,
) -> dict[str, set[str]]:
    """Build alias-origin mapping from ``SymVal.alias_origins`` (and optional syntactic edges)."""
    alias_map: dict[str, set[str]] = {}
    for vname, sv in env.items():
        origins = set(collect_symval_origins(sv))
        if any(o.startswith("param:") for o in origins):
            for kind in container_kinds_in_type(sv.typ):
                origins.add(f"__param_kind:{kind}")
        if origins:
            alias_map[vname] = origins

    if include_syntactic and fn_body is not None:
        syn = _collect_syntactic_alias_groups(fn_body)
        for vname, group in syn.items():
            target = alias_map.setdefault(vname, set())
            for peer in group:
                target.add(f"__syn:{peer}")
                target.update(alias_map.get(peer, ()))
    return alias_map


def _collect_syntactic_alias_groups(stmts: Sequence[ast.stmt]) -> dict[str, set[str]]:
    """Compute symmetric fixed-point direct/container alias sets across ``stmts``."""
    edges: dict[str, set[str]] = {}

    def _link(a: str, b: str) -> None:
        if a == b:
            return
        edges.setdefault(a, set()).add(b)
        edges.setdefault(b, set()).add(a)

    for node in iter_body_nodes(stmts):
        if isinstance(node, ast.Assign):
            rhs_names = _expr_alias_names(node.value)
            for tgt in node.targets:
                for tname, _ in collect_target_names(tgt):
                    for rn in rhs_names:
                        _link(tname, rn)
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            rhs_names = _expr_alias_names(node.value)
            for tname, _ in collect_target_names(node.target):
                for rn in rhs_names:
                    _link(tname, rn)
        elif isinstance(node, ast.NamedExpr):
            for rn in _expr_alias_names(node.value):
                _link(node.target.id, rn)
        elif isinstance(node, (ast.With, ast.AsyncWith)):
            for item in node.items:
                if item.optional_vars is not None:
                    rhs_names = _expr_alias_names(item.context_expr)
                    for tname, _ in collect_target_names(item.optional_vars):
                        for rn in rhs_names:
                            _link(tname, rn)
        elif isinstance(node, ast.Match):
            subj_names = _expr_alias_names(node.subject)
            for case in node.cases:
                for pname, _ in collect_pattern_names(case.pattern):
                    for sn in subj_names:
                        _link(pname, sn)
        elif isinstance(node, (ast.For, ast.AsyncFor)):
            iter_names = _expr_alias_names(node.iter)
            for tname, _ in collect_target_names(node.target):
                for iname in iter_names:
                    _link(tname, iname)

    groups: dict[str, set[str]] = {}
    for start in edges:
        if start in groups:
            continue
        comp: set[str] = {start}
        work = [start]
        while work:
            cur = work.pop()
            for nbr in edges.get(cur, ()):
                if nbr not in comp:
                    comp.add(nbr)
                    work.append(nbr)
        for member in comp:
            groups[member] = comp
    return groups


def _expr_alias_names(expr: ast.expr) -> set[str]:
    """Return identifier roots whose container identity could flow into ``expr``."""
    if isinstance(expr, ast.Name):
        return {expr.id}
    if isinstance(expr, (ast.Subscript, ast.Attribute)):
        r = root_name(expr)
        return {r} if r is not None else set()
    if isinstance(expr, ast.IfExp):
        return _expr_alias_names(expr.body) | _expr_alias_names(expr.orelse)
    if isinstance(expr, ast.BoolOp):
        out: set[str] = set()
        for v in expr.values:
            out.update(_expr_alias_names(v))
        return out
    if isinstance(expr, ast.NamedExpr):
        return {expr.target.id} | _expr_alias_names(expr.value)
    if isinstance(expr, (ast.List, ast.Tuple, ast.Set)):
        out = set()
        for e in expr.elts:
            inner = e.value if isinstance(e, ast.Starred) else e
            out.update(_expr_alias_names(inner))
        return out
    if isinstance(expr, ast.Dict):
        out = set()
        for v in expr.values:
            out.update(_expr_alias_names(v))
        return out
    return set()


def make_callee_mutates_fn(
    fn: ParsedFunction,
    mod: ParsedModule,
    callgraph: CallGraph,
    stubs: StubRegistry,
) -> Callable[[ast.Call], frozenset[int] | None]:
    """Return a conservative ``callee_mutates_arg`` predicate for ``collect_modified_vars``."""
    scope = mod.scope
    fn_sid = id(fn.node)

    def _is_readonly_guarantees(guarantees: Sequence[ParsedGuarantee]) -> bool:
        return any(g.kind in (GuaranteeKind.PURE, GuaranteeKind.READ_ONLY) for g in guarantees)

    def _callee_mutates(call: ast.Call) -> frozenset[int] | None:
        if scope is None or fn_sid not in scope.scopes:
            return None
        ref = scope.resolve_call(call.func, fn_sid)
        if ref.is_shadowed_builtin:
            return None
        if ref.local_func_node_id is not None:
            callee = mod.functions_by_id.get(ref.local_func_node_id)
            if callee is not None and _is_readonly_guarantees(callee.guarantees):
                return frozenset()
            return None
        if ref.canonical is not None:
            ckey = callgraph.canonical_to_key.get(ref.canonical, ref.canonical)
            if ckey in callgraph.functions:
                callee_fn, _ = callgraph.functions[ckey]
                if _is_readonly_guarantees(callee_fn.guarantees):
                    return frozenset()
                return None
            stub = stubs.lookup(ref.canonical)
            if stub is not None and _is_readonly_guarantees(stub.guarantees):
                return frozenset()
        return None

    return _callee_mutates


def havoc_loop_env(
    *,
    stmts: Sequence[ast.stmt],
    entry_env: Mapping[str, SymVal],
    ctx: EncodeContext,
    fn: ParsedFunction,
    mod: ParsedModule,
    callgraph: CallGraph,
    stubs: StubRegistry,
    prefix: str,
    include_syntactic_aliases: bool = False,
) -> tuple[dict[str, SymVal], frozenset[str]]:
    """Havoc all variables modified (directly, via aliases, or via calls) in ``stmts``.

    Any modified variable whose type cannot produce a fresh symbolic value is
    removed from the returned environment so stale entry values never survive.
    """
    alias_map = build_alias_map(
        entry_env,
        fn.node.body if include_syntactic_aliases else None,
        include_syntactic=include_syntactic_aliases,
    )
    callee_mut = make_callee_mutates_fn(fn, mod, callgraph, stubs)
    mod_vars = collect_modified_vars(
        stmts,
        alias_map=alias_map,
        callee_mutates_arg=callee_mut,
        mod=mod,
        scope_id=id(fn.node),
    )
    havoc_env = dict(entry_env)
    for vname in sorted(mod_vars):
        if vname in havoc_env:
            fresh = havoc_symval(ctx, f"{prefix}_{vname}", havoc_env[vname])
            if fresh is not None:
                havoc_env[vname] = fresh
            else:
                havoc_env.pop(vname, None)
    return (havoc_env, mod_vars)


def _havoc_names_in_env(
    names: AbstractSet[str],
    env: dict[str, SymVal],
    ctx: EncodeContext,
    prefix: str,
) -> None:
    for vname in sorted(names):
        if vname in env:
            fresh = havoc_symval(ctx, f"{prefix}_{vname}", env[vname])
            if fresh is not None:
                env[vname] = fresh
            else:
                env.pop(vname, None)


def _backward_reachable_blocks(
    cfg: SSACFG,
    target_bb: int,
    *,
    exclude_back_of: AbstractSet[int] = frozenset(),
) -> set[int]:
    """Return every block ID from which ``target_bb`` is reachable in ``cfg``."""
    reached: set[int] = {target_bb}
    work = [target_bb]
    while work:
        cur = work.pop()
        bb = cfg.blocks.get(cur)
        if bb is None:
            continue
        for pred_id in bb.preds:
            if pred_id in reached or pred_id not in cfg.blocks:
                continue
            pbb = cfg.blocks[pred_id]
            if cur in exclude_back_of and any(
                e.dst == cur and e.kind is EdgeKind.LOOP_BACK for e in pbb.edges
            ):
                continue
            reached.add(pred_id)
            work.append(pred_id)
    return reached


def _is_path_sat(path_cond: Any, axioms: Sequence[Any], timeout_ms: int) -> tuple[bool, bool]:
    """Return ``(may_be_sat, definitely_sat)`` for ``axioms AND path_cond``."""
    z3 = require_z3()
    if z3.is_false(path_cond):
        return (False, False)
    solver = make_solver(timeout_ms)
    for ax in axioms:
        solver.add(ax)
    solver.add(path_cond)
    verdict, _, _ = safe_solver_check(solver, z3)
    if verdict == z3.unsat:
        return (False, False)
    if verdict == z3.sat:
        return (True, True)
    return (True, False)


def _constrain_for_range_target(
    loop_ir: LoopIR,
    env: dict[str, SymVal],
    path_cond: Any,
    ctx: EncodeContext,
    mod: ParsedModule,
    fn_sid: int,
) -> Any:
    """When ``loop_ir`` is ``for i in range(...)``, constrain fresh ``i`` within bounds."""
    z3 = require_z3()
    if not isinstance(loop_ir.stmt, ast.For) or not isinstance(loop_ir.stmt.target, ast.Name):
        return path_cond
    it = loop_ir.stmt.iter
    if not isinstance(it, ast.Call) or mod.scope is None:
        return path_cond
    ref = mod.scope.resolve_call(it.func, fn_sid)
    if ref.is_shadowed_builtin or ref.canonical != "builtins.range":
        return path_cond
    tname = loop_ir.stmt.target.id
    idx_sv = SymVal(typ=parse_type_annotation(ast.Name(id="int", ctx=ast.Load())), val=z3.Int(ctx.fresh_name(f"for_{tname}")))
    rargs = it.args
    if len(rargs) == 1:
        hi, h_err = encode_expr_checked(rargs[0], env, ctx, path_cond)
        if hi is not None and not h_err and isinstance(hi.typ, IntType):
            env[tname] = idx_sv
            return conjoin(path_cond, z3.And(idx_sv.val >= 0, idx_sv.val < hi.val))
    elif len(rargs) == 2:
        lo, l_err = encode_expr_checked(rargs[0], env, ctx, path_cond)
        hi, h_err = encode_expr_checked(rargs[1], env, ctx, path_cond)
        if (
            lo is not None
            and hi is not None
            and not l_err
            and not h_err
            and isinstance(lo.typ, IntType)
            and isinstance(hi.typ, IntType)
        ):
            env[tname] = idx_sv
            return conjoin(path_cond, z3.And(idx_sv.val >= lo.val, idx_sv.val < hi.val))
    elif len(rargs) == 3:
        lo, l_err = encode_expr_checked(rargs[0], env, ctx, path_cond)
        hi, h_err = encode_expr_checked(rargs[1], env, ctx, path_cond)
        step_c = const_int(rargs[2])
        if (
            lo is not None
            and hi is not None
            and not l_err
            and not h_err
            and isinstance(lo.typ, IntType)
            and isinstance(hi.typ, IntType)
            and step_c is not None
            and step_c != 0
        ):
            env[tname] = idx_sv
            if step_c > 0:
                return conjoin(path_cond, z3.And(idx_sv.val >= lo.val, idx_sv.val < hi.val))
            return conjoin(path_cond, z3.And(idx_sv.val <= lo.val, idx_sv.val > hi.val))
    env[tname] = idx_sv
    return path_cond


def infer_loop_entry_states(
    *,
    fn: ParsedFunction,
    mod: ParsedModule,
    cfg: SSACFG,
    target_loop: LoopIR,
    param_syms: Mapping[str, SymVal],
    pre: Any,
    ctx: EncodeContext,
    callgraph: CallGraph,
    stubs: StubRegistry,
    timeout_ms: int,
    bmc_depth: int,
    cfgs: Mapping[str, SSACFG] | None = None,
) -> list[LoopEntryState]:
    """Compute sound symbolic states reaching ``target_loop.header_id`` over ``cfg``.

    Respects control flow (``if``, enclosing/preceding loops, ``try``, ``with``,
    ``match``), container mutations, and aliasing, and never executes statements
    located after an enclosing loop when entering an inner loop. Whenever an
    unencodable construct or sibling loop is abstracted away, affected variables
    are conservatively havoced and ``overapprox=True`` is recorded so refutations
    never fire on over-approximated reachability.
    """
    z3 = require_z3()
    target_bb = target_loop.header_id
    if target_bb == cfg.entry_id:
        may_sat, _ = _is_path_sat(pre, ctx.axioms, timeout_ms)
        return [LoopEntryState(pre, dict(param_syms), False)] if may_sat else []

    enclosing_loops = {
        lp.header_id: lp
        for lp in cfg.loops
        if lp.node_id != target_loop.node_id and target_bb in lp.body_ids
    }
    enclosing_orelse = {
        lp.header_id: lp
        for lp in cfg.loops
        if lp.node_id != target_loop.node_id and target_bb in lp.orelse_ids
    }
    can_reach = _backward_reachable_blocks(cfg, target_bb, exclude_back_of={target_bb})
    if cfg.entry_id not in can_reach:
        return []

    trys_by_id: dict[int, TryIR] = {tr.try_id: tr for tr in cfg.trys}
    fn_sid = id(fn.node)
    runner = _SymRunner(
        fn=fn,
        mod=mod,
        stubs=stubs,
        ctx=ctx,
        global_pre=pre,
        mode="inductive",
        bmc_depth=bmc_depth,
        timeout_ms=timeout_ms,
        hints=[],
        cfg=cfg,
        cfgs=cfgs,
    )

    reached: list[LoopEntryState] = []
    # Work items: (bb_id, path_cond, env, overapprox, entered_enclosing_loop_node_ids)
    work: list[tuple[int, Any, dict[str, SymVal], bool, frozenset[int]]] = [
        (cfg.entry_id, pre, dict(param_syms), False, frozenset())
    ]
    steps = 0

    def _fallback_widened() -> list[LoopEntryState]:
        h_env, _ = havoc_loop_env(
            stmts=fn.node.body,
            entry_env=param_syms,
            ctx=ctx,
            fn=fn,
            mod=mod,
            callgraph=callgraph,
            stubs=stubs,
            prefix="entry",
            include_syntactic_aliases=True,
        )
        return [LoopEntryState(pre, h_env, overapprox=True)]

    def _enqueue(
        next_bb: int | None,
        pc: Any,
        env: dict[str, SymVal],
        overapprox: bool,
        entered: frozenset[int],
    ) -> None:
        if next_bb is None or next_bb not in can_reach or z3.is_false(pc):
            return
        if next_bb == target_bb:
            may_sat, _ = _is_path_sat(pc, ctx.axioms, timeout_ms)
            if may_sat:
                reached.append(LoopEntryState(pc, dict(env), overapprox))
            return
        work.append((next_bb, pc, dict(env), overapprox, entered))

    while work:
        steps += 1
        if steps > _MAX_ENTRY_WORK or len(reached) >= _MAX_ENTRY_STATES:
            return _fallback_widened()

        bb_id, pc, env, overapprox, entered = work.pop(0)
        if bb_id == target_bb:
            may_sat, _ = _is_path_sat(pc, ctx.axioms, timeout_ms)
            if may_sat:
                reached.append(LoopEntryState(pc, dict(env), overapprox))
            continue
        if bb_id not in cfg.blocks or bb_id not in can_reach or z3.is_false(pc):
            continue

        lp = cfg.loop_by_header(bb_id)
        if lp is not None and lp.node_id != target_loop.node_id:
            if bb_id in enclosing_loops and lp.node_id not in entered:
                h_env, _ = havoc_loop_env(
                    stmts=_loop_modified_stmts(lp.stmt),
                    entry_env=env,
                    ctx=ctx,
                    fn=fn,
                    mod=mod,
                    callgraph=callgraph,
                    stubs=stubs,
                    prefix="outer",
                    include_syntactic_aliases=overapprox,
                )
                body_pc = pc
                if lp.kind == "while" and lp.cond_expr is not None:
                    tsv, t_err = encode_expr_checked(lp.cond_expr, h_env, ctx, body_pc)
                    if tsv is not None and not t_err and (tb := truthy_bool(tsv)) is not None:
                        body_pc = conjoin(body_pc, tb)
                    # Assume enclosing loop invariants ONLY after verifying them inductively.
                    anns = fn.loop_annotations.get(lp.node_id)
                    if anns is not None and anns.invariants:
                        inv_err = verify_while_invariants_sound(
                            fn=fn,
                            mod=mod,
                            cfg=cfg,
                            cfgs=cfgs,
                            loop_ir=lp,
                            invariants=anns.invariants,
                            entry_states=[LoopEntryState(pc, dict(env), overapprox)],
                            havoc_env=h_env,
                            base_pre=pre,
                            ctx=ctx,
                            stubs=stubs,
                            timeout_ms=timeout_ms,
                            bmc_depth=bmc_depth,
                        )
                        if inv_err is None:
                            for ic in anns.invariants:
                                isv, i_err = encode_expr_checked(ic.expr, h_env, ctx, body_pc)
                                if isv is not None and not i_err and (ib := truthy_bool(isv)) is not None:
                                    body_pc = conjoin(body_pc, ib)
                elif lp.kind == "for":
                    body_pc = _constrain_for_range_target(lp, h_env, body_pc, ctx, mod, fn_sid)
                _enqueue(lp.body_entry_id, body_pc, h_env, True, entered | {lp.node_id})
                continue

            if bb_id in enclosing_orelse and lp.node_id not in entered:
                h_env, _ = havoc_loop_env(
                    stmts=_loop_modified_stmts(lp.stmt),
                    entry_env=env,
                    ctx=ctx,
                    fn=fn,
                    mod=mod,
                    callgraph=callgraph,
                    stubs=stubs,
                    prefix="sib",
                    include_syntactic_aliases=overapprox,
                )
                _enqueue(lp.orelse_entry_id, pc, h_env, True, entered | {lp.node_id})
                continue

            if lp.node_id in entered:
                # Hit back-edge of an already-entered enclosing loop; stop descending.
                continue

            # Preceding sibling loop: conservatively havoc all vars modified in header + body + orelse.
            sib_stmts = _loop_modified_stmts(lp.stmt, include_orelse=True)
            h_env, _ = havoc_loop_env(
                stmts=sib_stmts,
                entry_env=env,
                ctx=ctx,
                fn=fn,
                mod=mod,
                callgraph=callgraph,
                stubs=stubs,
                prefix="sib",
                include_syntactic_aliases=overapprox,
            )
            _enqueue(lp.exit_id, pc, h_env, True, entered)
            continue

        bb = cfg.blocks[bb_id]
        cur_pc = pc
        cur_env = dict(env)
        cur_over = overapprox
        stopped = False

        for ins in bb.instrs:
            if isinstance(ins, (PhiInstr, GhostTick, GhostAlloc, GhostTaint, TryPopInstr, ExceptMatchInstr)):
                continue

            if isinstance(ins, ForIterStepInstr):
                continue

            if isinstance(ins, UnsupportedStmtInstr):
                return _fallback_widened()

            if isinstance(ins, TryPushInstr):
                tr = trys_by_id.get(ins.try_id)
                if tr is None:
                    return _fallback_widened()
                if target_bb in tr.body_ids:
                    _enqueue(tr.body_entry_id, cur_pc, cur_env, cur_over, entered)
                else:
                    body_havoc, _ = havoc_loop_env(
                        stmts=tr.stmt.body,
                        entry_env=cur_env,
                        ctx=ctx,
                        fn=fn,
                        mod=mod,
                        callgraph=callgraph,
                        stubs=stubs,
                        prefix="try",
                        include_syntactic_aliases=True,
                    )
                    all_try_stmts = [
                        *tr.stmt.body,
                        *[s for h in tr.stmt.handlers for s in h.body],
                        *tr.stmt.orelse,
                    ]
                    full_havoc, _ = havoc_loop_env(
                        stmts=[*all_try_stmts, *tr.stmt.finalbody],
                        entry_env=cur_env,
                        ctx=ctx,
                        fn=fn,
                        mod=mod,
                        callgraph=callgraph,
                        stubs=stubs,
                        prefix="try",
                        include_syntactic_aliases=True,
                    )
                    dispatched = False
                    for hbb in tr.handler_entry_ids:
                        if hbb in can_reach:
                            _enqueue(hbb, cur_pc, body_havoc, True, entered)
                            dispatched = True
                    if tr.orelse_entry_id is not None and tr.orelse_entry_id in can_reach:
                        _enqueue(tr.orelse_entry_id, cur_pc, body_havoc, True, entered)
                        dispatched = True
                    if tr.finally_normal_entry_id is not None and tr.finally_normal_entry_id in can_reach:
                        fin_havoc, _ = havoc_loop_env(
                            stmts=all_try_stmts,
                            entry_env=cur_env,
                            ctx=ctx,
                            fn=fn,
                            mod=mod,
                            callgraph=callgraph,
                            stubs=stubs,
                            prefix="fin",
                            include_syntactic_aliases=True,
                        )
                        _enqueue(tr.finally_normal_entry_id, cur_pc, fin_havoc, True, entered)
                        dispatched = True
                    if tr.finally_exc_entry_id is not None and tr.finally_exc_entry_id in can_reach:
                        _enqueue(tr.finally_exc_entry_id, cur_pc, full_havoc, True, entered)
                        dispatched = True
                    if not dispatched and tr.exit_id is not None and tr.exit_id in can_reach:
                        _enqueue(tr.exit_id, cur_pc, full_havoc, True, entered)
                stopped = True
                break

            if isinstance(ins, JumpInstr):
                if ins.edge_kind is EdgeKind.LOOP_BACK and ins.target_bb in enclosing_loops:
                    stopped = True
                    break
                _enqueue(ins.target_bb, cur_pc, cur_env, cur_over, entered)
                stopped = True
                break

            if isinstance(ins, BranchInstr):
                work_env = dict(cur_env)
                unsup_before = len(ctx.unsupported)
                obs_before = len(ctx.obligations)
                hints_before = len(runner.hints)
                st_in = _PathState(cur_pc, work_env, (fn.qualname,))
                tsv, post_pc, term_status = runner._eval_stmt_expr(ins.cond, work_env, st_in)
                has_unsup = len(ctx.unsupported) > unsup_before or len(runner.hints) > hints_before
                del ctx.unsupported[unsup_before:]
                del ctx.obligations[obs_before:]
                del runner.hints[hints_before:]
                if tsv is not None and not has_unsup and (tb := truthy_bool(tsv)) is not None:
                    _enqueue(ins.true_bb, conjoin(post_pc, tb), work_env, cur_over, entered)
                    _enqueue(ins.false_bb, conjoin(post_pc, z3.Not(tb)), work_env, cur_over, entered)
                elif term_status == "raised" and not has_unsup:
                    pass
                else:
                    # Over-approximate unencodable branch condition without dropping either arm.
                    mod_c = collect_modified_vars(
                        [ast.Expr(value=ins.cond)],
                        alias_map=build_alias_map(cur_env, fn.node.body, include_syntactic=True),
                        callee_mutates_arg=make_callee_mutates_fn(fn, mod, callgraph, stubs),
                    )
                    _havoc_names_in_env(mod_c, cur_env, ctx, "br")
                    _enqueue(ins.true_bb, cur_pc, cur_env, True, entered)
                    _enqueue(ins.false_bb, cur_pc, cur_env, True, entered)
                stopped = True
                break

            if isinstance(ins, MatchCaseInstr):
                t_env = dict(cur_env)
                _havoc_names_in_env({v.name for v in ins.bound_vars}, t_env, ctx, "match")
                for v in ins.bound_vars:
                    t_env.pop(v.name, None)
                _enqueue(ins.true_bb, cur_pc, t_env, True, entered)
                _enqueue(ins.false_bb, cur_pc, cur_env, True, entered)
                stopped = True
                break

            if isinstance(ins, (ReturnInstr, RaiseInstr)):
                stopped = True
                break

            # Execute single non-terminator instruction via `_SymRunner._exec_non_term`.
            unsup_before = len(ctx.unsupported)
            obs_before = len(ctx.obligations)
            hints_before = len(runner.hints)
            st_in = _PathState(cur_pc, dict(cur_env), (fn.qualname,))
            next_st = runner._exec_non_term(ins, st_in)
            has_unsup = (
                len(ctx.unsupported) > unsup_before
                or len(runner.hints) > hints_before
                or next_st.status == "unsupported"
            )
            del ctx.unsupported[unsup_before:]
            del ctx.obligations[obs_before:]
            del runner.hints[hints_before:]
            if not has_unsup and next_st.status == "normal":
                cur_pc = next_st.path_cond
                cur_env = next_st.env
            elif not has_unsup and next_st.status == "raised":
                stopped = True
                break
            else:
                cur_over = True
                _havoc_for_instr(ins, cur_env, ctx, fn, mod, callgraph, stubs)

        if not stopped:
            for succ in bb.normal_succs:
                _enqueue(succ, cur_pc, cur_env, cur_over, entered)

    return reached


def _havoc_for_instr(
    ins: Any,
    env: dict[str, SymVal],
    ctx: EncodeContext,
    fn: ParsedFunction,
    mod: ParsedModule,
    callgraph: CallGraph,
    stubs: StubRegistry,
) -> None:
    """Conservatively havoc or pop any variable touched by an unencodable IR instruction."""
    alias_map = build_alias_map(env, fn.node.body, include_syntactic=True)
    callee_mut = make_callee_mutates_fn(fn, mod, callgraph, stubs)
    dirty: set[str] = set()
    if isinstance(ins, AssignInstr):
        dirty.add(ins.target.name)
        if ins.expr is not None:
            dirty.update(
                collect_modified_vars([ast.Expr(ins.expr)], alias_map=alias_map, callee_mutates_arg=callee_mut)
            )
    elif isinstance(ins, UnpackAssignInstr):
        dirty.update(v.name for v in ins.defined_vars)
        dirty.update(ins.mutated_roots)
        dirty.update(
            collect_modified_vars([ast.Expr(ins.expr)], alias_map=alias_map, callee_mutates_arg=callee_mut)
        )
    elif isinstance(ins, AugAssignInstr):
        if ins.target_var is not None:
            dirty.add(ins.target_var.name)
        if ins.target_root is not None:
            dirty.add(ins.target_root)
        dirty.update(
            collect_modified_vars([ast.Expr(ins.value)], alias_map=alias_map, callee_mutates_arg=callee_mut)
        )
    elif isinstance(ins, IndexSetInstr):
        if ins.container is not None:
            dirty.add(ins.container)
        dirty.update(
            collect_modified_vars([ast.Expr(ins.value)], alias_map=alias_map, callee_mutates_arg=callee_mut)
        )
    elif isinstance(ins, AttrSetInstr):
        if ins.obj_root is not None:
            dirty.add(ins.obj_root)
        dirty.update(
            collect_modified_vars([ast.Expr(ins.value)], alias_map=alias_map, callee_mutates_arg=callee_mut)
        )
    elif isinstance(ins, DeleteInstr):
        for name in ins.deleted_names:
            env.pop(name, None)
        dirty.update(ins.mutated_roots)
    elif isinstance(ins, ExprInstr):
        dirty.update(
            collect_modified_vars([ast.Expr(ins.expr)], alias_map=alias_map, callee_mutates_arg=callee_mut)
        )
    elif isinstance(ins, WithEnterInstr):
        dirty.update(v.name for v in ins.defined_vars)
        dirty.update(ins.mutated_roots)
        dirty.update(
            collect_modified_vars([ast.Expr(ins.context_expr)], alias_map=alias_map, callee_mutates_arg=callee_mut)
        )
    elif isinstance(ins, ImportInstr):
        for v in ins.bound_vars:
            env.pop(v.name, None)
    elif isinstance(ins, FuncOrClassDefInstr):
        env.pop(ins.target.name, None)

    if dirty and alias_map:
        dirty_origins: set[str] = set()
        for d in dirty:
            dirty_origins.update(alias_map.get(d, ()))
            dirty_origins.add(d)
        for v, origs in alias_map.items():
            if origs & dirty_origins:
                dirty.add(v)
    _havoc_names_in_env(dirty, env, ctx, "hov")


def verify_while_invariants_sound(
    *,
    fn: ParsedFunction,
    mod: ParsedModule,
    cfg: SSACFG,
    cfgs: Mapping[str, SSACFG] | None,
    loop_ir: LoopIR,
    invariants: tuple[AnnotationComment, ...],
    entry_states: Sequence[LoopEntryState],
    havoc_env: Mapping[str, SymVal],
    base_pre: Any,
    ctx: EncodeContext,
    stubs: StubRegistry,
    timeout_ms: int,
    bmc_depth: int,
) -> Hint | None:
    """Verify initiation (under entry guards) and inductive preservation of ``invariants``.

    Fails closed on any expression encoding failure, unsupported loop-body construct,
    runner diagnostic, or solver ``unknown``/timeout verdict.
    """
    z3 = require_z3()
    loop = loop_ir.stmt
    assert isinstance(loop, ast.While)

    # 1. Initiation across every reachable entry state (preserving enclosing `if` guards).
    for es in entry_states:
        for ic in invariants:
            sv_init, i_hints = encode_expr_checked(ic.expr, es.env, ctx, es.path_cond)
            if sv_init is None or i_hints or (ib := truthy_bool(sv_init)) is None:
                return i_hints[0] if i_hints else Hint(
                    code=ReasonCode.INVALID_INVARIANT,
                    message=f"Could not encode `# invariant: {ic.raw_expr}` on loop entry.",
                    location=ic.location,
                    suggestion="Write `# invariant:` as a boolean expression over typed variables.",
                )
            s0 = make_solver(timeout_ms)
            for ax in ctx.axioms:
                s0.add(ax)
            s0.add(es.path_cond, z3.Not(ib))
            v0, unk_rc, unk_msg = safe_solver_check(s0, z3)
            if v0 == z3.sat:
                return Hint(
                    code=ReasonCode.INVALID_INVARIANT,
                    message=f"Loop invariant `# invariant: {ic.raw_expr}` on line {ic.location.line} does not hold on entry.",
                    location=ic.location,
                    suggestion="Fix `# invariant:` so it holds before the first iteration.",
                )
            if v0 == z3.unknown:
                return Hint(
                    code=unk_rc or ReasonCode.SOLVER_UNKNOWN,
                    message=f"Could not verify loop invariant `{ic.raw_expr}` on entry: {unk_msg}",
                    location=ic.location,
                    suggestion="Simplify `# invariant:` or increase `--timeout-ms`.",
                )

    # 2. Consecution (preservation across one arbitrary havoced iteration).
    k_parts: list[Any] = []
    for ic in invariants:
        sv_k, k_hints = encode_expr_checked(ic.expr, havoc_env, ctx, base_pre)
        if sv_k is None or k_hints or (ib := truthy_bool(sv_k)) is None:
            return k_hints[0] if k_hints else Hint(
                code=ReasonCode.INVALID_INVARIANT,
                message=f"Could not encode `# invariant: {ic.raw_expr}` in loop step.",
                location=ic.location,
                suggestion="Keep invariant expressions inside the typed SMT subset.",
            )
        k_parts.append(ib)
    inv_k = z3.And(*k_parts)

    tsv, t_hints = encode_expr_checked(loop.test, havoc_env, ctx, conjoin(base_pre, inv_k))
    if tsv is None or t_hints or (cond_k := truthy_bool(tsv)) is None:
        return t_hints[0] if t_hints else Hint(
            code=ReasonCode.UNSUPPORTED_CONSTRUCT,
            message=f"Could not encode `while` condition on line {loop_ir.location.line} while checking invariants.",
            location=loop_ir.location,
            suggestion="Use SMT-encodable boolean comparisons in `while` conditions.",
        )

    b_in = _PathState(
        path_cond=conjoin(conjoin(base_pre, inv_k), cond_k),
        env=dict(havoc_env),
        branch_path=(fn.qualname, f"while@L{loop_ir.location.line}"),
    )
    b_out, body_diags = run_loop_body_checked(
        fn=fn,
        mod=mod,
        cfg=cfg,
        cfgs=cfgs,
        loop_ir=loop_ir,
        in_state=b_in,
        global_pre=base_pre,
        ctx=ctx,
        stubs=stubs,
        timeout_ms=timeout_ms,
        bmc_depth=bmc_depth,
    )
    if body_diags:
        return body_diags[0]

    for bs in b_out:
        if bs.status not in ("normal", "continue"):
            continue
        for ic in invariants:
            svn, n_hints = encode_expr_checked(ic.expr, bs.env, ctx, bs.path_cond)
            if svn is None or n_hints or (inb := truthy_bool(svn)) is None:
                return n_hints[0] if n_hints else Hint(
                    code=ReasonCode.INVALID_INVARIANT,
                    message=(
                        f"Could not encode updated `# invariant: {ic.raw_expr}` on back-edge "
                        f"of loop at line {loop_ir.location.line}."
                    ),
                    location=ic.location,
                    suggestion="Keep variables referenced by `# invariant:` defined and consistently typed.",
                )
            s1 = make_solver(timeout_ms)
            for ax in ctx.axioms:
                s1.add(ax)
            s1.add(bs.path_cond, z3.Not(inb))
            v1, unk_rc, unk_msg = safe_solver_check(s1, z3)
            if v1 == z3.sat:
                return Hint(
                    code=ReasonCode.WEAK_INVARIANT,
                    message=(
                        f"Loop invariant `# invariant: {ic.raw_expr}` on line {ic.location.line} "
                        "is not preserved across iterations and cannot be assumed."
                    ),
                    location=ic.location,
                    suggestion="Strengthen `# invariant:` so it is self-inductive on every branch.",
                )
            if v1 == z3.unknown:
                return Hint(
                    code=unk_rc or ReasonCode.SOLVER_UNKNOWN,
                    message=f"Could not verify preservation of `# invariant: {ic.raw_expr}`: {unk_msg}",
                    location=ic.location,
                    suggestion="Simplify `# invariant:` or increase `--timeout-ms`.",
                )

    watched = [loop.test, *(ic.expr for ic in invariants)]
    return check_loop_type_stability(havoc_env, b_out, watched, ctx.axioms, loop_ir.location, timeout_ms)


def check_loop_type_stability(
    havoc_env: Mapping[str, SymVal],
    back_states: Sequence[_PathState],
    watched_exprs: Sequence[ast.expr],
    axioms: Sequence[Any],
    loc: SourceLocation,
    timeout_ms: int,
) -> Hint | None:
    """Reject inductive loops where a watched variable (or alias) changes static type or is deleted.

    In particular, prevents unannotated empty literals (``arr = []`` with fixed
    ``length == 0``) that grow inside the loop from spoofing invariants or ranks.
    """
    watched_names: set[str] = set()
    for expr in watched_exprs:
        watched_names.update(load_names(expr))
    watched_origins: set[str] = set()
    for wn in watched_names:
        sv = havoc_env.get(wn)
        if sv is not None:
            watched_origins.update(collect_symval_origins(sv))

    for bs in back_states:
        if bs.status not in ("normal", "continue"):
            continue
        for vname, expected_sv in sorted(havoc_env.items()):
            is_watched = vname in watched_names or bool(
                watched_origins and (collect_symval_origins(expected_sv) & watched_origins)
            )
            if not is_watched:
                continue
            if vname not in bs.env:
                may_sat, _ = _is_path_sat(bs.path_cond, axioms, timeout_ms)
                if may_sat:
                    return Hint(
                        code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                        message=f"Loop body on line {loc.line} deletes watched variable `{vname}` across iterations.",
                        location=loc,
                        suggestion=f"Avoid deleting `{vname}` inside the loop.",
                    )
                continue
            exp_t = flatten_optional_type(expected_sv.typ)
            act_t = flatten_optional_type(bs.env[vname].typ)
            if act_t != exp_t:
                may_sat, _ = _is_path_sat(bs.path_cond, axioms, timeout_ms)
                if may_sat:
                    return Hint(
                        code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                        message=(
                            f"Variable `{vname}` changes static type across iterations on line {loc.line}."
                        ),
                        location=loc,
                        suggestion=(
                            f"Annotate `{vname}` with a concrete element type before the loop "
                            f"(e.g. `{vname}: list[int] = []`)."
                        ),
                    )
    return None


def bind_call_arg_exprs(
    call_node: ast.Call,
    callee_fn: ParsedFunction,
    *,
    caller_mod: ParsedModule | None = None,
    caller_scope_id: int | None = None,
) -> tuple[dict[str, tuple[ast.expr, bool]] | None, str | None]:
    """Bind positional, keyword, and default argument ASTs to ``callee_fn`` parameters.

    Returns ``({param_name: (expr, is_default)}, None)`` on success, or
    ``(None, error_reason)`` when variadic syntax, arity mismatch, duplicate
    binding, or missing required arguments occur.
    """
    if any(isinstance(a, ast.Starred) for a in call_node.args):
        return (None, "starred `*args` call arguments are unsupported")
    if any(kw.arg is None for kw in call_node.keywords):
        return (None, "keyword unpacking `**kwargs` call arguments are unsupported")

    fn_args = callee_fn.node.args
    if fn_args.vararg is not None or fn_args.kwarg is not None:
        return (None, f"variadic callee `{callee_fn.qualname}` is unsupported")

    pos_params = [a.arg for a in (*fn_args.posonlyargs, *fn_args.args)]
    posonly_names = {a.arg for a in fn_args.posonlyargs}
    kwonly_params = [a.arg for a in fn_args.kwonlyargs]

    # Skip implicit receiver (`self`/`cls`) for bound method calls, preserving it for unbound `Cls.m(obj, ...)`.
    drop_receiver = callee_fn.has_implicit_receiver() and bool(pos_params)
    if (
        drop_receiver
        and isinstance(call_node.func, ast.Attribute)
        and isinstance(call_node.func.value, ast.Name)
        and caller_mod is not None
        and caller_mod.scope is not None
    ):
        rname = call_node.func.value.id
        if rname in caller_mod.scope.class_bases and not callee_fn.is_classmethod:
            drop_receiver = False
        elif caller_scope_id is not None and caller_scope_id in caller_mod.scope.scopes:
            vref = caller_mod.scope.resolve_name(rname, caller_scope_id)
            if (
                callee_fn.enclosing_class
                and vref.canonical == f"{callee_fn.module_name}.{callee_fn.enclosing_class}"
                and not callee_fn.is_classmethod
            ):
                drop_receiver = False

    defaults = list(fn_args.defaults)
    default_offset = len(pos_params) - len(defaults)
    pos_defaults = {
        pos_params[default_offset + i]: d for i, d in enumerate(defaults)
    }
    kw_defaults = {
        kwonly_params[i]: d
        for i, d in enumerate(fn_args.kw_defaults)
        if d is not None
    }

    if drop_receiver:
        recv = pos_params[0]
        pos_params = pos_params[1:]
        posonly_names.discard(recv)
        pos_defaults.pop(recv, None)

    if len(call_node.args) > len(pos_params):
        return (None, f"too many positional arguments for `{callee_fn.qualname}`")

    bound: dict[str, tuple[ast.expr, bool]] = {}
    for idx, arg_expr in enumerate(call_node.args):
        bound[pos_params[idx]] = (arg_expr, False)

    allowed_kw = (set(pos_params) - posonly_names) | set(kwonly_params)
    for kw in call_node.keywords:
        assert kw.arg is not None
        if kw.arg not in allowed_kw:
            return (None, f"unexpected keyword argument `{kw.arg}` for `{callee_fn.qualname}`")
        if kw.arg in bound:
            return (None, f"duplicate argument `{kw.arg}` for `{callee_fn.qualname}`")
        bound[kw.arg] = (kw.value, False)

    for pname in (*pos_params, *kwonly_params):
        if pname in bound:
            continue
        if pname in pos_defaults:
            bound[pname] = (pos_defaults[pname], True)
        elif pname in kw_defaults:
            bound[pname] = (kw_defaults[pname], True)
        else:
            return (None, f"missing required argument `{pname}` for `{callee_fn.qualname}`")

    return (bound, None)


def bind_call_args_smt(
    call_node: ast.Call,
    callee_fn: ParsedFunction,
    callee_mod: ParsedModule,
    caller_mod: ParsedModule,
    caller_scope_id: int,
    caller_env: Mapping[str, SymVal],
    ctx: EncodeContext,
    call_pc: Any,
) -> tuple[dict[str, SymVal] | None, str | None]:
    """Bind and encode all positional, keyword, and default arguments for ``call_node``."""
    expr_map, err = bind_call_arg_exprs(
        call_node,
        callee_fn,
        caller_mod=caller_mod,
        caller_scope_id=caller_scope_id,
    )
    if expr_map is None:
        return (None, err)

    bound: dict[str, SymVal] = {}
    for pname, (expr, is_default) in expr_map.items():
        if is_default:
            prev_caller, prev_mod, prev_file = ctx.caller, ctx.module, ctx.filename
            ctx.caller, ctx.module, ctx.filename = callee_fn, callee_mod, callee_fn.filename
            try:
                sv, enc_err = encode_expr_checked(expr, {}, ctx, call_pc)
            finally:
                ctx.caller, ctx.module, ctx.filename = prev_caller, prev_mod, prev_file
        else:
            sv, enc_err = encode_expr_checked(expr, caller_env, ctx, call_pc)
        if sv is None or enc_err:
            detail = enc_err[0].message if enc_err else f"could not encode argument `{ast.unparse(expr)}`"
            return (None, detail)
        bound[pname] = sv
    return (bound, None)


def verify_callee_requires_at_site(
    *,
    callee_fn: ParsedFunction,
    callee_mod: ParsedModule,
    bound: Mapping[str, SymVal],
    call_node: ast.Call,
    call_pc: Any,
    ctx: EncodeContext,
    caller_fn: ParsedFunction,
    timeout_ms: int,
) -> Hint | None:
    """Verify every ``@requires`` predicate on ``callee_fn`` under ``call_pc``."""
    reqs = callee_fn.get_guarantees(GuaranteeKind.REQUIRES)
    if not reqs:
        return None
    z3 = require_z3()
    loc = SourceLocation.from_node(caller_fn.filename, call_node)

    prev_caller, prev_mod, prev_file = ctx.caller, ctx.module, ctx.filename
    ctx.caller, ctx.module, ctx.filename = callee_fn, callee_mod, callee_fn.filename
    try:
        for req in reqs:
            if req.predicate_ast is None:
                return Hint(
                    code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                    message=(
                        f"Callee `{callee_fn.qualname}` has a non-lambda `@requires` predicate "
                        f"that cannot be verified at line {loc.line}."
                    ),
                    location=loc,
                    suggestion=f"Write `@requires` on `{callee_fn.qualname}` using an inline lambda.",
                )
            unsup_before = len(ctx.unsupported)
            pb = encode_lambda_predicate(req.predicate_ast, dict(bound), ctx, call_pc)
            new_unsup = ctx.unsupported[unsup_before:]
            if pb is None or new_unsup:
                return Hint(
                    code=new_unsup[0][0] if new_unsup else ReasonCode.UNSUPPORTED_CONSTRUCT,
                    message=(
                        f"Could not encode `@requires` of `{callee_fn.qualname}` at call on line {loc.line}."
                    ),
                    location=loc,
                    suggestion="Ensure call arguments and callee `@requires` are within the SMT subset.",
                )
            s = make_solver(timeout_ms)
            for ax in ctx.axioms:
                s.add(ax)
            s.add(call_pc, z3.Not(pb))
            verdict, unk_rc, unk_msg = safe_solver_check(s, z3)
            if verdict == z3.sat:
                return Hint(
                    code=ReasonCode.CALLEE_PRECONDITION_FAILED,
                    message=(
                        f"Could not prove `@requires` precondition of `{callee_fn.qualname}` "
                        f"at call `{ast.unparse(call_node)}` on line {loc.line}."
                    ),
                    location=loc,
                    suggestion=(
                        f"Guard the call to `{callee_fn.qualname}` or strengthen the caller's `@requires`."
                    ),
                )
            if verdict == z3.unknown:
                return Hint(
                    code=unk_rc or ReasonCode.SOLVER_UNKNOWN,
                    message=f"Could not verify `@requires` of `{callee_fn.qualname}` at line {loc.line}: {unk_msg}",
                    location=loc,
                    suggestion="Simplify the precondition or increase `--timeout-ms`.",
                )
    finally:
        ctx.caller, ctx.module, ctx.filename = prev_caller, prev_mod, prev_file
    return None


def collect_guarded_calls(
    *,
    fn: ParsedFunction,
    mod: ParsedModule,
    target_sites: Mapping[int, CallSite],
    param_syms: Mapping[str, SymVal],
    pre: Any,
    ctx: EncodeContext,
    callgraph: CallGraph,
    stubs: StubRegistry,
) -> tuple[list[GuardedCall], list[Hint]]:
    """Collect symbolic path guards and environments for every call site in ``target_sites``.

    Walks all Python statement and expression forms (including ``IfExp``,
    short-circuit ``BoolOp``, ``expr.func``, ``for``/``while``/``try``/``with``/
    ``match``, ``AnnAssign``, ``AugAssign``, ``Assert``, ``Raise``, and tuple
    unpacking) and cross-checks visited nodes against ``target_sites`` so no
    reachable call can ever be silently dropped.
    """
    z3 = require_z3()
    found: list[GuardedCall] = []
    dead_ids: set[int] = set()
    walk_hints: list[Hint] = []
    callee_mut = make_callee_mutates_fn(fn, mod, callgraph, stubs)
    fn_sid = id(fn.node)

    def _alias_for(env: Mapping[str, SymVal], over: bool) -> dict[str, set[str]]:
        return build_alias_map(env, fn.node.body if over else None, include_syntactic=over)

    def _mark_dead(stmts: Sequence[ast.stmt]) -> None:
        for n in iter_body_nodes(stmts):
            if isinstance(n, ast.Call) and id(n) in target_sites:
                dead_ids.add(id(n))

    def _has_target_call(node: ast.AST) -> bool:
        return any(isinstance(n, ast.Call) and id(n) in target_sites for n in ast.walk(node))

    def _havoc_stmt(stmt: ast.stmt, env: dict[str, SymVal], over: bool) -> None:
        mv = collect_modified_vars(
            [stmt], alias_map=_alias_for(env, over), callee_mutates_arg=callee_mut
        )
        _havoc_names_in_env(mv, env, ctx, "gc")

    def _scan_expr(expr: ast.AST, pc: Any, env: dict[str, SymVal], over: bool) -> bool:
        """Scan ``expr`` in evaluation order; returns updated ``overapprox`` flag."""
        cur_over = over
        if isinstance(expr, ast.Lambda):
            for d in expr.args.defaults:
                cur_over = _scan_expr(d, pc, env, cur_over)
            for d in expr.args.kw_defaults:
                if d is not None:
                    cur_over = _scan_expr(d, pc, env, cur_over)
            if _has_target_call(expr.body):
                walk_hints.append(
                    Hint(
                        code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                        message=(
                            f"Deferred call inside `lambda` on line {getattr(expr, 'lineno', fn.location.line)} "
                            "cannot be traced with a static call guard."
                        ),
                        location=SourceLocation.from_node(fn.filename, expr),
                        suggestion="Invoke the callee directly inside an `if` branch instead of a `lambda`.",
                    )
                )
            return cur_over

        if isinstance(expr, ast.IfExp):
            cur_over = _scan_expr(expr.test, pc, env, cur_over)
            tsv, t_err = encode_expr_checked(expr.test, env, ctx, pc)
            if tsv is not None and not t_err and (tb := truthy_bool(tsv)) is not None:
                b_env = dict(env)
                o_env = dict(env)
                b_over = _scan_expr(expr.body, conjoin(pc, tb), b_env, cur_over)
                o_over = _scan_expr(expr.orelse, conjoin(pc, z3.Not(tb)), o_env, cur_over)
                _merge_branch_envs(env, tb, b_env, o_env, ctx)
                return b_over or o_over
            # Unencodable ternary test: scan both branches conservatively under unrefined pc.
            b_env = dict(env)
            o_env = dict(env)
            _scan_expr(expr.body, pc, b_env, True)
            _scan_expr(expr.orelse, pc, o_env, True)
            changed = {k for k in set(env) | set(b_env) | set(o_env) if b_env.get(k) is not o_env.get(k)}
            _havoc_names_in_env(changed, env, ctx, "ifexp")
            return True

        if isinstance(expr, ast.BoolOp):
            cur_pc = pc
            is_and = isinstance(expr.op, ast.And)
            for idx, val in enumerate(expr.values):
                val_env = dict(env) if idx > 0 else env
                cur_over = _scan_expr(val, cur_pc, val_env, cur_over)
                if idx > 0:
                    changed = {k for k in set(env) | set(val_env) if env.get(k) is not val_env.get(k)}
                    _havoc_names_in_env(changed, env, ctx, "boolop")
                vsv, v_err = encode_expr_checked(val, val_env, ctx, cur_pc)
                if vsv is not None and not v_err and (vb := truthy_bool(vsv)) is not None:
                    cur_pc = conjoin(cur_pc, vb if is_and else z3.Not(vb))
                else:
                    cur_over = True
            return cur_over

        if isinstance(expr, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            if expr.generators:
                cur_over = _scan_expr(expr.generators[0].iter, pc, env, cur_over)
            inner_nodes: list[ast.AST] = []
            for gi, gen in enumerate(expr.generators):
                if gi > 0:
                    inner_nodes.append(gen.iter)
                inner_nodes.extend(gen.ifs)
            if isinstance(expr, ast.DictComp):
                inner_nodes.extend((expr.key, expr.value))
            else:
                inner_nodes.append(expr.elt)
            if any(_has_target_call(n) for n in inner_nodes):
                if isinstance(expr, ast.GeneratorExp):
                    walk_hints.append(
                        Hint(
                            code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                            message=f"Deferred call inside generator expression on line {expr.lineno} cannot be guarded statically.",
                            location=SourceLocation.from_node(fn.filename, expr),
                            suggestion="Replace the generator expression with an explicit `for` loop.",
                        )
                    )
                    return True
                comp_env = dict(env)
                for gen in expr.generators:
                    for tname, _ in collect_target_names(gen.target):
                        comp_env.pop(tname, None)
                walrus_mod = collect_modified_vars(
                    [ast.Expr(expr)], alias_map=_alias_for(comp_env, True), callee_mutates_arg=callee_mut
                )
                _havoc_names_in_env(walrus_mod, comp_env, ctx, "comp")
                for n in inner_nodes:
                    _scan_expr(n, pc, comp_env, True)
                _havoc_names_in_env(walrus_mod, env, ctx, "comp")
                return True
            return cur_over

        if isinstance(expr, ast.NamedExpr):
            cur_over = _scan_expr(expr.value, pc, env, cur_over)
            sv, err = encode_expr_checked(expr.value, env, ctx, pc)
            if sv is not None and not err:
                env[expr.target.id] = sv
            else:
                _havoc_names_in_env({expr.target.id}, env, ctx, "walrus")
                env.pop(expr.target.id, None)
                cur_over = True
            return cur_over

        if isinstance(expr, ast.Call):
            # Scan callee expression (`f(n)(x)`), positional args, and keyword args in order.
            cur_over = _scan_expr(expr.func, pc, env, cur_over)
            for a in expr.args:
                cur_over = _scan_expr(a, pc, env, cur_over)
            for kw in expr.keywords:
                cur_over = _scan_expr(kw.value, pc, env, cur_over)
            site = target_sites.get(id(expr))
            if site is not None and site.callee_key is not None:
                found.append(GuardedCall(site.callee_key, expr, pc, dict(env), cur_over))
            # Only mutable container arguments can be altered in place by a call;
            # immutable scalars (`int`, `float`, `bool`, `str`, `None`) stay unchanged.
            mut_after = {
                v
                for v in collect_modified_vars(
                    [ast.Expr(expr)],
                    alias_map=_alias_for(env, cur_over),
                    callee_mutates_arg=callee_mut,
                )
                if v in env and is_mutable_container_type(env[v].typ)
            }
            if mut_after:
                _havoc_names_in_env(mut_after, env, ctx, "callmut")
                cur_over = True
            return cur_over

        for ch in ast.iter_child_nodes(expr):
            cur_over = _scan_expr(ch, pc, env, cur_over)
        return cur_over

    def _scan_target_subscripts(tgt: ast.AST, pc: Any, env: dict[str, SymVal], over: bool) -> bool:
        cur_over = over
        if isinstance(tgt, ast.Subscript):
            cur_over = _scan_expr(tgt.value, pc, env, cur_over)
            cur_over = _scan_expr(tgt.slice, pc, env, cur_over)
        elif isinstance(tgt, ast.Attribute):
            cur_over = _scan_expr(tgt.value, pc, env, cur_over)
        elif isinstance(tgt, (ast.Tuple, ast.List)):
            for e in tgt.elts:
                cur_over = _scan_target_subscripts(e, pc, env, cur_over)
        elif isinstance(tgt, ast.Starred):
            cur_over = _scan_target_subscripts(tgt.value, pc, env, cur_over)
        return cur_over

    def _merge_branch_envs(
        dst: dict[str, SymVal],
        cond: Any,
        t_env: Mapping[str, SymVal],
        e_env: Mapping[str, SymVal],
        enc_ctx: EncodeContext,
    ) -> None:
        all_keys = sorted(set(dst) | set(t_env) | set(e_env))
        for k in all_keys:
            tv = t_env.get(k)
            ev = e_env.get(k)
            if tv is ev:
                if tv is not None:
                    dst[k] = tv
                else:
                    dst.pop(k, None)
                continue
            if tv is not None and ev is not None:
                merged = merge_symvals(cond, tv, ev)
                if merged is not None:
                    dst[k] = merged
                else:
                    fr = havoc_symval(enc_ctx, f"mg_{k}", tv)
                    if fr is not None and flatten_optional_type(tv.typ) == flatten_optional_type(ev.typ):
                        dst[k] = fr
                    else:
                        dst.pop(k, None)
            else:
                dst.pop(k, None)

    def _walk(
        stmts: Sequence[ast.stmt], pc: Any, env: dict[str, SymVal], over: bool
    ) -> tuple[Any, dict[str, SymVal], bool, bool]:
        cur_pc = pc
        cur_env = dict(env)
        cur_over = over

        for idx, stmt in enumerate(stmts):
            if isinstance(stmt, ast.If):
                cur_over = _scan_expr(stmt.test, cur_pc, cur_env, cur_over)
                tsv, t_err = encode_expr_checked(stmt.test, cur_env, ctx, cur_pc)
                if tsv is not None and not t_err and (tb := truthy_bool(tsv)) is not None:
                    t_pc, t_env, t_term, t_over = _walk(
                        stmt.body, conjoin(cur_pc, tb), dict(cur_env), cur_over
                    )
                    e_pc, e_env, e_term, e_over = _walk(
                        stmt.orelse, conjoin(cur_pc, z3.Not(tb)), dict(cur_env), cur_over
                    )
                    if t_term and e_term:
                        _mark_dead(stmts[idx + 1 :])
                        return (cur_pc, cur_env, True, t_over or e_over)
                    if t_term:
                        cur_pc, cur_env, cur_over = e_pc, e_env, e_over
                    elif e_term:
                        cur_pc, cur_env, cur_over = t_pc, t_env, t_over
                    else:
                        _merge_branch_envs(cur_env, tb, t_env, e_env, ctx)
                        cur_over = cur_over or t_over or e_over
                else:
                    # Unencodable `if` test: scan both branches conservatively and havoc modified vars.
                    _walk(stmt.body, cur_pc, dict(cur_env), True)
                    _walk(stmt.orelse, cur_pc, dict(cur_env), True)
                    _havoc_stmt(stmt, cur_env, True)
                    cur_over = True
            elif isinstance(stmt, ast.Assign):
                cur_over = _scan_expr(stmt.value, cur_pc, cur_env, cur_over)
                for tgt in stmt.targets:
                    cur_over = _scan_target_subscripts(tgt, cur_pc, cur_env, cur_over)
                if len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
                    sv, err = encode_expr_checked(stmt.value, cur_env, ctx, cur_pc)
                    if sv is not None and not err:
                        cur_env[stmt.targets[0].id] = sv
                    else:
                        cur_env.pop(stmt.targets[0].id, None)
                        cur_over = True
                elif (
                    len(stmt.targets) == 1
                    and isinstance(stmt.targets[0], (ast.Tuple, ast.List))
                    and all(isinstance(e, ast.Name) for e in stmt.targets[0].elts)
                    and isinstance(stmt.value, (ast.Tuple, ast.List))
                    and len(stmt.targets[0].elts) == len(stmt.value.elts)
                    and not any(isinstance(e, ast.Starred) for e in stmt.value.elts)
                ):
                    encoded: list[SymVal | None] = []
                    for rhs_e in stmt.value.elts:
                        sv, err = encode_expr_checked(rhs_e, cur_env, ctx, cur_pc)
                        encoded.append(sv if not err else None)
                    for tgt_e, sv in zip(stmt.targets[0].elts, encoded):
                        assert isinstance(tgt_e, ast.Name)
                        if sv is not None:
                            cur_env[tgt_e.id] = sv
                        else:
                            cur_env.pop(tgt_e.id, None)
                            cur_over = True
                else:
                    _havoc_stmt(stmt, cur_env, True)
                    for tgt in stmt.targets:
                        for tname, _ in collect_target_names(tgt):
                            if tname not in cur_env:
                                continue
                            fr = havoc_symval(ctx, f"asn_{tname}", cur_env[tname])
                            if fr is not None:
                                cur_env[tname] = fr
                            else:
                                cur_env.pop(tname, None)
                    cur_over = True
            elif isinstance(stmt, ast.AnnAssign):
                cur_over = _scan_target_subscripts(stmt.target, cur_pc, cur_env, cur_over)
                if stmt.value is not None:
                    cur_over = _scan_expr(stmt.value, cur_pc, cur_env, cur_over)
                    if isinstance(stmt.target, ast.Name):
                        sv, err = encode_expr_checked(stmt.value, cur_env, ctx, cur_pc)
                        if sv is not None and not err:
                            cur_env[stmt.target.id] = sv
                        else:
                            cur_env.pop(stmt.target.id, None)
                            cur_over = True
                    else:
                        _havoc_stmt(stmt, cur_env, True)
                        cur_over = True
            elif isinstance(stmt, ast.AugAssign):
                cur_over = _scan_target_subscripts(stmt.target, cur_pc, cur_env, cur_over)
                cur_over = _scan_expr(stmt.value, cur_pc, cur_env, cur_over)
                if (
                    isinstance(stmt.target, ast.Name)
                    and stmt.target.id in cur_env
                    and not is_mutable_container_type(cur_env[stmt.target.id].typ)
                ):
                    synth = ast.BinOp(
                        left=ast.Name(id=stmt.target.id, ctx=ast.Load()),
                        op=stmt.op,
                        right=stmt.value,
                    )
                    ast.copy_location(synth, stmt)
                    sv, err = encode_expr_checked(synth, cur_env, ctx, cur_pc)
                    if sv is not None and not err:
                        cur_env[stmt.target.id] = sv
                    else:
                        cur_env.pop(stmt.target.id, None)
                        cur_over = True
                else:
                    _havoc_stmt(stmt, cur_env, True)
                    cur_over = True
            elif isinstance(stmt, ast.Return):
                if stmt.value is not None:
                    cur_over = _scan_expr(stmt.value, cur_pc, cur_env, cur_over)
                _mark_dead(stmts[idx + 1 :])
                return (cur_pc, cur_env, True, cur_over)
            elif isinstance(stmt, ast.Raise):
                if stmt.exc is not None:
                    cur_over = _scan_expr(stmt.exc, cur_pc, cur_env, cur_over)
                if stmt.cause is not None:
                    cur_over = _scan_expr(stmt.cause, cur_pc, cur_env, cur_over)
                _mark_dead(stmts[idx + 1 :])
                return (cur_pc, cur_env, True, cur_over)
            elif isinstance(stmt, ast.Assert):
                cur_over = _scan_expr(stmt.test, cur_pc, cur_env, cur_over)
                tsv, t_err = encode_expr_checked(stmt.test, cur_env, ctx, cur_pc)
                tb = truthy_bool(tsv) if (tsv is not None and not t_err) else None
                if stmt.msg is not None:
                    msg_pc = conjoin(cur_pc, z3.Not(tb)) if tb is not None else cur_pc
                    _scan_expr(stmt.msg, msg_pc, dict(cur_env), cur_over or tb is None)
                if tb is not None:
                    cur_pc = conjoin(cur_pc, tb)
                else:
                    cur_over = True
            elif isinstance(stmt, ast.Expr):
                cur_over = _scan_expr(stmt.value, cur_pc, cur_env, cur_over)
            elif isinstance(stmt, ast.Delete):
                for tgt in stmt.targets:
                    cur_over = _scan_target_subscripts(tgt, cur_pc, cur_env, cur_over)
                _havoc_stmt(stmt, cur_env, True)
                for tgt in stmt.targets:
                    if isinstance(tgt, ast.Name):
                        cur_env.pop(tgt.id, None)
                cur_over = True
            elif isinstance(stmt, (ast.For, ast.AsyncFor)):
                cur_over = _scan_expr(stmt.iter, cur_pc, cur_env, cur_over)
                loop_env = dict(cur_env)
                _havoc_stmt(stmt, loop_env, True)
                body_pc = cur_pc
                if isinstance(stmt, ast.For) and isinstance(stmt.target, ast.Name):
                    body_pc = _constrain_for_range_target(
                        LoopIR(
                            header_id=-1,
                            body_entry_id=-1,
                            body_ids=(),
                            exit_id=None,
                            node_id=id(stmt),
                            kind="for",
                            modified_vars=frozenset(),
                            decreases=(),
                            invariants=(),
                            location=SourceLocation.from_node(fn.filename, stmt),
                            stmt=stmt,
                        ),
                        loop_env,
                        body_pc,
                        ctx,
                        mod,
                        fn_sid,
                    )
                _scan_target_subscripts(stmt.target, body_pc, loop_env, True)
                _walk(stmt.body, body_pc, dict(loop_env), True)
                _walk(stmt.orelse, cur_pc, dict(loop_env), True)
                cur_env = loop_env
                cur_over = True
            elif isinstance(stmt, ast.While):
                loop_env = dict(cur_env)
                _havoc_stmt(stmt, loop_env, True)
                _scan_expr(stmt.test, cur_pc, loop_env, True)
                tsv, t_err = encode_expr_checked(stmt.test, loop_env, ctx, cur_pc)
                tb = truthy_bool(tsv) if (tsv is not None and not t_err) else None
                body_pc = conjoin(cur_pc, tb) if tb is not None else cur_pc
                _walk(stmt.body, body_pc, dict(loop_env), True)
                _walk(stmt.orelse, cur_pc, dict(loop_env), True)
                cur_env = loop_env
                cur_over = True
            elif isinstance(stmt, (ast.With, ast.AsyncWith)):
                for item in stmt.items:
                    cur_over = _scan_expr(item.context_expr, cur_pc, cur_env, cur_over)
                    if item.optional_vars is not None:
                        cur_over = _scan_target_subscripts(item.optional_vars, cur_pc, cur_env, cur_over)
                        for tname, _ in collect_target_names(item.optional_vars):
                            cur_env.pop(tname, None)
                cur_over = True
                cur_pc, cur_env, w_term, cur_over = _walk(stmt.body, cur_pc, cur_env, cur_over)
                if w_term:
                    _mark_dead(stmts[idx + 1 :])
                    return (cur_pc, cur_env, True, cur_over)
            elif isinstance(stmt, (ast.Try, ast.TryStar)):
                b_pc, b_env, b_term, _ = _walk(stmt.body, cur_pc, dict(cur_env), cur_over)
                exc_env = dict(cur_env)
                b_mod = collect_modified_vars(
                    stmt.body, alias_map=_alias_for(exc_env, True), callee_mutates_arg=callee_mut
                )
                _havoc_names_in_env(b_mod, exc_env, ctx, "exc")
                for h in stmt.handlers:
                    if h.type is not None:
                        _scan_expr(h.type, cur_pc, dict(exc_env), True)
                    h_env = dict(exc_env)
                    if h.name is not None:
                        h_env.pop(h.name, None)
                    _walk(h.body, cur_pc, h_env, True)
                if stmt.orelse and not b_term:
                    _walk(stmt.orelse, b_pc, dict(b_env), True)
                fin_env = dict(cur_env)
                _havoc_stmt(stmt, fin_env, True)
                if stmt.finalbody:
                    _, _, f_term, _ = _walk(stmt.finalbody, cur_pc, dict(fin_env), True)
                    if f_term:
                        _mark_dead(stmts[idx + 1 :])
                        return (cur_pc, fin_env, True, True)
                cur_env = fin_env
                cur_over = True
            elif isinstance(stmt, ast.Match):
                cur_over = _scan_expr(stmt.subject, cur_pc, cur_env, cur_over)
                for case in stmt.cases:
                    c_env = dict(cur_env)
                    for pname, _ in collect_pattern_names(case.pattern):
                        c_env.pop(pname, None)
                    if case.guard is not None:
                        _scan_expr(case.guard, cur_pc, c_env, True)
                    _walk(case.body, cur_pc, c_env, True)
                _havoc_stmt(stmt, cur_env, True)
                cur_over = True
            elif isinstance(stmt, (ast.Break, ast.Continue)):
                _mark_dead(stmts[idx + 1 :])
                return (cur_pc, cur_env, True, cur_over)
            elif isinstance(stmt, (ast.Pass, ast.Global, ast.Nonlocal)):
                continue
            elif isinstance(stmt, (ast.Import, ast.ImportFrom)):
                for al in stmt.names:
                    if al.name != "*":
                        cur_env.pop(al.asname or al.name.split(".", 1)[0], None)
            elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for dec in stmt.decorator_list:
                    cur_over = _scan_expr(dec, cur_pc, cur_env, cur_over)
                for d in stmt.args.defaults:
                    cur_over = _scan_expr(d, cur_pc, cur_env, cur_over)
                for d in stmt.args.kw_defaults:
                    if d is not None:
                        cur_over = _scan_expr(d, cur_pc, cur_env, cur_over)
                cur_env.pop(stmt.name, None)
            elif isinstance(stmt, ast.ClassDef):
                for dec in stmt.decorator_list:
                    cur_over = _scan_expr(dec, cur_pc, cur_env, cur_over)
                for base in stmt.bases:
                    cur_over = _scan_expr(base, cur_pc, cur_env, cur_over)
                for kw in stmt.keywords:
                    cur_over = _scan_expr(kw.value, cur_pc, cur_env, cur_over)
                cur_env.pop(stmt.name, None)
            elif _TYPE_ALIAS_NODE is not None and isinstance(stmt, _TYPE_ALIAS_NODE):
                if isinstance(stmt.name, ast.Name):
                    cur_env.pop(stmt.name.id, None)
            else:
                walk_hints.append(
                    Hint(
                        code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                        message=f"Unsupported statement `{type(stmt).__name__}` on line {stmt.lineno}.",
                        location=SourceLocation.from_node(fn.filename, stmt),
                        suggestion="Rewrite using standard structured control flow.",
                    )
                )
                cur_over = True

        return (cur_pc, cur_env, False, cur_over)

    _walk(fn.node.body, pre, dict(param_syms), False)

    visited_ids = {id(gc.call_node) for gc in found}
    missed = [
        site for cid, site in target_sites.items() if cid not in visited_ids and cid not in dead_ids
    ]
    for site in missed:
        walk_hints.append(
            Hint(
                code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                message=(
                    f"Call `{ast.unparse(site.call_node)}` on line {site.location.line} "
                    "could not be traced with a static path guard."
                ),
                location=site.location,
                suggestion="Move the call into a directly guarded statement or branch.",
            )
        )
    return (found, _dedupe_hints(walk_hints))


# ---------------------------------------------------------------------------
# @terminates public entrypoint and verification helpers
# ---------------------------------------------------------------------------


def check_terminates(
    fn: ParsedFunction,
    mod: ParsedModule,
    spec: ParsedGuarantee,
    callgraph: CallGraph,
    stubs: StubRegistry,
    *,
    timeout_ms: int = 5_000,
    bmc_depth: int = 16,
    cfg: SSACFG | None = None,
    cfgs: Mapping[str, SSACFG] | None = None,
) -> CheckResult:
    """Prove all loops, recursive cycles, and callees reachable from ``fn`` halt."""
    return _check_terminates_impl(
        fn=fn,
        mod=mod,
        spec=spec,
        callgraph=callgraph,
        stubs=stubs,
        timeout_ms=timeout_ms,
        bmc_depth=bmc_depth,
        cfg=cfg,
        cfgs=cfgs,
        active=frozenset(),
    )


def _inconclusive_result(
    fn: ParsedFunction,
    hints: Sequence[Hint],
    fallback_loc: SourceLocation,
) -> CheckResult:
    deduped = _dedupe_hints(hints)
    first = deduped[0] if deduped else Hint(
        code=ReasonCode.UNSUPPORTED_CONSTRUCT,
        message=f"Could not prove termination for `{fn.qualname}`.",
        location=fallback_loc,
        suggestion="Provide `# decreases:` ranking annotations on loops and recursive functions.",
    )
    basis = (
        ProofBasis.SOLVER_TIMEOUT
        if first.code is ReasonCode.SOLVER_TIMEOUT
        else ProofBasis.SOLVER_UNKNOWN
        if first.code is ReasonCode.SOLVER_UNKNOWN
        else ProofBasis.UNPROVEN_SUBSET
    )
    return CheckResult(
        function=fn.name,
        qualname=fn.qualname,
        guarantee="terminates",
        outcome=Outcome.INCONCLUSIVE,
        proof_basis=basis,
        reason_code=first.code,
        message=f"Cannot verify @terminates: {first.message}",
        location=first.location,
        hints=tuple(deduped or (first,)),
    )


def _check_terminates_impl(
    *,
    fn: ParsedFunction,
    mod: ParsedModule,
    spec: ParsedGuarantee,
    callgraph: CallGraph,
    stubs: StubRegistry,
    timeout_ms: int,
    bmc_depth: int,
    cfg: SSACFG | None,
    cfgs: Mapping[str, SSACFG] | None,
    active: frozenset[str],
) -> CheckResult:
    require_z3()
    if mod.scope is None:
        return _inconclusive_result(
            fn,
            [
                Hint(
                    code=ReasonCode.SYNTAX_ERROR,
                    message=f"Module scope is unavailable for `{fn.qualname}`.",
                    location=fn.location,
                    suggestion="Fix syntax errors in the module before verifying `@terminates`.",
                )
            ],
            spec.location,
        )

    key = callgraph.key_for_function(fn)
    scc = callgraph.scc_of(key)
    scc_set = set(scc)
    is_rec = callgraph.is_recursive(key)
    next_active = active | scc_set
    hints: list[Hint] = []

    # 1. Verify recursion ranking across the entire SCC when recursive.
    if is_rec:
        rec_ref = verify_recursion_termination(
            fn=fn,
            mod=mod,
            scc=scc,
            callgraph=callgraph,
            stubs=stubs,
            timeout_ms=timeout_ms,
            hints=hints,
        )
        if rec_ref is not None:
            return rec_ref

    # 2. Verify loops, unsupported statements, and non-SCC callees for EVERY member of the SCC.
    members_to_check = list(scc) if (is_rec and key in callgraph.functions) else [key]
    for member_key in members_to_check:
        if member_key == key:
            m_fn, m_mod = fn, mod
            m_cfg = cfg if cfg is not None else lookup_cfg(fn, mod, cfgs)
        elif member_key in callgraph.functions:
            m_fn, m_mod = callgraph.functions[member_key]
            m_cfg = lookup_cfg(m_fn, m_mod, cfgs)
        else:
            continue

        if m_mod.scope is None:
            hints.append(
                Hint(
                    code=ReasonCode.SYNTAX_ERROR,
                    message=f"Module scope is unavailable for SCC member `{m_fn.qualname}`.",
                    location=m_fn.location,
                    suggestion="Ensure all modules parse cleanly.",
                )
            )
            continue

        unsup = unsupported_cfg_hints(m_cfg)
        if unsup:
            hints.extend(unsup)

        base_ctx = make_encode_context(m_fn, m_mod, stubs, callgraph)
        param_syms, pre, req_hints = build_param_pre(m_fn, base_ctx)
        has_bad_requires = bool(req_hints)
        hints.extend(req_hints)

        # Check every loop recorded on Stage 3 `SSACFG.loops` (avoiding nested-def bodies).
        for loop_ir in m_cfg.loops:
            if loop_ir.kind == "while":
                res = verify_while_termination(
                    fn=m_fn,
                    mod=m_mod,
                    cfg=m_cfg,
                    cfgs=cfgs,
                    loop_ir=loop_ir,
                    callgraph=callgraph,
                    stubs=stubs,
                    timeout_ms=timeout_ms,
                    bmc_depth=bmc_depth,
                    hints=hints,
                    allow_refute=(member_key == key and not has_bad_requires),
                )
                if res is not None:
                    return res
            else:
                res = _verify_for_termination(
                    fn=m_fn,
                    mod=m_mod,
                    cfg=m_cfg,
                    cfgs=cfgs,
                    loop_ir=loop_ir,
                    param_syms=param_syms,
                    pre=pre,
                    ctx=base_ctx,
                    callgraph=callgraph,
                    stubs=stubs,
                    timeout_ms=timeout_ms,
                    bmc_depth=bmc_depth,
                    hints=hints,
                    allow_refute=(member_key == key and not has_bad_requires),
                )
                if res is not None:
                    return res

        # Check non-SCC callees and verify their `@requires` preconditions at every call site.
        callee_ref = _verify_non_scc_callees(
            root_fn=fn,
            m_fn=m_fn,
            m_mod=m_mod,
            m_key=member_key,
            scc_set=scc_set,
            param_syms=param_syms,
            pre=pre,
            base_ctx=base_ctx,
            callgraph=callgraph,
            stubs=stubs,
            timeout_ms=timeout_ms,
            bmc_depth=bmc_depth,
            cfgs=cfgs,
            active=next_active,
            hints=hints,
            is_root=(member_key == key and not has_bad_requires),
        )
        if callee_ref is not None:
            return callee_ref

    if hints:
        return _inconclusive_result(fn, hints, spec.location)

    return CheckResult(
        function=fn.name,
        qualname=fn.qualname,
        guarantee="terminates",
        outcome=Outcome.VERIFIED,
        proof_basis=ProofBasis.DEDUCTIVE_SMT,
        message=f"Verified @terminates for `{fn.qualname}`.",
        location=spec.location,
    )


def _verify_non_scc_callees(
    *,
    root_fn: ParsedFunction,
    m_fn: ParsedFunction,
    m_mod: ParsedModule,
    m_key: str,
    scc_set: AbstractSet[str],
    param_syms: Mapping[str, SymVal],
    pre: Any,
    base_ctx: EncodeContext,
    callgraph: CallGraph,
    stubs: StubRegistry,
    timeout_ms: int,
    bmc_depth: int,
    cfgs: Mapping[str, SSACFG] | None,
    active: frozenset[str],
    hints: list[Hint],
    is_root: bool,
) -> CheckResult | None:
    sites_needing_pre: dict[int, CallSite] = {}
    callee_fn_for_site: dict[int, tuple[ParsedFunction, ParsedModule]] = {}
    fn_sid = id(m_fn.node)

    for site in callgraph.call_sites(m_key):
        if site.resolved.is_shadowed_builtin:
            hints.append(
                Hint(
                    code=ReasonCode.SHADOWED_BUILTIN,
                    message=f"Call `{ast.unparse(site.call_node)}` shadows a Python builtin on line {site.location.line}.",
                    location=site.location,
                    suggestion="Avoid shadowing builtin names in verified functions.",
                )
            )
            continue

        if site.callee_key is None:
            hints.append(
                Hint(
                    code=ReasonCode.DYNAMIC_CALL,
                    message=f"Unresolved or dynamic call `{ast.unparse(site.call_node)}` cannot be proved to terminate.",
                    location=site.location,
                    suggestion="Replace dynamic dispatch with a statically resolved annotated callee.",
                )
            )
            continue

        if site.callee_key in scc_set:
            continue

        # Check callback/hook kwargs (e.g. `key=fn`, `cls=CustomDecoder`) for unverified callables.
        cb_names = callback_kwargs_for(site.callee_key)
        for kw in site.call_node.keywords:
            if (
                kw.arg in cb_names
                and not isinstance(kw.value, ast.Lambda)
                and not (isinstance(kw.value, ast.Constant) and kw.value.value is None)
            ):
                if m_mod.scope is not None:
                    kref = m_mod.scope.resolve_call(kw.value, fn_sid)
                    kkey = callgraph.canonical_to_key.get(kref.canonical or "", kref.canonical)
                    k_ok = False
                    if kkey and kkey in callgraph.functions:
                        k_ok = bool(callgraph.functions[kkey][0].get_guarantees(GuaranteeKind.TERMINATES))
                    elif kkey:
                        kstub = stubs.lookup(kkey)
                        k_ok = kstub is not None and kstub.has(GuaranteeKind.TERMINATES)
                    if not k_ok:
                        hints.append(
                            Hint(
                                code=ReasonCode.MISSING_CALLEE_SPEC,
                                message=f"Callback argument `{kw.arg}={ast.unparse(kw.value)}` on line {site.location.line} lacks `@terminates`.",
                                location=site.location,
                                suggestion="Annotate the callback with `@terminates`, pass `None`, or use an inline lambda.",
                            )
                        )

        if site.callee_key in callgraph.functions:
            callee_fn, callee_mod = callgraph.functions[site.callee_key]
            if callee_fn.get_guarantees(GuaranteeKind.REQUIRES):
                sites_needing_pre[id(site.call_node)] = site
                callee_fn_for_site[id(site.call_node)] = (callee_fn, callee_mod)
            if callee_fn.get_guarantees(GuaranteeKind.TERMINATES):
                continue
            if callee_fn.is_private and callee_mod.filename == m_fn.filename:
                if site.callee_key in active:
                    hints.append(
                        Hint(
                            code=ReasonCode.MISSING_DECREASES,
                            message=f"Recursive helper `{callee_fn.qualname}` lacks `@terminates` annotation.",
                            location=site.location,
                            suggestion=f"Annotate `{callee_fn.qualname}` with `@terminates` and `# decreases:`.",
                        )
                    )
                    continue
                sub = _check_terminates_impl(
                    fn=callee_fn,
                    mod=callee_mod,
                    spec=ParsedGuarantee(
                        kind=GuaranteeKind.TERMINATES,
                        location=site.location,
                        node=site.call_node,
                    ),
                    callgraph=callgraph,
                    stubs=stubs,
                    timeout_ms=timeout_ms,
                    bmc_depth=bmc_depth,
                    cfg=None,
                    cfgs=cfgs,
                    active=active,
                )
                if sub.outcome is Outcome.REFUTED:
                    if is_root and _is_call_site_definitely_reachable(
                        m_fn, m_mod, site, param_syms, pre, base_ctx, callgraph, stubs, timeout_ms
                    ):
                        return CheckResult(
                            function=root_fn.name,
                            qualname=root_fn.qualname,
                            guarantee="terminates",
                            outcome=Outcome.REFUTED,
                            proof_basis=sub.proof_basis,
                            reason_code=sub.reason_code,
                            message=(
                                f"Refuted @terminates: calls non-terminating helper "
                                f"`{callee_fn.qualname}` at line {site.location.line}."
                            ),
                            location=site.location,
                            counterexample=sub.counterexample,
                        )
                    hints.append(
                        Hint(
                            code=sub.reason_code or ReasonCode.NON_TERMINATING,
                            message=f"Helper `{callee_fn.qualname}` called on line {site.location.line} may not terminate: {sub.message}",
                            location=site.location,
                            suggestion=f"Fix termination of `{callee_fn.qualname}`.",
                        )
                    )
                elif sub.outcome is Outcome.INCONCLUSIVE:
                    hints.extend(sub.hints)
                continue
            hints.append(
                Hint(
                    code=ReasonCode.MISSING_CALLEE_SPEC,
                    message=f"Callee `{callee_fn.qualname}` lacks `@terminates` annotation.",
                    location=site.location,
                    suggestion=f"Annotate `{callee_fn.qualname}` with `@terminates`.",
                )
            )
            continue

        stub = stubs.lookup(site.callee_key)
        if stub is not None:
            if stub.function.get_guarantees(GuaranteeKind.REQUIRES):
                sites_needing_pre[id(site.call_node)] = site
                callee_fn_for_site[id(site.call_node)] = (stub.function, m_mod)
            if stub.has(GuaranteeKind.TERMINATES):
                continue
            hints.append(
                Hint(
                    code=ReasonCode.MISSING_CALLEE_SPEC,
                    message=f"Stub `{stub.canonical_name}` does not assert `@terminates`.",
                    location=site.location,
                    suggestion=f"Add `@terminates` to `{stub.canonical_name}` in its `.guarantees.pyi` stub if guaranteed to halt.",
                )
            )
            continue

        if site.resolved.kind == "builtin" and normalize_exc_name(site.callee_key) in BUILTIN_EXCEPTION_NAMES:
            continue

        hints.append(
            Hint(
                code=ReasonCode.MISSING_CALLEE_SPEC,
                message=f"External or unstubbed callee `{site.callee_key}` lacks a `@terminates` stub.",
                location=site.location,
                suggestion=f"Provide a `.guarantees.pyi` stub declaring `@terminates` for `{site.callee_key}`.",
            )
        )

    if sites_needing_pre:
        ctx_pre = make_encode_context(m_fn, m_mod, stubs, callgraph)
        ps_p, pr_p, sh_p = build_param_pre(m_fn, ctx_pre)
        if sh_p:
            hints.extend(sh_p)
            return None
        guarded, g_hints = collect_guarded_calls(
            fn=m_fn,
            mod=m_mod,
            target_sites=sites_needing_pre,
            param_syms=ps_p,
            pre=pr_p,
            ctx=ctx_pre,
            callgraph=callgraph,
            stubs=stubs,
        )
        hints.extend(g_hints)
        for gc in guarded:
            c_fn, c_mod = callee_fn_for_site[id(gc.call_node)]
            bound, b_err = bind_call_args_smt(
                gc.call_node, c_fn, c_mod, m_mod, fn_sid, gc.env, ctx_pre, gc.path_cond
            )
            if bound is None:
                hints.append(
                    Hint(
                        code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                        message=(
                            f"Could not bind arguments to check `@requires` of `{c_fn.qualname}` "
                            f"on line {gc.call_node.lineno}: {b_err}."
                        ),
                        location=SourceLocation.from_node(m_fn.filename, gc.call_node),
                        suggestion="Pass SMT-encodable non-variadic arguments at this call site.",
                    )
                )
                continue
            req_err = verify_callee_requires_at_site(
                callee_fn=c_fn,
                callee_mod=c_mod,
                bound=bound,
                call_node=gc.call_node,
                call_pc=gc.path_cond,
                ctx=ctx_pre,
                caller_fn=m_fn,
                timeout_ms=timeout_ms,
            )
            if req_err is not None:
                hints.append(req_err)
    return None


def _is_call_site_definitely_reachable(
    fn: ParsedFunction,
    mod: ParsedModule,
    site: CallSite,
    param_syms: Mapping[str, SymVal],
    pre: Any,
    ctx: EncodeContext,
    callgraph: CallGraph,
    stubs: StubRegistry,
    timeout_ms: int,
) -> bool:
    guarded, g_hints = collect_guarded_calls(
        fn=fn,
        mod=mod,
        target_sites={id(site.call_node): site},
        param_syms=param_syms,
        pre=pre,
        ctx=ctx,
        callgraph=callgraph,
        stubs=stubs,
    )
    if g_hints:
        return False
    for gc in guarded:
        if not gc.overapprox:
            _, def_sat = _is_path_sat(gc.path_cond, ctx.axioms, timeout_ms)
            if def_sat:
                return True
    return False


def verify_while_termination(
    *,
    fn: ParsedFunction,
    mod: ParsedModule,
    cfg: SSACFG,
    cfgs: Mapping[str, SSACFG] | None,
    loop_ir: LoopIR,
    callgraph: CallGraph,
    stubs: StubRegistry,
    timeout_ms: int,
    bmc_depth: int,
    hints: list[Hint],
    allow_refute: bool = True,
) -> CheckResult | None:
    """Verify termination of a single ``while`` ``LoopIR`` via ranking decrease over ``cfg``.

    Invalid candidate ``# decreases:`` expressions emit ``INCONCLUSIVE`` (appended to
    ``hints``) rather than ``REFUTED``, because rejecting a ranking witness does not
    prove divergence. Only provably reachable non-exiting ``while True`` or unmodified
    condition loops emit ``REFUTED``.
    """
    z3 = require_z3()
    loop = loop_ir.stmt
    assert isinstance(loop, ast.While)
    loc = loop_ir.location

    ctx = make_encode_context(fn, mod, stubs, callgraph)
    ps, pr, sh = build_param_pre(fn, ctx)
    if sh:
        hints.extend(sh)
        return None

    entry_states = infer_loop_entry_states(
        fn=fn,
        mod=mod,
        cfg=cfg,
        target_loop=loop_ir,
        param_syms=ps,
        pre=pr,
        ctx=ctx,
        callgraph=callgraph,
        stubs=stubs,
        timeout_ms=timeout_ms,
        bmc_depth=bmc_depth,
        cfgs=cfgs,
    )
    if not entry_states:
        # Loop header is provably unreachable under `@requires` and enclosing guards.
        return None

    if _is_unconditional_while_true(loop):
        if allow_refute:
            for es in entry_states:
                if not es.overapprox:
                    _, def_sat = _is_path_sat(es.path_cond, ctx.axioms, timeout_ms)
                    if def_sat and not _stmts_may_raise(loop.body):
                        return CheckResult(
                            function=fn.name,
                            qualname=fn.qualname,
                            guarantee="terminates",
                            outcome=Outcome.REFUTED,
                            proof_basis=ProofBasis.COUNTEREXAMPLE_STATIC,
                            reason_code=ReasonCode.NON_TERMINATING,
                            message=f"Refuted @terminates: unconditional infinite `while True` loop on line {loc.line}.",
                            location=loc,
                            counterexample=Counterexample(
                                branch_path=(fn.qualname, f"while True@L{loc.line}")
                            ),
                        )
        hints.append(
            Hint(
                code=ReasonCode.NON_TERMINATING,
                message=f"`while True` loop without exit on line {loc.line} cannot be proved to terminate.",
                location=loc,
                suggestion="Add an explicit `break`/`return` condition and a `# decreases:` annotation.",
            )
        )
        return None

    anns = fn.loop_annotations.get(loop_ir.node_id)
    if anns is None or not anns.decreases:
        if allow_refute and not has_loop_exit(loop.body) and not _stmts_may_raise(loop.body):
            test_vars = load_names(loop.test)
            for es in entry_states:
                if es.overapprox:
                    continue
                alias_map = build_alias_map(es.env, fn.node.body, include_syntactic=True)
                mod_vars = collect_modified_vars(
                    _loop_modified_stmts(loop),
                    alias_map=alias_map,
                    callee_mutates_arg=make_callee_mutates_fn(fn, mod, callgraph, stubs),
                    mod=mod,
                    scope_id=id(fn.node),
                )
                if test_vars and not (test_vars & mod_vars):
                    tsv, t_err = encode_expr_checked(loop.test, es.env, ctx, es.path_cond)
                    if tsv is not None and not t_err and (tb := truthy_bool(tsv)) is not None:
                        s = make_solver(timeout_ms)
                        for ax in ctx.axioms:
                            s.add(ax)
                        s.add(es.path_cond, tb)
                        verdict, _, _ = safe_solver_check(s, z3)
                        if verdict == z3.sat:
                            inputs = extract_inputs(s.model(), ps)
                            return CheckResult(
                                function=fn.name,
                                qualname=fn.qualname,
                                guarantee="terminates",
                                outcome=Outcome.REFUTED,
                                proof_basis=ProofBasis.COUNTEREXAMPLE_SMT,
                                reason_code=ReasonCode.NON_TERMINATING,
                                message=(
                                    f"Refuted @terminates: `while` condition on line {loc.line} "
                                    f"is never modified by the loop body (e.g. {fmt_inputs(inputs)})."
                                ),
                                location=loc,
                                counterexample=Counterexample(inputs=inputs),
                            )
        hints.append(
            Hint(
                code=ReasonCode.MISSING_DECREASES,
                message=f"`while` loop at line {loc.line} lacks a `# decreases: <expr>` ranking annotation.",
                location=loc,
                suggestion="Add `# decreases: <non_negative_int_expr>` immediately inside or above the `while` header.",
            )
        )
        return None

    dup_err = check_single_decreases(anns.decreases, f"`while` loop at line {loc.line}")
    if dup_err is not None:
        hints.append(dup_err)
        return None
    rank_c = anns.decreases[0]

    for es in entry_states:
        havoc_env, _ = havoc_loop_env(
            stmts=_loop_modified_stmts(loop),
            entry_env=es.env,
            ctx=ctx,
            fn=fn,
            mod=mod,
            callgraph=callgraph,
            stubs=stubs,
            prefix="rk",
            include_syntactic_aliases=es.overapprox,
        )

        inv_clauses: list[Any] = []
        if anns.invariants:
            inv_err = verify_while_invariants_sound(
                fn=fn,
                mod=mod,
                cfg=cfg,
                cfgs=cfgs,
                loop_ir=loop_ir,
                invariants=anns.invariants,
                entry_states=[es],
                havoc_env=havoc_env,
                base_pre=es.path_cond,
                ctx=ctx,
                stubs=stubs,
                timeout_ms=timeout_ms,
                bmc_depth=bmc_depth,
            )
            if inv_err is not None:
                hints.append(inv_err)
                return None
            for ic in anns.invariants:
                isv, i_hints = encode_expr_checked(ic.expr, havoc_env, ctx, es.path_cond)
                if isv is None or i_hints or (ib := truthy_bool(isv)) is None:
                    hints.append(
                        i_hints[0]
                        if i_hints
                        else Hint(
                            code=ReasonCode.INVALID_INVARIANT,
                            message=f"Could not encode `# invariant: {ic.raw_expr}` on line {ic.location.line}.",
                            location=ic.location,
                            suggestion="Write a boolean expression over typed local variables.",
                        )
                    )
                    return None
                inv_clauses.append(ib)
        inv_k = z3.And(*inv_clauses) if inv_clauses else z3.BoolVal(True)
        # Entry path constraints hold on unmodified variables because modified ones are fresh.
        iter_base = conjoin(es.path_cond, inv_k)

        tsv, t_hints = encode_expr_checked(loop.test, havoc_env, ctx, iter_base)
        if tsv is None or t_hints or (cond_k := truthy_bool(tsv)) is None:
            hints.append(
                t_hints[0]
                if t_hints
                else Hint(
                    code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                    message=f"Could not encode `while` condition on line {loc.line}.",
                    location=loc,
                    suggestion="Use integer/comparison loop conditions.",
                )
            )
            return None

        iter_pc = conjoin(iter_base, cond_k)
        rk_sv, rk_hints = encode_expr_checked(rank_c.expr, havoc_env, ctx, iter_pc)
        if rk_sv is None or rk_hints or not isinstance(rk_sv.typ, IntType):
            hints.append(
                rk_hints[0]
                if rk_hints
                else Hint(
                    code=ReasonCode.INVALID_ANNOTATION_COMMENT,
                    message=f"Ranking expression `# decreases: {rank_c.raw_expr}` must evaluate to an `int`.",
                    location=rank_c.location,
                    suggestion="Supply a non-negative integer expression, e.g. `# decreases: high - low`.",
                )
            )
            return None

        # Check 1: Non-negativity (iter_pc => rank >= 0)
        s_neg = make_solver(timeout_ms)
        for ax in ctx.axioms:
            s_neg.add(ax)
        s_neg.add(iter_pc, rk_sv.val < 0)
        vn, unk_rc, unk_msg = safe_solver_check(s_neg, z3)
        if vn == z3.sat:
            rv = s_neg.model().eval(rk_sv.val, model_completion=True)
            hints.append(
                Hint(
                    code=ReasonCode.NEGATIVE_RANK,
                    message=(
                        f"Ranking expression `{rank_c.raw_expr}` on line {rank_c.location.line} "
                        f"can be negative ({rv}) while loop condition holds."
                    ),
                    location=rank_c.location,
                    suggestion="Add an `# invariant:` bounding the rank >= 0 or shift the expression upward.",
                )
            )
            return None
        if vn == z3.unknown:
            hints.append(
                Hint(
                    code=unk_rc or ReasonCode.SOLVER_UNKNOWN,
                    message=f"Could not prove `{rank_c.raw_expr} >= 0`: {unk_msg}",
                    location=rank_c.location,
                    suggestion="Simplify the ranking expression or increase `--timeout-ms`.",
                )
            )
            return None

        # Check 2: Strict decrease on every back-edge (normal fall-through and `continue`)
        b_in = _PathState(
            path_cond=iter_pc,
            env=dict(havoc_env),
            branch_path=(fn.qualname, f"while@L{loc.line}"),
        )
        b_out, body_diags = run_loop_body_checked(
            fn=fn,
            mod=mod,
            cfg=cfg,
            cfgs=cfgs,
            loop_ir=loop_ir,
            in_state=b_in,
            global_pre=pr,
            ctx=ctx,
            stubs=stubs,
            timeout_ms=timeout_ms,
            bmc_depth=bmc_depth,
        )
        if body_diags:
            hints.extend(body_diags)
            return None

        for bs in b_out:
            if bs.status not in ("normal", "continue"):
                continue
            rn_sv, rn_hints = encode_expr_checked(rank_c.expr, bs.env, ctx, bs.path_cond)
            if rn_sv is None or rn_hints or not isinstance(rn_sv.typ, IntType):
                hints.append(
                    rn_hints[0]
                    if rn_hints
                    else Hint(
                        code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                        message=f"Could not encode updated rank `{rank_c.raw_expr}` on back-edge.",
                        location=rank_c.location,
                        suggestion="Keep ranking variables strictly typed `int` inside the loop.",
                    )
                )
                return None
            s_dec = make_solver(timeout_ms)
            for ax in ctx.axioms:
                s_dec.add(ax)
            s_dec.add(bs.path_cond, rn_sv.val >= rk_sv.val)
            vd, unk_rc, unk_msg = safe_solver_check(s_dec, z3)
            if vd == z3.sat:
                hints.append(
                    Hint(
                        code=ReasonCode.NON_DECREASING_RANK,
                        message=(
                            f"Ranking expression `{rank_c.raw_expr}` could not be proved to strictly "
                            f"decrease on every back-edge of line {loc.line}."
                        ),
                        location=rank_c.location,
                        suggestion="Choose a valid ranking expression, ensure loop progress, or strengthen `# invariant:`.",
                    )
                )
                return None
            if vd == z3.unknown:
                hints.append(
                    Hint(
                        code=unk_rc or ReasonCode.SOLVER_UNKNOWN,
                        message=f"Could not verify strict decrease of `{rank_c.raw_expr}`: {unk_msg}",
                        location=rank_c.location,
                        suggestion="Simplify non-linear rank updates or increase `--timeout-ms`.",
                    )
                )
                return None

        stab_err = check_loop_type_stability(
            havoc_env,
            b_out,
            [loop.test, rank_c.expr, *(ic.expr for ic in anns.invariants)],
            ctx.axioms,
            loc,
            timeout_ms,
        )
        if stab_err is not None:
            hints.append(stab_err)
            return None

    return None


def _is_unconditional_while_true(loop: ast.While) -> bool:
    return (
        isinstance(loop.test, ast.Constant)
        and bool(loop.test.value) is True
        and not has_loop_exit(loop.body)
    )


def _is_nonzero_num_const(expr: ast.expr) -> bool:
    if isinstance(expr, ast.UnaryOp) and isinstance(expr.op, (ast.UAdd, ast.USub)):
        return _is_nonzero_num_const(expr.operand)
    return (
        isinstance(expr, ast.Constant)
        and isinstance(expr.value, (int, float))
        and not isinstance(expr.value, bool)
        and expr.value != 0
    )


def _stmts_may_raise(
    stmts: Sequence[ast.stmt], *, ignore_call: ast.Call | None = None
) -> bool:
    skip_ids: set[int] = set()
    if ignore_call is not None:
        skip_ids.add(id(ignore_call))
        cur: ast.AST = ignore_call.func
        while isinstance(cur, ast.Attribute):
            skip_ids.add(id(cur))
            cur = cur.value
    for node in iter_body_nodes(stmts):
        if id(node) in skip_ids:
            continue
        if isinstance(
            node,
            (
                ast.Call,
                ast.Attribute,
                ast.Assert,
                ast.Delete,
                ast.Subscript,
                ast.Await,
                ast.Yield,
                ast.YieldFrom,
            ),
        ):
            return True
        if isinstance(node, ast.BinOp):
            if isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)):
                if not _is_nonzero_num_const(node.right):
                    return True
            elif isinstance(node.op, (ast.Pow, ast.LShift, ast.RShift)):
                rc = const_int(node.right)
                if rc is None or rc < 0:
                    return True
        elif isinstance(node, ast.AugAssign):
            if isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)):
                if not _is_nonzero_num_const(node.value):
                    return True
            elif isinstance(node.op, (ast.Pow, ast.LShift, ast.RShift)):
                rc = const_int(node.value)
                if rc is None or rc < 0:
                    return True
    return False


# ---------------------------------------------------------------------------
# `for` loop finiteness & live-iterable mutation analysis
# ---------------------------------------------------------------------------


def _static_container_kind(
    name: str, fn: ParsedFunction, mod: ParsedModule, cfg: SSACFG
) -> str | None:
    """Classify a variable's container kind if statically known to be finite."""
    pt = cfg.param_types.get(name)
    if pt is not None:
        kind = _kind_from_static_type(pt)
        if kind is not None:
            return kind
    if mod.scope is None:
        return None
    fn_sc = mod.scope.get_scope(fn.node)
    raw = fn_sc.param_types.get(name) or fn_sc.var_types.get(name)
    if not raw or raw == "<ambiguous>":
        return None
    base = raw.split("[", 1)[0].strip().split(".")[-1]
    mapping = {
        "list": "list",
        "List": "list",
        "bytearray": "bytearray",
        "dict": "dict",
        "Dict": "dict",
        "set": "set",
        "Set": "set",
        "tuple": "tuple",
        "Tuple": "tuple",
        "frozenset": "frozenset",
        "FrozenSet": "frozenset",
        "str": "str",
        "bytes": "bytes",
        "Sequence": "sequence",
        "MutableSequence": "list",
        "Mapping": "mapping",
        "MutableMapping": "dict",
    }
    return mapping.get(base)


def _kind_from_static_type(typ: StaticType) -> str | None:
    if isinstance(typ, (ListType, EmptyListType)):
        return "list"
    if isinstance(typ, (DictType, EmptyDictType)):
        return "dict"
    if isinstance(typ, SetType):
        return "set"
    if isinstance(typ, FrozenSetType):
        return "frozenset"
    if isinstance(typ, TupleType):
        return "tuple"
    if isinstance(typ, StrType):
        return "str"
    if isinstance(typ, BytesType):
        return "bytes"
    if isinstance(typ, SequenceType):
        return "sequence"
    if isinstance(typ, MappingType):
        return "mapping"
    return None


def _analyze_iterable(
    expr: ast.expr, fn: ParsedFunction, mod: ParsedModule, cfg: SSACFG, scope_id: int
) -> _IterInfo:
    """Recursively prove finiteness and track live-aliased mutable roots of ``expr``."""
    assert mod.scope is not None
    if isinstance(expr, ast.Constant) and isinstance(expr.value, (str, bytes)):
        return _IterInfo(is_finite=True)

    if isinstance(expr, (ast.List, ast.Tuple, ast.Set)):
        for e in expr.elts:
            if isinstance(e, ast.Starred):
                sub = _analyze_iterable(e.value, fn, mod, cfg, scope_id)
                if not sub.is_finite:
                    return _IterInfo(is_finite=False)
        return _IterInfo(is_finite=True)

    if isinstance(expr, ast.Dict):
        for k, v in zip(expr.keys, expr.values):
            if k is None:
                sub = _analyze_iterable(v, fn, mod, cfg, scope_id)
                if not sub.is_finite:
                    return _IterInfo(is_finite=False)
        return _IterInfo(is_finite=True)

    if isinstance(expr, (ast.ListComp, ast.SetComp, ast.DictComp)):
        for gen in expr.generators:
            sub = _analyze_iterable(gen.iter, fn, mod, cfg, scope_id)
            if not sub.is_finite:
                return _IterInfo(is_finite=False)
        return _IterInfo(is_finite=True)

    if isinstance(expr, ast.Subscript) and isinstance(expr.slice, ast.Slice):
        sub = _analyze_iterable(expr.value, fn, mod, cfg, scope_id)
        if sub.is_finite:
            # Slice produces a fresh shallow snapshot container.
            return _IterInfo(is_finite=True)
        return _IterInfo(is_finite=False)

    if isinstance(expr, ast.Name):
        kind = _static_container_kind(expr.id, fn, mod, cfg)
        if kind in ("tuple", "frozenset", "str", "bytes"):
            return _IterInfo(is_finite=True)
        if kind in ("list", "dict", "set", "bytearray", "sequence", "mapping"):
            return _IterInfo(
                is_finite=True,
                live_roots=frozenset({expr.id}),
                live_root_types={expr.id: kind},
                is_forward_list_iter=(kind == "list"),
            )
        return _IterInfo(is_finite=False)

    if isinstance(expr, ast.Call):
        ref = mod.scope.resolve_call(expr.func, scope_id)
        if ref.is_shadowed_builtin:
            return _IterInfo(is_finite=False)
        canon = ref.canonical

        if canon == "builtins.range":
            if 1 <= len(expr.args) <= 3 and not expr.keywords and not any(
                isinstance(a, ast.Starred) for a in expr.args
            ):
                return _IterInfo(is_finite=True)
            return _IterInfo(is_finite=False)

        if canon in _SNAPSHOT_ITER_BUILTINS:
            if any(isinstance(a, ast.Starred) for a in expr.args):
                return _IterInfo(is_finite=False)
            if not expr.args:
                return _IterInfo(is_finite=True)
            if len(expr.args) == 1:
                inner = _analyze_iterable(expr.args[0], fn, mod, cfg, scope_id)
                if inner.is_finite:
                    # Fresh snapshot container decouples iteration from later mutations to the source.
                    return _IterInfo(is_finite=True)
            return _IterInfo(is_finite=False)

        if canon == "builtins.enumerate":
            if any(isinstance(a, ast.Starred) for a in expr.args):
                return _IterInfo(is_finite=False)
            target_arg: ast.expr | None = expr.args[0] if expr.args else None
            if target_arg is None:
                for kw in expr.keywords:
                    if kw.arg == "iterable":
                        target_arg = kw.value
                        break
            if target_arg is None:
                return _IterInfo(is_finite=False)
            return _analyze_iterable(target_arg, fn, mod, cfg, scope_id)

        if canon == "builtins.reversed":
            # In CPython, `reversed(list)` / `reversed(dict)` returns a live reverse iterator, NOT a snapshot.
            if len(expr.args) != 1 or isinstance(expr.args[0], ast.Starred) or expr.keywords:
                return _IterInfo(is_finite=False)
            inner = _analyze_iterable(expr.args[0], fn, mod, cfg, scope_id)
            return _IterInfo(
                is_finite=inner.is_finite,
                live_roots=inner.live_roots,
                live_root_types=inner.live_root_types,
                is_forward_list_iter=False,
            )

        if canon == "builtins.zip":
            if not expr.args or any(isinstance(a, ast.Starred) for a in expr.args):
                return _IterInfo(is_finite=not expr.args)
            roots: set[str] = set()
            rtypes: dict[str, str] = {}
            for a in expr.args:
                sub = _analyze_iterable(a, fn, mod, cfg, scope_id)
                if not sub.is_finite:
                    return _IterInfo(is_finite=False)
                roots.update(sub.live_roots)
                rtypes.update(sub.live_root_types)
            return _IterInfo(
                is_finite=True,
                live_roots=frozenset(roots),
                live_root_types=rtypes,
                is_forward_list_iter=False,
            )

        if isinstance(expr.func, ast.Attribute) and not expr.args and not expr.keywords:
            if expr.func.attr == "copy":
                inner = _analyze_iterable(expr.func.value, fn, mod, cfg, scope_id)
                if inner.is_finite:
                    return _IterInfo(is_finite=True)
            if expr.func.attr in ("keys", "values", "items"):
                inner = _analyze_iterable(expr.func.value, fn, mod, cfg, scope_id)
                if inner.is_finite and all(
                    t in ("dict", "mapping") for t in inner.live_root_types.values()
                ):
                    return _IterInfo(
                        is_finite=True,
                        live_roots=inner.live_roots,
                        live_root_types=inner.live_root_types,
                        is_forward_list_iter=False,
                    )

    return _IterInfo(is_finite=False)


def _verify_for_termination(
    *,
    fn: ParsedFunction,
    mod: ParsedModule,
    cfg: SSACFG,
    cfgs: Mapping[str, SSACFG] | None,
    loop_ir: LoopIR,
    param_syms: Mapping[str, SymVal],
    pre: Any,
    ctx: EncodeContext,
    callgraph: CallGraph,
    stubs: StubRegistry,
    timeout_ms: int,
    bmc_depth: int,
    hints: list[Hint],
    allow_refute: bool,
) -> CheckResult | None:
    loop = loop_ir.stmt
    loc = loop_ir.location
    if isinstance(loop, ast.AsyncFor):
        hints.append(
            Hint(
                code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                message=f"`async for` loop on line {loc.line} iterates an asynchronous stream with unknown length.",
                location=loc,
                suggestion="Bound iteration count explicitly or annotate stream finiteness.",
            )
        )
        return None

    info = _analyze_iterable(loop.iter, fn, mod, cfg, id(fn.node))
    if not info.is_finite:
        hints.append(
            Hint(
                code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                message=f"Cannot prove iterable `{ast.unparse(loop.iter)}` on line {loc.line} is finite.",
                location=loc,
                suggestion="Iterate over `range(...)` or a parameter annotated as `list[T]`/`tuple[T, ...]`/`dict`/`set`/`str`.",
            )
        )
        return None

    for root in sorted(info.live_roots):
        rkind = info.live_root_types.get(root, "unknown")
        mut = _find_iterable_mutation(
            iter_name=root,
            iter_kind=rkind,
            fn=fn,
            mod=mod,
            cfg=cfg,
            loop_body=loop.body,
            callgraph=callgraph,
            stubs=stubs,
        )
        if mut is None:
            continue
        is_uncond_must_grow, mloc, desc = mut
        if (
            allow_refute
            and is_uncond_must_grow
            and info.is_forward_list_iter
            and rkind == "list"
            and _can_list_loop_enter(
                fn, mod, cfg, cfgs, loop_ir, root, param_syms, pre, ctx, callgraph, stubs, timeout_ms, bmc_depth
            )
        ):
            return CheckResult(
                function=fn.name,
                qualname=fn.qualname,
                guarantee="terminates",
                outcome=Outcome.REFUTED,
                proof_basis=ProofBasis.COUNTEREXAMPLE_STATIC,
                reason_code=ReasonCode.MUTATED_ITERABLE,
                message=(
                    f"Refuted @terminates: `for` loop unconditionally grows iterated "
                    f"list `{root}` via {desc} on line {mloc.line}."
                ),
                location=mloc,
                counterexample=Counterexample(branch_path=(fn.qualname, f"grow {root}@L{mloc.line}")),
            )
        hints.append(
            Hint(
                code=ReasonCode.MUTATED_ITERABLE,
                message=f"Iterated container `{root}` (or an alias) may be mutated via {desc} on line {mloc.line}.",
                location=mloc,
                suggestion=f"Iterate over a snapshot `list({root})` instead of mutating during iteration.",
            )
        )
    return None


def _can_list_loop_enter(
    fn: ParsedFunction,
    mod: ParsedModule,
    cfg: SSACFG,
    cfgs: Mapping[str, SSACFG] | None,
    loop_ir: LoopIR,
    root: str,
    param_syms: Mapping[str, SymVal],
    pre: Any,
    ctx: EncodeContext,
    callgraph: CallGraph,
    stubs: StubRegistry,
    timeout_ms: int,
    bmc_depth: int,
) -> bool:
    """Return True when some non-overapproximated entry state allows ``len(root) >= 1``."""
    z3 = require_z3()
    entries = infer_loop_entry_states(
        fn=fn,
        mod=mod,
        cfg=cfg,
        target_loop=loop_ir,
        param_syms=param_syms,
        pre=pre,
        ctx=ctx,
        callgraph=callgraph,
        stubs=stubs,
        timeout_ms=timeout_ms,
        bmc_depth=bmc_depth,
        cfgs=cfgs,
    )
    for es in entries:
        if es.overapprox:
            continue
        sv = es.env.get(root)
        if sv is None or sv.length is None:
            continue
        _, def_sat = _is_path_sat(conjoin(es.path_cond, sv.length >= 1), ctx.axioms, timeout_ms)
        if def_sat:
            return True
    return False


def _find_iterable_mutation(
    *,
    iter_name: str,
    iter_kind: str,
    fn: ParsedFunction,
    mod: ParsedModule,
    cfg: SSACFG,
    loop_body: Sequence[ast.stmt],
    callgraph: CallGraph,
    stubs: StubRegistry,
) -> tuple[bool, SourceLocation, str] | None:
    """Detect direct, aliased, nested-container, slice, unbound, and callee mutations of ``iter_name``."""
    assert mod.scope is not None
    fn_sid = id(fn.node)
    fn_body = fn.node.body
    callee_mut = make_callee_mutates_fn(fn, mod, callgraph, stubs)

    # 1. Fixed-point computation of `must_aliases` (unconditional simple aliases),
    #    `may_aliases` (all possible direct aliases + same-kind parameters), and
    #    `holders` (containers that may store an alias of `iter_name` as an element).
    must_aliases: set[str] = {iter_name}
    reassigned: set[str] = set()
    assign_counts: dict[str, int] = {}
    for node in iter_body_nodes(fn_body):
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                for tname, _ in collect_target_names(tgt):
                    assign_counts[tname] = assign_counts.get(tname, 0) + 1
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            for tname, _ in collect_target_names(node.target):
                assign_counts[tname] = assign_counts.get(tname, 0) + 1
        elif isinstance(node, ast.NamedExpr):
            assign_counts[node.target.id] = assign_counts.get(node.target.id, 0) + 1
    for nm, cnt in assign_counts.items():
        if cnt > 1:
            reassigned.add(nm)
    if assign_counts.get(iter_name, 0) > 0:
        reassigned.add(iter_name)

    changed = True
    while changed:
        changed = False
        for stmt in fn_body:
            if isinstance(stmt, ast.Assign) and isinstance(stmt.value, ast.Name) and stmt.value.id in must_aliases:
                if stmt.value.id in reassigned and stmt.value.id != iter_name:
                    continue
                for tgt in stmt.targets:
                    if isinstance(tgt, ast.Name) and tgt.id not in reassigned and tgt.id not in must_aliases:
                        must_aliases.add(tgt.id)
                        changed = True
            elif (
                isinstance(stmt, ast.AnnAssign)
                and isinstance(stmt.target, ast.Name)
                and isinstance(stmt.value, ast.Name)
                and stmt.value.id in must_aliases
                and stmt.target.id not in reassigned
                and stmt.target.id not in must_aliases
            ):
                must_aliases.add(stmt.target.id)
                changed = True

    may_aliases: set[str] = set(must_aliases)
    holders: set[str] = set()

    # Different parameters of compatible mutable container kinds may alias at call time.
    explicit_names = [a.arg for a in explicit_param_nodes(fn)]
    if iter_name in explicit_names:
        for pname in explicit_names:
            if pname == iter_name:
                continue
            pkind = _static_container_kind(pname, fn, mod, cfg)
            if pkind is None or pkind == iter_kind or (
                iter_kind in ("list", "sequence") and pkind in ("list", "sequence")
            ) or (
                iter_kind in ("dict", "mapping") and pkind in ("dict", "mapping")
            ):
                # Scalar annotations cannot alias a mutable container.
                pt = flatten_optional_type(cfg.param_types.get(pname, parse_type_annotation(None)))
                if isinstance(pt, (IntType, StrType, BytesType, FrozenSetType)):
                    continue
                if isinstance(pt, TupleType) and all(
                    not is_mutable_container_type(e) for e in pt.elems
                ):
                    continue
                may_aliases.add(pname)
            elif pkind in ("list", "dict", "set", "tuple", "sequence", "mapping"):
                # Could hold `iter_name` as a nested element (e.g. `matrix: list[list[int]]`).
                holders.add(pname)

    def _classify_rhs(expr: ast.expr) -> tuple[bool, bool]:
        """Return ``(may_be_alias, may_be_holder)`` for ``expr``."""
        if isinstance(expr, ast.Name):
            return (expr.id in may_aliases, expr.id in holders)
        if isinstance(expr, ast.Subscript):
            if isinstance(expr.slice, ast.Slice):
                # Shallow slice creates a fresh outer list whose elements still alias the original.
                r = root_name(expr.value)
                is_h = r is not None and r in holders
                return (False, is_h)
            r = root_name(expr.value)
            if r is not None and (r in holders or r in may_aliases):
                return (True, True)
            return (False, False)
        if isinstance(expr, ast.Attribute):
            r = root_name(expr.value)
            if r is not None and (r in holders or r in may_aliases):
                return (True, True)
            return (False, False)
        if isinstance(expr, (ast.List, ast.Tuple, ast.Set)):
            for e in expr.elts:
                inner = e.value if isinstance(e, ast.Starred) else e
                a, h = _classify_rhs(inner)
                if a or h:
                    return (False, True)
            return (False, False)
        if isinstance(expr, ast.Dict):
            for v in expr.values:
                a, h = _classify_rhs(v)
                if a or h:
                    return (False, True)
            return (False, False)
        if isinstance(expr, ast.IfExp):
            a1, h1 = _classify_rhs(expr.body)
            a2, h2 = _classify_rhs(expr.orelse)
            return (a1 or a2, h1 or h2)
        if isinstance(expr, ast.BoolOp):
            any_a = any_h = False
            for v in expr.values:
                a, h = _classify_rhs(v)
                any_a = any_a or a
                any_h = any_h or h
            return (any_a, any_h)
        if isinstance(expr, ast.NamedExpr):
            return _classify_rhs(expr.value)
        if isinstance(expr, ast.BinOp) and isinstance(expr.op, (ast.Add, ast.Mult)):
            a1, h1 = _classify_rhs(expr.left)
            a2, h2 = _classify_rhs(expr.right)
            return (False, a1 or h1 or a2 or h2)
        if isinstance(expr, ast.Call):
            if isinstance(expr.func, ast.Attribute) and expr.func.attr == "copy":
                _, h = _classify_rhs(expr.func.value)
                return (False, h)
            ref = mod.scope.resolve_call(expr.func, fn_sid)
            if ref.canonical in _SNAPSHOT_ITER_BUILTINS:
                if expr.args:
                    _, h = _classify_rhs(expr.args[0])
                    return (False, h)
                return (False, False)
            if _call_returns_primitive(expr, ref.canonical, mod, callgraph):
                return (False, False)
            refs = load_names(expr)
            if refs & (may_aliases | holders):
                return (True, True)
        return (False, False)

    def _propagate_target(tgt: ast.AST, rhs: ast.expr) -> bool:
        added = False
        if (
            isinstance(tgt, (ast.Tuple, ast.List))
            and isinstance(rhs, (ast.Tuple, ast.List))
            and len(tgt.elts) == len(rhs.elts)
            and not any(isinstance(e, ast.Starred) for e in (*tgt.elts, *rhs.elts))
        ):
            for te, re in zip(tgt.elts, rhs.elts):
                if _propagate_target(te, re):
                    added = True
            return added
        is_a, is_h = _classify_rhs(rhs)
        if isinstance(tgt, ast.Subscript):
            r = root_name(tgt.value)
            if r is not None and (is_a or is_h) and r not in holders:
                holders.add(r)
                added = True
            return added
        if isinstance(tgt, ast.Attribute):
            r = root_name(tgt.value)
            if r is not None and (is_a or is_h) and r not in holders:
                holders.add(r)
                added = True
            return added
        for tname, _ in collect_target_names(tgt):
            if (is_a or (isinstance(tgt, (ast.Tuple, ast.List)) and is_h)) and tname not in may_aliases:
                may_aliases.add(tname)
                added = True
            if is_h and tname not in holders:
                holders.add(tname)
                added = True
        return added

    all_nodes = iter_body_nodes(fn_body)
    changed = True
    while changed:
        changed = False
        for node in all_nodes:
            if isinstance(node, ast.Assign):
                for tgt in node.targets:
                    if _propagate_target(tgt, node.value):
                        changed = True
            elif isinstance(node, ast.AnnAssign) and node.value is not None:
                if _propagate_target(node.target, node.value):
                    changed = True
            elif isinstance(node, ast.NamedExpr):
                if _propagate_target(node.target, node.value):
                    changed = True
            elif isinstance(node, ast.AugAssign):
                is_a, is_h = _classify_rhs(node.value)
                r = root_name(node.target)
                if r is not None and (is_a or is_h) and r not in holders:
                    holders.add(r)
                    changed = True
            elif isinstance(node, (ast.For, ast.AsyncFor)):
                ir = root_name(node.iter)
                if ir is not None and ir in holders:
                    for tname, _ in collect_target_names(node.target):
                        if tname not in may_aliases:
                            may_aliases.add(tname)
                            changed = True
                        if tname not in holders:
                            holders.add(tname)
                            changed = True
            elif isinstance(node, (ast.With, ast.AsyncWith)):
                for item in node.items:
                    if item.optional_vars is not None and _propagate_target(
                        item.optional_vars, item.context_expr
                    ):
                        changed = True
            elif isinstance(node, ast.Match):
                is_a, is_h = _classify_rhs(node.subject)
                if is_a or is_h:
                    for case in node.cases:
                        for pname, _ in collect_pattern_names(case.pattern):
                            if (is_a or is_h) and pname not in may_aliases:
                                may_aliases.add(pname)
                                changed = True
                            if is_h and pname not in holders:
                                holders.add(pname)
                                changed = True
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                if node.func.attr in ("append", "insert", "extend", "add", "update", "setdefault"):
                    recv_node: ast.expr | None = node.func.value
                    arg_slice = node.args
                    if is_unbound_container_call(node, mod, fn_sid):
                        recv_node = node.args[0] if node.args else None
                        arg_slice = node.args[1:]
                    rr = root_name(recv_node) if recv_node is not None else None
                    if rr is not None and rr not in holders:
                        if any(any(_classify_rhs(a)) for a in arg_slice):
                            holders.add(rr)
                            changed = True

    def _refers_to_iter_target(expr: ast.expr, *, strict_must: bool = False) -> bool:
        if isinstance(expr, ast.Name):
            return expr.id in (must_aliases if strict_must else may_aliases)
        if not strict_must and isinstance(expr, (ast.Subscript, ast.Attribute)):
            r = root_name(expr.value)
            return r is not None and r in holders
        return False

    def _target_has_slice_mutation(tgt: ast.AST) -> bool:
        if isinstance(tgt, (ast.Tuple, ast.List)):
            return any(_target_has_slice_mutation(e) for e in tgt.elts)
        if isinstance(tgt, ast.Starred):
            return _target_has_slice_mutation(tgt.value)
        return (
            isinstance(tgt, ast.Subscript)
            and isinstance(tgt.slice, ast.Slice)
            and _refers_to_iter_target(tgt.value)
        )

    def _target_has_del_mutation(tgt: ast.AST) -> bool:
        if isinstance(tgt, (ast.Tuple, ast.List)):
            return any(_target_has_del_mutation(e) for e in tgt.elts)
        return isinstance(tgt, ast.Subscript) and _refers_to_iter_target(tgt.value)

    def _body_has_shrinking_mutation() -> bool:
        for node in iter_body_nodes(loop_body):
            if isinstance(node, ast.Call):
                if isinstance(node.func, ast.Attribute) and node.func.attr in ("pop", "clear", "remove"):
                    if is_unbound_container_call(node, mod, fn_sid):
                        target_arg = node.args[0] if node.args else None
                        if target_arg is None:
                            for kw in node.keywords:
                                if kw.arg == "self":
                                    target_arg = kw.value
                                    break
                        if target_arg is not None and _refers_to_iter_target(target_arg):
                            return True
                    elif _refers_to_iter_target(node.func.value):
                        return True
            elif isinstance(node, ast.Delete):
                if any(_target_has_del_mutation(tgt) for tgt in node.targets):
                    return True
            elif isinstance(node, ast.Assign):
                if any(_target_has_slice_mutation(tgt) for tgt in node.targets):
                    return True
            elif isinstance(node, ast.AnnAssign) and node.value is not None:
                if _target_has_slice_mutation(node.target):
                    return True
            elif isinstance(node, ast.AugAssign):
                if _target_has_slice_mutation(node.target):
                    return True
        return False

    # 2. Check unconditional top-level growth on a `must_alias` before any control-flow exit.
    # Only prove definite non-termination when the loop body has no loop exits, no shrinking
    # mutations on any alias/holder, and no other potentially raising operations.
    body_can_stop_unconditionally = has_loop_exit(loop_body) or _body_has_shrinking_mutation()
    if not body_can_stop_unconditionally:
        for stmt in loop_body:
            if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
                call = stmt.value
                if isinstance(call.func, ast.Attribute) and call.func.attr in ("append", "insert"):
                    is_must_growth = False
                    if is_unbound_container_call(call, mod, fn_sid):
                        is_must_growth = bool(
                            call.args and _refers_to_iter_target(call.args[0], strict_must=True)
                        )
                    else:
                        is_must_growth = _refers_to_iter_target(call.func.value, strict_must=True)
                    if is_must_growth and not _stmts_may_raise(loop_body, ignore_call=call):
                        return (
                            True,
                            SourceLocation.from_node(fn.filename, stmt),
                            f"`{ast.unparse(call)}`",
                        )
            if _stmts_may_exit_early([stmt]) or isinstance(
                stmt, (ast.If, ast.Match, ast.Try, ast.TryStar, ast.For, ast.AsyncFor, ast.While)
            ):
                break

    # 3. Check ALL possible mutations anywhere inside `loop_body`.
    def _check_write_target(tgt: ast.AST, node_for_loc: ast.AST) -> tuple[bool, SourceLocation, str] | None:
        if isinstance(tgt, (ast.Tuple, ast.List)):
            for e in tgt.elts:
                hit = _check_write_target(e, node_for_loc)
                if hit is not None:
                    return hit
            return None
        if isinstance(tgt, ast.Starred):
            return _check_write_target(tgt.value, node_for_loc)
        if isinstance(tgt, ast.Subscript):
            if _refers_to_iter_target(tgt.value):
                if isinstance(tgt.slice, ast.Slice) or iter_kind not in ("list", "bytearray"):
                    return (
                        False,
                        SourceLocation.from_node(fn.filename, node_for_loc),
                        f"`{ast.unparse(node_for_loc)}`",
                    )
        return None

    for node in iter_body_nodes(loop_body):
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Attribute) and node.func.attr in MUTATING_CONTAINER_METHODS:
                if is_unbound_container_call(node, mod, fn_sid):
                    target_arg = node.args[0] if node.args else None
                    if target_arg is None:
                        for kw in node.keywords:
                            if kw.arg == "self":
                                target_arg = kw.value
                                break
                    if target_arg is not None and _refers_to_iter_target(target_arg):
                        return (
                            False,
                            SourceLocation.from_node(fn.filename, node),
                            f"`{ast.unparse(node)}`",
                        )
                elif _refers_to_iter_target(node.func.value):
                    return (
                        False,
                        SourceLocation.from_node(fn.filename, node),
                        f"`{ast.unparse(node)}`",
                    )
            # Check arbitrary callee that may mutate a passed alias or container holder.
            mut_idxs = callee_mut(node)
            if mut_idxs is None:
                passed = [
                    *(a.value if isinstance(a, ast.Starred) else a for a in node.args),
                    *(kw.value for kw in node.keywords),
                ]
                for arg_e in passed:
                    if load_names(arg_e) & (may_aliases | holders):
                        # Receiver-only mutators on an unrelated receiver (e.g. `other.append(arr)`)
                        # do not mutate `arr` itself; the new element reference is tracked in `holders`.
                        if (
                            isinstance(node.func, ast.Attribute)
                            and node.func.attr in ("append", "insert", "add")
                            and not is_unbound_container_call(node, mod, fn_sid)
                            and not _refers_to_iter_target(node.func.value)
                        ):
                            continue
                        return (
                            False,
                            SourceLocation.from_node(fn.filename, node),
                            f"`{ast.unparse(node)}`",
                        )
        elif isinstance(node, ast.AugAssign):
            if _refers_to_iter_target(node.target):
                return (
                    False,
                    SourceLocation.from_node(fn.filename, node),
                    f"`{ast.unparse(node)}`",
                )
            hit = _check_write_target(node.target, node)
            if hit is not None:
                return hit
        elif isinstance(node, ast.Assign):
            for tgt in node.targets:
                hit = _check_write_target(tgt, node)
                if hit is not None:
                    return hit
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            hit = _check_write_target(node.target, node)
            if hit is not None:
                return hit
        elif isinstance(node, ast.Delete):
            for tgt in node.targets:
                if isinstance(tgt, ast.Subscript) and _refers_to_iter_target(tgt.value):
                    return (
                        False,
                        SourceLocation.from_node(fn.filename, node),
                        f"`{ast.unparse(node)}`",
                    )
    return None


def _call_returns_primitive(
    call: ast.Call, canonical: str | None, mod: ParsedModule, callgraph: CallGraph
) -> bool:
    del call
    if not canonical:
        return False
    if canonical in (
        "builtins.len",
        "builtins.abs",
        "builtins.bool",
        "builtins.int",
        "builtins.float",
        "builtins.str",
        "builtins.bytes",
        "builtins.ord",
        "builtins.chr",
        "builtins.hash",
        "builtins.id",
        "builtins.isinstance",
        "builtins.issubclass",
        "builtins.all",
        "builtins.any",
        "builtins.callable",
        "builtins.repr",
    ):
        return True
    ckey = callgraph.canonical_to_key.get(canonical, canonical)
    if ckey in callgraph.functions:
        ret_ann = callgraph.functions[ckey][0].node.returns
        if ret_ann is not None and ast.unparse(ret_ann).split(".")[-1] in _PRIMITIVE_RETURN_NAMES:
            return True
    del mod
    return False


# ---------------------------------------------------------------------------
# Recursive SCC termination verification
# ---------------------------------------------------------------------------


def _has_unconditional_call_to(
    stmts: Sequence[ast.stmt],
    target_key: str,
    sites_by_id: Mapping[int, CallSite],
) -> bool:
    """Return True only when ``stmts`` is guaranteed to invoke ``target_key`` on every entry."""

    def _binop_may_raise(op: ast.operator, right: ast.expr) -> bool:
        if isinstance(op, (ast.Div, ast.FloorDiv, ast.Mod)):
            return True
        if isinstance(op, (ast.Pow, ast.LShift, ast.RShift)):
            rc = const_int(right)
            return rc is None or rc < 0 or rc > 60
        return False

    def _expr_may_raise_before(expr: ast.AST) -> bool:
        if isinstance(expr, ast.Lambda):
            return any(_expr_may_raise_before(d) for d in expr.args.defaults) or any(
                _expr_may_raise_before(d) for d in expr.args.kw_defaults if d is not None
            )
        if isinstance(expr, (ast.Call, ast.Attribute, ast.Subscript)):
            return True
        if isinstance(expr, ast.BinOp) and _binop_may_raise(expr.op, expr.right):
            return True
        return any(_expr_may_raise_before(ch) for ch in ast.iter_child_nodes(expr))

    def _expr_eager(expr: ast.AST) -> bool:
        if isinstance(expr, ast.Lambda):
            return any(_expr_eager(d) for d in expr.args.defaults) or any(
                _expr_eager(d) for d in expr.args.kw_defaults if d is not None
            )
        if isinstance(expr, ast.IfExp):
            if _expr_eager(expr.test):
                return True
            return _expr_eager(expr.body) and _expr_eager(expr.orelse)
        if isinstance(expr, ast.BoolOp):
            return bool(expr.values) and _expr_eager(expr.values[0])
        if isinstance(expr, ast.Compare):
            if _expr_eager(expr.left):
                return True
            if _expr_may_raise_before(expr.left):
                return False
            return bool(expr.comparators) and _expr_eager(expr.comparators[0])
        if isinstance(expr, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            return bool(expr.generators) and _expr_eager(expr.generators[0].iter)
        if isinstance(expr, ast.Call):
            if _expr_eager(expr.func):
                return True
            site = sites_by_id.get(id(expr))
            is_target_call = site is not None and site.callee_key == target_key
            if (
                is_target_call
                and isinstance(expr.func, ast.Attribute)
                and isinstance(expr.func.value, ast.Name)
            ):
                if _expr_may_raise_before(expr.func.value):
                    return False
            elif _expr_may_raise_before(expr.func):
                return False
            for a in expr.args:
                if _expr_eager(a):
                    return True
                if _expr_may_raise_before(a):
                    return False
            for kw in expr.keywords:
                if _expr_eager(kw.value):
                    return True
                if _expr_may_raise_before(kw.value):
                    return False
            return is_target_call
        return any(_expr_eager(ch) for ch in ast.iter_child_nodes(expr))

    for stmt in stmts:
        if isinstance(stmt, ast.If):
            if _expr_eager(stmt.test):
                return True
            if _expr_may_raise_before(stmt.test):
                return False
            t_hit = _has_unconditional_call_to(stmt.body, target_key, sites_by_id)
            e_hit = _has_unconditional_call_to(stmt.orelse, target_key, sites_by_id)
            if t_hit and e_hit:
                return True
            # Any conditional early exit acts as a potential base case guarding later code.
            if _stmts_may_exit_early(stmt.body) or _stmts_may_exit_early(stmt.orelse):
                return False
            continue
        if isinstance(stmt, (ast.Match, ast.Try, ast.TryStar)):
            if isinstance(stmt, ast.Match) and _expr_eager(stmt.subject):
                return True
            return False
        if isinstance(stmt, (ast.For, ast.AsyncFor)):
            return _expr_eager(stmt.iter)
        if isinstance(stmt, ast.While):
            return _expr_eager(stmt.test)
        if isinstance(stmt, (ast.With, ast.AsyncWith)):
            return bool(stmt.items) and _expr_eager(stmt.items[0].context_expr)
        if isinstance(stmt, ast.Assert):
            return _expr_eager(stmt.test)
        if isinstance(stmt, ast.Return):
            return stmt.value is not None and _expr_eager(stmt.value)
        if isinstance(stmt, ast.Raise):
            return (stmt.exc is not None and _expr_eager(stmt.exc)) or (
                stmt.cause is not None and _expr_eager(stmt.cause)
            )
        if isinstance(stmt, ast.Expr):
            if _expr_eager(stmt.value):
                return True
            if _expr_may_raise_before(stmt.value):
                return False
        elif isinstance(stmt, ast.Assign):
            if _expr_eager(stmt.value):
                return True
            if _expr_may_raise_before(stmt.value) or any(
                _expr_may_raise_before(t) for t in stmt.targets
            ):
                return False
        elif isinstance(stmt, ast.AugAssign):
            if _expr_may_raise_before(stmt.target):
                return False
            if _expr_eager(stmt.value):
                return True
            if _expr_may_raise_before(stmt.value) or _binop_may_raise(stmt.op, stmt.value):
                return False
        elif isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
            if _expr_eager(stmt.value):
                return True
            if _expr_may_raise_before(stmt.value) or _expr_may_raise_before(stmt.target):
                return False
        elif isinstance(stmt, (ast.Break, ast.Continue)):
            return False
    return False


def verify_recursion_termination(
    *,
    fn: ParsedFunction,
    mod: ParsedModule,
    scc: tuple[str, ...],
    callgraph: CallGraph,
    stubs: StubRegistry,
    timeout_ms: int,
    hints: list[Hint],
    allow_refute: bool = True,
) -> CheckResult | None:
    """Verify ranking non-negativity, strict decrease, and ``@requires`` across ``scc``.

    Invalid candidate ``# decreases:`` witnesses emit ``INCONCLUSIVE`` (appended to
    ``hints``) rather than ``REFUTED``.
    """
    z3 = require_z3()
    fn_key = callgraph.key_for_function(fn)
    scc_set = set(scc)

    if not fn.fn_decreases:
        fn_sites = {id(s.call_node): s for s in callgraph.call_sites(fn_key)}
        if allow_refute and _has_unconditional_call_to(fn.node.body, fn_key, fn_sites):
            ctx_sat = make_encode_context(fn, mod, stubs, callgraph)
            _, pre_sat, req_hints = build_param_pre(fn, ctx_sat)
            if not req_hints:
                _, def_sat = _is_path_sat(pre_sat, ctx_sat.axioms, timeout_ms)
                if def_sat:
                    return CheckResult(
                        function=fn.name,
                        qualname=fn.qualname,
                        guarantee="terminates",
                        outcome=Outcome.REFUTED,
                        proof_basis=ProofBasis.COUNTEREXAMPLE_STATIC,
                        reason_code=ReasonCode.NON_TERMINATING,
                        message=(
                            f"Refuted @terminates: `{fn.qualname}` unconditionally recurses on "
                            "itself without a base case."
                        ),
                        location=fn.location,
                        counterexample=Counterexample(branch_path=(fn.qualname, fn.qualname)),
                    )
        hints.append(
            Hint(
                code=ReasonCode.MISSING_DECREASES,
                message=f"Recursive function `{fn.qualname}` lacks a `# decreases: <expr>` annotation.",
                location=fn.location,
                suggestion=f"Add `# decreases: <non_negative_int_expr>` at the top of `{fn.name}`'s body.",
            )
        )
        return None

    for member_key in scc:
        m_fn, m_mod = callgraph.functions[member_key]
        if not m_fn.fn_decreases:
            hints.append(
                Hint(
                    code=ReasonCode.MISSING_DECREASES,
                    message=f"Mutually recursive function `{m_fn.qualname}` lacks a `# decreases: <expr>` annotation.",
                    location=m_fn.location,
                    suggestion=f"Add `# decreases: <int_expr>` to `{m_fn.qualname}`.",
                )
            )
            return None
        dup_err = check_single_decreases(m_fn.fn_decreases, f"recursive function `{m_fn.qualname}`")
        if dup_err is not None:
            hints.append(dup_err)
            return None

        if m_mod.scope is None:
            hints.append(
                Hint(
                    code=ReasonCode.SYNTAX_ERROR,
                    message=f"Module scope is unavailable for `{m_fn.qualname}`.",
                    location=m_fn.location,
                    suggestion="Ensure the module parses without syntax errors.",
                )
            )
            return None

        ctx = make_encode_context(m_fn, m_mod, stubs, callgraph)
        ps, pr, sh = build_param_pre(m_fn, ctx)
        if sh:
            hints.extend(sh)
            return None

        rank_caller_c = m_fn.fn_decreases[0]
        r_caller_sv, rc_hints = encode_expr_checked(rank_caller_c.expr, ps, ctx, pr)
        if r_caller_sv is None or rc_hints or not isinstance(r_caller_sv.typ, IntType):
            hints.append(
                rc_hints[0]
                if rc_hints
                else Hint(
                    code=ReasonCode.INVALID_ANNOTATION_COMMENT,
                    message=f"Recursive `# decreases: {rank_caller_c.raw_expr}` must be an `int`.",
                    location=rank_caller_c.location,
                    suggestion="Use a non-negative integer expression over the parameters.",
                )
            )
            return None

        scc_sites = {
            id(s.call_node): s
            for s in callgraph.call_sites(member_key)
            if s.callee_key in scc_set
        }
        rec_calls, g_hints = collect_guarded_calls(
            fn=m_fn,
            mod=m_mod,
            target_sites=scc_sites,
            param_syms=ps,
            pre=pr,
            ctx=ctx,
            callgraph=callgraph,
            stubs=stubs,
        )
        if g_hints:
            hints.extend(g_hints)
            return None
        if not rec_calls:
            if scc_sites:
                # All recursive calls appeared in dead code strictly after return/raise.
                continue
            hints.append(
                Hint(
                    code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                    message=f"Could not trace recursive call guards in `{m_fn.qualname}`.",
                    location=m_fn.location,
                    suggestion="Guard recursive calls with direct `if` base cases.",
                )
            )
            return None

        m_sid = id(m_fn.node)
        for gc in rec_calls:
            callee_fn, callee_mod = callgraph.functions[gc.callee_key]
            rank_callee_c = callee_fn.fn_decreases[0]
            call_loc = SourceLocation.from_node(m_fn.filename, gc.call_node)

            bound, b_err = bind_call_args_smt(
                gc.call_node, callee_fn, callee_mod, m_mod, m_sid, gc.env, ctx, gc.path_cond
            )
            if bound is None:
                hints.append(
                    Hint(
                        code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                        message=(
                            f"Could not encode recursive call `{ast.unparse(gc.call_node)}` "
                            f"on line {call_loc.line}: {b_err}."
                        ),
                        location=call_loc,
                        suggestion="Pass SMT-encodable non-variadic arguments in recursive calls.",
                    )
                )
                return None

            # Check callee `@requires` precondition at the recursive call site.
            req_err = verify_callee_requires_at_site(
                callee_fn=callee_fn,
                callee_mod=callee_mod,
                bound=bound,
                call_node=gc.call_node,
                call_pc=gc.path_cond,
                ctx=ctx,
                caller_fn=m_fn,
                timeout_ms=timeout_ms,
            )
            if req_err is not None:
                hints.append(req_err)
                return None

            prev_caller, prev_mod, prev_file = ctx.caller, ctx.module, ctx.filename
            ctx.caller, ctx.module, ctx.filename = callee_fn, callee_mod, callee_fn.filename
            try:
                r_callee_sv, rce_hints = encode_expr_checked(
                    rank_callee_c.expr, bound, ctx, gc.path_cond
                )
            finally:
                ctx.caller, ctx.module, ctx.filename = prev_caller, prev_mod, prev_file
            if r_callee_sv is None or rce_hints or not isinstance(r_callee_sv.typ, IntType):
                hints.append(
                    rce_hints[0]
                    if rce_hints
                    else Hint(
                        code=ReasonCode.INVALID_ANNOTATION_COMMENT,
                        message=f"Could not encode callee rank `{rank_callee_c.raw_expr}`.",
                        location=call_loc,
                        suggestion="Ensure `# decreases:` references parameters directly.",
                    )
                )
                return None

            # Check caller rank >= 0 at the recursive call site (including `z3.unknown`).
            s_nn = make_solver(timeout_ms)
            for ax in ctx.axioms:
                s_nn.add(ax)
            s_nn.add(gc.path_cond, r_caller_sv.val < 0)
            vnn, unk_rc, unk_msg = safe_solver_check(s_nn, z3)
            if vnn == z3.sat:
                inputs = extract_inputs(s_nn.model(), ps)
                hints.append(
                    Hint(
                        code=ReasonCode.NEGATIVE_RANK,
                        message=(
                            f"Ranking `{rank_caller_c.raw_expr}` can be negative at recursive call "
                            f"on line {call_loc.line} (e.g. {fmt_inputs(inputs)})."
                        ),
                        location=call_loc,
                        suggestion="Strengthen `@requires` or base-case guard, or shift the ranking expression upward.",
                    )
                )
                return None
            if vnn == z3.unknown:
                hints.append(
                    Hint(
                        code=unk_rc or ReasonCode.SOLVER_UNKNOWN,
                        message=f"Could not prove `{rank_caller_c.raw_expr} >= 0` at line {call_loc.line}: {unk_msg}",
                        location=call_loc,
                        suggestion="Simplify the recursive rank expression or increase `--timeout-ms`.",
                    )
                )
                return None

            # Check strict decrease: r_callee < r_caller.
            s_dec = make_solver(timeout_ms)
            for ax in ctx.axioms:
                s_dec.add(ax)
            s_dec.add(gc.path_cond, r_callee_sv.val >= r_caller_sv.val)
            vd, unk_rc, unk_msg = safe_solver_check(s_dec, z3)
            if vd == z3.sat:
                inputs = extract_inputs(s_dec.model(), ps)
                hints.append(
                    Hint(
                        code=ReasonCode.NON_DECREASING_RANK,
                        message=(
                            f"Recursive call `{ast.unparse(gc.call_node)}` on line {call_loc.line} "
                            f"could not be proved to decrease `{rank_caller_c.raw_expr}` "
                            f"(e.g. {fmt_inputs(inputs)})."
                        ),
                        location=call_loc,
                        suggestion="Verify recursive progress or supply a stricter `# decreases:` ranking expression.",
                    )
                )
                return None
            if vd == z3.unknown:
                hints.append(
                    Hint(
                        code=unk_rc or ReasonCode.SOLVER_UNKNOWN,
                        message=f"Could not prove recursive decrease at line {call_loc.line}: {unk_msg}",
                        location=call_loc,
                        suggestion="Simplify the recursive rank expression or increase `--timeout-ms`.",
                    )
                )
                return None

    return None
