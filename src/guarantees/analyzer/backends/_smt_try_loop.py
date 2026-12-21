"""Structured ``TryIR`` and ``LoopIR`` SSA CFG execution helpers for single-run SMT."""

from __future__ import annotations

import ast
from collections.abc import Mapping
from dataclasses import replace
from typing import TYPE_CHECKING, Any, NamedTuple

from guarantees.analyzer.backends.smt_expr import (
    EncodeContext,
    SafetyObligation,
    SymVal,
    collect_symval_origins,
    conjoin,
    const_int,
    container_kinds_in_type,
    encode_expr,
    flatten_optional_type,
    gate_path_after_obligations,
    make_elem_symval,
    make_solver,
    require_z3,
    solver_unknown_reason,
    truthy_bool,
    unwrap_opt,
)
from guarantees.analyzer.exceptions_hierarchy import is_exception_subclass, normalize_exc_name
from guarantees.analyzer.ir import (
    INT_T,
    STR_T,
    BoolType,
    EdgeKind,
    EmptyListType,
    ExceptMatchInstr,
    IntType,
    JumpInstr,
    ListType,
    LoopIR,
    NoneType,
    OptionalType,
    SSACFG,
    StrType,
    TryIR,
    TupleType,
    UnknownType,
    collect_free_reads,
)
from guarantees.analyzer.lowering import collect_modified_vars
from guarantees.analyzer.parser import ParsedFunction, ParsedModule
from guarantees.analyzer.results import Hint, ReasonCode, SourceLocation
from guarantees.specs import GuaranteeKind

if TYPE_CHECKING:
    from guarantees.analyzer.backends.smt_single import _PathState, _SymRunner

EXC_TYPE_MARKER_PREFIX = "__caught_exc__:"


def safe_solver_check(solver: Any, z3: Any) -> tuple[Any, ReasonCode | None, str]:
    """Run ``solver.check()`` catching ``z3.Z3Exception`` without swallowing missing-backend errors."""
    try:
        verdict = solver.check()
    except z3.Z3Exception as exc:
        return (z3.unknown, ReasonCode.SOLVER_UNKNOWN, f"Z3 solver error: {exc}")
    if verdict == z3.unknown:
        rc = solver_unknown_reason(solver)
        try:
            raw = str(solver.reason_unknown())
        except Exception:
            raw = "unknown"
        msg = (
            f"Z3 solver timed out ({raw})."
            if rc is ReasonCode.SOLVER_TIMEOUT
            else f"Z3 returned unknown ({raw})."
        )
        return (z3.unknown, rc, msg)
    return (verdict, None, "")


def resolve_exception_expr(
    expr: ast.expr,
    env: Mapping[str, SymVal],
    mod: ParsedModule,
    fn: ParsedFunction,
) -> str | None:
    """Resolve an exception class or raised instance expression without stripping module qualifiers."""
    target = expr.func if isinstance(expr, ast.Call) else expr
    if isinstance(target, ast.Name) and target.id in env:
        sv = env[target.id]
        if isinstance(sv.typ, UnknownType) and sv.typ.raw.startswith(EXC_TYPE_MARKER_PREFIX):
            return sv.typ.raw[len(EXC_TYPE_MARKER_PREFIX) :]
        return None
    scope = mod.scope
    if scope is None:
        return None
    sid = id(fn.node)
    if sid not in scope.scopes:
        return None
    ref = scope.resolve_call(target, sid)
    if ref.kind in ("local", "param", "unknown") or ref.canonical is None:
        return None
    norm = normalize_exc_name(ref.canonical)
    # Match user-defined classes recorded by qualname in `scope.class_bases`.
    mod_prefix = f"{mod.module_name}."
    if norm.startswith(mod_prefix):
        short = norm[len(mod_prefix) :]
        if short in scope.class_bases:
            return short
    return norm


def resolve_handler_exc_names(
    exc_type: ast.expr | None,
    env: Mapping[str, SymVal],
    mod: ParsedModule,
    fn: ParsedFunction,
) -> tuple[str, ...] | None | bool:
    """Return ``None`` for bare ``except:``, tuple of canonical names, or ``False`` if ambiguous."""
    if exc_type is None:
        return None
    nodes = exc_type.elts if isinstance(exc_type, ast.Tuple) else [exc_type]
    if not nodes:
        return ()
    names: list[str] = []
    for item in nodes:
        resolved = resolve_exception_expr(item, env, mod, fn)
        if resolved is None:
            return False
        names.append(resolved)
    return tuple(names)


def _havoc_symval(ctx: EncodeContext, prefix: str, orig: SymVal) -> SymVal | None:
    """Create a fresh unconstrained ``SymVal`` of ``orig.typ`` preserving all ``alias_origins``."""
    z3 = require_z3()
    flat = flatten_optional_type(orig.typ)
    if isinstance(flat, TupleType) and not flat.homogeneous:
        elems: list[SymVal] = []
        for i, e in enumerate(orig.tuple_elems):
            he = _havoc_symval(ctx, f"{prefix}_t{i}", e)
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
        inner_h = _havoc_symval(ctx, f"{prefix}_val", unwrap_opt(orig))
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
    return ctx.fresh_sym(
        ctx.fresh_name(prefix), flat, alias_origins=orig.alias_origins
    )


class _ModifiedTargetExit(NamedTuple):
    """Result of resolving a loop target variable modified inside a ``for`` body."""

    symval: SymVal | None
    sound: bool


def _loop_body_modified_vars(
    runner: _SymRunner,
    cfg: SSACFG,
    loop: LoopIR,
    env: Mapping[str, SymVal],
    *,
    extra_local_names: frozenset[str] = frozenset(),
) -> frozenset[str]:
    """Compute variable names modified inside ``loop.stmt.body`` (excluding the loop header target)."""
    suffix = cfg.rename_suffix
    raw_alias_map: dict[str, set[str]] = {}
    for vname, sv in env.items():
        origins = set(collect_symval_origins(sv))
        if any(o.startswith("param:") for o in origins):
            for kind in container_kinds_in_type(sv.typ):
                origins.add(f"__param_kind:{kind}")
        if not origins:
            continue
        raw_name = (
            vname[: -len(suffix)] if suffix and vname.endswith(suffix) else vname
        )
        raw_alias_map[raw_name] = origins

    scope = runner.mod.scope
    fn_sid = id(runner.fn.node)

    def _callee_mutates(call: ast.Call) -> frozenset[int] | None:
        if scope is None or fn_sid not in scope.scopes:
            return None
        ref = scope.resolve_call(call.func, fn_sid)
        if ref.local_func_node_id is not None:
            callee = runner.mod.functions_by_id.get(ref.local_func_node_id)
            if callee is not None and any(
                g.kind in (GuaranteeKind.PURE, GuaranteeKind.READ_ONLY)
                for g in callee.guarantees
            ):
                return frozenset()
            return None
        if ref.canonical is not None and runner.ctx.workspace_funcs is not None:
            hit = runner.ctx.workspace_funcs.get(ref.canonical)
            if hit is not None and any(
                g.kind in (GuaranteeKind.PURE, GuaranteeKind.READ_ONLY)
                for g in hit[0].guarantees
            ):
                return frozenset()
        if not ref.is_shadowed_builtin and ref.canonical is not None:
            stub = runner.stubs.lookup(ref.canonical)
            if stub is not None and any(
                g.kind in (GuaranteeKind.PURE, GuaranteeKind.READ_ONLY)
                for g in stub.function.guarantees
            ):
                return frozenset()
        return None

    raw_mod = collect_modified_vars(
        loop.stmt.body,
        alias_map=raw_alias_map,
        callee_mutates_arg=_callee_mutates,
    )
    out: set[str] = set()
    for rname in raw_mod:
        if suffix:
            suff = f"{rname}{suffix}"
            if suff in env or suff in cfg.local_names or suff in extra_local_names:
                out.add(suff)
            else:
                out.add(rname)
        else:
            out.add(rname)
    return frozenset(out)


def _loop_modified_vars(
    runner: _SymRunner,
    cfg: SSACFG,
    loop: LoopIR,
    env: Mapping[str, SymVal],
) -> frozenset[str]:
    """Compute modified variable names using alias origins and callee mutation summaries."""
    return loop.modified_vars | _loop_body_modified_vars(runner, cfg, loop, env)


def _resolve_modified_for_target_exit(
    runner: _SymRunner,
    tname: str,
    default_sv: SymVal,
    b_out: list[_PathState],
    loc: SourceLocation,
) -> _ModifiedTargetExit:
    """Havoc a ``for`` target modified in the loop body, preserving its static type only when sound."""
    z3 = require_z3()
    reachable_back = [
        bs
        for bs in b_out
        if bs.status in ("normal", "continue") and _check_path_sat(runner, bs.path_cond)
    ]
    if not reachable_back:
        fresh = _havoc_symval(runner.ctx, f"for_exit_{tname}", default_sv)
        if fresh is None:
            runner.hints.append(
                Hint(
                    code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                    message=f"Cannot havoc modified loop target `{tname}` on line {loc.line}.",
                    location=loc,
                    suggestion=f"Avoid reassigning loop variable `{tname}` or keep an SMT-encodable type.",
                )
            )
            return _ModifiedTargetExit(None, False)
        return _ModifiedTargetExit(fresh, True)

    for bs in reachable_back:
        if tname not in bs.env:
            runner.hints.append(
                Hint(
                    code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                    message=f"Loop body on line {loc.line} deletes loop target variable `{tname}`.",
                    location=loc,
                    suggestion=f"Avoid deleting `{tname}` inside a `for` loop.",
                )
            )
            return _ModifiedTargetExit(None, False)

    svals = [bs.env[tname] for bs in reachable_back]
    types = [flatten_optional_type(sv.typ) for sv in svals]
    merged_origins = frozenset().union(*(collect_symval_origins(sv) for sv in svals))
    first_t = types[0]
    if all(t == first_t for t in types[1:]):
        rep = replace(svals[0], alias_origins=merged_origins)
        fresh = _havoc_symval(runner.ctx, f"for_exit_{tname}", rep)
        if fresh is None:
            runner.hints.append(
                Hint(
                    code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                    message=f"Cannot havoc modified loop target `{tname}` on line {loc.line}.",
                    location=loc,
                    suggestion=f"Use an SMT-encodable static type for `{tname}`.",
                )
            )
            return _ModifiedTargetExit(None, False)
        return _ModifiedTargetExit(fresh, True)

    # Sound widening to Optional[T] when branches assign T and None.
    non_none = [
        (sv, t)
        for sv, t in zip(svals, types, strict=True)
        if not isinstance(t, NoneType)
    ]
    if non_none:
        inners = [
            unwrap_opt(sv) if isinstance(t, OptionalType) else sv
            for sv, t in non_none
        ]
        inner_types = [flatten_optional_type(sv.typ) for sv in inners]
        if all(it == inner_types[0] for it in inner_types[1:]):
            inner_rep = inners[0]
            opt_rep = SymVal(
                typ=OptionalType(inner_types[0]),
                val=inner_rep.val,
                length=inner_rep.length,
                has_key=inner_rep.has_key,
                is_none=z3.BoolVal(False),
                tuple_elems=inner_rep.tuple_elems,
                alias_origins=merged_origins,
            )
            fresh = _havoc_symval(runner.ctx, f"for_exit_{tname}", opt_rep)
            if fresh is not None:
                return _ModifiedTargetExit(fresh, True)

    runner.hints.append(
        Hint(
            code=ReasonCode.UNSUPPORTED_CONSTRUCT,
            message=f"Loop target variable `{tname}` changes static type inside loop on line {loc.line}.",
            location=loc,
            suggestion=f"Keep `{tname}` at a single static type across loop iterations.",
        )
    )
    return _ModifiedTargetExit(None, False)


def _check_seq_exit_invariant(
    runner: _SymRunner,
    inv_expr: ast.expr,
    b_out: list[_PathState],
    idx: Any,
    seq_len: Any,
) -> bool:
    """Return True iff ``inv_expr`` holds on every normal/continue state exiting the final iteration."""
    z3 = require_z3()
    checked_any = False
    for bs in b_out:
        if bs.status not in ("normal", "continue"):
            continue
        checked_any = True
        last_cond = conjoin(bs.path_cond, idx + 1 == seq_len)
        sv_last = encode_expr(
            inv_expr, dict(bs.env), runner.ctx, last_cond, record_checks=False
        )
        if sv_last is None or (b_last := truthy_bool(sv_last)) is None:
            return False
        s_exit = make_solver(runner.timeout_ms)
        for ax in runner.ctx.axioms:
            s_exit.add(ax)
        s_exit.add(last_cond)
        s_exit.add(z3.Not(b_last))
        v_exit, _, _ = safe_solver_check(s_exit, z3)
        if v_exit != z3.unsat:
            return False
    return checked_any


def _check_path_sat(runner: _SymRunner, path_cond: Any) -> bool:
    """Return False only if ``path_cond`` is provably UNSAT under current axioms."""
    z3 = require_z3()
    if z3.is_false(path_cond):
        return False
    solver = make_solver(runner.timeout_ms)
    for ax in runner.ctx.axioms:
        solver.add(ax)
    solver.add(path_cond)
    verdict, _, _ = safe_solver_check(solver, z3)
    return verdict != z3.unsat


def _verify_inductive_type_stability(
    runner: _SymRunner,
    havoc_env: Mapping[str, SymVal],
    back_states: list[_PathState],
    loc: SourceLocation,
) -> None:
    """Reject inductive loop bodies that delete variables or change their static types."""
    for bs in back_states:
        if bs.status not in ("normal", "continue"):
            continue
        for vname, expected_sv in sorted(havoc_env.items()):
            if vname not in bs.env:
                if _check_path_sat(runner, bs.path_cond):
                    runner.hints.append(
                        Hint(
                            code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                            message=f"Loop body on line {loc.line} deletes variable `{vname}` across iterations.",
                            location=loc,
                            suggestion=f"Avoid deleting `{vname}` inside a loop.",
                        )
                    )
                continue
            actual_t = flatten_optional_type(bs.env[vname].typ)
            expected_t = flatten_optional_type(expected_sv.typ)
            if actual_t != expected_t and _check_path_sat(runner, bs.path_cond):
                runner.hints.append(
                    Hint(
                        code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                        message=(
                            f"Variable `{vname}` changes static type inside loop on line {loc.line}."
                        ),
                        location=loc,
                        suggestion=(
                            f"Keep `{vname}` at a single static type across loop iterations "
                            f"(e.g. annotate `{vname}: list[T] = []` before the loop)."
                        ),
                    )
                )


def _run_loop_orelse(
    runner: _SymRunner,
    cfg: SSACFG,
    loop: LoopIR,
    normal_exits: list[_PathState],
    outer_loop: LoopIR | None,
    outer_stop_bbs: frozenset[int],
    capture_try_id: int | None,
) -> list[_PathState]:
    if not normal_exits or loop.orelse_entry_id is None:
        return normal_exits
    stop = set(outer_stop_bbs)
    if loop.exit_id is not None:
        stop.add(loop.exit_id)
    out, popped = runner.exec_block_region(
        cfg,
        loop.orelse_entry_id,
        frozenset(stop),
        normal_exits,
        active_loop=outer_loop,
        capture_try_id=capture_try_id,
    )
    for p_item in popped:
        runner.pending_try_pops.append(p_item)
    return out


# ---------------------------------------------------------------------------
# Structured TryIR execution
# ---------------------------------------------------------------------------


def exec_try_ir(
    runner: _SymRunner,
    cfg: SSACFG,
    tr: TryIR,
    st: _PathState,
    *,
    active_loop: LoopIR | None,
    outer_stop_bbs: frozenset[int],
    outer_capture_try_id: int | None,
) -> tuple[list[_PathState], int | None, list[tuple[_PathState, int, int]]]:
    """Execute ``TryIR`` on ``cfg`` with exact snapshots, sequential gating, and uniform ``finally``.

    Returns ``(non_normal_exits_plus_join_states, join_bb_id, outer_popped)`` where
    states with ``status == "normal"`` are ready to execute at ``join_bb_id``.
    """
    from guarantees.analyzer.backends.smt_single import _PathState

    z3 = require_z3()
    if tr.is_star:
        runner.hints.append(
            Hint(
                code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                message=f"`try ... except*` (ExceptionGroup) on line {tr.location.line} is unsupported in SMT.",
                location=tr.location,
                suggestion="Use standard `try ... except` blocks.",
            )
        )
        return (
            [_PathState(st.path_cond, st.env, st.branch_path, status="unsupported")],
            None,
            [],
        )

    join_bb = (
        tr.finally_normal_entry_id
        if tr.finally_normal_entry_id is not None
        else tr.exit_id
    )
    inner_stop = set(outer_stop_bbs)
    if join_bb is not None:
        inner_stop.add(join_bb)
    inner_stop_f = frozenset(inner_stop)

    # 1. Execute `try` body capturing obligations emitted BEFORE `TryPopInstr(tr.try_id)`.
    before_obs = len(runner.ctx.obligations)
    runner.ctx.try_depth += 1
    try:
        body_states, body_pops = runner.exec_block_region(
            cfg,
            tr.body_entry_id,
            inner_stop_f,
            [st],
            active_loop=active_loop,
            capture_try_id=tr.try_id,
        )
    finally:
        runner.ctx.try_depth -= 1
    try_obs = list(runner.ctx.obligations[before_obs:])
    del runner.ctx.obligations[before_obs:]

    # 2. Extract handler descriptors from each handler block's `ExceptMatchInstr`.
    handler_matches: list[ExceptMatchInstr | None] = []
    handler_start_idx: list[int] = []
    for hbb_id in tr.handler_entry_ids:
        hbb = cfg.blocks[hbb_id]
        found: ExceptMatchInstr | None = None
        after_i = 0
        for idx_ins, ins in enumerate(hbb.instrs):
            if isinstance(ins, ExceptMatchInstr):
                found = ins
                after_i = idx_ins + 1
                break
        handler_matches.append(found)
        handler_start_idx.append(after_i)

    class_bases = runner.mod.scope.class_bases if runner.mod.scope is not None else None
    uncaught: list[SafetyObligation] = []
    matched_by_handler: list[list[SafetyObligation]] = [
        [] for _ in tr.handler_entry_ids
    ]

    for ob in try_obs:
        if z3.is_false(ob.path_cond) or z3.is_false(ob.trigger_cond):
            continue
        if not ob.aborts_normal_flow:
            uncaught.append(ob)
            continue
        matched_idx: int | None = None
        ambiguous = False
        for h_idx, h_ins in enumerate(handler_matches):
            if h_ins is None:
                continue
            h_env = ob.env_snapshot if ob.env_snapshot is not None else st.env
            h_names = resolve_handler_exc_names(h_ins.exc_type, h_env, runner.mod, runner.fn)
            if h_names is None:
                matched_idx = h_idx
                break
            if h_names is False:
                ambiguous = True
                continue
            for hn in h_names:
                sub = is_exception_subclass(ob.exc_type, hn, class_bases=class_bases)
                if sub is True:
                    matched_idx = h_idx
                    break
                if sub is None:
                    ambiguous = True
            if matched_idx is not None:
                break
        if matched_idx is not None:
            if ambiguous:
                runner.hints.append(
                    Hint(
                        code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                        message=(
                            f"Earlier `except` handler may ambiguously catch `{ob.exc_type}` "
                            f"before handler {matched_idx}."
                        ),
                        location=ob.location,
                        suggestion="Use standard builtin exception classes or statically defined subclasses in `except`.",
                    )
                )
            matched_by_handler[matched_idx].append(ob)
        else:
            if ambiguous:
                runner.hints.append(
                    Hint(
                        code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                        message=f"Cannot determine exception subclass relation for `{ob.exc_type}`.",
                        location=ob.location,
                        suggestion="Use standard builtin exception classes or statically defined subclasses in `except`.",
                    )
                )
            uncaught.append(ob)

    join_states: list[_PathState] = []
    abrupt_exits: list[_PathState] = []
    outer_pops: list[tuple[_PathState, int, int]] = []
    post_body_uncaught: list[SafetyObligation] = []

    def _collect_states(items: list[_PathState], *, clean_alias: str | None = None, pop_exc: bool = False) -> None:
        for s in items:
            env_copy = dict(s.env)
            if clean_alias is not None:
                env_copy.pop(clean_alias, None)
            exc_stk = s.exc_stack[:-1] if (pop_exc and s.exc_stack) else s.exc_stack
            cleaned = _PathState(
                path_cond=s.path_cond,
                env=env_copy,
                branch_path=s.branch_path,
                status=s.status,
                exc_stack=exc_stk,
                pending_exc=s.pending_exc,
                from_inductive_loop=s.from_inductive_loop,
            )
            if cleaned.status == "normal":
                join_states.append(cleaned)
            elif cleaned.status in ("break", "continue"):
                abrupt_exits.append(cleaned)

    # States that exited `try` body without hitting TryPopInstr (e.g. break/continue when no `finally`).
    _collect_states(body_states)

    # 3. Resume `TryPopInstr(tr.try_id)` continuations from `try` body.
    for pop_st, pop_bb_id, next_idx in body_pops:
        pop_bb = cfg.blocks[pop_bb_id]
        next_ins = pop_bb.instrs[next_idx] if next_idx < len(pop_bb.instrs) else None
        if isinstance(next_ins, JumpInstr):
            if next_ins.edge_kind is EdgeKind.FINALLY:
                # Early return / break / continue running inlined `finally` outside `tr`.
                fin_out, fin_pops = runner.exec_block_region(
                    cfg,
                    next_ins.target_bb,
                    outer_stop_bbs,
                    [pop_st],
                    active_loop=active_loop,
                    capture_try_id=outer_capture_try_id,
                )
                for fs in fin_out:
                    if fs.status in ("break", "continue"):
                        abrupt_exits.append(fs)
                outer_pops.extend(fin_pops)
                continue
            if tr.orelse_entry_id is not None and next_ins.target_bb == tr.orelse_entry_id:
                # Execute `try ... else:` outside `tr`'s handlers, routing exceptions to `finally_exc` if present.
                o_before = len(runner.ctx.obligations)
                o_out, o_pops = runner.exec_block_region(
                    cfg,
                    tr.orelse_entry_id,
                    inner_stop_f,
                    [pop_st],
                    active_loop=active_loop,
                    capture_try_id=tr.try_id if tr.finally_exc_entry_id is not None else outer_capture_try_id,
                )
                if tr.finally_exc_entry_id is not None:
                    post_body_uncaught.extend(runner.ctx.obligations[o_before:])
                    del runner.ctx.obligations[o_before:]
                _collect_states(o_out)
                for op_st, op_bb, op_idx in o_pops:
                    if tr.finally_exc_entry_id is not None:
                        _resume_finally_pop(
                            runner, cfg, op_st, op_bb, op_idx, active_loop, outer_stop_bbs, outer_capture_try_id, abrupt_exits, outer_pops
                        )
                    else:
                        outer_pops.append((op_st, op_bb, op_idx))
                continue
            if join_bb is not None and next_ins.target_bb == join_bb:
                join_states.append(pop_st)
                continue
        # Fallback: continue executing from `next_idx` outside `tr`.
        rem_out, rem_pops = runner.exec_block_region(
            cfg,
            pop_bb_id,
            inner_stop_f,
            [pop_st],
            start_instr_idx=next_idx,
            active_loop=active_loop,
            capture_try_id=outer_capture_try_id,
        )
        _collect_states(rem_out)
        outer_pops.extend(rem_pops)

    # 4. Execute matched `except` handlers from each obligation's EXACT `env_snapshot`.
    for h_idx, hbb_id in enumerate(tr.handler_entry_ids):
        obs_for_h = matched_by_handler[h_idx]
        if not obs_for_h:
            continue
        h_ins = handler_matches[h_idx]
        alias_name = (
            h_ins.alias_var.name
            if h_ins is not None and h_ins.alias_var is not None
            else None
        )
        h_line = h_ins.location.line if h_ins is not None else tr.location.line
        start_i = handler_start_idx[h_idx]
        for ob in obs_for_h:
            if runner.path_limit_exceeded:
                break
            h_env = dict(ob.env_snapshot) if ob.env_snapshot is not None else dict(st.env)
            if alias_name is not None:
                h_env[alias_name] = SymVal(
                    typ=UnknownType(f"{EXC_TYPE_MARKER_PREFIX}{ob.exc_type}"),
                    val=None,
                )
            h_in = _PathState(
                path_cond=conjoin(ob.path_cond, ob.trigger_cond),
                env=h_env,
                branch_path=(*ob.branch_path, f"except@L{h_line}"),
                exc_stack=(*st.exc_stack, ob.exc_type),
                from_inductive_loop=(st.from_inductive_loop or ob.from_inductive_loop),
            )
            h_before = len(runner.ctx.obligations)
            h_out, h_pops = runner.exec_block_region(
                cfg,
                hbb_id,
                inner_stop_f,
                [h_in],
                start_instr_idx=start_i,
                active_loop=active_loop,
                capture_try_id=tr.try_id if tr.finally_exc_entry_id is not None else outer_capture_try_id,
            )
            if tr.finally_exc_entry_id is not None:
                for hob in runner.ctx.obligations[h_before:]:
                    # Delete `except ... as e` binding before running exceptional `finally`.
                    if alias_name is not None and hob.env_snapshot is not None and alias_name in hob.env_snapshot:
                        cleaned_snap = dict(hob.env_snapshot)
                        cleaned_snap.pop(alias_name, None)
                        hob = SafetyObligation(
                            exc_type=hob.exc_type,
                            reason_code=hob.reason_code,
                            path_cond=hob.path_cond,
                            trigger_cond=hob.trigger_cond,
                            location=hob.location,
                            message=hob.message,
                            branch_path=hob.branch_path,
                            from_inductive_loop=hob.from_inductive_loop,
                            env_snapshot=cleaned_snap,
                            is_may_raise=hob.is_may_raise,
                        )
                    post_body_uncaught.append(hob)
                del runner.ctx.obligations[h_before:]
            _collect_states(h_out, clean_alias=alias_name, pop_exc=True)
            for hp_st, hp_bb, hp_idx in h_pops:
                cleaned_env = dict(hp_st.env)
                if alias_name is not None:
                    cleaned_env.pop(alias_name, None)
                cleaned_hp = _PathState(
                    path_cond=hp_st.path_cond,
                    env=cleaned_env,
                    branch_path=hp_st.branch_path,
                    status=hp_st.status,
                    exc_stack=hp_st.exc_stack[:-1] if hp_st.exc_stack else (),
                    pending_exc=hp_st.pending_exc,
                    from_inductive_loop=hp_st.from_inductive_loop,
                )
                if tr.finally_exc_entry_id is not None:
                    _resume_finally_pop(
                        runner, cfg, cleaned_hp, hp_bb, hp_idx, active_loop, outer_stop_bbs, outer_capture_try_id, abrupt_exits, outer_pops
                    )
                else:
                    outer_pops.append((cleaned_hp, hp_bb, hp_idx))

    # 5. Route uncaught obligations (from `try`, `else`, and `except`) through `finally_exc` if present.
    all_uncaught = uncaught + post_body_uncaught
    if tr.finally_exc_entry_id is not None:
        for ob in all_uncaught:
            if z3.is_false(ob.path_cond) or z3.is_false(ob.trigger_cond):
                continue
            if runner.path_limit_exceeded:
                runner.ctx.obligations.append(ob)
                continue
            fe_env = dict(ob.env_snapshot) if ob.env_snapshot is not None else dict(st.env)
            fe_in = _PathState(
                path_cond=conjoin(ob.path_cond, ob.trigger_cond),
                env=fe_env,
                branch_path=(*ob.branch_path, f"finally@L{tr.location.line}"),
                exc_stack=st.exc_stack,
                pending_exc=ob,
                from_inductive_loop=(st.from_inductive_loop or ob.from_inductive_loop),
            )
            fe_out, fe_pops = runner.exec_block_region(
                cfg,
                tr.finally_exc_entry_id,
                outer_stop_bbs,
                [fe_in],
                active_loop=active_loop,
                capture_try_id=outer_capture_try_id,
            )
            for fs in fe_out:
                if fs.status in ("break", "continue"):
                    abrupt_exits.append(
                        _PathState(
                            path_cond=fs.path_cond,
                            env=fs.env,
                            branch_path=fs.branch_path,
                            status=fs.status,
                            exc_stack=fs.exc_stack,
                            pending_exc=st.pending_exc,
                            from_inductive_loop=fs.from_inductive_loop,
                        )
                    )
            outer_pops.extend(fe_pops)
    else:
        runner.ctx.obligations.extend(all_uncaught)

    return (join_states + abrupt_exits, join_bb, outer_pops)


def _resume_finally_pop(
    runner: _SymRunner,
    cfg: SSACFG,
    pop_st: _PathState,
    pop_bb_id: int,
    next_idx: int,
    active_loop: LoopIR | None,
    outer_stop_bbs: frozenset[int],
    outer_capture_try_id: int | None,
    abrupt_exits: list[_PathState],
    outer_pops: list[tuple[_PathState, int, int]],
) -> None:
    pop_bb = cfg.blocks[pop_bb_id]
    next_ins = pop_bb.instrs[next_idx] if next_idx < len(pop_bb.instrs) else None
    if isinstance(next_ins, JumpInstr):
        out, pops = runner.exec_block_region(
            cfg,
            next_ins.target_bb,
            outer_stop_bbs,
            [pop_st],
            active_loop=active_loop,
            capture_try_id=outer_capture_try_id,
        )
    else:
        out, pops = runner.exec_block_region(
            cfg,
            pop_bb_id,
            outer_stop_bbs,
            [pop_st],
            start_instr_idx=next_idx,
            active_loop=active_loop,
            capture_try_id=outer_capture_try_id,
        )
    for fs in out:
        if fs.status in ("break", "continue"):
            abrupt_exits.append(fs)
    outer_pops.extend(pops)


# ---------------------------------------------------------------------------
# Structured LoopIR execution (while, for-range, for-seq; BMC + inductive)
# ---------------------------------------------------------------------------


def exec_loop_ir(
    runner: _SymRunner,
    cfg: SSACFG,
    loop: LoopIR,
    st: _PathState,
    *,
    outer_loop: LoopIR | None,
    outer_stop_bbs: frozenset[int],
    capture_try_id: int | None,
) -> list[_PathState]:
    """Execute ``LoopIR`` on ``cfg`` (preserving renamed SSA variables and ``orelse``)."""
    if loop.is_async:
        runner.hints.append(
            Hint(
                code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                message=f"`async for` loop on line {loop.location.line} is unsupported in SMT.",
                location=loop.location,
                suggestion="Use a synchronous `for` or `while` loop.",
            )
        )
        return []
    if loop.kind == "while":
        return _exec_while_ir(
            runner, cfg, loop, st, outer_loop, outer_stop_bbs, capture_try_id
        )
    return _exec_for_ir(
        runner, cfg, loop, st, outer_loop, outer_stop_bbs, capture_try_id
    )


def _loop_body_stop_bbs(loop: LoopIR, outer_stop_bbs: frozenset[int]) -> frozenset[int]:
    stop = set(outer_stop_bbs)
    stop.add(loop.header_id)
    if loop.exit_id is not None:
        stop.add(loop.exit_id)
    if loop.orelse_entry_id is not None:
        stop.add(loop.orelse_entry_id)
    return frozenset(stop)


def _exec_while_ir(
    runner: _SymRunner,
    cfg: SSACFG,
    loop: LoopIR,
    st: _PathState,
    outer_loop: LoopIR | None,
    outer_stop_bbs: frozenset[int],
    capture_try_id: int | None,
) -> list[_PathState]:
    from guarantees.analyzer.backends.smt_single import _PathState

    z3 = require_z3()
    loc = loop.location
    cond_expr = loop.cond_expr
    assert cond_expr is not None
    body_stops = _loop_body_stop_bbs(loop, outer_stop_bbs)

    if runner.mode == "bmc":
        cur_states = [st]
        normal_exits: list[_PathState] = []
        break_exits: list[_PathState] = []
        for step_idx in range(runner.bmc_depth):
            if runner.path_limit_exceeded:
                return []
            next_iter: list[_PathState] = []
            for cs in cur_states:
                if not runner.check_path_budget(len(next_iter) + len(normal_exits) + len(break_exits), loc):
                    return []
                work_env = dict(cs.env)
                before_obs = len(runner.ctx.obligations)
                prev_ind = runner.ctx.from_inductive_loop
                prev_se = runner.ctx.allow_side_effects
                runner.ctx.from_inductive_loop = cs.from_inductive_loop
                runner.ctx.allow_side_effects = True
                try:
                    tsv = encode_expr(
                        cond_expr,
                        work_env,
                        runner.ctx,
                        cs.path_cond,
                        branch_path=cs.branch_path,
                        inline_fn_cb=runner.inline_private,
                    )
                finally:
                    runner.ctx.from_inductive_loop = prev_ind
                    runner.ctx.allow_side_effects = prev_se
                post_cond = gate_path_after_obligations(
                    cs.path_cond, runner.ctx.obligations[before_obs:]
                )
                if tsv is None:
                    continue
                tb = truthy_bool(tsv)
                if tb is None:
                    runner.ctx.add_unsupported(
                        ReasonCode.UNSUPPORTED_CONSTRUCT,
                        f"Cannot encode `while` condition truthiness on line {loc.line}.",
                        cond_expr,
                        "Use an explicit boolean condition.",
                    )
                    continue
                false_pc = conjoin(post_cond, z3.Not(tb))
                if not z3.is_false(false_pc):
                    normal_exits.append(
                        _PathState(
                            false_pc,
                            dict(work_env),
                            cs.branch_path,
                            exc_stack=cs.exc_stack,
                            pending_exc=cs.pending_exc,
                            from_inductive_loop=cs.from_inductive_loop,
                        )
                    )
                true_pc = conjoin(post_cond, tb)
                if z3.is_false(true_pc):
                    continue
                body_in = _PathState(
                    true_pc,
                    dict(work_env),
                    (*cs.branch_path, f"while@L{loc.line}[{step_idx}]"),
                    exc_stack=cs.exc_stack,
                    pending_exc=cs.pending_exc,
                    from_inductive_loop=cs.from_inductive_loop,
                )
                b_out, b_pops = runner.exec_block_region(
                    cfg,
                    loop.body_entry_id,
                    body_stops,
                    [body_in],
                    active_loop=loop,
                    capture_try_id=capture_try_id,
                )
                runner.pending_try_pops.extend(b_pops)
                for bs in b_out:
                    if bs.status in ("normal", "continue"):
                        next_iter.append(
                            _PathState(
                                bs.path_cond,
                                bs.env,
                                bs.branch_path,
                                exc_stack=bs.exc_stack,
                                pending_exc=bs.pending_exc,
                                from_inductive_loop=bs.from_inductive_loop,
                            )
                        )
                    elif bs.status == "break":
                        break_exits.append(
                            _PathState(
                                bs.path_cond,
                                bs.env,
                                bs.branch_path,
                                exc_stack=bs.exc_stack,
                                pending_exc=bs.pending_exc,
                                from_inductive_loop=bs.from_inductive_loop,
                            )
                        )
            cur_states = next_iter
            if not cur_states:
                break
        if cur_states:
            runner.bmc_truncated = True
        else_out = _run_loop_orelse(
            runner, cfg, loop, normal_exits, outer_loop, outer_stop_bbs, capture_try_id
        )
        return break_exits + else_out

    # Inductive verification mode
    anns = runner.fn.loop_annotations.get(loop.node_id)
    if not loop.invariants:
        runner.hints.append(
            Hint(
                code=ReasonCode.MISSING_INVARIANT,
                message=f"`while` loop on line {loc.line} lacks a `# invariant: <bool_expr>` annotation.",
                location=loc,
                suggestion="Add `# invariant: <bool_expr>` inside or directly above the loop header.",
            )
        )
        return []

    runner.used_induction = True
    inv_meta = anns.invariants if anns is not None else ()

    # 1. Initiation: st.path_cond => invariant(env_before)
    for idx_i, inv_expr in enumerate(loop.invariants):
        inv_loc = inv_meta[idx_i].location if idx_i < len(inv_meta) else loc
        inv_raw = inv_meta[idx_i].raw_expr if idx_i < len(inv_meta) else ast.unparse(inv_expr)
        inv_sv = encode_expr(inv_expr, dict(st.env), runner.ctx, st.path_cond, record_checks=False)
        if inv_sv is None or (ib := truthy_bool(inv_sv)) is None:
            runner.hints.append(
                Hint(
                    code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                    message=f"Could not encode `# invariant: {inv_raw}` on line {inv_loc.line}.",
                    location=inv_loc,
                    suggestion="Write loop invariants using pure typed comparisons and arithmetic.",
                )
            )
            return []
        solver = make_solver(runner.timeout_ms)
        for ax in runner.ctx.axioms:
            solver.add(ax)
        solver.add(st.path_cond)
        solver.add(z3.Not(ib))
        verdict, unk_rc, unk_msg = safe_solver_check(solver, z3)
        if verdict == z3.sat:
            runner.hints.append(
                Hint(
                    code=ReasonCode.INVALID_INVARIANT,
                    message=(
                        f"Loop invariant `# invariant: {inv_raw}` on line "
                        f"{inv_loc.line} does not hold on loop entry."
                    ),
                    location=inv_loc,
                    suggestion="Adjust the invariant so it holds immediately before the first iteration (including empty inputs).",
                )
            )
        elif verdict == z3.unknown:
            runner.hints.append(
                Hint(
                    code=unk_rc or ReasonCode.SOLVER_UNKNOWN,
                    message=f"Solver could not verify initiation of `# invariant: {inv_raw}` ({unk_msg}).",
                    location=inv_loc,
                    suggestion="Simplify the invariant expression.",
                )
            )

    # 2. Havoc loop-modified variables (preserving alias origins and unmodified enclosing guards!).
    mod_vars = _loop_modified_vars(runner, cfg, loop, st.env)
    havoc_env = dict(st.env)
    for vname in sorted(mod_vars):
        if vname in st.env:
            fresh = _havoc_symval(runner.ctx, f"loop_{vname}", st.env[vname])
            if fresh is None:
                runner.hints.append(
                    Hint(
                        code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                        message=f"Cannot havoc loop-modified variable `{vname}` on line {loc.line}.",
                        location=loc,
                        suggestion=f"Use an SMT-encodable static type for `{vname}`.",
                    )
                )
                return []
            havoc_env[vname] = fresh

    inv_k_clauses: list[Any] = []
    for idx_i, inv_expr in enumerate(loop.invariants):
        inv_loc = inv_meta[idx_i].location if idx_i < len(inv_meta) else loc
        inv_raw = inv_meta[idx_i].raw_expr if idx_i < len(inv_meta) else ast.unparse(inv_expr)
        sv = encode_expr(inv_expr, dict(havoc_env), runner.ctx, st.path_cond, record_checks=False)
        if sv is None or (ib := truthy_bool(sv)) is None:
            runner.hints.append(
                Hint(
                    code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                    message=f"Could not encode inductive `# invariant: {inv_raw}` on line {inv_loc.line}.",
                    location=inv_loc,
                    suggestion="Simplify the loop invariant expression.",
                )
            )
            return []
        inv_k_clauses.append(ib)
    inv_k = z3.And(*inv_k_clauses) if inv_k_clauses else z3.BoolVal(True)

    # Preserve st.path_cond: Z3 symbols are immutable values, so entry constraints on
    # unmodified variables stay exact while modified variables use fresh havoc symbols.
    base_cond = conjoin(st.path_cond, inv_k)
    prev_ind = runner.ctx.from_inductive_loop
    prev_se = runner.ctx.allow_side_effects
    runner.ctx.from_inductive_loop = True
    runner.ctx.allow_side_effects = True
    try:
        test_env = dict(havoc_env)
        before_t = len(runner.ctx.obligations)
        tsv = encode_expr(
            cond_expr,
            test_env,
            runner.ctx,
            base_cond,
            branch_path=st.branch_path,
            record_checks=True,
            inline_fn_cb=runner.inline_private,
        )
        post_test_cond = gate_path_after_obligations(
            base_cond, runner.ctx.obligations[before_t:]
        )
        if tsv is None or (cond_k := truthy_bool(tsv)) is None:
            if tsv is not None:
                runner.ctx.add_unsupported(
                    ReasonCode.UNSUPPORTED_CONSTRUCT,
                    f"Cannot encode `while` condition truthiness on line {loc.line}.",
                    cond_expr,
                    "Use an explicit boolean condition.",
                )
            return []

        # 3. Consecution: execute body once under base_cond AND cond_k
        body_in = _PathState(
            path_cond=conjoin(post_test_cond, cond_k),
            env=dict(test_env),
            branch_path=(*st.branch_path, f"while@L{loc.line}[ind]"),
            exc_stack=st.exc_stack,
            pending_exc=st.pending_exc,
            from_inductive_loop=True,
        )
        body_out, b_pops = runner.exec_block_region(
            cfg,
            loop.body_entry_id,
            body_stops,
            [body_in],
            active_loop=loop,
            capture_try_id=capture_try_id,
        )
        runner.pending_try_pops.extend(b_pops)
    finally:
        runner.ctx.from_inductive_loop = prev_ind
        runner.ctx.allow_side_effects = prev_se

    _verify_inductive_type_stability(runner, havoc_env, body_out, loc)

    normal_exits: list[_PathState] = [
        _PathState(
            path_cond=conjoin(post_test_cond, z3.Not(cond_k)),
            env=dict(test_env),
            branch_path=(*st.branch_path, f"while@L{loc.line}[exit]"),
            exc_stack=st.exc_stack,
            pending_exc=st.pending_exc,
            from_inductive_loop=True,
        )
    ]
    break_exits: list[_PathState] = []

    for bs in body_out:
        if bs.status == "break":
            break_exits.append(
                _PathState(
                    bs.path_cond,
                    bs.env,
                    bs.branch_path,
                    exc_stack=bs.exc_stack,
                    pending_exc=bs.pending_exc,
                    from_inductive_loop=True,
                )
            )
            continue
        if bs.status in ("normal", "continue"):
            for idx_i, inv_expr in enumerate(loop.invariants):
                inv_loc = inv_meta[idx_i].location if idx_i < len(inv_meta) else loc
                inv_raw = inv_meta[idx_i].raw_expr if idx_i < len(inv_meta) else ast.unparse(inv_expr)
                inv_next = encode_expr(
                    inv_expr, dict(bs.env), runner.ctx, bs.path_cond, record_checks=False
                )
                if inv_next is None or (inb := truthy_bool(inv_next)) is None:
                    runner.hints.append(
                        Hint(
                            code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                            message=f"Could not encode post-iteration `# invariant: {inv_raw}`.",
                            location=inv_loc,
                            suggestion="Ensure loop invariant variables retain encodable types.",
                        )
                    )
                    continue
                solver = make_solver(runner.timeout_ms)
                for ax in runner.ctx.axioms:
                    solver.add(ax)
                solver.add(bs.path_cond)
                solver.add(z3.Not(inb))
                v, unk_rc, unk_msg = safe_solver_check(solver, z3)
                if v == z3.sat:
                    runner.hints.append(
                        Hint(
                            code=ReasonCode.WEAK_INVARIANT,
                            message=(
                                f"Loop invariant `# invariant: {inv_raw}` on line "
                                f"{inv_loc.line} is not preserved across all loop iterations."
                            ),
                            location=inv_loc,
                            suggestion="Strengthen `# invariant:` so it is self-inductive across every branch.",
                        )
                    )
                elif v == z3.unknown:
                    runner.hints.append(
                        Hint(
                            code=unk_rc or ReasonCode.SOLVER_UNKNOWN,
                            message=f"Solver could not verify preservation of `# invariant: {inv_raw}` ({unk_msg}).",
                            location=inv_loc,
                            suggestion="Simplify the loop invariant.",
                        )
                    )

    else_out = _run_loop_orelse(
        runner, cfg, loop, normal_exits, outer_loop, outer_stop_bbs, capture_try_id
    )
    return break_exits + else_out


def _is_builtin_range_call(
    iter_expr: ast.expr, env: Mapping[str, SymVal], runner: _SymRunner
) -> bool:
    if not isinstance(iter_expr, ast.Call):
        return False
    if isinstance(iter_expr.func, ast.Name) and iter_expr.func.id in env:
        return False
    scope = runner.mod.scope
    if scope is None:
        return False
    sid = id(runner.fn.node)
    if sid not in scope.scopes:
        return False
    ref = scope.resolve_call(iter_expr.func, sid)
    return ref.canonical == "builtins.range" and not ref.is_shadowed_builtin


def _encode_range_int_arg(
    arg_node: ast.expr,
    work_env: dict[str, SymVal],
    runner: _SymRunner,
    cur_path: Any,
    branch_path: tuple[str, ...],
    loc: SourceLocation,
) -> tuple[Any, Any] | None:
    z3 = require_z3()
    before = len(runner.ctx.obligations)
    sv = encode_expr(
        arg_node,
        work_env,
        runner.ctx,
        cur_path,
        branch_path=branch_path,
        inline_fn_cb=runner.inline_private,
    )
    if sv is None:
        return None
    cur_path = gate_path_after_obligations(cur_path, runner.ctx.obligations[before:])
    typ = flatten_optional_type(sv.typ)
    if isinstance(typ, NoneType):
        runner.ctx.record_obligation(
            exc_type="TypeError",
            reason_code=ReasonCode.NONE_DEREFERENCE,
            path_cond=cur_path,
            trigger_cond=z3.BoolVal(True),
            location=loc,
            message=f"TypeError: 'NoneType' object cannot be interpreted as an integer in range() on line {loc.line}",
            branch_path=branch_path,
            env=work_env,
        )
        return None
    if isinstance(typ, OptionalType) and isinstance(typ.inner, (IntType, BoolType)):
        runner.ctx.record_obligation(
            exc_type="TypeError",
            reason_code=ReasonCode.NONE_DEREFERENCE,
            path_cond=cur_path,
            trigger_cond=sv.is_none,
            location=loc,
            message=f"TypeError: range() argument may be None on line {loc.line}",
            branch_path=branch_path,
            env=work_env,
        )
        cur_path = conjoin(cur_path, z3.Not(sv.is_none))
        sv = unwrap_opt(sv)
        typ = sv.typ
    if isinstance(typ, BoolType):
        return (z3.If(sv.val, z3.IntVal(1), z3.IntVal(0)), cur_path)
    if not isinstance(typ, IntType):
        runner.ctx.record_obligation(
            exc_type="TypeError",
            reason_code=ReasonCode.UNHANDLED_RAISE,
            path_cond=cur_path,
            trigger_cond=z3.BoolVal(True),
            location=loc,
            message=f"TypeError: range() argument must be an integer on line {loc.line}",
            branch_path=branch_path,
            env=work_env,
        )
        return None
    return (sv.val, cur_path)


def _exec_for_ir(
    runner: _SymRunner,
    cfg: SSACFG,
    loop: LoopIR,
    st: _PathState,
    outer_loop: LoopIR | None,
    outer_stop_bbs: frozenset[int],
    capture_try_id: int | None,
) -> list[_PathState]:
    from guarantees.analyzer.backends.smt_single import _PathState

    z3 = require_z3()
    loc = loop.location
    iter_expr = loop.iter_expr
    target_ast = loop.target_ast
    assert iter_expr is not None and target_ast is not None

    if not isinstance(target_ast, ast.Name):
        runner.hints.append(
            Hint(
                code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                message=f"Unpacking `for` target on line {loc.line} is unsupported in SMT.",
                location=loc,
                suggestion="Iterate with a single loop variable (e.g. `for i in range(len(seq)):`).",
            )
        )
        return []

    tname = target_ast.id
    body_stops = _loop_body_stop_bbs(loop, outer_stop_bbs)

    # Case 1: `for i in range(...)` (strictly resolved against scope shadowing!)
    if _is_builtin_range_call(iter_expr, st.env, runner):
        assert isinstance(iter_expr, ast.Call)
        return _exec_for_range(
            runner, cfg, loop, iter_expr, tname, st, body_stops, outer_loop, outer_stop_bbs, capture_try_id
        )

    # Case 2: `for x in seq:` over `list[T]`, `EmptyListType`, fixed `tuple`, or `str`
    work_env = dict(st.env)
    before_it = len(runner.ctx.obligations)
    prev_ind = runner.ctx.from_inductive_loop
    prev_se = runner.ctx.allow_side_effects
    runner.ctx.from_inductive_loop = st.from_inductive_loop
    runner.ctx.allow_side_effects = True
    try:
        seq_sv = encode_expr(
            iter_expr,
            work_env,
            runner.ctx,
            st.path_cond,
            branch_path=st.branch_path,
            inline_fn_cb=runner.inline_private,
        )
    finally:
        runner.ctx.from_inductive_loop = prev_ind
        runner.ctx.allow_side_effects = prev_se
    if seq_sv is None:
        return []
    cur_path = gate_path_after_obligations(
        st.path_cond, runner.ctx.obligations[before_it:]
    )
    seq_typ = flatten_optional_type(seq_sv.typ)
    if isinstance(seq_typ, NoneType):
        runner.ctx.record_obligation(
            exc_type="TypeError",
            reason_code=ReasonCode.NONE_DEREFERENCE,
            path_cond=cur_path,
            trigger_cond=z3.BoolVal(True),
            location=loc,
            message=f"TypeError: 'NoneType' object is not iterable on line {loc.line}",
            branch_path=st.branch_path,
            env=work_env,
        )
        return []
    if isinstance(seq_typ, OptionalType):
        runner.ctx.record_obligation(
            exc_type="TypeError",
            reason_code=ReasonCode.NONE_DEREFERENCE,
            path_cond=cur_path,
            trigger_cond=seq_sv.is_none,
            location=loc,
            message=f"TypeError: iterable may be None on line {loc.line}",
            branch_path=st.branch_path,
            env=work_env,
        )
        cur_path = conjoin(cur_path, z3.Not(seq_sv.is_none))
        seq_sv = unwrap_opt(seq_sv)
        seq_typ = seq_sv.typ

    entry_st = _PathState(
        cur_path,
        work_env,
        st.branch_path,
        exc_stack=st.exc_stack,
        pending_exc=st.pending_exc,
        from_inductive_loop=st.from_inductive_loop,
    )

    if isinstance(seq_typ, EmptyListType):
        return _run_loop_orelse(
            runner, cfg, loop, [entry_st], outer_loop, outer_stop_bbs, capture_try_id
        )

    if isinstance(seq_typ, TupleType) and not seq_typ.homogeneous:
        cur = [entry_st]
        break_exits: list[_PathState] = []
        for idx_val, elem_sv in enumerate(seq_sv.tuple_elems):
            nxt: list[_PathState] = []
            for cs in cur:
                if not runner.check_path_budget(len(nxt) + len(break_exits), loc):
                    return []
                b_env = {**cs.env, tname: elem_sv}
                b_in = _PathState(
                    cs.path_cond,
                    b_env,
                    (*cs.branch_path, f"for@L{loc.line}[{idx_val}]"),
                    exc_stack=cs.exc_stack,
                    pending_exc=cs.pending_exc,
                    from_inductive_loop=cs.from_inductive_loop,
                )
                b_out, b_pops = runner.exec_block_region(
                    cfg,
                    loop.body_entry_id,
                    body_stops,
                    [b_in],
                    active_loop=loop,
                    skip_for_step_id=loop.node_id,
                    capture_try_id=capture_try_id,
                )
                runner.pending_try_pops.extend(b_pops)
                for bs in b_out:
                    if bs.status in ("normal", "continue"):
                        nxt.append(
                            _PathState(
                                bs.path_cond, bs.env, bs.branch_path,
                                exc_stack=bs.exc_stack, pending_exc=bs.pending_exc,
                                from_inductive_loop=bs.from_inductive_loop,
                            )
                        )
                    elif bs.status == "break":
                        break_exits.append(
                            _PathState(
                                bs.path_cond, bs.env, bs.branch_path,
                                exc_stack=bs.exc_stack, pending_exc=bs.pending_exc,
                                from_inductive_loop=bs.from_inductive_loop,
                            )
                        )
            cur = nxt
            if not cur:
                break
        else_out = _run_loop_orelse(
            runner, cfg, loop, cur, outer_loop, outer_stop_bbs, capture_try_id
        )
        return break_exits + else_out

    if isinstance(seq_typ, (ListType, StrType)):
        return _exec_for_seq(
            runner, cfg, loop, iter_expr, seq_sv, tname, entry_st, body_stops, outer_loop, outer_stop_bbs, capture_try_id
        )

    if isinstance(seq_typ, (IntType,)):
        runner.ctx.record_obligation(
            exc_type="TypeError",
            reason_code=ReasonCode.UNHANDLED_RAISE,
            path_cond=cur_path,
            trigger_cond=z3.BoolVal(True),
            location=loc,
            message=f"TypeError: 'int' object is not iterable on line {loc.line}",
            branch_path=st.branch_path,
            env=work_env,
        )
        return []

    runner.hints.append(
        Hint(
            code=ReasonCode.UNSUPPORTED_CONSTRUCT,
            message=f"Iterable `{ast.unparse(iter_expr)}` on line {loc.line} is unsupported in SMT.",
            location=loc,
            suggestion="Iterate over `range(...)`, a typed `list[T]`, `str`, or fixed `tuple`.",
        )
    )
    return []


def _exec_for_range(
    runner: _SymRunner,
    cfg: SSACFG,
    loop: LoopIR,
    iter_expr: ast.Call,
    tname: str,
    st: _PathState,
    body_stops: frozenset[int],
    outer_loop: LoopIR | None,
    outer_stop_bbs: frozenset[int],
    capture_try_id: int | None,
) -> list[_PathState]:
    from guarantees.analyzer.backends.smt_single import _PathState

    z3 = require_z3()
    loc = loop.location
    work_env = dict(st.env)
    cur_path = st.path_cond

    for a in iter_expr.args:
        if isinstance(a, ast.Starred):
            runner.hints.append(
                Hint(
                    code=ReasonCode.STAR_ARGS,
                    message=f"Starred argument in `range(...)` on line {loc.line} is unsupported.",
                    location=loc,
                    suggestion="Pass explicit integer arguments to `range(...)`.",
                )
            )
            return []
    if iter_expr.keywords:
        if any(kw.arg is None for kw in iter_expr.keywords):
            runner.hints.append(
                Hint(
                    code=ReasonCode.STAR_ARGS,
                    message=f"Keyword unpacking in `range(...)` on line {loc.line} is unsupported.",
                    location=loc,
                    suggestion="Pass explicit positional integer arguments to `range(...)`.",
                )
            )
            return []
        runner.ctx.record_obligation(
            exc_type="TypeError",
            reason_code=ReasonCode.UNHANDLED_RAISE,
            path_cond=cur_path,
            trigger_cond=z3.BoolVal(True),
            location=loc,
            message=f"TypeError: range() takes no keyword arguments on line {loc.line}",
            branch_path=st.branch_path,
            env=work_env,
        )
        return []

    rargs = iter_expr.args
    if len(rargs) not in (1, 2, 3):
        runner.ctx.record_obligation(
            exc_type="TypeError",
            reason_code=ReasonCode.UNHANDLED_RAISE,
            path_cond=cur_path,
            trigger_cond=z3.BoolVal(True),
            location=loc,
            message=f"TypeError: range expected 1 to 3 arguments, got {len(rargs)} on line {loc.line}",
            branch_path=st.branch_path,
            env=work_env,
        )
        return []

    prev_ind = runner.ctx.from_inductive_loop
    prev_se = runner.ctx.allow_side_effects
    runner.ctx.from_inductive_loop = st.from_inductive_loop
    runner.ctx.allow_side_effects = True
    try:
        vals: list[Any] = []
        for a in rargs:
            encoded = _encode_range_int_arg(a, work_env, runner, cur_path, st.branch_path, loc)
            if encoded is None:
                return []
            v, cur_path = encoded
            vals.append(v)
    finally:
        runner.ctx.from_inductive_loop = prev_ind
        runner.ctx.allow_side_effects = prev_se

    const_range: range | None = None
    if len(vals) == 1:
        lo, hi, step = z3.IntVal(0), vals[0], z3.IntVal(1)
        ch = const_int(rargs[0])
        if ch is not None:
            const_range = range(ch)
    elif len(vals) == 2:
        lo, hi, step = vals[0], vals[1], z3.IntVal(1)
        cl, ch = const_int(rargs[0]), const_int(rargs[1])
        if cl is not None and ch is not None:
            const_range = range(cl, ch)
    else:
        lo, hi, step = vals[0], vals[1], vals[2]
        runner.ctx.record_obligation(
            exc_type="ValueError",
            reason_code=ReasonCode.DOMAIN_ERROR,
            path_cond=cur_path,
            trigger_cond=(step == 0),
            location=loc,
            message=f"ValueError: range() arg 3 must not be zero on line {loc.line}",
            branch_path=st.branch_path,
            env=work_env,
        )
        cur_path = conjoin(cur_path, step != 0)
        cl, ch, cs = const_int(rargs[0]), const_int(rargs[1]), const_int(rargs[2])
        if cl is not None and ch is not None and cs is not None:
            if cs == 0:
                return []
            const_range = range(cl, ch, cs)

    entry_st = _PathState(
        cur_path,
        work_env,
        st.branch_path,
        exc_stack=st.exc_stack,
        pending_exc=st.pending_exc,
        from_inductive_loop=st.from_inductive_loop,
    )

    # Exact unrolling for tiny constant ranges (sound and complete!)
    if const_range is not None and len(const_range) <= min(runner.bmc_depth, 16):
        cur = [entry_st]
        break_exits: list[_PathState] = []
        for idx_val in const_range:
            if runner.path_limit_exceeded:
                return []
            nxt: list[_PathState] = []
            for cs_st in cur:
                if not runner.check_path_budget(len(nxt) + len(break_exits), loc):
                    return []
                b_env = {**cs_st.env, tname: SymVal(INT_T, z3.IntVal(idx_val))}
                b_in = _PathState(
                    cs_st.path_cond,
                    b_env,
                    (*cs_st.branch_path, f"for@L{loc.line}[{idx_val}]"),
                    exc_stack=cs_st.exc_stack,
                    pending_exc=cs_st.pending_exc,
                    from_inductive_loop=cs_st.from_inductive_loop,
                )
                b_out, b_pops = runner.exec_block_region(
                    cfg,
                    loop.body_entry_id,
                    body_stops,
                    [b_in],
                    active_loop=loop,
                    skip_for_step_id=loop.node_id,
                    capture_try_id=capture_try_id,
                )
                runner.pending_try_pops.extend(b_pops)
                for bs in b_out:
                    if bs.status in ("normal", "continue"):
                        nxt.append(
                            _PathState(
                                bs.path_cond, bs.env, bs.branch_path,
                                exc_stack=bs.exc_stack, pending_exc=bs.pending_exc,
                                from_inductive_loop=bs.from_inductive_loop,
                            )
                        )
                    elif bs.status == "break":
                        break_exits.append(
                            _PathState(
                                bs.path_cond, bs.env, bs.branch_path,
                                exc_stack=bs.exc_stack, pending_exc=bs.pending_exc,
                                from_inductive_loop=bs.from_inductive_loop,
                            )
                        )
            cur = nxt
            if not cur:
                break
        else_out = _run_loop_orelse(
            runner, cfg, loop, cur, outer_loop, outer_stop_bbs, capture_try_id
        )
        return break_exits + else_out

    # BMC unrolling
    if runner.mode == "bmc":
        cur = [entry_st]
        normal_exits: list[_PathState] = []
        break_exits = []
        for k in range(runner.bmc_depth):
            if runner.path_limit_exceeded:
                return []
            iv = lo + step * k
            in_bounds = z3.If(step > 0, iv < hi, z3.And(step < 0, iv > hi))
            nxt = []
            for cs_st in cur:
                if not runner.check_path_budget(len(nxt) + len(normal_exits) + len(break_exits), loc):
                    return []
                exit_pc = conjoin(cs_st.path_cond, z3.Not(in_bounds))
                if not z3.is_false(exit_pc):
                    normal_exits.append(
                        _PathState(
                            exit_pc, dict(cs_st.env), cs_st.branch_path,
                            exc_stack=cs_st.exc_stack, pending_exc=cs_st.pending_exc,
                            from_inductive_loop=cs_st.from_inductive_loop,
                        )
                    )
                body_pc = conjoin(cs_st.path_cond, in_bounds)
                if z3.is_false(body_pc):
                    continue
                b_env = {**cs_st.env, tname: SymVal(INT_T, iv)}
                b_in = _PathState(
                    body_pc,
                    b_env,
                    (*cs_st.branch_path, f"for@L{loc.line}[{k}]"),
                    exc_stack=cs_st.exc_stack,
                    pending_exc=cs_st.pending_exc,
                    from_inductive_loop=cs_st.from_inductive_loop,
                )
                b_out, b_pops = runner.exec_block_region(
                    cfg,
                    loop.body_entry_id,
                    body_stops,
                    [b_in],
                    active_loop=loop,
                    skip_for_step_id=loop.node_id,
                    capture_try_id=capture_try_id,
                )
                runner.pending_try_pops.extend(b_pops)
                for bs in b_out:
                    if bs.status in ("normal", "continue"):
                        nxt.append(
                            _PathState(
                                bs.path_cond, bs.env, bs.branch_path,
                                exc_stack=bs.exc_stack, pending_exc=bs.pending_exc,
                                from_inductive_loop=bs.from_inductive_loop,
                            )
                        )
                    elif bs.status == "break":
                        break_exits.append(
                            _PathState(
                                bs.path_cond, bs.env, bs.branch_path,
                                exc_stack=bs.exc_stack, pending_exc=bs.pending_exc,
                                from_inductive_loop=bs.from_inductive_loop,
                            )
                        )
            cur = nxt
            if not cur:
                break
        if cur:
            runner.bmc_truncated = True
        else_out = _run_loop_orelse(
            runner, cfg, loop, normal_exits, outer_loop, outer_stop_bbs, capture_try_id
        )
        return break_exits + else_out

    # Inductive verification mode
    runner.used_induction = True
    body_mod_vars = _loop_body_modified_vars(
        runner, cfg, loop, work_env, extra_local_names=frozenset({tname})
    )
    mod_vars = loop.modified_vars | body_mod_vars
    target_modified_in_body = tname in body_mod_vars
    anns = runner.fn.loop_annotations.get(loop.node_id)
    inv_meta = anns.invariants if anns is not None else ()

    havoc_env = dict(work_env)
    for vname in sorted(mod_vars):
        if vname in work_env:
            fresh = _havoc_symval(runner.ctx, f"for_{vname}", work_env[vname])
            if fresh is None:
                runner.hints.append(
                    Hint(
                        code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                        message=f"Cannot havoc loop-modified variable `{vname}` on line {loc.line}.",
                        location=loc,
                        suggestion=f"Use an SMT-encodable static type for `{vname}`.",
                    )
                )
                return []
            havoc_env[vname] = fresh

    ivar = z3.Int(runner.ctx.fresh_name(f"iter_{tname}"))
    havoc_env[tname] = SymVal(INT_T, ivar)
    non_empty = z3.If(step > 0, lo < hi, z3.And(step < 0, lo > hi))
    in_bounds = z3.If(
        step > 0,
        z3.And(ivar >= lo, ivar < hi),
        z3.And(step < 0, ivar <= lo, ivar > hi),
    )

    inv_k = z3.BoolVal(True)
    inv_exit = z3.BoolVal(True)
    exit_havoc_env = dict(havoc_env)
    ivar_exit = z3.Int(runner.ctx.fresh_name(f"iter_exit_{tname}"))
    exit_inv_env = {**havoc_env, tname: SymVal(INT_T, ivar_exit)}

    if loop.invariants:
        init_env = {**work_env, tname: SymVal(INT_T, lo)}
        for idx_i, inv_expr in enumerate(loop.invariants):
            inv_loc = inv_meta[idx_i].location if idx_i < len(inv_meta) else loc
            inv_raw = inv_meta[idx_i].raw_expr if idx_i < len(inv_meta) else ast.unparse(inv_expr)
            sv_init = encode_expr(
                inv_expr, init_env, runner.ctx, conjoin(cur_path, non_empty), record_checks=False
            )
            if sv_init is None or (bi := truthy_bool(sv_init)) is None:
                runner.hints.append(
                    Hint(
                        code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                        message=f"Could not encode for-loop `# invariant: {inv_raw}` on entry.",
                        location=inv_loc,
                        suggestion="Write loop invariants using pure typed comparisons and arithmetic.",
                    )
                )
                return []
            s0 = make_solver(runner.timeout_ms)
            for ax in runner.ctx.axioms:
                s0.add(ax)
            s0.add(cur_path)
            s0.add(non_empty)
            s0.add(z3.Not(bi))
            v0, unk_rc0, unk_msg0 = safe_solver_check(s0, z3)
            if v0 == z3.sat:
                runner.hints.append(
                    Hint(
                        code=ReasonCode.INVALID_INVARIANT,
                        message=f"For-loop invariant `{inv_raw}` fails on entry.",
                        location=inv_loc,
                        suggestion="Adjust `# invariant:` so it holds before the first iteration.",
                    )
                )
            elif v0 == z3.unknown:
                runner.hints.append(
                    Hint(
                        code=unk_rc0 or ReasonCode.SOLVER_UNKNOWN,
                        message=f"Solver could not verify initiation of for-loop invariant `{inv_raw}` ({unk_msg0}).",
                        location=inv_loc,
                        suggestion="Simplify the loop invariant.",
                    )
                )

        k_parts: list[Any] = []
        exit_parts: list[Any] = []
        for idx_i, inv_expr in enumerate(loop.invariants):
            inv_loc = inv_meta[idx_i].location if idx_i < len(inv_meta) else loc
            inv_raw = inv_meta[idx_i].raw_expr if idx_i < len(inv_meta) else ast.unparse(inv_expr)
            sv_k = encode_expr(inv_expr, dict(havoc_env), runner.ctx, cur_path, record_checks=False)
            sv_e = encode_expr(inv_expr, dict(exit_inv_env), runner.ctx, cur_path, record_checks=False)
            if (
                sv_k is None
                or (bk := truthy_bool(sv_k)) is None
                or sv_e is None
                or (be := truthy_bool(sv_e)) is None
            ):
                runner.hints.append(
                    Hint(
                        code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                        message=f"Could not encode inductive for-loop invariant `{inv_raw}`.",
                        location=inv_loc,
                        suggestion="Simplify the loop invariant.",
                    )
                )
                return []
            k_parts.append(bk)
            exit_parts.append(be)
        inv_k = z3.And(*k_parts) if k_parts else z3.BoolVal(True)
        inv_exit = z3.And(*exit_parts) if exit_parts else z3.BoolVal(True)

    prev_ind = runner.ctx.from_inductive_loop
    runner.ctx.from_inductive_loop = True
    try:
        b_in = _PathState(
            path_cond=conjoin(cur_path, z3.And(in_bounds, inv_k)),
            env=dict(havoc_env),
            branch_path=(*st.branch_path, f"for@L{loc.line}[ind]"),
            exc_stack=st.exc_stack,
            pending_exc=st.pending_exc,
            from_inductive_loop=True,
        )
        b_out, b_pops = runner.exec_block_region(
            cfg,
            loop.body_entry_id,
            body_stops,
            [b_in],
            active_loop=loop,
            skip_for_step_id=loop.node_id,
            capture_try_id=capture_try_id,
        )
        runner.pending_try_pops.extend(b_pops)
    finally:
        runner.ctx.from_inductive_loop = prev_ind

    # Check static type stability across back-edges (excluding loop index rebound to int each step).
    check_env = {k: v for k, v in havoc_env.items() if k != tname}
    _verify_inductive_type_stability(runner, check_env, b_out, loc)

    if loop.invariants:
        for bs in b_out:
            if bs.status in ("normal", "continue"):
                nxt_env = {**bs.env, tname: SymVal(INT_T, ivar + step)}
                for idx_i, inv_expr in enumerate(loop.invariants):
                    inv_loc = inv_meta[idx_i].location if idx_i < len(inv_meta) else loc
                    inv_raw = inv_meta[idx_i].raw_expr if idx_i < len(inv_meta) else ast.unparse(inv_expr)
                    svn = encode_expr(inv_expr, nxt_env, runner.ctx, bs.path_cond, record_checks=False)
                    if svn is None or (bn := truthy_bool(svn)) is None:
                        runner.hints.append(
                            Hint(
                                code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                                message=f"Could not encode post-step for-loop invariant `{inv_raw}`.",
                                location=inv_loc,
                                suggestion="Ensure loop invariant variables retain encodable types.",
                            )
                        )
                        continue
                    s1 = make_solver(runner.timeout_ms)
                    for ax in runner.ctx.axioms:
                        s1.add(ax)
                    s1.add(bs.path_cond)
                    s1.add(z3.Not(bn))
                    v1, unk_rc1, unk_msg1 = safe_solver_check(s1, z3)
                    if v1 == z3.sat:
                        runner.hints.append(
                            Hint(
                                code=ReasonCode.WEAK_INVARIANT,
                                message=f"For-loop invariant `{inv_raw}` is not preserved.",
                                location=inv_loc,
                                suggestion="Strengthen `# invariant:` across loop iterations.",
                            )
                        )
                    elif v1 == z3.unknown:
                        runner.hints.append(
                            Hint(
                                code=unk_rc1 or ReasonCode.SOLVER_UNKNOWN,
                                message=f"Solver could not verify preservation of for-loop invariant `{inv_raw}` ({unk_msg1}).",
                                location=inv_loc,
                                suggestion="Simplify the loop invariant.",
                            )
                        )

    # Split 0-iteration exit (exact pre-loop state!) and >=1-iteration exit (constrained `ivar_exit`).
    at_exit_bound = z3.If(
        step > 0,
        z3.And(ivar_exit >= hi, ivar_exit < hi + step, ivar_exit >= lo + step),
        z3.And(step < 0, ivar_exit <= hi, ivar_exit > hi + step, ivar_exit <= lo + step),
    )
    # Bind exit loop target to `ivar_exit - step` only when the loop body never modifies it;
    # otherwise CPython retains the body's last assignment on exit, so havoc soundly.
    if target_modified_in_body:
        exit_target = _resolve_modified_for_target_exit(
            runner, tname, havoc_env[tname], b_out, loc
        )
        if exit_target.sound and exit_target.symval is not None:
            exit_havoc_env[tname] = exit_target.symval
        else:
            exit_havoc_env.pop(tname, None)
    else:
        exit_havoc_env[tname] = SymVal(INT_T, ivar_exit - step)
    has_continuing_body = runner.path_limit_exceeded or any(
        bs.status in ("normal", "continue") for bs in b_out
    )
    normal_exits: list[_PathState] = [
        _PathState(
            path_cond=conjoin(cur_path, z3.Not(non_empty)),
            env=dict(work_env),
            branch_path=(*st.branch_path, f"for@L{loc.line}[0]"),
            exc_stack=st.exc_stack,
            pending_exc=st.pending_exc,
            from_inductive_loop=st.from_inductive_loop,
        ),
    ]
    if has_continuing_body:
        normal_exits.append(
            _PathState(
                path_cond=conjoin(cur_path, z3.And(non_empty, at_exit_bound, inv_exit)),
                env=exit_havoc_env,
                branch_path=(*st.branch_path, f"for@L{loc.line}[exit]"),
                exc_stack=st.exc_stack,
                pending_exc=st.pending_exc,
                from_inductive_loop=True,
            )
        )
    break_exits: list[_PathState] = []
    for bs in b_out:
        if bs.status == "break":
            break_exits.append(
                _PathState(
                    bs.path_cond,
                    bs.env,
                    bs.branch_path,
                    exc_stack=bs.exc_stack,
                    pending_exc=bs.pending_exc,
                    from_inductive_loop=True,
                )
            )
    else_out = _run_loop_orelse(
        runner, cfg, loop, normal_exits, outer_loop, outer_stop_bbs, capture_try_id
    )
    return break_exits + else_out


def _seq_elem_at(seq_sv: SymVal, idx: Any) -> SymVal:
    z3 = require_z3()
    if isinstance(seq_sv.typ, ListType):
        return make_elem_symval(seq_sv.typ.elem, z3.Select(seq_sv.val, idx))
    assert isinstance(seq_sv.typ, StrType)
    return SymVal(typ=STR_T, val=z3.SubString(seq_sv.val, idx, z3.IntVal(1)), length=z3.IntVal(1))


def _exec_for_seq(
    runner: _SymRunner,
    cfg: SSACFG,
    loop: LoopIR,
    iter_expr: ast.expr,
    seq_sv: SymVal,
    tname: str,
    entry_st: _PathState,
    body_stops: frozenset[int],
    outer_loop: LoopIR | None,
    outer_stop_bbs: frozenset[int],
    capture_try_id: int | None,
) -> list[_PathState]:
    from guarantees.analyzer.backends.smt_single import _PathState

    z3 = require_z3()
    loc = loop.location
    seq_var_name = iter_expr.id if isinstance(iter_expr, ast.Name) else None
    seq_len = (
        seq_sv.length
        if seq_sv.length is not None
        else z3.Length(seq_sv.val)
    )

    if runner.mode == "bmc":
        cur = [entry_st]
        normal_exits: list[_PathState] = []
        break_exits: list[_PathState] = []
        for k in range(runner.bmc_depth):
            if runner.path_limit_exceeded:
                return []
            kv = z3.IntVal(k)
            nxt: list[_PathState] = []
            for cs_st in cur:
                if not runner.check_path_budget(len(nxt) + len(normal_exits) + len(break_exits), loc):
                    return []
                # Track live CPython list_iterator mutation when iterating a named list variable!
                live_seq = seq_sv
                if seq_var_name is not None and seq_var_name in cs_st.env and isinstance(seq_sv.typ, ListType):
                    cand = unwrap_opt(cs_st.env[seq_var_name])
                    if isinstance(cand.typ, ListType) and cand.typ == seq_sv.typ and (
                        collect_symval_origins(cand) & collect_symval_origins(seq_sv)
                    ):
                        live_seq = cand
                live_len = (
                    live_seq.length
                    if live_seq.length is not None
                    else z3.Length(live_seq.val)
                )
                in_b = kv < live_len
                exit_pc = conjoin(cs_st.path_cond, z3.Not(in_b))
                if not z3.is_false(exit_pc):
                    normal_exits.append(
                        _PathState(
                            exit_pc, dict(cs_st.env), cs_st.branch_path,
                            exc_stack=cs_st.exc_stack, pending_exc=cs_st.pending_exc,
                            from_inductive_loop=cs_st.from_inductive_loop,
                        )
                    )
                body_pc = conjoin(cs_st.path_cond, in_b)
                if z3.is_false(body_pc):
                    continue
                b_env = {**cs_st.env, tname: _seq_elem_at(live_seq, kv)}
                b_in = _PathState(
                    body_pc,
                    b_env,
                    (*cs_st.branch_path, f"for@L{loc.line}[{k}]"),
                    exc_stack=cs_st.exc_stack,
                    pending_exc=cs_st.pending_exc,
                    from_inductive_loop=cs_st.from_inductive_loop,
                )
                b_out, b_pops = runner.exec_block_region(
                    cfg,
                    loop.body_entry_id,
                    body_stops,
                    [b_in],
                    active_loop=loop,
                    skip_for_step_id=loop.node_id,
                    capture_try_id=capture_try_id,
                )
                runner.pending_try_pops.extend(b_pops)
                for bs in b_out:
                    if bs.status in ("normal", "continue"):
                        nxt.append(
                            _PathState(
                                bs.path_cond, bs.env, bs.branch_path,
                                exc_stack=bs.exc_stack, pending_exc=bs.pending_exc,
                                from_inductive_loop=bs.from_inductive_loop,
                            )
                        )
                    elif bs.status == "break":
                        break_exits.append(
                            _PathState(
                                bs.path_cond, bs.env, bs.branch_path,
                                exc_stack=bs.exc_stack, pending_exc=bs.pending_exc,
                                from_inductive_loop=bs.from_inductive_loop,
                            )
                        )
            cur = nxt
            if not cur:
                break
        if cur:
            runner.bmc_truncated = True
        else_out = _run_loop_orelse(
            runner, cfg, loop, normal_exits, outer_loop, outer_stop_bbs, capture_try_id
        )
        return break_exits + else_out

    # Inductive mode for `for x in seq:`
    runner.used_induction = True
    body_mod_vars = _loop_body_modified_vars(
        runner, cfg, loop, entry_st.env, extra_local_names=frozenset({tname})
    )
    mod_vars = loop.modified_vars | body_mod_vars
    target_modified_in_body = tname in body_mod_vars
    anns = runner.fn.loop_annotations.get(loop.node_id)
    inv_meta = anns.invariants if anns is not None else ()

    havoc_env = dict(entry_st.env)
    for vname in sorted(mod_vars):
        if vname in entry_st.env:
            fresh = _havoc_symval(runner.ctx, f"for_{vname}", entry_st.env[vname])
            if fresh is None:
                runner.hints.append(
                    Hint(
                        code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                        message=f"Cannot havoc loop-modified variable `{vname}` on line {loc.line}.",
                        location=loc,
                        suggestion=f"Use an SMT-encodable static type for `{vname}`.",
                    )
                )
                return []
            havoc_env[vname] = fresh

    # If the iterated container (or any alias) is mutated in the loop body, read from
    # the havoced container rather than the stale pre-loop array snapshot.
    seq_mutated = False
    seq_origins = collect_symval_origins(seq_sv)
    if isinstance(seq_sv.typ, ListType):
        if seq_var_name is not None and seq_var_name in mod_vars:
            seq_mutated = True
        elif seq_origins:
            for mv in mod_vars:
                if mv in entry_st.env and (collect_symval_origins(entry_st.env[mv]) & seq_origins):
                    seq_mutated = True
                    break

    non_empty = seq_len > 0
    idx = z3.Int(runner.ctx.fresh_name("seq_idx"))
    if seq_mutated:
        assert isinstance(seq_sv.typ, ListType)
        elem_sv = runner.ctx.fresh_sym(runner.ctx.fresh_name(f"iter_{tname}"), seq_sv.typ.elem)
        if elem_sv is None:
            return []
        iter_guard = z3.BoolVal(True)
    else:
        elem_sv = _seq_elem_at(seq_sv, idx)
        iter_guard = z3.And(idx >= 0, idx < seq_len)

    havoc_env[tname] = elem_sv
    inv_refs_target = [
        tname in collect_free_reads(inv_expr) for inv_expr in loop.invariants
    ]
    k_parts: list[Any] = []
    inv_k = z3.BoolVal(True)
    if loop.invariants:
        init_env = {**entry_st.env, tname: _seq_elem_at(seq_sv, z3.IntVal(0))}
        init_cond = conjoin(entry_st.path_cond, non_empty)
        for idx_i, inv_expr in enumerate(loop.invariants):
            inv_loc = inv_meta[idx_i].location if idx_i < len(inv_meta) else loc
            inv_raw = inv_meta[idx_i].raw_expr if idx_i < len(inv_meta) else ast.unparse(inv_expr)
            sv_init = encode_expr(
                inv_expr, dict(init_env), runner.ctx, init_cond, record_checks=False
            )
            if sv_init is None or (bi := truthy_bool(sv_init)) is None:
                runner.hints.append(
                    Hint(
                        code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                        message=f"Could not encode loop invariant `{inv_raw}` on entry.",
                        location=inv_loc,
                        suggestion="Simplify the loop invariant.",
                    )
                )
                return []
            s0 = make_solver(runner.timeout_ms)
            for ax in runner.ctx.axioms:
                s0.add(ax)
            s0.add(init_cond)
            s0.add(z3.Not(bi))
            v0, unk_rc0, unk_msg0 = safe_solver_check(s0, z3)
            if v0 == z3.sat:
                runner.hints.append(
                    Hint(
                        code=ReasonCode.INVALID_INVARIANT,
                        message=f"For-loop invariant `{inv_raw}` fails on entry.",
                        location=inv_loc,
                        suggestion="Adjust `# invariant:` so it holds before the first iteration.",
                    )
                )
            elif v0 == z3.unknown:
                runner.hints.append(
                    Hint(
                        code=unk_rc0 or ReasonCode.SOLVER_UNKNOWN,
                        message=f"Solver could not verify initiation of `{inv_raw}` ({unk_msg0}).",
                        location=inv_loc,
                        suggestion="Simplify the loop invariant.",
                    )
                )
        for idx_i, inv_expr in enumerate(loop.invariants):
            inv_loc = inv_meta[idx_i].location if idx_i < len(inv_meta) else loc
            inv_raw = inv_meta[idx_i].raw_expr if idx_i < len(inv_meta) else ast.unparse(inv_expr)
            sv_k = encode_expr(inv_expr, dict(havoc_env), runner.ctx, entry_st.path_cond, record_checks=False)
            if sv_k is None or (bk := truthy_bool(sv_k)) is None:
                runner.hints.append(
                    Hint(
                        code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                        message=f"Could not encode inductive invariant `{inv_raw}`.",
                        location=inv_loc,
                        suggestion="Simplify the loop invariant.",
                    )
                )
                return []
            k_parts.append(bk)
        inv_k = z3.And(*k_parts) if k_parts else z3.BoolVal(True)

    prev_ind = runner.ctx.from_inductive_loop
    runner.ctx.from_inductive_loop = True
    try:
        b_in = _PathState(
            path_cond=conjoin(entry_st.path_cond, z3.And(non_empty, iter_guard, inv_k)),
            env=dict(havoc_env),
            branch_path=(*entry_st.branch_path, f"for@L{loc.line}[ind]"),
            exc_stack=entry_st.exc_stack,
            pending_exc=entry_st.pending_exc,
            from_inductive_loop=True,
        )
        b_out, b_pops = runner.exec_block_region(
            cfg,
            loop.body_entry_id,
            body_stops,
            [b_in],
            active_loop=loop,
            skip_for_step_id=loop.node_id,
            capture_try_id=capture_try_id,
        )
        runner.pending_try_pops.extend(b_pops)
    finally:
        runner.ctx.from_inductive_loop = prev_ind

    check_env = {k: v for k, v in havoc_env.items() if k != tname}
    _verify_inductive_type_stability(runner, check_env, b_out, loc)

    if loop.invariants:
        for bs in b_out:
            if bs.status in ("normal", "continue"):
                for idx_i, inv_expr in enumerate(loop.invariants):
                    inv_loc = inv_meta[idx_i].location if idx_i < len(inv_meta) else loc
                    inv_raw = inv_meta[idx_i].raw_expr if idx_i < len(inv_meta) else ast.unparse(inv_expr)
                    if inv_refs_target[idx_i]:
                        if seq_mutated:
                            assert isinstance(seq_sv.typ, ListType)
                            next_elem = runner.ctx.fresh_sym(
                                runner.ctx.fresh_name(f"iter_next_{tname}"),
                                seq_sv.typ.elem,
                            )
                            if next_elem is None:
                                runner.hints.append(
                                    Hint(
                                        code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                                        message=f"Could not havoc next element for `{inv_raw}` on mutated sequence.",
                                        location=inv_loc,
                                        suggestion="Avoid referencing the loop target in invariants of a mutated sequence.",
                                    )
                                )
                                continue
                            pres_env = {**bs.env, tname: next_elem}
                            pres_cond = bs.path_cond
                        else:
                            pres_env = {**bs.env, tname: _seq_elem_at(seq_sv, idx + 1)}
                            pres_cond = conjoin(bs.path_cond, idx + 1 < seq_len)
                    else:
                        pres_env = dict(bs.env)
                        pres_cond = bs.path_cond
                    svn = encode_expr(inv_expr, pres_env, runner.ctx, pres_cond, record_checks=False)
                    if svn is None or (bn := truthy_bool(svn)) is None:
                        runner.hints.append(
                            Hint(
                                code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                                message=f"Could not encode post-step invariant `{inv_raw}`.",
                                location=inv_loc,
                                suggestion="Ensure loop invariant variables retain encodable types.",
                            )
                        )
                        continue
                    s1 = make_solver(runner.timeout_ms)
                    for ax in runner.ctx.axioms:
                        s1.add(ax)
                    s1.add(pres_cond)
                    s1.add(z3.Not(bn))
                    v1, unk_rc1, unk_msg1 = safe_solver_check(s1, z3)
                    if v1 == z3.sat:
                        runner.hints.append(
                            Hint(
                                code=ReasonCode.WEAK_INVARIANT,
                                message=f"For-loop invariant `{inv_raw}` is not preserved.",
                                location=inv_loc,
                                suggestion="Strengthen `# invariant:` across loop iterations.",
                            )
                        )
                    elif v1 == z3.unknown:
                        runner.hints.append(
                            Hint(
                                code=unk_rc1 or ReasonCode.SOLVER_UNKNOWN,
                                message=f"Solver could not verify preservation of `{inv_raw}` ({unk_msg1}).",
                                location=inv_loc,
                                suggestion="Simplify the loop invariant.",
                            )
                        )

    exit_env = dict(havoc_env)
    if target_modified_in_body:
        exit_target = _resolve_modified_for_target_exit(
            runner, tname, elem_sv, b_out, loc
        )
        if exit_target.sound and exit_target.symval is not None:
            exit_env[tname] = exit_target.symval
        else:
            exit_env.pop(tname, None)
    elif not seq_mutated:
        exit_env[tname] = _seq_elem_at(seq_sv, seq_len - 1)
    else:
        assert isinstance(seq_sv.typ, ListType)
        exit_elem = runner.ctx.fresh_sym(
            runner.ctx.fresh_name(f"for_exit_{tname}"), seq_sv.typ.elem
        )
        if exit_elem is None:
            exit_env.pop(tname, None)
        else:
            exit_env[tname] = exit_elem

    exit_inv_parts: list[Any] = []
    for idx_i, inv_expr in enumerate(loop.invariants):
        if not inv_refs_target[idx_i]:
            exit_inv_parts.append(k_parts[idx_i])
        elif (
            not seq_mutated
            and tname in exit_env
            and not runner.path_limit_exceeded
            and _check_seq_exit_invariant(runner, inv_expr, b_out, idx, seq_len)
        ):
            sv_e = encode_expr(
                inv_expr, dict(exit_env), runner.ctx, entry_st.path_cond, record_checks=False
            )
            if sv_e is not None and (be := truthy_bool(sv_e)) is not None:
                exit_inv_parts.append(be)
    inv_exit = z3.And(*exit_inv_parts) if exit_inv_parts else z3.BoolVal(True)

    has_continuing_body = runner.path_limit_exceeded or any(
        bs.status in ("normal", "continue") for bs in b_out
    )
    normal_exits: list[_PathState] = [
        _PathState(
            path_cond=conjoin(entry_st.path_cond, seq_len == 0),
            env=dict(entry_st.env),
            branch_path=(*entry_st.branch_path, f"for@L{loc.line}[0]"),
            exc_stack=entry_st.exc_stack,
            pending_exc=entry_st.pending_exc,
            from_inductive_loop=entry_st.from_inductive_loop,
        ),
    ]
    if has_continuing_body:
        normal_exits.append(
            _PathState(
                path_cond=conjoin(entry_st.path_cond, z3.And(non_empty, inv_exit)),
                env=exit_env,
                branch_path=(*entry_st.branch_path, f"for@L{loc.line}[exit]"),
                exc_stack=entry_st.exc_stack,
                pending_exc=entry_st.pending_exc,
                from_inductive_loop=True,
            )
        )
    break_exits: list[_PathState] = []
    for bs in b_out:
        if bs.status == "break":
            break_exits.append(
                _PathState(
                    bs.path_cond,
                    bs.env,
                    bs.branch_path,
                    exc_stack=bs.exc_stack,
                    pending_exc=bs.pending_exc,
                    from_inductive_loop=True,
                )
            )
    else_out = _run_loop_orelse(
        runner, cfg, loop, normal_exits, outer_loop, outer_stop_bbs, capture_try_id
    )
    return break_exits + else_out
