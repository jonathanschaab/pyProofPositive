"""2-way self-composition Z3 backend over Stage 3 SSA CFGs for relational hyperproperties.

Verifies ``@idempotent``, ``@monotonic``, ``@anti_monotonic``, and ``@roundtrip``
by lowering functions to renamed ``SSACFG`` copies (``clone_renamed("_1")`` and
``clone_renamed("_2")``), enforcing pure/deterministic effect preconditions,
checking uncaught exception obligations across both runs, and falling back to
bounded model checking (BMC) whenever inductive loop over-approximation produces
a candidate counterexample.

Also provides semantic 2-way non-interference refinement for ``@no_leak`` and
program-point timing/exception equivalence refinement for ``@constant_time``.
"""

from __future__ import annotations

import ast
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

from guarantees.analyzer.backends._smt_try_loop import safe_solver_check
from guarantees.analyzer.backends.effects import (
    EffectSummary,
    EffectWitness,
    compute_effect_summaries,
)
from guarantees.analyzer.backends.smt_expr import (
    AbstractSource,
    EncodeContext,
    SafetyObligation,
    SymVal,
    conjoin,
    const_int,
    container_kinds_in_type,
    encode_expr,
    encode_lambda_predicate,
    extract_inputs,
    extract_symval,
    flatten_optional_type,
    fp_observational_eq,
    fp_val_from_python,
    gate_path_after_obligations,
    is_mutable_container_type,
    is_none_expr,
    make_solver,
    materialize_empty_dict,
    materialize_empty_list,
    may_trigger_nan_identity,
    nan_identity_conflict,
    pin_inputs_from_model,
    require_z3,
    solver_unknown_reason,
    truthy_bool,
    unwrap_opt,
    z3_sort_for_scalar,
)
from guarantees.analyzer.backends.smt_single import (
    DEFAULT_MAX_PATHS,
    ExecutionSummary,
    ReturnOutcome,
    WitnessValidationResult,
    WitnessValidationStatus,
    _normalize_workspace_funcs,
    _PathState,
    _SymRunner,
    build_overapprox_hint,
    execute_function_symbolic,
    verify_definite_obligation_violation,
)
from guarantees.analyzer.callgraph import CallGraph
from guarantees.analyzer.exceptions_hierarchy import normalize_exc_name
from guarantees.analyzer.ir import (
    INT_T,
    BoolType,
    DictType,
    EmptyDictType,
    EmptyListType,
    ExceptMatchInstr,
    FloatType,
    GhostAlloc,
    GhostTaint,
    GhostTick,
    IntType,
    ListType,
    LoopIR,
    MatchCaseInstr,
    NoneType,
    OptionalType,
    PhiInstr,
    SSACFG,
    StaticType,
    StrType,
    TryPopInstr,
    TopType,
    TupleType,
    UnknownType,
    format_static_type,
    strict_types_compatible,
)
from guarantees.analyzer.lowering import lower_to_ssa
from guarantees.analyzer.parser import ParsedFunction, ParsedGuarantee, ParsedModule
from guarantees.analyzer.results import (
    CheckResult,
    Counterexample,
    Hint,
    Outcome,
    ProofBasis,
    ReasonCode,
    SourceLocation,
)
from guarantees.analyzer.stubs import StubRegistry
from guarantees.specs import GuaranteeKind

_ExprSpan = tuple[type[ast.AST], int, int, int | None, int | None]

_LOOP_HINT_CODES: frozenset[ReasonCode] = frozenset(
    {
        ReasonCode.WEAK_INVARIANT,
        ReasonCode.MISSING_INVARIANT,
        ReasonCode.INVALID_INVARIANT,
    }
)

_SOLVER_HINT_CODES: frozenset[ReasonCode] = frozenset(
    {
        ReasonCode.SOLVER_TIMEOUT,
        ReasonCode.SOLVER_UNKNOWN,
    }
)

_CT_FIXED_TIME_CALLS: frozenset[str] = frozenset(
    {
        "builtins.abs",
        "builtins.bool",
        "builtins.len",
        "hmac.compare_digest",
        "secrets.compare_digest",
    }
)

_WorkspaceMap = Mapping[str, ParsedFunction | tuple[ParsedFunction, ParsedModule]]

__all__ = [
    "check_idempotent",
    "check_monotonic",
    "check_roundtrip",
    "refine_no_leak_smt",
    "refine_constant_time_smt",
]


@dataclass(frozen=True, slots=True)
class _RelPassOutcome:
    """Result of a single inductive or BMC relational verification pass."""

    result: CheckResult | None = None
    need_bmc: bool = False
    hints: tuple[Hint, ...] = ()
    unknown: tuple[ReasonCode, str] | None = None
    used_induction: bool = False


@dataclass(frozen=True, slots=True)
class _ExprIndex:
    """Ownership, span, and syntactic-role index for expressions inside one function."""

    owned_expr_ids: frozenset[int]
    span_counts: Mapping[_ExprSpan, int]
    for_iter_ids: frozenset[int]
    while_cond_ids: frozenset[int]
    match_subject_map: Mapping[int, ast.Match]
    augassign_rhs_map: Mapping[int, ast.AugAssign]
    enclosing_loop_lines: Mapping[int, frozenset[int]]


@dataclass(frozen=True, slots=True)
class _SiteObservation:
    """Symbolic program-point state captured immediately before evaluating a target expr."""

    path_cond: Any
    env: Mapping[str, SymVal]
    expr: ast.expr
    iter_key: tuple[str, ...]
    from_inductive_loop: bool
    unobservable: bool = False
    unobservable_reason: str = ""


@dataclass(frozen=True, slots=True)
class _TimingObligation:
    """Single timing-observable component extracted from a finding expression."""

    label: str
    kind: str  # "bool" | "value" | "int"
    sv: SymVal | None = None
    z3_expr: Any = None
    unencodable: bool = False
    unencodable_reason: str = ""


# ---------------------------------------------------------------------------
# Effect / purity / determinism gating
# ---------------------------------------------------------------------------


def _lookup_effect_summary(
    target_fn: ParsedFunction,
    summaries: Mapping[str, EffectSummary],
    callgraph: CallGraph | None = None,
) -> EffectSummary | None:
    if callgraph is not None:
        for key, (cand_fn, _) in callgraph.functions.items():
            if cand_fn.node is target_fn.node and key in summaries:
                return summaries[key]
        if target_fn.canonical_name in callgraph.canonical_collisions:
            return None
    unique_key = (
        f"{target_fn.canonical_name}@{target_fn.filename}"
        f":{target_fn.location.line}:{id(target_fn.node)}"
    )
    if unique_key in summaries:
        return summaries[unique_key]
    return summaries.get(target_fn.canonical_name)


def _compute_local_effect_summary(
    fn: ParsedFunction,
    mod: ParsedModule,
    stubs: StubRegistry,
    *,
    cfgs: Mapping[str, SSACFG] | None = None,
    workspace_funcs: _WorkspaceMap | None = None,
) -> EffectSummary | None:
    if mod.scope is None:
        return None
    modules_by_id: dict[int, ParsedModule] = {id(mod): mod}
    if workspace_funcs is not None:
        for entry in workspace_funcs.values():
            if isinstance(entry, tuple):
                _, wmod = entry
                modules_by_id[id(wmod)] = wmod
    cg = CallGraph.build(list(modules_by_id.values()))
    summaries = compute_effect_summaries(cg, stubs, cfgs=cfgs)
    return _lookup_effect_summary(fn, summaries, cg)


def _inconclusive_determinism(
    owner_fn: ParsedFunction,
    checked_fn: ParsedFunction,
    gname: str,
    loc: SourceLocation,
    detail: str,
    suggestion: str,
    witness: EffectWitness | None = None,
) -> CheckResult:
    w_loc = witness.location if witness is not None and witness.location.line else loc
    return CheckResult(
        function=owner_fn.name,
        qualname=owner_fn.qualname,
        guarantee=gname,
        outcome=Outcome.INCONCLUSIVE,
        proof_basis=ProofBasis.UNPROVEN_SUBSET,
        reason_code=ReasonCode.REQUIRES_DETERMINISM,
        message=f"Cannot verify @{gname}: `{checked_fn.qualname}` {detail}.",
        location=w_loc,
        hints=(
            Hint(
                code=ReasonCode.REQUIRES_DETERMINISM,
                message=f"Relational properties require pure, deterministic functions ({detail}).",
                location=w_loc,
                suggestion=suggestion,
            ),
        ),
    )


def _require_pure_deterministic(
    owner_fn: ParsedFunction,
    checked_fn: ParsedFunction,
    gname: str,
    loc: SourceLocation,
    effect_sum: EffectSummary | None,
) -> CheckResult | None:
    """Enforce purity, determinism, and absence of mutation/unknown effects."""
    if effect_sum is None:
        return _inconclusive_determinism(
            owner_fn,
            checked_fn,
            gname,
            loc,
            "has no computed effect summary",
            "Ensure the module parses with a valid scope before relational verification.",
        )

    if effect_sum.is_nondeterministic:
        w = effect_sum.is_nondeterministic[0]
        return CheckResult(
            function=owner_fn.name,
            qualname=owner_fn.qualname,
            guarantee=gname,
            outcome=Outcome.REFUTED,
            proof_basis=ProofBasis.COUNTEREXAMPLE_STATIC,
            reason_code=ReasonCode.REQUIRES_DETERMINISM,
            message=(
                f"Refuted @{gname}: `{checked_fn.qualname}` is nondeterministic "
                f"({w.message} on line {w.location.line})."
            ),
            location=w.location,
        )

    checks: tuple[tuple[Sequence[EffectWitness], str, str], ...] = (
        (
            effect_sum.writes_global,
            "writes mutable global state",
            "Pass and return state explicitly instead of mutating globals.",
        ),
        (
            effect_sum.reads_global,
            "reads mutable global state",
            "Pass state explicitly as parameters instead of reading globals.",
        ),
        (
            effect_sum.writes_nonlocal,
            "writes enclosing nonlocal state",
            "Pass and return state explicitly instead of mutating nonlocal variables.",
        ),
        (
            effect_sum.reads_nonlocal,
            "reads enclosing nonlocal state",
            "Pass closure state explicitly as parameters instead of reading nonlocals.",
        ),
        (
            effect_sum.performs_io,
            "performs I/O side effects",
            "Remove I/O operations from functions checked with relational guarantees.",
        ),
        (
            effect_sum.is_impure,
            "invokes impure operations",
            "Use pure, deterministic helper functions.",
        ),
        (
            effect_sum.mutates_unknown_owner,
            "may mutate a container of unknown ownership",
            "Operate on fresh copies and annotate callees with `@pure`.",
        ),
    )
    for bucket, desc, sugg in checks:
        if bucket:
            w = bucket[0]
            return _inconclusive_determinism(
                owner_fn, checked_fn, gname, loc, f"{desc} ({w.message})", sugg, w
            )

    if effect_sum.mutates_param:
        first_idx = min(effect_sum.mutates_param)
        w = effect_sum.mutates_param[first_idx]
        return _inconclusive_determinism(
            owner_fn,
            checked_fn,
            gname,
            loc,
            f"mutates input parameter #{first_idx} in place ({w.message})",
            "Copy mutable container parameters before modifying them.",
            w,
        )
    if effect_sum.mutates_param_deep:
        first_idx = min(effect_sum.mutates_param_deep)
        return _inconclusive_determinism(
            owner_fn,
            checked_fn,
            gname,
            loc,
            f"mutates nested contents of input parameter #{first_idx}",
            "Copy nested mutable container parameters before modifying them.",
        )
    if effect_sum.mutates_vararg or effect_sum.mutates_kwarg:
        return _inconclusive_determinism(
            owner_fn,
            checked_fn,
            gname,
            loc,
            "mutates variadic input arguments in place",
            "Avoid in-place mutation of `*args` / `**kwargs`.",
        )

    # Check purity/determinism/read-only/no-IO unknown buckets (blocking is orthogonal
    # to algebraic laws and omitted by pure synchronous stdlib stubs).
    for unk_bucket in (
        effect_sum.unknown_purity,
        effect_sum.unknown_deterministic,
        effect_sum.unknown_read_only,
        effect_sum.unknown_no_io,
    ):
        if unk_bucket:
            w = unk_bucket[0]
            return _inconclusive_determinism(
                owner_fn,
                checked_fn,
                gname,
                loc,
                f"has unproven purity/determinism ({w.message})",
                w.suggestion or "Annotate callees or stubs with `@pure` / `@deterministic`.",
                w,
            )

    return None


def _no_leak_side_effect_witness(
    fn: ParsedFunction,
    effect_sum: EffectSummary | None,
    loc: SourceLocation,
) -> CheckResult | None:
    """Ensure ``refine_no_leak_smt`` never verifies a function with unmodeled side effects."""
    if effect_sum is None:
        return _inconclusive_determinism(
            fn, fn, "no_leak", loc, "has no computed effect summary", "Ensure valid module scope."
        )
    if effect_sum.is_nondeterministic:
        w = effect_sum.is_nondeterministic[0]
        return _inconclusive_determinism(
            fn, fn, "no_leak", loc, f"is nondeterministic ({w.message})", "Avoid nondeterminism.", w
        )
    for bucket, desc in (
        (effect_sum.performs_io, "performs I/O"),
        (effect_sum.writes_global, "writes global state"),
        (effect_sum.writes_nonlocal, "writes nonlocal state"),
        (effect_sum.is_impure, "invokes impure operations"),
        (effect_sum.mutates_unknown_owner, "mutates a container of unknown ownership"),
        (effect_sum.unknown_purity, "has unproven purity"),
    ):
        if bucket:
            w = bucket[0]
            return _inconclusive_determinism(
                fn,
                fn,
                "no_leak",
                loc,
                f"{desc} ({w.message})",
                "Return values directly without observable side effects.",
                w,
            )
    if (
        effect_sum.mutates_param
        or effect_sum.mutates_param_deep
        or effect_sum.mutates_vararg
        or effect_sum.mutates_kwarg
    ):
        w = (
            effect_sum.mutates_param[min(effect_sum.mutates_param)]
            if effect_sum.mutates_param
            else None
        )
        return _inconclusive_determinism(
            fn,
            fn,
            "no_leak",
            loc,
            "mutates caller-visible input parameters",
            "Avoid mutating input parameters when proving return-value non-interference.",
            w,
        )
    return None


# ---------------------------------------------------------------------------
# SSA CFG preparation & parameter helpers
# ---------------------------------------------------------------------------


def _lookup_cfg(
    fn: ParsedFunction,
    mod: ParsedModule,
    cfgs: Mapping[str, SSACFG] | None,
) -> SSACFG:
    if cfgs is not None:
        unique_key = f"{fn.canonical_name}@{fn.filename}:{fn.location.line}:{id(fn.node)}"
        if unique_key in cfgs:
            return cfgs[unique_key]
        direct = cfgs.get(fn.canonical_name)
        if direct is not None and direct.function.node is fn.node:
            return direct
    return lower_to_ssa(fn, mod)


def _prepare_cfg(
    owner_fn: ParsedFunction,
    target_fn: ParsedFunction,
    target_mod: ParsedModule,
    gname: str,
    loc: SourceLocation,
    cfg: SSACFG | None,
    cfgs: Mapping[str, SSACFG] | None,
) -> tuple[SSACFG | None, CheckResult | None]:
    """Validate scope, retrieve or lower ``SSACFG``, and fail closed on unsupported stmts."""
    if target_mod.scope is None:
        return (
            None,
            _rel_inconclusive(
                owner_fn,
                gname,
                loc,
                [
                    Hint(
                        code=ReasonCode.SYNTAX_ERROR,
                        message=f"Module scope is unavailable for `{target_fn.qualname}`.",
                        location=target_fn.location,
                        suggestion="Ensure the module parses without syntax errors.",
                    )
                ],
            ),
        )
    base_cfg = cfg if cfg is not None else _lookup_cfg(target_fn, target_mod, cfgs)
    unsup = base_cfg.unsupported_stmts()
    if unsup:
        hints = [
            Hint(
                code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                message=f"Unsupported `{u.stmt_kind}` statement on line {u.location.line}: {u.reason}",
                location=u.location,
                suggestion="Rewrite using statements supported by SSA lowering.",
            )
            for u in unsup
        ]
        return (None, _rel_inconclusive(owner_fn, gname, loc, hints))
    return (base_cfg, None)


def _strip_suffix(name: str, suffix: str) -> str:
    if suffix and name.endswith(suffix):
        return name[: -len(suffix)]
    return name


def _param_map(summary: ExecutionSummary, suffix: str) -> dict[str, SymVal]:
    return {_strip_suffix(k, suffix): v for k, v in summary.param_syms.items()}


def _receiver_name(fn: ParsedFunction) -> str | None:
    if not fn.has_implicit_receiver():
        return None
    args = fn.iter_arg_nodes()
    return args[0].arg if args else None


def _explicit_param_names(fn: ParsedFunction) -> list[str]:
    args = fn.iter_arg_nodes()
    if fn.has_implicit_receiver() and args:
        return [a.arg for a in args[1:]]
    return [a.arg for a in args]


def _has_loop_hint(hints: Sequence[Hint]) -> bool:
    return any(h.code in _LOOP_HINT_CODES for h in hints)


def _has_solver_hint(hints: Sequence[Hint]) -> bool:
    return any(h.code in _SOLVER_HINT_CODES for h in hints)


def _check_cond_sat(
    axioms: Sequence[Any],
    clauses: Sequence[Any],
    timeout_ms: int,
    z3: Any,
) -> tuple[Any, Any | None, ReasonCode | None, str]:
    """Run Z3 satisfiability check catching ``z3.Z3Exception`` without hiding missing Z3."""
    try:
        solver = make_solver(timeout_ms)
        for ax in axioms:
            solver.add(ax)
        for cl in clauses:
            solver.add(cl)
    except z3.Z3Exception as exc:
        return (z3.unknown, None, ReasonCode.SOLVER_UNKNOWN, f"Z3 encoding error: {exc}")
    verdict, unk_rc, unk_msg = safe_solver_check(solver, z3)
    if verdict == z3.sat:
        try:
            return (z3.sat, solver.model(), None, "")
        except z3.Z3Exception as exc:
            return (z3.unknown, None, ReasonCode.SOLVER_UNKNOWN, f"Z3 model error: {exc}")
    if verdict == z3.unknown:
        rc = unk_rc or solver_unknown_reason(solver)
        return (z3.unknown, None, rc, unk_msg or "Z3 returned unknown.")
    return (z3.unsat, None, None, "")


def _check_precondition_sat(
    fn: ParsedFunction,
    gname: str,
    loc: SourceLocation,
    axioms: Sequence[Any],
    precondition: Any,
    timeout_ms: int,
    z3: Any,
) -> CheckResult | None:
    """Reject unsatisfiable or solver-unknown ``@requires`` preconditions."""
    if not fn.get_guarantees(GuaranteeKind.REQUIRES) and z3.is_true(precondition):
        return None
    verdict, _, unk_rc, unk_msg = _check_cond_sat(axioms, (precondition,), timeout_ms, z3)
    if verdict == z3.unsat:
        return _rel_inconclusive(
            fn,
            gname,
            loc,
            [
                Hint(
                    code=ReasonCode.INVALID_SPEC,
                    message=(
                        f"Preconditions (@requires) on `{fn.qualname}` are unsatisfiable; "
                        f"@{gname} would hold vacuously."
                    ),
                    location=loc,
                    suggestion="Relax contradictory `@requires` constraints.",
                )
            ],
        )
    if verdict == z3.unknown:
        return _rel_unknown(fn, gname, loc, unk_rc or ReasonCode.SOLVER_UNKNOWN, unk_msg)
    return None


def _safe_extract_val(model: Any, sv: SymVal, z3: Any) -> Any:
    try:
        return extract_symval(model, sv)
    except z3.Z3Exception:
        return "<unavailable>"


def _safe_extract_inputs(model: Any, params: Mapping[str, SymVal], z3: Any) -> dict[str, Any]:
    try:
        return extract_inputs(model, dict(params))
    except z3.Z3Exception:
        return {k: _safe_extract_val(model, v, z3) for k, v in params.items()}


# ---------------------------------------------------------------------------
# Symbolic equality, coercion, and Python lexicographic ordering
# ---------------------------------------------------------------------------


def _scalar_eq(typ: StaticType, a: Any, b: Any, *, observational: bool) -> Any | None:
    z3 = require_z3()
    if isinstance(typ, FloatType):
        return fp_observational_eq(a, b) if observational else z3.fpEQ(a, b)
    if isinstance(typ, (IntType, BoolType, StrType)):
        return a == b
    return None


def _sym_eq(
    a: SymVal,
    b: SymVal,
    ctx: EncodeContext,
    *,
    observational: bool = False,
    path_cond: Any = None,
    timeout_ms: int = 1_000,
    _in_container: bool = False,
) -> Any | None:
    """Encode symbolic equality between ``a`` and ``b``.

    When ``observational=True`` (used for ``@no_leak`` / ``@constant_time``),
    floats use :func:`fp_observational_eq` (``NaN == NaN``, ``-0.0 != +0.0``)
    and distinct concrete runtime types compare ``False``. When
    ``observational=False`` (used for Python ``==`` in ``@idempotent`` /
    ``@roundtrip``), floats use IEEE-754 ``z3.fpEQ`` (``NaN != NaN``,
    ``-0.0 == +0.0``) recursively across scalars, optionals, tuples, lists,
    and non-float-keyed dicts, with container identity short-circuiting and a
    conservative NaN identity guard for distinct float-bearing containers.
    """
    z3 = require_z3()
    at = flatten_optional_type(a.typ)
    bt = flatten_optional_type(b.typ)

    if isinstance(at, NoneType) and isinstance(bt, NoneType):
        return z3.BoolVal(True)
    if isinstance(at, OptionalType) and isinstance(bt, NoneType):
        return a.is_none
    if isinstance(at, NoneType) and isinstance(bt, OptionalType):
        return b.is_none
    if isinstance(at, OptionalType) and isinstance(bt, OptionalType):
        inner_pc = (
            z3.And(path_cond, z3.Not(a.is_none), z3.Not(b.is_none))
            if not observational and path_cond is not None
            else path_cond
        )
        inner = _sym_eq(
            unwrap_opt(a),
            unwrap_opt(b),
            ctx,
            observational=observational,
            path_cond=inner_pc,
            timeout_ms=timeout_ms,
            _in_container=_in_container,
        )
        if inner is None:
            return None
        return z3.Or(
            z3.And(a.is_none, b.is_none),
            z3.And(z3.Not(a.is_none), z3.Not(b.is_none), inner),
        )
    if isinstance(at, OptionalType):
        inner_pc = (
            z3.And(path_cond, z3.Not(a.is_none))
            if not observational and path_cond is not None
            else path_cond
        )
        inner = _sym_eq(
            unwrap_opt(a),
            b,
            ctx,
            observational=observational,
            path_cond=inner_pc,
            timeout_ms=timeout_ms,
            _in_container=_in_container,
        )
        if inner is None:
            return None
        return z3.And(z3.Not(a.is_none), inner)
    if isinstance(bt, OptionalType):
        inner_pc = (
            z3.And(path_cond, z3.Not(b.is_none))
            if not observational and path_cond is not None
            else path_cond
        )
        inner = _sym_eq(
            a,
            unwrap_opt(b),
            ctx,
            observational=observational,
            path_cond=inner_pc,
            timeout_ms=timeout_ms,
            _in_container=_in_container,
        )
        if inner is None:
            return None
        return z3.And(z3.Not(b.is_none), inner)

    if isinstance(at, EmptyListType) and isinstance(bt, EmptyListType):
        return z3.BoolVal(True)
    if isinstance(at, EmptyListType) and isinstance(bt, ListType):
        return b.length == 0
    if isinstance(at, ListType) and isinstance(bt, EmptyListType):
        return a.length == 0

    if isinstance(at, EmptyDictType) and isinstance(bt, EmptyDictType):
        return z3.BoolVal(True)
    if isinstance(at, EmptyDictType) and isinstance(bt, DictType):
        return b.length == 0
    if isinstance(at, DictType) and isinstance(bt, EmptyDictType):
        return a.length == 0

    if isinstance(at, TupleType) and isinstance(bt, TupleType):
        if at.homogeneous or bt.homogeneous:
            return None
        if not observational and a is b:
            return z3.BoolVal(True)
        if len(a.tuple_elems) != len(b.tuple_elems):
            return z3.BoolVal(False) if observational else None
        if (
            not observational
            and not _in_container
            and may_trigger_nan_identity(
                nan_identity_conflict(a, b, ctx),
                path_cond if path_cond is not None else z3.BoolVal(True),
                ctx,
                timeout_ms=timeout_ms,
            )
        ):
            return None
        parts = [
            _sym_eq(
                x,
                y,
                ctx,
                observational=observational,
                path_cond=path_cond,
                timeout_ms=timeout_ms,
                _in_container=True,
            )
            for x, y in zip(a.tuple_elems, b.tuple_elems)
        ]
        if any(p is None for p in parts):
            return None
        return z3.And(*parts) if parts else z3.BoolVal(True)

    if at != bt:
        if (
            observational
            and not isinstance(at, (UnknownType, TopType))
            and not isinstance(bt, (UnknownType, TopType))
        ):
            return z3.BoolVal(False)
        return None

    if isinstance(at, (IntType, BoolType, StrType, FloatType)):
        return _scalar_eq(at, a.val, b.val, observational=observational)

    if isinstance(at, ListType):
        if not observational and a.val is b.val and a.length is b.length:
            return z3.BoolVal(True)
        if (
            not observational
            and not _in_container
            and may_trigger_nan_identity(
                nan_identity_conflict(a, b, ctx),
                path_cond if path_cond is not None else z3.BoolVal(True),
                ctx,
                timeout_ms=timeout_ms,
            )
        ):
            return None
        if z3_sort_for_scalar(at.elem) is None:
            return None
        idx = z3.Int(ctx.fresh_name("rel_i"))
        eeq = _scalar_eq(
            at.elem, z3.Select(a.val, idx), z3.Select(b.val, idx), observational=observational
        )
        if eeq is None:
            return None
        return z3.And(
            a.length == b.length,
            z3.ForAll([idx], z3.Implies(z3.And(idx >= 0, idx < a.length), eeq)),
        )

    if isinstance(at, DictType) and a.has_key is not None and b.has_key is not None:
        if not observational and a.val is b.val and a.has_key is b.has_key and a.length is b.length:
            return z3.BoolVal(True)
        if isinstance(at.key, FloatType) and not observational:
            return None
        if (
            not observational
            and not _in_container
            and may_trigger_nan_identity(
                nan_identity_conflict(a, b, ctx),
                path_cond if path_cond is not None else z3.BoolVal(True),
                ctx,
                timeout_ms=timeout_ms,
            )
        ):
            return None
        ksort = z3_sort_for_scalar(at.key)
        if ksort is None or z3_sort_for_scalar(at.val) is None:
            return None
        dk = z3.Const(ctx.fresh_name("rel_dk"), ksort)
        veq = _scalar_eq(
            at.val, z3.Select(a.val, dk), z3.Select(b.val, dk), observational=observational
        )
        if veq is None:
            return None
        return z3.And(
            a.length == b.length,
            z3.ForAll(
                [dk],
                z3.And(
                    z3.Select(a.has_key, dk) == z3.Select(b.has_key, dk),
                    z3.Implies(z3.Select(a.has_key, dk), veq),
                ),
            ),
        )

    return None


def _coerce_symval_to_type(
    sv: SymVal,
    target_typ: StaticType,
    ctx: EncodeContext,
) -> SymVal | None:
    """Coerce a strictly compatible ``SymVal`` (empty containers / optionals) to ``target_typ``."""
    z3 = require_z3()
    src_t = flatten_optional_type(sv.typ)
    dst_t = flatten_optional_type(target_typ)
    if isinstance(dst_t, (UnknownType, TopType)):
        return sv
    if src_t == dst_t:
        return sv
    if isinstance(src_t, EmptyListType) and isinstance(dst_t, ListType):
        return materialize_empty_list(sv, dst_t.elem)
    if isinstance(src_t, EmptyDictType) and isinstance(dst_t, DictType):
        return materialize_empty_dict(sv, dst_t.key, dst_t.val)
    if isinstance(dst_t, OptionalType):
        if isinstance(src_t, NoneType):
            placeholder = ctx.fresh_sym(ctx.fresh_name("opt_none"), dst_t.inner)
            if placeholder is None:
                return None
            return SymVal(
                typ=dst_t,
                val=placeholder.val,
                length=placeholder.length,
                has_key=placeholder.has_key,
                is_none=z3.BoolVal(True),
                tuple_elems=placeholder.tuple_elems,
                alias_origins=sv.alias_origins,
            )
        if isinstance(src_t, OptionalType):
            inner = _coerce_symval_to_type(unwrap_opt(sv), dst_t.inner, ctx)
            if inner is None:
                return None
            return SymVal(
                typ=dst_t,
                val=inner.val,
                length=inner.length,
                has_key=inner.has_key,
                is_none=sv.is_none,
                tuple_elems=inner.tuple_elems,
                alias_origins=inner.alias_origins,
            )
        inner = _coerce_symval_to_type(sv, dst_t.inner, ctx)
        if inner is None:
            return None
        return SymVal(
            typ=dst_t,
            val=inner.val,
            length=inner.length,
            has_key=inner.has_key,
            is_none=z3.BoolVal(False),
            tuple_elems=inner.tuple_elems,
            alias_origins=inner.alias_origins,
        )
    if (
        isinstance(src_t, TupleType)
        and isinstance(dst_t, TupleType)
        and not src_t.homogeneous
        and not dst_t.homogeneous
        and len(sv.tuple_elems) == len(dst_t.elems)
    ):
        coerced: list[SymVal] = []
        for elem, et in zip(sv.tuple_elems, dst_t.elems):
            ce = _coerce_symval_to_type(elem, et, ctx)
            if ce is None:
                return None
            coerced.append(ce)
        return SymVal(typ=dst_t, val=None, tuple_elems=tuple(coerced), alias_origins=sv.alias_origins)
    return None


def _sym_eq_ord(a: SymVal, b: SymVal) -> Any | None:
    """Equality predicate aligned with Python lexicographic tuple ordering."""
    z3 = require_z3()
    at = flatten_optional_type(a.typ)
    bt = flatten_optional_type(b.typ)
    if isinstance(at, TupleType) and isinstance(bt, TupleType):
        if at.homogeneous or bt.homogeneous:
            return None
        if len(a.tuple_elems) != len(b.tuple_elems):
            return z3.BoolVal(False)
        parts = [_sym_eq_ord(x, y) for x, y in zip(a.tuple_elems, b.tuple_elems)]
        if any(p is None for p in parts):
            return None
        return z3.And(*parts) if parts else z3.BoolVal(True)
    if at != bt:
        return None
    if isinstance(at, (IntType, BoolType)):
        return a.val == b.val
    if isinstance(at, FloatType):
        return z3.fpEQ(a.val, b.val)
    return None


def _sym_lt(a: SymVal, b: SymVal) -> Any | None:
    """Exact Python ``<`` ordering (lexicographic on fixed-length tuples)."""
    z3 = require_z3()
    at = flatten_optional_type(a.typ)
    bt = flatten_optional_type(b.typ)
    if isinstance(at, TupleType) and isinstance(bt, TupleType):
        if at.homogeneous or bt.homogeneous:
            return None
        return _tuple_lex_cmp(a.tuple_elems, b.tuple_elems, strict=True)
    if at != bt:
        return None
    if isinstance(at, IntType):
        return a.val < b.val
    if isinstance(at, FloatType):
        return z3.fpLT(a.val, b.val)
    if isinstance(at, BoolType):
        return z3.And(z3.Not(a.val), b.val)
    return None


def _sym_le(a: SymVal, b: SymVal) -> Any | None:
    """Exact Python ``<=`` ordering (lexicographic on fixed-length tuples)."""
    z3 = require_z3()
    at = flatten_optional_type(a.typ)
    bt = flatten_optional_type(b.typ)
    if isinstance(at, TupleType) and isinstance(bt, TupleType):
        if at.homogeneous or bt.homogeneous:
            return None
        return _tuple_lex_cmp(a.tuple_elems, b.tuple_elems, strict=False)
    if at != bt:
        return None
    if isinstance(at, IntType):
        return a.val <= b.val
    if isinstance(at, FloatType):
        return z3.fpLEQ(a.val, b.val)
    if isinstance(at, BoolType):
        return z3.Implies(a.val, b.val)
    return None


def _tuple_lex_cmp(
    xs: tuple[SymVal, ...],
    ys: tuple[SymVal, ...],
    *,
    strict: bool,
) -> Any | None:
    """Encode Python lexicographic tuple comparison supporting equal prefixes and mixed lengths."""
    z3 = require_z3()
    n_common = min(len(xs), len(ys))
    acc: Any = z3.BoolVal(len(xs) < len(ys) if strict else len(xs) <= len(ys))
    for i in range(n_common - 1, -1, -1):
        lt_i = _sym_lt(xs[i], ys[i])
        eq_i = _sym_eq_ord(xs[i], ys[i])
        if lt_i is None or eq_i is None:
            return None
        acc = z3.Or(lt_i, z3.And(eq_i, acc))
    return acc


def _is_fixed_width_scalar(typ: StaticType) -> bool:
    ft = flatten_optional_type(typ)
    if isinstance(ft, OptionalType):
        return isinstance(ft.inner, (IntType, FloatType, BoolType, NoneType))
    return isinstance(ft, (IntType, FloatType, BoolType, NoneType))


# ---------------------------------------------------------------------------
# Result builders & BMC fallback driver
# ---------------------------------------------------------------------------


def _rel_inconclusive(
    fn: ParsedFunction,
    gname: str,
    loc: SourceLocation,
    hints: Sequence[Hint],
) -> CheckResult:
    first = hints[0]
    return CheckResult(
        function=fn.name,
        qualname=fn.qualname,
        guarantee=gname,
        outcome=Outcome.INCONCLUSIVE,
        proof_basis=ProofBasis.UNPROVEN_SUBSET,
        reason_code=first.code,
        message=f"Cannot verify @{gname}: {first.message}",
        location=first.location if first.location.line else loc,
        hints=tuple(hints),
    )


def _rel_unknown(
    fn: ParsedFunction,
    gname: str,
    loc: SourceLocation,
    rc: ReasonCode,
    detail: str,
) -> CheckResult:
    is_to = rc is ReasonCode.SOLVER_TIMEOUT
    return CheckResult(
        function=fn.name,
        qualname=fn.qualname,
        guarantee=gname,
        outcome=Outcome.INCONCLUSIVE,
        proof_basis=ProofBasis.SOLVER_TIMEOUT if is_to else ProofBasis.SOLVER_UNKNOWN,
        reason_code=rc,
        message=f"Cannot verify @{gname}: {detail}",
        location=loc,
        hints=(
            Hint(
                code=rc,
                message=detail,
                location=loc,
                suggestion="Increase `--timeout-ms` or simplify non-linear operations.",
            ),
        ),
    )


def _weak_invariant_result(
    fn: ParsedFunction,
    gname: str,
    loc: SourceLocation,
    bmc_depth: int,
    existing_hints: Sequence[Hint],
) -> CheckResult:
    if existing_hints:
        return _rel_inconclusive(fn, gname, loc, existing_hints)
    return _rel_inconclusive(
        fn,
        gname,
        loc,
        [
            Hint(
                code=ReasonCode.WEAK_INVARIANT,
                message=(
                    f"Loop invariant is insufficient to prove @{gname} "
                    f"(no violation reproduced up to BMC depth {bmc_depth})."
                ),
                location=loc,
                suggestion=(
                    "Add or strengthen `# invariant: <bool_expr>` on loops to relate "
                    "modified variables across iterations."
                ),
            )
        ],
    )


def _run_with_bmc_fallback(
    fn: ParsedFunction,
    gname: str,
    loc: SourceLocation,
    bmc_depth: int,
    run_pass: Callable[[str], _RelPassOutcome],
    verified_message: str,
    *,
    return_none_on_unsupported_hints: bool = False,
) -> CheckResult | None:
    """Execute inductive verification first, falling back to BMC before refuting loops."""
    ind = run_pass("inductive")
    if ind.result is not None:
        if ind.result.outcome is Outcome.REFUTED and ind.used_induction:
            ind = _RelPassOutcome(
                need_bmc=True,
                hints=ind.hints,
                unknown=ind.unknown,
                used_induction=True,
            )
        else:
            return ind.result

    if ind.need_bmc or _has_loop_hint(ind.hints):
        bmc = run_pass("bmc")
        if bmc.result is not None and bmc.result.outcome is Outcome.REFUTED and not bmc.used_induction:
            return bmc.result
        if ind.need_bmc:
            return _weak_invariant_result(fn, gname, loc, bmc_depth, ind.hints)
        return _rel_inconclusive(fn, gname, loc, ind.hints)

    if ind.hints:
        if _has_solver_hint(ind.hints):
            first_s = next(h for h in ind.hints if h.code in _SOLVER_HINT_CODES)
            return _rel_unknown(fn, gname, first_s.location if first_s.location.line else loc, first_s.code, first_s.message)
        if return_none_on_unsupported_hints and all(
            h.code in (ReasonCode.UNSUPPORTED_CONSTRUCT, ReasonCode.MISSING_CALLEE_SPEC)
            for h in ind.hints
        ):
            return None
        return _rel_inconclusive(fn, gname, loc, ind.hints)

    if ind.unknown is not None:
        return _rel_unknown(fn, gname, loc, ind.unknown[0], ind.unknown[1])

    return CheckResult(
        function=fn.name,
        qualname=fn.qualname,
        guarantee=gname,
        outcome=Outcome.VERIFIED,
        proof_basis=ProofBasis.DEDUCTIVE_SMT,
        message=verified_message,
        location=loc,
    )


# ---------------------------------------------------------------------------
# Exception & safety obligation verification
# ---------------------------------------------------------------------------


def _verify_relational_pair_violation(
    *,
    axioms: Sequence[Any],
    violating_clauses: Sequence[Any],
    model: Any,
    pin_params: Mapping[str, SymVal],
    abstract_sources: Sequence[AbstractSource],
    may_raise_flags: Sequence[Any],
    timeout_ms: int,
    location: SourceLocation,
    guarantee: str,
    z3: Any,
    candidate_pairs: Sequence[tuple[ReturnOutcome, ReturnOutcome, Any | None]],
    other_r1s: Sequence[ReturnOutcome] = (),
    has_unsupported: bool = False,
    bmc_truncated: bool = False,
) -> WitnessValidationResult:
    """Confirm no admissible interpretation of abstract calls satisfies a relational property."""
    if not abstract_sources and not may_raise_flags:
        return WitnessValidationResult(WitnessValidationStatus.DEFINITE)
    eff_sources = (
        abstract_sources
        if abstract_sources
        else (
            AbstractSource(
                label="may_raise",
                location=location,
                reason="callee may raise an allowed exception",
            ),
        )
    )
    if has_unsupported or bmc_truncated:
        return WitnessValidationResult(
            WitnessValidationStatus.OVERAPPROXIMATED,
            hint=build_overapprox_hint(eff_sources, location, guarantee=guarantee),
        )
    pin_clauses = pin_inputs_from_model(model, pin_params)
    if pin_clauses is None:
        return WitnessValidationResult(
            WitnessValidationStatus.OVERAPPROXIMATED,
            hint=build_overapprox_hint(eff_sources, location, guarantee=guarantee),
        )
    if may_raise_flags:
        reach_clauses = (
            *pin_clauses,
            *violating_clauses,
            *(z3.Not(f) for f in may_raise_flags),
        )
        rv, _, _, _ = _check_cond_sat(axioms, reach_clauses, timeout_ms, z3)
        if rv != z3.sat:
            return WitnessValidationResult(
                WitnessValidationStatus.OVERAPPROXIMATED,
                hint=build_overapprox_hint(eff_sources, location, guarantee=guarantee),
            )
    for alt_r1 in other_r1s:
        if z3.is_false(alt_r1.path_cond):
            continue
        av, _, _, _ = _check_cond_sat(
            axioms, (*pin_clauses, alt_r1.path_cond), timeout_ms, z3
        )
        if av != z3.unsat:
            return WitnessValidationResult(
                WitnessValidationStatus.OVERAPPROXIMATED,
                hint=build_overapprox_hint(eff_sources, location, guarantee=guarantee),
            )
    for cr1, cr2, sat_prop in candidate_pairs:
        if z3.is_false(cr1.path_cond) or z3.is_false(cr2.path_cond):
            continue
        if sat_prop is None:
            return WitnessValidationResult(
                WitnessValidationStatus.OVERAPPROXIMATED,
                hint=build_overapprox_hint(eff_sources, location, guarantee=guarantee),
            )
        if z3.is_false(sat_prop):
            continue
        sv, _, _, _ = _check_cond_sat(
            axioms, (*pin_clauses, cr1.path_cond, cr2.path_cond, sat_prop), timeout_ms, z3
        )
        if sv != z3.unsat:
            return WitnessValidationResult(
                WitnessValidationStatus.OVERAPPROXIMATED,
                hint=build_overapprox_hint(eff_sources, location, guarantee=guarantee),
            )
    return WitnessValidationResult(WitnessValidationStatus.DEFINITE)


def _check_single_run_obligations(
    fn: ParsedFunction,
    gname: str,
    refute_code: ReasonCode,
    call_label: str,
    obligations: Sequence[SafetyObligation],
    axioms: Sequence[Any],
    extra_cond: Any,
    input_syms: Mapping[str, SymVal],
    extra_witness: Mapping[str, SymVal],
    timeout_ms: int,
    z3: Any,
    *,
    allow_bmc_defer: bool,
    run_used_induction: bool,
    abstract_sources: Sequence[AbstractSource] = (),
    has_unsupported: bool = False,
    bmc_truncated: bool = False,
) -> tuple[CheckResult | None, bool, list[Hint], tuple[ReasonCode, str] | None]:
    """Check whether any uncaught exception obligation can fire on a valid execution."""
    need_bmc = False
    hints: list[Hint] = []
    unknown: tuple[ReasonCode, str] | None = None

    for ob in obligations:
        if z3.is_false(ob.path_cond) or z3.is_false(ob.trigger_cond):
            continue
        verdict, model, unk_rc, unk_msg = _check_cond_sat(
            axioms, (extra_cond, ob.path_cond, ob.trigger_cond), timeout_ms, z3
        )
        if verdict == z3.unknown:
            unknown = (unk_rc or ReasonCode.SOLVER_UNKNOWN, unk_msg)
            continue
        if verdict != z3.sat:
            continue
        assert model is not None
        is_ind = allow_bmc_defer and (run_used_induction or ob.from_inductive_loop)
        if is_ind:
            need_bmc = True
            continue
        if ob.is_may_raise or not ob.aborts_normal_flow:
            hints.append(
                Hint(
                    code=ob.reason_code,
                    message=f"{call_label} may raise `{ob.exc_type}` ({ob.message}).",
                    location=ob.location,
                    suggestion="Guard inputs with `@requires` or add explicit `@no_raise` contracts.",
                )
            )
            continue
        if abstract_sources:
            disallowed_mr = [
                conjoin(extra_cond, conjoin(o.path_cond, o.trigger_cond))
                for o in obligations
                if o.is_may_raise
            ]
            val_res = verify_definite_obligation_violation(
                axioms=axioms,
                path_cond=conjoin(extra_cond, ob.path_cond),
                trigger_cond=ob.trigger_cond,
                model=model,
                param_syms=input_syms,
                abstract_sources=abstract_sources,
                timeout_ms=timeout_ms,
                location=ob.location,
                guarantee=gname,
                has_unsupported=has_unsupported,
                bmc_truncated=bmc_truncated,
                disallowed_may_raise_conds=disallowed_mr,
            )
            if val_res.status is WitnessValidationStatus.OVERAPPROXIMATED:
                if val_res.hint is not None:
                    hints.append(val_res.hint)
                continue
        inputs = _safe_extract_inputs(model, input_syms, z3)
        witness = {**inputs, **{k: _safe_extract_val(model, v, z3) for k, v in extra_witness.items()}}
        witness["exception"] = ob.exc_type
        return (
            CheckResult(
                function=fn.name,
                qualname=fn.qualname,
                guarantee=gname,
                outcome=Outcome.REFUTED,
                proof_basis=ProofBasis.COUNTEREXAMPLE_SMT,
                reason_code=refute_code,
                message=(
                    f"Refuted @{gname}: {call_label} raises uncaught `{ob.exc_type}` "
                    f"on line {ob.location.line} ({ob.message})."
                ),
                location=ob.location,
                counterexample=Counterexample(
                    inputs=inputs,
                    exception_type=ob.exc_type,
                    witness_pair=witness,
                    branch_path=ob.branch_path,
                ),
            ),
            need_bmc,
            hints,
            unknown,
        )

    return (None, need_bmc, hints, unknown)


def _is_constant_expr(node: ast.expr) -> bool:
    if isinstance(node, ast.Constant):
        return True
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub, ast.Not, ast.Invert)):
        return _is_constant_expr(node.operand)
    if isinstance(node, (ast.Tuple, ast.List)):
        return all(_is_constant_expr(e) for e in node.elts)
    return False


def _raise_has_constant_payload(fn: ParsedFunction, loc: SourceLocation) -> bool:
    """Return True only when every ``raise``/``assert`` at ``loc`` carries purely constant args."""
    matched = False
    for node in ast.walk(fn.node):
        if not isinstance(node, (ast.Raise, ast.Assert)):
            continue
        if getattr(node, "lineno", None) != loc.line:
            continue
        matched = True
        if isinstance(node, ast.Assert):
            if node.msg is not None and not _is_constant_expr(node.msg):
                return False
        else:
            if node.cause is not None:
                return False
            if node.exc is None:
                return False
            if isinstance(node.exc, ast.Call):
                if any(isinstance(a, ast.Starred) or not _is_constant_expr(a) for a in node.exc.args):
                    return False
                if any(kw.arg is None or not _is_constant_expr(kw.value) for kw in node.exc.keywords):
                    return False
            elif not isinstance(node.exc, (ast.Name, ast.Attribute)):
                return False
    return matched


def _secret_witness_pair(
    model: Any,
    p1: Mapping[str, SymVal],
    p2: Mapping[str, SymVal],
    secrets: set[str],
    z3: Any,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    witness: dict[str, Any] = {}
    for pname, sv1 in p1.items():
        if pname in secrets:
            witness[f"{pname}_1"] = _safe_extract_val(model, sv1, z3)
            witness[f"{pname}_2"] = _safe_extract_val(model, p2[pname], z3)
        else:
            witness[pname] = _safe_extract_val(model, sv1, z3)
    if extra:
        witness.update(extra)
    return witness


def _validate_rel_witness(
    *,
    model: Any,
    p1: Mapping[str, SymVal],
    p2: Mapping[str, SymVal],
    axioms: Sequence[Any],
    base_clauses: Sequence[Any],
    bad_cond: Any,
    good_cond: Any,
    abstract_sources: Sequence[AbstractSource],
    may_raise_flags: Sequence[Any],
    has_unsupported: bool,
    bmc_truncated: bool,
    location: SourceLocation,
    guarantee: str,
    timeout_ms: int,
    z3: Any,
) -> Hint | None:
    """Confirm ``bad_cond`` holds across all admissible over-approximation interpretations at ``model``'s inputs."""
    if not abstract_sources and not may_raise_flags:
        return None
    eff_sources = (
        abstract_sources
        if abstract_sources
        else (
            AbstractSource(
                label="may_raise",
                location=location,
                reason="callee may raise an allowed exception",
            ),
        )
    )
    if has_unsupported or bmc_truncated:
        return build_overapprox_hint(eff_sources, location, guarantee=guarantee)
    pin_params = {
        **{f"__r1_{k}": v for k, v in p1.items()},
        **{f"__r2_{k}": v for k, v in p2.items()},
    }
    pin_clauses = pin_inputs_from_model(model, pin_params)
    if pin_clauses is None:
        return build_overapprox_hint(eff_sources, location, guarantee=guarantee)
    if may_raise_flags:
        rv, _, _, _ = _check_cond_sat(
            axioms,
            (*pin_clauses, *base_clauses, bad_cond, *(z3.Not(fl) for fl in may_raise_flags)),
            timeout_ms,
            z3,
        )
        if rv != z3.sat:
            return build_overapprox_hint(eff_sources, location, guarantee=guarantee)
    av, _, _, _ = _check_cond_sat(
        axioms,
        (*pin_clauses, *base_clauses, good_cond),
        timeout_ms,
        z3,
    )
    if av != z3.unsat:
        return build_overapprox_hint(eff_sources, location, guarantee=guarantee)
    return None


def _check_relational_obligations(
    fn: ParsedFunction,
    gname: str,
    refute_code: ReasonCode,
    run1: ExecutionSummary,
    run2: ExecutionSummary,
    p1: Mapping[str, SymVal],
    p2: Mapping[str, SymVal],
    secrets: set[str],
    same_pub: Any,
    axioms: Sequence[Any],
    timeout_ms: int,
    z3: Any,
    *,
    allow_bmc_defer: bool,
) -> tuple[CheckResult | None, bool, list[Hint], tuple[ReasonCode, str] | None]:
    """Verify two executions agreeing on public inputs agree on uncaught exception behavior."""
    need_bmc = False
    hints: list[Hint] = []
    unknown: tuple[ReasonCode, str] | None = None
    any_ind = run1.loop_used_induction or run2.loop_used_induction

    # Flag reachable may-raise or non-aborting callee contract obligations conservatively.
    for ob in run1.obligations:
        if not ob.is_may_raise and ob.aborts_normal_flow:
            continue
        verdict, _, unk_rc, unk_msg = _check_cond_sat(
            axioms, (ob.path_cond, ob.trigger_cond), timeout_ms, z3
        )
        if verdict == z3.unknown:
            unknown = (unk_rc or ReasonCode.SOLVER_UNKNOWN, unk_msg)
        elif verdict == z3.sat:
            if allow_bmc_defer and (any_ind or ob.from_inductive_loop):
                need_bmc = True
            else:
                hints.append(
                    Hint(
                        code=ob.reason_code,
                        message=f"Potential non-deterministic exception channel `{ob.exc_type}` ({ob.message}).",
                        location=ob.location,
                        suggestion="Eliminate secret-dependent exceptions or annotate callees with `@no_raise`.",
                    )
                )

    obs1 = [o for o in run1.obligations if o.aborts_normal_flow and not o.is_may_raise]
    obs2 = [o for o in run2.obligations if o.aborts_normal_flow and not o.is_may_raise]
    combined_abs = (*run1.abstract_sources, *run2.abstract_sources)
    combined_may_raise = (*run1.may_raise_flags, *run2.may_raise_flags)
    has_unsup = bool(run1.unsupported or run2.unsupported)
    is_trunc = run1.bmc_truncated or run2.bmc_truncated

    # Case A: one execution aborts with an uncaught exception while the other returns normally.
    for ob1 in obs1:
        f1 = conjoin(ob1.path_cond, ob1.trigger_cond)
        if z3.is_false(f1):
            continue
        for r2 in run2.returns:
            if z3.is_false(r2.path_cond):
                continue
            verdict, model, unk_rc, unk_msg = _check_cond_sat(
                axioms, (same_pub, f1, r2.path_cond), timeout_ms, z3
            )
            if verdict == z3.unknown:
                unknown = (unk_rc or ReasonCode.SOLVER_UNKNOWN, unk_msg)
                continue
            if verdict != z3.sat:
                continue
            assert model is not None
            if allow_bmc_defer and (any_ind or ob1.from_inductive_loop or r2.from_inductive_loop):
                need_bmc = True
                continue
            ov_hint = _validate_rel_witness(
                model=model,
                p1=p1,
                p2=p2,
                axioms=axioms,
                base_clauses=(),
                bad_cond=conjoin(f1, r2.path_cond),
                good_cond=z3.Or(z3.Not(f1), z3.Not(r2.path_cond)),
                abstract_sources=combined_abs,
                may_raise_flags=combined_may_raise,
                has_unsupported=has_unsup,
                bmc_truncated=is_trunc,
                location=ob1.location,
                guarantee=gname,
                timeout_ms=timeout_ms,
                z3=z3,
            )
            if ov_hint is not None:
                hints.append(ov_hint)
                continue
            ret2_val = _safe_extract_val(model, r2.val, z3)
            witness = _secret_witness_pair(
                model, p1, p2, secrets, z3, {"exc_1": ob1.exc_type, "ret_2": ret2_val}
            )
            return (
                CheckResult(
                    function=fn.name,
                    qualname=fn.qualname,
                    guarantee=gname,
                    outcome=Outcome.REFUTED,
                    proof_basis=ProofBasis.COUNTEREXAMPLE_SMT,
                    reason_code=refute_code,
                    message=(
                        f"Refuted @{gname}: distinct secrets diverge via uncaught "
                        f"`{ob1.exc_type}` (line {ob1.location.line}) vs normal return "
                        f"`{ret2_val!r}`."
                    ),
                    location=ob1.location,
                    counterexample=Counterexample(
                        exception_type=ob1.exc_type,
                        witness_pair=witness,
                        branch_path=ob1.branch_path,
                    ),
                ),
                need_bmc,
                hints,
                unknown,
            )

    # Case B & C: both executions abort; compare exception class, site, and message payload.
    for ob1 in obs1:
        f1 = conjoin(ob1.path_cond, ob1.trigger_cond)
        if z3.is_false(f1):
            continue
        c1 = normalize_exc_name(ob1.exc_type)
        for ob2 in obs2:
            f2 = conjoin(ob2.path_cond, ob2.trigger_cond)
            if z3.is_false(f2):
                continue
            c2 = normalize_exc_name(ob2.exc_type)
            same_site = ob1.location == ob2.location
            const_payload = (
                ob1.reason_code is not ReasonCode.UNHANDLED_RAISE
                or _raise_has_constant_payload(fn, ob1.location)
            )
            if c1 == c2 and same_site and const_payload:
                continue
            verdict, model, unk_rc, unk_msg = _check_cond_sat(
                axioms, (same_pub, f1, f2), timeout_ms, z3
            )
            if verdict == z3.unknown:
                unknown = (unk_rc or ReasonCode.SOLVER_UNKNOWN, unk_msg)
                continue
            if verdict != z3.sat:
                continue
            assert model is not None
            if allow_bmc_defer and (any_ind or ob1.from_inductive_loop or ob2.from_inductive_loop):
                need_bmc = True
                continue
            ov_hint = _validate_rel_witness(
                model=model,
                p1=p1,
                p2=p2,
                axioms=axioms,
                base_clauses=(),
                bad_cond=conjoin(f1, f2),
                good_cond=z3.Or(z3.Not(f1), z3.Not(f2)),
                abstract_sources=combined_abs,
                may_raise_flags=combined_may_raise,
                has_unsupported=has_unsup,
                bmc_truncated=is_trunc,
                location=ob1.location,
                guarantee=gname,
                timeout_ms=timeout_ms,
                z3=z3,
            )
            if ov_hint is not None:
                hints.append(ov_hint)
                continue
            if c1 != c2:
                witness = _secret_witness_pair(
                    model, p1, p2, secrets, z3, {"exc_1": ob1.exc_type, "exc_2": ob2.exc_type}
                )
                return (
                    CheckResult(
                        function=fn.name,
                        qualname=fn.qualname,
                        guarantee=gname,
                        outcome=Outcome.REFUTED,
                        proof_basis=ProofBasis.COUNTEREXAMPLE_SMT,
                        reason_code=refute_code,
                        message=(
                            f"Refuted @{gname}: distinct secrets raise different exceptions "
                            f"(`{ob1.exc_type}` vs `{ob2.exc_type}`) on line {ob1.location.line}."
                        ),
                        location=ob1.location,
                        counterexample=Counterexample(
                            exception_type=ob1.exc_type,
                            witness_pair=witness,
                            branch_path=ob1.branch_path,
                        ),
                    ),
                    need_bmc,
                    hints,
                    unknown,
                )
            detail = (
                f"distinct exception sites (lines {ob1.location.line} vs {ob2.location.line})"
                if not same_site
                else f"exception `{ob1.exc_type}` on line {ob1.location.line} may carry non-constant details"
            )
            hints.append(
                Hint(
                    code=refute_code,
                    message=f"Cannot prove exception equivalence: {detail}.",
                    location=ob1.location,
                    suggestion="Raise a single constant exception independently of secret values.",
                )
            )

    return (None, need_bmc, hints, unknown)


def _check_param_mutation_in_end_env(
    run: ExecutionSummary,
    raw_params: Mapping[str, SymVal],
    suffix: str,
    ctx: EncodeContext,
    timeout_ms: int,
    z3: Any,
) -> tuple[list[Hint], tuple[ReasonCode, str] | None]:
    """Reject executions where a mutable input container's final value changed in place."""
    hints: list[Hint] = []
    unknown: tuple[ReasonCode, str] | None = None
    for pname, init_sv in raw_params.items():
        if not is_mutable_container_type(flatten_optional_type(init_sv.typ)):
            continue
        skey = f"{pname}{suffix}"
        for ret in run.returns:
            if ret.end_env is None or skey not in ret.end_env:
                continue
            final_sv = ret.end_env[skey]
            if final_sv is init_sv:
                continue
            eq = _sym_eq(final_sv, init_sv, ctx, observational=True)
            if eq is None:
                hints.append(
                    Hint(
                        code=ReasonCode.ARG_MUTATION,
                        message=f"Mutable parameter `{pname}` is modified on line {ret.location.line}.",
                        location=ret.location,
                        suggestion="Copy mutable container parameters before modifying them.",
                    )
                )
                return (hints, unknown)
            verdict, _, unk_rc, unk_msg = _check_cond_sat(
                ctx.axioms, (ret.path_cond, z3.Not(eq)), timeout_ms, z3
            )
            if verdict == z3.unknown:
                unknown = (unk_rc or ReasonCode.SOLVER_UNKNOWN, unk_msg)
            elif verdict == z3.sat:
                hints.append(
                    Hint(
                        code=ReasonCode.ARG_MUTATION,
                        message=f"Mutable parameter `{pname}` may be mutated in place before returning on line {ret.location.line}.",
                        location=ret.location,
                        suggestion="Copy mutable container parameters before modifying them.",
                    )
                )
                return (hints, unknown)
    return (hints, unknown)


# ---------------------------------------------------------------------------
# @idempotent
# ---------------------------------------------------------------------------


def _eval_idempotent_pass(
    fn: ParsedFunction,
    mod: ParsedModule,
    spec: ParsedGuarantee,
    stubs: StubRegistry,
    cfg_1: SSACFG,
    cfg_2: SSACFG,
    cfgs: Mapping[str, SSACFG] | None,
    workspace_funcs: _WorkspaceMap | None,
    mode: str,
    bmc_depth: int,
    timeout_ms: int,
    z3: Any,
) -> _RelPassOutcome:
    allow_defer = mode == "inductive"
    shared_ctx = EncodeContext(filename=fn.filename, module=mod, stubs=stubs, caller=fn)
    run1 = execute_function_symbolic(
        fn,
        mod,
        stubs,
        mode=mode,
        bmc_depth=bmc_depth,
        timeout_ms=timeout_ms,
        shared_ctx=shared_ctx,
        cfg=cfg_1,
        cfgs=cfgs,
        workspace_funcs=workspace_funcs,
    )
    used_ind = run1.loop_used_induction
    hints: list[Hint] = list(run1.hints)
    if hints:
        return _RelPassOutcome(hints=tuple(hints), used_induction=used_ind)

    p1 = _param_map(run1, cfg_1.rename_suffix)
    if len(p1) != 1:
        return _RelPassOutcome(
            hints=(
                Hint(
                    code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                    message=f"@idempotent expects a unary function f(x) -> T, got {len(p1)} parameters.",
                    location=spec.location,
                    suggestion="Group multiple inputs into a single parameter or tuple.",
                ),
            ),
            used_induction=used_ind,
        )

    pre_err = _check_precondition_sat(
        fn, "idempotent", spec.location, shared_ctx.axioms, run1.precondition, timeout_ms, z3
    )
    if pre_err is not None:
        return _RelPassOutcome(result=pre_err, used_induction=used_ind)

    pname = next(iter(p1))
    in_sv = p1[pname]
    in_typ = flatten_optional_type(in_sv.typ)
    need_bmc = False
    unknown: tuple[ReasonCode, str] | None = None

    ob_res, ob_bmc, ob_hints, ob_unk = _check_single_run_obligations(
        fn,
        "idempotent",
        ReasonCode.NOT_IDEMPOTENT,
        "first call `f(x)`",
        run1.obligations,
        shared_ctx.axioms,
        z3.BoolVal(True),
        p1,
        {},
        timeout_ms,
        z3,
        allow_bmc_defer=allow_defer,
        run_used_induction=run1.loop_used_induction,
        abstract_sources=run1.abstract_sources,
        has_unsupported=bool(run1.unsupported),
        bmc_truncated=run1.bmc_truncated,
    )
    if ob_res is not None:
        return _RelPassOutcome(result=ob_res, used_induction=used_ind)
    need_bmc = need_bmc or ob_bmc
    hints.extend(ob_hints)
    unknown = unknown or ob_unk

    if not run1.returns:
        if not need_bmc and not hints and unknown is None:
            hints.append(
                Hint(
                    code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                    message=f"No normal return path found for `{fn.qualname}`.",
                    location=spec.location,
                    suggestion="Ensure the function returns normally on valid inputs.",
                )
            )
        return _RelPassOutcome(need_bmc=need_bmc, hints=tuple(hints), unknown=unknown, used_induction=used_ind)

    mut_hints, mut_unk = _check_param_mutation_in_end_env(
        run1, p1, cfg_1.rename_suffix, shared_ctx, timeout_ms, z3
    )
    hints.extend(mut_hints)
    unknown = unknown or mut_unk
    if mut_hints:
        return _RelPassOutcome(need_bmc=need_bmc, hints=tuple(hints), unknown=unknown, used_induction=used_ind)

    has_requires = bool(fn.get_guarantees(GuaranteeKind.REQUIRES))
    for r1 in run1.returns:
        if z3.is_false(r1.path_cond):
            continue
        r1_typ = flatten_optional_type(r1.val.typ)
        compat = strict_types_compatible(r1_typ, in_typ)
        if compat is not True:
            rv, _, r_rc, r_msg = _check_cond_sat(shared_ctx.axioms, (r1.path_cond,), timeout_ms, z3)
            if rv == z3.unsat:
                continue
            if rv == z3.unknown:
                unknown = (r_rc or ReasonCode.SOLVER_UNKNOWN, r_msg)
                continue
            return _RelPassOutcome(
                hints=(
                    Hint(
                        code=ReasonCode.RETURN_TYPE_MISMATCH,
                        message=(
                            f"@idempotent requires return type to match parameter `{pname}` "
                            f"(got `{format_static_type(r1_typ)}`, expected `{format_static_type(in_typ)}`)."
                        ),
                        location=r1.location,
                        suggestion="Ensure `f` has signature `T -> T`.",
                    ),
                ),
                used_induction=used_ind,
            )

        seeded_val = _coerce_symval_to_type(r1.val, in_typ, shared_ctx)
        if seeded_val is None:
            return _RelPassOutcome(
                hints=(
                    Hint(
                        code=ReasonCode.RETURN_TYPE_MISMATCH,
                        message=f"Cannot pass return value of type `{format_static_type(r1_typ)}` into second call `f(f(x))`.",
                        location=r1.location,
                        suggestion="Use concrete SMT-encodable types with matching signature `T -> T`.",
                    ),
                ),
                used_induction=used_ind,
            )

        run2 = execute_function_symbolic(
            fn,
            mod,
            stubs,
            mode=mode,
            bmc_depth=bmc_depth,
            timeout_ms=timeout_ms,
            initial_params={pname: seeded_val},
            shared_ctx=shared_ctx,
            cfg=cfg_2,
            cfgs=cfgs,
            workspace_funcs=workspace_funcs,
        )
        pair_ind = run1.loop_used_induction or run2.loop_used_induction or r1.from_inductive_loop
        used_ind = used_ind or run2.loop_used_induction
        if run2.hints:
            hints.extend(run2.hints)
            continue

        pair_abs = [*run1.abstract_sources, *run2.abstract_sources]
        pair_unsup = bool(run1.unsupported or run2.unsupported)
        pair_trunc = run1.bmc_truncated or run2.bmc_truncated

        if has_requires:
            pv, pm, p_rc, p_msg = _check_cond_sat(
                shared_ctx.axioms, (r1.path_cond, z3.Not(run2.precondition)), timeout_ms, z3
            )
            if pv == z3.unknown:
                unknown = (p_rc or ReasonCode.SOLVER_UNKNOWN, p_msg)
            elif pv == z3.sat:
                assert pm is not None
                if allow_defer and pair_ind:
                    need_bmc = True
                    continue
                if pair_abs:
                    val_pre = verify_definite_obligation_violation(
                        axioms=shared_ctx.axioms,
                        path_cond=r1.path_cond,
                        trigger_cond=z3.Not(run2.precondition),
                        model=pm,
                        param_syms=p1,
                        abstract_sources=pair_abs,
                        timeout_ms=timeout_ms,
                        location=r1.location,
                        guarantee="idempotent",
                        has_unsupported=pair_unsup,
                        bmc_truncated=pair_trunc,
                    )
                    if val_pre.status is WitnessValidationStatus.OVERAPPROXIMATED:
                        if val_pre.hint is not None:
                            hints.append(val_pre.hint)
                        continue
                x_val = _safe_extract_val(pm, in_sv, z3)
                fx_val = _safe_extract_val(pm, r1.val, z3)
                return _RelPassOutcome(
                    result=CheckResult(
                        function=fn.name,
                        qualname=fn.qualname,
                        guarantee="idempotent",
                        outcome=Outcome.REFUTED,
                        proof_basis=ProofBasis.COUNTEREXAMPLE_SMT,
                        reason_code=ReasonCode.NOT_IDEMPOTENT,
                        message=(
                            f"Refuted @idempotent: f({x_val!r}) = {fx_val!r} violates @requires "
                            "for the second call f(f(x))."
                        ),
                        location=r1.location,
                        counterexample=Counterexample(
                            inputs={pname: x_val},
                            witness_pair={pname: x_val, "f(x)": fx_val},
                        ),
                    ),
                    used_induction=used_ind,
                )

        ob2_res, ob2_bmc, ob2_hints, ob2_unk = _check_single_run_obligations(
            fn,
            "idempotent",
            ReasonCode.NOT_IDEMPOTENT,
            "second call `f(f(x))`",
            run2.obligations,
            shared_ctx.axioms,
            r1.path_cond,
            p1,
            {"f(x)": r1.val},
            timeout_ms,
            z3,
            allow_bmc_defer=allow_defer,
            run_used_induction=pair_ind,
            abstract_sources=pair_abs,
            has_unsupported=pair_unsup,
            bmc_truncated=pair_trunc,
        )
        if ob2_res is not None:
            return _RelPassOutcome(result=ob2_res, used_induction=used_ind)
        need_bmc = need_bmc or ob2_bmc
        hints.extend(ob2_hints)
        unknown = unknown or ob2_unk

        if not run2.returns:
            rv, _, r_rc, r_msg = _check_cond_sat(shared_ctx.axioms, (r1.path_cond,), timeout_ms, z3)
            if rv == z3.unknown:
                unknown = (r_rc or ReasonCode.SOLVER_UNKNOWN, r_msg)
            elif rv == z3.sat and not (allow_defer and pair_ind):
                hints.append(
                    Hint(
                        code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                        message=f"Second call `f(f(x))` produced no normal return path for `{fn.qualname}`.",
                        location=r1.location,
                        suggestion="Ensure `f(f(x))` returns normally on all outputs of `f(x)`.",
                    )
                )
            elif rv == z3.sat:
                need_bmc = True
            continue

        for r2 in run2.returns:
            if z3.is_false(r2.path_cond):
                continue
            eq = _sym_eq(
                r2.val,
                r1.val,
                shared_ctx,
                observational=False,
                path_cond=z3.And(r1.path_cond, r2.path_cond),
                timeout_ms=timeout_ms,
            )
            if eq is None:
                return _RelPassOutcome(
                    hints=(
                        Hint(
                            code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                            message="Cannot encode equality for return type in @idempotent.",
                            location=spec.location,
                            suggestion="Use int, float, bool, str, Optional, list, dict, or fixed tuple.",
                        ),
                    ),
                    used_induction=used_ind,
                )
            if z3.is_true(eq):
                continue
            verdict, model, unk_rc, unk_msg = _check_cond_sat(
                shared_ctx.axioms, (r1.path_cond, r2.path_cond, z3.Not(eq)), timeout_ms, z3
            )
            if verdict == z3.unknown:
                unknown = (unk_rc or ReasonCode.SOLVER_UNKNOWN, unk_msg)
            elif verdict == z3.sat:
                assert model is not None
                if allow_defer and (pair_ind or r2.from_inductive_loop):
                    need_bmc = True
                    continue
                if pair_abs:
                    cand_pairs = [
                        (
                            r1,
                            r2_k,
                            _sym_eq(
                                r2_k.val,
                                r1.val,
                                shared_ctx,
                                observational=False,
                                path_cond=z3.And(r1.path_cond, r2_k.path_cond),
                                timeout_ms=timeout_ms,
                            ),
                        )
                        for r2_k in run2.returns
                    ]
                    val_res = _verify_relational_pair_violation(
                        axioms=shared_ctx.axioms,
                        violating_clauses=(r1.path_cond, r2.path_cond, z3.Not(eq)),
                        model=model,
                        pin_params=p1,
                        abstract_sources=pair_abs,
                        may_raise_flags=[*run1.may_raise_flags, *run2.may_raise_flags],
                        timeout_ms=timeout_ms,
                        location=r1.location,
                        guarantee="idempotent",
                        z3=z3,
                        candidate_pairs=cand_pairs,
                        other_r1s=[alt for alt in run1.returns if alt is not r1],
                        has_unsupported=pair_unsup,
                        bmc_truncated=pair_trunc,
                    )
                    if val_res.status is WitnessValidationStatus.OVERAPPROXIMATED:
                        if val_res.hint is not None:
                            hints.append(val_res.hint)
                        continue
                x_val = _safe_extract_val(model, in_sv, z3)
                fx_val = _safe_extract_val(model, r1.val, z3)
                ffx_val = _safe_extract_val(model, r2.val, z3)
                return _RelPassOutcome(
                    result=CheckResult(
                        function=fn.name,
                        qualname=fn.qualname,
                        guarantee="idempotent",
                        outcome=Outcome.REFUTED,
                        proof_basis=ProofBasis.COUNTEREXAMPLE_SMT,
                        reason_code=ReasonCode.NOT_IDEMPOTENT,
                        message=(
                            f"Refuted @idempotent: f(f({x_val!r})) = {ffx_val!r} != "
                            f"f({x_val!r}) = {fx_val!r}."
                        ),
                        location=r1.location,
                        counterexample=Counterexample(
                            inputs={pname: x_val},
                            witness_pair={pname: x_val, "f(x)": fx_val, "f(f(x))": ffx_val},
                        ),
                    ),
                    used_induction=used_ind,
                )

    return _RelPassOutcome(need_bmc=need_bmc, hints=tuple(hints), unknown=unknown, used_induction=used_ind)


def check_idempotent(
    fn: ParsedFunction,
    mod: ParsedModule,
    spec: ParsedGuarantee,
    stubs: StubRegistry,
    effect_sum: EffectSummary | None = None,
    *,
    timeout_ms: int = 5_000,
    bmc_depth: int = 16,
    cfg: SSACFG | None = None,
    cfgs: Mapping[str, SSACFG] | None = None,
    workspace_funcs: _WorkspaceMap | None = None,
) -> CheckResult:
    """Prove ``f(f(x)) == f(x)`` via 2-way renamed-``SSACFG`` self-composition in Z3."""
    z3 = require_z3()
    base_cfg, cfg_err = _prepare_cfg(fn, fn, mod, "idempotent", spec.location, cfg, cfgs)
    if cfg_err is not None or base_cfg is None:
        assert cfg_err is not None
        return cfg_err

    eff = (
        effect_sum
        if effect_sum is not None
        else _compute_local_effect_summary(fn, mod, stubs, cfgs=cfgs, workspace_funcs=workspace_funcs)
    )
    det_err = _require_pure_deterministic(fn, fn, "idempotent", spec.location, eff)
    if det_err is not None:
        return det_err

    cfg_1 = base_cfg.clone_renamed("_1")
    cfg_2 = base_cfg.clone_renamed("_2")
    res = _run_with_bmc_fallback(
        fn,
        "idempotent",
        spec.location,
        bmc_depth,
        lambda mode: _eval_idempotent_pass(
            fn, mod, spec, stubs, cfg_1, cfg_2, cfgs, workspace_funcs, mode, bmc_depth, timeout_ms, z3
        ),
        f"Verified @idempotent for `{fn.qualname}` (f(f(x)) == f(x)).",
    )
    assert res is not None
    return res


# ---------------------------------------------------------------------------
# @monotonic / @anti_monotonic
# ---------------------------------------------------------------------------


def _eval_monotonic_pass(
    fn: ParsedFunction,
    mod: ParsedModule,
    spec: ParsedGuarantee,
    stubs: StubRegistry,
    cfg_1: SSACFG,
    cfg_2: SSACFG,
    cfgs: Mapping[str, SSACFG] | None,
    workspace_funcs: _WorkspaceMap | None,
    *,
    anti: bool,
    gname: str,
    rc: ReasonCode,
    mode: str,
    bmc_depth: int,
    timeout_ms: int,
    z3: Any,
) -> _RelPassOutcome:
    allow_defer = mode == "inductive"
    shared_ctx = EncodeContext(filename=fn.filename, module=mod, stubs=stubs, caller=fn)
    run1 = execute_function_symbolic(
        fn,
        mod,
        stubs,
        mode=mode,
        bmc_depth=bmc_depth,
        timeout_ms=timeout_ms,
        shared_ctx=shared_ctx,
        cfg=cfg_1,
        cfgs=cfgs,
        workspace_funcs=workspace_funcs,
    )
    run2 = execute_function_symbolic(
        fn,
        mod,
        stubs,
        mode=mode,
        bmc_depth=bmc_depth,
        timeout_ms=timeout_ms,
        shared_ctx=shared_ctx,
        cfg=cfg_2,
        cfgs=cfgs,
        workspace_funcs=workspace_funcs,
    )
    used_ind = run1.loop_used_induction or run2.loop_used_induction
    if run1.hints or run2.hints:
        return _RelPassOutcome(hints=tuple(run1.hints or run2.hints), used_induction=used_ind)

    pre_err = _check_precondition_sat(
        fn, gname, spec.location, shared_ctx.axioms, run1.precondition, timeout_ms, z3
    )
    if pre_err is not None:
        return _RelPassOutcome(result=pre_err, used_induction=used_ind)

    p1 = _param_map(run1, cfg_1.rename_suffix)
    p2 = _param_map(run2, cfg_2.rename_suffix)

    order_clauses: list[Any] = []
    for pname, sv1 in p1.items():
        le = _sym_le(sv1, p2[pname])
        if le is None:
            return _RelPassOutcome(
                hints=(
                    Hint(
                        code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                        message=f"Parameter `{pname}` type does not have a supported SMT ordering.",
                        location=spec.location,
                        suggestion=f"Use `int`, `float`, `bool`, or fixed tuples for `@{gname}`.",
                    ),
                ),
                used_induction=used_ind,
            )
        order_clauses.append(le)
    in_le = z3.And(*order_clauses) if order_clauses else z3.BoolVal(True)

    need_bmc = False
    hints: list[Hint] = []
    unknown: tuple[ReasonCode, str] | None = None

    ob_res, ob_bmc, ob_hints, ob_unk = _check_single_run_obligations(
        fn,
        gname,
        rc,
        f"`{fn.name}`",
        run1.obligations,
        shared_ctx.axioms,
        z3.BoolVal(True),
        p1,
        {},
        timeout_ms,
        z3,
        allow_bmc_defer=allow_defer,
        run_used_induction=run1.loop_used_induction,
        abstract_sources=run1.abstract_sources,
        has_unsupported=bool(run1.unsupported),
        bmc_truncated=run1.bmc_truncated,
    )
    if ob_res is not None:
        return _RelPassOutcome(result=ob_res, used_induction=used_ind)
    need_bmc = need_bmc or ob_bmc
    hints.extend(ob_hints)
    unknown = unknown or ob_unk

    if not run1.returns or not run2.returns:
        if not need_bmc and not hints and unknown is None:
            hints.append(
                Hint(
                    code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                    message=f"No normal return path found for `{fn.qualname}`.",
                    location=spec.location,
                    suggestion="Ensure the function returns normally on valid inputs.",
                )
            )
        return _RelPassOutcome(need_bmc=need_bmc, hints=tuple(hints), unknown=unknown, used_induction=used_ind)

    sym = ">=" if anti else "<="
    mono_abs = [*run1.abstract_sources, *run2.abstract_sources]
    mono_unsup = bool(run1.unsupported or run2.unsupported)
    mono_trunc = run1.bmc_truncated or run2.bmc_truncated
    mono_pin_params = {
        **{f"{k}_1": v for k, v in p1.items()},
        **{f"{k}_2": v for k, v in p2.items()},
    }
    for r1 in run1.returns:
        if z3.is_false(r1.path_cond):
            continue
        for r2 in run2.returns:
            if z3.is_false(r2.path_cond):
                continue
            out_cmp = _sym_le(r2.val, r1.val) if anti else _sym_le(r1.val, r2.val)
            if out_cmp is None:
                return _RelPassOutcome(
                    hints=(
                        Hint(
                            code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                            message=f"Return type is not ordered for `@{gname}`.",
                            location=r1.location,
                            suggestion="Return `int`, `float`, `bool`, or fixed numeric tuples.",
                        ),
                    ),
                    used_induction=used_ind,
                )
            if z3.is_true(out_cmp):
                continue
            verdict, model, unk_rc, unk_msg = _check_cond_sat(
                shared_ctx.axioms, (r1.path_cond, r2.path_cond, in_le, z3.Not(out_cmp)), timeout_ms, z3
            )
            if verdict == z3.unknown:
                unknown = (unk_rc or ReasonCode.SOLVER_UNKNOWN, unk_msg)
            elif verdict == z3.sat:
                assert model is not None
                if allow_defer and (used_ind or r1.from_inductive_loop or r2.from_inductive_loop):
                    need_bmc = True
                    continue
                if mono_abs:
                    cand_pairs = [
                        (
                            r1_j,
                            r2_k,
                            _sym_le(r2_k.val, r1_j.val) if anti else _sym_le(r1_j.val, r2_k.val),
                        )
                        for r1_j in run1.returns
                        for r2_k in run2.returns
                    ]
                    val_res = _verify_relational_pair_violation(
                        axioms=shared_ctx.axioms,
                        violating_clauses=(r1.path_cond, r2.path_cond, in_le, z3.Not(out_cmp)),
                        model=model,
                        pin_params=mono_pin_params,
                        abstract_sources=mono_abs,
                        may_raise_flags=[*run1.may_raise_flags, *run2.may_raise_flags],
                        timeout_ms=timeout_ms,
                        location=r1.location,
                        guarantee=gname,
                        z3=z3,
                        candidate_pairs=cand_pairs,
                        has_unsupported=mono_unsup,
                        bmc_truncated=mono_trunc,
                    )
                    if val_res.status is WitnessValidationStatus.OVERAPPROXIMATED:
                        if val_res.hint is not None:
                            hints.append(val_res.hint)
                        continue
                in1 = {f"{k}_1": _safe_extract_val(model, v, z3) for k, v in p1.items()}
                in2 = {f"{k}_2": _safe_extract_val(model, v, z3) for k, v in p2.items()}
                y1 = _safe_extract_val(model, r1.val, z3)
                y2 = _safe_extract_val(model, r2.val, z3)
                witness = {**in1, **in2, "f_1": y1, "f_2": y2}
                return _RelPassOutcome(
                    result=CheckResult(
                        function=fn.name,
                        qualname=fn.qualname,
                        guarantee=gname,
                        outcome=Outcome.REFUTED,
                        proof_basis=ProofBasis.COUNTEREXAMPLE_SMT,
                        reason_code=rc,
                        message=(
                            f"Refuted @{gname}: {in1} <= {in2} but f_1={y1!r} does not satisfy "
                            f"f_1 {sym} f_2 ({y2!r})."
                        ),
                        location=r1.location,
                        counterexample=Counterexample(witness_pair=witness),
                    ),
                    used_induction=used_ind,
                )

    return _RelPassOutcome(need_bmc=need_bmc, hints=tuple(hints), unknown=unknown, used_induction=used_ind)


def check_monotonic(
    fn: ParsedFunction,
    mod: ParsedModule,
    spec: ParsedGuarantee,
    stubs: StubRegistry,
    effect_sum: EffectSummary | None = None,
    *,
    anti: bool = False,
    timeout_ms: int = 5_000,
    bmc_depth: int = 16,
    cfg: SSACFG | None = None,
    cfgs: Mapping[str, SSACFG] | None = None,
    workspace_funcs: _WorkspaceMap | None = None,
) -> CheckResult:
    """Prove ``x <= y => f(x) <= f(y)`` (or ``>=`` when ``anti=True``) via renamed ``SSACFG``s."""
    z3 = require_z3()
    gname = "anti_monotonic" if anti else "monotonic"
    rc = ReasonCode.NOT_ANTI_MONOTONIC if anti else ReasonCode.NOT_MONOTONIC

    base_cfg, cfg_err = _prepare_cfg(fn, fn, mod, gname, spec.location, cfg, cfgs)
    if cfg_err is not None or base_cfg is None:
        assert cfg_err is not None
        return cfg_err

    eff = (
        effect_sum
        if effect_sum is not None
        else _compute_local_effect_summary(fn, mod, stubs, cfgs=cfgs, workspace_funcs=workspace_funcs)
    )
    det_err = _require_pure_deterministic(fn, fn, gname, spec.location, eff)
    if det_err is not None:
        return det_err

    cfg_1 = base_cfg.clone_renamed("_1")
    cfg_2 = base_cfg.clone_renamed("_2")
    res = _run_with_bmc_fallback(
        fn,
        gname,
        spec.location,
        bmc_depth,
        lambda mode: _eval_monotonic_pass(
            fn,
            mod,
            spec,
            stubs,
            cfg_1,
            cfg_2,
            cfgs,
            workspace_funcs,
            anti=anti,
            gname=gname,
            rc=rc,
            mode=mode,
            bmc_depth=bmc_depth,
            timeout_ms=timeout_ms,
            z3=z3,
        ),
        f"Verified @{gname} for `{fn.qualname}`.",
    )
    assert res is not None
    return res


# ---------------------------------------------------------------------------
# @roundtrip
# ---------------------------------------------------------------------------


def _resolve_inverse_fn(
    fn: ParsedFunction,
    mod: ParsedModule,
    spec: ParsedGuarantee,
    callgraph: CallGraph,
) -> tuple[tuple[ParsedFunction, ParsedModule] | None, CheckResult | None]:
    if spec.inverse_fn_ast is None:
        return (
            None,
            _rel_inconclusive(
                fn,
                "roundtrip",
                spec.location,
                [
                    Hint(
                        code=ReasonCode.INVERSE_UNRESOLVED,
                        message="Missing inverse function in @roundtrip.",
                        location=spec.location,
                        suggestion="Pass an inverse function name, e.g. `@roundtrip(decode)`.",
                    )
                ],
            ),
        )
    assert mod.scope is not None
    parent_id = mod.scope.get_scope(fn.node).parent_id or mod.scope.module_scope_id
    inv_ref = mod.scope.resolve_call(spec.inverse_fn_ast, parent_id)
    if inv_ref.local_func_node_id is not None:
        lf = mod.functions_by_id.get(inv_ref.local_func_node_id)
        if lf is not None:
            return ((lf, mod), None)
    elif inv_ref.canonical is not None:
        if inv_ref.canonical in callgraph.canonical_collisions:
            label = ast.unparse(spec.inverse_fn_ast)
            return (
                None,
                _rel_inconclusive(
                    fn,
                    "roundtrip",
                    spec.location,
                    [
                        Hint(
                            code=ReasonCode.INVERSE_UNRESOLVED,
                            message=f"Inverse function `{label}` (`{inv_ref.canonical}`) is ambiguous across duplicate definitions.",
                            location=spec.location,
                            suggestion="Disambiguate duplicate module/function definitions.",
                        )
                    ],
                ),
            )
        mapped = callgraph.canonical_to_key.get(inv_ref.canonical, inv_ref.canonical)
        if mapped in callgraph.functions:
            return (callgraph.functions[mapped], None)

    label = ast.unparse(spec.inverse_fn_ast)
    return (
        None,
        _rel_inconclusive(
            fn,
            "roundtrip",
            spec.location,
            [
                Hint(
                    code=ReasonCode.INVERSE_UNRESOLVED,
                    message=f"Could not resolve inverse function `{label}` in analyzed modules.",
                    location=spec.location,
                    suggestion=f"Include the file defining `{label}` in the analysis command.",
                )
            ],
        ),
    )


def _eval_roundtrip_pass(
    fn: ParsedFunction,
    mod: ParsedModule,
    inv_fn: ParsedFunction,
    inv_mod: ParsedModule,
    spec: ParsedGuarantee,
    stubs: StubRegistry,
    cfg_1: SSACFG,
    inv_cfg_2: SSACFG,
    inv_pname: str,
    inv_param_typ: StaticType,
    cfgs: Mapping[str, SSACFG] | None,
    workspace_funcs: _WorkspaceMap | None,
    mode: str,
    bmc_depth: int,
    timeout_ms: int,
    z3: Any,
) -> _RelPassOutcome:
    allow_defer = mode == "inductive"
    # Execute both forward and inverse runs on one shared EncodeContext so
    # container axioms (e.g. len(ys) >= 0) propagate and fresh names stay monotonic.
    shared_ctx = EncodeContext(filename=fn.filename, module=mod, stubs=stubs, caller=fn)
    run_f = execute_function_symbolic(
        fn,
        mod,
        stubs,
        mode=mode,
        bmc_depth=bmc_depth,
        timeout_ms=timeout_ms,
        shared_ctx=shared_ctx,
        cfg=cfg_1,
        cfgs=cfgs,
        workspace_funcs=workspace_funcs,
    )
    used_ind = run_f.loop_used_induction
    hints: list[Hint] = list(run_f.hints)
    if hints:
        return _RelPassOutcome(hints=tuple(hints), used_induction=used_ind)

    p1 = _param_map(run_f, cfg_1.rename_suffix)
    if len(p1) != 1:
        return _RelPassOutcome(
            hints=(
                Hint(
                    code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                    message="@roundtrip currently supports unary `f(x)` and unary `inverse_fn(y)`.",
                    location=spec.location,
                    suggestion="Pack multiple fields into a fixed-length tuple.",
                ),
            ),
            used_induction=used_ind,
        )

    pre_err = _check_precondition_sat(
        fn, "roundtrip", spec.location, shared_ctx.axioms, run_f.precondition, timeout_ms, z3
    )
    if pre_err is not None:
        return _RelPassOutcome(result=pre_err, used_induction=used_ind)

    in_name = next(iter(p1))
    in_sv = p1[in_name]
    flat_inv_param = flatten_optional_type(inv_param_typ)
    need_bmc = False
    unknown: tuple[ReasonCode, str] | None = None

    ob_res, ob_bmc, ob_hints, ob_unk = _check_single_run_obligations(
        fn,
        "roundtrip",
        ReasonCode.ROUNDTRIP_FAILED,
        f"forward call `{fn.name}(x)`",
        run_f.obligations,
        shared_ctx.axioms,
        z3.BoolVal(True),
        p1,
        {},
        timeout_ms,
        z3,
        allow_bmc_defer=allow_defer,
        run_used_induction=run_f.loop_used_induction,
        abstract_sources=run_f.abstract_sources,
        has_unsupported=bool(run_f.unsupported),
        bmc_truncated=run_f.bmc_truncated,
    )
    if ob_res is not None:
        return _RelPassOutcome(result=ob_res, used_induction=used_ind)
    need_bmc = need_bmc or ob_bmc
    hints.extend(ob_hints)
    unknown = unknown or ob_unk

    if not run_f.returns:
        if not need_bmc and not hints and unknown is None:
            hints.append(
                Hint(
                    code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                    message=f"No normal return path found for `{fn.qualname}`.",
                    location=spec.location,
                    suggestion="Ensure the forward function returns normally on valid inputs.",
                )
            )
        return _RelPassOutcome(need_bmc=need_bmc, hints=tuple(hints), unknown=unknown, used_induction=used_ind)

    inv_has_requires = bool(inv_fn.get_guarantees(GuaranteeKind.REQUIRES))
    for rf in run_f.returns:
        if z3.is_false(rf.path_cond):
            continue
        rf_typ = flatten_optional_type(rf.val.typ)
        compat = strict_types_compatible(rf_typ, flat_inv_param)
        if compat is not True:
            rv, _, r_rc, r_msg = _check_cond_sat(shared_ctx.axioms, (rf.path_cond,), timeout_ms, z3)
            if rv == z3.unsat:
                continue
            if rv == z3.unknown:
                unknown = (r_rc or ReasonCode.SOLVER_UNKNOWN, r_msg)
                continue
            return _RelPassOutcome(
                hints=(
                    Hint(
                        code=ReasonCode.RETURN_TYPE_MISMATCH,
                        message=(
                            f"`{fn.name}(x)` returns `{format_static_type(rf_typ)}`, which is "
                            f"incompatible with `{inv_fn.name}` parameter `{inv_pname}: "
                            f"{format_static_type(flat_inv_param)}`."
                        ),
                        location=rf.location,
                        suggestion=f"Ensure `{fn.name}`'s return type matches `{inv_fn.name}`'s parameter type.",
                    ),
                ),
                used_induction=used_ind,
            )

        seeded_y = _coerce_symval_to_type(rf.val, flat_inv_param, shared_ctx)
        if seeded_y is None:
            return _RelPassOutcome(
                hints=(
                    Hint(
                        code=ReasonCode.RETURN_TYPE_MISMATCH,
                        message=(
                            f"Cannot coerce `{fn.name}(x)` result `{format_static_type(rf_typ)}` "
                            f"to `{inv_fn.name}` parameter type `{format_static_type(flat_inv_param)}`."
                        ),
                        location=rf.location,
                        suggestion="Use matching concrete SMT-encodable types.",
                    ),
                ),
                used_induction=used_ind,
            )

        run_inv = execute_function_symbolic(
            inv_fn,
            inv_mod,
            stubs,
            mode=mode,
            bmc_depth=bmc_depth,
            timeout_ms=timeout_ms,
            initial_params={inv_pname: seeded_y},
            shared_ctx=shared_ctx,
            cfg=inv_cfg_2,
            cfgs=cfgs,
            workspace_funcs=workspace_funcs,
        )
        pair_ind = run_f.loop_used_induction or run_inv.loop_used_induction or rf.from_inductive_loop
        used_ind = used_ind or run_inv.loop_used_induction
        if run_inv.hints:
            hints.extend(run_inv.hints)
            continue

        rt_abs = [*run_f.abstract_sources, *run_inv.abstract_sources]
        rt_unsup = bool(run_f.unsupported or run_inv.unsupported)
        rt_trunc = run_f.bmc_truncated or run_inv.bmc_truncated

        if inv_has_requires:
            pv, pm, p_rc, p_msg = _check_cond_sat(
                shared_ctx.axioms, (rf.path_cond, z3.Not(run_inv.precondition)), timeout_ms, z3
            )
            if pv == z3.unknown:
                unknown = (p_rc or ReasonCode.SOLVER_UNKNOWN, p_msg)
            elif pv == z3.sat:
                assert pm is not None
                if allow_defer and pair_ind:
                    need_bmc = True
                    continue
                if rt_abs:
                    val_pre = verify_definite_obligation_violation(
                        axioms=shared_ctx.axioms,
                        path_cond=rf.path_cond,
                        trigger_cond=z3.Not(run_inv.precondition),
                        model=pm,
                        param_syms=p1,
                        abstract_sources=rt_abs,
                        timeout_ms=timeout_ms,
                        location=rf.location,
                        guarantee="roundtrip",
                        has_unsupported=rt_unsup,
                        bmc_truncated=rt_trunc,
                    )
                    if val_pre.status is WitnessValidationStatus.OVERAPPROXIMATED:
                        if val_pre.hint is not None:
                            hints.append(val_pre.hint)
                        continue
                xv = _safe_extract_val(pm, in_sv, z3)
                yv = _safe_extract_val(pm, rf.val, z3)
                return _RelPassOutcome(
                    result=CheckResult(
                        function=fn.name,
                        qualname=fn.qualname,
                        guarantee="roundtrip",
                        outcome=Outcome.REFUTED,
                        proof_basis=ProofBasis.COUNTEREXAMPLE_SMT,
                        reason_code=ReasonCode.ROUNDTRIP_FAILED,
                        message=(
                            f"Refuted @roundtrip({inv_fn.name}): `{fn.name}({xv!r}) = {yv!r}` "
                            f"violates `{inv_fn.name}`'s @requires precondition."
                        ),
                        location=rf.location,
                        counterexample=Counterexample(
                            inputs={in_name: xv},
                            witness_pair={in_name: xv, "f(x)": yv},
                        ),
                    ),
                    used_induction=used_ind,
                )

        obi_res, obi_bmc, obi_hints, obi_unk = _check_single_run_obligations(
            fn,
            "roundtrip",
            ReasonCode.ROUNDTRIP_FAILED,
            f"inverse call `{inv_fn.name}({fn.name}(x))`",
            run_inv.obligations,
            shared_ctx.axioms,
            rf.path_cond,
            p1,
            {"f(x)": rf.val},
            timeout_ms,
            z3,
            allow_bmc_defer=allow_defer,
            run_used_induction=pair_ind,
            abstract_sources=rt_abs,
            has_unsupported=rt_unsup,
            bmc_truncated=rt_trunc,
        )
        if obi_res is not None:
            return _RelPassOutcome(result=obi_res, used_induction=used_ind)
        need_bmc = need_bmc or obi_bmc
        hints.extend(obi_hints)
        unknown = unknown or obi_unk

        if not run_inv.returns:
            rv, _, r_rc, r_msg = _check_cond_sat(shared_ctx.axioms, (rf.path_cond,), timeout_ms, z3)
            if rv == z3.unknown:
                unknown = (r_rc or ReasonCode.SOLVER_UNKNOWN, r_msg)
            elif rv == z3.sat and not (allow_defer and pair_ind):
                hints.append(
                    Hint(
                        code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                        message=f"Inverse call `{inv_fn.name}({fn.name}(x))` produced no normal return path.",
                        location=rf.location,
                        suggestion=f"Ensure `{inv_fn.name}` returns normally on all outputs of `{fn.name}`.",
                    )
                )
            elif rv == z3.sat:
                need_bmc = True
            continue

        for ri in run_inv.returns:
            if z3.is_false(ri.path_cond):
                continue
            eq = _sym_eq(
                ri.val,
                in_sv,
                shared_ctx,
                observational=False,
                path_cond=z3.And(rf.path_cond, ri.path_cond),
                timeout_ms=timeout_ms,
            )
            if eq is None:
                if flatten_optional_type(ri.val.typ) == flatten_optional_type(in_sv.typ):
                    return _RelPassOutcome(
                        hints=(
                            Hint(
                                code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                                message=(
                                    f"Cannot decide container equality between "
                                    f"`{inv_fn.name}({fn.name}(x))` and input `{in_name}` "
                                    "(possible float NaN identity divergence)."
                                ),
                                location=ri.location,
                                suggestion=(
                                    "Guard against NaN elements or use non-float container values "
                                    "if equality must be verified."
                                ),
                            ),
                        ),
                        used_induction=used_ind,
                    )
                return _RelPassOutcome(
                    hints=(
                        Hint(
                            code=ReasonCode.RETURN_TYPE_MISMATCH,
                            message=(
                                f"`{inv_fn.name}({fn.name}(x))` return type does not match "
                                f"input `{in_name}`."
                            ),
                            location=ri.location,
                            suggestion="Ensure inverse output type equals forward input type.",
                        ),
                    ),
                    used_induction=used_ind,
                )
            if z3.is_true(eq):
                continue
            verdict, model, unk_rc, unk_msg = _check_cond_sat(
                shared_ctx.axioms, (rf.path_cond, ri.path_cond, z3.Not(eq)), timeout_ms, z3
            )
            if verdict == z3.unknown:
                unknown = (unk_rc or ReasonCode.SOLVER_UNKNOWN, unk_msg)
            elif verdict == z3.sat:
                assert model is not None
                if allow_defer and (pair_ind or ri.from_inductive_loop):
                    need_bmc = True
                    continue
                if rt_abs:
                    cand_pairs = [
                        (
                            rf,
                            ri_k,
                            _sym_eq(
                                ri_k.val,
                                in_sv,
                                shared_ctx,
                                observational=False,
                                path_cond=z3.And(rf.path_cond, ri_k.path_cond),
                                timeout_ms=timeout_ms,
                            ),
                        )
                        for ri_k in run_inv.returns
                    ]
                    val_res = _verify_relational_pair_violation(
                        axioms=shared_ctx.axioms,
                        violating_clauses=(rf.path_cond, ri.path_cond, z3.Not(eq)),
                        model=model,
                        pin_params=p1,
                        abstract_sources=rt_abs,
                        may_raise_flags=[*run_f.may_raise_flags, *run_inv.may_raise_flags],
                        timeout_ms=timeout_ms,
                        location=rf.location,
                        guarantee="roundtrip",
                        z3=z3,
                        candidate_pairs=cand_pairs,
                        other_r1s=[alt for alt in run_f.returns if alt is not rf],
                        has_unsupported=rt_unsup,
                        bmc_truncated=rt_trunc,
                    )
                    if val_res.status is WitnessValidationStatus.OVERAPPROXIMATED:
                        if val_res.hint is not None:
                            hints.append(val_res.hint)
                        continue
                xv = _safe_extract_val(model, in_sv, z3)
                yv = _safe_extract_val(model, rf.val, z3)
                zv = _safe_extract_val(model, ri.val, z3)
                return _RelPassOutcome(
                    result=CheckResult(
                        function=fn.name,
                        qualname=fn.qualname,
                        guarantee="roundtrip",
                        outcome=Outcome.REFUTED,
                        proof_basis=ProofBasis.COUNTEREXAMPLE_SMT,
                        reason_code=ReasonCode.ROUNDTRIP_FAILED,
                        message=(
                            f"Refuted @roundtrip({inv_fn.name}): "
                            f"{inv_fn.name}({fn.name}({xv!r})) = {zv!r} != {xv!r} (via {yv!r})."
                        ),
                        location=rf.location,
                        counterexample=Counterexample(
                            inputs={in_name: xv},
                            witness_pair={
                                in_name: xv,
                                "f(x)": yv,
                                f"{inv_fn.name}(f(x))": zv,
                            },
                        ),
                    ),
                    used_induction=used_ind,
                )

    return _RelPassOutcome(need_bmc=need_bmc, hints=tuple(hints), unknown=unknown, used_induction=used_ind)


def check_roundtrip(
    fn: ParsedFunction,
    mod: ParsedModule,
    spec: ParsedGuarantee,
    callgraph: CallGraph,
    stubs: StubRegistry,
    effect_sum: EffectSummary | None = None,
    *,
    effect_summaries: Mapping[str, EffectSummary] | None = None,
    timeout_ms: int = 5_000,
    bmc_depth: int = 16,
    cfg: SSACFG | None = None,
    cfgs: Mapping[str, SSACFG] | None = None,
    workspace_funcs: _WorkspaceMap | None = None,
) -> CheckResult:
    """Prove ``inverse_fn(f(x)) == x`` across all valid inputs via renamed ``SSACFG``s."""
    z3 = require_z3()
    base_cfg, cfg_err = _prepare_cfg(fn, fn, mod, "roundtrip", spec.location, cfg, cfgs)
    if cfg_err is not None or base_cfg is None:
        assert cfg_err is not None
        return cfg_err

    inv_pair, inv_err = _resolve_inverse_fn(fn, mod, spec, callgraph)
    if inv_err is not None or inv_pair is None:
        assert inv_err is not None
        return inv_err
    inv_fn, inv_mod = inv_pair

    eff_ws: _WorkspaceMap = workspace_funcs if workspace_funcs is not None else callgraph.functions
    norm_ws = _normalize_workspace_funcs(eff_ws, mod)
    assert norm_ws is not None
    from guarantees.analyzer.gatekeeper import _check_fn_recursive

    if inv_mod.scope is None:
        return _rel_inconclusive(
            fn,
            "roundtrip",
            spec.location,
            [
                Hint(
                    code=ReasonCode.SYNTAX_ERROR,
                    message=f"Missing scope table for module `{inv_mod.module_name}`.",
                    location=inv_fn.location,
                    suggestion="Fix module parse errors before analyzing.",
                )
            ],
        )
    inv_gk_hints: list[Hint] = []
    inv_gk_missing: list[str] = []
    _check_fn_recursive(
        fn=inv_fn,
        module=inv_mod,
        scope=inv_mod.scope,
        stubs=stubs,
        workspace_funcs={k: pair[0] for k, pair in norm_ws.items()},
        workspace_modules={k: pair[1] for k, pair in norm_ws.items()},
        infer_private_helpers=True,
        is_root=False,
        visited=set(),
        hints=inv_gk_hints,
        missing_callees=inv_gk_missing,
    )
    if inv_gk_hints:
        return _rel_inconclusive(fn, "roundtrip", spec.location, inv_gk_hints)

    base_inv_cfg, inv_cfg_err = _prepare_cfg(
        fn, inv_fn, inv_mod, "roundtrip", spec.location, None, cfgs
    )
    if inv_cfg_err is not None or base_inv_cfg is None:
        assert inv_cfg_err is not None
        return inv_cfg_err

    all_sums: Mapping[str, EffectSummary] | None = effect_summaries
    fn_eff = effect_sum
    inv_eff = (
        _lookup_effect_summary(inv_fn, all_sums, callgraph) if all_sums is not None else None
    )
    if fn_eff is None and all_sums is not None:
        fn_eff = _lookup_effect_summary(fn, all_sums, callgraph)
    if fn_eff is None or inv_eff is None:
        computed = compute_effect_summaries(callgraph, stubs, cfgs=cfgs)
        if fn_eff is None:
            fn_eff = _lookup_effect_summary(fn, computed, callgraph)
        if inv_eff is None:
            inv_eff = _lookup_effect_summary(inv_fn, computed, callgraph)

    det_err = _require_pure_deterministic(fn, fn, "roundtrip", spec.location, fn_eff)
    if det_err is not None:
        return det_err
    inv_det_err = _require_pure_deterministic(fn, inv_fn, "roundtrip", spec.location, inv_eff)
    if inv_det_err is not None:
        return inv_det_err

    inv_params = _explicit_param_names(inv_fn)
    fn_params = _explicit_param_names(fn)
    if len(fn_params) != 1 or len(inv_params) != 1:
        return _rel_inconclusive(
            fn,
            "roundtrip",
            spec.location,
            [
                Hint(
                    code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                    message="@roundtrip currently supports unary `f(x)` and unary `inverse_fn(y)`.",
                    location=spec.location,
                    suggestion="Pack multiple fields into a fixed-length tuple.",
                )
            ],
        )

    inv_pname = inv_params[0]
    inv_param_key = f"{inv_pname}{base_inv_cfg.rename_suffix}"
    inv_param_typ = base_inv_cfg.param_types.get(inv_param_key, UnknownType("unannotated"))
    decl_f_ret = flatten_optional_type(base_cfg.return_type)
    decl_inv_p = flatten_optional_type(inv_param_typ)
    if not isinstance(decl_f_ret, (UnknownType, TopType)) and not isinstance(
        decl_inv_p, (UnknownType, TopType)
    ):
        if strict_types_compatible(decl_f_ret, decl_inv_p) is False:
            return _rel_inconclusive(
                fn,
                "roundtrip",
                spec.location,
                [
                    Hint(
                        code=ReasonCode.RETURN_TYPE_MISMATCH,
                        message=(
                            f"Declared return type `{format_static_type(decl_f_ret)}` of `{fn.qualname}` "
                            f"is incompatible with `{inv_fn.qualname}` parameter `{inv_pname}: "
                            f"{format_static_type(decl_inv_p)}`."
                        ),
                        location=spec.location,
                        suggestion=f"Align `{fn.name}`'s return type with `{inv_fn.name}`'s parameter type.",
                    )
                ],
            )

    cfg_1 = base_cfg.clone_renamed("_1")
    inv_cfg_2 = base_inv_cfg.clone_renamed("_2")
    res = _run_with_bmc_fallback(
        fn,
        "roundtrip",
        spec.location,
        bmc_depth,
        lambda mode: _eval_roundtrip_pass(
            fn,
            mod,
            inv_fn,
            inv_mod,
            spec,
            stubs,
            cfg_1,
            inv_cfg_2,
            inv_pname,
            inv_param_typ,
            cfgs,
            eff_ws,
            mode,
            bmc_depth,
            timeout_ms,
            z3,
        ),
        f"Verified @roundtrip({inv_fn.name}) for `{fn.qualname}`.",
    )
    assert res is not None
    return res


# ---------------------------------------------------------------------------
# @no_leak semantic 2-way non-interference refinement
# ---------------------------------------------------------------------------


def _build_same_pub(
    p1: Mapping[str, SymVal],
    p2: Mapping[str, SymVal],
    secrets: set[str],
    ctx: EncodeContext,
    z3: Any,
) -> Any | None:
    clauses: list[Any] = []
    for pname, sv1 in p1.items():
        if pname in secrets:
            continue
        eq = _sym_eq(sv1, p2[pname], ctx, observational=True)
        if eq is None:
            return None
        clauses.append(eq)
    return z3.And(*clauses) if clauses else z3.BoolVal(True)


def _eval_no_leak_pass(
    fn: ParsedFunction,
    mod: ParsedModule,
    spec: ParsedGuarantee,
    stubs: StubRegistry,
    cfg_1: SSACFG,
    cfg_2: SSACFG,
    cfgs: Mapping[str, SSACFG] | None,
    workspace_funcs: _WorkspaceMap | None,
    mode: str,
    bmc_depth: int,
    timeout_ms: int,
    z3: Any,
) -> _RelPassOutcome:
    allow_defer = mode == "inductive"
    shared_ctx = EncodeContext(filename=fn.filename, module=mod, stubs=stubs, caller=fn)
    run1 = execute_function_symbolic(
        fn,
        mod,
        stubs,
        mode=mode,
        bmc_depth=bmc_depth,
        timeout_ms=timeout_ms,
        shared_ctx=shared_ctx,
        cfg=cfg_1,
        cfgs=cfgs,
        workspace_funcs=workspace_funcs,
    )
    run2 = execute_function_symbolic(
        fn,
        mod,
        stubs,
        mode=mode,
        bmc_depth=bmc_depth,
        timeout_ms=timeout_ms,
        shared_ctx=shared_ctx,
        cfg=cfg_2,
        cfgs=cfgs,
        workspace_funcs=workspace_funcs,
    )
    used_ind = run1.loop_used_induction or run2.loop_used_induction
    if run1.hints or run2.hints:
        return _RelPassOutcome(hints=tuple(run1.hints or run2.hints), used_induction=used_ind)

    pre_err = _check_precondition_sat(
        fn, "no_leak", spec.location, shared_ctx.axioms, run1.precondition, timeout_ms, z3
    )
    if pre_err is not None:
        return _RelPassOutcome(result=pre_err, used_induction=used_ind)

    p1 = _param_map(run1, cfg_1.rename_suffix)
    p2 = _param_map(run2, cfg_2.rename_suffix)
    secrets = set(spec.secret_args)
    same_pub = _build_same_pub(p1, p2, secrets, shared_ctx, z3)
    if same_pub is None:
        return _RelPassOutcome(
            hints=(
                Hint(
                    code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                    message="Cannot encode public-input equality for @no_leak refinement.",
                    location=spec.location,
                    suggestion="Use SMT-encodable types for public parameters.",
                ),
            ),
            used_induction=used_ind,
        )

    need_bmc = False
    hints: list[Hint] = []
    unknown: tuple[ReasonCode, str] | None = None

    # 1. Check crash / uncaught-exception side channels.
    ob_res, ob_bmc, ob_hints, ob_unk = _check_relational_obligations(
        fn,
        "no_leak",
        ReasonCode.SECRET_LEAK,
        run1,
        run2,
        p1,
        p2,
        secrets,
        same_pub,
        shared_ctx.axioms,
        timeout_ms,
        z3,
        allow_bmc_defer=allow_defer,
    )
    if ob_res is not None:
        return _RelPassOutcome(result=ob_res, used_induction=used_ind)
    need_bmc = need_bmc or ob_bmc
    hints.extend(ob_hints)
    unknown = unknown or ob_unk

    if not run1.returns and not any(o.aborts_normal_flow for o in run1.obligations):
        if not need_bmc and not hints and unknown is None:
            hints.append(
                Hint(
                    code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                    message=f"No reachable return or exception outcome for `{fn.qualname}`.",
                    location=spec.location,
                    suggestion="Ensure the function terminates on valid inputs.",
                )
            )
        return _RelPassOutcome(need_bmc=need_bmc, hints=tuple(hints), unknown=unknown, used_induction=used_ind)

    # 2. Check observational equivalence of normal return values and mutated public parameters.
    s1 = cfg_1.rename_suffix
    s2 = cfg_2.rename_suffix
    mut_pub_names = [
        pname
        for pname, sv in p1.items()
        if pname not in secrets and is_mutable_container_type(flatten_optional_type(sv.typ))
    ]
    nl_abs = [*run1.abstract_sources, *run2.abstract_sources]
    nl_unsup = bool(run1.unsupported or run2.unsupported)
    nl_trunc = run1.bmc_truncated or run2.bmc_truncated
    nl_pin_params = {
        **{f"{k}_1": v for k, v in p1.items()},
        **{f"{k}_2": v for k, v in p2.items()},
    }
    for r1 in run1.returns:
        if z3.is_false(r1.path_cond):
            continue
        for r2 in run2.returns:
            if z3.is_false(r2.path_cond):
                continue
            out_eq = _sym_eq(r1.val, r2.val, shared_ctx, observational=True)
            if out_eq is None:
                return _RelPassOutcome(
                    hints=(
                        Hint(
                            code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                            message="Cannot encode return-value equivalence for @no_leak refinement.",
                            location=r1.location,
                            suggestion="Return SMT-encodable types.",
                        ),
                    ),
                    used_induction=used_ind,
                )
            if not z3.is_true(out_eq):
                verdict, model, unk_rc, unk_msg = _check_cond_sat(
                    shared_ctx.axioms,
                    (r1.path_cond, r2.path_cond, same_pub, z3.Not(out_eq)),
                    timeout_ms,
                    z3,
                )
                if verdict == z3.unknown:
                    unknown = (unk_rc or ReasonCode.SOLVER_UNKNOWN, unk_msg)
                elif verdict == z3.sat:
                    assert model is not None
                    if allow_defer and (used_ind or r1.from_inductive_loop or r2.from_inductive_loop):
                        need_bmc = True
                        continue
                    if nl_abs:
                        cand_pairs = [
                            (
                                r1_j,
                                r2_k,
                                _sym_eq(r1_j.val, r2_k.val, shared_ctx, observational=True),
                            )
                            for r1_j in run1.returns
                            for r2_k in run2.returns
                        ]
                        val_res = _verify_relational_pair_violation(
                            axioms=shared_ctx.axioms,
                            violating_clauses=(r1.path_cond, r2.path_cond, same_pub, z3.Not(out_eq)),
                            model=model,
                            pin_params=nl_pin_params,
                            abstract_sources=nl_abs,
                            may_raise_flags=[*run1.may_raise_flags, *run2.may_raise_flags],
                            timeout_ms=timeout_ms,
                            location=r1.location,
                            guarantee="no_leak",
                            z3=z3,
                            candidate_pairs=cand_pairs,
                            has_unsupported=nl_unsup,
                            bmc_truncated=nl_trunc,
                        )
                        if val_res.status is WitnessValidationStatus.OVERAPPROXIMATED:
                            if val_res.hint is not None:
                                hints.append(val_res.hint)
                            continue
                    ret1 = _safe_extract_val(model, r1.val, z3)
                    ret2 = _safe_extract_val(model, r2.val, z3)
                    witness = _secret_witness_pair(
                        model, p1, p2, secrets, z3, {"ret_1": ret1, "ret_2": ret2}
                    )
                    return _RelPassOutcome(
                        result=CheckResult(
                            function=fn.name,
                            qualname=fn.qualname,
                            guarantee="no_leak",
                            outcome=Outcome.REFUTED,
                            proof_basis=ProofBasis.COUNTEREXAMPLE_SMT,
                            reason_code=ReasonCode.SECRET_LEAK,
                            message=(
                                "Refuted @no_leak: distinct secrets yield distinguishable returns "
                                f"({ret1!r} vs {ret2!r}) on line {r1.location.line}."
                            ),
                            location=r1.location,
                            counterexample=Counterexample(witness_pair=witness),
                        ),
                        used_induction=used_ind,
                    )

            for mp in mut_pub_names:
                k1, k2 = f"{mp}{s1}", f"{mp}{s2}"
                if r1.end_env is None or r2.end_env is None:
                    continue
                if k1 not in r1.end_env or k2 not in r2.end_env:
                    continue
                ev1, ev2 = r1.end_env[k1], r2.end_env[k2]
                if ev1 is p1[mp] and ev2 is p2[mp]:
                    continue
                peq = _sym_eq(ev1, ev2, shared_ctx, observational=True)
                if peq is None:
                    hints.append(
                        Hint(
                            code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                            message=f"Cannot encode post-state equivalence for parameter `{mp}`.",
                            location=r1.location,
                            suggestion="Avoid mutating public container parameters.",
                        )
                    )
                    continue
                pv, pm, p_rc, p_msg = _check_cond_sat(
                    shared_ctx.axioms,
                    (r1.path_cond, r2.path_cond, same_pub, z3.Not(peq)),
                    timeout_ms,
                    z3,
                )
                if pv == z3.unknown:
                    unknown = (p_rc or ReasonCode.SOLVER_UNKNOWN, p_msg)
                elif pv == z3.sat:
                    assert pm is not None
                    if allow_defer and (used_ind or r1.from_inductive_loop or r2.from_inductive_loop):
                        need_bmc = True
                        continue
                    if nl_abs:
                        mp_cand_pairs = [
                            (
                                r1_j,
                                r2_k,
                                _sym_eq(r1_j.end_env[k1], r2_k.end_env[k2], shared_ctx, observational=True),
                            )
                            for r1_j in run1.returns
                            for r2_k in run2.returns
                            if (
                                r1_j.end_env is not None
                                and r2_k.end_env is not None
                                and k1 in r1_j.end_env
                                and k2 in r2_k.end_env
                            )
                        ]
                        val_res = _verify_relational_pair_violation(
                            axioms=shared_ctx.axioms,
                            violating_clauses=(r1.path_cond, r2.path_cond, same_pub, z3.Not(peq)),
                            model=pm,
                            pin_params=nl_pin_params,
                            abstract_sources=nl_abs,
                            may_raise_flags=[*run1.may_raise_flags, *run2.may_raise_flags],
                            timeout_ms=timeout_ms,
                            location=r1.location,
                            guarantee="no_leak",
                            z3=z3,
                            candidate_pairs=mp_cand_pairs,
                            has_unsupported=nl_unsup,
                            bmc_truncated=nl_trunc,
                        )
                        if val_res.status is WitnessValidationStatus.OVERAPPROXIMATED:
                            if val_res.hint is not None:
                                hints.append(val_res.hint)
                            continue
                    ov1 = _safe_extract_val(pm, ev1, z3)
                    ov2 = _safe_extract_val(pm, ev2, z3)
                    witness = _secret_witness_pair(
                        pm, p1, p2, secrets, z3, {f"{mp}_out_1": ov1, f"{mp}_out_2": ov2}
                    )
                    return _RelPassOutcome(
                        result=CheckResult(
                            function=fn.name,
                            qualname=fn.qualname,
                            guarantee="no_leak",
                            outcome=Outcome.REFUTED,
                            proof_basis=ProofBasis.COUNTEREXAMPLE_SMT,
                            reason_code=ReasonCode.SECRET_LEAK,
                            message=(
                                f"Refuted @no_leak: distinct secrets leave public parameter "
                                f"`{mp}` in distinguishable states ({ov1!r} vs {ov2!r})."
                            ),
                            location=r1.location,
                            counterexample=Counterexample(witness_pair=witness),
                        ),
                        used_induction=used_ind,
                    )

    return _RelPassOutcome(need_bmc=need_bmc, hints=tuple(hints), unknown=unknown, used_induction=used_ind)


def refine_no_leak_smt(
    fn: ParsedFunction,
    mod: ParsedModule,
    spec: ParsedGuarantee,
    stubs: StubRegistry,
    *,
    timeout_ms: int = 5_000,
    bmc_depth: int = 16,
    cfg: SSACFG | None = None,
    cfgs: Mapping[str, SSACFG] | None = None,
    workspace_funcs: _WorkspaceMap | None = None,
) -> CheckResult | None:
    """Prove or refute 2-way semantic non-interference over renamed ``SSACFG`` copies.

    Raises :class:`MissingBackendError` directly when ``z3-solver`` is unavailable.
    Returns an explicit ``INCONCLUSIVE`` result on solver unknown/timeout, unsupported
    statements, weak loop invariants, or side-effecting functions.
    """
    z3 = require_z3()
    base_cfg, cfg_err = _prepare_cfg(fn, fn, mod, "no_leak", spec.location, cfg, cfgs)
    if cfg_err is not None or base_cfg is None:
        return cfg_err

    cfg_1 = base_cfg.clone_renamed("_1")
    cfg_2 = base_cfg.clone_renamed("_2")
    res = _run_with_bmc_fallback(
        fn,
        "no_leak",
        spec.location,
        bmc_depth,
        lambda mode: _eval_no_leak_pass(
            fn, mod, spec, stubs, cfg_1, cfg_2, cfgs, workspace_funcs, mode, bmc_depth, timeout_ms, z3
        ),
        (
            f"Verified @no_leak({list(spec.secret_args)!r}) for `{fn.qualname}` "
            "via 2-way semantic non-interference."
        ),
        return_none_on_unsupported_hints=True,
    )
    if res is not None and res.outcome is Outcome.VERIFIED:
        eff = _compute_local_effect_summary(
            fn, mod, stubs, cfgs=cfgs, workspace_funcs=workspace_funcs
        )
        se_err = _no_leak_side_effect_witness(fn, eff, spec.location)
        if se_err is not None:
            return se_err
    return res


# ---------------------------------------------------------------------------
# @constant_time program-point 2-way self-composition refinement
# ---------------------------------------------------------------------------


def _expr_span(node: ast.AST) -> _ExprSpan | None:
    lineno = getattr(node, "lineno", None)
    col = getattr(node, "col_offset", None)
    if lineno is None or col is None:
        return None
    return (
        type(node),
        int(lineno),
        int(col),
        getattr(node, "end_lineno", None),
        getattr(node, "end_col_offset", None),
    )


def _build_expr_index(fn: ParsedFunction) -> _ExprIndex:
    """Index all ``ast.expr`` nodes belonging strictly to ``fn.node`` (not nested defs)."""
    owned: set[int] = set()
    span_counts: dict[_ExprSpan, int] = {}
    for_iters: set[int] = set()
    while_conds: set[int] = set()
    match_subjects: dict[int, ast.Match] = {}
    augassign_rhs: dict[int, ast.AugAssign] = {}
    enc_loops: dict[int, frozenset[int]] = {}

    def _visit(node: ast.AST, loops: frozenset[int]) -> None:
        if isinstance(node, ast.expr):
            owned.add(id(node))
            enc_loops[id(node)] = loops
            sp = _expr_span(node)
            if sp is not None:
                span_counts[sp] = span_counts.get(sp, 0) + 1
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node is not fn.node:
            for d in node.decorator_list:
                _visit(d, loops)
            for d in node.args.defaults:
                _visit(d, loops)
            for d in node.args.kw_defaults:
                if d is not None:
                    _visit(d, loops)
            return
        if isinstance(node, ast.ClassDef):
            for d in node.decorator_list:
                _visit(d, loops)
            for b in node.bases:
                _visit(b, loops)
            for kw in node.keywords:
                _visit(kw.value, loops)
            return
        if isinstance(node, (ast.For, ast.AsyncFor)):
            for_iters.add(id(node.iter))
            _visit(node.iter, loops)
            inner_loops = loops | {int(getattr(node, "lineno", 0))}
            _visit(node.target, inner_loops)
            for s in node.body:
                _visit(s, inner_loops)
            for s in node.orelse:
                _visit(s, loops)
            return
        if isinstance(node, ast.While):
            while_conds.add(id(node.test))
            _visit(node.test, loops)
            inner_loops = loops | {int(getattr(node, "lineno", 0))}
            for s in node.body:
                _visit(s, inner_loops)
            for s in node.orelse:
                _visit(s, loops)
            return
        if isinstance(node, ast.Match):
            match_subjects[id(node.subject)] = node
            _visit(node.subject, loops)
            for case in node.cases:
                if case.guard is not None:
                    _visit(case.guard, loops)
                for s in case.body:
                    _visit(s, loops)
            return
        if isinstance(node, ast.AugAssign):
            augassign_rhs[id(node.value)] = node
        if isinstance(node, ast.comprehension):
            for_iters.add(id(node.iter))
        for child in ast.iter_child_nodes(node):
            _visit(child, loops)

    for stmt in fn.node.body:
        _visit(stmt, frozenset())

    return _ExprIndex(
        owned_expr_ids=frozenset(owned),
        span_counts=span_counts,
        for_iter_ids=frozenset(for_iters),
        while_cond_ids=frozenset(while_conds),
        match_subject_map=match_subjects,
        augassign_rhs_map=augassign_rhs,
        enclosing_loop_lines=enc_loops,
    )


def _iter_key_for_loops(
    branch_path: tuple[str, ...],
    enclosing_lines: frozenset[int],
) -> tuple[str, ...]:
    if not enclosing_lines:
        return ()
    tags: list[str] = []
    for entry in branch_path:
        if entry.startswith("for@L"):
            rest = entry[5:]
        elif entry.startswith("while@L"):
            rest = entry[7:]
        else:
            continue
        bracket = rest.find("[")
        if bracket <= 0:
            continue
        if rest.endswith("[exit]"):
            continue
        try:
            line = int(rest[:bracket])
        except ValueError:
            continue
        if line in enclosing_lines:
            tags.append(entry)
    return tuple(tags)


def _find_subexpr_path(root: ast.expr, target_span: _ExprSpan) -> list[ast.AST] | None:
    """Return the chain ``[root, ..., target]`` matching ``target_span``, or ``None``."""
    if _expr_span(root) == target_span:
        return [root]
    if isinstance(root, (ast.Lambda, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
        return None
    for child in ast.iter_child_nodes(root):
        if isinstance(child, ast.expr):
            sub = _find_subexpr_path(child, target_span)
            if sub is not None:
                return [root, *sub]
    return None


def _eval_prefix_silent(
    expr: ast.expr,
    env: dict[str, SymVal],
    ctx: EncodeContext,
    pc: Any,
    branch_path: tuple[str, ...],
    inline_cb: Any,
) -> tuple[SymVal | None, Any]:
    """Evaluate a subexpression prefix on a copied env, discarding duplicate probe logs."""
    saved_obs = len(ctx.obligations)
    saved_fps = len(ctx.float_obligations)
    saved_unsup = len(ctx.unsupported)
    try:
        sv = encode_expr(
            expr,
            env,
            ctx,
            pc,
            record_checks=True,
            branch_path=branch_path,
            inline_fn_cb=inline_cb,
        )
        new_obs = ctx.obligations[saved_obs:]
        post_pc = gate_path_after_obligations(pc, new_obs)
    finally:
        del ctx.obligations[saved_obs:]
        del ctx.float_obligations[saved_fps:]
        del ctx.unsupported[saved_unsup:]
    return (sv, post_pc)


def _step_to_subexpr(
    chain: Sequence[ast.AST],
    init_env: Mapping[str, SymVal],
    init_pc: Any,
    ctx: EncodeContext,
    branch_path: tuple[str, ...],
    inline_cb: Any,
    z3: Any,
) -> tuple[dict[str, SymVal], Any, ast.expr | None, str]:
    """Advance ``(env, path_cond)`` in Python evaluation order down ``chain`` to its target."""
    env = dict(init_env)
    pc = init_pc
    for idx in range(len(chain) - 1):
        parent = chain[idx]
        child = chain[idx + 1]
        if isinstance(parent, ast.BoolOp):
            is_and = isinstance(parent.op, ast.And)
            for val in parent.values:
                if val is child:
                    break
                sv, pc = _eval_prefix_silent(val, env, ctx, pc, branch_path, inline_cb)
                if sv is None:
                    return (env, pc, None, "cannot encode short-circuit boolean prefix")
                tb = truthy_bool(sv)
                if tb is None:
                    return (env, pc, None, "cannot encode truthiness of boolean prefix")
                pc = conjoin(pc, tb if is_and else z3.Not(tb))
        elif isinstance(parent, ast.IfExp):
            if child is not parent.test:
                tsv, pc = _eval_prefix_silent(parent.test, env, ctx, pc, branch_path, inline_cb)
                if tsv is None:
                    return (env, pc, None, "cannot encode ternary condition prefix")
                tb = truthy_bool(tsv)
                if tb is None:
                    return (env, pc, None, "cannot encode truthiness of ternary condition")
                pc = conjoin(pc, tb if child is parent.body else z3.Not(tb))
        elif isinstance(parent, ast.BinOp):
            if child is parent.right:
                lsv, pc = _eval_prefix_silent(parent.left, env, ctx, pc, branch_path, inline_cb)
                if lsv is None:
                    return (env, pc, None, "cannot encode left binary operand prefix")
        elif isinstance(parent, ast.Subscript):
            if child is parent.slice:
                bsv, pc = _eval_prefix_silent(parent.value, env, ctx, pc, branch_path, inline_cb)
                if bsv is None:
                    return (env, pc, None, "cannot encode subscript receiver prefix")
        elif isinstance(parent, ast.Compare):
            if child is not parent.left:
                prev_expr: ast.expr = parent.left
                prev_sv, pc = _eval_prefix_silent(prev_expr, env, ctx, pc, branch_path, inline_cb)
                if prev_sv is None:
                    return (env, pc, None, "cannot encode comparison left prefix")
                for op, comp in zip(parent.ops, parent.comparators):
                    if comp is child:
                        break
                    step_cmp = ast.Compare(left=prev_expr, ops=[op], comparators=[comp])
                    ast.copy_location(step_cmp, parent)
                    csv, pc = _eval_prefix_silent(step_cmp, env, ctx, pc, branch_path, inline_cb)
                    if csv is None:
                        return (env, pc, None, "cannot encode chained comparison prefix")
                    tb = truthy_bool(csv)
                    if tb is None:
                        return (env, pc, None, "cannot encode chained comparison truthiness")
                    pc = conjoin(pc, tb)
                    prev_expr = comp
        elif isinstance(parent, (ast.UnaryOp, ast.Attribute, ast.NamedExpr, ast.Await)):
            pass
        elif isinstance(parent, (ast.List, ast.Tuple, ast.Set)):
            for elt in parent.elts:
                if elt is child:
                    break
                esv, pc = _eval_prefix_silent(elt, env, ctx, pc, branch_path, inline_cb)
                if esv is None:
                    return (env, pc, None, "cannot encode container literal prefix")
        elif isinstance(parent, ast.Dict):
            for k, v in zip(parent.keys, parent.values):
                if k is child:
                    break
                if k is not None:
                    ksv, pc = _eval_prefix_silent(k, env, ctx, pc, branch_path, inline_cb)
                    if ksv is None:
                        return (env, pc, None, "cannot encode dict key prefix")
                if v is child:
                    break
                vsv, pc = _eval_prefix_silent(v, env, ctx, pc, branch_path, inline_cb)
                if vsv is None:
                    return (env, pc, None, "cannot encode dict value prefix")
        elif isinstance(parent, ast.Call):
            if child is not parent.func:
                for a in parent.args:
                    if a is child:
                        break
                    asv, pc = _eval_prefix_silent(a, env, ctx, pc, branch_path, inline_cb)
                    if asv is None:
                        return (env, pc, None, "cannot encode call argument prefix")
                else:
                    for kw in parent.keywords:
                        if kw.value is child:
                            break
                        ksv, pc = _eval_prefix_silent(kw.value, env, ctx, pc, branch_path, inline_cb)
                        if ksv is None:
                            return (env, pc, None, "cannot encode keyword argument prefix")
        elif isinstance(parent, ast.Slice):
            for part in (parent.lower, parent.upper, parent.step):
                if part is child:
                    break
                if part is not None:
                    psv, pc = _eval_prefix_silent(part, env, ctx, pc, branch_path, inline_cb)
                    if psv is None:
                        return (env, pc, None, "cannot encode slice bound prefix")
        else:
            return (env, pc, None, f"unsupported enclosing expression `{type(parent).__name__}`")

    target = chain[-1]
    assert isinstance(target, ast.expr)
    return (env, pc, target, "")


class _ObservingSymRunner(_SymRunner):
    """Symbolic runner recording exact ``(path_cond, env, expr)`` at top-level target spans."""

    def __init__(
        self,
        *args: Any,
        target_spans: Mapping[_ExprSpan, frozenset[int]],
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.target_spans = target_spans
        self.observations: dict[_ExprSpan, list[_SiteObservation]] = {
            sp: [] for sp in target_spans
        }
        # Snapshot every obligation raised during execution (including those later caught by try/except).
        self.trace_obligations: list[SafetyObligation] = []

    def _exec_raise_instr(self, ins: Any, st: _PathState) -> None:
        before = len(self.ctx.obligations)
        super()._exec_raise_instr(ins, st)
        self.trace_obligations.extend(self.ctx.obligations[before:])

    def _eval_stmt_expr(
        self,
        expr: ast.expr,
        work_env: dict[str, SymVal],
        st: _PathState,
        *,
        path_override: Any = None,
        allow_side_effects: bool = True,
    ) -> tuple[SymVal | None, Any, str]:
        if self.ctx.inline_depth == 0 and self.target_spans:
            z3 = require_z3()
            pc = st.path_cond if path_override is None else path_override
            from_ind = st.from_inductive_loop or self.ctx.from_inductive_loop
            for span, enc_lines in self.target_spans.items():
                chain = _find_subexpr_path(expr, span)
                if chain is None:
                    continue
                ikey = _iter_key_for_loops(st.branch_path, enc_lines)
                if len(chain) == 1:
                    self.observations[span].append(
                        _SiteObservation(
                            path_cond=pc,
                            env=MappingProxyType(dict(work_env)),
                            expr=expr,
                            iter_key=ikey,
                            from_inductive_loop=from_ind,
                        )
                    )
                else:
                    sub_env, sub_pc, sub_expr, err = _step_to_subexpr(
                        chain, work_env, pc, self.ctx, st.branch_path, self.inline_private, z3
                    )
                    if sub_expr is None:
                        self.observations[span].append(
                            _SiteObservation(
                                path_cond=pc,
                                env=MappingProxyType(dict(work_env)),
                                expr=expr,
                                iter_key=ikey,
                                from_inductive_loop=from_ind,
                                unobservable=True,
                                unobservable_reason=err,
                            )
                        )
                    elif not z3.is_false(sub_pc):
                        self.observations[span].append(
                            _SiteObservation(
                                path_cond=sub_pc,
                                env=MappingProxyType(sub_env),
                                expr=sub_expr,
                                iter_key=ikey,
                                from_inductive_loop=from_ind,
                            )
                        )
        before_obs = len(self.ctx.obligations)
        res = super()._eval_stmt_expr(
            expr,
            work_env,
            st,
            path_override=path_override,
            allow_side_effects=allow_side_effects,
        )
        self.trace_obligations.extend(self.ctx.obligations[before_obs:])
        return res


def _run_observing_cfg(
    fn: ParsedFunction,
    mod: ParsedModule,
    stubs: StubRegistry,
    active_cfg: SSACFG,
    shared_ctx: EncodeContext,
    target_spans: Mapping[_ExprSpan, frozenset[int]],
    *,
    mode: str,
    bmc_depth: int,
    timeout_ms: int,
    cfgs: Mapping[str, SSACFG] | None,
    workspace_funcs: _WorkspaceMap | None,
    stop_bb: int | None = None,
) -> tuple[ExecutionSummary, dict[_ExprSpan, list[_SiteObservation]], list[_PathState], list[SafetyObligation]]:
    """Execute ``active_cfg`` while recording top-level target expression states."""
    z3 = require_z3()
    suffix = active_cfg.rename_suffix
    recv_raw = _receiver_name(fn)
    recv_cfg = f"{recv_raw}{suffix}" if recv_raw is not None else None
    raw_arg_nodes = {a.arg: a for a in fn.iter_arg_nodes()}

    obs_start = len(shared_ctx.obligations)
    fp_start = len(shared_ctx.float_obligations)
    unsup_start = len(shared_ctx.unsupported)
    abs_start = len(shared_ctx.abstract_sources)
    mr_start = len(shared_ctx.may_raise_flags)
    hints: list[Hint] = []

    param_syms: dict[str, SymVal] = {}
    req_env: dict[str, SymVal] = {}
    for pkey, pt in active_cfg.param_types.items():
        if pkey == recv_cfg:
            continue
        raw_name = _strip_suffix(pkey, suffix)
        flat_pt = flatten_optional_type(pt)
        origin_pref = f"param:{pkey}" if is_mutable_container_type(flat_pt) else None
        sv = shared_ctx.fresh_sym(pkey, flat_pt, origin_prefix=origin_pref)
        if sv is None:
            anode = raw_arg_nodes.get(raw_name, fn.node)
            loc = SourceLocation.from_node(fn.filename, anode)
            h = Hint(
                code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                message=f"Parameter `{raw_name}: {format_static_type(pt)}` has no Z3 sort encoding.",
                location=loc,
                suggestion="Use int, float, bool, str, Optional[T], list[T], dict[K, V], or fixed tuples.",
            )
            return (
                ExecutionSummary(
                    param_syms={},
                    precondition=z3.BoolVal(True),
                    axioms=list(shared_ctx.axioms),
                    returns=[],
                    obligations=[],
                    float_obligations=[],
                    hints=[h],
                ),
                {sp: [] for sp in target_spans},
                [],
                [],
            )
        param_syms[pkey] = sv
        req_env[raw_name] = sv

    norm_ws: dict[str, tuple[ParsedFunction, ParsedModule]] | None = None
    if workspace_funcs is not None:
        norm_ws = {}
        for k, v in workspace_funcs.items():
            pair = v if isinstance(v, tuple) else (v, mod)
            norm_ws[k] = pair
            norm_ws.setdefault(pair[0].canonical_name, pair)

    prev_state = (
        shared_ctx.caller,
        shared_ctx.module,
        shared_ctx.filename,
        shared_ctx.rename_suffix,
        shared_ctx.workspace_funcs,
        shared_ctx.param_container_kinds,
    )
    pkinds = {
        pkey: container_kinds_in_type(sv.typ)
        for pkey, sv in param_syms.items()
        if container_kinds_in_type(sv.typ)
    }
    shared_ctx.caller = fn
    shared_ctx.module = mod
    shared_ctx.filename = fn.filename
    shared_ctx.rename_suffix = suffix
    if norm_ws is not None:
        shared_ctx.workspace_funcs = norm_ws
    shared_ctx.param_container_kinds = MappingProxyType(pkinds)

    finished: list[_PathState] = []
    try:
        req_clauses: list[Any] = []
        for req in fn.get_guarantees(GuaranteeKind.REQUIRES):
            if req.predicate_ast is None:
                hints.append(
                    Hint(
                        code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                        message="Non-lambda @requires predicate cannot be encoded into Z3.",
                        location=req.location,
                        suggestion="Write @requires using an inline lambda.",
                    )
                )
                continue
            pb = encode_lambda_predicate(req.predicate_ast, req_env, shared_ctx, z3.BoolVal(True))
            if pb is not None:
                req_clauses.append(pb)
        pre = z3.And(*req_clauses) if req_clauses else z3.BoolVal(True)
        runner = _ObservingSymRunner(
            fn=fn,
            mod=mod,
            stubs=stubs,
            ctx=shared_ctx,
            global_pre=pre,
            mode=mode,
            bmc_depth=bmc_depth,
            timeout_ms=timeout_ms,
            hints=hints,
            cfg=active_cfg,
            cfgs=cfgs,
            max_paths=DEFAULT_MAX_PATHS,
            target_spans=target_spans,
        )
        init_st = _PathState(path_cond=pre, env=dict(param_syms), branch_path=(fn.qualname,))
        if stop_bb is not None:
            if stop_bb == active_cfg.entry_id:
                finished = [init_st]
            else:
                finished, _ = runner.exec_block_region(
                    active_cfg, active_cfg.entry_id, frozenset({stop_bb}), [init_st]
                )
        else:
            runner.exec_cfg(active_cfg, [init_st])
    finally:
        (
            shared_ctx.caller,
            shared_ctx.module,
            shared_ctx.filename,
            shared_ctx.rename_suffix,
            shared_ctx.workspace_funcs,
            shared_ctx.param_container_kinds,
        ) = prev_state

    run_obs = list(shared_ctx.obligations[obs_start:])
    run_fps = list(shared_ctx.float_obligations[fp_start:])
    run_unsup = list(shared_ctx.unsupported[unsup_start:])
    for code, msg, loc, sugg in run_unsup:
        hints.append(Hint(code=code, message=msg, location=loc, suggestion=sugg))
    summary = ExecutionSummary(
        param_syms=param_syms,
        precondition=pre,
        axioms=list(shared_ctx.axioms),
        returns=runner.returns,
        obligations=run_obs,
        float_obligations=run_fps,
        hints=hints,
        loop_used_induction=runner.used_induction,
        bmc_truncated=runner.bmc_truncated,
        raises=[o for o in run_obs if o.reason_code is ReasonCode.UNHANDLED_RAISE],
        unsupported=run_unsup,
        abstract_sources=list(shared_ctx.abstract_sources[abs_start:]),
        may_raise_flags=list(shared_ctx.may_raise_flags[mr_start:]),
    )
    return (summary, runner.observations, finished, runner.trace_obligations)


def _check_trace_exception_timing(
    fn: ParsedFunction,
    refute_code: ReasonCode,
    obs1: Sequence[SafetyObligation],
    obs2: Sequence[SafetyObligation],
    p1: Mapping[str, SymVal],
    p2: Mapping[str, SymVal],
    secrets: set[str],
    same_pub: Any,
    pre1: Any,
    pre2: Any,
    axioms: Sequence[Any],
    timeout_ms: int,
    z3: Any,
    *,
    allow_bmc_defer: bool,
    used_induction: bool,
    abstract_sources: Sequence[AbstractSource] = (),
    may_raise_flags: Sequence[Any] = (),
    has_unsupported: bool = False,
    bmc_truncated: bool = False,
) -> tuple[CheckResult | None, bool, list[Hint], tuple[ReasonCode, str] | None]:
    """Ensure even caught exceptions (inside ``try/except``) fire identically on both runs."""
    def _group_key(ob: SafetyObligation) -> tuple[str, int, int, str, tuple[str, ...]]:
        ltags = tuple(
            e for e in ob.branch_path
            if (e.startswith("for@L") or e.startswith("while@L")) and not e.endswith("[exit]")
        )
        return (
            ob.location.file,
            ob.location.line,
            ob.location.col,
            normalize_exc_name(ob.exc_type),
            ltags,
        )

    g1_map: dict[tuple[str, int, int, str, tuple[str, ...]], list[SafetyObligation]] = {}
    g2_map: dict[tuple[str, int, int, str, tuple[str, ...]], list[SafetyObligation]] = {}
    for ob in obs1:
        if ob.aborts_normal_flow and not ob.is_may_raise:
            g1_map.setdefault(_group_key(ob), []).append(ob)
    for ob in obs2:
        if ob.aborts_normal_flow and not ob.is_may_raise:
            g2_map.setdefault(_group_key(ob), []).append(ob)

    need_bmc = False
    hints: list[Hint] = []
    unknown: tuple[ReasonCode, str] | None = None
    for key in sorted(set(g1_map) | set(g2_map)):
        l1 = g1_map.get(key, [])
        l2 = g2_map.get(key, [])
        sample = l1[0] if l1 else l2[0]
        grp_ind = used_induction or any(o.from_inductive_loop for o in l1) or any(o.from_inductive_loop for o in l2)
        f1 = z3.Or(*(conjoin(o.path_cond, o.trigger_cond) for o in l1)) if l1 else z3.BoolVal(False)
        f2 = z3.Or(*(conjoin(o.path_cond, o.trigger_cond) for o in l2)) if l2 else z3.BoolVal(False)
        verdict, model, unk_rc, unk_msg = _check_cond_sat(
            axioms, (pre1, pre2, same_pub, f1 != f2), timeout_ms, z3
        )
        if verdict == z3.unknown:
            unknown = (unk_rc or ReasonCode.SOLVER_UNKNOWN, unk_msg)
        elif verdict == z3.sat:
            assert model is not None
            if allow_bmc_defer and grp_ind:
                need_bmc = True
                continue
            ov_hint = _validate_rel_witness(
                model=model,
                p1=p1,
                p2=p2,
                axioms=axioms,
                base_clauses=(pre1, pre2),
                bad_cond=(f1 != f2),
                good_cond=(f1 == f2),
                abstract_sources=abstract_sources,
                may_raise_flags=may_raise_flags,
                has_unsupported=has_unsupported,
                bmc_truncated=bmc_truncated,
                location=sample.location,
                guarantee="constant_time",
                timeout_ms=timeout_ms,
                z3=z3,
            )
            if ov_hint is not None:
                hints.append(ov_hint)
                continue
            witness = _secret_witness_pair(model, p1, p2, secrets, z3, {"exception": sample.exc_type})
            return (
                CheckResult(
                    function=fn.name,
                    qualname=fn.qualname,
                    guarantee="constant_time",
                    outcome=Outcome.REFUTED,
                    proof_basis=ProofBasis.COUNTEREXAMPLE_SMT,
                    reason_code=refute_code,
                    message=(
                        f"Refuted @constant_time: exception `{sample.exc_type}` at line "
                        f"{sample.location.line} triggers conditionally on secret inputs."
                    ),
                    location=sample.location,
                    counterexample=Counterexample(
                        exception_type=sample.exc_type,
                        witness_pair=witness,
                        branch_path=sample.branch_path,
                    ),
                ),
                need_bmc,
                hints,
                unknown,
            )
    return (None, need_bmc, hints, unknown)


def _encode_iter_count(
    iter_expr: ast.expr,
    env: Mapping[str, SymVal],
    ctx: EncodeContext,
    pc: Any,
    mod: ParsedModule,
    fn: ParsedFunction,
    z3: Any,
    *,
    record_checks: bool,
) -> tuple[Any | None, Any, str]:
    """Encode exact Python iteration count for ``for _ in iter_expr``."""
    work_env = dict(env)
    before_obs = len(ctx.obligations)
    if isinstance(iter_expr, ast.Call) and mod.scope is not None:
        ref = mod.scope.resolve_call(iter_expr.func, id(fn.node))
        if ref.canonical == "builtins.range":
            if iter_expr.keywords or len(iter_expr.args) not in (1, 2, 3):
                return (None, pc, "unsupported `range(...)` call signature")
            if any(isinstance(a, ast.Starred) for a in iter_expr.args):
                return (None, pc, "starred argument in `range(...)`")
            vals: list[Any] = []
            cur_pc = pc
            for arg in iter_expr.args:
                b0 = len(ctx.obligations)
                asv = encode_expr(arg, work_env, ctx, cur_pc, record_checks=record_checks)
                if asv is None or not isinstance(flatten_optional_type(asv.typ), (IntType, BoolType)):
                    return (None, cur_pc, "non-integer argument in `range(...)`")
                cur_pc = gate_path_after_obligations(cur_pc, ctx.obligations[b0:])
                vals.append(z3.If(asv.val, z3.IntVal(1), z3.IntVal(0)) if isinstance(asv.typ, BoolType) else asv.val)
            if len(vals) == 1:
                start, stop, step = z3.IntVal(0), vals[0], z3.IntVal(1)
            elif len(vals) == 2:
                start, stop, step = vals[0], vals[1], z3.IntVal(1)
            else:
                start, stop, step = vals[0], vals[1], vals[2]
            if record_checks:
                ctx.record_obligation(
                    exc_type="ValueError",
                    reason_code=ReasonCode.DOMAIN_ERROR,
                    path_cond=cur_pc,
                    trigger_cond=(step == 0),
                    location=SourceLocation.from_node(fn.filename, iter_expr),
                    message="range() arg 3 must not be zero",
                )
            cur_pc = conjoin(cur_pc, step != 0)
            pos_cnt = z3.If(start < stop, (stop - start - 1) / step + 1, z3.IntVal(0))
            neg_cnt = z3.If(start > stop, (start - stop - 1) / (-step) + 1, z3.IntVal(0))
            return (z3.If(step > 0, pos_cnt, neg_cnt), cur_pc, "")

    sv = encode_expr(iter_expr, work_env, ctx, pc, record_checks=record_checks)
    post_pc = gate_path_after_obligations(pc, ctx.obligations[before_obs:])
    if sv is None:
        return (None, post_pc, f"cannot encode iterable `{ast.unparse(iter_expr)}`")
    ft = flatten_optional_type(sv.typ)
    if isinstance(ft, OptionalType):
        if record_checks:
            ctx.record_obligation(
                exc_type="TypeError",
                reason_code=ReasonCode.NONE_DEREFERENCE,
                path_cond=post_pc,
                trigger_cond=sv.is_none,
                location=SourceLocation.from_node(fn.filename, iter_expr),
                message="TypeError iterating over None",
            )
        post_pc = conjoin(post_pc, z3.Not(sv.is_none))
        sv = unwrap_opt(sv)
        ft = flatten_optional_type(sv.typ)
    if isinstance(ft, (EmptyListType, EmptyDictType)):
        return (z3.IntVal(0), post_pc, "")
    if isinstance(ft, (ListType, DictType)):
        return (sv.length, post_pc, "")
    if isinstance(ft, StrType):
        return (sv.length if sv.length is not None else z3.Length(sv.val), post_pc, "")
    if isinstance(ft, TupleType) and not ft.homogeneous:
        return (z3.IntVal(len(sv.tuple_elems)), post_pc, "")
    return (None, post_pc, f"unsupported iterable type `{format_static_type(ft)}`")


def _encode_scalar_match_pattern(pattern: ast.pattern, sv: SymVal, z3: Any) -> Any | None:
    ft = flatten_optional_type(sv.typ)
    if isinstance(pattern, ast.MatchAs):
        return z3.BoolVal(True) if pattern.pattern is None else None
    if isinstance(pattern, ast.MatchOr):
        subs = [_encode_scalar_match_pattern(p, sv, z3) for p in pattern.patterns]
        if any(s is None for s in subs):
            return None
        return z3.Or(*subs) if subs else z3.BoolVal(False)
    if isinstance(pattern, ast.MatchSingleton):
        if pattern.value is None:
            return is_none_expr(sv)
        if type(pattern.value) is bool:
            if isinstance(ft, BoolType):
                return sv.val if pattern.value else z3.Not(sv.val)
            if isinstance(ft, OptionalType) and isinstance(ft.inner, BoolType):
                inner_b = sv.val if pattern.value else z3.Not(sv.val)
                return z3.And(z3.Not(sv.is_none), inner_b)
            return z3.BoolVal(False)
        return None
    if isinstance(pattern, ast.MatchValue):
        iv = const_int(pattern.value)
        if iv is not None:
            inner = unwrap_opt(sv) if isinstance(ft, OptionalType) else sv
            non_none = z3.Not(sv.is_none) if isinstance(ft, OptionalType) else z3.BoolVal(True)
            it = flatten_optional_type(inner.typ)
            if isinstance(it, IntType):
                return conjoin(non_none, inner.val == z3.IntVal(iv))
            if isinstance(it, BoolType):
                if iv == 1:
                    return conjoin(non_none, inner.val)
                if iv == 0:
                    return conjoin(non_none, z3.Not(inner.val))
                return z3.BoolVal(False)
            return None
        if isinstance(pattern.value, ast.Constant) and type(pattern.value.value) is float:
            inner = unwrap_opt(sv) if isinstance(ft, OptionalType) else sv
            non_none = z3.Not(sv.is_none) if isinstance(ft, OptionalType) else z3.BoolVal(True)
            if isinstance(flatten_optional_type(inner.typ), FloatType):
                return conjoin(non_none, z3.fpEQ(inner.val, fp_val_from_python(pattern.value.value)))
        return None
    return None


def _encode_match_case_index(match_stmt: ast.Match, sv: SymVal, z3: Any) -> Any | None:
    """Return exact matched case index ``0..len(cases)`` for fixed-width scalar literal patterns."""
    if not _is_fixed_width_scalar(sv.typ):
        return None
    preds: list[Any] = []
    for case in match_stmt.cases:
        if case.guard is not None:
            return None
        pred = _encode_scalar_match_pattern(case.pattern, sv, z3)
        if pred is None:
            return None
        preds.append(pred)
    acc: Any = z3.IntVal(len(preds))
    for i in range(len(preds) - 1, -1, -1):
        acc = z3.If(preds[i], z3.IntVal(i), acc)
    return acc


def _match_has_refutable_case(match_stmt: ast.Match) -> bool:
    for case in match_stmt.cases:
        if case.guard is not None:
            return True
        if not (isinstance(case.pattern, ast.MatchAs) and case.pattern.pattern is None):
            return True
    return False


def _match_arms_are_trivially_safe(match_stmt: ast.Match) -> bool:
    """Conservative check that match arms contain no hidden crash or side-channel ops."""
    for case in match_stmt.cases:
        for stmt in case.body:
            if isinstance(stmt, ast.Pass):
                continue
            if isinstance(stmt, ast.Return) and (stmt.value is None or _is_constant_expr(stmt.value)):
                continue
            return False
    return True


def _collect_nested_timing_obligations(
    orig_expr: ast.expr,
    renamed_expr: ast.expr,
    env: Mapping[str, SymVal],
    pc: Any,
    ctx: EncodeContext,
    mod: ParsedModule,
    fn: ParsedFunction,
    out: list[_TimingObligation],
) -> None:
    """Collect timing-observable sub-operands (membership, shifts, powers, slices, non-scalar ==)."""
    span_map: dict[_ExprSpan, ast.expr] = {}
    for sub in ast.walk(renamed_expr):
        if isinstance(sub, ast.expr):
            sp = _expr_span(sub)
            if sp is not None:
                span_map[sp] = sub

    def _eval_renamed(orig_sub: ast.expr, label: str) -> SymVal | None:
        sp = _expr_span(orig_sub)
        rnode = span_map.get(sp) if sp is not None else None
        if rnode is None:
            out.append(_TimingObligation(label, "value", unencodable=True, unencodable_reason=f"cannot locate `{label}`"))
            return None
        sv, _ = _eval_prefix_silent(rnode, dict(env), ctx, pc, (fn.qualname,), None)
        if sv is None:
            out.append(_TimingObligation(label, "value", unencodable=True, unencodable_reason=f"cannot encode `{label}`"))
            return None
        return sv

    def _walk(node: ast.expr) -> None:
        if isinstance(node, (ast.Lambda, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            out.append(
                _TimingObligation(
                    type(node).__name__,
                    "value",
                    unencodable=True,
                    unencodable_reason=f"cannot refine timing inside `{type(node).__name__}`",
                )
            )
            return
        if isinstance(node, ast.Compare):
            lsv = _eval_renamed(node.left, ast.unparse(node.left))
            prev_sv = lsv
            prev_node = node.left
            is_chained = len(node.ops) >= 2
            for idx, (op, comp) in enumerate(zip(node.ops, node.comparators)):
                csv = _eval_renamed(comp, ast.unparse(comp))
                if isinstance(op, (ast.In, ast.NotIn)):
                    if prev_sv is not None:
                        out.append(_TimingObligation(f"in_lhs:{idx}", "value", sv=prev_sv))
                    if csv is not None:
                        out.append(_TimingObligation(f"in_rhs:{idx}", "value", sv=csv))
                elif isinstance(op, (ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE)):
                    if prev_sv is not None and csv is not None:
                        if not (_is_fixed_width_scalar(prev_sv.typ) and _is_fixed_width_scalar(csv.typ)):
                            out.append(_TimingObligation(f"cmp_lhs:{idx}", "value", sv=prev_sv))
                            out.append(_TimingObligation(f"cmp_rhs:{idx}", "value", sv=csv))
                if is_chained and idx < len(node.ops) - 1:
                    sub_sp_l = _expr_span(prev_node)
                    sub_sp_r = _expr_span(comp)
                    rl = span_map.get(sub_sp_l) if sub_sp_l else None
                    rr = span_map.get(sub_sp_r) if sub_sp_r else None
                    if rl is None or rr is None:
                        out.append(_TimingObligation(f"chain:{idx}", "bool", unencodable=True, unencodable_reason="cannot locate chained comparison"))
                    else:
                        step = ast.Compare(left=rl, ops=[op], comparators=[rr])
                        ast.copy_location(step, node)
                        ssv, _ = _eval_prefix_silent(step, dict(env), ctx, pc, (fn.qualname,), None)
                        tb = truthy_bool(ssv) if ssv is not None else None
                        if tb is None:
                            out.append(_TimingObligation(f"chain:{idx}", "bool", unencodable=True, unencodable_reason="cannot encode chained comparison"))
                        else:
                            out.append(_TimingObligation(f"chain:{idx}", "bool", z3_expr=tb))
                prev_sv = csv
                prev_node = comp
        elif isinstance(node, ast.BinOp):
            if isinstance(node.op, ast.Pow):
                lsv = _eval_renamed(node.left, ast.unparse(node.left))
                rsv = _eval_renamed(node.right, ast.unparse(node.right))
                if lsv is not None:
                    out.append(_TimingObligation("pow_base", "value", sv=lsv))
                if rsv is not None:
                    out.append(_TimingObligation("pow_exp", "value", sv=rsv))
            elif isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod, ast.LShift, ast.RShift)):
                rsv = _eval_renamed(node.right, ast.unparse(node.right))
                if rsv is not None:
                    out.append(_TimingObligation(f"{type(node.op).__name__}_rhs", "value", sv=rsv))
            elif isinstance(node.op, ast.Mult):
                lsv = _eval_renamed(node.left, ast.unparse(node.left))
                rsv = _eval_renamed(node.right, ast.unparse(node.right))
                if lsv is not None and rsv is not None:
                    if not (_is_fixed_width_scalar(lsv.typ) and _is_fixed_width_scalar(rsv.typ)):
                        out.append(_TimingObligation("seq_mul_lhs", "value", sv=lsv))
                        out.append(_TimingObligation("seq_mul_rhs", "value", sv=rsv))
        elif isinstance(node, ast.Subscript):
            if isinstance(node.slice, ast.Slice):
                for part_name, part in (("lo", node.slice.lower), ("hi", node.slice.upper), ("st", node.slice.step)):
                    if part is not None:
                        psv = _eval_renamed(part, f"slice_{part_name}")
                        if psv is not None:
                            out.append(_TimingObligation(f"slice_{part_name}", "value", sv=psv))
            else:
                ssv = _eval_renamed(node.slice, ast.unparse(node.slice))
                if ssv is not None:
                    out.append(_TimingObligation("subscript_idx", "value", sv=ssv))
        elif isinstance(node, ast.BoolOp):
            for idx, val in enumerate(node.values[:-1]):
                vsv = _eval_renamed(val, ast.unparse(val))
                tb = truthy_bool(vsv) if vsv is not None else None
                if tb is None:
                    out.append(_TimingObligation(f"boolop:{idx}", "bool", unencodable=True, unencodable_reason="cannot encode short-circuit operand"))
                else:
                    out.append(_TimingObligation(f"boolop:{idx}", "bool", z3_expr=tb))
        elif isinstance(node, ast.IfExp):
            tsv = _eval_renamed(node.test, ast.unparse(node.test))
            tb = truthy_bool(tsv) if tsv is not None else None
            if tb is None:
                out.append(_TimingObligation("ifexp_test", "bool", unencodable=True, unencodable_reason="cannot encode ternary test"))
            else:
                out.append(_TimingObligation("ifexp_test", "bool", z3_expr=tb))
        elif isinstance(node, (ast.JoinedStr, ast.FormattedValue)):
            out.append(
                _TimingObligation(
                    "fstring",
                    "value",
                    unencodable=True,
                    unencodable_reason="string formatting timing is not refined via SMT",
                )
            )
            return
        elif isinstance(node, ast.Call):
            canon = (
                mod.scope.resolve_call(node.func, id(fn.node)).canonical
                if mod.scope is not None
                else None
            )
            if canon not in _CT_FIXED_TIME_CALLS:
                if isinstance(node.func, ast.Attribute):
                    recv_sv = _eval_renamed(node.func.value, ast.unparse(node.func.value))
                    if recv_sv is not None:
                        out.append(_TimingObligation("call_recv", "value", sv=recv_sv))
                for idx, arg in enumerate(node.args):
                    if isinstance(arg, ast.Starred):
                        out.append(_TimingObligation(f"call_arg:{idx}", "value", unencodable=True, unencodable_reason="starred call argument"))
                    else:
                        asv = _eval_renamed(arg, ast.unparse(arg))
                        if asv is not None:
                            out.append(_TimingObligation(f"call_arg:{idx}", "value", sv=asv))
                for kw in node.keywords:
                    if kw.arg is None:
                        out.append(_TimingObligation("call_kw", "value", unencodable=True, unencodable_reason="kwargs unpacking"))
                    else:
                        ksv = _eval_renamed(kw.value, ast.unparse(kw.value))
                        if ksv is not None:
                            out.append(_TimingObligation(f"call_kw:{kw.arg}", "value", sv=ksv))

        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.expr):
                _walk(child)

    _walk(orig_expr)


def _extract_finding_obligations(
    finding: Any,
    idx: _ExprIndex,
    obs: _SiteObservation,
    ctx: EncodeContext,
    mod: ParsedModule,
    fn: ParsedFunction,
    z3: Any,
) -> list[_TimingObligation]:
    """Build all timing-observable obligations for one program-point observation."""
    if obs.unobservable:
        return [
            _TimingObligation(
                "site", "value", unencodable=True, unencodable_reason=obs.unobservable_reason
            )
        ]

    orig_expr: ast.expr = finding.expr
    fid = id(orig_expr)
    out: list[_TimingObligation] = []

    if fid in idx.for_iter_ids:
        cnt, _, err = _encode_iter_count(
            obs.expr, obs.env, ctx, obs.path_cond, mod, fn, z3, record_checks=False
        )
        if cnt is None:
            return [_TimingObligation("for_count", "int", unencodable=True, unencodable_reason=err)]
        out.append(_TimingObligation("for_count", "int", z3_expr=cnt))
        _collect_nested_timing_obligations(orig_expr, obs.expr, obs.env, obs.path_cond, ctx, mod, fn, out)
        return out

    if fid in idx.match_subject_map:
        match_stmt = idx.match_subject_map[fid]
        sv, _ = _eval_prefix_silent(obs.expr, dict(obs.env), ctx, obs.path_cond, (fn.qualname,), None)
        if sv is None:
            return [_TimingObligation("match_subject", "value", unencodable=True, unencodable_reason="cannot encode `match` subject")]
        case_idx = _encode_match_case_index(match_stmt, sv, z3)
        if case_idx is not None:
            out.append(_TimingObligation("match_case", "int", z3_expr=case_idx))
        elif _match_has_refutable_case(match_stmt):
            out.append(_TimingObligation("match_subject", "value", sv=sv))
        else:
            out.append(_TimingObligation("match_case", "int", z3_expr=z3.IntVal(0)))
        _collect_nested_timing_obligations(orig_expr, obs.expr, obs.env, obs.path_cond, ctx, mod, fn, out)
        return out

    sv, _ = _eval_prefix_silent(obs.expr, dict(obs.env), ctx, obs.path_cond, (fn.qualname,), None)
    if sv is None:
        return [
            _TimingObligation(
                "expr",
                "value",
                unencodable=True,
                unencodable_reason=f"cannot encode `{ast.unparse(orig_expr)}`",
            )
        ]

    # Augmented assignment RHS with variable-time operator always requires value equality.
    aug = idx.augassign_rhs_map.get(fid)
    force_value_eq = finding.kind != "branch" or (
        aug is not None
        and isinstance(
            aug.op,
            (ast.Div, ast.FloorDiv, ast.Mod, ast.Pow, ast.LShift, ast.RShift, ast.Mult),
        )
    )
    if not force_value_eq:
        tb = truthy_bool(sv)
        if tb is None:
            return [
                _TimingObligation(
                    "branch",
                    "bool",
                    unencodable=True,
                    unencodable_reason=f"cannot encode truthiness of `{ast.unparse(orig_expr)}`",
                )
            ]
        out.append(_TimingObligation("branch", "bool", z3_expr=tb))
    else:
        out.append(_TimingObligation("value", "value", sv=sv))

    _collect_nested_timing_obligations(orig_expr, obs.expr, obs.env, obs.path_cond, ctx, mod, fn, out)
    return out


def _timing_diff(
    t1: _TimingObligation,
    t2: _TimingObligation,
    ctx: EncodeContext,
    z3: Any,
) -> Any | None:
    if t1.unencodable or t2.unencodable or t1.kind != t2.kind:
        return None
    if t1.kind in ("bool", "int"):
        return t1.z3_expr != t2.z3_expr
    assert t1.sv is not None and t2.sv is not None
    eq = _sym_eq(t1.sv, t2.sv, ctx, observational=True)
    return None if eq is None else z3.Not(eq)


def _find_header_block_for_span(cfg: SSACFG, span: _ExprSpan, idx: _ExprIndex, fid: int) -> tuple[int | None, LoopIR | None, ast.expr | None]:
    if fid in idx.for_iter_ids:
        for lp in cfg.loops:
            if lp.kind == "for" and lp.iter_expr is not None and _expr_span(lp.iter_expr) == span:
                return (lp.header_id, lp, lp.iter_expr)
    if fid in idx.while_cond_ids:
        for lp in cfg.loops:
            if lp.kind == "while" and lp.cond_expr is not None and _expr_span(lp.cond_expr) == span:
                return (lp.header_id, lp, lp.cond_expr)
    if fid in idx.match_subject_map:
        for bb in cfg.rpo_blocks():
            term = bb.terminator
            if isinstance(term, MatchCaseInstr) and _expr_span(term.subject) == span:
                return (bb.id, None, term.subject)
    return (None, None, None)


def _eval_special_header_finding(
    finding: Any,
    span: _ExprSpan,
    idx: _ExprIndex,
    fn: ParsedFunction,
    mod: ParsedModule,
    stubs: StubRegistry,
    cfg_1: SSACFG,
    cfg_2: SSACFG,
    cfgs: Mapping[str, SSACFG] | None,
    workspace_funcs: _WorkspaceMap | None,
    secrets: set[str],
    mode: str,
    bmc_depth: int,
    timeout_ms: int,
    z3: Any,
) -> tuple[CheckResult | None, bool, list[Hint], tuple[ReasonCode, str] | None, bool]:
    """Refine ``for`` iterables, ``while`` headers, and ``match`` subjects at exact CFG entry."""
    fid = id(finding.expr)
    bb1, lp1, expr1 = _find_header_block_for_span(cfg_1, span, idx, fid)
    bb2, _, expr2 = _find_header_block_for_span(cfg_2, span, idx, fid)
    if bb1 is None or bb2 is None or expr1 is None or expr2 is None:
        return (
            None,
            False,
            [
                Hint(
                    code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                    message=f"Cannot locate CFG header for `{ast.unparse(finding.expr)}`.",
                    location=finding.location,
                    suggestion="Simplify nested loop or match control flow.",
                )
            ],
            None,
            False,
        )
    if idx.enclosing_loop_lines.get(fid):
        return (
            None,
            False,
            [
                Hint(
                    code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                    message=f"Nested loop/match timing finding `{ast.unparse(finding.expr)}` cannot be refined.",
                    location=finding.location,
                    suggestion="Avoid secret-dependent headers inside loops.",
                )
            ],
            None,
            False,
        )

    shared_ctx = EncodeContext(filename=fn.filename, module=mod, stubs=stubs, caller=fn)
    sum1, _, fin1, _ = _run_observing_cfg(
        fn, mod, stubs, cfg_1, shared_ctx, {},
        mode=mode, bmc_depth=bmc_depth, timeout_ms=timeout_ms,
        cfgs=cfgs, workspace_funcs=workspace_funcs, stop_bb=bb1,
    )
    sum2, _, fin2, _ = _run_observing_cfg(
        fn, mod, stubs, cfg_2, shared_ctx, {},
        mode=mode, bmc_depth=bmc_depth, timeout_ms=timeout_ms,
        cfgs=cfgs, workspace_funcs=workspace_funcs, stop_bb=bb2,
    )
    used_ind = sum1.loop_used_induction or sum2.loop_used_induction
    allow_defer = mode == "inductive"
    if sum1.hints or sum2.hints:
        return (None, False, list(sum1.hints or sum2.hints), None, used_ind)

    pre_err = _check_precondition_sat(
        fn, "constant_time", finding.location, shared_ctx.axioms, sum1.precondition, timeout_ms, z3
    )
    if pre_err is not None:
        return (pre_err, False, [], None, used_ind)

    # For MatchCaseInstr blocks, advance through non-terminator instructions inside the block.
    states1 = [s for s in fin1 if s.status == "normal" and not z3.is_false(s.path_cond)]
    states2 = [s for s in fin2 if s.status == "normal" and not z3.is_false(s.path_cond)]
    if fid in idx.match_subject_map:
        for active_cfg, st_list in ((cfg_1, states1), (cfg_2, states2)):
            bb = active_cfg.blocks[bb1 if active_cfg is cfg_1 else bb2]
            if len(bb.instrs) > 1:
                step_hints: list[Hint] = []
                prev_suf = shared_ctx.rename_suffix
                shared_ctx.rename_suffix = active_cfg.rename_suffix
                try:
                    tmp_runner = _SymRunner(
                        fn=fn, mod=mod, stubs=stubs, ctx=shared_ctx,
                        global_pre=sum1.precondition if active_cfg is cfg_1 else sum2.precondition,
                        mode=mode, bmc_depth=bmc_depth, timeout_ms=timeout_ms,
                        hints=step_hints, cfg=active_cfg, cfgs=cfgs,
                    )
                    advanced: list[_PathState] = []
                    for st in st_list:
                        cur = st
                        for ins in bb.instrs[:-1]:
                            if isinstance(
                                ins,
                                (PhiInstr, GhostTick, GhostAlloc, GhostTaint, ExceptMatchInstr, TryPopInstr),
                            ):
                                continue
                            cur = tmp_runner._exec_non_term(ins, cur)
                            if cur.status != "normal" or z3.is_false(cur.path_cond):
                                break
                        if cur.status == "normal" and not z3.is_false(cur.path_cond):
                            advanced.append(cur)
                    st_list[:] = advanced
                finally:
                    shared_ctx.rename_suffix = prev_suf
                if step_hints:
                    return (None, False, step_hints, None, used_ind)

    p1 = _param_map(sum1, cfg_1.rename_suffix)
    p2 = _param_map(sum2, cfg_2.rename_suffix)
    same_pub = _build_same_pub(p1, p2, secrets, shared_ctx, z3)
    if same_pub is None:
        return (
            None,
            False,
            [
                Hint(
                    code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                    message="Cannot encode public-input equality for @constant_time refinement.",
                    location=finding.location,
                    suggestion="Use SMT-encodable types for public parameters.",
                )
            ],
            None,
            used_ind,
        )

    obs1 = [
        _SiteObservation(s.path_cond, MappingProxyType(dict(s.env)), expr1, (), s.from_inductive_loop)
        for s in states1
    ]
    obs2 = [
        _SiteObservation(s.path_cond, MappingProxyType(dict(s.env)), expr2, (), s.from_inductive_loop)
        for s in states2
    ]

    # Record crash obligations produced when evaluating the header expression itself.
    extra_obs1: list[SafetyObligation] = []
    extra_obs2: list[SafetyObligation] = []
    for active_cfg, obs_list, bucket in ((cfg_1, obs1, extra_obs1), (cfg_2, obs2, extra_obs2)):
        prev_suf = shared_ctx.rename_suffix
        shared_ctx.rename_suffix = active_cfg.rename_suffix
        start_o = len(shared_ctx.obligations)
        try:
            for o in obs_list:
                if fid in idx.for_iter_ids:
                    _encode_iter_count(
                        o.expr, o.env, shared_ctx, o.path_cond, mod, fn, z3, record_checks=True
                    )
                else:
                    encode_expr(o.expr, dict(o.env), shared_ctx, o.path_cond, record_checks=True)
        finally:
            bucket.extend(shared_ctx.obligations[start_o:])
            shared_ctx.rename_suffix = prev_suf

    # Verify exception consistency on reaching/evaluating the header.
    hdr_sum1 = ExecutionSummary(
        sum1.param_syms, sum1.precondition, list(shared_ctx.axioms),
        [
            ReturnOutcome(
                gate_path_after_obligations(o.path_cond, extra_obs1),
                SymVal(INT_T, z3.IntVal(0)),
                finding.location,
                (),
                o.from_inductive_loop,
            )
            for o in obs1
        ] + sum1.returns,
        [*sum1.obligations, *extra_obs1],
        [],
        [],
        loop_used_induction=sum1.loop_used_induction,
        abstract_sources=list(sum1.abstract_sources),
        may_raise_flags=list(sum1.may_raise_flags),
    )
    hdr_sum2 = ExecutionSummary(
        sum2.param_syms, sum2.precondition, list(shared_ctx.axioms),
        [
            ReturnOutcome(
                gate_path_after_obligations(o.path_cond, extra_obs2),
                SymVal(INT_T, z3.IntVal(0)),
                finding.location,
                (),
                o.from_inductive_loop,
            )
            for o in obs2
        ] + sum2.returns,
        [*sum2.obligations, *extra_obs2],
        [],
        [],
        loop_used_induction=sum2.loop_used_induction,
        abstract_sources=list(sum2.abstract_sources),
        may_raise_flags=list(sum2.may_raise_flags),
    )
    ob_res, ob_bmc, ob_hints, ob_unk = _check_relational_obligations(
        fn, "constant_time", finding.code, hdr_sum1, hdr_sum2, p1, p2, secrets,
        same_pub, shared_ctx.axioms, timeout_ms, z3, allow_bmc_defer=allow_defer,
    )
    if ob_res is not None:
        return (ob_res, False, [], None, used_ind)

    res, need_bmc, f_hints, f_unk = _compare_site_observations(
        finding, idx, obs1, obs2, p1, p2, secrets, same_pub,
        sum1.precondition, sum2.precondition,
        shared_ctx, cfg_1.rename_suffix, cfg_2.rename_suffix, mod, fn,
        timeout_ms, z3, allow_bmc_defer=allow_defer, used_induction=used_ind,
        abstract_sources=tuple(shared_ctx.abstract_sources),
        may_raise_flags=tuple(shared_ctx.may_raise_flags),
        has_unsupported=bool(sum1.unsupported or sum2.unsupported or shared_ctx.unsupported),
        bmc_truncated=sum1.bmc_truncated or sum2.bmc_truncated,
    )
    if res is not None:
        return (res, False, [], None, used_ind)

    all_hints = [*ob_hints, *f_hints]
    all_unk = ob_unk or f_unk
    need_bmc = need_bmc or ob_bmc

    # Additional soundness guards for for-iterable mutation, while body re-entry, and match arms.
    if fid in idx.for_iter_ids and lp1 is not None and isinstance(expr1, ast.Name):
        if expr1.id in lp1.modified_vars:
            all_hints.append(
                Hint(
                    code=ReasonCode.MUTATED_ITERABLE,
                    message=f"Iterated container `{ast.unparse(finding.expr)}` is modified inside the loop.",
                    location=finding.location,
                    suggestion="Iterate over an unmodified copy or fixed bound.",
                )
            )
    if fid in idx.while_cond_ids:
        for o1 in obs1:
            prev_suf = shared_ctx.rename_suffix
            shared_ctx.rename_suffix = cfg_1.rename_suffix
            try:
                sv, _ = _eval_prefix_silent(o1.expr, dict(o1.env), shared_ctx, o1.path_cond, (fn.qualname,), None)
            finally:
                shared_ctx.rename_suffix = prev_suf
            tb = truthy_bool(sv) if sv is not None else None
            if tb is None:
                all_hints.append(
                    Hint(
                        code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                        message="Cannot encode `while` condition truthiness.",
                        location=finding.location,
                        suggestion="Use a fixed-bound loop independent of secrets.",
                    )
                )
                break
            ev, _, e_rc, e_msg = _check_cond_sat(shared_ctx.axioms, (o1.path_cond, tb), timeout_ms, z3)
            if ev == z3.unknown:
                all_unk = all_unk or (e_rc or ReasonCode.SOLVER_UNKNOWN, e_msg)
            elif ev == z3.sat:
                all_hints.append(
                    Hint(
                        code=ReasonCode.WEAK_INVARIANT,
                        message="`while` loop may execute one or more iterations with secret-dependent condition.",
                        location=finding.location,
                        suggestion="Replace secret-dependent `while` loop with a fixed public iteration bound.",
                    )
                )
                break
    if fid in idx.match_subject_map:
        match_stmt = idx.match_subject_map[fid]
        if not _match_arms_are_trivially_safe(match_stmt):
            all_hints.append(
                Hint(
                    code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                    message="`match` arm bodies may contain unverified timing or exception side channels.",
                    location=finding.location,
                    suggestion="Rewrite `match` using constant-time conditional arithmetic.",
                )
            )

    return (None, need_bmc, all_hints, all_unk, used_ind)


def _compare_site_observations(
    finding: Any,
    idx: _ExprIndex,
    obs1: Sequence[_SiteObservation],
    obs2: Sequence[_SiteObservation],
    p1: Mapping[str, SymVal],
    p2: Mapping[str, SymVal],
    secrets: set[str],
    same_pub: Any,
    pre1: Any,
    pre2: Any,
    shared_ctx: EncodeContext,
    suf1: str,
    suf2: str,
    mod: ParsedModule,
    fn: ParsedFunction,
    timeout_ms: int,
    z3: Any,
    *,
    allow_bmc_defer: bool,
    used_induction: bool,
    abstract_sources: Sequence[AbstractSource] = (),
    may_raise_flags: Sequence[Any] = (),
    has_unsupported: bool = False,
    bmc_truncated: bool = False,
) -> tuple[CheckResult | None, bool, list[Hint], tuple[ReasonCode, str] | None]:
    """Compare reachability and timing-observable obligations grouped by enclosing loop iter."""
    need_bmc = False
    hints: list[Hint] = []
    unknown: tuple[ReasonCode, str] | None = None

    by_key1: dict[tuple[str, ...], list[_SiteObservation]] = {}
    by_key2: dict[tuple[str, ...], list[_SiteObservation]] = {}
    for o in obs1:
        by_key1.setdefault(o.iter_key, []).append(o)
    for o in obs2:
        by_key2.setdefault(o.iter_key, []).append(o)

    for key in sorted(set(by_key1) | set(by_key2)):
        g1 = by_key1.get(key, [])
        g2 = by_key2.get(key, [])
        grp_ind = used_induction or any(o.from_inductive_loop for o in g1) or any(o.from_inductive_loop for o in g2)

        r1_cond = z3.Or(*(o.path_cond for o in g1)) if g1 else z3.BoolVal(False)
        r2_cond = z3.Or(*(o.path_cond for o in g2)) if g2 else z3.BoolVal(False)
        rv, rm, r_rc, r_msg = _check_cond_sat(
            shared_ctx.axioms, (pre1, pre2, same_pub, r1_cond != r2_cond), timeout_ms, z3
        )
        if rv == z3.unknown:
            unknown = (r_rc or ReasonCode.SOLVER_UNKNOWN, r_msg)
        elif rv == z3.sat:
            assert rm is not None
            if allow_bmc_defer and grp_ind:
                need_bmc = True
                continue
            ov_hint = _validate_rel_witness(
                model=rm,
                p1=p1,
                p2=p2,
                axioms=shared_ctx.axioms,
                base_clauses=(pre1, pre2),
                bad_cond=(r1_cond != r2_cond),
                good_cond=(r1_cond == r2_cond),
                abstract_sources=abstract_sources,
                may_raise_flags=may_raise_flags,
                has_unsupported=has_unsupported,
                bmc_truncated=bmc_truncated,
                location=finding.location,
                guarantee="constant_time",
                timeout_ms=timeout_ms,
                z3=z3,
            )
            if ov_hint is not None:
                hints.append(ov_hint)
                continue
            witness = _secret_witness_pair(rm, p1, p2, secrets, z3)
            return (
                CheckResult(
                    function=fn.name,
                    qualname=fn.qualname,
                    guarantee="constant_time",
                    outcome=Outcome.REFUTED,
                    proof_basis=ProofBasis.COUNTEREXAMPLE_SMT,
                    reason_code=finding.code,
                    message=(
                        f"Refuted @constant_time: reachability of {finding.message} "
                        f"depends on secret inputs (line {finding.location.line})."
                    ),
                    location=finding.location,
                    counterexample=Counterexample(witness_pair=witness),
                ),
                need_bmc,
                hints,
                unknown,
            )

        prev_suf = shared_ctx.rename_suffix
        try:
            shared_ctx.rename_suffix = suf1
            toks1 = [_extract_finding_obligations(finding, idx, o, shared_ctx, mod, fn, z3) for o in g1]
            shared_ctx.rename_suffix = suf2
            toks2 = [_extract_finding_obligations(finding, idx, o, shared_ctx, mod, fn, z3) for o in g2]
        finally:
            shared_ctx.rename_suffix = prev_suf

        for o1, tl1 in zip(g1, toks1):
            for o2, tl2 in zip(g2, toks2):
                pair_ind = used_induction or o1.from_inductive_loop or o2.from_inductive_loop
                if len(tl1) != len(tl2):
                    hints.append(
                        Hint(
                            code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                            message=f"Timing obligation shape mismatch for `{ast.unparse(finding.expr)}`.",
                            location=finding.location,
                            suggestion="Simplify the expression so both paths have uniform timing structure.",
                        )
                    )
                    continue
                for t1, t2 in zip(tl1, tl2):
                    diff = _timing_diff(t1, t2, shared_ctx, z3)
                    if diff is None:
                        reason = t1.unencodable_reason or t2.unencodable_reason or "cannot encode timing equivalence"
                        hints.append(
                            Hint(
                                code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                                message=f"Cannot refine `{ast.unparse(finding.expr)}`: {reason}.",
                                location=finding.location,
                                suggestion="Use constant-time arithmetic or `hmac.compare_digest`.",
                            )
                        )
                        continue
                    if z3.is_false(diff):
                        continue
                    verdict, model, unk_rc, unk_msg = _check_cond_sat(
                        shared_ctx.axioms,
                        (same_pub, o1.path_cond, o2.path_cond, diff),
                        timeout_ms,
                        z3,
                    )
                    if verdict == z3.unknown:
                        unknown = (unk_rc or ReasonCode.SOLVER_UNKNOWN, unk_msg)
                    elif verdict == z3.sat:
                        assert model is not None
                        if allow_bmc_defer and pair_ind:
                            need_bmc = True
                            continue
                        ov_hint = _validate_rel_witness(
                            model=model,
                            p1=p1,
                            p2=p2,
                            axioms=shared_ctx.axioms,
                            base_clauses=(),
                            bad_cond=conjoin(o1.path_cond, conjoin(o2.path_cond, diff)),
                            good_cond=z3.Or(z3.Not(o1.path_cond), z3.Not(o2.path_cond), z3.Not(diff)),
                            abstract_sources=abstract_sources,
                            may_raise_flags=may_raise_flags,
                            has_unsupported=has_unsupported,
                            bmc_truncated=bmc_truncated,
                            location=finding.location,
                            guarantee="constant_time",
                            timeout_ms=timeout_ms,
                            z3=z3,
                        )
                        if ov_hint is not None:
                            hints.append(ov_hint)
                            continue
                        witness = _secret_witness_pair(model, p1, p2, secrets, z3)
                        return (
                            CheckResult(
                                function=fn.name,
                                qualname=fn.qualname,
                                guarantee="constant_time",
                                outcome=Outcome.REFUTED,
                                proof_basis=ProofBasis.COUNTEREXAMPLE_SMT,
                                reason_code=finding.code,
                                message=(
                                    f"Refuted @constant_time: {finding.message} "
                                    f"(line {finding.location.line})."
                                ),
                                location=finding.location,
                                counterexample=Counterexample(witness_pair=witness),
                            ),
                            need_bmc,
                            hints,
                            unknown,
                        )

    return (None, need_bmc, hints, unknown)


def _eval_constant_time_pass(
    fn: ParsedFunction,
    mod: ParsedModule,
    spec: ParsedGuarantee,
    findings: Sequence[Any],
    finding_spans: Sequence[_ExprSpan | None],
    idx: _ExprIndex,
    stubs: StubRegistry,
    cfg_1: SSACFG,
    cfg_2: SSACFG,
    cfgs: Mapping[str, SSACFG] | None,
    workspace_funcs: _WorkspaceMap | None,
    mode: str,
    bmc_depth: int,
    timeout_ms: int,
    z3: Any,
) -> _RelPassOutcome:
    secrets = set(spec.secret_args)
    need_bmc = False
    hints: list[Hint] = []
    unknown: tuple[ReasonCode, str] | None = None
    used_ind = False

    normal_items: list[tuple[Any, _ExprSpan]] = []
    special_items: list[tuple[Any, _ExprSpan]] = []
    has_match_finding = False
    for f, sp in zip(findings, finding_spans):
        if f.kind == "exception" and sp is None:
            continue
        assert sp is not None
        fid = id(f.expr)
        if fid in idx.for_iter_ids or fid in idx.while_cond_ids or fid in idx.match_subject_map:
            special_items.append((f, sp))
            if fid in idx.match_subject_map:
                has_match_finding = True
        else:
            normal_items.append((f, sp))

    for f, sp in special_items:
        s_res, s_bmc, s_hints, s_unk, s_ind = _eval_special_header_finding(
            f, sp, idx, fn, mod, stubs, cfg_1, cfg_2, cfgs, workspace_funcs,
            secrets, mode, bmc_depth, timeout_ms, z3,
        )
        used_ind = used_ind or s_ind
        if s_res is not None:
            return _RelPassOutcome(result=s_res, used_induction=used_ind)
        need_bmc = need_bmc or s_bmc
        hints.extend(s_hints)
        unknown = unknown or s_unk

    # If every finding is a match subject with trivially safe arms, avoid running full
    # exec_cfg (which treats MatchCaseInstr itself as unsupported).
    if has_match_finding and not normal_items and not any(
        id(f.expr) in idx.for_iter_ids or id(f.expr) in idx.while_cond_ids for f, _ in special_items
    ):
        return _RelPassOutcome(need_bmc=need_bmc, hints=tuple(hints), unknown=unknown, used_induction=used_ind)

    target_spans = {sp: idx.enclosing_loop_lines.get(id(f.expr), frozenset()) for f, sp in normal_items}
    shared_ctx = EncodeContext(filename=fn.filename, module=mod, stubs=stubs, caller=fn)
    run1, obs_map1, _, trace_obs1 = _run_observing_cfg(
        fn, mod, stubs, cfg_1, shared_ctx, target_spans,
        mode=mode, bmc_depth=bmc_depth, timeout_ms=timeout_ms,
        cfgs=cfgs, workspace_funcs=workspace_funcs,
    )
    run2, obs_map2, _, trace_obs2 = _run_observing_cfg(
        fn, mod, stubs, cfg_2, shared_ctx, target_spans,
        mode=mode, bmc_depth=bmc_depth, timeout_ms=timeout_ms,
        cfgs=cfgs, workspace_funcs=workspace_funcs,
    )
    used_ind = used_ind or run1.loop_used_induction or run2.loop_used_induction
    allow_defer = mode == "inductive"
    if run1.hints or run2.hints:
        hints.extend(run1.hints or run2.hints)
        return _RelPassOutcome(need_bmc=need_bmc, hints=tuple(hints), unknown=unknown, used_induction=used_ind)

    pre_err = _check_precondition_sat(
        fn, "constant_time", spec.location, shared_ctx.axioms, run1.precondition, timeout_ms, z3
    )
    if pre_err is not None:
        return _RelPassOutcome(result=pre_err, used_induction=used_ind)

    p1 = _param_map(run1, cfg_1.rename_suffix)
    p2 = _param_map(run2, cfg_2.rename_suffix)
    same_pub = _build_same_pub(p1, p2, secrets, shared_ctx, z3)
    if same_pub is None:
        hints.append(
            Hint(
                code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                message="Cannot encode public-input equality for @constant_time refinement.",
                location=spec.location,
                suggestion="Use SMT-encodable types for public parameters.",
            )
        )
        return _RelPassOutcome(need_bmc=need_bmc, hints=tuple(hints), unknown=unknown, used_induction=used_ind)

    # Check timing-observable crash / exception side channels across the entire execution.
    ob_res, ob_bmc, ob_hints, ob_unk = _check_relational_obligations(
        fn,
        "constant_time",
        findings[0].code,
        run1,
        run2,
        p1,
        p2,
        secrets,
        same_pub,
        shared_ctx.axioms,
        timeout_ms,
        z3,
        allow_bmc_defer=allow_defer,
    )
    if ob_res is not None:
        return _RelPassOutcome(result=ob_res, used_induction=used_ind)
    need_bmc = need_bmc or ob_bmc
    hints.extend(ob_hints)
    unknown = unknown or ob_unk

    tr_res, tr_bmc, tr_hints, tr_unk = _check_trace_exception_timing(
        fn,
        findings[0].code,
        trace_obs1,
        trace_obs2,
        p1,
        p2,
        secrets,
        same_pub,
        run1.precondition,
        run2.precondition,
        shared_ctx.axioms,
        timeout_ms,
        z3,
        allow_bmc_defer=allow_defer,
        used_induction=used_ind,
        abstract_sources=(*run1.abstract_sources, *run2.abstract_sources),
        may_raise_flags=(*run1.may_raise_flags, *run2.may_raise_flags),
        has_unsupported=bool(run1.unsupported or run2.unsupported),
        bmc_truncated=run1.bmc_truncated or run2.bmc_truncated,
    )
    if tr_res is not None:
        return _RelPassOutcome(result=tr_res, used_induction=used_ind)
    need_bmc = need_bmc or tr_bmc
    hints.extend(tr_hints)
    unknown = unknown or tr_unk

    for f, sp in normal_items:
        f_res, f_bmc, f_hints, f_unk = _compare_site_observations(
            f,
            idx,
            obs_map1.get(sp, []),
            obs_map2.get(sp, []),
            p1,
            p2,
            secrets,
            same_pub,
            run1.precondition,
            run2.precondition,
            shared_ctx,
            cfg_1.rename_suffix,
            cfg_2.rename_suffix,
            mod,
            fn,
            timeout_ms,
            z3,
            allow_bmc_defer=allow_defer,
            used_induction=used_ind,
            abstract_sources=(*run1.abstract_sources, *run2.abstract_sources),
            may_raise_flags=(*run1.may_raise_flags, *run2.may_raise_flags),
            has_unsupported=bool(run1.unsupported or run2.unsupported),
            bmc_truncated=run1.bmc_truncated or run2.bmc_truncated,
        )
        if f_res is not None:
            return _RelPassOutcome(result=f_res, used_induction=used_ind)
        need_bmc = need_bmc or f_bmc
        hints.extend(f_hints)
        unknown = unknown or f_unk

    return _RelPassOutcome(need_bmc=need_bmc, hints=tuple(hints), unknown=unknown, used_induction=used_ind)


def refine_constant_time_smt(
    fn: ParsedFunction,
    mod: ParsedModule,
    spec: ParsedGuarantee,
    findings: list[Any],
    stubs: StubRegistry,
    *,
    timeout_ms: int = 5_000,
    bmc_depth: int = 16,
    cfg: SSACFG | None = None,
    cfgs: Mapping[str, SSACFG] | None = None,
    workspace_funcs: _WorkspaceMap | None = None,
) -> CheckResult | None:
    """Use 2-way renamed-``SSACFG`` symbolic execution to confirm or discharge ``@constant_time`` findings.

    Raises :class:`MissingBackendError` directly when ``z3-solver`` is unavailable.
    Rejects findings without expressions or originating outside ``fn.node`` (e.g.
    callee helpers whose parameter names may collide with caller parameters) with
    explicit ``INCONCLUSIVE``.
    """
    z3 = require_z3()
    if not findings:
        return None
    base_cfg, cfg_err = _prepare_cfg(fn, fn, mod, "constant_time", spec.location, cfg, cfgs)
    if cfg_err is not None or base_cfg is None:
        return cfg_err

    idx = _build_expr_index(fn)
    finding_spans: list[_ExprSpan | None] = []
    for f in findings:
        if f.kind == "exception" and f.smt_refinable:
            if f.expr is not None and id(f.expr) not in idx.owned_expr_ids:
                return _rel_inconclusive(
                    fn,
                    "constant_time",
                    f.location,
                    [
                        Hint(
                            code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                            message=(
                                f"Cannot refine finding `{f.message}`: expression originates outside "
                                f"`{fn.qualname}` (e.g. inside a callee helper or nested definition)."
                            ),
                            location=f.location,
                            suggestion="Annotate the callee helper directly or eliminate secret dependence at the call site.",
                        )
                    ],
                )
            finding_spans.append(None)
            continue
        if f.expr is None:
            return _rel_inconclusive(
                fn,
                "constant_time",
                f.location,
                [
                    Hint(
                        code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                        message=f"Finding `{f.message}` lacks a direct AST expression for SMT refinement.",
                        location=f.location,
                        suggestion="Rewrite the secret-dependent operation to be manifestly constant-time.",
                    )
                ],
            )
        if id(f.expr) not in idx.owned_expr_ids:
            return _rel_inconclusive(
                fn,
                "constant_time",
                f.location,
                [
                    Hint(
                        code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                        message=(
                            f"Cannot refine finding `{f.message}`: expression originates outside "
                            f"`{fn.qualname}` (e.g. inside a callee helper or nested definition)."
                        ),
                        location=f.location,
                        suggestion="Annotate the callee helper directly or eliminate secret dependence at the call site.",
                    )
                ],
            )
        sp = _expr_span(f.expr)
        if sp is None or idx.span_counts.get(sp, 0) != 1:
            return _rel_inconclusive(
                fn,
                "constant_time",
                f.location,
                [
                    Hint(
                        code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                        message=f"Cannot uniquely locate expression `{ast.unparse(f.expr)}` inside `{fn.qualname}`.",
                        location=f.location,
                        suggestion="Ensure the expression has unique source coordinates.",
                    )
                ],
            )
        finding_spans.append(sp)

    cfg_1 = base_cfg.clone_renamed("_1")
    cfg_2 = base_cfg.clone_renamed("_2")
    res = _run_with_bmc_fallback(
        fn,
        "constant_time",
        spec.location,
        bmc_depth,
        lambda mode: _eval_constant_time_pass(
            fn,
            mod,
            spec,
            findings,
            finding_spans,
            idx,
            stubs,
            cfg_1,
            cfg_2,
            cfgs,
            workspace_funcs,
            mode,
            bmc_depth,
            timeout_ms,
            z3,
        ),
        (
            f"Verified @constant_time({list(spec.secret_args)!r}) for `{fn.qualname}` "
            "via 2-way branch/index equivalence."
        ),
    )
    if res is not None and res.outcome is Outcome.VERIFIED:
        eff = _compute_local_effect_summary(
            fn, mod, stubs, cfgs=cfgs, workspace_funcs=workspace_funcs
        )
        if eff is None or eff.is_nondeterministic:
            w = eff.is_nondeterministic[0] if eff is not None and eff.is_nondeterministic else None
            return _inconclusive_determinism(
                fn,
                fn,
                "constant_time",
                spec.location,
                f"is nondeterministic ({w.message})" if w is not None else "has no computed effect summary",
                "Avoid nondeterministic operations in `@constant_time` functions.",
                w,
            )
    return res
