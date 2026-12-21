"""Single-run Z3 SMT backend over Stage 3 SSA CFGs with inductive loops and BMC fallback.

Verifies ``@requires`` (consistency), ``@ensures``, ``@returns``, ``@no_raise``,
and ``@no_nan_or_inf`` directly against :class:`guarantees.analyzer.ir.SSACFG`
(including renamed CFGs produced by ``SSACFG.clone_renamed`` for self-composition).
"""

from __future__ import annotations

import ast
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from types import MappingProxyType
from typing import Any

from guarantees.analyzer.backends._smt_try_loop import (
    exec_loop_ir,
    exec_try_ir,
    resolve_exception_expr,
    safe_solver_check,
)
from guarantees.analyzer.backends.shapes import (
    encode_shape_dim_requires_z3,
    extract_shape_dim_names,
    is_shape_dim_requires,
)
from guarantees.analyzer.backends.smt_expr import (
    AbstractSource,
    EncodeContext,
    FloatObligation,
    SafetyObligation,
    SymVal,
    _param_container_kinds_of_symval,
    canon_dict_key,
    check_mutation_aliasing,
    collect_symval_origins,
    conjoin,
    container_kinds_in_type,
    encode_binop_vals,
    encode_expr,
    encode_lambda_predicate,
    encode_returns_bounds,
    extract_inputs,
    extract_symval,
    flatten_optional_type,
    gate_path_after_obligations,
    is_fatal_obligation,
    is_known_non_nan_fp,
    is_mutable_container_type,
    make_elem_symval,
    make_solver,
    materialize_empty_dict,
    materialize_empty_list,
    merge_symvals,
    pin_inputs_from_model,
    read_subscript_vals,
    require_z3,
    truthy_bool,
    unwrap_opt,
    z3_sort_for_scalar,
)
from guarantees.analyzer.exceptions_hierarchy import exception_is_covered
from guarantees.analyzer.ir import (
    INT_T,
    NONE_T,
    AssertInstr,
    AssignInstr,
    AttrSetInstr,
    AugAssignInstr,
    BoolType,
    BranchInstr,
    DeleteInstr,
    DictType,
    EdgeKind,
    EmptyDictType,
    EmptyListType,
    ExceptMatchInstr,
    ExprInstr,
    FloatType,
    ForIterStepInstr,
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
    MatchCaseInstr,
    NoneType,
    OptionalType,
    PhiInstr,
    RaiseInstr,
    ReturnInstr,
    SSACFG,
    ScopeDeclInstr,
    StaticType,
    StrType,
    TryPopInstr,
    TryPushInstr,
    TupleType,
    UnpackAssignInstr,
    UnpackTarget,
    UnsupportedStmtInstr,
    WithEnterInstr,
    WithExitInstr,
    collect_free_reads,
    format_static_type,
    make_optional,
    parse_type_annotation,
    strict_types_compatible,
)
from guarantees.analyzer.lowering import (
    MUTATING_CONTAINER_METHODS,
    is_unbound_container_call,
    lower_to_ssa,
)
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

DEFAULT_MAX_PATHS = 256


class RequiresStatus(str, Enum):
    """Typed outcome for ``@requires`` precondition satisfiability checks."""

    SAT = "sat"
    UNSAT = "unsat"
    UNKNOWN = "unknown"
    TIMEOUT = "timeout"
    UNSUPPORTED = "unsupported"


@dataclass(frozen=True, slots=True)
class RequiresConsistencyResult:
    """Structured result returned by :func:`check_requires_consistency`."""

    status: RequiresStatus
    reason_code: ReasonCode | None = None
    detail: str = ""
    hints: tuple[Hint, ...] = ()


@dataclass(frozen=True)
class ReturnOutcome:
    """Symbolic value produced on a single normal return path."""

    path_cond: Any
    val: SymVal
    location: SourceLocation
    branch_path: tuple[str, ...]
    from_inductive_loop: bool = False
    end_env: Mapping[str, SymVal] | None = None


@dataclass
class _PathState:
    path_cond: Any
    env: dict[str, SymVal]
    branch_path: tuple[str, ...] = ()
    status: str = "normal"  # "normal" | "break" | "continue" | "returned" | "raised" | "unsupported"
    exc_stack: tuple[str, ...] = ()
    pending_exc: SafetyObligation | None = None
    from_inductive_loop: bool = False


@dataclass
class ExecutionSummary:
    """Symbolic execution summary for one function run (inductive or BMC)."""

    param_syms: dict[str, SymVal]
    precondition: Any
    axioms: list[Any]
    returns: list[ReturnOutcome]
    obligations: list[SafetyObligation]
    float_obligations: list[FloatObligation]
    hints: list[Hint]
    loop_used_induction: bool = False
    bmc_truncated: bool = False
    raises: list[SafetyObligation] = field(default_factory=list)
    may_raise_flags: list[Any] = field(default_factory=list)
    abstract_sources: list[AbstractSource] = field(default_factory=list)
    unsupported: list[tuple[ReasonCode, str, SourceLocation, str]] = field(default_factory=list)

    @property
    def safety_obligations(self) -> list[SafetyObligation]:
        """All uncaught exception obligations recorded during this execution."""
        return self.obligations


def _normalize_workspace_funcs(
    workspace_funcs: Mapping[str, ParsedFunction | tuple[ParsedFunction, ParsedModule]] | None,
    default_mod: ParsedModule,
) -> dict[str, tuple[ParsedFunction, ParsedModule]] | None:
    if workspace_funcs is None:
        return None
    out: dict[str, tuple[ParsedFunction, ParsedModule]] = {}
    for key, val in workspace_funcs.items():
        if isinstance(val, tuple):
            fn_obj, mod_obj = val
        else:
            fn_obj, mod_obj = val, default_mod
        out[key] = (fn_obj, mod_obj)
        out.setdefault(fn_obj.canonical_name, (fn_obj, mod_obj))
    return out


def _lookup_cfg(
    callee: ParsedFunction,
    callee_mod: ParsedModule,
    cfgs: Mapping[str, SSACFG] | None,
) -> SSACFG:
    if cfgs is not None:
        unique_key = f"{callee.canonical_name}@{callee.filename}:{callee.location.line}:{id(callee.node)}"
        if unique_key in cfgs:
            return cfgs[unique_key]
        direct = cfgs.get(callee.canonical_name)
        if direct is not None and direct.function.node is callee.node:
            return direct
    return lower_to_ssa(callee, callee_mod)


def _receiver_param_name(fn: ParsedFunction) -> str | None:
    if not fn.has_implicit_receiver():
        return None
    all_args = fn.iter_arg_nodes()
    return all_args[0].arg if all_args else None


def execute_function_symbolic(
    fn: ParsedFunction,
    mod: ParsedModule,
    stubs: StubRegistry,
    *,
    mode: str = "inductive",  # "inductive" | "bmc"
    bmc_depth: int = 16,
    timeout_ms: int = 5_000,
    var_suffix: str = "",
    initial_params: dict[str, SymVal] | None = None,
    initial_env: dict[str, SymVal] | None = None,
    shared_ctx: EncodeContext | None = None,
    cfg: SSACFG | None = None,
    cfgs: Mapping[str, SSACFG] | None = None,
    workspace_funcs: Mapping[str, ParsedFunction | tuple[ParsedFunction, ParsedModule]] | None = None,
    max_paths: int = DEFAULT_MAX_PATHS,
    require_callee_no_raise: bool = True,
) -> ExecutionSummary:
    """Symbolically execute ``fn`` via its Stage 3 ``SSACFG`` in ``inductive`` or ``bmc`` mode.

    Supports renamed CFGs (``cfg.clone_renamed("_1")``): when ``cfg.rename_suffix``
    is non-empty, local execution uses the suffixed keys from ``cfg.param_types``,
    accepting either suffixed or unsuffixed keys in ``initial_env`` / ``initial_params``,
    while encoding ``@requires`` lambdas against unsuffixed decorator parameter names.
    """
    z3 = require_z3()
    if mod.scope is None:
        h = Hint(
            code=ReasonCode.SYNTAX_ERROR,
            message=f"Module scope is unavailable for `{fn.qualname}`.",
            location=fn.location,
            suggestion="Ensure the module parses without syntax errors before SMT analysis.",
        )
        return ExecutionSummary(
            param_syms={},
            precondition=z3.BoolVal(True),
            axioms=[],
            returns=[],
            obligations=[],
            float_obligations=[],
            hints=[h],
            unsupported=[(h.code, h.message, h.location, h.suggestion)],
        )

    active_cfg = cfg if cfg is not None else lower_to_ssa(fn, mod)
    suffix = active_cfg.rename_suffix
    norm_ws = _normalize_workspace_funcs(workspace_funcs, mod)

    ctx = shared_ctx or EncodeContext(
        filename=fn.filename,
        module=mod,
        stubs=stubs,
        caller=fn,
        rename_suffix=suffix,
        workspace_funcs=norm_ws,
    )
    prev_caller = ctx.caller
    prev_mod = ctx.module
    prev_file = ctx.filename
    prev_suffix = ctx.rename_suffix
    prev_ws = ctx.workspace_funcs
    prev_pkinds = ctx.param_container_kinds
    prev_req_nr = ctx.require_callee_no_raise

    obs_start = len(ctx.obligations)
    fp_start = len(ctx.float_obligations)
    flags_start = len(ctx.may_raise_flags)
    abs_start = len(ctx.abstract_sources)
    unsup_start = len(ctx.unsupported)
    hints: list[Hint] = []

    recv_raw = _receiver_param_name(fn)
    recv_cfg = f"{recv_raw}{suffix}" if recv_raw is not None else None
    raw_arg_nodes = {a.arg: a for a in fn.iter_arg_nodes()}

    seeded = initial_env if initial_env is not None else initial_params
    param_syms: dict[str, SymVal] = {}
    req_env: dict[str, SymVal] = {}

    if seeded is not None:
        for pkey in active_cfg.param_types:
            if pkey == recv_cfg:
                continue
            raw_name = (
                pkey[: -len(suffix)] if suffix and pkey.endswith(suffix) else pkey
            )
            if pkey in seeded:
                sv = seeded[pkey]
            elif raw_name in seeded:
                sv = seeded[raw_name]
            else:
                continue
            param_syms[pkey] = sv
            req_env[raw_name] = sv
        # Preserve any extra caller-supplied entries (e.g. auxiliary symbols in initial_env).
        for k, sv in seeded.items():
            if suffix and f"{k}{suffix}" in param_syms:
                continue
            param_syms.setdefault(k, sv)
            if not (suffix and k.endswith(suffix)):
                req_env.setdefault(k, sv)
    else:
        for pkey, pt in active_cfg.param_types.items():
            if pkey == recv_cfg:
                continue
            raw_name = (
                pkey[: -len(suffix)] if suffix and pkey.endswith(suffix) else pkey
            )
            flat_pt = flatten_optional_type(pt)
            origin_pref = f"param:{pkey}" if is_mutable_container_type(flat_pt) else None
            sv = ctx.fresh_sym(
                f"{pkey}{var_suffix}", flat_pt, origin_prefix=origin_pref
            )
            if sv is None:
                anode = raw_arg_nodes.get(raw_name, fn.node)
                loc = SourceLocation.from_node(fn.filename, anode)
                msg = f"Parameter `{raw_name}: {format_static_type(pt)}` has no Z3 sort encoding."
                sugg = "Use int, float, bool, str, Optional[T], list[T], dict[K, V], or fixed tuple types."
                hints.append(Hint(code=ReasonCode.UNSUPPORTED_CONSTRUCT, message=msg, location=loc, suggestion=sugg))
                return ExecutionSummary(
                    param_syms={},
                    precondition=z3.BoolVal(True),
                    axioms=list(ctx.axioms),
                    returns=[],
                    obligations=[],
                    float_obligations=[],
                    hints=hints,
                    unsupported=[(ReasonCode.UNSUPPORTED_CONSTRUCT, msg, loc, sugg)],
                )
            param_syms[pkey] = sv
            req_env[raw_name] = sv

    pkinds = {
        pkey: container_kinds_in_type(sv.typ)
        for pkey, sv in param_syms.items()
        if container_kinds_in_type(sv.typ)
    }

    ctx.caller = fn
    ctx.module = mod
    ctx.filename = fn.filename
    ctx.rename_suffix = suffix
    if norm_ws is not None:
        ctx.workspace_funcs = norm_ws
    ctx.param_container_kinds = MappingProxyType(pkinds)
    ctx.require_callee_no_raise = require_callee_no_raise

    try:
        # Encode value-level @requires preconditions using unsuffixed lambda parameter names;
        # shape-dimension @requires predicates are verified by the shape backend.
        raw_args = list(fn.iter_arg_nodes())
        all_param_names = frozenset(
            name for a in raw_args for name in (a.arg, f"{a.arg}{suffix}")
        )
        sym_dims = extract_shape_dim_names(fn, mod, cfg=active_cfg)
        req_clauses: list[Any] = []
        cur_req_path: Any = z3.BoolVal(True)
        for req in fn.get_guarantees(GuaranteeKind.REQUIRES):
            if is_shape_dim_requires(req, all_param_names, sym_dims):
                continue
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
            pb = encode_lambda_predicate(req.predicate_ast, req_env, ctx, cur_req_path)
            if pb is not None:
                req_clauses.append(pb)
                cur_req_path = conjoin(cur_req_path, pb)

        pre = z3.And(*req_clauses) if req_clauses else z3.BoolVal(True)
        runner = _SymRunner(
            fn=fn,
            mod=mod,
            stubs=stubs,
            ctx=ctx,
            global_pre=pre,
            mode=mode,
            bmc_depth=bmc_depth,
            timeout_ms=timeout_ms,
            hints=hints,
            cfg=active_cfg,
            cfgs=cfgs,
            max_paths=max_paths,
        )
        init_state = _PathState(
            path_cond=pre, env=dict(param_syms), branch_path=(fn.qualname,)
        )
        runner.exec_cfg(active_cfg, [init_state])
    finally:
        ctx.caller = prev_caller
        ctx.module = prev_mod
        ctx.filename = prev_file
        ctx.rename_suffix = prev_suffix
        ctx.workspace_funcs = prev_ws
        ctx.param_container_kinds = prev_pkinds
        ctx.require_callee_no_raise = prev_req_nr

    run_obs = list(ctx.obligations[obs_start:])
    run_fps = list(ctx.float_obligations[fp_start:])
    run_flags = list(ctx.may_raise_flags[flags_start:])
    run_abs = list(ctx.abstract_sources[abs_start:])
    run_unsup = list(ctx.unsupported[unsup_start:])
    for code, msg, loc, sugg in run_unsup:
        hints.append(Hint(code=code, message=msg, location=loc, suggestion=sugg))
    deduped = _dedupe_hints(hints)
    run_raises = [ob for ob in run_obs if ob.reason_code is ReasonCode.UNHANDLED_RAISE]

    return ExecutionSummary(
        param_syms=param_syms,
        precondition=pre,
        axioms=list(ctx.axioms),
        returns=runner.returns,
        obligations=run_obs,
        float_obligations=run_fps,
        hints=deduped,
        loop_used_induction=runner.used_induction,
        bmc_truncated=runner.bmc_truncated,
        raises=run_raises,
        may_raise_flags=run_flags,
        abstract_sources=run_abs,
        unsupported=run_unsup,
    )


def check_requires_consistency(
    fn: ParsedFunction,
    mod: ParsedModule,
    stubs: StubRegistry,
    *,
    timeout_ms: int = 5_000,
    cfg: SSACFG | None = None,
) -> RequiresConsistencyResult:
    """Check whether all ``@requires`` preconditions on ``fn`` are jointly satisfiable."""
    req_specs = fn.get_guarantees(GuaranteeKind.REQUIRES)
    if not req_specs:
        return RequiresConsistencyResult(status=RequiresStatus.SAT)
    z3 = require_z3()
    if mod.scope is None:
        h = Hint(
            code=ReasonCode.SYNTAX_ERROR,
            message=f"Module scope is unavailable for `{fn.qualname}`.",
            location=fn.location,
            suggestion="Fix module syntax errors before checking `@requires`.",
        )
        return RequiresConsistencyResult(
            status=RequiresStatus.UNSUPPORTED,
            reason_code=ReasonCode.SYNTAX_ERROR,
            detail=h.message,
            hints=(h,),
        )

    active_cfg = cfg if cfg is not None else lower_to_ssa(fn, mod)
    suffix = active_cfg.rename_suffix
    recv_raw = _receiver_param_name(fn)
    raw_args = list(fn.iter_arg_nodes())
    all_param_names = frozenset(
        name for a in raw_args for name in (a.arg, f"{a.arg}{suffix}")
    )
    sym_dims = extract_shape_dim_names(fn, mod, cfg=active_cfg)

    dim_reqs: list[ParsedGuarantee] = []
    val_reqs: list[ParsedGuarantee] = []
    for req in req_specs:
        if is_shape_dim_requires(req, all_param_names, sym_dims):
            dim_reqs.append(req)
        else:
            val_reqs.append(req)

    if dim_reqs:
        dim_clauses, dim_hints = encode_shape_dim_requires_z3(dim_reqs, sym_dims)
        if dim_hints:
            first = dim_hints[0]
            return RequiresConsistencyResult(
                status=RequiresStatus.UNSUPPORTED,
                reason_code=first.code,
                detail=first.message,
                hints=tuple(dim_hints),
            )
        dim_solver = make_solver(timeout_ms)
        for c in dim_clauses:
            dim_solver.add(c)
        dim_verdict, dim_rc, dim_msg = safe_solver_check(dim_solver, z3)
        if dim_verdict == z3.unsat:
            return RequiresConsistencyResult(
                status=RequiresStatus.UNSAT,
                reason_code=ReasonCode.INVALID_SPEC,
                detail=(
                    f"Shape-dimension preconditions (@requires) on `{fn.qualname}` are unsatisfiable; "
                    "postcondition proofs hold vacuously."
                ),
            )
        if dim_verdict == z3.unknown:
            rc = dim_rc or ReasonCode.SOLVER_UNKNOWN
            status = (
                RequiresStatus.TIMEOUT
                if rc is ReasonCode.SOLVER_TIMEOUT
                else RequiresStatus.UNKNOWN
            )
            return RequiresConsistencyResult(
                status=status,
                reason_code=rc,
                detail=dim_msg,
                hints=(
                    Hint(
                        code=rc,
                        message=dim_msg,
                        location=dim_reqs[0].location,
                        suggestion="Increase `--timeout-ms` or simplify the shape-dimension `@requires` predicate.",
                    ),
                ),
            )
        if not val_reqs:
            return RequiresConsistencyResult(status=RequiresStatus.SAT)

    ctx = EncodeContext(filename=fn.filename, module=mod, stubs=stubs, caller=fn)

    needed_params: set[str] = set()
    for req in val_reqs:
        if req.predicate_ast is None:
            h = Hint(
                code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                message="Non-lambda @requires predicate cannot be checked for satisfiability.",
                location=req.location,
                suggestion="Write @requires using an inline lambda.",
            )
            return RequiresConsistencyResult(
                status=RequiresStatus.UNSUPPORTED,
                reason_code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                detail=h.message,
                hints=(h,),
            )
        lam = req.predicate_ast
        for a in (*lam.args.posonlyargs, *lam.args.args, *lam.args.kwonlyargs):
            needed_params.add(a.arg)
        needed_params.update(collect_free_reads(lam.body))

    params: dict[str, SymVal] = {}
    for pkey, pt in active_cfg.param_types.items():
        raw_name = pkey[: -len(suffix)] if suffix and pkey.endswith(suffix) else pkey
        if raw_name == recv_raw:
            continue
        sv = ctx.fresh_sym(raw_name, pt)
        if sv is None:
            if raw_name in needed_params:
                h = Hint(
                    code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                    message=f"Parameter `{raw_name}: {format_static_type(pt)}` referenced by @requires has no Z3 encoding.",
                    location=fn.location,
                    suggestion="Restrict @requires predicates to SMT-encodable parameter types.",
                )
                return RequiresConsistencyResult(
                    status=RequiresStatus.UNSUPPORTED,
                    reason_code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                    detail=h.message,
                    hints=(h,),
                )
            continue
        params[raw_name] = sv

    clauses: list[Any] = []
    cur_req_path: Any = z3.BoolVal(True)
    for req in val_reqs:
        assert req.predicate_ast is not None
        pb = encode_lambda_predicate(req.predicate_ast, params, ctx, cur_req_path)
        if pb is None:
            hint_objs = tuple(Hint(c, m, l, s) for c, m, l, s in ctx.unsupported)
            rc = hint_objs[0].code if hint_objs else ReasonCode.UNSUPPORTED_CONSTRUCT
            detail = hint_objs[0].message if hint_objs else f"Could not encode @requires on `{fn.qualname}`."
            return RequiresConsistencyResult(
                status=RequiresStatus.UNSUPPORTED,
                reason_code=rc,
                detail=detail,
                hints=hint_objs,
            )
        clauses.append(pb)
        cur_req_path = conjoin(cur_req_path, pb)

    solver = make_solver(timeout_ms)
    for ax in ctx.axioms:
        solver.add(ax)
    for c in clauses:
        solver.add(c)
    verdict, unk_rc, unk_msg = safe_solver_check(solver, z3)
    if verdict == z3.unsat:
        return RequiresConsistencyResult(
            status=RequiresStatus.UNSAT,
            reason_code=ReasonCode.INVALID_SPEC,
            detail=(
                f"Preconditions (@requires) on `{fn.qualname}` are unsatisfiable; "
                "postcondition proofs hold vacuously."
            ),
        )
    if verdict == z3.unknown:
        rc = unk_rc or ReasonCode.SOLVER_UNKNOWN
        status = (
            RequiresStatus.TIMEOUT
            if rc is ReasonCode.SOLVER_TIMEOUT
            else RequiresStatus.UNKNOWN
        )
        return RequiresConsistencyResult(
            status=status,
            reason_code=rc,
            detail=unk_msg,
            hints=(
                Hint(
                    code=rc,
                    message=unk_msg,
                    location=val_reqs[0].location,
                    suggestion="Increase `--timeout-ms` or simplify the `@requires` predicate.",
                ),
            ),
        )
    return RequiresConsistencyResult(status=RequiresStatus.SAT)


# ---------------------------------------------------------------------------
# Definite-counterexample validation under over-approximation
# ---------------------------------------------------------------------------


class WitnessValidationStatus(str, Enum):
    """Result of checking whether a SAT counterexample is definite under abstraction."""

    DEFINITE = "definite"
    OVERAPPROXIMATED = "overapproximated"


@dataclass(frozen=True, slots=True)
class WitnessValidationResult:
    """Structured outcome from definite-counterexample validation."""

    status: WitnessValidationStatus
    hint: Hint | None = None


@dataclass(frozen=True, slots=True)
class _SummaryCheckOutcome:
    """Result of checking one symbolic summary pass for ``@returns`` or ``@no_nan_or_inf``."""

    result: CheckResult | None = None
    need_bmc: bool = False
    unknown_reason: tuple[ReasonCode, str] | None = None
    overapprox_hints: tuple[Hint, ...] = ()


def build_overapprox_hint(
    abstract_sources: Sequence[AbstractSource],
    location: SourceLocation,
    *,
    guarantee: str,
) -> Hint:
    """Build an inconclusive diagnostic hint naming the over-approximated call(s)."""
    seen: list[str] = []
    for src in abstract_sources:
        if src.label not in seen:
            seen.append(src.label)
    shown = ", ".join(f"`{lbl}`" for lbl in seen[:4])
    if len(seen) > 4:
        shown = f"{shown} (+{len(seen) - 4} more)"
    loc = (
        abstract_sources[0].location
        if abstract_sources and abstract_sources[0].location.line
        else location
    )
    return Hint(
        code=ReasonCode.UNSUPPORTED_CONSTRUCT,
        message=(
            f"Candidate counterexample for @{guarantee} depends on over-approximated "
            f"call(s) ({shown}) and cannot be confirmed as a definite violation."
        ),
        location=loc,
        suggestion=(
            "Strengthen callee `@ensures`/`@returns` contracts or rewrite using "
            "operations with exact SMT semantics."
        ),
    )


def verify_definite_obligation_violation(
    *,
    axioms: Sequence[Any],
    path_cond: Any,
    trigger_cond: Any,
    model: Any,
    param_syms: Mapping[str, SymVal],
    abstract_sources: Sequence[AbstractSource],
    timeout_ms: int,
    location: SourceLocation,
    guarantee: str,
    has_unsupported: bool = False,
    bmc_truncated: bool = False,
    disallowed_may_raise_conds: Sequence[Any] = (),
    may_raise_flags: Sequence[Any] = (),
) -> WitnessValidationResult:
    """Confirm ``path_cond ∧ trigger_cond`` (or an uncaught disallowed exception) MUST hold at ``model``'s inputs."""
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
    pin_clauses = pin_inputs_from_model(model, param_syms)
    if pin_clauses is None:
        return WitnessValidationResult(
            WitnessValidationStatus.OVERAPPROXIMATED,
            hint=build_overapprox_hint(eff_sources, location, guarantee=guarantee),
        )
    z3 = require_z3()
    if may_raise_flags:
        reach_solver = make_solver(timeout_ms)
        for ax in axioms:
            reach_solver.add(ax)
        for pc in pin_clauses:
            reach_solver.add(pc)
        reach_solver.add(path_cond)
        reach_solver.add(trigger_cond)
        for flag in may_raise_flags:
            reach_solver.add(z3.Not(flag))
        r_verdict, _, _ = safe_solver_check(reach_solver, z3)
        if r_verdict != z3.sat:
            return WitnessValidationResult(
                WitnessValidationStatus.OVERAPPROXIMATED,
                hint=build_overapprox_hint(eff_sources, location, guarantee=guarantee),
            )
    solver = make_solver(timeout_ms)
    for ax in axioms:
        solver.add(ax)
    for pc in pin_clauses:
        solver.add(pc)
    for mr_cond in disallowed_may_raise_conds:
        solver.add(z3.Not(mr_cond))
    solver.add(z3.Not(conjoin(path_cond, trigger_cond)))
    verdict, _, _ = safe_solver_check(solver, z3)
    if verdict == z3.unsat:
        return WitnessValidationResult(WitnessValidationStatus.DEFINITE)
    return WitnessValidationResult(
        WitnessValidationStatus.OVERAPPROXIMATED,
        hint=build_overapprox_hint(eff_sources, location, guarantee=guarantee),
    )


def verify_definite_return_violation(
    *,
    summary: ExecutionSummary,
    violating_ret: ReturnOutcome,
    violating_axioms: Sequence[Any],
    violating_cond: Any,
    model: Any,
    param_syms: Mapping[str, SymVal],
    abstract_sources: Sequence[AbstractSource],
    timeout_ms: int,
    location: SourceLocation,
    guarantee: str,
    build_path_satisfaction: Callable[[ReturnOutcome], tuple[Any, Sequence[Any]] | None],
    extra_unsupported: bool = False,
) -> WitnessValidationResult:
    """Confirm NO admissible interpretation of abstract calls satisfies ``guarantee`` at ``model``'s inputs."""
    if not abstract_sources and not summary.may_raise_flags:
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
    if summary.unsupported or summary.bmc_truncated or extra_unsupported:
        return WitnessValidationResult(
            WitnessValidationStatus.OVERAPPROXIMATED,
            hint=build_overapprox_hint(eff_sources, location, guarantee=guarantee),
        )
    pin_clauses = pin_inputs_from_model(model, param_syms)
    if pin_clauses is None:
        return WitnessValidationResult(
            WitnessValidationStatus.OVERAPPROXIMATED,
            hint=build_overapprox_hint(eff_sources, location, guarantee=guarantee),
        )
    z3 = require_z3()

    if summary.may_raise_flags:
        reach_solver = make_solver(timeout_ms)
        for ax in violating_axioms:
            reach_solver.add(ax)
        for pc in pin_clauses:
            reach_solver.add(pc)
        reach_solver.add(violating_ret.path_cond)
        reach_solver.add(violating_cond)
        for flag in summary.may_raise_flags:
            reach_solver.add(z3.Not(flag))
        r_verdict, _, _ = safe_solver_check(reach_solver, z3)
        if r_verdict != z3.sat:
            return WitnessValidationResult(
                WitnessValidationStatus.OVERAPPROXIMATED,
                hint=build_overapprox_hint(eff_sources, location, guarantee=guarantee),
            )

    # Confirm normal execution at pinned inputs must reach at least one return path
    # (rather than escaping via an exception on an abstract branch).
    no_ret_solver = make_solver(timeout_ms)
    for ax in summary.axioms:
        no_ret_solver.add(ax)
    for pc in pin_clauses:
        no_ret_solver.add(pc)
    no_ret_solver.add(summary.precondition)
    for r_j in summary.returns:
        no_ret_solver.add(z3.Not(r_j.path_cond))
    nr_verdict, _, _ = safe_solver_check(no_ret_solver, z3)
    if nr_verdict != z3.unsat:
        return WitnessValidationResult(
            WitnessValidationStatus.OVERAPPROXIMATED,
            hint=build_overapprox_hint(eff_sources, location, guarantee=guarantee),
        )

    for r_j in summary.returns:
        if z3.is_false(r_j.path_cond):
            continue
        sat_spec = build_path_satisfaction(r_j)
        if sat_spec is None:
            return WitnessValidationResult(
                WitnessValidationStatus.OVERAPPROXIMATED,
                hint=build_overapprox_hint(eff_sources, location, guarantee=guarantee),
            )
        post_j, axioms_j = sat_spec
        if z3.is_false(post_j):
            continue
        check_solver = make_solver(timeout_ms)
        for ax in axioms_j:
            check_solver.add(ax)
        for pc in pin_clauses:
            check_solver.add(pc)
        check_solver.add(r_j.path_cond)
        check_solver.add(post_j)
        v_j, _, _ = safe_solver_check(check_solver, z3)
        if v_j != z3.unsat:
            return WitnessValidationResult(
                WitnessValidationStatus.OVERAPPROXIMATED,
                hint=build_overapprox_hint(eff_sources, location, guarantee=guarantee),
            )

    return WitnessValidationResult(WitnessValidationStatus.DEFINITE)


# ---------------------------------------------------------------------------
# Single-run guarantee checkers
# ---------------------------------------------------------------------------


def check_ensures(
    fn: ParsedFunction,
    mod: ParsedModule,
    spec: ParsedGuarantee,
    stubs: StubRegistry,
    *,
    timeout_ms: int = 5_000,
    bmc_depth: int = 16,
    cfg: SSACFG | None = None,
    cfgs: Mapping[str, SSACFG] | None = None,
    workspace_funcs: Mapping[str, ParsedFunction | tuple[ParsedFunction, ParsedModule]] | None = None,
    max_paths: int = DEFAULT_MAX_PATHS,
) -> CheckResult:
    require_z3()
    if spec.predicate_ast is None:
        return _inconclusive(
            fn,
            "ensures",
            spec.location,
            ReasonCode.UNSUPPORTED_CONSTRUCT,
            "Non-lambda @ensures predicate cannot be encoded into Z3.",
            "Write `@ensures(lambda x, result: ...)` using an inline lambda.",
        )

    active_cfg = cfg if cfg is not None else lower_to_ssa(fn, mod)
    summary = execute_function_symbolic(
        fn,
        mod,
        stubs,
        mode="inductive",
        bmc_depth=bmc_depth,
        timeout_ms=timeout_ms,
        cfg=active_cfg,
        cfgs=cfgs,
        workspace_funcs=workspace_funcs,
        max_paths=max_paths,
        require_callee_no_raise=False,
    )
    return _check_ensures_with_bmc_fallback(
        fn, mod, spec, stubs, summary, active_cfg, cfgs, workspace_funcs, timeout_ms, bmc_depth, max_paths
    )


def _eval_ensures_param_map(summary: ExecutionSummary, suffix: str) -> dict[str, SymVal]:
    if not suffix:
        return dict(summary.param_syms)
    return {
        (k[: -len(suffix)] if k.endswith(suffix) else k): v
        for k, v in summary.param_syms.items()
    }


def _build_ensures_sat_spec(
    fn: ParsedFunction,
    mod: ParsedModule,
    spec: ParsedGuarantee,
    stubs: StubRegistry,
    summary: ExecutionSummary,
    base_env: Mapping[str, SymVal],
    ret: ReturnOutcome,
    *,
    cached_ret: ReturnOutcome,
    cached_pred: Any,
    cached_axioms: Sequence[Any],
) -> tuple[Any, Sequence[Any]] | None:
    if ret is cached_ret:
        return (cached_pred, cached_axioms)
    assert spec.predicate_ast is not None
    j_ctx = EncodeContext(
        filename=fn.filename,
        module=mod,
        stubs=stubs,
        caller=fn,
        axioms=list(summary.axioms),
    )
    j_pred = encode_lambda_predicate(
        spec.predicate_ast, {**base_env, "result": ret.val}, j_ctx, ret.path_cond
    )
    if j_pred is None or j_ctx.unsupported:
        return None
    return (j_pred, j_ctx.axioms)


def _check_ensures_with_bmc_fallback(
    fn: ParsedFunction,
    mod: ParsedModule,
    spec: ParsedGuarantee,
    stubs: StubRegistry,
    summary: ExecutionSummary,
    active_cfg: SSACFG,
    cfgs: Mapping[str, SSACFG] | None,
    workspace_funcs: Mapping[str, ParsedFunction | tuple[ParsedFunction, ParsedModule]] | None,
    timeout_ms: int,
    bmc_depth: int,
    max_paths: int,
) -> CheckResult:
    z3 = require_z3()
    assert spec.predicate_ast is not None
    need_bmc = False
    unknown_reason: tuple[ReasonCode, str] | None = None
    overapprox_hints: list[Hint] = []
    base_env = _eval_ensures_param_map(summary, active_cfg.rename_suffix)

    for ret in summary.returns:
        ctx = EncodeContext(
            filename=fn.filename,
            module=mod,
            stubs=stubs,
            caller=fn,
            axioms=list(summary.axioms),
        )
        pred = encode_lambda_predicate(
            spec.predicate_ast, {**base_env, "result": ret.val}, ctx, ret.path_cond
        )
        if pred is None:
            h = tuple(Hint(c, m, l, s) for c, m, l, s in ctx.unsupported) or tuple(summary.hints)
            return CheckResult(
                function=fn.name,
                qualname=fn.qualname,
                guarantee="ensures",
                outcome=Outcome.INCONCLUSIVE,
                proof_basis=ProofBasis.UNPROVEN_SUBSET,
                reason_code=h[0].code if h else ReasonCode.UNSUPPORTED_CONSTRUCT,
                message=f"Cannot verify @ensures: failed to encode postcondition for `{fn.qualname}`.",
                location=spec.location,
                hints=h,
            )
        solver = make_solver(timeout_ms)
        for ax in ctx.axioms:
            solver.add(ax)
        solver.add(ret.path_cond)
        solver.add(z3.Not(pred))
        verdict, unk_rc, unk_msg = safe_solver_check(solver, z3)
        if verdict == z3.sat:
            if ret.from_inductive_loop:
                need_bmc = True
            else:
                model = solver.model()
                combined_abs = [*summary.abstract_sources, *ctx.abstract_sources]
                val_res = verify_definite_return_violation(
                    summary=summary,
                    violating_ret=ret,
                    violating_axioms=ctx.axioms,
                    violating_cond=z3.Not(pred),
                    model=model,
                    param_syms=base_env,
                    abstract_sources=combined_abs,
                    timeout_ms=timeout_ms,
                    location=ret.location,
                    guarantee="ensures",
                    build_path_satisfaction=lambda r_j, _ret=ret, _pred=pred, _ax=ctx.axioms: _build_ensures_sat_spec(
                        fn, mod, spec, stubs, summary, base_env, r_j,
                        cached_ret=_ret, cached_pred=_pred, cached_axioms=_ax,
                    ),
                    extra_unsupported=bool(ctx.unsupported),
                )
                if val_res.status is WitnessValidationStatus.OVERAPPROXIMATED:
                    if val_res.hint is not None:
                        overapprox_hints.append(val_res.hint)
                    continue
                inputs = extract_inputs(model, base_env)
                rval = extract_symval(model, ret.val)
                return CheckResult(
                    function=fn.name,
                    qualname=fn.qualname,
                    guarantee="ensures",
                    outcome=Outcome.REFUTED,
                    proof_basis=ProofBasis.COUNTEREXAMPLE_SMT,
                    reason_code=ReasonCode.POSTCONDITION_FAILED,
                    message=(
                        f"Refuted @ensures: postcondition violated at line {ret.location.line} "
                        f"when {_fmt_inputs(inputs)} (returned {rval!r})."
                    ),
                    location=ret.location,
                    counterexample=Counterexample(
                        inputs=inputs, violating_value=rval, branch_path=ret.branch_path
                    ),
                )
        elif verdict == z3.unknown:
            unknown_reason = (unk_rc or ReasonCode.SOLVER_UNKNOWN, unk_msg)

    if need_bmc or _should_run_bmc(summary):
        bmc = execute_function_symbolic(
            fn,
            mod,
            stubs,
            mode="bmc",
            bmc_depth=bmc_depth,
            timeout_ms=timeout_ms,
            cfg=active_cfg,
            cfgs=cfgs,
            workspace_funcs=workspace_funcs,
            max_paths=max_paths,
            require_callee_no_raise=False,
        )
        bmc_env = _eval_ensures_param_map(bmc, active_cfg.rename_suffix)
        for ret in bmc.returns:
            ctx = EncodeContext(
                filename=fn.filename,
                module=mod,
                stubs=stubs,
                caller=fn,
                axioms=list(bmc.axioms),
            )
            pred = encode_lambda_predicate(
                spec.predicate_ast, {**bmc_env, "result": ret.val}, ctx, ret.path_cond
            )
            if pred is None:
                continue
            solver = make_solver(timeout_ms)
            for ax in ctx.axioms:
                solver.add(ax)
            solver.add(ret.path_cond)
            solver.add(z3.Not(pred))
            verdict, _, _ = safe_solver_check(solver, z3)
            if verdict == z3.sat:
                model = solver.model()
                combined_abs = [*bmc.abstract_sources, *ctx.abstract_sources]
                val_res = verify_definite_return_violation(
                    summary=bmc,
                    violating_ret=ret,
                    violating_axioms=ctx.axioms,
                    violating_cond=z3.Not(pred),
                    model=model,
                    param_syms=bmc_env,
                    abstract_sources=combined_abs,
                    timeout_ms=timeout_ms,
                    location=ret.location,
                    guarantee="ensures",
                    build_path_satisfaction=lambda r_j, _ret=ret, _pred=pred, _ax=ctx.axioms: _build_ensures_sat_spec(
                        fn, mod, spec, stubs, bmc, bmc_env, r_j,
                        cached_ret=_ret, cached_pred=_pred, cached_axioms=_ax,
                    ),
                    extra_unsupported=bool(ctx.unsupported),
                )
                if val_res.status is WitnessValidationStatus.OVERAPPROXIMATED:
                    if val_res.hint is not None:
                        overapprox_hints.append(val_res.hint)
                    continue
                inputs = extract_inputs(model, bmc_env)
                rval = extract_symval(model, ret.val)
                return CheckResult(
                    function=fn.name,
                    qualname=fn.qualname,
                    guarantee="ensures",
                    outcome=Outcome.REFUTED,
                    proof_basis=ProofBasis.COUNTEREXAMPLE_SMT,
                    reason_code=ReasonCode.POSTCONDITION_FAILED,
                    message=(
                        f"Refuted @ensures: postcondition violated at line {ret.location.line} "
                        f"when {_fmt_inputs(inputs)} (returned {rval!r})."
                    ),
                    location=ret.location,
                    counterexample=Counterexample(
                        inputs=inputs, violating_value=rval, branch_path=ret.branch_path
                    ),
                )
        if need_bmc:
            return _inconclusive_from_hints(
                fn,
                "ensures",
                spec.location,
                _dedupe_hints([*overapprox_hints, *summary.hints])
                or [
                    Hint(
                        code=ReasonCode.WEAK_INVARIANT,
                        message="Loop invariant is too weak to prove @ensures (no reachable violation found up to BMC depth).",
                        location=spec.location,
                        suggestion="Strengthen `# invariant: <bool_expr>` to relate modified variables to the postcondition.",
                    )
                ],
            )

    if overapprox_hints:
        return _inconclusive_from_hints(
            fn, "ensures", spec.location, _dedupe_hints([*overapprox_hints, *summary.hints])
        )
    if summary.hints:
        return _inconclusive_from_hints(fn, "ensures", spec.location, summary.hints)
    if unknown_reason is not None:
        return _solver_unknown_result(fn, "ensures", spec.location, unknown_reason)

    return CheckResult(
        function=fn.name,
        qualname=fn.qualname,
        guarantee="ensures",
        outcome=Outcome.VERIFIED,
        proof_basis=ProofBasis.DEDUCTIVE_SMT,
        message=f"Verified @ensures for `{fn.qualname}`.",
        location=spec.location,
    )


def _build_returns_sat_spec(
    fn: ParsedFunction,
    mod: ParsedModule,
    spec: ParsedGuarantee,
    stubs: StubRegistry,
    summary: ExecutionSummary,
    expected_t: StaticType | None,
    ret: ReturnOutcome,
) -> tuple[Any, Sequence[Any]] | None:
    """Build ``(sat_cond, axioms)`` holding when ``ret`` satisfies ``@returns``."""
    z3 = require_z3()
    actual_sv = ret.val
    actual_t = flatten_optional_type(actual_sv.typ)
    conds: list[Any] = []
    extra_axioms: list[Any] = list(summary.axioms)

    if expected_t is not None:
        exp_flat = flatten_optional_type(expected_t)
        compat = strict_types_compatible(actual_t, exp_flat)
        if (
            compat is False
            and isinstance(actual_t, OptionalType)
            and not isinstance(exp_flat, OptionalType)
            and strict_types_compatible(actual_t.inner, exp_flat) is True
        ):
            conds.append(z3.Not(actual_sv.is_none))
            actual_sv = unwrap_opt(actual_sv)
            actual_t = actual_sv.typ
        elif compat is False:
            return (z3.BoolVal(False), extra_axioms)
        elif compat is None:
            return None

    if spec.returns_bounds:
        bound_sv: SymVal | None = actual_sv
        if isinstance(actual_t, OptionalType) and isinstance(
            actual_t.inner, (IntType, FloatType)
        ):
            conds.append(z3.Not(actual_sv.is_none))
            bound_sv = unwrap_opt(actual_sv)
        elif not isinstance(actual_t, (IntType, FloatType)):
            return (z3.BoolVal(False), extra_axioms)
        if bound_sv is not None:
            bctx = EncodeContext(filename=fn.filename, module=mod, stubs=stubs, caller=fn)
            bconds = encode_returns_bounds(bound_sv, spec.returns_bounds, None, bctx)
            if bctx.unsupported:
                return None
            extra_axioms.extend(bctx.axioms)
            conds.extend(bconds)

    if spec.returns_in_set is not None:
        sctx = EncodeContext(filename=fn.filename, module=mod, stubs=stubs, caller=fn)
        sconds = encode_returns_bounds(actual_sv, {}, spec.returns_in_set, sctx)
        if sctx.unsupported:
            return None
        extra_axioms.extend(sctx.axioms)
        conds.extend(sconds)

    sat_cond = z3.And(*conds) if conds else z3.BoolVal(True)
    return (sat_cond, extra_axioms)


def _verify_returns_summary(
    fn: ParsedFunction,
    mod: ParsedModule,
    spec: ParsedGuarantee,
    stubs: StubRegistry,
    summary: ExecutionSummary,
    expected_t: StaticType | None,
    timeout_ms: int,
    suffix: str,
    *,
    allow_bmc_defer: bool,
) -> _SummaryCheckOutcome:
    """Shared verification pass over ``summary.returns`` for inductive and BMC runs."""
    z3 = require_z3()
    need_bmc = False
    unknown_reason: tuple[ReasonCode, str] | None = None
    overapprox_hints: list[Hint] = []
    param_map = _eval_ensures_param_map(summary, suffix)

    def _validate_ret(
        ret: ReturnOutcome,
        viol_axioms: Sequence[Any],
        viol_cond: Any,
        model: Any,
        extra_abs: Sequence[AbstractSource] = (),
        extra_unsup: bool = False,
    ) -> bool:
        val_res = verify_definite_return_violation(
            summary=summary,
            violating_ret=ret,
            violating_axioms=viol_axioms,
            violating_cond=viol_cond,
            model=model,
            param_syms=param_map,
            abstract_sources=[*summary.abstract_sources, *extra_abs],
            timeout_ms=timeout_ms,
            location=ret.location,
            guarantee="returns",
            build_path_satisfaction=lambda r_j: _build_returns_sat_spec(
                fn, mod, spec, stubs, summary, expected_t, r_j
            ),
            extra_unsupported=extra_unsup,
        )
        if val_res.status is WitnessValidationStatus.OVERAPPROXIMATED:
            if val_res.hint is not None:
                overapprox_hints.append(val_res.hint)
            return False
        return True

    for ret in summary.returns:
        actual_sv = ret.val
        actual_t = flatten_optional_type(actual_sv.typ)
        check_path = ret.path_cond

        # 1. Strict return type check (including flow-sensitive Optional narrowing!)
        if expected_t is not None:
            exp_flat = flatten_optional_type(expected_t)
            compat = strict_types_compatible(actual_t, exp_flat)
            if (
                compat is False
                and isinstance(actual_t, OptionalType)
                and not isinstance(exp_flat, OptionalType)
                and strict_types_compatible(actual_t.inner, exp_flat) is True
            ):
                solver = make_solver(timeout_ms)
                for ax in summary.axioms:
                    solver.add(ax)
                solver.add(check_path)
                solver.add(actual_sv.is_none)
                v, unk_rc, unk_msg = safe_solver_check(solver, z3)
                if v == z3.sat:
                    if allow_bmc_defer and ret.from_inductive_loop:
                        need_bmc = True
                    else:
                        model = solver.model()
                        if not _validate_ret(ret, summary.axioms, actual_sv.is_none, model):
                            continue
                        inputs = extract_inputs(model, param_map)
                        return _SummaryCheckOutcome(
                            result=CheckResult(
                                function=fn.name,
                                qualname=fn.qualname,
                                guarantee="returns",
                                outcome=Outcome.REFUTED,
                                proof_basis=ProofBasis.COUNTEREXAMPLE_SMT,
                                reason_code=ReasonCode.RETURN_TYPE_MISMATCH,
                                message=(
                                    f"Refuted @returns: expected `{format_static_type(exp_flat)}` "
                                    f"but returned `None` on line {ret.location.line} "
                                    f"when {_fmt_inputs(inputs)}."
                                ),
                                location=ret.location,
                                counterexample=Counterexample(
                                    inputs=inputs, violating_value=None, branch_path=ret.branch_path
                                ),
                            ),
                            need_bmc=need_bmc,
                            unknown_reason=unknown_reason,
                            overapprox_hints=tuple(overapprox_hints),
                        )
                elif v == z3.unknown:
                    unknown_reason = (unk_rc or ReasonCode.SOLVER_UNKNOWN, unk_msg)
                else:
                    # Proven non-None on this return path; narrow for subsequent bound checks.
                    actual_sv = unwrap_opt(actual_sv)
                    actual_t = actual_sv.typ
            elif compat is False:
                solver = make_solver(timeout_ms)
                for ax in summary.axioms:
                    solver.add(ax)
                solver.add(check_path)
                v, unk_rc, unk_msg = safe_solver_check(solver, z3)
                if v == z3.sat:
                    if allow_bmc_defer and ret.from_inductive_loop:
                        need_bmc = True
                    else:
                        model = solver.model()
                        if not _validate_ret(ret, summary.axioms, z3.BoolVal(True), model):
                            continue
                        inputs = extract_inputs(model, param_map)
                        rval = extract_symval(model, actual_sv)
                        return _SummaryCheckOutcome(
                            result=CheckResult(
                                function=fn.name,
                                qualname=fn.qualname,
                                guarantee="returns",
                                outcome=Outcome.REFUTED,
                                proof_basis=ProofBasis.COUNTEREXAMPLE_SMT,
                                reason_code=ReasonCode.RETURN_TYPE_MISMATCH,
                                message=(
                                    f"Refuted @returns: expected `{format_static_type(exp_flat)}` "
                                    f"but returned `{format_static_type(actual_t)}` on line "
                                    f"{ret.location.line} when {_fmt_inputs(inputs)}."
                                ),
                                location=ret.location,
                                counterexample=Counterexample(
                                    inputs=inputs, violating_value=rval, branch_path=ret.branch_path
                                ),
                            ),
                            need_bmc=need_bmc,
                            unknown_reason=unknown_reason,
                            overapprox_hints=tuple(overapprox_hints),
                        )
                elif v == z3.unknown:
                    unknown_reason = (unk_rc or ReasonCode.SOLVER_UNKNOWN, unk_msg)
            elif compat is None and allow_bmc_defer:
                summary.hints.append(
                    Hint(
                        code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                        message=(
                            f"Cannot prove return type `{format_static_type(actual_t)}` "
                            f"matches `{format_static_type(exp_flat)}`."
                        ),
                        location=ret.location,
                        suggestion="Add explicit type annotations to expressions and callees.",
                    )
                )

        # 2. Numeric bounds & `in_set` checks
        if spec.returns_bounds:
            bound_sv = actual_sv
            bound_path = check_path
            if isinstance(actual_t, OptionalType) and isinstance(
                actual_t.inner, (IntType, FloatType)
            ):
                solver = make_solver(timeout_ms)
                for ax in summary.axioms:
                    solver.add(ax)
                solver.add(check_path)
                solver.add(actual_sv.is_none)
                v, unk_rc, unk_msg = safe_solver_check(solver, z3)
                if v == z3.sat:
                    if allow_bmc_defer and ret.from_inductive_loop:
                        need_bmc = True
                    else:
                        model = solver.model()
                        if not _validate_ret(ret, summary.axioms, actual_sv.is_none, model):
                            bound_sv = unwrap_opt(actual_sv)
                            bound_path = conjoin(check_path, z3.Not(actual_sv.is_none))
                        else:
                            inputs = extract_inputs(model, param_map)
                            return _SummaryCheckOutcome(
                                result=CheckResult(
                                    function=fn.name,
                                    qualname=fn.qualname,
                                    guarantee="returns",
                                    outcome=Outcome.REFUTED,
                                    proof_basis=ProofBasis.COUNTEREXAMPLE_SMT,
                                    reason_code=ReasonCode.RETURN_TYPE_MISMATCH,
                                    message=(
                                        f"Refuted @returns: returned `None` which cannot satisfy "
                                        f"numeric bounds on line {ret.location.line}."
                                    ),
                                    location=ret.location,
                                    counterexample=Counterexample(
                                        inputs=inputs, violating_value=None, branch_path=ret.branch_path
                                    ),
                                ),
                                need_bmc=need_bmc,
                                unknown_reason=unknown_reason,
                                overapprox_hints=tuple(overapprox_hints),
                            )
                elif v == z3.unknown:
                    unknown_reason = (unk_rc or ReasonCode.SOLVER_UNKNOWN, unk_msg)
                bound_sv = unwrap_opt(actual_sv)
                bound_path = conjoin(check_path, z3.Not(actual_sv.is_none))
            elif not isinstance(actual_t, (IntType, FloatType)):
                solver = make_solver(timeout_ms)
                for ax in summary.axioms:
                    solver.add(ax)
                solver.add(check_path)
                v, unk_rc, unk_msg = safe_solver_check(solver, z3)
                if v == z3.sat:
                    if allow_bmc_defer and ret.from_inductive_loop:
                        need_bmc = True
                    else:
                        model = solver.model()
                        if _validate_ret(ret, summary.axioms, z3.BoolVal(True), model):
                            inputs = extract_inputs(model, param_map)
                            rval = extract_symval(model, actual_sv)
                            return _SummaryCheckOutcome(
                                result=CheckResult(
                                    function=fn.name,
                                    qualname=fn.qualname,
                                    guarantee="returns",
                                    outcome=Outcome.REFUTED,
                                    proof_basis=ProofBasis.COUNTEREXAMPLE_SMT,
                                    reason_code=ReasonCode.RETURN_TYPE_MISMATCH,
                                    message=(
                                        f"Refuted @returns: non-numeric return `{format_static_type(actual_t)}` "
                                        f"cannot satisfy numeric bounds on line {ret.location.line}."
                                    ),
                                    location=ret.location,
                                    counterexample=Counterexample(
                                        inputs=inputs, violating_value=rval, branch_path=ret.branch_path
                                    ),
                                ),
                                need_bmc=need_bmc,
                                unknown_reason=unknown_reason,
                                overapprox_hints=tuple(overapprox_hints),
                            )
                elif v == z3.unknown:
                    unknown_reason = (unk_rc or ReasonCode.SOLVER_UNKNOWN, unk_msg)
                bound_sv = None  # type: ignore[assignment]

            if bound_sv is not None:
                bctx = EncodeContext(filename=fn.filename, module=mod, stubs=stubs, caller=fn)
                bconds = encode_returns_bounds(bound_sv, spec.returns_bounds, None, bctx)
                if allow_bmc_defer:
                    for c, m, l, s in bctx.unsupported:
                        summary.hints.append(Hint(c, m, l, s))
                for bcond in bconds:
                    solver = make_solver(timeout_ms)
                    all_bax = (*summary.axioms, *bctx.axioms)
                    for ax in all_bax:
                        solver.add(ax)
                    solver.add(bound_path)
                    solver.add(z3.Not(bcond))
                    v, unk_rc, unk_msg = safe_solver_check(solver, z3)
                    if v == z3.sat:
                        if allow_bmc_defer and ret.from_inductive_loop:
                            need_bmc = True
                        else:
                            model = solver.model()
                            viol_c = (
                                conjoin(z3.Not(actual_sv.is_none), z3.Not(bcond))
                                if isinstance(actual_t, OptionalType)
                                else z3.Not(bcond)
                            )
                            if not _validate_ret(
                                ret,
                                all_bax,
                                viol_c,
                                model,
                                extra_abs=bctx.abstract_sources,
                                extra_unsup=bool(bctx.unsupported),
                            ):
                                continue
                            inputs = extract_inputs(model, param_map)
                            rval = extract_symval(model, bound_sv)
                            return _SummaryCheckOutcome(
                                result=CheckResult(
                                    function=fn.name,
                                    qualname=fn.qualname,
                                    guarantee="returns",
                                    outcome=Outcome.REFUTED,
                                    proof_basis=ProofBasis.COUNTEREXAMPLE_SMT,
                                    reason_code=ReasonCode.RETURN_BOUND_VIOLATED,
                                    message=(
                                        f"Refuted @returns: returned {rval!r} on line {ret.location.line} "
                                        f"violating numeric bound when {_fmt_inputs(inputs)}."
                                    ),
                                    location=ret.location,
                                    counterexample=Counterexample(
                                        inputs=inputs, violating_value=rval, branch_path=ret.branch_path
                                    ),
                                ),
                                need_bmc=need_bmc,
                                unknown_reason=unknown_reason,
                                overapprox_hints=tuple(overapprox_hints),
                            )
                    elif v == z3.unknown:
                        unknown_reason = (unk_rc or ReasonCode.SOLVER_UNKNOWN, unk_msg)

        if spec.returns_in_set is not None:
            sctx = EncodeContext(filename=fn.filename, module=mod, stubs=stubs, caller=fn)
            sconds = encode_returns_bounds(actual_sv, {}, spec.returns_in_set, sctx)
            if allow_bmc_defer:
                for c, m, l, s in sctx.unsupported:
                    summary.hints.append(Hint(c, m, l, s))
            for scond in sconds:
                solver = make_solver(timeout_ms)
                all_sax = (*summary.axioms, *sctx.axioms)
                for ax in all_sax:
                    solver.add(ax)
                solver.add(check_path)
                solver.add(z3.Not(scond))
                v, unk_rc, unk_msg = safe_solver_check(solver, z3)
                if v == z3.sat:
                    if allow_bmc_defer and ret.from_inductive_loop:
                        need_bmc = True
                    else:
                        model = solver.model()
                        if not _validate_ret(
                            ret,
                            all_sax,
                            z3.Not(scond),
                            model,
                            extra_abs=sctx.abstract_sources,
                            extra_unsup=bool(sctx.unsupported),
                        ):
                            continue
                        inputs = extract_inputs(model, param_map)
                        rval = extract_symval(model, actual_sv)
                        return _SummaryCheckOutcome(
                            result=CheckResult(
                                function=fn.name,
                                qualname=fn.qualname,
                                guarantee="returns",
                                outcome=Outcome.REFUTED,
                                proof_basis=ProofBasis.COUNTEREXAMPLE_SMT,
                                reason_code=ReasonCode.RETURN_SET_VIOLATED,
                                message=(
                                    f"Refuted @returns: returned {rval!r} on line {ret.location.line} "
                                    f"not in allowed `in_set` when {_fmt_inputs(inputs)}."
                                ),
                                location=ret.location,
                                counterexample=Counterexample(
                                    inputs=inputs, violating_value=rval, branch_path=ret.branch_path
                                ),
                            ),
                            need_bmc=need_bmc,
                            unknown_reason=unknown_reason,
                            overapprox_hints=tuple(overapprox_hints),
                        )
                elif v == z3.unknown:
                    unknown_reason = (unk_rc or ReasonCode.SOLVER_UNKNOWN, unk_msg)

    return _SummaryCheckOutcome(
        result=None,
        need_bmc=need_bmc,
        unknown_reason=unknown_reason,
        overapprox_hints=tuple(overapprox_hints),
    )


def check_returns(
    fn: ParsedFunction,
    mod: ParsedModule,
    spec: ParsedGuarantee,
    stubs: StubRegistry,
    *,
    timeout_ms: int = 5_000,
    bmc_depth: int = 16,
    cfg: SSACFG | None = None,
    cfgs: Mapping[str, SSACFG] | None = None,
    workspace_funcs: Mapping[str, ParsedFunction | tuple[ParsedFunction, ParsedModule]] | None = None,
    max_paths: int = DEFAULT_MAX_PATHS,
) -> CheckResult:
    require_z3()
    ann_scope_id: int | None = None
    if mod.scope is not None:
        fscope = mod.scope.scopes.get(id(fn.node))
        ann_scope_id = (
            fscope.parent_id
            if fscope is not None and fscope.parent_id is not None
            else mod.scope.module_scope_id
        )
    expected_t = (
        parse_type_annotation(spec.returns_type_ast, scope=mod.scope, scope_id=ann_scope_id)
        if spec.returns_type_ast is not None
        else None
    )
    active_cfg = cfg if cfg is not None else lower_to_ssa(fn, mod)
    summary = execute_function_symbolic(
        fn,
        mod,
        stubs,
        mode="inductive",
        bmc_depth=bmc_depth,
        timeout_ms=timeout_ms,
        cfg=active_cfg,
        cfgs=cfgs,
        workspace_funcs=workspace_funcs,
        max_paths=max_paths,
        require_callee_no_raise=False,
    )

    ind_out = _verify_returns_summary(
        fn,
        mod,
        spec,
        stubs,
        summary,
        expected_t,
        timeout_ms,
        active_cfg.rename_suffix,
        allow_bmc_defer=True,
    )
    if ind_out.result is not None:
        return ind_out.result
    overapprox_hints: list[Hint] = list(ind_out.overapprox_hints)

    if ind_out.need_bmc or _should_run_bmc(summary):
        bmc = execute_function_symbolic(
            fn,
            mod,
            stubs,
            mode="bmc",
            bmc_depth=bmc_depth,
            timeout_ms=timeout_ms,
            cfg=active_cfg,
            cfgs=cfgs,
            workspace_funcs=workspace_funcs,
            max_paths=max_paths,
            require_callee_no_raise=False,
        )
        bmc_out = _verify_returns_summary(
            fn,
            mod,
            spec,
            stubs,
            bmc,
            expected_t,
            timeout_ms,
            active_cfg.rename_suffix,
            allow_bmc_defer=False,
        )
        if bmc_out.result is not None:
            return bmc_out.result
        overapprox_hints.extend(bmc_out.overapprox_hints)
        if ind_out.need_bmc:
            return _inconclusive_from_hints(
                fn,
                "returns",
                spec.location,
                _dedupe_hints([*overapprox_hints, *summary.hints])
                or [
                    Hint(
                        code=ReasonCode.WEAK_INVARIANT,
                        message="Loop invariant is too weak to prove @returns bounds.",
                        location=spec.location,
                        suggestion="Strengthen `# invariant: <bool_expr>` to bound loop variables.",
                    )
                ],
            )

    if overapprox_hints:
        return _inconclusive_from_hints(
            fn, "returns", spec.location, _dedupe_hints([*overapprox_hints, *summary.hints])
        )
    if summary.hints:
        return _inconclusive_from_hints(fn, "returns", spec.location, _dedupe_hints(summary.hints))
    if ind_out.unknown_reason is not None:
        return _solver_unknown_result(fn, "returns", spec.location, ind_out.unknown_reason)

    return CheckResult(
        function=fn.name,
        qualname=fn.qualname,
        guarantee="returns",
        outcome=Outcome.VERIFIED,
        proof_basis=ProofBasis.DEDUCTIVE_SMT,
        message=f"Verified @returns for `{fn.qualname}`.",
        location=spec.location,
    )


class _ObligationVerdictKind(str, Enum):
    SAFE = "safe"
    DEFINITE_REFUTED = "definite_refuted"
    MAY_RAISE = "may_raise"
    OVERAPPROXIMATED = "overapproximated"
    INDUCTIVE_DEFER = "inductive_defer"
    UNKNOWN = "unknown"


@dataclass(frozen=True, slots=True)
class _ObligationVerdict:
    kind: _ObligationVerdictKind
    model: Any = None
    unknown_reason: tuple[ReasonCode, str] | None = None
    hint: Hint | None = None


def _may_raise_hint(ob: SafetyObligation) -> Hint:
    return Hint(
        code=ob.reason_code,
        message=(
            f"{ob.message}; cannot prove absence of `{ob.exc_type}` without "
            "allowing or catching it"
        ),
        location=ob.location,
        suggestion=(
            f"Catch `{ob.exc_type}` with `try`/`except {ob.exc_type}` or "
            f"declare `@no_raise(allowed=({ob.exc_type},))`."
        ),
    )


def _check_no_raise_obligation(
    ob: SafetyObligation,
    axioms: Sequence[Any],
    may_raise_flags: Sequence[Any],
    timeout_ms: int,
    *,
    defer_inductive: bool,
    param_syms: Mapping[str, SymVal] | None = None,
    abstract_sources: Sequence[AbstractSource] = (),
    has_unsupported: bool = False,
    bmc_truncated: bool = False,
    disallowed_may_raise_conds: Sequence[Any] = (),
) -> _ObligationVerdict:
    z3 = require_z3()
    solver = make_solver(timeout_ms)
    for ax in axioms:
        solver.add(ax)
    solver.add(ob.path_cond)
    solver.add(ob.trigger_cond)
    verdict, unk_rc, unk_msg = safe_solver_check(solver, z3)
    if verdict == z3.unsat:
        return _ObligationVerdict(_ObligationVerdictKind.SAFE)
    if verdict == z3.unknown:
        return _ObligationVerdict(
            _ObligationVerdictKind.UNKNOWN,
            unknown_reason=(unk_rc or ReasonCode.SOLVER_UNKNOWN, unk_msg),
        )
    if defer_inductive and ob.from_inductive_loop:
        return _ObligationVerdict(_ObligationVerdictKind.INDUCTIVE_DEFER)
    if ob.is_may_raise or not ob.aborts_normal_flow:
        return _ObligationVerdict(_ObligationVerdictKind.MAY_RAISE)
    chosen_model: Any
    if may_raise_flags:
        def_solver = make_solver(timeout_ms)
        for ax in axioms:
            def_solver.add(ax)
        def_solver.add(ob.path_cond)
        def_solver.add(ob.trigger_cond)
        for flag in may_raise_flags:
            def_solver.add(z3.Not(flag))
        def_verdict, def_rc, def_msg = safe_solver_check(def_solver, z3)
        if def_verdict == z3.sat:
            chosen_model = def_solver.model()
        elif def_verdict == z3.unsat:
            return _ObligationVerdict(_ObligationVerdictKind.MAY_RAISE)
        else:
            return _ObligationVerdict(
                _ObligationVerdictKind.UNKNOWN,
                unknown_reason=(def_rc or ReasonCode.SOLVER_UNKNOWN, def_msg),
            )
    else:
        chosen_model = solver.model()

    if (abstract_sources or may_raise_flags) and param_syms is not None:
        val_res = verify_definite_obligation_violation(
            axioms=axioms,
            path_cond=ob.path_cond,
            trigger_cond=ob.trigger_cond,
            model=chosen_model,
            param_syms=param_syms,
            abstract_sources=abstract_sources,
            timeout_ms=timeout_ms,
            location=ob.location,
            guarantee="no_raise",
            has_unsupported=has_unsupported,
            bmc_truncated=bmc_truncated,
            disallowed_may_raise_conds=disallowed_may_raise_conds,
            may_raise_flags=may_raise_flags,
        )
        if val_res.status is WitnessValidationStatus.OVERAPPROXIMATED:
            return _ObligationVerdict(
                _ObligationVerdictKind.OVERAPPROXIMATED,
                hint=val_res.hint,
            )

    return _ObligationVerdict(
        _ObligationVerdictKind.DEFINITE_REFUTED,
        model=chosen_model,
    )


def check_no_raise(
    fn: ParsedFunction,
    mod: ParsedModule,
    spec: ParsedGuarantee,
    stubs: StubRegistry,
    *,
    timeout_ms: int = 5_000,
    bmc_depth: int = 16,
    cfg: SSACFG | None = None,
    cfgs: Mapping[str, SSACFG] | None = None,
    workspace_funcs: Mapping[str, ParsedFunction | tuple[ParsedFunction, ParsedModule]] | None = None,
    max_paths: int = DEFAULT_MAX_PATHS,
) -> CheckResult:
    require_z3()
    allowed = spec.allowed_exceptions
    class_bases = mod.scope.class_bases if mod.scope is not None else None
    active_cfg = cfg if cfg is not None else lower_to_ssa(fn, mod)
    summary = execute_function_symbolic(
        fn,
        mod,
        stubs,
        mode="inductive",
        bmc_depth=bmc_depth,
        timeout_ms=timeout_ms,
        cfg=active_cfg,
        cfgs=cfgs,
        workspace_funcs=workspace_funcs,
        max_paths=max_paths,
    )
    param_map = _eval_ensures_param_map(summary, active_cfg.rename_suffix)

    need_bmc = False
    unknown_reason: tuple[ReasonCode, str] | None = None
    may_raise_hints: list[Hint] = []
    disallowed_may_raise = [
        conjoin(o.path_cond, o.trigger_cond)
        for o in summary.obligations
        if o.is_may_raise and not exception_is_covered(o.exc_type, allowed, class_bases=class_bases)
    ]

    for ob in summary.obligations:
        if exception_is_covered(ob.exc_type, allowed, class_bases=class_bases):
            continue
        res_v = _check_no_raise_obligation(
            ob,
            summary.axioms,
            summary.may_raise_flags,
            timeout_ms,
            defer_inductive=True,
            param_syms=param_map,
            abstract_sources=summary.abstract_sources,
            has_unsupported=bool(summary.unsupported),
            bmc_truncated=summary.bmc_truncated,
            disallowed_may_raise_conds=disallowed_may_raise,
        )
        if res_v.kind is _ObligationVerdictKind.DEFINITE_REFUTED:
            inputs = extract_inputs(res_v.model, param_map)
            return CheckResult(
                function=fn.name,
                qualname=fn.qualname,
                guarantee="no_raise",
                outcome=Outcome.REFUTED,
                proof_basis=ProofBasis.COUNTEREXAMPLE_SMT,
                reason_code=ob.reason_code,
                message=(
                    f"Refuted @no_raise: {ob.exc_type} on line {ob.location.line} "
                    f"when {_fmt_inputs(inputs)}."
                ),
                location=ob.location,
                counterexample=Counterexample(
                    inputs=inputs,
                    exception_type=ob.exc_type,
                    branch_path=ob.branch_path,
                ),
            )
        if res_v.kind is _ObligationVerdictKind.INDUCTIVE_DEFER:
            need_bmc = True
        elif res_v.kind is _ObligationVerdictKind.MAY_RAISE:
            may_raise_hints.append(_may_raise_hint(ob))
        elif res_v.kind is _ObligationVerdictKind.OVERAPPROXIMATED:
            if res_v.hint is not None:
                may_raise_hints.append(res_v.hint)
        elif res_v.kind is _ObligationVerdictKind.UNKNOWN:
            unknown_reason = res_v.unknown_reason

    if need_bmc or _should_run_bmc(summary):
        bmc = execute_function_symbolic(
            fn,
            mod,
            stubs,
            mode="bmc",
            bmc_depth=bmc_depth,
            timeout_ms=timeout_ms,
            cfg=active_cfg,
            cfgs=cfgs,
            workspace_funcs=workspace_funcs,
            max_paths=max_paths,
        )
        bmc_map = _eval_ensures_param_map(bmc, active_cfg.rename_suffix)
        bmc_may_raise_hints: list[Hint] = []
        bmc_disallowed_may_raise = [
            conjoin(o.path_cond, o.trigger_cond)
            for o in bmc.obligations
            if o.is_may_raise and not exception_is_covered(o.exc_type, allowed, class_bases=class_bases)
        ]
        for ob in bmc.obligations:
            if exception_is_covered(ob.exc_type, allowed, class_bases=class_bases):
                continue
            res_v = _check_no_raise_obligation(
                ob,
                bmc.axioms,
                bmc.may_raise_flags,
                timeout_ms,
                defer_inductive=False,
                param_syms=bmc_map,
                abstract_sources=bmc.abstract_sources,
                has_unsupported=bool(bmc.unsupported),
                bmc_truncated=bmc.bmc_truncated,
                disallowed_may_raise_conds=bmc_disallowed_may_raise,
            )
            if res_v.kind is _ObligationVerdictKind.DEFINITE_REFUTED:
                inputs = extract_inputs(res_v.model, bmc_map)
                return CheckResult(
                    function=fn.name,
                    qualname=fn.qualname,
                    guarantee="no_raise",
                    outcome=Outcome.REFUTED,
                    proof_basis=ProofBasis.COUNTEREXAMPLE_SMT,
                    reason_code=ob.reason_code,
                    message=(
                        f"Refuted @no_raise: {ob.exc_type} on line {ob.location.line} "
                        f"when {_fmt_inputs(inputs)}."
                    ),
                    location=ob.location,
                    counterexample=Counterexample(
                        inputs=inputs,
                        exception_type=ob.exc_type,
                        branch_path=ob.branch_path,
                    ),
                )
            if res_v.kind is _ObligationVerdictKind.MAY_RAISE:
                bmc_may_raise_hints.append(_may_raise_hint(ob))
            elif res_v.kind is _ObligationVerdictKind.OVERAPPROXIMATED:
                if res_v.hint is not None:
                    bmc_may_raise_hints.append(res_v.hint)
        if bmc_may_raise_hints:
            may_raise_hints.extend(bmc_may_raise_hints)
        if need_bmc:
            combined_hints = _dedupe_hints([*may_raise_hints, *summary.hints])
            return _inconclusive_from_hints(
                fn,
                "no_raise",
                spec.location,
                combined_hints
                or [
                    Hint(
                        code=ReasonCode.WEAK_INVARIANT,
                        message="Loop invariant is too weak to prove absence of exceptions (no reachable crash found up to BMC depth).",
                        location=spec.location,
                        suggestion="Strengthen `# invariant: <bool_expr>` with bounds covering indexing/division.",
                    )
                ],
            )

    if may_raise_hints:
        return _inconclusive_from_hints(
            fn,
            "no_raise",
            spec.location,
            _dedupe_hints([*may_raise_hints, *summary.hints]),
        )
    if summary.hints:
        return _inconclusive_from_hints(fn, "no_raise", spec.location, summary.hints)
    if unknown_reason is not None:
        return _solver_unknown_result(fn, "no_raise", spec.location, unknown_reason)

    return CheckResult(
        function=fn.name,
        qualname=fn.qualname,
        guarantee="no_raise",
        outcome=Outcome.VERIFIED,
        proof_basis=ProofBasis.DEDUCTIVE_SMT,
        message=f"Verified @no_raise for `{fn.qualname}`.",
        location=spec.location,
    )


def _collect_value_float_checks(
    sv: SymVal,
    path_cond: Any,
    loc: SourceLocation,
    label: str,
    branch_path: tuple[str, ...],
    from_ind: bool,
    counter: list[int],
    out: list[FloatObligation],
) -> None:
    """Recursively collect finiteness obligations across float, Optional, tuple, list, and dict values."""
    z3 = require_z3()
    typ = flatten_optional_type(sv.typ)
    if isinstance(typ, FloatType):
        out.append(
            FloatObligation(
                path_cond=path_cond,
                fp_val=sv.val,
                location=loc,
                expr_text=label,
                branch_path=branch_path,
                from_inductive_loop=from_ind,
            )
        )
    elif isinstance(typ, OptionalType):
        _collect_value_float_checks(
            unwrap_opt(sv),
            conjoin(path_cond, z3.Not(sv.is_none)),
            loc,
            label,
            branch_path,
            from_ind,
            counter,
            out,
        )
    elif isinstance(typ, TupleType) and not typ.homogeneous:
        for i, elem in enumerate(sv.tuple_elems):
            _collect_value_float_checks(
                elem, path_cond, loc, f"{label}[{i}]", branch_path, from_ind, counter, out
            )
    elif isinstance(typ, ListType) and isinstance(typ.elem, FloatType):
        counter[0] += 1
        idx = z3.Int(f"__ret_fidx_{counter[0]}")
        out.append(
            FloatObligation(
                path_cond=conjoin(path_cond, z3.And(idx >= 0, idx < sv.length)),
                fp_val=z3.Select(sv.val, idx),
                location=loc,
                expr_text=f"{label}[*]",
                branch_path=branch_path,
                from_inductive_loop=from_ind,
            )
        )
    elif isinstance(typ, DictType) and sv.has_key is not None:
        ksort = z3_sort_for_scalar(typ.key)
        if ksort is not None and isinstance(typ.val, FloatType):
            counter[0] += 1
            dk = z3.Const(f"__ret_fdk_{counter[0]}", ksort)
            out.append(
                FloatObligation(
                    path_cond=conjoin(path_cond, z3.Select(sv.has_key, dk)),
                    fp_val=z3.Select(sv.val, dk),
                    location=loc,
                    expr_text=f"{label}[*]",
                    branch_path=branch_path,
                    from_inductive_loop=from_ind,
                )
            )
        if ksort is not None and isinstance(typ.key, FloatType):
            counter[0] += 1
            dk = z3.Const(f"__ret_fdk_{counter[0]}", ksort)
            out.append(
                FloatObligation(
                    path_cond=conjoin(path_cond, z3.Select(sv.has_key, dk)),
                    fp_val=dk,
                    location=loc,
                    expr_text=f"key of {label}",
                    branch_path=branch_path,
                    from_inductive_loop=from_ind,
                )
            )


def _all_float_checks(summary: ExecutionSummary) -> list[FloatObligation]:
    checks = list(summary.float_obligations)
    counter = [0]
    for ret in summary.returns:
        _collect_value_float_checks(
            ret.val,
            ret.path_cond,
            ret.location,
            "return value",
            ret.branch_path,
            ret.from_inductive_loop,
            counter,
            checks,
        )
    return checks


def _check_float_obligations(
    fn: ParsedFunction,
    summary: ExecutionSummary,
    timeout_ms: int,
    suffix: str,
    *,
    allow_bmc_defer: bool,
) -> _SummaryCheckOutcome:
    z3 = require_z3()
    need_bmc = False
    unknown_reason: tuple[ReasonCode, str] | None = None
    overapprox_hints: list[Hint] = []
    param_map = _eval_ensures_param_map(summary, suffix)

    for fcheck in _all_float_checks(summary):
        solver = make_solver(timeout_ms)
        for ax in summary.axioms:
            solver.add(ax)
        solver.add(fcheck.path_cond)
        bad_cond = (
            fcheck.trigger_cond
            if fcheck.trigger_cond is not None
            else z3.Or(z3.fpIsNaN(fcheck.fp_val), z3.fpIsInf(fcheck.fp_val))
        )
        solver.add(bad_cond)
        verdict, unk_rc, unk_msg = safe_solver_check(solver, z3)
        if verdict == z3.sat:
            if allow_bmc_defer and fcheck.from_inductive_loop:
                need_bmc = True
            else:
                model = solver.model()
                val_res = verify_definite_obligation_violation(
                    axioms=summary.axioms,
                    path_cond=fcheck.path_cond,
                    trigger_cond=bad_cond,
                    model=model,
                    param_syms=param_map,
                    abstract_sources=summary.abstract_sources,
                    timeout_ms=timeout_ms,
                    location=fcheck.location,
                    guarantee="no_nan_or_inf",
                    has_unsupported=bool(summary.unsupported),
                    bmc_truncated=summary.bmc_truncated,
                    may_raise_flags=summary.may_raise_flags,
                )
                if val_res.status is WitnessValidationStatus.OVERAPPROXIMATED:
                    if val_res.hint is not None:
                        overapprox_hints.append(val_res.hint)
                    continue
                inputs = extract_inputs(model, param_map)
                bad = (
                    extract_symval(model, SymVal(typ=FloatType(), val=fcheck.fp_val))
                    if fcheck.fp_val is not None
                    else "NaN/Inf"
                )
                return _SummaryCheckOutcome(
                    result=CheckResult(
                        function=fn.name,
                        qualname=fn.qualname,
                        guarantee="no_nan_or_inf",
                        outcome=Outcome.REFUTED,
                        proof_basis=ProofBasis.COUNTEREXAMPLE_SMT,
                        reason_code=ReasonCode.NAN_OR_INF,
                        message=(
                            f"Refuted @no_nan_or_inf: `{fcheck.expr_text}` evaluates to {bad!r} "
                            f"on line {fcheck.location.line} when {_fmt_inputs(inputs)}."
                        ),
                        location=fcheck.location,
                        counterexample=Counterexample(
                            inputs=inputs, violating_value=bad, branch_path=fcheck.branch_path
                        ),
                    ),
                    need_bmc=need_bmc,
                    unknown_reason=unknown_reason,
                    overapprox_hints=tuple(overapprox_hints),
                )
        elif verdict == z3.unknown:
            unknown_reason = (unk_rc or ReasonCode.SOLVER_UNKNOWN, unk_msg)
    return _SummaryCheckOutcome(
        result=None,
        need_bmc=need_bmc,
        unknown_reason=unknown_reason,
        overapprox_hints=tuple(overapprox_hints),
    )


def check_no_nan_or_inf(
    fn: ParsedFunction,
    mod: ParsedModule,
    spec: ParsedGuarantee,
    stubs: StubRegistry,
    *,
    timeout_ms: int = 5_000,
    bmc_depth: int = 16,
    cfg: SSACFG | None = None,
    cfgs: Mapping[str, SSACFG] | None = None,
    workspace_funcs: Mapping[str, ParsedFunction | tuple[ParsedFunction, ParsedModule]] | None = None,
    max_paths: int = DEFAULT_MAX_PATHS,
) -> CheckResult:
    require_z3()
    active_cfg = cfg if cfg is not None else lower_to_ssa(fn, mod)
    summary = execute_function_symbolic(
        fn,
        mod,
        stubs,
        mode="inductive",
        bmc_depth=bmc_depth,
        timeout_ms=timeout_ms,
        cfg=active_cfg,
        cfgs=cfgs,
        workspace_funcs=workspace_funcs,
        max_paths=max_paths,
        require_callee_no_raise=False,
    )

    ind_out = _check_float_obligations(
        fn, summary, timeout_ms, active_cfg.rename_suffix, allow_bmc_defer=True
    )
    if ind_out.result is not None:
        return ind_out.result
    overapprox_hints: list[Hint] = list(ind_out.overapprox_hints)

    if ind_out.need_bmc or _should_run_bmc(summary):
        bmc = execute_function_symbolic(
            fn,
            mod,
            stubs,
            mode="bmc",
            bmc_depth=bmc_depth,
            timeout_ms=timeout_ms,
            cfg=active_cfg,
            cfgs=cfgs,
            workspace_funcs=workspace_funcs,
            max_paths=max_paths,
            require_callee_no_raise=False,
        )
        bmc_out = _check_float_obligations(
            fn, bmc, timeout_ms, active_cfg.rename_suffix, allow_bmc_defer=False
        )
        if bmc_out.result is not None:
            return bmc_out.result
        overapprox_hints.extend(bmc_out.overapprox_hints)
        if ind_out.need_bmc:
            return _inconclusive_from_hints(
                fn,
                "no_nan_or_inf",
                spec.location,
                _dedupe_hints([*overapprox_hints, *summary.hints])
                or [
                    Hint(
                        code=ReasonCode.WEAK_INVARIANT,
                        message="Loop invariant is too weak to prove float finiteness.",
                        location=spec.location,
                        suggestion="Strengthen `# invariant:` with finite range bounds on float loop variables.",
                    )
                ],
            )

    if overapprox_hints:
        return _inconclusive_from_hints(
            fn, "no_nan_or_inf", spec.location, _dedupe_hints([*overapprox_hints, *summary.hints])
        )
    if summary.hints:
        return _inconclusive_from_hints(fn, "no_nan_or_inf", spec.location, summary.hints)
    if ind_out.unknown_reason is not None:
        return _solver_unknown_result(fn, "no_nan_or_inf", spec.location, ind_out.unknown_reason)

    return CheckResult(
        function=fn.name,
        qualname=fn.qualname,
        guarantee="no_nan_or_inf",
        outcome=Outcome.VERIFIED,
        proof_basis=ProofBasis.DEDUCTIVE_SMT,
        message=f"Verified @no_nan_or_inf for `{fn.qualname}`.",
        location=spec.location,
    )


# ---------------------------------------------------------------------------
# Internal SSA CFG symbolic runner
# ---------------------------------------------------------------------------


_READ_ONLY_BUILTINS = frozenset(
    {
        "builtins.len",
        "builtins.sum",
        "builtins.min",
        "builtins.max",
        "builtins.all",
        "builtins.any",
        "builtins.abs",
        "builtins.bool",
        "builtins.int",
        "builtins.float",
        "builtins.str",
        "builtins.bytes",
        "builtins.list",
        "builtins.dict",
        "builtins.tuple",
        "builtins.set",
        "builtins.frozenset",
        "builtins.sorted",
        "builtins.reversed",
        "builtins.enumerate",
        "builtins.zip",
        "builtins.range",
        "builtins.isinstance",
        "builtins.type",
        "builtins.repr",
        "builtins.id",
        "builtins.hash",
    }
)


def _root_expr_name(expr: ast.expr) -> str | None:
    cur: ast.expr = expr
    while isinstance(cur, (ast.Subscript, ast.Attribute)):
        cur = cur.value
    return cur.id if isinstance(cur, ast.Name) else None


def _collect_mutated_target_roots(target: ast.expr, out: set[str]) -> None:
    if isinstance(target, (ast.Subscript, ast.Attribute)):
        root = _root_expr_name(target)
        if root is not None:
            out.add(root)
    elif isinstance(target, (ast.Tuple, ast.List)):
        for elt in target.elts:
            _collect_mutated_target_roots(elt, out)
    elif isinstance(target, ast.Starred):
        _collect_mutated_target_roots(target.value, out)


def _callee_mutated_params(
    callee: ParsedFunction,
    callee_mod: ParsedModule,
    param_names: frozenset[str],
    stubs: StubRegistry,
) -> set[str]:
    """Return parameters in ``param_names`` that may be mutated inside ``callee.node.body``."""
    mutated: set[str] = set()
    alias_edges: dict[str, set[str]] = {}
    scope_id = id(callee.node)

    def _link_alias(dst: str, src: str) -> None:
        if dst == src:
            return
        alias_edges.setdefault(dst, set()).add(src)
        alias_edges.setdefault(src, set()).add(dst)

    stack: list[ast.AST] = list(callee.node.body)
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            stack.extend(node.decorator_list)
            stack.extend(node.args.defaults)
            stack.extend(d for d in node.args.kw_defaults if d is not None)
            continue
        if isinstance(node, ast.ClassDef):
            stack.extend(node.decorator_list)
            stack.extend(node.bases)
            stack.extend(node.keywords)
            continue
        if isinstance(node, ast.Lambda):
            stack.extend(node.args.defaults)
            stack.extend(d for d in node.args.kw_defaults if d is not None)
            continue
        if isinstance(node, ast.Assign):
            rhs_root = (
                _root_expr_name(node.value)
                if isinstance(node.value, (ast.Name, ast.Subscript, ast.Attribute))
                else None
            )
            for tgt in node.targets:
                _collect_mutated_target_roots(tgt, mutated)
                if isinstance(tgt, ast.Name) and rhs_root is not None:
                    _link_alias(tgt.id, rhs_root)
        elif isinstance(node, ast.AugAssign):
            _collect_mutated_target_roots(node.target, mutated)
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            _collect_mutated_target_roots(node.target, mutated)
            if isinstance(node.target, ast.Name):
                rhs_root = _root_expr_name(node.value)
                if rhs_root is not None:
                    _link_alias(node.target.id, rhs_root)
        elif isinstance(node, ast.NamedExpr):
            rhs_root = _root_expr_name(node.value)
            if rhs_root is not None:
                _link_alias(node.target.id, rhs_root)
        elif isinstance(node, (ast.For, ast.AsyncFor)):
            _collect_mutated_target_roots(node.target, mutated)
        elif isinstance(node, ast.Delete):
            for tgt in node.targets:
                _collect_mutated_target_roots(tgt, mutated)
        elif isinstance(node, (ast.With, ast.AsyncWith)):
            for item in node.items:
                if item.optional_vars is not None:
                    _collect_mutated_target_roots(item.optional_vars, mutated)
                    if isinstance(item.optional_vars, ast.Name):
                        ctx_root = _root_expr_name(item.context_expr)
                        if ctx_root is not None:
                            _link_alias(item.optional_vars.id, ctx_root)
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Attribute) and node.func.attr in MUTATING_CONTAINER_METHODS:
                if is_unbound_container_call(node, callee_mod, scope_id):
                    if node.args:
                        r = _root_expr_name(node.args[0])
                        if r is not None:
                            mutated.add(r)
                else:
                    r = _root_expr_name(node.func.value)
                    if r is not None:
                        mutated.add(r)
            elif not isinstance(node.func, ast.Attribute):
                is_ro = False
                if callee_mod.scope is not None:
                    ref = callee_mod.scope.resolve_call(node.func, scope_id)
                    if ref.canonical in _READ_ONLY_BUILTINS:
                        is_ro = True
                    elif ref.canonical is not None:
                        stub = stubs.lookup(ref.canonical)
                        if stub is not None and (
                            stub.has(GuaranteeKind.PURE) or stub.has(GuaranteeKind.READ_ONLY)
                        ):
                            is_ro = True
                if not is_ro:
                    for arg in node.args:
                        r = _root_expr_name(arg.value if isinstance(arg, ast.Starred) else arg)
                        if r is not None:
                            mutated.add(r)
                    for kw in node.keywords:
                        r = _root_expr_name(kw.value)
                        if r is not None:
                            mutated.add(r)
        stack.extend(ast.iter_child_nodes(node))

    if mutated and alias_edges:
        work = list(mutated)
        while work:
            cur = work.pop()
            for nbr in alias_edges.get(cur, ()):
                if nbr not in mutated:
                    mutated.add(nbr)
                    work.append(nbr)
    return mutated & param_names


class _SymRunner:
    def __init__(
        self,
        *,
        fn: ParsedFunction,
        mod: ParsedModule,
        stubs: StubRegistry,
        ctx: EncodeContext,
        global_pre: Any,
        mode: str,
        bmc_depth: int,
        timeout_ms: int,
        hints: list[Hint],
        cfg: SSACFG | None = None,
        cfgs: Mapping[str, SSACFG] | None = None,
        max_paths: int = DEFAULT_MAX_PATHS,
        active_inline_ids: frozenset[int] = frozenset(),
    ) -> None:
        self.fn = fn
        self.mod = mod
        self.stubs = stubs
        self.ctx = ctx
        self.global_pre = global_pre
        self.mode = mode
        self.bmc_depth = bmc_depth
        self.timeout_ms = timeout_ms
        self.hints = hints
        self.cfg = cfg
        self.cfgs = cfgs
        self.max_paths = max(1, int(max_paths))
        self.active_inline_ids = active_inline_ids | {id(fn.node)}
        self.returns: list[ReturnOutcome] = []
        self.used_induction = False
        self.bmc_truncated = False
        self.path_limit_exceeded = False
        self.pending_try_pops: list[tuple[_PathState, int, int]] = []

    def check_path_budget(self, count: int, loc: SourceLocation) -> bool:
        if self.path_limit_exceeded:
            return False
        if count > self.max_paths:
            self.path_limit_exceeded = True
            self.hints.append(
                Hint(
                    code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                    message=(
                        f"Symbolic execution exceeded the maximum path limit "
                        f"({self.max_paths}) near line {loc.line}."
                    ),
                    location=loc,
                    suggestion="Reduce branching inside loops, add loop invariants, or factor helpers with contracts.",
                )
            )
            return False
        return True

    def _emit_finally_suppression_if_reachable(
        self, st: _PathState, kind: str, loc: SourceLocation
    ) -> None:
        if st.pending_exc is None:
            return
        z3 = require_z3()
        if z3.is_false(st.path_cond):
            return
        solver = make_solver(self.timeout_ms)
        for ax in self.ctx.axioms:
            solver.add(ax)
        solver.add(st.path_cond)
        verdict, _, _ = safe_solver_check(solver, z3)
        if verdict != z3.unsat:
            self.hints.append(
                Hint(
                    code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                    message=(
                        f"`finally` block contains `{kind}` on line {loc.line}, "
                        "silently suppressing active exceptions."
                    ),
                    location=loc,
                    suggestion="Avoid `return`/`break`/`continue` inside `finally`; handle exceptions explicitly in `except`.",
                )
            )

    def inline_private(
        self,
        callee: ParsedFunction,
        callee_mod: ParsedModule,
        bound: dict[str, SymVal],
        arg_node_map: Mapping[str, ast.expr],
        caller_env: dict[str, SymVal],
        call_node: ast.Call,
        path_cond: Any,
        branch_path: tuple[str, ...],
        record_checks: bool,
    ) -> SymVal | None:
        """Inline an unannotated private helper via its ``SSACFG`` and propagate mutations."""
        z3 = require_z3()
        loc = SourceLocation.from_node(self.fn.filename, call_node)
        if id(callee.node) in self.active_inline_ids:
            self.ctx.add_unsupported(
                ReasonCode.UNSUPPORTED_CONSTRUCT,
                f"Recursive private helper call `{callee.qualname}` cannot be inlined in SMT.",
                call_node,
                f"Annotate `{callee.qualname}` with explicit `@requires`/`@ensures`/`@returns`/`@no_raise`.",
            )
            return None
        if callee_mod.scope is None:
            self.ctx.add_unsupported(
                ReasonCode.UNSUPPORTED_CONSTRUCT,
                f"Module scope unavailable for helper `{callee.qualname}`.",
                call_node,
                "Ensure the callee module parses without errors.",
            )
            return None

        callee_cfg = _lookup_cfg(callee, callee_mod, self.cfgs)
        # Check for two callee parameters receiving aliased mutable containers when either is mutated.
        mut_params = [p for p, sv in bound.items() if is_mutable_container_type(sv.typ)]
        if len(mut_params) >= 2:
            mutated_params = _callee_mutated_params(
                callee, callee_mod, frozenset(mut_params), self.stubs
            )
            if mutated_params:
                for i, p1 in enumerate(mut_params):
                    o1 = collect_symval_origins(bound[p1])
                    k1 = _param_container_kinds_of_symval(bound[p1])
                    for p2 in mut_params[i + 1 :]:
                        if p1 not in mutated_params and p2 not in mutated_params:
                            continue
                        o2 = collect_symval_origins(bound[p2])
                        k2 = _param_container_kinds_of_symval(bound[p2])
                        if (o1 and o2 and (o1 & o2)) or (k1 and k2 and (k1 & k2)):
                            self.ctx.add_unsupported(
                                ReasonCode.ALIASING_UNSUPPORTED,
                                (
                                    f"Calling `{callee.qualname}` with potentially aliased mutable "
                                    f"parameters `{p1}` and `{p2}` while mutating container state "
                                    "is not supported in SMT."
                                ),
                                call_node,
                                "Pass disjoint container copies when calling a mutating helper.",
                            )
                            return None

        prev_caller = self.ctx.caller
        prev_mod = self.ctx.module
        prev_file = self.ctx.filename
        prev_depth = self.ctx.inline_depth
        prev_suffix = self.ctx.rename_suffix
        prev_pkinds = self.ctx.param_container_kinds
        saved_obs = len(self.ctx.obligations)
        saved_fps = len(self.ctx.float_obligations)
        saved_unsup = len(self.ctx.unsupported)
        saved_hints = len(self.hints)

        callee_pkinds = {
            p: container_kinds_in_type(sv.typ)
            for p, sv in bound.items()
            if container_kinds_in_type(sv.typ)
        }
        self.ctx.caller = callee
        self.ctx.module = callee_mod
        self.ctx.filename = callee.filename
        self.ctx.inline_depth += 1
        self.ctx.rename_suffix = callee_cfg.rename_suffix
        self.ctx.param_container_kinds = MappingProxyType(callee_pkinds)

        sub_runner = _SymRunner(
            fn=callee,
            mod=callee_mod,
            stubs=self.stubs,
            ctx=self.ctx,
            global_pre=path_cond,
            mode=self.mode,
            bmc_depth=self.bmc_depth,
            timeout_ms=self.timeout_ms,
            hints=self.hints,
            cfg=callee_cfg,
            cfgs=self.cfgs,
            max_paths=self.max_paths,
            active_inline_ids=self.active_inline_ids,
        )
        try:
            init = _PathState(
                path_cond=path_cond,
                env=dict(bound),
                branch_path=(*branch_path, callee.qualname),
                from_inductive_loop=self.ctx.from_inductive_loop,
            )
            sub_runner.exec_cfg(callee_cfg, [init])
        finally:
            self.ctx.caller = prev_caller
            self.ctx.module = prev_mod
            self.ctx.filename = prev_file
            self.ctx.inline_depth = prev_depth
            self.ctx.rename_suffix = prev_suffix
            self.ctx.param_container_kinds = prev_pkinds

        self.used_induction = self.used_induction or sub_runner.used_induction
        self.bmc_truncated = self.bmc_truncated or sub_runner.bmc_truncated
        self.path_limit_exceeded = self.path_limit_exceeded or sub_runner.path_limit_exceeded
        if sub_runner.used_induction:
            self.ctx.from_inductive_loop = True

        new_obs = self.ctx.obligations[saved_obs:]
        if not record_checks:
            del self.ctx.obligations[saved_obs:]
            del self.ctx.float_obligations[saved_fps:]
        else:
            # Map callee obligation snapshots back onto caller_env (havocing mutated args if raised mid-call).
            remapped: list[SafetyObligation] = []
            for ob in new_obs:
                c_snap = dict(caller_env)
                if ob.env_snapshot is not None:
                    for mp in mut_params:
                        arg_expr = arg_node_map.get(mp)
                        if isinstance(arg_expr, ast.Name) and arg_expr.id in c_snap and mp in ob.env_snapshot:
                            if ob.env_snapshot[mp] is not bound[mp]:
                                c_snap[arg_expr.id] = ob.env_snapshot[mp]
                remapped.append(
                    SafetyObligation(
                        exc_type=ob.exc_type,
                        reason_code=ob.reason_code,
                        path_cond=ob.path_cond,
                        trigger_cond=ob.trigger_cond,
                        location=ob.location,
                        message=ob.message,
                        branch_path=ob.branch_path,
                        from_inductive_loop=ob.from_inductive_loop,
                        env_snapshot=MappingProxyType(c_snap),
                        is_may_raise=ob.is_may_raise,
                    )
                )
            self.ctx.obligations[saved_obs:] = remapped

        if not sub_runner.returns:
            has_fatal = record_checks and any(is_fatal_obligation(o) for o in new_obs)
            has_diag = len(self.ctx.unsupported) > saved_unsup or len(self.hints) > saved_hints
            if not has_fatal and not has_diag:
                self.ctx.add_unsupported(
                    ReasonCode.UNSUPPORTED_CONSTRUCT,
                    f"Inlined helper `{callee.qualname}` produced no normal return path.",
                    call_node,
                    f"Add explicit guarantees to `{callee.qualname}`.",
                )
            return None

        # Propagate any in-place container mutations back to caller_env!
        for mp in mut_params:
            orig_sv = bound[mp]
            mutated_vals: list[tuple[Any, SymVal]] = []
            any_changed = False
            for ro in sub_runner.returns:
                if ro.end_env is not None and mp in ro.end_env:
                    end_sv = ro.end_env[mp]
                    if end_sv is not orig_sv and (
                        collect_symval_origins(end_sv) & collect_symval_origins(orig_sv)
                    ):
                        any_changed = True
                        mutated_vals.append((ro.path_cond, end_sv))
                    else:
                        mutated_vals.append((ro.path_cond, orig_sv))
                else:
                    mutated_vals.append((ro.path_cond, orig_sv))
            if not any_changed:
                continue
            arg_expr = arg_node_map.get(mp)
            if (
                not self.ctx.allow_side_effects
                or not isinstance(arg_expr, ast.Name)
                or arg_expr.id not in caller_env
            ):
                self.ctx.add_unsupported(
                    ReasonCode.UNSUPPORTED_CONSTRUCT,
                    f"Helper `{callee.qualname}` mutates argument `{mp}` in a non-trackable expression context.",
                    call_node,
                    "Pass a named local container variable in a standalone statement.",
                )
                return None
            cname = arg_expr.id
            alias_hint = check_mutation_aliasing(cname, caller_env[cname], caller_env, loc, self.ctx)
            if alias_hint is not None:
                self.ctx.add_unsupported_loc(
                    alias_hint.code, alias_hint.message, alias_hint.location, alias_hint.suggestion
                )
                return None
            merged_arg = mutated_vals[-1][1]
            for pc_i, sv_i in reversed(mutated_vals[:-1]):
                m = merge_symvals(pc_i, sv_i, merged_arg)
                if m is None:
                    self.ctx.add_unsupported(
                        ReasonCode.UNSUPPORTED_CONSTRUCT,
                        f"Helper `{callee.qualname}` changes container type of `{mp}` across branches.",
                        call_node,
                        f"Keep `{mp}` at a consistent type inside `{callee.qualname}`.",
                    )
                    return None
                merged_arg = m
            caller_env[cname] = merged_arg

        # Merge disjoint ReturnOutcome values right-to-left (never drop mismatched types silently!).
        acc = sub_runner.returns[-1].val
        for ro in reversed(sub_runner.returns[:-1]):
            merged = merge_symvals(ro.path_cond, ro.val, acc)
            if merged is None:
                self.ctx.add_unsupported(
                    ReasonCode.UNSUPPORTED_CONSTRUCT,
                    f"Private helper `{callee.qualname}` returns incompatible types across branches.",
                    call_node,
                    f"Ensure all return paths of `{callee.qualname}` share a single static type.",
                )
                return None
            acc = merged
        return acc

    def exec_cfg(self, cfg: SSACFG, init_states: list[_PathState]) -> list[_PathState]:
        """Execute ``cfg`` from ``cfg.entry_id`` to completion."""
        out, _ = self.exec_block_region(cfg, cfg.entry_id, frozenset(), init_states)
        return out

    def exec_stmts(self, stmts: list[ast.stmt], states: list[_PathState]) -> list[_PathState]:
        """Execute an AST statement slice via Stage 3 ``SSACFG`` lowering."""
        if not stmts:
            return list(states)
        base_cfg = self.cfg if self.cfg is not None else lower_to_ssa(self.fn, self.mod)
        if stmts is self.fn.node.body:
            return self.exec_cfg(base_cfg, states)
        for lp in base_cfg.loops:
            if lp.stmt.body is stmts:
                stops = {lp.header_id}
                if lp.exit_id is not None:
                    stops.add(lp.exit_id)
                if lp.orelse_entry_id is not None:
                    stops.add(lp.orelse_entry_id)
                out, _ = self.exec_block_region(
                    base_cfg,
                    lp.body_entry_id,
                    frozenset(stops),
                    states,
                    active_loop=lp,
                    skip_for_step_id=lp.node_id if lp.kind == "for" else None,
                )
                return out
        # Detached statement slice (e.g. prefix before a loop): lower cleanly inside a
        # synthetic wrapper loop so `break` and `continue` edges are faithfully preserved.
        wrap_while = ast.While(test=ast.Constant(value=True), body=list(stmts), orelse=[])
        ast.copy_location(wrap_while, stmts[0])
        synth_node = ast.FunctionDef(
            name=self.fn.name,
            args=self.fn.node.args,
            body=[wrap_while],
            decorator_list=[],
            returns=self.fn.node.returns,
        )
        ast.copy_location(synth_node, self.fn.node)
        synth_fn = ParsedFunction(
            name=self.fn.name,
            qualname=self.fn.qualname,
            module_name=self.fn.module_name,
            filename=self.fn.filename,
            node=synth_node,
            is_async=self.fn.is_async,
            is_method=self.fn.is_method,
            enclosing_class=self.fn.enclosing_class,
            is_private=self.fn.is_private,
            is_stub=self.fn.is_stub,
            guarantees=self.fn.guarantees,
            loop_annotations=self.fn.loop_annotations,
            fn_decreases=self.fn.fn_decreases,
            diagnostics=(),
            location=self.fn.location,
            is_staticmethod=self.fn.is_staticmethod,
            is_classmethod=self.fn.is_classmethod,
        )
        synth_mod = ParsedModule(
            filename=self.mod.filename,
            module_name=self.mod.module_name,
            source=self.mod.source,
            source_lines=self.mod.source_lines,
            tree=self.mod.tree,
            scope=None,
            functions=(synth_fn,),
            functions_by_id={id(synth_node): synth_fn},
            functions_by_qualname={synth_fn.qualname: synth_fn},
            diagnostics=(),
        )
        synth_cfg = lower_to_ssa(synth_fn, synth_mod)
        outer_lp = synth_cfg.loop_by_node_id(id(wrap_while))
        assert outer_lp is not None
        stops = {outer_lp.header_id}
        if outer_lp.exit_id is not None:
            stops.add(outer_lp.exit_id)
        out, _ = self.exec_block_region(
            synth_cfg,
            outer_lp.body_entry_id,
            frozenset(stops),
            states,
            active_loop=outer_lp,
        )
        return out

    def exec_block_region(
        self,
        cfg: SSACFG,
        start_bb_id: int,
        stop_bbs: frozenset[int],
        init_states: list[_PathState],
        *,
        start_instr_idx: int = 0,
        active_loop: LoopIR | None = None,
        skip_for_step_id: int | None = None,
        capture_try_id: int | None = None,
    ) -> tuple[list[_PathState], list[tuple[_PathState, int, int]]]:
        """Execute SSA basic blocks starting at ``start_bb_id`` until hitting ``stop_bbs`` or terminators."""
        z3 = require_z3()
        finished: list[_PathState] = []
        popped: list[tuple[_PathState, int, int]] = []
        # Worklist items: (bb_id, instr_idx, state, skip_for_id_once)
        work: list[tuple[int, int, _PathState, int | None]] = [
            (start_bb_id, start_instr_idx, st, skip_for_step_id)
            for st in init_states
            if st.status == "normal" and not z3.is_false(st.path_cond)
        ]
        for st in init_states:
            if st.status != "normal":
                finished.append(st)

        while work:
            if self.path_limit_exceeded:
                break
            bb_id, idx, st, cur_skip_for = work.pop(0)
            if bb_id not in cfg.blocks:
                continue
            bb = cfg.blocks[bb_id]
            if not self.check_path_budget(len(work) + len(finished) + 1, self.fn.location):
                break

            # Structured LoopIR dispatch when entering a loop header from outside.
            if idx == 0:
                lp = cfg.loop_by_header(bb_id)
                if lp is not None and (active_loop is None or lp.node_id != active_loop.node_id):
                    saved_pops_len = len(self.pending_try_pops)
                    lp_exits = exec_loop_ir(
                        self,
                        cfg,
                        lp,
                        st,
                        outer_loop=active_loop,
                        outer_stop_bbs=stop_bbs,
                        capture_try_id=capture_try_id,
                    )
                    if len(self.pending_try_pops) > saved_pops_len:
                        popped.extend(self.pending_try_pops[saved_pops_len:])
                        del self.pending_try_pops[saved_pops_len:]
                    for ex in lp_exits:
                        if ex.status == "normal":
                            if lp.exit_id is None or lp.exit_id in stop_bbs:
                                finished.append(ex)
                            else:
                                work.append((lp.exit_id, 0, ex, None))
                        else:
                            finished.append(ex)
                    continue

            cur_st = st
            i = idx
            advanced = False
            while i < len(bb.instrs):
                ins = bb.instrs[i]
                if isinstance(ins, (PhiInstr, GhostTick, GhostAlloc, GhostTaint)):
                    i += 1
                    continue

                if isinstance(ins, TryPopInstr):
                    if capture_try_id is not None and ins.try_id == capture_try_id:
                        popped.append((cur_st, bb_id, i + 1))
                        advanced = True
                        break
                    i += 1
                    continue

                if isinstance(ins, TryPushInstr):
                    tr = cfg.try_by_id(ins.try_id)
                    if tr is None:
                        self.hints.append(
                            Hint(
                                code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                                message=f"Missing TryIR metadata for try block on line {ins.location.line}.",
                                location=ins.location,
                                suggestion="Report an internal lowering defect.",
                            )
                        )
                        cur_st = _PathState(
                            cur_st.path_cond, cur_st.env, cur_st.branch_path, status="unsupported"
                        )
                        finished.append(cur_st)
                        advanced = True
                        break
                    t_states, join_bb, outer_p = exec_try_ir(
                        self,
                        cfg,
                        tr,
                        cur_st,
                        active_loop=active_loop,
                        outer_stop_bbs=stop_bbs,
                        outer_capture_try_id=capture_try_id,
                    )
                    popped.extend(outer_p)
                    for ts in t_states:
                        if ts.status == "normal":
                            if join_bb is None or join_bb in stop_bbs:
                                finished.append(ts)
                            else:
                                work.append((join_bb, 0, ts, None))
                        else:
                            finished.append(ts)
                    advanced = True
                    break

                if isinstance(ins, ForIterStepInstr):
                    if cur_skip_for is not None and ins.loop_node_id == cur_skip_for:
                        cur_skip_for = None
                        i += 1
                        continue
                    self.hints.append(
                        Hint(
                            code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                            message=f"Unexpected iterator step instruction on line {ins.location.line}.",
                            location=ins.location,
                            suggestion="Use structured `for` loops.",
                        )
                    )
                    advanced = True
                    break

                if isinstance(ins, ExceptMatchInstr):
                    i += 1
                    continue

                # Terminators
                if isinstance(ins, JumpInstr):
                    if ins.edge_kind is EdgeKind.BREAK:
                        self._emit_finally_suppression_if_reachable(cur_st, "break", ins.location)
                        if (active_loop is not None and ins.target_bb == active_loop.exit_id) or (
                            ins.target_bb in stop_bbs
                        ):
                            finished.append(
                                _PathState(
                                    cur_st.path_cond, cur_st.env, cur_st.branch_path,
                                    status="break", exc_stack=cur_st.exc_stack,
                                    pending_exc=cur_st.pending_exc,
                                    from_inductive_loop=cur_st.from_inductive_loop,
                                )
                            )
                            advanced = True
                            break
                    elif ins.edge_kind is EdgeKind.CONTINUE:
                        self._emit_finally_suppression_if_reachable(cur_st, "continue", ins.location)
                        if (active_loop is not None and ins.target_bb == active_loop.header_id) or (
                            ins.target_bb in stop_bbs
                        ):
                            finished.append(
                                _PathState(
                                    cur_st.path_cond, cur_st.env, cur_st.branch_path,
                                    status="continue", exc_stack=cur_st.exc_stack,
                                    pending_exc=cur_st.pending_exc,
                                    from_inductive_loop=cur_st.from_inductive_loop,
                                )
                            )
                            advanced = True
                            break
                    elif ins.edge_kind is EdgeKind.LOOP_BACK:
                        if active_loop is not None and ins.target_bb == active_loop.header_id:
                            finished.append(cur_st)
                            advanced = True
                            break
                    if ins.target_bb in stop_bbs:
                        finished.append(cur_st)
                    else:
                        work.append((ins.target_bb, 0, cur_st, None))
                    advanced = True
                    break

                if isinstance(ins, BranchInstr):
                    work_env = dict(cur_st.env)
                    tsv, post_pc, term_status = self._eval_stmt_expr(ins.cond, work_env, cur_st)
                    if tsv is None:
                        finished.append(
                            _PathState(post_pc, work_env, cur_st.branch_path, status=term_status)
                        )
                        advanced = True
                        break
                    tb = truthy_bool(tsv)
                    if tb is None:
                        self.ctx.add_unsupported(
                            ReasonCode.UNSUPPORTED_CONSTRUCT,
                            f"Cannot encode truthiness of branch condition `{ast.unparse(ins.cond)}`.",
                            ins.cond,
                            "Use an explicit boolean comparison in `if`.",
                        )
                        finished.append(
                            _PathState(post_pc, work_env, cur_st.branch_path, status="unsupported")
                        )
                        advanced = True
                        break
                    cond_txt = ast.unparse(ins.cond)
                    t_pc = conjoin(post_pc, tb)
                    f_pc = conjoin(post_pc, z3.Not(tb))
                    if not z3.is_false(t_pc):
                        t_st = _PathState(
                            t_pc, dict(work_env), (*cur_st.branch_path, f"if {cond_txt} [T]"),
                            exc_stack=cur_st.exc_stack, pending_exc=cur_st.pending_exc,
                            from_inductive_loop=(cur_st.from_inductive_loop or self.ctx.from_inductive_loop),
                        )
                        if ins.true_bb in stop_bbs:
                            finished.append(t_st)
                        else:
                            work.append((ins.true_bb, 0, t_st, None))
                    if not z3.is_false(f_pc):
                        f_st = _PathState(
                            f_pc, dict(work_env), (*cur_st.branch_path, f"if {cond_txt} [F]"),
                            exc_stack=cur_st.exc_stack, pending_exc=cur_st.pending_exc,
                            from_inductive_loop=(cur_st.from_inductive_loop or self.ctx.from_inductive_loop),
                        )
                        if ins.false_bb in stop_bbs:
                            finished.append(f_st)
                        else:
                            work.append((ins.false_bb, 0, f_st, None))
                    advanced = True
                    break

                if isinstance(ins, MatchCaseInstr):
                    self.hints.append(
                        Hint(
                            code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                            message=f"`match` / `case` statement on line {ins.location.line} is outside SMT encoding.",
                            location=ins.location,
                            suggestion="Rewrite structural pattern matching using `if` / `elif` / `else`.",
                        )
                    )
                    finished.append(
                        _PathState(cur_st.path_cond, cur_st.env, cur_st.branch_path, status="unsupported")
                    )
                    advanced = True
                    break

                if isinstance(ins, ReturnInstr):
                    work_env = dict(cur_st.env)
                    post_pc = cur_st.path_cond
                    if ins.value is None:
                        val = SymVal(typ=NONE_T, val=None, is_none=z3.BoolVal(True))
                    else:
                        val_opt, post_pc, term_status = self._eval_stmt_expr(ins.value, work_env, cur_st)
                        if val_opt is None:
                            finished.append(
                                _PathState(post_pc, work_env, cur_st.branch_path, status=term_status)
                            )
                            advanced = True
                            break
                        val = val_opt
                    self._emit_finally_suppression_if_reachable(cur_st, "return", ins.location)
                    if not z3.is_false(post_pc):
                        self.returns.append(
                            ReturnOutcome(
                                path_cond=post_pc,
                                val=val,
                                location=ins.location,
                                branch_path=cur_st.branch_path,
                                from_inductive_loop=(cur_st.from_inductive_loop or self.ctx.from_inductive_loop),
                                end_env=MappingProxyType(dict(work_env)),
                            )
                        )
                    finished.append(
                        _PathState(post_pc, work_env, cur_st.branch_path, status="returned")
                    )
                    advanced = True
                    break

                if isinstance(ins, RaiseInstr):
                    self._exec_raise_instr(ins, cur_st)
                    finished.append(
                        _PathState(cur_st.path_cond, cur_st.env, cur_st.branch_path, status="raised")
                    )
                    advanced = True
                    break

                # Non-terminator instruction
                next_st = self._exec_non_term(ins, cur_st)
                if next_st.status != "normal" or z3.is_false(next_st.path_cond):
                    finished.append(next_st)
                    advanced = True
                    break
                cur_st = next_st
                i += 1

            if not advanced:
                finished.append(cur_st)

        return (finished, popped)

    def _eval_stmt_expr(
        self,
        expr: ast.expr,
        work_env: dict[str, SymVal],
        st: _PathState,
        *,
        path_override: Any = None,
        allow_side_effects: bool = True,
    ) -> tuple[SymVal | None, Any, str]:
        pc = st.path_cond if path_override is None else path_override
        before_obs = len(self.ctx.obligations)
        before_unsup = len(self.ctx.unsupported)
        prev_ind = self.ctx.from_inductive_loop
        prev_se = self.ctx.allow_side_effects
        self.ctx.from_inductive_loop = st.from_inductive_loop or prev_ind
        self.ctx.allow_side_effects = allow_side_effects
        try:
            sv = encode_expr(
                expr,
                work_env,
                self.ctx,
                pc,
                branch_path=st.branch_path,
                inline_fn_cb=self.inline_private,
            )
            induced_loop = self.ctx.from_inductive_loop
        finally:
            self.ctx.from_inductive_loop = prev_ind
            self.ctx.allow_side_effects = prev_se
        if induced_loop and not st.from_inductive_loop:
            st.from_inductive_loop = True
        new_obs = self.ctx.obligations[before_obs:]
        post_pc = gate_path_after_obligations(pc, new_obs)
        if sv is None:
            has_new_unsup = len(self.ctx.unsupported) > before_unsup
            has_fatal = any(is_fatal_obligation(o) for o in new_obs)
            if has_fatal and not has_new_unsup:
                return (None, post_pc, "raised")
            return (None, post_pc, "unsupported")
        return (sv, post_pc, "normal")

    def _exec_raise_instr(self, ins: RaiseInstr, st: _PathState) -> None:
        z3 = require_z3()
        prev_ind = self.ctx.from_inductive_loop
        self.ctx.from_inductive_loop = st.from_inductive_loop or prev_ind
        try:
            if ins.is_finally_reraise and st.pending_exc is not None:
                orig = st.pending_exc
                self.ctx.record_obligation(
                    exc_type=orig.exc_type,
                    reason_code=orig.reason_code,
                    path_cond=st.path_cond,
                    trigger_cond=z3.BoolVal(True),
                    location=orig.location,
                    message=orig.message,
                    branch_path=st.branch_path,
                    env=st.env,
                    is_may_raise=orig.is_may_raise,
                )
                return

            work_env = dict(st.env)
            cur_path = st.path_cond

            if ins.exc is None:
                exc_name = st.exc_stack[-1] if st.exc_stack else "RuntimeError"
                self.ctx.record_obligation(
                    exc_type=exc_name,
                    reason_code=ReasonCode.UNHANDLED_RAISE,
                    path_cond=cur_path,
                    trigger_cond=z3.BoolVal(True),
                    location=ins.location,
                    message=f"raises {exc_name} on line {ins.location.line}",
                    branch_path=st.branch_path,
                    env=work_env,
                )
                return

            if isinstance(ins.exc, ast.Call):
                for a in ins.exc.args:
                    if isinstance(a, ast.Starred):
                        self.hints.append(
                            Hint(
                                code=ReasonCode.STAR_ARGS,
                                message=f"Starred arg in `raise` on line {ins.location.line} is unsupported.",
                                location=ins.location,
                                suggestion="Pass explicit exception arguments.",
                            )
                        )
                        return
                    sv, cur_path, _ = self._eval_stmt_expr(a, work_env, st, path_override=cur_path)
                    if sv is None:
                        return
                for kw in ins.exc.keywords:
                    if kw.arg is None:
                        self.hints.append(
                            Hint(
                                code=ReasonCode.STAR_ARGS,
                                message=f"Keyword unpacking in `raise` on line {ins.location.line} is unsupported.",
                                location=ins.location,
                                suggestion="Pass explicit exception keyword arguments.",
                            )
                        )
                        return
                    sv, cur_path, _ = self._eval_stmt_expr(kw.value, work_env, st, path_override=cur_path)
                    if sv is None:
                        return

            if ins.cause is not None:
                c_sv, cur_path, _ = self._eval_stmt_expr(
                    ins.cause, work_env, st, path_override=cur_path
                )
                if c_sv is None:
                    return

            exc_name = resolve_exception_expr(ins.exc, work_env, self.mod, self.fn)
            if exc_name is None:
                self.hints.append(
                    Hint(
                        code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                        message=f"Cannot statically resolve raised exception `{ast.unparse(ins.exc)}` on line {ins.location.line}.",
                        location=ins.location,
                        suggestion="Raise a statically named builtin or imported exception class.",
                    )
                )
                return

            self.ctx.record_obligation(
                exc_type=exc_name,
                reason_code=ReasonCode.UNHANDLED_RAISE,
                path_cond=cur_path,
                trigger_cond=z3.BoolVal(True),
                location=ins.location,
                message=f"raises {exc_name} on line {ins.location.line}",
                branch_path=st.branch_path,
                env=work_env,
            )
        finally:
            self.ctx.from_inductive_loop = prev_ind

    def _exec_non_term(self, ins: Any, st: _PathState) -> _PathState:
        z3 = require_z3()

        if isinstance(ins, ExprInstr):
            if isinstance(ins.expr, ast.Constant) and isinstance(ins.expr.value, str):
                return st
            work_env = dict(st.env)
            sv, post_pc, term_status = self._eval_stmt_expr(ins.expr, work_env, st)
            if sv is None:
                return _PathState(post_pc, work_env, st.branch_path, status=term_status)
            return _PathState(
                post_pc, work_env, st.branch_path,
                exc_stack=st.exc_stack, pending_exc=st.pending_exc,
                from_inductive_loop=st.from_inductive_loop,
            )

        if isinstance(ins, AssignInstr):
            if ins.is_ann_only or ins.expr is None:
                return st
            work_env = dict(st.env)
            rhs, post_pc, term_status = self._eval_stmt_expr(ins.expr, work_env, st)
            if rhs is None:
                return _PathState(post_pc, work_env, st.branch_path, status=term_status)
            if ins.annotation is not None:
                ann = flatten_optional_type(ins.annotation)
                inner_ann = ann.inner if isinstance(ann, OptionalType) else ann
                if isinstance(rhs.typ, EmptyListType) and isinstance(inner_ann, ListType):
                    mat = materialize_empty_list(rhs, inner_ann.elem)
                    if mat is not None:
                        rhs = mat
                elif isinstance(rhs.typ, EmptyDictType) and isinstance(inner_ann, DictType):
                    mat = materialize_empty_dict(rhs, inner_ann.key, inner_ann.val)
                    if mat is not None:
                        rhs = mat
            work_env[ins.target.name] = rhs
            return _PathState(
                post_pc, work_env, st.branch_path,
                exc_stack=st.exc_stack, pending_exc=st.pending_exc,
                from_inductive_loop=st.from_inductive_loop,
            )

        if isinstance(ins, UnpackAssignInstr):
            work_env = dict(st.env)
            rhs, post_pc, term_status = self._eval_stmt_expr(ins.expr, work_env, st)
            if rhs is None:
                return _PathState(post_pc, work_env, st.branch_path, status=term_status)
            prev_ind = self.ctx.from_inductive_loop
            self.ctx.from_inductive_loop = st.from_inductive_loop or prev_ind
            try:
                ok_pc, ok_status = self._assign_unpack_target(
                    ins.target, rhs, work_env, post_pc, st.branch_path, ins.location
                )
            finally:
                self.ctx.from_inductive_loop = prev_ind
            return _PathState(
                ok_pc, work_env, st.branch_path, status=ok_status,
                exc_stack=st.exc_stack, pending_exc=st.pending_exc,
                from_inductive_loop=st.from_inductive_loop,
            )

        if isinstance(ins, IndexSetInstr):
            work_env = dict(st.env)
            rhs, post_pc, term_status = self._eval_stmt_expr(ins.value, work_env, st)
            if rhs is None:
                return _PathState(post_pc, work_env, st.branch_path, status=term_status)
            if len(ins.index_chain) != 1 or not isinstance(ins.target_ast.value, ast.Name):
                self.hints.append(
                    Hint(
                        code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                        message=f"Chained or non-variable subscript assignment `{ast.unparse(ins.target_ast)}` is unsupported in SMT.",
                        location=ins.location,
                        suggestion="Assign into a single-level named `list` or `dict` variable.",
                    )
                )
                return _PathState(post_pc, work_env, st.branch_path, status="unsupported")
            if isinstance(ins.target_ast.slice, ast.Slice):
                self.hints.append(
                    Hint(
                        code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                        message=f"Slice assignment `{ast.unparse(ins.target_ast)}` is unsupported in SMT.",
                        location=ins.location,
                        suggestion="Assign individual indices inside a loop.",
                    )
                )
                return _PathState(post_pc, work_env, st.branch_path, status="unsupported")
            idx_sv, post_pc, idx_status = self._eval_stmt_expr(
                ins.target_ast.slice, work_env, st, path_override=post_pc
            )
            if idx_sv is None:
                return _PathState(post_pc, work_env, st.branch_path, status=idx_status)
            prev_ind = self.ctx.from_inductive_loop
            self.ctx.from_inductive_loop = st.from_inductive_loop or prev_ind
            try:
                ok_pc, ok_status = self._store_subscript_val(
                    ins.target_ast.value.id,
                    ins.target_ast,
                    ins.target_ast.slice,
                    idx_sv,
                    rhs,
                    work_env,
                    post_pc,
                    st.branch_path,
                    ins.location,
                )
            finally:
                self.ctx.from_inductive_loop = prev_ind
            return _PathState(
                ok_pc, work_env, st.branch_path, status=ok_status,
                exc_stack=st.exc_stack, pending_exc=st.pending_exc,
                from_inductive_loop=st.from_inductive_loop,
            )

        if isinstance(ins, AugAssignInstr):
            return self._exec_aug_assign(ins, st)

        if isinstance(ins, AttrSetInstr):
            work_env = dict(st.env)
            rhs, post_pc, term_status = self._eval_stmt_expr(ins.value, work_env, st)
            if rhs is None:
                return _PathState(post_pc, work_env, st.branch_path, status=term_status)
            if isinstance(ins.target_ast.value, ast.Name) and ins.target_ast.value.id in work_env:
                rsv = work_env[ins.target_ast.value.id]
                rt = flatten_optional_type(rsv.typ)
                if isinstance(rt, (NoneType, OptionalType)):
                    trig = z3.BoolVal(True) if isinstance(rt, NoneType) else rsv.is_none
                    self.ctx.record_obligation(
                        exc_type="AttributeError",
                        reason_code=ReasonCode.NONE_DEREFERENCE,
                        path_cond=post_pc,
                        trigger_cond=trig,
                        location=ins.location,
                        message=f"AttributeError assigning `{ast.unparse(ins.target_ast)}` on None",
                        branch_path=st.branch_path,
                        env=work_env,
                    )
                    if isinstance(rt, NoneType):
                        return _PathState(post_pc, work_env, st.branch_path, status="raised")
            self.hints.append(
                Hint(
                    code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                    message=f"Attribute assignment `{ast.unparse(ins.target_ast)}` is outside SMT encoding.",
                    location=ins.location,
                    suggestion="Use local variables, lists, dicts, or tuples for SMT proofs.",
                )
            )
            return _PathState(post_pc, work_env, st.branch_path, status="unsupported")

        if isinstance(ins, DeleteInstr):
            return self._exec_delete(ins, st)

        if isinstance(ins, AssertInstr):
            work_env = dict(st.env)
            tsv, cur_pc, term_status = self._eval_stmt_expr(ins.test, work_env, st)
            if tsv is None:
                return _PathState(cur_pc, work_env, st.branch_path, status=term_status)
            tb = truthy_bool(tsv)
            if tb is None:
                self.ctx.add_unsupported(
                    ReasonCode.UNSUPPORTED_CONSTRUCT,
                    f"Cannot encode truthiness of `assert` test `{ast.unparse(ins.test)}`.",
                    ins.test,
                    "Use an explicit boolean expression in `assert`.",
                )
                return _PathState(cur_pc, work_env, st.branch_path, status="unsupported")
            fail_pc = conjoin(cur_pc, z3.Not(tb))
            msg_ok_guard = z3.BoolVal(True)
            if ins.msg is not None and not z3.is_false(fail_pc):
                before_m = len(self.ctx.obligations)
                msg_sv, _, msg_status = self._eval_stmt_expr(
                    ins.msg,
                    dict(work_env),
                    st,
                    path_override=fail_pc,
                    allow_side_effects=False,
                )
                msg_obs = self.ctx.obligations[before_m:]
                for mob in msg_obs:
                    msg_ok_guard = conjoin(
                        msg_ok_guard,
                        z3.Implies(mob.path_cond, z3.Not(mob.trigger_cond)),
                    )
                if msg_sv is None and msg_status == "unsupported":
                    return _PathState(cur_pc, work_env, st.branch_path, status="unsupported")
            prev_ind = self.ctx.from_inductive_loop
            self.ctx.from_inductive_loop = st.from_inductive_loop or prev_ind
            try:
                self.ctx.record_obligation(
                    exc_type="AssertionError",
                    reason_code=ReasonCode.UNHANDLED_RAISE,
                    path_cond=cur_pc,
                    trigger_cond=conjoin(z3.Not(tb), msg_ok_guard),
                    location=ins.location,
                    message=f"AssertionError on line {ins.location.line}",
                    branch_path=st.branch_path,
                    env=work_env,
                )
            finally:
                self.ctx.from_inductive_loop = prev_ind
            return _PathState(
                conjoin(cur_pc, tb),
                work_env,
                st.branch_path,
                exc_stack=st.exc_stack,
                pending_exc=st.pending_exc,
                from_inductive_loop=st.from_inductive_loop,
            )

        if isinstance(ins, WithEnterInstr):
            work_env = dict(st.env)
            self._eval_stmt_expr(ins.context_expr, work_env, st, allow_side_effects=False)
            self.hints.append(
                Hint(
                    code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                    message=f"Context manager (`{'async with' if ins.is_async else 'with'}`) on line {ins.location.line} is outside SMT encoding.",
                    location=ins.location,
                    suggestion="Extract pure computation out of the `with` block into an annotated helper.",
                )
            )
            return _PathState(st.path_cond, work_env, st.branch_path, status="unsupported")

        if isinstance(ins, WithExitInstr):
            self.hints.append(
                Hint(
                    code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                    message=f"Context manager exit on line {ins.location.line} is outside SMT encoding.",
                    location=ins.location,
                    suggestion="Extract pure computation out of the `with` block.",
                )
            )
            return _PathState(st.path_cond, st.env, st.branch_path, status="unsupported")

        if isinstance(ins, (ImportInstr, FuncOrClassDefInstr, ScopeDeclInstr)):
            self.hints.append(
                Hint(
                    code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                    message=f"Statement `{type(ins).__name__}` on line {ins.location.line} is outside SMT encoding.",
                    location=ins.location,
                    suggestion="Move imports and nested definitions to module scope and avoid global/nonlocal state.",
                )
            )
            return _PathState(st.path_cond, st.env, st.branch_path, status="unsupported")

        if isinstance(ins, UnsupportedStmtInstr):
            self.hints.append(
                Hint(
                    code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                    message=ins.reason,
                    location=ins.location,
                    suggestion="Simplify control flow to if/else, while/for, try/except, and typed assignments.",
                )
            )
            return _PathState(st.path_cond, st.env, st.branch_path, status="unsupported")

        self.hints.append(
            Hint(
                code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                message=f"Instruction `{type(ins).__name__}` is outside SMT encoding.",
                location=self.fn.location,
                suggestion="Simplify the function body into the verified Python subset.",
            )
        )
        return _PathState(st.path_cond, st.env, st.branch_path, status="unsupported")

    def _exec_aug_assign(self, ins: AugAssignInstr, st: _PathState) -> _PathState:
        z3 = require_z3()
        work_env = dict(st.env)
        tgt = ins.target_ast
        loc = ins.location

        if isinstance(tgt, ast.Name):
            cur = work_env.get(tgt.id)
            if cur is None:
                self.hints.append(
                    Hint(
                        code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                        message=f"Augmented assignment to unbound variable `{tgt.id}` on line {loc.line}.",
                        location=loc,
                        suggestion=f"Initialize `{tgt.id}` before using augmented assignment.",
                    )
                )
                return _PathState(st.path_cond, work_env, st.branch_path, status="unsupported")
            rsv, cur_pc, r_status = self._eval_stmt_expr(ins.value, work_env, st)
            if rsv is None:
                return _PathState(cur_pc, work_env, st.branch_path, status=r_status)
            ct = flatten_optional_type(cur.typ)
            # In Python, `list += other` mutates in place (equivalent to `list.extend(other)`).
            if isinstance(ins.op, ast.Add) and isinstance(ct, (ListType, EmptyListType)):
                ah = check_mutation_aliasing(tgt.id, cur, work_env, loc, self.ctx)
                if ah is not None:
                    self.hints.append(ah)
                    return _PathState(cur_pc, work_env, st.branch_path, status="unsupported")
                if isinstance(rsv.typ, EmptyListType):
                    return _PathState(
                        cur_pc, work_env, st.branch_path,
                        exc_stack=st.exc_stack, pending_exc=st.pending_exc,
                        from_inductive_loop=st.from_inductive_loop,
                    )
                if isinstance(rsv.typ, ListType):
                    base_c = cur
                    if isinstance(base_c.typ, EmptyListType):
                        mat = materialize_empty_list(base_c, rsv.typ.elem)
                        if mat is None:
                            return _PathState(cur_pc, work_env, st.branch_path, status="unsupported")
                        base_c = mat
                    assert isinstance(base_c.typ, ListType)
                    if rsv.typ.elem != base_c.typ.elem:
                        self.hints.append(
                            Hint(
                                code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                                message=f"Element type mismatch in `{tgt.id} += ...` on line {loc.line}.",
                                location=loc,
                                suggestion="Concatenate only lists of identical element types.",
                            )
                        )
                        return _PathState(cur_pc, work_env, st.branch_path, status="unsupported")
                    esort = z3_sort_for_scalar(base_c.typ.elem)
                    fresh_arr = z3.Array(self.ctx.fresh_name("iadd"), z3.IntSort(), esort)
                    self.ctx.record_abstract_source(
                        "list.__iadd__",
                        loc,
                        "list += other replaces backing elements with an unconstrained array",
                    )
                    work_env[tgt.id] = SymVal(
                        typ=base_c.typ,
                        val=fresh_arr,
                        length=base_c.length + rsv.length,
                        alias_origins=base_c.alias_origins,
                    )
                    return _PathState(
                        cur_pc, work_env, st.branch_path,
                        exc_stack=st.exc_stack, pending_exc=st.pending_exc,
                        from_inductive_loop=st.from_inductive_loop,
                    )
            prev_ind = self.ctx.from_inductive_loop
            self.ctx.from_inductive_loop = st.from_inductive_loop or prev_ind
            before_obs = len(self.ctx.obligations)
            before_unsup = len(self.ctx.unsupported)
            try:
                res = encode_binop_vals(
                    ins.op, cur, rsv, tgt, tgt, ins.value, work_env, self.ctx, cur_pc, st.branch_path, True
                )
            finally:
                self.ctx.from_inductive_loop = prev_ind
            new_obs = self.ctx.obligations[before_obs:]
            post_pc = gate_path_after_obligations(cur_pc, new_obs)
            if res is None:
                is_f = any(is_fatal_obligation(o) for o in new_obs) and len(self.ctx.unsupported) == before_unsup
                return _PathState(post_pc, work_env, st.branch_path, status="raised" if is_f else "unsupported")
            work_env[tgt.id] = res
            return _PathState(
                post_pc, work_env, st.branch_path,
                exc_stack=st.exc_stack, pending_exc=st.pending_exc,
                from_inductive_loop=st.from_inductive_loop,
            )

        if isinstance(tgt, ast.Subscript) and isinstance(tgt.value, ast.Name):
            if isinstance(tgt.slice, ast.Slice):
                self.hints.append(
                    Hint(
                        code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                        message=f"Slice augmented assignment on line {loc.line} is unsupported in SMT.",
                        location=loc,
                        suggestion="Update individual elements explicitly.",
                    )
                )
                return _PathState(st.path_cond, work_env, st.branch_path, status="unsupported")
            cname = tgt.value.id
            cur = work_env.get(cname)
            if cur is None:
                self.hints.append(
                    Hint(
                        code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                        message=f"Augmented assignment on unbound container `{cname}` on line {loc.line}.",
                        location=loc,
                        suggestion=f"Initialize `{cname}` before mutating it.",
                    )
                )
                return _PathState(st.path_cond, work_env, st.branch_path, status="unsupported")
            # Evaluate slice expression strictly ONCE and reuse `idx_sv` for read and store!
            idx_sv, cur_pc, idx_status = self._eval_stmt_expr(tgt.slice, work_env, st)
            if idx_sv is None:
                return _PathState(cur_pc, work_env, st.branch_path, status=idx_status)
            ct = flatten_optional_type(cur.typ)
            prev_ind = self.ctx.from_inductive_loop
            self.ctx.from_inductive_loop = st.from_inductive_loop or prev_ind
            try:
                if isinstance(ct, NoneType):
                    self.ctx.record_obligation(
                        exc_type="TypeError",
                        reason_code=ReasonCode.NONE_DEREFERENCE,
                        path_cond=cur_pc,
                        trigger_cond=z3.BoolVal(True),
                        location=loc,
                        message=f"TypeError: None is not subscriptable on line {loc.line}",
                        branch_path=st.branch_path,
                        env=work_env,
                    )
                    return _PathState(cur_pc, work_env, st.branch_path, status="raised")
                read_base = cur
                if isinstance(ct, OptionalType):
                    self.ctx.record_obligation(
                        exc_type="TypeError",
                        reason_code=ReasonCode.NONE_DEREFERENCE,
                        path_cond=cur_pc,
                        trigger_cond=cur.is_none,
                        location=loc,
                        message=f"TypeError: container `{cname}` may be None on line {loc.line}",
                        branch_path=st.branch_path,
                        env=work_env,
                    )
                    cur_pc = conjoin(cur_pc, z3.Not(cur.is_none))
                    read_base = unwrap_opt(cur)
                before_rd = len(self.ctx.obligations)
                before_ru = len(self.ctx.unsupported)
                old_sv = read_subscript_vals(
                    read_base, idx_sv, tgt, tgt.slice, work_env, self.ctx, cur_pc, st.branch_path, True
                )
                rd_obs = self.ctx.obligations[before_rd:]
                cur_pc = gate_path_after_obligations(cur_pc, rd_obs)
                if old_sv is None:
                    is_f = any(is_fatal_obligation(o) for o in rd_obs) and len(self.ctx.unsupported) == before_ru
                    return _PathState(cur_pc, work_env, st.branch_path, status="raised" if is_f else "unsupported")
            finally:
                self.ctx.from_inductive_loop = prev_ind

            rsv, cur_pc, r_status = self._eval_stmt_expr(ins.value, work_env, st, path_override=cur_pc)
            if rsv is None:
                return _PathState(cur_pc, work_env, st.branch_path, status=r_status)

            self.ctx.from_inductive_loop = st.from_inductive_loop or prev_ind
            try:
                before_op = len(self.ctx.obligations)
                before_ou = len(self.ctx.unsupported)
                new_val = encode_binop_vals(
                    ins.op, old_sv, rsv, tgt, tgt, ins.value, work_env, self.ctx, cur_pc, st.branch_path, True
                )
                op_obs = self.ctx.obligations[before_op:]
                cur_pc = gate_path_after_obligations(cur_pc, op_obs)
                if new_val is None:
                    is_f = any(is_fatal_obligation(o) for o in op_obs) and len(self.ctx.unsupported) == before_ou
                    return _PathState(cur_pc, work_env, st.branch_path, status="raised" if is_f else "unsupported")
                ok_pc, ok_status = self._store_subscript_val(
                    cname,
                    tgt,
                    tgt.slice,
                    idx_sv,
                    new_val,
                    work_env,
                    cur_pc,
                    st.branch_path,
                    loc,
                    check_bounds=(work_env.get(cname) is not cur),
                )
            finally:
                self.ctx.from_inductive_loop = prev_ind
            return _PathState(
                ok_pc, work_env, st.branch_path, status=ok_status,
                exc_stack=st.exc_stack, pending_exc=st.pending_exc,
                from_inductive_loop=st.from_inductive_loop,
            )

        self.hints.append(
            Hint(
                code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                message=f"Augmented assignment target `{ast.unparse(tgt)}` on line {loc.line} is unsupported in SMT.",
                location=loc,
                suggestion="Use a local variable or single-level list/dict subscript target.",
            )
        )
        return _PathState(st.path_cond, work_env, st.branch_path, status="unsupported")

    def _exec_delete(self, ins: DeleteInstr, st: _PathState) -> _PathState:
        z3 = require_z3()
        work_env = dict(st.env)
        cur_pc = st.path_cond
        loc = ins.location
        prev_ind = self.ctx.from_inductive_loop
        self.ctx.from_inductive_loop = st.from_inductive_loop or prev_ind
        try:
            for tgt in ins.targets:
                if isinstance(tgt, ast.Name):
                    if tgt.id not in work_env:
                        self.ctx.record_obligation(
                            exc_type="UnboundLocalError",
                            reason_code=ReasonCode.UNHANDLED_RAISE,
                            path_cond=cur_pc,
                            trigger_cond=z3.BoolVal(True),
                            location=loc,
                            message=f"UnboundLocalError: cannot delete unbound local `{tgt.id}`",
                            branch_path=st.branch_path,
                            env=work_env,
                        )
                        return _PathState(cur_pc, work_env, st.branch_path, status="raised")
                    work_env.pop(tgt.id, None)
                    continue
                if isinstance(tgt, ast.Subscript) and isinstance(tgt.value, ast.Name) and not isinstance(tgt.slice, ast.Slice):
                    cname = tgt.value.id
                    cur = work_env.get(cname)
                    if cur is None:
                        self.hints.append(
                            Hint(
                                code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                                message=f"Cannot delete element of unbound container `{cname}` on line {loc.line}.",
                                location=loc,
                                suggestion=f"Ensure `{cname}` is a typed local or parameter.",
                            )
                        )
                        return _PathState(cur_pc, work_env, st.branch_path, status="unsupported")
                    idx_sv, cur_pc, idx_status = self._eval_stmt_expr(
                        tgt.slice, work_env, st, path_override=cur_pc
                    )
                    if idx_sv is None:
                        return _PathState(cur_pc, work_env, st.branch_path, status=idx_status)
                    ah = check_mutation_aliasing(cname, cur, work_env, loc, self.ctx)
                    if ah is not None:
                        self.hints.append(ah)
                        return _PathState(cur_pc, work_env, st.branch_path, status="unsupported")
                    ct = flatten_optional_type(cur.typ)
                    if isinstance(ct, (ListType, EmptyListType)) and isinstance(idx_sv.typ, BoolType):
                        idx_sv = SymVal(typ=INT_T, val=z3.If(idx_sv.val, z3.IntVal(1), z3.IntVal(0)))
                    if isinstance(ct, (StrType, TupleType, IntType, FloatType, BoolType, NoneType)):
                        self.ctx.record_obligation(
                            exc_type="TypeError",
                            reason_code=(
                                ReasonCode.NONE_DEREFERENCE
                                if isinstance(ct, NoneType)
                                else ReasonCode.UNHANDLED_RAISE
                            ),
                            path_cond=cur_pc,
                            trigger_cond=z3.BoolVal(True),
                            location=loc,
                            message=f"TypeError: object does not support item deletion on line {loc.line}",
                            branch_path=st.branch_path,
                            env=work_env,
                        )
                        return _PathState(cur_pc, work_env, st.branch_path, status="raised")
                    if isinstance(ct, EmptyListType) and isinstance(idx_sv.typ, IntType):
                        self.ctx.record_obligation(
                            exc_type="IndexError",
                            reason_code=ReasonCode.INDEX_OUT_OF_BOUNDS,
                            path_cond=cur_pc,
                            trigger_cond=z3.BoolVal(True),
                            location=loc,
                            message=f"IndexError deleting from empty list on line {loc.line}",
                            branch_path=st.branch_path,
                            env=work_env,
                        )
                        return _PathState(cur_pc, work_env, st.branch_path, status="raised")
                    if isinstance(ct, EmptyDictType):
                        self.ctx.record_obligation(
                            exc_type="KeyError",
                            reason_code=ReasonCode.KEY_ERROR,
                            path_cond=cur_pc,
                            trigger_cond=z3.BoolVal(True),
                            location=loc,
                            message=f"KeyError deleting from empty dict on line {loc.line}",
                            branch_path=st.branch_path,
                            env=work_env,
                        )
                        return _PathState(cur_pc, work_env, st.branch_path, status="raised")
                    if isinstance(ct, ListType) and isinstance(idx_sv.typ, IntType):
                        oob = z3.Or(idx_sv.val < -cur.length, idx_sv.val >= cur.length)
                        self.ctx.record_obligation(
                            exc_type="IndexError",
                            reason_code=ReasonCode.INDEX_OUT_OF_BOUNDS,
                            path_cond=cur_pc,
                            trigger_cond=oob,
                            location=loc,
                            message=f"IndexError deleting `{ast.unparse(tgt)}` on line {loc.line}",
                            branch_path=st.branch_path,
                            env=work_env,
                        )
                        cur_pc = conjoin(cur_pc, z3.Not(oob))
                        esort = z3_sort_for_scalar(ct.elem)
                        self.ctx.record_abstract_source(
                            "del list[i]",
                            loc,
                            "del list[i] replaces backing elements with an unconstrained array",
                        )
                        work_env[cname] = SymVal(
                            typ=ct,
                            val=z3.Array(self.ctx.fresh_name("del"), z3.IntSort(), esort),
                            length=cur.length - 1,
                            alias_origins=cur.alias_origins,
                        )
                        continue
                    if isinstance(ct, DictType) and cur.has_key is not None and idx_sv.typ == ct.key:
                        if isinstance(ct.key, FloatType) and not is_known_non_nan_fp(tgt.slice):
                            self.hints.append(
                                Hint(
                                    code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                                    message=f"Float dict key deletion `{ast.unparse(tgt)}` may involve NaN.",
                                    location=loc,
                                    suggestion="Use int, str, bool, or constant non-NaN float dict keys.",
                                )
                            )
                            return _PathState(cur_pc, work_env, st.branch_path, status="unsupported")
                        ck = canon_dict_key(ct.key, idx_sv.val)
                        had = z3.Select(cur.has_key, ck)
                        self.ctx.record_obligation(
                            exc_type="KeyError",
                            reason_code=ReasonCode.KEY_ERROR,
                            path_cond=cur_pc,
                            trigger_cond=z3.Not(had),
                            location=loc,
                            message=f"KeyError deleting `{ast.unparse(tgt)}` on line {loc.line}",
                            branch_path=st.branch_path,
                            env=work_env,
                        )
                        cur_pc = conjoin(cur_pc, had)
                        work_env[cname] = SymVal(
                            typ=ct,
                            val=cur.val,
                            has_key=z3.Store(cur.has_key, ck, z3.BoolVal(False)),
                            length=cur.length - 1,
                            alias_origins=cur.alias_origins,
                        )
                        continue
                self.hints.append(
                    Hint(
                        code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                        message=f"`del {ast.unparse(tgt)}` on line {loc.line} is unsupported in SMT.",
                        location=loc,
                        suggestion="Avoid attribute/slice deletion inside SMT-verified functions.",
                    )
                )
                return _PathState(cur_pc, work_env, st.branch_path, status="unsupported")
        finally:
            self.ctx.from_inductive_loop = prev_ind
        return _PathState(
            cur_pc, work_env, st.branch_path,
            exc_stack=st.exc_stack, pending_exc=st.pending_exc,
            from_inductive_loop=st.from_inductive_loop,
        )

    def _assign_unpack_target(
        self,
        tgt: UnpackTarget,
        rhs: SymVal,
        env: dict[str, SymVal],
        path_cond: Any,
        branch_path: tuple[str, ...],
        loc: SourceLocation,
    ) -> tuple[Any, str]:
        z3 = require_z3()
        if tgt.kind == "name" and tgt.var is not None:
            env[tgt.var.name] = rhs
            return (path_cond, "normal")

        if tgt.kind == "subscript" and isinstance(tgt.target_ast, ast.Subscript):
            sub_node = tgt.target_ast
            if not isinstance(sub_node.value, ast.Name) or isinstance(sub_node.slice, ast.Slice):
                self.hints.append(
                    Hint(
                        code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                        message=f"Unsupported subscript unpack target `{ast.unparse(sub_node)}` on line {loc.line}.",
                        location=loc,
                        suggestion="Unpack into local variables first.",
                    )
                )
                return (path_cond, "unsupported")
            before_i = len(self.ctx.obligations)
            before_u = len(self.ctx.unsupported)
            idx_sv = encode_expr(
                sub_node.slice, env, self.ctx, path_cond, branch_path=branch_path, inline_fn_cb=self.inline_private
            )
            obs_i = self.ctx.obligations[before_i:]
            cur_pc = gate_path_after_obligations(path_cond, obs_i)
            if idx_sv is None:
                is_f = any(is_fatal_obligation(o) for o in obs_i) and len(self.ctx.unsupported) == before_u
                return (cur_pc, "raised" if is_f else "unsupported")
            return self._store_subscript_val(
                sub_node.value.id, sub_node, sub_node.slice, idx_sv, rhs, env, cur_pc, branch_path, loc
            )

        if tgt.kind == "sequence":
            if any(c.kind == "starred" for c in tgt.children):
                self.hints.append(
                    Hint(
                        code=ReasonCode.DYNAMIC_UNPACK,
                        message=f"Starred unpacking assignment on line {loc.line} is unsupported in SMT.",
                        location=loc,
                        suggestion="Unpack a fixed number of elements without `*`.",
                    )
                )
                return (path_cond, "unsupported")
            rt = flatten_optional_type(rhs.typ)
            cur_pc = path_cond
            if isinstance(rt, NoneType):
                self.ctx.record_obligation(
                    exc_type="TypeError",
                    reason_code=ReasonCode.NONE_DEREFERENCE,
                    path_cond=cur_pc,
                    trigger_cond=z3.BoolVal(True),
                    location=loc,
                    message=f"TypeError: cannot unpack non-iterable NoneType object on line {loc.line}",
                    branch_path=branch_path,
                    env=env,
                )
                return (cur_pc, "raised")
            if isinstance(rt, OptionalType):
                self.ctx.record_obligation(
                    exc_type="TypeError",
                    reason_code=ReasonCode.NONE_DEREFERENCE,
                    path_cond=cur_pc,
                    trigger_cond=rhs.is_none,
                    location=loc,
                    message=f"TypeError: unpacked iterable may be None on line {loc.line}",
                    branch_path=branch_path,
                    env=env,
                )
                cur_pc = conjoin(cur_pc, z3.Not(rhs.is_none))
                rhs = unwrap_opt(rhs)
                rt = rhs.typ
            if isinstance(rt, (IntType, FloatType, BoolType)):
                self.ctx.record_obligation(
                    exc_type="TypeError",
                    reason_code=ReasonCode.UNHANDLED_RAISE,
                    path_cond=cur_pc,
                    trigger_cond=z3.BoolVal(True),
                    location=loc,
                    message=f"TypeError: cannot unpack non-iterable scalar on line {loc.line}",
                    branch_path=branch_path,
                    env=env,
                )
                return (cur_pc, "raised")
            n_tgt = len(tgt.children)
            if isinstance(rt, TupleType) and not rt.homogeneous:
                if len(rhs.tuple_elems) != n_tgt:
                    self.ctx.record_obligation(
                        exc_type="ValueError",
                        reason_code=ReasonCode.UNHANDLED_RAISE,
                        path_cond=cur_pc,
                        trigger_cond=z3.BoolVal(True),
                        location=loc,
                        message=(
                            f"ValueError: unpack length mismatch (expected {n_tgt}, "
                            f"got {len(rhs.tuple_elems)}) on line {loc.line}"
                        ),
                        branch_path=branch_path,
                        env=env,
                    )
                    return (cur_pc, "raised")
                for child, elem in zip(tgt.children, rhs.tuple_elems):
                    cur_pc, st_c = self._assign_unpack_target(
                        child, elem, env, cur_pc, branch_path, loc
                    )
                    if st_c != "normal":
                        return (cur_pc, st_c)
                return (cur_pc, "normal")
            if isinstance(rt, EmptyListType):
                if n_tgt == 0:
                    return (cur_pc, "normal")
                self.ctx.record_obligation(
                    exc_type="ValueError",
                    reason_code=ReasonCode.UNHANDLED_RAISE,
                    path_cond=cur_pc,
                    trigger_cond=z3.BoolVal(True),
                    location=loc,
                    message=f"ValueError: not enough values to unpack (expected {n_tgt}, got 0) on line {loc.line}",
                    branch_path=branch_path,
                    env=env,
                )
                return (cur_pc, "raised")
            if isinstance(rt, ListType):
                bad_len = rhs.length != z3.IntVal(n_tgt)
                self.ctx.record_obligation(
                    exc_type="ValueError",
                    reason_code=ReasonCode.UNHANDLED_RAISE,
                    path_cond=cur_pc,
                    trigger_cond=bad_len,
                    location=loc,
                    message=f"ValueError: list length may not equal {n_tgt} when unpacking on line {loc.line}",
                    branch_path=branch_path,
                    env=env,
                )
                cur_pc = conjoin(cur_pc, rhs.length == z3.IntVal(n_tgt))
                for i, child in enumerate(tgt.children):
                    elem_sv = make_elem_symval(rt.elem, z3.Select(rhs.val, z3.IntVal(i)))
                    cur_pc, st_c = self._assign_unpack_target(
                        child, elem_sv, env, cur_pc, branch_path, loc
                    )
                    if st_c != "normal":
                        return (cur_pc, st_c)
                return (cur_pc, "normal")

        self.hints.append(
            Hint(
                code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                message=f"Unsupported assignment unpacking target on line {loc.line}.",
                location=loc,
                suggestion="Unpack fixed-length tuples or typed lists into simple local variables.",
            )
        )
        return (path_cond, "unsupported")

    def _store_subscript_val(
        self,
        cname: str,
        tgt_node: ast.Subscript,
        slice_node: ast.expr,
        idx_sv: SymVal,
        rhs: SymVal,
        env: dict[str, SymVal],
        path_cond: Any,
        branch_path: tuple[str, ...],
        loc: SourceLocation,
        *,
        check_bounds: bool = True,
    ) -> tuple[Any, str]:
        z3 = require_z3()
        cur = env.get(cname)
        if cur is None:
            self.hints.append(
                Hint(
                    code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                    message=f"Subscript assignment into unbound container `{cname}` on line {loc.line}.",
                    location=loc,
                    suggestion=f"Ensure `{cname}` is a typed parameter or local variable.",
                )
            )
            return (path_cond, "unsupported")

        cur_pc = path_cond
        ct = flatten_optional_type(cur.typ)
        if isinstance(ct, NoneType):
            self.ctx.record_obligation(
                exc_type="TypeError",
                reason_code=ReasonCode.NONE_DEREFERENCE,
                path_cond=cur_pc,
                trigger_cond=z3.BoolVal(True),
                location=loc,
                message=f"TypeError: 'NoneType' object does not support item assignment on line {loc.line}",
                branch_path=branch_path,
                env=env,
            )
            return (cur_pc, "raised")

        was_optional = False
        if isinstance(ct, OptionalType):
            if check_bounds:
                self.ctx.record_obligation(
                    exc_type="TypeError",
                    reason_code=ReasonCode.NONE_DEREFERENCE,
                    path_cond=cur_pc,
                    trigger_cond=cur.is_none,
                    location=loc,
                    message=f"TypeError: container `{cname}` may be None on line {loc.line}",
                    branch_path=branch_path,
                    env=env,
                )
            cur_pc = conjoin(cur_pc, z3.Not(cur.is_none))
            cur_inner = unwrap_opt(cur)
            ct = cur_inner.typ
            was_optional = True
        else:
            cur_inner = cur

        if isinstance(ct, (ListType, EmptyListType)) and isinstance(idx_sv.typ, BoolType):
            idx_sv = SymVal(typ=INT_T, val=z3.If(idx_sv.val, z3.IntVal(1), z3.IntVal(0)))

        if isinstance(ct, (StrType, TupleType, IntType, FloatType, BoolType)):
            self.ctx.record_obligation(
                exc_type="TypeError",
                reason_code=ReasonCode.UNHANDLED_RAISE,
                path_cond=cur_pc,
                trigger_cond=z3.BoolVal(True),
                location=loc,
                message=f"TypeError: `{format_static_type(ct)}` does not support item assignment on line {loc.line}",
                branch_path=branch_path,
                env=env,
            )
            return (cur_pc, "raised")

        # Shared single-source-of-truth aliasing guard!
        alias_hint = check_mutation_aliasing(cname, cur, env, loc, self.ctx)
        if alias_hint is not None:
            self.hints.append(alias_hint)
            return (cur_pc, "unsupported")

        if isinstance(ct, EmptyListType):
            if isinstance(idx_sv.typ, IntType):
                self.ctx.record_obligation(
                    exc_type="IndexError",
                    reason_code=ReasonCode.INDEX_OUT_OF_BOUNDS,
                    path_cond=cur_pc,
                    trigger_cond=z3.BoolVal(True),
                    location=loc,
                    message=f"IndexError: list assignment index out of range on empty list at line {loc.line}",
                    branch_path=branch_path,
                    env=env,
                )
                return (cur_pc, "raised")
            self.ctx.record_obligation(
                exc_type="TypeError",
                reason_code=ReasonCode.UNHANDLED_RAISE,
                path_cond=cur_pc,
                trigger_cond=z3.BoolVal(True),
                location=loc,
                message=f"TypeError: list indices must be integers on line {loc.line}",
                branch_path=branch_path,
                env=env,
            )
            return (cur_pc, "raised")

        if isinstance(ct, EmptyDictType):
            if isinstance(idx_sv.typ, (ListType, DictType, EmptyListType, EmptyDictType)):
                self.ctx.record_obligation(
                    exc_type="TypeError",
                    reason_code=ReasonCode.UNHANDLED_RAISE,
                    path_cond=cur_pc,
                    trigger_cond=z3.BoolVal(True),
                    location=loc,
                    message=f"TypeError: unhashable dict key on line {loc.line}",
                    branch_path=branch_path,
                    env=env,
                )
                return (cur_pc, "raised")
            promoted = materialize_empty_dict(cur_inner, idx_sv.typ, rhs.typ)
            if promoted is None:
                self.hints.append(
                    Hint(
                        code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                        message=f"Cannot store non-scalar dict entry `{ast.unparse(tgt_node)}` on line {loc.line}.",
                        location=loc,
                        suggestion="Use homogeneous scalar key and value types.",
                    )
                )
                return (cur_pc, "unsupported")
            cur_inner = promoted
            ct = cur_inner.typ

        if isinstance(ct, ListType):
            if not isinstance(idx_sv.typ, IntType):
                if isinstance(idx_sv.typ, (FloatType, StrType, NoneType, ListType, DictType)):
                    self.ctx.record_obligation(
                        exc_type="TypeError",
                        reason_code=(
                            ReasonCode.NONE_DEREFERENCE
                            if isinstance(idx_sv.typ, NoneType)
                            else ReasonCode.UNHANDLED_RAISE
                        ),
                        path_cond=cur_pc,
                        trigger_cond=z3.BoolVal(True),
                        location=loc,
                        message=f"TypeError: list indices must be integers on line {loc.line}",
                        branch_path=branch_path,
                        env=env,
                    )
                    return (cur_pc, "raised")
                self.hints.append(
                    Hint(
                        code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                        message=f"Unsupported list index type in `{ast.unparse(tgt_node)}` on line {loc.line}.",
                        location=loc,
                        suggestion="Index lists with strictly typed `int` values.",
                    )
                )
                return (cur_pc, "unsupported")
            if rhs.typ != ct.elem:
                self.hints.append(
                    Hint(
                        code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                        message=f"Element type mismatch assigning `{ast.unparse(tgt_node)}` on line {loc.line}.",
                        location=loc,
                        suggestion=f"Assign values matching `{format_static_type(ct.elem)}`.",
                    )
                )
                return (cur_pc, "unsupported")
            if check_bounds:
                oob = z3.Or(idx_sv.val < -cur_inner.length, idx_sv.val >= cur_inner.length)
                self.ctx.record_obligation(
                    exc_type="IndexError",
                    reason_code=ReasonCode.INDEX_OUT_OF_BOUNDS,
                    path_cond=cur_pc,
                    trigger_cond=oob,
                    location=loc,
                    message=f"IndexError assigning `{ast.unparse(tgt_node)}` at line {loc.line}",
                    branch_path=branch_path,
                    env=env,
                )
                cur_pc = conjoin(cur_pc, z3.Not(oob))
            eff = z3.If(idx_sv.val < 0, cur_inner.length + idx_sv.val, idx_sv.val)
            updated = SymVal(
                typ=ct,
                val=z3.Store(cur_inner.val, eff, rhs.val),
                length=cur_inner.length,
                alias_origins=cur_inner.alias_origins,
            )
            env[cname] = (
                SymVal(
                    typ=make_optional(ct),
                    val=updated.val,
                    length=updated.length,
                    is_none=z3.BoolVal(False),
                    alias_origins=updated.alias_origins,
                )
                if was_optional
                else updated
            )
            return (cur_pc, "normal")

        if isinstance(ct, DictType) and cur_inner.has_key is not None:
            if isinstance(idx_sv.typ, (ListType, DictType, EmptyListType, EmptyDictType)):
                self.ctx.record_obligation(
                    exc_type="TypeError",
                    reason_code=ReasonCode.UNHANDLED_RAISE,
                    path_cond=cur_pc,
                    trigger_cond=z3.BoolVal(True),
                    location=loc,
                    message=f"TypeError: unhashable dict key in `{ast.unparse(tgt_node)}` on line {loc.line}",
                    branch_path=branch_path,
                    env=env,
                )
                return (cur_pc, "raised")
            if idx_sv.typ != ct.key or rhs.typ != ct.val:
                self.hints.append(
                    Hint(
                        code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                        message=f"Key or value type mismatch assigning `{ast.unparse(tgt_node)}` on line {loc.line}.",
                        location=loc,
                        suggestion=f"Assign entries matching `{format_static_type(ct)}`.",
                    )
                )
                return (cur_pc, "unsupported")
            if isinstance(ct.key, FloatType) and not is_known_non_nan_fp(slice_node):
                self.hints.append(
                    Hint(
                        code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                        message=f"Float dict key assignment `{ast.unparse(tgt_node)}` may involve NaN.",
                        location=loc,
                        suggestion="Use int, str, bool, or constant non-NaN float dict keys.",
                    )
                )
                return (cur_pc, "unsupported")
            ck = canon_dict_key(ct.key, idx_sv.val)
            new_len = z3.If(
                z3.Select(cur_inner.has_key, ck), cur_inner.length, cur_inner.length + 1
            )
            updated = SymVal(
                typ=ct,
                val=z3.Store(cur_inner.val, ck, rhs.val),
                has_key=z3.Store(cur_inner.has_key, ck, z3.BoolVal(True)),
                length=new_len,
                alias_origins=cur_inner.alias_origins,
            )
            env[cname] = (
                SymVal(
                    typ=make_optional(ct),
                    val=updated.val,
                    has_key=updated.has_key,
                    length=updated.length,
                    is_none=z3.BoolVal(False),
                    alias_origins=updated.alias_origins,
                )
                if was_optional
                else updated
            )
            return (cur_pc, "normal")

        self.hints.append(
            Hint(
                code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                message=f"Subscript assignment `{ast.unparse(tgt_node)}` on line {loc.line} is unsupported in SMT.",
                location=loc,
                suggestion="Annotate container key and element types explicitly.",
            )
        )
        return (cur_pc, "unsupported")


def _has_loop_hint(hints: list[Hint]) -> bool:
    return any(
        h.code
        in (
            ReasonCode.MISSING_INVARIANT,
            ReasonCode.WEAK_INVARIANT,
            ReasonCode.INVALID_INVARIANT,
        )
        for h in hints
    )


def _should_run_bmc(summary: ExecutionSummary) -> bool:
    """Return True when BMC fallback may uncover a concrete witness behind loop hints."""
    if not summary.hints:
        return False
    return _has_loop_hint(summary.hints) or summary.loop_used_induction


def _solver_unknown_result(
    fn: ParsedFunction, gname: str, loc: SourceLocation, reason: tuple[ReasonCode, str]
) -> CheckResult:
    code, msg = reason
    basis = (
        ProofBasis.SOLVER_TIMEOUT
        if code is ReasonCode.SOLVER_TIMEOUT
        else ProofBasis.SOLVER_UNKNOWN
    )
    return CheckResult(
        function=fn.name,
        qualname=fn.qualname,
        guarantee=gname,
        outcome=Outcome.INCONCLUSIVE,
        proof_basis=basis,
        reason_code=code,
        message=f"Cannot verify @{gname}: {msg}",
        location=loc,
        hints=(
            Hint(
                code=code,
                message=msg,
                location=loc,
                suggestion="Increase `--timeout-ms`, simplify non-linear arithmetic, or add stronger preconditions/invariants.",
            ),
        ),
    )


def _inconclusive(
    fn: ParsedFunction,
    gname: str,
    loc: SourceLocation,
    code: ReasonCode,
    msg: str,
    suggestion: str,
) -> CheckResult:
    return CheckResult(
        function=fn.name,
        qualname=fn.qualname,
        guarantee=gname,
        outcome=Outcome.INCONCLUSIVE,
        proof_basis=ProofBasis.UNPROVEN_SUBSET,
        reason_code=code,
        message=f"Cannot verify @{gname}: {msg}",
        location=loc,
        hints=(Hint(code=code, message=msg, location=loc, suggestion=suggestion),),
    )


def _inconclusive_from_hints(
    fn: ParsedFunction, gname: str, loc: SourceLocation, hints: list[Hint]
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


def _dedupe_hints(hints: list[Hint]) -> list[Hint]:
    out: list[Hint] = []
    seen: set[tuple[ReasonCode, int, str]] = set()
    for h in hints:
        k = (h.code, h.location.line, h.message)
        if k not in seen:
            seen.add(k)
            out.append(h)
    return out


def _fmt_inputs(inputs: dict[str, Any]) -> str:
    if not inputs:
        return "<no inputs>"
    return ", ".join(f"{k} = {v!r}" for k, v in inputs.items())
