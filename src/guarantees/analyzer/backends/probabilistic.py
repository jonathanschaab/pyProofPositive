"""Probabilistic and statistical verifier for ``@percentile_complexity``.

Uses exact rational probability mass partitioning (finite discrete PMFs and
1-D piecewise-linear ``Uniform`` branch intervals) when tractable, falling back
to seeded Wald Sequential Probability Ratio Testing (SPRT) explicitly tagged
with ``ProofBasis.STATISTICAL_SPRT``.
"""

from __future__ import annotations

import ast
import copy
import math
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

from guarantees.analyzer.backends.ir_interpreter import (
    InterpreterUnsupportedError,
    StepLimitExceededError,
    collect_unobservable_c_lines,
    compile_module_for_exec,
    eval_predicate_exec,
    eval_predicate_safe,
    run_exec_sample,
    run_safe_sample,
)
from guarantees.analyzer.backends.resources import (
    build_size_var_map,
    infer_stmts_complexity,
)
from guarantees.analyzer.callgraph import CallGraph
from guarantees.analyzer.ir import SSACFG
from guarantees.analyzer.lowering import lower_to_ssa
from guarantees.analyzer.parser import (
    ParsedFunction,
    ParsedGuarantee,
    ParsedModule,
    eval_numeric_literal,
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
from guarantees.analyzer.static_types import (
    BOOL_T,
    BYTES_T,
    EMPTY_DICT_T,
    EMPTY_LIST_T,
    FLOAT_T,
    INT_T,
    NONE_T,
    STR_T,
    BoolType,
    BytesType,
    DictType,
    EmptyDictType,
    EmptyListType,
    FloatType,
    FrozenSetType,
    IntType,
    ListType,
    MappingType,
    NoneType,
    OptionalType,
    SequenceType,
    SetType,
    StaticType,
    StrType,
    TopType,
    TupleType,
    UnknownType,
    annotation_scope_id,
    parse_type_annotation,
)
from guarantees.analyzer.stubs import StubRegistry
from guarantees.complexity import BigO, Term
from guarantees.distributions import (
    Bernoulli,
    Categorical,
    DiscreteUniform,
    Distribution,
    Geometric,
    JointDist,
    ListDist,
    Normal,
    Uniform,
)
from guarantees.exceptions import InvalidSpecError
from guarantees.specs import (
    DEFAULT_SPRT_ALPHA,
    DEFAULT_SPRT_BETA,
    DEFAULT_SPRT_DELTA,
    DEFAULT_SPRT_MAX_SAMPLES,
    DEFAULT_SPRT_SEED,
    GuaranteeKind,
)

_DIRECT_EXEC_CAVEAT = (
    "direct_exec traces Python line events after executing module top-level code; "
    "spawned threads and unmodeled native C extensions are not metered."
)


@dataclass(frozen=True, slots=True)
class _SprtConfig:
    alpha: float
    beta: float
    delta: float
    max_samples: int
    seed: int


@dataclass(frozen=True, slots=True)
class _ParsedDistBundle:
    joint: JointDist
    exact_categoricals: Mapping[int, tuple[tuple[Any, Fraction], ...]]


@dataclass(frozen=True, slots=True)
class _ReqEvalResult:
    status: str  # "pass" | "reject" | "error" | "unsupported" | "step_limit"
    detail: str = ""


def check_percentile_complexity(
    fn: ParsedFunction,
    mod: ParsedModule,
    spec: ParsedGuarantee,
    callgraph: CallGraph,
    stubs: StubRegistry,
    *,
    allow_exec: bool = False,
    max_steps: int = 50_000,
    timeout_ms: int = 5_000,
    bmc_depth: int = 16,
    cfg: SSACFG | None = None,
    cfgs: Mapping[str, SSACFG] | None = None,
) -> CheckResult:
    """Verify ``@percentile_complexity(percentile, bound, dist=...)``."""
    loc = spec.location
    if spec.percentile is None or spec.complexity_bound is None:
        return _inconclusive(
            fn,
            loc,
            ReasonCode.INVALID_SPEC,
            "Missing percentile or complexity bound in @percentile_complexity.",
            suggestion='Pass e.g. `@percentile_complexity(0.95, O("n"))`.',
        )
    if mod.scope is None:
        return _inconclusive(
            fn,
            loc,
            ReasonCode.SYNTAX_ERROR,
            f"Module scope is unavailable for `{fn.qualname}`.",
            suggestion="Fix syntax errors before verifying @percentile_complexity.",
        )
    if fn.is_async:
        return _inconclusive(
            fn,
            loc,
            ReasonCode.UNSUPPORTED_CONSTRUCT,
            f"Async function `{fn.qualname}` is not supported by @percentile_complexity.",
            suggestion="Verify synchronous helpers individually.",
        )
    if fn.node.args.vararg is not None or fn.node.args.kwarg is not None:
        return _inconclusive(
            fn,
            loc,
            ReasonCode.STAR_ARGS,
            f"Variadic function `{fn.qualname}` is not supported by @percentile_complexity.",
            suggestion="Replace `*args`/`**kwargs` with explicit typed parameters.",
        )
    if isinstance(max_steps, bool) or not isinstance(max_steps, int) or max_steps < 1:
        return _inconclusive(
            fn,
            loc,
            ReasonCode.INVALID_SPEC,
            f"`max_steps` must be a positive integer, got {max_steps!r}.",
            suggestion="Pass a positive integer for `max_steps`.",
        )

    percentile = spec.percentile
    if isinstance(percentile, bool) or not isinstance(percentile, (int, float)):
        return _inconclusive(
            fn,
            loc,
            ReasonCode.INVALID_SPEC,
            f"Percentile must be a finite real number in (0, 1], got {percentile!r}.",
            suggestion="Provide a percentile strictly greater than 0.0 and at most 1.0.",
        )
    percentile = float(percentile)
    if not math.isfinite(percentile) or not (0.0 < percentile <= 1.0):
        return _inconclusive(
            fn,
            loc,
            ReasonCode.INVALID_SPEC,
            f"Percentile must be in (0.0, 1.0], got {percentile!r}.",
            suggestion="Provide a percentile strictly greater than 0.0 and at most 1.0.",
        )

    target = spec.complexity_bound
    sprt_cfg, sprt_err = _validate_sprt_params(spec.sprt_params, loc)
    if sprt_cfg is None:
        assert sprt_err is not None
        return _inconclusive_from_hint(fn, loc, sprt_err)

    req_lams, req_err = _extract_requires_lambdas(fn, loc)
    if req_err is not None:
        return _inconclusive_from_hint(fn, loc, req_err)

    fn_key = callgraph.key_for_function(fn)
    active_cfg = cfg
    if active_cfg is None and cfgs is not None:
        active_cfg = cfgs.get(fn_key) or cfgs.get(fn.canonical_name)
    if active_cfg is None:
        active_cfg = lower_to_ssa(fn, mod)

    bundle, err_hint = _resolve_joint_distribution(fn, spec, param_types=active_cfg.param_types)
    if bundle is None:
        hint = err_hint or Hint(
            code=ReasonCode.MISSING_DISTRIBUTION,
            message="Missing input distribution.",
            location=loc,
            suggestion="Pass `dist=...` or attach `@input_dist(param=...)`.",
        )
        return _inconclusive_from_hint(fn, loc, hint)

    joint = bundle.joint

    size_map = build_size_var_map(fn, target_vars=target.variables())
    target_frac = _to_exact_fraction(percentile)
    while_cache: dict[int, BigO | None] = {}

    # Tier 1a: Exact 1-D piecewise-linear Uniform interval partitioning
    exact_uniform = _try_exact_uniform_interval(
        fn=fn,
        mod=mod,
        joint=joint,
        percentile=percentile,
        target_frac=target_frac,
        target=target,
        size_map=size_map,
        callgraph=callgraph,
        stubs=stubs,
        timeout_ms=timeout_ms,
        bmc_depth=bmc_depth,
        active_cfg=active_cfg,
        cfgs=cfgs,
        loc=loc,
    )
    if exact_uniform is not None:
        return exact_uniform

    # Tier 1b: Exact finite discrete probability mass enumeration using exact Fractions
    pmf = _enumerate_exact_joint_pmf(joint, bundle.exact_categoricals, max_points=1024)
    if pmf is not None:
        exact_disc = _try_exact_discrete_pmf(
            fn=fn,
            mod=mod,
            pmf=pmf,
            req_lams=req_lams,
            percentile=percentile,
            target_frac=target_frac,
            target=target,
            size_map=size_map,
            callgraph=callgraph,
            stubs=stubs,
            max_steps=max_steps,
            timeout_ms=timeout_ms,
            bmc_depth=bmc_depth,
            active_cfg=active_cfg,
            cfgs=cfgs,
            while_cache=while_cache,
            loc=loc,
        )
        if exact_disc is not None:
            return exact_disc

    # Tier 2: Seeded Wald Sequential Probability Ratio Test (SPRT)
    return _run_sprt(
        fn=fn,
        mod=mod,
        joint=joint,
        req_lams=req_lams,
        percentile=percentile,
        target=target,
        size_map=size_map,
        callgraph=callgraph,
        stubs=stubs,
        sprt_cfg=sprt_cfg,
        allow_exec=allow_exec,
        max_steps=max_steps,
        timeout_ms=timeout_ms,
        bmc_depth=bmc_depth,
        active_cfg=active_cfg,
        cfgs=cfgs,
        while_cache=while_cache,
        loc=loc,
    )


def _inconclusive(
    fn: ParsedFunction,
    loc: SourceLocation,
    code: ReasonCode,
    message: str,
    *,
    suggestion: str,
    details: Mapping[str, Any] | None = None,
) -> CheckResult:
    hint = Hint(code=code, message=message, location=loc, suggestion=suggestion)
    return CheckResult(
        function=fn.name,
        qualname=fn.qualname,
        guarantee="percentile_complexity",
        outcome=Outcome.INCONCLUSIVE,
        proof_basis=ProofBasis.UNPROVEN_SUBSET,
        reason_code=code,
        message=f"Cannot verify @percentile_complexity: {message}",
        location=loc,
        hints=(hint,),
        details=dict(details) if details is not None else {},
    )


def _inconclusive_from_hint(
    fn: ParsedFunction,
    loc: SourceLocation,
    hint: Hint,
    *,
    details: Mapping[str, Any] | None = None,
) -> CheckResult:
    return CheckResult(
        function=fn.name,
        qualname=fn.qualname,
        guarantee="percentile_complexity",
        outcome=Outcome.INCONCLUSIVE,
        proof_basis=ProofBasis.UNPROVEN_SUBSET,
        reason_code=hint.code,
        message=f"Cannot verify @percentile_complexity: {hint.message}",
        location=loc,
        hints=(hint,),
        details=dict(details) if details is not None else {},
    )


def _to_exact_fraction(value: int | float) -> Fraction:
    """Convert a finite ``int`` or ``float`` to its exact decimal ``Fraction`` without overflow."""
    if isinstance(value, int) and not isinstance(value, bool):
        return Fraction(value)
    return Fraction(str(float(value)))


def _validate_sprt_params(
    params: Mapping[str, Any], loc: SourceLocation
) -> tuple[_SprtConfig | None, Hint | None]:
    raw_alpha = params.get("alpha", DEFAULT_SPRT_ALPHA)
    raw_beta = params.get("beta", DEFAULT_SPRT_BETA)
    raw_delta = params.get("delta", DEFAULT_SPRT_DELTA)
    raw_max_samples = params.get("max_samples", DEFAULT_SPRT_MAX_SAMPLES)
    raw_seed = params.get("seed", DEFAULT_SPRT_SEED)

    for label, raw in (("alpha", raw_alpha), ("beta", raw_beta), ("delta", raw_delta)):
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            return (
                None,
                Hint(
                    code=ReasonCode.INVALID_SPEC,
                    message=f"SPRT parameter `{label}` must be a finite real number, got {raw!r}.",
                    location=loc,
                    suggestion=f"Specify `0.0 < {label} < 1.0`.",
                ),
            )
        fv = float(raw)
        if not math.isfinite(fv) or not (0.0 < fv < 1.0):
            return (
                None,
                Hint(
                    code=ReasonCode.INVALID_SPEC,
                    message=f"SPRT parameter `{label}` must satisfy 0.0 < {label} < 1.0, got {fv!r}.",
                    location=loc,
                    suggestion=f"Choose `{label}` strictly between 0.0 and 1.0.",
                ),
            )

    alpha = float(raw_alpha)
    beta = float(raw_beta)
    delta = float(raw_delta)
    if alpha + beta >= 1.0:
        return (
            None,
            Hint(
                code=ReasonCode.INVALID_SPEC,
                message=f"SPRT requires alpha + beta < 1.0, got {alpha + beta!r}.",
                location=loc,
                suggestion="Reduce `alpha` and/or `beta` so their sum is strictly below 1.0.",
            ),
        )

    if isinstance(raw_max_samples, bool) or not isinstance(raw_max_samples, int) or raw_max_samples < 1:
        return (
            None,
            Hint(
                code=ReasonCode.INVALID_SPEC,
                message=f"SPRT `max_samples` must be an integer >= 1, got {raw_max_samples!r}.",
                location=loc,
                suggestion="Pass a positive integer for `max_samples`.",
            ),
        )
    if isinstance(raw_seed, bool) or not isinstance(raw_seed, int):
        return (
            None,
            Hint(
                code=ReasonCode.INVALID_SPEC,
                message=f"SPRT `seed` must be an integer, got {raw_seed!r}.",
                location=loc,
                suggestion="Pass an integer literal for `seed`.",
            ),
        )
    return (_SprtConfig(alpha=alpha, beta=beta, delta=delta, max_samples=raw_max_samples, seed=raw_seed), None)


def _extract_requires_lambdas(
    fn: ParsedFunction, loc: SourceLocation
) -> tuple[list[ast.Lambda], Hint | None]:
    lams: list[ast.Lambda] = []
    for g in fn.get_guarantees(GuaranteeKind.REQUIRES):
        if g.predicate_ast is None:
            desc = f"`{g.predicate_name}`" if g.predicate_name else "non-lambda predicate"
            return (
                [],
                Hint(
                    code=ReasonCode.INVALID_SPEC,
                    message=f"Non-lambda `@requires` ({desc}) cannot be evaluated for @percentile_complexity.",
                    location=g.location or loc,
                    suggestion="Rewrite `@requires(...)` as an inline `lambda` predicate.",
                ),
            )
        lams.append(g.predicate_ast)
    return (lams, None)


def _var_bigo(var: str) -> BigO:
    return BigO.from_terms([Term.from_maps(poly_exps={var: Fraction(1)})])


def _is_dist_unbounded_positive(dist: Distribution) -> bool:
    if isinstance(dist, Geometric):
        return True
    if isinstance(dist, ListDist):
        return _is_dist_unbounded_positive(dist.length)
    return False


def _is_dist_zero_constant(dist: Distribution) -> bool:
    if isinstance(dist, DiscreteUniform) and dist.low == 0 and dist.high == 0:
        return True
    if isinstance(dist, ListDist) and isinstance(dist.length, DiscreteUniform) and dist.length.high == 0:
        return True
    if isinstance(dist, Bernoulli):
        return True
    return False


_NUMERIC_TYPES = (IntType, FloatType, BoolType)
_INT_LIKE_TYPES = (IntType, BoolType)
_CONCRETE_SIZED_TYPES = (
    ListType,
    EmptyListType,
    TupleType,
    StrType,
    BytesType,
    SetType,
    FrozenSetType,
    DictType,
    EmptyDictType,
)
_ITERABLE_TYPES = (
    *_CONCRETE_SIZED_TYPES,
    SequenceType,
    MappingType,
)
_DICT_LIKE_TYPES = (DictType, EmptyDictType, MappingType)
def _is_total_range_call(
    call: ast.Call,
    mod: ParsedModule,
    fn_sid: int,
    cfg: SSACFG,
    local_types: Mapping[str, StaticType],
) -> bool:
    if mod.scope is None or fn_sid not in mod.scope.scopes:
        return False
    ref = mod.scope.resolve_call(call.func, fn_sid)
    if ref.is_shadowed_builtin or ref.canonical != "builtins.range":
        return False
    if call.keywords or any(isinstance(a, ast.Starred) for a in call.args):
        return False
    if not (1 <= len(call.args) <= 3):
        return False
    if len(call.args) == 3:
        step = eval_numeric_literal(call.args[2])
        if type(step) is not int or step == 0:
            return False
    return all(
        isinstance(_infer_expr_type_flow(a, mod, fn_sid, cfg, local_types), _INT_LIKE_TYPES)
        for a in call.args
    )


def _is_finite_float_int_literal(expr: ast.expr) -> bool:
    v = eval_numeric_literal(expr)
    return type(v) is int and abs(v) < 10**308


def _is_safe_float_coercible(expr: ast.expr, typ: StaticType | None) -> bool:
    return isinstance(typ, (FloatType, BoolType)) or (
        isinstance(typ, IntType) and _is_finite_float_int_literal(expr)
    )


def _is_mixed_int_float(lt: StaticType | None, rt: StaticType | None) -> bool:
    return (isinstance(lt, _INT_LIKE_TYPES) and isinstance(rt, FloatType)) or (
        isinstance(lt, FloatType) and isinstance(rt, _INT_LIKE_TYPES)
    )


def _is_safe_sum_iterable(
    expr: ast.expr,
    start_expr: ast.expr | None,
    start_t: StaticType | None,
    mod: ParsedModule,
    fn_sid: int,
    cfg: SSACFG,
    local_types: Mapping[str, StaticType],
) -> bool:
    if start_expr is None:
        start_is_float = False
        start_is_safe_float = True
    else:
        if not isinstance(start_t, _NUMERIC_TYPES):
            return False
        start_is_float = isinstance(start_t, FloatType)
        start_is_safe_float = _is_safe_float_coercible(start_expr, start_t)
    if isinstance(expr, ast.Call):
        if not _is_total_range_call(expr, mod, fn_sid, cfg, local_types):
            return False
        return not start_is_float
    if isinstance(expr, (ast.List, ast.Tuple, ast.Set)):
        if any(isinstance(e, ast.Starred) for e in expr.elts):
            return False
        elems = [(e, _infer_expr_type_flow(e, mod, fn_sid, cfg, local_types)) for e in expr.elts]
        if not all(isinstance(t, _NUMERIC_TYPES) for _, t in elems):
            return False
        if start_is_float or any(isinstance(t, FloatType) for _, t in elems):
            return start_is_safe_float and all(_is_safe_float_coercible(e, t) for e, t in elems)
        return True
    typ = _infer_expr_type_flow(expr, mod, fn_sid, cfg, local_types)
    if isinstance(typ, EmptyListType):
        return True
    if isinstance(typ, TupleType):
        if not typ.elems:
            return True
        if not all(isinstance(et, _NUMERIC_TYPES) for et in typ.elems):
            return False
        if start_is_float or any(isinstance(et, FloatType) for et in typ.elems):
            return start_is_safe_float and all(isinstance(et, (FloatType, BoolType)) for et in typ.elems)
        return True
    if isinstance(typ, (ListType, SetType, FrozenSetType, SequenceType)):
        if not isinstance(typ.elem, _NUMERIC_TYPES):
            return False
        if start_is_float:
            return isinstance(typ.elem, (FloatType, BoolType))
        if isinstance(typ.elem, FloatType):
            return start_is_safe_float
        return True
    return False


def _is_comparable_elem_group(elem_types: Sequence[StaticType | None]) -> bool:
    if not elem_types:
        return True
    if any(t is None or isinstance(t, OptionalType) for t in elem_types):
        return False
    if all(isinstance(t, _NUMERIC_TYPES) for t in elem_types):
        return True
    if all(isinstance(t, StrType) for t in elem_types):
        return True
    if all(isinstance(t, BytesType) for t in elem_types):
        return True
    return False


def _is_total_comparable_iterable(
    expr: ast.expr,
    mod: ParsedModule,
    fn_sid: int,
    cfg: SSACFG,
    local_types: Mapping[str, StaticType],
) -> bool:
    if isinstance(expr, ast.Call):
        return _is_total_range_call(expr, mod, fn_sid, cfg, local_types)
    if isinstance(expr, (ast.List, ast.Tuple, ast.Set)):
        if any(isinstance(e, ast.Starred) for e in expr.elts):
            return False
        elem_types = [_infer_expr_type_flow(e, mod, fn_sid, cfg, local_types) for e in expr.elts]
        return _is_comparable_elem_group(elem_types)
    typ = _infer_expr_type_flow(expr, mod, fn_sid, cfg, local_types)
    if isinstance(typ, EmptyListType):
        return True
    if isinstance(typ, TupleType):
        return _is_comparable_elem_group(typ.elems)
    if isinstance(typ, (ListType, SetType, FrozenSetType, SequenceType)):
        return isinstance(typ.elem, (IntType, FloatType, BoolType, StrType, BytesType))
    return False


def _is_nonzero_finite_number(expr: ast.expr) -> bool:
    val = eval_numeric_literal(expr)
    if val is None or isinstance(val, bool) or not isinstance(val, (int, float)):
        return False
    return math.isfinite(val) and val != 0


def _is_small_nonneg_int(expr: ast.expr, *, limit: int = 60) -> bool:
    val = eval_numeric_literal(expr)
    return type(val) is int and 0 <= val <= limit


def _contains_top_or_unknown(typ: StaticType) -> bool:
    if isinstance(typ, (TopType, UnknownType)):
        return True
    if isinstance(typ, OptionalType):
        return _contains_top_or_unknown(typ.inner)
    if isinstance(typ, (ListType, SequenceType, SetType, FrozenSetType)):
        return _contains_top_or_unknown(typ.elem)
    if isinstance(typ, (DictType, MappingType)):
        return _contains_top_or_unknown(typ.key) or _contains_top_or_unknown(typ.val)
    if isinstance(typ, TupleType):
        return any(_contains_top_or_unknown(e) for e in typ.elems)
    return False


# Design boundary: Tier 1a (`_try_exact_uniform_interval`) is an exact fast-path
# optimization whose fail-closed fallback (Tier 2 / SPRT) is always sound.
# Keep `_is_total_call` and `_stmts_may_raise_at_runtime` as a closed minimal
# core over provably total primitives rather than approximating CPython's full
# dynamic semantics.
def _is_total_call(
    call: ast.Call,
    mod: ParsedModule,
    fn_sid: int,
    callgraph: CallGraph,
    cfg: SSACFG,
    local_types: Mapping[str, StaticType],
) -> bool:
    if mod.scope is None or fn_sid not in mod.scope.scopes:
        return False
    has_starred = any(isinstance(a, ast.Starred) for a in call.args)
    ref = mod.scope.resolve_call(call.func, fn_sid)
    if (
        not ref.is_shadowed_builtin
        and ref.canonical is not None
        and ref.canonical.startswith("builtins.")
    ):
        short = ref.canonical.removeprefix("builtins.")
        if short == "bool":
            return len(call.args) <= 1 and not call.keywords and not has_starred
        if short == "abs":
            if len(call.args) != 1 or call.keywords or has_starred:
                return False
            return isinstance(
                _infer_expr_type_flow(call.args[0], mod, fn_sid, cfg, local_types),
                _NUMERIC_TYPES,
            )
        if short == "range":
            return _is_total_range_call(call, mod, fn_sid, cfg, local_types)
        if short == "len":
            if len(call.args) != 1 or call.keywords or has_starred:
                return False
            # Reject SequenceType and range(...) calls: len(range(10**30)) raises OverflowError.
            return isinstance(
                _infer_expr_type_flow(call.args[0], mod, fn_sid, cfg, local_types),
                _CONCRETE_SIZED_TYPES,
            )
        if short in ("min", "max"):
            if call.keywords or has_starred or len(call.args) < 2:
                return False
            return all(
                isinstance(_infer_expr_type_flow(a, mod, fn_sid, cfg, local_types), _NUMERIC_TYPES)
                for a in call.args
            )
        if short == "sum":
            if has_starred or call.keywords:
                return False
            if len(call.args) == 1:
                return _is_safe_sum_iterable(call.args[0], None, None, mod, fn_sid, cfg, local_types)
            if len(call.args) == 2:
                start_t = _infer_expr_type_flow(call.args[1], mod, fn_sid, cfg, local_types)
                return _is_safe_sum_iterable(
                    call.args[0], call.args[1], start_t, mod, fn_sid, cfg, local_types
                )
            return False
        if short in ("list", "tuple"):
            if has_starred or call.keywords:
                return False
            if len(call.args) == 0:
                return True
            if len(call.args) == 1:
                arg0 = call.args[0]
                if isinstance(arg0, ast.Call):
                    return _is_total_range_call(arg0, mod, fn_sid, cfg, local_types)
                return isinstance(
                    _infer_expr_type_flow(arg0, mod, fn_sid, cfg, local_types),
                    _ITERABLE_TYPES,
                )
            return False
        if short == "set":
            if has_starred or call.keywords:
                return False
            if len(call.args) == 0:
                return True
            if len(call.args) == 1:
                arg0 = call.args[0]
                if isinstance(arg0, ast.Call):
                    return _is_total_range_call(arg0, mod, fn_sid, cfg, local_types)
                arg_t = _infer_expr_type_flow(arg0, mod, fn_sid, cfg, local_types)
                if isinstance(
                    arg_t,
                    (EmptyListType, StrType, BytesType, EmptyDictType, SetType, FrozenSetType),
                ):
                    return True
                if isinstance(arg_t, (ListType, SequenceType)):
                    return _is_provably_hashable_type(arg_t.elem)
                if isinstance(arg_t, TupleType):
                    return all(_is_provably_hashable_type(e) for e in arg_t.elems)
                if isinstance(arg_t, DictType):
                    return _is_provably_hashable_type(arg_t.key)
                return False
            return False
        if short == "dict":
            if has_starred or call.keywords:
                return False
            if len(call.args) == 0:
                return True
            if len(call.args) == 1:
                return isinstance(
                    _infer_expr_type_flow(call.args[0], mod, fn_sid, cfg, local_types),
                    _DICT_LIKE_TYPES,
                )
            return False
        if short == "sorted":
            if has_starred or any(kw.arg is None or kw.arg == "key" for kw in call.keywords):
                return False
            if any(kw.arg != "reverse" for kw in call.keywords):
                return False
            for kw in call.keywords:
                kw_t = _infer_expr_type_flow(kw.value, mod, fn_sid, cfg, local_types)
                if isinstance(kw_t, BoolType):
                    continue
                if isinstance(kw_t, IntType):
                    kw_val = eval_numeric_literal(kw.value)
                    if type(kw_val) is int and -(1 << 31) <= kw_val < (1 << 31):
                        continue
                return False
            if len(call.args) != 1:
                return False
            return _is_total_comparable_iterable(call.args[0], mod, fn_sid, cfg, local_types)
        return False

    # Workspace callee or stub with unconditional @no_raise.
    if call.keywords or has_starred:
        return False
    ckey: str | None = None
    if ref.local_func_node_id is not None:
        local_fn = mod.functions_by_id.get(ref.local_func_node_id)
        if local_fn is not None:
            ckey = callgraph.key_for_function(local_fn)
    if ckey is None and ref.canonical is not None:
        if ref.canonical in callgraph.canonical_to_key:
            ckey = callgraph.canonical_to_key[ref.canonical]
        elif ref.canonical in callgraph.functions:
            ckey = ref.canonical
    if ckey is not None and ckey in callgraph.functions:
        callee_fn, callee_mod = callgraph.functions[ckey]
        nr = callee_fn.get_guarantees(GuaranteeKind.NO_RAISE)
        if not (nr and all(g.allowed_exceptions == () for g in nr)):
            return False
        if callee_fn.has_implicit_receiver():
            return False
        if callee_fn.get_guarantees(GuaranteeKind.REQUIRES):
            return False
        c_args = callee_fn.node.args
        if c_args.vararg is not None or c_args.kwarg is not None:
            return False
        if not all(d is not None for d in c_args.kw_defaults):
            return False
        pos_params = [*c_args.posonlyargs, *c_args.args]
        min_pos = len(pos_params) - len(c_args.defaults)
        if not (min_pos <= len(call.args) <= len(pos_params)):
            return False
        if callee_mod.scope is None or id(callee_fn.node) not in callee_mod.scope.scopes:
            return False
        callee_sid = annotation_scope_id(callee_fn.node, callee_mod.scope)
        if callee_sid is None:
            return False
        for param, arg_expr in zip(pos_params, call.args):
            if param.annotation is None:
                return False
            param_t = parse_type_annotation(
                param.annotation, scope=callee_mod.scope, scope_id=callee_sid
            )
            if param_t is None or _contains_top_or_unknown(param_t):
                return False
            arg_t = _infer_expr_type_flow(arg_expr, mod, fn_sid, cfg, local_types)
            if arg_t is None:
                return False
            if not (
                arg_t == param_t
                or (isinstance(arg_t, BoolType) and isinstance(param_t, IntType))
            ):
                return False
        return True
    # External stub calls fall back to Tier 2 because StubEntry does not carry a
    # ModuleScope for strict parameter-type verification against imports/shadowing.
    return False


def _infer_expr_type_flow(
    expr: ast.expr,
    mod: ParsedModule,
    fn_sid: int,
    cfg: SSACFG,
    local_types: Mapping[str, StaticType],
) -> StaticType | None:
    if isinstance(expr, ast.Name):
        return local_types.get(expr.id)
    if isinstance(expr, ast.Constant):
        val = expr.value
        if type(val) is bool:
            return BOOL_T
        if type(val) is int:
            return INT_T
        if type(val) is float:
            return FLOAT_T
        if type(val) is str:
            return STR_T
        if type(val) is bytes:
            return BYTES_T
        if val is None:
            return NONE_T
        return None
    if isinstance(expr, ast.UnaryOp):
        inner = _infer_expr_type_flow(expr.operand, mod, fn_sid, cfg, local_types)
        if isinstance(expr.op, ast.Not):
            return BOOL_T
        if isinstance(expr.op, ast.Invert):
            return INT_T if isinstance(inner, _INT_LIKE_TYPES) else None
        if isinstance(expr.op, (ast.UAdd, ast.USub)):
            if isinstance(inner, FloatType):
                return FLOAT_T
            if isinstance(inner, _INT_LIKE_TYPES):
                return INT_T
            return None
        return None
    if isinstance(expr, ast.BinOp):
        lt = _infer_expr_type_flow(expr.left, mod, fn_sid, cfg, local_types)
        rt = _infer_expr_type_flow(expr.right, mod, fn_sid, cfg, local_types)
        if isinstance(expr.op, (ast.Add, ast.Sub, ast.Mult)):
            if isinstance(lt, _NUMERIC_TYPES) and isinstance(rt, _NUMERIC_TYPES):
                return FLOAT_T if (isinstance(lt, FloatType) or isinstance(rt, FloatType)) else INT_T
            return None
        if isinstance(expr.op, ast.Div):
            if isinstance(lt, _NUMERIC_TYPES) and isinstance(rt, _NUMERIC_TYPES):
                return FLOAT_T
            return None
        if isinstance(expr.op, (ast.FloorDiv, ast.Mod)):
            if isinstance(lt, _NUMERIC_TYPES) and isinstance(rt, _NUMERIC_TYPES):
                return FLOAT_T if (isinstance(lt, FloatType) or isinstance(rt, FloatType)) else INT_T
            return None
        if isinstance(expr.op, (ast.LShift, ast.RShift, ast.BitAnd, ast.BitOr, ast.BitXor)):
            if isinstance(lt, _INT_LIKE_TYPES) and isinstance(rt, _INT_LIKE_TYPES):
                return INT_T
            return None
        if isinstance(expr.op, ast.Pow):
            if isinstance(lt, _INT_LIKE_TYPES) and isinstance(rt, _INT_LIKE_TYPES):
                return INT_T
            return None
        return None
    if isinstance(expr, ast.List):
        if not expr.elts:
            return EMPTY_LIST_T
        if any(isinstance(e, ast.Starred) for e in expr.elts):
            return ListType(UnknownType("unknown"))
        elem_types = [_infer_expr_type_flow(e, mod, fn_sid, cfg, local_types) for e in expr.elts]
        if all(t is not None and t == elem_types[0] for t in elem_types):
            assert elem_types[0] is not None
            return ListType(elem_types[0])
        return ListType(UnknownType("unknown"))
    if isinstance(expr, ast.Tuple):
        if not expr.elts:
            return TupleType((), homogeneous=False)
        if any(isinstance(e, ast.Starred) for e in expr.elts):
            return TupleType((UnknownType("unknown"),), homogeneous=True)
        elem_types = [_infer_expr_type_flow(e, mod, fn_sid, cfg, local_types) for e in expr.elts]
        if all(t is not None for t in elem_types):
            return TupleType(tuple(t for t in elem_types if t is not None), homogeneous=False)
        return TupleType((UnknownType("unknown"),), homogeneous=True)
    if isinstance(expr, ast.Set):
        if any(isinstance(e, ast.Starred) for e in expr.elts):
            return SetType(UnknownType("unknown"))
        if not expr.elts:
            return SetType(UnknownType("unknown"))
        elem_types = [_infer_expr_type_flow(e, mod, fn_sid, cfg, local_types) for e in expr.elts]
        if all(t is not None and t == elem_types[0] for t in elem_types):
            assert elem_types[0] is not None
            return SetType(elem_types[0])
        return SetType(UnknownType("unknown"))
    if isinstance(expr, ast.Dict):
        if not expr.keys:
            return EMPTY_DICT_T
        if any(k is None for k in expr.keys):
            return DictType(UnknownType("unknown"), UnknownType("unknown"))
        key_types = [
            _infer_expr_type_flow(k, mod, fn_sid, cfg, local_types)
            for k in expr.keys
            if k is not None
        ]
        val_types = [_infer_expr_type_flow(v, mod, fn_sid, cfg, local_types) for v in expr.values]
        if (
            all(t is not None and t == key_types[0] for t in key_types)
            and all(t is not None and t == val_types[0] for t in val_types)
        ):
            assert key_types[0] is not None and val_types[0] is not None
            return DictType(key_types[0], val_types[0])
        return DictType(UnknownType("unknown"), UnknownType("unknown"))
    if isinstance(expr, ast.Call):
        if _is_total_range_call(expr, mod, fn_sid, cfg, local_types):
            return SequenceType(INT_T)
    return None


def _is_provably_hashable_type(t: StaticType | None) -> bool:
    if t is None:
        return False
    if isinstance(t, (IntType, FloatType, BoolType, StrType, BytesType, NoneType)):
        return True
    if isinstance(t, TupleType):
        return all(_is_provably_hashable_type(e) for e in t.elems)
    return False


def _binop_may_raise(
    op: ast.operator,
    left: ast.expr,
    right: ast.expr,
    mod: ParsedModule,
    fn_sid: int,
    cfg: SSACFG,
    local_types: Mapping[str, StaticType],
) -> bool:
    lt = _infer_expr_type_flow(left, mod, fn_sid, cfg, local_types)
    rt = _infer_expr_type_flow(right, mod, fn_sid, cfg, local_types)
    if isinstance(op, ast.RShift):
        rval = eval_numeric_literal(right)
        return type(rval) is not int or rval < 0 or not isinstance(lt, _INT_LIKE_TYPES)
    if isinstance(op, (ast.Pow, ast.LShift)):
        return not _is_small_nonneg_int(right) or not isinstance(lt, _INT_LIKE_TYPES)
    if isinstance(op, ast.Div):
        return not (
            _is_nonzero_finite_number(right)
            and _is_safe_float_coercible(left, lt)
            and _is_safe_float_coercible(right, rt)
        )
    if isinstance(op, (ast.FloorDiv, ast.Mod)):
        return not (
            _is_nonzero_finite_number(right)
            and isinstance(lt, _NUMERIC_TYPES)
            and isinstance(rt, _NUMERIC_TYPES)
            and (
                not _is_mixed_int_float(lt, rt)
                or (_is_safe_float_coercible(left, lt) and _is_safe_float_coercible(right, rt))
            )
        )
    if isinstance(op, (ast.BitAnd, ast.BitOr, ast.BitXor)):
        return not isinstance(lt, _INT_LIKE_TYPES) or not isinstance(rt, _INT_LIKE_TYPES)
    if isinstance(op, (ast.Add, ast.Sub, ast.Mult)):
        return not (
            isinstance(lt, _NUMERIC_TYPES)
            and isinstance(rt, _NUMERIC_TYPES)
            and (
                not _is_mixed_int_float(lt, rt)
                or (_is_safe_float_coercible(left, lt) and _is_safe_float_coercible(right, rt))
            )
        )
    return True


def _collect_assigned_names(nodes: Sequence[ast.stmt]) -> set[str]:
    names: set[str] = set()
    for node in nodes:
        for sub in ast.walk(node):
            if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                names.add(sub.name)
            elif isinstance(sub, ast.Name) and isinstance(sub.ctx, (ast.Store, ast.Del)):
                names.add(sub.id)
            elif isinstance(sub, ast.ExceptHandler) and sub.name is not None:
                names.add(sub.name)
    return names


def _collect_non_assign_modified_names(nodes: Sequence[ast.stmt]) -> tuple[set[str], set[str]]:
    """Collect names modified outside Assign/AnnAssign/AugAssign and names deleted via ``del``."""
    non_assign_mod_names: set[str] = set()
    deleted_names: set[str] = set()
    stack: list[ast.AST] = list(nodes)
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            non_assign_mod_names.add(node.name)
            continue
        if isinstance(node, ast.Lambda):
            continue
        if isinstance(node, ast.NamedExpr):
            if isinstance(node.target, ast.Name):
                non_assign_mod_names.add(node.target.id)
        elif isinstance(node, ast.Delete):
            for tgt in node.targets:
                for sub in ast.walk(tgt):
                    if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Del):
                        non_assign_mod_names.add(sub.id)
                        deleted_names.add(sub.id)
        elif isinstance(node, (ast.For, ast.AsyncFor)):
            for sub in ast.walk(node.target):
                if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store):
                    non_assign_mod_names.add(sub.id)
        elif isinstance(node, (ast.With, ast.AsyncWith)):
            for item in node.items:
                if item.optional_vars is not None:
                    for sub in ast.walk(item.optional_vars):
                        if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store):
                            non_assign_mod_names.add(sub.id)
        elif isinstance(node, ast.ExceptHandler):
            if node.name is not None:
                non_assign_mod_names.add(node.name)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                bound_name = alias.asname or alias.name.split(".", 1)[0]
                non_assign_mod_names.add(bound_name)
        elif isinstance(node, ast.Match):
            for case in node.cases:
                for sub in ast.walk(case.pattern):
                    if isinstance(sub, (ast.MatchAs, ast.MatchStar)) and sub.name is not None:
                        non_assign_mod_names.add(sub.name)
                    elif isinstance(sub, ast.MatchMapping) and sub.rest is not None:
                        non_assign_mod_names.add(sub.rest)
        stack.extend(ast.iter_child_nodes(node))
    return (non_assign_mod_names, deleted_names)


def _collect_assign_stmts(nodes: Sequence[ast.stmt]) -> list[ast.Assign | ast.AnnAssign | ast.AugAssign]:
    out: list[ast.Assign | ast.AnnAssign | ast.AugAssign] = []
    stack: list[ast.AST] = list(nodes)
    while stack:
        cur = stack.pop()
        if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            continue
        if isinstance(cur, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            out.append(cur)
        stack.extend(ast.iter_child_nodes(cur))
    return out


# Design boundary: Tier 1a (`_try_exact_uniform_interval`) is an exact fast-path
# optimization whose fail-closed fallback (Tier 2 / SPRT) is always sound.
# Keep `_stmts_may_raise_at_runtime` as a closed minimal core over provably total
# primitives rather than approximating CPython's full dynamic semantics.
def _stmts_may_raise_at_runtime(
    stmts: Sequence[ast.stmt],
    mod: ParsedModule,
    fn_sid: int,
    callgraph: CallGraph,
    cfg: SSACFG,
    joint: JointDist | None = None,
) -> bool:
    def _name_is_bound(name: str, ltypes: dict[str, StaticType], bound: set[str]) -> bool:
        if name in bound or name in ltypes:
            return True
        if mod.scope is not None:
            if name in mod.scope.immutable_constants:
                return True
            if fn_sid in mod.scope.scopes:
                ref = mod.scope.resolve_name(name, fn_sid)
                if ref.kind == "builtin":
                    return True
        return False

    # Strict fail-closed allowlist: only explicitly verified expression and statement
    # AST node types may return False. Every unhandled or newly added Python AST node
    # defaults to True so Tier 1a safely falls back instead of leaking unsound proofs.
    def _expr_may_raise(node: ast.AST, ltypes: dict[str, StaticType], bound: set[str]) -> bool:
        if isinstance(node, ast.Constant):
            return False
        if isinstance(node, ast.Name):
            return not (isinstance(node.ctx, ast.Load) and _name_is_bound(node.id, ltypes, bound))
        if isinstance(node, ast.BinOp):
            return (
                _binop_may_raise(node.op, node.left, node.right, mod, fn_sid, cfg, ltypes)
                or _expr_may_raise(node.left, ltypes, bound)
                or _expr_may_raise(node.right, ltypes, bound)
            )
        if isinstance(node, ast.UnaryOp):
            if _expr_may_raise(node.operand, ltypes, bound):
                return True
            ot = _infer_expr_type_flow(node.operand, mod, fn_sid, cfg, ltypes)
            if isinstance(node.op, ast.Not):
                return False
            if isinstance(node.op, ast.Invert):
                return not isinstance(ot, _INT_LIKE_TYPES)
            if isinstance(node.op, (ast.UAdd, ast.USub)):
                return not isinstance(ot, _NUMERIC_TYPES)
            return True
        if isinstance(node, ast.BoolOp):
            if not isinstance(node.op, (ast.And, ast.Or)):
                return True
            return any(_expr_may_raise(v, ltypes, bound) for v in node.values)
        if isinstance(node, ast.Compare):
            if _expr_may_raise(node.left, ltypes, bound):
                return True
            left_expr = node.left
            for op, comp in zip(node.ops, node.comparators):
                if _expr_may_raise(comp, ltypes, bound):
                    return True
                lt = _infer_expr_type_flow(left_expr, mod, fn_sid, cfg, ltypes)
                rt = _infer_expr_type_flow(comp, mod, fn_sid, cfg, ltypes)
                if isinstance(op, (ast.Lt, ast.LtE, ast.Gt, ast.GtE)):
                    compat = (
                        (isinstance(lt, _NUMERIC_TYPES) and isinstance(rt, _NUMERIC_TYPES))
                        or (isinstance(lt, StrType) and isinstance(rt, StrType))
                        or (isinstance(lt, BytesType) and isinstance(rt, BytesType))
                    )
                    if not compat:
                        return True
                elif isinstance(op, (ast.In, ast.NotIn)):
                    byte_lhs_ok = isinstance(lt, (BoolType, BytesType)) or (
                        isinstance(lt, IntType)
                        and type(lval := eval_numeric_literal(left_expr)) is int
                        and 0 <= lval <= 255
                    )
                    compat = (
                        (isinstance(rt, StrType) and isinstance(lt, StrType))
                        or (isinstance(rt, BytesType) and byte_lhs_ok)
                        or isinstance(rt, (ListType, TupleType, EmptyListType))
                        or (
                            isinstance(rt, (SetType, FrozenSetType, DictType, EmptyDictType))
                            and _is_provably_hashable_type(lt)
                        )
                    )
                    if not compat:
                        return True
                elif not isinstance(op, (ast.Eq, ast.NotEq, ast.Is, ast.IsNot)):
                    return True
                left_expr = comp
            return False
        if isinstance(node, ast.IfExp):
            return (
                _expr_may_raise(node.test, ltypes, bound)
                or _expr_may_raise(node.body, ltypes, bound)
                or _expr_may_raise(node.orelse, ltypes, bound)
            )
        if isinstance(node, (ast.List, ast.Tuple)):
            return any(_expr_may_raise(e, ltypes, bound) for e in node.elts)
        if isinstance(node, ast.Set):
            for elt in node.elts:
                if _expr_may_raise(elt, ltypes, bound):
                    return True
                if not _is_provably_hashable_type(_infer_expr_type_flow(elt, mod, fn_sid, cfg, ltypes)):
                    return True
            return False
        if isinstance(node, ast.Dict):
            for k, v in zip(node.keys, node.values):
                if k is None:
                    return True
                if _expr_may_raise(k, ltypes, bound) or _expr_may_raise(v, ltypes, bound):
                    return True
                if not _is_provably_hashable_type(_infer_expr_type_flow(k, mod, fn_sid, cfg, ltypes)):
                    return True
            return False
        if isinstance(node, ast.Subscript):
            if not isinstance(node.ctx, ast.Load):
                return True
            if not isinstance(node.slice, ast.Slice):
                return True
            if _expr_may_raise(node.value, ltypes, bound):
                return True
            val_t = _infer_expr_type_flow(node.value, mod, fn_sid, cfg, ltypes)
            if not isinstance(
                val_t,
                (ListType, EmptyListType, TupleType, StrType, BytesType, SequenceType),
            ):
                return True
            for bound_expr in (node.slice.lower, node.slice.upper, node.slice.step):
                if bound_expr is not None:
                    if _expr_may_raise(bound_expr, ltypes, bound):
                        return True
                    if not isinstance(
                        _infer_expr_type_flow(bound_expr, mod, fn_sid, cfg, ltypes),
                        _INT_LIKE_TYPES,
                    ):
                        return True
            if node.slice.step is not None:
                step = eval_numeric_literal(node.slice.step)
                if type(step) is not int or step == 0:
                    return True
            return False
        if isinstance(node, ast.Call):
            if not _is_total_call(node, mod, fn_sid, callgraph, cfg, ltypes):
                return True
            if not isinstance(node.func, ast.Name):
                return True
            for arg in node.args:
                if _expr_may_raise(arg, ltypes, bound):
                    return True
            for kw in node.keywords:
                if kw.arg is None or _expr_may_raise(kw.value, ltypes, bound):
                    return True
            return False
        if isinstance(node, ast.NamedExpr):
            # Reject walrus expressions so short-circuiting cannot corrupt `bound`.
            return True
        if isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp)):
            comp_ltypes = dict(ltypes)
            comp_bound = set(bound)
            for gen in node.generators:
                if gen.is_async:
                    return True
                if not isinstance(gen.target, ast.Name):
                    return True
                if _expr_may_raise(gen.iter, comp_ltypes, comp_bound):
                    return True
                is_range_gen = (
                    isinstance(gen.iter, ast.Call)
                    and _is_total_range_call(gen.iter, mod, fn_sid, cfg, comp_ltypes)
                )
                if is_range_gen:
                    comp_bound.add(gen.target.id)
                    comp_ltypes[gen.target.id] = INT_T
                else:
                    iter_t = _infer_expr_type_flow(gen.iter, mod, fn_sid, cfg, comp_ltypes)
                    if not isinstance(iter_t, _ITERABLE_TYPES):
                        return True
                    comp_bound.add(gen.target.id)
                    if isinstance(iter_t, (ListType, SetType, FrozenSetType, SequenceType)):
                        comp_ltypes[gen.target.id] = iter_t.elem
                    elif isinstance(iter_t, StrType):
                        comp_ltypes[gen.target.id] = STR_T
                    elif isinstance(iter_t, BytesType):
                        comp_ltypes[gen.target.id] = INT_T
                    elif isinstance(iter_t, DictType):
                        comp_ltypes[gen.target.id] = iter_t.key
                    else:
                        comp_ltypes.pop(gen.target.id, None)
                for if_e in gen.ifs:
                    if _expr_may_raise(if_e, comp_ltypes, comp_bound):
                        return True
            if isinstance(node, ast.DictComp):
                if _expr_may_raise(node.key, comp_ltypes, comp_bound) or _expr_may_raise(
                    node.value, comp_ltypes, comp_bound
                ):
                    return True
                return not _is_provably_hashable_type(
                    _infer_expr_type_flow(node.key, mod, fn_sid, cfg, comp_ltypes)
                )
            if _expr_may_raise(node.elt, comp_ltypes, comp_bound):
                return True
            if isinstance(node, ast.SetComp):
                return not _is_provably_hashable_type(
                    _infer_expr_type_flow(node.elt, mod, fn_sid, cfg, comp_ltypes)
                )
            return False
        return True

    def _walk_stmts(body: Sequence[ast.stmt], ltypes: dict[str, StaticType], bound: set[str]) -> bool:
        for stmt in body:
            if isinstance(stmt, ast.Pass):
                continue
            if isinstance(stmt, ast.Expr):
                if _expr_may_raise(stmt.value, ltypes, bound):
                    return True
                continue
            if isinstance(stmt, ast.Return):
                if stmt.value is not None and _expr_may_raise(stmt.value, ltypes, bound):
                    return True
                continue
            if isinstance(stmt, ast.Assign):
                if _expr_may_raise(stmt.value, ltypes, bound):
                    return True
                if any(not isinstance(tgt, ast.Name) for tgt in stmt.targets):
                    return True
                if len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
                    bound.add(stmt.targets[0].id)
                    vt = _infer_expr_type_flow(stmt.value, mod, fn_sid, cfg, ltypes)
                    if vt is not None:
                        ltypes[stmt.targets[0].id] = vt
                    else:
                        ltypes.pop(stmt.targets[0].id, None)
                else:
                    for tgt in stmt.targets:
                        for sub in ast.walk(tgt):
                            if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store):
                                bound.add(sub.id)
                                ltypes.pop(sub.id, None)
                continue
            if isinstance(stmt, ast.AnnAssign):
                if not isinstance(stmt.target, ast.Name):
                    return True
                if stmt.value is not None and _expr_may_raise(stmt.value, ltypes, bound):
                    return True
                if stmt.value is not None:
                    bound.add(stmt.target.id)
                    vt = _infer_expr_type_flow(stmt.value, mod, fn_sid, cfg, ltypes)
                    if vt is not None:
                        ltypes[stmt.target.id] = vt
                    else:
                        ltypes.pop(stmt.target.id, None)
                else:
                    ltypes.pop(stmt.target.id, None)
                continue
            if isinstance(stmt, ast.AugAssign):
                if not isinstance(stmt.target, ast.Name):
                    return True
                if not _name_is_bound(stmt.target.id, ltypes, bound):
                    return True
                if _expr_may_raise(stmt.value, ltypes, bound):
                    return True
                if _binop_may_raise(stmt.op, stmt.target, stmt.value, mod, fn_sid, cfg, ltypes):
                    return True
                bound.add(stmt.target.id)
                res_t = _infer_expr_type_flow(
                    ast.BinOp(left=stmt.target, op=stmt.op, right=stmt.value),
                    mod,
                    fn_sid,
                    cfg,
                    ltypes,
                )
                if res_t is not None:
                    ltypes[stmt.target.id] = res_t
                else:
                    ltypes.pop(stmt.target.id, None)
                continue
            if isinstance(stmt, ast.If):
                if _expr_may_raise(stmt.test, ltypes, bound):
                    return True
                t_types = dict(ltypes)
                t_bound = set(bound)
                if _walk_stmts(stmt.body, t_types, t_bound):
                    return True
                f_types = dict(ltypes)
                f_bound = set(bound)
                if _walk_stmts(stmt.orelse, f_types, f_bound):
                    return True
                merged = {k: v for k, v in t_types.items() if f_types.get(k) == v}
                ltypes.clear()
                ltypes.update(merged)
                bound.clear()
                bound.update(t_bound & f_bound)
                continue
            if isinstance(stmt, ast.For):
                if _expr_may_raise(stmt.iter, ltypes, bound):
                    return True
                is_range_loop = (
                    isinstance(stmt.iter, ast.Call)
                    and _is_total_range_call(stmt.iter, mod, fn_sid, cfg, ltypes)
                    and isinstance(stmt.target, ast.Name)
                )
                if not is_range_loop:
                    return True
                assert isinstance(stmt.target, ast.Name)
                body_types = dict(ltypes)
                body_bound = set(bound)
                target_name = stmt.target.id
                body_types[target_name] = INT_T
                body_bound.add(target_name)
                # Pre-invalidate loop-modified variables whose loop body assigns a non-matching/unknown type.
                non_assign_mod_names, deleted_names = _collect_non_assign_modified_names(stmt.body)
                non_assign_mod_names.discard(target_name)
                deleted_names.discard(target_name)
                for dname in deleted_names:
                    body_bound.discard(dname)
                    body_types.pop(dname, None)
                mod_names = _collect_assigned_names(stmt.body)
                mod_names.discard(target_name)
                assigns = _collect_assign_stmts(stmt.body)
                changed = True
                while changed:
                    changed = False
                    for mname in sorted(mod_names):
                        if mname in non_assign_mod_names:
                            if body_types.pop(mname, None) is not None:
                                changed = True
                            continue
                        cur_t = body_types.get(mname)
                        if cur_t is None:
                            continue
                        preserved = True
                        matched_any = False
                        for asgn in assigns:
                            if isinstance(asgn, ast.Assign):
                                if any(
                                    isinstance(s, ast.Name) and isinstance(s.ctx, ast.Store) and s.id == mname
                                    for t in asgn.targets
                                    for s in ast.walk(t)
                                ):
                                    matched_any = True
                                    if not (
                                        len(asgn.targets) == 1
                                        and isinstance(asgn.targets[0], ast.Name)
                                        and _infer_expr_type_flow(asgn.value, mod, fn_sid, cfg, body_types) == cur_t
                                    ):
                                        preserved = False
                                        break
                            elif isinstance(asgn, ast.AnnAssign):
                                if isinstance(asgn.target, ast.Name) and asgn.target.id == mname:
                                    matched_any = True
                                    if (
                                        asgn.value is None
                                        or _infer_expr_type_flow(asgn.value, mod, fn_sid, cfg, body_types) != cur_t
                                    ):
                                        preserved = False
                                        break
                            elif isinstance(asgn, ast.AugAssign):
                                if isinstance(asgn.target, ast.Name) and asgn.target.id == mname:
                                    matched_any = True
                                    res_t = _infer_expr_type_flow(
                                        ast.BinOp(left=asgn.target, op=asgn.op, right=asgn.value),
                                        mod,
                                        fn_sid,
                                        cfg,
                                        body_types,
                                    )
                                    if res_t != cur_t:
                                        preserved = False
                                        break
                        if not preserved or not matched_any:
                            body_types.pop(mname, None)
                            changed = True
                if _walk_stmts(stmt.body, body_types, body_bound):
                    return True
                orelse_types = {k: v for k, v in ltypes.items() if body_types.get(k) == v}
                orelse_bound = set(bound) & body_bound
                if _walk_stmts(stmt.orelse, orelse_types, orelse_bound):
                    return True
                ltypes.clear()
                ltypes.update(orelse_types)
                bound.clear()
                bound.update(orelse_bound)
                continue
            return True
        return False

    if joint is not None:
        dmap = joint.as_dict()
        initial_types: dict[str, StaticType] = {}
        for name, typ in cfg.param_types.items():
            base = name.split("$", 1)[0]
            if base in dmap:
                eff_t = _intersect_param_type(typ, dmap[base])
                if eff_t is not None:
                    initial_types[name] = eff_t
            elif not isinstance(typ, OptionalType):
                initial_types[name] = typ
    else:
        initial_types = {
            name: typ for name, typ in cfg.param_types.items() if not isinstance(typ, OptionalType)
        }
    initial_bound: set[str] = {name.split("$", 1)[0] for name in cfg.param_types}
    return _walk_stmts(stmts, initial_types, initial_bound)


def _try_exact_uniform_interval(
    *,
    fn: ParsedFunction,
    mod: ParsedModule,
    joint: JointDist,
    percentile: float,
    target_frac: Fraction,
    target: BigO,
    size_map: Mapping[str, str],
    callgraph: CallGraph,
    stubs: StubRegistry,
    timeout_ms: int,
    bmc_depth: int,
    active_cfg: SSACFG,
    cfgs: Mapping[str, SSACFG] | None,
    loc: SourceLocation,
) -> CheckResult | None:
    """Compute exact rational Lebesgue measure for top-level 1-D ``Uniform(a, b)`` branches."""
    fn_key = callgraph.key_for_function(fn)
    if callgraph.is_recursive(fn_key):
        return None
    if active_cfg.unsupported_stmts():
        return None
    if fn.get_guarantees(GuaranteeKind.REQUIRES):
        return None

    dmap = joint.as_dict()
    uniform_params = {k: v for k, v in dmap.items() if isinstance(v, Uniform) and v.high > v.low}
    if not uniform_params or not fn.node.body:
        return None

    body = [
        s
        for s in fn.node.body
        if not (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant) and isinstance(s.value.value, str))
    ]
    if len(body) == 1 and isinstance(body[0], ast.If):
        if_stmt = body[0]
        t_stmts: Sequence[ast.stmt] = if_stmt.body
        f_stmts: Sequence[ast.stmt] = if_stmt.orelse
    elif (
        len(body) >= 2
        and isinstance(body[0], ast.If)
        and not body[0].orelse
        and body[0].body
        and isinstance(body[0].body[-1], (ast.Return, ast.Raise))
    ):
        if_stmt = body[0]
        t_stmts = if_stmt.body
        f_stmts = body[1:]
    else:
        return None

    fn_sid = id(fn.node)
    if (
        _stmts_may_raise_at_runtime([ast.Expr(value=if_stmt.test)], mod, fn_sid, callgraph, active_cfg, joint=joint)
        or _stmts_may_raise_at_runtime(t_stmts, mod, fn_sid, callgraph, active_cfg, joint=joint)
        or _stmts_may_raise_at_runtime(f_stmts, mod, fn_sid, callgraph, active_cfg, joint=joint)
    ):
        return None

    interval = _extract_1d_threshold(if_stmt.test, uniform_params)
    if interval is None:
        return None
    pname, lo_t, hi_t = interval
    dist = uniform_params[pname]

    dist_lo = _to_exact_fraction(dist.low)
    dist_hi = _to_exact_fraction(dist.high)
    width = dist_hi - dist_lo
    if width <= 0:
        return None
    ov_lo = dist_lo if lo_t is None else max(lo_t, dist_lo)
    ov_hi = dist_hi if hi_t is None else min(hi_t, dist_hi)
    overlap = max(Fraction(0), ov_hi - ov_lo)
    p_true = overlap / width
    p_false = Fraction(1) - p_true

    var_sizes: dict[str, BigO | None] = {}
    unbounded_vars: set[str] = set()
    for p, pd in dmap.items():
        if _is_dist_zero_constant(pd):
            var_sizes[p] = BigO.constant()
        elif isinstance(pd, (Uniform, Normal)):
            var_sizes[p] = None
        else:
            var_sizes[p] = _var_bigo(size_map.get(p, p))
            if _is_dist_unbounded_positive(pd):
                unbounded_vars.add(p)

    t_cost = infer_stmts_complexity(
        t_stmts,
        fn=fn,
        mod=mod,
        size_map=size_map,
        callgraph=callgraph,
        stubs=stubs,
        timeout_ms=timeout_ms,
        bmc_depth=bmc_depth,
        hints=[],
        cfg=active_cfg,
        cfgs=cfgs,
        var_sizes=var_sizes,
        active=frozenset({fn_key}),
        target_vars=target.variables(),
        unbounded_vars=frozenset(unbounded_vars),
    )
    f_cost = infer_stmts_complexity(
        f_stmts,
        fn=fn,
        mod=mod,
        size_map=size_map,
        callgraph=callgraph,
        stubs=stubs,
        timeout_ms=timeout_ms,
        bmc_depth=bmc_depth,
        hints=[],
        cfg=active_cfg,
        cfgs=cfgs,
        var_sizes=var_sizes,
        active=frozenset({fn_key}),
        target_vars=target.variables(),
        unbounded_vars=frozenset(unbounded_vars),
    )
    if t_cost is None or f_cost is None:
        return None

    prob_within = (p_true if t_cost.upper <= target else Fraction(0)) + (
        p_false if f_cost.upper <= target else Fraction(0)
    )
    if prob_within >= target_frac:
        prob_f = float(prob_within)
        return CheckResult(
            function=fn.name,
            qualname=fn.qualname,
            guarantee="percentile_complexity",
            outcome=Outcome.VERIFIED,
            proof_basis=ProofBasis.EXACT_SYMBOLIC_PROBABILITY,
            message=(
                f"Verified @percentile_complexity({percentile:.4g}, {target}): "
                f"exact probability mass P={prob_f:.6f} >= {percentile:.6f}."
            ),
            location=loc,
            details={
                "exact_probability": prob_f,
                "exact_probability_rational": f"{prob_within.numerator}/{prob_within.denominator}",
                "target_percentile": percentile,
                "bound": str(target),
            },
        )

    max_possible = (p_true if not (t_cost.lower > target) else Fraction(0)) + (
        p_false if not (f_cost.lower > target) else Fraction(0)
    )
    if max_possible < target_frac:
        max_f = float(max_possible)
        return CheckResult(
            function=fn.name,
            qualname=fn.qualname,
            guarantee="percentile_complexity",
            outcome=Outcome.REFUTED,
            proof_basis=ProofBasis.COUNTEREXAMPLE_STATIC,
            reason_code=ReasonCode.PERCENTILE_VIOLATED,
            message=(
                f"Refuted @percentile_complexity({percentile:.4g}, {target}): "
                f"exact probability mass within {target} is at most {max_f:.6f} < {percentile:.6f}."
            ),
            location=loc,
            counterexample=Counterexample(
                violating_value={"probability_within_bound": max_f, "required": percentile}
            ),
            details={
                "exact_probability": max_f,
                "exact_probability_rational": f"{max_possible.numerator}/{max_possible.denominator}",
                "target_percentile": percentile,
            },
        )
    return None


def _extract_1d_threshold(
    test: ast.expr, uniform_params: Mapping[str, Uniform]
) -> tuple[str, Fraction | None, Fraction | None] | None:
    if not isinstance(test, ast.Compare) or len(test.ops) != 1:
        return None
    left, op, right = test.left, test.ops[0], test.comparators[0]
    if isinstance(left, ast.Name) and left.id in uniform_params:
        c = _eval_finite_fraction(right)
        if c is None:
            return None
        if isinstance(op, (ast.Lt, ast.LtE)):
            return (left.id, None, c)
        if isinstance(op, (ast.Gt, ast.GtE)):
            return (left.id, c, None)
    if isinstance(right, ast.Name) and right.id in uniform_params:
        c = _eval_finite_fraction(left)
        if c is None:
            return None
        if isinstance(op, (ast.Lt, ast.LtE)):
            return (right.id, c, None)
        if isinstance(op, (ast.Gt, ast.GtE)):
            return (right.id, None, c)
    return None


def _eval_finite_fraction(node: ast.AST) -> Fraction | None:
    val = eval_numeric_literal(node)
    if val is None:
        return None
    if isinstance(val, float) and not math.isfinite(val):
        return None
    return _to_exact_fraction(val)


def _enumerate_exact_dist_pmf(
    dist: Distribution,
    exact_categoricals: Mapping[int, tuple[tuple[Any, Fraction], ...]],
    max_points: int,
) -> list[tuple[Any, Fraction]] | None:
    if isinstance(dist, DiscreteUniform):
        count = dist.high - dist.low + 1
        if count > max_points:
            return None
        p = Fraction(1, count)
        return [(v, p) for v in range(dist.low, dist.high + 1)]
    if isinstance(dist, Bernoulli):
        pf = _to_exact_fraction(dist.p)
        out: list[tuple[Any, Fraction]] = []
        if pf > 0:
            out.append((True, pf))
        if pf < 1:
            out.append((False, Fraction(1) - pf))
        return out if len(out) <= max_points else None
    if isinstance(dist, Categorical):
        if len(dist.entries) > max_points:
            return None
        raw = exact_categoricals.get(id(dist))
        if raw is not None:
            total = sum((w for _, w in raw), Fraction(0))
            if total <= 0:
                return None
            return [(k, w / total) for k, w in raw]
        pairs = [(k, _to_exact_fraction(p)) for k, p in dist.entries]
        total = sum((w for _, w in pairs), Fraction(0))
        if total <= 0:
            return None
        return [(k, w / total) for k, w in pairs]
    if isinstance(dist, ListDist):
        len_pmf = _enumerate_exact_dist_pmf(dist.length, exact_categoricals, max_points)
        elem_pmf = _enumerate_exact_dist_pmf(dist.element, exact_categoricals, max_points)
        if len_pmf is None or elem_pmf is None:
            return None
        out_lists: list[tuple[Any, Fraction]] = []
        k = len(elem_pmf)
        for length_val, p_len in len_pmf:
            if isinstance(length_val, bool) or not isinstance(length_val, int) or length_val < 0:
                return None
            if length_val == 0:
                if len(out_lists) + 1 > max_points:
                    return None
                out_lists.append(([], p_len))
                continue
            if k == 0:
                continue
            if k > 1 and length_val > 30:
                return None
            count = k**length_val
            if len(out_lists) + count > max_points:
                return None
            if k == 1:
                ev, pe = elem_pmf[0]
                if isinstance(ev, (int, float, bool, str, bytes, type(None))):
                    built = [ev] * length_val
                else:
                    built = [copy.deepcopy(ev) for _ in range(length_val)]
                prob = p_len if pe == 1 else p_len * (pe**length_val)
                out_lists.append((built, prob))
                continue
            acc: list[tuple[list[Any], Fraction]] = [([], p_len)]
            for _ in range(length_val):
                nxt: list[tuple[list[Any], Fraction]] = []
                for prefix, pp in acc:
                    for ev, pe in elem_pmf:
                        nxt.append(([*prefix, copy.deepcopy(ev)], pp * pe))
                acc = nxt
            out_lists.extend(acc)
        return out_lists
    return None


def _enumerate_exact_joint_pmf(
    joint: JointDist,
    exact_categoricals: Mapping[int, tuple[tuple[Any, Fraction], ...]],
    max_points: int = 1024,
) -> list[tuple[dict[str, Any], Fraction]] | None:
    acc: list[tuple[dict[str, Any], Fraction]] = [({}, Fraction(1))]
    for name, dist in joint.params:
        pmf = _enumerate_exact_dist_pmf(dist, exact_categoricals, max_points)
        if pmf is None:
            return None
        if len(acc) * len(pmf) > max_points:
            return None
        nxt: list[tuple[dict[str, Any], Fraction]] = []
        for base_map, base_p in acc:
            for val, p in pmf:
                merged = dict(base_map)
                merged[name] = copy.deepcopy(val)
                nxt.append((merged, base_p * p))
        acc = nxt
    return acc


def _try_exact_discrete_pmf(
    *,
    fn: ParsedFunction,
    mod: ParsedModule,
    pmf: Sequence[tuple[dict[str, Any], Fraction]],
    req_lams: Sequence[ast.Lambda],
    percentile: float,
    target_frac: Fraction,
    target: BigO,
    size_map: Mapping[str, str],
    callgraph: CallGraph,
    stubs: StubRegistry,
    max_steps: int,
    timeout_ms: int,
    bmc_depth: int,
    active_cfg: SSACFG,
    cfgs: Mapping[str, SSACFG] | None,
    while_cache: dict[int, BigO | None],
    loc: SourceLocation,
) -> CheckResult | None:
    valid_mass = Fraction(0)
    fast_mass = Fraction(0)
    slow_example: tuple[dict[str, Any], str] | None = None

    for sample, prob in pmf:
        sample_snap = copy.deepcopy(sample)
        req_res = _eval_requires_sample(
            req_lams, sample_snap, fn, mod, callgraph, stubs, cfgs=cfgs
        )
        if req_res.status == "reject":
            continue
        if req_res.status == "error":
            return _inconclusive(
                fn,
                loc,
                ReasonCode.INVALID_SPEC,
                f"@requires predicate raised during evaluation: {req_res.detail}",
                suggestion="Guard partial operations inside `@requires` (e.g. `n != 0 and 10 // n > 0`).",
                details={"sample": sample_snap},
            )
        if req_res.status in ("unsupported", "step_limit"):
            return None

        try:
            trace = run_safe_sample(
                fn,
                mod,
                sample_snap,
                size_map,
                callgraph,
                stubs,
                max_steps=max_steps,
                timeout_ms=timeout_ms,
                bmc_depth=bmc_depth,
                cfg=active_cfg,
                cfgs=cfgs,
                while_cache=while_cache,
            )
        except (InterpreterUnsupportedError, StepLimitExceededError):
            return None

        if trace.raised is not None:
            return _inconclusive(
                fn,
                loc,
                ReasonCode.UNHANDLED_RAISE,
                (
                    f"`{fn.qualname}` raised unhandled `{trace.raised}` during exact PMF evaluation "
                    f"on sample {sample_snap!r}."
                ),
                suggestion="Restrict inputs with `@requires(...)` or handle the exception in the function.",
                details={
                    "raised": trace.raised,
                    "sample": sample_snap,
                    "backend": "ssa_interpreter",
                },
            )

        valid_mass += prob
        if trace.executed_complexity <= target:
            fast_mass += prob
        elif slow_example is None:
            slow_example = (sample_snap, str(trace.executed_complexity))

    if valid_mass <= 0:
        return _inconclusive(
            fn,
            loc,
            ReasonCode.SPRT_UNDECIDED,
            f"No support points satisfied @requires across {len(pmf)} discrete point(s).",
            suggestion="Check that the input distribution assigns positive mass to inputs satisfying `@requires`.",
            details={"support_points": len(pmf), "valid_samples": 0},
        )

    cond_prob = fast_mass / valid_mass
    cond_f = float(cond_prob)
    if cond_prob >= target_frac:
        return CheckResult(
            function=fn.name,
            qualname=fn.qualname,
            guarantee="percentile_complexity",
            outcome=Outcome.VERIFIED,
            proof_basis=ProofBasis.EXACT_SYMBOLIC_PROBABILITY,
            message=(
                f"Verified @percentile_complexity({percentile:.4g}, {target}): "
                f"exact discrete probability P={cond_f:.6f} >= {percentile:.6f} "
                f"over {len(pmf)} support points."
            ),
            location=loc,
            details={
                "exact_probability": cond_f,
                "exact_probability_rational": f"{cond_prob.numerator}/{cond_prob.denominator}",
                "support_points": len(pmf),
                "target_percentile": percentile,
                "bound": str(target),
                "backend": "ssa_interpreter",
            },
        )
    return CheckResult(
        function=fn.name,
        qualname=fn.qualname,
        guarantee="percentile_complexity",
        outcome=Outcome.REFUTED,
        proof_basis=ProofBasis.COUNTEREXAMPLE_STATIC,
        reason_code=ReasonCode.PERCENTILE_VIOLATED,
        message=(
            f"Refuted @percentile_complexity({percentile:.4g}, {target}): "
            f"exact discrete probability P={cond_f:.6f} < {percentile:.6f}."
        ),
        location=loc,
        counterexample=Counterexample(
            inputs=slow_example[0] if slow_example else {},
            violating_value={
                "exact_probability": cond_f,
                "required": percentile,
                "slow_path_complexity": slow_example[1] if slow_example else None,
            },
        ),
        details={
            "exact_probability": cond_f,
            "exact_probability_rational": f"{cond_prob.numerator}/{cond_prob.denominator}",
            "support_points": len(pmf),
            "backend": "ssa_interpreter",
        },
    )


def _eval_requires_sample(
    req_lams: Sequence[ast.Lambda],
    sample: Mapping[str, Any],
    fn: ParsedFunction,
    mod: ParsedModule,
    callgraph: CallGraph,
    stubs: StubRegistry,
    *,
    compiled_ns: Mapping[str, Any] | None = None,
    cfgs: Mapping[str, SSACFG] | None = None,
    max_steps: int = 5_000,
) -> _ReqEvalResult:
    for lam in req_lams:
        try:
            verdict = eval_predicate_safe(
                lam, sample, fn, mod, callgraph, stubs, max_steps=max_steps, cfgs=cfgs
            )
        except StepLimitExceededError as exc:
            return _ReqEvalResult("step_limit", str(exc))
        except InterpreterUnsupportedError as exc:
            if compiled_ns is None:
                return _ReqEvalResult("unsupported", str(exc))
            try:
                verdict = eval_predicate_exec(
                    lam, sample, fn, compiled_ns=compiled_ns, max_steps=max_steps
                )
            except StepLimitExceededError as exec_exc:
                return _ReqEvalResult("step_limit", str(exec_exc))
            except InterpreterUnsupportedError as exec_exc:
                return _ReqEvalResult("unsupported", str(exec_exc))
        if verdict is None:
            return _ReqEvalResult("error", f"predicate `{ast.unparse(lam)}` raised a runtime exception.")
        if not verdict:
            return _ReqEvalResult("reject")
    return _ReqEvalResult("pass")


def _compute_sprt_bounds(
    percentile: float, cfg: _SprtConfig
) -> tuple[float, float, float, float, float, float, float] | None:
    """Return ``(p_low, p_high, eff_delta, upper_thr, lower_thr, inc_success, inc_fail)`` or ``None``."""
    p_high = percentile
    eff_delta = cfg.delta if cfg.delta < p_high else p_high * 0.5
    p_low = p_high - eff_delta
    if not (0.0 < p_low < p_high < 1.0):
        return None
    try:
        upper_thr = math.log((1.0 - cfg.beta) / cfg.alpha)
        lower_thr = math.log(cfg.beta / (1.0 - cfg.alpha))
        inc_success = math.log(p_high / p_low)
        inc_fail = math.log1p(-p_high) - math.log1p(-p_low)
    except (ValueError, ZeroDivisionError, OverflowError):
        return None
    if not all(math.isfinite(v) for v in (upper_thr, lower_thr, inc_success, inc_fail)):
        return None
    if not (upper_thr > 0.0 > lower_thr and inc_success > 0.0 and inc_fail < 0.0):
        return None
    return (p_low, p_high, eff_delta, upper_thr, lower_thr, inc_success, inc_fail)


def _sample_has_nonzero_size(sample: Mapping[str, Any]) -> bool:
    has_sized = False
    for val in sample.values():
        if isinstance(val, (list, tuple, dict, set, frozenset, str, bytes, bytearray)):
            has_sized = True
            if len(val) > 0:
                return True
        elif isinstance(val, int) and not isinstance(val, bool):
            has_sized = True
            if val != 0:
                return True
    return not has_sized


def _run_sprt(
    *,
    fn: ParsedFunction,
    mod: ParsedModule,
    joint: JointDist,
    req_lams: Sequence[ast.Lambda],
    percentile: float,
    target: BigO,
    size_map: Mapping[str, str],
    callgraph: CallGraph,
    stubs: StubRegistry,
    sprt_cfg: _SprtConfig,
    allow_exec: bool,
    max_steps: int,
    timeout_ms: int,
    bmc_depth: int,
    active_cfg: SSACFG,
    cfgs: Mapping[str, SSACFG] | None,
    while_cache: dict[int, BigO | None],
    loc: SourceLocation,
) -> CheckResult:
    """Run seeded Wald SPRT for ``H0: p >= p_high`` vs ``H1: p <= p_low``."""
    is_strict_all = percentile == 1.0
    p_low = 0.0
    p_high = 1.0
    eff_delta = sprt_cfg.delta
    upper_thr = float("inf")
    lower_thr = float("-inf")
    inc_success = 0.0
    inc_fail = 0.0

    if not is_strict_all:
        computed = _compute_sprt_bounds(percentile, sprt_cfg)
        if computed is None:
            return _inconclusive(
                fn,
                loc,
                ReasonCode.INVALID_SPEC,
                (
                    f"Cannot form valid SPRT hypothesis interval for percentile={percentile!r}, "
                    f"alpha={sprt_cfg.alpha!r}, beta={sprt_cfg.beta!r}, delta={sprt_cfg.delta!r}."
                ),
                suggestion="Choose a representable percentile strictly in (0, 1) and valid error bounds.",
            )
        p_low, p_high, eff_delta, upper_thr, lower_thr, inc_success, inc_fail = computed

    max_draws = sprt_cfg.max_samples * 5
    use_direct_exec = False
    compiled_ns: dict[str, Any] | None = None
    exceeding_c_lines: dict[int, str] = {}
    unknown_c_lines: dict[int, str] = {}
    watched_lines: dict[int, str] = {}
    stmt_const_factor = max(32.0, float(_count_function_stmts(fn, mod, callgraph)) * 4.0)

    def _base_details(n_valid_v: int, rate_v: float, backend_v: str) -> dict[str, Any]:
        info: dict[str, Any] = {
            "samples": n_valid_v,
            "empirical_rate": rate_v,
            "alpha": sprt_cfg.alpha,
            "beta": sprt_cfg.beta,
            "delta": sprt_cfg.delta,
            "seed": sprt_cfg.seed,
            "backend": backend_v,
        }
        if eff_delta != sprt_cfg.delta:
            info["effective_delta"] = eff_delta
        if backend_v == "direct_exec":
            info["module_executed"] = True
            info["non_asymptotic_caveat"] = _DIRECT_EXEC_CAVEAT
        return info

    def _switch_to_direct_exec(reason: str) -> CheckResult | None:
        nonlocal use_direct_exec, compiled_ns, exceeding_c_lines, unknown_c_lines, watched_lines
        if not allow_exec:
            return CheckResult(
                function=fn.name,
                qualname=fn.qualname,
                guarantee="percentile_complexity",
                outcome=Outcome.INCONCLUSIVE,
                proof_basis=ProofBasis.UNPROVEN_SUBSET,
                reason_code=ReasonCode.EXEC_DISABLED,
                message=(
                    f"Cannot run SPRT in safe SSA interpreter ({reason}); "
                    "direct Python execution is disabled by default."
                ),
                location=loc,
                hints=(
                    Hint(
                        code=ReasonCode.EXEC_DISABLED,
                        message=reason,
                        location=loc,
                        suggestion="Re-run with `--allow-exec` to opt into traced direct Python SPRT sampling.",
                    ),
                ),
            )
        try:
            compiled_ns = compile_module_for_exec(mod)
        except InterpreterUnsupportedError as exc:
            return _inconclusive(
                fn,
                loc,
                ReasonCode.UNSUPPORTED_CONSTRUCT,
                str(exc),
                suggestion="Ensure the module imports cleanly without top-level errors when using `--allow-exec`.",
            )
        exceeding_c_lines, unknown_c_lines = collect_unobservable_c_lines(
            fn, mod, size_map, target, callgraph, stubs, cfgs=cfgs
        )
        watched_lines = {**exceeding_c_lines, **unknown_c_lines}
        use_direct_exec = True
        return None

    rng = random.Random(sprt_cfg.seed)
    llr = 0.0
    n_valid = 0
    n_ok = 0
    n_draws = 0
    failing_sample: dict[str, Any] | None = None

    while n_valid < sprt_cfg.max_samples and n_draws < max_draws:
        n_draws += 1
        try:
            raw_sample = joint.sample(rng)
        except InvalidSpecError as exc:
            return _inconclusive(
                fn,
                loc,
                ReasonCode.INVALID_SPEC,
                f"Input distribution failed while sampling: {exc}",
                suggestion="Ensure all distribution parameters (such as `ListDist` length) are valid.",
            )
        sample_snap = copy.deepcopy(raw_sample)
        backend = "direct_exec" if use_direct_exec else "ssa_interpreter"

        # Evaluate @requires on EVERY sample in both ssa_interpreter and direct_exec modes.
        req_res = _eval_requires_sample(
            req_lams,
            sample_snap,
            fn,
            mod,
            callgraph,
            stubs,
            compiled_ns=compiled_ns if use_direct_exec else None,
            cfgs=cfgs,
        )
        if req_res.status == "reject":
            continue
        if req_res.status == "error":
            return _inconclusive(
                fn,
                loc,
                ReasonCode.INVALID_SPEC,
                f"@requires predicate raised during evaluation: {req_res.detail}",
                suggestion="Guard partial operations inside `@requires` (e.g. `n != 0 and 10 // n > 0`).",
                details={"sample": sample_snap, "backend": backend},
            )
        if req_res.status == "step_limit":
            return _inconclusive(
                fn,
                loc,
                ReasonCode.SPRT_UNDECIDED,
                f"@requires predicate exceeded step limit: {req_res.detail}",
                suggestion="Simplify `@requires` or restrict sampled input sizes.",
                details={"sample": sample_snap, "backend": backend},
            )
        if req_res.status == "unsupported":
            if not use_direct_exec:
                stop_res = _switch_to_direct_exec(req_res.detail)
                if stop_res is not None:
                    return stop_res
                # Reset RNG and SPRT accumulators so Bernoulli streams are never mixed.
                rng = random.Random(sprt_cfg.seed)
                llr = 0.0
                n_valid = 0
                n_ok = 0
                n_draws = 0
                failing_sample = None
                continue
            return _inconclusive(
                fn,
                loc,
                ReasonCode.UNSUPPORTED_CONSTRUCT,
                f"Cannot evaluate @requires predicate under --allow-exec: {req_res.detail}",
                suggestion="Use a standard lambda predicate referencing function parameters.",
                details={"backend": "direct_exec"},
            )

        if not use_direct_exec:
            try:
                trace = run_safe_sample(
                    fn,
                    mod,
                    sample_snap,
                    size_map,
                    callgraph,
                    stubs,
                    max_steps=max_steps,
                    timeout_ms=timeout_ms,
                    bmc_depth=bmc_depth,
                    cfg=active_cfg,
                    cfgs=cfgs,
                    while_cache=while_cache,
                )
            except StepLimitExceededError as exc:
                return _inconclusive(
                    fn,
                    loc,
                    ReasonCode.SPRT_UNDECIDED,
                    f"Safe interpreter hit step/allocation limit ({exc}).",
                    suggestion="Increase `max_steps` or narrow sampled input sizes.",
                    details={"sample": sample_snap, "backend": "ssa_interpreter"},
                )
            except InterpreterUnsupportedError as exc:
                stop_res = _switch_to_direct_exec(str(exc))
                if stop_res is not None:
                    return stop_res
                # Reset RNG and all SPRT accumulators so incompatible streams are never mixed.
                rng = random.Random(sprt_cfg.seed)
                llr = 0.0
                n_valid = 0
                n_ok = 0
                n_draws = 0
                failing_sample = None
                continue

            if trace.raised is not None:
                return _inconclusive(
                    fn,
                    loc,
                    ReasonCode.UNHANDLED_RAISE,
                    (
                        f"`{fn.qualname}` raised unhandled `{trace.raised}` during SPRT sampling "
                        f"on sample {sample_snap!r}."
                    ),
                    suggestion="Restrict inputs with `@requires(...)` or handle the exception in the function.",
                    details={"raised": trace.raised, "sample": sample_snap, "backend": "ssa_interpreter"},
                )
            within = trace.executed_complexity <= target
        else:
            assert compiled_ns is not None
            tick_budget = _exec_tick_budget(
                sample_snap,
                target,
                size_map,
                const_factor=stmt_const_factor,
                cap=max_steps * 4,
            )
            try:
                trace = run_exec_sample(
                    fn,
                    mod,
                    sample_snap,
                    compiled_ns=compiled_ns,
                    max_steps=max_steps,
                    watched_lines=watched_lines,
                )
            except InterpreterUnsupportedError as exc:
                return _inconclusive(
                    fn,
                    loc,
                    ReasonCode.UNSUPPORTED_CONSTRUCT,
                    str(exc),
                    suggestion="Use a top-level function or `@staticmethod` when running with `--allow-exec`.",
                    details={"backend": "direct_exec", "module_executed": True},
                )
            except StepLimitExceededError as exc:
                if tick_budget < max_steps:
                    within = False
                    trace = None
                else:
                    return _inconclusive(
                        fn,
                        loc,
                        ReasonCode.SPRT_UNDECIDED,
                        f"Direct execution hit step limit before reaching budget {tick_budget} ({exc}).",
                        suggestion="Increase `max_steps` or narrow sampled input sizes.",
                        details=_base_details(n_valid, (n_ok / n_valid) if n_valid else 0.0, "direct_exec"),
                    )
            else:
                if trace.raised is not None:
                    return _inconclusive(
                        fn,
                        loc,
                        ReasonCode.UNHANDLED_RAISE,
                        (
                            f"`{fn.qualname}` raised unhandled `{trace.raised}` during --allow-exec "
                            f"sampling on sample {sample_snap!r}."
                        ),
                        suggestion="Restrict inputs with `@requires(...)` or handle the exception in the function.",
                        details={
                            "raised": trace.raised,
                            "sample": sample_snap,
                            "backend": "direct_exec",
                            "module_executed": True,
                        },
                    )
                hit_unknown = [unknown_c_lines[ln] for ln in trace.hit_lines if ln in unknown_c_lines]
                if hit_unknown and _sample_has_nonzero_size(sample_snap):
                    return _inconclusive(
                        fn,
                        loc,
                        ReasonCode.COMPLEXITY_UNPROVEN,
                        (
                            "Direct line tracing cannot meter native C operation(s) with unbounded cost: "
                            + ", ".join(hit_unknown[:4])
                            + "."
                        ),
                        suggestion="Replace the unmodeled C operation or prove worst-case `@complexity` directly.",
                        details=_base_details(n_valid, (n_ok / n_valid) if n_valid else 0.0, "direct_exec"),
                    )
                hit_exceeding = [ln for ln in trace.hit_lines if ln in exceeding_c_lines]
                if hit_exceeding and _sample_has_nonzero_size(sample_snap):
                    within = False
                else:
                    within = trace.ticks <= tick_budget

        n_valid += 1
        if within:
            n_ok += 1
            if not is_strict_all:
                llr += inc_success
        else:
            if failing_sample is None:
                failing_sample = sample_snap
            if is_strict_all:
                rate = n_ok / n_valid
                return CheckResult(
                    function=fn.name,
                    qualname=fn.qualname,
                    guarantee="percentile_complexity",
                    outcome=Outcome.REFUTED,
                    proof_basis=ProofBasis.COUNTEREXAMPLE_SPRT,
                    reason_code=ReasonCode.PERCENTILE_VIOLATED,
                    message=(
                        f"Refuted @percentile_complexity(1, {target}): "
                        f"observed failing sample after {n_valid} valid sample(s) (empirical={rate:.4f} < 1.0000)."
                    ),
                    location=loc,
                    counterexample=Counterexample(
                        inputs=failing_sample,
                        violating_value={"empirical_rate": rate, "required": percentile, "samples": n_valid},
                    ),
                    details=_base_details(n_valid, rate, backend),
                )
            llr += inc_fail

        if not is_strict_all and llr >= upper_thr:
            rate = n_ok / n_valid
            return CheckResult(
                function=fn.name,
                qualname=fn.qualname,
                guarantee="percentile_complexity",
                outcome=Outcome.VERIFIED,
                proof_basis=ProofBasis.STATISTICAL_SPRT,
                message=(
                    f"Statistically Verified @percentile_complexity({percentile:.4g}, {target}): "
                    f"SPRT accepted H0 (p >= {p_high:.4g}) after {n_valid} samples "
                    f"(empirical={rate:.4f}, alpha={sprt_cfg.alpha}, beta={sprt_cfg.beta}, "
                    f"delta={eff_delta}, seed={sprt_cfg.seed})."
                ),
                location=loc,
                details=_base_details(n_valid, rate, backend),
            )
        if not is_strict_all and llr <= lower_thr:
            rate = n_ok / n_valid
            return CheckResult(
                function=fn.name,
                qualname=fn.qualname,
                guarantee="percentile_complexity",
                outcome=Outcome.REFUTED,
                proof_basis=ProofBasis.COUNTEREXAMPLE_SPRT,
                reason_code=ReasonCode.PERCENTILE_VIOLATED,
                message=(
                    f"Refuted @percentile_complexity({percentile:.4g}, {target}): "
                    f"SPRT rejected H0 (p <= {p_low:.4g}) after {n_valid} samples "
                    f"(empirical={rate:.4f} < {percentile:.4g})."
                ),
                location=loc,
                counterexample=Counterexample(
                    inputs=failing_sample or {},
                    violating_value={"empirical_rate": rate, "required": percentile, "samples": n_valid},
                ),
                details=_base_details(n_valid, rate, backend),
            )

    backend_final = "direct_exec" if use_direct_exec else "ssa_interpreter"
    if n_valid == 0:
        return CheckResult(
            function=fn.name,
            qualname=fn.qualname,
            guarantee="percentile_complexity",
            outcome=Outcome.INCONCLUSIVE,
            proof_basis=ProofBasis.UNPROVEN_SUBSET,
            reason_code=ReasonCode.SPRT_UNDECIDED,
            message=(
                f"Cannot verify @percentile_complexity({percentile:.4g}, {target}): "
                f"no sampled inputs satisfied @requires after {n_draws} draws."
            ),
            location=loc,
            hints=(
                Hint(
                    code=ReasonCode.SPRT_UNDECIDED,
                    message="No sampled inputs satisfied the @requires precondition(s).",
                    location=loc,
                    suggestion=(
                        "Ensure @input_dist assigns positive probability mass to inputs satisfying "
                        "@requires, or increase `max_samples`."
                    ),
                ),
            ),
            details={**_base_details(0, 0.0, backend_final), "draws": n_draws},
        )

    rate = n_ok / n_valid
    if is_strict_all:
        return CheckResult(
            function=fn.name,
            qualname=fn.qualname,
            guarantee="percentile_complexity",
            outcome=Outcome.INCONCLUSIVE,
            proof_basis=ProofBasis.UNPROVEN_SUBSET,
            reason_code=ReasonCode.SPRT_UNDECIDED,
            message=(
                f"Cannot verify @percentile_complexity(1, {target}): "
                f"all {n_valid} sampled inputs passed, but sampling alone cannot prove percentile=1.0."
            ),
            location=loc,
            hints=(
                Hint(
                    code=ReasonCode.SPRT_UNDECIDED,
                    message="Statistical sampling can refute percentile=1.0 via counterexample but cannot prove 100% coverage.",
                    location=loc,
                    suggestion="Use `@complexity(...)` for worst-case proof, or a finite discrete / 1-D Uniform distribution.",
                ),
            ),
            details=_base_details(n_valid, rate, backend_final),
        )

    return CheckResult(
        function=fn.name,
        qualname=fn.qualname,
        guarantee="percentile_complexity",
        outcome=Outcome.INCONCLUSIVE,
        proof_basis=ProofBasis.UNPROVEN_SUBSET,
        reason_code=ReasonCode.SPRT_UNDECIDED,
        message=(
            f"Cannot verify @percentile_complexity({percentile:.4g}, {target}): "
            f"SPRT did not reach decision boundary after {n_valid} valid samples (empirical={rate:.4f})."
        ),
        location=loc,
        hints=(
            Hint(
                code=ReasonCode.SPRT_UNDECIDED,
                message="Empirical rate falls within the SPRT indifference zone.",
                location=loc,
                suggestion="Increase `max_samples` or widen indifference margin `delta`.",
            ),
        ),
        details=_base_details(n_valid, rate, backend_final),
    )


def _count_function_stmts(fn: ParsedFunction, mod: ParsedModule, callgraph: CallGraph) -> int:
    """Count AST statement nodes in ``fn`` and direct non-recursive same-module helpers."""
    total = sum(1 for n in ast.walk(fn.node) if isinstance(n, ast.stmt))
    fn_key = callgraph.key_for_function(fn)
    visited = {fn_key}
    for callee_key in callgraph.workspace_callees(fn_key):
        if callee_key in visited:
            continue
        visited.add(callee_key)
        pair = callgraph.functions.get(callee_key)
        if pair is not None and pair[1].filename == mod.filename:
            total += sum(1 for n in ast.walk(pair[0].node) if isinstance(n, ast.stmt))
    return max(1, total)


def _param_concrete_size(val: Any) -> int:
    if isinstance(val, (list, tuple, dict, set, frozenset, str, bytes, bytearray)):
        return max(1, len(val))
    if isinstance(val, int) and not isinstance(val, bool):
        return max(1, abs(val))
    return 1


def _exec_tick_budget(
    sample: Mapping[str, Any],
    target: BigO,
    size_map: Mapping[str, str],
    *,
    const_factor: float = 32.0,
    cap: int = 200_000,
) -> int:
    """Compute a concrete traced line-step envelope scaled to AST size and ``target``."""
    var_sizes: dict[str, int] = {}
    fallback_size = 1
    for pname, val in sample.items():
        sz = _param_concrete_size(val)
        fallback_size = max(fallback_size, sz)
        sym = size_map.get(pname, pname)
        var_sizes[sym] = max(var_sizes.get(sym, 1), sz)
        var_sizes[pname] = max(var_sizes.get(pname, 1), sz)

    best = 0.0
    limit = float(cap)
    for term in target.terms:
        val = 1.0
        for vname, base in term.exp_bases:
            sz = var_sizes.get(vname, fallback_size)
            try:
                fbase = float(base)
                if fbase > 1.0 and sz * math.log2(fbase) > 60.0:
                    return cap
                val *= fbase**sz
            except OverflowError:
                return cap
            if val > limit:
                return cap
        for vname, p in term.poly_exps:
            sz = var_sizes.get(vname, fallback_size)
            try:
                fp = float(p)
                if sz > 1 and fp * math.log2(sz) > 60.0:
                    return cap
                val *= float(sz) ** fp
            except OverflowError:
                return cap
            if val > limit:
                return cap
        for vname, q in term.log_exps:
            sz = max(2, var_sizes.get(vname, fallback_size))
            try:
                val *= math.log2(sz) ** float(q)
            except OverflowError:
                return cap
            if val > limit:
                return cap
        best += val
        if best * const_factor >= limit:
            return cap
    base_min = max(32, int(const_factor))
    return min(cap, max(base_min, int(const_factor * best)))


def _expected_param_names(fn: ParsedFunction) -> list[str]:
    nodes = fn.iter_arg_nodes()
    if fn.has_implicit_receiver() and nodes:
        nodes = nodes[1:]
    return [a.arg for a in nodes]


def _validate_dist_structure(dist: Distribution) -> str | None:
    if isinstance(dist, ListDist):
        ln = dist.length
        if isinstance(ln, DiscreteUniform):
            if ln.low < 0:
                return "ListDist length cannot be negative."
        elif isinstance(ln, Geometric):
            pass
        elif isinstance(ln, Categorical):
            for k, _ in ln.entries:
                if isinstance(k, bool) or not isinstance(k, int) or k < 0:
                    return f"ListDist length Categorical key must be a non-negative int, got {k!r}."
        else:
            return f"ListDist length must produce non-negative integers, got {type(ln).__name__}."
        return _validate_dist_structure(dist.element)
    if isinstance(dist, JointDist):
        for _, sub in dist.params:
            err = _validate_dist_structure(sub)
            if err is not None:
                return err
    return None


def _validate_param_key_set(
    expected: Sequence[str],
    actual: Mapping[str, Distribution],
    loc: SourceLocation,
    source_desc: str,
) -> Hint | None:
    expected_set = set(expected)
    actual_set = set(actual)
    extra = sorted(actual_set - expected_set)
    if extra:
        return Hint(
            code=ReasonCode.UNKNOWN_PARAM,
            message=f"Unknown parameter(s) in {source_desc}: {', '.join(extra)}.",
            location=loc,
            suggestion=f"Expected parameter(s): {', '.join(expected) or '(none)'}.",
        )
    missing = [p for p in expected if p not in actual_set]
    if missing:
        return Hint(
            code=ReasonCode.MISSING_DISTRIBUTION,
            message=f"Missing input distribution for parameter(s): {', '.join(missing)}.",
            location=loc,
            suggestion=f"Add {', '.join(f'{m}=...' for m in missing)} to the input distribution.",
        )
    return None


def _dist_value_static_type(dist: Distribution) -> StaticType:
    """Return the static type of values sampled from ``dist``."""
    if isinstance(dist, (DiscreteUniform, Geometric)):
        return IntType()
    if isinstance(dist, (Uniform, Normal)):
        return FloatType()
    if isinstance(dist, Bernoulli):
        return BoolType()
    if isinstance(dist, ListDist):
        return ListType(_dist_value_static_type(dist.element))
    if isinstance(dist, Categorical):
        keys = [k for k, _ in dist.entries]
        if not keys:
            return UnknownType()
        if all(type(k) is bool for k in keys):
            return BoolType()
        if all(type(k) is int for k in keys):
            return IntType()
        if all(type(k) is float for k in keys):
            return FloatType()
        if all(type(k) is str for k in keys):
            return StrType()
        if all(type(k) is bytes for k in keys):
            return BytesType()
        if all(k is None for k in keys):
            return NoneType()
        return UnknownType()
    return UnknownType()


def _categorical_key_compatible(key: Any, ann: StaticType) -> bool:
    if isinstance(ann, (UnknownType, TopType)):
        return True
    if isinstance(ann, OptionalType):
        return key is None or _categorical_key_compatible(key, ann.inner)
    if key is None:
        return isinstance(ann, NoneType)
    if type(key) is bool:
        return isinstance(ann, (BoolType, IntType))
    if type(key) is int:
        return isinstance(ann, (IntType, FloatType))
    if type(key) is float:
        return isinstance(ann, FloatType)
    if type(key) is str:
        return isinstance(ann, StrType)
    if type(key) is bytes:
        return isinstance(ann, BytesType)
    return False


def _dist_compatible_with_type(dist: Distribution, ann: StaticType | None) -> bool:
    """Check whether values sampled from ``dist`` are compatible with ``ann``."""
    if ann is None or isinstance(ann, (UnknownType, TopType)):
        return True
    if isinstance(ann, OptionalType):
        if isinstance(dist, Categorical):
            return all(
                k is None or _categorical_key_compatible(k, ann.inner) for k, _ in dist.entries
            )
        return _dist_compatible_with_type(dist, ann.inner)
    if isinstance(dist, Categorical):
        return all(_categorical_key_compatible(k, ann) for k, _ in dist.entries)
    if isinstance(dist, (DiscreteUniform, Geometric)):
        return isinstance(ann, (IntType, FloatType))
    if isinstance(dist, (Uniform, Normal)):
        return isinstance(ann, FloatType)
    if isinstance(dist, Bernoulli):
        return isinstance(ann, (BoolType, IntType))
    if isinstance(dist, ListDist):
        return isinstance(ann, ListType) and _dist_compatible_with_type(dist.element, ann.elem)
    return False


def _intersect_param_type(ann: StaticType | None, dist: Distribution) -> StaticType | None:
    """Return the narrower static type guaranteed by both ``ann`` and ``dist``, or ``None`` on mismatch."""
    dt = _dist_value_static_type(dist)
    if isinstance(dt, (UnknownType, TopType)):
        return None
    if ann is None or isinstance(ann, (UnknownType, TopType)):
        return dt
    if isinstance(ann, OptionalType):
        if isinstance(dt, NoneType):
            return None
        ann = ann.inner
    if ann == dt:
        return dt
    if isinstance(dt, IntType) and isinstance(ann, FloatType):
        return dt
    if isinstance(dt, BoolType) and isinstance(ann, IntType):
        return dt
    if isinstance(dt, ListType) and isinstance(ann, ListType) and isinstance(dist, ListDist):
        inner = _intersect_param_type(ann.elem, dist.element)
        return ListType(inner) if inner is not None else ListType(UnknownType())
    return None


def _validate_joint_param_types(
    joint: JointDist,
    param_types: Mapping[str, StaticType] | None,
    loc: SourceLocation,
) -> Hint | None:
    if param_types is None:
        return None
    for pname, pdist in joint.as_dict().items():
        ann = param_types.get(pname)
        if not _dist_compatible_with_type(pdist, ann):
            return Hint(
                code=ReasonCode.INVALID_SPEC,
                message=(
                    f"Distribution `{type(pdist).__name__}` for parameter `{pname}` "
                    f"is incompatible with type annotation `{ann}`."
                ),
                location=loc,
                suggestion=(
                    f"Use a distribution matching `{pname}`'s annotated type or update the annotation."
                ),
            )
    return None


def _resolve_joint_distribution(
    fn: ParsedFunction,
    spec: ParsedGuarantee,
    *,
    param_types: Mapping[str, StaticType] | None = None,
) -> tuple[_ParsedDistBundle | None, Hint | None]:
    loc = spec.location
    pnames = _expected_param_names(fn)
    input_dists = fn.get_guarantees(GuaranteeKind.INPUT_DIST)

    if spec.dist_ast is not None and input_dists:
        return (
            None,
            Hint(
                code=ReasonCode.INVALID_SPEC,
                message="Both @percentile_complexity(..., dist=...) and @input_dist are specified.",
                location=loc,
                suggestion="Provide the distribution in only one decorator.",
            ),
        )

    exact_cats: dict[int, tuple[tuple[Any, Fraction], ...]] = {}

    if input_dists:
        mapping: dict[str, Distribution] = {}
        for id_spec in input_dists:
            for pname, d_ast in id_spec.input_dist_asts:
                if pname in mapping:
                    return (
                        None,
                        Hint(
                            code=ReasonCode.INVALID_SPEC,
                            message=f"Duplicate `@input_dist` declaration for parameter `{pname}`.",
                            location=id_spec.location,
                            suggestion=f"Declare `{pname}=...` only once across `@input_dist` decorators.",
                        ),
                    )
                d, parse_err = _parse_dist_ast(d_ast, exact_cats)
                if d is None:
                    code = ReasonCode.INVALID_SPEC if parse_err else ReasonCode.UNSUPPORTED_DISTRIBUTION
                    msg = (
                        f"Invalid distribution `{ast.unparse(d_ast)}` for `{pname}`: {parse_err}"
                        if parse_err
                        else f"Unsupported distribution expression `{ast.unparse(d_ast)}` for `{pname}`."
                    )
                    return (
                        None,
                        Hint(
                            code=code,
                            message=msg,
                            location=id_spec.location,
                            suggestion="Use DiscreteUniform, Uniform, Bernoulli, Categorical, Normal, Geometric, or ListDist.",
                        ),
                    )
                struct_err = _validate_dist_structure(d)
                if struct_err is not None:
                    return (
                        None,
                        Hint(
                            code=ReasonCode.INVALID_SPEC,
                            message=f"Invalid distribution for `{pname}`: {struct_err}",
                            location=id_spec.location,
                            suggestion="Use a non-negative integer distribution for `ListDist` length.",
                        ),
                    )
                mapping[pname] = d
        key_err = _validate_param_key_set(pnames, mapping, loc, "`@input_dist`")
        if key_err is not None:
            return (None, key_err)
        if not mapping:
            return (
                None,
                Hint(
                    code=ReasonCode.INVALID_SPEC,
                    message=f"Function `{fn.qualname}` has no explicit parameters for `@input_dist`.",
                    location=loc,
                    suggestion="Use `@complexity(...)` for zero-parameter functions.",
                ),
            )
        joint = JointDist(mapping)
        type_err = _validate_joint_param_types(joint, param_types, loc)
        if type_err is not None:
            return (None, type_err)
        return (_ParsedDistBundle(joint, exact_cats), None)

    if spec.dist_ast is not None:
        d, parse_err = _parse_dist_ast(spec.dist_ast, exact_cats)
        if d is None:
            code = ReasonCode.INVALID_SPEC if parse_err else ReasonCode.UNSUPPORTED_DISTRIBUTION
            msg = (
                f"Invalid distribution `{ast.unparse(spec.dist_ast)}`: {parse_err}"
                if parse_err
                else f"Unsupported distribution `{ast.unparse(spec.dist_ast)}`."
            )
            return (
                None,
                Hint(
                    code=code,
                    message=msg,
                    location=loc,
                    suggestion="Use JointDist or a standard Distribution from `guarantees`.",
                ),
            )
        struct_err = _validate_dist_structure(d)
        if struct_err is not None:
            return (
                None,
                Hint(
                    code=ReasonCode.INVALID_SPEC,
                    message=f"Invalid distribution: {struct_err}",
                    location=loc,
                    suggestion="Use a non-negative integer distribution for `ListDist` length.",
                ),
            )
        if isinstance(d, JointDist):
            key_err = _validate_param_key_set(pnames, d.as_dict(), loc, "`JointDist`")
            if key_err is not None:
                return (None, key_err)
            type_err = _validate_joint_param_types(d, param_types, loc)
            if type_err is not None:
                return (None, type_err)
            return (_ParsedDistBundle(d, exact_cats), None)
        if len(pnames) == 1:
            joint = JointDist({pnames[0]: d})
            type_err = _validate_joint_param_types(joint, param_types, loc)
            if type_err is not None:
                return (None, type_err)
            return (_ParsedDistBundle(joint, exact_cats), None)
        return (
            None,
            Hint(
                code=ReasonCode.MISSING_DISTRIBUTION,
                message=f"Single distribution passed for {len(pnames)}-parameter function `{fn.qualname}`.",
                location=loc,
                suggestion="Wrap per-parameter distributions in `JointDist({...})` or use `@input_dist(...)`.",
            ),
        )

    return (
        None,
        Hint(
            code=ReasonCode.MISSING_DISTRIBUTION,
            message="No input distribution provided for @percentile_complexity.",
            location=loc,
            suggestion="Pass `dist=...` or attach `@input_dist(param=...)`.",
        ),
    )


def _strict_int_lit(node: ast.AST | None) -> int | None:
    if node is None:
        return None
    val = eval_numeric_literal(node)
    if isinstance(val, int) and not isinstance(val, bool):
        return val
    return None


def _strict_float_lit(node: ast.AST | None) -> float | None:
    if node is None:
        return None
    val = eval_numeric_literal(node)
    if val is None:
        return None
    try:
        fv = float(val)
    except OverflowError:
        return None
    return fv if math.isfinite(fv) else None


def _eval_categorical_key(node: ast.AST | None) -> tuple[bool, Any]:
    if node is None:
        return (False, None)
    num = eval_numeric_literal(node)
    if num is not None:
        return (True, num)
    if isinstance(node, ast.Constant):
        return (True, node.value)
    return (False, None)


def _parse_dist_ast(
    node: ast.expr,
    exact_cats: dict[int, tuple[tuple[Any, Fraction], ...]],
) -> tuple[Distribution | None, str | None]:
    """Parse a distribution constructor AST call into ``(Distribution, error_detail)``."""
    if not isinstance(node, ast.Call):
        return (None, None)
    if any(isinstance(a, ast.Starred) for a in node.args) or any(kw.arg is None for kw in node.keywords):
        return (None, None)
    name = (
        node.func.attr
        if isinstance(node.func, ast.Attribute)
        else (node.func.id if isinstance(node.func, ast.Name) else "")
    )
    kw = {k.arg: k.value for k in node.keywords if k.arg is not None}
    try:
        if name == "DiscreteUniform":
            lo = _strict_int_lit(node.args[0] if len(node.args) >= 1 else kw.get("low"))
            hi = _strict_int_lit(node.args[1] if len(node.args) >= 2 else kw.get("high"))
            if lo is not None and hi is not None:
                return (DiscreteUniform(lo, hi), None)
        elif name == "Uniform":
            lo = _strict_float_lit(node.args[0] if len(node.args) >= 1 else kw.get("low"))
            hi = _strict_float_lit(node.args[1] if len(node.args) >= 2 else kw.get("high"))
            if lo is not None and hi is not None:
                return (Uniform(lo, hi), None)
        elif name == "Bernoulli":
            p = _strict_float_lit(node.args[0] if len(node.args) >= 1 else kw.get("p"))
            if p is not None:
                return (Bernoulli(p), None)
        elif name == "Geometric":
            p = _strict_float_lit(node.args[0] if len(node.args) >= 1 else kw.get("p"))
            if p is not None:
                return (Geometric(p), None)
        elif name == "Normal":
            mu = _strict_float_lit(node.args[0] if len(node.args) >= 1 else kw.get("mean"))
            sd = _strict_float_lit(node.args[1] if len(node.args) >= 2 else kw.get("std"))
            if mu is not None and sd is not None:
                return (Normal(mu, sd), None)
        elif name == "Categorical":
            wn = node.args[0] if node.args else kw.get("entries", kw.get("weights"))
            pairs: list[tuple[Any, float]] = []
            exact_pairs: list[tuple[Any, Fraction]] = []
            if isinstance(wn, ast.Dict):
                for k_node, v_node in zip(wn.keys, wn.values):
                    ok, kval = _eval_categorical_key(k_node)
                    if not ok:
                        return (None, None)
                    fv = _strict_float_lit(v_node)
                    wf = _eval_finite_fraction(v_node)
                    if fv is None or wf is None:
                        return (None, None)
                    pairs.append((kval, fv))
                    exact_pairs.append((kval, wf))
                cat = Categorical(pairs)
                exact_cats[id(cat)] = tuple(exact_pairs)
                return (cat, None)
            if isinstance(wn, (ast.List, ast.Tuple)):
                for elt in wn.elts:
                    if not isinstance(elt, ast.Tuple) or len(elt.elts) != 2:
                        return (None, None)
                    ok, kval = _eval_categorical_key(elt.elts[0])
                    if not ok:
                        return (None, None)
                    fv = _strict_float_lit(elt.elts[1])
                    wf = _eval_finite_fraction(elt.elts[1])
                    if fv is None or wf is None:
                        return (None, None)
                    pairs.append((kval, fv))
                    exact_pairs.append((kval, wf))
                cat = Categorical(pairs)
                exact_cats[id(cat)] = tuple(exact_pairs)
                return (cat, None)
        elif name == "ListDist":
            el_n = node.args[0] if len(node.args) >= 1 else kw.get("element")
            ln_n = node.args[1] if len(node.args) >= 2 else kw.get("length")
            if el_n is not None and ln_n is not None:
                el, el_err = _parse_dist_ast(el_n, exact_cats)
                if el is None:
                    return (None, el_err)
                ln, ln_err = _parse_dist_ast(ln_n, exact_cats)
                if ln is None:
                    return (None, ln_err)
                return (ListDist(el, ln), None)
        elif name == "JointDist":
            pn = node.args[0] if node.args else kw.get("params")
            if isinstance(pn, ast.Dict):
                pmap: list[tuple[str, Distribution]] = []
                for k_node, v_node in zip(pn.keys, pn.values):
                    if not isinstance(k_node, ast.Constant) or not isinstance(k_node.value, str):
                        return (None, None)
                    sub, sub_err = _parse_dist_ast(v_node, exact_cats)
                    if sub is None:
                        return (None, sub_err)
                    pmap.append((k_node.value, sub))
                return (JointDist(pmap), None)
    except InvalidSpecError as exc:
        return (None, str(exc))
    return (None, None)
