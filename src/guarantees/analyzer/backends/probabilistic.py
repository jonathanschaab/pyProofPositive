"""Probabilistic & statistical verifier for @percentile_complexity.

Uses exact symbolic probability mass partitioning (finite discrete PMFs and
1-D piecewise-linear ``Uniform`` branch intervals) when tractable, falling back
to seeded Wald Sequential Probability Ratio Testing (SPRT) explicitly tagged
with ``ProofBasis.STATISTICAL_SPRT``.
"""

from __future__ import annotations

import ast
import math
import random
from typing import Any

from guarantees.analyzer.backends.ir_interpreter import (
    InterpreterUnsupportedError,
    StepLimitExceededError,
    compile_module_for_exec,
    eval_predicate_safe,
    run_exec_sample,
    run_safe_sample,
)
from guarantees.analyzer.backends.resources import (
    _infer_stmts_complexity,
    build_size_var_map,
)
from guarantees.analyzer.callgraph import CallGraph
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
from guarantees.complexity import BigO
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
from guarantees.specs import GuaranteeKind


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
) -> CheckResult:
    """Verify ``@percentile_complexity(percentile, bound, dist=...)``."""
    assert spec.percentile is not None and spec.complexity_bound is not None
    percentile = spec.percentile
    target = spec.complexity_bound
    loc = spec.location

    joint, err_hint = _resolve_joint_distribution(fn, spec)
    if joint is None:
        return CheckResult(
            function=fn.name,
            qualname=fn.qualname,
            guarantee="percentile_complexity",
            outcome=Outcome.INCONCLUSIVE,
            proof_basis=ProofBasis.UNPROVEN_SUBSET,
            reason_code=err_hint.code if err_hint else ReasonCode.MISSING_DISTRIBUTION,
            message=f"Cannot verify @percentile_complexity: {err_hint.message if err_hint else 'missing distribution.'}",
            location=loc,
            hints=(err_hint,) if err_hint else (),
        )

    size_map = build_size_var_map(fn, target)

    # Tier 1a: Exact 1-D piecewise-linear Uniform interval partitioning
    exact_uniform = _try_exact_uniform_interval(
        fn, mod, joint, percentile, target, size_map, callgraph, stubs, timeout_ms, bmc_depth, loc
    )
    if exact_uniform is not None:
        return exact_uniform

    # Tier 1b: Exact finite discrete probability mass enumeration
    pmf = joint.enumerate_pmf(max_points=1024)
    if pmf is not None:
        exact_disc = _try_exact_discrete_pmf(
            fn, mod, pmf, percentile, target, size_map, callgraph, stubs, max_steps, loc
        )
        if exact_disc is not None:
            return exact_disc

    # Tier 2: Seeded Wald Sequential Probability Ratio Test (SPRT)
    alpha = float(spec.sprt_params.get("alpha", 0.01))
    beta = float(spec.sprt_params.get("beta", 0.01))
    delta = float(spec.sprt_params.get("delta", 0.02))
    max_samples = int(spec.sprt_params.get("max_samples", 10_000))
    seed = int(spec.sprt_params.get("seed", 0))

    return _run_sprt(
        fn=fn,
        mod=mod,
        joint=joint,
        percentile=percentile,
        target=target,
        size_map=size_map,
        callgraph=callgraph,
        stubs=stubs,
        alpha=alpha,
        beta=beta,
        delta=delta,
        max_samples=max_samples,
        seed=seed,
        allow_exec=allow_exec,
        max_steps=max_steps,
        loc=loc,
    )


def _try_exact_uniform_interval(
    fn: ParsedFunction,
    mod: ParsedModule,
    joint: JointDist,
    percentile: float,
    target: BigO,
    size_map: dict[str, str],
    callgraph: CallGraph,
    stubs: StubRegistry,
    timeout_ms: int,
    bmc_depth: int,
    loc: SourceLocation,
) -> CheckResult | None:
    """Compute exact Lebesgue measure when top-level `if` branches on a ``Uniform(a, b)`` param."""
    dmap = joint.as_dict()
    uniform_params = {k: v for k, v in dmap.items() if isinstance(v, Uniform) and v.high > v.low}
    if not uniform_params or not fn.node.body or fn.get_guarantees(GuaranteeKind.REQUIRES):
        return None
    body = [
        s
        for s in fn.node.body
        if not (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant) and isinstance(s.value.value, str))
    ]
    if len(body) != 1 or not isinstance(body[0], ast.If):
        return None
    if_stmt = body[0]
    interval = _extract_1d_threshold(if_stmt.test, uniform_params)
    if interval is None:
        return None
    pname, lo_t, hi_t = interval
    dist = uniform_params[pname]
    p_true = max(0.0, min(hi_t, dist.high) - max(lo_t, dist.low)) / (dist.high - dist.low)
    p_false = 1.0 - p_true

    t_cost = _infer_stmts_complexity(
        if_stmt.body, fn=fn, mod=mod, size_map=size_map, callgraph=callgraph, stubs=stubs,
        timeout_ms=timeout_ms, bmc_depth=bmc_depth, hints=[],
    )
    f_cost = _infer_stmts_complexity(
        if_stmt.orelse, fn=fn, mod=mod, size_map=size_map, callgraph=callgraph, stubs=stubs,
        timeout_ms=timeout_ms, bmc_depth=bmc_depth, hints=[],
    )
    if t_cost is None or f_cost is None:
        return None

    prob_within = (p_true if t_cost.upper <= target else 0.0) + (
        p_false if f_cost.upper <= target else 0.0
    )
    if prob_within + 1e-12 >= percentile:
        return CheckResult(
            function=fn.name,
            qualname=fn.qualname,
            guarantee="percentile_complexity",
            outcome=Outcome.VERIFIED,
            proof_basis=ProofBasis.EXACT_SYMBOLIC_PROBABILITY,
            message=(
                f"Verified @percentile_complexity({percentile:.4g}, {target}): "
                f"exact probability mass P={prob_within:.6f} >= {percentile:.6f}."
            ),
            location=loc,
            details={"exact_probability": prob_within, "target_percentile": percentile, "bound": str(target)},
        )

    # Only refute if slow branch provably has lower bound > target
    max_possible = (p_true if not (t_cost.lower > target) else 0.0) + (
        p_false if not (f_cost.lower > target) else 0.0
    )
    if max_possible + 1e-12 < percentile:
        return CheckResult(
            function=fn.name,
            qualname=fn.qualname,
            guarantee="percentile_complexity",
            outcome=Outcome.REFUTED,
            proof_basis=ProofBasis.COUNTEREXAMPLE_STATIC,
            reason_code=ReasonCode.PERCENTILE_VIOLATED,
            message=(
                f"Refuted @percentile_complexity({percentile:.4g}, {target}): "
                f"exact probability mass within {target} is at most {max_possible:.6f} < {percentile:.6f}."
            ),
            location=loc,
            counterexample=Counterexample(
                violating_value={"probability_within_bound": max_possible, "required": percentile}
            ),
            details={"exact_probability": max_possible, "target_percentile": percentile},
        )
    return None


def _extract_1d_threshold(
    test: ast.expr, uniform_params: dict[str, Uniform]
) -> tuple[str, float, float] | None:
    if not isinstance(test, ast.Compare) or len(test.ops) != 1:
        return None
    l, op, r = test.left, test.ops[0], test.comparators[0]
    if isinstance(l, ast.Name) and l.id in uniform_params:
        c = _const_float(r)
        if c is None:
            return None
        if isinstance(op, (ast.Lt, ast.LtE)):
            return (l.id, float("-inf"), c)
        if isinstance(op, (ast.Gt, ast.GtE)):
            return (l.id, c, float("inf"))
    if isinstance(r, ast.Name) and r.id in uniform_params:
        c = _const_float(l)
        if c is None:
            return None
        if isinstance(op, (ast.Lt, ast.LtE)):
            return (r.id, c, float("inf"))
        if isinstance(op, (ast.Gt, ast.GtE)):
            return (r.id, float("-inf"), c)
    return None


def _try_exact_discrete_pmf(
    fn: ParsedFunction,
    mod: ParsedModule,
    pmf: list[tuple[dict[str, Any], float]],
    percentile: float,
    target: BigO,
    size_map: dict[str, str],
    callgraph: CallGraph,
    stubs: StubRegistry,
    max_steps: int,
    loc: SourceLocation,
) -> CheckResult | None:
    req_lams = [
        g.predicate_ast
        for g in fn.get_guarantees(GuaranteeKind.REQUIRES)
        if g.predicate_ast is not None
    ]
    valid_mass = 0.0
    fast_mass = 0.0
    slow_example: tuple[dict[str, Any], str] | None = None

    for sample, prob in pmf:
        try:
            if any(not eval_predicate_safe(lam, sample, fn, mod, callgraph, stubs) for lam in req_lams):
                continue
            trace = run_safe_sample(
                fn, mod, sample, size_map, callgraph, stubs, max_steps=max_steps
            )
        except (InterpreterUnsupportedError, StepLimitExceededError):
            return None
        valid_mass += prob
        if trace.executed_complexity <= target:
            fast_mass += prob
        elif slow_example is None:
            slow_example = (sample, str(trace.executed_complexity))

    if valid_mass <= 0.0:
        return None
    cond_prob = fast_mass / valid_mass
    if cond_prob + 1e-12 >= percentile:
        return CheckResult(
            function=fn.name,
            qualname=fn.qualname,
            guarantee="percentile_complexity",
            outcome=Outcome.VERIFIED,
            proof_basis=ProofBasis.EXACT_SYMBOLIC_PROBABILITY,
            message=(
                f"Verified @percentile_complexity({percentile:.4g}, {target}): "
                f"exact discrete probability P={cond_prob:.6f} >= {percentile:.6f} "
                f"over {len(pmf)} support points."
            ),
            location=loc,
            details={
                "exact_probability": cond_prob,
                "support_points": len(pmf),
                "target_percentile": percentile,
                "bound": str(target),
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
            f"exact discrete probability P={cond_prob:.6f} < {percentile:.6f}."
        ),
        location=loc,
        counterexample=Counterexample(
            inputs=slow_example[0] if slow_example else {},
            violating_value={
                "exact_probability": cond_prob,
                "required": percentile,
                "slow_path_complexity": slow_example[1] if slow_example else None,
            },
        ),
        details={"exact_probability": cond_prob, "support_points": len(pmf)},
    )


def _run_sprt(
    *,
    fn: ParsedFunction,
    mod: ParsedModule,
    joint: JointDist,
    percentile: float,
    target: BigO,
    size_map: dict[str, str],
    callgraph: CallGraph,
    stubs: StubRegistry,
    alpha: float,
    beta: float,
    delta: float,
    max_samples: int,
    seed: int,
    allow_exec: bool,
    max_steps: int,
    loc: SourceLocation,
) -> CheckResult:
    """Run seeded Wald Sequential Probability Ratio Test for ``H0: p >= p0`` vs ``H1: p <= p1``."""
    p0 = min(1.0 - 1e-6, percentile if percentile < 1.0 else 1.0 - delta * 0.5)
    p1 = max(1e-6, p0 - delta)
    if p1 >= p0:
        p1 = max(1e-6, p0 * 0.9)

    upper_thr = math.log((1.0 - beta) / alpha)
    lower_thr = math.log(beta / (1.0 - alpha))
    inc_success = math.log(p0 / p1)
    inc_fail = math.log((1.0 - p0) / (1.0 - p1))

    req_lams = [
        g.predicate_ast
        for g in fn.get_guarantees(GuaranteeKind.REQUIRES)
        if g.predicate_ast is not None
    ]
    rng = random.Random(seed)
    llr = 0.0
    n_valid = 0
    n_ok = 0
    n_draws = 0
    max_draws = max_samples * 5
    use_direct_exec = False
    compiled_ns: dict[str, Any] | None = None
    tick_budget: int | None = None
    failing_sample: dict[str, Any] | None = None

    while n_valid < max_samples and n_draws < max_draws:
        n_draws += 1
        sample = joint.sample(rng)

        if not use_direct_exec:
            try:
                if any(
                    not eval_predicate_safe(lam, sample, fn, mod, callgraph, stubs)
                    for lam in req_lams
                ):
                    continue
                trace = run_safe_sample(
                    fn, mod, sample, size_map, callgraph, stubs, max_steps=max_steps
                )
                within = trace.executed_complexity <= target
            except StepLimitExceededError:
                within = False
            except InterpreterUnsupportedError as exc:
                if not allow_exec:
                    return CheckResult(
                        function=fn.name,
                        qualname=fn.qualname,
                        guarantee="percentile_complexity",
                        outcome=Outcome.INCONCLUSIVE,
                        proof_basis=ProofBasis.UNPROVEN_SUBSET,
                        reason_code=ReasonCode.EXEC_DISABLED,
                        message=(
                            f"Cannot run SPRT in safe IR interpreter ({exc}); "
                            "direct Python execution is disabled by default."
                        ),
                        location=loc,
                        hints=(
                            Hint(
                                code=ReasonCode.EXEC_DISABLED,
                                message=str(exc),
                                location=loc,
                                suggestion="Re-run with `--allow-exec` to opt into traced direct Python SPRT sampling.",
                            ),
                        ),
                    )
                use_direct_exec = True
                compiled_ns = compile_module_for_exec(mod)
                # Compute concrete empirical step budget scaled to target BigO
                tick_budget = _exec_tick_budget(sample, target)
                trace = run_exec_sample(
                    fn, mod, sample, compiled_ns=compiled_ns, max_steps=max_steps
                )
                within = trace.ticks <= tick_budget
        else:
            assert compiled_ns is not None
            try:
                tick_budget = _exec_tick_budget(sample, target)
                trace = run_exec_sample(
                    fn, mod, sample, compiled_ns=compiled_ns, max_steps=max_steps
                )
                within = trace.ticks <= tick_budget
            except StepLimitExceededError:
                within = False

        n_valid += 1
        if within:
            n_ok += 1
            llr += inc_success
        else:
            if failing_sample is None:
                failing_sample = sample
            llr += inc_fail

        if llr >= upper_thr:
            rate = n_ok / n_valid
            backend = "direct_exec" if use_direct_exec else "ssa_interpreter"
            return CheckResult(
                function=fn.name,
                qualname=fn.qualname,
                guarantee="percentile_complexity",
                outcome=Outcome.VERIFIED,
                proof_basis=ProofBasis.STATISTICAL_SPRT,
                message=(
                    f"Statistically Verified @percentile_complexity({percentile:.4g}, {target}): "
                    f"SPRT accepted H0 (p >= {p0:.4f}) after {n_valid} samples "
                    f"(empirical={rate:.4f}, alpha={alpha}, beta={beta}, delta={delta}, seed={seed})."
                ),
                location=loc,
                details={
                    "samples": n_valid,
                    "empirical_rate": rate,
                    "alpha": alpha,
                    "beta": beta,
                    "delta": delta,
                    "seed": seed,
                    "backend": backend,
                },
            )
        if llr <= lower_thr:
            rate = n_ok / n_valid
            backend = "direct_exec" if use_direct_exec else "ssa_interpreter"
            return CheckResult(
                function=fn.name,
                qualname=fn.qualname,
                guarantee="percentile_complexity",
                outcome=Outcome.REFUTED,
                proof_basis=ProofBasis.COUNTEREXAMPLE_SPRT,
                reason_code=ReasonCode.PERCENTILE_VIOLATED,
                message=(
                    f"Refuted @percentile_complexity({percentile:.4g}, {target}): "
                    f"SPRT rejected H0 after {n_valid} samples (empirical={rate:.4f} < {percentile:.4f})."
                ),
                location=loc,
                counterexample=Counterexample(
                    inputs=failing_sample or {},
                    violating_value={"empirical_rate": rate, "required": percentile, "samples": n_valid},
                ),
                details={
                    "samples": n_valid,
                    "empirical_rate": rate,
                    "alpha": alpha,
                    "beta": beta,
                    "delta": delta,
                    "seed": seed,
                    "backend": backend,
                },
            )

    rate = (n_ok / n_valid) if n_valid else 0.0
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
        details={"samples": n_valid, "empirical_rate": rate, "seed": seed},
    )


def _exec_tick_budget(sample: dict[str, Any], target: BigO) -> int:
    """Compute a concrete traced line-step envelope for ``--allow-exec`` mode."""
    size = 1
    for v in sample.values():
        if isinstance(v, (list, tuple, dict, set, str)):
            size = max(size, len(v))
        elif isinstance(v, int) and not isinstance(v, bool):
            size = max(size, abs(v))
    c = 32.0
    best = 0.0
    for term in target.terms:
        val = 1.0
        for _, base in term.exp_bases:
            val *= float(base) ** min(size, 30)
        for _, p in term.poly_exps:
            val *= float(max(size, 1)) ** float(p)
        for _, q in term.log_exps:
            val *= math.log2(max(size, 2)) ** float(q)
        best += val
    return max(32, int(c * best))


def _resolve_joint_distribution(
    fn: ParsedFunction, spec: ParsedGuarantee
) -> tuple[JointDist | None, Hint | None]:
    loc = spec.location
    pnames = [p for p in fn.param_names() if not (fn.is_method and p in ("self", "cls"))]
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

    if input_dists:
        mapping: dict[str, Distribution] = {}
        for id_spec in input_dists:
            for pname, d_ast in id_spec.input_dist_asts:
                d = _parse_dist_ast(d_ast)
                if d is None:
                    return (
                        None,
                        Hint(
                            code=ReasonCode.UNSUPPORTED_DISTRIBUTION,
                            message=f"Unsupported distribution expression `{ast.unparse(d_ast)}` for `{pname}`.",
                            location=id_spec.location,
                            suggestion="Use DiscreteUniform, Uniform, Bernoulli, Categorical, Normal, Geometric, or ListDist.",
                        ),
                    )
                mapping[pname] = d
        missing = [p for p in pnames if p not in mapping]
        if missing:
            return (
                None,
                Hint(
                    code=ReasonCode.MISSING_DISTRIBUTION,
                    message=f"Missing input distribution for parameter(s): {', '.join(missing)}.",
                    location=loc,
                    suggestion=f"Add {', '.join(f'{m}=...' for m in missing)} to `@input_dist(...)`.",
                ),
            )
        return (JointDist(mapping), None)

    if spec.dist_ast is not None:
        d = _parse_dist_ast(spec.dist_ast)
        if d is None:
            return (
                None,
                Hint(
                    code=ReasonCode.UNSUPPORTED_DISTRIBUTION,
                    message=f"Unsupported distribution `{ast.unparse(spec.dist_ast)}`.",
                    location=loc,
                    suggestion="Use JointDist or a standard Distribution from `guarantees`.",
                ),
            )
        if isinstance(d, JointDist):
            return (d, None)
        if len(pnames) == 1:
            return (JointDist({pnames[0]: d}), None)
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


def _parse_dist_ast(node: ast.expr) -> Distribution | None:
    if not isinstance(node, ast.Call):
        return None
    name = node.func.attr if isinstance(node.func, ast.Attribute) else (
        node.func.id if isinstance(node.func, ast.Name) else ""
    )
    kw = {k.arg: k.value for k in node.keywords if k.arg is not None}
    try:
        if name == "DiscreteUniform":
            lo = _const_int(node.args[0] if len(node.args) >= 1 else kw.get("low"))
            hi = _const_int(node.args[1] if len(node.args) >= 2 else kw.get("high"))
            if lo is not None and hi is not None:
                return DiscreteUniform(lo, hi)
        elif name == "Uniform":
            lo = _const_float(node.args[0] if len(node.args) >= 1 else kw.get("low"))
            hi = _const_float(node.args[1] if len(node.args) >= 2 else kw.get("high"))
            if lo is not None and hi is not None:
                return Uniform(lo, hi)
        elif name == "Bernoulli":
            p = _const_float(node.args[0] if len(node.args) >= 1 else kw.get("p"))
            if p is not None:
                return Bernoulli(p)
        elif name == "Geometric":
            p = _const_float(node.args[0] if len(node.args) >= 1 else kw.get("p"))
            if p is not None:
                return Geometric(p)
        elif name == "Normal":
            mu = _const_float(node.args[0] if len(node.args) >= 1 else kw.get("mean"))
            sd = _const_float(node.args[1] if len(node.args) >= 2 else kw.get("std"))
            if mu is not None and sd is not None:
                return Normal(mu, sd)
        elif name == "Categorical":
            wn = node.args[0] if node.args else kw.get("weights")
            if isinstance(wn, ast.Dict):
                weights: dict[Any, float] = {}
                for k, v in zip(wn.keys, wn.values):
                    if k is None or not isinstance(k, ast.Constant):
                        return None
                    fv = _const_float(v)
                    if fv is None:
                        return None
                    weights[k.value] = fv
                return Categorical(weights)
        elif name == "ListDist":
            el_n = node.args[0] if len(node.args) >= 1 else kw.get("element")
            ln_n = node.args[1] if len(node.args) >= 2 else kw.get("length")
            if el_n is not None and ln_n is not None:
                el = _parse_dist_ast(el_n)
                ln = _parse_dist_ast(ln_n)
                if el is not None and ln is not None:
                    return ListDist(el, ln)
        elif name == "JointDist":
            pn = node.args[0] if node.args else kw.get("params")
            if isinstance(pn, ast.Dict):
                pmap: dict[str, Distribution] = {}
                for k, v in zip(pn.keys, pn.values):
                    if not isinstance(k, ast.Constant) or not isinstance(k.value, str):
                        return None
                    sub = _parse_dist_ast(v)
                    if sub is None:
                        return None
                    pmap[k.value] = sub
                return JointDist(pmap)
    except InvalidSpecError:
        return None
    return None


def _const_int(node: ast.AST | None) -> int | None:
    if node is None:
        return None
    if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        inner = _const_int(node.operand)
        if inner is not None:
            return inner if isinstance(node.op, ast.UAdd) else -inner
    return None


def _const_float(node: ast.AST | None) -> float | None:
    if node is None:
        return None
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return float(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        inner = _const_float(node.operand)
        if inner is not None:
            return inner if isinstance(node.op, ast.UAdd) else -inner
    return None
