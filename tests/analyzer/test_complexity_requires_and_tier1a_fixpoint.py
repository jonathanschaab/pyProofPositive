"""Tests for callee @requires checks in @complexity and Tier 1a loop/sorted totality."""

from __future__ import annotations

from pathlib import Path

import pytest

from guarantees.analyzer import Outcome, ProofBasis, ReasonCode, analyze_file, analyze_source
from guarantees.analyzer.backends.probabilistic import _stmts_may_raise_at_runtime
from guarantees.analyzer.callgraph import CallGraph
from guarantees.analyzer.lowering import lower_to_ssa
from guarantees.analyzer.parser import parse_source
from tests.conftest import find_check


# ---------------------------------------------------------------------------
# 1. Callee @requires enforcement at @complexity call sites
# ---------------------------------------------------------------------------


def test_complexity_unconstrained_caller_rejects_requires_guarded_helper() -> None:
    src = """
from guarantees import complexity, requires
from guarantees.complexity import O

@requires(lambda n: 0 <= n <= 10)
@complexity(O("1"))
def helper(n: int) -> int:
    total = 0
    for i in range(n):
        for j in range(n):
            total += i + j
    return total

@complexity(O("1"))
def caller(n: int) -> int:
    return helper(n)
"""
    res = find_check(analyze_source(src), "complexity", function="caller")
    assert res.outcome is Outcome.INCONCLUSIVE
    assert res.reason_code is ReasonCode.CALLEE_PRECONDITION_FAILED


@pytest.mark.parametrize(
    ("name", "caller_src"),
    [
        (
            "caller_with_requires",
            """
@requires(lambda n: 0 <= n <= 10)
@complexity(O("1"))
def caller_with_requires(n: int) -> int:
    return helper(n)
""",
        ),
        (
            "caller_with_guard",
            """
@complexity(O("1"))
def caller_with_guard(n: int) -> int:
    if 0 <= n <= 10:
        return helper(n)
    return 0
""",
        ),
    ],
)
def test_complexity_constrained_caller_verifies_requires_guarded_helper(
    name: str, caller_src: str
) -> None:
    src = f"""
from guarantees import complexity, requires
from guarantees.complexity import O

@requires(lambda n: 0 <= n <= 10)
@complexity(O("1"))
def helper(n: int) -> int:
    total = 0
    for i in range(n):
        for j in range(n):
            total += i + j
    return total
{caller_src}
"""
    res = find_check(analyze_source(src), "complexity", function=name)
    assert res.outcome is Outcome.VERIFIED


@pytest.mark.parametrize(
    ("stub_complexity", "caller_complexity"),
    [
        ('O("1")', 'O("1")'),
        ('O("n")', 'O("n")'),
    ],
)
def test_complexity_external_stub_requires_enforced(
    tmp_path: Path, stub_complexity: str, caller_complexity: str
) -> None:
    (tmp_path / "ext_cost.guarantees.pyi").write_text(
        f"""
from guarantees import complexity, requires
from guarantees.complexity import O

@requires(lambda n: 0 <= n <= 10)
@complexity({stub_complexity})
def bounded_op(n: int) -> int: ...
""",
        encoding="utf-8",
    )
    bad_file = tmp_path / "caller_bad.py"
    bad_file.write_text(
        f"""
from ext_cost import bounded_op
from guarantees import complexity
from guarantees.complexity import O

@complexity({caller_complexity})
def caller(n: int) -> int:
    return bounded_op(n)
""",
        encoding="utf-8",
    )
    res_bad = find_check(analyze_file(bad_file), "complexity", function="caller")
    assert res_bad.outcome is Outcome.INCONCLUSIVE
    assert res_bad.reason_code is ReasonCode.CALLEE_PRECONDITION_FAILED

    ok_file = tmp_path / "caller_ok.py"
    ok_file.write_text(
        f"""
from ext_cost import bounded_op
from guarantees import complexity, requires
from guarantees.complexity import O

@requires(lambda n: 0 <= n <= 10)
@complexity({caller_complexity})
def caller_req(n: int) -> int:
    return bounded_op(n)

@complexity({caller_complexity})
def caller_guard(n: int) -> int:
    if 0 <= n <= 10:
        return bounded_op(n)
    return 0
""",
        encoding="utf-8",
    )
    ok_report = analyze_file(ok_file)
    assert find_check(ok_report, "complexity", function="caller_req").outcome is Outcome.VERIFIED
    assert find_check(ok_report, "complexity", function="caller_guard").outcome is Outcome.VERIFIED


def test_complexity_private_helper_requires_enforced() -> None:
    src = """
from guarantees import complexity, requires
from guarantees.complexity import O

@requires(lambda n: 0 <= n <= 10)
def _private_helper(n: int) -> int:
    return n + 1

@complexity(O("1"))
def caller_bad(n: int) -> int:
    return _private_helper(n)

@complexity(O("1"))
def caller_ok(n: int) -> int:
    if 0 <= n <= 10:
        return _private_helper(n)
    return 0
"""
    report = analyze_source(src)
    res_bad = find_check(report, "complexity", function="caller_bad")
    assert res_bad.outcome is Outcome.INCONCLUSIVE
    assert res_bad.reason_code is ReasonCode.CALLEE_PRECONDITION_FAILED
    assert find_check(report, "complexity", function="caller_ok").outcome is Outcome.VERIFIED


def test_complexity_recursive_caller_checks_non_recursive_callee_requires() -> None:
    src = """
from guarantees import complexity, requires
from guarantees.complexity import O

@requires(lambda n: 0 <= n <= 10)
@complexity(O("1"))
def helper(n: int) -> int:
    return n + 1

@complexity(O("n"))
def rec_bad(n: int) -> int:
    # decreases: n
    if n <= 0:
        return helper(n)
    return helper(n) + rec_bad(n - 1)

@requires(lambda n: 0 <= n <= 10)
@complexity(O("n"))
def rec_ok(n: int) -> int:
    # decreases: n
    if n <= 0:
        return helper(n)
    return helper(n) + rec_ok(n - 1)
"""
    report = analyze_source(src)
    res_bad = find_check(report, "complexity", function="rec_bad")
    assert res_bad.outcome is Outcome.INCONCLUSIVE
    assert res_bad.reason_code is ReasonCode.CALLEE_PRECONDITION_FAILED
    assert find_check(report, "complexity", function="rec_ok").outcome is Outcome.VERIFIED


# ---------------------------------------------------------------------------
# 2. Tier 1a loop type invalidation fixpoint
# ---------------------------------------------------------------------------


def _may_raise_for(src: str, func_name: str) -> bool:
    mod = parse_source(src)
    cg = CallGraph.build([mod])
    fn = next(f for f in mod.functions if f.name == func_name)
    cfg = lower_to_ssa(fn, mod)
    assert mod.scope is not None
    return _stmts_may_raise_at_runtime(fn.node.body, mod, id(fn.node), cg, cfg)


@pytest.mark.parametrize(
    ("name", "loop_body"),
    [
        (
            "forward_order_chain",
            "        a = 1\n"
            "        b = 1\n"
            "        for _ in range(3):\n"
            "            c = b + 1\n"
            "            b = a\n"
            '            a = "bad"\n'
            "        return a",
        ),
        (
            "reverse_order_chain",
            "        z = 1\n"
            "        a = 1\n"
            "        for _ in range(3):\n"
            "            c = a + 1\n"
            "            a = z\n"
            '            z = "bad"\n'
            "        return z",
        ),
    ],
)
def test_tier1a_loop_invalidation_fixpoint_rejects_chained_type_change(
    name: str, loop_body: str
) -> None:
    src = f"""
from guarantees import input_dist, percentile_complexity
from guarantees.complexity import O
from guarantees.distributions import Uniform

@input_dist(p=Uniform(0.0, 1.0))
@percentile_complexity(0.9, O("1"))
def {name}(p: float) -> object:
    if p < 0.05:
{loop_body}
    return 0
"""
    assert _may_raise_for(src, name) is True
    res = find_check(analyze_source(src), "percentile_complexity", function=name)
    assert not (
        res.outcome is Outcome.VERIFIED and res.proof_basis is ProofBasis.EXACT_SYMBOLIC_PROBABILITY
    )


def test_tier1a_loop_invalidation_fixpoint_accepts_type_preserving_chain() -> None:
    src = """
from guarantees import input_dist, percentile_complexity
from guarantees.complexity import O
from guarantees.distributions import Uniform

@input_dist(p=Uniform(0.0, 1.0))
@percentile_complexity(0.9, O("1"))
def stable_chain(p: float) -> object:
    if p < 0.05:
        a = 1
        b = 1
        for _ in range(3):
            c = b + 1
            b = a
            a = 2
        return b
    return 0
"""
    assert _may_raise_for(src, "stable_chain") is False
    res = find_check(analyze_source(src), "percentile_complexity", function="stable_chain")
    assert res.outcome is Outcome.VERIFIED
    assert res.proof_basis is ProofBasis.EXACT_SYMBOLIC_PROBABILITY


# ---------------------------------------------------------------------------
# 3. Tier 1a sorted(..., reverse=...) C-int overflow guard
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "extra_sig", "extra_dist", "reverse_arg"),
    [
        ("reverse_unbounded_int", ", n: int", ", n=DiscreteUniform(0, 10)", "n"),
        ("reverse_huge_int_literal", "", "", "10**20"),
    ],
)
def test_tier1a_sorted_reverse_rejects_unbounded_or_large_int(
    name: str, extra_sig: str, extra_dist: str, reverse_arg: str
) -> None:
    src = f"""
from guarantees import input_dist, percentile_complexity
from guarantees.complexity import O
from guarantees.distributions import DiscreteUniform, ListDist, Uniform

@input_dist(
    p=Uniform(0.0, 1.0),
    xs=ListDist(DiscreteUniform(0, 5), DiscreteUniform(0, 4)){extra_dist},
)
@percentile_complexity(0.9, O("1"))
def {name}(p: float, xs: list[int]{extra_sig}) -> object:
    if p < 0.05:
        return sorted(xs, reverse={reverse_arg})
    return 0
"""
    res = find_check(analyze_source(src), "percentile_complexity", function=name)
    assert not (
        res.outcome is Outcome.VERIFIED and res.proof_basis is ProofBasis.EXACT_SYMBOLIC_PROBABILITY
    )


@pytest.mark.parametrize(
    ("name", "extra_sig", "extra_dist", "reverse_arg"),
    [
        ("reverse_bool_literal", "", "", "True"),
        ("reverse_bool_param", ", flag: bool", ", flag=Bernoulli(0.5)", "flag"),
        ("reverse_small_int_literal", "", "", "1"),
    ],
)
def test_tier1a_sorted_reverse_accepts_bool_and_small_int_literal(
    name: str, extra_sig: str, extra_dist: str, reverse_arg: str
) -> None:
    src = f"""
from guarantees import input_dist, percentile_complexity
from guarantees.complexity import O
from guarantees.distributions import Bernoulli, DiscreteUniform, ListDist, Uniform

@input_dist(
    p=Uniform(0.0, 1.0),
    xs=ListDist(DiscreteUniform(0, 5), DiscreteUniform(0, 4)){extra_dist},
)
@percentile_complexity(0.9, O("1"))
def {name}(p: float, xs: list[int]{extra_sig}) -> object:
    if p < 0.05:
        return sorted(xs, reverse={reverse_arg})
    return 0
"""
    res = find_check(analyze_source(src), "percentile_complexity", function=name)
    assert res.outcome is Outcome.VERIFIED
    assert res.proof_basis is ProofBasis.EXACT_SYMBOLIC_PROBABILITY
