"""Tests for Tier 1a totality invariants on comprehensions, set/len, walrus, and @no_raise calls."""

from __future__ import annotations

import pytest

from guarantees.analyzer import Outcome, ProofBasis, analyze_source
from tests.conftest import find_check


@pytest.mark.parametrize(
    ("name", "extra_params", "extra_dists", "branch_body"),
    [
        (
            "listcomp_non_iterable_float",
            "",
            "",
            "return [x for x in p]",
        ),
        (
            "listcomp_unpacking_target",
            "",
            "",
            "return [(a, b) for a, b in [1]]",
        ),
        (
            "set_nested_list_literal",
            "",
            "",
            "return set([[1], [2]])",
        ),
        (
            "set_list_of_lists_param",
            ", xss: list[list[int]]",
            ", xss=ListDist(DiscreteUniform(0, 2), ListDist(DiscreteUniform(0, 2), DiscreteUniform(0, 5)))",
            "return set(xss)",
        ),
        (
            "len_large_range_literal",
            "",
            "",
            "return len(range(10**30))",
        ),
        (
            "len_symbolic_range",
            ", n: int",
            ", n=DiscreteUniform(0, 10)",
            "return len(range(n))",
        ),
        (
            "short_circuit_walrus_unbound",
            "",
            "",
            "False and (x := 1)\n        return x",
        ),
    ],
)
def test_tier1a_rejects_potentially_raising_branch_constructs(
    name: str, extra_params: str, extra_dists: str, branch_body: str
) -> None:
    src = f"""
from guarantees import input_dist, percentile_complexity
from guarantees.complexity import O
from guarantees.distributions import DiscreteUniform, ListDist, Uniform

@input_dist(p=Uniform(0.0, 1.0){extra_dists})
@percentile_complexity(0.9, O("1"))
def {name}(p: float{extra_params}) -> object:
    if p < 0.05:
        {branch_body}
    return 0
"""
    report = analyze_source(src)
    res = find_check(report, "percentile_complexity", function=name)
    assert not (
        res.outcome is Outcome.VERIFIED
        and res.proof_basis is ProofBasis.EXACT_SYMBOLIC_PROBABILITY
    )


@pytest.mark.parametrize(
    ("name", "helper_src", "call_expr"),
    [
        (
            "no_raise_wrong_arity",
            """
@no_raise()
@complexity(O("1"))
def helper(a: int, b: int) -> int:
    return a + b
""",
            "helper(n)",
        ),
        (
            "no_raise_wrong_arg_type",
            """
@no_raise()
@complexity(O("1"))
def helper(x: float) -> float:
    return x
""",
            "helper(n)",
        ),
        (
            "no_raise_with_requires",
            """
@requires(lambda n: n >= 0)
@no_raise()
@complexity(O("1"))
def helper(n: int) -> int:
    return n + 1
""",
            "helper(n)",
        ),
    ],
)
def test_tier1a_rejects_unchecked_no_raise_helper_calls(
    name: str, helper_src: str, call_expr: str
) -> None:
    src = f"""
from guarantees import complexity, input_dist, no_raise, percentile_complexity, requires
from guarantees.complexity import O
from guarantees.distributions import DiscreteUniform, Uniform
{helper_src}
@input_dist(p=Uniform(0.0, 1.0), n=DiscreteUniform(0, 10))
@percentile_complexity(0.9, O("1"))
def {name}(p: float, n: int) -> object:
    if p < 0.05:
        return {call_expr}
    return 0
"""
    report = analyze_source(src)
    res = find_check(report, "percentile_complexity", function=name)
    assert not (
        res.outcome is Outcome.VERIFIED
        and res.proof_basis is ProofBasis.EXACT_SYMBOLIC_PROBABILITY
    )


@pytest.mark.parametrize(
    ("name", "extra_params", "extra_dists", "branch_body"),
    [
        (
            "listcomp_over_range",
            "",
            "",
            "return [x + 1 for x in range(10)]",
        ),
        (
            "listcomp_over_int_list",
            ", xs: list[int]",
            ", xs=ListDist(DiscreteUniform(0, 4), DiscreteUniform(0, 10))",
            "return [x + 1 for x in xs]",
        ),
        (
            "set_of_int_list",
            ", xs: list[int]",
            ", xs=ListDist(DiscreteUniform(0, 4), DiscreteUniform(0, 10))",
            "return set(xs)",
        ),
        (
            "len_of_int_list",
            ", xs: list[int]",
            ", xs=ListDist(DiscreteUniform(0, 4), DiscreteUniform(0, 10))",
            "return len(xs)",
        ),
    ],
)
def test_tier1a_verifies_provably_total_branch_constructs(
    name: str, extra_params: str, extra_dists: str, branch_body: str
) -> None:
    src = f"""
from guarantees import input_dist, percentile_complexity
from guarantees.complexity import O
from guarantees.distributions import DiscreteUniform, ListDist, Uniform

@input_dist(p=Uniform(0.0, 1.0){extra_dists})
@percentile_complexity(0.9, O("1"))
def {name}(p: float{extra_params}) -> object:
    if p < 0.05:
        {branch_body}
    return 0
"""
    report = analyze_source(src)
    res = find_check(report, "percentile_complexity", function=name)
    assert res.outcome is Outcome.VERIFIED
    assert res.proof_basis is ProofBasis.EXACT_SYMBOLIC_PROBABILITY


def test_tier1a_verifies_exact_typed_no_raise_helper_call() -> None:
    src = """
from guarantees import complexity, input_dist, no_raise, percentile_complexity
from guarantees.complexity import O
from guarantees.distributions import DiscreteUniform, Uniform

@no_raise()
@complexity(O("1"))
def helper(x: int) -> int:
    return x + 1

@input_dist(p=Uniform(0.0, 1.0), n=DiscreteUniform(0, 10))
@percentile_complexity(0.9, O("1"))
def caller(p: float, n: int) -> int:
    if p < 0.05:
        return helper(n)
    return 0
"""
    report = analyze_source(src)
    res = find_check(report, "percentile_complexity", function="caller")
    assert res.outcome is Outcome.VERIFIED
    assert res.proof_basis is ProofBasis.EXACT_SYMBOLIC_PROBABILITY
