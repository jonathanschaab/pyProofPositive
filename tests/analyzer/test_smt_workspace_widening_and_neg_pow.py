"""Tests for workspace implicit numeric widening rejection and negative integer power rounding."""

from __future__ import annotations

import pytest

from guarantees.analyzer.engine import analyze_source
from guarantees.analyzer.results import Outcome, ProofBasis, ReasonCode
from tests.conftest import find_check


def test_workspace_int_to_float_widening_hiding_overflow_is_inconclusive() -> None:
    src = """
from guarantees import no_raise

@no_raise
def add_one(x: float) -> float:
    return x + 1.0

@no_raise
def caller(n: int) -> float:
    return add_one(n)
"""
    res = find_check(analyze_source(src), "no_raise", function="caller")
    assert res.outcome is Outcome.INCONCLUSIVE
    assert res.reason_code is ReasonCode.UNSUPPORTED_CONSTRUCT


def test_workspace_bool_to_int_widening_strict_return_is_inconclusive() -> None:
    src = """
from guarantees import returns

@returns(type=int)
def id_int(x: int) -> int:
    return x

@returns(type=int)
def caller(b: bool) -> int:
    return id_int(b)
"""
    res = find_check(analyze_source(src), "returns", function="caller")
    assert res.outcome is Outcome.INCONCLUSIVE
    assert res.reason_code is ReasonCode.UNSUPPORTED_CONSTRUCT


def test_workspace_int_to_float_widening_precision_loss_is_inconclusive() -> None:
    src = """
from guarantees import ensures, requires

@ensures(lambda x, result: result == x)
def f(x: float) -> float:
    return x

@requires(lambda n: n == (1 << 53) + 1)
@ensures(lambda n, result: result == n)
def caller(n: int) -> float:
    return f(n)
"""
    res = find_check(analyze_source(src), "ensures", function="caller")
    assert res.outcome is Outcome.INCONCLUSIVE
    assert res.reason_code is ReasonCode.UNSUPPORTED_CONSTRUCT


@pytest.mark.parametrize(
    ("ensures_expr", "expected_outcome", "expected_basis"),
    [
        (f"result == {2.0 ** -53!r}", Outcome.VERIFIED, ProofBasis.DEDUCTIVE_SMT),
        (f"result != {2.0 ** -53!r}", Outcome.REFUTED, ProofBasis.COUNTEREXAMPLE_SMT),
    ],
    ids=["matches_prerounded_reciprocal", "rejects_exact_rational_expectation"],
)
def test_negative_int_power_prerounds_base_to_fp64(
    ensures_expr: str,
    expected_outcome: Outcome,
    expected_basis: ProofBasis,
) -> None:
    src = f"""
from guarantees import ensures, requires

@requires(lambda x: x == (1 << 53) + 1)
@ensures(lambda x, result: {ensures_expr})
def inv(x: int) -> float:
    return x ** -1
"""
    res = find_check(analyze_source(src), "ensures", function="inv")
    assert res.outcome is expected_outcome
    assert res.proof_basis is expected_basis


def test_negative_int_power_large_base_underflows_to_zero() -> None:
    src = f"""
from guarantees import ensures, no_nan_or_inf, no_raise, requires

@requires(lambda x: x == {10**200})
@no_raise
@no_nan_or_inf
@ensures(lambda x, result: result == 0.0)
def inv_sq(x: int) -> float:
    return x ** -2
"""
    rep = analyze_source(src)
    assert find_check(rep, "no_raise", function="inv_sq").outcome is Outcome.VERIFIED
    assert find_check(rep, "no_nan_or_inf", function="inv_sq").outcome is Outcome.VERIFIED
    assert find_check(rep, "ensures", function="inv_sq").outcome is Outcome.VERIFIED
