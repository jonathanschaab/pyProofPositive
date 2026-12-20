"""Tests for compound runtime Shape(...) dimension solving and bounded str/repr(int) checks."""

from __future__ import annotations

from typing import Annotated, Any

import pytest

from guarantees import (
    GuaranteeViolationError,
    Shape,
    enforce_runtime,
    preserves_shape,
    requires,
)
from guarantees.analyzer import Outcome, ProofBasis, analyze_source
from guarantees.shapes import (
    eval_dim_expr,
    extract_dim_expr_names,
    solve_single_unknown_linear_dim,
)
from tests.conftest import find_check


class _ArrayStub:
    """Minimal array-like object exposing a ``.shape`` tuple."""

    def __init__(self, shape: tuple[int, ...]) -> None:
        self.shape = shape


# ---------------------------------------------------------------------------
# Shape dimension expression helpers
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("dim", "expected"),
    [
        (4, frozenset()),
        ("2 + 3", frozenset()),
        ("N", frozenset({"N"})),
        ("N - 1", frozenset({"N"})),
        ("2 * N + M // 2", frozenset({"N", "M"})),
    ],
)
def test_extract_dim_expr_names(dim: int | str, expected: frozenset[str]) -> None:
    assert extract_dim_expr_names(dim) == expected


@pytest.mark.parametrize(
    ("dim", "env", "expected"),
    [
        (5, {}, 5),
        ("2 + 3", {}, 5),
        ("N - 1", {"N": 4}, 3),
        ("2 * N + M", {"N": 3, "M": 1}, 7),
        ("N // 2", {"N": 7}, 3),
        ("N - 1", {}, None),
        ("N // K", {"N": 4, "K": 0}, None),
    ],
)
def test_eval_dim_expr(
    dim: int | str, env: dict[str, int], expected: int | None
) -> None:
    assert eval_dim_expr(dim, env) == expected


@pytest.mark.parametrize(
    ("dim", "target", "env", "expected"),
    [
        ("N - 1", 2, {}, ("N", 3)),
        ("2 * N", 4, {}, ("N", 2)),
        ("10 - N", 7, {}, ("N", 3)),
        ("N + N", 6, {}, ("N", 3)),
        ("N + M", 7, {"M": 2}, ("N", 5)),
        ("N + 6 // 2", 5, {}, ("N", 2)),
        ("N + M", 7, {}, None),
        ("N * N", 4, {}, None),
        ("N // 2", 3, {}, None),
        ("N - N", 0, {}, None),
        ("0 * N + 5", 5, {}, None),
    ],
)
def test_solve_single_unknown_linear_dim_cases(
    dim: str, target: int, env: dict[str, int], expected: tuple[str, int] | None
) -> None:
    assert solve_single_unknown_linear_dim(dim, target, env) == expected


@pytest.mark.parametrize(
    ("dim", "target", "env"),
    [
        ("2 * N", 3, {}),
        ("N + 5", 2, {}),
        ("10 - N", 12, {}),
    ],
)
def test_solve_single_unknown_linear_dim_unsatisfiable_raises_value_error(
    dim: str, target: int, env: dict[str, int]
) -> None:
    with pytest.raises(ValueError, match="cannot satisfy integer shape expression"):
        solve_single_unknown_linear_dim(dim, target, env)


# ---------------------------------------------------------------------------
# Runtime compound Shape(...) precondition enforcement
# ---------------------------------------------------------------------------


def test_runtime_compound_shape_with_base_and_derived_param() -> None:
    @requires(lambda N: N > 1)
    @preserves_shape
    def diff_pair(
        x: Annotated[Any, Shape("N")],
        y: Annotated[Any, Shape("N - 1")],
    ) -> Annotated[Any, Shape("N")]:
        return x

    wrapped = enforce_runtime(diff_pair)
    x_ok = _ArrayStub((3,))
    assert wrapped(x_ok, _ArrayStub((2,))) is x_ok

    with pytest.raises(GuaranteeViolationError) as exc_mismatch:
        wrapped(_ArrayStub((3,)), _ArrayStub((1,)))
    assert exc_mismatch.value.guarantee == "requires"
    assert "N - 1" in str(exc_mismatch.value)

    with pytest.raises(GuaranteeViolationError) as exc_pre:
        wrapped(_ArrayStub((1,)), _ArrayStub((0,)))
    assert exc_pre.value.guarantee == "requires"


def test_runtime_single_param_compound_only_subtraction() -> None:
    @requires(lambda N: N > 1)
    def shifted(x: Annotated[Any, Shape("N - 1")]) -> Any:
        return x

    wrapped = enforce_runtime(shifted)
    ok = _ArrayStub((2,))
    assert wrapped(ok) is ok

    with pytest.raises(GuaranteeViolationError) as exc_fail:
        wrapped(_ArrayStub((0,)))
    assert exc_fail.value.guarantee == "requires"


def test_runtime_single_param_linear_multiplication_divisibility() -> None:
    @requires(lambda N: N >= 2)
    def doubled(x: Annotated[Any, Shape("2 * N")]) -> Any:
        return x

    wrapped = enforce_runtime(doubled)
    ok = _ArrayStub((4,))
    assert wrapped(ok) is ok

    with pytest.raises(GuaranteeViolationError) as exc_small:
        wrapped(_ArrayStub((2,)))
    assert exc_small.value.guarantee == "requires"

    with pytest.raises(GuaranteeViolationError) as exc_odd:
        wrapped(_ArrayStub((3,)))
    assert exc_odd.value.guarantee == "requires"
    assert "2 * N" in str(exc_odd.value)


def test_runtime_underdetermined_compound_shape_raises_violation() -> None:
    @requires(lambda N: N > 0)
    def sum_dim(x: Annotated[Any, Shape("N + M")]) -> Any:
        return x

    wrapped = enforce_runtime(sum_dim)
    with pytest.raises(GuaranteeViolationError) as exc_info:
        wrapped(_ArrayStub((5,)))
    assert exc_info.value.guarantee == "requires"
    assert "N" in str(exc_info.value)


def test_runtime_fixed_point_multi_step_compound_solving() -> None:
    @requires(lambda K: K >= 0)
    def chained_forward(
        x: Annotated[Any, Shape("N - 1")],
        y: Annotated[Any, Shape("N + K")],
    ) -> Any:
        return y

    wrapped_fwd = enforce_runtime(chained_forward)
    y_ok = _ArrayStub((5,))
    assert wrapped_fwd(_ArrayStub((3,)), y_ok) is y_ok

    with pytest.raises(GuaranteeViolationError) as exc_neg_k:
        wrapped_fwd(_ArrayStub((3,)), _ArrayStub((2,)))
    assert exc_neg_k.value.guarantee == "requires"

    @requires(lambda K: K >= 0)
    def chained_reverse(
        y: Annotated[Any, Shape("N + K")],
        x: Annotated[Any, Shape("N - 1")],
    ) -> Any:
        return y

    wrapped_rev = enforce_runtime(chained_reverse)
    assert wrapped_rev(y_ok, _ArrayStub((3,))) is y_ok

    with pytest.raises(GuaranteeViolationError) as exc_rev_neg_k:
        wrapped_rev(_ArrayStub((2,)), _ArrayStub((3,)))
    assert exc_rev_neg_k.value.guarantee == "requires"


def test_runtime_constant_compound_shape_expr_checked() -> None:
    @requires(lambda N: N > 0)
    def fixed_plus_sym(x: Annotated[Any, Shape("2 + 1", "N")]) -> Any:
        return x

    wrapped = enforce_runtime(fixed_plus_sym)
    ok = _ArrayStub((3, 2))
    assert wrapped(ok) is ok

    with pytest.raises(GuaranteeViolationError) as exc_bad:
        wrapped(_ArrayStub((4, 2)))
    assert exc_bad.value.guarantee == "requires"


# ---------------------------------------------------------------------------
# SMT @no_raise digit-limit guard for str(int) / repr(int)
# ---------------------------------------------------------------------------


def test_no_raise_str_and_repr_bounded_int_verify() -> None:
    src = """
from guarantees import no_raise, requires

@requires(lambda n: 0 <= n <= 100)
@no_raise
def fmt_str_bounded(n: int) -> str:
    return str(n)

@requires(lambda n: -1000 <= n <= 1000)
@no_raise
def fmt_repr_bounded(n: int) -> str:
    return repr(n)
"""
    report = analyze_source(src)

    res_str = find_check(report, "no_raise", function="fmt_str_bounded")
    assert res_str.outcome is Outcome.VERIFIED
    assert res_str.proof_basis is ProofBasis.DEDUCTIVE_SMT

    res_repr = find_check(report, "no_raise", function="fmt_repr_bounded")
    assert res_repr.outcome is Outcome.VERIFIED
    assert res_repr.proof_basis is ProofBasis.DEDUCTIVE_SMT


def test_no_raise_str_unbounded_int_remains_inconclusive() -> None:
    src = """
from guarantees import no_raise

@no_raise
def fmt_str_unbounded(n: int) -> str:
    return str(n)
"""
    report = analyze_source(src)
    res = find_check(report, "no_raise", function="fmt_str_unbounded")
    assert res.outcome is Outcome.INCONCLUSIVE
    assert res.counterexample is None


def test_no_raise_str_int_digit_limit_boundary() -> None:
    below = 10**639 - 1
    at_limit = 10**639
    src = f"""
from guarantees import no_raise, requires

@requires(lambda n: n == {below})
@no_raise
def below_limit(n: int) -> str:
    return str(n)

@requires(lambda n: n == {at_limit})
@no_raise
def at_digit_limit(n: int) -> str:
    return str(n)
"""
    report = analyze_source(src)

    res_below = find_check(report, "no_raise", function="below_limit")
    assert res_below.outcome is Outcome.VERIFIED
    assert res_below.proof_basis is ProofBasis.DEDUCTIVE_SMT

    res_at = find_check(report, "no_raise", function="at_digit_limit")
    assert res_at.outcome is Outcome.INCONCLUSIVE
    assert res_at.counterexample is None
