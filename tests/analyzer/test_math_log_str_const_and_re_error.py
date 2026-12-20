"""Tests for 2-argument math.log, constant/symbolic str(int) digit limits, and re.error portability."""

from __future__ import annotations

import pytest

from guarantees.analyzer import Outcome, ProofBasis, ReasonCode, analyze_source
from guarantees.analyzer.exceptions_hierarchy import (
    exception_is_covered,
    is_exception_subclass,
)
from tests.conftest import find_check


# ---------------------------------------------------------------------------
# math.log arity handling
# ---------------------------------------------------------------------------


def test_math_log_two_arg_is_inconclusive_unsupported() -> None:
    src = """
import math
from guarantees import no_raise

@no_raise
def f(x: float) -> float:
    return math.log(x, 10)
"""
    res = find_check(analyze_source(src), "no_raise", function="f")
    assert res.outcome is Outcome.INCONCLUSIVE
    assert res.reason_code is ReasonCode.UNSUPPORTED_CONSTRUCT
    assert res.counterexample is None


@pytest.mark.parametrize(
    "call_expr",
    ["math.log()", "math.log(x, 10, 2)"],
    ids=["zero_args", "three_args"],
)
def test_math_log_invalid_arity_refuted_as_type_error(call_expr: str) -> None:
    src = f"""
import math
from guarantees import no_raise

@no_raise
def f(x: float) -> float:
    return {call_expr}
"""
    res = find_check(analyze_source(src), "no_raise", function="f")
    assert res.outcome is Outcome.REFUTED
    assert res.reason_code is ReasonCode.UNHANDLED_RAISE
    assert res.counterexample is not None
    assert res.counterexample.exception_type == "TypeError"


@pytest.mark.parametrize(
    ("param_type", "precond"),
    [
        ("int", "x > 0"),
        ("float", "x > 0.0 and x < 10.0"),
    ],
    ids=["positive_int", "bounded_positive_float"],
)
def test_math_log_one_arg_positive_verifies(param_type: str, precond: str) -> None:
    src = f"""
import math
from guarantees import no_raise, requires

@requires(lambda x: {precond})
@no_raise
def f(x: {param_type}) -> float:
    return math.log(x)
"""
    res = find_check(analyze_source(src), "no_raise", function="f")
    assert res.outcome is Outcome.VERIFIED
    assert res.proof_basis is ProofBasis.DEDUCTIVE_SMT


# ---------------------------------------------------------------------------
# Consistent int_max_str_digits threshold for constant and symbolic str/repr
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("func", ["str", "repr"])
@pytest.mark.parametrize(
    "literal",
    [str(10**700), f"-{10**700}"],
    ids=["positive_701_digits", "negative_701_digits"],
)
def test_const_str_repr_over_min_digit_limit_is_inconclusive(
    func: str, literal: str
) -> None:
    src = f"""
from guarantees import no_raise

@no_raise
def f() -> str:
    return {func}({literal})
"""
    res = find_check(analyze_source(src), "no_raise", function="f")
    assert res.outcome is Outcome.INCONCLUSIVE
    assert res.reason_code is ReasonCode.UNHANDLED_RAISE
    assert res.counterexample is None


@pytest.mark.parametrize("func", ["str", "repr"])
def test_const_and_symbolic_str_repr_above_digit_limit_match(func: str) -> None:
    big = 10**700
    src = f"""
from guarantees import no_raise, requires

@no_raise
def const_call() -> str:
    return {func}({big})

@requires(lambda n: n == {big})
@no_raise
def sym_call(n: int) -> str:
    return {func}(n)
"""
    report = analyze_source(src)
    const_res = find_check(report, "no_raise", function="const_call")
    sym_res = find_check(report, "no_raise", function="sym_call")
    assert const_res.outcome is Outcome.INCONCLUSIVE
    assert sym_res.outcome is Outcome.INCONCLUSIVE
    assert const_res.reason_code is sym_res.reason_code is ReasonCode.UNHANDLED_RAISE
    assert const_res.counterexample is None
    assert sym_res.counterexample is None


@pytest.mark.parametrize("func", ["str", "repr"])
def test_const_str_repr_below_min_digit_limit_verifies(func: str) -> None:
    below = 10**639 - 1
    src = f"""
from guarantees import no_raise

@no_raise
def f() -> str:
    return {func}({below})
"""
    res = find_check(analyze_source(src), "no_raise", function="f")
    assert res.outcome is Outcome.VERIFIED
    assert res.proof_basis is ProofBasis.DEDUCTIVE_SMT


# ---------------------------------------------------------------------------
# Portable re.error canonicalization and stub hints
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("call_expr", "ret_type"),
    [
        ("re.match(pat, s) is not None", "bool"),
        ("re.search(pat, s) is not None", "bool"),
        ('re.sub(pat, "b", s)', "str"),
    ],
    ids=["re_match", "re_search", "re_sub"],
)
def test_re_stubs_report_portable_re_error_hint(call_expr: str, ret_type: str) -> None:
    src = f"""
import re
from guarantees import no_raise

@no_raise
def f(pat: str, s: str) -> {ret_type}:
    return {call_expr}
"""
    res = find_check(analyze_source(src), "no_raise", function="f")
    assert res.outcome is Outcome.INCONCLUSIVE
    assert res.reason_code is ReasonCode.UNHANDLED_RAISE
    hint_text = "\n".join(h.message for h in res.hints)
    assert "`re.error`" in hint_text
    assert "re.PatternError" not in hint_text


@pytest.mark.parametrize(
    ("child", "parent"),
    [
        ("re.error", "re.PatternError"),
        ("re.PatternError", "re.error"),
        ("re.error", "Exception"),
        ("re.PatternError", "Exception"),
    ],
)
def test_re_error_and_pattern_error_hierarchy_symmetry(
    child: str, parent: str
) -> None:
    assert is_exception_subclass(child, parent) is True
    assert exception_is_covered(child, (parent,)) is True


@pytest.mark.parametrize(
    "allowed",
    [
        "re.error, TypeError, ValueError, IndexError, OverflowError, RecursionError",
        "re.PatternError, TypeError, ValueError, IndexError, OverflowError, RecursionError",
    ],
    ids=["allowed_re_error", "allowed_re_pattern_error"],
)
def test_re_sub_allows_both_re_error_and_pattern_error(allowed: str) -> None:
    src = f"""
import re
from guarantees import no_raise

@no_raise(allowed=({allowed}))
def f(s: str) -> str:
    return re.sub("(a)", "b", s)
"""
    res = find_check(analyze_source(src), "no_raise", function="f")
    assert res.outcome is Outcome.VERIFIED


@pytest.mark.parametrize(
    "exc_name",
    ["re.error", "re.PatternError"],
    ids=["except_re_error", "except_re_pattern_error"],
)
def test_re_sub_except_handles_both_re_error_and_pattern_error(exc_name: str) -> None:
    src = f"""
import re
from guarantees import no_raise

@no_raise(allowed=(TypeError, ValueError, IndexError, OverflowError, RecursionError))
def f(s: str) -> str:
    try:
        return re.sub("(a)", "b", s)
    except {exc_name}:
        return ""
"""
    res = find_check(analyze_source(src), "no_raise", function="f")
    assert res.outcome is Outcome.VERIFIED
