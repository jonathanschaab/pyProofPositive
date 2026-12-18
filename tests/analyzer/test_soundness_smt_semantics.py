"""Regression and negative-control tests for SMT NaN container semantics and may-raise handling."""

from __future__ import annotations

import pytest

from guarantees.analyzer.engine import analyze_source
from guarantees.analyzer.results import Outcome, ProofBasis, ReasonCode


def _find_check(report, guarantee: str, *, function: str | None = None):
    matches = [
        r
        for r in report.results
        if r.guarantee == guarantee and (function is None or r.function == function)
    ]
    assert matches, f"Expected check `{guarantee}` (function={function}), got {report.results!r}"
    return matches[0]


# ---------------------------------------------------------------------------
# 1. NaN identity short-circuiting in container membership, equality, list.remove
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("func_src", "post"),
    [
        (
            "def f(x: float) -> bool:\n    arr = [x]\n    return x in arr\n",
            "lambda x, result: result is False",
        ),
        (
            "def f(x: float) -> bool:\n    arr = [x]\n    return x not in arr\n",
            "lambda x, result: result is True",
        ),
        (
            "def f(x: float) -> bool:\n    t = (x, 1.0)\n    return x in t\n",
            "lambda x, result: result is False",
        ),
        (
            "def f(x: float) -> bool:\n    t = (x, 1.0)\n    return x not in t\n",
            "lambda x, result: result is True",
        ),
        (
            "def f(x: float) -> bool:\n    a = [x]\n    b = [x]\n    return a == b\n",
            "lambda x, result: result is False",
        ),
        (
            "def f(x: float) -> bool:\n    a = [x]\n    b = [x]\n    return a != b\n",
            "lambda x, result: result is True",
        ),
        (
            "def f(x: float) -> bool:\n    a = (x, 1.0)\n    b = (x, 1.0)\n    return a == b\n",
            "lambda x, result: result is False",
        ),
        (
            "def f(x: float) -> bool:\n    a = (x, 1.0)\n    b = (x, 1.0)\n    return a != b\n",
            "lambda x, result: result is True",
        ),
        (
            "def f(x: float) -> bool:\n    a = ((x,), 1)\n    b = ((x,), 1)\n    return a == b\n",
            "lambda x, result: result is False",
        ),
        (
            "def f(x: float) -> bool:\n    a = ([x],)\n    b = ([x],)\n    return a == b\n",
            "lambda x, result: result is False",
        ),
        (
            "def f(x: float) -> bool:\n    a = [x]\n    b = [x]\n    return a in (b,)\n",
            "lambda x, result: result is False",
        ),
    ],
    ids=[
        "list_in",
        "list_not_in",
        "tuple_in",
        "tuple_not_in",
        "list_eq",
        "list_neq",
        "tuple_eq",
        "tuple_neq",
        "nested_tuple_eq",
        "tuple_of_list_eq",
        "list_in_tuple",
    ],
)
def test_nan_container_membership_and_equality_fail_closed(func_src: str, post: str) -> None:
    src = (
        "import math\n"
        "from guarantees import requires, ensures\n\n"
        "@requires(lambda x: math.isnan(x))\n"
        f"@ensures({post})\n"
        f"{func_src}"
    )
    res = _find_check(analyze_source(src), "ensures", function="f")
    assert res.outcome is Outcome.INCONCLUSIVE
    assert res.reason_code is ReasonCode.UNSUPPORTED_CONSTRUCT
    assert res.counterexample is None


@pytest.mark.parametrize(
    "expr",
    [
        "t = (x, 1.0)\n    return x in t",
        "a = (x,)\n    b = (x,)\n    return a == b",
    ],
    ids=["optional_float_in_tuple", "optional_float_tuple_eq"],
)
def test_nan_optional_float_in_tuple_fails_closed(expr: str) -> None:
    src = f"""
import math
from guarantees import requires, ensures

@requires(lambda x: x is not None and math.isnan(x))
@ensures(lambda x, result: result is False)
def f(x: float | None) -> bool:
    {expr}
"""
    res = _find_check(analyze_source(src), "ensures", function="f")
    assert res.outcome is Outcome.INCONCLUSIVE
    assert res.reason_code is ReasonCode.UNSUPPORTED_CONSTRUCT


@pytest.mark.parametrize(
    ("body", "post"),
    [
        ("arr = [x]\n    return x in arr", "lambda x, result: result is True"),
        ("arr = [x]\n    return x in arr", "lambda x, result: result is False"),
        ("a = [x]\n    b = [x]\n    return a == b", "lambda x, result: result is True"),
    ],
    ids=["unguarded_list_in_true", "unguarded_list_in_false", "unguarded_list_eq_true"],
)
def test_unguarded_float_container_operations_are_inconclusive(body: str, post: str) -> None:
    src = f"""
from guarantees import ensures

@ensures({post})
def f(x: float) -> bool:
    {body}
"""
    res = _find_check(analyze_source(src), "ensures", function="f")
    assert res.outcome is Outcome.INCONCLUSIVE
    assert res.reason_code is ReasonCode.UNSUPPORTED_CONSTRUCT


def test_nan_list_in_requires_predicate_does_not_falsely_verify() -> None:
    src = """
import math
from guarantees import requires, ensures

@requires(lambda x: x in [x])
@ensures(lambda x, result: result == 1)
def f(x: float) -> int:
    if math.isnan(x):
        return 0
    return 1
"""
    res = _find_check(analyze_source(src), "ensures", function="f")
    assert res.outcome is not Outcome.VERIFIED


def test_nan_list_remove_does_not_fabricate_refutation_or_dead_path_verification() -> None:
    no_raise_src = """
import math
from guarantees import requires, no_raise

@requires(lambda x: math.isnan(x))
@no_raise
def f(x: float) -> None:
    arr = [x]
    arr.remove(x)
"""
    nr = _find_check(analyze_source(no_raise_src), "no_raise", function="f")
    assert nr.outcome is Outcome.INCONCLUSIVE
    assert nr.reason_code is ReasonCode.UNSUPPORTED_CONSTRUCT
    assert nr.counterexample is None

    post_src = """
import math
from guarantees import requires, ensures

@requires(lambda x: math.isnan(x))
@ensures(lambda x, result: result == 999)
def g(x: float) -> int:
    arr = [x]
    arr.remove(x)
    return 0
"""
    ens = _find_check(analyze_source(post_src), "ensures", function="g")
    assert ens.outcome is Outcome.INCONCLUSIVE
    assert ens.reason_code is ReasonCode.UNSUPPORTED_CONSTRUCT


@pytest.mark.parametrize(
    ("src", "guarantee"),
    [
        (
            """
import math
from guarantees import requires, ensures

@requires(lambda x: not math.isnan(x))
@ensures(lambda x, result: result is True)
def f(x: float) -> bool:
    arr = [x]
    return x in arr
""",
            "ensures",
        ),
        (
            """
import math
from guarantees import requires, ensures

@requires(lambda x: not math.isnan(x))
@ensures(lambda x, result: result is True)
def f(x: float) -> bool:
    t = (x, 1.0)
    return x in t
""",
            "ensures",
        ),
        (
            """
import math
from guarantees import requires, ensures

@requires(lambda x: not math.isnan(x))
@ensures(lambda x, result: result is True)
def f(x: float) -> bool:
    a = [x]
    b = [x]
    return a == b
""",
            "ensures",
        ),
        (
            """
import math
from guarantees import requires, ensures

@requires(lambda x: not math.isnan(x))
@ensures(lambda x, result: result is True)
def f(x: float) -> bool:
    a = (x, 1.0)
    b = (x, 1.0)
    return a == b
""",
            "ensures",
        ),
        (
            """
import math
from guarantees import requires, no_raise, ensures

@requires(lambda x: not math.isnan(x))
@no_raise
@ensures(lambda x, result: result == 0)
def f(x: float) -> int:
    arr = [x]
    arr.remove(x)
    return len(arr)
""",
            "no_raise",
        ),
        (
            """
import math
from guarantees import requires, ensures

@requires(lambda x: not math.isnan(x))
@ensures(lambda x, result: result == [x])
def f(x: float) -> list[float]:
    return [x]
""",
            "ensures",
        ),
        (
            """
import math
from guarantees import requires, no_raise

@requires(lambda x: not math.isnan(x))
@requires(lambda x, arr: x in arr)
@no_raise
def f(x: float, arr: list[float]) -> None:
    arr.remove(x)
""",
            "no_raise",
        ),
        (
            """
import math
from guarantees import requires, ensures

@requires(lambda x: math.isnan(x))
@ensures(lambda x, result: result is False)
def f(x: float) -> bool:
    arr = [1.0, 2.0]
    return x in arr
""",
            "ensures",
        ),
        (
            """
from guarantees import requires, ensures

@requires(lambda arr: len(arr) == 1 and arr[0] == 1.0)
@ensures(lambda arr, result: result is True)
def f(arr: list[float]) -> bool:
    return 1.0 in arr
""",
            "ensures",
        ),
        (
            """
from guarantees import no_raise

@no_raise
def f() -> None:
    arr = [1.0, 2.0]
    arr.remove(1.0)
""",
            "no_raise",
        ),
        (
            """
from guarantees import ensures

@ensures(lambda x, result: result is True)
def f(x: float) -> bool:
    a = [x]
    return a == a
""",
            "ensures",
        ),
        (
            """
from guarantees import ensures

@ensures(lambda x, result: result is True)
def f(x: float) -> bool:
    a = [x]
    b = a.copy()
    return a == b
""",
            "ensures",
        ),
        (
            """
from guarantees import ensures

@ensures(lambda x, result: result is True)
def f(x: float) -> bool:
    t = (x, 1.0)
    return t == t
""",
            "ensures",
        ),
        (
            """
import math
from guarantees import requires, ensures

@requires(lambda x: math.isnan(x))
@ensures(lambda x, result: result is False)
def f(x: float) -> bool:
    return x == x
""",
            "ensures",
        ),
        (
            """
from guarantees import requires, ensures

@requires(lambda x: x is None)
@ensures(lambda x, y, result: result is False)
def f(x: float | None, y: float) -> bool:
    return x in (y, 1.0)
""",
            "ensures",
        ),
        (
            """
from guarantees import no_raise, ensures

@no_raise
@ensures(lambda x, result: result is True)
def f(x: int) -> bool:
    arr = [x]
    ok = (x in arr) and (arr == [x]) and ((x, 1) == (x, 1))
    arr.remove(x)
    return ok and len(arr) == 0
""",
            "ensures",
        ),
    ],
    ids=[
        "non_nan_list_in",
        "non_nan_tuple_in",
        "non_nan_list_eq",
        "non_nan_tuple_eq",
        "non_nan_list_remove",
        "non_nan_ensures_list_eq",
        "chained_requires_non_nan_remove",
        "nan_probe_in_non_nan_list",
        "const_non_nan_probe_in_float_list",
        "const_non_nan_list_remove",
        "same_float_list_self_eq",
        "shallow_copy_float_list_eq",
        "same_float_tuple_self_eq",
        "scalar_nan_self_eq_false",
        "none_in_float_tuple",
        "int_containers_unaffected",
    ],
)
def test_non_nan_and_non_float_container_operations_still_verify(
    src: str, guarantee: str
) -> None:
    res = _find_check(analyze_source(src), guarantee, function="f")
    assert res.outcome is Outcome.VERIFIED


# ---------------------------------------------------------------------------
# 2. check_no_raise must not fabricate REFUTED counterexamples on may-raise
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("src", "expected_reason", "expected_exc"),
    [
        (
            """
from guarantees import requires, no_raise

@requires(lambda s: s == "123")
@no_raise
def f(s: str) -> int:
    return int(s)
""",
            ReasonCode.DOMAIN_ERROR,
            "ValueError",
        ),
        (
            """
from guarantees import requires, no_raise

@requires(lambda s: s == "3.5")
@no_raise
def f(s: str) -> float:
    return float(s)
""",
            ReasonCode.DOMAIN_ERROR,
            "ValueError",
        ),
        (
            """
from guarantees import no_raise

@no_raise
def f(s: str) -> int:
    return int(s)
""",
            ReasonCode.DOMAIN_ERROR,
            "ValueError",
        ),
        (
            """
from guarantees import requires, no_raise

@requires(lambda s: s == "123")
@no_raise
def f(s: str) -> int:
    try:
        return int(s)
    except ValueError:
        raise RuntimeError("bad")
""",
            ReasonCode.UNHANDLED_RAISE,
            "RuntimeError",
        ),
        (
            """
from guarantees import requires, no_raise

@requires(lambda s: s == "123")
@no_raise
def f(s: str) -> int:
    try:
        return int(s)
    except ValueError:
        raise
""",
            ReasonCode.UNHANDLED_RAISE,
            "ValueError",
        ),
        (
            """
from guarantees import requires, no_raise

@no_raise(allowed=(ValueError,))
def helper(x: int) -> int:
    if x < 0:
        raise ValueError("neg")
    return x

@requires(lambda x: x == 5)
@no_raise
def f(x: int) -> int:
    return helper(x)
""",
            ReasonCode.UNHANDLED_RAISE,
            "ValueError",
        ),
        (
            """
import re
from guarantees import no_raise

@no_raise
def f(s: str) -> str:
    return re.sub("(a)", "b", s)
""",
            ReasonCode.UNHANDLED_RAISE,
            "re.PatternError",
        ),
        (
            """
from guarantees import requires, no_raise

@requires(lambda s, n: s == "123" and n >= 1)
@no_raise
def f(s: str, n: int) -> int:
    total = 0
    i = 0
    while i < n:
        # invariant: i >= 0
        total = total + int(s)
        i = i + 1
    return total
""",
            ReasonCode.DOMAIN_ERROR,
            "ValueError",
        ),
    ],
    ids=[
        "int_str_valid_precondition",
        "float_str_valid_precondition",
        "int_str_unguarded",
        "int_str_caught_and_wrapped",
        "int_str_caught_and_reraised",
        "workspace_callee_may_raise",
        "stub_callee_may_raise",
        "int_str_inside_loop_bmc",
    ],
)
def test_may_raise_obligations_return_inconclusive_without_counterexample(
    src: str, expected_reason: ReasonCode, expected_exc: str
) -> None:
    res = _find_check(analyze_source(src), "no_raise", function="f")
    assert res.outcome is Outcome.INCONCLUSIVE
    assert res.proof_basis is ProofBasis.UNPROVEN_SUBSET
    assert res.reason_code is expected_reason
    assert res.counterexample is None
    assert any(f"`{expected_exc}`" in h.message for h in res.hints)


def test_definite_exception_still_refutes_even_after_may_raise_call() -> None:
    src = """
from guarantees import no_raise

@no_raise
def f(s: str, x: int) -> int:
    n = int(s)
    return n // x
"""
    res = _find_check(analyze_source(src), "no_raise", function="f")
    assert res.outcome is Outcome.REFUTED
    assert res.proof_basis is ProofBasis.COUNTEREXAMPLE_SMT
    assert res.reason_code is ReasonCode.DIVISION_BY_ZERO
    assert res.counterexample is not None
    assert res.counterexample.exception_type == "ZeroDivisionError"
    assert res.counterexample.inputs["x"] == 0


@pytest.mark.parametrize(
    ("src", "expected_exc"),
    [
        (
            """
from guarantees import no_raise

@no_raise
def f(x: int) -> int:
    return 1 // x
""",
            "ZeroDivisionError",
        ),
        (
            """
from guarantees import no_raise

@no_raise
def f(arr: list[int], i: int) -> int:
    return arr[i]
""",
            "IndexError",
        ),
        (
            """
from guarantees import no_raise

@no_raise
def f(d: dict[str, int], k: str) -> int:
    return d[k]
""",
            "KeyError",
        ),
        (
            """
import math
from guarantees import no_raise

@no_raise
def f(x: float) -> float:
    return math.sqrt(x)
""",
            "ValueError",
        ),
        (
            """
from guarantees import no_raise

@no_raise
def f() -> int:
    return int("not-a-number")
""",
            "ValueError",
        ),
        (
            """
from guarantees import no_raise

@no_raise
def f(x: int) -> int:
    try:
        return 1 // x
    except ZeroDivisionError:
        raise RuntimeError("div0")
""",
            "RuntimeError",
        ),
    ],
    ids=[
        "zero_division",
        "index_error",
        "key_error",
        "math_sqrt_domain",
        "const_invalid_int_str",
        "definite_except_reraise",
    ],
)
def test_definite_exceptions_still_refute_with_concrete_counterexample(
    src: str, expected_exc: str
) -> None:
    res = _find_check(analyze_source(src), "no_raise", function="f")
    assert res.outcome is Outcome.REFUTED
    assert res.proof_basis is ProofBasis.COUNTEREXAMPLE_SMT
    assert res.counterexample is not None
    assert res.counterexample.exception_type == expected_exc


@pytest.mark.parametrize(
    "src",
    [
        """
from guarantees import no_raise

@no_raise(allowed=(ValueError,))
def f(s: str) -> int:
    return int(s)
""",
        """
from guarantees import no_raise

@no_raise
def f(s: str) -> int:
    try:
        return int(s)
    except ValueError:
        return 0
""",
        """
from guarantees import requires, no_raise

@requires(lambda x: x > 0)
@no_raise
def f(x: int, s: str) -> int:
    if x < 0:
        return int(s)
    return x
""",
    ],
    ids=["allowed_value_error", "caught_value_error", "unreachable_may_raise_branch"],
)
def test_allowed_caught_or_unreachable_may_raise_verifies(src: str) -> None:
    res = _find_check(analyze_source(src), "no_raise", function="f")
    assert res.outcome is Outcome.VERIFIED
