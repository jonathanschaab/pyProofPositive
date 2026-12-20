"""Soundness tests for SMT over-approximation validation, banker's rounding, bool coercion, unbound calls, and constant-time header refinement."""

from __future__ import annotations

import pytest

from guarantees.analyzer import analyze_source
from guarantees.analyzer.results import CheckResult, Outcome, ReasonCode


def _find_check(rep, guarantee: str, *, function: str) -> CheckResult:
    matches = [r for r in rep.results if r.guarantee == guarantee and r.function == function]
    assert len(matches) == 1, f"Expected 1 check for {function}@{guarantee}, got {matches!r}"
    return matches[0]


# ---------------------------------------------------------------------------
# 1. Over-approximated list mutators record abstract sources
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "body", "post"),
    [
        ("pop_index", "a = [1, 2]\n    a.pop(0)\n    return a[0]", "result == 2"),
        ("reverse", "a = [1, 2]\n    a.reverse()\n    return a[1]", "result == 1"),
        ("sort", "a = [2, 1]\n    a.sort()\n    return a[0]", "result == 1"),
        ("extend", "a = [1]\n    a.extend([2])\n    return a[0]", "result == 1"),
        ("insert", "a = [1, 2]\n    a.insert(0, 9)\n    return a[0]", "result == 9"),
        ("remove", "a = [1, 2]\n    a.remove(1)\n    return a[0]", "result == 2"),
        ("iadd", "a = [1]\n    a += [2]\n    return a[0]", "result == 1"),
        ("del_item", "a = [1, 2]\n    del a[0]\n    return a[0]", "result == 2"),
    ],
)
def test_overapproximated_list_mutator_element_access_is_inconclusive(
    name: str, body: str, post: str
) -> None:
    src = f"""
from guarantees import ensures

@ensures(lambda result: {post})
def f() -> int:
    {body}
"""
    rep = analyze_source(src)
    res = _find_check(rep, "ensures", function="f")
    assert res.outcome is Outcome.INCONCLUSIVE, f"{name}: expected INCONCLUSIVE, got {res!r}"


@pytest.mark.parametrize(
    ("name", "body", "post", "expected"),
    [
        ("reverse_len_wrong", "a = [1, 2]\n    a.reverse()\n    return len(a)", "result == 99", Outcome.REFUTED),
        ("reverse_len_exact", "a = [1, 2]\n    a.reverse()\n    return len(a)", "result == 2", Outcome.VERIFIED),
        ("sort_len_wrong", "a = [2, 1]\n    a.sort()\n    return len(a)", "result == 99", Outcome.REFUTED),
        ("pop_index_len_exact", "a = [1, 2]\n    a.pop(0)\n    return len(a)", "result == 1", Outcome.VERIFIED),
        ("extend_len_wrong", "a = [1]\n    a.extend([2])\n    return len(a)", "result == 5", Outcome.REFUTED),
        ("insert_len_exact", "a = [1, 2]\n    a.insert(0, 9)\n    return len(a)", "result == 3", Outcome.VERIFIED),
        ("iadd_len_wrong", "a = [1, 2]\n    a += [3]\n    return len(a)", "result == 5", Outcome.REFUTED),
        ("del_len_exact", "a = [1, 2]\n    del a[0]\n    return len(a)", "result == 1", Outcome.VERIFIED),
    ],
)
def test_overapproximated_list_mutator_preserves_exact_length(
    name: str, body: str, post: str, expected: Outcome
) -> None:
    src = f"""
from guarantees import ensures

@ensures(lambda result: {post})
def f() -> int:
    {body}
"""
    rep = analyze_source(src)
    res = _find_check(rep, "ensures", function="f")
    assert res.outcome is expected, f"{name}: expected {expected}, got {res!r}"


# ---------------------------------------------------------------------------
# 2. Exact banker's rounding (tie-to-even) for builtins.round(float)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("expr", "expected_int", "expected_outcome"),
    [
        ("round(0.5)", 0, Outcome.VERIFIED),
        ("round(1.5)", 2, Outcome.VERIFIED),
        ("round(2.5)", 2, Outcome.VERIFIED),
        ("round(-0.5)", 0, Outcome.VERIFIED),
        ("round(-1.5)", -2, Outcome.VERIFIED),
        ("round(-2.5)", -2, Outcome.VERIFIED),
        ("round(0.5)", 1, Outcome.REFUTED),
        ("round(1.5)", 1, Outcome.REFUTED),
        ("round(-0.5)", -1, Outcome.REFUTED),
        ("round(-1.5)", -1, Outcome.REFUTED),
    ],
)
def test_round_float_bankers_rounding(
    expr: str, expected_int: int, expected_outcome: Outcome
) -> None:
    src = f"""
from guarantees import ensures

@ensures(lambda result: result == {expected_int})
def f() -> int:
    return {expr}
"""
    rep = analyze_source(src)
    res = _find_check(rep, "ensures", function="f")
    assert res.outcome is expected_outcome, f"{expr} == {expected_int}: got {res!r}"


def test_round_float_is_canonical_across_calls() -> None:
    src = """
import math
from guarantees import ensures, requires

@requires(lambda x: math.isfinite(x))
@ensures(lambda x, result: result is True)
def f(x: float) -> bool:
    return round(x) == round(x)
"""
    rep = analyze_source(src)
    res = _find_check(rep, "ensures", function="f")
    assert res.outcome is Outcome.VERIFIED, res


# ---------------------------------------------------------------------------
# 3. Void callees with may_raise_flags and relational obligation validation
# ---------------------------------------------------------------------------


def test_void_may_raise_callee_prevents_false_refuted_ensures() -> None:
    src = """
from guarantees import ensures, no_raise

@no_raise(allowed=(ValueError,))
def helper(x: int) -> None:
    if x == 0:
        raise ValueError("bad")

@ensures(lambda x, result: result == 2)
def f(x: int) -> int:
    helper(x)
    return 1
"""
    rep = analyze_source(src)
    res = _find_check(rep, "ensures", function="f")
    assert res.outcome is Outcome.INCONCLUSIVE, res


def test_void_may_raise_callee_prevents_false_refuted_no_raise() -> None:
    src = """
from guarantees import no_raise

@no_raise(allowed=(ValueError,))
def helper(x: int) -> None:
    if x == 0:
        raise ValueError("bad")

@no_raise(allowed=(ValueError,))
def f_allowed(x: int) -> int:
    helper(x)
    return 1 // 0

@no_raise
def f_disallowed(x: int) -> int:
    helper(x)
    return 1 // 0
"""
    rep = analyze_source(src)
    assert _find_check(rep, "no_raise", function="f_allowed").outcome is Outcome.INCONCLUSIVE
    assert _find_check(rep, "no_raise", function="f_disallowed").outcome is Outcome.REFUTED


def test_void_may_raise_callee_prevents_false_refuted_no_nan_or_inf() -> None:
    src = """
from guarantees import no_nan_or_inf, no_raise

@no_raise(allowed=(ValueError,))
def helper(x: int) -> None:
    if x == 0:
        raise ValueError("bad")

@no_nan_or_inf
def f(x: int) -> float:
    helper(x)
    return float("nan")
"""
    rep = analyze_source(src)
    res = _find_check(rep, "no_nan_or_inf", function="f")
    assert res.outcome is Outcome.INCONCLUSIVE, res


def test_void_may_raise_callee_in_dead_branch_preserves_refuted_ensures() -> None:
    src = """
from guarantees import ensures, no_raise

@no_raise(allowed=(ValueError,))
def helper(x: int) -> None:
    if x == 0:
        raise ValueError("bad")

@ensures(lambda x, result: result == 2)
def f(x: int) -> int:
    if x > 0:
        return 1
    helper(x)
    return 1
"""
    rep = analyze_source(src)
    res = _find_check(rep, "ensures", function="f")
    assert res.outcome is Outcome.REFUTED, res


def test_relational_obligation_case_a_with_may_raise_callee_is_inconclusive() -> None:
    src = """
from guarantees import constant_time, no_raise

@no_raise(allowed=(ValueError,))
def helper(pub: int) -> None:
    if pub == 0:
        raise ValueError("bad")

@constant_time(secret_args=("secret",))
def f(secret: int, pub: int) -> int:
    helper(pub)
    if secret > 0:
        return 1 // 0
    return 0
"""
    rep = analyze_source(src)
    res = _find_check(rep, "constant_time", function="f")
    assert res.outcome is Outcome.INCONCLUSIVE, res


def test_relational_obligation_case_b_with_may_raise_callee_is_inconclusive() -> None:
    src = """
from guarantees import constant_time, no_raise

@no_raise(allowed=(RuntimeError,))
def helper(pub: int) -> None:
    if pub == 0:
        raise RuntimeError("boom")

@constant_time(secret_args=("secret",))
def f(secret: int, pub: int) -> int:
    helper(pub)
    if secret > 0:
        raise ValueError("a")
    raise KeyError("b")
"""
    rep = analyze_source(src)
    res = _find_check(rep, "constant_time", function="f")
    assert res.outcome is Outcome.INCONCLUSIVE, res


def test_relational_obligation_case_a_and_b_without_may_raise_refute() -> None:
    src = """
from guarantees import constant_time, no_raise

@no_raise(allowed=(ValueError,))
def helper(pub: int) -> None:
    if pub == 0:
        raise ValueError("bad")

@constant_time(secret_args=("secret",))
def case_a(secret: int, pub: int) -> int:
    if secret > 0:
        return 1 // 0
    return 0

@constant_time(secret_args=("secret",))
def case_a_dead_may_raise(secret: int, pub: int) -> int:
    if pub == 999:
        helper(pub)
    if secret > 0:
        return 1 // 0
    return 0

@constant_time(secret_args=("secret",))
def case_b(secret: int, pub: int) -> int:
    if secret > 0:
        raise ValueError("a")
    raise KeyError("b")
"""
    rep = analyze_source(src)
    assert _find_check(rep, "constant_time", function="case_a").outcome is Outcome.REFUTED
    assert _find_check(rep, "constant_time", function="case_a_dead_may_raise").outcome is Outcome.REFUTED
    assert _find_check(rep, "constant_time", function="case_b").outcome is Outcome.REFUTED


# ---------------------------------------------------------------------------
# 4. bool coercion in math.* and range(...)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "body", "post"),
    [
        ("isqrt_true", "return math.isqrt(True)", "result == 1"),
        ("isqrt_false", "return math.isqrt(False)", "result == 0"),
        ("floor_true", "return math.floor(True)", "result == 1"),
        ("floor_false", "return math.floor(False)", "result == 0"),
        ("ceil_true", "return math.ceil(True)", "result == 1"),
        ("ceil_false", "return math.ceil(False)", "result == 0"),
        ("log_true", "return math.log(True)", "result == 0.0"),
        ("log2_true", "return math.log2(True)", "result == 0.0"),
        ("sqrt_true", "return math.sqrt(True)", "result == 1.0"),
        ("sqrt_false", "return math.sqrt(False)", "result == 0.0"),
        ("float_add_bool", "return 1.0 + True", "result == 2.0"),
    ],
)
def test_math_and_float_ops_coerce_bool(name: str, body: str, post: str) -> None:
    ret_t = "float" if ("log" in name or "sqrt" in name or "float" in name) else "int"
    src = f"""
import math
from guarantees import ensures

@ensures(lambda result: {post})
def f() -> {ret_t}:
    {body}
"""
    rep = analyze_source(src)
    res = _find_check(rep, "ensures", function="f")
    assert res.outcome is Outcome.VERIFIED, f"{name}: got {res!r}"


def test_math_gcd_accepts_bool_without_type_error() -> None:
    src = """
import math
from guarantees import no_raise

@no_raise
def f(a: bool, b: bool) -> int:
    return math.gcd(a, b)
"""
    rep = analyze_source(src)
    res = _find_check(rep, "no_raise", function="f")
    assert res.outcome is Outcome.VERIFIED, res


@pytest.mark.parametrize("func", ["math.log", "math.log2"])
def test_math_log_false_raises_value_error_not_type_error(func: str) -> None:
    src = f"""
import math
from guarantees import no_raise

@no_raise
def f() -> float:
    return {func}(False)
"""
    rep = analyze_source(src)
    res = _find_check(rep, "no_raise", function="f")
    assert res.outcome is Outcome.REFUTED, res
    assert res.reason_code is ReasonCode.DOMAIN_ERROR, res
    assert res.counterexample is not None
    assert res.counterexample.exception_type == "ValueError"


def test_range_coerces_bool_and_optional_bool() -> None:
    src = """
from guarantees import ensures, no_raise

@no_raise
def f_bool(b: bool) -> int:
    for _ in range(b):
        return 1
    return 0

@no_raise
@ensures(lambda result: result == 99)
def f_true_wrong() -> int:
    for _ in range(True):
        return 1
    return 0

@no_raise
@ensures(lambda result: result == 0)
def f_false() -> int:
    for _ in range(False):
        return 1
    return 0

@no_raise
def f_opt_unsafe(b: bool | None) -> int:
    total = 0
    for _ in range(b):
        total += 1
    return total

@no_raise
def f_opt_safe(b: bool | None) -> int:
    total = 0
    if b is not None:
        for _ in range(b):
            total += 1
    return total
"""
    rep = analyze_source(src)
    assert _find_check(rep, "no_raise", function="f_bool").outcome is Outcome.VERIFIED
    assert _find_check(rep, "no_raise", function="f_true_wrong").outcome is Outcome.VERIFIED
    assert _find_check(rep, "ensures", function="f_true_wrong").outcome is Outcome.REFUTED
    assert _find_check(rep, "ensures", function="f_false").outcome is Outcome.VERIFIED
    assert _find_check(rep, "no_raise", function="f_opt_unsafe").outcome is Outcome.REFUTED
    assert _find_check(rep, "no_raise", function="f_opt_safe").outcome is Outcome.VERIFIED


def test_math_and_range_reject_non_numeric_str() -> None:
    src = """
import math
from guarantees import no_raise

@no_raise
def bad_isqrt() -> int:
    return math.isqrt("abc")  # type: ignore[arg-type]

@no_raise
def bad_range() -> int:
    total = 0
    for _ in range("abc"):  # type: ignore[arg-type]
        total += 1
    return total
"""
    rep = analyze_source(src)
    assert _find_check(rep, "no_raise", function="bad_isqrt").outcome is Outcome.REFUTED
    assert _find_check(rep, "no_raise", function="bad_range").outcome is Outcome.REFUTED


# ---------------------------------------------------------------------------
# 5. Qualified unbound container calls in SMT
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "header", "call"),
    [
        ("bare_list", "", "list.append(xs, 1)"),
        ("builtins_list", "import builtins", "builtins.list.append(xs, 1)"),
        ("aliased_builtins_list", "import builtins as b", "b.list.append(xs, 1)"),
        ("from_builtins_alias", "from builtins import list as L", "L.append(xs, 1)"),
    ],
)
def test_unbound_list_append_variants(name: str, header: str, call: str) -> None:
    src = f"""
{header}
from guarantees import ensures

@ensures(lambda result: result == 2)
def f_ok() -> int:
    xs = [10]
    {call}
    return len(xs)

@ensures(lambda result: result == 99)
def f_bad() -> int:
    xs = [10]
    {call}
    return len(xs)
"""
    rep = analyze_source(src)
    assert _find_check(rep, "ensures", function="f_ok").outcome is Outcome.VERIFIED, name
    assert _find_check(rep, "ensures", function="f_bad").outcome is Outcome.REFUTED, name


def test_unbound_dict_get_and_non_list_dict_unbound_str_do_not_crash() -> None:
    src = """
import builtins
from guarantees import ensures

@ensures(lambda result: result == 7)
def dict_get_unbound() -> int:
    d = {"a": 7}
    return builtins.dict.get(d, "a", 0)

@ensures(lambda s, result: result == s)
def str_lower_unbound(s: str) -> str:
    return builtins.str.lower(s)
"""
    rep = analyze_source(src)
    assert _find_check(rep, "ensures", function="dict_get_unbound").outcome is Outcome.VERIFIED
    assert _find_check(rep, "ensures", function="str_lower_unbound").outcome is Outcome.INCONCLUSIVE


def test_unbound_container_call_respects_shadowed_local_name() -> None:
    src = """
from guarantees import ensures

@ensures(lambda result: result == 1)
def shadowed_list() -> int:
    class Fake:
        def append(self, xs, v):
            return 1
    list = Fake()
    xs = [10]
    list.append(xs, 99)
    return len(xs)
"""
    rep = analyze_source(src)
    res = _find_check(rep, "ensures", function="shadowed_list")
    assert res.outcome is Outcome.INCONCLUSIVE, res


# ---------------------------------------------------------------------------
# 6. Special header refinement in @constant_time (while and match)
# ---------------------------------------------------------------------------


def test_constant_time_while_header_refinement() -> None:
    src = """
from guarantees import constant_time

@constant_time(secret_args=("secret",))
def canceling_while(secret: int) -> int:
    acc = 0
    while (secret - secret) > 0:
        # invariant: acc >= 0
        acc += 1
    return acc

@constant_time(secret_args=("secret",))
def leaky_while(secret: int) -> int:
    acc = 0
    while secret > 0:
        acc += 1
        secret -= 1
    return acc
"""
    rep = analyze_source(src)
    assert _find_check(rep, "constant_time", function="canceling_while").outcome is Outcome.VERIFIED
    assert _find_check(rep, "constant_time", function="leaky_while").outcome is Outcome.REFUTED


def test_constant_time_match_subject_refinement() -> None:
    src = """
from guarantees import constant_time

@constant_time(secret_args=("secret",))
def canceling_match(secret: int) -> int:
    match secret - secret:
        case 0:
            return 1
        case _:
            return 2

@constant_time(secret_args=("secret",))
def leaky_match(secret: int) -> int:
    match secret:
        case 0:
            return 1
        case _:
            return 2
"""
    rep = analyze_source(src)
    assert _find_check(rep, "constant_time", function="canceling_match").outcome is Outcome.VERIFIED
    assert _find_check(rep, "constant_time", function="leaky_match").outcome is Outcome.REFUTED
