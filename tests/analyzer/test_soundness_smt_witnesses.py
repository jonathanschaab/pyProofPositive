"""Soundness tests for SMT witness validation, canonical UFs, and float/min modeling."""

from __future__ import annotations

import math

import pytest

from guarantees.analyzer import analyze_source
from guarantees.analyzer.results import CheckResult, Outcome, ProofBasis, ReasonCode


def _find_check(rep, guarantee: str, *, function: str) -> CheckResult:
    matches = [r for r in rep.results if r.guarantee == guarantee and r.function == function]
    assert len(matches) == 1, f"Expected 1 check for {function}@{guarantee}, got {matches!r}"
    return matches[0]


# ---------------------------------------------------------------------------
# 1. Canonical uninterpreted functions & exact scalar str/repr semantics
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "src"),
    [
        (
            "str_identity_int",
            """
from guarantees import ensures

@ensures(lambda x, result: str(result) == str(x))
def f(x: int) -> int:
    return x
""",
        ),
        (
            "str_identity_float",
            """
from guarantees import ensures

@ensures(lambda x, result: str(result) == str(x))
def f(x: float) -> float:
    return x
""",
        ),
        (
            "str_reflexive_int",
            """
from guarantees import ensures

@ensures(lambda x, result: result is True)
def f(x: int) -> bool:
    return str(x) == str(x)
""",
        ),
        (
            "str_reflexive_float",
            """
from guarantees import ensures

@ensures(lambda x, result: result is True)
def f(x: float) -> bool:
    return str(x) == str(x)
""",
        ),
        (
            "str_reflexive_optional_int",
            """
from guarantees import ensures

@ensures(lambda x, result: result is True)
def f(x: int | None) -> bool:
    return str(x) == str(x)
""",
        ),
        (
            "str_exact_str_bool_none_empty",
            """
from guarantees import ensures

@ensures(lambda s, b, result: result is True)
def f(s: str, b: bool) -> bool:
    return (
        str(s) == s
        and str() == ""
        and str(None) == "None"
        and (str(b) == "True" if b else str(b) == "False")
    )
""",
        ),
        (
            "str_constant_folding",
            """
from guarantees import ensures

@ensures(lambda result: result is True)
def f() -> bool:
    return (
        str(0) == "0"
        and str(-42) == "-42"
        and str(0.0) == "0.0"
        and str(-0.0) == "-0.0"
        and repr("hi") == "'hi'"
    )
""",
        ),
        (
            "repr_matches_str_for_int_and_float",
            """
from guarantees import ensures

@ensures(lambda n, x, result: result is True)
def f(n: int, x: float) -> bool:
    return str(n) == repr(n) and str(x) == repr(x)
""",
        ),
        (
            "repr_reflexive_str",
            """
from guarantees import ensures

@ensures(lambda s, result: result is True)
def f(s: str) -> bool:
    return repr(s) == repr(s) and len(repr(s)) >= 2
""",
        ),
        (
            "math_sin_congruence_finite",
            """
import math
from guarantees import ensures, requires

@requires(lambda x: math.isfinite(x))
@ensures(lambda x, result: math.sin(result) == math.sin(x))
def f(x: float) -> float:
    return x
""",
        ),
        (
            "math_cos_and_zero_axioms",
            """
import math
from guarantees import ensures, requires

@requires(lambda x: math.isfinite(x))
@ensures(lambda x, result: math.cos(result) == math.cos(x) and math.cos(0.0) == 1.0 and math.sin(0.0) == 0.0)
def f(x: float) -> float:
    return x
""",
        ),
        (
            "math_log_and_gcd_congruence",
            """
import math
from guarantees import ensures, requires

@requires(lambda n: n > 0)
@ensures(lambda n, result: math.log(result) == math.log(n) and math.gcd(n, n) == math.gcd(result, result) and math.gcd(0, 0) == 0)
def f(n: int) -> int:
    return n
""",
        ),
        (
            "pure_callee_congruence_and_kwarg_order",
            """
from guarantees import ensures, no_raise, pure, terminates

@pure
@no_raise
@terminates
def combine(a: int, b: int) -> int:
    return a * 2 + b

@ensures(lambda x, y, result: result is True)
def f(x: int, y: int) -> bool:
    return combine(x, y) == combine(b=y, a=x)
""",
        ),
        (
            "int_str_congruence",
            """
from guarantees import ensures

@ensures(lambda s, result: result is True)
def f(s: str) -> bool:
    return int(s) == int(s)
""",
        ),
    ],
    ids=lambda item: item if isinstance(item, str) and "\n" not in item else None,
)
def test_pure_and_deterministic_calls_preserve_congruence(name: str, src: str) -> None:
    res = _find_check(analyze_source(src), "ensures", function="f")
    assert res.outcome is Outcome.VERIFIED, f"{name}: {res}"
    assert res.proof_basis is ProofBasis.DEDUCTIVE_SMT


def test_str_int_preserves_value_error_may_raise_while_scalar_str_float_verifies() -> None:
    src = """
from guarantees import no_raise

@no_raise
def str_int_unallowed(x: int) -> str:
    return str(x)

@no_raise(allowed=(ValueError,))
def str_int_allowed(x: int) -> str:
    return str(x)

@no_raise
def str_float_safe(x: float) -> str:
    return str(x)

@no_raise
def str_str_safe(s: str) -> str:
    return str(s)
"""
    rep = analyze_source(src)
    unallowed = _find_check(rep, "no_raise", function="str_int_unallowed")
    assert unallowed.outcome is Outcome.INCONCLUSIVE
    assert unallowed.counterexample is None

    allowed = _find_check(rep, "no_raise", function="str_int_allowed")
    assert allowed.outcome is Outcome.VERIFIED

    flt = _find_check(rep, "no_raise", function="str_float_safe")
    assert flt.outcome is Outcome.VERIFIED

    s_ok = _find_check(rep, "no_raise", function="str_str_safe")
    assert s_ok.outcome is Outcome.VERIFIED


def test_shadowed_str_builtin_is_not_folded_as_builtins_str() -> None:
    src = """
from guarantees import ensures

def str(x: int) -> int:
    return x + 1

@ensures(lambda x, result: result is True)
def f(x: int) -> bool:
    return str(x) == str(x)
"""
    res = _find_check(analyze_source(src), "ensures", function="f")
    assert res.outcome is Outcome.INCONCLUSIVE


# ---------------------------------------------------------------------------
# 2. Exact IEEE-754 -0.0 and NaN counterexamples (verified against Python runtime)
# ---------------------------------------------------------------------------


def test_add_positive_zero_refutes_with_real_negative_zero_witness() -> None:
    src = """
from guarantees import ensures

@ensures(lambda x, result: str(result) == str(x))
def f(x: float) -> float:
    return x + 0.0
"""
    res = _find_check(analyze_source(src), "ensures", function="f")
    assert res.outcome is Outcome.REFUTED
    assert res.proof_basis is ProofBasis.COUNTEREXAMPLE_SMT
    assert res.counterexample is not None
    x = res.counterexample.inputs["x"]
    assert isinstance(x, float)
    assert str(x + 0.0) != str(x)
    assert x == 0.0 and math.copysign(1.0, x) < 0


def test_mul_zero_refutes_str_not_negative_zero_with_real_witness() -> None:
    src = """
from guarantees import ensures

@ensures(lambda x, result: str(result) != "-0.0")
def f(x: float) -> float:
    return x * 0.0
"""
    res = _find_check(analyze_source(src), "ensures", function="f")
    assert res.outcome is Outcome.REFUTED
    assert res.proof_basis is ProofBasis.COUNTEREXAMPLE_SMT
    assert res.counterexample is not None
    x = res.counterexample.inputs["x"]
    assert isinstance(x, float)
    assert str(x * 0.0) == "-0.0"


def test_min_arg_order_negative_zero_refutes_with_real_witness() -> None:
    src = """
import math
from guarantees import ensures, requires

@requires(lambda x: not math.isnan(x))
@ensures(lambda x, result: str(result) == str(min(0.0, x)))
def f(x: float) -> float:
    return min(x, 0.0)
"""
    res = _find_check(analyze_source(src), "ensures", function="f")
    assert res.outcome is Outcome.REFUTED
    assert res.proof_basis is ProofBasis.COUNTEREXAMPLE_SMT
    assert res.counterexample is not None
    x = res.counterexample.inputs["x"]
    assert isinstance(x, float)
    assert not math.isnan(x)
    assert str(min(x, 0.0)) != str(min(0.0, x))


def test_identity_float_str_not_negative_zero_refutes_exact_minus_zero() -> None:
    src = """
from guarantees import ensures

@ensures(lambda x, result: str(result) != "-0.0")
def f(x: float) -> float:
    return x
"""
    res = _find_check(analyze_source(src), "ensures", function="f")
    assert res.outcome is Outcome.REFUTED
    assert res.counterexample is not None
    x = res.counterexample.inputs["x"]
    assert isinstance(x, float)
    assert str(x) == "-0.0"


def test_math_sin_reflexivity_non_inf_allows_nan_and_refutes_with_nan() -> None:
    src = """
import math
from guarantees import ensures, requires

@requires(lambda x: not math.isinf(x))
@ensures(lambda x, result: math.sin(result) == math.sin(x))
def f(x: float) -> float:
    return x
"""
    res = _find_check(analyze_source(src), "ensures", function="f")
    assert res.outcome is Outcome.REFUTED
    assert res.proof_basis is ProofBasis.COUNTEREXAMPLE_SMT
    assert res.counterexample is not None
    x = res.counterexample.inputs["x"]
    assert isinstance(x, float) and math.isnan(x)


# ---------------------------------------------------------------------------
# 3. min(list[float]) / max(list[float]) ordering axioms & soundness guards
# ---------------------------------------------------------------------------


def test_min_and_max_float_list_verify_non_nan_ordering() -> None:
    src = """
import math
from guarantees import ensures, requires

@requires(lambda xs: len(xs) > 0 and all(not math.isnan(xs[i]) for i in range(len(xs))))
@ensures(lambda xs, result: result <= xs[0])
def min_le_first(xs: list[float]) -> float:
    return min(xs)

@requires(lambda xs: len(xs) > 0 and all(not math.isnan(xs[i]) for i in range(len(xs))))
@ensures(lambda xs, result: result >= xs[0])
def max_ge_first(xs: list[float]) -> float:
    return max(xs)
"""
    rep = analyze_source(src)
    assert _find_check(rep, "ensures", function="min_le_first").outcome is Outcome.VERIFIED
    assert _find_check(rep, "ensures", function="max_ge_first").outcome is Outcome.VERIFIED


def test_min_float_list_no_nan_or_inf_refutes_with_real_non_finite_list() -> None:
    src = """
from guarantees import no_nan_or_inf, requires

@requires(lambda xs: len(xs) > 0)
@no_nan_or_inf
def f(xs: list[float]) -> float:
    return min(xs)
"""
    res = _find_check(analyze_source(src), "no_nan_or_inf", function="f")
    assert res.outcome is Outcome.REFUTED
    assert res.counterexample is not None
    xs = res.counterexample.inputs["xs"]
    assert isinstance(xs, list) and len(xs) > 0
    assert not math.isfinite(min(xs))


def test_min_float_list_overapproximated_tie_break_is_inconclusive_not_false_refuted() -> None:
    src = """
import math
from guarantees import ensures, requires

@requires(lambda xs: len(xs) == 2 and xs[0] == 0.0 and xs[1] == 0.0)
@ensures(lambda xs, result: str(result) == str(xs[0]))
def f(xs: list[float]) -> float:
    return min(xs)
"""
    res = _find_check(analyze_source(src), "ensures", function="f")
    assert res.outcome is Outcome.INCONCLUSIVE
    assert res.counterexample is None


# ---------------------------------------------------------------------------
# 4. Definite-counterexample validation across single-run checkers
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "guarantee", "src"),
    [
        (
            "ensures_weak_pure_callee_contract",
            "ensures",
            """
from guarantees import ensures, no_raise, pure, terminates

@pure
@no_raise
@terminates
def g(a: int) -> int:
    return a + 1

@ensures(lambda a, result: result == a + 1)
def f(a: int) -> int:
    return g(a)
""",
        ),
        (
            "returns_bound_weak_pure_callee_contract",
            "returns",
            """
from guarantees import no_raise, pure, returns, terminates

@pure
@no_raise
@terminates
def always_one(a: int) -> int:
    return 1

@returns(ge=0)
def f(a: int) -> int:
    return always_one(a)
""",
        ),
        (
            "no_raise_division_by_weak_callee",
            "no_raise",
            """
from guarantees import no_raise, pure, terminates

@pure
@no_raise
@terminates
def nonzero(a: int) -> int:
    return a * a + 1

@no_raise
def f(a: int) -> int:
    return 10 // nonzero(a)
""",
        ),
        (
            "no_nan_or_inf_weak_float_callee",
            "no_nan_or_inf",
            """
from guarantees import no_nan_or_inf, no_raise, pure, terminates

@pure
@no_raise
@terminates
def unit_float(x: float) -> float:
    return 1.0

@no_nan_or_inf
def f(x: float) -> float:
    return unit_float(x)
""",
        ),
        (
            "ensures_dict_update_preserves_unrelated_key",
            "ensures",
            """
from guarantees import ensures

@ensures(lambda result: result == 1)
def f() -> int:
    d = {"a": 1}
    d.update({"b": 2})
    return d["a"]
""",
        ),
        (
            "ensures_dict_popitem_positive_values",
            "ensures",
            """
from guarantees import ensures

@ensures(lambda result: result >= 1)
def f() -> int:
    d = {"a": 1, "b": 2}
    _, v = d.popitem()
    return v
""",
        ),
        (
            "ensures_abstract_branch_escaping_via_raise",
            "ensures",
            """
from guarantees import ensures, no_raise, pure, terminates

@pure
@no_raise
@terminates
def always_one(x: int) -> int:
    return 1

@ensures(lambda x, result: result > 0)
def f(x: int) -> int:
    y = always_one(x)
    if y == 0:
        return -1
    raise ValueError("stop")
""",
        ),
        (
            "no_raise_caught_may_raise_does_not_fabricate_witness",
            "no_raise",
            """
from guarantees import no_raise

@no_raise
def f(s: str) -> int:
    try:
        _ = int(s)
    except ValueError:
        return 0
    return 1 // 0
""",
        ),
    ],
    ids=lambda item: item if isinstance(item, str) and "\n" not in item and item not in ("ensures", "returns", "no_raise", "no_nan_or_inf") else None,
)
def test_overapproximated_violations_downgrade_to_inconclusive(
    name: str, guarantee: str, src: str
) -> None:
    res = _find_check(analyze_source(src), guarantee, function="f")
    assert res.outcome is Outcome.INCONCLUSIVE, f"{name}: {res}"
    assert res.proof_basis is ProofBasis.UNPROVEN_SUBSET
    assert res.counterexample is None
    assert res.hints


def test_definite_violations_still_refute_even_with_abstract_callees() -> None:
    src = """
from guarantees import ensures, no_raise, pure, terminates

@pure
@no_raise
@terminates
def g(a: int) -> int:
    return a + 1

@ensures(lambda a, result: result > result)
def impossible_post(a: int) -> int:
    return g(a)

@no_raise
def definite_div_zero_after_callee(a: int) -> int:
    _ = g(a)
    return 1 // a

@no_raise
def definite_div_zero_after_int_str(s: str, x: int) -> int:
    n = int(s)
    return n // x
"""
    rep = analyze_source(src)
    imp = _find_check(rep, "ensures", function="impossible_post")
    assert imp.outcome is Outcome.REFUTED
    assert imp.proof_basis is ProofBasis.COUNTEREXAMPLE_SMT

    div_g = _find_check(rep, "no_raise", function="definite_div_zero_after_callee")
    assert div_g.outcome is Outcome.REFUTED
    assert div_g.counterexample is not None
    assert div_g.counterexample.inputs["a"] == 0

    div_s = _find_check(rep, "no_raise", function="definite_div_zero_after_int_str")
    assert div_s.outcome is Outcome.REFUTED
    assert div_s.counterexample is not None
    assert div_s.counterexample.inputs["x"] == 0


# ---------------------------------------------------------------------------
# 5. Relational checks (@idempotent, @monotonic, @roundtrip) with abstract callees
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "guarantee", "src"),
    [
        (
            "idempotent_calling_weak_pure_callee",
            "idempotent",
            """
from guarantees import idempotent, no_raise, pure, terminates

@pure
@no_raise
@terminates
def const_zero(x: int) -> int:
    return 0

@idempotent
@pure
@no_raise
def f(x: int) -> int:
    return const_zero(x)
""",
        ),
        (
            "monotonic_calling_weak_pure_callee",
            "monotonic",
            """
from guarantees import monotonic, no_raise, pure, terminates

@pure
@no_raise
@terminates
def inc(x: int) -> int:
    return x + 1

@monotonic
@pure
@no_raise
def f(x: int) -> int:
    return inc(x)
""",
        ),
        (
            "roundtrip_calling_weak_pure_callee",
            "roundtrip",
            """
from guarantees import no_raise, pure, roundtrip, terminates

@pure
@no_raise
@terminates
def inc(x: int) -> int:
    return x + 1

@pure
@no_raise
def dec(y: int) -> int:
    return y - 1

@roundtrip(dec)
@pure
@no_raise
def f(x: int) -> int:
    return inc(x)
""",
        ),
    ],
    ids=lambda item: item if isinstance(item, str) and "\n" not in item and item not in ("idempotent", "monotonic", "roundtrip") else None,
)
def test_relational_overapproximated_violations_downgrade_to_inconclusive(
    name: str, guarantee: str, src: str
) -> None:
    res = _find_check(analyze_source(src), guarantee, function="f")
    assert res.outcome is Outcome.INCONCLUSIVE, f"{name}: {res}"
    assert res.proof_basis is ProofBasis.UNPROVEN_SUBSET
    assert res.counterexample is None


def test_relational_definite_refutation_and_congruence_proof_with_pure_callee() -> None:
    src = """
from guarantees import idempotent, no_raise, pure, terminates

@pure
@no_raise
@terminates
def opaque(x: int) -> int:
    return x * 3

@idempotent
@pure
@no_raise
def definitely_not_idempotent(x: int) -> int:
    _ = opaque(x)
    return x + 1

@idempotent
@pure
@no_raise
def congruent_idempotent(x: int) -> int:
    if opaque(x) == opaque(x):
        return 0
    return x + 1
"""
    rep = analyze_source(src)
    ref = _find_check(rep, "idempotent", function="definitely_not_idempotent")
    assert ref.outcome is Outcome.REFUTED
    assert ref.proof_basis is ProofBasis.COUNTEREXAMPLE_SMT
    assert ref.reason_code is ReasonCode.NOT_IDEMPOTENT

    ver = _find_check(rep, "idempotent", function="congruent_idempotent")
    assert ver.outcome is Outcome.VERIFIED
    assert ver.proof_basis is ProofBasis.DEDUCTIVE_SMT
