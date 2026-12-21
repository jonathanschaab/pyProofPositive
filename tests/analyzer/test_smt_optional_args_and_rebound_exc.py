"""Tests for Optional argument unwrapping in list.pop/list.insert/math.gcd and rebound exception handlers."""

from __future__ import annotations

import pytest

from guarantees.analyzer import Outcome, ProofBasis, ReasonCode, analyze_source
from tests.conftest import find_check

# ---------------------------------------------------------------------------
# Guarded Optional[int] arguments in list.pop, list.insert, and math.gcd
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "src",
    [
        """
from guarantees import no_raise

@no_raise
def pop_guarded(xs: list[int], idx: int | None) -> int:
    if idx is not None and 0 <= idx < len(xs):
        return xs.pop(idx)
    return 0
""",
        """
from guarantees import no_raise

@no_raise
def insert_guarded(xs: list[int], idx: int | None) -> int:
    if idx is not None:
        xs.insert(idx, 1)
    return len(xs)
""",
        """
import math
from guarantees import no_raise

@no_raise
def gcd_guarded(a: int | None, b: int | None) -> int:
    if a is not None and b is not None:
        return math.gcd(a, b)
    return 0
""",
    ],
    ids=["list_pop_guarded", "list_insert_guarded", "math_gcd_guarded"],
)
def test_guarded_optional_int_args_verify(src: str) -> None:
    rep = analyze_source(src)
    assert len(rep.results) == 1
    res = rep.results[0]
    assert res.outcome is Outcome.VERIFIED
    assert res.proof_basis is ProofBasis.DEDUCTIVE_SMT


@pytest.mark.parametrize(
    "src",
    [
        """
from guarantees import no_raise

@no_raise
def pop_unguarded(xs: list[int], idx: int | None) -> int:
    if 0 < len(xs):
        return xs.pop(idx)
    return 0
""",
        """
from guarantees import no_raise

@no_raise
def insert_unguarded(xs: list[int], idx: int | None) -> int:
    xs.insert(idx, 1)
    return len(xs)
""",
        """
import math
from guarantees import no_raise

@no_raise
def gcd_unguarded_first(a: int | None, b: int) -> int:
    return math.gcd(a, b)
""",
        """
import math
from guarantees import no_raise

@no_raise
def gcd_unguarded_second(a: int, b: int | None) -> int:
    return math.gcd(a, b)
""",
    ],
    ids=[
        "list_pop_unguarded",
        "list_insert_unguarded",
        "math_gcd_unguarded_first",
        "math_gcd_unguarded_second",
    ],
)
def test_unguarded_optional_int_args_refute_none_dereference(src: str) -> None:
    rep = analyze_source(src)
    assert len(rep.results) == 1
    res = rep.results[0]
    assert res.outcome is Outcome.REFUTED
    assert res.proof_basis is ProofBasis.COUNTEREXAMPLE_SMT
    assert res.reason_code is ReasonCode.NONE_DEREFERENCE


def test_guarded_optional_str_pop_refutes_type_error() -> None:
    src = """
from guarantees import no_raise

@no_raise
def pop_str(xs: list[int], idx: str | None) -> int:
    if idx is not None:
        return xs.pop(idx)
    return 0
"""
    res = find_check(analyze_source(src), "no_raise", function="pop_str")
    assert res.outcome is Outcome.REFUTED
    assert res.proof_basis is ProofBasis.COUNTEREXAMPLE_SMT
    assert res.reason_code is ReasonCode.UNHANDLED_RAISE
    assert res.counterexample is not None
    assert res.counterexample.exception_type == "TypeError"


# ---------------------------------------------------------------------------
# Gatekeeper broad-except check for rebound/shadowed exception classes
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "src",
    [
        """
from guarantees import no_raise

class MyErr(ValueError):
    pass

MyErr = Exception

@no_raise
def f(x: int) -> int:
    try:
        return 1 // x
    except MyErr:
        return 0
""",
        """
from guarantees import no_raise

class MyErr(ValueError):
    pass

@no_raise
def f(MyErr) -> int:
    try:
        return 1 // 2
    except MyErr:
        return 0
""",
        """
from guarantees import no_raise

class MyErr(ValueError):
    pass

@no_raise
def f(x: int) -> int:
    MyErr = Exception
    try:
        return 1 // x
    except MyErr:
        return 0
""",
    ],
    ids=["module_rebound", "param_shadow", "local_shadow"],
)
def test_rebound_or_shadowed_exception_class_rejected_as_broad_except(src: str) -> None:
    res = find_check(analyze_source(src), "no_raise", function="f")
    assert res.outcome is Outcome.INCONCLUSIVE
    assert any(h.code is ReasonCode.BROAD_EXCEPT for h in res.hints)


def test_unambiguous_exception_class_not_rejected_as_broad_except() -> None:
    src = """
from guarantees import no_raise

class MyErr(ValueError):
    pass

@no_raise
def f(x: int) -> int:
    try:
        if x == 0:
            raise MyErr("bad")
        return x
    except MyErr:
        return 0
"""
    res = find_check(analyze_source(src), "no_raise", function="f")
    assert not any(h.code is ReasonCode.BROAD_EXCEPT for h in res.hints)
