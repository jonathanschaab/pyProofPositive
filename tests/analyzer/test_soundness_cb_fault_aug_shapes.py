"""Tests for bound-method callback binding, float/div OverflowError fault channels,
subscript AugAssign bounds re-checking, chained tensor comparisons, and random.shuffle blocking."""

from __future__ import annotations

import pytest

from guarantees.analyzer.engine import analyze_source
from guarantees.analyzer.results import Outcome, ReasonCode
from tests.conftest import find_check


# ---------------------------------------------------------------------------
# 1. Bound-method callbacks in taint (@no_leak / @constant_time) & @sanitized
# ---------------------------------------------------------------------------


def test_bound_method_callback_no_leak_refutes_secret_sink() -> None:
    src = """
from guarantees import no_leak

class Helper:
    def leak_key(self, x: int) -> int:
        print(x)
        return 0

@no_leak(["secret"])
def sort_secret(secret: int, helper: Helper) -> list[int]:
    return sorted([secret], key=helper.leak_key)
"""
    report = analyze_source(src)
    res = find_check(report, "no_leak", function="sort_secret")
    assert res.outcome is Outcome.REFUTED
    assert "builtins.print" in res.message


def test_bound_method_callback_no_leak_receiver_taint_refutes() -> None:
    src = """
from guarantees import no_leak

class Helper:
    def sink_m(self, x: int) -> int:
        print(self)
        return x

@no_leak(["helper"])
def sort_tainted_receiver(pub: int, helper: Helper) -> list[int]:
    return sorted([pub], key=helper.sink_m)
"""
    report = analyze_source(src)
    res = find_check(report, "no_leak", function="sort_tainted_receiver")
    assert res.outcome is Outcome.REFUTED
    assert "builtins.print" in res.message


def test_bound_method_callback_constant_time_refutes_secret_branch() -> None:
    src = """
from guarantees import constant_time

class Helper:
    def leak_key(self, x: int) -> int:
        if x > 0:
            return 1
        return 0

@constant_time(["secret"])
def sort_secret_ct(secret: int, helper: Helper) -> int:
    _ = sorted([secret], key=helper.leak_key)
    return 0
"""
    report = analyze_source(src)
    res = find_check(report, "constant_time", function="sort_secret_ct")
    assert res.outcome is Outcome.REFUTED


def test_bound_method_callback_constant_time_receiver_branch_refutes() -> None:
    src = """
from guarantees import constant_time

class Helper:
    def leak_key(self, x: int) -> int:
        if self:
            return 1
        return x

@constant_time(["helper"])
def sort_tainted_receiver_ct(pub: int, helper: Helper) -> int:
    _ = sorted([pub], key=helper.leak_key)
    return 0
"""
    report = analyze_source(src)
    res = find_check(report, "constant_time", function="sort_tainted_receiver_ct")
    assert res.outcome is Outcome.REFUTED
    assert res.reason_code is ReasonCode.SECRET_BRANCH
    assert "`if` condition `self`" in res.message


def test_unbound_class_method_callback_keeps_zero_offset() -> None:
    src = """
from guarantees import no_leak

class Helper:
    def leak_self(self) -> int:
        print(self)
        return 0

@no_leak(["secret"])
def sort_unbound(secret: int) -> list[int]:
    return sorted([secret], key=Helper.leak_self)
"""
    report = analyze_source(src)
    res = find_check(report, "no_leak", function="sort_unbound")
    assert res.outcome is Outcome.REFUTED
    assert "builtins.print" in res.message


def test_bound_method_callback_no_leak_and_ct_clean_positive_control() -> None:
    src = """
from guarantees import constant_time, no_leak

class Helper:
    def safe_key(self, x: int) -> int:
        return 0

@no_leak(["secret"])
def sort_clean(secret: int, helper: Helper) -> int:
    _ = sorted([secret], key=helper.safe_key)
    return 0

@constant_time(["secret"])
def sort_clean_ct(secret: int, pub: int, helper: Helper) -> int:
    _ = sorted([pub], key=helper.safe_key)
    return 0
"""
    report = analyze_source(src)
    assert find_check(report, "no_leak", function="sort_clean").outcome is Outcome.VERIFIED
    assert find_check(report, "constant_time", function="sort_clean_ct").outcome is Outcome.VERIFIED


def test_bound_method_callback_sanitized_refutes_unsanitized_sink() -> None:
    src = """
from guarantees import sanitized, sink

@sink("sql")
def run_sql(q: str) -> None:
    pass

class Runner:
    def exec_query(self, q: str) -> str:
        run_sql(q)
        return q

@sanitized(arg="raw", sink="sql")
def handle_query(raw: str, runner: Runner) -> list[str]:
    return sorted([raw], key=runner.exec_query)
"""
    report = analyze_source(src)
    res = find_check(report, "sanitized", function="handle_query")
    assert res.outcome is Outcome.REFUTED
    assert "run_sql" in res.message


def test_bound_method_callback_sanitized_clean_positive_control() -> None:
    src = """
from guarantees import sanitized, sanitizer, sink

@sanitizer("sql")
def clean_sql(q: str) -> str:
    return q

@sink("sql")
def run_sql(q: str) -> None:
    pass

class Runner:
    def exec_query(self, q: str) -> str:
        run_sql(q)
        return q

@sanitized(arg="raw", sink="sql")
def handle_clean_query(raw: str, runner: Runner) -> list[str]:
    return sorted([clean_sql(raw)], key=runner.exec_query)
"""
    report = analyze_source(src)
    res = find_check(report, "sanitized", function="handle_clean_query")
    assert res.outcome is Outcome.VERIFIED


# ---------------------------------------------------------------------------
# 2. Subscript AugAssign RHS mutation bounds re-check
# ---------------------------------------------------------------------------


def test_subscript_aug_assign_rhs_pop_refutes_index_out_of_bounds() -> None:
    src = """
from guarantees import no_raise, requires

@requires(lambda xs: len(xs) == 2)
@no_raise
def shrink_during_aug(xs: list[int]) -> int:
    xs[1] += xs.pop()
    return xs[0]
"""
    report = analyze_source(src)
    res = find_check(report, "no_raise", function="shrink_during_aug")
    assert res.outcome is Outcome.REFUTED
    assert res.reason_code is ReasonCode.INDEX_OUT_OF_BOUNDS


def test_subscript_aug_assign_non_mutating_rhs_verifies() -> None:
    src = """
from guarantees import no_raise, requires

@requires(lambda xs: len(xs) == 2)
@no_raise
def bump_slot(xs: list[int]) -> int:
    xs[1] += 1
    return xs[1]
"""
    report = analyze_source(src)
    res = find_check(report, "no_raise", function="bump_slot")
    assert res.outcome is Outcome.VERIFIED


# ---------------------------------------------------------------------------
# 3. OverflowError fault channel on int / const and mixed int / float ops
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("label", "stmt"),
    [
        ("true_div_const", "    _ = secret / 2"),
        ("add_float_rhs", "    _ = secret + 0.0"),
        ("add_float_lhs", "    _ = 0.0 + secret"),
        ("sub_float_rhs", "    _ = secret - 0.0"),
        ("mul_float_rhs", "    _ = secret * 1.0"),
        ("floordiv_float_rhs", "    _ = secret // 2.0"),
        ("mod_float_rhs", "    _ = secret % 2.0"),
        ("aug_true_div_const", "    secret /= 2"),
        ("aug_add_float_rhs", "    secret += 0.0"),
    ],
)
def test_no_leak_unbounded_int_float_and_div_overflow_refuted(label: str, stmt: str) -> None:
    src = f"""
from guarantees import no_leak

@no_leak(["secret"])
def leak_via_overflow(secret: int) -> int:
{stmt}
    return 0
"""
    report = analyze_source(src)
    res = find_check(report, "no_leak", function="leak_via_overflow")
    assert res.outcome is Outcome.REFUTED, label


@pytest.mark.parametrize(
    ("label", "stmt"),
    [
        ("true_div_const", "    _ = secret / 2"),
        ("add_float_rhs", "    _ = secret + 0.0"),
        ("aug_true_div_const", "    secret /= 2"),
        ("aug_add_float_rhs", "    secret += 0.0"),
    ],
)
def test_no_leak_bounded_int_float_and_div_verified(label: str, stmt: str) -> None:
    src = f"""
from guarantees import no_leak, requires

@requires(lambda secret: -1000 <= secret <= 1000)
@no_leak(["secret"])
def safe_bounded(secret: int) -> int:
{stmt}
    return 0
"""
    report = analyze_source(src)
    res = find_check(report, "no_leak", function="safe_bounded")
    assert res.outcome is Outcome.VERIFIED, label


def test_no_leak_float_secret_div_const_stays_verified() -> None:
    src = """
from guarantees import no_leak

@no_leak(["secret"])
def div_float_secret(secret: float) -> int:
    _ = secret / 2
    return 0
"""
    report = analyze_source(src)
    res = find_check(report, "no_leak", function="div_float_secret")
    assert res.outcome is Outcome.VERIFIED


# ---------------------------------------------------------------------------
# 4. Chained comparisons in shapes backend
# ---------------------------------------------------------------------------


def test_chained_tensor_comparison_preserves_shape_is_inconclusive() -> None:
    src = """
from typing import Annotated, Any
from guarantees import Shape, preserves_shape

@preserves_shape
def bad_chain(
    a: Annotated[Any, Shape("N")],
    b: Annotated[Any, Shape("N")],
    c: Annotated[Any, Shape("N")],
) -> Annotated[Any, Shape("N")]:
    return a < b < c
"""
    report = analyze_source(src)
    res = find_check(report, "preserves_shape", function="bad_chain")
    assert res.outcome is Outcome.INCONCLUSIVE
    assert res.reason_code is ReasonCode.UNSUPPORTED_CONSTRUCT


def test_chained_tensor_comparison_broadcast_safe_is_inconclusive() -> None:
    src = """
from typing import Annotated, Any
from guarantees import Shape, broadcast_safe

@broadcast_safe
def bad_chain_bs(
    a: Annotated[Any, Shape("N")],
    b: Annotated[Any, Shape("N")],
    c: Annotated[Any, Shape("N")],
) -> Annotated[Any, Shape("N")]:
    return a < b < c
"""
    report = analyze_source(src)
    res = find_check(report, "broadcast_safe", function="bad_chain_bs")
    assert res.outcome is Outcome.INCONCLUSIVE
    assert res.reason_code is ReasonCode.UNSUPPORTED_CONSTRUCT


def test_chained_scalar_comparison_in_broadcast_safe_verifies() -> None:
    src = """
from typing import Annotated, Any
from guarantees import Shape, broadcast_safe

@broadcast_safe
def scalar_chain(x: Annotated[Any, Shape("N")], n: int) -> Annotated[Any, Shape("N")]:
    if 0 < n < 10:
        return x
    return x
"""
    report = analyze_source(src)
    res = find_check(report, "broadcast_safe", function="scalar_chain")
    assert res.outcome is Outcome.VERIFIED


# ---------------------------------------------------------------------------
# 5. random.shuffle is not @non_blocking
# ---------------------------------------------------------------------------


def test_random_shuffle_is_not_non_blocking() -> None:
    src = """
import random
from guarantees import non_blocking

@non_blocking
async def shuffle_items(xs: list[int]) -> None:
    random.shuffle(xs)
"""
    report = analyze_source(src)
    res = find_check(report, "non_blocking", function="shuffle_items")
    assert res.outcome is not Outcome.VERIFIED
    assert res.reason_code is ReasonCode.MISSING_CALLEE_SPEC
