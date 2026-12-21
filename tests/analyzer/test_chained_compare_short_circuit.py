"""Tests for chained comparison short-circuiting in effects and termination backends."""

from __future__ import annotations

import pytest

from guarantees.analyzer import Outcome, ReasonCode, analyze_source
from tests.conftest import find_check

# ---------------------------------------------------------------------------
# Effects backend: @non_blocking loop-body yielding await in chained Compare
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "loop_header",
    [
        "while True:",
        "while x > 0:",
    ],
    ids=["while_true", "while_cond"],
)
def test_non_blocking_chained_compare_late_comparator_await_not_verified(
    loop_header: str,
) -> None:
    src = f"""
import asyncio
from guarantees import non_blocking

@non_blocking
async def poll(x: int) -> None:
    {loop_header}
        _ = 0 < x < (await asyncio.sleep(0))
"""
    report = analyze_source(src)
    res = find_check(report, "non_blocking", function="poll")
    assert res.outcome is not Outcome.VERIFIED
    assert res.reason_code is ReasonCode.UNBOUNDED_CPU_LOOP


@pytest.mark.parametrize(
    ("fn_name", "expr"),
    [
        ("await_in_left", "(await asyncio.sleep(0)) < x"),
        ("await_in_first_comparator", "0 < (await asyncio.sleep(0)) < x"),
    ],
    ids=["left", "comparators_0"],
)
def test_non_blocking_chained_compare_eager_operand_await_verifies(
    fn_name: str,
    expr: str,
) -> None:
    src = f"""
import asyncio
from guarantees import non_blocking

@non_blocking
async def {fn_name}(x: int) -> None:
    while x > 0:
        _ = {expr}
"""
    report = analyze_source(src)
    res = find_check(report, "non_blocking", function=fn_name)
    assert res.outcome is Outcome.VERIFIED


# ---------------------------------------------------------------------------
# Termination backend: @terminates unconditional recursion in chained Compare
# ---------------------------------------------------------------------------


def test_terminates_chained_compare_late_comparator_call_is_inconclusive() -> None:
    src = """
from guarantees import terminates

@terminates
def f(n: int) -> bool:
    return 0 < n < f(n - 1)
"""
    report = analyze_source(src)
    res = find_check(report, "terminates", function="f")
    assert res.outcome is Outcome.INCONCLUSIVE
    assert res.reason_code is not ReasonCode.NON_TERMINATING


@pytest.mark.parametrize(
    ("fn_name", "expr"),
    [
        ("g", "g(n - 1) < n"),
        ("h", "0 < h(n - 1) < n"),
    ],
    ids=["left", "comparators_0"],
)
def test_terminates_chained_compare_eager_operand_call_is_refuted(
    fn_name: str,
    expr: str,
) -> None:
    src = f"""
from guarantees import terminates

@terminates
def {fn_name}(n: int) -> bool:
    return {expr}
"""
    report = analyze_source(src)
    res = find_check(report, "terminates", function=fn_name)
    assert res.outcome is Outcome.REFUTED
    assert res.reason_code is ReasonCode.NON_TERMINATING
