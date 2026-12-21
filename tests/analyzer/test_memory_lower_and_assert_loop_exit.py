"""Tests for ``str.lower()`` expansion bounds and ``assert`` as a loop exit."""

from __future__ import annotations

import ast

import pytest

from guarantees.analyzer import Outcome, analyze_source
from guarantees.analyzer.backends.termination import has_loop_exit
from tests.conftest import find_check

# Default memory model values for a single-parameter function with no locals:
# base_frame_bytes (64) + 1 * ref_slot_bytes (8) = 72, str_header_bytes = 76, str_char_bytes = 4.
_ONE_PARAM_FRAME = 72
_STR_HDR = 76
_STR_CHAR = 4


# ---------------------------------------------------------------------------
# str.lower() UCS-4 worst-case length expansion (up to 2x)
# ---------------------------------------------------------------------------


def test_str_lower_budget_between_1x_and_2x_is_inconclusive() -> None:
    budget_between = _ONE_PARAM_FRAME + _STR_HDR + 10 * _STR_CHAR + 12
    src = f"""
from guarantees import max_memory, requires

@requires(lambda s: len(s) == 10)
@max_memory(bytes={budget_between})
def lower_once(s: str) -> str:
    return s.lower()
"""
    report = analyze_source(src)
    res = find_check(report, "max_memory", function="lower_once")
    assert res.outcome is Outcome.INCONCLUSIVE


def test_str_lower_budget_at_2x_verifies() -> None:
    budget_2x = _ONE_PARAM_FRAME + _STR_HDR + 20 * _STR_CHAR
    src = f"""
from guarantees import max_memory, requires

@requires(lambda s: len(s) == 10)
@max_memory(bytes={budget_2x})
def lower_once(s: str) -> str:
    return s.lower()
"""
    report = analyze_source(src)
    res = find_check(report, "max_memory", function="lower_once")
    assert res.outcome is Outcome.VERIFIED


def test_str_lower_chained_tracks_2x_result_length() -> None:
    # Inner s.lower(): header + 2*10*4 = 156; outer str.lower(...): header + 2*20*4 = 236.
    inner_up = _STR_HDR + 20 * _STR_CHAR
    outer_up = _STR_HDR + 40 * _STR_CHAR
    budget_under_4x = _ONE_PARAM_FRAME + inner_up + _STR_HDR + 20 * _STR_CHAR
    budget_full_4x = _ONE_PARAM_FRAME + inner_up + outer_up
    src = f"""
from guarantees import max_memory, requires

@requires(lambda s: len(s) == 10)
@max_memory(bytes={budget_under_4x})
def lower_twice_tight(s: str) -> str:
    return str.lower(s.lower())

@requires(lambda s: len(s) == 10)
@max_memory(bytes={budget_full_4x})
def lower_twice_ok(s: str) -> str:
    return str.lower(s.lower())
"""
    report = analyze_source(src)
    tight = find_check(report, "max_memory", function="lower_twice_tight")
    ok = find_check(report, "max_memory", function="lower_twice_ok")
    assert tight.outcome is Outcome.INCONCLUSIVE
    assert ok.outcome is Outcome.VERIFIED


def test_str_strip_keeps_1x_length_bound() -> None:
    budget_1x = _ONE_PARAM_FRAME + _STR_HDR + 10 * _STR_CHAR
    src = f"""
from guarantees import max_memory, requires

@requires(lambda s: len(s) == 10)
@max_memory(bytes={budget_1x})
def strip_once(s: str) -> str:
    return s.strip()
"""
    report = analyze_source(src)
    res = find_check(report, "max_memory", function="strip_once")
    assert res.outcome is Outcome.VERIFIED


# ---------------------------------------------------------------------------
# has_loop_exit treats assert as a potential loop exit
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("code", "expected"),
    [
        ("assert cond", True),
        ("if flag:\n    assert cond", True),
        ("pass", False),
        ("for j in range(3):\n    assert j >= 0", False),
        ("while flag:\n    assert cond", False),
        ("def inner():\n    assert cond", False),
    ],
)
def test_has_loop_exit_detects_assert_in_current_loop(code: str, expected: bool) -> None:
    stmts = ast.parse(code).body
    assert has_loop_exit(stmts) is expected


def test_max_memory_loop_with_assert_does_not_falsely_refute() -> None:
    src = """
from guarantees import max_memory, requires

@requires(lambda n: n == 10)
@max_memory(bytes=256)
def alloc_with_assert(n: int) -> int:
    total = 0
    for i in range(n):
        buf = [0] * 10
        assert False
        total += len(buf)
    return total

@requires(lambda n: n == 10)
@max_memory(bytes=256)
def alloc_without_assert(n: int) -> int:
    total = 0
    for i in range(n):
        buf = [0] * 10
        total += len(buf)
    return total
"""
    report = analyze_source(src)
    with_assert = find_check(report, "max_memory", function="alloc_with_assert")
    without_assert = find_check(report, "max_memory", function="alloc_without_assert")
    assert with_assert.outcome is Outcome.INCONCLUSIVE
    assert without_assert.outcome is Outcome.REFUTED


def test_complexity_for_loop_with_assert_does_not_falsely_refute() -> None:
    src = """
from guarantees import complexity
from guarantees.complexity import O

@complexity(O("1"))
def for_with_assert(n: int) -> int:
    for i in range(n):
        assert i == 0
    return 0

@complexity(O("1"))
def for_without_assert(n: int) -> int:
    total = 0
    for i in range(n):
        total += i
    return total
"""
    report = analyze_source(src)
    with_assert = find_check(report, "complexity", function="for_with_assert")
    without_assert = find_check(report, "complexity", function="for_without_assert")
    assert with_assert.outcome is not Outcome.REFUTED
    assert without_assert.outcome is Outcome.REFUTED


def test_complexity_while_loop_with_assert_does_not_falsely_refute() -> None:
    src = """
from guarantees import complexity
from guarantees.complexity import O

@complexity(O("1"))
def while_with_assert(i: int) -> int:
    while i > 0:  # decreases: i
        assert False
        i -= 1
    return i
"""
    report = analyze_source(src)
    res = find_check(report, "complexity", function="while_with_assert")
    assert res.outcome is not Outcome.REFUTED


def test_terminates_while_true_with_assert_does_not_falsely_refute() -> None:
    src = """
from guarantees import terminates

@terminates
def spin_with_assert(cond: bool) -> int:
    while True:
        assert cond
    return 0

@terminates
def spin_forever() -> int:
    while True:
        pass
    return 0
"""
    report = analyze_source(src)
    with_assert = find_check(report, "terminates", function="spin_with_assert")
    without_assert = find_check(report, "terminates", function="spin_forever")
    assert with_assert.outcome is not Outcome.REFUTED
    assert without_assert.outcome is Outcome.REFUTED
