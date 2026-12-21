"""Tests for complexity path-condition guards, early-exit narrowing, and memory assert liveness."""

from __future__ import annotations

import pytest

from guarantees.analyzer import Outcome, ReasonCode, analyze_source
from tests.conftest import find_check

# ---------------------------------------------------------------------------
# Complexity backend: cur_pre None guard
# ---------------------------------------------------------------------------


def test_complexity_unencodable_if_followed_by_encodable_if_no_crash() -> None:
    src = """
from guarantees import complexity
from guarantees.complexity import O

@complexity(O("n"))
def check_after_unencodable(x: int, y: int) -> int:
    if (x ^ 1) == 0:
        return 0
    if x > 0 and y > 0:
        return 1
    return 2
"""
    report = analyze_source(src)
    res = find_check(report, "complexity", function="check_after_unencodable")
    assert res.outcome is not Outcome.REFUTED


# ---------------------------------------------------------------------------
# Complexity backend: early-exit narrowing across control flow and assert
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "body"),
    [
        (
            "for_early_return",
            """
    for _ in range(1):
        if n > 10:
            return 0
    total = 0
    for j in range(n):
        total += j
    return total
""",
        ),
        (
            "while_early_return",
            """
    i = 0
    while i < 1:
        if n > 10:
            return 0
        i += 1
    total = 0
    for j in range(n):
        total += j
    return total
""",
        ),
        (
            "try_except_early_return",
            """
    try:
        if n > 10:
            raise ValueError()
    except ValueError:
        return 0
    total = 0
    for j in range(n):
        total += j
    return total
""",
        ),
        (
            "match_case_early_return",
            """
    match n:
        case x if x > 10:
            return 0
    total = 0
    for j in range(n):
        total += j
    return total
""",
        ),
        (
            "assert_encodable_upper_bound",
            """
    assert n <= 10
    total = 0
    for j in range(n):
        total += j
    return total
""",
        ),
        (
            "assert_unencodable",
            """
    assert (n ^ 1) == 0
    total = 0
    for j in range(n):
        total += j
    return total
""",
        ),
    ],
)
def test_complexity_early_exit_prevents_false_refutation(name: str, body: str) -> None:
    src = f"""
from guarantees import complexity
from guarantees.complexity import O

@complexity(O("1"))
def {name}(n: int) -> int:
{body}
"""
    report = analyze_source(src)
    res = find_check(report, "complexity", function=name)
    assert res.outcome is not Outcome.REFUTED


@pytest.mark.parametrize(
    ("name", "body"),
    [
        (
            "for_no_exit",
            """
    for _ in range(1):
        pass
    total = 0
    for j in range(n):
        total += j
    return total
""",
        ),
        (
            "assert_non_bounding",
            """
    assert n >= 0
    total = 0
    for j in range(n):
        total += j
    return total
""",
        ),
    ],
)
def test_complexity_unbounded_continuation_still_refuted(name: str, body: str) -> None:
    src = f"""
from guarantees import complexity
from guarantees.complexity import O

@complexity(O("1"))
def {name}(n: int) -> int:
{body}
"""
    report = analyze_source(src)
    res = find_check(report, "complexity", function=name)
    assert res.outcome is Outcome.REFUTED
    assert res.reason_code is ReasonCode.COMPLEXITY_EXCEEDED


# ---------------------------------------------------------------------------
# Memory backend: ast.Assert liveness tracking
# ---------------------------------------------------------------------------


def test_max_memory_encodable_assert_verifies_when_within_budget() -> None:
    src = """
from guarantees import max_memory

@max_memory(bytes=512)
def bounded_alloc(n: int) -> list[int]:
    assert n <= 10
    return [0] * n
"""
    report = analyze_source(src)
    res = find_check(report, "max_memory", function="bounded_alloc")
    assert res.outcome is Outcome.VERIFIED


def test_max_memory_encodable_assert_refutes_when_exceeding_budget() -> None:
    src = """
from guarantees import max_memory

@max_memory(bytes=512)
def oversized_alloc(n: int) -> list[int]:
    assert n <= 100
    return [0] * n
"""
    report = analyze_source(src)
    res = find_check(report, "max_memory", function="oversized_alloc")
    assert res.outcome is Outcome.REFUTED
    assert res.reason_code is ReasonCode.MEMORY_EXCEEDED


def test_max_memory_unencodable_assert_is_inconclusive() -> None:
    src = """
from guarantees import max_memory

@max_memory(bytes=512)
def unencodable_assert_alloc(n: int) -> list[int]:
    assert (n ^ 1) == 0
    return [0] * n
"""
    report = analyze_source(src)
    res = find_check(report, "max_memory", function="unencodable_assert_alloc")
    assert res.outcome is Outcome.INCONCLUSIVE
    assert res.reason_code is ReasonCode.MEMORY_UNPROVEN
