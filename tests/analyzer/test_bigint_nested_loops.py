"""Tests for nested-loop multiplicity tracking in bigint growth cycle analysis."""

from __future__ import annotations

import pytest

from guarantees.analyzer import Outcome, ReasonCode, analyze_source
from tests.conftest import find_check


@pytest.mark.parametrize(
    ("sig", "body"),
    [
        (
            "",
            """\
    x = 1
    for _ in range(10):
        for _ in range(10):
            for _ in range(10):
                x *= 2
    return x""",
        ),
        (
            "",
            """\
    x = 1
    for _ in range(10):
        for _ in range(10):
            x *= 2
    return x""",
        ),
        (
            "",
            """\
    x = 2
    for _ in range(3):
        for _ in range(3):
            x = x ** 2
    return x""",
        ),
        (
            "n: int",
            """\
    x = 1
    for _ in range(2):
        for _ in range(n):
            x *= 2
    return x""",
        ),
        (
            "",
            """\
    a, b = 0, 1
    for _ in range(10):
        for _ in range(10):
            a, b = b, a + b
    return b""",
        ),
    ],
    ids=[
        "triple_nested_doubling",
        "double_nested_doubling_over_limit",
        "nested_squaring_over_iter_cap",
        "const_outer_symbolic_inner_doubling",
        "nested_fibonacci_recurrence",
    ],
)
def test_nested_loop_bigint_growth_inconclusive(sig: str, body: str) -> None:
    src = f"""
from guarantees import max_memory

@max_memory(bytes=512)
def grow({sig}) -> int:
{body}
"""
    report = analyze_source(src)
    res = find_check(report, "max_memory", function="grow")
    assert res.outcome is Outcome.INCONCLUSIVE
    assert any(h.code is ReasonCode.BIGINT_GROWTH_UNBOUNDED for h in res.hints)


@pytest.mark.parametrize(
    "body",
    [
        """\
    x = 1
    for _ in range(3):
        for _ in range(3):
            x *= 2
    return x""",
        """\
    x = 2
    for _ in range(2):
        for _ in range(2):
            x = x ** 2
    return x""",
        """\
    x = 1
    for _ in range(100):
        for _ in range(0):
            x *= 2
    return x""",
        """\
    x = 0
    for _ in range(10):
        for _ in range(10):
            x += 1
    return x""",
    ],
    ids=[
        "small_bounded_nested_doubling",
        "small_bounded_nested_squaring",
        "dead_zero_trip_inner_doubling",
        "nested_additive_increment",
    ],
)
def test_nested_loop_bounded_bigint_growth_verified(body: str) -> None:
    src = f"""
from guarantees import max_memory

@max_memory(bytes=512)
def bounded() -> int:
{body}
"""
    report = analyze_source(src)
    res = find_check(report, "max_memory", function="bounded")
    assert res.outcome is Outcome.VERIFIED
