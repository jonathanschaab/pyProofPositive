"""Tests for type preservation across control-flow regions and non-loop bigint base bit-width checks."""

from __future__ import annotations

import pytest

from guarantees.analyzer import Outcome, ReasonCode, analyze_source
from tests.conftest import find_check


# ---------------------------------------------------------------------------
# 1. Stale variable types across loops, try, match, and unencodable if
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "sig", "body"),
    [
        (
            "single_iter_loop_rebind",
            "arr: list[int]",
            """
    x = 0
    for _ in range(1):
        x = arr
    return x + x
""",
        ),
        (
            "multi_iter_loop_rebind_uses_stale_type",
            "n: int, arr: list[int]",
            """
    x = 0
    for _ in range(n):
        y = x + x
        x = arr
    return x
""",
        ),
        (
            "try_rebind_caught_empty",
            "arr: list[int]",
            """
    x = 0
    try:
        x = arr
    except ValueError:
        pass
    return x + x
""",
        ),
        (
            "try_rebind_before_handler_use",
            "arr: list[int]",
            """
    x = 0
    try:
        x = arr
    except ValueError:
        y = x + x
    return 0
""",
        ),
        (
            "match_exhaustive_rebind",
            "k: int, arr: list[int]",
            """
    x = 0
    match k:
        case _:
            x = arr
    return x + x
""",
        ),
        (
            "match_non_exhaustive_rebind",
            "k: int, arr: list[int]",
            """
    x = 0
    match k:
        case 1:
            x = arr
    return x + x
""",
        ),
        (
            "conflicting_region_local_rebind",
            "n: int, arr: list[int]",
            """
    x = 0
    for _ in range(n):
        tmp = 1
        tmp = arr
        x = tmp
    return x + x
""",
        ),
    ],
)
def test_complexity_rejects_rebound_variable_with_stale_int_type(
    name: str, sig: str, body: str
) -> None:
    src = f"""
from guarantees import complexity
from guarantees.complexity import O

@complexity(O("1"))
def {name}({sig}):
{body}
"""
    report = analyze_source(src)
    res = find_check(report, "complexity", function=name)
    assert res.outcome is Outcome.INCONCLUSIVE


@pytest.mark.parametrize(
    ("name", "sig", "body"),
    [
        (
            "single_iter_loop_rebind",
            "arr: list[int]",
            """
    x = 0
    for _ in range(1):
        x = arr
    return x + x
""",
        ),
        (
            "multi_iter_loop_rebind_uses_stale_type",
            "n: int, arr: list[int]",
            """
    x = 0
    for _ in range(n):
        y = x + x
        x = arr
    return x
""",
        ),
        (
            "try_rebind_caught_empty",
            "arr: list[int]",
            """
    x = 0
    try:
        x = arr
    except ValueError:
        pass
    return x + x
""",
        ),
        (
            "try_rebind_before_handler_use",
            "arr: list[int]",
            """
    x = 0
    try:
        x = arr
    except ValueError:
        y = x + x
    return 0
""",
        ),
        (
            "match_exhaustive_rebind",
            "k: int, arr: list[int]",
            """
    x = 0
    match k:
        case _:
            x = arr
    return x + x
""",
        ),
        (
            "match_non_exhaustive_rebind",
            "k: int, arr: list[int]",
            """
    x = 0
    match k:
        case 1:
            x = arr
    return x + x
""",
        ),
        (
            "unencodable_if_rebind_one_branch",
            "arr: list[int]",
            """
    x = 0
    if arr:
        x = arr
    return x + x
""",
        ),
    ],
)
def test_max_memory_rejects_rebound_variable_with_stale_int_type(
    name: str, sig: str, body: str
) -> None:
    src = f"""
from guarantees import max_memory

@max_memory(bytes=512)
def {name}({sig}):
{body}
"""
    report = analyze_source(src)
    res = find_check(report, "max_memory", function=name)
    assert res.outcome is Outcome.INCONCLUSIVE


def test_max_memory_rejects_try_finally_rebind_with_stale_int_type() -> None:
    src = """
from guarantees import max_memory

@max_memory(bytes=512)
def f(arr: list[int]):
    x = 0
    try:
        x = arr
    finally:
        y = x + x
    return 0
"""
    report = analyze_source(src)
    res = find_check(report, "max_memory", function="f")
    assert res.outcome is Outcome.INCONCLUSIVE


def test_complexity_rejects_try_finally_rebind_with_stale_int_type() -> None:
    src = """
from guarantees import complexity
from guarantees.complexity import O

@complexity(O("1"))
def f(arr: list[int]):
    x = 0
    try:
        x = arr
    finally:
        y = x + x
    return 0
"""
    report = analyze_source(src)
    res = find_check(report, "complexity", function="f")
    assert res.outcome is Outcome.INCONCLUSIVE


# ---------------------------------------------------------------------------
# 2. Positive controls: preserved numeric accumulators, containers, same-type
# ---------------------------------------------------------------------------


def test_complexity_preserves_numeric_accumulator_in_loop() -> None:
    src = """
from guarantees import complexity
from guarantees.complexity import O

@complexity(O("n"))
def sum_range(n: int) -> int:
    total = 0
    for i in range(n):
        total += i
    return total + 1
"""
    report = analyze_source(src)
    res = find_check(report, "complexity", function="sum_range")
    assert res.outcome is Outcome.VERIFIED


def test_max_memory_preserves_numeric_accumulator_in_loop() -> None:
    src = """
from guarantees import max_memory

@max_memory(bytes=512)
def sum_range(n: int) -> int:
    total = 0
    for i in range(n):
        total += i
    return total + 1
"""
    report = analyze_source(src)
    res = find_check(report, "max_memory", function="sum_range")
    assert res.outcome is Outcome.VERIFIED


def test_complexity_preserves_container_append_in_loop() -> None:
    src = """
from guarantees import complexity
from guarantees.complexity import O

@complexity(O("n^2"))
def build_list(n: int) -> int:
    out: list[int] = []
    for i in range(n):
        out.append(i)
    return len(out)
"""
    report = analyze_source(src)
    res = find_check(report, "complexity", function="build_list")
    assert res.outcome is Outcome.VERIFIED


def test_max_memory_preserves_container_append_in_loop() -> None:
    src = """
from guarantees import max_memory, requires

@requires(lambda n: 0 <= n <= 4)
@max_memory(bytes=2048)
def build_list(n: int) -> int:
    out: list[int] = []
    for i in range(n):
        out.append(i)
    return len(out)
"""
    report = analyze_source(src)
    res = find_check(report, "max_memory", function="build_list")
    assert res.outcome is Outcome.VERIFIED


@pytest.mark.parametrize(
    ("name", "sig", "body"),
    [
        (
            "try_same_type_int",
            "",
            """
    x = 0
    try:
        x = 1
    except ValueError:
        x = 2
    return x + 1
""",
        ),
        (
            "match_same_type_int",
            "k: int",
            """
    x = 0
    match k:
        case 1:
            x = 2
        case _:
            x = 3
    return x + 1
""",
        ),
    ],
)
def test_complexity_preserves_same_type_reassignment_in_try_and_match(
    name: str, sig: str, body: str
) -> None:
    src = f"""
from guarantees import complexity
from guarantees.complexity import O

@complexity(O("1"))
def {name}({sig}) -> int:
{body}
"""
    report = analyze_source(src)
    res = find_check(report, "complexity", function=name)
    assert res.outcome is Outcome.VERIFIED


@pytest.mark.parametrize(
    ("name", "sig", "body"),
    [
        (
            "try_same_type_int",
            "",
            """
    x = 0
    try:
        x = 1
    except ValueError:
        x = 2
    return x + 1
""",
        ),
        (
            "match_same_type_int",
            "k: int",
            """
    x = 0
    match k:
        case 1:
            x = 2
        case _:
            x = 3
    return x + 1
""",
        ),
    ],
)
def test_max_memory_preserves_same_type_reassignment_in_try_and_match(
    name: str, sig: str, body: str
) -> None:
    src = f"""
from guarantees import max_memory

@max_memory(bytes=512)
def {name}({sig}) -> int:
{body}
"""
    report = analyze_source(src)
    res = find_check(report, "max_memory", function=name)
    assert res.outcome is Outcome.VERIFIED


# ---------------------------------------------------------------------------
# 3. Non-loop bigint base bit-width checks for **, <<, and pow()
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "sig", "body"),
    [
        (
            "const_base_1000_pow_50",
            "",
            """
    x = 1000
    y = x ** 50
    return y
""",
        ),
        (
            "const_base_1000_builtin_pow_50",
            "",
            """
    x = 1000
    y = pow(x, 50)
    return y
""",
        ),
        (
            "const_base_shifted_lshift_50",
            "",
            """
    x = 1 << 30
    y = x << 50
    return y
""",
        ),
        (
            "unbounded_param_squared",
            "n: int",
            """
    return n ** 2
""",
        ),
    ],
)
def test_max_memory_rejects_non_loop_unbounded_bigint_ops(
    name: str, sig: str, body: str
) -> None:
    src = f"""
from guarantees import max_memory

@max_memory(bytes=1024)
def {name}({sig}) -> int:
{body}
"""
    report = analyze_source(src)
    res = find_check(report, "max_memory", function=name)
    assert res.outcome is Outcome.INCONCLUSIVE
    assert any(h.code is ReasonCode.BIGINT_GROWTH_UNBOUNDED for h in res.hints)


@pytest.mark.parametrize(
    ("name", "extra_decorator", "sig", "body"),
    [
        (
            "const_base_1000_pow_6",
            "",
            "",
            """
    x = 1000
    y = x ** 6
    return y
""",
        ),
        (
            "const_base_shifted_lshift_20",
            "",
            "",
            """
    x = 1 << 30
    y = x << 20
    return y
""",
        ),
        (
            "two_pow_50",
            "",
            "",
            """
    return 2 ** 50
""",
        ),
        (
            "bounded_param_squared",
            "@requires(lambda n: 0 <= n <= 100)\n",
            "n: int",
            """
    return n ** 2
""",
        ),
    ],
)
def test_max_memory_verifies_bounded_non_loop_bigint_ops(
    name: str, extra_decorator: str, sig: str, body: str
) -> None:
    src = f"""
from guarantees import max_memory, requires

{extra_decorator}@max_memory(bytes=1024)
def {name}({sig}) -> int:
{body}
"""
    report = analyze_source(src)
    res = find_check(report, "max_memory", function=name)
    assert res.outcome is Outcome.VERIFIED
