"""Soundness tests for augmented assignment handling in memory and complexity backends."""

from __future__ import annotations

import pytest

from guarantees.analyzer import Outcome, ReasonCode, analyze_source
from tests.conftest import find_check


# ---------------------------------------------------------------------------
# 1. memory.py — standalone <<= and **= bigint growth checks
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("init", "stmt"),
    [
        ("x = 1", "x <<= n"),
        ("x = 2", "x **= n"),
    ],
)
def test_max_memory_standalone_variable_shift_or_pow_inconclusive(init: str, stmt: str) -> None:
    src = f"""
from guarantees import max_memory

@max_memory(bytes=512)
def grow(n: int) -> int:
    {init}
    {stmt}
    return x
"""
    report = analyze_source(src)
    res = find_check(report, "max_memory", function="grow")
    assert res.outcome is Outcome.INCONCLUSIVE
    assert any(h.code is ReasonCode.BIGINT_GROWTH_UNBOUNDED for h in res.hints)


@pytest.mark.parametrize(
    ("init", "stmt"),
    [
        ("x = 1", "x <<= 3"),
        ("x = 2", "x **= 3"),
    ],
)
def test_max_memory_standalone_constant_shift_or_pow_verified(init: str, stmt: str) -> None:
    src = f"""
from guarantees import max_memory

@max_memory(bytes=512)
def grow() -> int:
    {init}
    {stmt}
    return x
"""
    report = analyze_source(src)
    res = find_check(report, "max_memory", function="grow")
    assert res.outcome is Outcome.VERIFIED


# ---------------------------------------------------------------------------
# 2. complexity.py — augmented <<= and **= bit-width cost checks
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("sig", "body"),
    [
        ("n: int", "x = 1\n    x <<= n\n    return x"),
        ("n: int", "x = 2\n    x **= n\n    return x"),
        ("arr: list[int], n: int", "arr[0] <<= n\n    return arr[0]"),
        ("arr: list[int], n: int", "arr[0] **= n\n    return arr[0]"),
    ],
)
def test_complexity_augassign_variable_shift_or_pow_inconclusive(sig: str, body: str) -> None:
    src = f"""
from guarantees import complexity
from guarantees.complexity import O

@complexity(O("1"))
def op({sig}) -> int:
    {body}
"""
    report = analyze_source(src)
    res = find_check(report, "complexity", function="op")
    assert res.outcome is Outcome.INCONCLUSIVE
    assert any(h.code is ReasonCode.COMPLEXITY_UNPROVEN for h in res.hints)


@pytest.mark.parametrize(
    ("sig", "ret", "body"),
    [
        ("", "int", "x = 1\n    x <<= 3\n    return x"),
        ("", "int", "x = 2\n    x **= 3\n    return x"),
        ("y: float, z: float", "float", "y **= z\n    return y"),
        ("arr: list[int]", "int", "arr[0] <<= 3\n    return arr[0]"),
        ("arr: list[int]", "int", "arr[0] **= 3\n    return arr[0]"),
    ],
)
def test_complexity_augassign_constant_shift_or_float_pow_verified(
    sig: str, ret: str, body: str
) -> None:
    src = f"""
from guarantees import complexity
from guarantees.complexity import O

@complexity(O("1"))
def op({sig}) -> {ret}:
    {body}
"""
    report = analyze_source(src)
    res = find_check(report, "complexity", function="op")
    assert res.outcome is Outcome.VERIFIED


# ---------------------------------------------------------------------------
# 3. memory.py — |=, -=, &=, ^= container and scalar dispatch
# ---------------------------------------------------------------------------


def test_max_memory_set_xor_update_exceeds_tight_budget() -> None:
    src = """
from guarantees import max_memory

@max_memory(bytes=512)
def sym_diff(s: set[int]) -> set[int]:
    other = {2}
    s ^= other
    return s
"""
    report = analyze_source(src)
    res = find_check(report, "max_memory", function="sym_diff")
    assert res.outcome is Outcome.INCONCLUSIVE
    assert "exceeds limit" in res.message


def test_max_memory_set_xor_update_within_budget_verified() -> None:
    src = """
from guarantees import max_memory

@max_memory(bytes=1024)
def sym_diff(s: set[int]) -> set[int]:
    other = {2}
    s ^= other
    return s
"""
    report = analyze_source(src)
    res = find_check(report, "max_memory", function="sym_diff")
    assert res.outcome is Outcome.VERIFIED


@pytest.mark.parametrize("op", ["-=", "&="])
def test_max_memory_set_in_place_shrink_verified(op: str) -> None:
    src = f"""
from guarantees import max_memory

@max_memory(bytes=512)
def shrink(s: set[int]) -> set[int]:
    other = {{2}}
    s {op} other
    return s
"""
    report = analyze_source(src)
    res = find_check(report, "max_memory", function="shrink")
    assert res.outcome is Outcome.VERIFIED


@pytest.mark.parametrize("op", ["|=", "-=", "&=", "^="])
def test_max_memory_augassign_unknown_name_fails_closed(op: str) -> None:
    src = f"""
from typing import Any
from guarantees import max_memory

@max_memory(bytes=512)
def op(a: Any, b: Any) -> Any:
    a {op} b
    return a
"""
    report = analyze_source(src)
    res = find_check(report, "max_memory", function="op")
    assert res.outcome is Outcome.INCONCLUSIVE
    assert any(h.code is ReasonCode.MEMORY_UNPROVEN for h in res.hints)


@pytest.mark.parametrize("op", ["|=", "-=", "&=", "^="])
def test_max_memory_augassign_non_name_container_fails_closed(op: str) -> None:
    src = f"""
from guarantees import max_memory

@max_memory(bytes=512)
def op(rows: list[set[int]], d: set[int]) -> None:
    rows[0] {op} d
"""
    report = analyze_source(src)
    res = find_check(report, "max_memory", function="op")
    assert res.outcome is Outcome.INCONCLUSIVE
    assert any(h.code is ReasonCode.MEMORY_UNPROVEN for h in res.hints)


@pytest.mark.parametrize("op", ["|=", "-=", "&=", "^="])
def test_complexity_augassign_non_name_container_fails_closed(op: str) -> None:
    src = f"""
from guarantees import complexity
from guarantees.complexity import O

@complexity(O("1"))
def op(rows: list[set[int]], d: set[int]) -> None:
    rows[0] {op} d
"""
    report = analyze_source(src)
    res = find_check(report, "complexity", function="op")
    assert res.outcome is Outcome.INCONCLUSIVE
    assert any(h.code is ReasonCode.COMPLEXITY_UNPROVEN for h in res.hints)


@pytest.mark.parametrize("op", ["|=", "-=", "&=", "^="])
def test_max_memory_augassign_scalar_int_verified(op: str) -> None:
    src = f"""
from guarantees import max_memory

@max_memory(bytes=512)
def op(x: int, y: int) -> int:
    x {op} y
    return x
"""
    report = analyze_source(src)
    res = find_check(report, "max_memory", function="op")
    assert res.outcome is Outcome.VERIFIED


@pytest.mark.parametrize("op", ["|=", "-=", "&=", "^="])
def test_max_memory_augassign_non_name_scalar_int_verified(op: str) -> None:
    src = f"""
from guarantees import max_memory

@max_memory(bytes=512)
def op(arr: list[int], y: int) -> int:
    arr[0] {op} y
    return arr[0]
"""
    report = analyze_source(src)
    res = find_check(report, "max_memory", function="op")
    assert res.outcome is Outcome.VERIFIED


@pytest.mark.parametrize("op", ["|=", "-=", "&=", "^="])
def test_complexity_augassign_non_name_scalar_int_verified(op: str) -> None:
    src = f"""
from guarantees import complexity
from guarantees.complexity import O

@complexity(O("1"))
def op(arr: list[int], y: int) -> int:
    arr[0] {op} y
    return arr[0]
"""
    report = analyze_source(src)
    res = find_check(report, "complexity", function="op")
    assert res.outcome is Outcome.VERIFIED
