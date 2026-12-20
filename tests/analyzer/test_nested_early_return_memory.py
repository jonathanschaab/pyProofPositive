"""Tests for symbolic liveness tracking across nested early returns in memory analysis."""

from __future__ import annotations

import pytest

from guarantees.analyzer import Outcome, ReasonCode, analyze_source
from tests.conftest import find_check


def test_max_memory_nested_early_return_verifies() -> None:
    src = """
from guarantees import max_memory

@max_memory(bytes=1000)
def choose(a: bool, b: bool) -> list[int]:
    if a:
        if b:
            return [0] * 100
        x = 1
    return [0] * 100
"""
    report = analyze_source(src)
    res = find_check(report, "max_memory", function="choose")
    assert res.outcome is Outcome.VERIFIED


def test_max_memory_three_level_nested_early_return_verifies() -> None:
    src = """
from guarantees import max_memory

@max_memory(bytes=1000)
def choose_deep(a: bool, b: bool, c: bool) -> list[int]:
    if a:
        if b:
            if c:
                return [0] * 100
    return [0] * 100
"""
    report = analyze_source(src)
    res = find_check(report, "max_memory", function="choose_deep")
    assert res.outcome is Outcome.VERIFIED


def test_max_memory_three_level_nested_early_return_with_locals_matches_frame_cost() -> None:
    src = """
from guarantees import max_memory

@max_memory(bytes=1050)
def choose_deep_ok(a: bool, b: bool, c: bool) -> list[int]:
    if a:
        if b:
            if c:
                return [0] * 100
            x = 1
        y = 2
    return [0] * 100

@max_memory(bytes=1000)
def choose_deep_tight(a: bool, b: bool, c: bool) -> list[int]:
    if a:
        if b:
            if c:
                return [0] * 100
            x = 1
        y = 2
    return [0] * 100
"""
    report = analyze_source(src)
    ok_res = find_check(report, "max_memory", function="choose_deep_ok")
    assert ok_res.outcome is Outcome.VERIFIED
    tight_res = find_check(report, "max_memory", function="choose_deep_tight")
    assert tight_res.outcome is Outcome.REFUTED
    assert tight_res.reason_code is ReasonCode.MEMORY_EXCEEDED
    assert tight_res.counterexample is not None
    # Five locals (a, b, c, x, y) -> 168B frame + 856B list = 1024B (not double-counted 1880B).
    assert tight_res.counterexample.violating_value["peak_bytes"] == 1024


def test_max_memory_chained_and_nested_early_returns_with_mutation_verifies() -> None:
    src = """
from guarantees import max_memory

@max_memory(bytes=1000)
def choose_mut(a: bool, b: bool, c: bool) -> list[int]:
    if c:
        return [0] * 100
    if a:
        if b:
            return [0] * 100
        y = [0] * 10
        return y
    return [0] * 100
"""
    report = analyze_source(src)
    res = find_check(report, "max_memory", function="choose_mut")
    assert res.outcome is Outcome.VERIFIED


def test_max_memory_sequential_nested_early_returns_avoid_dead_path_summing() -> None:
    src = """
from guarantees import max_memory

@max_memory(bytes=1000)
def seq_nested(a: bool, b: bool, c: bool) -> list[int]:
    if a:
        if b:
            return [0] * 100
        x = 1
    if c:
        return [0] * 100
    return [0] * 100
"""
    report = analyze_source(src)
    res = find_check(report, "max_memory", function="seq_nested")
    assert res.outcome is Outcome.VERIFIED


def test_max_memory_dead_recheck_after_nested_early_return_is_pruned() -> None:
    src = """
from guarantees import max_memory

@max_memory(bytes=1000)
def recheck(a: bool, b: bool) -> list[int]:
    if a:
        if b:
            return [0] * 100
        x = 1
    if a:
        if b:
            return [0] * 500
    return [0] * 100
"""
    report = analyze_source(src)
    res = find_check(report, "max_memory", function="recheck")
    assert res.outcome is Outcome.VERIFIED


def test_max_memory_nested_early_return_with_fallthrough_alloc_refutes() -> None:
    src = """
from guarantees import max_memory

@max_memory(bytes=1000)
def exceeds_fallthrough(a: bool, b: bool) -> list[int]:
    if a:
        if b:
            return [0] * 100
        y = [0] * 100
    return [0] * 100
"""
    report = analyze_source(src)
    res = find_check(report, "max_memory", function="exceeds_fallthrough")
    assert res.outcome is Outcome.REFUTED
    assert res.reason_code is ReasonCode.MEMORY_EXCEEDED


def test_max_memory_nested_early_return_with_oversized_return_refutes() -> None:
    src = """
from guarantees import max_memory

@max_memory(bytes=1000)
def exceeds_early(a: bool, b: bool) -> list[int]:
    if a:
        if b:
            return [0] * 200
        x = 1
    return [0] * 100
"""
    report = analyze_source(src)
    res = find_check(report, "max_memory", function="exceeds_early")
    assert res.outcome is Outcome.REFUTED
    assert res.reason_code is ReasonCode.MEMORY_EXCEEDED


def test_max_memory_nested_early_return_inside_unencodable_outer_if_not_refuted() -> None:
    src = """
from guarantees import max_memory
from typing import Any

@max_memory(bytes=1000)
def outer_any(a: Any, b: bool) -> list[int]:
    if a:
        if b:
            return [0] * 100
        x = 1
    return [0] * 100
"""
    report = analyze_source(src)
    res = find_check(report, "max_memory", function="outer_any")
    assert res.outcome is Outcome.INCONCLUSIVE


def test_max_memory_nested_early_return_inside_unencodable_if_else_return_verifies() -> None:
    src = """
from guarantees import max_memory
from typing import Any

@max_memory(bytes=1000)
def outer_any_else(a: Any, b: bool) -> list[int]:
    if a:
        if b:
            return [0] * 100
        x = 1
    else:
        return [0] * 100
    return [0] * 100
"""
    report = analyze_source(src)
    res = find_check(report, "max_memory", function="outer_any_else")
    assert res.outcome is Outcome.VERIFIED


def test_max_memory_nested_early_return_inside_with_verifies() -> None:
    src = """
from guarantees import max_memory
from typing import Any

@max_memory(bytes=1000)
def with_nested(cm: Any, a: bool, b: bool) -> list[int]:
    with cm:
        if a:
            if b:
                return [0] * 100
            x = 1
    return [0] * 100
"""
    report = analyze_source(src)
    res = find_check(report, "max_memory", function="with_nested")
    assert res.outcome is Outcome.VERIFIED


def test_max_memory_nested_early_return_inside_with_oversized_refutes() -> None:
    src = """
from guarantees import max_memory
from typing import Any

@max_memory(bytes=1000)
def with_nested_big(cm: Any, a: bool, b: bool) -> list[int]:
    with cm:
        if a:
            if b:
                return [0] * 200
            x = 1
    return [0] * 100
"""
    report = analyze_source(src)
    res = find_check(report, "max_memory", function="with_nested_big")
    assert res.outcome is Outcome.REFUTED
    assert res.reason_code is ReasonCode.MEMORY_EXCEEDED


@pytest.mark.parametrize(
    ("a_val", "b_val", "expected_outcome"),
    [
        (True, True, Outcome.VERIFIED),
        (True, False, Outcome.VERIFIED),
        (False, True, Outcome.VERIFIED),
        (False, False, Outcome.VERIFIED),
    ],
)
def test_max_memory_nested_early_return_tight_constant_branches(
    a_val: bool, b_val: bool, expected_outcome: Outcome
) -> None:
    src = f"""
from guarantees import max_memory

@max_memory(bytes=1000)
def choose_const() -> list[int]:
    a = {a_val!r}
    b = {b_val!r}
    if a:
        if b:
            return [0] * 100
        x = 1
    return [0] * 100
"""
    report = analyze_source(src)
    res = find_check(report, "max_memory", function="choose_const")
    assert res.outcome is expected_outcome


def test_max_memory_nested_early_return_inside_try_not_refuted() -> None:
    src = """
from guarantees import max_memory

@max_memory(bytes=1000)
def try_nested(a: bool, b: bool) -> list[int]:
    try:
        if a:
            if b:
                return [0] * 100
            x = 1
    except ValueError:
        return [0] * 100
    return [0] * 100
"""
    report = analyze_source(src)
    res = find_check(report, "max_memory", function="try_nested")
    assert res.outcome is not Outcome.REFUTED


def test_max_memory_nested_early_return_inside_match_not_refuted() -> None:
    src = """
from guarantees import max_memory

@max_memory(bytes=1000)
def match_nested(k: int, b: bool) -> list[int]:
    match k:
        case 1:
            if b:
                return [0] * 100
            x = 1
        case _:
            return [0] * 100
    return [0] * 100
"""
    report = analyze_source(src)
    res = find_check(report, "max_memory", function="match_nested")
    assert res.outcome is not Outcome.REFUTED
