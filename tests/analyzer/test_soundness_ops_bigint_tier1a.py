"""Soundness tests for set/dict operators, container comparisons, multi-shift bigint growth, and Tier 1a name binding."""

from __future__ import annotations

import pytest

from guarantees.analyzer import Outcome, ProofBasis, ReasonCode, analyze_source
from tests.conftest import find_check


# ---------------------------------------------------------------------------
# 1. complexity.py — binary set/dict ops, augmented ops, and container comparisons
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("sig", "expr"),
    [
        ("d1: dict[int, int], d2: dict[int, int]", "d1 | d2"),
        ("s1: set[int], s2: set[int]", "s1 | s2"),
        ("s1: set[int], s2: set[int]", "s1 & s2"),
        ("s1: set[int], s2: set[int]", "s1 - s2"),
        ("s1: set[int], s2: set[int]", "s1 ^ s2"),
    ],
)
def test_complexity_binary_container_ops_rejected_under_o1(sig: str, expr: str) -> None:
    ret_t = "dict[int, int]" if "dict" in sig else "set[int]"
    src = f"""
from guarantees import complexity
from guarantees.complexity import O

@complexity(O("1"))
def op({sig}) -> {ret_t}:
    return {expr}
"""
    report = analyze_source(src)
    res = find_check(report, "complexity", function="op")
    assert res.outcome is not Outcome.VERIFIED


@pytest.mark.parametrize(
    ("sig", "expr"),
    [
        ("n: dict[int, int], m: dict[int, int]", "n | m"),
        ("n: set[int], m: set[int]", "n | m"),
        ("n: set[int], m: set[int]", "n & m"),
        ("n: set[int], m: set[int]", "n - m"),
        ("n: set[int], m: set[int]", "n ^ m"),
    ],
)
def test_complexity_binary_container_ops_verified_under_linear_sum(sig: str, expr: str) -> None:
    ret_t = "dict[int, int]" if "dict" in sig else "set[int]"
    src = f"""
from guarantees import complexity
from guarantees.complexity import O

@complexity(O("n + m"))
def op({sig}) -> {ret_t}:
    return {expr}
"""
    report = analyze_source(src)
    res = find_check(report, "complexity", function="op")
    assert res.outcome is Outcome.VERIFIED


@pytest.mark.parametrize("op", ["|", "&", "-", "^"])
def test_complexity_binary_scalar_int_ops_verified_under_o1(op: str) -> None:
    src = f"""
from guarantees import complexity
from guarantees.complexity import O

@complexity(O("1"))
def op(a: int, b: int) -> int:
    return a {op} b
"""
    report = analyze_source(src)
    res = find_check(report, "complexity", function="op")
    assert res.outcome is Outcome.VERIFIED


@pytest.mark.parametrize("op", ["|", "&", "-", "^"])
def test_complexity_binary_unknown_ops_fail_closed(op: str) -> None:
    src = f"""
from typing import Any
from guarantees import complexity
from guarantees.complexity import O

@complexity(O("1"))
def op(a: Any, b: Any) -> Any:
    return a {op} b
"""
    report = analyze_source(src)
    res = find_check(report, "complexity", function="op")
    assert res.outcome is not Outcome.VERIFIED
    assert any(h.code is ReasonCode.COMPLEXITY_UNPROVEN for h in res.hints)


@pytest.mark.parametrize(
    ("sig", "stmt"),
    [
        ("d: dict[int, int], other: dict[int, int]", "d |= other; return d"),
        ("s: set[int], other: set[int]", "s |= other; return s"),
        ("s: set[int], other: set[int]", "s -= other; return s"),
        ("s: set[int], other: set[int]", "s &= other; return s"),
        ("s: set[int], other: set[int]", "s ^= other; return s"),
    ],
)
def test_complexity_augassign_container_ops_rejected_under_o1(sig: str, stmt: str) -> None:
    ret_t = "dict[int, int]" if "dict" in sig else "set[int]"
    src = f"""
from guarantees import complexity
from guarantees.complexity import O

@complexity(O("1"))
def op({sig}) -> {ret_t}:
    {stmt}
"""
    report = analyze_source(src)
    res = find_check(report, "complexity", function="op")
    assert res.outcome is not Outcome.VERIFIED


@pytest.mark.parametrize(
    ("sig", "stmt"),
    [
        ("n: dict[int, int], m: dict[int, int]", "n |= m; return n"),
        ("n: set[int], m: set[int]", "n |= m; return n"),
        ("n: set[int], m: set[int]", "n -= m; return n"),
        ("n: set[int], m: set[int]", "n &= m; return n"),
        ("n: set[int], m: set[int]", "n ^= m; return n"),
    ],
)
def test_complexity_augassign_container_ops_verified_under_linear_sum(sig: str, stmt: str) -> None:
    ret_t = "dict[int, int]" if "dict" in sig else "set[int]"
    src = f"""
from guarantees import complexity
from guarantees.complexity import O

@complexity(O("n + m"))
def op({sig}) -> {ret_t}:
    {stmt}
"""
    report = analyze_source(src)
    res = find_check(report, "complexity", function="op")
    assert res.outcome is Outcome.VERIFIED


@pytest.mark.parametrize("op", ["|=", "-=", "&=", "^="])
def test_complexity_augassign_unknown_ops_fail_closed(op: str) -> None:
    src = f"""
from typing import Any
from guarantees import complexity
from guarantees.complexity import O

@complexity(O("1"))
def op(a: Any, b: Any) -> Any:
    a {op} b
    return a
"""
    report = analyze_source(src)
    res = find_check(report, "complexity", function="op")
    assert res.outcome is not Outcome.VERIFIED
    assert any(h.code is ReasonCode.COMPLEXITY_UNPROVEN for h in res.hints)


@pytest.mark.parametrize("op", ["|=", "-=", "&=", "^="])
def test_complexity_augassign_scalar_int_ops_verified_under_o1(op: str) -> None:
    src = f"""
from guarantees import complexity
from guarantees.complexity import O

@complexity(O("1"))
def op(a: int, b: int) -> int:
    a {op} b
    return a
"""
    report = analyze_source(src)
    res = find_check(report, "complexity", function="op")
    assert res.outcome is Outcome.VERIFIED


@pytest.mark.parametrize(
    ("sig", "expr"),
    [
        ("xs: list[int], ys: list[int]", "xs == ys"),
        ("xs: list[int], ys: list[int]", "xs < ys"),
        ("d1: dict[int, int], d2: dict[int, int]", "d1 == d2"),
        ("s1: set[int], s2: set[int]", "s1 <= s2"),
    ],
)
def test_complexity_container_compare_rejected_under_o1(sig: str, expr: str) -> None:
    src = f"""
from guarantees import complexity
from guarantees.complexity import O

@complexity(O("1"))
def cmp({sig}) -> bool:
    return {expr}
"""
    report = analyze_source(src)
    res = find_check(report, "complexity", function="cmp")
    assert res.outcome is not Outcome.VERIFIED


@pytest.mark.parametrize(
    ("sig", "expr", "p1", "p2"),
    [
        ("n: list[int], m: list[int]", "n == m", "n", "m"),
        ("n: list[int], m: list[int]", "n < m", "n", "m"),
        ("n: dict[int, int], m: dict[int, int]", "n == m", "n", "m"),
        ("n: set[int], m: set[int]", "n <= m", "n", "m"),
    ],
)
def test_complexity_container_compare_verified_under_linear(
    sig: str, expr: str, p1: str, p2: str
) -> None:
    src = f"""
from guarantees import complexity
from guarantees.complexity import O

@complexity(O("{p1} + {p2}"))
def cmp({sig}) -> bool:
    return {expr}
"""
    report = analyze_source(src)
    res = find_check(report, "complexity", function="cmp")
    assert res.outcome is Outcome.VERIFIED


def test_complexity_same_container_compare_verified_under_on() -> None:
    src = """
from guarantees import complexity
from guarantees.complexity import O

@complexity(O("n"))
def cmp(xs: list[int]) -> bool:
    ys = list(xs)
    return xs == ys
"""
    report = analyze_source(src)
    res = find_check(report, "complexity", function="cmp")
    assert res.outcome is Outcome.VERIFIED


@pytest.mark.parametrize(
    ("sig", "expr"),
    [
        ("xs: list[int]", "xs == []"),
        ("s: str", 's == "ok"'),
        ("x: int, y: int", "x == y"),
    ],
)
def test_complexity_constant_and_scalar_compare_verified_under_o1(sig: str, expr: str) -> None:
    src = f"""
from guarantees import complexity
from guarantees.complexity import O

@complexity(O("1"))
def cmp({sig}) -> bool:
    return {expr}
"""
    report = analyze_source(src)
    res = find_check(report, "complexity", function="cmp")
    assert res.outcome is Outcome.VERIFIED


def test_complexity_nested_container_compare_fails_closed() -> None:
    src = """
from guarantees import complexity
from guarantees.complexity import O

@complexity(O("xs + ys"))
def cmp(xs: list[list[int]], ys: list[list[int]]) -> bool:
    return xs == ys
"""
    report = analyze_source(src)
    res = find_check(report, "complexity", function="cmp")
    assert res.outcome is not Outcome.VERIFIED
    assert any(h.code is ReasonCode.COMPLEXITY_UNPROVEN for h in res.hints)


# ---------------------------------------------------------------------------
# 2. memory.py — multi-shift bigint growth & unknown-typed |, &, -, ^
# ---------------------------------------------------------------------------


def test_max_memory_sequential_shifts_exceeding_bit_cap_inconclusive() -> None:
    src = """
from guarantees import max_memory

@max_memory(bytes=512)
def shift_many() -> int:
    x = 1
    for _ in range(25):
        x <<= 1
        x <<= 1
        x <<= 1
    return x
"""
    report = analyze_source(src)
    res = find_check(report, "max_memory", function="shift_many")
    assert res.outcome is Outcome.INCONCLUSIVE
    assert any(h.code is ReasonCode.BIGINT_GROWTH_UNBOUNDED for h in res.hints)


def test_max_memory_sequential_shifts_within_bit_cap_verified() -> None:
    src = """
from guarantees import max_memory

@max_memory(bytes=1024)
def shift_bounded() -> int:
    x = 1
    for _ in range(10):
        x <<= 1
        x <<= 1
    return x
"""
    report = analyze_source(src)
    res = find_check(report, "max_memory", function="shift_bounded")
    assert res.outcome is Outcome.VERIFIED


def test_max_memory_square_plus_mul_in_loop_inconclusive() -> None:
    src = """
from guarantees import max_memory

@max_memory(bytes=512)
def sq_and_shift() -> int:
    x = 2
    for _ in range(2):
        x = x * x
        x <<= 1
    return x
"""
    report = analyze_source(src)
    res = find_check(report, "max_memory", function="sq_and_shift")
    assert res.outcome is Outcome.INCONCLUSIVE
    assert any(h.code is ReasonCode.BIGINT_GROWTH_UNBOUNDED for h in res.hints)


def test_max_memory_dict_subscript_bitor_not_verified() -> None:
    src = """
from guarantees import max_memory

@max_memory(bytes=256)
def merge_rows(rows: list[dict[int, int]]) -> dict[int, int]:
    return rows[0] | rows[1]
"""
    report = analyze_source(src)
    res = find_check(report, "max_memory", function="merge_rows")
    assert res.outcome is not Outcome.VERIFIED
    assert any(h.code is ReasonCode.MEMORY_UNPROVEN for h in res.hints)


@pytest.mark.parametrize("op", ["|", "&", "-", "^"])
def test_max_memory_unknown_binop_fails_closed(op: str) -> None:
    src = f"""
from typing import Any
from guarantees import max_memory

@max_memory(bytes=256)
def combine(a: Any, b: Any) -> Any:
    return a {op} b
"""
    report = analyze_source(src)
    res = find_check(report, "max_memory", function="combine")
    assert res.outcome is not Outcome.VERIFIED
    assert any(h.code is ReasonCode.MEMORY_UNPROVEN for h in res.hints)


@pytest.mark.parametrize("op", ["|", "&", "-", "^"])
def test_max_memory_scalar_int_binop_verified(op: str) -> None:
    src = f"""
from guarantees import max_memory

@max_memory(bytes=256)
def combine(a: int, b: int) -> int:
    return a {op} b
"""
    report = analyze_source(src)
    res = find_check(report, "max_memory", function="combine")
    assert res.outcome is Outcome.VERIFIED


# ---------------------------------------------------------------------------
# 3. probabilistic.py — Tier 1a unbound Name guard
# ---------------------------------------------------------------------------


def test_tier1a_uniform_returning_undefined_name_not_verified() -> None:
    src = """
from guarantees import input_dist, percentile_complexity, Uniform, O

@input_dist(x=Uniform(0.0, 1.0))
@percentile_complexity(0.9, O("1"))
def f(x: float) -> int:
    if x < 0.95:
        return 1
    return missing_var
"""
    report = analyze_source(src)
    res = find_check(report, "percentile_complexity", function="f")
    assert res.outcome is not Outcome.VERIFIED
    assert res.proof_basis is not ProofBasis.EXACT_SYMBOLIC_PROBABILITY


def test_tier1a_uniform_conditionally_unbound_local_not_verified() -> None:
    src = """
from guarantees import input_dist, percentile_complexity, Uniform, O

@input_dist(x=Uniform(0.0, 1.0))
@percentile_complexity(0.9, O("1"))
def f(x: float, flag: bool) -> int:
    if x < 0.95:
        if flag:
            y = 1
        return y
    return 0
"""
    report = analyze_source(src)
    res = find_check(report, "percentile_complexity", function="f")
    assert res.outcome is not Outcome.VERIFIED
    assert res.proof_basis is not ProofBasis.EXACT_SYMBOLIC_PROBABILITY


def test_tier1a_uniform_augassign_on_unbound_local_not_verified() -> None:
    src = """
from guarantees import input_dist, percentile_complexity, Uniform, O

@input_dist(x=Uniform(0.0, 1.0))
@percentile_complexity(0.9, O("1"))
def f(x: float) -> int:
    if x < 0.95:
        acc += 1
        return acc
    return 0
"""
    report = analyze_source(src)
    res = find_check(report, "percentile_complexity", function="f")
    assert res.outcome is not Outcome.VERIFIED
    assert res.proof_basis is not ProofBasis.EXACT_SYMBOLIC_PROBABILITY


@pytest.mark.parametrize(
    ("header", "ret_t", "ret_expr"),
    [
        ("", "float", "x"),
        ("LIMIT: int = 42\n", "int", "LIMIT"),
    ],
)
def test_tier1a_uniform_bound_param_and_constant_verified(
    header: str, ret_t: str, ret_expr: str
) -> None:
    src = f"""
from guarantees import input_dist, percentile_complexity, Uniform, O

{header}
@input_dist(x=Uniform(0.0, 1.0))
@percentile_complexity(0.9, O("1"))
def f(x: float) -> {ret_t}:
    if x < 0.95:
        return {ret_expr}
    return 0
"""
    report = analyze_source(src)
    res = find_check(report, "percentile_complexity", function="f")
    assert res.outcome is Outcome.VERIFIED
    assert res.proof_basis is ProofBasis.EXACT_SYMBOLIC_PROBABILITY
