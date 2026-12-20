"""Tests for early-return continuation bounds in memory/complexity and slice totality."""

from __future__ import annotations

import pytest

from guarantees.analyzer import Outcome, ProofBasis, ReasonCode, analyze_source
from guarantees.analyzer.backends.probabilistic import _stmts_may_raise_at_runtime
from guarantees.analyzer.callgraph import CallGraph
from guarantees.analyzer.lowering import lower_to_ssa
from guarantees.analyzer.parser import parse_source
from guarantees.analyzer.stubs import StubRegistry
from tests.conftest import find_check


# ---------------------------------------------------------------------------
# Memory backend: early-return continuation slicing
# ---------------------------------------------------------------------------


def test_max_memory_early_return_avoids_summing_disjoint_paths() -> None:
    src = """
from guarantees import max_memory

@max_memory(bytes=1000)
def choose(x: int) -> list[int]:
    if x < 0:
        return [0] * 100
    return [0] * 100
"""
    report = analyze_source(src)
    res = find_check(report, "max_memory", function="choose")
    assert res.outcome is Outcome.VERIFIED


def test_max_memory_chained_early_returns_avoid_summing_disjoint_paths() -> None:
    src = """
from guarantees import max_memory

@max_memory(bytes=600)
def choose_three(x: int) -> list[int]:
    if x < 0:
        return [0] * 50
    if x == 0:
        return [0] * 50
    return [0] * 50
"""
    report = analyze_source(src)
    res = find_check(report, "max_memory", function="choose_three")
    assert res.outcome is Outcome.VERIFIED


def test_max_memory_early_return_else_terminates_then_continues() -> None:
    src = """
from guarantees import max_memory

@max_memory(bytes=1000)
def else_returns(x: int) -> list[int]:
    if x < 0:
        pass
    else:
        return [0] * 100
    return [0] * 100
"""
    report = analyze_source(src)
    res = find_check(report, "max_memory", function="else_returns")
    assert res.outcome is Outcome.VERIFIED


def test_max_memory_early_return_still_refutes_exceeding_continuation() -> None:
    src = """
from guarantees import max_memory

@max_memory(bytes=1000)
def too_big(x: int) -> list[int]:
    if x < 0:
        return [0] * 100
    return [0] * 200
"""
    report = analyze_source(src)
    res = find_check(report, "max_memory", function="too_big")
    assert res.outcome is Outcome.REFUTED
    assert res.reason_code is ReasonCode.MEMORY_EXCEEDED


def test_max_memory_unencodable_early_return_guard_not_falsely_refuted() -> None:
    src = """
from guarantees import max_memory

def cond_fn(x: int) -> bool:
    return x < 0

@max_memory(bytes=500)
def guarded(x: int) -> list[int]:
    if cond_fn(x):
        return []
    return [0] * 100
"""
    report = analyze_source(src)
    res = find_check(report, "max_memory", function="guarded")
    assert res.outcome is not Outcome.REFUTED


# ---------------------------------------------------------------------------
# Complexity backend: path-condition narrowing after early return
# ---------------------------------------------------------------------------


def test_complexity_early_return_upper_bounds_int_param_not_refuted() -> None:
    src = """
from guarantees import complexity
from guarantees.complexity import O

@complexity(O("1"))
def bounded_loop(n: int) -> int:
    total = 0
    if n > 10:
        return 0
    for i in range(n):
        total += i
    return total
"""
    report = analyze_source(src)
    res = find_check(report, "complexity", function="bounded_loop")
    assert res.outcome is Outcome.INCONCLUSIVE


def test_complexity_early_return_upper_bounds_list_len_not_refuted() -> None:
    src = """
from guarantees import complexity
from guarantees.complexity import O

@complexity(O("1"))
def bounded_sort(xs: list[int]) -> list[int]:
    if len(xs) > 10:
        return []
    return sorted(xs)
"""
    report = analyze_source(src)
    res = find_check(report, "complexity", function="bounded_sort")
    assert res.outcome is Outcome.INCONCLUSIVE


def test_complexity_early_return_else_terminates_narrows_then_branch() -> None:
    src = """
from guarantees import complexity
from guarantees.complexity import O

@complexity(O("1"))
def else_returns_loop(n: int) -> int:
    total = 0
    if n <= 10:
        pass
    else:
        return 0
    for i in range(n):
        total += i
    return total
"""
    report = analyze_source(src)
    res = find_check(report, "complexity", function="else_returns_loop")
    assert res.outcome is Outcome.INCONCLUSIVE


def test_complexity_unencodable_early_return_guard_is_inconclusive() -> None:
    src = """
from guarantees import complexity
from guarantees.complexity import O

def check(n: int) -> bool:
    return n > 10

@complexity(O("1"))
def guarded_loop(n: int) -> int:
    total = 0
    if check(n):
        return 0
    for i in range(n):
        total += i
    return total
"""
    report = analyze_source(src)
    res = find_check(report, "complexity", function="guarded_loop")
    assert res.outcome is Outcome.INCONCLUSIVE


def test_complexity_early_return_modified_param_guard_does_not_narrow_falsely() -> None:
    src = """
from guarantees import complexity
from guarantees.complexity import O

@complexity(O("n"))
def modified_before_guard(n: int) -> int:
    orig = n
    n = 0
    if n > 10:
        return 0
    total = 0
    for i in range(orig):
        for j in range(orig):
            total += 1
    return total
"""
    report = analyze_source(src)
    res = find_check(report, "complexity", function="modified_before_guard")
    assert res.outcome is not Outcome.VERIFIED


def test_complexity_early_return_still_refutes_unbounded_quadratic_loop() -> None:
    src = """
from guarantees import complexity
from guarantees.complexity import O

@complexity(O("n"))
def still_quadratic(n: int) -> int:
    total = 0
    if n <= 0:
        return 0
    for i in range(n):
        for j in range(n):
            total += 1
    return total
"""
    report = analyze_source(src)
    res = find_check(report, "complexity", function="still_quadratic")
    assert res.outcome is Outcome.REFUTED
    assert res.reason_code is ReasonCode.COMPLEXITY_EXCEEDED


# ---------------------------------------------------------------------------
# Probabilistic Tier 1a: slice receiver type totality
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("param_decl", "expr", "expected_may_raise"),
    [
        ("x: int", "x[0:1]", True),
        ("d: dict[int, int]", "d[0:1]", True),
        ("s: set[int]", "s[0:1]", True),
        ("p: float", "p[0:1]", True),
        ("xs: list[int] | None", "xs[0:1]", True),
        ("xs: list[int]", "xs[0:2]", False),
        ("s: str", "s[0:2]", False),
        ("b: bytes", "b[0:2]", False),
        ("t: tuple[int, ...]", "t[0:2]", False),
    ],
)
def test_tier1a_slice_checks_receiver_type(
    param_decl: str, expr: str, expected_may_raise: bool
) -> None:
    src = f"""
def target({param_decl}) -> object:
    return {expr}
"""
    mod = parse_source(src)
    fn = mod.functions[0]
    assert mod.scope is not None
    cg = CallGraph.build([mod])
    cfg = lower_to_ssa(fn, mod)
    fn_sid = mod.scope.get_scope(fn.node).node_id
    assert (
        _stmts_may_raise_at_runtime(fn.node.body, mod, fn_sid, cg, StubRegistry(), cfg)
        is expected_may_raise
    )


@pytest.mark.parametrize(
    ("param_decl", "call_arg"),
    [
        ("x: int", "x=DiscreteUniform(0, 10)"),
        ("p_val: float", "p_val=Uniform(0.0, 1.0)"),
    ],
)
def test_tier1a_percentile_complexity_rejects_non_sliceable_receiver(
    param_decl: str, call_arg: str
) -> None:
    src = f"""
from guarantees import input_dist, percentile_complexity
from guarantees.complexity import O
from guarantees.distributions import DiscreteUniform, Uniform

@input_dist(p=Uniform(0.0, 1.0), {call_arg})
@percentile_complexity(0.9, O("1"))
def bad_slice(p: float, {param_decl}) -> object:
    if p < 0.95:
        return {param_decl.split(':')[0]}[0:1]
    return 0
"""
    report = analyze_source(src)
    res = find_check(report, "percentile_complexity", function="bad_slice")
    assert res.outcome is not Outcome.VERIFIED
    assert res.proof_basis is not ProofBasis.EXACT_SYMBOLIC_PROBABILITY
