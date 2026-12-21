"""Soundness tests for alias tracking, mutating callees, and interpreter container costs."""

from __future__ import annotations

import textwrap

import pytest

from guarantees.analyzer.backends.ir_interpreter import (
    InterpreterUnsupportedError,
    _SSAInterpreter,
    run_safe_sample,
)
from guarantees.analyzer.callgraph import CallGraph
from guarantees.analyzer.engine import analyze_source
from guarantees.analyzer.lowering import lower_to_ssa
from guarantees.analyzer.parser import parse_source
from guarantees.analyzer.results import Outcome
from guarantees.analyzer.stubs import StubRegistry
from tests.conftest import find_check


def _run_fn(src: str, fn_name: str, inputs: dict[str, object], *, track_bigo: bool = True):
    mod = parse_source(textwrap.dedent(src), filename="<test>")
    cg = CallGraph.build([mod])
    fn = next(f for f in mod.functions if f.name == fn_name)
    size_map = {k: k for k in inputs}
    if track_bigo:
        return run_safe_sample(fn, mod, inputs, size_map, cg, StubRegistry(), max_steps=5000)
    cfg = lower_to_ssa(fn, mod)
    fn_key = cg.key_for_function(fn)
    runner = _SSAInterpreter(
        fn=fn,
        mod=mod,
        cfg=cfg,
        cfgs={fn_key: cfg},
        size_map=size_map,
        callgraph=cg,
        stubs=StubRegistry(),
        max_steps=5000,
        timeout_ms=2000,
        bmc_depth=16,
        track_bigo=False,
        active_calls=frozenset({fn_key}),
        root_scc=frozenset(cg.scc_of(fn_key)),
        while_cache={},
    )
    return runner.execute_cfg(dict(inputs), var_sizes={})


# ---------------------------------------------------------------------------
# Complexity backend: alias and mutating-callee invalidation
# ---------------------------------------------------------------------------


def test_complexity_rejects_exp_growth_via_helper() -> None:
    src = """
from guarantees import O, complexity

def _grow(arr: list[int]) -> None:
    arr.extend(arr)

@complexity(O("n"))
def exp_via_helper(xs: list[int]) -> list[int]:
    arr = list(xs)
    for _ in xs:
        _grow(arr)
    return arr.copy()
"""
    res = find_check(analyze_source(src), "complexity", function="exp_via_helper")
    assert res.outcome is Outcome.INCONCLUSIVE


def test_complexity_rejects_exp_growth_via_alias() -> None:
    src = """
from guarantees import O, complexity

@complexity(O("n^2"))
def exp_via_alias(xs: list[int]) -> list[int]:
    arr = list(xs)
    alias = arr
    for _ in xs:
        alias.extend(arr)
    return arr.copy()
"""
    res = find_check(analyze_source(src), "complexity", function="exp_via_alias")
    assert res.outcome is Outcome.INCONCLUSIVE


def test_complexity_rejects_quad_via_straight_line_alias() -> None:
    src = """
from guarantees import O, complexity

@complexity(O("n"))
def quad_via_alias(xs: list[int]) -> list[int]:
    a: list[int] = []
    b = a
    b.extend(xs)
    for _ in xs:
        _ = a.copy()
    return a
"""
    res = find_check(analyze_source(src), "complexity", function="quad_via_alias")
    assert res.outcome is Outcome.INCONCLUSIVE


def test_complexity_positive_control_unaliased_extend_and_copy() -> None:
    src = """
from guarantees import O, complexity

@complexity(O("n^2"))
def unaliased_ok(xs: list[int]) -> list[int]:
    a: list[int] = []
    a.extend(xs)
    for _ in xs:
        _ = a.copy()
    return a

@complexity(O("n"))
def unaliased_too_tight(xs: list[int]) -> list[int]:
    a: list[int] = []
    a.extend(xs)
    for _ in xs:
        _ = a.copy()
    return a
"""
    report = analyze_source(src)
    assert find_check(report, "complexity", function="unaliased_ok").outcome is Outcome.VERIFIED
    tight = find_check(report, "complexity", function="unaliased_too_tight")
    assert tight.outcome is not Outcome.VERIFIED
    assert tight.details.get("inferred_upper") == "O(n^2)"


# ---------------------------------------------------------------------------
# Memory backend: alias and mutating-callee invalidation
# ---------------------------------------------------------------------------


def test_memory_rejects_straight_line_alias_copy() -> None:
    src = """
from guarantees import max_memory

@max_memory(bytes=64)
def alias_copy(xs: list[int]) -> list[int]:
    a: list[int] = []
    b = a
    b.extend(xs)
    return a.copy()
"""
    res = find_check(analyze_source(src), "max_memory", function="alias_copy")
    assert res.outcome is not Outcome.VERIFIED


def test_memory_rejects_loop_mutating_helper() -> None:
    src = """
from guarantees import max_memory

def _grow(arr: list[int]) -> None:
    arr.extend(arr)

@max_memory(bytes=128)
def loop_helper_grow(xs: list[int]) -> list[int]:
    arr = list(xs)
    for _ in xs:
        _grow(arr)
    return arr.copy()
"""
    res = find_check(analyze_source(src), "max_memory", function="loop_helper_grow")
    assert res.outcome is not Outcome.VERIFIED


def test_memory_rejects_loop_alias_self_extend() -> None:
    src = """
from guarantees import max_memory

@max_memory(bytes=128)
def loop_alias_self_extend(xs: list[int]) -> list[int]:
    arr = list(xs)
    alias = arr
    for _ in xs:
        alias.extend(arr)
    return arr.copy()
"""
    res = find_check(analyze_source(src), "max_memory", function="loop_alias_self_extend")
    assert res.outcome is not Outcome.VERIFIED


# ---------------------------------------------------------------------------
# IR interpreter: multi-arg min/max container metering and sum sequence cost
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("fn_name", ["min", "max"])
def test_percentile_complexity_multi_arg_minmax_list_int(fn_name: str) -> None:
    src = f"""
from guarantees import O, input_dist, percentile_complexity
from guarantees.distributions import DiscreteUniform, ListDist

@input_dist(
    xs=ListDist(DiscreteUniform(0, 10), DiscreteUniform(3, 3)),
    ys=ListDist(DiscreteUniform(0, 10), DiscreteUniform(3, 3)),
)
@percentile_complexity(0.95, O("1"))
def minmax_tight(xs: list[int], ys: list[int]) -> list[int]:
    return {fn_name}(xs, ys)

@input_dist(
    xs=ListDist(DiscreteUniform(0, 10), DiscreteUniform(3, 3)),
)
@percentile_complexity(0.95, O("n"))
def minmax_linear(xs: list[int]) -> list[int]:
    ys = xs.copy()
    return {fn_name}(xs, ys)
"""
    report = analyze_source(src)
    assert find_check(report, "percentile_complexity", function="minmax_tight").outcome is not Outcome.VERIFIED
    assert find_check(report, "percentile_complexity", function="minmax_linear").outcome is Outcome.VERIFIED


@pytest.mark.parametrize("fn_name", ["min", "max"])
def test_percentile_complexity_multi_arg_minmax_str(fn_name: str) -> None:
    src = f"""
from guarantees import O, input_dist, percentile_complexity
from guarantees.distributions import DiscreteUniform

@input_dist(n=DiscreteUniform(3, 6))
@percentile_complexity(0.95, O("1"))
def minmax_str_tight(n: int) -> str:
    xs = "a" * n
    ys = "a" * n
    return {fn_name}(xs, ys)

@input_dist(n=DiscreteUniform(3, 6))
@percentile_complexity(0.95, O("n"))
def minmax_str_linear(n: int) -> str:
    xs = "a" * n
    ys = "a" * n
    return {fn_name}(xs, ys)
"""
    report = analyze_source(src)
    assert find_check(report, "percentile_complexity", function="minmax_str_tight").outcome is not Outcome.VERIFIED
    assert find_check(report, "percentile_complexity", function="minmax_str_linear").outcome is Outcome.VERIFIED


@pytest.mark.parametrize("fn_name", ["min", "max"])
def test_percentile_complexity_multi_arg_minmax_nested_list_inconclusive(fn_name: str) -> None:
    src = f"""
from guarantees import O, input_dist, percentile_complexity
from guarantees.distributions import DiscreteUniform, ListDist

@input_dist(
    xs=ListDist(ListDist(DiscreteUniform(0, 1), DiscreteUniform(2, 2)), DiscreteUniform(2, 2)),
    ys=ListDist(ListDist(DiscreteUniform(0, 1), DiscreteUniform(2, 2)), DiscreteUniform(2, 2)),
)
@percentile_complexity(0.95, O("n"))
def minmax_nested(xs: list[list[int]], ys: list[list[int]]) -> list[list[int]]:
    return {fn_name}(xs, ys)
"""
    res = find_check(analyze_source(src), "percentile_complexity", function="minmax_nested")
    assert res.outcome is Outcome.INCONCLUSIVE


def test_interpreter_multi_arg_minmax_rejects_nested_list_directly() -> None:
    src = """
def f(xs: list[list[int]], ys: list[list[int]]) -> list[list[int]]:
    return min(xs, ys)
"""
    with pytest.raises(InterpreterUnsupportedError):
        _run_fn(src, "f", {"xs": [[1, 2], [3, 4]], "ys": [[1, 2], [3, 5]]}, track_bigo=True)


def test_interpreter_sum_sequence_no_double_concatenation() -> None:
    class TrackedList(list):
        pass

    class CountingChunk:
        def __init__(self, data: list[int]) -> None:
            self.data = data
            self.radd_calls = 0

        def __len__(self) -> int:
            return len(self.data)

        def __radd__(self, other: list[int]) -> list[int]:
            self.radd_calls += 1
            return other + self.data

    src = """
def f(items, start):
    return sum(items, start)
"""
    res_sub = _run_fn(
        src,
        "f",
        {"items": [TrackedList([1, 2]), TrackedList([3])], "start": TrackedList([0])},
        track_bigo=False,
    )
    assert res_sub.result == [0, 1, 2, 3]

    chunk = CountingChunk([10, 20])
    res_radd = _run_fn(src, "f", {"items": [chunk], "start": [0]}, track_bigo=False)
    assert res_radd.result == [0, 10, 20]
    assert chunk.radd_calls == 1
