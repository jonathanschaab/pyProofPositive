"""Tests for for-loop iterable yield checks, Tier-1a slice/loop invalidation, and class-body mutexes."""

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
# Effects backend: for-loop iterable awaits do not yield per cycle
# ---------------------------------------------------------------------------


def test_non_blocking_for_loop_iterable_await_does_not_yield_per_cycle() -> None:
    src = """
import asyncio
from guarantees import non_blocking

@non_blocking
async def coro() -> int:
    await asyncio.sleep(0)
    return 1

@non_blocking
async def sum_gathered() -> int:
    total = 0
    for x in await asyncio.gather(coro()):
        total += x
    return total
"""
    report = analyze_source(src)
    res = find_check(report, "non_blocking", function="sum_gathered")
    assert res.outcome is not Outcome.VERIFIED
    assert res.reason_code is ReasonCode.UNBOUNDED_CPU_LOOP


def test_non_blocking_for_loop_body_yielding_await_verifies() -> None:
    src = """
import asyncio
from guarantees import non_blocking

@non_blocking
async def yield_each_item(xs: list[int]) -> int:
    total = 0
    for x in xs:
        await asyncio.sleep(0)
        total += x
    return total
"""
    report = analyze_source(src)
    res = find_check(report, "non_blocking", function="yield_each_item")
    assert res.outcome is Outcome.VERIFIED


def test_non_blocking_while_condition_yielding_await_verifies() -> None:
    src = """
import asyncio
from guarantees import non_blocking

@non_blocking
async def check() -> bool:
    await asyncio.sleep(0)
    return False

@non_blocking
async def poll_until_done() -> None:
    while await check():
        pass
"""
    report = analyze_source(src)
    res = find_check(report, "non_blocking", function="poll_until_done")
    assert res.outcome is Outcome.VERIFIED


# ---------------------------------------------------------------------------
# Probabilistic backend: slice assignments and non-Assign loop modifications
# ---------------------------------------------------------------------------


def _may_raise(src: str) -> bool:
    mod = parse_source(src)
    fn = mod.functions[0]
    assert mod.scope is not None
    cg = CallGraph.build([mod])
    cfg = lower_to_ssa(fn, mod)
    fn_sid = mod.scope.get_scope(fn.node).node_id
    return _stmts_may_raise_at_runtime(fn.node.body, mod, fn_sid, cg, StubRegistry(), cfg)


@pytest.mark.parametrize(
    ("param_decl", "stmt"),
    [
        ("s: str", 's[0:1] = "a"'),
        ("xs: list[int]", "xs[0:1] = 1"),
        ("xs: list[int]", 'xs[0:1] = ["bad"]'),
    ],
)
def test_tier1a_slice_assignment_may_raise(param_decl: str, stmt: str) -> None:
    src = f"""
def target({param_decl}) -> None:
    {stmt}
"""
    assert _may_raise(src) is True


@pytest.mark.parametrize(
    ("param_decl", "stmt"),
    [
        ("s: str", 's[0:1] = "a"'),
        ("xs: list[int]", "xs[0:1] = 1"),
        ("xs: list[int]", 'xs[0:1] = ["bad"]'),
    ],
)
def test_percentile_complexity_rejects_slice_assignment(param_decl: str, stmt: str) -> None:
    src = f"""
from guarantees import input_dist, percentile_complexity
from guarantees.complexity import O
from guarantees.distributions import Uniform

@input_dist(p=Uniform(0.0, 1.0))
@percentile_complexity(0.9, O("1"))
def bad_slice_assign(p: float, {param_decl}) -> int:
    if p < 0.95:
        {stmt}
    return 0
"""
    report = analyze_source(src)
    res = find_check(report, "percentile_complexity", function="bad_slice_assign")
    assert res.outcome is not Outcome.VERIFIED
    assert res.proof_basis is not ProofBasis.EXACT_SYMBOLIC_PROBABILITY


@pytest.mark.parametrize(
    "body",
    [
        """
    for i in range(n):
        if i == 0:
            (n := "bad")
        x = n + 1
""",
        """
    for i in range(n):
        del n
        x = n + 1
""",
        """
    for i in range(n):
        for n in range(2):
            pass
        x = n + 1
""",
    ],
)
def test_tier1a_for_loop_non_assign_mod_invalidates_type(body: str) -> None:
    src = f"""
def target(n: int) -> None:
{body}
"""
    assert _may_raise(src) is True


def test_tier1a_for_loop_unchanged_bound_and_read_is_total() -> None:
    src = """
def target(n: int, xs: list[int]) -> object:
    y = xs[0:1]
    for i in range(n):
        y = xs[0:1]
    return y
"""
    assert _may_raise(src) is False


# ---------------------------------------------------------------------------
# Concurrency backend: class-body Lock() / RLock() as shared class mutexes
# ---------------------------------------------------------------------------


def test_class_body_lock_self_and_other_reports_self_deadlock() -> None:
    src = """
from __future__ import annotations
import threading
from guarantees import thread_safe

class C:
    lock: threading.Lock = threading.Lock()
    count: int = 0

    @thread_safe
    def nested_acquire(self, other: C) -> None:
        with self.lock:
            with other.lock:
                C.count += 1
"""
    report = analyze_source(src)
    res = find_check(report, "thread_safe", function="C.nested_acquire")
    assert res.outcome is Outcome.REFUTED
    assert res.reason_code is ReasonCode.SELF_DEADLOCK


def test_class_body_lock_synchronizes_shared_class_state_across_self_and_cls() -> None:
    src = """
import threading
from guarantees import thread_safe

class C:
    lock: threading.Lock = threading.Lock()
    count: int = 0

    @thread_safe
    def inc_via_self(self) -> None:
        with self.lock:
            C.count += 1

    @thread_safe
    def inc_via_cls(self) -> None:
        with C.lock:
            C.count += 1
"""
    report = analyze_source(src)
    res_self = find_check(report, "thread_safe", function="C.inc_via_self")
    res_cls = find_check(report, "thread_safe", function="C.inc_via_cls")
    assert res_self.outcome is Outcome.VERIFIED
    assert res_cls.outcome is Outcome.VERIFIED


def test_instance_init_lock_self_and_other_reports_lock_order_cycle() -> None:
    src = """
from __future__ import annotations
import threading
from guarantees import thread_safe

class D:
    lock: threading.Lock

    def __init__(self) -> None:
        self.lock = threading.Lock()

    @thread_safe
    def nested_acquire(self, other: D) -> None:
        with self.lock:
            with other.lock:
                pass
"""
    report = analyze_source(src)
    res = find_check(report, "thread_safe", function="D.nested_acquire")
    assert res.outcome is Outcome.REFUTED
    assert res.reason_code is ReasonCode.LOCK_ORDER_CYCLE
