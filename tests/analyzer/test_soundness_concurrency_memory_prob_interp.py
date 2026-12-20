"""Soundness and precision tests for probabilistic, concurrency, interpreter, memory, and effects backends."""

from __future__ import annotations

import pytest

from guarantees.analyzer import AnalyzerConfig, Outcome, ProofBasis, ReasonCode, analyze_source
from guarantees.analyzer.backends import resources as resources_mod
from guarantees.analyzer.backends.ir_interpreter import run_safe_sample
from guarantees.analyzer.callgraph import CallGraph
from guarantees.analyzer.parser import parse_source
from guarantees.analyzer.stubs import StubRegistry
from tests.conftest import find_check


# ---------------------------------------------------------------------------
# 1. Tier 1a exact Uniform operand-type verification
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("dist", "sig", "body"),
    [
        ("p=Uniform(0.0, 1.0)", "p: float", "return len(p)"),
        (
            "p=Uniform(0.0, 1.0), s=Categorical({'a': 1.0})",
            "p: float, s: str",
            "return abs(s)",
        ),
        (
            "p=Uniform(0.0, 1.0), xs=Categorical({('a',): 1.0})",
            "p: float, xs: list[str]",
            "return sum(xs)",
        ),
        (
            "p=Uniform(0.0, 1.0), xs=Categorical({None: 1.0})",
            "p: float, xs: list[int] | None",
            "return len(xs)",
        ),
        ("p=Uniform(0.0, 1.0)", "p: float", "return list(range(p))"),
        ("p=Uniform(0.0, 1.0)", "p: float", "return min(p, 'a')"),
        ("p=Uniform(0.0, 1.0)", "p: float", "return max(p, 'a')"),
        ("p=Uniform(0.0, 1.0)", "p: float", "return sorted([1, 'a'])"),
        ("p=Uniform(0.0, 1.0)", "p: float", "return dict(p)"),
    ],
)
def test_exact_uniform_rejects_ill_typed_total_builtins(
    dist: str, sig: str, body: str
) -> None:
    src = f"""
from guarantees import input_dist, percentile_complexity
from guarantees.complexity import O
from guarantees.distributions import Categorical, Uniform

@input_dist({dist})
@percentile_complexity(0.95, O("1"))
def f({sig}) -> object:
    if p < 0.5:
        {body}
    return 0
"""
    report = analyze_source(src)
    res = find_check(report, "percentile_complexity", function="f")
    assert res.outcome is not Outcome.VERIFIED
    assert res.proof_basis is not ProofBasis.EXACT_SYMBOLIC_PROBABILITY
    assert "input distribution" not in res.message.lower()


def test_exact_uniform_accepts_well_typed_total_builtins() -> None:
    src = """
from guarantees import input_dist, percentile_complexity
from guarantees.complexity import O
from guarantees.distributions import DiscreteUniform, ListDist, Uniform

@input_dist(p=Uniform(0.0, 1.0), xs=ListDist(DiscreteUniform(0, 3), DiscreteUniform(0, 5)))
@percentile_complexity(0.90, O("1"))
def check_len(p: float, xs: list[int]) -> int:
    if p < 0.5:
        return len(xs)
    return 0

@input_dist(p=Uniform(0.0, 1.0))
@percentile_complexity(0.90, O("1"))
def check_bool(p: float) -> bool:
    if p < 0.5:
        return bool(p)
    return False

@input_dist(p=Uniform(0.0, 1.0))
@percentile_complexity(0.90, O("1"))
def check_abs(p: float) -> float:
    if p < 0.5:
        return abs(p)
    return 0.0

@input_dist(p=Uniform(0.0, 1.0), n=DiscreteUniform(0, 5))
@percentile_complexity(0.90, O("1"))
def check_range(p: float, n: int) -> int:
    if p < 0.5:
        _ = range(n)
        return 0
    return 0
"""
    report = analyze_source(src)
    for fn_name in ("check_len", "check_bool", "check_abs", "check_range"):
        res = find_check(report, "percentile_complexity", function=fn_name)
        assert res.outcome is Outcome.VERIFIED
        assert res.proof_basis is ProofBasis.EXACT_SYMBOLIC_PROBABILITY


# ---------------------------------------------------------------------------
# 2. @thread_safe integer shift/pow exception routing & non-blocking acquire
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "stmt",
    [
        "y = 1 << x",
        "y = 1 >> x",
        "y = 0 ** x",
        "y <<= x",
        "y **= x",
        "y >>= x",
    ],
)
def test_thread_safe_detects_lock_leak_on_raising_shift_and_pow(stmt: str) -> None:
    src = f"""
import threading
from guarantees import thread_safe

_lock: threading.Lock = threading.Lock()
_state = 0

@thread_safe
def update(x: int) -> int:
    global _state
    _lock.acquire()
    y = 2
    {stmt}
    _state = y
    out = _state
    _lock.release()
    return out
"""
    report = analyze_source(src)
    res = find_check(report, "thread_safe", function="update")
    assert res.outcome is Outcome.REFUTED
    assert res.reason_code is ReasonCode.UNMATCHED_LOCK


@pytest.mark.parametrize(
    "stmt",
    [
        "y = 1 << 3",
        "y = 8 >> 1",
        "y = x ** 2",
        "y <<= 3",
        "y >>= 1",
        "y **= 2",
    ],
)
def test_thread_safe_allows_safe_constant_shift_and_pow(stmt: str) -> None:
    src = f"""
import threading
from guarantees import thread_safe

_lock: threading.Lock = threading.Lock()
_state = 0

@thread_safe
def update(x: int) -> int:
    global _state
    _lock.acquire()
    y = 2
    {stmt}
    _state = y
    out = _state
    _lock.release()
    return out
"""
    report = analyze_source(src)
    res = find_check(report, "thread_safe", function="update")
    assert res.outcome is Outcome.VERIFIED


def test_thread_safe_nonblocking_acquire_does_not_report_self_deadlock() -> None:
    src = """
import threading
from guarantees import thread_safe

_lock: threading.Lock = threading.Lock()
_state = 0

@thread_safe
def try_reacquire() -> None:
    global _state
    with _lock:
        if _lock.acquire(blocking=False):
            try:
                _state += 1
            finally:
                _lock.release()
"""
    report = analyze_source(src)
    res = find_check(report, "thread_safe", function="try_reacquire")
    assert res.reason_code is not ReasonCode.SELF_DEADLOCK


def test_thread_safe_blocking_acquire_while_held_reports_self_deadlock() -> None:
    src = """
import threading
from guarantees import thread_safe

_lock: threading.Lock = threading.Lock()
_state = 0

@thread_safe
def blocking_reacquire() -> None:
    global _state
    with _lock:
        _lock.acquire()
        try:
            _state += 1
        finally:
            _lock.release()
"""
    report = analyze_source(src)
    res = find_check(report, "thread_safe", function="blocking_reacquire")
    assert res.outcome is Outcome.REFUTED
    assert res.reason_code is ReasonCode.SELF_DEADLOCK


def test_thread_safe_subscript_augassign_combines_op_and_index_exceptions() -> None:
    src = """
import threading
from guarantees import thread_safe

_lock: threading.Lock = threading.Lock()
_items: list[int] = [1]

@thread_safe
def shift_item(i: int, x: int) -> None:
    _lock.acquire()
    _items[i] <<= x
    _lock.release()
"""
    report = analyze_source(src)
    res = find_check(report, "thread_safe", function="shift_item")
    assert res.outcome is Outcome.REFUTED
    assert res.reason_code is ReasonCode.UNMATCHED_LOCK


# ---------------------------------------------------------------------------
# 3. Nested try/except active_exc_stack preservation in ir_interpreter
# ---------------------------------------------------------------------------


def test_ir_interpreter_preserves_outer_exception_after_nested_try() -> None:
    src = """
def f(x: int) -> int:
    try:
        return 1 // x
    except ZeroDivisionError:
        try:
            y = 1
        except ValueError:
            y = 0
        raise
"""
    mod = parse_source(src)
    cg = CallGraph.build([mod])
    fn = mod.functions[0]
    trace = run_safe_sample(fn, mod, {"x": 0}, {}, cg, StubRegistry())
    assert trace.raised == "ZeroDivisionError"


def test_ir_interpreter_pops_handled_inner_exception_before_outer_reraise() -> None:
    src = """
def f(x: int) -> int:
    try:
        return 1 // x
    except ZeroDivisionError:
        try:
            raise ValueError("inner")
        except ValueError:
            pass
        raise
"""
    mod = parse_source(src)
    cg = CallGraph.build([mod])
    fn = mod.functions[0]
    trace = run_safe_sample(fn, mod, {"x": 0}, {}, cg, StubRegistry())
    assert trace.raised == "ZeroDivisionError"


# ---------------------------------------------------------------------------
# 4. @max_memory lower bounds for dict, set, and dict comprehension
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("budget", "expr"),
    [
        (320, "{1: 2}"),
        (400, "{1, 2, 3, 4}"),
        (320, "{i: i for i in range(1)}"),
    ],
)
def test_max_memory_tight_valid_budget_not_falsely_refuted(budget: int, expr: str) -> None:
    src = f"""
from guarantees import max_memory

@max_memory(bytes={budget})
def build() -> object:
    return {expr}
"""
    report = analyze_source(src)
    res = find_check(report, "max_memory", function="build")
    assert res.outcome is not Outcome.REFUTED


@pytest.mark.parametrize(
    ("budget", "expr"),
    [
        (100, "{1: 2}"),
        (100, "{1, 2, 3, 4}"),
        (100, "{i: i for i in range(1)}"),
    ],
)
def test_max_memory_tiny_budget_still_refuted(budget: int, expr: str) -> None:
    src = f"""
from guarantees import max_memory

@max_memory(bytes={budget})
def build() -> object:
    return {expr}
"""
    report = analyze_source(src)
    res = find_check(report, "max_memory", function="build")
    assert res.outcome is Outcome.REFUTED


# ---------------------------------------------------------------------------
# 5. Gating Z3 termination checks inside compute_effect_summaries
# ---------------------------------------------------------------------------


def test_effect_summaries_skip_termination_check_without_non_blocking(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    called = False

    def _spy(*args: object, **kwargs: object) -> object:
        nonlocal called
        called = True
        raise AssertionError("check_terminates should not be called")

    monkeypatch.setattr(resources_mod, "check_terminates", _spy)
    src = """
from guarantees import pure

@pure
def sum_down(n: int) -> int:
    total = 0
    while n > 0:  # decreases: n
        total += n
        n -= 1
    return total
"""
    report = analyze_source(src)
    res = find_check(report, "pure", function="sum_down")
    assert res.outcome is Outcome.VERIFIED
    assert not called


def test_effect_summaries_skip_termination_check_when_only_pure_requested(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    called = False

    def _spy(*args: object, **kwargs: object) -> object:
        nonlocal called
        called = True
        raise AssertionError("check_terminates should not be called")

    monkeypatch.setattr(resources_mod, "check_terminates", _spy)
    src = """
from guarantees import non_blocking, pure

@pure
@non_blocking
async def work(n: int) -> int:
    total = 0
    while n > 0:  # decreases: n
        total += n
        n -= 1
    return total
"""
    cfg = AnalyzerConfig(only_guarantees=frozenset({"pure"}))
    report = analyze_source(src, config=cfg)
    res = find_check(report, "pure", function="work")
    assert res.outcome is Outcome.VERIFIED
    assert not called


def test_effect_summaries_run_termination_check_for_non_blocking_decreases_loop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_check = resources_mod.check_terminates
    calls: list[str] = []

    def _spy(*args: object, **kwargs: object) -> object:
        fn = args[0]
        calls.append(getattr(fn, "name", ""))
        return real_check(*args, **kwargs)

    monkeypatch.setattr(resources_mod, "check_terminates", _spy)
    src = """
from guarantees import non_blocking

@non_blocking
async def work(n: int) -> int:
    total = 0
    while n > 0:  # decreases: n
        total += n
        n -= 1
    return total
"""
    report = analyze_source(src)
    res = find_check(report, "non_blocking", function="work")
    assert res.outcome is Outcome.VERIFIED
    assert calls == ["work"]
