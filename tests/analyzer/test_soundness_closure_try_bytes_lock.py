"""Regression tests for annotation callee closure, gatekeeper checks, try matching, bytes concat, and negated acquire."""

from __future__ import annotations

import textwrap

import pytest

from guarantees.analyzer.backends.ir_interpreter import (
    StepLimitExceededError,
    run_safe_sample,
)
from guarantees.analyzer.callgraph import CallGraph
from guarantees.analyzer.config import AnalyzerConfig
from guarantees.analyzer.engine import analyze_source
from guarantees.analyzer.parser import parse_source
from guarantees.analyzer.results import Outcome, ProofBasis, ReasonCode
from guarantees.analyzer.stubs import StubRegistry
from guarantees.complexity import BigO
from tests.conftest import find_check


# ---------------------------------------------------------------------------
# Engine callee closure & Stage 2 gatekeeper checks on annotations
# ---------------------------------------------------------------------------


def test_max_memory_lambda_refuted_callee_downgrades_caller_full_and_filtered() -> None:
    src = """
from guarantees import max_memory, no_raise, returns

@no_raise
@returns(type=int, ge=2048)
def bad_bound(n: int) -> int:
    return 0

@max_memory(bytes=lambda n: bad_bound(n))
def caller(n: int) -> int:
    return n + 1
"""
    full_rep = analyze_source(src)
    assert find_check(full_rep, "returns", function="bad_bound").outcome is Outcome.REFUTED
    r_full = find_check(full_rep, "max_memory", function="caller")
    assert r_full.outcome is Outcome.INCONCLUSIVE
    assert r_full.proof_basis is ProofBasis.UNPROVEN_SUBSET
    assert r_full.reason_code is ReasonCode.UNVERIFIED_CALLEE_CONTRACT
    assert any("bad_bound" in h.message and "@returns" in h.message for h in r_full.hints)

    filtered_rep = analyze_source(src, config=AnalyzerConfig(only_functions=frozenset({"caller"})))
    r_filtered = find_check(filtered_rep, "max_memory", function="caller")
    assert r_filtered.outcome is Outcome.INCONCLUSIVE
    assert r_filtered.proof_basis is ProofBasis.UNPROVEN_SUBSET
    assert r_filtered.reason_code is ReasonCode.UNVERIFIED_CALLEE_CONTRACT
    assert any("bad_bound" in h.message and "@returns" in h.message for h in r_filtered.hints)


def test_loop_invariant_refuted_callee_downgrades_caller() -> None:
    src = """
from guarantees import ensures, no_raise, requires

@no_raise
@ensures(lambda i, result: result >= 1)
def bad_inv(i: int) -> int:
    return 0

@requires(lambda n: n >= 0)
@no_raise
def caller(n: int) -> int:
    i = 0
    while i < n:  # invariant: bad_inv(i) >= 0
        i += 1
    return i
"""
    rep = analyze_source(src)
    assert find_check(rep, "ensures", function="bad_inv").outcome is Outcome.REFUTED
    r_caller = find_check(rep, "no_raise", function="caller")
    assert r_caller.outcome is Outcome.INCONCLUSIVE
    assert r_caller.proof_basis is ProofBasis.UNPROVEN_SUBSET
    assert r_caller.reason_code is ReasonCode.UNVERIFIED_CALLEE_CONTRACT
    assert any("bad_inv" in h.message and "@ensures" in h.message for h in r_caller.hints)


@pytest.mark.parametrize(
    ("src", "fn_name", "guarantee"),
    [
        (
            """
from guarantees import no_raise, requires

@requires(lambda n: n >= 0)
@no_raise
def loop_eval_inv(n: int) -> int:
    i = 0
    while i < n:  # invariant: eval("i >= 0")
        i += 1
    return i
""",
            "loop_eval_inv",
            "no_raise",
        ),
        (
            """
from guarantees import max_memory

@max_memory(bytes=lambda n: eval("n"))
def mem_eval_lambda(n: int) -> int:
    return n
""",
            "mem_eval_lambda",
            "max_memory",
        ),
        (
            """
from guarantees import requires, terminates

@requires(lambda n: n >= 0)
@terminates
def dec_eval_rank(n: int) -> int:
    # decreases: eval("n")
    if n <= 0:
        return 0
    return dec_eval_rank(n - 1)
""",
            "dec_eval_rank",
            "terminates",
        ),
    ],
)
def test_gatekeeper_rejects_dynamic_exec_in_annotations(
    src: str, fn_name: str, guarantee: str
) -> None:
    rep = analyze_source(src)
    res = find_check(rep, guarantee, function=fn_name)
    assert res.outcome is Outcome.INCONCLUSIVE
    assert res.proof_basis is ProofBasis.GATEKEEPER_REJECTED
    assert res.reason_code is ReasonCode.DYNAMIC_EXEC
    assert any(h.code is ReasonCode.DYNAMIC_EXEC for h in res.hints)


# ---------------------------------------------------------------------------
# SMT try/except with ambiguous earlier handler before matching later handler
# ---------------------------------------------------------------------------


def test_ambiguous_earlier_except_handler_before_match_is_inconclusive() -> None:
    src = """
from external_errors import UnknownExc
from guarantees import no_raise

@no_raise
def div_guarded(x: int) -> int:
    try:
        return 1 // x
    except UnknownExc:
        return 1
    except ZeroDivisionError:
        return 0
"""
    rep = analyze_source(src)
    res = find_check(rep, "no_raise", function="div_guarded")
    assert res.outcome is Outcome.INCONCLUSIVE
    assert any(h.code is ReasonCode.UNSUPPORTED_CONSTRUCT for h in res.hints)


# ---------------------------------------------------------------------------
# Interpreter mixed bytes + bytearray metering and BigO tracking
# ---------------------------------------------------------------------------


def _run_interp(src: str, fn_name: str, inputs: dict[str, object], *, max_steps: int = 5000):
    mod = parse_source(textwrap.dedent(src), filename="<test>")
    cg = CallGraph.build([mod])
    fn = next(f for f in mod.functions if f.name == fn_name)
    size_map = {k: k for k in inputs}
    return run_safe_sample(fn, mod, inputs, size_map, cg, StubRegistry(), max_steps=max_steps)


@pytest.mark.parametrize(
    ("expr", "a_val", "b_val"),
    [
        ("a + b", b"abcde", bytearray(b"fghij")),
        ("a + b", bytearray(b"abcde"), b"fghij"),
    ],
)
def test_interpreter_mixed_bytes_bytearray_concat_meters_and_tracks_bigo(
    expr: str, a_val: bytes | bytearray, b_val: bytes | bytearray
) -> None:
    src = f"""
def concat(a: bytes | bytearray, b: bytes | bytearray) -> bytes | bytearray:
    return {expr}
"""
    mod = parse_source(textwrap.dedent(src), filename="<test>")
    cg = CallGraph.build([mod])
    fn = next(f for f in mod.functions if f.name == "concat")
    size_map = {"a": "n", "b": "m"}
    trace = run_safe_sample(
        fn, mod, {"a": a_val, "b": b_val}, size_map, cg, StubRegistry(), max_steps=5000
    )
    assert trace.result == a_val + b_val
    assert trace.ticks >= len(a_val) + len(b_val)
    assert trace.executed_complexity == BigO.parse("n + m")

    with pytest.raises(StepLimitExceededError):
        run_safe_sample(
            fn, mod, {"a": a_val, "b": b_val}, size_map, cg, StubRegistry(), max_steps=5
        )


def test_interpreter_bytearray_iadd_bytes_meters_and_tracks_bigo() -> None:
    src = """
def append_bytes(a: bytearray, b: bytes) -> bytearray:
    a += b
    return a
"""
    a_val = bytearray(b"abc")
    b_val = b"defgh"
    trace = _run_interp(src, "append_bytes", {"a": bytearray(a_val), "b": b_val})
    assert trace.result == bytearray(b"abcdefgh")
    assert trace.ticks >= len(b_val)
    assert trace.executed_complexity == BigO.parse("b")


def test_interpreter_bytearray_iadd_list_preserves_type_error() -> None:
    src = """
def append_list(a: bytearray, b: list[int]) -> bytearray:
    a += b
    return a
"""
    trace = _run_interp(src, "append_list", {"a": bytearray(b"abc"), "b": [1, 2]})
    assert trace.raised == "TypeError"


# ---------------------------------------------------------------------------
# Concurrency negated non-blocking lock.acquire(blocking=False)
# ---------------------------------------------------------------------------


def test_thread_safe_negated_nonblocking_acquire_with_release_verified() -> None:
    src = """
import threading
from guarantees import thread_safe

LOCK: threading.Lock = threading.Lock()
GLOBAL_COUNTER: int = 0

@thread_safe(locks=("LOCK",))
def try_inc() -> int:
    global GLOBAL_COUNTER
    if not LOCK.acquire(blocking=False):
        return 0
    try:
        GLOBAL_COUNTER += 1
        return GLOBAL_COUNTER
    finally:
        LOCK.release()
"""
    rep = analyze_source(src)
    res = find_check(rep, "thread_safe", function="try_inc")
    assert res.outcome is Outcome.VERIFIED


def test_thread_safe_negated_nonblocking_acquire_missing_release_refuted() -> None:
    src = """
import threading
from guarantees import thread_safe

LOCK: threading.Lock = threading.Lock()
GLOBAL_COUNTER: int = 0

@thread_safe(locks=("LOCK",))
def try_inc_leak() -> int:
    global GLOBAL_COUNTER
    if not LOCK.acquire(blocking=False):
        return 0
    GLOBAL_COUNTER += 1
    return GLOBAL_COUNTER
"""
    rep = analyze_source(src)
    res = find_check(rep, "thread_safe", function="try_inc_leak")
    assert res.outcome is Outcome.REFUTED
    assert res.reason_code is ReasonCode.UNMATCHED_LOCK
