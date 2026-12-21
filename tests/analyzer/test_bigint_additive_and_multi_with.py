"""Tests for additive bigint growth tracking in loops and multi-item `with` CFG unwinding."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from guarantees.analyzer import AnalyzerConfig, Outcome, ReasonCode, analyze_source
from guarantees.analyzer.ir import WithEnterInstr, WithExitInstr
from guarantees.analyzer.lowering import lower_to_ssa
from guarantees.analyzer.parser import parse_source
from tests.conftest import find_check

# ---------------------------------------------------------------------------
# Additive / constant / non-cyclic term bit-width tracking in loop cycles
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("sig", "body"),
    [
        (
            "",
            """\
    x = 0
    for _ in range(100):
        x = (x + 2) ** 2
    return x""",
        ),
        (
            "",
            """\
    x = 0
    for _ in range(10):
        x = x * 2 + (1 << 58)
    return x""",
        ),
        (
            "c: int",
            """\
    x = 0
    for _ in range(100):
        x = (x + c) ** 2
    return x""",
        ),
        (
            "",
            """\
    x = 0
    for _ in range(100):
        x = (~x) ** 2
    return x""",
        ),
    ],
    ids=[
        "zero_init_plus_const_squared",
        "zero_init_mul_plus_large_shift",
        "zero_init_plus_param_squared",
        "zero_init_invert_squared",
    ],
)
def test_max_memory_additive_loop_growth_inconclusive(sig: str, body: str) -> None:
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


def test_max_memory_zero_init_loop_var_additive_term_inconclusive() -> None:
    src = """
from guarantees import max_memory

@max_memory(bytes=512)
def grow_with_index() -> int:
    x = 0
    for i in range(100):
        x = (x + i) ** 2
    return x
"""
    report = analyze_source(src)
    res = find_check(report, "max_memory", function="grow_with_index")
    assert res.outcome is Outcome.INCONCLUSIVE
    assert any(h.code is ReasonCode.BIGINT_GROWTH_UNBOUNDED for h in res.hints)


def test_max_memory_reassigned_non_cyclic_additive_var_inconclusive() -> None:
    src = """
from guarantees import max_memory

@max_memory(bytes=512)
def grow_reassigned_term() -> int:
    a = 1
    x = 0
    for i in range(100):
        a = i + 1000
        x = (x + a) ** 2
    return x
"""
    report = analyze_source(src)
    res = find_check(report, "max_memory", function="grow_reassigned_term")
    assert res.outcome is Outcome.INCONCLUSIVE
    assert any(h.code is ReasonCode.BIGINT_GROWTH_UNBOUNDED for h in res.hints)


@pytest.mark.parametrize(
    "body",
    [
        """\
    x = 0
    for _ in range(100):
        x = x ** 2
    return x""",
        """\
    x = 0
    for _ in range(10):
        x = x * 2 + 1
    return x""",
        """\
    x = 0
    for _ in range(2):
        x = (x + 2) ** 2
    return x""",
    ],
    ids=[
        "zero_init_pure_square",
        "zero_init_bounded_mul_plus_one",
        "zero_init_two_iter_plus_two_squared",
    ],
)
def test_max_memory_bounded_loop_bigint_verified(body: str) -> None:
    src = f"""
from guarantees import max_memory

@max_memory(bytes=512)
def bounded() -> int:
{body}
"""
    report = analyze_source(src)
    res = find_check(report, "max_memory", function="bounded")
    assert res.outcome is Outcome.VERIFIED


# ---------------------------------------------------------------------------
# Multi-item `with` CFG block splitting and exceptional unwinding
# ---------------------------------------------------------------------------


def test_lowering_multi_item_with_splits_enter_blocks_with_unwind_edge() -> None:
    src = """
def f(a: object, b: object) -> None:
    with a, b:
        pass
"""
    mod = parse_source(src)
    assert mod.diagnostics == (), mod.diagnostics
    cfg = lower_to_ssa(mod.functions_by_qualname["f"], mod)

    enter_blocks: dict[str, int] = {}
    exc_exit_blocks: dict[int, int] = {}
    enter_with_ids: dict[str, int] = {}
    for bb in cfg.blocks.values():
        for instr in bb.instrs:
            if isinstance(instr, WithEnterInstr) and isinstance(instr.context_expr, ast.Name):
                enter_blocks[instr.context_expr.id] = bb.id
                enter_with_ids[instr.context_expr.id] = instr.with_id
            elif isinstance(instr, WithExitInstr) and instr.is_exceptional:
                exc_exit_blocks[instr.with_id] = bb.id

    assert set(enter_blocks) == {"a", "b"}
    assert enter_blocks["a"] != enter_blocks["b"]

    b_bb = cfg.blocks[enter_blocks["b"]]
    a_exc_bb_id = exc_exit_blocks[enter_with_ids["a"]]
    assert a_exc_bb_id in b_bb.exception_succs


def test_thread_safe_multi_item_with_locks_verified() -> None:
    src = """
import threading
from guarantees import thread_safe

LOCK_A: threading.Lock = threading.Lock()
LOCK_B: threading.Lock = threading.Lock()
SHARED: int = 0

@thread_safe
def update() -> None:
    global SHARED
    with LOCK_A, LOCK_B:
        SHARED += 1
"""
    report = analyze_source(src)
    res = find_check(report, "thread_safe", function="update")
    assert res.outcome is Outcome.VERIFIED


def test_thread_safe_multi_item_with_raising_second_context_no_unmatched_lock(
    tmp_path: Path,
) -> None:
    stub = tmp_path / "contextlib.guarantees.pyi"
    stub.write_text(
        """\
from guarantees import no_raise, pure

@pure
@no_raise(allowed=(ValueError,))
def nullcontext(enter_result: object = None) -> object: ...
""",
        encoding="utf-8",
    )
    src = """
import contextlib
import threading
from guarantees import thread_safe

LOCK_A: threading.Lock = threading.Lock()
SHARED: int = 0

@thread_safe
def update() -> None:
    global SHARED
    with LOCK_A, contextlib.nullcontext():
        SHARED += 1
"""
    report = analyze_source(src, config=AnalyzerConfig(stub_paths=(tmp_path,)))
    assert not report.warnings
    res = find_check(report, "thread_safe", function="update")
    # The exception from the second context manager unwinds through LOCK_A's exit block
    # (no UNMATCHED_LOCK); concurrency still flags non-lock context managers as DYNAMIC_LOCK.
    assert res.outcome is Outcome.INCONCLUSIVE
    assert res.reason_code is ReasonCode.DYNAMIC_LOCK
    assert not any(h.code is ReasonCode.UNMATCHED_LOCK for h in res.hints)


def test_thread_safe_multi_item_with_caught_exception_unsynchronized_write_refuted(
    tmp_path: Path,
) -> None:
    stub = tmp_path / "contextlib.guarantees.pyi"
    stub.write_text(
        """\
from guarantees import no_raise, pure

@pure
@no_raise(allowed=(ValueError,))
def nullcontext(enter_result: object = None) -> object: ...
""",
        encoding="utf-8",
    )
    src = """
import contextlib
import threading
from guarantees import thread_safe

LOCK_A: threading.Lock = threading.Lock()
SHARED: int = 0

@thread_safe
def update() -> None:
    global SHARED
    try:
        with LOCK_A, contextlib.nullcontext():
            pass
    except ValueError:
        SHARED += 1
"""
    report = analyze_source(src, config=AnalyzerConfig(stub_paths=(tmp_path,)))
    assert not report.warnings
    res = find_check(report, "thread_safe", function="update")
    assert res.outcome is Outcome.REFUTED
    assert res.reason_code is ReasonCode.UNSYNCHRONIZED_STATE
