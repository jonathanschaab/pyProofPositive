"""Tests for concurrency synthetic-temp tracking, shape constant refinement,
and hoisted for-loop iterable temp consistency."""

from __future__ import annotations

import ast
import re
import textwrap

import pytest

from guarantees.analyzer import Outcome, ReasonCode, analyze_source
from guarantees.analyzer.ir import (
    AssignInstr,
    BranchInstr,
    ForIterStepInstr,
)
from guarantees.analyzer.lowering import lower_to_ssa
from guarantees.analyzer.parser import parse_source
from tests.conftest import find_check

# ---------------------------------------------------------------------------
# 1. Concurrency: user variables named `__ret_*` must not be skipped
# ---------------------------------------------------------------------------


def test_thread_safe_user_var_prefixed_ret_read_unlocked_refuted() -> None:
    src = textwrap.dedent(
        """
        import threading
        from guarantees import thread_safe

        LOCK = threading.Lock()
        SHARED_LIST: list[int] = [1, 2, 3]

        @thread_safe
        def leak_via_ret_prefix() -> int:
            with LOCK:
                __ret_alias = SHARED_LIST
            return len(__ret_alias)
        """
    )
    res = find_check(analyze_source(src), "thread_safe", function="leak_via_ret_prefix")
    assert res.outcome is Outcome.REFUTED
    assert res.reason_code is ReasonCode.UNSYNCHRONIZED_STATE


def test_thread_safe_user_var_prefixed_ret_read_locked_verified() -> None:
    src = textwrap.dedent(
        """
        import threading
        from guarantees import thread_safe

        LOCK = threading.Lock()
        SHARED_LIST: list[int] = [1, 2, 3]

        @thread_safe
        def read_under_lock() -> int:
            with LOCK:
                __ret_alias = SHARED_LIST
                return len(__ret_alias)
        """
    )
    res = find_check(analyze_source(src), "thread_safe", function="read_under_lock")
    assert res.outcome is Outcome.VERIFIED


def test_thread_safe_synthetic_return_temp_under_lock_verified() -> None:
    src = textwrap.dedent(
        """
        import threading
        from guarantees import thread_safe

        LOCK = threading.Lock()
        SHARED_LIST: list[int] = [1, 2, 3]

        @thread_safe
        def return_len_under_lock() -> int:
            with LOCK:
                return len(SHARED_LIST)
        """
    )
    res = find_check(analyze_source(src), "thread_safe", function="return_len_under_lock")
    assert res.outcome is Outcome.VERIFIED


# ---------------------------------------------------------------------------
# 2. Shapes: branch constant refinement restricted to non-tensor int/bool vars
# ---------------------------------------------------------------------------


def test_broadcast_safe_tensor_eq_guard_does_not_refine_to_scalar() -> None:
    src = textwrap.dedent(
        """
        from typing import Annotated, Any
        from guarantees import Shape, broadcast_safe

        @broadcast_safe
        def f(
            x: Annotated[Any, Shape(2)],
            b: Annotated[Any, Shape(3)],
        ) -> Annotated[Any, Shape(3)]:
            if x == 1:
                y = x + 0
                return y + b
            return b
        """
    )
    res = find_check(analyze_source(src), "broadcast_safe", function="f")
    assert res.outcome is Outcome.REFUTED
    assert res.reason_code is ReasonCode.BROADCAST_INCOMPATIBLE


def test_preserves_shape_tensor_shape1_eq_guard_verified() -> None:
    src = textwrap.dedent(
        """
        from typing import Annotated, Any
        from guarantees import Shape, preserves_shape

        @preserves_shape
        def f(x: Annotated[Any, Shape(1)]) -> Annotated[Any, Shape(1)]:
            if x == 1:
                y = x + 0
                return y
            return x
        """
    )
    res = find_check(analyze_source(src), "preserves_shape", function="f")
    assert res.outcome is Outcome.VERIFIED


def test_broadcast_safe_float_eq_guard_not_refined_for_reshape() -> None:
    src = textwrap.dedent(
        """
        from typing import Annotated, Any
        from guarantees import Shape, broadcast_safe

        @broadcast_safe
        def f(
            x: float,
            a: Annotated[Any, Shape(4)],
        ) -> Annotated[Any, Shape(4)]:
            if x == 1:
                return a.reshape((x,))
            return a
        """
    )
    res = find_check(analyze_source(src), "broadcast_safe", function="f")
    assert res.outcome is not Outcome.VERIFIED


def test_broadcast_safe_int_eq_guard_refined_for_reshape_verified() -> None:
    src = textwrap.dedent(
        """
        from typing import Annotated, Any
        from guarantees import Shape, broadcast_safe

        @broadcast_safe
        def f(
            k: int,
            a: Annotated[Any, Shape(4)],
        ) -> Annotated[Any, Shape(4)]:
            if k == 4:
                return a.reshape((k,))
            return a
        """
    )
    res = find_check(analyze_source(src), "broadcast_safe", function="f")
    assert res.outcome is Outcome.VERIFIED


# ---------------------------------------------------------------------------
# 3. Lowering: hoisted for-iterable walrus temp uses fresh counter & agrees
# ---------------------------------------------------------------------------


def test_for_walrus_hoisted_temp_consistent_across_loop_ir_and_instrs() -> None:
    src = textwrap.dedent(
        """
        def f() -> list[int]:
            for x in (xs := [1, 2]):
                xs = []
            return xs
        """
    )
    mod = parse_source(src, filename="<for_walrus_temp>")
    fn = mod.functions_by_qualname["f"]
    cfg = lower_to_ssa(fn, mod)

    assert len(cfg.loops) == 1
    loop = cfg.loops[0]
    assert isinstance(loop.stmt, ast.For)
    orig_iter = loop.stmt.iter

    assert isinstance(loop.iter_expr, ast.Name)
    temp_name = loop.iter_expr.id
    assert re.fullmatch(r"__for_iter_\d+", temp_name)

    # Source span is preserved from the original iterable expression.
    assert (
        loop.iter_expr.lineno,
        loop.iter_expr.col_offset,
        loop.iter_expr.end_lineno,
        loop.iter_expr.end_col_offset,
    ) == (
        orig_iter.lineno,
        orig_iter.col_offset,
        orig_iter.end_lineno,
        orig_iter.end_col_offset,
    )

    hdr_bb = cfg.blocks[loop.header_id]
    branch = next(ins for ins in hdr_bb.instrs if isinstance(ins, BranchInstr))
    assert isinstance(branch.cond, ast.Name)
    assert branch.cond.id == temp_name

    body_bb = cfg.blocks[loop.body_entry_id]
    step = next(ins for ins in body_bb.instrs if isinstance(ins, ForIterStepInstr))
    assert isinstance(step.iter_expr, ast.Name)
    assert step.iter_expr.id == temp_name

    hoisted_assigns = [
        ins
        for blk in cfg.blocks.values()
        for ins in blk.instrs
        if isinstance(ins, AssignInstr) and ins.target.name == temp_name
    ]
    assert len(hoisted_assigns) == 1
    assert hoisted_assigns[0].is_synthetic


@pytest.mark.parametrize(
    "src",
    [
        """
        def f() -> int:
            total = 0
            for x in (xs := [1, 2]):
                for y in (ys := [3, 4]):
                    total += x + y
                    ys = []
                xs = []
            return total
        """,
        """
        def f() -> int:
            total = 0
            for x in (xs := [1, 2]):
                total += x
                xs = []
            for y in (ys := [3, 4]):
                total += y
                ys = []
            return total
        """,
    ],
    ids=["nested_for_walrus", "sequential_for_walrus"],
)
def test_multiple_for_walrus_loops_receive_distinct_hoisted_temp_names(src: str) -> None:
    mod = parse_source(textwrap.dedent(src), filename="<multi_for_walrus>")
    fn = mod.functions_by_qualname["f"]
    cfg = lower_to_ssa(fn, mod)

    assert len(cfg.loops) == 2
    names: list[str] = []
    for lp in cfg.loops:
        assert isinstance(lp.iter_expr, ast.Name)
        assert re.fullmatch(r"__for_iter_\d+", lp.iter_expr.id)
        names.append(lp.iter_expr.id)

        hdr_bb = cfg.blocks[lp.header_id]
        branch = next(ins for ins in hdr_bb.instrs if isinstance(ins, BranchInstr))
        assert isinstance(branch.cond, ast.Name)
        assert branch.cond.id == lp.iter_expr.id

        body_bb = cfg.blocks[lp.body_entry_id]
        step = next(ins for ins in body_bb.instrs if isinstance(ins, ForIterStepInstr))
        assert isinstance(step.iter_expr, ast.Name)
        assert step.iter_expr.id == lp.iter_expr.id

    assert len(set(names)) == 2
