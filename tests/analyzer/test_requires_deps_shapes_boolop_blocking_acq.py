"""Tests for @requires predicate-only dependencies, shape BoolOp folding, and blocking lock.acquire() branches."""

from __future__ import annotations

import ast
import textwrap

import pytest

from guarantees.analyzer.backends.shapes import _is_bool_valued_expr
from guarantees.analyzer.engine import analyze_source
from guarantees.analyzer.results import Outcome, ReasonCode
from tests.conftest import find_check

# ---------------------------------------------------------------------------
# 1. Predicate-only callee dependencies for @requires
# ---------------------------------------------------------------------------


def test_requires_stays_verified_when_body_calls_failing_no_raise_callee() -> None:
    src = textwrap.dedent(
        """
        from guarantees import no_raise, requires

        @no_raise
        def failing_callee(x: int) -> int:
            return 1 // x

        @requires(lambda x: x > 0)
        @no_raise
        def caller(x: int) -> int:
            return failing_callee(x)
        """
    )
    report = analyze_source(src)
    req = find_check(report, "requires", function="caller")
    nr = find_check(report, "no_raise", function="caller")
    assert req.outcome is Outcome.VERIFIED
    assert nr.outcome is Outcome.INCONCLUSIVE
    assert nr.reason_code is ReasonCode.UNVERIFIED_CALLEE_CONTRACT


def test_requires_downgraded_when_predicate_calls_failing_no_raise_callee() -> None:
    src = textwrap.dedent(
        """
        from guarantees import no_raise, requires

        @no_raise
        def bad_pred(x: int) -> bool:
            return (1 // x) > 0

        @requires(lambda x: bad_pred(x))
        def caller(x: int) -> int:
            return x + 1
        """
    )
    report = analyze_source(src)
    req = find_check(report, "requires", function="caller")
    assert req.outcome is Outcome.INCONCLUSIVE
    assert req.reason_code is ReasonCode.UNVERIFIED_CALLEE_CONTRACT


def test_requires_downgraded_when_predicate_transitively_calls_failing_callee() -> None:
    src = textwrap.dedent(
        """
        from guarantees import no_raise, requires

        @no_raise
        def bad_leaf(x: int) -> bool:
            return (1 // x) > 0

        @no_raise
        def _pred_wrapper(x: int) -> bool:
            return bad_leaf(x)

        @requires(lambda x: _pred_wrapper(x))
        def caller(x: int) -> int:
            return x
        """
    )
    report = analyze_source(src)
    req = find_check(report, "requires", function="caller")
    assert req.outcome is Outcome.INCONCLUSIVE
    assert req.reason_code is ReasonCode.UNVERIFIED_CALLEE_CONTRACT


# ---------------------------------------------------------------------------
# 2. Constant BoolOp folding in shape verification
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("expr_src", "const_bools", "expected"),
    [
        ("True and False", {}, True),
        ("(1 < 2) or False", {}, True),
        ("flag and (not False)", {"flag": True}, True),
        ("1 and 2", {}, False),
        ("True and 1", {}, False),
        ("flag or 0", {"flag": False}, False),
        ("unknown_flag and True", {}, False),
    ],
)
def test_is_bool_valued_expr_classifies_boolops_strictly(
    expr_src: str, const_bools: dict[str, bool], expected: bool
) -> None:
    expr = ast.parse(expr_src, mode="eval").body
    assert _is_bool_valued_expr(expr, const_bools) is expected


@pytest.mark.parametrize(
    "flag_expr",
    [
        "True and False",
        "not ((1 < 2) or False)",
    ],
)
def test_preserves_shape_folds_constant_boolop_dead_branch(flag_expr: str) -> None:
    src = textwrap.dedent(
        f"""
        import numpy as np
        from typing import Annotated
        from guarantees import Shape, preserves_shape

        @preserves_shape
        def f(x: Annotated[np.ndarray, Shape("N", "M")]) -> Annotated[np.ndarray, Shape("N", "M")]:
            flag = {flag_expr}
            if flag:
                return x.reshape(1, -1)
            return x
        """
    )
    report = analyze_source(src)
    chk = find_check(report, "preserves_shape", function="f")
    assert chk.outcome is Outcome.VERIFIED, chk


def test_preserves_shape_folds_constant_boolop_dead_else_branch() -> None:
    src = textwrap.dedent(
        """
        import numpy as np
        from typing import Annotated
        from guarantees import Shape, preserves_shape

        @preserves_shape
        def f(x: Annotated[np.ndarray, Shape("N", "M")]) -> Annotated[np.ndarray, Shape("N", "M")]:
            flag = (1 < 2) or False
            if flag:
                return x
            return x.reshape(1, -1)
        """
    )
    report = analyze_source(src)
    chk = find_check(report, "preserves_shape", function="f")
    assert chk.outcome is Outcome.VERIFIED, chk


def test_preserves_shape_refutes_mismatch_in_live_boolop_branch() -> None:
    src = textwrap.dedent(
        """
        import numpy as np
        from typing import Annotated
        from guarantees import Shape, preserves_shape

        @preserves_shape
        def f(x: Annotated[np.ndarray, Shape("N", "M")]) -> Annotated[np.ndarray, Shape("N", "M")]:
            flag = True and True
            if flag:
                return x.reshape(1, -1)
            return x
        """
    )
    report = analyze_source(src)
    chk = find_check(report, "preserves_shape", function="f")
    assert chk.outcome is Outcome.REFUTED
    assert chk.reason_code is ReasonCode.SHAPE_MISMATCH


def test_preserves_shape_does_not_fold_non_bool_boolop_as_const_bool() -> None:
    src = textwrap.dedent(
        """
        import numpy as np
        from typing import Annotated
        from guarantees import Shape, preserves_shape

        @preserves_shape
        def f(x: Annotated[np.ndarray, Shape("N", "M")]) -> Annotated[np.ndarray, Shape("N", "M")]:
            val = 1 and 2
            if val:
                return x.reshape(1, -1)
            return x
        """
    )
    report = analyze_source(src)
    chk = find_check(report, "preserves_shape", function="f")
    assert chk.outcome is not Outcome.VERIFIED


# ---------------------------------------------------------------------------
# 3. Blocking `if lock.acquire():` branch handling in concurrency backend
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "acq_expr",
    [
        "LOCK.acquire()",
        "LOCK.acquire(blocking=True)",
        "LOCK.acquire(timeout=-1)",
    ],
)
def test_blocking_if_lock_acquire_with_finally_release_verifies(acq_expr: str) -> None:
    src = textwrap.dedent(
        f"""
        import threading
        from guarantees import thread_safe

        LOCK: threading.Lock = threading.Lock()
        SHARED = 0

        @thread_safe
        def inc() -> None:
            global SHARED
            if {acq_expr}:
                try:
                    SHARED += 1
                finally:
                    LOCK.release()
        """
    )
    report = analyze_source(src)
    chk = find_check(report, "thread_safe", function="inc")
    assert chk.outcome is Outcome.VERIFIED, chk


def test_negated_blocking_if_not_lock_acquire_skips_unreachable_body() -> None:
    src = textwrap.dedent(
        """
        import threading
        from guarantees import thread_safe

        LOCK: threading.Lock = threading.Lock()
        SHARED = 0

        @thread_safe
        def inc() -> None:
            global SHARED
            if not LOCK.acquire():
                return
            try:
                SHARED += 1
            finally:
                LOCK.release()
        """
    )
    report = analyze_source(src)
    chk = find_check(report, "thread_safe", function="inc")
    assert chk.outcome is Outcome.VERIFIED, chk


def test_blocking_if_lock_acquire_missing_release_refuted() -> None:
    src = textwrap.dedent(
        """
        import threading
        from guarantees import thread_safe

        LOCK: threading.Lock = threading.Lock()
        SHARED = 0

        @thread_safe
        def inc() -> None:
            global SHARED
            if LOCK.acquire():
                SHARED += 1
        """
    )
    report = analyze_source(src)
    chk = find_check(report, "thread_safe", function="inc")
    assert chk.outcome is Outcome.REFUTED
    assert chk.reason_code is ReasonCode.UNMATCHED_LOCK


def test_blocking_if_lock_acquire_while_already_held_refuted_self_deadlock() -> None:
    src = textwrap.dedent(
        """
        import threading
        from guarantees import thread_safe

        LOCK: threading.Lock = threading.Lock()
        SHARED = 0

        @thread_safe
        def inc() -> None:
            global SHARED
            with LOCK:
                if LOCK.acquire():
                    try:
                        SHARED += 1
                    finally:
                        LOCK.release()
        """
    )
    report = analyze_source(src)
    chk = find_check(report, "thread_safe", function="inc")
    assert chk.outcome is Outcome.REFUTED
    assert chk.reason_code is ReasonCode.SELF_DEADLOCK


def test_nonblocking_if_lock_acquire_else_branch_still_unprotected() -> None:
    src = textwrap.dedent(
        """
        import threading
        from guarantees import thread_safe

        LOCK: threading.Lock = threading.Lock()
        SHARED = 0

        @thread_safe
        def inc() -> None:
            global SHARED
            if LOCK.acquire(blocking=False):
                try:
                    SHARED += 1
                finally:
                    LOCK.release()
            else:
                SHARED += 1
        """
    )
    report = analyze_source(src)
    chk = find_check(report, "thread_safe", function="inc")
    assert chk.outcome is Outcome.REFUTED
    assert chk.reason_code is ReasonCode.UNSYNCHRONIZED_STATE


def test_nonblocking_if_lock_acquire_missing_release_refuted() -> None:
    src = textwrap.dedent(
        """
        import threading
        from guarantees import thread_safe

        LOCK: threading.Lock = threading.Lock()
        SHARED = 0

        @thread_safe
        def inc() -> None:
            global SHARED
            if LOCK.acquire(blocking=False):
                SHARED += 1
        """
    )
    report = analyze_source(src)
    chk = find_check(report, "thread_safe", function="inc")
    assert chk.outcome is Outcome.REFUTED
    assert chk.reason_code is ReasonCode.UNMATCHED_LOCK
