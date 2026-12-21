"""Tests for lock.acquire blocking/non-blocking classification and co-base mixin immutability."""

from __future__ import annotations

import ast
import textwrap

import pytest

from guarantees.analyzer.backends.concurrency import (
    _AcquireSemantics,
    _classify_acquire_call,
    _is_class_attr_immutable,
    _WorkspaceMutexIndex,
)
from guarantees.analyzer.engine import analyze_source
from guarantees.analyzer.parser import parse_source
from guarantees.analyzer.results import Outcome, ReasonCode
from tests.conftest import find_check


def _make_mutex_index(*mods) -> _WorkspaceMutexIndex:
    return _WorkspaceMutexIndex(
        modules_by_name={m.module_name: m for m in mods},
        global_locks=frozenset(),
        reentrant_locks=frozenset(),
        instance_mutex_attrs={},
        class_mutex_attrs={},
    )


# ---------------------------------------------------------------------------
# 1. _classify_acquire_call unit tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("call_src", "expected"),
    [
        # Guaranteed blocking
        ("lock.acquire()", _AcquireSemantics(must_block=True, may_block=True)),
        ("lock.acquire(True)", _AcquireSemantics(must_block=True, may_block=True)),
        ("lock.acquire(1)", _AcquireSemantics(must_block=True, may_block=True)),
        ("lock.acquire(True, -1)", _AcquireSemantics(must_block=True, may_block=True)),
        (
            "lock.acquire(blocking=True, timeout=-1)",
            _AcquireSemantics(must_block=True, may_block=True),
        ),
        ("lock.acquire(timeout=-1)", _AcquireSemantics(must_block=True, may_block=True)),
        ("lock.acquire(timeout=-1.0)", _AcquireSemantics(must_block=True, may_block=True)),
        ("lock.acquire(blocking=1, timeout=-1)", _AcquireSemantics(must_block=True, may_block=True)),
        # Guaranteed non-blocking / bounded wait
        ("lock.acquire(False)", _AcquireSemantics(must_block=False, may_block=False)),
        ("lock.acquire(0)", _AcquireSemantics(must_block=False, may_block=False)),
        ("lock.acquire(blocking=False)", _AcquireSemantics(must_block=False, may_block=False)),
        ("lock.acquire(timeout=0)", _AcquireSemantics(must_block=False, may_block=False)),
        ("lock.acquire(timeout=0.5)", _AcquireSemantics(must_block=False, may_block=False)),
        ("lock.acquire(True, 0.5)", _AcquireSemantics(must_block=False, may_block=False)),
        ("lock.acquire(False, -1)", _AcquireSemantics(must_block=False, may_block=False)),
        # Dynamic, non-finite, or malformed arguments
        ("lock.acquire(flag)", _AcquireSemantics(must_block=False, may_block=True)),
        ("lock.acquire(blocking=flag)", _AcquireSemantics(must_block=False, may_block=True)),
        ("lock.acquire(timeout=t)", _AcquireSemantics(must_block=False, may_block=True)),
        ("lock.acquire(*args)", _AcquireSemantics(must_block=False, may_block=True)),
        ("lock.acquire(**kwargs)", _AcquireSemantics(must_block=False, may_block=True)),
        ("lock.acquire(True, blocking=True)", _AcquireSemantics(must_block=False, may_block=True)),
        ("lock.acquire(True, -1, 0)", _AcquireSemantics(must_block=False, may_block=True)),
        ("lock.acquire(extra=1)", _AcquireSemantics(must_block=False, may_block=True)),
    ],
)
def test_classify_acquire_call_semantics(
    call_src: str, expected: _AcquireSemantics
) -> None:
    call = ast.parse(call_src, mode="eval").body
    assert isinstance(call, ast.Call)
    assert _classify_acquire_call(call) == expected


def test_classify_acquire_call_handles_huge_int_timeout_without_overflow() -> None:
    call = ast.parse(f"lock.acquire(timeout={10**400})", mode="eval").body
    assert isinstance(call, ast.Call)
    assert _classify_acquire_call(call) == _AcquireSemantics(
        must_block=False, may_block=True
    )


# ---------------------------------------------------------------------------
# 2. Blocking and dynamic lock.acquire() end-to-end checks
# ---------------------------------------------------------------------------


_BLOCKING_ACQUIRE_CALLS = [
    "LOCK.acquire(True, -1)",
    "LOCK.acquire(1)",
    "LOCK.acquire(blocking=True, timeout=-1)",
]


@pytest.mark.parametrize("acq_expr", _BLOCKING_ACQUIRE_CALLS)
def test_blocking_acquire_while_held_refutes_self_deadlock(acq_expr: str) -> None:
    src = textwrap.dedent(
        f"""
        import threading
        from guarantees import thread_safe

        LOCK: threading.Lock = threading.Lock()
        SHARED = 0

        @thread_safe()
        def reenter() -> None:
            global SHARED
            with LOCK:
                {acq_expr}
                try:
                    SHARED += 1
                finally:
                    LOCK.release()
        """
    )
    report = analyze_source(src)
    res = find_check(report, "thread_safe", function="reenter")
    assert res.outcome is Outcome.REFUTED
    assert res.reason_code is ReasonCode.SELF_DEADLOCK


@pytest.mark.parametrize(
    "acq_expr",
    [
        "LOCK_B.acquire(True, -1)",
        "LOCK_B.acquire(1)",
        "LOCK_B.acquire(blocking=True, timeout=-1)",
    ],
)
def test_blocking_acquire_opposite_order_refutes_lock_order_cycle(
    acq_expr: str,
) -> None:
    src = textwrap.dedent(
        f"""
        import threading
        from guarantees import thread_safe

        LOCK_A: threading.Lock = threading.Lock()
        LOCK_B: threading.Lock = threading.Lock()
        SHARED = 0

        @thread_safe()
        def order_ab() -> None:
            global SHARED
            with LOCK_A:
                {acq_expr}
                try:
                    SHARED += 1
                finally:
                    LOCK_B.release()

        @thread_safe()
        def order_ba() -> None:
            global SHARED
            with LOCK_B:
                with LOCK_A:
                    SHARED += 1
        """
    )
    report = analyze_source(src)
    res = find_check(report, "thread_safe", function="order_ab")
    assert res.outcome is Outcome.REFUTED
    assert res.reason_code is ReasonCode.LOCK_ORDER_CYCLE


def test_dynamic_acquire_branch_refutes_lock_order_cycle() -> None:
    src = textwrap.dedent(
        """
        import threading
        from guarantees import thread_safe

        LOCK_A: threading.Lock = threading.Lock()
        LOCK_B: threading.Lock = threading.Lock()
        SHARED = 0

        @thread_safe()
        def order_ab(flag: bool) -> None:
            global SHARED
            with LOCK_A:
                if LOCK_B.acquire(flag):
                    try:
                        SHARED += 1
                    finally:
                        LOCK_B.release()

        @thread_safe()
        def order_ba() -> None:
            global SHARED
            with LOCK_B:
                with LOCK_A:
                    SHARED += 1
        """
    )
    report = analyze_source(src)
    res = find_check(report, "thread_safe", function="order_ab")
    assert res.outcome is Outcome.REFUTED
    assert res.reason_code is ReasonCode.LOCK_ORDER_CYCLE


def test_dynamic_acquire_branch_while_held_refutes_self_deadlock() -> None:
    src = textwrap.dedent(
        """
        import threading
        from guarantees import thread_safe

        LOCK: threading.Lock = threading.Lock()
        SHARED = 0

        @thread_safe()
        def reenter_dynamic(flag: bool) -> None:
            global SHARED
            with LOCK:
                if LOCK.acquire(flag):
                    try:
                        SHARED += 1
                    finally:
                        LOCK.release()
        """
    )
    report = analyze_source(src)
    res = find_check(report, "thread_safe", function="reenter_dynamic")
    assert res.outcome is Outcome.REFUTED
    assert res.reason_code is ReasonCode.SELF_DEADLOCK


def test_dynamic_acquire_else_branch_remains_unacquired() -> None:
    src = textwrap.dedent(
        """
        import threading
        from guarantees import thread_safe

        LOCK: threading.Lock = threading.Lock()
        SHARED = 0

        @thread_safe()
        def write_in_else(flag: bool) -> None:
            global SHARED
            if LOCK.acquire(flag):
                try:
                    SHARED += 1
                finally:
                    LOCK.release()
            else:
                SHARED += 1
        """
    )
    report = analyze_source(src)
    res = find_check(report, "thread_safe", function="write_in_else")
    assert res.outcome is Outcome.REFUTED
    assert res.reason_code is ReasonCode.UNSYNCHRONIZED_STATE


def test_blocking_acquire_branch_verifies_when_properly_released() -> None:
    src = textwrap.dedent(
        """
        import threading
        from guarantees import thread_safe

        LOCK: threading.Lock = threading.Lock()
        SHARED = 0

        @thread_safe()
        def update_under_blocking_branch() -> None:
            global SHARED
            if LOCK.acquire(True, -1):
                try:
                    SHARED += 1
                finally:
                    LOCK.release()
        """
    )
    report = analyze_source(src)
    res = find_check(report, "thread_safe", function="update_under_blocking_branch")
    assert res.outcome is Outcome.VERIFIED


@pytest.mark.parametrize(
    "acq_expr",
    [
        "LOCK_B.acquire(blocking=False)",
        "LOCK_B.acquire(timeout=0.5)",
    ],
)
def test_nonblocking_and_timed_acquire_avoid_lock_order_cycle(acq_expr: str) -> None:
    src = textwrap.dedent(
        f"""
        import threading
        from guarantees import thread_safe

        LOCK_A: threading.Lock = threading.Lock()
        LOCK_B: threading.Lock = threading.Lock()
        SHARED = 0

        @thread_safe()
        def try_ab() -> None:
            global SHARED
            with LOCK_A:
                if {acq_expr}:
                    try:
                        SHARED += 1
                    finally:
                        LOCK_B.release()

        @thread_safe()
        def order_ba() -> None:
            global SHARED
            with LOCK_B:
                with LOCK_A:
                    SHARED += 1
        """
    )
    report = analyze_source(src)
    res = find_check(report, "thread_safe", function="try_ab")
    assert res.outcome is Outcome.VERIFIED


@pytest.mark.parametrize(
    "acq_expr",
    [
        "LOCK.acquire(blocking=False)",
        "LOCK.acquire(timeout=0.5)",
    ],
)
def test_nonblocking_and_timed_acquire_while_held_avoid_self_deadlock(
    acq_expr: str,
) -> None:
    src = textwrap.dedent(
        f"""
        import threading
        from guarantees import thread_safe

        LOCK: threading.Lock = threading.Lock()
        SHARED = 0

        @thread_safe()
        def try_reenter() -> None:
            global SHARED
            with LOCK:
                if {acq_expr}:
                    try:
                        SHARED += 1
                    finally:
                        LOCK.release()
        """
    )
    report = analyze_source(src)
    res = find_check(report, "thread_safe", function="try_reenter")
    assert res.outcome is Outcome.VERIFIED


# ---------------------------------------------------------------------------
# 3. Multiple-inheritance co-base mixin immutability checks
# ---------------------------------------------------------------------------


def test_direct_co_base_mixin_invalidates_attr_immutability_and_refutes_race() -> None:
    src = textwrap.dedent(
        """
        import threading
        from guarantees import thread_safe

        class Holder:
            def __init__(self) -> None:
                self.lock = threading.Lock()
                self.x = 0

            @thread_safe()
            def read_and_mutate(self) -> None:
                with self.lock:
                    alias = self.x
                alias[0] = 1

        class Mixin:
            def m(self) -> None:
                self.x = []

        class Sub(Holder, Mixin):
            pass
        """
    )
    mod = parse_source(src, module_name="direct_mixin_mod")
    idx = _make_mutex_index(mod)
    assert _is_class_attr_immutable(("direct_mixin_mod", "Holder"), "x", idx) is False

    report = analyze_source(src)
    res = find_check(report, "thread_safe", function="read_and_mutate")
    assert res.outcome is Outcome.REFUTED
    assert res.reason_code is ReasonCode.UNSYNCHRONIZED_STATE


def test_transitive_co_base_mixin_invalidates_attr_immutability_and_refutes_race() -> None:
    src = textwrap.dedent(
        """
        import threading
        from guarantees import thread_safe

        class Holder:
            def __init__(self) -> None:
                self.lock = threading.Lock()
                self.x = 0

            @thread_safe()
            def read_and_mutate(self) -> None:
                with self.lock:
                    alias = self.x
                alias[0] = 1

        class MixinBase:
            def m(self) -> None:
                self.x = []

        class Mixin(MixinBase):
            pass

        class Sub(Holder, Mixin):
            pass
        """
    )
    mod = parse_source(src, module_name="transitive_mixin_mod")
    idx = _make_mutex_index(mod)
    assert _is_class_attr_immutable(("transitive_mixin_mod", "Holder"), "x", idx) is False

    report = analyze_source(src)
    res = find_check(report, "thread_safe", function="read_and_mutate")
    assert res.outcome is Outcome.REFUTED
    assert res.reason_code is ReasonCode.UNSYNCHRONIZED_STATE


def test_cross_module_co_base_mixin_invalidates_attr_immutability() -> None:
    holder_src = textwrap.dedent(
        """
        class Holder:
            def __init__(self) -> None:
                self.x = 0
        """
    )
    mixin_src = textwrap.dedent(
        """
        class Mixin:
            def m(self) -> None:
                self.x = []
        """
    )
    sub_src = textwrap.dedent(
        """
        from holder_mod import Holder
        from mixin_mod import Mixin

        class Sub(Holder, Mixin):
            pass
        """
    )
    holder_mod = parse_source(holder_src, module_name="holder_mod")
    mixin_mod = parse_source(mixin_src, module_name="mixin_mod")
    sub_mod = parse_source(sub_src, module_name="sub_mod")
    idx = _make_mutex_index(holder_mod, mixin_mod, sub_mod)
    assert _is_class_attr_immutable(("holder_mod", "Holder"), "x", idx) is False


def test_co_base_mixin_detected_even_with_unresolved_sibling_base() -> None:
    src = textwrap.dedent(
        """
        class Holder:
            def __init__(self) -> None:
                self.x = 0

        class Mixin:
            def m(self) -> None:
                self.x = []

        class Sub(Holder, Mixin, UnknownExternal):
            pass
        """
    )
    mod = parse_source(src, module_name="partial_base_mixin_mod")
    idx = _make_mutex_index(mod)
    assert _is_class_attr_immutable(("partial_base_mixin_mod", "Holder"), "x", idx) is False


def test_standalone_unrelated_class_does_not_invalidate_attr_immutability() -> None:
    src = textwrap.dedent(
        """
        import threading
        from guarantees import thread_safe

        class Holder:
            def __init__(self) -> None:
                self.lock = threading.Lock()
                self.x = 0

            @thread_safe()
            def read_x(self) -> int:
                with self.lock:
                    alias = self.x
                return alias + 1

        class Unrelated:
            def m(self) -> None:
                self.x = []
        """
    )
    mod = parse_source(src, module_name="unrelated_class_mod")
    idx = _make_mutex_index(mod)
    assert _is_class_attr_immutable(("unrelated_class_mod", "Holder"), "x", idx) is True

    report = analyze_source(src)
    res = find_check(report, "thread_safe", function="read_x")
    assert res.outcome is Outcome.VERIFIED
