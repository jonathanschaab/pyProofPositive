"""Tests for dynamic-lock peer downgrades, `with LOCK as x:` binding, and wrapper metadata sync."""

from __future__ import annotations

import pytest

from guarantees import GuaranteeKind, enforce_runtime, ensures, get_guarantees, requires
from guarantees._config import RUNTIME_CHECK_ENV
from guarantees.analyzer.engine import analyze_source
from guarantees.analyzer.results import Outcome, ReasonCode
from tests.conftest import find_check


# ---------------------------------------------------------------------------
# Dynamic-lock peer downgrade on shared state
# ---------------------------------------------------------------------------


def test_dynamic_lock_writer_downgrades_static_lock_peer() -> None:
    src = """
import threading
from guarantees import thread_safe

LOCK = threading.Lock()
SHARED = 0

def _get_lock() -> threading.Lock:
    return LOCK

@thread_safe
def f1() -> None:
    global SHARED
    with _get_lock():
        SHARED += 1

@thread_safe
def f2() -> int:
    with LOCK:
        return SHARED
"""
    report = analyze_source(src)
    r1 = find_check(report, "thread_safe", function="f1")
    r2 = find_check(report, "thread_safe", function="f2")
    assert r1.outcome is Outcome.INCONCLUSIVE
    assert r1.reason_code is ReasonCode.DYNAMIC_LOCK
    assert r2.outcome is Outcome.INCONCLUSIVE
    assert r2.reason_code is ReasonCode.DYNAMIC_LOCK
    assert "SHARED" in r2.message
    assert "f1" in r2.message


def test_dynamic_lock_writer_downgrades_static_lock_writer_peer() -> None:
    src = """
import threading
from guarantees import thread_safe

LOCK = threading.Lock()
SHARED = 0

def _get_lock() -> threading.Lock:
    return LOCK

@thread_safe
def f1() -> None:
    global SHARED
    with _get_lock():
        SHARED += 1

@thread_safe
def f2() -> None:
    global SHARED
    with LOCK:
        SHARED += 2
"""
    report = analyze_source(src)
    r1 = find_check(report, "thread_safe", function="f1")
    r2 = find_check(report, "thread_safe", function="f2")
    assert r1.outcome is Outcome.INCONCLUSIVE
    assert r1.reason_code is ReasonCode.DYNAMIC_LOCK
    assert r2.outcome is Outcome.INCONCLUSIVE
    assert r2.reason_code is ReasonCode.DYNAMIC_LOCK


def test_dynamic_lock_reader_downgrades_static_lock_writer_peer() -> None:
    src = """
import threading
from guarantees import thread_safe

LOCK = threading.Lock()
SHARED = 0

def _get_lock() -> threading.Lock:
    return LOCK

@thread_safe
def f1() -> int:
    with _get_lock():
        return SHARED

@thread_safe
def f2() -> None:
    global SHARED
    with LOCK:
        SHARED += 1
"""
    report = analyze_source(src)
    r1 = find_check(report, "thread_safe", function="f1")
    r2 = find_check(report, "thread_safe", function="f2")
    assert r1.outcome is Outcome.INCONCLUSIVE
    assert r1.reason_code is ReasonCode.DYNAMIC_LOCK
    assert r2.outcome is Outcome.INCONCLUSIVE
    assert r2.reason_code is ReasonCode.DYNAMIC_LOCK
    assert "SHARED" in r2.message
    assert "f1" in r2.message


def test_unrelated_dynamic_lock_does_not_downgrade_static_lock_peers() -> None:
    src = """
import threading
from guarantees import thread_safe

LOCK = threading.Lock()
SHARED = 0
OTHER = 0

def _get_lock() -> threading.Lock:
    return LOCK

@thread_safe
def f1() -> None:
    global SHARED
    with LOCK:
        SHARED += 1

@thread_safe
def f2() -> int:
    with LOCK:
        return SHARED

@thread_safe
def f3() -> None:
    global OTHER
    with _get_lock():
        OTHER += 1
"""
    report = analyze_source(src)
    r1 = find_check(report, "thread_safe", function="f1")
    r2 = find_check(report, "thread_safe", function="f2")
    r3 = find_check(report, "thread_safe", function="f3")
    assert r1.outcome is Outcome.VERIFIED
    assert r2.outcome is Outcome.VERIFIED
    assert r3.outcome is Outcome.INCONCLUSIVE
    assert r3.reason_code is ReasonCode.DYNAMIC_LOCK


# ---------------------------------------------------------------------------
# `with LOCK as x:` does not alias `x` to the mutex object
# ---------------------------------------------------------------------------


def test_with_static_lock_as_var_does_not_alias_mutex() -> None:
    src = """
import threading
from guarantees import thread_safe

LOCK = threading.Lock()

@thread_safe
def f() -> bool:
    with LOCK as x:
        pass
    with x:
        return x
"""
    report = analyze_source(src)
    res = find_check(report, "thread_safe", function="f")
    assert res.outcome is Outcome.INCONCLUSIVE
    assert res.reason_code is ReasonCode.DYNAMIC_LOCK


def test_with_static_lock_as_var_clears_prior_lock_alias() -> None:
    src = """
import threading
from guarantees import thread_safe

LOCK = threading.Lock()

@thread_safe
def f() -> bool:
    x = LOCK
    with LOCK as x:
        pass
    with x:
        return x
"""
    report = analyze_source(src)
    res = find_check(report, "thread_safe", function="f")
    assert res.outcome is Outcome.INCONCLUSIVE
    assert res.reason_code is ReasonCode.DYNAMIC_LOCK


def test_with_static_lock_as_var_alone_verifies() -> None:
    src = """
import threading
from guarantees import thread_safe

LOCK = threading.Lock()
SHARED = 0

@thread_safe
def f() -> bool:
    global SHARED
    with LOCK as acquired:
        SHARED += 1
        return acquired
"""
    report = analyze_source(src)
    res = find_check(report, "thread_safe", function="f")
    assert res.outcome is Outcome.VERIFIED


# ---------------------------------------------------------------------------
# Runtime wrapper metadata isolation
# ---------------------------------------------------------------------------


def test_stacked_decorators_under_runtime_check_keep_shared_base_unmutated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(RUNTIME_CHECK_ENV, "1")

    def base(x: int) -> int:
        return x + 1

    wrapped_pos = requires(lambda x: x > 0)(ensures(lambda x, result: result > 0)(base))
    wrapped_neg = ensures(lambda x, result: result < 0)(base)

    assert [s.kind for s in get_guarantees(wrapped_pos)] == [
        GuaranteeKind.REQUIRES,
        GuaranteeKind.ENSURES,
    ]
    assert [s.kind for s in get_guarantees(wrapped_neg)] == [GuaranteeKind.ENSURES]
    assert get_guarantees(base) == ()
    assert get_guarantees(wrapped_pos.__wrapped__) == ()
    assert wrapped_pos(2) == 3
    assert wrapped_neg(-3) == -2


def test_stacking_decorator_on_enforced_wrapper_preserves_base_guarantees(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(RUNTIME_CHECK_ENV, raising=False)

    @ensures(lambda x, result: result > 0)
    def base(x: int) -> int:
        return x + 1

    enforced = enforce_runtime(base)
    decorated = requires(lambda x: x > 0)(enforced)

    assert [s.kind for s in get_guarantees(decorated)] == [
        GuaranteeKind.REQUIRES,
        GuaranteeKind.ENSURES,
    ]
    assert [s.kind for s in get_guarantees(base)] == [GuaranteeKind.ENSURES]
    assert [s.kind for s in get_guarantees(decorated.__wrapped__)] == [GuaranteeKind.ENSURES]
    assert decorated(2) == 3
