"""Tests for SMT-refinable taint fault channels and concurrency immutability/locking checks."""

from __future__ import annotations

import pytest

from guarantees.analyzer.backends.concurrency import (
    _WorkspaceMutexIndex,
    _is_class_attr_immutable,
    _is_global_init_immutable,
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
# Taint: SMT-refinable pure arithmetic and subscript fault channels
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("fn_name", "requires_expr", "body"),
    [
        ("floor_div", "lambda secret: secret > 0", "_ = 10 // secret\n    return 0"),
        ("modulo", "lambda secret: secret > 0", "_ = 10 % secret\n    return 0"),
        ("subscript", "lambda secret: 0 <= secret < 3", "_ = [1, 2, 3][secret]\n    return 0"),
    ],
)
def test_no_leak_verifies_guarded_pure_fault_channel(
    fn_name: str, requires_expr: str, body: str
) -> None:
    src = f"""
from guarantees import no_leak, requires

@requires({requires_expr})
@no_leak(["secret"])
def {fn_name}(secret: int) -> int:
    {body}
"""
    report = analyze_source(src)
    res = find_check(report, "no_leak", function=fn_name)
    assert res.outcome is Outcome.VERIFIED


@pytest.mark.parametrize(
    ("fn_name", "body"),
    [
        ("floor_div_unguarded", "_ = 10 // secret\n    return 0"),
        ("subscript_unguarded", "_ = [1, 2, 3][secret]\n    return 0"),
    ],
)
def test_no_leak_refutes_unguarded_pure_fault_channel(fn_name: str, body: str) -> None:
    src = f"""
from guarantees import no_leak

@no_leak(["secret"])
def {fn_name}(secret: int) -> int:
    {body}
"""
    report = analyze_source(src)
    res = find_check(report, "no_leak", function=fn_name)
    assert res.outcome is Outcome.REFUTED


# ---------------------------------------------------------------------------
# Concurrency: nested nonlocal mutations inside helper functions
# ---------------------------------------------------------------------------


def test_global_init_immutable_rejects_nested_nonlocal_rebind() -> None:
    src = """
X = 0

def helper():
    z = 1
    def inner():
        nonlocal z
        z = []
    inner()
    global X
    X = z
"""
    mod = parse_source(src, module_name="nonlocal_mod")
    assert _is_global_init_immutable("X", mod) is False


def test_thread_safe_refutes_escaped_alias_of_nonlocal_rebound_global() -> None:
    src = """
import threading
from guarantees import thread_safe

LOCK = threading.Lock()
X = 0

def helper():
    z = 1
    def inner():
        nonlocal z
        z = []
    inner()
    global X
    X = z

@thread_safe()
def leak_and_mutate() -> None:
    with LOCK:
        alias = X
    alias[0] = 1
"""
    report = analyze_source(src)
    res = find_check(report, "thread_safe", function="leak_and_mutate")
    assert res.outcome is Outcome.REFUTED
    assert res.reason_code is ReasonCode.UNSYNCHRONIZED_STATE


# ---------------------------------------------------------------------------
# Concurrency: external writes to class/instance attributes
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("label", "extra_code"),
    [
        ("free_function_write", "def mutate(obj):\n    obj.attr = []\n"),
        ("subclass_self_write", "class Sub(Holder):\n    def mutate(self):\n        self.attr = []\n"),
        ("unrelated_class_non_self_write", "class Other:\n    def mutate(self, obj):\n        obj.attr = []\n"),
        ("aug_assign_write", "def mutate(obj):\n    obj.attr += 1\n"),
        ("delete_attr", "def mutate(obj):\n    del obj.attr\n"),
        ("module_level_write", "h = Holder()\nh.attr = []\n"),
    ],
)
def test_class_attr_immutable_rejects_external_mutable_write(label: str, extra_code: str) -> None:
    src = f"""
class Holder:
    def __init__(self) -> None:
        self.attr: int = 1

{extra_code}
"""
    mod = parse_source(src, module_name="cls_mod")
    idx = _make_mutex_index(mod)
    assert _is_class_attr_immutable((mod.module_name, "Holder"), "attr", idx) is False, label


@pytest.mark.parametrize(
    ("label", "extra_code"),
    [
        ("unrelated_class_self_write", "class Other:\n    def __init__(self):\n        self.attr = []\n"),
        ("free_function_literal_immutable_write", "def reset(obj):\n    obj.attr = 2\n"),
    ],
)
def test_class_attr_immutable_allows_unrelated_self_and_literal_writes(
    label: str, extra_code: str
) -> None:
    src = f"""
class Holder:
    def __init__(self) -> None:
        self.attr: int = 1

{extra_code}
"""
    mod = parse_source(src, module_name="cls_mod")
    idx = _make_mutex_index(mod)
    assert _is_class_attr_immutable((mod.module_name, "Holder"), "attr", idx) is True, label


@pytest.mark.parametrize(
    ("label", "extra_code"),
    [
        ("free_function", "def mutate(obj):\n    obj.attr = []\n"),
        ("subclass", "class Sub(Holder):\n    def mutate(self):\n        self.attr = []\n"),
    ],
)
def test_thread_safe_refutes_escaped_alias_after_external_attr_write(
    label: str, extra_code: str
) -> None:
    src = f"""
import threading
from guarantees import thread_safe

LOCK = threading.Lock()

class Holder:
    def __init__(self) -> None:
        self.attr = 1

{extra_code}

HOLDER = Holder()

@thread_safe()
def read_and_mutate() -> None:
    with LOCK:
        alias = HOLDER.attr
    alias[0] = 1
"""
    report = analyze_source(src)
    res = find_check(report, "thread_safe", function="read_and_mutate")
    assert res.outcome is Outcome.REFUTED, label


# ---------------------------------------------------------------------------
# Concurrency: async with context_expr scanning
# ---------------------------------------------------------------------------


def test_thread_safe_refutes_unsynchronized_async_with_context_expr() -> None:
    src = """
import threading
from guarantees import thread_safe

LOCK = threading.Lock()
SHARED: list[int] = [0]

def _get_ctx(val):
    return val

@thread_safe()
async def enter_without_lock() -> None:
    async with _get_ctx(SHARED):
        pass
"""
    report = analyze_source(src)
    res = find_check(report, "thread_safe", function="enter_without_lock")
    assert res.outcome is Outcome.REFUTED
    assert res.reason_code is ReasonCode.UNSYNCHRONIZED_STATE


# ---------------------------------------------------------------------------
# Concurrency: dynamic lock nested inside common static lock
# ---------------------------------------------------------------------------


def test_thread_safe_peer_verifies_when_dynamic_lock_nested_under_common_static_lock() -> None:
    src = """
import threading
from guarantees import thread_safe

LOCK = threading.Lock()
SHARED = 0

def _get_lock():
    return LOCK

@thread_safe()
def writer() -> None:
    global SHARED
    with LOCK:
        with _get_lock():
            SHARED += 1

@thread_safe()
def reader() -> int:
    with LOCK:
        return SHARED
"""
    report = analyze_source(src)
    writer_res = find_check(report, "thread_safe", function="writer")
    reader_res = find_check(report, "thread_safe", function="reader")
    assert writer_res.outcome is Outcome.INCONCLUSIVE
    assert writer_res.reason_code is ReasonCode.DYNAMIC_LOCK
    assert reader_res.outcome is Outcome.VERIFIED


def test_thread_safe_peer_inconclusive_when_dynamic_writer_lacks_common_static_lock() -> None:
    src = """
import threading
from guarantees import thread_safe

LOCK = threading.Lock()
SHARED = 0

def _get_lock():
    return LOCK

@thread_safe()
def writer() -> None:
    global SHARED
    with _get_lock():
        SHARED += 1

@thread_safe()
def reader() -> int:
    with LOCK:
        return SHARED
"""
    report = analyze_source(src)
    writer_res = find_check(report, "thread_safe", function="writer")
    reader_res = find_check(report, "thread_safe", function="reader")
    assert writer_res.outcome is Outcome.INCONCLUSIVE
    assert writer_res.reason_code is ReasonCode.DYNAMIC_LOCK
    assert reader_res.outcome is Outcome.INCONCLUSIVE
    assert reader_res.reason_code is ReasonCode.DYNAMIC_LOCK
