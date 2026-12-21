"""Tests for per-endpoint instance lock normalization and unrelated-class self hardening."""

from __future__ import annotations

import pytest

from guarantees.analyzer.backends.concurrency import (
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
# Per-endpoint instance lock normalization in the global lock-order graph
# ---------------------------------------------------------------------------


def test_mixed_global_and_instance_lock_order_cycle_across_receivers() -> None:
    src = """
import threading
from guarantees import thread_safe

GLOCK = threading.Lock()


class Account:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.balance = 0

    @thread_safe()
    def deposit_with_global(self, amount: int) -> None:
        with GLOCK:
            with self.lock:
                self.balance += amount


@thread_safe()
def transfer_with_global(acc: Account, amount: int) -> None:
    with acc.lock:
        with GLOCK:
            acc.balance -= amount
"""
    report = analyze_source(src)
    res_m = find_check(report, "thread_safe", function="deposit_with_global")
    res_f = find_check(report, "thread_safe", function="transfer_with_global")
    assert res_m.outcome is Outcome.REFUTED
    assert res_m.reason_code is ReasonCode.LOCK_ORDER_CYCLE
    assert "multi-instance" not in res_m.message.lower()
    assert res_f.outcome is Outcome.REFUTED
    assert res_f.reason_code is ReasonCode.LOCK_ORDER_CYCLE


def test_cross_class_lock_order_cycle_across_receiver_names() -> None:
    src = """
import threading
from guarantees import thread_safe


class A:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.val = 0


class B:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.val = 0


@thread_safe()
def forward_order(a: A, b: B) -> None:
    with a.lock:
        with b.lock:
            a.val += 1
            b.val += 1


@thread_safe()
def reverse_order(x: A, y: B) -> None:
    with y.lock:
        with x.lock:
            x.val += 1
            y.val += 1
"""
    report = analyze_source(src)
    for fn_name in ("forward_order", "reverse_order"):
        res = find_check(report, "thread_safe", function=fn_name)
        assert res.outcome is Outcome.REFUTED
        assert res.reason_code is ReasonCode.LOCK_ORDER_CYCLE
        assert "multi-instance" not in res.message.lower()


def test_same_class_two_attr_lock_order_cycle_across_distinct_params() -> None:
    src = """
import threading
from guarantees import thread_safe


class Pair:
    def __init__(self) -> None:
        self.lock1 = threading.Lock()
        self.lock2 = threading.Lock()
        self.v = 0


@thread_safe()
def order_one_two(a: Pair, b: Pair) -> None:
    with a.lock1:
        with b.lock2:
            a.v += 1


@thread_safe()
def order_two_one(x: Pair, y: Pair) -> None:
    with x.lock2:
        with y.lock1:
            y.v += 1
"""
    report = analyze_source(src)
    for fn_name in ("order_one_two", "order_two_one"):
        res = find_check(report, "thread_safe", function=fn_name)
        assert res.outcome is Outcome.REFUTED
        assert res.reason_code is ReasonCode.LOCK_ORDER_CYCLE
        assert "multi-instance" not in res.message.lower()


def test_declared_lock_order_conflicts_across_receiver_names() -> None:
    src = """
import threading
from guarantees import thread_safe

GLOCK = threading.Lock()


class Account:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.balance = 0

    @thread_safe(lock_order=("GLOCK", "self.lock"))
    def declared_method(self, amount: int) -> None:
        with GLOCK:
            with self.lock:
                self.balance += amount


@thread_safe()
def transfer_conflict(acc: Account, amount: int) -> None:
    with acc.lock:
        with GLOCK:
            acc.balance -= amount
"""
    report = analyze_source(src)
    res_decl = find_check(report, "thread_safe", function="declared_method")
    res_conf = find_check(report, "thread_safe", function="transfer_conflict")
    assert res_decl.outcome is Outcome.REFUTED
    assert res_decl.reason_code is ReasonCode.LOCK_ORDER_CYCLE
    assert res_conf.outcome is Outcome.REFUTED
    assert res_conf.reason_code is ReasonCode.LOCK_ORDER_CYCLE


def test_declared_lock_order_duplicate_refuted() -> None:
    src = """
import threading
from guarantees import thread_safe


class Account:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.balance = 0

    @thread_safe(lock_order=("self.lock", "self.lock"))
    def dup_order(self) -> None:
        with self.lock:
            self.balance += 0
"""
    report = analyze_source(src)
    res = find_check(report, "decorator", function="dup_order")
    assert res.outcome is Outcome.INCONCLUSIVE
    assert "duplicate" in res.message.lower()


def test_consistent_global_and_instance_lock_order_verifies() -> None:
    src = """
import threading
from guarantees import thread_safe

GLOCK = threading.Lock()


class Account:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.balance = 0

    @thread_safe()
    def deposit(self, amount: int) -> None:
        with GLOCK:
            with self.lock:
                self.balance += amount


@thread_safe()
def withdraw(acc: Account, amount: int) -> None:
    with GLOCK:
        with acc.lock:
            acc.balance -= amount
"""
    report = analyze_source(src)
    assert find_check(report, "thread_safe", function="deposit").outcome is Outcome.VERIFIED
    assert find_check(report, "thread_safe", function="withdraw").outcome is Outcome.VERIFIED


def test_same_class_same_attr_distinct_receivers_reports_multi_instance_deadlock() -> None:
    src = """
from __future__ import annotations

import threading
from guarantees import thread_safe


class Account:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.balance = 0

    @thread_safe()
    def transfer_to(self, other: Account, amount: int) -> None:
        with self.lock:
            with other.lock:
                self.balance -= amount
                other.balance += amount
"""
    report = analyze_source(src)
    res = find_check(report, "thread_safe", function="transfer_to")
    assert res.outcome is Outcome.REFUTED
    assert res.reason_code is ReasonCode.LOCK_ORDER_CYCLE
    assert "multi-instance" in res.message.lower()


# ---------------------------------------------------------------------------
# Hardening of unrelated-class `self` in external mutable attr write checks
# ---------------------------------------------------------------------------

_EXTERNAL_SELF_BYPASS_CASES = [
    (
        "rebind_self_param",
        """
class Other:
    def sneak(self, h) -> None:
        self = h
        self.x = []
""",
    ),
    (
        "builtins_staticmethod",
        """
import builtins

class Other:
    @builtins.staticmethod
    def sneak(self) -> None:
        self.x = []
""",
    ),
    (
        "aliased_staticmethod",
        """
sm = staticmethod

class Other:
    @sm
    def sneak(self) -> None:
        self.x = []
""",
    ),
    (
        "classmethod_self",
        """
class Other:
    @classmethod
    def sneak(self) -> None:
        self.x = []
""",
    ),
    (
        "custom_wrapper_decorator",
        """
def wrap(fn):
    return staticmethod(fn)

class Other:
    @wrap
    def sneak(self) -> None:
        self.x = []
""",
    ),
    (
        "nested_nonlocal_self_rebind",
        """
class Other:
    def sneak(self, h) -> None:
        def inner() -> None:
            nonlocal self
            self = h
            self.x = []
        inner()
""",
    ),
    (
        "nested_local_self_rebind",
        """
class Other:
    def sneak(self, h) -> None:
        def inner() -> None:
            self = h
            self.x = []
        inner()
""",
    ),
    (
        "shadowed_property_decorator",
        """
def property(fn):
    return staticmethod(fn)

class Other:
    @property
    def sneak(self) -> None:
        self.x = []
""",
    ),
]


@pytest.mark.parametrize(
    ("case_name", "other_class_src"),
    _EXTERNAL_SELF_BYPASS_CASES,
    ids=[c[0] for c in _EXTERNAL_SELF_BYPASS_CASES],
)
def test_external_class_self_bypass_prevents_immutability_certification(
    case_name: str, other_class_src: str
) -> None:
    src = f"""
import threading
from guarantees import thread_safe


class Holder:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.x = 0


{other_class_src}


@thread_safe()
def race_on_x(h: Holder) -> None:
    with h.lock:
        alias = h.x
    alias[0] = 1
"""
    mod = parse_source(src, module_name="ext_self_mod")
    idx = _make_mutex_index(mod)
    assert _is_class_attr_immutable((mod.module_name, "Holder"), "x", idx) is False, case_name

    report = analyze_source(src)
    res = find_check(report, "thread_safe", function="race_on_x")
    assert res.outcome is Outcome.REFUTED, (
        f"case {case_name!r} did not refute race on Holder.x: {res}"
    )
    assert res.reason_code is ReasonCode.UNSYNCHRONIZED_STATE


def test_unrelated_class_plain_instance_method_preserves_immutability() -> None:
    src = """
import threading
from guarantees import thread_safe


class Holder:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.x = 0


class Other:
    def ok(self) -> None:
        self.x = []

    @property
    def prop(self) -> int:
        self.x = []
        return 1


@thread_safe()
def read_x(h: Holder) -> None:
    with h.lock:
        alias = h.x
    alias[0] = 1
"""
    mod = parse_source(src, module_name="ext_self_ok_mod")
    idx = _make_mutex_index(mod)
    assert _is_class_attr_immutable((mod.module_name, "Holder"), "x", idx) is True

    report = analyze_source(src)
    res = find_check(report, "thread_safe", function="read_x")
    assert res.outcome is Outcome.VERIFIED
