"""Soundness tests for callee determinism dependencies, lock-order normalization,
external argument mutation tracking, and non-blocking ``for`` loops."""

from __future__ import annotations

import pytest

from guarantees.analyzer.engine import analyze_source
from guarantees.analyzer.results import Outcome, ProofBasis, ReasonCode
from tests.conftest import find_check


# ---------------------------------------------------------------------------
# Determinism dependency propagation into SMT postconditions
# ---------------------------------------------------------------------------


def test_refuted_deterministic_callee_downgrades_caller_ensures() -> None:
    src = """
import random
from guarantees import deterministic, ensures, no_raise

@deterministic
@no_raise
def bad_det(x: int) -> int:
    return random.randint(0, 10) + x

@ensures(lambda x, result: result == 0)
def caller(x: int) -> int:
    return bad_det(x) - bad_det(x)
"""
    report = analyze_source(src)
    r_callee = find_check(report, "deterministic", function="bad_det")
    r_caller = find_check(report, "ensures", function="caller")

    assert r_callee.outcome is Outcome.REFUTED
    assert r_callee.reason_code is ReasonCode.NONDETERMINISTIC_OP
    assert r_caller.outcome is Outcome.INCONCLUSIVE
    assert r_caller.proof_basis is ProofBasis.UNPROVEN_SUBSET
    assert r_caller.reason_code is ReasonCode.UNVERIFIED_CALLEE_CONTRACT
    assert any(
        h.code is ReasonCode.UNVERIFIED_CALLEE_CONTRACT
        and "bad_det" in h.message
        and "@deterministic" in h.message
        for h in r_caller.hints
    )


def test_verified_deterministic_callee_keeps_caller_ensures_verified() -> None:
    src = """
from guarantees import deterministic, ensures, no_raise

@deterministic
@no_raise
def good_det(x: int) -> int:
    return x + 1

@ensures(lambda x, result: result == 0)
def caller(x: int) -> int:
    return good_det(x) - good_det(x)
"""
    report = analyze_source(src)
    assert find_check(report, "deterministic", function="good_det").outcome is Outcome.VERIFIED
    assert find_check(report, "ensures", function="caller").outcome is Outcome.VERIFIED


# ---------------------------------------------------------------------------
# Cross-function instance-lock ordering and multi-instance deadlocks
# ---------------------------------------------------------------------------


def test_cross_function_instance_lock_abba_deadlock_refuted() -> None:
    src = """
import threading
from guarantees import thread_safe

class Account:
    def __init__(self) -> None:
        self.lock_a = threading.Lock()
        self.lock_b = threading.Lock()
        self.balance = 0

    @thread_safe
    def update(self) -> None:
        with self.lock_a:
            with self.lock_b:
                self.balance += 1

@thread_safe
def audit(acc: Account) -> int:
    with acc.lock_b:
        with acc.lock_a:
            bal = acc.balance
    return bal
"""
    report = analyze_source(src)
    r_m1 = find_check(report, "thread_safe", function="update")
    r_f = find_check(report, "thread_safe", function="audit")

    assert r_m1.outcome is Outcome.REFUTED
    assert r_m1.reason_code is ReasonCode.LOCK_ORDER_CYCLE
    assert r_f.outcome is Outcome.REFUTED
    assert r_f.reason_code is ReasonCode.LOCK_ORDER_CYCLE


def test_cross_function_instance_lock_consistent_order_verified() -> None:
    src = """
import threading
from guarantees import thread_safe

class Account:
    def __init__(self) -> None:
        self.lock_a = threading.Lock()
        self.lock_b = threading.Lock()
        self.balance = 0

    @thread_safe
    def update(self) -> None:
        with self.lock_a:
            with self.lock_b:
                self.balance += 1

@thread_safe
def audit(acc: Account) -> int:
    with acc.lock_a:
        with acc.lock_b:
            bal = acc.balance
    return bal
"""
    report = analyze_source(src)
    assert find_check(report, "thread_safe", function="update").outcome is Outcome.VERIFIED
    assert find_check(report, "thread_safe", function="audit").outcome is Outcome.VERIFIED


def test_declared_lock_order_connects_with_normalized_instance_locks() -> None:
    src = """
import threading
from guarantees import thread_safe

class Account:
    def __init__(self) -> None:
        self.lock_a = threading.Lock()
        self.lock_b = threading.Lock()
        self.balance = 0

    @thread_safe(lock_order=("self.lock_a", "self.lock_b"))
    def declared(self) -> None:
        with self.lock_a:
            with self.lock_b:
                self.balance += 1

@thread_safe
def reverse_audit(acc: Account) -> int:
    with acc.lock_b:
        with acc.lock_a:
            bal = acc.balance
    return bal
"""
    report = analyze_source(src)
    r_rev = find_check(report, "thread_safe", function="reverse_audit")
    assert r_rev.outcome is Outcome.REFUTED
    assert r_rev.reason_code is ReasonCode.LOCK_ORDER_CYCLE


def test_multi_instance_same_attr_lock_deadlock_still_refuted() -> None:
    src = """
from __future__ import annotations
import threading
from guarantees import thread_safe

class Account:
    def __init__(self) -> None:
        self.lock_a = threading.Lock()
        self.balance = 0

    @thread_safe
    def transfer(self, other: Account, amount: int) -> None:
        with self.lock_a:
            with other.lock_a:
                self.balance -= amount
                other.balance += amount
"""
    report = analyze_source(src)
    res = find_check(report, "thread_safe", function="transfer")
    assert res.outcome is Outcome.REFUTED
    assert res.reason_code is ReasonCode.LOCK_ORDER_CYCLE


# ---------------------------------------------------------------------------
# Impure stdlib argument mutation under @thread_safe
# ---------------------------------------------------------------------------


def test_impure_stdlib_mutation_under_disjoint_locks_refuted() -> None:
    src = """
import random
import threading
from guarantees import thread_safe

lock_a = threading.Lock()
lock_b = threading.Lock()
SHARED_LIST: list[int] = [1, 2, 3]

@thread_safe
def shuffle_with_a() -> None:
    with lock_a:
        random.shuffle(SHARED_LIST)

@thread_safe
def shuffle_with_b() -> None:
    with lock_b:
        random.shuffle(SHARED_LIST)
"""
    report = analyze_source(src)
    r_a = find_check(report, "thread_safe", function="shuffle_with_a")
    r_b = find_check(report, "thread_safe", function="shuffle_with_b")

    assert r_a.outcome is Outcome.REFUTED
    assert r_a.reason_code is ReasonCode.UNSYNCHRONIZED_STATE
    assert r_b.outcome is Outcome.REFUTED
    assert r_b.reason_code is ReasonCode.UNSYNCHRONIZED_STATE


def test_impure_stdlib_mutation_under_same_lock_verified() -> None:
    src = """
import random
import threading
from guarantees import thread_safe

lock_a = threading.Lock()
SHARED_LIST: list[int] = [1, 2, 3]

@thread_safe
def shuffle_first() -> None:
    with lock_a:
        random.shuffle(SHARED_LIST)

@thread_safe
def shuffle_second() -> None:
    with lock_a:
        random.shuffle(SHARED_LIST)
"""
    report = analyze_source(src)
    assert find_check(report, "thread_safe", function="shuffle_first").outcome is Outcome.VERIFIED
    assert find_check(report, "thread_safe", function="shuffle_second").outcome is Outcome.VERIFIED


def test_pure_read_only_stdlib_call_under_disjoint_locks_verified() -> None:
    src = """
import threading
from guarantees import thread_safe

lock_a = threading.Lock()
lock_b = threading.Lock()
SHARED_LIST: list[int] = [1, 2, 3]

@thread_safe
def len_with_a() -> int:
    with lock_a:
        n = len(SHARED_LIST)
    return n

@thread_safe
def len_with_b() -> int:
    with lock_b:
        n = len(SHARED_LIST)
    return n
"""
    report = analyze_source(src)
    assert find_check(report, "thread_safe", function="len_with_a").outcome is Outcome.VERIFIED
    assert find_check(report, "thread_safe", function="len_with_b").outcome is Outcome.VERIFIED


def test_print_immutable_shared_int_under_disjoint_locks_verified() -> None:
    src = """
import threading
from guarantees import thread_safe

lock_a = threading.Lock()
lock_b = threading.Lock()
SHARED_INT: int = 42

@thread_safe
def log_with_a() -> None:
    with lock_a:
        print(SHARED_INT)

@thread_safe
def log_with_b() -> None:
    with lock_b:
        print(SHARED_INT)
"""
    report = analyze_source(src)
    assert find_check(report, "thread_safe", function="log_with_a").outcome is Outcome.VERIFIED
    assert find_check(report, "thread_safe", function="log_with_b").outcome is Outcome.VERIFIED


# ---------------------------------------------------------------------------
# Non-blocking synchronous `for` loops
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("fn_name", "sig", "loop_header"),
    [
        ("spin_range", "n: int", "for i in range(n):  # decreases: 0"),
        ("spin_list", "xs: list[int]", "for i in xs:  # decreases: 0"),
    ],
)
def test_non_blocking_for_loop_with_decreases_annotation_stays_inconclusive(
    fn_name: str,
    sig: str,
    loop_header: str,
) -> None:
    src = f"""
from guarantees import non_blocking

@non_blocking
async def {fn_name}({sig}) -> int:
    total = 0
    {loop_header}
        total += i
    return total
"""
    report = analyze_source(src)
    res = find_check(report, "non_blocking", function=fn_name)
    assert res.outcome is Outcome.INCONCLUSIVE
    assert res.reason_code is ReasonCode.UNBOUNDED_CPU_LOOP


@pytest.mark.parametrize(
    ("fn_name", "sig", "body"),
    [
        (
            "small_const_for",
            "n: int",
            """
    total = 0
    for i in (1, 2, 3, 4):
        total += i
    return total
""",
        ),
        (
            "yielding_for",
            "xs: list[int]",
            """
    total = 0
    for i in xs:
        await asyncio.sleep(0)
        total += i
    return total
""",
        ),
    ],
)
def test_non_blocking_bounded_or_yielding_for_loop_verified(
    fn_name: str,
    sig: str,
    body: str,
) -> None:
    src = f"""
import asyncio
from guarantees import non_blocking

@non_blocking
async def {fn_name}({sig}) -> int:
{body}
"""
    report = analyze_source(src)
    res = find_check(report, "non_blocking", function=fn_name)
    assert res.outcome is Outcome.VERIFIED
