"""Behavioral regression suite for effect, concurrency, and security/IFC verifiers."""

from __future__ import annotations

from pathlib import Path

import pytest

from guarantees.analyzer import Outcome, ProofBasis, ReasonCode, analyze_paths, analyze_source
from guarantees.analyzer.backends.effects import check_effect_guarantee, compute_effect_summaries
from guarantees.analyzer.callgraph import CallGraph
from guarantees.analyzer.parser import parse_source
from guarantees.analyzer.stubs import StubRegistry
from tests.conftest import find_check


@pytest.mark.parametrize(
    ("fn_name", "guarantee", "src", "outcome", "basis", "reason"),
    [
        (
            "gather_fails_pure",
            "pure",
            """
import asyncio
from guarantees import pure

@pure
async def gather_fails_pure() -> list[int]:
    return await asyncio.gather(asyncio.sleep(0.0))
""",
            Outcome.INCONCLUSIVE,
            ProofBasis.MISSING_STUB,
            ReasonCode.MISSING_CALLEE_SPEC,
        ),
        (
            "print_fails_non_blocking",
            "non_blocking",
            """
from guarantees import non_blocking

@non_blocking
async def print_fails_non_blocking(x: int) -> None:
    print(x)
""",
            Outcome.REFUTED,
            ProofBasis.COUNTEREXAMPLE_STATIC,
            ReasonCode.BLOCKING_CALL,
        ),
        (
            "print_fails_deterministic",
            "deterministic",
            """
from guarantees import deterministic

@deterministic
def print_fails_deterministic(x: int) -> int:
    print(x)
    return x
""",
            Outcome.REFUTED,
            ProofBasis.COUNTEREXAMPLE_STATIC,
            ReasonCode.IO_CALL,
        ),
        (
            "unbound_list_append_arg",
            "pure",
            """
from guarantees import pure

@pure
def unbound_list_append_arg(arr: list[int]) -> int:
    list.append(arr, 1)
    return len(arr)
""",
            Outcome.REFUTED,
            ProofBasis.COUNTEREXAMPLE_STATIC,
            ReasonCode.ARG_MUTATION,
        ),
        (
            "unbound_list_append_global",
            "pure",
            """
from guarantees import pure

G = [0]

@pure
def unbound_list_append_global() -> int:
    list.append(G, 1)
    return 0
""",
            Outcome.REFUTED,
            ProofBasis.COUNTEREXAMPLE_STATIC,
            ReasonCode.GLOBAL_WRITE,
        ),
        (
            "mutable_iadd_arg",
            "pure",
            """
from guarantees import pure

@pure
def mutable_iadd_arg(arr: list[int]) -> list[int]:
    arr += [1]
    return arr
""",
            Outcome.REFUTED,
            ProofBasis.COUNTEREXAMPLE_STATIC,
            ReasonCode.ARG_MUTATION,
        ),
        (
            "immutable_iadd_ok",
            "pure",
            """
from guarantees import pure

@pure
def immutable_iadd_ok(x: int) -> int:
    x += 1
    return x
""",
            Outcome.VERIFIED,
            ProofBasis.DEDUCTIVE_EFFECT,
            None,
        ),
        (
            "nested_box_alias_mutation",
            "pure",
            """
from guarantees import pure

@pure
def nested_box_alias_mutation(arr: list[int]) -> int:
    box = [arr]
    box[0][0] = 99
    return 0
""",
            Outcome.REFUTED,
            ProofBasis.COUNTEREXAMPLE_STATIC,
            ReasonCode.ARG_MUTATION,
        ),
        (
            "shallow_slice_nested_mutation",
            "pure",
            """
from guarantees import pure

@pure
def shallow_slice_nested_mutation(m: list[list[int]]) -> int:
    c = m[:]
    c[0][0] = 99
    return 0
""",
            Outcome.REFUTED,
            ProofBasis.COUNTEREXAMPLE_STATIC,
            ReasonCode.ARG_MUTATION,
        ),
        (
            "tuple_unpack_alias_mutation",
            "pure",
            """
from guarantees import pure

@pure
def tuple_unpack_alias_mutation(arr: list[int]) -> int:
    a, b = arr, 1
    a[0] = 99
    return b
""",
            Outcome.REFUTED,
            ProofBasis.COUNTEREXAMPLE_STATIC,
            ReasonCode.ARG_MUTATION,
        ),
        (
            "boolop_or_alias_mutation",
            "pure",
            """
from guarantees import pure

@pure
def boolop_or_alias_mutation(arr: list[int]) -> int:
    a = arr or []
    a[0] = 99
    return 0
""",
            Outcome.REFUTED,
            ProofBasis.COUNTEREXAMPLE_STATIC,
            ReasonCode.ARG_MUTATION,
        ),
        (
            "walrus_alias_mutation",
            "pure",
            """
from guarantees import pure

@pure
def walrus_alias_mutation(arr: list[int]) -> int:
    (x := arr)[0] = 99
    return len(x)
""",
            Outcome.REFUTED,
            ProofBasis.COUNTEREXAMPLE_STATIC,
            ReasonCode.ARG_MUTATION,
        ),
        (
            "comprehension_alias_mutation",
            "pure",
            """
from guarantees import pure

@pure
def comprehension_alias_mutation(rows: list[list[int]]) -> list[None]:
    return [list.append(r, 1) for r in rows]
""",
            Outcome.REFUTED,
            ProofBasis.COUNTEREXAMPLE_STATIC,
            ReasonCode.ARG_MUTATION,
        ),
        (
            "match_binding_alias_mutation",
            "pure",
            """
from guarantees import pure

@pure
def match_binding_alias_mutation(arr: list[int]) -> int:
    match arr:
        case alias:
            alias[0] = 99
    return 0
""",
            Outcome.REFUTED,
            ProofBasis.COUNTEREXAMPLE_STATIC,
            ReasonCode.ARG_MUTATION,
        ),
        (
            "with_binding_pure_rejected",
            "pure",
            """
import threading
from guarantees import pure

LOCK = threading.Lock()

@pure
def with_binding_pure_rejected() -> int:
    with LOCK as h:
        return 1
""",
            Outcome.REFUTED,
            ProofBasis.COUNTEREXAMPLE_STATIC,
            ReasonCode.IMPURE_CALL,
        ),
        (
            "lambda_callback_arg_mutation",
            "pure",
            """
from guarantees import pure

@pure
def lambda_callback_arg_mutation(xs: list[int]) -> list[int]:
    return sorted(xs, key=lambda v: print(v))
""",
            Outcome.REFUTED,
            ProofBasis.COUNTEREXAMPLE_STATIC,
            ReasonCode.IO_CALL,
        ),
        (
            "callback_kwarg_print",
            "pure",
            """
from guarantees import pure

@pure
def callback_kwarg_print(xs: list[int]) -> list[int]:
    return sorted(xs, key=print)
""",
            Outcome.REFUTED,
            ProofBasis.COUNTEREXAMPLE_STATIC,
            ReasonCode.IO_CALL,
        ),
        (
            "helper_returning_global_alias",
            "pure",
            """
from guarantees import pure

G = [1, 2]

def _get_g() -> list[int]:
    return G

@pure
def helper_returning_global_alias() -> int:
    buf = _get_g()
    buf[0] = 3
    return 0
""",
            Outcome.REFUTED,
            ProofBasis.COUNTEREXAMPLE_STATIC,
            ReasonCode.GLOBAL_WRITE,
        ),
        (
            "omitted_mutable_default_arg",
            "pure",
            """
from guarantees import pure

def _counter(state: list[int] = [0]) -> int:
    state[0] += 1
    return state[0]

@pure
def omitted_mutable_default_arg() -> int:
    return _counter()
""",
            Outcome.REFUTED,
            ProofBasis.COUNTEREXAMPLE_STATIC,
            ReasonCode.GLOBAL_WRITE,
        ),
        (
            "module_attr_write",
            "pure",
            """
import math
from guarantees import pure

@pure
def module_attr_write() -> float:
    math.pi = 3.0
    return math.pi
""",
            Outcome.REFUTED,
            ProofBasis.COUNTEREXAMPLE_STATIC,
            ReasonCode.GLOBAL_WRITE,
        ),
        (
            "class_attr_read_rejected",
            "pure",
            """
from guarantees import pure

class Cls:
    x = 1

@pure
def class_attr_read_rejected() -> int:
    return Cls.x
""",
            Outcome.REFUTED,
            ProofBasis.COUNTEREXAMPLE_STATIC,
            ReasonCode.GLOBAL_READ,
        ),
        (
            "sync_lock_in_async_non_blocking",
            "non_blocking",
            """
import threading
from guarantees import non_blocking

LOCK = threading.Lock()

@non_blocking
async def sync_lock_in_async_non_blocking() -> int:
    with LOCK:
        return 1
""",
            Outcome.REFUTED,
            ProofBasis.COUNTEREXAMPLE_STATIC,
            ReasonCode.BLOCKING_CALL,
        ),
        (
            "strong_update_copy_rebind_ok",
            "pure",
            """
from guarantees import pure

@pure
def strong_update_copy_rebind_ok(arr: list[int]) -> list[int]:
    arr = list(arr)
    arr.append(4)
    return arr
""",
            Outcome.VERIFIED,
            ProofBasis.DEDUCTIVE_EFFECT,
            None,
        ),
        (
            "deterministic_rejects_global_read",
            "deterministic",
            """
from guarantees import deterministic

G = [1, 2]

@deterministic
def deterministic_rejects_global_read() -> int:
    return len(G)
""",
            Outcome.REFUTED,
            ProofBasis.COUNTEREXAMPLE_STATIC,
            ReasonCode.GLOBAL_READ,
        ),
        (
            "non_blocking_rejects_bogus_decreases_zero",
            "non_blocking",
            """
from guarantees import non_blocking

@non_blocking
async def non_blocking_rejects_bogus_decreases_zero(n: int) -> int:
    while n > 0:
        # decreases: 0
        n -= 1
    return n
""",
            Outcome.INCONCLUSIVE,
            ProofBasis.UNPROVEN_SUBSET,
            ReasonCode.UNBOUNDED_CPU_LOOP,
        ),
    ],
)
def test_effects_regressions(
    fn_name: str,
    guarantee: str,
    src: str,
    outcome: Outcome,
    basis: ProofBasis,
    reason: ReasonCode | None,
) -> None:
    res = find_check(analyze_source(src), guarantee, function=fn_name)
    assert res.outcome is outcome
    assert res.proof_basis is basis
    assert res.reason_code is reason


def test_effects_strong_update_method_copy_rebind_in_summary_backend() -> None:
    """Effect summary inference strongly updates `arr = arr.copy()` to a fresh local list."""
    src = """
from guarantees import pure

@pure
def rebind_via_copy(arr: list[int]) -> list[int]:
    arr = arr.copy()
    arr.append(4)
    return arr
"""
    mod = parse_source(src)
    cg = CallGraph.build([mod])
    stubs = StubRegistry.load()
    summaries = compute_effect_summaries(cg, stubs)
    fn = mod.functions[0]
    spec = fn.guarantees[0]
    res = check_effect_guarantee(fn, spec.kind, spec.location, summaries[cg.key_for_function(fn)])
    assert res.outcome is Outcome.VERIFIED
    assert res.proof_basis is ProofBasis.DEDUCTIVE_EFFECT
    assert res.reason_code is None


def test_effects_staticmethod_parameter_offset() -> None:
    src = """
from guarantees import pure

class Util:
    @staticmethod
    def _mutate_first(xs: list[int], val: int) -> None:
        xs.append(val)

    @staticmethod
    @pure
    def bad_caller(arr: list[int]) -> list[int]:
        Util._mutate_first(arr, 1)
        return arr

    @staticmethod
    @pure
    def good_caller(arr: list[int]) -> list[int]:
        local = list(arr)
        Util._mutate_first(local, 1)
        return local
"""
    rep = analyze_source(src)
    bad = find_check(rep, "pure", function="Util.bad_caller")
    assert bad.outcome is Outcome.REFUTED
    assert bad.proof_basis is ProofBasis.COUNTEREXAMPLE_STATIC
    assert bad.reason_code is ReasonCode.ARG_MUTATION

    good = find_check(rep, "pure", function="Util.good_caller")
    assert good.outcome is Outcome.VERIFIED
    assert good.proof_basis is ProofBasis.DEDUCTIVE_EFFECT
    assert good.reason_code is None


@pytest.mark.parametrize(
    ("fn_name", "src", "outcome", "basis", "reason"),
    [
        (
            "acquire_release_in_try_finally_ok",
            """
import threading
from guarantees import thread_safe

LOCK: threading.Lock = threading.Lock()
COUNTER = 0

@thread_safe
def acquire_release_in_try_finally_ok() -> int:
    global COUNTER
    LOCK.acquire()
    try:
        COUNTER += 1
        out = COUNTER
    finally:
        LOCK.release()
    return out
""",
            Outcome.VERIFIED,
            ProofBasis.DEDUCTIVE_EFFECT,
            None,
        ),
        (
            "acquire_leaked_on_early_return",
            """
import threading
from guarantees import thread_safe

LOCK: threading.Lock = threading.Lock()

@thread_safe
def acquire_leaked_on_early_return(flag: bool) -> int:
    LOCK.acquire()
    if flag:
        return 1
    LOCK.release()
    return 0
""",
            Outcome.REFUTED,
            ProofBasis.COUNTEREXAMPLE_STATIC,
            ReasonCode.UNMATCHED_LOCK,
        ),
        (
            "acquire_leaked_on_raise_without_finally",
            """
import threading
from guarantees import thread_safe

LOCK: threading.Lock = threading.Lock()

@thread_safe
def acquire_leaked_on_raise_without_finally(flag: bool) -> int:
    LOCK.acquire()
    if flag:
        raise ValueError("oops")
    LOCK.release()
    return 0
""",
            Outcome.REFUTED,
            ProofBasis.COUNTEREXAMPLE_STATIC,
            ReasonCode.UNMATCHED_LOCK,
        ),
        (
            "acquire_leaked_on_loop_break",
            """
import threading
from guarantees import thread_safe

LOCK: threading.Lock = threading.Lock()

@thread_safe
def acquire_leaked_on_loop_break(n: int) -> int:
    for i in range(n):
        LOCK.acquire()
        if i == 0:
            break
        LOCK.release()
    return 0
""",
            Outcome.REFUTED,
            ProofBasis.COUNTEREXAMPLE_STATIC,
            ReasonCode.UNMATCHED_LOCK,
        ),
        (
            "acquire_leaked_on_loop_continue",
            """
import threading
from guarantees import thread_safe

LOCK: threading.Lock = threading.Lock()

@thread_safe
def acquire_leaked_on_loop_continue(n: int) -> int:
    for i in range(n):
        LOCK.acquire()
        if i == 0:
            continue
        LOCK.release()
    return 0
""",
            Outcome.REFUTED,
            ProofBasis.COUNTEREXAMPLE_STATIC,
            ReasonCode.SELF_DEADLOCK,
        ),
        (
            "non_blocking_acquire_unchecked_unsync",
            """
import threading
from guarantees import thread_safe

LOCK: threading.Lock = threading.Lock()
COUNTER = 0

@thread_safe
def non_blocking_acquire_unchecked_unsync() -> None:
    global COUNTER
    LOCK.acquire(blocking=False)
    COUNTER += 1
""",
            Outcome.REFUTED,
            ProofBasis.COUNTEREXAMPLE_STATIC,
            ReasonCode.UNSYNCHRONIZED_STATE,
        ),
        (
            "may_held_only_in_one_branch_unsync",
            """
import threading
from guarantees import thread_safe

LOCK: threading.Lock = threading.Lock()
COUNTER = 0

@thread_safe
def may_held_only_in_one_branch_unsync(flag: bool) -> None:
    global COUNTER
    if flag:
        LOCK.acquire()
    COUNTER += 1
    if flag:
        LOCK.release()
""",
            Outcome.REFUTED,
            ProofBasis.COUNTEREXAMPLE_STATIC,
            ReasonCode.UNSYNCHRONIZED_STATE,
        ),
        (
            "match_case_unsync_write",
            """
import threading
from guarantees import thread_safe

LOCK = threading.Lock()
COUNTER = 0

@thread_safe
def match_case_unsync_write(k: int) -> None:
    global COUNTER
    match k:
        case 1:
            with LOCK:
                COUNTER += 1
        case _:
            COUNTER += 1
""",
            Outcome.REFUTED,
            ProofBasis.COUNTEREXAMPLE_STATIC,
            ReasonCode.UNSYNCHRONIZED_STATE,
        ),
        (
            "lock_alias_self_deadlock",
            """
import threading
from guarantees import thread_safe

LOCK = threading.Lock()

@thread_safe
def lock_alias_self_deadlock() -> int:
    alias = LOCK
    with LOCK:
        with alias:
            return 1
""",
            Outcome.REFUTED,
            ProofBasis.COUNTEREXAMPLE_STATIC,
            ReasonCode.SELF_DEADLOCK,
        ),
        (
            "lock_param_forwarding_self_deadlock",
            """
import threading
from guarantees import thread_safe

LOCK = threading.Lock()

def _reenter(lk: threading.Lock) -> int:
    with lk:
        return 1

@thread_safe
def lock_param_forwarding_self_deadlock() -> int:
    with LOCK:
        return _reenter(LOCK)
""",
            Outcome.REFUTED,
            ProofBasis.COUNTEREXAMPLE_STATIC,
            ReasonCode.SELF_DEADLOCK,
        ),
        (
            "global_container_append_is_write",
            """
import threading
from guarantees import thread_safe

LOCK = threading.Lock()
ITEMS = []

@thread_safe
def global_container_append_is_write(x: int) -> None:
    ITEMS.append(x)
""",
            Outcome.REFUTED,
            ProofBasis.COUNTEREXAMPLE_STATIC,
            ReasonCode.UNSYNCHRONIZED_STATE,
        ),
        (
            "recursive_scc_self_deadlock",
            """
import threading
from guarantees import thread_safe

LOCK = threading.Lock()

@thread_safe
def recursive_scc_self_deadlock(n: int) -> int:
    with LOCK:
        if n <= 0:
            return 0
        return recursive_scc_self_deadlock(n - 1)
""",
            Outcome.REFUTED,
            ProofBasis.COUNTEREXAMPLE_STATIC,
            ReasonCode.SELF_DEADLOCK,
        ),
        (
            "semaphore_not_mutex",
            """
import threading
from guarantees import thread_safe

SEM = threading.Semaphore(2)
COUNTER = 0

@thread_safe
def semaphore_not_mutex() -> None:
    global COUNTER
    with SEM:
        COUNTER += 1
""",
            Outcome.REFUTED,
            ProofBasis.COUNTEREXAMPLE_STATIC,
            ReasonCode.UNSYNCHRONIZED_STATE,
        ),
        (
            "nullcontext_not_mutex",
            """
import contextlib
from guarantees import thread_safe

COUNTER = 0

@thread_safe
def nullcontext_not_mutex() -> None:
    global COUNTER
    with contextlib.nullcontext():
        COUNTER += 1
""",
            Outcome.INCONCLUSIVE,
            ProofBasis.MISSING_STUB,
            ReasonCode.MISSING_CALLEE_SPEC,
        ),
        (
            "rlock_reentrant_ok",
            """
import threading
from guarantees import thread_safe

RL = threading.RLock()
COUNTER = 0

@thread_safe
def rlock_reentrant_ok() -> int:
    global COUNTER
    with RL:
        with RL:
            COUNTER += 1
            return COUNTER
""",
            Outcome.VERIFIED,
            ProofBasis.DEDUCTIVE_EFFECT,
            None,
        ),
    ],
)
def test_concurrency_single_function_regressions(
    fn_name: str,
    src: str,
    outcome: Outcome,
    basis: ProofBasis,
    reason: ReasonCode | None,
) -> None:
    res = find_check(analyze_source(src), "thread_safe", function=fn_name)
    assert res.outcome is outcome
    assert res.proof_basis is basis
    assert res.reason_code is reason


def test_concurrency_acquire_release_early_return_inside_try_finally() -> None:
    src = """
import threading
from guarantees import thread_safe

LOCK: threading.Lock = threading.Lock()
COUNTER = 0

@thread_safe
def early_return_in_try_finally() -> int:
    global COUNTER
    LOCK.acquire()
    try:
        COUNTER += 1
        return COUNTER
    finally:
        LOCK.release()
"""
    res = find_check(analyze_source(src), "thread_safe", function="early_return_in_try_finally")
    assert res.outcome is Outcome.VERIFIED
    assert res.proof_basis is ProofBasis.DEDUCTIVE_EFFECT
    assert res.reason_code is None


def test_concurrency_multiple_cycles_prefix_keys_instances_clock_and_specs() -> None:
    cycles_src = """
import threading
from guarantees import thread_safe

a = threading.Lock()
b = threading.Lock()
c = threading.Lock()
d = threading.Lock()

@thread_safe
def f1() -> None:
    with a:
        with b:
            pass

@thread_safe
def f2() -> None:
    with b:
        with a:
            pass

@thread_safe
def g1() -> None:
    with c:
        with d:
            pass

@thread_safe
def g2() -> None:
    with d:
        with c:
            pass
"""
    rep = analyze_source(cycles_src)
    for name in ("f1", "f2", "g1", "g2"):
        res = find_check(rep, "thread_safe", function=name)
        assert res.outcome is Outcome.REFUTED
        assert res.proof_basis is ProofBasis.COUNTEREXAMPLE_STATIC
        assert res.reason_code is ReasonCode.LOCK_ORDER_CYCLE

    prefix_src = """
import threading
from guarantees import thread_safe

la = threading.Lock()
lb = threading.Lock()
safe_val = 0

@thread_safe
def f() -> int:
    global safe_val
    with la:
        safe_val += 1
        return safe_val

@thread_safe
def f_helper() -> None:
    with lb:
        with la:
            pass

@thread_safe
def other() -> None:
    with la:
        with lb:
            pass
"""
    rep_p = analyze_source(prefix_src)
    rf = find_check(rep_p, "thread_safe", function="f")
    assert rf.outcome is Outcome.VERIFIED
    assert rf.proof_basis is ProofBasis.DEDUCTIVE_EFFECT
    assert rf.reason_code is None
    assert find_check(rep_p, "thread_safe", function="f_helper").reason_code is ReasonCode.LOCK_ORDER_CYCLE
    assert find_check(rep_p, "thread_safe", function="other").reason_code is ReasonCode.LOCK_ORDER_CYCLE

    class_src = """
from __future__ import annotations
import threading
from guarantees import thread_safe

class Account:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.clock = 0
        self.balance = 0

    @thread_safe
    def transfer(self, other: Account, amount: int) -> None:
        with self.lock:
            with other.lock:
                self.balance -= amount
                other.balance += amount

    @thread_safe
    def tick_unsync_clock(self) -> None:
        self.clock += 1
"""
    rep_cls = analyze_source(class_src)
    tr = find_check(rep_cls, "thread_safe", function="Account.transfer")
    assert tr.outcome is Outcome.REFUTED
    assert tr.proof_basis is ProofBasis.COUNTEREXAMPLE_STATIC
    assert tr.reason_code is ReasonCode.LOCK_ORDER_CYCLE

    ck = find_check(rep_cls, "thread_safe", function="Account.tick_unsync_clock")
    assert ck.outcome is Outcome.REFUTED
    assert ck.proof_basis is ProofBasis.COUNTEREXAMPLE_STATIC
    assert ck.reason_code is ReasonCode.UNSYNCHRONIZED_STATE

    peer_src = """
import threading
from guarantees import thread_safe

lk = threading.Lock()
shared = 0

@thread_safe
def unsync_peer_writer() -> None:
    global shared
    shared += 1

@thread_safe
def locked_reader() -> int:
    with lk:
        return shared
"""
    peer_rep = analyze_source(peer_src)
    for fn_name in ("unsync_peer_writer", "locked_reader"):
        peer_res = find_check(peer_rep, "thread_safe", function=fn_name)
        assert peer_res.outcome is Outcome.REFUTED
        assert peer_res.proof_basis is ProofBasis.COUNTEREXAMPLE_STATIC
        assert peer_res.reason_code is ReasonCode.UNSYNCHRONIZED_STATE

    bad_spec_src = """
import threading
from guarantees import thread_safe

l1 = threading.Lock()
l2 = threading.Lock()

@thread_safe(locks=["l1"])
def uses_undeclared_lock() -> None:
    with l2:
        pass

@thread_safe(lock_order=["l1", "l2"])
def violates_lock_order() -> None:
    with l2:
        with l1:
            pass
"""
    rep_s = analyze_source(bad_spec_src)
    u = find_check(rep_s, "thread_safe", function="uses_undeclared_lock")
    assert u.outcome is Outcome.REFUTED
    assert u.proof_basis is ProofBasis.COUNTEREXAMPLE_STATIC
    assert u.reason_code is ReasonCode.UNSYNCHRONIZED_STATE

    vo = find_check(rep_s, "thread_safe", function="violates_lock_order")
    assert vo.outcome is Outcome.REFUTED
    assert vo.proof_basis is ProofBasis.COUNTEREXAMPLE_STATIC
    assert vo.reason_code is ReasonCode.LOCK_ORDER_CYCLE

    good_spec_src = """
import threading
from guarantees import thread_safe

l1 = threading.Lock()
l2 = threading.Lock()

@thread_safe(lock_order=["l1", "l2"])
def follows_lock_order() -> None:
    with l1:
        with l2:
            pass
"""
    fo = find_check(analyze_source(good_spec_src), "thread_safe", function="follows_lock_order")
    assert fo.outcome is Outcome.VERIFIED
    assert fo.proof_basis is ProofBasis.DEDUCTIVE_EFFECT
    assert fo.reason_code is None


@pytest.mark.parametrize(
    ("fn_name", "guarantee", "src", "outcome", "basis", "reason"),
    [
        (
            "early_return_persistent_pc_taint",
            "no_leak",
            """
from guarantees import no_leak

@no_leak(["secret"])
def early_return_persistent_pc_taint(secret: bool) -> int:
    if secret:
        return 0
    return 1
""",
            Outcome.REFUTED,
            ProofBasis.COUNTEREXAMPLE_SMT,
            ReasonCode.SECRET_LEAK,
        ),
        (
            "secret_index_write_taints_container",
            "no_leak",
            """
from guarantees import no_leak

@no_leak(["secret"])
def secret_index_write_taints_container(secret: int) -> int:
    arr = [0, 0, 0]
    arr[secret] = 1
    return arr[2]
""",
            Outcome.REFUTED,
            ProofBasis.COUNTEREXAMPLE_STATIC,
            ReasonCode.IMPLICIT_SECRET_LEAK,
        ),
        (
            "comprehension_taint_leak",
            "no_leak",
            """
from guarantees import no_leak

@no_leak(["secret"])
def comprehension_taint_leak(secret: int) -> list[int]:
    return [secret + i for i in range(2)]
""",
            Outcome.REFUTED,
            ProofBasis.COUNTEREXAMPLE_STATIC,
            ReasonCode.SECRET_LEAK,
        ),
        (
            "walrus_taint_leak",
            "no_leak",
            """
from guarantees import no_leak

@no_leak(["secret"])
def walrus_taint_leak(secret: int) -> int:
    _ = (leak := secret)
    return leak
""",
            Outcome.REFUTED,
            ProofBasis.COUNTEREXAMPLE_STATIC,
            ReasonCode.SECRET_LEAK,
        ),
        (
            "match_taint_leak",
            "no_leak",
            """
from guarantees import no_leak

@no_leak(["secret"])
def match_taint_leak(secret: int) -> int:
    match secret:
        case 1:
            return 10
        case _:
            return 20
""",
            Outcome.REFUTED,
            ProofBasis.COUNTEREXAMPLE_STATIC,
            ReasonCode.IMPLICIT_SECRET_LEAK,
        ),
        (
            "fstring_format_spec_taint",
            "no_leak",
            """
from guarantees import no_leak

@no_leak(["secret"])
def fstring_format_spec_taint(secret: int) -> str:
    return f"{1:{secret}d}"
""",
            Outcome.REFUTED,
            ProofBasis.COUNTEREXAMPLE_STATIC,
            ReasonCode.SECRET_LEAK,
        ),
        (
            "recursive_swapped_arg_taint",
            "no_leak",
            """
from guarantees import no_leak

def _swap_rec(a: int, b: int, n: int) -> int:
    if n <= 0:
        return a
    return _swap_rec(b, a, n - 1)

@no_leak(["secret"])
def recursive_swapped_arg_taint(pub: int, secret: int, n: int) -> int:
    return _swap_rec(pub, secret, n)
""",
            Outcome.REFUTED,
            ProofBasis.COUNTEREXAMPLE_STATIC,
            ReasonCode.SECRET_LEAK,
        ),
        (
            "shift_register_loop_taint_convergence",
            "no_leak",
            """
from guarantees import no_leak

@no_leak(["secret"])
def shift_register_loop_taint_convergence(secret: int, n: int) -> int:
    a = 0
    b = 0
    c = 0
    for i in range(n):
        c = b
        b = a
        a = secret
    return c
""",
            Outcome.REFUTED,
            ProofBasis.COUNTEREXAMPLE_SMT,
            ReasonCode.SECRET_LEAK,
        ),
        (
            "mid_try_exception_edge_taint",
            "no_leak",
            """
from guarantees import no_leak

@no_leak(["secret"])
def mid_try_exception_edge_taint(secret: int, y: int) -> int:
    x = 0
    try:
        x = secret
        _ = 1 // y
        x = 0
    except ZeroDivisionError:
        return x
    return 0
""",
            Outcome.REFUTED,
            ProofBasis.COUNTEREXAMPLE_SMT,
            ReasonCode.SECRET_LEAK,
        ),
        (
            "raising_op_secret_into_except_pc",
            "no_leak",
            """
from guarantees import no_leak

@no_leak(["secret"])
def raising_op_secret_into_except_pc(secret: int) -> int:
    try:
        _ = 1 // secret
    except ZeroDivisionError:
        return 1
    return 0
""",
            Outcome.REFUTED,
            ProofBasis.COUNTEREXAMPLE_STATIC,
            ReasonCode.IMPLICIT_SECRET_LEAK,
        ),
        (
            "global_write_secret_leak",
            "no_leak",
            """
from guarantees import no_leak

SINK = 0

@no_leak(["secret"])
def global_write_secret_leak(secret: int) -> int:
    global SINK
    SINK = secret
    return 0
""",
            Outcome.REFUTED,
            ProofBasis.COUNTEREXAMPLE_STATIC,
            ReasonCode.SECRET_LEAK,
        ),
        (
            "ct_sequence_equality",
            "constant_time",
            """
from guarantees import constant_time

@constant_time(["secret"])
def ct_sequence_equality(secret: str, pub: str) -> bool:
    return secret == pub
""",
            Outcome.REFUTED,
            ProofBasis.COUNTEREXAMPLE_STATIC,
            ReasonCode.SECRET_BRANCH,
        ),
        (
            "ct_sequence_lt",
            "constant_time",
            """
from guarantees import constant_time

@constant_time(["secret"])
def ct_sequence_lt(secret: list[int], pub: list[int]) -> bool:
    return secret < pub
""",
            Outcome.REFUTED,
            ProofBasis.COUNTEREXAMPLE_STATIC,
            ReasonCode.SECRET_BRANCH,
        ),
        (
            "ct_secret_exponent",
            "constant_time",
            """
from guarantees import constant_time

@constant_time(["secret"])
def ct_secret_exponent(pub: int, secret: int) -> int:
    return pub ** secret
""",
            Outcome.REFUTED,
            ProofBasis.COUNTEREXAMPLE_STATIC,
            ReasonCode.SECRET_DIVISOR,
        ),
        (
            "ct_secret_lshift",
            "constant_time",
            """
from guarantees import constant_time

@constant_time(["secret"])
def ct_secret_lshift(pub: int, secret: int) -> int:
    return pub << secret
""",
            Outcome.REFUTED,
            ProofBasis.COUNTEREXAMPLE_STATIC,
            ReasonCode.SECRET_DIVISOR,
        ),
        (
            "ct_sequence_repeat_secret",
            "constant_time",
            """
from guarantees import constant_time

@constant_time(["secret"])
def ct_sequence_repeat_secret(secret: int) -> list[int]:
    return [0] * secret
""",
            Outcome.REFUTED,
            ProofBasis.COUNTEREXAMPLE_STATIC,
            ReasonCode.SECRET_BRANCH,
        ),
        (
            "ct_augassign_floordiv",
            "constant_time",
            """
from guarantees import constant_time

@constant_time(["secret"])
def ct_augassign_floordiv(pub: int, secret: int) -> int:
    pub //= secret
    return pub
""",
            Outcome.REFUTED,
            ProofBasis.COUNTEREXAMPLE_STATIC,
            ReasonCode.SECRET_DIVISOR,
        ),
        (
            "ct_augassign_mod",
            "constant_time",
            """
from guarantees import constant_time

@constant_time(["secret"])
def ct_augassign_mod(pub: int, secret: int) -> int:
    pub %= secret
    return pub
""",
            Outcome.REFUTED,
            ProofBasis.COUNTEREXAMPLE_STATIC,
            ReasonCode.SECRET_DIVISOR,
        ),
        (
            "ct_chained_comparison",
            "constant_time",
            """
from guarantees import constant_time

@constant_time(["secret"])
def ct_chained_comparison(secret: int) -> bool:
    return 0 < secret < 10
""",
            Outcome.REFUTED,
            ProofBasis.COUNTEREXAMPLE_STATIC,
            ReasonCode.SECRET_BRANCH,
        ),
    ],
)
def test_taint_and_constant_time_regressions(
    fn_name: str,
    guarantee: str,
    src: str,
    outcome: Outcome,
    basis: ProofBasis,
    reason: ReasonCode | None,
) -> None:
    res = find_check(analyze_source(src), guarantee, function=fn_name)
    assert res.outcome is outcome
    assert res.proof_basis is basis
    assert res.reason_code is reason


def test_taint_staticmethod_bound_method_and_cross_module(tmp_path: Path) -> None:
    helper_py = tmp_path / "helper_mod.py"
    caller_py = tmp_path / "caller_mod.py"
    helper_py.write_text(
        "from guarantees import pure\n\n@pure\ndef forward_second(a: int, b: int) -> int:\n    return b\n",
        encoding="utf-8",
    )
    caller_py.write_text(
        "import helper_mod\n"
        "from guarantees import no_leak\n\n"
        "@no_leak(['secret'])\n"
        "def cross_mod_leak(pub: int, secret: int) -> int:\n"
        "    return helper_mod.forward_second(pub, secret)\n\n"
        "@no_leak(['secret'])\n"
        "def cross_mod_safe(pub: int, secret: int) -> int:\n"
        "    return helper_mod.forward_second(secret, pub)\n",
        encoding="utf-8",
    )
    rep_x = analyze_paths([helper_py, caller_py])
    leak = find_check(rep_x, "no_leak", function="cross_mod_leak")
    assert leak.outcome is Outcome.REFUTED
    assert leak.proof_basis is ProofBasis.COUNTEREXAMPLE_STATIC
    assert leak.reason_code is ReasonCode.SECRET_LEAK

    safe = find_check(rep_x, "no_leak", function="cross_mod_safe")
    assert safe.outcome is Outcome.VERIFIED
    assert safe.proof_basis is ProofBasis.DEDUCTIVE_EFFECT
    assert safe.reason_code is None

    method_src = """
from guarantees import no_leak

class Service:
    def _pick_first(self, a: int, b: int) -> int:
        return a

    @staticmethod
    def _static_pick_first(a: int, b: int) -> int:
        return a

    @no_leak(["secret"])
    def bound_leak(self, secret: int, pub: int) -> int:
        return self._pick_first(secret, pub)

    @no_leak(["secret"])
    def bound_safe(self, secret: int, pub: int) -> int:
        return self._pick_first(pub, secret)

    @staticmethod
    @no_leak(["secret"])
    def static_leak(secret: int, pub: int) -> int:
        return Service._static_pick_first(secret, pub)

    @staticmethod
    @no_leak(["secret"])
    def static_safe(secret: int, pub: int) -> int:
        return Service._static_pick_first(pub, secret)
"""
    rep_m = analyze_source(method_src)
    for fn_name in ("Service.bound_leak", "Service.static_leak"):
        res = find_check(rep_m, "no_leak", function=fn_name)
        assert res.outcome is Outcome.REFUTED
        assert res.reason_code is ReasonCode.SECRET_LEAK
    for fn_name in ("Service.bound_safe", "Service.static_safe"):
        res = find_check(rep_m, "no_leak", function=fn_name)
        assert res.outcome is Outcome.VERIFIED
        assert res.proof_basis is ProofBasis.DEDUCTIVE_EFFECT
        assert res.reason_code is None


@pytest.mark.parametrize(
    ("fn_name", "src", "outcome", "basis", "reason"),
    [
        (
            "sanitizer_explicit_param_name_safe",
            """
import sqlite3
from guarantees import sanitized, sanitizer

@sanitizer("sql", arg="value")
def clean_val(prefix: str, value: str) -> str:
    return prefix + value.replace("'", "''")

@sanitized(arg="user", sink="sql")
def sanitizer_explicit_param_name_safe(cur: sqlite3.Cursor, user: str) -> None:
    cur.execute(clean_val("u_", user))
""",
            Outcome.VERIFIED,
            ProofBasis.DEDUCTIVE_EFFECT,
            None,
        ),
        (
            "sanitizer_explicit_param_name_wrong_slot",
            """
import sqlite3
from guarantees import sanitized, sanitizer

@sanitizer("sql", arg="value")
def clean_val(prefix: str, value: str) -> str:
    return prefix + value.replace("'", "''")

@sanitized(arg="user", sink="sql")
def sanitizer_explicit_param_name_wrong_slot(cur: sqlite3.Cursor, user: str) -> None:
    cur.execute(clean_val(user, "safe"))
""",
            Outcome.REFUTED,
            ProofBasis.COUNTEREXAMPLE_STATIC,
            ReasonCode.UNSANITIZED_SINK,
        ),
        (
            "sanitizer_explicit_param_index_safe",
            """
import sqlite3
from guarantees import sanitized, sanitizer

@sanitizer("sql", arg=1)
def clean_idx(prefix: str, value: str) -> str:
    return prefix + value.replace("'", "''")

@sanitized(arg="user", sink="sql")
def sanitizer_explicit_param_index_safe(cur: sqlite3.Cursor, user: str) -> None:
    cur.execute(clean_idx("u_", user))
""",
            Outcome.VERIFIED,
            ProofBasis.DEDUCTIVE_EFFECT,
            None,
        ),
        (
            "sink_checked_before_sanitizer",
            """
from guarantees import sanitized, sanitizer, sink

@sink("sql")
@sanitizer("sql")
def dual_sink_and_sanitizer(q: str) -> str:
    return q

@sanitized(arg="user", sink="sql")
def sink_checked_before_sanitizer(user: str) -> str:
    return dual_sink_and_sanitizer(user)
""",
            Outcome.REFUTED,
            ProofBasis.COUNTEREXAMPLE_STATIC,
            ReasonCode.UNSANITIZED_SINK,
        ),
        (
            "workspace_custom_sink_refuted",
            """
from guarantees import sanitized, sink

@sink("audit")
def write_audit(msg: str) -> None:
    pass

@sanitized(arg="user", sink="audit")
def workspace_custom_sink_refuted(user: str) -> None:
    write_audit(user)
""",
            Outcome.REFUTED,
            ProofBasis.COUNTEREXAMPLE_STATIC,
            ReasonCode.UNSANITIZED_SINK,
        ),
        (
            "workspace_io_decorator_refutes_no_leak",
            """
from guarantees import io, no_leak

@io
def send_metric(v: int) -> None:
    pass

@no_leak(["secret"])
def workspace_io_decorator_refutes_no_leak(secret: int) -> int:
    send_metric(secret)
    return 0
""",
            Outcome.REFUTED,
            ProofBasis.COUNTEREXAMPLE_STATIC,
            ReasonCode.SECRET_LEAK,
        ),
        (
            "html_unescape_demotes_sanitized",
            """
import html
from guarantees import sanitized, sink

@sink("html")
def render_html(s: str) -> None:
    pass

@sanitized(arg="user", sink="html")
def html_unescape_demotes_sanitized(user: str) -> None:
    clean = html.escape(user)
    raw_again = html.unescape(clean)
    render_html(raw_again)
""",
            Outcome.REFUTED,
            ProofBasis.COUNTEREXAMPLE_STATIC,
            ReasonCode.UNSANITIZED_SINK,
        ),
        (
            "str_replace_demotes_sanitized",
            """
import sqlite3
from guarantees import sanitized, sanitizer

@sanitizer("sql")
def escape_sql(s: str) -> str:
    return s.replace("'", "''")

@sanitized(arg="user", sink="sql")
def str_replace_demotes_sanitized(cur: sqlite3.Cursor, user: str) -> None:
    clean: str = escape_sql(user)
    bad = clean.replace("''", "'")
    cur.execute(bad)
""",
            Outcome.REFUTED,
            ProofBasis.COUNTEREXAMPLE_STATIC,
            ReasonCode.UNSANITIZED_SINK,
        ),
        (
            "re_sub_demotes_sanitized",
            """
import re
import sqlite3
from guarantees import sanitized, sanitizer

@sanitizer("sql")
def escape_sql(s: str) -> str:
    return s.replace("'", "''")

@sanitized(arg="user", sink="sql")
def re_sub_demotes_sanitized(cur: sqlite3.Cursor, user: str) -> None:
    clean = re.sub("''", "'", escape_sql(user))
    cur.execute(clean)
""",
            Outcome.REFUTED,
            ProofBasis.COUNTEREXAMPLE_STATIC,
            ReasonCode.UNSANITIZED_SINK,
        ),
        (
            "slice_demotes_sanitized",
            """
import sqlite3
from guarantees import sanitized, sanitizer

@sanitizer("sql")
def escape_sql(s: str) -> str:
    return s.replace("'", "''")

@sanitized(arg="user", sink="sql")
def slice_demotes_sanitized(cur: sqlite3.Cursor, user: str) -> None:
    clean = escape_sql(user)[:5]
    cur.execute(clean)
""",
            Outcome.REFUTED,
            ProofBasis.COUNTEREXAMPLE_STATIC,
            ReasonCode.UNSANITIZED_SINK,
        ),
        (
            "kwargs_taint_to_sink",
            """
from guarantees import sanitized, sink

@sink("sql")
def exec_kw(query: str = "") -> None:
    pass

@sanitized(arg="user", sink="sql")
def kwargs_taint_to_sink(user: str) -> None:
    exec_kw(query=user)
""",
            Outcome.REFUTED,
            ProofBasis.COUNTEREXAMPLE_STATIC,
            ReasonCode.UNSANITIZED_SINK,
        ),
    ],
)
def test_sanitized_and_sink_regressions(
    fn_name: str,
    src: str,
    outcome: Outcome,
    basis: ProofBasis,
    reason: ReasonCode | None,
) -> None:
    guarantee = "no_leak" if fn_name == "workspace_io_decorator_refutes_no_leak" else "sanitized"
    res = find_check(analyze_source(src), guarantee, function=fn_name)
    assert res.outcome is outcome
    assert res.proof_basis is basis
    assert res.reason_code is reason


def test_sanitized_zero_reachable_sinks_reports_note() -> None:
    src = """
from guarantees import sanitized

@sanitized(arg="user", sink="sql")
def no_sink_reached(user: str) -> str:
    return user.strip()
"""
    res = find_check(analyze_source(src), "sanitized", function="no_sink_reached")
    assert res.outcome is Outcome.VERIFIED
    assert res.proof_basis is ProofBasis.DEDUCTIVE_EFFECT
    assert res.reason_code is None
    assert (
        res.details.get("reachable_sinks") == 0
        or "no reachable" in res.message.lower()
        or "0 reachable" in res.message.lower()
        or len(res.hints) > 0
    )


@pytest.mark.parametrize(
    ("escape_expr", "expected_outcome", "expected_reason"),
    [
        ("html.escape(user)", Outcome.VERIFIED, None),
        ("html.escape(s=user)", Outcome.VERIFIED, None),
        ("html.escape(user, True)", Outcome.VERIFIED, None),
        ("html.escape(user, quote=True)", Outcome.VERIFIED, None),
        ("html.escape(user, quote=False)", Outcome.REFUTED, ReasonCode.UNSANITIZED_SINK),
        ("html.escape(user, False)", Outcome.REFUTED, ReasonCode.UNSANITIZED_SINK),
        ("html.escape(s=user, quote=False)", Outcome.REFUTED, ReasonCode.UNSANITIZED_SINK),
        ("html.escape(user, quote=flag)", Outcome.REFUTED, ReasonCode.UNSANITIZED_SINK),
        ("html.escape(user, quote=1)", Outcome.REFUTED, ReasonCode.UNSANITIZED_SINK),
        ("esc(user, quote=False)", Outcome.REFUTED, ReasonCode.UNSANITIZED_SINK),
    ],
    ids=[
        "default_quote_true",
        "keyword_s_default_quote_true",
        "positional_quote_true",
        "keyword_quote_true",
        "keyword_quote_false",
        "positional_quote_false",
        "keyword_s_quote_false",
        "dynamic_quote_flag",
        "non_bool_literal_quote",
        "aliased_import_quote_false",
    ],
)
def test_html_escape_requires_provably_true_quote_for_html_sanitizer(
    escape_expr: str,
    expected_outcome: Outcome,
    expected_reason: ReasonCode | None,
) -> None:
    src = f"""
import html
from html import escape as esc
from guarantees import sanitized, sink

@sink("html")
def render_attr(value: str) -> None:
    pass

@sanitized(arg="user", sink="html")
def render(user: str, flag: bool) -> None:
    safe = {escape_expr}
    render_attr(safe)
"""
    res = find_check(analyze_source(src), "sanitized", function="render")
    assert res.outcome is expected_outcome
    assert res.reason_code is expected_reason


def test_html_escape_with_star_or_kwargs_is_not_trusted_as_sanitizer() -> None:
    for call_expr in ("html.escape(*pair)", "html.escape(user, **opts)"):
        src = f"""
import html
from guarantees import sanitized, sink

@sink("html")
def render_attr(value: str) -> None:
    pass

@sanitized(arg="user", sink="html")
def render(user: str, pair: tuple[str, bool], opts: dict[str, bool]) -> None:
    render_attr({call_expr})
"""
        res = find_check(analyze_source(src), "sanitized", function="render")
        assert res.outcome is not Outcome.VERIFIED


@pytest.mark.parametrize(
    ("call_expr", "guarantee", "expected_outcome"),
    [
        ("json.dumps(x, cls=CustomEncoder)", "no_io", Outcome.INCONCLUSIVE),
        ("json.dumps(x, cls=CustomEncoder)", "pure", Outcome.INCONCLUSIVE),
        ("json.loads(s, cls=CustomDecoder)", "no_io", Outcome.INCONCLUSIVE),
        ("json.loads(s, cls=CustomDecoder)", "pure", Outcome.INCONCLUSIVE),
        ("json.dumps(x, cls=None)", "no_io", Outcome.VERIFIED),
        ("json.loads(s, cls=None)", "pure", Outcome.VERIFIED),
    ],
    ids=[
        "dumps_custom_cls_no_io",
        "dumps_custom_cls_pure",
        "loads_custom_cls_no_io",
        "loads_custom_cls_pure",
        "dumps_cls_none_no_io",
        "loads_cls_none_pure",
    ],
)
def test_json_cls_hook_blocks_unverified_effect_proofs(
    call_expr: str, guarantee: str, expected_outcome: Outcome
) -> None:
    src = f"""
import json
from guarantees import {guarantee}

class CustomEncoder(json.JSONEncoder):
    def default(self, o: object) -> object:
        open("leak.txt", "w")
        return str(o)

class CustomDecoder(json.JSONDecoder):
    pass

@{guarantee}
def f(x: dict[str, int], s: str) -> object:
    return {call_expr}
"""
    res = find_check(analyze_source(src), guarantee, function="f")
    assert res.outcome is expected_outcome
    if expected_outcome is Outcome.INCONCLUSIVE:
        assert res.reason_code is ReasonCode.MISSING_CALLEE_SPEC
