"""Effect, concurrency (@thread_safe), and security/IFC verification tests."""

from __future__ import annotations

import pytest

from guarantees.analyzer import Outcome, ProofBasis, ReasonCode, analyze_source
from tests.conftest import find_check, marker_line


def test_pure_allows_immutable_const_local_mutation_and_private_swap() -> None:
    src = """
from guarantees import pure

LIMIT = 100

def _swap(items: list[int], i: int, j: int) -> None:
    tmp = items[i]
    items[i] = items[j]
    items[j] = tmp

@pure
def safe_swap_copy(arr: list[int]) -> list[int]:
    local = list(arr)
    local.append(LIMIT)
    _swap(local, 0, 1)
    return local
"""
    res = find_check(analyze_source(src), "pure", function="safe_swap_copy")
    assert res.outcome is Outcome.VERIFIED
    assert res.proof_basis is ProofBasis.DEDUCTIVE_EFFECT
    assert res.reason_code is None


@pytest.mark.parametrize(
    ("src", "expected_reason"),
    [
        (
            "from guarantees import pure\nCACHE = []\n@pure\ndef f(x: int) -> int:\n    return len(CACHE) + x\n",
            ReasonCode.GLOBAL_READ,
        ),
        (
            "from guarantees import pure\nCOUNT = 0\n@pure\ndef f(x: int) -> int:\n    global COUNT\n    COUNT += x\n    return COUNT\n",
            ReasonCode.GLOBAL_WRITE,
        ),
        (
            "from guarantees import pure\n@pure\ndef f(arr: list[int]) -> int:\n    arr.append(1)\n    return len(arr)\n",
            ReasonCode.ARG_MUTATION,
        ),
        (
            "from guarantees import pure\n@pure\ndef f(arr: list[int]) -> int:\n    alias = arr\n    alias[0] = 99\n    return arr[0]\n",
            ReasonCode.ARG_MUTATION,
        ),
        (
            "from guarantees import pure\n@pure\ndef f(mat: list[list[int]]) -> int:\n    row = mat[0]\n    row.append(1)\n    return len(row)\n",
            ReasonCode.ARG_MUTATION,
        ),
        (
            "from guarantees import pure\ndef _swap(a: list[int], i: int, j: int) -> None:\n    a[i] = a[j]\n@pure\ndef f(arr: list[int]) -> list[int]:\n    _swap(arr, 0, 1)\n    return arr\n",
            ReasonCode.ARG_MUTATION,
        ),
        (
            "from guarantees import pure\n@pure\ndef f(x: int) -> int:\n    print(x)\n    return x\n",
            ReasonCode.IO_CALL,
        ),
        (
            "import random\nfrom guarantees import pure\n@pure\ndef f(x: int) -> float:\n    return x + random.random()\n",
            ReasonCode.NONDETERMINISTIC_OP,
        ),
    ],
)
def test_pure_refutations(src: str, expected_reason: ReasonCode) -> None:
    res = find_check(analyze_source(src), "pure", function="f")
    assert res.outcome is Outcome.REFUTED
    assert res.proof_basis is ProofBasis.COUNTEREXAMPLE_STATIC
    assert res.reason_code is expected_reason


@pytest.mark.parametrize(
    ("guarantee", "fn_name", "outcome", "basis", "reason"),
    [
        ("read_only", "inspect_state", Outcome.VERIFIED, ProofBasis.DEDUCTIVE_EFFECT, None),
        ("read_only", "mutates_input", Outcome.REFUTED, ProofBasis.COUNTEREXAMPLE_STATIC, ReasonCode.ARG_MUTATION),
        ("read_only", "mutates_global_ro", Outcome.REFUTED, ProofBasis.COUNTEREXAMPLE_STATIC, ReasonCode.GLOBAL_WRITE),
        ("no_io", "mutates_global", Outcome.VERIFIED, ProofBasis.DEDUCTIVE_EFFECT, None),
        ("no_io", "logs_value", Outcome.REFUTED, ProofBasis.COUNTEREXAMPLE_STATIC, ReasonCode.IO_CALL),
    ],
)
def test_read_only_and_no_io(
    guarantee: str,
    fn_name: str,
    outcome: Outcome,
    basis: ProofBasis,
    reason: ReasonCode | None,
) -> None:
    src = """
from guarantees import read_only, no_io

STATE = [1, 2, 3]

@read_only
def inspect_state(x: int) -> int:
    local = [x]
    local.append(len(STATE))
    return local[1]

@read_only
def mutates_input(arr: list[int]) -> int:
    arr.append(1)
    return len(arr)

@read_only
def mutates_global_ro(x: int) -> int:
    STATE.append(x)
    return len(STATE)

@no_io
def mutates_global(x: int) -> int:
    STATE.append(x)
    return len(STATE)

@no_io
def logs_value(x: int) -> int:
    print(x)
    return x
"""
    res = find_check(analyze_source(src), guarantee, function=fn_name)
    assert res.outcome is outcome
    assert res.proof_basis is basis
    assert res.reason_code is reason


@pytest.mark.parametrize(
    ("fn_name", "outcome", "basis", "reason"),
    [
        ("good", Outcome.VERIFIED, ProofBasis.DEDUCTIVE_EFFECT, None),
        ("calls_sleep", Outcome.REFUTED, ProofBasis.COUNTEREXAMPLE_STATIC, ReasonCode.BLOCKING_CALL),
        ("sync_fn", Outcome.REFUTED, ProofBasis.COUNTEREXAMPLE_STATIC, ReasonCode.NOT_ASYNC_FUNCTION),
        ("unbounded_loop", Outcome.INCONCLUSIVE, ProofBasis.UNPROVEN_SUBSET, ReasonCode.UNBOUNDED_CPU_LOOP),
        ("spin_forever", Outcome.REFUTED, ProofBasis.COUNTEREXAMPLE_STATIC, ReasonCode.UNBOUNDED_CPU_LOOP),
    ],
)
def test_non_blocking_outcomes(
    fn_name: str,
    outcome: Outcome,
    basis: ProofBasis,
    reason: ReasonCode | None,
) -> None:
    src = """
import asyncio
import time as t
from guarantees import non_blocking

def _bad_wait() -> None:
    t.sleep(1.0)

@non_blocking
async def good(n: int) -> int:
    await asyncio.sleep(0.0)
    while n > 0:
        # decreases: n
        n -= 1
    return n

@non_blocking
async def calls_sleep() -> None:
    _bad_wait()  # block_site

@non_blocking
def sync_fn(x: int) -> int:
    return x

@non_blocking
async def unbounded_loop(n: int) -> int:
    while n > 0:
        n -= 1
    return n

@non_blocking
async def spin_forever() -> None:
    while True:
        pass
"""
    res = find_check(analyze_source(src), "non_blocking", function=fn_name)
    assert res.outcome is outcome
    assert res.proof_basis is basis
    assert res.reason_code is reason
    if fn_name == "calls_sleep":
        assert res.location.line == marker_line(src, "block_site")


@pytest.mark.parametrize(
    ("src", "outcome", "basis", "reason"),
    [
        (
            "from guarantees import deterministic\n@deterministic\ndef f(x: int) -> int:\n    return x * 3 + 1\n",
            Outcome.VERIFIED,
            ProofBasis.DEDUCTIVE_EFFECT,
            None,
        ),
        (
            "import time\nfrom guarantees import deterministic\n@deterministic\ndef f() -> float:\n    return time.time()\n",
            Outcome.REFUTED,
            ProofBasis.COUNTEREXAMPLE_STATIC,
            ReasonCode.NONDETERMINISTIC_OP,
        ),
        (
            "from guarantees import deterministic\n@deterministic\ndef f(x: int) -> int:\n    return id(x)\n",
            Outcome.REFUTED,
            ProofBasis.COUNTEREXAMPLE_STATIC,
            ReasonCode.NONDETERMINISTIC_OP,
        ),
        (
            "from guarantees import deterministic\n@deterministic\ndef f(s: set[int]) -> list[int]:\n    out: list[int] = []\n    for v in s:\n        out.append(v)\n    return out\n",
            Outcome.REFUTED,
            ProofBasis.COUNTEREXAMPLE_STATIC,
            ReasonCode.NONDETERMINISTIC_OP,
        ),
    ],
)
def test_deterministic(
    src: str,
    outcome: Outcome,
    basis: ProofBasis,
    reason: ReasonCode | None,
) -> None:
    res = find_check(analyze_source(src), "deterministic", function="f")
    assert res.outcome is outcome
    assert res.proof_basis is basis
    assert res.reason_code is reason


def test_thread_safe_valid_lock_ordering_and_reentrancy() -> None:
    src = """
import threading
from guarantees import thread_safe

lock_a = threading.Lock()
lock_b = threading.Lock()
rlock = threading.RLock()
counter = 0

@thread_safe
def inc_a() -> int:
    global counter
    with lock_a:
        with lock_b:
            counter += 1
            return counter

@thread_safe
def read_a() -> int:
    with lock_a:
        return counter

@thread_safe
def reentrant_ok() -> int:
    with rlock:
        with rlock:
            return 1
"""
    rep = analyze_source(src)
    for fn_name in ("inc_a", "read_a", "reentrant_ok"):
        res = find_check(rep, "thread_safe", function=fn_name)
        assert res.outcome is Outcome.VERIFIED
        assert res.proof_basis is ProofBasis.DEDUCTIVE_EFFECT
        assert res.reason_code is None


def test_thread_safe_unsynchronized_write_location() -> None:
    src = """
import threading
from guarantees import thread_safe

lock = threading.Lock()
counter = 0

@thread_safe
def bad_write(x: int) -> None:
    global counter
    counter += x  # unsync_line
"""
    res = find_check(analyze_source(src), "thread_safe", function="bad_write")
    assert res.outcome is Outcome.REFUTED
    assert res.proof_basis is ProofBasis.COUNTEREXAMPLE_STATIC
    assert res.reason_code is ReasonCode.UNSYNCHRONIZED_STATE
    assert res.location.line == marker_line(src, "unsync_line")


def test_thread_safe_lock_order_cycle_refutes_both_participants() -> None:
    src = """
import threading
from guarantees import thread_safe

lock_a = threading.Lock()
lock_b = threading.Lock()

@thread_safe
def t1() -> int:
    with lock_a:
        with lock_b:
            return 1

@thread_safe
def t2() -> int:
    with lock_b:
        with lock_a:
            return 2
"""
    rep = analyze_source(src)
    for fn_name in ("t1", "t2"):
        res = find_check(rep, "thread_safe", function=fn_name)
        assert res.outcome is Outcome.REFUTED
        assert res.proof_basis is ProofBasis.COUNTEREXAMPLE_STATIC
        assert res.reason_code is ReasonCode.LOCK_ORDER_CYCLE


def test_thread_safe_non_reentrant_self_deadlock() -> None:
    src = """
import threading
from guarantees import thread_safe

lock_a = threading.Lock()

@thread_safe
def self_lock() -> int:
    with lock_a:
        with lock_a:
            return 1
"""
    res = find_check(analyze_source(src), "thread_safe", function="self_lock")
    assert res.outcome is Outcome.REFUTED
    assert res.proof_basis is ProofBasis.COUNTEREXAMPLE_STATIC
    assert res.reason_code is ReasonCode.SELF_DEADLOCK


def test_thread_safe_disjoint_locks_conflict() -> None:
    src = """
import threading
from guarantees import thread_safe

lock_a = threading.Lock()
lock_b = threading.Lock()
shared = 0

@thread_safe
def w1() -> None:
    global shared
    with lock_a:
        shared += 1

@thread_safe
def w2() -> None:
    global shared
    with lock_b:
        shared += 1
"""
    rep = analyze_source(src)
    for fn_name in ("w1", "w2"):
        res = find_check(rep, "thread_safe", function=fn_name)
        assert res.outcome is Outcome.REFUTED
        assert res.proof_basis is ProofBasis.COUNTEREXAMPLE_STATIC
        assert res.reason_code is ReasonCode.UNSYNCHRONIZED_STATE


@pytest.mark.parametrize(
    ("fn_name", "outcome", "basis", "reason"),
    [
        ("safe_query", Outcome.VERIFIED, ProofBasis.DEDUCTIVE_EFFECT, None),
        ("safe_shell", Outcome.VERIFIED, ProofBasis.DEDUCTIVE_EFFECT, None),
        ("bypass_branch", Outcome.REFUTED, ProofBasis.COUNTEREXAMPLE_STATIC, ReasonCode.UNSANITIZED_SINK),
        ("wrong_sanitizer", Outcome.REFUTED, ProofBasis.COUNTEREXAMPLE_STATIC, ReasonCode.UNSANITIZED_SINK),
        ("mixed_raw_and_clean", Outcome.REFUTED, ProofBasis.COUNTEREXAMPLE_STATIC, ReasonCode.UNSANITIZED_SINK),
    ],
)
def test_sanitized_must_analysis(
    fn_name: str,
    outcome: Outcome,
    basis: ProofBasis,
    reason: ReasonCode | None,
) -> None:
    src = """
import html
import shlex
import sqlite3
import subprocess
from guarantees import sanitized, sanitizer

@sanitizer(sink="sql")
def escape_sql(s: str) -> str:
    return s.replace("'", "''")

@sanitized(arg="user", sink="sql")
def safe_query(cur: sqlite3.Cursor, user: str, flag: bool) -> None:
    if flag:
        clean = escape_sql(user)
    else:
        clean = escape_sql("guest")
    cur.execute(f"SELECT * FROM u WHERE name = '{clean}'")

@sanitized(arg="user", sink="sql")
def bypass_branch(cur: sqlite3.Cursor, user: str, admin: bool) -> None:
    q = user
    if not admin:
        q = escape_sql(user)
    cur.execute(q)  # bad_sql

@sanitized(arg="user", sink="sql")
def wrong_sanitizer(cur: sqlite3.Cursor, user: str) -> None:
    escaped = html.escape(user)
    cur.execute(escaped)

@sanitized(arg="user", sink="sql")
def mixed_raw_and_clean(cur: sqlite3.Cursor, user: str) -> None:
    q = escape_sql(user) + user
    cur.execute(q)

@sanitized(arg="arg", sink="shell")
def safe_shell(arg: str) -> None:
    subprocess.run(shlex.quote(arg))
"""
    res = find_check(analyze_source(src), "sanitized", function=fn_name)
    assert res.outcome is outcome
    assert res.proof_basis is basis
    assert res.reason_code is reason
    if fn_name == "bypass_branch":
        assert res.location.line == marker_line(src, "bad_sql")


@pytest.mark.parametrize(
    ("fn_name", "outcome", "basis", "reason", "expect_witness"),
    [
        ("ignores_secret", Outcome.VERIFIED, ProofBasis.DEDUCTIVE_EFFECT, None, False),
        ("overwrites_secret", Outcome.VERIFIED, ProofBasis.DEDUCTIVE_EFFECT, None, False),
        ("cancels_secret", Outcome.VERIFIED, ProofBasis.DEDUCTIVE_SMT, None, False),
        ("direct_leak", Outcome.REFUTED, ProofBasis.COUNTEREXAMPLE_SMT, ReasonCode.SECRET_LEAK, True),
        ("implicit_leak", Outcome.REFUTED, ProofBasis.COUNTEREXAMPLE_SMT, ReasonCode.SECRET_LEAK, True),
        ("exception_leak", Outcome.REFUTED, ProofBasis.COUNTEREXAMPLE_STATIC, ReasonCode.IMPLICIT_SECRET_LEAK, False),
        ("log_leak", Outcome.REFUTED, ProofBasis.COUNTEREXAMPLE_STATIC, ReasonCode.SECRET_LEAK, False),
    ],
)
def test_no_leak_explicit_implicit_exception_and_smt_refinement(
    fn_name: str,
    outcome: Outcome,
    basis: ProofBasis,
    reason: ReasonCode | None,
    expect_witness: bool,
) -> None:
    src = """
import logging
from guarantees import no_leak

@no_leak(["secret"])
def ignores_secret(public: int, secret: int) -> int:
    return public + 1

@no_leak(["secret"])
def overwrites_secret(public: int, secret: int) -> int:
    secret = 0
    return public + secret

@no_leak(["secret"])
def cancels_secret(public: int, secret: int) -> int:
    return public + (secret - secret)

@no_leak(["secret"])
def direct_leak(public: int, secret: int) -> int:
    return public + secret

@no_leak(["secret"])
def implicit_leak(secret: int) -> int:
    out = 0
    if secret > 0:
        out = 1
    return out

@no_leak(["secret"])
def exception_leak(secret: int) -> int:
    if secret == 42:
        raise ValueError("nope")
    return 0

@no_leak(["secret"])
def log_leak(secret: int) -> int:
    logging.info(secret)
    return 0
"""
    res = find_check(analyze_source(src), "no_leak", function=fn_name)
    assert res.outcome is outcome
    assert res.proof_basis is basis
    assert res.reason_code is reason
    if expect_witness:
        assert res.counterexample is not None
        assert res.counterexample.witness_pair is not None


@pytest.mark.parametrize(
    ("fn_name", "outcome", "basis", "reason"),
    [
        ("ok_arith", Outcome.VERIFIED, ProofBasis.DEDUCTIVE_EFFECT, None),
        ("cancelled_branch", Outcome.VERIFIED, ProofBasis.DEDUCTIVE_SMT, None),
        ("bad_branch", Outcome.REFUTED, ProofBasis.COUNTEREXAMPLE_SMT, ReasonCode.SECRET_BRANCH),
        ("bad_index", Outcome.REFUTED, ProofBasis.COUNTEREXAMPLE_SMT, ReasonCode.SECRET_INDEX),
        ("bad_divisor", Outcome.REFUTED, ProofBasis.COUNTEREXAMPLE_SMT, ReasonCode.SECRET_DIVISOR),
        ("bad_short_circuit", Outcome.REFUTED, ProofBasis.COUNTEREXAMPLE_SMT, ReasonCode.SECRET_BRANCH),
    ],
)
def test_constant_time_branches_indices_divisors_and_smt_refinement(
    fn_name: str,
    outcome: Outcome,
    basis: ProofBasis,
    reason: ReasonCode | None,
) -> None:
    src = """
from guarantees import constant_time

@constant_time(["secret"])
def ok_arith(secret: int, pub: int) -> int:
    return (secret + pub) * 2

@constant_time(["secret"])
def cancelled_branch(secret: int) -> int:
    if secret - secret == 0:
        return 1
    return 0

@constant_time(["secret"])
def bad_branch(secret: int) -> int:
    if secret > 0:
        return 1
    return 0

@constant_time(["secret"])
def bad_index(arr: list[int], secret: int) -> int:
    return arr[secret]

@constant_time(["secret"])
def bad_divisor(pub: int, secret: int) -> int:
    return pub // secret

@constant_time(["secret"])
def bad_short_circuit(secret: bool, pub: bool) -> bool:
    return secret and pub
"""
    res = find_check(analyze_source(src), "constant_time", function=fn_name)
    assert res.outcome is outcome
    assert res.proof_basis is basis
    assert res.reason_code is reason
