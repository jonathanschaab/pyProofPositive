"""Milestone 2 tests: effects, concurrency (@thread_safe), and security/IFC."""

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
    rep = analyze_source(src)
    res = find_check(rep, "pure", function="safe_swap_copy")
    assert res.outcome is Outcome.VERIFIED
    assert res.proof_basis is ProofBasis.DEDUCTIVE_EFFECT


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
    rep = analyze_source(src)
    res = find_check(rep, "pure", function="f")
    assert res.outcome is Outcome.REFUTED
    assert res.reason_code is expected_reason


def test_read_only_and_no_io() -> None:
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

@no_io
def mutates_global(x: int) -> int:
    STATE.append(x)
    return len(STATE)

@no_io
def logs_value(x: int) -> int:
    print(x)
    return x
"""
    rep = analyze_source(src)
    assert find_check(rep, "read_only", function="inspect_state").outcome is Outcome.VERIFIED
    assert find_check(rep, "read_only", function="mutates_input").outcome is Outcome.REFUTED
    assert find_check(rep, "no_io", function="mutates_global").outcome is Outcome.VERIFIED
    assert find_check(rep, "no_io", function="logs_value").outcome is Outcome.REFUTED


def test_non_blocking_verified_refuted_and_inconclusive() -> None:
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
    rep = analyze_source(src)
    assert find_check(rep, "non_blocking", function="good").outcome is Outcome.VERIFIED

    bad = find_check(rep, "non_blocking", function="calls_sleep")
    assert bad.outcome is Outcome.REFUTED
    assert bad.reason_code is ReasonCode.BLOCKING_CALL
    assert bad.location.line == marker_line(src, "block_site")

    assert find_check(rep, "non_blocking", function="sync_fn").reason_code is ReasonCode.NOT_ASYNC_FUNCTION
    assert find_check(rep, "non_blocking", function="unbounded_loop").outcome is Outcome.INCONCLUSIVE
    assert find_check(rep, "non_blocking", function="spin_forever").outcome is Outcome.REFUTED


@pytest.mark.parametrize(
    ("src", "expected"),
    [
        (
            "from guarantees import deterministic\n@deterministic\ndef f(x: int) -> int:\n    return x * 3 + 1\n",
            Outcome.VERIFIED,
        ),
        (
            "import time\nfrom guarantees import deterministic\n@deterministic\ndef f() -> float:\n    return time.time()\n",
            Outcome.REFUTED,
        ),
        (
            "from guarantees import deterministic\n@deterministic\ndef f(x: int) -> int:\n    return id(x)\n",
            Outcome.REFUTED,
        ),
        (
            "from guarantees import deterministic\n@deterministic\ndef f(s: set[int]) -> int:\n    total = 0\n    for v in s:\n        total += v\n    return total\n",
            Outcome.REFUTED,
        ),
    ],
)
def test_deterministic(src: str, expected: Outcome) -> None:
    rep = analyze_source(src)
    assert find_check(rep, "deterministic", function="f").outcome is expected


def test_thread_safe_valid_unsync_disjoint_and_deadlock_cycles() -> None:
    good_src = """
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
    rep_g = analyze_source(good_src)
    assert find_check(rep_g, "thread_safe", function="inc_a").outcome is Outcome.VERIFIED
    assert find_check(rep_g, "thread_safe", function="read_a").outcome is Outcome.VERIFIED
    assert find_check(rep_g, "thread_safe", function="reentrant_ok").outcome is Outcome.VERIFIED

    unsync_src = """
import threading
from guarantees import thread_safe

lock = threading.Lock()
counter = 0

@thread_safe
def bad_write(x: int) -> None:
    global counter
    counter += x  # unsync_line
"""
    r_u = find_check(analyze_source(unsync_src), "thread_safe", function="bad_write")
    assert r_u.outcome is Outcome.REFUTED
    assert r_u.reason_code is ReasonCode.UNSYNCHRONIZED_STATE
    assert r_u.location.line == marker_line(unsync_src, "unsync_line")

    cycle_src = """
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
    rep_c = analyze_source(cycle_src)
    assert find_check(rep_c, "thread_safe", function="t1").reason_code is ReasonCode.LOCK_ORDER_CYCLE
    assert find_check(rep_c, "thread_safe", function="t2").reason_code is ReasonCode.LOCK_ORDER_CYCLE

    self_deadlock_src = """
import threading
from guarantees import thread_safe

lock_a = threading.Lock()

@thread_safe
def self_lock() -> int:
    with lock_a:
        with lock_a:
            return 1
"""
    assert (
        find_check(analyze_source(self_deadlock_src), "thread_safe").reason_code
        is ReasonCode.SELF_DEADLOCK
    )

    disjoint_src = """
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
    rep_d = analyze_source(disjoint_src)
    assert find_check(rep_d, "thread_safe", function="w1").reason_code is ReasonCode.UNSYNCHRONIZED_STATE


def test_sanitized_must_analysis() -> None:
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
    rep = analyze_source(src)
    assert find_check(rep, "sanitized", function="safe_query").outcome is Outcome.VERIFIED
    assert find_check(rep, "sanitized", function="safe_shell").outcome is Outcome.VERIFIED

    b = find_check(rep, "sanitized", function="bypass_branch")
    assert b.outcome is Outcome.REFUTED
    assert b.reason_code is ReasonCode.UNSANITIZED_SINK
    assert b.location.line == marker_line(src, "bad_sql")

    assert find_check(rep, "sanitized", function="wrong_sanitizer").outcome is Outcome.REFUTED
    assert find_check(rep, "sanitized", function="mixed_raw_and_clean").outcome is Outcome.REFUTED


def test_no_leak_explicit_implicit_exception_and_smt_refinement() -> None:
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
    rep = analyze_source(src)
    assert find_check(rep, "no_leak", function="ignores_secret").outcome is Outcome.VERIFIED
    assert find_check(rep, "no_leak", function="overwrites_secret").outcome is Outcome.VERIFIED
    cancel = find_check(rep, "no_leak", function="cancels_secret")
    assert cancel.outcome is Outcome.VERIFIED
    assert cancel.proof_basis is ProofBasis.DEDUCTIVE_SMT

    dl = find_check(rep, "no_leak", function="direct_leak")
    assert dl.outcome is Outcome.REFUTED
    assert dl.counterexample is not None and dl.counterexample.witness_pair is not None

    assert find_check(rep, "no_leak", function="implicit_leak").outcome is Outcome.REFUTED
    assert find_check(rep, "no_leak", function="exception_leak").outcome is Outcome.REFUTED
    assert find_check(rep, "no_leak", function="log_leak").outcome is Outcome.REFUTED


def test_constant_time_branches_indices_divisors_and_smt_refinement() -> None:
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
    rep = analyze_source(src)
    assert find_check(rep, "constant_time", function="ok_arith").outcome is Outcome.VERIFIED
    assert find_check(rep, "constant_time", function="cancelled_branch").outcome is Outcome.VERIFIED
    assert find_check(rep, "constant_time", function="bad_branch").reason_code is ReasonCode.SECRET_BRANCH
    assert find_check(rep, "constant_time", function="bad_index").reason_code is ReasonCode.SECRET_INDEX
    assert find_check(rep, "constant_time", function="bad_divisor").reason_code is ReasonCode.SECRET_DIVISOR
    assert find_check(rep, "constant_time", function="bad_short_circuit").reason_code is ReasonCode.SECRET_BRANCH
