"""Analyzer tests for impure/effectless stubs, inline lock exception routing, and loop-else exits."""

from __future__ import annotations

from pathlib import Path

import pytest

from guarantees.analyzer.engine import analyze_file, analyze_source
from guarantees.analyzer.results import Outcome, ReasonCode
from tests.conftest import find_check


# ---------------------------------------------------------------------------
# Taint: @impure stubs and stubs missing all effect declarations
# ---------------------------------------------------------------------------


def test_no_leak_refutes_secret_argument_to_impure_stub(tmp_path: Path) -> None:
    (tmp_path / "ext_cache.guarantees.pyi").write_text(
        "@impure\n"
        "@no_io\n"
        "def set_cache(val: int) -> None: ...\n",
        encoding="utf-8",
    )
    mod = tmp_path / "app.py"
    mod.write_text(
        "import ext_cache\n"
        "from guarantees import no_leak\n\n"
        "@no_leak(['secret'])\n"
        "def store(secret: int) -> int:\n"
        "    ext_cache.set_cache(secret)\n"
        "    return 0\n",
        encoding="utf-8",
    )
    report = analyze_file(mod)
    res = find_check(report, "no_leak", function="store")
    assert res.outcome is Outcome.REFUTED
    assert res.reason_code is ReasonCode.SECRET_LEAK


def test_no_leak_refutes_implicit_flow_to_impure_stub(tmp_path: Path) -> None:
    (tmp_path / "ext_cache.guarantees.pyi").write_text(
        "@impure\n"
        "@no_io\n"
        "def set_cache(val: int) -> None: ...\n",
        encoding="utf-8",
    )
    mod = tmp_path / "app.py"
    mod.write_text(
        "import ext_cache\n"
        "from guarantees import no_leak\n\n"
        "@no_leak(['secret'])\n"
        "def store_cond(secret: int) -> int:\n"
        "    if secret:\n"
        "        ext_cache.set_cache(0)\n"
        "    return 0\n",
        encoding="utf-8",
    )
    report = analyze_file(mod)
    res = find_check(report, "no_leak", function="store_cond")
    assert res.outcome is Outcome.REFUTED
    assert res.reason_code is ReasonCode.IMPLICIT_SECRET_LEAK


def test_no_leak_refutes_secret_branch_calling_bundled_impure_stub() -> None:
    src = """
import random
from guarantees import no_leak

@no_leak(["secret"])
def sample_on_secret(secret: bool) -> float:
    if secret:
        return random.random()
    return 0.0
"""
    report = analyze_source(src)
    res = find_check(report, "no_leak", function="sample_on_secret")
    assert res.outcome is Outcome.REFUTED
    assert res.reason_code is ReasonCode.IMPLICIT_SECRET_LEAK


def test_no_leak_inconclusive_for_stub_missing_effect_declarations(tmp_path: Path) -> None:
    (tmp_path / "ext_helper.guarantees.pyi").write_text(
        "@no_raise()\n"
        "def mystery(val: int) -> int: ...\n",
        encoding="utf-8",
    )
    mod = tmp_path / "app.py"
    mod.write_text(
        "import ext_helper\n"
        "from guarantees import no_leak\n\n"
        "@no_leak(['secret'])\n"
        "def call_mystery(secret: int) -> int:\n"
        "    ext_helper.mystery(secret)\n"
        "    return 0\n",
        encoding="utf-8",
    )
    report = analyze_file(mod)
    res = find_check(report, "no_leak", function="call_mystery")
    assert res.outcome is Outcome.INCONCLUSIVE
    assert res.reason_code is ReasonCode.MISSING_CALLEE_SPEC


def test_no_leak_refutes_impure_stub_callback(tmp_path: Path) -> None:
    (tmp_path / "ext_cache.guarantees.pyi").write_text(
        "@impure\n"
        "@no_io\n"
        "def set_cache(val: int) -> None: ...\n",
        encoding="utf-8",
    )
    mod = tmp_path / "app.py"
    mod.write_text(
        "import ext_cache\n"
        "from guarantees import no_leak\n\n"
        "@no_leak(['secret'])\n"
        "def via_sorted_key(secret: int) -> int:\n"
        "    _ = sorted([secret], key=ext_cache.set_cache)\n"
        "    return 0\n",
        encoding="utf-8",
    )
    report = analyze_file(mod)
    res = find_check(report, "no_leak", function="via_sorted_key")
    assert res.outcome is Outcome.REFUTED
    assert res.reason_code is ReasonCode.SECRET_LEAK


def test_no_leak_allows_local_receiver_only_container_mutator() -> None:
    src = """
from guarantees import no_leak

@no_leak(["secret"])
def local_append(secret: int) -> int:
    buf: list[int] = []
    buf.append(secret)
    return 0
"""
    report = analyze_source(src)
    res = find_check(report, "no_leak", function="local_append")
    assert res.outcome is Outcome.VERIFIED


# ---------------------------------------------------------------------------
# Concurrency: inline lock acquire before subexpression exception
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("fn_name", "src"),
    [
        (
            "boolop_div_leak",
            """
import threading
from guarantees import thread_safe

LOCK: threading.Lock = threading.Lock()

@thread_safe
def boolop_div_leak(y: int) -> bool:
    ok = LOCK.acquire() and (1 // y > 0)
    LOCK.release()
    return ok
""",
        ),
        (
            "list_subscript_leak",
            """
import threading
from guarantees import thread_safe

LOCK: threading.Lock = threading.Lock()

@thread_safe
def list_subscript_leak(arr: list[int], i: int) -> list[int]:
    vals = [LOCK.acquire(), arr[i]]
    LOCK.release()
    return vals
""",
        ),
        (
            "call_arg_div_leak",
            """
import threading
from guarantees import pure, thread_safe

LOCK: threading.Lock = threading.Lock()

@pure
def helper(flag: bool, q: int) -> int:
    return q if flag else 0

@thread_safe
def call_arg_div_leak(y: int) -> int:
    res = helper(LOCK.acquire(), 1 // y)
    LOCK.release()
    return res
""",
        ),
    ],
    ids=["boolop_div", "list_subscript", "call_arg_div"],
)
def test_thread_safe_refutes_inline_lock_leak_on_subexpression_exception(
    fn_name: str, src: str
) -> None:
    report = analyze_source(src)
    res = find_check(report, "thread_safe", function=fn_name)
    assert res.outcome is Outcome.REFUTED


def test_thread_safe_verifies_inline_lock_acquire_protected_by_finally() -> None:
    src = """
import threading
from guarantees import thread_safe

LOCK: threading.Lock = threading.Lock()

@thread_safe
def safe_boolop(y: int) -> bool:
    try:
        ok = LOCK.acquire() and (1 // y > 0)
    finally:
        LOCK.release()
    return ok
"""
    report = analyze_source(src)
    res = find_check(report, "thread_safe", function="safe_boolop")
    assert res.outcome is Outcome.VERIFIED


# ---------------------------------------------------------------------------
# Gatekeeper: loop-else break/continue exits enclosing loop in except handler
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("fn_name", "src"),
    [
        (
            "for_else_break",
            """
from guarantees import pure

@pure
def for_else_break() -> int:
    for _ in range(1):
        try:
            x = 1
        except Exception:
            for _ in range(0):
                pass
            else:
                break
            raise
    return 0
""",
        ),
        (
            "for_else_continue",
            """
from guarantees import pure

@pure
def for_else_continue() -> int:
    for _ in range(1):
        try:
            x = 1
        except Exception:
            for _ in range(0):
                pass
            else:
                continue
            raise
    return 0
""",
        ),
        (
            "while_else_break",
            """
from guarantees import pure

@pure
def while_else_break() -> int:
    for _ in range(1):
        try:
            x = 1
        except Exception:
            while False:
                pass
            else:
                break
            raise
    return 0
""",
        ),
    ],
    ids=["for_else_break", "for_else_continue", "while_else_break"],
)
def test_gatekeeper_rejects_broad_except_escaped_via_loop_else(fn_name: str, src: str) -> None:
    report = analyze_source(src)
    res = find_check(report, "pure", function=fn_name)
    assert res.outcome is Outcome.INCONCLUSIVE
    assert res.reason_code is ReasonCode.BROAD_EXCEPT


def test_gatekeeper_allows_inner_loop_body_break_before_reraise() -> None:
    src = """
from guarantees import pure

@pure
def inner_body_break() -> int:
    for _ in range(1):
        try:
            x = 1
        except Exception:
            for _ in range(0):
                break
            raise
    return 0
"""
    report = analyze_source(src)
    res = find_check(report, "pure", function="inner_body_break")
    assert res.outcome is Outcome.VERIFIED
