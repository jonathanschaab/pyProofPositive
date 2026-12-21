"""Analyzer tests for lock-alias branch joins and `@no_io`-only stub handling under `@no_leak`."""

from __future__ import annotations

from pathlib import Path

import pytest

from guarantees.analyzer.engine import analyze_file, analyze_source
from guarantees.analyzer.results import Outcome, ReasonCode
from tests.conftest import find_check

# ---------------------------------------------------------------------------
# Concurrency: lock-alias joins preserve non-lock branch paths
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("fn_name", "src"),
    [
        (
            "if_else_nullcontext",
            """
import contextlib
import threading
from guarantees import thread_safe

LOCK = threading.Lock()
SHARED = 0

@thread_safe
def if_else_nullcontext(cond: bool) -> None:
    global SHARED
    if cond:
        lk = LOCK
    else:
        lk = contextlib.nullcontext()
    with lk:
        SHARED += 1
""",
        ),
        (
            "inline_ternary_nullcontext",
            """
import contextlib
import threading
from guarantees import thread_safe

LOCK = threading.Lock()
SHARED = 0

@thread_safe
def inline_ternary_nullcontext(cond: bool) -> None:
    global SHARED
    lk = LOCK if cond else contextlib.nullcontext()
    with lk:
        SHARED += 1
""",
        ),
        (
            "one_sided_if_lock",
            """
import threading
from guarantees import thread_safe

LOCK = threading.Lock()
SHARED = 0

@thread_safe
def one_sided_if_lock(cond: bool) -> None:
    global SHARED
    if cond:
        lk = LOCK
    with lk:
        SHARED += 1
""",
        ),
    ],
    ids=["if_else_nullcontext", "inline_ternary_nullcontext", "one_sided_if_lock"],
)
def test_thread_safe_marks_lock_alias_missing_on_other_branch_inconclusive(
    tmp_path: Path, fn_name: str, src: str
) -> None:
    (tmp_path / "contextlib.guarantees.pyi").write_text(
        "@pure\n"
        "@thread_safe\n"
        "def nullcontext() -> object: ...\n",
        encoding="utf-8",
    )
    mod = tmp_path / "app.py"
    mod.write_text(src, encoding="utf-8")
    report = analyze_file(mod)
    res = find_check(report, "thread_safe", function=fn_name)
    assert res.outcome is Outcome.INCONCLUSIVE
    assert res.reason_code is ReasonCode.DYNAMIC_LOCK


def test_thread_safe_verifies_lock_alias_bound_on_both_branches() -> None:
    src = """
import threading
from guarantees import thread_safe

LOCK = threading.Lock()
SHARED = 0

@thread_safe
def both_branches_same_lock(cond: bool) -> None:
    global SHARED
    if cond:
        lk = LOCK
    else:
        lk = LOCK
    with lk:
        SHARED += 1
"""
    report = analyze_source(src)
    res = find_check(report, "thread_safe", function="both_branches_same_lock")
    assert res.outcome is Outcome.VERIFIED


# ---------------------------------------------------------------------------
# Taint: `@no_io`-only stubs are inconclusive under `@no_leak`
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("fn_name", "body"),
    [
        (
            "direct_secret_arg",
            "    ext_mem.no_io_fn(secret)\n    return 0\n",
        ),
        (
            "secret_branch_implicit",
            "    if secret:\n        ext_mem.no_io_fn(0)\n    return 0\n",
        ),
        (
            "sorted_key_callback",
            "    _ = sorted([secret], key=ext_mem.no_io_fn)\n    return 0\n",
        ),
    ],
    ids=["direct_secret_arg", "secret_branch_implicit", "sorted_key_callback"],
)
def test_no_leak_inconclusive_for_no_io_only_stub(
    tmp_path: Path, fn_name: str, body: str
) -> None:
    (tmp_path / "ext_mem.guarantees.pyi").write_text(
        "@no_io\n"
        "def no_io_fn(val: int) -> int: ...\n",
        encoding="utf-8",
    )
    mod = tmp_path / "app.py"
    mod.write_text(
        "import ext_mem\n"
        "from guarantees import no_leak\n\n"
        "@no_leak(['secret'])\n"
        f"def {fn_name}(secret: int) -> int:\n"
        f"{body}",
        encoding="utf-8",
    )
    report = analyze_file(mod)
    res = find_check(report, "no_leak", function=fn_name)
    assert res.outcome is Outcome.INCONCLUSIVE
    assert res.reason_code is ReasonCode.MISSING_CALLEE_SPEC
    assert any("@no_io" in hint.message for hint in res.hints)


# ---------------------------------------------------------------------------
# Taint: bundled read-only stdlib stubs remain verified under `@no_leak`
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("fn_name", "src"),
    [
        (
            "call_time_time",
            """
import time
from guarantees import no_leak

@no_leak(["secret"])
def call_time_time(secret: int) -> float:
    _ = secret
    return time.time()
""",
        ),
        (
            "call_time_monotonic",
            """
import time
from guarantees import no_leak

@no_leak(["secret"])
def call_time_monotonic(secret: int) -> float:
    _ = secret
    return time.monotonic()
""",
        ),
        (
            "call_time_perf_counter",
            """
import time
from guarantees import no_leak

@no_leak(["secret"])
def call_time_perf_counter(secret: int) -> float:
    _ = secret
    return time.perf_counter()
""",
        ),
        (
            "call_builtin_id",
            """
from guarantees import no_leak

@no_leak(["secret"])
def call_builtin_id(secret: int) -> int:
    _ = id(secret)
    return 0
""",
        ),
        (
            "call_builtin_hash",
            """
from guarantees import no_leak

@no_leak(["secret"])
def call_builtin_hash(secret: int) -> int:
    _ = hash(secret)
    return 0
""",
        ),
        (
            "call_builtin_repr",
            """
from guarantees import no_leak

@no_leak(["secret"])
def call_builtin_repr(secret: int) -> int:
    _ = repr(secret)
    return 0
""",
        ),
        (
            "call_asyncio_sleep",
            """
import asyncio
from guarantees import no_leak

@no_leak(["secret"])
async def call_asyncio_sleep(secret: int) -> int:
    _ = secret
    await asyncio.sleep(0)
    return 0
""",
        ),
    ],
    ids=[
        "time_time",
        "time_monotonic",
        "time_perf_counter",
        "builtin_id",
        "builtin_hash",
        "builtin_repr",
        "asyncio_sleep",
    ],
)
def test_no_leak_verifies_bundled_read_only_stubs(fn_name: str, src: str) -> None:
    report = analyze_source(src)
    res = find_check(report, "no_leak", function=fn_name)
    assert res.outcome is Outcome.VERIFIED
