"""Soundness tests for callee exception lock leaks, instance-lock return remapping,
stub mutation defaults, and relative imports inside ``__init__.py`` packages."""

from __future__ import annotations

import ast
from pathlib import Path

from guarantees.analyzer import analyze_paths
from guarantees.analyzer.backends.concurrency import check_thread_safe_all
from guarantees.analyzer.callgraph import CallGraph
from guarantees.analyzer.engine import analyze_source
from guarantees.analyzer.parser import parse_source
from guarantees.analyzer.results import Outcome, ReasonCode
from guarantees.analyzer.scope import build_module_scope
from tests.conftest import find_check


# ---------------------------------------------------------------------------
# Uncaught-exception lock leaks inside helper callees
# ---------------------------------------------------------------------------


def test_helper_acquire_div_release_reports_unmatched_lock_in_caller() -> None:
    src = """
import threading
from guarantees import thread_safe

LOCK: threading.Lock = threading.Lock()

def _helper(y: int) -> int:
    LOCK.acquire()
    val = 1 // y
    LOCK.release()
    return val

@thread_safe
def caller(y: int) -> int:
    return _helper(y)
"""
    report = analyze_source(src)
    res = find_check(report, "thread_safe", function="caller")
    assert res.outcome is Outcome.REFUTED
    assert res.reason_code is ReasonCode.UNMATCHED_LOCK


def test_helper_acquire_explicit_raise_reports_unmatched_lock_in_caller() -> None:
    src = """
import threading
from guarantees import thread_safe

LOCK: threading.Lock = threading.Lock()

def _helper(flag: bool) -> None:
    LOCK.acquire()
    if flag:
        raise ValueError("boom")
    LOCK.release()

@thread_safe
def caller(flag: bool) -> None:
    _helper(flag)
"""
    report = analyze_source(src)
    res = find_check(report, "thread_safe", function="caller")
    assert res.outcome is Outcome.REFUTED
    assert res.reason_code is ReasonCode.UNMATCHED_LOCK


def test_chained_helper_exception_leak_reports_unmatched_lock_in_caller() -> None:
    src = """
import threading
from guarantees import thread_safe

LOCK: threading.Lock = threading.Lock()

def _h2(y: int) -> int:
    LOCK.acquire()
    val = 1 // y
    LOCK.release()
    return val

def _h1(y: int) -> int:
    return _h2(y)

@thread_safe
def caller(y: int) -> int:
    return _h1(y)
"""
    report = analyze_source(src)
    res = find_check(report, "thread_safe", function="caller")
    assert res.outcome is Outcome.REFUTED
    assert res.reason_code is ReasonCode.UNMATCHED_LOCK


def test_helper_with_lock_around_div_verifies_caller() -> None:
    src = """
import threading
from guarantees import thread_safe

LOCK: threading.Lock = threading.Lock()

def _helper(y: int) -> int:
    with LOCK:
        val = 1 // y
    return val

@thread_safe
def caller(y: int) -> int:
    return _helper(y)
"""
    report = analyze_source(src)
    res = find_check(report, "thread_safe", function="caller")
    assert res.outcome is Outcome.VERIFIED


def test_caller_finally_releases_preacquired_lock_across_raising_helper() -> None:
    src = """
import threading
from guarantees import thread_safe

LOCK: threading.Lock = threading.Lock()

def _helper(y: int) -> int:
    return 1 // y

@thread_safe
def caller(y: int) -> int:
    LOCK.acquire()
    try:
        val = _helper(y)
    finally:
        LOCK.release()
    return val
"""
    report = analyze_source(src)
    res = find_check(report, "thread_safe", function="caller")
    assert res.outcome is Outcome.VERIFIED


def test_caller_with_outer_lock_still_reports_inner_helper_leak() -> None:
    src = """
import threading
from guarantees import thread_safe

OUTER: threading.Lock = threading.Lock()
INNER: threading.Lock = threading.Lock()

def _helper(y: int) -> int:
    INNER.acquire()
    val = 1 // y
    INNER.release()
    return val

@thread_safe
def caller(y: int) -> int:
    with OUTER:
        val = _helper(y)
    return val
"""
    report = analyze_source(src)
    res = find_check(report, "thread_safe", function="caller")
    assert res.outcome is Outcome.REFUTED
    assert res.reason_code is ReasonCode.UNMATCHED_LOCK
    assert "INNER" in res.message
    assert "OUTER" not in res.message


# ---------------------------------------------------------------------------
# Newly acquired instance-lock remapping on callee return
# ---------------------------------------------------------------------------


def test_helper_acquiring_instance_lock_remaps_back_for_caller_release() -> None:
    src = """
import threading
from guarantees import thread_safe

class Account:
    lock: threading.Lock
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.balance = 0

def _lock(acc: Account) -> None:
    acc.lock.acquire()

@thread_safe
def update(other: Account) -> None:
    _lock(other)
    other.lock.release()
"""
    mod = parse_source(src)
    results = check_thread_safe_all(CallGraph.build([mod]))
    res = next(r for r in results.values() if r.function == "update")
    assert res.outcome is Outcome.VERIFIED


def test_helper_acquiring_instance_lock_without_caller_release_refuted() -> None:
    src = """
import threading
from guarantees import thread_safe

class Account:
    lock: threading.Lock
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.balance = 0

def _lock(acc: Account) -> None:
    acc.lock.acquire()

@thread_safe
def update_leak(other: Account) -> None:
    _lock(other)
    other.balance += 1
"""
    mod = parse_source(src)
    results = check_thread_safe_all(CallGraph.build([mod]))
    res = next(r for r in results.values() if r.function == "update_leak")
    assert res.outcome is Outcome.REFUTED
    assert res.reason_code is ReasonCode.UNMATCHED_LOCK


# ---------------------------------------------------------------------------
# Fail-closed mutation semantics for stubs without purity markers
# ---------------------------------------------------------------------------


def test_io_only_stub_on_shared_list_under_disjoint_locks_refuted(tmp_path: Path) -> None:
    (tmp_path / "ext_io.guarantees.pyi").write_text(
        "@io\ndef emit(items: list[int]) -> None: ...\n",
        encoding="utf-8",
    )
    app = tmp_path / "app.py"
    app.write_text(
        """
import threading
import ext_io
from guarantees import thread_safe

LOCK_A = threading.Lock()
LOCK_B = threading.Lock()
SHARED_LIST: list[int] = [1, 2]

@thread_safe
def writer_a() -> None:
    with LOCK_A:
        ext_io.emit(SHARED_LIST)

@thread_safe
def writer_b() -> None:
    with LOCK_B:
        ext_io.emit(SHARED_LIST)
""",
        encoding="utf-8",
    )
    report = analyze_paths([app])
    ra = find_check(report, "thread_safe", function="writer_a")
    rb = find_check(report, "thread_safe", function="writer_b")
    assert ra.outcome is Outcome.REFUTED
    assert ra.reason_code is ReasonCode.UNSYNCHRONIZED_STATE
    assert rb.outcome is Outcome.REFUTED
    assert rb.reason_code is ReasonCode.UNSYNCHRONIZED_STATE


def test_read_only_stub_on_shared_list_under_disjoint_locks_verified(tmp_path: Path) -> None:
    (tmp_path / "ext_ro.guarantees.pyi").write_text(
        "@read_only\ndef inspect(items: list[int]) -> int: ...\n",
        encoding="utf-8",
    )
    app = tmp_path / "app.py"
    app.write_text(
        """
import threading
import ext_ro
from guarantees import thread_safe

LOCK_A = threading.Lock()
LOCK_B = threading.Lock()
SHARED_LIST: list[int] = [1, 2]

@thread_safe
def reader_a() -> int:
    with LOCK_A:
        n = ext_ro.inspect(SHARED_LIST)
    return n

@thread_safe
def reader_b() -> int:
    with LOCK_B:
        n = ext_ro.inspect(SHARED_LIST)
    return n
""",
        encoding="utf-8",
    )
    report = analyze_paths([app])
    assert find_check(report, "thread_safe", function="reader_a").outcome is Outcome.VERIFIED
    assert find_check(report, "thread_safe", function="reader_b").outcome is Outcome.VERIFIED


# ---------------------------------------------------------------------------
# Relative imports inside __init__.py packages
# ---------------------------------------------------------------------------


def test_build_module_scope_resolves_relative_imports_in_package_init() -> None:
    src = """
from . import helpers
from .helpers import fn
from .. import sibling
from . import *
"""
    tree = ast.parse(src, filename="pkg/sub/__init__.py")
    scope = build_module_scope(tree, src, "pkg/sub/__init__.py", "pkg.sub", is_package=True)
    aliases = scope.module_scope().import_aliases
    assert aliases["helpers"] == "pkg.sub.helpers"
    assert aliases["fn"] == "pkg.sub.helpers.fn"
    assert aliases["sibling"] == "pkg.sibling"
    assert scope.module_scope().star_import_records[0].module == "pkg.sub"


def test_build_module_scope_preserves_relative_imports_for_non_package_module() -> None:
    src = """
from . import helpers
from .helpers import fn
from .. import sibling
"""
    tree = ast.parse(src, filename="pkg/sub/mod.py")
    scope = build_module_scope(tree, src, "pkg/sub/mod.py", "pkg.sub.mod", is_package=False)
    aliases = scope.module_scope().import_aliases
    assert aliases["helpers"] == "pkg.sub.helpers"
    assert aliases["fn"] == "pkg.sub.helpers.fn"
    assert aliases["sibling"] == "pkg.sibling"


def test_parse_source_sets_is_package_from_filename() -> None:
    pkg_mod = parse_source("from . import helpers\n", filename="pkg/sub/__init__.py", module_name="pkg.sub")
    assert pkg_mod.is_package is True
    assert pkg_mod.scope is not None
    assert pkg_mod.scope.module_scope().import_aliases["helpers"] == "pkg.sub.helpers"

    reg_mod = parse_source("from . import helpers\n", filename="pkg/sub/mod.py", module_name="pkg.sub.mod")
    assert reg_mod.is_package is False


def test_analyze_paths_resolves_relative_imports_inside_nested_package_init(tmp_path: Path) -> None:
    pkg = tmp_path / "pkg"
    sub = pkg / "sub"
    sub.mkdir(parents=True)

    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "sibling.py").write_text(
        """
from guarantees import pure

@pure
def sib_add(x: int) -> int:
    return x + 10
""",
        encoding="utf-8",
    )
    (sub / "helpers.py").write_text(
        """
from guarantees import pure

@pure
def fn(x: int) -> int:
    return x * 2
""",
        encoding="utf-8",
    )
    (sub / "__init__.py").write_text(
        """
from guarantees import pure
from . import helpers
from .helpers import fn
from .. import sibling

@pure
def combine(x: int) -> int:
    return helpers.fn(x) + fn(x) + sibling.sib_add(x)
""",
        encoding="utf-8",
    )

    report = analyze_paths([pkg])
    res = find_check(report, "pure", function="combine")
    assert res.outcome is Outcome.VERIFIED
