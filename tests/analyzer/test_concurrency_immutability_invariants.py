"""Tests for lexical scope isolation and binding-kind gating in concurrency immutability checks."""

from __future__ import annotations

import ast
import sys

import pytest

from guarantees.analyzer.backends.concurrency import (
    _collect_local_immutable_names,
    _is_global_init_immutable,
)
from guarantees.analyzer.engine import analyze_source
from guarantees.analyzer.parser import parse_source
from guarantees.analyzer.results import Outcome, ReasonCode
from tests.conftest import find_check


def _find_fn(tree: ast.Module, name: str) -> ast.FunctionDef | ast.AsyncFunctionDef:
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name:
            return node
    raise AssertionError(f"Function {name!r} not found")


# ---------------------------------------------------------------------------
# Nested function `global` scope isolation
# ---------------------------------------------------------------------------


def test_global_init_immutable_rejects_nested_global_assign_of_mutable_param() -> None:
    src = """
SHARED = 0

def outer():
    v = 1
    def inner(v: list[int]):
        global SHARED
        SHARED = v
    inner([])
"""
    mod = parse_source(src, module_name="nested_global_unsound")
    assert _is_global_init_immutable("SHARED", mod) is False


def test_thread_safe_refutes_race_via_nested_global_assign_shadowing_outer_immutable() -> None:
    src = """
import threading
from guarantees import thread_safe

LOCK = threading.Lock()
SHARED = 0

def outer():
    v = 1
    def inner(v: list[int]):
        global SHARED
        SHARED = v
    inner([])

@thread_safe()
def leak_and_mutate() -> None:
    with LOCK:
        alias = SHARED
    alias[0] = 1
"""
    report = analyze_source(src)
    res = find_check(report, "thread_safe", function="leak_and_mutate")
    assert res.outcome is Outcome.REFUTED
    assert res.reason_code is ReasonCode.UNSYNCHRONIZED_STATE


def test_global_init_immutable_allows_nested_global_assign_of_inner_immutable() -> None:
    src = """
SHARED = 0

def outer():
    v = []
    def inner():
        global SHARED
        v = 42
        SHARED = v
    inner()
"""
    mod = parse_source(src, module_name="nested_global_sound")
    assert _is_global_init_immutable("SHARED", mod) is True


def test_thread_safe_verifies_when_nested_global_assigns_inner_immutable() -> None:
    src = """
import threading
from guarantees import thread_safe

LOCK = threading.Lock()
SHARED = 0

def outer():
    v = []
    def inner():
        global SHARED
        v = 42
        SHARED = v
    inner()

@thread_safe()
def read_shared() -> int:
    with LOCK:
        alias = SHARED
    return alias + 1
"""
    report = analyze_source(src)
    res = find_check(report, "thread_safe", function="read_shared")
    assert res.outcome is Outcome.VERIFIED


# ---------------------------------------------------------------------------
# Class body `global` declarations
# ---------------------------------------------------------------------------


def test_global_init_immutable_rejects_class_body_global_rebind() -> None:
    src = """
SHARED = 0

class Mutator:
    global SHARED
    SHARED = []
"""
    mod = parse_source(src, module_name="class_global_rebind")
    assert _is_global_init_immutable("SHARED", mod) is False


def test_thread_safe_refutes_race_after_class_body_global_rebind() -> None:
    src = """
import threading
from guarantees import thread_safe

LOCK = threading.Lock()
SHARED = 0

class Mutator:
    global SHARED
    SHARED = []

@thread_safe()
def read_and_mutate() -> None:
    with LOCK:
        alias = SHARED
    alias[0] = 1
"""
    report = analyze_source(src)
    res = find_check(report, "thread_safe", function="read_and_mutate")
    assert res.outcome is Outcome.REFUTED
    assert res.reason_code is ReasonCode.UNSYNCHRONIZED_STATE


# ---------------------------------------------------------------------------
# Shadowed `range` builtin in `for` loop targets
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("label", "src"),
    [
        (
            "local_def_before_loop",
            """
def f():
    def range(n):
        return [[]]
    for x in range(1):
        pass
""",
        ),
        (
            "local_def_after_loop",
            """
def f():
    for x in range(1):
        pass
    def range(n):
        return [[]]
""",
        ),
        (
            "module_def_shadow",
            """
def range(n):
    return [[]]

def f():
    for x in range(1):
        pass
""",
        ),
        (
            "param_shadow",
            """
def f(range):
    for x in range(1):
        pass
""",
        ),
    ],
)
@pytest.mark.parametrize("pass_scope", [True, False])
def test_local_immutable_names_rejects_for_target_when_range_shadowed(
    label: str, src: str, pass_scope: bool
) -> None:
    mod = parse_source(src, module_name="shadowed_range")
    assert mod.tree is not None
    fn = _find_fn(mod.tree, "f")
    if not pass_scope and label == "module_def_shadow":
        # Without ModuleScope, module-level shadowing is outside fn.body.
        pytest.skip("Module-level shadowing requires ModuleScope")
    scope = mod.scope if pass_scope else None
    scope_id = id(fn) if pass_scope else None
    imm = _collect_local_immutable_names(fn, scope=scope, scope_id=scope_id)
    assert "x" not in imm, label


def test_local_immutable_names_accepts_unshadowed_range_for_target() -> None:
    src = """
def f():
    for x in range(10):
        pass
"""
    mod = parse_source(src, module_name="builtin_range")
    assert mod.tree is not None
    fn = _find_fn(mod.tree, "f")
    imm = _collect_local_immutable_names(fn, scope=mod.scope, scope_id=id(fn))
    assert "x" in imm


# ---------------------------------------------------------------------------
# Non-value local bindings: import, from-import, del, and PEP 695 type alias
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("label", "rebind_stmt"),
    [
        ("import_alias", "import json as x"),
        ("import_from_alias", "from json import loads as x"),
        ("delete_local", "del x"),
        ("delete_tuple", "del (x,)"),
    ],
)
@pytest.mark.parametrize("pass_scope", [True, False])
def test_local_immutable_names_rejects_non_value_rebinds(
    label: str, rebind_stmt: str, pass_scope: bool
) -> None:
    src = f"""
def f():
    x = 1
    {rebind_stmt}
"""
    mod = parse_source(src, module_name="local_non_value_rebind")
    assert mod.tree is not None
    fn = _find_fn(mod.tree, "f")
    scope = mod.scope if pass_scope else None
    scope_id = id(fn) if pass_scope else None
    imm = _collect_local_immutable_names(fn, scope=scope, scope_id=scope_id)
    assert "x" not in imm, label


@pytest.mark.skipif(sys.version_info < (3, 12), reason="PEP 695 type statement requires Python 3.12+")
@pytest.mark.parametrize("pass_scope", [True, False])
def test_local_immutable_names_rejects_type_alias_rebind(pass_scope: bool) -> None:
    src = """
def f():
    x = 1
    type x = list[int]
"""
    mod = parse_source(src, module_name="local_type_alias_rebind")
    assert mod.tree is not None
    fn = _find_fn(mod.tree, "f")
    scope = mod.scope if pass_scope else None
    scope_id = id(fn) if pass_scope else None
    imm = _collect_local_immutable_names(fn, scope=scope, scope_id=scope_id)
    assert "x" not in imm


def test_global_init_immutable_rejects_local_import_rebind_via_global() -> None:
    src = """
SHARED = 0

def helper():
    global SHARED
    SHARED = 1
    import json as SHARED
"""
    mod = parse_source(src, module_name="global_import_rebind")
    assert _is_global_init_immutable("SHARED", mod) is False
