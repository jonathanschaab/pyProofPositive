"""Soundness tests for concurrency global-binding/builtin-shadow analysis and match-pattern taint propagation."""

from __future__ import annotations

import pytest

from guarantees.analyzer.backends.concurrency import _is_global_init_immutable
from guarantees.analyzer.engine import analyze_source
from guarantees.analyzer.parser import parse_source
from guarantees.analyzer.results import Outcome, ReasonCode
from tests.conftest import find_check


# ---------------------------------------------------------------------------
# 1. Concurrency: global rebinding constructs inside functions
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("label", "rebind_stmt"),
    [
        ("for_target", "    for G in xs:\n        pass"),
        ("async_for_target", "    async for G in xs:\n        pass"),
        ("with_target", "    with cm() as G:\n        pass"),
        ("async_with_target", "    async with cm() as G:\n        pass"),
        ("except_handler", "    try:\n        pass\n    except Exception as G:\n        pass"),
        ("function_def", "    def G() -> None:\n        pass"),
        ("async_function_def", "    async def G() -> None:\n        pass"),
        ("import_alias", "    import os as G"),
        ("import_from_alias", "    from os import path as G"),
    ],
)
def test_global_rebound_in_function_by_binding_construct_is_refuted(
    label: str, rebind_stmt: str
) -> None:
    is_async = label.startswith("async_")
    prefix = "async def" if is_async else "def"
    src = f"""
import threading
from guarantees import thread_safe

LOCK = threading.Lock()
G = 0

{prefix} rebind(xs: object, cm: object) -> None:
    global G
{rebind_stmt}

@thread_safe
def read_global_alias() -> object:
    with LOCK:
        local = G
    return local
"""
    report = analyze_source(src)
    res = find_check(report, "thread_safe", function="read_global_alias")
    assert res.outcome is Outcome.REFUTED, label
    assert res.reason_code is ReasonCode.UNSYNCHRONIZED_STATE, label


def test_global_rebound_in_function_by_class_def_is_not_immutable() -> None:
    src = """
G = 0

def rebind() -> None:
    global G
    class G:
        pass
"""
    mod = parse_source(src, filename="<test>")
    assert _is_global_init_immutable("G", mod) is False


def test_global_rebound_via_for_target_aliased_and_written_outside_lock_is_refuted() -> None:
    src = """
import threading
from guarantees import thread_safe

LOCK = threading.Lock()
G = 0

def rebind(xs: object) -> None:
    global G
    for G in xs:
        pass

@thread_safe
def mutate_alias_outside_lock() -> None:
    with LOCK:
        local = G
    local[0] = 1
"""
    report = analyze_source(src)
    res = find_check(report, "thread_safe", function="mutate_alias_outside_lock")
    assert res.outcome is Outcome.REFUTED
    assert res.reason_code is ReasonCode.UNSYNCHRONIZED_STATE


# ---------------------------------------------------------------------------
# 2. Concurrency: builtin shadowing in immutable-rebind checks
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("label", "shadow_setup", "rebind_expr"),
    [
        ("module_shadow_int", "int = make_list", "G = int(x)"),
        ("module_shadow_int_nested", "int = make_list", "G = (int(x), 1)"),
        ("module_shadow_str_in_tuple", "str = make_list", "G = tuple(str(x))"),
        ("module_shadow_len", "len = make_list", "G = len(x)"),
    ],
)
def test_global_rebound_via_module_shadowed_builtin_is_refuted(
    label: str, shadow_setup: str, rebind_expr: str
) -> None:
    src = f"""
import threading
from guarantees import thread_safe

LOCK = threading.Lock()
G = 0

def make_list(x: object) -> list[object]:
    return [x]

{shadow_setup}

def rebind(x: object) -> None:
    global G
    {rebind_expr}

@thread_safe
def read_global_alias() -> object:
    with LOCK:
        local = G
    return local
"""
    report = analyze_source(src)
    res = find_check(report, "thread_safe", function="read_global_alias")
    assert res.outcome is Outcome.REFUTED, label
    assert res.reason_code is ReasonCode.UNSYNCHRONIZED_STATE, label


def test_global_rebound_via_unshadowed_int_stays_verified() -> None:
    src = """
import threading
from guarantees import thread_safe

LOCK = threading.Lock()
G = 0

def rebind(x: object) -> None:
    global G
    G = int(x)

@thread_safe
def read_global_alias() -> object:
    with LOCK:
        local = G
    return local
"""
    report = analyze_source(src)
    res = find_check(report, "thread_safe", function="read_global_alias")
    assert res.outcome is Outcome.VERIFIED


# ---------------------------------------------------------------------------
# 3. Taint: secret expressions inside match patterns
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("label", "case_pattern"),
    [
        ("match_value_attr", "case box.secret:"),
        ("match_mapping_key", "case {box.secret: _}:"),
        ("match_mapping_value", "case {'k': box.secret}:"),
        ("match_sequence", "case [box.secret, _]:"),
        ("match_class_cls", "case box.secret():"),
        ("match_class_kwd", "case object(a=box.secret):"),
        ("match_or", "case 0 | box.secret:"),
        ("match_as", "case box.secret as matched:"),
    ],
)
def test_match_pattern_secret_refutes_no_leak(label: str, case_pattern: str) -> None:
    src = f"""
from guarantees import no_leak

@no_leak(["box"])
def f(pub: object, box: object) -> int:
    match pub:
        {case_pattern}
            return 1
    return 0
"""
    report = analyze_source(src)
    res = find_check(report, "no_leak", function="f")
    assert res.outcome is Outcome.REFUTED, label
    assert res.reason_code is ReasonCode.IMPLICIT_SECRET_LEAK, label


@pytest.mark.parametrize(
    ("label", "case_pattern"),
    [
        ("match_value_attr", "case box.secret:"),
        ("match_mapping_key", "case {box.secret: _}:"),
        ("match_sequence", "case [box.secret, _]:"),
        ("match_class_cls", "case box.secret():"),
        ("match_or", "case 0 | box.secret:"),
        ("match_as", "case box.secret as matched:"),
    ],
)
def test_match_pattern_secret_refutes_constant_time(label: str, case_pattern: str) -> None:
    src = f"""
from guarantees import constant_time

@constant_time(["box"])
def f(pub: object, box: object) -> int:
    match pub:
        {case_pattern}
            return 1
    return 0
"""
    report = analyze_source(src)
    res = find_check(report, "constant_time", function="f")
    assert res.outcome is Outcome.REFUTED, label
    assert res.reason_code is ReasonCode.SECRET_BRANCH, label


def test_match_pattern_public_attr_verifies_no_leak_and_constant_time() -> None:
    src = """
from guarantees import constant_time, no_leak

@no_leak(["secret"])
@constant_time(["secret"])
def f(pub: object, secret: int, box: object) -> int:
    match pub:
        case box.public_tag:
            return 1
    return 0
"""
    report = analyze_source(src)
    assert find_check(report, "no_leak", function="f").outcome is Outcome.VERIFIED
    assert find_check(report, "constant_time", function="f").outcome is Outcome.VERIFIED


# ---------------------------------------------------------------------------
# 4. Shapes: in-place matmul (`@=`) rebinds target shape
# ---------------------------------------------------------------------------


def test_inplace_matmul_broadcast_safe_rebinds_shape_and_matches_target_dim() -> None:
    src = """
from typing import Annotated, Any
from guarantees import Shape, broadcast_safe

@broadcast_safe
def matmul_then_add_matching(
    x: Annotated[Any, Shape("B", "M")],
    w: Annotated[Any, Shape("M", "N")],
    y: Annotated[Any, Shape("B", "N")],
) -> Any:
    x @= w
    return x + y
"""
    report = analyze_source(src)
    res = find_check(report, "broadcast_safe", function="matmul_then_add_matching")
    assert res.outcome is Outcome.VERIFIED


def test_inplace_matmul_broadcast_safe_return_verifies() -> None:
    src = """
from typing import Annotated, Any
from guarantees import Shape, broadcast_safe

@broadcast_safe
def matmul_rebind_return(
    x: Annotated[Any, Shape("B", "M")],
    w: Annotated[Any, Shape("M", "N")],
) -> Any:
    x @= w
    return x
"""
    report = analyze_source(src)
    res = find_check(report, "broadcast_safe", function="matmul_rebind_return")
    assert res.outcome is Outcome.VERIFIED


def test_inplace_matmul_broadcast_safe_rejects_old_shape_when_dims_differ() -> None:
    src = """
from typing import Annotated, Any
from guarantees import Shape, broadcast_safe

@broadcast_safe
def matmul_then_add_stale(
    x: Annotated[Any, Shape("B", "M")],
    w: Annotated[Any, Shape("M", "N")],
    z: Annotated[Any, Shape("B", "M")],
) -> Any:
    x @= w
    return x + z
"""
    report = analyze_source(src)
    res = find_check(report, "broadcast_safe", function="matmul_then_add_stale")
    assert res.outcome is Outcome.REFUTED
    assert res.reason_code is ReasonCode.BROADCAST_INCOMPATIBLE
