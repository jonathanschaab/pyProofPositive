"""Tests for class-attribute immutability checks, surviving-branch memory state, and bool exclusion from reshape constants."""

from __future__ import annotations

import textwrap

import pytest

from guarantees.analyzer.backends.concurrency import (
    _WorkspaceMutexIndex,
    _is_class_attr_immutable,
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
# Class/instance attribute immutability checks
# ---------------------------------------------------------------------------


_UNSAFE_ATTR_WRITES = [
    (
        "unpacking_write",
        textwrap.dedent(
            """
            class Holder:
                def __init__(self) -> None:
                    self.x = 0

                def mutate(self) -> None:
                    _, self.x = 1, []
            """
        ),
    ),
    (
        "for_target_write",
        textwrap.dedent(
            """
            class Holder:
                def __init__(self) -> None:
                    self.x = 0

                def mutate(self) -> None:
                    for self.x in [[1]]:
                        pass
            """
        ),
    ),
    (
        "with_as_write",
        textwrap.dedent(
            """
            class Holder:
                def __init__(self) -> None:
                    self.x = 0

                def mutate(self, cm) -> None:
                    with cm() as self.x:
                        pass
            """
        ),
    ),
    (
        "nested_fn_param_scope_leak",
        textwrap.dedent(
            """
            class Holder:
                def __init__(self) -> None:
                    self.x = 0

                def outer(self) -> None:
                    v = 1
                    def inner(v: list[int]) -> None:
                        self.x = v
                    inner([])
            """
        ),
    ),
    (
        "cross_receiver_binop_rebind",
        textwrap.dedent(
            """
            class Holder:
                def __init__(self) -> None:
                    self.x = 0

                def copy_scaled(self, other) -> None:
                    self.x = other.x * 2
            """
        ),
    ),
]


@pytest.mark.parametrize(("label", "class_src"), _UNSAFE_ATTR_WRITES)
def test_class_attr_immutable_rejects_unvetted_and_cross_scope_writes(
    label: str, class_src: str
) -> None:
    mod = parse_source(class_src, module_name="cls_imm_neg")
    idx = _make_mutex_index(mod)
    assert _is_class_attr_immutable((mod.module_name, "Holder"), "x", idx) is False, label


@pytest.mark.parametrize(("label", "class_src"), _UNSAFE_ATTR_WRITES)
def test_thread_safe_refutes_unlocked_alias_mutation_for_unsafe_attr_write(
    label: str, class_src: str
) -> None:
    src = f"""
import threading
from guarantees import thread_safe

LOCK = threading.Lock()
{class_src}
H: Holder = Holder()

@thread_safe()
def leak_and_mutate() -> None:
    with LOCK:
        alias = H.x
    alias[0] = 1
"""
    report = analyze_source(src)
    res = find_check(report, "thread_safe", function="leak_and_mutate")
    assert res.outcome is Outcome.REFUTED, label
    assert res.reason_code is ReasonCode.UNSYNCHRONIZED_STATE, label


_SAFE_ATTR_WRITES = [
    (
        "self_binop_update",
        textwrap.dedent(
            """
            class Holder:
                def __init__(self) -> None:
                    self.x = 0

                def inc(self) -> None:
                    self.x = self.x + 1
            """
        ),
    ),
    (
        "nested_fn_shadowing_with_immutable_local",
        textwrap.dedent(
            """
            class Holder:
                def __init__(self) -> None:
                    self.x = 0

                def outer(self) -> None:
                    v = []
                    def inner() -> None:
                        v = 1
                        self.x = v
                    inner()
            """
        ),
    ),
]


@pytest.mark.parametrize(("label", "class_src"), _SAFE_ATTR_WRITES)
def test_class_attr_immutable_accepts_safe_self_update_and_nested_immutable_local(
    label: str, class_src: str
) -> None:
    mod = parse_source(class_src, module_name="cls_imm_pos")
    idx = _make_mutex_index(mod)
    assert _is_class_attr_immutable((mod.module_name, "Holder"), "x", idx) is True, label


@pytest.mark.parametrize(("label", "class_src"), _SAFE_ATTR_WRITES)
def test_thread_safe_verifies_alias_read_for_immutable_attr(
    label: str, class_src: str
) -> None:
    src = f"""
import threading
from guarantees import thread_safe

LOCK = threading.Lock()
{class_src}
H: Holder = Holder()

@thread_safe()
def read_alias() -> None:
    with LOCK:
        alias = H.x
    alias[0] = 1
"""
    report = analyze_source(src)
    res = find_check(report, "thread_safe", function="read_alias")
    assert res.outcome is Outcome.VERIFIED, label


# ---------------------------------------------------------------------------
# Memory: preserve surviving branch state across unencodable early-return `if`
# ---------------------------------------------------------------------------


def test_max_memory_preserves_surviving_else_state_on_unencodable_early_return_if() -> None:
    src = textwrap.dedent(
        """
        from guarantees import max_memory

        @max_memory(bytes=512)
        def copy_fixed_buf(x: object) -> list[int]:
            if isinstance(x, str):
                return []
            else:
                buf: list[int] = [0] * 4
            return buf.copy()
        """
    )
    report = analyze_source(src)
    res = find_check(report, "max_memory", function="copy_fixed_buf")
    assert res.outcome is Outcome.VERIFIED


# ---------------------------------------------------------------------------
# Shapes: exclude bool values and bool parameters from integer const folding
# ---------------------------------------------------------------------------


def test_broadcast_safe_bool_literal_not_folded_for_reshape() -> None:
    src = textwrap.dedent(
        """
        from typing import Annotated, Any
        from guarantees import Shape, broadcast_safe

        @broadcast_safe
        def f(a: Annotated[Any, Shape(1)]) -> Annotated[Any, Shape(1)]:
            k = True
            return a.reshape((k,))
        """
    )
    res = find_check(analyze_source(src), "broadcast_safe", function="f")
    assert res.outcome is not Outcome.VERIFIED


def test_broadcast_safe_bool_param_eq_guard_not_refined_for_reshape() -> None:
    src = textwrap.dedent(
        """
        from typing import Annotated, Any
        from guarantees import Shape, broadcast_safe

        @broadcast_safe
        def f(b: bool, a: Annotated[Any, Shape(1)]) -> Annotated[Any, Shape(1)]:
            if b == 1:
                return a.reshape((b,))
            return a
        """
    )
    res = find_check(analyze_source(src), "broadcast_safe", function="f")
    assert res.outcome is not Outcome.VERIFIED


def test_broadcast_safe_int_literal_folded_for_reshape_verified() -> None:
    src = textwrap.dedent(
        """
        from typing import Annotated, Any
        from guarantees import Shape, broadcast_safe

        @broadcast_safe
        def f(a: Annotated[Any, Shape(1)]) -> Annotated[Any, Shape(1)]:
            k = 1
            return a.reshape((k,))
        """
    )
    res = find_check(analyze_source(src), "broadcast_safe", function="f")
    assert res.outcome is Outcome.VERIFIED
