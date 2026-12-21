"""Tests for subclass/mixin class-body attribute immutability and recursion pre-raise guards."""

from __future__ import annotations

import textwrap

import pytest

from guarantees.analyzer.backends.concurrency import (
    _is_class_attr_immutable,
    _WorkspaceMutexIndex,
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
# Subclass and mixin class-body attribute bindings
# ---------------------------------------------------------------------------


_UNSAFE_HIERARCHY_ATTR_BINDINGS = [
    (
        "subclass_mutable_override",
        textwrap.dedent(
            """
            class Holder:
                x = 0

            class Sub(Holder):
                x = []
            """
        ),
    ),
    (
        "mixin_mutable_override",
        textwrap.dedent(
            """
            class Holder:
                x = 0

            class Mixin:
                x = []

            class Sub(Holder, Mixin):
                pass
            """
        ),
    ),
    (
        "mixin_property_override",
        textwrap.dedent(
            """
            class Holder:
                x = 0

            class Mixin:
                @property
                def x(self):
                    return []

            class Sub(Holder, Mixin):
                pass
            """
        ),
    ),
    (
        "subclass_mutable_annotation_only",
        textwrap.dedent(
            """
            class Holder:
                x = 0

            class Sub(Holder):
                x: list[int]
            """
        ),
    ),
]


@pytest.mark.parametrize(("label", "class_src"), _UNSAFE_HIERARCHY_ATTR_BINDINGS)
def test_class_attr_immutable_rejects_subclass_and_mixin_bindings(
    label: str, class_src: str
) -> None:
    mod = parse_source(class_src, module_name="sub_imm_neg")
    idx = _make_mutex_index(mod)
    assert _is_class_attr_immutable((mod.module_name, "Holder"), "x", idx) is False, label


@pytest.mark.parametrize(("label", "class_src"), _UNSAFE_HIERARCHY_ATTR_BINDINGS)
def test_thread_safe_refutes_subclass_and_mixin_mutable_attr_override(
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


_SAFE_HIERARCHY_ATTR_BINDINGS = [
    (
        "subclass_immutable_literal_override",
        textwrap.dedent(
            """
            class Holder:
                x = 0

            class Sub(Holder):
                x = 42
            """
        ),
    ),
    (
        "unrelated_class_mutable_attr",
        textwrap.dedent(
            """
            class Holder:
                x = 0

            class Unrelated:
                x = []
            """
        ),
    ),
]


@pytest.mark.parametrize(("label", "class_src"), _SAFE_HIERARCHY_ATTR_BINDINGS)
def test_class_attr_immutable_accepts_immutable_subclass_and_unrelated_class(
    label: str, class_src: str
) -> None:
    mod = parse_source(class_src, module_name="sub_imm_pos")
    idx = _make_mutex_index(mod)
    assert _is_class_attr_immutable((mod.module_name, "Holder"), "x", idx) is True, label


@pytest.mark.parametrize(("label", "class_src"), _SAFE_HIERARCHY_ATTR_BINDINGS)
def test_thread_safe_verifies_immutable_subclass_and_unrelated_class(
    label: str, class_src: str
) -> None:
    src = f"""
import threading
from guarantees import thread_safe

LOCK = threading.Lock()
{class_src}
H: Holder = Holder()

@thread_safe()
def read_only() -> int:
    with LOCK:
        val = H.x
    return val
"""
    report = analyze_source(src)
    res = find_check(report, "thread_safe", function="read_only")
    assert res.outcome is Outcome.VERIFIED, label


# ---------------------------------------------------------------------------
# Unconditional recursion refutation with raising expressions before call
# ---------------------------------------------------------------------------


_MAY_RAISE_BEFORE_RECURSION = [
    (
        "builtin_call_before_return",
        """
        from guarantees import terminates

        @terminates
        def f(n: int) -> int:
            int("bad")
            return f(n)
        """,
    ),
    (
        "helper_call_before_return",
        """
        from guarantees import terminates

        @terminates
        def validate(n: int) -> None:
            if n <= 0:
                raise ValueError("stop")

        @terminates
        def f(n: int) -> int:
            validate(n)
            return f(n)
        """,
    ),
    (
        "attribute_access_before_return",
        """
        from guarantees import terminates

        @terminates
        def f(n: int, obj: object) -> int:
            x = obj.attr
            return f(n, obj)
        """,
    ),
    (
        "dynamic_lshift_before_return",
        """
        from guarantees import terminates

        @terminates
        def f(n: int) -> int:
            x = 1 << n
            return f(n)
        """,
    ),
    (
        "dynamic_pow_before_return",
        """
        from guarantees import terminates

        @terminates
        def f(n: int) -> int:
            x = 2 ** n
            return f(n)
        """,
    ),
    (
        "raising_arg_in_recursive_call",
        """
        from guarantees import terminates

        @terminates
        def validate(n: int) -> int:
            if n <= 0:
                raise ValueError("stop")
            return n - 1

        @terminates
        def f(n: int) -> int:
            return f(validate(n))
        """,
    ),
    (
        "dynamic_rshift_augassign_before_return",
        """
        from guarantees import terminates

        @terminates
        def f(n: int) -> int:
            x = 8
            x >>= n
            return f(x)
        """,
    ),
]


@pytest.mark.parametrize(("label", "src"), _MAY_RAISE_BEFORE_RECURSION)
def test_may_raise_before_recursion_is_inconclusive_missing_decreases(
    label: str, src: str
) -> None:
    report = analyze_source(textwrap.dedent(src))
    res = find_check(report, "terminates", function="f")
    assert res.outcome is Outcome.INCONCLUSIVE, label
    assert res.reason_code is ReasonCode.MISSING_DECREASES, label
    assert res.outcome is not Outcome.REFUTED, label


def test_unconditional_function_recursion_still_refutes() -> None:
    src = textwrap.dedent(
        """
        from guarantees import terminates

        @terminates
        def f(n: int) -> int:
            return f(n - 1)
        """
    )
    report = analyze_source(src)
    res = find_check(report, "terminates", function="f")
    assert res.outcome is Outcome.REFUTED
    assert res.reason_code is ReasonCode.NON_TERMINATING


def test_unconditional_method_recursion_still_refutes() -> None:
    src = textwrap.dedent(
        """
        from guarantees import terminates

        class Loop:
            @terminates
            def f(self, n: int) -> int:
                return self.f(n - 1)
        """
    )
    report = analyze_source(src)
    res = find_check(report, "terminates", function="f")
    assert res.outcome is Outcome.REFUTED
    assert res.reason_code is ReasonCode.NON_TERMINATING
