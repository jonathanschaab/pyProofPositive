"""Tests for inherited attribute immutability, AugAssign/self-update evidence,
recursive frozenset element immutability, and str() demotion for non-text values."""

from __future__ import annotations

import pytest

from guarantees.analyzer.backends.concurrency import _is_known_immutable_type
from guarantees.analyzer.engine import analyze_source
from guarantees.analyzer.results import Outcome, ReasonCode
from tests.conftest import find_check


# ---------------------------------------------------------------------------
# 1. Inherited mutable attributes and class hierarchy auditing
# ---------------------------------------------------------------------------


def test_inherited_mutable_attr_from_base_is_refuted() -> None:
    src = """
import threading
from guarantees import thread_safe

class Base:
    def __init__(self) -> None:
        self.x = [0]

class Sub(Base):
    def __init__(self) -> None:
        super().__init__()
        self._lock = threading.Lock()

    def set_int(self) -> None:
        self.x = 1

    @thread_safe
    def read_and_mutate(self) -> None:
        with self._lock:
            alias = self.x
        alias[0] = 1
"""
    res = find_check(analyze_source(src), "thread_safe", function="Sub.read_and_mutate")
    assert res.outcome is Outcome.REFUTED
    assert res.reason_code is ReasonCode.UNSYNCHRONIZED_STATE


def test_sibling_subclass_mutable_write_invalidates_inherited_immutability() -> None:
    src = """
import threading
from guarantees import thread_safe

class Base:
    def __init__(self) -> None:
        self.x = 0

class Sub(Base):
    def __init__(self) -> None:
        super().__init__()
        self._lock = threading.Lock()

    @thread_safe
    def read_alias(self) -> object:
        with self._lock:
            alias = self.x
        return alias

class Sibling(Base):
    def mutate(self) -> None:
        self.x = [1]
"""
    res = find_check(analyze_source(src), "thread_safe", function="Sub.read_alias")
    assert res.outcome is Outcome.REFUTED
    assert res.reason_code is ReasonCode.UNSYNCHRONIZED_STATE


def test_inherited_immutable_attr_from_base_is_verified() -> None:
    src = """
import threading
from guarantees import thread_safe

class Base:
    def __init__(self) -> None:
        self.x = 0

class Sub(Base):
    def __init__(self) -> None:
        super().__init__()
        self._lock = threading.Lock()

    @thread_safe
    def read_alias(self) -> int:
        with self._lock:
            alias = self.x
        return alias
"""
    res = find_check(analyze_source(src), "thread_safe", function="Sub.read_alias")
    assert res.outcome is Outcome.VERIFIED


def test_unresolved_external_base_fails_closed() -> None:
    src = """
import threading
from external_pkg import UnknownBase
from guarantees import thread_safe

class Sub(UnknownBase):
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.x = 0

    @thread_safe
    def read_alias(self) -> object:
        with self._lock:
            alias = self.x
        return alias
"""
    res = find_check(analyze_source(src), "thread_safe", function="Sub.read_alias")
    assert res.outcome is Outcome.REFUTED
    assert res.reason_code is ReasonCode.UNSYNCHRONIZED_STATE


def test_cyclic_class_hierarchy_fails_closed() -> None:
    src = """
import threading
from guarantees import thread_safe

class A(B):
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.x = 0

    @thread_safe
    def read_alias(self) -> object:
        with self._lock:
            alias = self.x
        return alias

class B(A):
    pass
"""
    res = find_check(analyze_source(src), "thread_safe", function="A.read_alias")
    assert res.outcome is Outcome.REFUTED
    assert res.reason_code is ReasonCode.UNSYNCHRONIZED_STATE


def test_shadowed_object_base_with_mutable_attr_fails_closed() -> None:
    src = """
import threading
from guarantees import thread_safe

class object:
    x = [0]

class Sub(object):
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.x = 1

    @thread_safe
    def read_alias(self) -> int:
        with self._lock:
            alias = self.x
        return alias
"""
    res = find_check(analyze_source(src), "thread_safe", function="Sub.read_alias")
    assert res.outcome is Outcome.REFUTED
    assert res.reason_code is ReasonCode.UNSYNCHRONIZED_STATE


# ---------------------------------------------------------------------------
# 2. AugAssign and self-update assignment do not establish immutability alone
# ---------------------------------------------------------------------------


def test_augassign_alone_does_not_establish_attr_immutability() -> None:
    src = """
import threading
from guarantees import thread_safe

class Counter:
    def __init__(self) -> None:
        self._lock = threading.Lock()

    def bump(self) -> None:
        self.x += (1,)

    @thread_safe
    def read_alias(self) -> object:
        with self._lock:
            alias = self.x
        return alias
"""
    res = find_check(analyze_source(src), "thread_safe", function="Counter.read_alias")
    assert res.outcome is Outcome.REFUTED
    assert res.reason_code is ReasonCode.UNSYNCHRONIZED_STATE


def test_augassign_with_immutable_init_is_verified() -> None:
    src = """
import threading
from guarantees import thread_safe

class Counter:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.x: int = 0

    def bump(self) -> None:
        with self._lock:
            self.x += 1

    @thread_safe
    def read_alias(self) -> int:
        with self._lock:
            alias = self.x
        return alias
"""
    res = find_check(analyze_source(src), "thread_safe", function="Counter.read_alias")
    assert res.outcome is Outcome.VERIFIED


def test_self_binop_update_alone_does_not_establish_attr_immutability() -> None:
    src = """
import threading
from guarantees import thread_safe

class Scaler:
    def __init__(self) -> None:
        self._lock = threading.Lock()

    def scale(self) -> None:
        self.x = self.x * 2

    @thread_safe
    def read_alias(self) -> object:
        with self._lock:
            alias = self.x
        return alias
"""
    res = find_check(analyze_source(src), "thread_safe", function="Scaler.read_alias")
    assert res.outcome is Outcome.REFUTED
    assert res.reason_code is ReasonCode.UNSYNCHRONIZED_STATE


def test_self_binop_update_with_immutable_init_is_verified() -> None:
    src = """
import threading
from guarantees import thread_safe

class Scaler:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.x: int = 1

    def scale(self) -> None:
        with self._lock:
            self.x = self.x * 2

    @thread_safe
    def read_alias(self) -> int:
        with self._lock:
            alias = self.x
        return alias
"""
    res = find_check(analyze_source(src), "thread_safe", function="Scaler.read_alias")
    assert res.outcome is Outcome.VERIFIED


# ---------------------------------------------------------------------------
# 3. Recursive frozenset element immutability
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw_type", "expected"),
    [
        ("frozenset", False),
        ("builtins.frozenset", False),
        ("typing.FrozenSet", False),
        ("frozenset[Box]", False),
        ("frozenset[frozenset]", False),
        ("frozenset[int, str]", False),
        ("frozenset[]", False),
        ("frozenset[int]", True),
        ("builtins.frozenset[str]", True),
        ("typing.FrozenSet[tuple[int, str]]", True),
        ("frozenset[frozenset[int]]", True),
    ],
)
def test_is_known_immutable_type_for_frozenset(raw_type: str, expected: bool) -> None:
    assert _is_known_immutable_type(raw_type) is expected


@pytest.mark.parametrize(
    "decl",
    [
        "SHARED_ITEMS: frozenset = frozenset([SHARED_BOX])",
        "SHARED_ITEMS: frozenset[Box] = frozenset([SHARED_BOX])",
        "SHARED_ITEMS = frozenset([SHARED_BOX])",
    ],
)
def test_frozenset_with_mutable_element_is_refuted(decl: str) -> None:
    src = f"""
import threading
from guarantees import thread_safe

class Box:
    def __init__(self) -> None:
        self.val = 0

LOCK = threading.Lock()
SHARED_BOX = Box()
{decl}

@thread_safe
def read_frozenset() -> object:
    with LOCK:
        local = SHARED_ITEMS
    return local
"""
    res = find_check(analyze_source(src), "thread_safe", function="read_frozenset")
    assert res.outcome is Outcome.REFUTED
    assert res.reason_code is ReasonCode.UNSYNCHRONIZED_STATE


@pytest.mark.parametrize(
    "decl",
    [
        "SHARED_ITEMS: frozenset[int] = frozenset([1, 2])",
        "SHARED_ITEMS = frozenset([1, 2])",
        "SHARED_ITEMS = frozenset()",
    ],
)
def test_frozenset_with_immutable_elements_is_verified(decl: str) -> None:
    src = f"""
import threading
from guarantees import thread_safe

LOCK = threading.Lock()
{decl}

@thread_safe
def read_frozenset() -> frozenset[int]:
    with LOCK:
        local = SHARED_ITEMS
    return local
"""
    res = find_check(analyze_source(src), "thread_safe", function="read_frozenset")
    assert res.outcome is Outcome.VERIFIED


def test_shadowed_frozenset_builtin_fails_closed() -> None:
    src = """
import threading
from guarantees import thread_safe

def frozenset(xs: list[int]) -> list[int]:
    return xs

LOCK = threading.Lock()
SHARED_ITEMS = frozenset([1, 2])

@thread_safe
def read_frozenset() -> object:
    with LOCK:
        local = SHARED_ITEMS
    return local
"""
    res = find_check(analyze_source(src), "thread_safe", function="read_frozenset")
    assert res.outcome is Outcome.REFUTED
    assert res.reason_code is ReasonCode.UNSYNCHRONIZED_STATE


# ---------------------------------------------------------------------------
# 4. str() demotion for non-text values in @sanitized analysis
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "expr",
    [
        "str([escape_sql(user)])",
        'str({"k": escape_sql(user)})',
    ],
)
def test_str_of_container_wrapping_sanitized_value_is_refuted(expr: str) -> None:
    src = f"""
from guarantees import sanitized, sanitizer, sink

@sanitizer("sql")
def escape_sql(s: str) -> str:
    return s.replace("'", "''")

@sink("sql")
def run_sql(q: str) -> None:
    pass

@sanitized(arg="user", sink="sql")
def handle(user: str) -> None:
    run_sql({expr})
"""
    res = find_check(analyze_source(src), "sanitized", function="handle")
    assert res.outcome is Outcome.REFUTED
    assert res.reason_code is ReasonCode.UNSANITIZED_SINK


@pytest.mark.parametrize(
    "expr",
    [
        "str(escape_sql(user))",
        "str([1, 2])",
    ],
)
def test_str_of_text_sanitized_or_clean_container_is_verified(expr: str) -> None:
    src = f"""
from guarantees import sanitized, sanitizer, sink

@sanitizer("sql")
def escape_sql(s: str) -> str:
    return s.replace("'", "''")

@sink("sql")
def run_sql(q: str) -> None:
    pass

@sanitized(arg="user", sink="sql")
def handle(user: str) -> None:
    run_sql({expr})
"""
    res = find_check(analyze_source(src), "sanitized", function="handle")
    assert res.outcome is Outcome.VERIFIED
