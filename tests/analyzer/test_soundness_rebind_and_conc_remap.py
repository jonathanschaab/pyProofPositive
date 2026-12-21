"""Soundness tests for class attribute monkey-patching, callee lock remapping,
and converged global-immutability analysis including cross-module writes."""

from __future__ import annotations

from pathlib import Path

import pytest

from guarantees.analyzer import analyze_paths
from guarantees.analyzer.backends.concurrency import _is_global_init_immutable
from guarantees.analyzer.engine import analyze_source
from guarantees.analyzer.parser import parse_source
from guarantees.analyzer.results import Outcome, ReasonCode
from tests.conftest import find_check


# ---------------------------------------------------------------------------
# 1. External class attribute monkey-patching (scope.py & parser.py)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("label", "patch_snippet"),
    [
        ("top_level_assign", "C.m = replacement"),
        ("top_level_delete", "del C.m"),
        ("top_level_ann_assign", "C.m: object = replacement"),
        ("top_level_aug_assign", "C.m += 1"),
        ("top_level_unpack_assign", "C.m, _unused = replacement, 1"),
        ("top_level_for_target", "for C.m in (replacement,):\n    pass"),
        ("top_level_with_target", "with ctx() as C.m:\n    pass"),
        ("func_assign", "def patch() -> None:\n    C.m = replacement"),
        ("func_delete", "def patch() -> None:\n    del C.m"),
        ("func_global_assign", "def patch() -> None:\n    global C\n    C.m = replacement"),
    ],
)
def test_external_class_attr_mutation_invalidates_method_and_callers(
    label: str, patch_snippet: str
) -> None:
    src = f"""
from guarantees import no_raise

def replacement(x: int) -> int:
    return 10 // x

def ctx() -> object:
    return object()

class C:
    @staticmethod
    @no_raise
    def m(x: int) -> int:
        return 1

{patch_snippet}

@no_raise
def call_via_cls(x: int) -> int:
    return C.m(x) + 1

@no_raise
def call_via_inst(c: C, x: int) -> int:
    return c.m(x) + 1
"""
    mod = parse_source(src, filename="<test>")
    m_fn = mod.functions_by_qualname["C.m"]
    assert m_fn.is_rebound_def is True, label
    assert m_fn.rebind_location is not None, label

    report = analyze_source(src)
    m_res = find_check(report, "no_raise", function="C.m")
    assert m_res.outcome is Outcome.INCONCLUSIVE, label
    assert m_res.reason_code is ReasonCode.INVALID_SPEC, label
    assert find_check(report, "no_raise", function="call_via_cls").outcome is Outcome.INCONCLUSIVE, label
    assert find_check(report, "no_raise", function="call_via_inst").outcome is Outcome.INCONCLUSIVE, label


@pytest.mark.parametrize(
    ("label", "patch_body"),
    [
        ("forward_assign", "C.m = replacement"),
        ("forward_delete", "del C.m"),
    ],
)
def test_function_defined_before_class_patching_method_invalidates_method(
    label: str, patch_body: str
) -> None:
    src = f"""
from guarantees import no_raise

def replacement(x: int) -> int:
    return 10 // x

def patch_early() -> None:
    {patch_body}

class C:
    @staticmethod
    @no_raise
    def m(x: int) -> int:
        return 1

@no_raise
def caller(x: int) -> int:
    return C.m(x) + 1
"""
    mod = parse_source(src, filename="<test>")
    assert mod.functions_by_qualname["C.m"].is_rebound_def is True, label

    report = analyze_source(src)
    assert find_check(report, "no_raise", function="C.m").outcome is Outcome.INCONCLUSIVE, label
    assert find_check(report, "no_raise", function="caller").outcome is Outcome.INCONCLUSIVE, label


def test_nested_class_attr_mutation_invalidates_inner_method() -> None:
    src = """
from guarantees import no_raise

def replacement(x: int) -> int:
    return 10 // x

def patch() -> None:
    Outer.Inner.m = replacement

class Outer:
    class Inner:
        @staticmethod
        @no_raise
        def m(x: int) -> int:
            return 1

@no_raise
def caller(x: int) -> int:
    return Outer.Inner.m(x) + 1
"""
    mod = parse_source(src, filename="<test>")
    assert mod.functions_by_qualname["Outer.Inner.m"].is_rebound_def is True

    report = analyze_source(src)
    assert find_check(report, "no_raise", function="Outer.Inner.m").outcome is Outcome.INCONCLUSIVE
    assert find_check(report, "no_raise", function="caller").outcome is Outcome.INCONCLUSIVE


@pytest.mark.parametrize(
    ("label", "non_mutating_snippet"),
    [
        ("local_shadow_assign", "def f(obj: object) -> None:\n    C = obj\n    C.m = 1"),
        ("param_shadow_assign", "def f(C: object) -> None:\n    C.m = 1"),
        ("local_shadow_delete", "def f(obj: object) -> None:\n    C = obj\n    del C.m"),
        ("other_attr_assign", "C.other = 1"),
        ("ann_only_no_value", "C.m: object"),
    ],
)
def test_non_aliasing_attr_mutation_does_not_invalidate_class_method(
    label: str, non_mutating_snippet: str
) -> None:
    src = f"""
from guarantees import no_raise

class C:
    @staticmethod
    @no_raise
    def m(x: int) -> int:
        return 1

{non_mutating_snippet}

@no_raise
def caller(x: int) -> int:
    return C.m(x) + 1
"""
    mod = parse_source(src, filename="<test>")
    assert mod.functions_by_qualname["C.m"].is_rebound_def is False, label

    report = analyze_source(src)
    assert find_check(report, "no_raise", function="C.m").outcome is Outcome.VERIFIED, label
    assert find_check(report, "no_raise", function="caller").outcome is Outcome.VERIFIED, label


# ---------------------------------------------------------------------------
# 2. Callee return remapping of raw_held_locks (concurrency.py)
# ---------------------------------------------------------------------------


def test_thread_safe_declared_self_lock_remaps_renamed_helper_receiver() -> None:
    src = """
import threading
from guarantees import thread_safe

class Account:
    def __init__(self) -> None:
        self.lock: threading.Lock = threading.Lock()
        self.balance: int = 0

    @thread_safe(locks=["self.lock"])
    def deposit(self, amount: int) -> None:
        with self.lock:
            _bump(self, amount)

def _bump(acct: Account, delta: int) -> None:
    acct.balance += delta
"""
    report = analyze_source(src)
    res = find_check(report, "thread_safe", function="Account.deposit")
    assert res.outcome is Outcome.VERIFIED


def test_thread_safe_declared_self_lock_remaps_nested_renamed_helpers() -> None:
    src = """
import threading
from guarantees import thread_safe

class Account:
    def __init__(self) -> None:
        self.lock: threading.Lock = threading.Lock()
        self.balance: int = 0

    @thread_safe(locks=["self.lock"])
    def deposit(self, amount: int) -> None:
        with self.lock:
            _bump_outer(self, amount)

def _bump_outer(acct: Account, delta: int) -> None:
    _bump_inner(acct, delta)

def _bump_inner(target: Account, d: int) -> None:
    target.balance += d
"""
    report = analyze_source(src)
    res = find_check(report, "thread_safe", function="Account.deposit")
    assert res.outcome is Outcome.VERIFIED


def test_thread_safe_declared_self_lock_without_acquiring_is_refuted() -> None:
    src = """
import threading
from guarantees import thread_safe

class Account:
    def __init__(self) -> None:
        self.lock: threading.Lock = threading.Lock()
        self.balance: int = 0

    @thread_safe(locks=["self.lock"])
    def deposit(self, amount: int) -> None:
        _bump(self, amount)

def _bump(acct: Account, delta: int) -> None:
    acct.balance += delta
"""
    report = analyze_source(src)
    res = find_check(report, "thread_safe", function="Account.deposit")
    assert res.outcome is Outcome.REFUTED
    assert res.reason_code is ReasonCode.UNSYNCHRONIZED_STATE


def test_thread_safe_declared_self_lock_wrong_instance_lock_is_refuted() -> None:
    src = """
import threading
from guarantees import thread_safe

class Account:
    def __init__(self) -> None:
        self.lock: threading.Lock = threading.Lock()
        self.balance: int = 0

    @thread_safe(locks=["self.lock"])
    def deposit_other(self, other: "Account", amount: int) -> None:
        with other.lock:
            _bump(other, amount)

def _bump(acct: Account, delta: int) -> None:
    acct.balance += delta
"""
    report = analyze_source(src)
    res = find_check(report, "thread_safe", function="Account.deposit_other")
    assert res.outcome is Outcome.REFUTED
    assert res.reason_code is ReasonCode.UNSYNCHRONIZED_STATE


# ---------------------------------------------------------------------------
# 3. Converged _is_global_init_immutable & cross-module writes (concurrency.py)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("label", "other_src"),
    [
        ("direct_import_top", "import target_mod\ntarget_mod.G = []\n"),
        ("aliased_import_top", "import target_mod as tm\ntm.G = []\n"),
        ("aliased_import_in_fn", "import target_mod as tm\ndef mutate() -> None:\n    tm.G = []\n"),
        ("aug_assign_in_fn", "import target_mod\ndef mutate() -> None:\n    target_mod.G += [1]\n"),
        ("delete_in_fn", "import target_mod\ndef mutate() -> None:\n    del target_mod.G\n"),
        ("for_target_in_fn", "import target_mod\ndef mutate(xs: list[object]) -> None:\n    for target_mod.G in xs:\n        pass\n"),
        ("with_target_in_fn", "import target_mod\ndef mutate(cm: object) -> None:\n    with cm as target_mod.G:\n        pass\n"),
    ],
)
def test_cross_module_write_invalidates_is_global_init_immutable(
    label: str, other_src: str
) -> None:
    target_mod = parse_source("G = 0\n", filename="target_mod.py", module_name="target_mod")
    other_mod = parse_source(other_src, filename="other_mod.py", module_name="other_mod")
    modules_by_name = {"target_mod": target_mod, "other_mod": other_mod}

    assert _is_global_init_immutable("G", target_mod, modules_by_name=modules_by_name) is False, label


def test_cross_module_pkg_from_import_write_invalidates_is_global_init_immutable() -> None:
    target_mod = parse_source("G = 0\n", filename="pkg/target_mod.py", module_name="pkg.target_mod")
    other_mod = parse_source(
        "from pkg import target_mod as tm\ndef mutate() -> None:\n    tm.G = []\n",
        filename="pkg/other_mod.py",
        module_name="pkg.other_mod",
    )
    modules_by_name = {"pkg.target_mod": target_mod, "pkg.other_mod": other_mod}

    assert _is_global_init_immutable("G", target_mod, modules_by_name=modules_by_name) is False


@pytest.mark.parametrize(
    ("label", "other_src"),
    [
        ("read_only", "import target_mod\ndef read() -> object:\n    return target_mod.G\n"),
        ("local_shadow", "import target_mod\ndef f(obj: object) -> None:\n    target_mod = obj\n    target_mod.G = []\n"),
        ("other_attr", "import target_mod\ndef f() -> None:\n    target_mod.OTHER = []\n"),
    ],
)
def test_cross_module_non_mutating_usage_preserves_is_global_init_immutable(
    label: str, other_src: str
) -> None:
    target_mod = parse_source("G = 0\n", filename="target_mod.py", module_name="target_mod")
    other_mod = parse_source(other_src, filename="other_mod.py", module_name="other_mod")
    modules_by_name = {"target_mod": target_mod, "other_mod": other_mod}

    assert _is_global_init_immutable("G", target_mod, modules_by_name=modules_by_name) is True, label


@pytest.mark.parametrize(
    ("label", "target_init"),
    [
        ("const_global", "G = 0"),
        ("cond_expr_global", "if True:\n    G = 1 + 2"),
    ],
)
def test_cross_module_write_refutes_alias_mutation_outside_lock(
    tmp_path: Path, label: str, target_init: str
) -> None:
    target_py = tmp_path / "target_mod.py"
    target_py.write_text(
        f"""
import threading
from guarantees import thread_safe

LOCK = threading.Lock()
{target_init}

@thread_safe
def alias_and_mutate() -> None:
    with LOCK:
        local = G
    local[0] = 1
""",
        encoding="utf-8",
    )
    other_py = tmp_path / "other_mod.py"
    other_py.write_text(
        """
import target_mod

def patch_global() -> None:
    target_mod.G = []
""",
        encoding="utf-8",
    )

    report = analyze_paths([target_py, other_py])
    res = find_check(report, "thread_safe", function="alias_and_mutate")
    assert res.outcome is Outcome.REFUTED, label
    assert res.reason_code is ReasonCode.UNSYNCHRONIZED_STATE, label


@pytest.mark.parametrize(
    ("label", "src"),
    [
        ("top_level_del", "G = 0\ndel G\n"),
        ("fn_global_del", "G = 0\ndef drop() -> None:\n    global G\n    del G\n"),
    ],
)
def test_delete_binding_invalidates_is_global_init_immutable(label: str, src: str) -> None:
    mod = parse_source(src, filename="<test>")
    assert _is_global_init_immutable("G", mod) is False, label
