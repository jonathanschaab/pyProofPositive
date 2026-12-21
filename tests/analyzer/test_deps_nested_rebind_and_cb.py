"""Tests for percentile_complexity callee dependency propagation, external attribute
rebinding of nested classes, and normalized callback keyword lookup in termination."""

from __future__ import annotations

import pytest

from guarantees.analyzer.config import AnalyzerConfig
from guarantees.analyzer.cost_model import callback_kwargs_for
from guarantees.analyzer.engine import analyze_source
from guarantees.analyzer.parser import parse_source
from guarantees.analyzer.results import Outcome, ReasonCode
from tests.conftest import find_check


# ---------------------------------------------------------------------------
# 1. @percentile_complexity depends on callee @no_raise, @pure, and @read_only
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("contract_dec", "contract_name", "callee_body", "allow_exec"),
    [
        ("@no_raise", "no_raise", "return 1 // 0", False),
        ("@pure", "pure", "global _STATE\n    _STATE = x\n    return x", True),
        ("@read_only", "read_only", "global _STATE\n    _STATE = x\n    return x", True),
    ],
)
def test_percentile_complexity_downgraded_when_callee_contract_refuted(
    contract_dec: str,
    contract_name: str,
    callee_body: str,
    allow_exec: bool,
) -> None:
    src = f"""
from guarantees import DiscreteUniform, Uniform, O, complexity, input_dist, no_raise, percentile_complexity, pure, read_only

_STATE: int = 0

{contract_dec}
@complexity(O("1"))
def bad_callee(x: int) -> int:
    {callee_body}

@input_dist(p=Uniform(0.0, 1.0), x=DiscreteUniform(1, 5))
@percentile_complexity(0.9, O("1"))
def caller(p: float, x: int) -> int:
    if p < 0.95:
        return bad_callee(x)
    return x
"""
    report = analyze_source(src, config=AnalyzerConfig(allow_exec=allow_exec))
    callee_res = find_check(report, contract_name, function="bad_callee")
    assert callee_res.outcome is Outcome.REFUTED

    caller_res = find_check(report, "percentile_complexity", function="caller")
    assert caller_res.outcome is Outcome.INCONCLUSIVE
    assert caller_res.reason_code is ReasonCode.UNVERIFIED_CALLEE_CONTRACT


def test_percentile_complexity_filtered_run_schedules_callee_no_raise_dep() -> None:
    src = """
from guarantees import DiscreteUniform, Uniform, O, complexity, input_dist, no_raise, percentile_complexity

@no_raise
@complexity(O("1"))
def bad_callee(x: int) -> int:
    return 1 // 0

@input_dist(p=Uniform(0.0, 1.0), x=DiscreteUniform(1, 5))
@percentile_complexity(0.9, O("1"))
def caller(p: float, x: int) -> int:
    if p < 0.95:
        return bad_callee(x)
    return x
"""
    report = analyze_source(
        src,
        config=AnalyzerConfig(only_functions=frozenset({"caller"})),
    )
    caller_res = find_check(report, "percentile_complexity", function="caller")
    assert caller_res.outcome is Outcome.INCONCLUSIVE
    assert caller_res.reason_code is ReasonCode.UNVERIFIED_CALLEE_CONTRACT
    assert any(h.code is ReasonCode.UNVERIFIED_CALLEE_CONTRACT for h in caller_res.hints)


def test_percentile_complexity_verifies_when_callee_contracts_hold() -> None:
    src = """
from guarantees import DiscreteUniform, Uniform, O, complexity, input_dist, no_raise, percentile_complexity, pure, read_only

@no_raise
@pure
@read_only
@complexity(O("1"))
def good_callee(x: int) -> int:
    return x + 1

@input_dist(p=Uniform(0.0, 1.0), x=DiscreteUniform(1, 5))
@percentile_complexity(0.9, O("1"))
def caller(p: float, x: int) -> int:
    if p < 0.95:
        return good_callee(x)
    return x
"""
    report = analyze_source(src)
    assert find_check(report, "no_raise", function="good_callee").outcome is Outcome.VERIFIED
    assert find_check(report, "pure", function="good_callee").outcome is Outcome.VERIFIED
    assert find_check(report, "read_only", function="good_callee").outcome is Outcome.VERIFIED
    assert find_check(report, "percentile_complexity", function="caller").outcome is Outcome.VERIFIED


# ---------------------------------------------------------------------------
# 2. External attribute rebinding of nested classes
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("label", "patch_snippet"),
    [
        ("assign_inner", "Outer.Inner = Replacement"),
        ("delete_inner", "del Outer.Inner"),
        ("func_assign_inner", "def patch() -> None:\n    Outer.Inner = Replacement"),
    ],
)
def test_external_rebind_of_nested_class_invalidates_method_and_caller(
    label: str, patch_snippet: str
) -> None:
    src = f"""
from guarantees import no_raise

class Replacement:
    @staticmethod
    def m() -> int:
        return 1 // 0

class Outer:
    class Inner:
        @staticmethod
        @no_raise
        def m() -> int:
            return 1

{patch_snippet}

@no_raise
def caller() -> int:
    return Outer.Inner.m() + 1
"""
    mod = parse_source(src, filename="<test>")
    inner_m = mod.functions_by_qualname["Outer.Inner.m"]
    assert inner_m.is_rebound_def is True, label
    assert inner_m.rebind_location is not None, label
    assert mod.scope is not None
    assert mod.scope.is_class_binding_unambiguous("Outer.Inner") is False, label

    report = analyze_source(src)
    inner_m_res = find_check(report, "no_raise", function="Outer.Inner.m")
    assert inner_m_res.outcome is Outcome.INCONCLUSIVE, label
    assert inner_m_res.reason_code is ReasonCode.INVALID_SPEC, label
    assert find_check(report, "no_raise", function="caller").outcome is Outcome.INCONCLUSIVE, label


@pytest.mark.parametrize(
    ("label", "patch_snippet"),
    [
        ("rebind_leaf_class", "A.B.C = Replacement"),
        ("delete_leaf_class", "del A.B.C"),
        ("rebind_middle_class", "A.B = Replacement"),
    ],
)
def test_external_rebind_of_three_level_nested_class_invalidates_method_and_caller(
    label: str, patch_snippet: str
) -> None:
    src = f"""
from guarantees import no_raise

class Replacement:
    @staticmethod
    def m() -> int:
        return 1 // 0

class A:
    class B:
        class C:
            @staticmethod
            @no_raise
            def m() -> int:
                return 1

{patch_snippet}

@no_raise
def caller() -> int:
    return A.B.C.m() + 1
"""
    mod = parse_source(src, filename="<test>")
    method = mod.functions_by_qualname["A.B.C.m"]
    assert method.is_rebound_def is True, label
    assert method.rebind_location is not None, label
    assert mod.scope is not None
    assert mod.scope.is_class_binding_unambiguous("A.B.C") is False, label

    report = analyze_source(src)
    method_res = find_check(report, "no_raise", function="A.B.C.m")
    assert method_res.outcome is Outcome.INCONCLUSIVE, label
    assert method_res.reason_code is ReasonCode.INVALID_SPEC, label
    assert find_check(report, "no_raise", function="caller").outcome is Outcome.INCONCLUSIVE, label


def test_nested_class_without_external_rebind_remains_unambiguous() -> None:
    src = """
from guarantees import no_raise

class Outer:
    class Inner:
        @staticmethod
        @no_raise
        def m() -> int:
            return 1

@no_raise
def caller() -> int:
    return Outer.Inner.m() + 1
"""
    mod = parse_source(src, filename="<test>")
    inner_m = mod.functions_by_qualname["Outer.Inner.m"]
    assert inner_m.is_rebound_def is False
    assert inner_m.rebind_location is None
    assert mod.scope is not None
    assert mod.scope.is_class_binding_unambiguous("Outer.Inner") is True

    report = analyze_source(src)
    assert find_check(report, "no_raise", function="Outer.Inner.m").outcome is Outcome.VERIFIED


# ---------------------------------------------------------------------------
# 3. Normalized callback keyword lookup in termination analysis
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("spelling", ["sorted", "builtins.sorted"])
def test_callback_kwargs_for_matches_bare_and_builtins_prefixed(spelling: str) -> None:
    assert "key" in callback_kwargs_for(spelling)


@pytest.mark.parametrize(
    ("label", "import_line", "sort_call"),
    [
        ("bare_sorted", "", "sorted(xs, key=unannotated_key)"),
        ("builtins_sorted", "import builtins\n", "builtins.sorted(xs, key=unannotated_key)"),
    ],
)
def test_terminates_flags_unannotated_sort_callback(
    label: str, import_line: str, sort_call: str
) -> None:
    src = f"""
{import_line}from guarantees import terminates

def unannotated_key(v: int) -> int:
    while v > 0:
        pass
    return v

@terminates
def sort_items(xs: list[int]) -> list[int]:
    return {sort_call}
"""
    res = find_check(analyze_source(src), "terminates", function="sort_items")
    assert res.outcome is Outcome.INCONCLUSIVE, label
    assert any(h.code is ReasonCode.MISSING_CALLEE_SPEC for h in res.hints), label


@pytest.mark.parametrize(
    ("label", "import_line", "sort_call"),
    [
        ("bare_sorted", "", "sorted(xs, key=safe_key)"),
        ("builtins_sorted", "import builtins\n", "builtins.sorted(xs, key=safe_key)"),
    ],
)
def test_terminates_accepts_annotated_sort_callback(
    label: str, import_line: str, sort_call: str
) -> None:
    src = f"""
{import_line}from guarantees import terminates

@terminates
def safe_key(v: int) -> int:
    return v

@terminates
def sort_items(xs: list[int]) -> list[int]:
    return {sort_call}
"""
    res = find_check(analyze_source(src), "terminates", function="sort_items")
    assert res.outcome is Outcome.VERIFIED, label
