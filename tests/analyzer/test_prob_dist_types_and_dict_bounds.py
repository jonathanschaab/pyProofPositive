"""Tests for distribution/annotation type validation, Tier 1a type intersection, and dict Z3 bounds."""

from __future__ import annotations

import ast

import pytest
import z3

from guarantees.analyzer import Outcome, ReasonCode, analyze_source
from guarantees.analyzer.backends.memory import (
    DEFAULT_MEMORY_MODEL,
    _dict_table_z3_bounds,
)
from guarantees.analyzer.backends.probabilistic import (
    _dist_compatible_with_type,
    _stmts_may_raise_at_runtime,
)
from guarantees.analyzer.callgraph import CallGraph
from guarantees.analyzer.lowering import lower_to_ssa
from guarantees.analyzer.parser import parse_source
from guarantees.distributions import DiscreteUniform, JointDist, Uniform
from tests.conftest import find_check

# ---------------------------------------------------------------------------
# 1. Distribution vs. PEP 484 annotation compatibility validation
# ---------------------------------------------------------------------------


def test_input_dist_mismatched_scalar_for_list_param_is_invalid_spec() -> None:
    src = """
from guarantees import DiscreteUniform, O, Uniform, input_dist, percentile_complexity

@input_dist(p=Uniform(0.0, 1.0), xs=DiscreteUniform(0, 10))
@percentile_complexity(0.9, O("n"))
def mismatch(p: float, xs: list[int]) -> int:
    if p < 0.5:
        return len(xs)
    return 0
"""
    report = analyze_source(src)
    res = find_check(report, "percentile_complexity", function="mismatch")
    assert res.outcome is Outcome.INCONCLUSIVE
    assert res.outcome is not Outcome.VERIFIED
    assert any(h.code is ReasonCode.INVALID_SPEC for h in res.hints)


def test_input_dist_uniform_for_int_param_is_invalid_spec() -> None:
    src = """
from guarantees import O, Uniform, input_dist, percentile_complexity

@input_dist(p=Uniform(0.0, 1.0))
@percentile_complexity(0.9, O("1"))
def bad_range(p: int) -> int:
    if p < 0.5:
        return 1
    return 0
"""
    report = analyze_source(src)
    res = find_check(report, "percentile_complexity", function="bad_range")
    assert res.outcome is Outcome.INCONCLUSIVE
    assert res.outcome is not Outcome.VERIFIED
    assert any(h.code is ReasonCode.INVALID_SPEC for h in res.hints)


def test_joint_dist_mismatch_is_invalid_spec() -> None:
    src = """
from guarantees import DiscreteUniform, JointDist, O, Uniform, percentile_complexity

@percentile_complexity(0.9, O("1"), dist=JointDist({"p": Uniform(0.0, 1.0), "xs": DiscreteUniform(0, 10)}))
def joint_mismatch(p: float, xs: list[int]) -> int:
    if p < 0.5:
        return len(xs)
    return 0
"""
    report = analyze_source(src)
    res = find_check(report, "percentile_complexity", function="joint_mismatch")
    assert res.outcome is Outcome.INCONCLUSIVE
    assert any(h.code is ReasonCode.INVALID_SPEC for h in res.hints)


def test_single_param_dist_mismatch_is_invalid_spec() -> None:
    src = """
from guarantees import O, Uniform, percentile_complexity

@percentile_complexity(0.9, O("1"), dist=Uniform(0.0, 1.0))
def single_mismatch(p: int) -> int:
    if p < 0.5:
        return 1
    return 0
"""
    report = analyze_source(src)
    res = find_check(report, "percentile_complexity", function="single_mismatch")
    assert res.outcome is Outcome.INCONCLUSIVE
    assert any(h.code is ReasonCode.INVALID_SPEC for h in res.hints)


@pytest.mark.parametrize(
    ("sig", "dist_expr"),
    [
        ("x: int", 'Categorical({"a": 0.5, "b": 0.5})'),
        ("x: int", "Categorical({1: 0.5, None: 0.5})"),
        ("x: int | None", 'Categorical({1: 0.5, "a": 0.5})'),
        ("xs: list[int]", "ListDist(Uniform(0.0, 1.0), DiscreteUniform(0, 3))"),
        ("x: str", "Uniform(0.0, 1.0)"),
    ],
)
def test_incompatible_distributions_are_rejected_as_invalid_spec(
    sig: str, dist_expr: str
) -> None:
    src = f"""
from guarantees import Categorical, DiscreteUniform, ListDist, O, Uniform, percentile_complexity

@percentile_complexity(0.9, O("1"), dist={dist_expr})
def fn({sig}) -> int:
    return 0
"""
    report = analyze_source(src)
    res = find_check(report, "percentile_complexity", function="fn")
    assert res.outcome is Outcome.INCONCLUSIVE
    assert any(h.code is ReasonCode.INVALID_SPEC for h in res.hints)


@pytest.mark.parametrize(
    ("sig", "dist_expr", "body"),
    [
        ("x: int", "Categorical({1: 0.5, 2: 0.5})", "return x"),
        ("x: int | None", "Categorical({1: 0.5, None: 0.5})", "return 0 if x is None else x"),
        ("x: float", "DiscreteUniform(1, 5)", "return int(x)"),
        ("b: bool", "Bernoulli(0.5)", "return 1 if b else 0"),
        ("xs: list[int]", "ListDist(DiscreteUniform(0, 5), DiscreteUniform(0, 3))", "return len(xs)"),
    ],
)
def test_compatible_distributions_verify(sig: str, dist_expr: str, body: str) -> None:
    src = f"""
from guarantees import Bernoulli, Categorical, DiscreteUniform, ListDist, O, percentile_complexity

@percentile_complexity(0.9, O("1"), dist={dist_expr})
def fn({sig}) -> int:
    {body}
"""
    report = analyze_source(src)
    res = find_check(report, "percentile_complexity", function="fn")
    assert res.outcome is Outcome.VERIFIED


def test_any_and_unannotated_parameters_are_distribution_compatible() -> None:
    # End-to-end `typing.Any` (TopType) passes the gatekeeper and verifies.
    src_any = """
from typing import Any
from guarantees import DiscreteUniform, O, percentile_complexity

@percentile_complexity(0.9, O("1"), dist=DiscreteUniform(1, 5))
def fn(x: Any) -> int:
    return 0
"""
    res_any = find_check(analyze_source(src_any), "percentile_complexity", function="fn")
    assert res_any.outcome is Outcome.VERIFIED

    # Unannotated parameter is rejected by the gatekeeper (UNANNOTATED_PARAM), never as
    # a distribution mismatch, and `_dist_compatible_with_type` explicitly accepts `None`.
    assert _dist_compatible_with_type(DiscreteUniform(1, 5), None) is True
    src_unann = """
from guarantees import DiscreteUniform, O, percentile_complexity

@percentile_complexity(0.9, O("1"), dist=DiscreteUniform(1, 5))
def fn(x) -> int:
    return x
"""
    res_unann = find_check(analyze_source(src_unann), "percentile_complexity", function="fn")
    assert res_unann.reason_code is ReasonCode.UNANNOTATED_PARAM
    assert all(h.code is not ReasonCode.INVALID_SPEC for h in res_unann.hints)


# ---------------------------------------------------------------------------
# 2. Direct _stmts_may_raise_at_runtime fail-closed type intersection controls
# ---------------------------------------------------------------------------


def test_stmts_may_raise_fails_closed_when_joint_mismatches_param_types() -> None:
    src = """
def f(p: int, xs: list[int]) -> int:
    if p < 0.5:
        return len(xs)
    return 0
"""
    mod = parse_source(src)
    cg = CallGraph.build([mod])
    fn = mod.functions[0]
    cfg = lower_to_ssa(fn, mod)
    fn_sid = id(fn.node)
    if_stmt = fn.node.body[0]
    assert isinstance(if_stmt, ast.If)

    mismatched_joint = JointDist({"p": Uniform(0.0, 1.0), "xs": DiscreteUniform(0, 10)})
    assert (
        _stmts_may_raise_at_runtime(
            [ast.Expr(value=if_stmt.test)], mod, fn_sid, cg, cfg, joint=mismatched_joint
        )
        is True
    )
    assert (
        _stmts_may_raise_at_runtime(if_stmt.body, mod, fn_sid, cg, cfg, joint=mismatched_joint)
        is True
    )


def test_stmts_may_raise_intersects_discrete_uniform_into_float_param() -> None:
    src = """
def f(x: float) -> int:
    return ~x
"""
    mod = parse_source(src)
    cg = CallGraph.build([mod])
    fn = mod.functions[0]
    cfg = lower_to_ssa(fn, mod)
    fn_sid = id(fn.node)

    # DiscreteUniform guarantees int samples, so x: float intersects to IntType and ~x is total.
    int_joint = JointDist({"x": DiscreteUniform(0, 10)})
    assert _stmts_may_raise_at_runtime(fn.node.body, mod, fn_sid, cg, cfg, joint=int_joint) is False

    # Negative control: Uniform produces floats, so ~x may raise TypeError.
    float_joint = JointDist({"x": Uniform(0.0, 1.0)})
    assert _stmts_may_raise_at_runtime(fn.node.body, mod, fn_sid, cg, cfg, joint=float_joint) is True


# ---------------------------------------------------------------------------
# 3. _dict_table_z3_bounds simplification and end-to-end @max_memory precision
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "count_expr",
    [
        lambda: z3.IntVal(8),
        lambda: z3.IntVal(0) + z3.IntVal(8),
        lambda: z3.IntVal(8) + z3.IntVal(0),
    ],
)
def test_dict_table_z3_bounds_simplifies_constant_sum_to_exact_table_bytes(
    count_expr: object,
) -> None:
    expected = DEFAULT_MEMORY_MODEL.dict_table_bytes(8)
    assert expected == 352
    up, lo = _dict_table_z3_bounds(count_expr(), DEFAULT_MEMORY_MODEL, z3)
    assert z3.is_int_value(up)
    assert up.as_long() == expected
    assert up.as_long() < 504
    # Lower bound expression also uses the simplified constant rather than raw 0 + 8.
    assert "0 + 8" not in str(lo)
    assert "8 + 0" not in str(lo)


def test_dict_table_z3_bounds_preserves_symbolic_bounds() -> None:
    n = z3.Int("n")
    up, lo = _dict_table_z3_bounds(n, DEFAULT_MEMORY_MODEL, z3)
    assert not z3.is_int_value(up)
    assert not z3.is_int_value(lo)
    solver = z3.Solver()
    solver.add(n == 8, up < DEFAULT_MEMORY_MODEL.dict_table_bytes(8))
    assert solver.check() == z3.unsat


def test_max_memory_eight_element_dict_literal_uses_tight_table_bound() -> None:
    frame = DEFAULT_MEMORY_MODEL.base_frame_bytes
    exact = frame + DEFAULT_MEMORY_MODEL.dict_table_bytes(8)
    assert exact == 416

    def make_src(budget: int) -> str:
        return f"""
from guarantees import max_memory

@max_memory(bytes={budget})
def build_dict() -> dict[int, int]:
    return {{1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 6, 7: 7, 8: 8}}
"""

    res_tight = find_check(analyze_source(make_src(exact)), "max_memory", function="build_dict")
    assert res_tight.outcome is Outcome.VERIFIED

    res_under = find_check(analyze_source(make_src(exact - 1)), "max_memory", function="build_dict")
    assert res_under.outcome is not Outcome.VERIFIED


def test_max_memory_dict_empty_base_with_eight_kwargs_uses_tight_table_bound() -> None:
    frame = DEFAULT_MEMORY_MODEL.base_frame_bytes
    empty = DEFAULT_MEMORY_MODEL.dict_empty_bytes
    exact = frame + empty + DEFAULT_MEMORY_MODEL.dict_table_bytes(8)
    assert exact == 480

    def make_src(budget: int) -> str:
        return f"""
from guarantees import max_memory

@max_memory(bytes={budget})
def build_kw_dict() -> dict[str, int]:
    return dict({{}}, a=1, b=2, c=3, d=4, e=5, f=6, g=7, h=8)
"""

    res_tight = find_check(analyze_source(make_src(exact)), "max_memory", function="build_kw_dict")
    assert res_tight.outcome is Outcome.VERIFIED

    res_under = find_check(
        analyze_source(make_src(exact - 1)), "max_memory", function="build_kw_dict"
    )
    assert res_under.outcome is not Outcome.VERIFIED
