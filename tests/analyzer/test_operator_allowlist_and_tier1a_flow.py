"""Tests for fail-closed binary/augmented operator allowlists and flow-sensitive Tier 1a typing."""

from __future__ import annotations

import ast

import pytest

from guarantees.analyzer import Outcome, ProofBasis, ReasonCode, analyze_source
from guarantees.analyzer.backends.complexity import expr_size_bigo
from guarantees.analyzer.backends.probabilistic import _stmts_may_raise_at_runtime
from guarantees.analyzer.callgraph import CallGraph
from guarantees.analyzer.lowering import lower_to_ssa
from guarantees.analyzer.parser import parse_source
from guarantees.analyzer.stubs import StubRegistry
from guarantees.complexity import O
from tests.conftest import find_check


# ---------------------------------------------------------------------------
# 1. complexity.py — fail-closed binary and augmented operator allowlists
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "sig", "ret", "body"),
    [
        ("pct_str_width", "n: int", "str", 'return "%*s" % (n, "x")'),
        ("pct_str_fmt", "s: str", "str", 'return "%s" % s'),
        ("pct_bytes_fmt", "b: bytes", "bytes", 'return b"%s" % b'),
        ("pct_aug_str", "fmt: str, s: str", "str", "fmt %= s\n    return fmt"),
        ("matmul_binop", "a: object, b: object", "object", "return a @ b"),
        ("matmul_augassign", "a: object, b: object", "object", "a @= b\n    return a"),
        ("subscript_mod_str", "d: list[str], s: str", "str", "d[0] %= s\n    return d[0]"),
        ("subscript_matmul", "d: list[object], m: object", "object", "d[0] @= m\n    return d[0]"),
        ("unknown_div", "a: object, b: object", "object", "return a / b"),
        ("unknown_floordiv", "a: object, b: object", "object", "return a // b"),
        ("unknown_mod", "a: object, b: object", "object", "return a % b"),
        ("unknown_rshift", "a: object, b: object", "object", "return a >> b"),
        ("unknown_pow_const", "a: object", "object", "return a ** 2"),
        ("unknown_lshift_const", "a: object", "object", "return a << 2"),
        ("unknown_sub_div", "d: list[object], v: object", "object", "d[0] /= v\n    return d[0]"),
        ("unknown_sub_floordiv", "d: list[object], v: object", "object", "d[0] //= v\n    return d[0]"),
        ("unknown_sub_rshift", "d: list[object], v: object", "object", "d[0] >>= v\n    return d[0]"),
    ],
)
def test_complexity_rejects_unbounded_or_unknown_operators(
    name: str, sig: str, ret: str, body: str
) -> None:
    src = f"""
from guarantees import complexity
from guarantees.complexity import O

@complexity(O("1"))
def {name}({sig}) -> {ret}:
    {body}
"""
    report = analyze_source(src)
    res = find_check(report, "complexity", function=name)
    assert res.outcome is Outcome.INCONCLUSIVE
    assert any(h.code is ReasonCode.COMPLEXITY_UNPROVEN for h in res.hints)


@pytest.mark.parametrize(
    ("name", "sig", "ret", "body"),
    [
        ("num_mod", "x: int", "int", "return x % 10"),
        ("num_floordiv", "x: int", "int", "return x // 2"),
        ("num_div", "x: int", "float", "return x / 2"),
        ("num_rshift", "x: int", "int", "return x >> 1"),
        ("num_aug_mod", "x: int", "int", "x %= 10\n    return x"),
        ("num_aug_floordiv", "x: int", "int", "x //= 2\n    return x"),
        ("num_aug_rshift", "x: int", "int", "x >>= 1\n    return x"),
        ("num_aug_div", "x: int", "float", "x /= 2\n    return x"),
        ("sub_aug_mod", "arr: list[int]", "int", "arr[0] %= 10\n    return arr[0]"),
        ("sub_aug_floordiv", "arr: list[int]", "int", "arr[0] //= 2\n    return arr[0]"),
        ("sub_aug_rshift", "arr: list[int]", "int", "arr[0] >>= 1\n    return arr[0]"),
    ],
)
def test_complexity_allows_numeric_scalar_operators(
    name: str, sig: str, ret: str, body: str
) -> None:
    src = f"""
from guarantees import complexity
from guarantees.complexity import O

@complexity(O("1"))
def {name}({sig}) -> {ret}:
    {body}
"""
    report = analyze_source(src)
    res = find_check(report, "complexity", function=name)
    assert res.outcome is Outcome.VERIFIED


# ---------------------------------------------------------------------------
# 2. expr_size_bigo — numeric guard on ast.Mod
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("sig", "expr_src"),
    [
        ("n: int", '"%*s" % (n, "x")'),
        ("s: str", '"%s" % s'),
        ("b: bytes", 'b"%s" % b'),
        ("fmt: str, s: str", "fmt % s"),
        ("x: object, y: object", "x % y"),
    ],
)
def test_expr_size_bigo_mod_rejects_non_numeric_operands(sig: str, expr_src: str) -> None:
    src = f"""
def target({sig}):
    return {expr_src}
"""
    mod = parse_source(src)
    fn = mod.functions[0]
    assert mod.scope is not None
    ret_stmt = fn.node.body[0]
    assert isinstance(ret_stmt, ast.Return) and ret_stmt.value is not None
    fn_sid = mod.scope.get_scope(fn.node).node_id
    assert expr_size_bigo(ret_stmt.value, {}, mod=mod, scope_id=fn_sid) is None


def test_expr_size_bigo_mod_accepts_numeric_operands() -> None:
    src = """
def target(x: int) -> int:
    return x % 10
"""
    mod = parse_source(src)
    fn = mod.functions[0]
    assert mod.scope is not None
    ret_stmt = fn.node.body[0]
    assert isinstance(ret_stmt, ast.Return) and ret_stmt.value is not None
    fn_sid = mod.scope.get_scope(fn.node).node_id
    assert expr_size_bigo(ret_stmt.value, {"x": "n"}, mod=mod, scope_id=fn_sid) == O("1")


# ---------------------------------------------------------------------------
# 3. memory.py — fail-closed binary and augmented operator allowlists
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "sig", "ret", "body"),
    [
        ("pct_str_width", "n: int", "str", 'return "%*s" % (n, "x")'),
        ("pct_str_fmt", "s: str", "str", 'return "%s" % s'),
        ("pct_bytes_fmt", "b: bytes", "bytes", 'return b"%s" % b'),
        ("pct_aug_str", "fmt: str, s: str", "str", "fmt %= s\n    return fmt"),
        ("matmul_binop", "a: object, b: object", "object", "return a @ b"),
        ("matmul_augassign", "a: object, b: object", "object", "a @= b\n    return a"),
        ("subscript_mod_str", "d: list[str], s: str", "str", "d[0] %= s\n    return d[0]"),
        ("subscript_matmul", "d: list[object], m: object", "object", "d[0] @= m\n    return d[0]"),
        ("unknown_div", "a: object, b: object", "object", "return a / b"),
        ("unknown_floordiv", "a: object, b: object", "object", "return a // b"),
        ("unknown_mod", "a: object, b: object", "object", "return a % b"),
        ("unknown_pow", "a: object", "object", "return a ** 2"),
        ("unknown_lshift", "a: object", "object", "return a << 2"),
        ("unknown_rshift", "a: object, b: object", "object", "return a >> b"),
        ("unknown_sub_div", "d: list[object], v: object", "object", "d[0] /= v\n    return d[0]"),
        ("unknown_sub_floordiv", "d: list[object], v: object", "object", "d[0] //= v\n    return d[0]"),
        ("unknown_sub_rshift", "d: list[object], v: object", "object", "d[0] >>= v\n    return d[0]"),
    ],
)
def test_max_memory_rejects_unbounded_or_unknown_operators(
    name: str, sig: str, ret: str, body: str
) -> None:
    src = f"""
from guarantees import max_memory

@max_memory(bytes=128)
def {name}({sig}) -> {ret}:
    {body}
"""
    report = analyze_source(src)
    res = find_check(report, "max_memory", function=name)
    assert res.outcome is Outcome.INCONCLUSIVE
    assert any(h.code is ReasonCode.MEMORY_UNPROVEN for h in res.hints)


@pytest.mark.parametrize(
    ("name", "sig", "ret", "body"),
    [
        ("num_mod", "x: int", "int", "return x % 10"),
        ("num_floordiv", "x: int", "int", "return x // 2"),
        ("num_div", "x: int", "float", "return x / 2"),
        ("num_rshift", "x: int", "int", "return x >> 1"),
        ("num_aug_mod", "x: int", "int", "x %= 10\n    return x"),
        ("num_aug_floordiv", "x: int", "int", "x //= 2\n    return x"),
        ("num_aug_rshift", "x: int", "int", "x >>= 1\n    return x"),
        ("num_aug_div", "x: int", "float", "x /= 2\n    return x"),
        ("sub_aug_mod", "arr: list[int]", "int", "arr[0] %= 10\n    return arr[0]"),
        ("sub_aug_floordiv", "arr: list[int]", "int", "arr[0] //= 2\n    return arr[0]"),
        ("sub_aug_rshift", "arr: list[int]", "int", "arr[0] >>= 1\n    return arr[0]"),
    ],
)
def test_max_memory_allows_numeric_scalar_operators(
    name: str, sig: str, ret: str, body: str
) -> None:
    src = f"""
from guarantees import max_memory

@max_memory(bytes=128)
def {name}({sig}) -> {ret}:
    {body}
"""
    report = analyze_source(src)
    res = find_check(report, "max_memory", function=name)
    assert res.outcome is Outcome.VERIFIED


# ---------------------------------------------------------------------------
# 4. probabilistic.py — flow-sensitive Tier 1a totality typing
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "call_expr"),
    [
        ("reassigned_sorted", "sorted(xs)"),
        ("reassigned_sum", "sum(xs)"),
    ],
)
def test_tier1a_falls_back_after_heterogeneous_list_reassignment(
    name: str, call_expr: str
) -> None:
    src = f"""
from guarantees import input_dist, percentile_complexity
from guarantees.complexity import O
from guarantees.distributions import DiscreteUniform, ListDist, Uniform

@input_dist(p=Uniform(0.0, 1.0), xs=ListDist(DiscreteUniform(0, 4), DiscreteUniform(0, 10)))
@percentile_complexity(0.9, O("1"))
def {name}(p: float, xs: list[int]) -> object:
    if p < 0.05:
        xs = [1, "a"]
        return {call_expr}
    return 0
"""
    report = analyze_source(src)
    res = find_check(report, "percentile_complexity", function=name)
    assert res.outcome is Outcome.INCONCLUSIVE
    assert res.proof_basis is not ProofBasis.EXACT_SYMBOLIC_PROBABILITY


@pytest.mark.parametrize(
    ("name", "assign_stmt", "call_expr"),
    [
        ("keep_param_sorted", "", "sorted(xs)"),
        ("keep_param_sum", "", "sum(xs)"),
        ("reassign_int_list_sorted", "xs = [1, 2]\n        ", "sorted(xs)"),
    ],
)
def test_tier1a_verifies_homogeneous_list_after_flow_typing(
    name: str, assign_stmt: str, call_expr: str
) -> None:
    src = f"""
from guarantees import input_dist, percentile_complexity
from guarantees.complexity import O
from guarantees.distributions import DiscreteUniform, ListDist, Uniform

@input_dist(p=Uniform(0.0, 1.0), xs=ListDist(DiscreteUniform(0, 4), DiscreteUniform(0, 10)))
@percentile_complexity(0.9, O("1"))
def {name}(p: float, xs: list[int]) -> object:
    if p < 0.05:
        {assign_stmt}return {call_expr}
    return 0
"""
    report = analyze_source(src)
    res = find_check(report, "percentile_complexity", function=name)
    assert res.outcome is Outcome.VERIFIED
    assert res.proof_basis is ProofBasis.EXACT_SYMBOLIC_PROBABILITY


@pytest.mark.parametrize(
    ("body", "expected_may_raise"),
    [
        ('xs = [1, "a"]\n    return sorted(xs)', True),
        ('xs = [1, "a"]\n    return sum(xs)', True),
        ("xs = [1, 2]\n    return sorted(xs)", False),
        ("xs = [1, 2]\n    return sum(xs)", False),
        ("return sorted(xs)", False),
        ("return sum(xs)", False),
    ],
)
def test_tier1a_stmts_may_raise_tracks_reassigned_list_elements(
    body: str, expected_may_raise: bool
) -> None:
    src = f"""
def target(xs: list[int]) -> object:
    {body}
"""
    mod = parse_source(src)
    fn = mod.functions[0]
    assert mod.scope is not None
    cg = CallGraph.build([mod])
    cfg = lower_to_ssa(fn, mod)
    fn_sid = mod.scope.get_scope(fn.node).node_id
    assert (
        _stmts_may_raise_at_runtime(fn.node.body, mod, fn_sid, cg, StubRegistry(), cfg)
        is expected_may_raise
    )


def test_tier1a_falls_back_when_range_bound_reassigned_to_str() -> None:
    src = """
from guarantees import input_dist, percentile_complexity
from guarantees.complexity import O
from guarantees.distributions import DiscreteUniform, Uniform

@input_dist(p=Uniform(0.0, 1.0), n=DiscreteUniform(0, 10))
@percentile_complexity(0.9, O("1"))
def reassigned_range(p: float, n: int) -> object:
    if p < 0.05:
        n = "bad"
        return range(n)
    return 0
"""
    report = analyze_source(src)
    res = find_check(report, "percentile_complexity", function="reassigned_range")
    assert res.outcome is Outcome.INCONCLUSIVE
    assert res.proof_basis is not ProofBasis.EXACT_SYMBOLIC_PROBABILITY


@pytest.mark.parametrize(
    ("body", "expected_may_raise"),
    [
        ('n = "bad"\n    return range(n)', True),
        ("n = 5\n    return range(n)", False),
        ("return range(n)", False),
    ],
)
def test_tier1a_stmts_may_raise_tracks_reassigned_range_bound(
    body: str, expected_may_raise: bool
) -> None:
    src = f"""
def target(n: int) -> object:
    {body}
"""
    mod = parse_source(src)
    fn = mod.functions[0]
    assert mod.scope is not None
    cg = CallGraph.build([mod])
    cfg = lower_to_ssa(fn, mod)
    fn_sid = mod.scope.get_scope(fn.node).node_id
    assert (
        _stmts_may_raise_at_runtime(fn.node.body, mod, fn_sid, cg, StubRegistry(), cfg)
        is expected_may_raise
    )
