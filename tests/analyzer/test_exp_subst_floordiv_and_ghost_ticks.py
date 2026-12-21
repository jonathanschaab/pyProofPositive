"""Tests for modified-variable exponential substitution guards, FloorDiv/RShift size bounds, and dual-operand ghost ticks."""

from __future__ import annotations

import ast

import pytest

from guarantees.analyzer import Outcome, ReasonCode, analyze_source
from guarantees.analyzer.backends.complexity import expr_size_bigo
from guarantees.analyzer.ir import GhostTick
from guarantees.analyzer.lowering import lower_to_ssa
from guarantees.analyzer.parser import parse_source
from guarantees.complexity import O
from tests.conftest import find_check

# ---------------------------------------------------------------------------
# 1. Modified-variable guards on exponential bound substitution
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "sig", "ret", "body"),
    [
        (
            "doubled_add_exp_call",
            "n: int",
            "int",
            "n = n + n\n    return exp_helper(n)",
        ),
        (
            "doubled_mul_exp_call",
            "n: int",
            "int",
            "n *= 2\n    return exp_helper(n)",
        ),
        (
            "extended_list_exp_call",
            "xs: list[int]",
            "int",
            "xs.extend(xs)\n    return exp_helper(len(xs))",
        ),
        (
            "doubled_lshift_loop",
            "n: int",
            "int",
            "n = n + n\n    acc = 0\n    for _ in range(1 << n):\n        acc += 1\n    return acc",
        ),
        (
            "walrus_doubled_exp_call",
            "n: int",
            "int",
            "return exp_helper(n) if (n := n + n) >= 0 else 0",
        ),
        (
            "inline_extend_exp_call",
            "xs: list[int]",
            "int",
            "return (xs.extend(xs) or exp_helper(len(xs)))",
        ),
    ],
)
def test_exponential_substitution_rejects_modified_variables(
    name: str, sig: str, ret: str, body: str
) -> None:
    src = f"""
from guarantees import complexity
from guarantees.complexity import O

@complexity(O("2^n"))
def exp_helper(n: int) -> int:
    return n

@complexity(O("2^n"))
def {name}({sig}) -> {ret}:
    {body}
"""
    report = analyze_source(src)
    res = find_check(report, "complexity", function=name)
    assert res.outcome is Outcome.INCONCLUSIVE
    assert any(h.code is ReasonCode.COMPLEXITY_UNPROVEN for h in res.hints)


@pytest.mark.parametrize(
    ("name", "body"),
    [
        ("direct_exp_call", "return exp_helper(n)"),
        ("decremented_exp_call", "return exp_helper(n - 1)"),
    ],
)
def test_exponential_substitution_allows_unmodified_linear_args(name: str, body: str) -> None:
    src = f"""
from guarantees import complexity
from guarantees.complexity import O

@complexity(O("2^n"))
def exp_helper(n: int) -> int:
    return n

@complexity(O("2^n"))
def {name}(n: int) -> int:
    {body}
"""
    report = analyze_source(src)
    res = find_check(report, "complexity", function=name)
    assert res.outcome is Outcome.VERIFIED


# ---------------------------------------------------------------------------
# 2. expr_size_bigo guards on FloorDiv and RShift
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("sig", "expr_src"),
    [
        ("n: int, eps: float", "n // eps"),
        ("n: int", "n // 0.5"),
        ("n: int, x: float", "n >> x"),
    ],
)
def test_expr_size_bigo_floordiv_and_rshift_reject_non_safe_divisors(
    sig: str, expr_src: str
) -> None:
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
    assert expr_size_bigo(ret_stmt.value, {"n": "n"}, mod=mod, scope_id=fn_sid) is None


@pytest.mark.parametrize(
    ("sig", "expr_src"),
    [
        ("n: int", "n // 2"),
        ("n: int, k: int", "n // k"),
        ("n: int", "n // 2.0"),
        ("n: int", "n >> 1"),
        ("n: int, k: int", "n >> k"),
    ],
)
def test_expr_size_bigo_floordiv_and_rshift_accept_safe_operands(
    sig: str, expr_src: str
) -> None:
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
    assert expr_size_bigo(ret_stmt.value, {"n": "n"}, mod=mod, scope_id=fn_sid) == O("n")


# ---------------------------------------------------------------------------
# 3. Ghost ticks for self_plus_arg0 primitives (list.extend)
# ---------------------------------------------------------------------------


def test_lowering_extend_emits_ticks_for_receiver_and_arg0() -> None:
    src = """
def combine(a: list[int], b: list[int]) -> None:
    a.extend(b)
"""
    mod = parse_source(src)
    fn = mod.functions[0]
    cfg = lower_to_ssa(fn, mod)
    extend_ticks = [
        instr
        for block in cfg.blocks.values()
        for instr in block.instrs
        if isinstance(instr, GhostTick) and instr.canonical_callee == "list.extend"
    ]
    assert len(extend_ticks) == 2
    size_names = [
        t.size_expr.id for t in extend_ticks if isinstance(t.size_expr, ast.Name)
    ]
    assert size_names == ["a", "b"]
    assert all(not t.is_unknown for t in extend_ticks)
