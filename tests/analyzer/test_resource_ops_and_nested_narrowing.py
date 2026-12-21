"""Tests for the shared resource operator classifier and nested early-return narrowing."""

from __future__ import annotations

import ast

import pytest

from guarantees.analyzer import Outcome, ReasonCode, analyze_source
from guarantees.analyzer.cost_model import (
    ResourceOpKind,
    classify_resource_augassign,
    classify_resource_binop,
)
from tests.conftest import find_check

_ALL_AST_OPERATORS: tuple[ast.operator, ...] = (
    ast.Add(),
    ast.Sub(),
    ast.Mult(),
    ast.MatMult(),
    ast.Div(),
    ast.Mod(),
    ast.Pow(),
    ast.LShift(),
    ast.RShift(),
    ast.BitOr(),
    ast.BitXor(),
    ast.BitAnd(),
    ast.FloorDiv(),
)


# ---------------------------------------------------------------------------
# 1. Exhaustive unit tests for classify_resource_binop / augassign
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("op", "lk", "rk", "expected_kind", "expected_sym"),
    [
        # Numeric scalars across all 7 arithmetic operators
        (ast.Add(), "int", "float", ResourceOpKind.SCALAR_NUMERIC, "+"),
        (ast.Sub(), "float", "bool", ResourceOpKind.SCALAR_NUMERIC, "-"),
        (ast.Mult(), "int", "int", ResourceOpKind.SCALAR_NUMERIC, "*"),
        (ast.Div(), "int", "int", ResourceOpKind.SCALAR_NUMERIC, "/"),
        (ast.FloorDiv(), "float", "int", ResourceOpKind.SCALAR_NUMERIC, "//"),
        (ast.Mod(), "int", "float", ResourceOpKind.SCALAR_NUMERIC, "%"),
        (ast.Pow(), "int", "int", ResourceOpKind.SCALAR_NUMERIC, "**"),
        # Bitwise/shift operators accept int/bool only
        (ast.BitOr(), "int", "bool", ResourceOpKind.SCALAR_INT_BITWISE, "|"),
        (ast.BitAnd(), "int", "int", ResourceOpKind.SCALAR_INT_BITWISE, "&"),
        (ast.BitXor(), "bool", "bool", ResourceOpKind.SCALAR_INT_BITWISE, "^"),
        (ast.LShift(), "int", "int", ResourceOpKind.SCALAR_INT_BITWISE, "<<"),
        (ast.RShift(), "int", "bool", ResourceOpKind.SCALAR_INT_BITWISE, ">>"),
        (ast.BitOr(), "float", "int", ResourceOpKind.UNSUPPORTED, "|"),
        (ast.BitAnd(), "int", "float", ResourceOpKind.UNSUPPORTED, "&"),
        (ast.BitXor(), "float", "float", ResourceOpKind.UNSUPPORTED, "^"),
        (ast.LShift(), "float", "int", ResourceOpKind.UNSUPPORTED, "<<"),
        (ast.RShift(), "int", "float", ResourceOpKind.UNSUPPORTED, ">>"),
        # Sequence concatenation and repetition (both operand orders)
        (ast.Add(), "str", "str", ResourceOpKind.SEQ_CONCAT, "+"),
        (ast.Add(), "list", "list", ResourceOpKind.SEQ_CONCAT, "+"),
        (ast.Add(), "bytes", "bytearray", ResourceOpKind.SEQ_CONCAT, "+"),
        (ast.Add(), "tuple", "sequence", ResourceOpKind.SEQ_CONCAT, "+"),
        (ast.Add(), "list", "int", ResourceOpKind.UNSUPPORTED, "+"),
        (ast.Mult(), "list", "int", ResourceOpKind.SEQ_REPEAT, "*"),
        (ast.Mult(), "bool", "str", ResourceOpKind.SEQ_REPEAT, "*"),
        (ast.Mult(), "bytes", "int", ResourceOpKind.SEQ_REPEAT, "*"),
        (ast.Mult(), "list", "float", ResourceOpKind.UNSUPPORTED, "*"),
        (ast.Mult(), "list", "list", ResourceOpKind.UNSUPPORTED, "*"),
        # Dict merge and set operations
        (ast.BitOr(), "dict", "dict", ResourceOpKind.DICT_MERGE, "|"),
        (ast.BitOr(), "dict", "set", ResourceOpKind.UNSUPPORTED, "|"),
        (ast.BitOr(), "set", "frozenset", ResourceOpKind.SET_OP, "|"),
        (ast.Sub(), "set", "set", ResourceOpKind.SET_OP, "-"),
        (ast.Sub(), "frozenset", "set", ResourceOpKind.SET_OP, "-"),
        (ast.Sub(), "dict", "dict", ResourceOpKind.UNSUPPORTED, "-"),
        (ast.BitAnd(), "frozenset", "frozenset", ResourceOpKind.SET_OP, "&"),
        (ast.BitXor(), "set", "frozenset", ResourceOpKind.SET_OP, "^"),
        # Unmodeled/unknown combinations
        (ast.MatMult(), "int", "int", ResourceOpKind.UNSUPPORTED, "MatMult"),
        (ast.MatMult(), None, None, ResourceOpKind.UNSUPPORTED, "MatMult"),
        (ast.Mod(), "str", "str", ResourceOpKind.UNSUPPORTED, "%"),
        (ast.Mod(), "bytes", "bytes", ResourceOpKind.UNSUPPORTED, "%"),
        (ast.Add(), None, "int", ResourceOpKind.UNSUPPORTED, "+"),
        (ast.BitOr(), None, "dict", ResourceOpKind.UNSUPPORTED, "|"),
    ],
)
def test_classify_resource_binop(
    op: ast.operator,
    lk: str | None,
    rk: str | None,
    expected_kind: ResourceOpKind,
    expected_sym: str,
) -> None:
    result = classify_resource_binop(op, lk, rk)
    assert result.kind is expected_kind
    assert result.op_symbol == expected_sym
    assert result.suggestion


@pytest.mark.parametrize(
    ("op", "lk", "rk", "is_name_target", "expected_kind", "expected_sym"),
    [
        # Name target: numeric & bitwise scalars
        (ast.Add(), "int", "float", True, ResourceOpKind.SCALAR_NUMERIC, "+="),
        (ast.Sub(), "float", "int", True, ResourceOpKind.SCALAR_NUMERIC, "-="),
        (ast.Mult(), "int", "bool", True, ResourceOpKind.SCALAR_NUMERIC, "*="),
        (ast.Div(), "int", "int", True, ResourceOpKind.SCALAR_NUMERIC, "/="),
        (ast.FloorDiv(), "int", "int", True, ResourceOpKind.SCALAR_NUMERIC, "//="),
        (ast.Mod(), "int", "int", True, ResourceOpKind.SCALAR_NUMERIC, "%="),
        (ast.Pow(), "int", "int", True, ResourceOpKind.SCALAR_NUMERIC, "**="),
        (ast.BitOr(), "int", "int", True, ResourceOpKind.SCALAR_INT_BITWISE, "|="),
        (ast.BitAnd(), "int", "bool", True, ResourceOpKind.SCALAR_INT_BITWISE, "&="),
        (ast.BitXor(), "bool", "int", True, ResourceOpKind.SCALAR_INT_BITWISE, "^="),
        (ast.LShift(), "int", "int", True, ResourceOpKind.SCALAR_INT_BITWISE, "<<="),
        (ast.RShift(), "int", "int", True, ResourceOpKind.SCALAR_INT_BITWISE, ">>="),
        # Name target: sequence concat vs in-place extend vs repeat
        (ast.Add(), "str", "str", True, ResourceOpKind.SEQ_CONCAT, "+="),
        (ast.Add(), "bytes", "bytes", True, ResourceOpKind.SEQ_CONCAT, "+="),
        (ast.Add(), "tuple", "tuple", True, ResourceOpKind.SEQ_CONCAT, "+="),
        (ast.Add(), "sequence", "list", True, ResourceOpKind.SEQ_CONCAT, "+="),
        (ast.Add(), "list", "set", True, ResourceOpKind.SEQ_INPLACE_EXTEND, "+="),
        (ast.Add(), "bytearray", None, True, ResourceOpKind.SEQ_INPLACE_EXTEND, "+="),
        (ast.Add(), "str", "int", True, ResourceOpKind.UNSUPPORTED, "+="),
        (ast.Mult(), "list", "int", True, ResourceOpKind.SEQ_REPEAT, "*="),
        (ast.Mult(), "str", "bool", True, ResourceOpKind.SEQ_REPEAT, "*="),
        (ast.Mult(), "int", "list", True, ResourceOpKind.UNSUPPORTED, "*="),
        # Name target: dict merge & mutable set ops (frozenset LHS rejected)
        (ast.BitOr(), "dict", "dict", True, ResourceOpKind.DICT_MERGE, "|="),
        (ast.BitOr(), "set", "frozenset", True, ResourceOpKind.SET_OP, "|="),
        (ast.BitOr(), "frozenset", "set", True, ResourceOpKind.UNSUPPORTED, "|="),
        (ast.Sub(), "set", "set", True, ResourceOpKind.SET_OP, "-="),
        (ast.Sub(), "frozenset", "frozenset", True, ResourceOpKind.UNSUPPORTED, "-="),
        (ast.BitAnd(), "set", "frozenset", True, ResourceOpKind.SET_OP, "&="),
        (ast.BitXor(), "set", "set", True, ResourceOpKind.SET_OP, "^="),
        (ast.BitXor(), "frozenset", "set", True, ResourceOpKind.UNSUPPORTED, "^="),
        # Name target: unmodeled operators
        (ast.MatMult(), "int", "int", True, ResourceOpKind.UNSUPPORTED, "MatMult"),
        (ast.Mod(), "str", "str", True, ResourceOpKind.UNSUPPORTED, "%="),
        # Non-name target: only SCALAR_NUMERIC and SCALAR_INT_BITWISE permitted
        (ast.Add(), "int", "float", False, ResourceOpKind.SCALAR_NUMERIC, "+="),
        (ast.Sub(), "int", "int", False, ResourceOpKind.SCALAR_NUMERIC, "-="),
        (ast.Mult(), "float", "float", False, ResourceOpKind.SCALAR_NUMERIC, "*="),
        (ast.Div(), "int", "int", False, ResourceOpKind.SCALAR_NUMERIC, "/="),
        (ast.FloorDiv(), "int", "int", False, ResourceOpKind.SCALAR_NUMERIC, "//="),
        (ast.Mod(), "int", "int", False, ResourceOpKind.SCALAR_NUMERIC, "%="),
        (ast.Pow(), "int", "int", False, ResourceOpKind.SCALAR_NUMERIC, "**="),
        (ast.BitOr(), "int", "int", False, ResourceOpKind.SCALAR_INT_BITWISE, "|="),
        (ast.BitAnd(), "int", "int", False, ResourceOpKind.SCALAR_INT_BITWISE, "&="),
        (ast.BitXor(), "int", "bool", False, ResourceOpKind.SCALAR_INT_BITWISE, "^="),
        (ast.LShift(), "int", "int", False, ResourceOpKind.SCALAR_INT_BITWISE, "<<="),
        (ast.RShift(), "int", "int", False, ResourceOpKind.SCALAR_INT_BITWISE, ">>="),
        (ast.Add(), "list", "list", False, ResourceOpKind.UNSUPPORTED, "+="),
        (ast.Add(), "str", "str", False, ResourceOpKind.UNSUPPORTED, "+="),
        (ast.Mult(), "list", "int", False, ResourceOpKind.UNSUPPORTED, "*="),
        (ast.BitOr(), "dict", "dict", False, ResourceOpKind.UNSUPPORTED, "|="),
        (ast.Sub(), "set", "set", False, ResourceOpKind.UNSUPPORTED, "-="),
        (ast.BitAnd(), "set", "set", False, ResourceOpKind.UNSUPPORTED, "&="),
        (ast.BitXor(), "set", "set", False, ResourceOpKind.UNSUPPORTED, "^="),
        (ast.MatMult(), "int", "int", False, ResourceOpKind.UNSUPPORTED, "MatMult"),
        (ast.BitOr(), "float", "int", False, ResourceOpKind.UNSUPPORTED, "|="),
    ],
)
def test_classify_resource_augassign(
    op: ast.operator,
    lk: str | None,
    rk: str | None,
    is_name_target: bool,
    expected_kind: ResourceOpKind,
    expected_sym: str,
) -> None:
    result = classify_resource_augassign(op, lk, rk, is_name_target=is_name_target)
    assert result.kind is expected_kind
    assert result.op_symbol == expected_sym
    assert result.suggestion


def test_operator_table_covers_all_python_ast_operators() -> None:
    all_subclasses = set(ast.operator.__subclasses__())
    covered_instances = {type(op) for op in _ALL_AST_OPERATORS}
    assert covered_instances == all_subclasses
    for op in _ALL_AST_OPERATORS:
        bin_res = classify_resource_binop(op, None, None)
        aug_name = classify_resource_augassign(op, None, None, is_name_target=True)
        aug_sub = classify_resource_augassign(op, None, None, is_name_target=False)
        assert bin_res.kind is ResourceOpKind.UNSUPPORTED
        assert aug_name.kind is ResourceOpKind.UNSUPPORTED
        assert aug_sub.kind is ResourceOpKind.UNSUPPORTED


# ---------------------------------------------------------------------------
# 2. Nested early-return narrowing in @complexity
# ---------------------------------------------------------------------------


def test_complexity_nested_early_return_with_terminating_else_narrows_survivor() -> None:
    src = """
from guarantees import complexity
from guarantees.complexity import O

@complexity(O("1"))
def bounded_nested_else_returns(a: bool, n: int) -> int:
    if a:
        if n > 10:
            return 0
        x = 1
    else:
        return 0
    total = x
    for i in range(n):
        total += i
    return total
"""
    report = analyze_source(src)
    res = find_check(report, "complexity", function="bounded_nested_else_returns")
    assert res.outcome is not Outcome.REFUTED


def test_complexity_nested_early_returns_in_both_branches_narrow_survivor() -> None:
    src = """
from guarantees import complexity
from guarantees.complexity import O

@complexity(O("1"))
def bounded_both_branches_guard(a: bool, n: int) -> int:
    if a:
        if n > 10:
            return 0
    else:
        if n > 20:
            return 0
    total = 0
    for i in range(n):
        total += i
    return total
"""
    report = analyze_source(src)
    res = find_check(report, "complexity", function="bounded_both_branches_guard")
    assert res.outcome is not Outcome.REFUTED


def test_complexity_nested_early_return_without_else_guard_still_refutes() -> None:
    src = """
from guarantees import complexity
from guarantees.complexity import O

@complexity(O("1"))
def unguarded_else_still_linear(a: bool, n: int) -> int:
    if a:
        if n > 10:
            return 0
    total = 0
    for i in range(n):
        total += i
    return total
"""
    report = analyze_source(src)
    res = find_check(report, "complexity", function="unguarded_else_still_linear")
    assert res.outcome is Outcome.REFUTED


# ---------------------------------------------------------------------------
# 3. End-to-end parity between complexity.py and memory.py
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "spec", "req", "sig", "ret", "body"),
    [
        ("scalar_add", "1", None, "a: int, b: float", "float", "return a + b"),
        ("scalar_bitwise", "1", None, "a: int, b: int", "int", "return (a | b) & (a ^ b)"),
        (
            "scalar_shift_const",
            "1",
            "lambda a: -1000 <= a <= 1000",
            "a: int",
            "int",
            "return (a << 2) >> 1",
        ),
        (
            "seq_concat_str",
            "a + b",
            "lambda a, b: len(a) <= 10 and len(b) <= 10",
            "a: str, b: str",
            "str",
            "return a + b",
        ),
        (
            "seq_repeat_list",
            "xs",
            "lambda xs: len(xs) <= 10",
            "xs: list[int]",
            "list[int]",
            "return xs * 3",
        ),
        (
            "dict_merge_op",
            "d2",
            "lambda d2: len(d2) <= 10",
            "d2: dict[int, int]",
            "dict[int, int]",
            "return {1: 2} | d2",
        ),
        (
            "set_ops",
            "xs + ys",
            "lambda xs, ys: len(xs) <= 10 and len(ys) <= 10",
            "xs: list[int], ys: list[int]",
            "set[int]",
            "return set(xs) | set(ys)",
        ),
        (
            "aug_inplace_list",
            "xs + ys",
            "lambda xs, ys: len(xs) <= 10 and len(ys) <= 10",
            "xs: list[int], ys: list[int]",
            "list[int]",
            "xs += ys\n    return xs",
        ),
    ],
)
def test_complexity_and_memory_accept_valid_shared_ops(
    name: str, spec: str, req: str | None, sig: str, ret: str, body: str
) -> None:
    req_line = f"@requires({req})\n" if req is not None else ""
    src = f"""
from guarantees import complexity, max_memory, requires
from guarantees.complexity import O

{req_line}@complexity(O("{spec}"))
@max_memory(bytes=1048576)
def {name}({sig}) -> {ret}:
    {body}
"""
    report = analyze_source(src)
    c_res = find_check(report, "complexity", function=name)
    m_res = find_check(report, "max_memory", function=name)
    assert c_res.outcome is Outcome.VERIFIED
    assert m_res.outcome is Outcome.VERIFIED


@pytest.mark.parametrize(
    ("name", "sig", "ret", "body"),
    [
        ("matmul_op", "a: object, b: object", "object", "return a @ b"),
        ("matmul_aug", "a: object, b: object", "object", "a @= b\n    return a"),
        ("str_mod_op", "fmt: str, s: str", "str", "return fmt % s"),
        ("bitor_unknown", "a: object, b: object", "object", "return a | b"),
        ("bitor_aug_unknown", "a: object, b: object", "object", "a |= b\n    return a"),
        ("non_name_list_iadd", "xs: list[list[int]], ys: list[int]", "list[int]", "xs[0] += ys\n    return xs[0]"),
    ],
)
def test_complexity_and_memory_fail_closed_on_shared_unsupported_ops(
    name: str, sig: str, ret: str, body: str
) -> None:
    src = f"""
from guarantees import complexity, max_memory
from guarantees.complexity import O

@complexity(O("1"))
@max_memory(bytes=1024)
def {name}({sig}) -> {ret}:
    {body}
"""
    report = analyze_source(src)
    c_res = find_check(report, "complexity", function=name)
    m_res = find_check(report, "max_memory", function=name)
    assert c_res.outcome is Outcome.INCONCLUSIVE
    assert any(h.code is ReasonCode.COMPLEXITY_UNPROVEN for h in c_res.hints)
    assert m_res.outcome is Outcome.INCONCLUSIVE
    assert any(h.code is ReasonCode.MEMORY_UNPROVEN for h in m_res.hints)
