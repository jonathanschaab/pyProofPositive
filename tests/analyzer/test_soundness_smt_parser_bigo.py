"""Soundness tests for UF axiom rollback, BoolType arithmetic, parser diagnostics, and BigO parsing."""

from __future__ import annotations

import ast
from fractions import Fraction

import pytest

from guarantees.analyzer.backends.smt_expr import (
    EncodeContext,
    SymVal,
    encode_expr,
    fp64_sort,
    require_z3,
)
from guarantees.analyzer.engine import analyze_source
from guarantees.analyzer.ir import BOOL_T, FLOAT_T, INT_T, OptionalType
from guarantees.analyzer.parser import parse_source
from guarantees.analyzer.results import Outcome, ProofBasis, ReasonCode
from guarantees.analyzer.stubs import StubRegistry
from guarantees.complexity import BigO, Term
from guarantees.exceptions import InvalidSpecError
from tests.conftest import find_check


# ---------------------------------------------------------------------------
# UF axiom rollback and quantifier gating
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("quant_src", "followup_src", "uf_key", "is_float"),
    [
        (
            'all(str(i) == "0" and unknown_fn(i) for i in range(n))',
            'str(x) == "0"',
            "__uf_str_int",
            False,
        ),
        (
            'all(str(float(i)) == "0.0" and unknown_fn(i) for i in range(n))',
            'str(f) == "-0.0"',
            "__uf_str_float",
            True,
        ),
    ],
)
def test_quantifier_failure_does_not_suppress_followup_str_uf_axioms(
    quant_src: str, followup_src: str, uf_key: str, is_float: bool
) -> None:
    z3 = require_z3()
    mod = parse_source(
        """
def caller(n: int) -> bool:
    return True
"""
    )
    ctx = EncodeContext(
        filename="<test>",
        module=mod,
        stubs=StubRegistry.load(),
        caller=mod.functions[0],
    )
    fp64 = fp64_sort()
    x_sym = z3.Int("x")
    f_sym = z3.FP("f", fp64)
    env = {
        "n": SymVal(typ=INT_T, val=z3.Int("n")),
        "x": SymVal(typ=INT_T, val=x_sym),
        "f": SymVal(typ=FLOAT_T, val=f_sym),
    }

    q_node = ast.parse(quant_src, mode="eval").body
    assert encode_expr(q_node, env, ctx, z3.BoolVal(True)) is None
    assert uf_key not in ctx.emitted_uf_axioms
    assert ctx.axioms == []

    followup_node = ast.parse(followup_src, mode="eval").body
    sv = encode_expr(followup_node, env, ctx, z3.BoolVal(True))
    assert sv is not None
    assert sv.typ == BOOL_T
    assert uf_key in ctx.emitted_uf_axioms
    assert ctx.axioms

    solver = z3.Solver()
    for ax in ctx.axioms:
        solver.add(ax)
    if is_float:
        solver.add(f_sym == z3.fpMinusZero(fp64))
    else:
        solver.add(x_sym == 0)
    solver.add(z3.Not(sv.val))
    assert solver.check() == z3.unsat


def test_encode_quantifier_rolls_back_emitted_uf_axioms_on_abort() -> None:
    from guarantees.analyzer.backends import _smt_calls

    z3 = require_z3()
    mod = parse_source(
        """
def caller(n: int) -> bool:
    return True
"""
    )
    ctx = EncodeContext(
        filename="<test>",
        module=mod,
        stubs=StubRegistry.load(),
        caller=mod.functions[0],
    )
    ctx.emitted_uf_axioms.add("__preexisting_uf")
    preexisting_ax = z3.BoolVal(True)
    ctx.axioms.append(preexisting_ax)

    # Trigger an axiom addition and UF key registration inside a quantifier body that then aborts.
    orig_encode = _smt_calls.encode_expr

    def _inject_then_abort(node, env, c, path_cond, **kwargs):  # type: ignore[no-untyped-def]
        if c.in_quantifier > 0:
            c.emitted_uf_axioms.add("__uf_str_int")
            c.axioms.append(z3.Int("leak_check") == 0)
            return None
        return orig_encode(node, env, c, path_cond, **kwargs)

    monkey = pytest.MonkeyPatch()
    monkey.setattr(_smt_calls, "encode_expr", _inject_then_abort)
    try:
        q_node = ast.parse("all(i > 0 for i in range(n))", mode="eval").body
        assert isinstance(q_node, ast.Call)
        gen = q_node.args[0]
        assert isinstance(gen, ast.GeneratorExp)
        res = _smt_calls.encode_quantifier(
            True,
            gen,
            {"n": SymVal(typ=INT_T, val=z3.Int("n"))},
            ctx,
            z3.BoolVal(True),
            branch_path=("caller",),
            record_checks=True,
        )
    finally:
        monkey.undo()

    assert res is None
    assert ctx.emitted_uf_axioms == {"__preexisting_uf"}
    assert ctx.axioms == [preexisting_ax]


def test_encode_quantifier_rolls_back_emitted_uf_axioms_on_exception() -> None:
    from guarantees.analyzer.backends import _smt_calls

    z3 = require_z3()
    mod = parse_source(
        """
def caller(n: int) -> bool:
    return True
"""
    )
    ctx = EncodeContext(
        filename="<test>",
        module=mod,
        stubs=StubRegistry.load(),
        caller=mod.functions[0],
    )
    orig_encode = _smt_calls.encode_expr

    def _inject_then_raise(node, env, c, path_cond, **kwargs):  # type: ignore[no-untyped-def]
        if c.in_quantifier > 0:
            c.emitted_uf_axioms.add("__uf_str_float")
            c.axioms.append(z3.Int("leak_exc") == 1)
            raise RuntimeError("boom")
        return orig_encode(node, env, c, path_cond, **kwargs)

    monkey = pytest.MonkeyPatch()
    monkey.setattr(_smt_calls, "encode_expr", _inject_then_raise)
    try:
        q_node = ast.parse("all(i > 0 for i in range(n))", mode="eval").body
        assert isinstance(q_node, ast.Call)
        gen = q_node.args[0]
        assert isinstance(gen, ast.GeneratorExp)
        with pytest.raises(RuntimeError, match="boom"):
            _smt_calls.encode_quantifier(
                True,
                gen,
                {"n": SymVal(typ=INT_T, val=z3.Int("n"))},
                ctx,
                z3.BoolVal(True),
                branch_path=("caller",),
                record_checks=True,
            )
    finally:
        monkey.undo()

    assert ctx.emitted_uf_axioms == set()
    assert ctx.axioms == []
    assert ctx.in_quantifier == 0


# ---------------------------------------------------------------------------
# BoolType integer unary and binary arithmetic
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("expr", "expected_val"),
    [
        ("+True", 1),
        ("+False", 0),
        ("-True", -1),
        ("-False", 0),
        ("~True", -2),
        ("~False", -1),
        ("True + 1", 2),
        ("True + False", 1),
        ("True * 2", 2),
        ("True // 1", 1),
        ("True % 2", 1),
        ("True & 1", 1),
        ("1 & False", 0),
        ("1 | False", 1),
        ("2 | True", 3),
        ("(-2) | True", -1),
        ("True ^ 1", 0),
        ("2 ^ True", 3),
        ("(-1) ^ True", -2),
        ("3 ** True", 3),
        ("3 ** False", 1),
        ("3 << True", 6),
        ("3 >> True", 1),
    ],
)
def test_bool_int_unary_and_binary_expressions_match_python(expr: str, expected_val: int) -> None:
    src = f"""
from guarantees import ensures

@ensures(lambda result: result == {expected_val})
def f() -> int:
    return {expr}
"""
    res = find_check(analyze_source(src), "ensures", function="f")
    assert res.outcome is Outcome.VERIFIED


def test_bool_int_arithmetic_preserves_bool_type_for_bool_bitwise_and_handles_div_zero() -> None:
    z3 = require_z3()
    mod = parse_source("def f() -> bool:\n    return True\n")
    ctx = EncodeContext(
        filename="<test>",
        module=mod,
        stubs=StubRegistry.load(),
        caller=mod.functions[0],
    )
    sv_and = encode_expr(ast.parse("True & False", mode="eval").body, {}, ctx, z3.BoolVal(True))
    sv_or = encode_expr(ast.parse("True | False", mode="eval").body, {}, ctx, z3.BoolVal(True))
    sv_xor = encode_expr(ast.parse("True ^ False", mode="eval").body, {}, ctx, z3.BoolVal(True))
    assert sv_and is not None and sv_and.typ == BOOL_T
    assert sv_or is not None and sv_or.typ == BOOL_T
    assert sv_xor is not None and sv_xor.typ == BOOL_T

    sv_mixed = encode_expr(ast.parse("True & 1", mode="eval").body, {}, ctx, z3.BoolVal(True))
    assert sv_mixed is not None and sv_mixed.typ == INT_T

    src_div = """
from guarantees import no_raise

@no_raise
def bad_div() -> float:
    return 1 / False
"""
    assert find_check(analyze_source(src_div), "no_raise", function="bad_div").outcome is Outcome.REFUTED

    src_ok_div = """
from guarantees import ensures

@ensures(lambda result: result == 0.5)
def ok_div() -> float:
    return True / 2
"""
    assert find_check(analyze_source(src_ok_div), "ensures", function="ok_div").outcome is Outcome.VERIFIED


@pytest.mark.parametrize(
    "expr",
    [
        "+b",
        "-b",
        "~b",
        "b + 1",
        "b & 1",
    ],
)
def test_optional_bool_arithmetic_still_reports_none_dereference(expr: str) -> None:
    z3 = require_z3()

    mod = parse_source("def f(b: bool | None) -> int:\n    return 0\n")
    ctx = EncodeContext(
        filename="<test>",
        module=mod,
        stubs=StubRegistry.load(),
        caller=mod.functions[0],
    )
    b_sv = SymVal(
        typ=OptionalType(BOOL_T),
        val=z3.Bool("b"),
        is_none=z3.Bool("b_is_none"),
    )
    node = ast.parse(expr, mode="eval").body
    res = encode_expr(node, {"b": b_sv}, ctx, z3.BoolVal(True))
    assert res is not None
    assert any(ob.reason_code is ReasonCode.NONE_DEREFERENCE for ob in ctx.obligations)


def test_bool_int_wrong_expectation_is_refuted() -> None:
    src = """
from guarantees import ensures

@ensures(lambda result: result == 0)
def f() -> int:
    return ~False
"""
    assert find_check(analyze_source(src), "ensures", function="f").outcome is Outcome.REFUTED


# ---------------------------------------------------------------------------
# parser.py: shadowed call-form names and guarantee decorators on ClassDef
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "src",
    [
        """
from guarantees import sink

def helper(sink):
    return sink(1)
""",
        """
from guarantees import pure

def helper(pure):
    return pure(1)
""",
        """
from guarantees import no_raise

def helper(fn):
    no_raise = fn
    return no_raise(1)
""",
    ],
)
def test_shadowed_decorator_name_in_call_position_emits_no_diagnostic(src: str) -> None:
    rep = analyze_source(src)
    assert rep.results == ()
    assert rep.exit_code() == 0


def test_unshadowed_call_form_decorator_still_emits_unsupported_construct() -> None:
    src = """
from guarantees import no_raise

def g(x: int) -> int:
    return 10 // x

wrapped = no_raise(g)
"""
    rep = analyze_source(src)
    assert len(rep.results) == 1
    res = rep.results[0]
    assert res.outcome is Outcome.INCONCLUSIVE
    assert res.proof_basis is ProofBasis.GATEKEEPER_REJECTED
    assert res.reason_code is ReasonCode.UNSUPPORTED_CONSTRUCT


@pytest.mark.parametrize(
    ("src", "expected_cls", "expected_dec"),
    [
        (
            """
from guarantees import pure

@pure
class C:
    pass
""",
            "C",
            "pure",
        ),
        (
            """
from guarantees import no_raise

@no_raise()
class C:
    pass
""",
            "C",
            "no_raise",
        ),
        (
            """
from guarantees import pure

class Outer:
    @pure
    class Inner:
        pass
""",
            "Outer.Inner",
            "pure",
        ),
    ],
)
def test_guarantee_decorator_on_class_emits_single_invalid_spec_diagnostic(
    src: str, expected_cls: str, expected_dec: str
) -> None:
    rep = analyze_source(src)
    assert len(rep.results) == 1
    res = rep.results[0]
    assert res.qualname == expected_cls
    assert res.outcome is Outcome.INCONCLUSIVE
    assert res.proof_basis is ProofBasis.GATEKEEPER_REJECTED
    assert res.reason_code is ReasonCode.INVALID_SPEC
    assert f"@{expected_dec}" in res.message
    assert expected_cls in res.message
    assert rep.exit_code() == 2


def test_standard_class_decorator_emits_no_diagnostic() -> None:
    src = """
from dataclasses import dataclass
from guarantees import pure

@dataclass
class Point:
    x: int
    y: int
"""
    rep = analyze_source(src)
    assert rep.results == ()
    assert rep.exit_code() == 0


# ---------------------------------------------------------------------------
# BigO rational constant exponents on numeric bases
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "expr",
    [
        "2^(1/2)",
        "2^(0)",
        "3^(3/2)",
        "2**(1/2)",
    ],
)
def test_bigo_numeric_base_with_paren_rational_exponent_is_constant(expr: str) -> None:
    bound = BigO.parse(expr)
    assert bound == BigO.parse("1")
    assert bound.terms == (Term.constant(),)


@pytest.mark.parametrize(
    "expr",
    [
        "2^(-1/2)",
        "2^(1/0)",
        "2^(2000)",
    ],
)
def test_bigo_numeric_base_with_invalid_paren_exponent_raises(expr: str) -> None:
    with pytest.raises(InvalidSpecError):
        BigO.parse(expr)


def test_bigo_numeric_base_with_paren_variable_exponent_stays_exponential() -> None:
    bound = BigO.parse("2^(n)")
    assert bound != BigO.parse("1")
    assert bound.terms[0].exp_bases == (("n", Fraction(2)),)
    assert bound == BigO.parse("2^n")
