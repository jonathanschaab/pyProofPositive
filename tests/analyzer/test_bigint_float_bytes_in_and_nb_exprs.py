"""Tests for flow-sensitive bigint float tracking, bytes membership totality, and non-blocking recursion expressions."""

from __future__ import annotations

import ast

import pytest

from guarantees.analyzer import Outcome, ProofBasis, ReasonCode, analyze_source
from guarantees.analyzer.backends.effects import _instr_all_exprs, _instr_exprs
from guarantees.analyzer.backends.probabilistic import _stmts_may_raise_at_runtime
from guarantees.analyzer.callgraph import CallGraph
from guarantees.analyzer.ir import (
    AssertInstr,
    AugAssignInstr,
    DeleteInstr,
    ForIterStepInstr,
    FuncOrClassDefInstr,
    MatchCaseInstr,
    SSAVar,
    UnpackAssignInstr,
    UnpackTarget,
    WithEnterInstr,
)
from guarantees.analyzer.lowering import lower_to_ssa
from guarantees.analyzer.parser import parse_source
from guarantees.analyzer.results import SourceLocation
from tests.conftest import find_check

# ---------------------------------------------------------------------------
# 1. Memory backend: flow-sensitive type tracking in bigint growth checks
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "sig", "body"),
    [
        (
            "reassigned_float_param_loop_mul",
            "x: float, n: int",
            """
    x = 1
    for _ in range(n):
        x *= 2
    return x
""",
        ),
        (
            "reassigned_float_param_pow",
            "x: float, n: int",
            """
    x = 2
    return x ** n
""",
        ),
        (
            "reassigned_float_param_builtin_pow",
            "x: float, n: int",
            """
    x = 2
    return pow(x, n)
""",
        ),
        (
            "branch_reassigned_float_param_pow",
            "x: float, c: bool, n: int",
            """
    if c:
        x = 1
    return x ** n
""",
        ),
        (
            "loop_body_reassigned_float_before_mul",
            "x: float, n: int",
            """
    for _ in range(n):
        x = 1
        x *= 2
    return x
""",
        ),
        (
            "loop_body_reassigned_float_after_mul",
            "x: float, n: int",
            """
    for _ in range(n):
        x *= 2
        x = 1
    return x
""",
        ),
        (
            "for_target_rebinds_float_param",
            "x: float, n: int",
            """
    for x in range(n):
        pass
    return x ** n
""",
        ),
        (
            "try_rebinds_float_param_before_handler_pow",
            "x: float, n: int",
            """
    try:
        x = 2
        raise ValueError("boom")
    except ValueError:
        return x ** n
""",
        ),
        (
            "match_capture_rebinds_float_param",
            "x: float, k: int, n: int",
            """
    match k:
        case x:
            return x ** n
""",
        ),
        (
            "walrus_in_if_rebinds_float_param",
            "x: float, n: int",
            """
    if (x := 2):
        return x ** n
    return 0
""",
        ),
        (
            "annassign_int_to_float_param",
            "x: float, n: int",
            """
    x: float = 2
    return x ** n
""",
        ),
    ],
)
def test_bigint_rejects_reassigned_float_parameter(name: str, sig: str, body: str) -> None:
    src = f"""
from guarantees import max_memory

@max_memory(bytes=512)
def {name}({sig}) -> object:
{body}
"""
    report = analyze_source(src)
    res = find_check(report, "max_memory", function=name)
    assert res.outcome is not Outcome.VERIFIED
    assert res.reason_code is ReasonCode.BIGINT_GROWTH_UNBOUNDED


@pytest.mark.parametrize(
    ("name", "sig", "body"),
    [
        (
            "float_param_mul_float_literal",
            "x: float",
            """
    return x * 2.0
""",
        ),
        (
            "float_param_loop_mul_int",
            "x: float, n: int",
            """
    for _ in range(n):
        x *= 2
    return x
""",
        ),
        (
            "float_param_pow_float_exp",
            "x: float",
            """
    return x ** 2.0
""",
        ),
        (
            "int_param_reassigned_float_before_pow",
            "x: int, n: int",
            """
    x = 2.0
    return x ** n
""",
        ),
        (
            "int_param_reassigned_float_both_branches",
            "x: int, c: bool, n: int",
            """
    if c:
        x = 2.0
    else:
        x = 3.0
    return x ** n
""",
        ),
    ],
)
def test_bigint_verifies_true_float_expressions(name: str, sig: str, body: str) -> None:
    src = f"""
from guarantees import max_memory

@max_memory(bytes=512)
def {name}({sig}) -> object:
{body}
"""
    report = analyze_source(src)
    res = find_check(report, "max_memory", function=name)
    assert res.outcome is Outcome.VERIFIED


# ---------------------------------------------------------------------------
# 2. Probabilistic backend: Tier 1a bytes membership range check
# ---------------------------------------------------------------------------


def _may_raise(src: str) -> bool:
    mod = parse_source(src)
    fn = mod.functions[0]
    assert mod.scope is not None
    cg = CallGraph.build([mod])
    cfg = lower_to_ssa(fn, mod)
    fn_sid = mod.scope.get_scope(fn.node).node_id
    return _stmts_may_raise_at_runtime(fn.node.body, mod, fn_sid, cg, cfg)


@pytest.mark.parametrize(
    ("name", "extra_params", "extra_dists", "expr"),
    [
        (
            "var_int_in_bytes",
            ", n: int",
            ", n=DiscreteUniform(0, 10)",
            'n in b"abc"',
        ),
        (
            "var_int_not_in_bytes",
            ", n: int",
            ", n=DiscreteUniform(0, 10)",
            'n not in b"abc"',
        ),
        (
            "high_int_in_bytes",
            "",
            "",
            '256 in b"abc"',
        ),
        (
            "neg_int_in_bytes",
            "",
            "",
            '-1 in b"abc"',
        ),
        (
            "chained_var_int_in_bytes",
            ", n: int",
            ", n=DiscreteUniform(0, 10)",
            '0 < n in b"abc"',
        ),
        (
            "chained_high_int_in_bytes",
            "",
            "",
            '0 < 256 in b"abc"',
        ),
    ],
)
def test_tier1a_rejects_unbounded_int_in_bytes(
    name: str, extra_params: str, extra_dists: str, expr: str
) -> None:
    direct_src = f"""
def target({extra_params.lstrip(', ')}) -> bool:
    return {expr}
"""
    assert _may_raise(direct_src) is True

    src = f"""
from guarantees import input_dist, percentile_complexity
from guarantees.complexity import O
from guarantees.distributions import DiscreteUniform, Uniform

@input_dist(p=Uniform(0.0, 1.0){extra_dists})
@percentile_complexity(0.9, O("1"))
def {name}(p: float{extra_params}) -> int:
    if p < 0.05:
        return 1 if ({expr}) else 0
    return 0
"""
    report = analyze_source(src)
    res = find_check(report, "percentile_complexity", function=name)
    assert not (
        res.outcome is Outcome.VERIFIED
        and res.proof_basis is ProofBasis.EXACT_SYMBOLIC_PROBABILITY
    )


@pytest.mark.parametrize(
    ("name", "expr"),
    [
        ("byte_zero_in_bytes", '0 in b"abc"'),
        ("byte_mid_in_bytes", '65 in b"abc"'),
        ("byte_max_in_bytes", '255 in b"abc"'),
        ("byte_mid_not_in_bytes", '65 not in b"abc"'),
        ("true_in_bytes", 'True in b"abc"'),
        ("false_in_bytes", 'False in b"abc"'),
        ("bytes_in_bytes", 'b"a" in b"abc"'),
        ("chained_byte_in_bytes", '0 < 65 in b"abc"'),
    ],
)
def test_tier1a_verifies_safe_bytes_membership(name: str, expr: str) -> None:
    direct_src = f"""
def target() -> bool:
    return {expr}
"""
    assert _may_raise(direct_src) is False

    src = f"""
from guarantees import input_dist, percentile_complexity
from guarantees.complexity import O
from guarantees.distributions import Uniform

@input_dist(p=Uniform(0.0, 1.0))
@percentile_complexity(0.9, O("1"))
def {name}(p: float) -> int:
    if p < 0.05:
        return 1 if ({expr}) else 0
    return 0
"""
    report = analyze_source(src)
    res = find_check(report, "percentile_complexity", function=name)
    assert res.outcome is Outcome.VERIFIED
    assert res.proof_basis is ProofBasis.EXACT_SYMBOLIC_PROBABILITY


# ---------------------------------------------------------------------------
# 3. Effects backend: evaluated subexpressions for @non_blocking recursion
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "stmt"),
    [
        (
            "rec_in_augassign_target",
            "arr[await rec_in_augassign_target(arr, n - 1, flag)] += 1",
        ),
        (
            "rec_in_delete_target",
            "del arr[await rec_in_delete_target(arr, n - 1, flag)]",
        ),
        (
            "rec_in_assert_msg",
            "assert flag, await rec_in_assert_msg(arr, n - 1, flag)",
        ),
        (
            "rec_in_match_guard",
            """match n:
        case _ if await rec_in_match_guard(arr, n - 1, flag):
            pass""",
        ),
        (
            "rec_in_unpack_target",
            "arr[await rec_in_unpack_target(arr, n - 1, flag)], y = (1, 2)",
        ),
        (
            "rec_in_for_target",
            """for arr[await rec_in_for_target(arr, n - 1, flag)] in [1]:
        pass""",
        ),
        (
            "rec_in_for_iter",
            """for _ in [await rec_in_for_iter(arr, n - 1, flag)]:
        pass""",
        ),
    ],
)
def test_non_blocking_rejects_unyielded_recursion_in_subexpressions(
    name: str, stmt: str
) -> None:
    src = f"""
import asyncio
from guarantees import non_blocking

@non_blocking
async def {name}(arr: list[int], n: int, flag: bool) -> int:
    if n <= 0:
        return 0
    {stmt}
    await asyncio.sleep(0)
    return 0
"""
    report = analyze_source(src)
    res = find_check(report, "non_blocking", function=name)
    assert res.outcome is not Outcome.VERIFIED
    assert res.reason_code is ReasonCode.UNBOUNDED_CPU_LOOP


@pytest.mark.parametrize(
    ("name", "stmt"),
    [
        (
            "yield_before_augassign_target",
            "arr[await yield_before_augassign_target(arr, n - 1, flag)] += 1",
        ),
        (
            "yield_before_delete_target",
            "del arr[await yield_before_delete_target(arr, n - 1, flag)]",
        ),
        (
            "yield_before_assert_msg",
            "assert flag, await yield_before_assert_msg(arr, n - 1, flag)",
        ),
        (
            "yield_before_match_guard",
            """match n:
        case _ if await yield_before_match_guard(arr, n - 1, flag):
            pass""",
        ),
        (
            "yield_before_unpack_target",
            "arr[await yield_before_unpack_target(arr, n - 1, flag)], y = (1, 2)",
        ),
    ],
)
def test_non_blocking_verifies_recursion_after_unconditional_yield(
    name: str, stmt: str
) -> None:
    src = f"""
import asyncio
from guarantees import non_blocking

@non_blocking
async def {name}(arr: list[int], n: int, flag: bool) -> int:
    if n <= 0:
        return 0
    await asyncio.sleep(0)
    {stmt}
    return 0
"""
    report = analyze_source(src)
    res = find_check(report, "non_blocking", function=name)
    assert res.outcome is Outcome.VERIFIED


@pytest.mark.parametrize(
    ("name", "stmt"),
    [
        (
            "sleep_only_in_assert_msg",
            "assert flag, await asyncio.sleep(0)",
        ),
        (
            "sleep_only_in_match_guard",
            """match n:
        case _ if await asyncio.sleep(0):
            pass""",
        ),
    ],
)
def test_non_blocking_does_not_treat_conditional_subexpr_as_yield(
    name: str, stmt: str
) -> None:
    src = f"""
import asyncio
from guarantees import non_blocking

@non_blocking
async def {name}(n: int, flag: bool) -> int:
    if n <= 0:
        return 0
    {stmt}
    return await {name}(n - 1, flag)
"""
    report = analyze_source(src)
    res = find_check(report, "non_blocking", function=name)
    assert res.outcome is not Outcome.VERIFIED
    assert res.reason_code is ReasonCode.UNBOUNDED_CPU_LOOP


def test_instr_all_exprs_includes_pattern_and_target_subtrees() -> None:
    loc = SourceLocation(file="t.py", line=1, col=0)
    sub_call = ast.parse("arr[rec()]", mode="eval").body
    val_node = ast.Constant(value=1)
    assert isinstance(sub_call, ast.Subscript)

    aug = AugAssignInstr(
        target_ast=sub_call, target_var=None, target_root="arr", op=ast.Add(), value=val_node, location=loc
    )
    assert _instr_exprs(aug) == (val_node,)
    assert _instr_all_exprs(aug) == (sub_call, val_node)

    dele = DeleteInstr(targets=(sub_call,), deleted_names=(), mutated_roots=("arr",), location=loc)
    assert _instr_exprs(dele) == ()
    assert _instr_all_exprs(dele) == (sub_call,)

    asrt = AssertInstr(test=val_node, msg=sub_call, location=loc)
    assert _instr_exprs(asrt) == (val_node,)
    assert _instr_all_exprs(asrt) == (val_node, sub_call)

    match_val = ast.parse("rec()", mode="eval").body
    cls_expr = ast.parse("get_cls()", mode="eval").body
    key_expr = ast.parse("get_key()", mode="eval").body
    pat = ast.MatchOr(
        patterns=[
            ast.MatchValue(value=match_val),
            ast.MatchMapping(keys=[key_expr], patterns=[ast.MatchAs()], rest=None),
            ast.MatchClass(cls=cls_expr, patterns=[], kwd_attrs=[], kwd_patterns=[]),
        ]
    )
    mc = MatchCaseInstr(
        subject=val_node,
        pattern=pat,
        guard=sub_call,
        bound_vars=(),
        true_bb=1,
        false_bb=2,
        location=loc,
    )
    assert _instr_exprs(mc) == (val_node,)
    assert _instr_all_exprs(mc) == (val_node, match_val, key_expr, cls_expr, sub_call)

    seq_target = UnpackTarget(
        kind="sequence",
        children=(
            UnpackTarget(kind="subscript", container="arr", target_ast=sub_call),
            UnpackTarget(kind="name", var=SSAVar(name="y", version=0)),
        ),
    )
    unp = UnpackAssignInstr(target=seq_target, expr=val_node, location=loc)
    assert _instr_exprs(unp) == (val_node,)
    assert _instr_all_exprs(unp) == (val_node, sub_call)

    we = WithEnterInstr(context_expr=val_node, optional_var=seq_target, is_async=False, with_id=0, location=loc)
    assert _instr_exprs(we) == (val_node,)
    assert _instr_all_exprs(we) == (val_node, sub_call)

    fi = ForIterStepInstr(target=seq_target, iter_expr=val_node, is_async=False, loop_node_id=1, location=loc)
    assert _instr_exprs(fi) == ()
    assert _instr_all_exprs(fi) == (val_node, sub_call)

    mod_cls = ast.parse("@dec()\nclass C(base()):\n    pass\n").body[0]
    assert isinstance(mod_cls, ast.ClassDef)
    fcd = FuncOrClassDefInstr(stmt=mod_cls, target=SSAVar(name="C", version=0), location=loc)
    assert _instr_exprs(fcd) == ()
    assert _instr_all_exprs(fcd) == (mod_cls.decorator_list[0], mod_cls.bases[0])
