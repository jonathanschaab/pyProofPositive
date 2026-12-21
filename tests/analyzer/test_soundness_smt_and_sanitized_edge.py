"""Edge-case soundness tests for negative integer powers, bool list indices, quantifier rollback, optional empty containers, and multi-arg str()."""

from __future__ import annotations

import ast

import pytest

from guarantees.analyzer import analyze_source
from guarantees.analyzer.backends._smt_calls import encode_quantifier
from guarantees.analyzer.backends.smt_expr import EncodeContext, encode_expr, require_z3
from guarantees.analyzer.ir import INT_T, STR_T
from guarantees.analyzer.parser import parse_source
from guarantees.analyzer.results import CheckResult, Outcome, ReasonCode
from guarantees.analyzer.stubs import StubRegistry


def _find_check(rep, guarantee: str, *, function: str) -> CheckResult:
    matches = [r for r in rep.results if r.guarantee == guarantee and r.function == function]
    assert len(matches) == 1, f"Expected 1 check for {function}@{guarantee}, got {matches!r}"
    return matches[0]


# ---------------------------------------------------------------------------
# 1. Negative integer power OverflowError for large integer bases
# ---------------------------------------------------------------------------


def test_negative_int_power_overflows_on_large_base() -> None:
    src = """
from guarantees import requires, no_raise

@requires(lambda x: x != 0)
@no_raise
def inv(x: int) -> float:
    return x ** -1
"""
    rep = analyze_source(src)
    res = _find_check(rep, "no_raise", function="inv")
    assert res.outcome is Outcome.REFUTED
    assert res.reason_code is ReasonCode.OVERFLOW_ERROR


def test_negative_int_power_bounded_base_verifies() -> None:
    src = """
from guarantees import requires, no_raise

@requires(lambda x: 1 <= x <= 1000)
@no_raise
def inv(x: int) -> float:
    return x ** -1
"""
    rep = analyze_source(src)
    res = _find_check(rep, "no_raise", function="inv")
    assert res.outcome is Outcome.VERIFIED


# ---------------------------------------------------------------------------
# 2. BoolType index coercion for list subscript store and delete
# ---------------------------------------------------------------------------


def test_list_subscript_store_with_bool_index() -> None:
    src = """
from guarantees import requires, ensures

@requires(lambda arr: len(arr) >= 2)
@ensures(lambda arr, result: result == 99)
def store_true(arr: list[int]) -> int:
    arr[True] = 99
    return arr[1]
"""
    rep = analyze_source(src)
    res = _find_check(rep, "ensures", function="store_true")
    assert res.outcome is Outcome.VERIFIED


def test_list_subscript_delete_with_bool_index() -> None:
    src = """
from guarantees import requires, ensures

@requires(lambda arr: len(arr) >= 2)
@ensures(lambda arr, result: result == 1)
def del_true(arr: list[int]) -> int:
    before = len(arr)
    del arr[True]
    return before - len(arr)
"""
    rep = analyze_source(src)
    res = _find_check(rep, "ensures", function="del_true")
    assert res.outcome is Outcome.VERIFIED


def test_dict_subscript_store_with_bool_key_not_coerced_to_int() -> None:
    src = """
from guarantees import ensures

@ensures(lambda result: result == 7)
def store_bool_key() -> int:
    d: dict[bool, int] = {False: 1}
    d[True] = 7
    return d[True]
"""
    rep = analyze_source(src)
    res = _find_check(rep, "ensures", function="store_bool_key")
    assert res.outcome is Outcome.VERIFIED


# ---------------------------------------------------------------------------
# 3. Quantifier rollback restores may_raise_flags and abstract_sources
# ---------------------------------------------------------------------------


def test_quantifier_rollback_restores_may_raise_and_abstract_sources() -> None:
    z3 = require_z3()
    mod = parse_source("def f(s: str, n: int) -> bool:\n    return True\n", filename="<test>")
    fn = mod.functions[0]
    stubs = StubRegistry()
    ctx = EncodeContext(filename="<test>", module=mod, stubs=stubs, caller=fn)
    s_sv = ctx.fresh_sym("s", STR_T)
    n_sv = ctx.fresh_sym("n", INT_T)
    assert s_sv is not None and n_sv is not None
    env = {"s": s_sv, "n": n_sv}

    # Control: verify that encoding int(s) directly appends to both may_raise_flags and abstract_sources.
    int_call = ast.parse("int(s)", mode="eval").body
    ctrl_sv = encode_expr(int_call, env, ctx, z3.BoolVal(True), record_checks=True)
    assert ctrl_sv is not None
    assert len(ctx.may_raise_flags) > 0
    assert len(ctx.abstract_sources) > 0

    expr = ast.parse("all(int(s) > 0 and i ** n > 0 for i in range(n))", mode="eval").body
    assert isinstance(expr, ast.Call)
    gen = expr.args[0]
    assert isinstance(gen, ast.GeneratorExp)

    before_flags = len(ctx.may_raise_flags)
    before_abs = len(ctx.abstract_sources)
    before_obs = len(ctx.obligations)
    before_fps = len(ctx.float_obligations)

    res = encode_quantifier(
        True,
        gen,
        env,
        ctx,
        z3.BoolVal(True),
        record_checks=True,
    )
    assert res is None
    assert len(ctx.may_raise_flags) == before_flags
    assert len(ctx.abstract_sources) == before_abs
    assert len(ctx.obligations) == before_obs
    assert len(ctx.float_obligations) == before_fps


# ---------------------------------------------------------------------------
# 4. Optional empty-container materialization in bind_sym_args
# ---------------------------------------------------------------------------


def test_optional_list_param_accepts_empty_list_literal() -> None:
    src = """
from guarantees import ensures

def _helper(xs: list[int] | None) -> int:
    if xs is None:
        return -1
    return len(xs)

@ensures(lambda result: result == 0)
def caller() -> int:
    return _helper([])
"""
    rep = analyze_source(src)
    res = _find_check(rep, "ensures", function="caller")
    assert res.outcome is Outcome.VERIFIED


def test_optional_dict_param_accepts_empty_dict_literal() -> None:
    src = """
from guarantees import ensures

def _helper_d(d: dict[str, int] | None) -> int:
    if d is None:
        return -1
    return len(d)

@ensures(lambda result: result == 0)
def caller() -> int:
    return _helper_d({})
"""
    rep = analyze_source(src)
    res = _find_check(rep, "ensures", function="caller")
    assert res.outcome is Outcome.VERIFIED


def test_optional_empty_list_and_dict_vars_materialize_preserving_is_none() -> None:
    src = """
from guarantees import ensures

def _helper_l(xs: list[int] | None) -> int:
    if xs is None:
        return -1
    return len(xs)

def _helper_d(d: dict[str, int] | None) -> int:
    if d is None:
        return -1
    return len(d)

@ensures(lambda flag, result: result == (-1 if flag else 0))
def caller_l(flag: bool) -> int:
    xs = None if flag else []
    return _helper_l(xs)

@ensures(lambda flag, result: result == (-1 if flag else 0))
def caller_d(flag: bool) -> int:
    d = None if flag else {}
    return _helper_d(d)
"""
    rep = analyze_source(src)
    assert _find_check(rep, "ensures", function="caller_l").outcome is Outcome.VERIFIED
    assert _find_check(rep, "ensures", function="caller_d").outcome is Outcome.VERIFIED


# ---------------------------------------------------------------------------
# 5. Multi-argument builtins.str demotes SANITIZED
# ---------------------------------------------------------------------------


def test_single_arg_str_preserves_sanitized() -> None:
    src = """
import html
from guarantees import sanitized, sink

@sink("html")
def render(x: str) -> None:
    ...

@sanitized(arg="u", sink="html")
def handler(u: str) -> None:
    safe = str(html.escape(u))
    render(safe)
"""
    rep = analyze_source(src)
    res = _find_check(rep, "sanitized", function="handler")
    assert res.outcome is Outcome.VERIFIED


@pytest.mark.parametrize(
    "call_expr",
    [
        'str(safe, "utf-8")',
        'str(safe, encoding="utf-8")',
        'str(safe, encoding="utf-8", errors="ignore")',
    ],
)
def test_multi_arg_str_demotes_sanitized(call_expr: str) -> None:
    src = f"""
import html
from guarantees import sanitized, sink

@sink("html")
def render(x: str) -> None:
    ...

@sanitized(arg="u", sink="html")
def handler(u: str) -> None:
    safe = html.escape(u)
    decoded = {call_expr}
    render(decoded)
"""
    rep = analyze_source(src)
    res = _find_check(rep, "sanitized", function="handler")
    assert res.outcome is Outcome.REFUTED
