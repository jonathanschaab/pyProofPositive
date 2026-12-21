"""Tests for builtin obligation path gating, nested Optional in_set bounds, and Decimal NaN runtime checks."""

from __future__ import annotations

import ast
import decimal
from typing import Any

import pytest

from guarantees import GuaranteeViolationError, no_leak, returns
from guarantees.analyzer import Outcome, ReasonCode, analyze_source
from guarantees.analyzer.backends.smt_expr import (
    EncodeContext,
    SymVal,
    encode_returns_bounds,
    require_z3,
)
from guarantees.analyzer.backends.smt_single import execute_function_symbolic
from guarantees.analyzer.parser import parse_source
from guarantees.analyzer.static_types import IntType, OptionalType
from guarantees.analyzer.stubs import StubRegistry
from tests.conftest import find_check


def test_len_subscript_verified_when_key_guaranteed_absent_and_key_error_allowed() -> None:
    src = """
from guarantees import no_raise, requires

@requires(lambda d, k: k not in d)
@no_raise(allowed=(KeyError,))
def f(d: dict[str, int], k: str) -> int:
    return len(d[k])
"""
    rep = analyze_source(src)
    assert find_check(rep, "no_raise", function="f").outcome is Outcome.VERIFIED


def test_len_optional_expr_verified_when_key_guaranteed_absent_and_key_error_allowed() -> None:
    src = """
from guarantees import no_raise, requires

@requires(lambda d, k: k not in d)
@no_raise(allowed=(KeyError,))
def f_opt(d: dict[str, int], k: str) -> int:
    return len(None if d[k] == 0 else [1])
"""
    rep = analyze_source(src)
    assert find_check(rep, "no_raise", function="f_opt").outcome is Outcome.VERIFIED


def test_len_none_dereference_path_cond_excludes_key_error_trigger() -> None:
    z3 = require_z3()
    src = """
def f(d: dict[str, int], k: str) -> int:
    return len(None if d[k] == 0 else [1])
"""
    mod = parse_source(src)
    stubs = StubRegistry.load()
    summary = execute_function_symbolic(mod.functions[0], mod, stubs)

    key_obs = [ob for ob in summary.obligations if ob.reason_code is ReasonCode.KEY_ERROR]
    none_obs = [
        ob for ob in summary.obligations if ob.reason_code is ReasonCode.NONE_DEREFERENCE
    ]
    assert len(key_obs) == 1
    assert len(none_obs) == 1

    solver = z3.Solver()
    for ax in summary.axioms:
        solver.add(ax)
    solver.add(none_obs[0].path_cond)
    solver.add(key_obs[0].trigger_cond)
    assert solver.check() == z3.unsat


def test_list_subscript_verified_when_key_guaranteed_absent_and_key_error_allowed() -> None:
    src = """
from guarantees import no_raise, requires

@requires(lambda d, k: k not in d)
@no_raise(allowed=(KeyError,))
def g(d: dict[str, int], k: str) -> list[int]:
    return list(d[k])
"""
    rep = analyze_source(src)
    assert find_check(rep, "no_raise", function="g").outcome is Outcome.VERIFIED


def test_list_none_dereference_path_cond_excludes_key_error_trigger() -> None:
    z3 = require_z3()
    src = """
def g_none(d: dict[str, int], k: str) -> list[int]:
    return list(None if d[k] == 0 else None)
"""
    mod = parse_source(src)
    stubs = StubRegistry.load()
    summary = execute_function_symbolic(mod.functions[0], mod, stubs)

    key_obs = [ob for ob in summary.obligations if ob.reason_code is ReasonCode.KEY_ERROR]
    none_obs = [
        ob for ob in summary.obligations if ob.reason_code is ReasonCode.NONE_DEREFERENCE
    ]
    assert len(key_obs) == 1
    assert len(none_obs) == 1

    solver = z3.Solver()
    for ax in summary.axioms:
        solver.add(ax)
    solver.add(none_obs[0].path_cond)
    solver.add(key_obs[0].trigger_cond)
    assert solver.check() == z3.unsat


def test_encode_returns_bounds_in_set_flattens_nested_optional_type() -> None:
    z3 = require_z3()
    mod = parse_source("def f() -> int | None:\n    return None\n")
    ctx = EncodeContext(
        filename="<test>",
        module=mod,
        stubs=StubRegistry.load(),
        caller=mod.functions[0],
    )
    is_none = z3.Bool("is_none")
    val = z3.Int("val")
    ret_sv = SymVal(
        typ=OptionalType(OptionalType(IntType())),
        val=val,
        is_none=is_none,
    )
    checks = encode_returns_bounds(
        ret_sv,
        {},
        (ast.Constant(None), ast.Constant(1)),
        ctx,
    )
    assert checks

    solver_none = z3.Solver()
    solver_none.add(*checks, is_none)
    assert solver_none.check() == z3.sat

    solver_one = z3.Solver()
    solver_one.add(*checks, z3.Not(is_none), val == 1)
    assert solver_one.check() == z3.sat

    solver_two = z3.Solver()
    solver_two.add(*checks, z3.Not(is_none), val == 2)
    assert solver_two.check() == z3.unsat


@pytest.mark.parametrize(
    "bound_kwargs",
    [
        {"ge": 0},
        {"gt": 0},
        {"le": 10},
        {"lt": 10},
    ],
)
@pytest.mark.parametrize("redact", [False, True])
def test_runtime_returns_decimal_nan_raises_guarantee_violation(
    monkeypatch: pytest.MonkeyPatch,
    bound_kwargs: dict[str, Any],
    redact: bool,
) -> None:
    monkeypatch.setenv("GUARANTEES_RUNTIME_CHECK", "1")

    def impl(token: str) -> decimal.Decimal:
        return decimal.Decimal("NaN")

    fn = returns(**bound_kwargs)(impl)
    if redact:
        fn = no_leak(["token"])(fn)

    with pytest.raises(GuaranteeViolationError) as exc_info:
        fn("secret-token-value")

    msg = str(exc_info.value)
    assert "cannot be compared" in msg
    if redact:
        assert "<redacted>" in msg
        assert "secret-token-value" not in msg


def test_runtime_returns_decimal_in_bounds_succeeds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GUARANTEES_RUNTIME_CHECK", "1")

    @returns(ge=0, lt=10)
    def ok() -> decimal.Decimal:
        return decimal.Decimal("5")

    assert ok() == decimal.Decimal("5")
