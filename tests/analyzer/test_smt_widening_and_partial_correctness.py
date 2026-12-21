"""Tests for int-to-float argument widening and partial-correctness callee @no_raise checks."""

from __future__ import annotations

from pathlib import Path

import pytest
import z3

from guarantees.analyzer.backends.smt_single import execute_function_symbolic
from guarantees.analyzer.engine import analyze_file, analyze_source
from guarantees.analyzer.parser import parse_file
from guarantees.analyzer.results import Outcome, ReasonCode
from guarantees.analyzer.stubs import StubRegistry
from tests.conftest import find_check


def test_workspace_callee_int_to_float_widening_avoids_overflow_error() -> None:
    src = """
from guarantees import no_raise

@no_raise
def g(y: float) -> float:
    return 0.0

@no_raise
def caller(x: int) -> float:
    return g(x)
"""
    rep = analyze_source(src)
    assert find_check(rep, "no_raise", function="g").outcome is Outcome.VERIFIED
    caller_res = find_check(rep, "no_raise", function="caller")
    assert caller_res.outcome is Outcome.INCONCLUSIVE
    assert caller_res.reason_code is ReasonCode.UNSUPPORTED_CONSTRUCT


def test_stub_callee_int_to_float_widening_verifies_caller_with_overflow_allowed(
    tmp_path: Path,
) -> None:
    stub = tmp_path / "ext_fp.guarantees.pyi"
    stub.write_text(
        """
from guarantees import no_nan_or_inf, no_raise, pure, requires

@pure
@requires(lambda x: x >= 0.0)
@no_raise(allowed=(OverflowError,))
@no_nan_or_inf
def c_fn(x: float) -> float: ...
""",
        encoding="utf-8",
    )
    mod = tmp_path / "caller_ok.py"
    mod.write_text(
        """
import ext_fp
from guarantees import no_nan_or_inf, no_raise, requires

@requires(lambda x: x >= 0)
@no_raise(allowed=(OverflowError,))
@no_nan_or_inf
def caller(x: int) -> float:
    _ = ext_fp.c_fn(x)
    return float(x)
""",
        encoding="utf-8",
    )
    rep = analyze_file(mod)
    assert find_check(rep, "no_raise", function="caller").outcome is Outcome.VERIFIED
    assert find_check(rep, "no_nan_or_inf", function="caller").outcome is Outcome.VERIFIED


def test_stub_callee_int_to_float_widening_gates_overflow_before_requires_and_float_obligations(
    tmp_path: Path,
) -> None:
    stub = tmp_path / "ext_fp_raw.guarantees.pyi"
    stub.write_text(
        """
from guarantees import no_raise, pure, requires

@pure
@requires(lambda x: x >= 0.0)
@no_raise(allowed=(OverflowError,))
def c_fn(x: float) -> float: ...
""",
        encoding="utf-8",
    )
    mod_path = tmp_path / "caller_raw.py"
    mod_path.write_text(
        """
import ext_fp_raw
from guarantees import no_nan_or_inf, no_raise, requires

@requires(lambda x: x >= 0)
@no_raise(allowed=(OverflowError,))
@no_nan_or_inf
def caller(x: int) -> float:
    return ext_fp_raw.c_fn(x)
""",
        encoding="utf-8",
    )
    mod = parse_file(mod_path)
    stubs = StubRegistry.load(sibling_dirs=(tmp_path,))
    summary = execute_function_symbolic(mod.functions[0], mod, stubs)

    overflow_obs = [
        ob for ob in summary.obligations if ob.reason_code is ReasonCode.OVERFLOW_ERROR
    ]
    pre_obs = [
        ob
        for ob in summary.obligations
        if ob.reason_code is ReasonCode.CALLEE_PRECONDITION_FAILED
    ]
    assert len(overflow_obs) == 1
    assert len(pre_obs) == 1
    assert len(summary.float_obligations) == 1

    overflow_trigger = overflow_obs[0].trigger_cond

    # Precondition check must exclude inputs where int-to-float widening already raised OverflowError.
    s_pre = z3.Solver()
    s_pre.add(pre_obs[0].path_cond, overflow_trigger)
    assert s_pre.check() == z3.unsat

    # Return float finiteness obligation must exclude inputs where widening already raised OverflowError.
    s_fp = z3.Solver()
    s_fp.add(summary.float_obligations[0].path_cond, overflow_trigger)
    assert s_fp.check() == z3.unsat


def test_stub_callee_int_to_float_widening_without_overflow_allowed_refutes(
    tmp_path: Path,
) -> None:
    stub = tmp_path / "ext_fp.guarantees.pyi"
    stub.write_text(
        """
from guarantees import no_raise, pure

@pure
@no_raise
def c_fn(x: float) -> float: ...
""",
        encoding="utf-8",
    )
    mod = tmp_path / "caller_bad.py"
    mod.write_text(
        """
import ext_fp
from guarantees import no_raise

@no_raise
def caller(x: int) -> float:
    return ext_fp.c_fn(x)
""",
        encoding="utf-8",
    )
    rep = analyze_file(mod)
    res = find_check(rep, "no_raise", function="caller")
    assert res.outcome is Outcome.REFUTED
    assert res.reason_code is ReasonCode.OVERFLOW_ERROR
    assert res.counterexample is not None
    assert res.counterexample.exception_type == "OverflowError"


@pytest.mark.parametrize("guarantee", ["returns", "ensures", "no_nan_or_inf"])
def test_partial_correctness_caller_accepts_callee_without_no_raise(
    guarantee: str,
) -> None:
    src = """
from guarantees import ensures, no_nan_or_inf, pure, returns

@pure
@returns(type=int, ge=0)
def helper(x: int) -> int:
    return x if x >= 0 else -x

@returns(type=int, ge=0)
@ensures(lambda x, result: result >= 0)
@no_nan_or_inf
def caller(x: int) -> int:
    return helper(x)
"""
    rep = analyze_source(src)
    assert find_check(rep, "returns", function="helper").outcome is Outcome.VERIFIED
    assert find_check(rep, guarantee, function="caller").outcome is Outcome.VERIFIED


def test_partial_correctness_caller_does_not_verify_with_weaker_callee_returns() -> None:
    src = """
from guarantees import pure, returns

@pure
@returns(type=int, ge=-1)
def helper(x: int) -> int:
    return -1 if x < 0 else x

@returns(type=int, ge=0)
def caller(x: int) -> int:
    return helper(x)
"""
    rep = analyze_source(src)
    res = find_check(rep, "returns", function="caller")
    assert res.outcome is Outcome.INCONCLUSIVE


@pytest.mark.parametrize(
    ("caller_requires", "expected_outcome"),
    [
        ("@requires(lambda x: x > 0)\n", Outcome.VERIFIED),
        ("", Outcome.INCONCLUSIVE),
    ],
    ids=["precondition_satisfied", "precondition_unconstrained"],
)
def test_partial_correctness_caller_enforces_callee_requires_without_no_raise(
    caller_requires: str,
    expected_outcome: Outcome,
) -> None:
    src = f"""
from guarantees import ensures, pure, requires, returns

@pure
@requires(lambda x: x > 0)
@returns(type=int, ge=1)
def helper(x: int) -> int:
    return x

{caller_requires}@ensures(lambda x, result: result >= 1)
def caller(x: int) -> int:
    return helper(x)
"""
    rep = analyze_source(src)
    res = find_check(rep, "ensures", function="caller")
    assert res.outcome is expected_outcome


def test_partial_correctness_callee_without_no_raise_inside_try_is_inconclusive() -> None:
    src = """
from guarantees import pure, returns

@pure
@returns(type=int, ge=0)
def helper(x: int) -> int:
    return x if x >= 0 else -x

@returns(type=int, ge=0)
def caller(x: int) -> int:
    try:
        return helper(x)
    except ValueError:
        return -1
"""
    rep = analyze_source(src)
    res = find_check(rep, "returns", function="caller")
    assert res.outcome is Outcome.INCONCLUSIVE
    assert res.reason_code is ReasonCode.MISSING_CALLEE_SPEC


def test_no_raise_caller_rejects_callee_without_no_raise() -> None:
    src = """
from guarantees import no_raise, pure, returns

@pure
@returns(type=int, ge=0)
def helper(x: int) -> int:
    return x if x >= 0 else -x

@no_raise
def caller(x: int) -> int:
    return helper(x)
"""
    rep = analyze_source(src)
    res = find_check(rep, "no_raise", function="caller")
    assert res.outcome is Outcome.INCONCLUSIVE
    assert res.reason_code is ReasonCode.MISSING_CALLEE_SPEC
