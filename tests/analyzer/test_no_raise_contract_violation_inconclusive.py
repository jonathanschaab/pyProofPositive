"""Tests for non-aborting callee @requires obligations under @no_raise."""

from __future__ import annotations

from guarantees.analyzer import Outcome, ProofBasis, ReasonCode, analyze_source
from guarantees.analyzer.backends.smt_single import check_no_raise
from guarantees.analyzer.parser import GuaranteeKind, parse_source
from guarantees.analyzer.stubs import StubRegistry
from tests.conftest import find_check


def test_unproven_callee_requires_is_inconclusive_under_no_raise() -> None:
    src = """
from guarantees import no_raise, requires

@requires(lambda x: x > 0)
@no_raise
def helper(x: int) -> int:
    return x + 1

@no_raise
def caller(x: int) -> int:
    return helper(x)
"""
    res = find_check(analyze_source(src), "no_raise", function="caller")
    assert res.outcome is Outcome.INCONCLUSIVE
    assert res.proof_basis is ProofBasis.UNPROVEN_SUBSET
    assert res.reason_code is ReasonCode.CALLEE_PRECONDITION_FAILED
    assert res.counterexample is None


def test_unproven_callee_requires_in_try_except_exception_skips_handler_routing() -> None:
    """Invoke check_no_raise directly to exercise exec_try_ir past the BROAD_EXCEPT gatekeeper."""
    src = """
from guarantees import no_raise, requires

@requires(lambda x: x > 0)
@no_raise
def helper(x: int) -> int:
    return x + 1

@no_raise
def caller(x: int) -> int:
    try:
        return helper(x)
    except Exception:
        return 0
"""
    mod = parse_source(src)
    funcs = {fn.name: fn for fn in mod.functions}
    helper = funcs["helper"]
    caller = funcs["caller"]
    spec = caller.get_guarantees(GuaranteeKind.NO_RAISE)[0]

    res = check_no_raise(
        caller,
        mod,
        spec,
        StubRegistry(),
        workspace_funcs={"helper": (helper, mod)},
    )
    assert res.outcome is Outcome.INCONCLUSIVE
    assert res.proof_basis is ProofBasis.UNPROVEN_SUBSET
    assert res.reason_code is ReasonCode.CALLEE_PRECONDITION_FAILED
    assert res.counterexample is None
    assert "Cannot determine exception subclass relation" not in res.message
    assert all(
        "Cannot determine exception subclass relation" not in hint.message
        for hint in res.hints
    )


def test_unproven_callee_requires_in_try_except_value_error_skips_handler_routing() -> None:
    """Verify end-to-end analyze_source preserves CALLEE_PRECONDITION_FAILED without ambiguity hints."""
    src = """
from guarantees import no_raise, requires

@requires(lambda x: x > 0)
@no_raise
def helper(x: int) -> int:
    return x + 1

@no_raise
def caller(x: int) -> int:
    try:
        return helper(x)
    except ValueError:
        return 0
"""
    res = find_check(analyze_source(src), "no_raise", function="caller")
    assert res.outcome is Outcome.INCONCLUSIVE
    assert res.proof_basis is ProofBasis.UNPROVEN_SUBSET
    assert res.reason_code is ReasonCode.CALLEE_PRECONDITION_FAILED
    assert res.counterexample is None
    assert "Cannot determine exception subclass relation" not in res.message
    assert all(
        "Cannot determine exception subclass relation" not in hint.message
        for hint in res.hints
    )


def test_satisfied_callee_requires_verifies_under_no_raise() -> None:
    src = """
from guarantees import no_raise, requires

@requires(lambda x: x > 0)
@no_raise
def helper(x: int) -> int:
    return x + 1

@requires(lambda x: x > 0)
@no_raise
def caller(x: int) -> int:
    return helper(x)
"""
    res = find_check(analyze_source(src), "no_raise", function="caller")
    assert res.outcome is Outcome.VERIFIED
    assert res.proof_basis is ProofBasis.DEDUCTIVE_SMT
    assert res.reason_code is None


def test_domain_guarded_stdlib_stub_still_refutes_with_value_error() -> None:
    src = """
import math
from guarantees import no_raise

@no_raise
def caller(x: float) -> float:
    return math.sqrt(x)
"""
    res = find_check(analyze_source(src), "no_raise", function="caller")
    assert res.outcome is Outcome.REFUTED
    assert res.proof_basis is ProofBasis.COUNTEREXAMPLE_SMT
    assert res.counterexample is not None
    assert res.counterexample.exception_type == "ValueError"
