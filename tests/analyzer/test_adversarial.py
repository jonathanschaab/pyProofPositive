"""Adversarial soundness regression tests guarding positive-proof boundaries."""

from __future__ import annotations

import pytest

from guarantees.analyzer import Outcome, ProofBasis, ReasonCode, analyze_source
from tests.conftest import find_check


def test_false_invariant_cannot_spoof_terminates_or_complexity() -> None:
    """An unproven `# invariant: False` must never vacuously prove termination or complexity."""
    src = """
from guarantees import terminates, complexity, O

@terminates
@complexity(O("1"))
def spoof_infinite(n: int) -> int:
    while n > 0:
        # invariant: False
        # decreases: n
        n += 1
    return n
"""
    rep = analyze_source(src)
    term = find_check(rep, "terminates", function="spoof_infinite")
    comp = find_check(rep, "complexity", function="spoof_infinite")
    assert term.outcome is Outcome.INCONCLUSIVE
    assert term.proof_basis is ProofBasis.UNPROVEN_SUBSET
    assert term.reason_code is ReasonCode.INVALID_INVARIANT
    assert comp.outcome is Outcome.INCONCLUSIVE
    assert comp.proof_basis is ProofBasis.UNPROVEN_SUBSET
    assert comp.reason_code is ReasonCode.INVALID_INVARIANT


def test_non_inductive_invariant_cannot_spoof_terminates() -> None:
    src = """
from guarantees import terminates

@terminates
def non_inductive(n: int) -> int:
    flag = 0
    while n > 0:
        # invariant: flag == 0
        # decreases: n
        if flag == 0:
            n -= 1
            flag = 1
        else:
            n += 1
    return n
"""
    rep = analyze_source(src)
    res = find_check(rep, "terminates", function="non_inductive")
    assert res.outcome is Outcome.INCONCLUSIVE
    assert res.proof_basis is ProofBasis.UNPROVEN_SUBSET
    assert res.reason_code is ReasonCode.WEAK_INVARIANT


def test_valid_inductive_invariant_and_rank_verify_terminates() -> None:
    """Positive control paired with invalid/weak invariant rejections."""
    src = """
from guarantees import terminates

@terminates
def valid_countdown(n: int) -> int:
    flag = 0
    while n > 0:
        # invariant: flag == 0
        # decreases: n
        n -= 1
    return flag
"""
    res = find_check(analyze_source(src), "terminates", function="valid_countdown")
    assert res.outcome is Outcome.VERIFIED
    assert res.proof_basis is ProofBasis.DEDUCTIVE_SMT
    assert res.reason_code is None


@pytest.mark.parametrize(
    ("fn_name", "src", "outcome", "basis", "reason"),
    [
        (
            "big_string_repeat",
            """
from guarantees import max_memory

@max_memory(bytes=512)
def big_string_repeat(n: int) -> str:
    return "a" * n
""",
            Outcome.REFUTED,
            ProofBasis.COUNTEREXAMPLE_SMT,
            ReasonCode.MEMORY_EXCEEDED,
        ),
        (
            "bounded_string_repeat",
            """
from guarantees import max_memory, requires

@requires(lambda n: 0 <= n <= 10)
@max_memory(bytes=512)
def bounded_string_repeat(n: int) -> str:
    return "a" * n
""",
            Outcome.VERIFIED,
            ProofBasis.DEDUCTIVE_SMT,
            None,
        ),
        (
            "unbounded_string_concat",
            """
from guarantees import max_memory

@max_memory(bytes=256)
def unbounded_string_concat(a: str, b: str) -> str:
    return a + b
""",
            Outcome.REFUTED,
            ProofBasis.COUNTEREXAMPLE_SMT,
            ReasonCode.MEMORY_EXCEEDED,
        ),
        (
            "fake_rank_alloc_loop",
            """
from guarantees import max_memory

@max_memory(bytes=1024)
def fake_rank_alloc_loop(n: int) -> list[int]:
    out = []
    while n > 0:
        # decreases: n
        out.append(1)
        n += 1
    return out
""",
            Outcome.INCONCLUSIVE,
            ProofBasis.UNPROVEN_SUBSET,
            ReasonCode.NON_DECREASING_RANK,
        ),
    ],
)
def test_max_memory_string_allocs_and_unverified_while_rank(
    fn_name: str,
    src: str,
    outcome: Outcome,
    basis: ProofBasis,
    reason: ReasonCode | None,
) -> None:
    res = find_check(analyze_source(src), "max_memory", function=fn_name)
    assert res.outcome is outcome
    assert res.proof_basis is basis
    assert res.reason_code is reason


def test_no_raise_rejects_decorated_callee_missing_no_raise() -> None:
    """Calling a `@pure` function lacking `@no_raise` must NOT silently verify `@no_raise`."""
    src = """
from guarantees import pure, no_raise

@pure
def can_crash(x: int) -> int:
    return 1 // x

@no_raise
def caller(x: int) -> int:
    return can_crash(x)
"""
    res = find_check(analyze_source(src), "no_raise", function="caller")
    assert res.outcome is Outcome.INCONCLUSIVE
    assert res.proof_basis is ProofBasis.UNPROVEN_SUBSET
    assert res.reason_code is ReasonCode.MISSING_CALLEE_SPEC


def test_no_raise_accepts_callee_with_verified_no_raise_contract() -> None:
    """Positive control: calling a function carrying `@no_raise` verifies the caller."""
    src = """
from guarantees import pure, no_raise, requires

@pure
@requires(lambda x: x != 0)
@no_raise
def safe_inv(x: int) -> int:
    return 1 // x

@requires(lambda x: x > 0)
@no_raise
def caller(x: int) -> int:
    return safe_inv(x)
"""
    res = find_check(analyze_source(src), "no_raise", function="caller")
    assert res.outcome is Outcome.VERIFIED
    assert res.proof_basis is ProofBasis.DEDUCTIVE_SMT
    assert res.reason_code is None


@pytest.mark.parametrize(
    ("fn_name", "src", "outcome", "basis", "reason"),
    [
        (
            "leak_via_alias_append",
            """
from guarantees import no_leak

@no_leak(["secret"])
def leak_via_alias_append(out: list[int], secret: int, flag: bool) -> int:
    alias = out
    if flag:
        alias.append(secret)
    return 0
""",
            Outcome.REFUTED,
            ProofBasis.COUNTEREXAMPLE_STATIC,
            ReasonCode.SECRET_LEAK,
        ),
        (
            "leak_via_alias_index",
            """
from guarantees import no_leak

@no_leak(["secret"])
def leak_via_alias_index(out: list[int], secret: int, flag: bool) -> int:
    alias = out
    if flag:
        alias[0] = secret
    return 0
""",
            Outcome.REFUTED,
            ProofBasis.COUNTEREXAMPLE_STATIC,
            ReasonCode.SECRET_LEAK,
        ),
        (
            "leak_via_logger_instance",
            """
import logging
from guarantees import no_leak

@no_leak(["secret"])
def leak_via_logger_instance(logger: logging.Logger, secret: int) -> int:
    logger.info(secret)
    return 0
""",
            Outcome.REFUTED,
            ProofBasis.COUNTEREXAMPLE_STATIC,
            ReasonCode.SECRET_LEAK,
        ),
        (
            "fresh_local_list_append_safe",
            """
from guarantees import no_leak

@no_leak(["secret"])
def fresh_local_list_append_safe(out: list[int], secret: int, flag: bool) -> int:
    local = []
    if flag:
        local.append(secret)
    return 0
""",
            Outcome.VERIFIED,
            ProofBasis.DEDUCTIVE_EFFECT,
            None,
        ),
    ],
)
def test_no_leak_aliased_param_mutation_and_logger_method(
    fn_name: str,
    src: str,
    outcome: Outcome,
    basis: ProofBasis,
    reason: ReasonCode | None,
) -> None:
    res = find_check(analyze_source(src), "no_leak", function=fn_name)
    assert res.outcome is outcome
    assert res.proof_basis is basis
    assert res.reason_code is reason


@pytest.mark.parametrize(
    ("guarantee", "fn_name", "src", "outcome", "basis", "reason"),
    [
        (
            "idempotent",
            "float_id_unguarded",
            """
from guarantees import idempotent

@idempotent
def float_id_unguarded(x: float) -> float:
    return x
""",
            Outcome.REFUTED,
            ProofBasis.COUNTEREXAMPLE_SMT,
            ReasonCode.NOT_IDEMPOTENT,
        ),
        (
            "idempotent",
            "float_id_guarded",
            """
import math
from guarantees import idempotent, requires

@requires(lambda x: not math.isnan(x))
@idempotent
def float_id_guarded(x: float) -> float:
    return x
""",
            Outcome.VERIFIED,
            ProofBasis.DEDUCTIVE_SMT,
            None,
        ),
        (
            "monotonic",
            "float_sub_self_nan",
            """
from guarantees import monotonic

@monotonic
def float_sub_self_nan(x: float) -> float:
    return x - x
""",
            Outcome.REFUTED,
            ProofBasis.COUNTEREXAMPLE_SMT,
            ReasonCode.NOT_MONOTONIC,
        ),
        (
            "monotonic",
            "float_sub_self_finite",
            """
import math
from guarantees import monotonic, requires

@requires(lambda x: math.isfinite(x))
@monotonic
def float_sub_self_finite(x: float) -> float:
    return x - x
""",
            Outcome.VERIFIED,
            ProofBasis.DEDUCTIVE_SMT,
            None,
        ),
    ],
)
def test_ieee754_nan_float_idempotent_and_monotonic(
    guarantee: str,
    fn_name: str,
    src: str,
    outcome: Outcome,
    basis: ProofBasis,
    reason: ReasonCode | None,
) -> None:
    res = find_check(analyze_source(src), guarantee, function=fn_name)
    assert res.outcome is outcome
    assert res.proof_basis is basis
    assert res.reason_code is reason


@pytest.mark.parametrize(
    ("const_rhs", "outcome", "basis", "reason"),
    [
        ("(1, [2, 3])", Outcome.REFUTED, ProofBasis.COUNTEREXAMPLE_STATIC, ReasonCode.GLOBAL_READ),
        ("(1, (2, 3))", Outcome.VERIFIED, ProofBasis.DEDUCTIVE_EFFECT, None),
    ],
)
def test_pure_nested_tuple_global_immutability(
    const_rhs: str,
    outcome: Outcome,
    basis: ProofBasis,
    reason: ReasonCode | None,
) -> None:
    src = f"""
from guarantees import pure

CONST_VAL = {const_rhs}

@pure
def read_nested_global() -> int:
    return CONST_VAL[0]
"""
    res = find_check(analyze_source(src), "pure", function="read_nested_global")
    assert res.outcome is outcome
    assert res.proof_basis is basis
    assert res.reason_code is reason
