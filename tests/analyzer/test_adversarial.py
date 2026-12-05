"""Adversarial soundness regression tests guarding positive-proof boundaries."""

from __future__ import annotations

from guarantees.analyzer import Outcome, ReasonCode, analyze_source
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
    t = find_check(rep, "terminates", function="spoof_infinite")
    c = find_check(rep, "complexity", function="spoof_infinite")
    assert t.outcome is not Outcome.VERIFIED
    assert t.reason_code is ReasonCode.INVALID_INVARIANT
    assert c.outcome is not Outcome.VERIFIED
    assert c.reason_code is ReasonCode.INVALID_INVARIANT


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
    res = find_check(rep, "terminates")
    assert res.outcome is Outcome.INCONCLUSIVE
    assert res.reason_code is ReasonCode.WEAK_INVARIANT


def test_max_memory_string_repeat_concat_and_unverified_while_rank() -> None:
    src = """
from guarantees import max_memory, requires

@max_memory(bytes=512)
def big_string_repeat(n: int) -> str:
    return "a" * n

@requires(lambda n: 0 <= n <= 10)
@max_memory(bytes=512)
def bounded_string_repeat(n: int) -> str:
    return "a" * n

@max_memory(bytes=256)
def unbounded_string_concat(a: str, b: str) -> str:
    return a + b

@max_memory(bytes=1024)
def fake_rank_alloc_loop(n: int) -> list[int]:
    out = []
    while n > 0:
        # decreases: n
        out.append(1)
        n += 1
    return out
"""
    rep = analyze_source(src)
    assert find_check(rep, "max_memory", function="big_string_repeat").reason_code is ReasonCode.MEMORY_EXCEEDED
    assert find_check(rep, "max_memory", function="bounded_string_repeat").outcome is Outcome.VERIFIED
    assert find_check(rep, "max_memory", function="unbounded_string_concat").reason_code is ReasonCode.MEMORY_EXCEEDED
    fake = find_check(rep, "max_memory", function="fake_rank_alloc_loop")
    assert fake.outcome is not Outcome.VERIFIED
    assert fake.reason_code is ReasonCode.NON_DECREASING_RANK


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
    rep = analyze_source(src)
    res = find_check(rep, "no_raise", function="caller")
    assert res.outcome is Outcome.INCONCLUSIVE
    assert res.reason_code is ReasonCode.MISSING_CALLEE_SPEC


def test_no_leak_catches_aliased_param_mutation_in_branch_and_logger_method() -> None:
    src = """
import logging
from guarantees import no_leak

@no_leak(["secret"])
def leak_via_alias_append(out: list[int], secret: int, flag: bool) -> int:
    alias = out
    if flag:
        alias.append(secret)
    return 0

@no_leak(["secret"])
def leak_via_alias_index(out: list[int], secret: int, flag: bool) -> int:
    alias = out
    if flag:
        alias[0] = secret
    return 0

@no_leak(["secret"])
def leak_via_logger_instance(logger: logging.Logger, secret: int) -> int:
    logger.info(secret)
    return 0
"""
    rep = analyze_source(src)
    assert find_check(rep, "no_leak", function="leak_via_alias_append").outcome is Outcome.REFUTED
    assert find_check(rep, "no_leak", function="leak_via_alias_index").outcome is Outcome.REFUTED
    assert find_check(rep, "no_leak", function="leak_via_logger_instance").outcome is Outcome.REFUTED


def test_ieee754_nan_refutes_float_idempotent_and_monotonic_unless_guarded() -> None:
    src = """
import math
from guarantees import idempotent, monotonic, requires

@idempotent
def float_id_unguarded(x: float) -> float:
    return x

@requires(lambda x: not math.isnan(x))
@idempotent
def float_id_guarded(x: float) -> float:
    return x

@monotonic
def float_sub_self_nan(x: float) -> float:
    return x - x

@requires(lambda x: math.isfinite(x))
@monotonic
def float_sub_self_finite(x: float) -> float:
    return x - x
"""
    rep = analyze_source(src)
    assert find_check(rep, "idempotent", function="float_id_unguarded").reason_code is ReasonCode.NOT_IDEMPOTENT
    assert find_check(rep, "idempotent", function="float_id_guarded").outcome is Outcome.VERIFIED
    assert find_check(rep, "monotonic", function="float_sub_self_nan").reason_code is ReasonCode.NOT_MONOTONIC
    assert find_check(rep, "monotonic", function="float_sub_self_finite").outcome is Outcome.VERIFIED


def test_pure_rejects_tuple_global_containing_mutable_list() -> None:
    src = """
from guarantees import pure

SEMI_MUTABLE = (1, [2, 3])

@pure
def read_nested_global() -> int:
    return SEMI_MUTABLE[0]
"""
    rep = analyze_source(src)
    res = find_check(rep, "pure")
    assert res.outcome is Outcome.REFUTED
    assert res.reason_code is ReasonCode.GLOBAL_READ
