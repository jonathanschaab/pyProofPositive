"""Behavioral regression suite for single-function SMT encoding and symbolic shape checking."""

from __future__ import annotations

import math
import struct
import sys

import pytest

from guarantees.analyzer import Outcome, ProofBasis, ReasonCode, analyze_source
from guarantees.analyzer.backends.smt_expr import (
    FLOAT_OVERFLOW_INT,
    SymVal,
    _extract_fp64,
    make_optional,
    merge_symvals,
    require_z3,
)
from guarantees.analyzer.backends.smt_single import (
    RequiresConsistencyResult,
    RequiresStatus,
    check_requires_consistency,
)
from guarantees.analyzer.ir import INT_T, NONE_T, OptionalType, TupleType
from guarantees.analyzer.parser import parse_source
from guarantees.analyzer.stubs import StubRegistry
from guarantees.analyzer.static_types import (
    STR_T,
    BytesType,
    SequenceType,
    StaticType,
    StrType,
    strict_types_compatible,
)
from tests.conftest import find_check


@pytest.mark.parametrize(
    "value",
    [
        1.5,
        -3.25,
        5e-324,
        -5e-324,
        2.225073858507201e-308,
        -2.225073858507201e-308,
        0.0,
        -0.0,
        float("inf"),
        float("-inf"),
        float("nan"),
        sys.float_info.min,
        -sys.float_info.min,
        sys.float_info.max,
        -sys.float_info.max,
    ],
)
def test_extract_fp64_exact_ieee754_decoding(value: float) -> None:
    """IEEE-754 binary64 values round-trip bit-for-bit through Z3 FPVal and _extract_fp64."""
    z3 = require_z3()
    bits = struct.unpack(">Q", struct.pack(">d", value))[0]
    if math.isnan(value):
        fp = z3.fpNaN(z3.Float64())
        decoded = _extract_fp64(z3.simplify(fp))
        assert math.isnan(decoded)
    elif math.isinf(value):
        fp = z3.fpMinusInfinity(z3.Float64()) if value < 0 else z3.fpPlusInfinity(z3.Float64())
        decoded = _extract_fp64(z3.simplify(fp))
        assert struct.pack(">d", decoded) == struct.pack(">d", value)
    else:
        fp = z3.fpBVToFP(z3.BitVecVal(bits, 64), z3.Float64())
        decoded = _extract_fp64(z3.simplify(fp))
        assert struct.pack(">d", decoded) == struct.pack(">d", value)


def test_float_overflow_int_threshold_and_encoding() -> None:
    """FLOAT_OVERFLOW_INT matches the IEEE-754 binary64 rounding-to-infinity boundary."""
    assert FLOAT_OVERFLOW_INT == (1 << 1024) - (1 << 970)
    src = f"""
from guarantees import no_raise, requires

@requires(lambda n: n == {FLOAT_OVERFLOW_INT - 1})
@no_raise
def largest_convertible(n: int) -> float:
    return float(n)

@requires(lambda n: n == {FLOAT_OVERFLOW_INT})
@no_raise
def smallest_overflow(n: int) -> float:
    return float(n)
"""
    rep = analyze_source(src)
    ok = find_check(rep, "no_raise", function="largest_convertible")
    assert ok.outcome is Outcome.VERIFIED
    assert ok.proof_basis is ProofBasis.DEDUCTIVE_SMT
    assert ok.reason_code is None

    bad = find_check(rep, "no_raise", function="smallest_overflow")
    assert bad.outcome is Outcome.REFUTED
    assert bad.proof_basis is ProofBasis.COUNTEREXAMPLE_SMT
    assert bad.reason_code is ReasonCode.OVERFLOW_ERROR


def test_merge_symvals_preserves_optional_tuple_elements() -> None:
    """Merging Optional[tuple[int, int]] retains tuple element SymVals under the branch guard."""
    z3 = require_z3()
    cond = z3.Bool("cond")
    tup_t = TupleType(elems=(INT_T, INT_T), homogeneous=False)
    none_sv = SymVal(typ=NONE_T, val=z3.IntVal(0))
    tup_a = SymVal(
        typ=tup_t,
        val=z3.IntVal(0),
        tuple_elems=(SymVal(typ=INT_T, val=z3.IntVal(1)), SymVal(typ=INT_T, val=z3.IntVal(2))),
    )
    tup_b = SymVal(
        typ=make_optional(tup_t),
        val=z3.IntVal(0),
        is_none=z3.BoolVal(False),
        tuple_elems=(SymVal(typ=INT_T, val=z3.IntVal(3)), SymVal(typ=INT_T, val=z3.IntVal(4))),
    )

    merged_none = merge_symvals(cond, none_sv, tup_a)
    assert merged_none is not None
    assert isinstance(merged_none.typ, OptionalType)
    assert merged_none.typ.inner == tup_t
    assert len(merged_none.tuple_elems) == 2

    merged_both = merge_symvals(cond, tup_a, tup_b)
    assert merged_both is not None
    assert isinstance(merged_both.typ, OptionalType)
    assert len(merged_both.tuple_elems) == 2
    s = z3.Solver()
    s.add(cond, merged_both.tuple_elems[0].val != 1)
    assert s.check() == z3.unsat
    s2 = z3.Solver()
    s2.add(z3.Not(cond), merged_both.tuple_elems[1].val != 4)
    assert s2.check() == z3.unsat


@pytest.mark.parametrize(
    ("fn_name", "guarantee", "src", "outcome", "basis", "reason"),
    [
        (
            "all_positive_safe",
            "ensures",
            """
from guarantees import requires, ensures

@requires(lambda arr: len(arr) >= 1 and all(arr[i] > 0 for i in range(len(arr))))
@ensures(lambda arr, result: result > 0)
def all_positive_safe(arr: list[int]) -> int:
    return arr[0]
""",
            Outcome.VERIFIED,
            ProofBasis.DEDUCTIVE_SMT,
            None,
        ),
        (
            "any_oob_body",
            "no_raise",
            """
from guarantees import no_raise

@no_raise
def any_oob_body(arr: list[int]) -> bool:
    return any(arr[i + 1] > 0 for i in range(len(arr)))
""",
            Outcome.REFUTED,
            ProofBasis.COUNTEREXAMPLE_SMT,
            ReasonCode.INDEX_OUT_OF_BOUNDS,
        ),
        (
            "all_shadowed_range",
            "no_raise",
            """
from guarantees import no_raise

def range(n: int) -> list[int]:
    return [0]

@no_raise
def all_shadowed_range(n: int) -> bool:
    return all(i >= 0 for i in range(n))
""",
            Outcome.INCONCLUSIVE,
            ProofBasis.GATEKEEPER_REJECTED,
            ReasonCode.SHADOWED_BUILTIN,
        ),
    ],
)
def test_quantifier_safety_and_shadowed_range(
    fn_name: str,
    guarantee: str,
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
    ("fn_name", "guarantee", "src", "outcome", "basis", "reason"),
    [
        (
            "min_nan_first_propagates",
            "ensures",
            """
import math
from guarantees import requires, ensures

@requires(lambda x, y: math.isnan(x) and y == 1.0)
@ensures(lambda x, y, result: math.isnan(result))
def min_nan_first_propagates(x: float, y: float) -> float:
    return min(x, y)
""",
            Outcome.VERIFIED,
            ProofBasis.DEDUCTIVE_SMT,
            None,
        ),
        (
            "max_nan_second_returns_first",
            "ensures",
            """
import math
from guarantees import requires, ensures

@requires(lambda x, y: x == 1.0 and math.isnan(y))
@ensures(lambda x, y, result: result == 1.0)
def max_nan_second_returns_first(x: float, y: float) -> float:
    return max(x, y)
""",
            Outcome.VERIFIED,
            ProofBasis.DEDUCTIVE_SMT,
            None,
        ),
        (
            "min_signed_zero_order",
            "ensures",
            """
from guarantees import ensures

@ensures(lambda result: result == 0.0)
def min_signed_zero_order() -> float:
    return min(-0.0, 0.0)
""",
            Outcome.VERIFIED,
            ProofBasis.DEDUCTIVE_SMT,
            None,
        ),
        (
            "min_empty_list_raises",
            "no_raise",
            """
from guarantees import no_raise

@no_raise
def min_empty_list_raises(xs: list[float]) -> float:
    return min(xs)
""",
            Outcome.REFUTED,
            ProofBasis.COUNTEREXAMPLE_SMT,
            ReasonCode.DOMAIN_ERROR,
        ),
        (
            "max_empty_list_raises",
            "no_raise",
            """
from guarantees import no_raise

@no_raise
def max_empty_list_raises(xs: list[int]) -> int:
    return max(xs)
""",
            Outcome.REFUTED,
            ProofBasis.COUNTEREXAMPLE_SMT,
            ReasonCode.DOMAIN_ERROR,
        ),
    ],
)
def test_float_min_max_nan_signed_zero_and_empty_list(
    fn_name: str,
    guarantee: str,
    src: str,
    outcome: Outcome,
    basis: ProofBasis,
    reason: ReasonCode | None,
) -> None:
    res = find_check(analyze_source(src), guarantee, function=fn_name)
    assert res.outcome is outcome
    assert res.proof_basis is basis
    assert res.reason_code is reason


def test_callee_contract_summarization_precondition_and_havoc() -> None:
    src = """
from guarantees import ensures, no_raise, pure, requires

@pure
@requires(lambda x: x > 0)
@ensures(lambda x, result: result > 0)
@no_raise
def positive_only(x: int) -> int:
    return x

@no_raise(allowed=(ValueError,))
def caller_violates_requires_not_masked(x: int) -> int:
    return positive_only(x)

@ensures(lambda x, result: result > 0)
def caller_cannot_use_postcond_without_precond(x: int) -> int:
    return positive_only(x)

@requires(lambda x: x > 0)
@ensures(lambda x, result: result > 0)
def caller_satisfies_precond(x: int) -> int:
    return positive_only(x)

@no_raise
def impure_mutator(xs: list[int]) -> None:
    if len(xs) > 0:
        xs[0] = 999

@requires(lambda xs: len(xs) >= 1 and xs[0] == 1)
@ensures(lambda xs, result: result == 1)
def caller_after_impure_callee(xs: list[int]) -> int:
    impure_mutator(xs)
    return xs[0]
"""
    rep = analyze_source(src)
    masked = find_check(rep, "no_raise", function="caller_violates_requires_not_masked")
    assert masked.outcome is Outcome.INCONCLUSIVE
    assert masked.proof_basis is ProofBasis.UNPROVEN_SUBSET
    assert masked.reason_code is ReasonCode.CALLEE_PRECONDITION_FAILED
    assert masked.counterexample is None

    unguarded = find_check(rep, "ensures", function="caller_cannot_use_postcond_without_precond")
    assert unguarded.outcome is Outcome.INCONCLUSIVE
    assert unguarded.proof_basis is ProofBasis.UNPROVEN_SUBSET
    assert unguarded.counterexample is None

    ok = find_check(rep, "ensures", function="caller_satisfies_precond")
    assert ok.outcome is Outcome.VERIFIED
    assert ok.proof_basis is ProofBasis.DEDUCTIVE_SMT
    assert ok.reason_code is None

    havoc = find_check(rep, "ensures", function="caller_after_impure_callee")
    assert havoc.outcome is Outcome.INCONCLUSIVE
    assert havoc.proof_basis is ProofBasis.UNPROVEN_SUBSET
    assert havoc.counterexample is None


@pytest.mark.parametrize(
    ("fn_name", "guarantee", "outcome", "basis", "reason", "exc_type"),
    [
        ("call_with_defaults", "ensures", Outcome.VERIFIED, ProofBasis.DEDUCTIVE_SMT, None, None),
        ("call_with_keywords", "ensures", Outcome.VERIFIED, ProofBasis.DEDUCTIVE_SMT, None, None),
        ("call_too_many_args", "no_raise", Outcome.REFUTED, ProofBasis.COUNTEREXAMPLE_SMT, ReasonCode.UNHANDLED_RAISE, "TypeError"),
        ("call_wrong_kwarg_name", "no_raise", Outcome.REFUTED, ProofBasis.COUNTEREXAMPLE_SMT, ReasonCode.UNHANDLED_RAISE, "TypeError"),
        ("call_posonly_as_kw", "no_raise", Outcome.REFUTED, ProofBasis.COUNTEREXAMPLE_SMT, ReasonCode.UNHANDLED_RAISE, "TypeError"),
        ("call_wrong_arg_type", "no_raise", Outcome.REFUTED, ProofBasis.COUNTEREXAMPLE_SMT, ReasonCode.UNHANDLED_RAISE, "TypeError"),
    ],
)
def test_bind_sym_args_arity_defaults_keywords_and_types(
    fn_name: str,
    guarantee: str,
    outcome: Outcome,
    basis: ProofBasis,
    reason: ReasonCode | None,
    exc_type: str | None,
) -> None:
    src = """
from guarantees import ensures, no_raise

def _helper(a: int, /, b: int = 10, *, scale: int = 2) -> int:
    return (a + b) * scale

@ensures(lambda x, result: result == (x + 10) * 2)
def call_with_defaults(x: int) -> int:
    return _helper(x)

@ensures(lambda x, result: result == (x + 5) * 3)
def call_with_keywords(x: int) -> int:
    return _helper(x, scale=3, b=5)

@no_raise
def call_too_many_args(x: int) -> int:
    return _helper(x, 1, 2)

@no_raise
def call_wrong_kwarg_name(x: int) -> int:
    return _helper(x, unknown=1)

@no_raise
def call_posonly_as_kw(x: int) -> int:
    return _helper(a=x)

@no_raise
def call_wrong_arg_type(x: str) -> int:
    return _helper(x)
"""
    res = find_check(analyze_source(src), guarantee, function=fn_name)
    assert res.outcome is outcome
    assert res.proof_basis is basis
    assert res.reason_code is reason
    if exc_type is not None:
        assert res.counterexample is not None
        assert res.counterexample.exception_type == exc_type


@pytest.mark.parametrize(
    ("fn_name", "guarantee", "src", "outcome", "basis", "reason"),
    [
        (
            "or_preserves_int_value",
            "ensures",
            """
from guarantees import ensures

@ensures(lambda x, result: result == (x if x != 0 else 7))
def or_preserves_int_value(x: int) -> int:
    return x or 7
""",
            Outcome.VERIFIED,
            ProofBasis.DEDUCTIVE_SMT,
            None,
        ),
        (
            "and_preserves_int_value",
            "ensures",
            """
from guarantees import ensures

@ensures(lambda x, y, result: result == (0 if x == 0 else y))
def and_preserves_int_value(x: int, y: int) -> int:
    return x and y
""",
            Outcome.VERIFIED,
            ProofBasis.DEDUCTIVE_SMT,
            None,
        ),
        (
            "is_none_allowed",
            "ensures",
            """
from guarantees import ensures

@ensures(lambda x, result: result >= 0)
def is_none_allowed(x: int | None) -> int:
    if x is None:
        return 0
    return x * x
""",
            Outcome.VERIFIED,
            ProofBasis.DEDUCTIVE_SMT,
            None,
        ),
        (
            "is_bool_allowed",
            "ensures",
            """
from guarantees import ensures

@ensures(lambda flag, result: result == (1 if flag else 0))
def is_bool_allowed(flag: bool) -> int:
    return 1 if flag is True else 0
""",
            Outcome.VERIFIED,
            ProofBasis.DEDUCTIVE_SMT,
            None,
        ),
        (
            "is_int_rejected",
            "ensures",
            """
from guarantees import ensures

@ensures(lambda x, y, result: result is True or result is False)
def is_int_rejected(x: int, y: int) -> bool:
    return x is y
""",
            Outcome.INCONCLUSIVE,
            ProofBasis.UNPROVEN_SUBSET,
            ReasonCode.UNSUPPORTED_CONSTRUCT,
        ),
        (
            "is_str_rejected",
            "ensures",
            """
from guarantees import ensures

@ensures(lambda a, b, result: result is True or result is False)
def is_str_rejected(a: str, b: str) -> bool:
    return a is not b
""",
            Outcome.INCONCLUSIVE,
            ProofBasis.UNPROVEN_SUBSET,
            ReasonCode.UNSUPPORTED_CONSTRUCT,
        ),
    ],
)
def test_boolop_type_preservation_and_identity_restrictions(
    fn_name: str,
    guarantee: str,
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
    ("fn_name", "guarantee", "src", "outcome", "basis", "reason"),
    [
        (
            "int_float_precision_distinct",
            "ensures",
            """
from guarantees import ensures

@ensures(lambda result: result is False)
def int_float_precision_distinct() -> bool:
    return 9007199254740993 == float(9007199254740992)
""",
            Outcome.VERIFIED,
            ProofBasis.DEDUCTIVE_SMT,
            None,
        ),
        (
            "int_gt_zero_float_no_overflow",
            "no_raise",
            """
from guarantees import no_raise

@no_raise
def int_gt_zero_float_no_overflow(n: int) -> bool:
    return n > 0.0
""",
            Outcome.VERIFIED,
            ProofBasis.DEDUCTIVE_SMT,
            None,
        ),
        (
            "single_rounded_int_truediv",
            "ensures",
            """
from guarantees import ensures

@ensures(lambda result: result == 3002399751580331.0)
def single_rounded_int_truediv() -> float:
    return 9007199254740993 / 3
""",
            Outcome.VERIFIED,
            ProofBasis.DEDUCTIVE_SMT,
            None,
        ),
    ],
)
def test_exact_int_float_comparison_and_truediv(
    fn_name: str,
    guarantee: str,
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
    ("fn_name", "guarantee", "src", "outcome", "basis", "reason"),
    [
        (
            "heterogeneous_dict_literal",
            "no_raise",
            """
from guarantees import no_raise

@no_raise
def heterogeneous_dict_literal() -> int:
    d = {"a": 1, "b": "two"}
    return len(d)
""",
            Outcome.INCONCLUSIVE,
            ProofBasis.UNPROVEN_SUBSET,
            ReasonCode.UNSUPPORTED_CONSTRUCT,
        ),
        (
            "list_str_elem_len_and_index",
            "no_raise",
            """
from guarantees import no_raise, requires

@requires(lambda xs: len(xs) >= 1 and len(xs[0]) >= 1)
@no_raise
def list_str_elem_len_and_index(xs: list[str]) -> str:
    return xs[0][0]
""",
            Outcome.VERIFIED,
            ProofBasis.DEDUCTIVE_SMT,
            None,
        ),
        (
            "dict_str_str_elem_len_and_index",
            "no_raise",
            """
from guarantees import no_raise, requires

@requires(lambda d, k: k in d and len(d[k]) >= 2)
@no_raise
def dict_str_str_elem_len_and_index(d: dict[str, str], k: str) -> str:
    return d[k][1]
""",
            Outcome.VERIFIED,
            ProofBasis.DEDUCTIVE_SMT,
            None,
        ),
        (
            "nested_optional_narrowing",
            "no_raise",
            """
from typing import Optional
from guarantees import no_raise

@no_raise
def nested_optional_narrowing(x: Optional[Optional[int]]) -> int:
    if x is not None:
        return x + 1
    return 0
""",
            Outcome.VERIFIED,
            ProofBasis.DEDUCTIVE_SMT,
            None,
        ),
        (
            "neg_zero_dict_key_canonical",
            "ensures",
            """
from guarantees import ensures

@ensures(lambda result: result == 99)
def neg_zero_dict_key_canonical() -> int:
    d = {0.0: 1}
    d[-0.0] = 99
    return d[0.0]
""",
            Outcome.VERIFIED,
            ProofBasis.DEDUCTIVE_SMT,
            None,
        ),
        (
            "neg_zero_float_list_eq",
            "ensures",
            """
from guarantees import ensures

@ensures(lambda result: result is True)
def neg_zero_float_list_eq() -> bool:
    return [-0.0] == [0.0]
""",
            Outcome.VERIFIED,
            ProofBasis.DEDUCTIVE_SMT,
            None,
        ),
        (
            "empty_list_matches_typed_return",
            "returns",
            """
from guarantees import returns

@returns(type=list[str])
def empty_list_matches_typed_return() -> list[str]:
    return []
""",
            Outcome.VERIFIED,
            ProofBasis.DEDUCTIVE_SMT,
            None,
        ),
        (
            "empty_dict_matches_typed_return",
            "returns",
            """
from guarantees import returns

@returns(type=dict[str, int])
def empty_dict_matches_typed_return() -> dict[str, int]:
    return {}
""",
            Outcome.VERIFIED,
            ProofBasis.DEDUCTIVE_SMT,
            None,
        ),
        (
            "dict_membership_implies_nonempty",
            "ensures",
            """
from guarantees import ensures, requires

@requires(lambda d, k: k in d)
@ensures(lambda d, k, result: result >= 1)
def dict_membership_implies_nonempty(d: dict[str, int], k: str) -> int:
    return len(d)
""",
            Outcome.VERIFIED,
            ProofBasis.DEDUCTIVE_SMT,
            None,
        ),
    ],
)
def test_containers_optionals_and_signed_zero_semantics(
    fn_name: str,
    guarantee: str,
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
    ("fn_name", "guarantee", "src", "outcome", "basis", "reason"),
    [
        (
            "try_else_runs_only_without_exception",
            "ensures",
            """
from guarantees import ensures

@ensures(lambda y, result: (y == 0 and result == -1) or (y != 0 and result == 10))
def try_else_runs_only_without_exception(y: int) -> int:
    try:
        q = 1 // y
    except ZeroDivisionError:
        return -1
    else:
        return 10
""",
            Outcome.VERIFIED,
            ProofBasis.DEDUCTIVE_SMT,
            None,
        ),
        (
            "except_sees_mid_try_mutation",
            "ensures",
            """
from guarantees import ensures

@ensures(lambda y, result: (y == 0 and result == 5) or (y != 0 and result == 6))
def except_sees_mid_try_mutation(y: int) -> int:
    x = 0
    try:
        x = 5
        q = 1 // y
        x = 6
    except ZeroDivisionError:
        return x
    return x
""",
            Outcome.VERIFIED,
            ProofBasis.DEDUCTIVE_SMT,
            None,
        ),
        (
            "except_as_binding_safe",
            "no_raise",
            """
from guarantees import no_raise

@no_raise
def except_as_binding_safe(y: int) -> int:
    try:
        return 1 // y
    except ZeroDivisionError as err:
        return 0
""",
            Outcome.VERIFIED,
            ProofBasis.DEDUCTIVE_SMT,
            None,
        ),
        (
            "finally_runs_on_early_return",
            "no_raise",
            """
from guarantees import no_raise

@no_raise
def finally_runs_on_early_return(flag: bool, y: int) -> int:
    try:
        if flag:
            return 1
        return 2
    finally:
        z = 1 // y
""",
            Outcome.REFUTED,
            ProofBasis.COUNTEREXAMPLE_SMT,
            ReasonCode.DIVISION_BY_ZERO,
        ),
        (
            "finally_runs_on_raise",
            "no_raise",
            """
from guarantees import no_raise

@no_raise(allowed=(ValueError,))
def finally_runs_on_raise(y: int) -> int:
    try:
        raise ValueError("boom")
    finally:
        z = 1 // y
""",
            Outcome.REFUTED,
            ProofBasis.COUNTEREXAMPLE_SMT,
            ReasonCode.DIVISION_BY_ZERO,
        ),
        (
            "finally_runs_on_loop_break_and_continue",
            "no_raise",
            """
from guarantees import no_raise

@no_raise
def finally_runs_on_loop_break_and_continue(flag: bool, y: int) -> int:
    for i in range(2):
        try:
            if flag:
                break
            continue
        finally:
            z = 1 // y
    return 0
""",
            Outcome.REFUTED,
            ProofBasis.COUNTEREXAMPLE_SMT,
            ReasonCode.DIVISION_BY_ZERO,
        ),
        (
            "sequential_gating_after_prior_exception",
            "no_raise",
            """
from guarantees import no_raise

@no_raise(allowed=(ZeroDivisionError,))
def sequential_gating_after_prior_exception(y: int) -> int:
    a = 1 // y
    if y == 0:
        raise KeyError("unreachable after zero div")
    return a
""",
            Outcome.VERIFIED,
            ProofBasis.DEDUCTIVE_SMT,
            None,
        ),
        (
            "bare_reraise_preserves_caught_exception_class",
            "no_raise",
            """
from guarantees import no_raise

@no_raise(allowed=(ZeroDivisionError,))
def bare_reraise_preserves_caught_exception_class(y: int) -> int:
    try:
        return 1 // y
    except ZeroDivisionError:
        raise
""",
            Outcome.VERIFIED,
            ProofBasis.DEDUCTIVE_SMT,
            None,
        ),
        (
            "bare_reraise_disallowed_class_refuted",
            "no_raise",
            """
from guarantees import no_raise

@no_raise(allowed=(ValueError,))
def bare_reraise_disallowed_class_refuted(y: int) -> int:
    try:
        return 1 // y
    except ZeroDivisionError:
        raise
""",
            Outcome.REFUTED,
            ProofBasis.COUNTEREXAMPLE_SMT,
            ReasonCode.UNHANDLED_RAISE,
        ),
    ],
)
def test_try_except_else_finally_control_flow(
    fn_name: str,
    guarantee: str,
    src: str,
    outcome: Outcome,
    basis: ProofBasis,
    reason: ReasonCode | None,
) -> None:
    res = find_check(analyze_source(src), guarantee, function=fn_name)
    assert res.outcome is outcome
    assert res.proof_basis is basis
    assert res.reason_code is reason
    if fn_name == "bare_reraise_disallowed_class_refuted":
        assert res.counterexample is not None
        assert res.counterexample.exception_type == "ZeroDivisionError"


@pytest.mark.parametrize(
    ("fn_name", "guarantee", "src", "outcome", "basis", "reason"),
    [
        (
            "list_clear_empties",
            "ensures",
            """
from guarantees import ensures

@ensures(lambda result: result == 0)
def list_clear_empties() -> int:
    a = [1, 2, 3]
    a.clear()
    return len(a)
""",
            Outcome.VERIFIED,
            ProofBasis.DEDUCTIVE_SMT,
            None,
        ),
        (
            "list_pop_returns_last_and_shrinks",
            "ensures",
            """
from guarantees import ensures

@ensures(lambda result: result == (3, 2))
def list_pop_returns_last_and_shrinks() -> tuple[int, int]:
    a = [1, 2, 3]
    v = a.pop()
    return (v, len(a))
""",
            Outcome.VERIFIED,
            ProofBasis.DEDUCTIVE_SMT,
            None,
        ),
        (
            "list_extend_appends_all",
            "ensures",
            """
from guarantees import ensures

@ensures(lambda result: result == 4)
def list_extend_appends_all() -> int:
    a = [1, 2]
    a.extend([3, 4])
    return len(a)
""",
            Outcome.VERIFIED,
            ProofBasis.DEDUCTIVE_SMT,
            None,
        ),
        (
            "list_sort_preserves_length",
            "ensures",
            """
from guarantees import ensures

@ensures(lambda xs, result: result == len(xs))
def list_sort_preserves_length(xs: list[int]) -> int:
    local = list(xs)
    local.sort()
    return len(local)
""",
            Outcome.VERIFIED,
            ProofBasis.DEDUCTIVE_SMT,
            None,
        ),
        (
            "dict_update_length_bounds",
            "ensures",
            """
from guarantees import ensures

@ensures(lambda result: 1 <= result <= 2)
def dict_update_length_bounds() -> int:
    d = {"a": 1}
    d.update({"b": 2})
    return len(d)
""",
            Outcome.VERIFIED,
            ProofBasis.DEDUCTIVE_SMT,
            None,
        ),
        (
            "dict_update_havocs_prior_entry",
            "ensures",
            """
from guarantees import ensures

@ensures(lambda result: result == 1)
def dict_update_havocs_prior_entry() -> int:
    d = {"a": 1}
    d.update({"b": 2})
    return d["a"]
""",
            Outcome.INCONCLUSIVE,
            ProofBasis.UNPROVEN_SUBSET,
            ReasonCode.UNSUPPORTED_CONSTRUCT,
        ),
        (
            "assigned_append_mutates_list",
            "ensures",
            """
from guarantees import ensures

@ensures(lambda result: result == 3)
def assigned_append_mutates_list() -> int:
    a = [1, 2]
    _ = a.append(3)
    return len(a)
""",
            Outcome.VERIFIED,
            ProofBasis.DEDUCTIVE_SMT,
            None,
        ),
        (
            "local_alias_mutation_not_stale",
            "ensures",
            """
from guarantees import ensures

@ensures(lambda result: result == 1)
def local_alias_mutation_not_stale() -> int:
    a = [1, 2]
    b = a
    b[0] = 0
    return a[0]
""",
            Outcome.INCONCLUSIVE,
            ProofBasis.UNPROVEN_SUBSET,
            ReasonCode.ALIASING_UNSUPPORTED,
        ),
    ],
)
def test_container_mutators_and_local_aliasing(
    fn_name: str,
    guarantee: str,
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
    ("fn_name", "guarantee", "src", "outcome", "basis", "reason"),
    [
        (
            "tuple_swap_in_inductive_loop",
            "no_raise",
            """
from guarantees import no_raise, requires

@requires(lambda a, n: len(a) >= 2 and n >= 0)
@no_raise
def tuple_swap_in_inductive_loop(a: list[int], n: int) -> int:
    i = 0
    while i < n:
        # invariant: 0 <= i and len(a) >= 2
        a[0], a[1] = a[1], a[0]
        i += 1
    return a[0]
""",
            Outcome.VERIFIED,
            ProofBasis.DEDUCTIVE_SMT,
            None,
        ),
        (
            "inductive_loop_optional_type_change_rejected",
            "ensures",
            """
from guarantees import ensures, requires

@requires(lambda n: n >= 0)
@ensures(lambda n, result: result >= 0)
def inductive_loop_optional_type_change_rejected(n: int) -> int:
    x: int | None = 0
    i = 0
    while i < n:
        # invariant: i >= 0
        x = None
        i += 1
    return 0 if x is None else x
""",
            Outcome.INCONCLUSIVE,
            ProofBasis.UNPROVEN_SUBSET,
            ReasonCode.UNSUPPORTED_CONSTRUCT,
        ),
        (
            "inductive_loop_int_to_str_change_rejected",
            "no_raise",
            """
from guarantees import no_raise, requires

@requires(lambda n: n >= 0)
@no_raise
def inductive_loop_int_to_str_change_rejected(n: int) -> int:
    x = 0
    i = 0
    while i < n:
        # invariant: i >= 0
        x = "bad"
        i += 1
    return i
""",
            Outcome.INCONCLUSIVE,
            ProofBasis.UNPROVEN_SUBSET,
            ReasonCode.UNSUPPORTED_CONSTRUCT,
        ),
        (
            "while_else_runs_when_no_break",
            "ensures",
            """
from guarantees import ensures

@ensures(lambda result: result == 99)
def while_else_runs_when_no_break() -> int:
    i = 0
    while i < 2:
        # invariant: 0 <= i <= 2
        i += 1
    else:
        return 99
    return 0
""",
            Outcome.VERIFIED,
            ProofBasis.DEDUCTIVE_SMT,
            None,
        ),
        (
            "for_else_skipped_on_break",
            "ensures",
            """
from guarantees import ensures

@ensures(lambda result: result == 1)
def for_else_skipped_on_break() -> int:
    out = 0
    for i in range(3):
        if i == 1:
            out = 1
            break
    else:
        out = 99
    return out
""",
            Outcome.VERIFIED,
            ProofBasis.DEDUCTIVE_SMT,
            None,
        ),
        (
            "with_stmt_rejected_in_smt",
            "no_raise",
            """
import threading
from guarantees import no_raise

LOCK = threading.Lock()

@no_raise
def with_stmt_rejected_in_smt() -> int:
    with LOCK:
        return 1
""",
            Outcome.INCONCLUSIVE,
            ProofBasis.UNPROVEN_SUBSET,
            ReasonCode.UNSUPPORTED_CONSTRUCT,
        ),
        (
            "for_seq_bmc_catches_oob_elem",
            "no_raise",
            """
from guarantees import no_raise

@no_raise
def for_seq_bmc_catches_oob_elem(seq: list[int]) -> int:
    total = 0
    for x in seq:
        total += 1 // x
    return total
""",
            Outcome.REFUTED,
            ProofBasis.COUNTEREXAMPLE_SMT,
            ReasonCode.DIVISION_BY_ZERO,
        ),
        (
            "for_seq_mutated_sees_appended_zero",
            "no_raise",
            """
from guarantees import no_raise, requires

@requires(lambda seq: len(seq) == 1 and seq[0] == 1)
@no_raise
def for_seq_mutated_sees_appended_zero(seq: list[int]) -> int:
    total = 0
    for x in seq:
        seq.append(0)
        total += 1 // x
    return total
""",
            Outcome.REFUTED,
            ProofBasis.COUNTEREXAMPLE_SMT,
            ReasonCode.DIVISION_BY_ZERO,
        ),
        (
            "for_seq_mutated_ensures_inconclusive",
            "ensures",
            """
from guarantees import ensures

@ensures(lambda seq, result: result == 0)
def for_seq_mutated_ensures_inconclusive(seq: list[int]) -> int:
    total = 0
    for x in seq:
        seq.append(x)
        total += x
    return total
""",
            Outcome.INCONCLUSIVE,
            ProofBasis.UNPROVEN_SUBSET,
            ReasonCode.WEAK_INVARIANT,
        ),
    ],
)
def test_loops_else_with_and_for_seq_bmc(
    fn_name: str,
    guarantee: str,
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
    ("fn_name", "guarantee", "src", "outcome", "basis", "reason"),
    [
        (
            "private_helper_mutation_visible",
            "ensures",
            """
from guarantees import ensures

def _push(xs: list[int], v: int) -> None:
    xs.append(v)

@ensures(lambda result: result == 3)
def private_helper_mutation_visible() -> int:
    a = [1, 2]
    _push(a, 9)
    return len(a)
""",
            Outcome.VERIFIED,
            ProofBasis.DEDUCTIVE_SMT,
            None,
        ),
        (
            "private_helper_mixed_return_types_rejected",
            "no_raise",
            """
from guarantees import no_raise

def _mixed(flag: bool) -> int | str:
    if flag:
        return 1
    return "two"

@no_raise
def private_helper_mixed_return_types_rejected(flag: bool) -> int:
    v = _mixed(flag)
    return 0
""",
            Outcome.INCONCLUSIVE,
            ProofBasis.UNPROVEN_SUBSET,
            ReasonCode.UNSUPPORTED_CONSTRUCT,
        ),
        (
            "private_helper_disjoint_try_returns",
            "ensures",
            """
from guarantees import ensures

def _safe_div(x: int, y: int) -> int:
    try:
        return x // y
    except ZeroDivisionError:
        return -1

@ensures(lambda y, result: (y == 0 and result == -1) or (y != 0 and result == 10 // y))
def private_helper_disjoint_try_returns(y: int) -> int:
    return _safe_div(10, y)
""",
            Outcome.VERIFIED,
            ProofBasis.DEDUCTIVE_SMT,
            None,
        ),
        (
            "assert_false_message_div_zero",
            "no_raise",
            """
from guarantees import no_raise

@no_raise(allowed=(AssertionError,))
def assert_false_message_div_zero() -> int:
    assert False, 1 // 0
    return 0
""",
            Outcome.REFUTED,
            ProofBasis.COUNTEREXAMPLE_SMT,
            ReasonCode.DIVISION_BY_ZERO,
        ),
        (
            "returns_optional_narrowed_ok",
            "returns",
            """
from guarantees import returns

@returns(type=int, ge=0)
def returns_optional_narrowed_ok(x: int | None) -> int:
    if x is None:
        return 0
    return x if x >= 0 else -x
""",
            Outcome.VERIFIED,
            ProofBasis.DEDUCTIVE_SMT,
            None,
        ),
        (
            "returns_non_numeric_after_loop",
            "returns",
            """
from guarantees import returns, requires

@requires(lambda n: n >= 0)
@returns(type=str)
def returns_non_numeric_after_loop(n: int) -> str:
    s = "ok"
    i = 0
    while i < n:
        # invariant: i >= 0
        i += 1
    return s
""",
            Outcome.VERIFIED,
            ProofBasis.DEDUCTIVE_SMT,
            None,
        ),
        (
            "nan_in_optional_float_refuted",
            "no_nan_or_inf",
            """
from guarantees import no_nan_or_inf

@no_nan_or_inf
def nan_in_optional_float_refuted(x: float | None) -> float | None:
    return x
""",
            Outcome.REFUTED,
            ProofBasis.COUNTEREXAMPLE_SMT,
            ReasonCode.NAN_OR_INF,
        ),
        (
            "nan_in_optional_float_guarded_ok",
            "no_nan_or_inf",
            """
import math
from guarantees import no_nan_or_inf, requires

@requires(lambda x: x is None or math.isfinite(x))
@no_nan_or_inf
def nan_in_optional_float_guarded_ok(x: float | None) -> float | None:
    return x
""",
            Outcome.VERIFIED,
            ProofBasis.DEDUCTIVE_SMT,
            None,
        ),
        (
            "nan_in_tuple_float_refuted",
            "no_nan_or_inf",
            """
from guarantees import no_nan_or_inf

@no_nan_or_inf
def nan_in_tuple_float_refuted(x: float) -> tuple[float, float]:
    return (0.0, x)
""",
            Outcome.REFUTED,
            ProofBasis.COUNTEREXAMPLE_SMT,
            ReasonCode.NAN_OR_INF,
        ),
        (
            "nan_in_list_float_refuted",
            "no_nan_or_inf",
            """
from guarantees import no_nan_or_inf

@no_nan_or_inf
def nan_in_list_float_refuted(xs: list[float]) -> list[float]:
    return xs
""",
            Outcome.REFUTED,
            ProofBasis.COUNTEREXAMPLE_SMT,
            ReasonCode.NAN_OR_INF,
        ),
    ],
)
def test_helpers_assert_returns_and_compound_no_nan_or_inf(
    fn_name: str,
    guarantee: str,
    src: str,
    outcome: Outcome,
    basis: ProofBasis,
    reason: ReasonCode | None,
) -> None:
    res = find_check(analyze_source(src), guarantee, function=fn_name)
    assert res.outcome is outcome
    assert res.proof_basis is basis
    assert res.reason_code is reason


def test_requires_consistency_result_statuses_and_method_self() -> None:
    src = """
from guarantees import requires

@requires(lambda x: x > 0)
def sat_fn(x: int) -> int:
    return x

@requires(lambda x: x > 5 and x < 2)
def unsat_fn(x: int) -> int:
    return x

@requires(lambda x: object() == x)
def unsupported_fn(x: int) -> int:
    return x

class Box:
    @requires(lambda x: x >= 0)
    def method_sat(self, x: int) -> int:
        return x
"""
    mod = parse_source(src)
    stubs = StubRegistry.load()
    by_name = {fn.name: fn for fn in mod.functions}

    sat_res = check_requires_consistency(by_name["sat_fn"], mod, stubs)
    assert isinstance(sat_res, RequiresConsistencyResult)
    assert sat_res.status is RequiresStatus.SAT
    assert sat_res.reason_code is None

    unsat_res = check_requires_consistency(by_name["unsat_fn"], mod, stubs)
    assert unsat_res.status is RequiresStatus.UNSAT

    unsup_res = check_requires_consistency(by_name["unsupported_fn"], mod, stubs)
    assert unsup_res.status is RequiresStatus.UNSUPPORTED
    assert unsup_res.reason_code is not None

    meth_res = check_requires_consistency(by_name["method_sat"], mod, stubs)
    assert meth_res.status is RequiresStatus.SAT
    assert meth_res.reason_code is None


@pytest.mark.parametrize(
    ("fn_name", "guarantee", "src", "outcome", "basis", "reason"),
    [
        (
            "ifexp_unequal_branches",
            "preserves_shape",
            """
from typing import Annotated, Any
from guarantees import Shape, preserves_shape

@preserves_shape
def ifexp_unequal_branches(
    x: Annotated[Any, Shape(2, 3)],
    y: Annotated[Any, Shape(3, 2)],
    flag: bool,
) -> Any:
    return x if flag else y
""",
            Outcome.INCONCLUSIVE,
            ProofBasis.UNPROVEN_SUBSET,
            ReasonCode.UNSUPPORTED_CONSTRUCT,
        ),
        (
            "ifexp_equal_branches_ok",
            "preserves_shape",
            """
from typing import Annotated, Any
from guarantees import Shape, preserves_shape

@preserves_shape
def ifexp_equal_branches_ok(
    x: Annotated[Any, Shape(2, 3)],
    y: Annotated[Any, Shape(2, 3)],
    flag: bool,
) -> Any:
    return x if flag else y
""",
            Outcome.VERIFIED,
            ProofBasis.DEDUCTIVE_SMT,
            None,
        ),
        (
            "ifexp_test_broadcast_checked",
            "broadcast_safe",
            """
from typing import Annotated, Any
from guarantees import Shape, broadcast_safe

@broadcast_safe
def ifexp_test_broadcast_checked(
    x: Annotated[Any, Shape(2, 3)],
    y: Annotated[Any, Shape(2, 4)],
) -> Any:
    return x if (x + y) is not None else x
""",
            Outcome.REFUTED,
            ProofBasis.COUNTEREXAMPLE_SMT,
            ReasonCode.BROADCAST_INCOMPATIBLE,
        ),
        (
            "if_branch_reassignment_checked",
            "preserves_shape",
            """
from typing import Annotated, Any
from guarantees import Shape, preserves_shape

@preserves_shape
def if_branch_reassignment_checked(
    x: Annotated[Any, Shape(2, 3)],
    y: Annotated[Any, Shape(3, 2)],
    flag: bool,
) -> Any:
    out = x
    if flag:
        out = y
    return out
""",
            Outcome.REFUTED,
            ProofBasis.COUNTEREXAMPLE_SMT,
            ReasonCode.SHAPE_MISMATCH,
        ),
        (
            "loop_fails_closed",
            "broadcast_safe",
            """
from typing import Annotated, Any
from guarantees import Shape, broadcast_safe

@broadcast_safe
def loop_fails_closed(x: Annotated[Any, Shape(2, 3)], n: int) -> Annotated[Any, Shape(2, 3)]:
    for i in range(n):
        x = x + x
    return x
""",
            Outcome.INCONCLUSIVE,
            ProofBasis.UNPROVEN_SUBSET,
            ReasonCode.UNSUPPORTED_CONSTRUCT,
        ),
        (
            "try_fails_closed",
            "broadcast_safe",
            """
from typing import Annotated, Any
from guarantees import Shape, broadcast_safe

@broadcast_safe
def try_fails_closed(x: Annotated[Any, Shape(2, 3)]) -> Annotated[Any, Shape(2, 3)]:
    try:
        return x + x
    except ValueError:
        return x
""",
            Outcome.INCONCLUSIVE,
            ProofBasis.UNPROVEN_SUBSET,
            ReasonCode.UNSUPPORTED_CONSTRUCT,
        ),
        (
            "with_fails_closed",
            "broadcast_safe",
            """
import threading
from typing import Annotated, Any
from guarantees import Shape, broadcast_safe

LOCK = threading.Lock()

@broadcast_safe
def with_fails_closed(x: Annotated[Any, Shape(2, 3)]) -> Annotated[Any, Shape(2, 3)]:
    with LOCK:
        return x + x
""",
            Outcome.INCONCLUSIVE,
            ProofBasis.UNPROVEN_SUBSET,
            ReasonCode.UNSUPPORTED_CONSTRUCT,
        ),
        (
            "match_fails_closed",
            "broadcast_safe",
            """
from typing import Annotated, Any
from guarantees import Shape, broadcast_safe

@broadcast_safe
def match_fails_closed(x: Annotated[Any, Shape(2, 3)], k: int) -> Annotated[Any, Shape(2, 3)]:
    match k:
        case 1:
            return x
        case _:
            return x
""",
            Outcome.INCONCLUSIVE,
            ProofBasis.UNPROVEN_SUBSET,
            ReasonCode.UNSUPPORTED_CONSTRUCT,
        ),
        (
            "bare_return_fails_closed",
            "preserves_shape",
            """
from typing import Annotated, Any
from guarantees import Shape, preserves_shape

@preserves_shape
def bare_return_fails_closed(x: Annotated[Any, Shape(2, 3)], flag: bool) -> Any:
    if flag:
        return
    return x
""",
            Outcome.INCONCLUSIVE,
            ProofBasis.UNPROVEN_SUBSET,
            ReasonCode.UNSUPPORTED_CONSTRUCT,
        ),
        (
            "implicit_fallthrough_fails_closed",
            "preserves_shape",
            """
from typing import Annotated, Any
from guarantees import Shape, preserves_shape

@preserves_shape
def implicit_fallthrough_fails_closed(x: Annotated[Any, Shape(2, 3)], flag: bool) -> Any:
    if flag:
        return x
""",
            Outcome.INCONCLUSIVE,
            ProofBasis.UNPROVEN_SUBSET,
            ReasonCode.UNSUPPORTED_CONSTRUCT,
        ),
        (
            "unsat_shape_axioms_rejected",
            "broadcast_safe",
            """
from typing import Annotated, Any
from guarantees import Shape, broadcast_safe, requires

@requires(lambda N: N > 5 and N < 2)
@broadcast_safe
def unsat_shape_axioms_rejected(
    x: Annotated[Any, Shape("N")],
    y: Annotated[Any, Shape("M")],
) -> Any:
    return x + y
""",
            Outcome.INCONCLUSIVE,
            ProofBasis.UNPROVEN_SUBSET,
            ReasonCode.INVALID_SPEC,
        ),
        (
            "scalar_param_does_not_constrain_dim",
            "broadcast_safe",
            """
from typing import Annotated, Any
from guarantees import Shape, broadcast_safe, requires

@requires(lambda n: n == 3)
@broadcast_safe
def scalar_param_does_not_constrain_dim(
    x: Annotated[Any, Shape("n")],
    y: Annotated[Any, Shape(3)],
    n: int,
) -> Any:
    return x + y
""",
            Outcome.REFUTED,
            ProofBasis.COUNTEREXAMPLE_SMT,
            ReasonCode.BROADCAST_INCOMPATIBLE,
        ),
    ],
)
def test_shapes_control_flow_and_axiom_isolation(
    fn_name: str,
    guarantee: str,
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
    ("fn_name", "guarantee", "src", "outcome", "basis", "reason"),
    [
        (
            "reshape_infer_valid",
            "broadcast_safe",
            """
from typing import Annotated, Any
from guarantees import Shape, broadcast_safe

@broadcast_safe
def reshape_infer_valid(x: Annotated[Any, Shape(2, 3)]) -> Any:
    return x.reshape((-1, 3))
""",
            Outcome.VERIFIED,
            ProofBasis.DEDUCTIVE_SMT,
            None,
        ),
        (
            "reshape_two_neg_ones_rejected",
            "broadcast_safe",
            """
from typing import Annotated, Any
from guarantees import Shape, broadcast_safe

@broadcast_safe
def reshape_two_neg_ones_rejected(x: Annotated[Any, Shape(2, 3)]) -> Any:
    return x.reshape((-1, -1))
""",
            Outcome.REFUTED,
            ProofBasis.COUNTEREXAMPLE_SMT,
            ReasonCode.BROADCAST_INCOMPATIBLE,
        ),
        (
            "reshape_negative_lt_minus_one_rejected",
            "broadcast_safe",
            """
from typing import Annotated, Any
from guarantees import Shape, broadcast_safe

@broadcast_safe
def reshape_negative_lt_minus_one_rejected(x: Annotated[Any, Shape(2, 3)]) -> Any:
    return x.reshape((-2, -3))
""",
            Outcome.REFUTED,
            ProofBasis.COUNTEREXAMPLE_SMT,
            ReasonCode.BROADCAST_INCOMPATIBLE,
        ),
        (
            "reshape_zero_known_with_neg_one_rejected",
            "broadcast_safe",
            """
from typing import Annotated, Any
from guarantees import Shape, broadcast_safe

@broadcast_safe
def reshape_zero_known_with_neg_one_rejected(x: Annotated[Any, Shape(0, 6)]) -> Any:
    return x.reshape((-1, 0))
""",
            Outcome.REFUTED,
            ProofBasis.COUNTEREXAMPLE_SMT,
            ReasonCode.BROADCAST_INCOMPATIBLE,
        ),
        (
            "reduction_positional_axis_and_keepdim",
            "preserves_shape",
            """
from typing import Annotated, Any
from guarantees import Shape, preserves_shape

@preserves_shape
def reduction_positional_axis_and_keepdim(x: Annotated[Any, Shape(2, 1)]) -> Any:
    return x.sum(1, keepdim=True)
""",
            Outcome.VERIFIED,
            ProofBasis.DEDUCTIVE_SMT,
            None,
        ),
        (
            "reduction_dim_kwarg",
            "broadcast_safe",
            """
from typing import Annotated, Any
from guarantees import Shape, broadcast_safe

@broadcast_safe
def reduction_dim_kwarg(
    x: Annotated[Any, Shape(2, 3, 4)],
    y: Annotated[Any, Shape(2, 4)],
) -> Any:
    return x.mean(dim=1) + y
""",
            Outcome.VERIFIED,
            ProofBasis.DEDUCTIVE_SMT,
            None,
        ),
        (
            "reduction_oob_axis_no_wrap",
            "broadcast_safe",
            """
from typing import Annotated, Any
from guarantees import Shape, broadcast_safe

@broadcast_safe
def reduction_oob_axis_no_wrap(x: Annotated[Any, Shape(2, 3)]) -> Any:
    return x.max(axis=5)
""",
            Outcome.REFUTED,
            ProofBasis.COUNTEREXAMPLE_SMT,
            ReasonCode.BROADCAST_INCOMPATIBLE,
        ),
        (
            "chained_clip_checks_inner_add",
            "broadcast_safe",
            """
from typing import Annotated, Any
from guarantees import Shape, broadcast_safe

@broadcast_safe
def chained_clip_checks_inner_add(
    x: Annotated[Any, Shape(2, 3)],
    y: Annotated[Any, Shape(2, 4)],
) -> Any:
    return (x + y).clip(0, 1)
""",
            Outcome.REFUTED,
            ProofBasis.COUNTEREXAMPLE_SMT,
            ReasonCode.BROADCAST_INCOMPATIBLE,
        ),
        (
            "inplace_iadd_rejects_growing_lhs",
            "broadcast_safe",
            """
from typing import Annotated, Any
from guarantees import Shape, broadcast_safe

@broadcast_safe
def inplace_iadd_rejects_growing_lhs(
    x: Annotated[Any, Shape(1, 3)],
    y: Annotated[Any, Shape(4, 3)],
) -> Any:
    x += y
    return x
""",
            Outcome.REFUTED,
            ProofBasis.COUNTEREXAMPLE_SMT,
            ReasonCode.BROADCAST_INCOMPATIBLE,
        ),
        (
            "inplace_imatmul_shape_change_rejected",
            "preserves_shape",
            """
from typing import Annotated, Any
from guarantees import Shape, preserves_shape

@preserves_shape
def inplace_imatmul_shape_change_rejected(
    x: Annotated[Any, Shape(2, 3)],
    w: Annotated[Any, Shape(3, 4)],
) -> Any:
    x @= w
    return x
""",
            Outcome.REFUTED,
            ProofBasis.COUNTEREXAMPLE_SMT,
            ReasonCode.SHAPE_MISMATCH,
        ),
        (
            "inplace_imatmul_square_ok",
            "preserves_shape",
            """
from typing import Annotated, Any
from guarantees import Shape, preserves_shape

@preserves_shape
def inplace_imatmul_square_ok(
    x: Annotated[Any, Shape(3, 3)],
    w: Annotated[Any, Shape(3, 3)],
) -> Any:
    x @= w
    return x
""",
            Outcome.VERIFIED,
            ProofBasis.DEDUCTIVE_SMT,
            None,
        ),
        (
            "transpose_perm_matches",
            "preserves_shape",
            """
from typing import Annotated, Any
from guarantees import Shape, preserves_shape

@preserves_shape
def transpose_perm_matches(x: Annotated[Any, Shape(2, 3, 4)]) -> Any:
    return x.transpose((0, 2, 1)).transpose((0, 2, 1))
""",
            Outcome.VERIFIED,
            ProofBasis.DEDUCTIVE_SMT,
            None,
        ),
        (
            "swapaxes_changes_shape",
            "preserves_shape",
            """
from typing import Annotated, Any
from guarantees import Shape, preserves_shape

@preserves_shape
def swapaxes_changes_shape(x: Annotated[Any, Shape(2, 3)]) -> Any:
    return x.swapaxes(0, 1)
""",
            Outcome.REFUTED,
            ProofBasis.COUNTEREXAMPLE_SMT,
            ReasonCode.SHAPE_MISMATCH,
        ),
        (
            "dot_2d_matmul_shape",
            "broadcast_safe",
            """
from typing import Annotated, Any
import numpy as np
from guarantees import Shape, broadcast_safe

@broadcast_safe
def dot_2d_matmul_shape(
    x: Annotated[Any, Shape(2, 3)],
    w: Annotated[Any, Shape(3, 5)],
    bias: Annotated[Any, Shape(5)],
) -> Any:
    return np.dot(x, w) + bias
""",
            Outcome.VERIFIED,
            ProofBasis.DEDUCTIVE_SMT,
            None,
        ),
        (
            "clip_with_incompatible_tensor_bounds",
            "broadcast_safe",
            """
from typing import Annotated, Any
from guarantees import Shape, broadcast_safe

@broadcast_safe
def clip_with_incompatible_tensor_bounds(
    x: Annotated[Any, Shape(2, 3)],
    lo: Annotated[Any, Shape(2, 4)],
) -> Any:
    return x.clip(lo, 1)
""",
            Outcome.REFUTED,
            ProofBasis.COUNTEREXAMPLE_SMT,
            ReasonCode.BROADCAST_INCOMPATIBLE,
        ),
        (
            "invalid_power_dim_no_crash",
            "broadcast_safe",
            """
from typing import Annotated, Any
from guarantees import Shape, broadcast_safe

@broadcast_safe
def invalid_power_dim_no_crash(x: Annotated[Any, Shape("2 ** N")]) -> Any:
    return x
""",
            Outcome.INCONCLUSIVE,
            ProofBasis.UNPROVEN_SUBSET,
            ReasonCode.INVALID_SPEC,
        ),
        (
            "invalid_syntax_dim_no_crash",
            "broadcast_safe",
            """
from typing import Annotated, Any
from guarantees import Shape, broadcast_safe

@broadcast_safe
def invalid_syntax_dim_no_crash(x: Annotated[Any, Shape("?")]) -> Any:
    return x
""",
            Outcome.INCONCLUSIVE,
            ProofBasis.UNPROVEN_SUBSET,
            ReasonCode.INVALID_SPEC,
        ),
        (
            "compound_dim_nonneg_enforced",
            "broadcast_safe",
            """
from typing import Annotated, Any
from guarantees import Shape, broadcast_safe, requires

@requires(lambda N: N == 0)
@broadcast_safe
def compound_dim_nonneg_enforced(x: Annotated[Any, Shape("N - 1")]) -> Any:
    return x
""",
            Outcome.INCONCLUSIVE,
            ProofBasis.UNPROVEN_SUBSET,
            ReasonCode.INVALID_SPEC,
        ),
        (
            "bitwise_invert_dim_rejected",
            "broadcast_safe",
            """
from typing import Annotated, Any
from guarantees import Shape, broadcast_safe

@broadcast_safe
def bitwise_invert_dim_rejected(x: Annotated[Any, Shape("~N")]) -> Any:
    return x
""",
            Outcome.INCONCLUSIVE,
            ProofBasis.UNPROVEN_SUBSET,
            ReasonCode.INVALID_SPEC,
        ),
        (
            "preserves_shape_fails_on_internal_broadcast",
            "preserves_shape",
            """
from typing import Annotated, Any
from guarantees import Shape, preserves_shape

@preserves_shape
def preserves_shape_fails_on_internal_broadcast(
    x: Annotated[Any, Shape(2, 3)],
    y: Annotated[Any, Shape(2, 4)],
) -> Annotated[Any, Shape(2, 3)]:
    _bad = x + y
    return x
""",
            Outcome.REFUTED,
            ProofBasis.COUNTEREXAMPLE_SMT,
            ReasonCode.BROADCAST_INCOMPATIBLE,
        ),
    ],
)
def test_shapes_ops_and_dim_validation(
    fn_name: str,
    guarantee: str,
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
    ("actual", "expected", "compatible"),
    [
        (BytesType(), SequenceType(INT_T), True),
        (BytesType(), SequenceType(STR_T), False),
        (StrType(), SequenceType(STR_T), True),
        (StrType(), SequenceType(INT_T), False),
    ],
    ids=["bytes_is_sequence_of_int", "bytes_not_sequence_of_str", "str_is_sequence_of_str", "str_not_sequence_of_int"],
)
def test_sequence_compatibility_for_str_and_bytes(
    actual: StaticType, expected: StaticType, compatible: bool
) -> None:
    assert strict_types_compatible(actual, expected) is compatible
