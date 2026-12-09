"""Z3 semantics, binary_search, resources, hyperproperties, SPRT, and shape verification tests."""

from __future__ import annotations

import pytest

from guarantees.analyzer import AnalyzerConfig, Outcome, ProofBasis, ReasonCode, analyze_source
from guarantees.analyzer.lowering import lower_to_ssa
from guarantees.analyzer.parser import parse_source
from tests.conftest import find_check, marker_line


def test_headline_binary_search_all_guarantees_verified() -> None:
    """The complete binary_search example verifies on all attached guarantees."""
    src = '''
from guarantees import (
    requires, pure, terminates, no_raise,
    returns, complexity, max_memory, O,
)

@pure
@terminates
@no_raise
@complexity(O("log n"))
@max_memory(bytes=1024)
@requires(lambda arr: all(arr[i] <= arr[i + 1] for i in range(len(arr) - 1)))
@returns(type=int, ge=-1)
def binary_search(arr: list[int], target: int) -> int:
    low, high = 0, len(arr) - 1
    while low <= high:
        # decreases: high - low
        # invariant: 0 <= low and high < len(arr)
        mid = (low + high) // 2
        if arr[mid] == target:
            return mid
        elif arr[mid] < target:
            low = mid + 1
        else:
            high = mid - 1
    return -1
'''
    rep = analyze_source(src)
    expected = {
        "pure": ProofBasis.DEDUCTIVE_EFFECT,
        "terminates": ProofBasis.DEDUCTIVE_SMT,
        "no_raise": ProofBasis.DEDUCTIVE_SMT,
        "complexity": ProofBasis.DEDUCTIVE_SMT,
        "max_memory": ProofBasis.DEDUCTIVE_SMT,
        "returns": ProofBasis.DEDUCTIVE_SMT,
    }
    for guarantee, expected_basis in expected.items():
        res = find_check(rep, guarantee, function="binary_search")
        assert res.outcome is Outcome.VERIFIED, f"@{guarantee} failed: {res.message} {res.hints}"
        assert res.proof_basis is expected_basis
        assert res.reason_code is None
    assert rep.summary.refuted == 0
    assert rep.summary.inconclusive == 0


def test_ssa_lowering_ghost_instrumentation_and_clone() -> None:
    src = """
from guarantees import pure

@pure
def f(arr: list[int], n: int) -> list[int]:
    out = [1, 2]
    for i in range(n):
        out.append(i)
    return out
"""
    mod = parse_source(src)
    cfg = lower_to_ssa(mod.functions[0], mod)
    assert cfg.all_ghost_ticks()
    assert any(a.kind == "frame" for a in cfg.all_ghost_allocs())
    assert any(a.kind == "list_append" for a in cfg.all_ghost_allocs())
    assert len(cfg.loops) == 1
    c1 = cfg.clone_renamed("_1")
    assert c1.ghost_ticks_var == "__ticks_1"
    assert c1.ghost_bytes_var == "__bytes_allocated_1"
    assert "arr_1" in c1.param_types


@pytest.mark.parametrize(
    ("a", "b", "q", "r"),
    [
        (7, 2, 3, 1),
        (-7, 2, -4, 1),
        (7, -2, -4, -1),
        (-7, -2, 3, -1),
        (6, -2, -3, 0),
        (-6, -2, 3, 0),
    ],
)
def test_exact_python_floor_div_and_mod_semantics(a: int, b: int, q: int, r: int) -> None:
    """Z3 encoding matches Python floor // and % across all four sign quadrants."""
    assert a // b == q and a % b == r
    src = f"""
from guarantees import requires, ensures

@requires(lambda x, y: x == {a} and y == {b})
@ensures(lambda x, y, result: result == ({q}, {r}))
def div_mod(x: int, y: int) -> tuple[int, int]:
    return (x // y, x % y)
"""
    res = find_check(analyze_source(src), "ensures", function="div_mod")
    assert res.outcome is Outcome.VERIFIED
    assert res.proof_basis is ProofBasis.DEDUCTIVE_SMT
    assert res.reason_code is None


def test_negative_list_indexing_exact_bounds() -> None:
    src = """
from guarantees import requires, no_raise

@requires(lambda arr: len(arr) >= 1)
@no_raise
def last_ok(arr: list[int]) -> int:
    return arr[-1]

@no_raise
def last_empty_fails(arr: list[int]) -> int:
    return arr[-1]  # idx_fail

@requires(lambda arr: len(arr) >= 1)
@no_raise
def second_last_fails(arr: list[int]) -> int:
    return arr[-2]
"""
    rep = analyze_source(src)
    ok = find_check(rep, "no_raise", function="last_ok")
    assert ok.outcome is Outcome.VERIFIED
    assert ok.proof_basis is ProofBasis.DEDUCTIVE_SMT
    assert ok.reason_code is None

    bad = find_check(rep, "no_raise", function="last_empty_fails")
    assert bad.outcome is Outcome.REFUTED
    assert bad.proof_basis is ProofBasis.COUNTEREXAMPLE_SMT
    assert bad.reason_code is ReasonCode.INDEX_OUT_OF_BOUNDS
    assert bad.location.line == marker_line(src, "idx_fail")
    assert bad.counterexample is not None
    assert bad.counterexample.inputs["arr"] == []

    bad2 = find_check(rep, "no_raise", function="second_last_fails")
    assert bad2.outcome is Outcome.REFUTED
    assert bad2.proof_basis is ProofBasis.COUNTEREXAMPLE_SMT
    assert bad2.reason_code is ReasonCode.INDEX_OUT_OF_BOUNDS
    assert bad2.counterexample is not None
    assert len(bad2.counterexample.inputs["arr"]) == 1


@pytest.mark.parametrize(
    ("fn_name", "outcome", "basis", "reason"),
    [
        ("short_circuit_div", Outcome.VERIFIED, ProofBasis.DEDUCTIVE_SMT, None),
        ("unsafe_div", Outcome.REFUTED, ProofBasis.COUNTEREXAMPLE_SMT, ReasonCode.DIVISION_BY_ZERO),
        ("subclass_allowed", Outcome.VERIFIED, ProofBasis.DEDUCTIVE_SMT, None),
        ("caught_div", Outcome.VERIFIED, ProofBasis.DEDUCTIVE_SMT, None),
        ("uncaught_other", Outcome.REFUTED, ProofBasis.COUNTEREXAMPLE_SMT, ReasonCode.DIVISION_BY_ZERO),
        ("finally_suppresses", Outcome.INCONCLUSIVE, ProofBasis.UNPROVEN_SUBSET, ReasonCode.UNSUPPORTED_CONSTRUCT),
        ("opt_safe", Outcome.VERIFIED, ProofBasis.DEDUCTIVE_SMT, None),
        ("opt_unsafe", Outcome.REFUTED, ProofBasis.COUNTEREXAMPLE_SMT, ReasonCode.NONE_DEREFERENCE),
        ("dict_safe", Outcome.VERIFIED, ProofBasis.DEDUCTIVE_SMT, None),
        ("dict_unsafe", Outcome.REFUTED, ProofBasis.COUNTEREXAMPLE_SMT, ReasonCode.KEY_ERROR),
        ("sqrt_safe", Outcome.VERIFIED, ProofBasis.DEDUCTIVE_SMT, None),
        ("sqrt_unsafe", Outcome.REFUTED, ProofBasis.COUNTEREXAMPLE_SMT, ReasonCode.DOMAIN_ERROR),
        ("range_zero_step", Outcome.REFUTED, ProofBasis.COUNTEREXAMPLE_SMT, ReasonCode.DOMAIN_ERROR),
    ],
)
def test_no_raise_short_circuit_try_optional_dict_and_math(
    fn_name: str,
    outcome: Outcome,
    basis: ProofBasis,
    reason: ReasonCode | None,
) -> None:
    src = """
import math
from guarantees import no_raise, requires

@no_raise
def short_circuit_div(x: int, y: int) -> bool:
    return y != 0 and x // y > 0

@no_raise
def unsafe_div(x: int, y: int) -> int:
    return x // y  # div_line

@no_raise(allowed=(ValueError,))
def subclass_allowed(x: int) -> int:
    if x < 0:
        raise UnicodeError("sub of ValueError")
    return x

@no_raise
def caught_div(x: int, y: int) -> int:
    try:
        return x // y
    except ZeroDivisionError:
        return 0

@no_raise
def uncaught_other(x: int, y: int) -> int:
    try:
        return x // y
    except ValueError:
        return 0

@no_raise
def finally_suppresses(x: int, y: int) -> int:
    try:
        return x // y
    finally:
        return 0

@no_raise
def opt_safe(x: int | None) -> int:
    if x is not None:
        return x + 1
    return 0

@no_raise
def opt_unsafe(x: int | None) -> int:
    return x + 1

@no_raise
def dict_safe(d: dict[str, int], k: str) -> int:
    if k in d:
        return d[k]
    return 0

@no_raise
def dict_unsafe(d: dict[str, int], k: str) -> int:
    return d[k]

@requires(lambda x: x >= 0.0 and math.isfinite(x))
@no_raise
def sqrt_safe(x: float) -> float:
    return math.sqrt(x)

@no_raise
def sqrt_unsafe(x: float) -> float:
    return math.sqrt(x)

@no_raise
def range_zero_step(n: int, step: int) -> int:
    total = 0
    for i in range(0, n, step):
        total += i
    return total
"""
    res = find_check(analyze_source(src), "no_raise", function=fn_name)
    assert res.outcome is outcome
    assert res.proof_basis is basis
    assert res.reason_code is reason
    if fn_name == "unsafe_div":
        assert res.location.line == marker_line(src, "div_line")
        assert res.counterexample is not None
        assert res.counterexample.inputs["y"] == 0


def test_returns_bool_drift_and_in_set_and_helper_inlining() -> None:
    src = """
from guarantees import returns, ensures

@returns(type=int)
def bool_drift(x: int) -> int:
    return x > 0

@returns(type=int, in_set={-1, 0, 1})
def sign(x: int) -> int:
    if x < 0:
        return -1
    if x > 0:
        return 1
    return 0

def _clamp(v: int, lo: int, hi: int) -> int:
    if v < lo:
        return lo
    if v > hi:
        return hi
    return v

@ensures(lambda x, result: 0 <= result <= 10)
def clamp_0_10(x: int) -> int:
    return _clamp(x, 0, 10)
"""
    rep = analyze_source(src)
    bd = find_check(rep, "returns", function="bool_drift")
    assert bd.outcome is Outcome.REFUTED
    assert bd.proof_basis is ProofBasis.COUNTEREXAMPLE_SMT
    assert bd.reason_code is ReasonCode.RETURN_TYPE_MISMATCH

    sg = find_check(rep, "returns", function="sign")
    assert sg.outcome is Outcome.VERIFIED
    assert sg.proof_basis is ProofBasis.DEDUCTIVE_SMT
    assert sg.reason_code is None

    cl = find_check(rep, "ensures", function="clamp_0_10")
    assert cl.outcome is Outcome.VERIFIED
    assert cl.proof_basis is ProofBasis.DEDUCTIVE_SMT
    assert cl.reason_code is None


def test_unsatisfiable_requires_emits_warning() -> None:
    src = """
from guarantees import requires, ensures

@requires(lambda x: x > 10 and x < 0)
@ensures(lambda x, result: result == 999)
def vacuous(x: int) -> int:
    return x
"""
    rep = analyze_source(src)
    assert any("unsatisfiable" in w.lower() for w in rep.warnings)
    req = find_check(rep, "requires", function="vacuous")
    assert req.outcome is Outcome.REFUTED
    assert req.proof_basis is ProofBasis.COUNTEREXAMPLE_SMT
    assert req.reason_code is ReasonCode.INVALID_SPEC


@pytest.mark.parametrize(
    ("fn_name", "outcome", "basis", "reason"),
    [
        ("bounded_add", Outcome.VERIFIED, ProofBasis.DEDUCTIVE_SMT, None),
        ("overflow_mul", Outcome.REFUTED, ProofBasis.COUNTEREXAMPLE_SMT, ReasonCode.NAN_OR_INF),
        ("inf_cancel_bug", Outcome.REFUTED, ProofBasis.COUNTEREXAMPLE_SMT, ReasonCode.NAN_OR_INF),
        ("finite_cancel_ok", Outcome.VERIFIED, ProofBasis.DEDUCTIVE_SMT, None),
    ],
)
def test_no_nan_or_inf_ieee754(
    fn_name: str,
    outcome: Outcome,
    basis: ProofBasis,
    reason: ReasonCode | None,
) -> None:
    src = """
import math
from guarantees import no_nan_or_inf, requires

@requires(lambda x: -1000.0 <= x <= 1000.0)
@no_nan_or_inf
def bounded_add(x: float) -> float:
    return x + 1.0

@no_nan_or_inf
def overflow_mul(x: float) -> float:
    return x * 2.0

@no_nan_or_inf
def inf_cancel_bug(x: float) -> float:
    return x - x

@requires(lambda x: math.isfinite(x))
@no_nan_or_inf
def finite_cancel_ok(x: float) -> float:
    return x - x
"""
    res = find_check(analyze_source(src), "no_nan_or_inf", function=fn_name)
    assert res.outcome is outcome
    assert res.proof_basis is basis
    assert res.reason_code is reason


def test_weak_invariant_is_inconclusive_never_false_refuted() -> None:
    """Safe loop with too-weak invariant must report INCONCLUSIVE; buggy loop is REFUTED via BMC."""
    src = """
from guarantees import no_raise

@no_raise
def safe_weak_inv(arr: list[int]) -> int:
    i = 0
    total = 0
    while i < len(arr):
        # invariant: i >= -100
        total += arr[i]
        i += 1
    return total

@no_raise
def buggy_oob_loop(arr: list[int]) -> int:
    i = 0
    total = 0
    while i < len(arr):
        # invariant: i >= 0
        total += arr[i + 1]
        i += 1
    return total
"""
    rep = analyze_source(src)
    weak = find_check(rep, "no_raise", function="safe_weak_inv")
    assert weak.outcome is Outcome.INCONCLUSIVE
    assert weak.proof_basis is ProofBasis.UNPROVEN_SUBSET
    assert weak.reason_code is ReasonCode.WEAK_INVARIANT

    buggy = find_check(rep, "no_raise", function="buggy_oob_loop")
    assert buggy.outcome is Outcome.REFUTED
    assert buggy.proof_basis is ProofBasis.COUNTEREXAMPLE_SMT
    assert buggy.reason_code is ReasonCode.INDEX_OUT_OF_BOUNDS


def test_mutable_param_aliasing_guard_in_smt() -> None:
    src = """
from guarantees import requires, ensures

@requires(lambda a, b: len(a) >= 1 and len(b) >= 1 and b[0] == 7)
@ensures(lambda a, b, result: result == 7)
def may_alias(a: list[int], b: list[int]) -> int:
    a[0] = 99
    return b[0]
"""
    res = find_check(analyze_source(src), "ensures", function="may_alias")
    assert res.outcome is Outcome.INCONCLUSIVE
    assert res.proof_basis is ProofBasis.UNPROVEN_SUBSET
    assert res.reason_code is ReasonCode.ALIASING_UNSUPPORTED


@pytest.mark.parametrize(
    ("fn_name", "outcome", "basis", "reason"),
    [
        ("countdown", Outcome.VERIFIED, ProofBasis.DEDUCTIVE_SMT, None),
        ("bad_grow", Outcome.INCONCLUSIVE, ProofBasis.UNPROVEN_SUBSET, ReasonCode.NON_DECREASING_RANK),
        ("neg_rank", Outcome.INCONCLUSIVE, ProofBasis.UNPROVEN_SUBSET, ReasonCode.NEGATIVE_RANK),
        ("infinite_true", Outcome.REFUTED, ProofBasis.COUNTEREXAMPLE_STATIC, ReasonCode.NON_TERMINATING),
        ("finite_for", Outcome.VERIFIED, ProofBasis.DEDUCTIVE_SMT, None),
        ("grow_iterated", Outcome.REFUTED, ProofBasis.COUNTEREXAMPLE_STATIC, ReasonCode.MUTATED_ITERABLE),
    ],
)
def test_termination_loops_and_iterables(
    fn_name: str,
    outcome: Outcome,
    basis: ProofBasis,
    reason: ReasonCode | None,
) -> None:
    src = """
from guarantees import terminates

@terminates
def countdown(n: int) -> int:
    while n > 0:
        # decreases: n
        n -= 1
    return n

@terminates
def bad_grow(n: int) -> int:
    while n > 0:
        # decreases: n
        n += 1
    return n

@terminates
def neg_rank(n: int) -> int:
    while n > -5:
        # decreases: n
        n -= 1
    return n

@terminates
def infinite_true() -> int:
    while True:
        x = 1
    return x

@terminates
def finite_for(arr: list[int]) -> int:
    s = 0
    for x in arr:
        s += x
    return s

@terminates
def grow_iterated(arr: list[int]) -> int:
    alias = arr
    for x in arr:
        alias.append(x)
    return len(arr)
"""
    res = find_check(analyze_source(src), "terminates", function=fn_name)
    assert res.outcome is outcome
    assert res.proof_basis is basis
    assert res.reason_code is reason


@pytest.mark.parametrize(
    ("fn_name", "outcome", "basis", "reason"),
    [
        ("fact", Outcome.VERIFIED, ProofBasis.DEDUCTIVE_SMT, None),
        ("is_even", Outcome.VERIFIED, ProofBasis.DEDUCTIVE_SMT, None),
        ("is_odd", Outcome.VERIFIED, ProofBasis.DEDUCTIVE_SMT, None),
        ("bad_rec", Outcome.INCONCLUSIVE, ProofBasis.UNPROVEN_SUBSET, ReasonCode.NON_DECREASING_RANK),
        ("uncond_self_loop", Outcome.REFUTED, ProofBasis.COUNTEREXAMPLE_STATIC, ReasonCode.NON_TERMINATING),
    ],
)
def test_termination_recursion_and_mutual_recursion(
    fn_name: str,
    outcome: Outcome,
    basis: ProofBasis,
    reason: ReasonCode | None,
) -> None:
    src = """
from guarantees import terminates, requires

@requires(lambda n: n >= 0)
@terminates
def fact(n: int) -> int:
    # decreases: n
    if n <= 1:
        return 1
    return n * fact(n - 1)

@requires(lambda n: n >= 0)
@terminates
def is_even(n: int) -> bool:
    # decreases: n
    if n == 0:
        return True
    return is_odd(n - 1)

@requires(lambda n: n >= 0)
@terminates
def is_odd(n: int) -> bool:
    # decreases: n
    if n == 0:
        return False
    return is_even(n - 1)

@terminates
def bad_rec(n: int) -> int:
    # decreases: n
    if n <= 0:
        return 0
    return bad_rec(n + 1)

@terminates
def uncond_self_loop(n: int) -> int:
    return uncond_self_loop(n)
"""
    res = find_check(analyze_source(src), "terminates", function=fn_name)
    assert res.outcome is outcome
    assert res.proof_basis is basis
    assert res.reason_code is reason


@pytest.mark.parametrize(
    ("fn_name", "outcome", "basis", "reason"),
    [
        ("const_fn", Outcome.VERIFIED, ProofBasis.DEDUCTIVE_SMT, None),
        ("halve", Outcome.VERIFIED, ProofBasis.DEDUCTIVE_SMT, None),
        ("sort_copy", Outcome.VERIFIED, ProofBasis.DEDUCTIVE_SMT, None),
        ("actually_quadratic", Outcome.REFUTED, ProofBasis.COUNTEREXAMPLE_STATIC, ReasonCode.COMPLEXITY_EXCEEDED),
        ("fib_ok", Outcome.VERIFIED, ProofBasis.DEDUCTIVE_SMT, None),
        ("fib_refuted", Outcome.REFUTED, ProofBasis.COUNTEREXAMPLE_STATIC, ReasonCode.COMPLEXITY_EXCEEDED),
    ],
)
def test_complexity_bounds(
    fn_name: str,
    outcome: Outcome,
    basis: ProofBasis,
    reason: ReasonCode | None,
) -> None:
    src = """
from guarantees import complexity, requires, O

@complexity(O("1"))
def const_fn(x: int) -> int:
    return x + 42

@complexity(O("log n"))
def halve(n: int) -> int:
    c = 0
    while n > 0:
        # decreases: n
        n = n // 2
        c += 1
    return c

@complexity(O("n log n"))
def sort_copy(arr: list[int]) -> list[int]:
    return sorted(arr)

@complexity(O("n"))
def actually_quadratic(n: int) -> int:
    total = 0
    for i in range(n):
        for j in range(n):
            total += i + j
    return total

@requires(lambda n: n >= 0)
@complexity(O("2^n"))
def fib_ok(n: int) -> int:
    # decreases: n
    if n <= 1:
        return n
    return fib_ok(n - 1) + fib_ok(n - 2)

@requires(lambda n: n >= 0)
@complexity(O("n^2"))
def fib_refuted(n: int) -> int:
    # decreases: n
    if n <= 1:
        return n
    return fib_refuted(n - 1) + fib_refuted(n - 2)
"""
    res = find_check(analyze_source(src), "complexity", function=fn_name)
    assert res.outcome is outcome
    assert res.proof_basis is basis
    assert res.reason_code is reason


@pytest.mark.parametrize(
    ("fn_name", "outcome", "basis", "reason"),
    [
        ("copy_list_ok", Outcome.VERIFIED, ProofBasis.DEDUCTIVE_SMT, None),
        ("alloc_unbounded", Outcome.REFUTED, ProofBasis.COUNTEREXAMPLE_SMT, ReasonCode.MEMORY_EXCEEDED),
        ("rec_stack_ok", Outcome.VERIFIED, ProofBasis.DEDUCTIVE_SMT, None),
        ("bigint_doubling", Outcome.INCONCLUSIVE, ProofBasis.UNPROVEN_SUBSET, ReasonCode.BIGINT_GROWTH_UNBOUNDED),
    ],
)
def test_max_memory_bounds(
    fn_name: str,
    outcome: Outcome,
    basis: ProofBasis,
    reason: ReasonCode | None,
) -> None:
    src = """
from guarantees import max_memory, requires

@max_memory(bytes=lambda arr: 256 + 16 * len(arr))
def copy_list_ok(arr: list[int]) -> list[int]:
    return list(arr)

@max_memory(bytes=512)
def alloc_unbounded(n: int) -> list[int]:
    return [0] * n

@requires(lambda n: 0 <= n <= 5)
@max_memory(bytes=1024)
def rec_stack_ok(n: int) -> int:
    # decreases: n
    if n <= 0:
        return 0
    return 1 + rec_stack_ok(n - 1)

@max_memory(bytes=1024)
def bigint_doubling(n: int) -> int:
    x = 1
    for i in range(n):
        x = x * 2
    return x
"""
    res = find_check(analyze_source(src), "max_memory", function=fn_name)
    assert res.outcome is outcome
    assert res.proof_basis is basis
    assert res.reason_code is reason


@pytest.mark.parametrize(
    ("guarantee", "fn_name", "outcome", "basis", "reason"),
    [
        ("idempotent", "my_abs", Outcome.VERIFIED, ProofBasis.DEDUCTIVE_SMT, None),
        ("idempotent", "not_idem", Outcome.REFUTED, ProofBasis.COUNTEREXAMPLE_SMT, ReasonCode.NOT_IDEMPOTENT),
        ("idempotent", "nondet_idem", Outcome.REFUTED, ProofBasis.COUNTEREXAMPLE_STATIC, ReasonCode.REQUIRES_DETERMINISM),
        ("monotonic", "linear_up", Outcome.VERIFIED, ProofBasis.DEDUCTIVE_SMT, None),
        ("monotonic", "square_bad", Outcome.REFUTED, ProofBasis.COUNTEREXAMPLE_SMT, ReasonCode.NOT_MONOTONIC),
        ("monotonic", "square_nonneg_ok", Outcome.VERIFIED, ProofBasis.DEDUCTIVE_SMT, None),
        ("anti_monotonic", "negate", Outcome.VERIFIED, ProofBasis.DEDUCTIVE_SMT, None),
        ("anti_monotonic", "not_anti", Outcome.REFUTED, ProofBasis.COUNTEREXAMPLE_SMT, ReasonCode.NOT_ANTI_MONOTONIC),
    ],
)
def test_idempotent_monotonic_and_anti_monotonic(
    guarantee: str,
    fn_name: str,
    outcome: Outcome,
    basis: ProofBasis,
    reason: ReasonCode | None,
) -> None:
    src = """
import random
from guarantees import idempotent, monotonic, anti_monotonic, requires

@idempotent
def my_abs(x: int) -> int:
    return -x if x < 0 else x

@idempotent
def not_idem(x: int) -> int:
    return x + 1

@idempotent
def nondet_idem(x: int) -> float:
    return x + random.random()

@monotonic
def linear_up(x: int) -> int:
    return 2 * x + 3

@monotonic
def square_bad(x: int) -> int:
    return x * x

@requires(lambda x: x >= 0)
@monotonic
def square_nonneg_ok(x: int) -> int:
    return x * x

@anti_monotonic
def negate(x: int) -> int:
    return -x

@anti_monotonic
def not_anti(x: int) -> int:
    return x + 1
"""
    res = find_check(analyze_source(src), guarantee, function=fn_name)
    assert res.outcome is outcome
    assert res.proof_basis is basis
    assert res.reason_code is reason


def test_roundtrip_verified_and_counterexample() -> None:
    src = """
from guarantees import roundtrip

def decode_shift(y: int) -> int:
    return y - 42

@roundtrip(decode_shift)
def encode_shift(x: int) -> int:
    return x + 42

def double_val(y: int) -> int:
    return y * 2

@roundtrip(double_val)
def lossy_half(x: int) -> int:
    return x // 2
"""
    rep = analyze_source(src)
    ok = find_check(rep, "roundtrip", function="encode_shift")
    assert ok.outcome is Outcome.VERIFIED
    assert ok.proof_basis is ProofBasis.DEDUCTIVE_SMT
    assert ok.reason_code is None

    bad = find_check(rep, "roundtrip", function="lossy_half")
    assert bad.outcome is Outcome.REFUTED
    assert bad.proof_basis is ProofBasis.COUNTEREXAMPLE_SMT
    assert bad.reason_code is ReasonCode.ROUNDTRIP_FAILED
    assert bad.counterexample is not None
    assert bad.counterexample.inputs["x"] % 2 == 1


@pytest.mark.parametrize(
    ("fn_name", "outcome", "basis", "reason"),
    [
        ("rare_slow_ok", Outcome.VERIFIED, ProofBasis.EXACT_SYMBOLIC_PROBABILITY, None),
        ("rare_slow_refuted", Outcome.REFUTED, ProofBasis.COUNTEREXAMPLE_STATIC, ReasonCode.PERCENTILE_VIOLATED),
        ("uniform_interval_ok", Outcome.VERIFIED, ProofBasis.EXACT_SYMBOLIC_PROBABILITY, None),
        ("uniform_interval_refuted", Outcome.REFUTED, ProofBasis.COUNTEREXAMPLE_SPRT, ReasonCode.PERCENTILE_VIOLATED),
    ],
)
def test_percentile_complexity_exact_discrete_and_uniform(
    fn_name: str,
    outcome: Outcome,
    basis: ProofBasis,
    reason: ReasonCode | None,
) -> None:
    src = """
from guarantees import (
    percentile_complexity, input_dist, DiscreteUniform, Uniform, O,
)

@input_dist(tag=DiscreteUniform(0, 99), n=DiscreteUniform(4, 4))
@percentile_complexity(0.98, O("1"))
def rare_slow_ok(tag: int, n: int) -> int:
    if tag == 0:
        s = 0
        for i in range(n):
            for j in range(n):
                s += i + j
        return s
    return tag

@input_dist(tag=DiscreteUniform(0, 99), n=DiscreteUniform(4, 4))
@percentile_complexity(0.995, O("1"))
def rare_slow_refuted(tag: int, n: int) -> int:
    if tag == 0:
        s = 0
        for i in range(n):
            s += i
        return s
    return tag

@input_dist(p=Uniform(0.0, 1.0), n=DiscreteUniform(5, 5))
@percentile_complexity(0.95, O("1"))
def uniform_interval_ok(p: float, n: int) -> int:
    if p < 0.96:
        return 1
    else:
        s = 0
        for i in range(n):
            s += i
        return s

@input_dist(p=Uniform(0.0, 1.0), n=DiscreteUniform(5, 5))
@percentile_complexity(0.99, O("1"))
def uniform_interval_refuted(p: float, n: int) -> int:
    if p < 0.90:
        return 1
    else:
        s = 0
        for i in range(n):
            s += i
        return s
"""
    res = find_check(analyze_source(src), "percentile_complexity", function=fn_name)
    assert res.outcome is outcome
    assert res.proof_basis is basis
    assert res.reason_code is reason


def test_percentile_complexity_sprt_verified_refuted_and_reproducible() -> None:
    src = """
from guarantees import percentile_complexity, input_dist, DiscreteUniform, Normal, O

@input_dist(z=Normal(0.0, 1.0), n=DiscreteUniform(4, 4))
@percentile_complexity(0.90, O("1"), alpha=0.01, beta=0.01, delta=0.05, max_samples=5000, seed=7)
def sprt_ok(z: float, n: int) -> int:
    if z > 2.5:
        s = 0
        for i in range(n):
            s += i
        return s
    return 1

@input_dist(z=Normal(0.0, 1.0), n=DiscreteUniform(4, 4))
@percentile_complexity(0.95, O("1"), alpha=0.01, beta=0.01, delta=0.05, max_samples=5000, seed=7)
def sprt_refuted(z: float, n: int) -> int:
    if z > 0.0:
        s = 0
        for i in range(n):
            s += i
        return s
    return 1
"""
    rep = analyze_source(src)
    s1 = find_check(rep, "percentile_complexity", function="sprt_ok")
    assert s1.outcome is Outcome.VERIFIED
    assert s1.proof_basis is ProofBasis.STATISTICAL_SPRT
    assert s1.reason_code is None
    assert s1.is_statistically_verified

    rep2 = analyze_source(src)
    assert find_check(rep2, "percentile_complexity", function="sprt_ok").details == s1.details

    s2 = find_check(rep, "percentile_complexity", function="sprt_refuted")
    assert s2.outcome is Outcome.REFUTED
    assert s2.proof_basis is ProofBasis.COUNTEREXAMPLE_SPRT
    assert s2.reason_code is ReasonCode.PERCENTILE_VIOLATED


def test_percentile_complexity_match_verified_natively_in_ssa_interpreter() -> None:
    src = """
from guarantees import percentile_complexity, input_dist, Normal, O

@input_dist(z=Normal(0.0, 1.0))
@percentile_complexity(0.90, O("1"), delta=0.05, seed=1)
def uses_match(z: float) -> int:
    match 1:
        case 1:
            return 1
    return 0
"""
    res = find_check(
        analyze_source(src, config=AnalyzerConfig(allow_exec=False)),
        "percentile_complexity",
        function="uses_match",
    )
    assert res.outcome is Outcome.VERIFIED
    assert res.proof_basis is ProofBasis.STATISTICAL_SPRT
    assert res.reason_code is None
    assert res.details["backend"] == "ssa_interpreter"


def test_percentile_complexity_allow_exec_gate() -> None:
    """A function-local import passes Stage 2 but requires `--allow-exec` for SPRT sampling."""
    exec_src = """
from guarantees import percentile_complexity, input_dist, Normal, O

@input_dist(z=Normal(0.0, 1.0))
@percentile_complexity(0.90, O("1"), delta=0.05, seed=1)
def uses_local_import(z: float) -> int:
    import math
    return 1 if math.isfinite(z) else 0
"""
    r_no_exec = find_check(
        analyze_source(exec_src, config=AnalyzerConfig(allow_exec=False)),
        "percentile_complexity",
        function="uses_local_import",
    )
    assert r_no_exec.outcome is Outcome.INCONCLUSIVE
    assert r_no_exec.proof_basis is ProofBasis.UNPROVEN_SUBSET
    assert r_no_exec.reason_code is ReasonCode.EXEC_DISABLED

    r_exec = find_check(
        analyze_source(exec_src, config=AnalyzerConfig(allow_exec=True)),
        "percentile_complexity",
        function="uses_local_import",
    )
    assert r_exec.outcome is Outcome.VERIFIED
    assert r_exec.proof_basis is ProofBasis.STATISTICAL_SPRT
    assert r_exec.reason_code is None
    assert r_exec.details["backend"] == "direct_exec"


@pytest.mark.parametrize(
    ("guarantee", "fn_name", "outcome", "basis", "reason"),
    [
        ("broadcast_safe", "add_bias", Outcome.VERIFIED, ProofBasis.DEDUCTIVE_SMT, None),
        ("preserves_shape", "add_bias", Outcome.VERIFIED, ProofBasis.DEDUCTIVE_SMT, None),
        ("broadcast_safe", "bad_broadcast", Outcome.REFUTED, ProofBasis.COUNTEREXAMPLE_SMT, ReasonCode.BROADCAST_INCOMPATIBLE),
        ("broadcast_safe", "guarded_broadcast", Outcome.VERIFIED, ProofBasis.DEDUCTIVE_SMT, None),
        ("preserves_shape", "guarded_broadcast", Outcome.VERIFIED, ProofBasis.DEDUCTIVE_SMT, None),
        ("broadcast_safe", "matmul_changes_shape", Outcome.VERIFIED, ProofBasis.DEDUCTIVE_SMT, None),
        ("preserves_shape", "matmul_changes_shape", Outcome.REFUTED, ProofBasis.COUNTEREXAMPLE_SMT, ReasonCode.SHAPE_MISMATCH),
    ],
)
def test_broadcast_and_matmul_shapes(
    guarantee: str,
    fn_name: str,
    outcome: Outcome,
    basis: ProofBasis,
    reason: ReasonCode | None,
) -> None:
    src = """
from typing import Annotated, Any
from guarantees import Shape, preserves_shape, broadcast_safe, requires

@broadcast_safe
@preserves_shape
def add_bias(
    x: Annotated[Any, Shape("B", "N")],
    b: Annotated[Any, Shape("N")],
) -> Annotated[Any, Shape("B", "N")]:
    return x + b

@broadcast_safe
def bad_broadcast(
    x: Annotated[Any, Shape("B", "N")],
    y: Annotated[Any, Shape("B", "M")],
) -> Annotated[Any, Shape("B", "N")]:
    return x + y

@requires(lambda N, M: N == M)
@broadcast_safe
@preserves_shape
def guarded_broadcast(
    x: Annotated[Any, Shape("B", "N")],
    y: Annotated[Any, Shape("B", "M")],
) -> Annotated[Any, Shape("B", "N")]:
    return x + y

@broadcast_safe
@preserves_shape
def matmul_changes_shape(
    x: Annotated[Any, Shape("B", "M", "K")],
    w: Annotated[Any, Shape("K", "N")],
) -> Annotated[Any, Shape("B", "M", "N")]:
    return x @ w
"""
    res = find_check(analyze_source(src), guarantee, function=fn_name)
    assert res.outcome is outcome
    assert res.proof_basis is basis
    assert res.reason_code is reason


@pytest.mark.parametrize(
    ("guarantee", "fn_name", "outcome", "basis", "reason"),
    [
        ("broadcast_safe", "flatten_inferred", Outcome.VERIFIED, ProofBasis.DEDUCTIVE_SMT, None),
        ("preserves_shape", "flatten_inferred", Outcome.REFUTED, ProofBasis.COUNTEREXAMPLE_SMT, ReasonCode.SHAPE_MISMATCH),
        ("broadcast_safe", "flatten_concrete", Outcome.VERIFIED, ProofBasis.DEDUCTIVE_SMT, None),
        ("preserves_shape", "flatten_concrete", Outcome.REFUTED, ProofBasis.COUNTEREXAMPLE_SMT, ReasonCode.SHAPE_MISMATCH),
        ("broadcast_safe", "same_shape_reshape", Outcome.VERIFIED, ProofBasis.DEDUCTIVE_SMT, None),
        ("preserves_shape", "same_shape_reshape", Outcome.VERIFIED, ProofBasis.DEDUCTIVE_SMT, None),
        ("broadcast_safe", "bad_concrete_reshape", Outcome.REFUTED, ProofBasis.COUNTEREXAMPLE_SMT, ReasonCode.BROADCAST_INCOMPATIBLE),
    ],
)
def test_reshape_executable_and_concrete_shapes(
    guarantee: str,
    fn_name: str,
    outcome: Outcome,
    basis: ProofBasis,
    reason: ReasonCode | None,
) -> None:
    src = """
from typing import Annotated, Any
from guarantees import Shape, preserves_shape, broadcast_safe

@broadcast_safe
@preserves_shape
def flatten_inferred(
    x: Annotated[Any, Shape("N", "M")],
) -> Any:
    return x.reshape((-1,))

@broadcast_safe
@preserves_shape
def flatten_concrete(
    x: Annotated[Any, Shape(2, 3)],
) -> Annotated[Any, Shape(6)]:
    return x.reshape((6,))

@broadcast_safe
@preserves_shape
def same_shape_reshape(
    x: Annotated[Any, Shape(2, 3)],
) -> Annotated[Any, Shape(2, 3)]:
    return x.reshape((2, -1))

@broadcast_safe
def bad_concrete_reshape(
    x: Annotated[Any, Shape(2, 3)],
) -> Any:
    return x.reshape((7,))
"""
    res = find_check(analyze_source(src), guarantee, function=fn_name)
    assert res.outcome is outcome
    assert res.proof_basis is basis
    assert res.reason_code is reason


@pytest.mark.parametrize(
    ("guarantee", "fn_name", "outcome", "basis", "reason"),
    [
        ("broadcast_safe", "flatten_symbolic", Outcome.VERIFIED, ProofBasis.DEDUCTIVE_SMT, None),
        ("preserves_shape", "flatten_symbolic", Outcome.REFUTED, ProofBasis.COUNTEREXAMPLE_SMT, ReasonCode.SHAPE_MISMATCH),
        ("broadcast_safe", "bad_symbolic_reshape", Outcome.REFUTED, ProofBasis.COUNTEREXAMPLE_SMT, ReasonCode.BROADCAST_INCOMPATIBLE),
    ],
)
def test_reshape_symbolic_dimension_expressions(
    guarantee: str,
    fn_name: str,
    outcome: Outcome,
    basis: ProofBasis,
    reason: ReasonCode | None,
) -> None:
    """Unshadowed `Shape(...)` dimension names resolve symbolically inside static `reshape(...)` calls."""
    src = """
from typing import Annotated, Any
from guarantees import Shape, preserves_shape, broadcast_safe

@broadcast_safe
@preserves_shape
def flatten_symbolic(
    x: Annotated[Any, Shape("N", "M")],
) -> Any:
    return x.reshape((N * M,))

@broadcast_safe
def bad_symbolic_reshape(
    x: Annotated[Any, Shape("N", "M")],
) -> Any:
    return x.reshape((N * M + 1,))
"""
    res = find_check(analyze_source(src), guarantee, function=fn_name)
    assert res.outcome is outcome
    assert res.proof_basis is basis
    assert res.reason_code is reason
