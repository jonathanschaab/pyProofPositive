"""Behavioral regression suite for termination, complexity, memory, relational, probabilistic, and enum coverage."""

from __future__ import annotations

import pathlib
import platform
import re
import struct
import sys
from unittest.mock import patch

import pytest

from guarantees.analyzer import AnalyzerConfig, Outcome, ProofBasis, ReasonCode, analyze_source
from guarantees.analyzer.backends import smt_expr
from guarantees.analyzer.backends.ir_interpreter import StepLimitExceededError, run_safe_sample
from guarantees.analyzer.callgraph import CallGraph
from guarantees.analyzer.lowering import lower_to_ssa
from guarantees.analyzer.parser import parse_source
from guarantees.analyzer.results import MissingBackendError
from guarantees.analyzer.stubs import StubRegistry
from guarantees.specs import DEFAULT_SPRT_DELTA
from tests.conftest import find_check


@pytest.mark.parametrize(
    ("fn_name", "src", "outcome", "basis", "reason"),
    [
        (
            "nested_loop_entry_env_isolated",
            """
from guarantees import terminates, requires

@requires(lambda n: n >= 0)
@terminates
def nested_loop_entry_env_isolated(n: int) -> int:
    i = n
    while i > 0:
        # decreases: i
        # invariant: i >= 0
        j = i
        while j > 0:
            # decreases: j
            # invariant: j >= 0
            j -= 1
        j = -999
        i -= 1
    return i
""",
            Outcome.VERIFIED,
            ProofBasis.DEDUCTIVE_SMT,
            None,
        ),
        (
            "unencodable_rhs_in_while_fails_closed",
            """
from guarantees import terminates

@terminates
def unencodable_rhs_in_while_fails_closed(n: int) -> int:
    while n > 0:
        # decreases: n
        n = hash(n)
    return n
""",
            Outcome.INCONCLUSIVE,
            ProofBasis.UNPROVEN_SUBSET,
            ReasonCode.NON_DECREASING_RANK,
        ),
        (
            "while_invariant_bad_initiation",
            """
from guarantees import terminates

@terminates
def while_invariant_bad_initiation(n: int) -> int:
    k = -1
    while n > 0:
        # invariant: k >= 0
        # decreases: n
        n -= 1
    return k
""",
            Outcome.INCONCLUSIVE,
            ProofBasis.UNPROVEN_SUBSET,
            ReasonCode.INVALID_INVARIANT,
        ),
        (
            "while_invariant_bad_preservation",
            """
from guarantees import terminates

@terminates
def while_invariant_bad_preservation(n: int) -> int:
    k = 1
    while n > 0:
        # invariant: k == 1
        # decreases: n
        k = 2
        n -= k
    return k
""",
            Outcome.INCONCLUSIVE,
            ProofBasis.UNPROVEN_SUBSET,
            ReasonCode.WEAK_INVARIANT,
        ),
        (
            "aliased_container_append_in_while_rank",
            """
from guarantees import terminates

@terminates
def aliased_container_append_in_while_rank(arr: list[int]) -> int:
    b = arr
    while len(arr) > 0:
        # decreases: len(arr)
        b.append(1)
    return 0
""",
            Outcome.INCONCLUSIVE,
            ProofBasis.UNPROVEN_SUBSET,
            ReasonCode.ALIASING_UNSUPPORTED,
        ),
        (
            "rec_hidden_in_try",
            """
from guarantees import terminates

@terminates
def rec_hidden_in_try(n: int) -> int:
    # decreases: n
    if n <= 0:
        return 0
    try:
        return rec_hidden_in_try(n + 1)
    except ValueError:
        return 0
""",
            Outcome.INCONCLUSIVE,
            ProofBasis.UNPROVEN_SUBSET,
            ReasonCode.NON_DECREASING_RANK,
        ),
        (
            "rec_hidden_in_for",
            """
from guarantees import terminates

@terminates
def rec_hidden_in_for(n: int) -> int:
    # decreases: n
    if n <= 0:
        return 0
    for i in range(1):
        rec_hidden_in_for(n + 1)
    return 0
""",
            Outcome.INCONCLUSIVE,
            ProofBasis.UNPROVEN_SUBSET,
            ReasonCode.NON_DECREASING_RANK,
        ),
        (
            "rec_hidden_in_augassign",
            """
from guarantees import terminates

@terminates
def rec_hidden_in_augassign(n: int) -> int:
    # decreases: n
    if n <= 0:
        return 0
    acc = 0
    acc += rec_hidden_in_augassign(n + 1)
    return acc
""",
            Outcome.INCONCLUSIVE,
            ProofBasis.UNPROVEN_SUBSET,
            ReasonCode.NON_DECREASING_RANK,
        ),
        (
            "rec_hidden_in_ifexp",
            """
from guarantees import terminates

@terminates
def rec_hidden_in_ifexp(n: int) -> int:
    # decreases: n
    return 0 if n <= 0 else rec_hidden_in_ifexp(n + 1)
""",
            Outcome.INCONCLUSIVE,
            ProofBasis.UNPROVEN_SUBSET,
            ReasonCode.NON_DECREASING_RANK,
        ),
        (
            "rec_hidden_in_short_circuit_boolop",
            """
from guarantees import terminates

@terminates
def rec_hidden_in_short_circuit_boolop(n: int) -> bool:
    # decreases: n
    return n > 0 and rec_hidden_in_short_circuit_boolop(n + 1)
""",
            Outcome.INCONCLUSIVE,
            ProofBasis.UNPROVEN_SUBSET,
            ReasonCode.NON_DECREASING_RANK,
        ),
        (
            "rec_violates_self_requires",
            """
from guarantees import terminates, requires

@requires(lambda n: n >= 0)
@terminates
def rec_violates_self_requires(n: int) -> int:
    # decreases: n
    if n == 0:
        return 0
    return rec_violates_self_requires(n - 2)
""",
            Outcome.INCONCLUSIVE,
            ProofBasis.UNPROVEN_SUBSET,
            ReasonCode.CALLEE_PRECONDITION_FAILED,
        ),
        (
            "mutual_scc_peer_infinite",
            """
from guarantees import terminates

def _peer_inf(n: int) -> int:
    while True:
        pass
    return mutual_scc_peer_infinite(n - 1)

@terminates
def mutual_scc_peer_infinite(n: int) -> int:
    # decreases: n
    if n <= 0:
        return 0
    return _peer_inf(n)
""",
            Outcome.INCONCLUSIVE,
            ProofBasis.UNPROVEN_SUBSET,
            ReasonCode.MISSING_DECREASES,
        ),
        (
            "iter_mutated_via_slice_assign",
            """
from guarantees import terminates

@terminates
def iter_mutated_via_slice_assign(arr: list[int]) -> int:
    for x in arr:
        arr[0:1] = [x, x]
    return len(arr)
""",
            Outcome.INCONCLUSIVE,
            ProofBasis.UNPROVEN_SUBSET,
            ReasonCode.MUTATED_ITERABLE,
        ),
        (
            "iter_mutated_via_unbound_list_append",
            """
from guarantees import terminates

@terminates
def iter_mutated_via_unbound_list_append(arr: list[int]) -> int:
    for x in arr:
        list.append(arr, x)
    return len(arr)
""",
            Outcome.REFUTED,
            ProofBasis.COUNTEREXAMPLE_STATIC,
            ReasonCode.MUTATED_ITERABLE,
        ),
        (
            "iter_mutated_via_long_alias_chain",
            """
from guarantees import terminates

@terminates
def iter_mutated_via_long_alias_chain(arr: list[int]) -> int:
    a1 = arr
    a2 = a1
    a3 = a2
    a4 = a3
    for x in arr:
        a4.append(x)
    return len(arr)
""",
            Outcome.REFUTED,
            ProofBasis.COUNTEREXAMPLE_STATIC,
            ReasonCode.MUTATED_ITERABLE,
        ),
        (
            "iter_snapshot_list_copy_safe",
            """
from guarantees import terminates

@terminates
def iter_snapshot_list_copy_safe(arr: list[int]) -> int:
    for x in list(arr):
        arr.append(x)
    return len(arr)
""",
            Outcome.VERIFIED,
            ProofBasis.DEDUCTIVE_SMT,
            None,
        ),
        (
            "iter_live_reversed_mutated_not_verified",
            """
from guarantees import terminates

@terminates
def iter_live_reversed_mutated_not_verified(arr: list[int]) -> int:
    for x in reversed(arr):
        arr.append(x)
    return len(arr)
""",
            Outcome.INCONCLUSIVE,
            ProofBasis.UNPROVEN_SUBSET,
            ReasonCode.MUTATED_ITERABLE,
        ),
        (
            "fact_missing_decreases_is_inconclusive",
            """
from guarantees import terminates, requires

@requires(lambda n: n >= 0)
@terminates
def fact_missing_decreases_is_inconclusive(n: int) -> int:
    if n <= 1:
        return 1
    return n * fact_missing_decreases_is_inconclusive(n - 1)
""",
            Outcome.INCONCLUSIVE,
            ProofBasis.UNPROVEN_SUBSET,
            ReasonCode.MISSING_DECREASES,
        ),
        (
            "invalid_candidate_decreases_is_inconclusive",
            """
from guarantees import terminates

@terminates
def invalid_candidate_decreases_is_inconclusive(n: int) -> int:
    while n > 0:
        # decreases: 10
        n -= 1
    return n
""",
            Outcome.INCONCLUSIVE,
            ProofBasis.UNPROVEN_SUBSET,
            ReasonCode.NON_DECREASING_RANK,
        ),
        (
            "unreachable_while_true_not_refuted",
            """
from guarantees import terminates, requires

@requires(lambda x: x > 0)
@terminates
def unreachable_while_true_not_refuted(x: int) -> int:
    if x < 0:
        while True:
            pass
    return x
""",
            Outcome.VERIFIED,
            ProofBasis.DEDUCTIVE_SMT,
            None,
        ),
        (
            "multiple_decreases_comments_flagged",
            """
from guarantees import terminates

@terminates
def multiple_decreases_comments_flagged(n: int) -> int:
    while n > 0:
        # decreases: n
        # decreases: n + 1
        n -= 1
    return n
""",
            Outcome.INCONCLUSIVE,
            ProofBasis.UNPROVEN_SUBSET,
            ReasonCode.INVALID_ANNOTATION_COMMENT,
        ),
        (
            "recursive_kwargs_and_defaults_ok",
            """
from guarantees import terminates, requires

@requires(lambda n: n >= 0)
@terminates
def recursive_kwargs_and_defaults_ok(n: int, step: int = 1) -> int:
    # decreases: n
    if n <= 0:
        return 0
    return recursive_kwargs_and_defaults_ok(n=n - 1)
""",
            Outcome.VERIFIED,
            ProofBasis.DEDUCTIVE_SMT,
            None,
        ),
    ],
)
def test_termination_regressions(
    fn_name: str,
    src: str,
    outcome: Outcome,
    basis: ProofBasis,
    reason: ReasonCode | None,
) -> None:
    res = find_check(analyze_source(src, filename="term_case.py"), "terminates", function=fn_name)
    assert res.outcome is outcome
    assert res.proof_basis is basis
    assert res.reason_code is reason
    assert res.location.file == "term_case.py"


@pytest.mark.parametrize(
    ("fn_name", "src", "outcome", "basis", "reason", "expected_upper"),
    [
        (
            "inner_unannotated_while_fails_closed",
            """
from guarantees import complexity, O

@complexity(O("n"))
def inner_unannotated_while_fails_closed(n: int) -> int:
    total = 0
    for i in range(n):
        j = i
        while j > 0:
            j -= 1
            total += 1
    return total
""",
            Outcome.INCONCLUSIVE,
            ProofBasis.UNPROVEN_SUBSET,
            ReasonCode.MISSING_DECREASES,
            None,
        ),
        (
            "range_exp_not_linear",
            """
from guarantees import complexity, O

@complexity(O("n"))
def range_exp_not_linear(n: int) -> int:
    s = 0
    for i in range(2 ** n):
        s += i
    return s
""",
            Outcome.INCONCLUSIVE,
            ProofBasis.UNPROVEN_SUBSET,
            ReasonCode.COMPLEXITY_UNPROVEN,
            None,
        ),
        (
            "range_abs_not_constant",
            """
from guarantees import complexity, O

@complexity(O("1"))
def range_abs_not_constant(n: int) -> int:
    s = 0
    for i in range(abs(n)):
        s += i
    return s
""",
            Outcome.INCONCLUSIVE,
            ProofBasis.UNPROVEN_SUBSET,
            ReasonCode.COMPLEXITY_UNPROVEN,
            "O(n)",
        ),
        (
            "reassigned_n_squared_loop",
            """
from guarantees import complexity, O

@complexity(O("n"))
def reassigned_n_squared_loop(n: int) -> int:
    n = n * n
    s = 0
    for i in range(n):
        s += i
    return s
""",
            Outcome.INCONCLUSIVE,
            ProofBasis.UNPROVEN_SUBSET,
            ReasonCode.COMPLEXITY_UNPROVEN,
            "O(n^2)",
        ),
        (
            "list_insert_zero_in_loop_quadratic",
            """
from guarantees import complexity, O

@complexity(O("n"))
def list_insert_zero_in_loop_quadratic(n: int) -> list[int]:
    arr = []
    for i in range(n):
        arr.insert(0, i)
    return arr
""",
            Outcome.INCONCLUSIVE,
            ProofBasis.UNPROVEN_SUBSET,
            ReasonCode.COMPLEXITY_UNPROVEN,
            "O(n^2)",
        ),
        (
            "list_insert_zero_in_loop_verified_n2",
            """
from guarantees import complexity, O

@complexity(O("n^2"))
def list_insert_zero_in_loop_verified_n2(n: int) -> list[int]:
    arr = []
    for i in range(n):
        arr.insert(0, i)
    return arr
""",
            Outcome.VERIFIED,
            ProofBasis.DEDUCTIVE_SMT,
            None,
            "O(n^2)",
        ),
        (
            "list_comp_sorted_n2_log_n",
            """
from guarantees import complexity, O

@complexity(O("n^2 log n"))
def list_comp_sorted_n2_log_n(arr: list[int]) -> list[list[int]]:
    return [sorted(arr) for _ in arr]
""",
            Outcome.VERIFIED,
            ProofBasis.DEDUCTIVE_SMT,
            None,
            None,
        ),
        (
            "list_comp_sorted_not_n2",
            """
from guarantees import complexity, O

@complexity(O("n^2"))
def list_comp_sorted_not_n2(arr: list[int]) -> list[list[int]]:
    return [sorted(arr) for _ in arr]
""",
            Outcome.REFUTED,
            ProofBasis.COUNTEREXAMPLE_STATIC,
            ReasonCode.COMPLEXITY_EXCEEDED,
            None,
        ),
        (
            "str_concat_in_loop_quadratic",
            """
from guarantees import complexity, O

@complexity(O("n"))
def str_concat_in_loop_quadratic(n: int) -> str:
    s = ""
    for _ in range(n):
        s += "a"
    return s
""",
            Outcome.INCONCLUSIVE,
            ProofBasis.UNPROVEN_SUBSET,
            ReasonCode.COMPLEXITY_UNPROVEN,
            "O(n^2)",
        ),
        (
            "callee_linear_of_n_squared",
            """
from guarantees import complexity, O

@complexity(O("n"))
def linear_fn(m: int) -> int:
    s = 0
    for i in range(m):
        s += i
    return s

@complexity(O("n"))
def callee_linear_of_n_squared(n: int) -> int:
    return linear_fn(n * n)
""",
            Outcome.INCONCLUSIVE,
            ProofBasis.UNPROVEN_SUBSET,
            ReasonCode.COMPLEXITY_UNPROVEN,
            "O(n^2)",
        ),
        (
            "del_arr_zero_in_loop_quadratic",
            """
from guarantees import complexity, O

@complexity(O("n"))
def del_arr_zero_in_loop_quadratic(arr: list[int]) -> int:
    local = list(arr)
    for _ in range(len(arr)):
        del local[0]
    return len(local)
""",
            Outcome.INCONCLUSIVE,
            ProofBasis.UNPROVEN_SUBSET,
            ReasonCode.COMPLEXITY_UNPROVEN,
            None,
        ),
        (
            "list_pop_end_is_constant",
            """
from guarantees import complexity, O

@complexity(O("1"))
def list_pop_end_is_constant(arr: list[int]) -> int:
    return arr.pop()
""",
            Outcome.VERIFIED,
            ProofBasis.DEDUCTIVE_SMT,
            None,
            "O(1)",
        ),
        (
            "list_pop_zero_is_linear",
            """
from guarantees import complexity, O

@complexity(O("1"))
def list_pop_zero_is_linear(arr: list[int]) -> int:
    return arr.pop(0)
""",
            Outcome.INCONCLUSIVE,
            ProofBasis.UNPROVEN_SUBSET,
            ReasonCode.COMPLEXITY_UNPROVEN,
            "O(arr)",
        ),
        (
            "str_replace_self_is_quadratic",
            """
from guarantees import complexity, O

@complexity(O("n"))
def str_replace_self_is_quadratic(s: str) -> str:
    return s.replace("a", s)
""",
            Outcome.INCONCLUSIVE,
            ProofBasis.UNPROVEN_SUBSET,
            ReasonCode.COMPLEXITY_UNPROVEN,
            "O(n^2)",
        ),
        (
            "mutually_recursive_private_helpers_no_crash",
            """
from guarantees import complexity, O

def _ping(n: int) -> int:
    if n <= 0:
        return 0
    return _pong(n - 1)

def _pong(n: int) -> int:
    if n <= 0:
        return 0
    return _ping(n - 1)

@complexity(O("n"))
def mutually_recursive_private_helpers_no_crash(n: int) -> int:
    return _ping(n)
""",
            Outcome.INCONCLUSIVE,
            ProofBasis.UNPROVEN_SUBSET,
            ReasonCode.COMPLEXITY_UNPROVEN,
            None,
        ),
        (
            "bounded_requires_not_falsely_refuted",
            """
from guarantees import complexity, requires, O

@requires(lambda n: n <= 5)
@complexity(O("1"))
def bounded_requires_not_falsely_refuted(n: int) -> int:
    s = 0
    for i in range(n):
        s += i
    return s
""",
            Outcome.INCONCLUSIVE,
            ProofBasis.UNPROVEN_SUBSET,
            ReasonCode.COMPLEXITY_UNPROVEN,
            "O(n)",
        ),
        (
            "empty_negative_step_range_not_refuted",
            """
from guarantees import complexity, requires, O

@requires(lambda n: n >= 0)
@complexity(O("1"))
def empty_negative_step_range_not_refuted(n: int) -> int:
    s = 0
    for i in range(0, n, -1):
        s += i
    return s
""",
            Outcome.INCONCLUSIVE,
            ProofBasis.UNPROVEN_SUBSET,
            ReasonCode.COMPLEXITY_UNPROVEN,
            "O(n)",
        ),
        (
            "fib_not_falsely_refuted_against_1_7_pow_n",
            """
from guarantees import complexity, requires, O

@requires(lambda n: n >= 0)
@complexity(O("1.7^n"))
def fib_not_falsely_refuted_against_1_7_pow_n(n: int) -> int:
    # decreases: n
    if n <= 1:
        return n
    return fib_not_falsely_refuted_against_1_7_pow_n(n - 1) + fib_not_falsely_refuted_against_1_7_pow_n(n - 2)
""",
            Outcome.INCONCLUSIVE,
            ProofBasis.UNPROVEN_SUBSET,
            ReasonCode.COMPLEXITY_UNPROVEN,
            None,
        ),
        (
            "ambiguous_multi_param_n_rejected",
            """
from guarantees import complexity, O

@complexity(O("n"))
def ambiguous_multi_param_n_rejected(xs: list[int], ys: list[int]) -> int:
    s = 0
    for x in xs:
        s += x
    return s
""",
            Outcome.INCONCLUSIVE,
            ProofBasis.UNPROVEN_SUBSET,
            ReasonCode.COMPLEXITY_UNPROVEN,
            None,
        ),
        (
            "stacked_callee_complexity_uses_strictest",
            """
from guarantees import complexity, O

@complexity(O("n^2"))
@complexity(O("n"))
def dual_annotated(n: int) -> int:
    s = 0
    for i in range(n):
        s += i
    return s

@complexity(O("n"))
def stacked_callee_complexity_uses_strictest(n: int) -> int:
    return dual_annotated(n)
""",
            Outcome.VERIFIED,
            ProofBasis.DEDUCTIVE_SMT,
            None,
            None,
        ),
    ],
)
def test_complexity_regressions(
    fn_name: str,
    src: str,
    outcome: Outcome,
    basis: ProofBasis,
    reason: ReasonCode | None,
    expected_upper: str | None,
) -> None:
    res = find_check(analyze_source(src), "complexity", function=fn_name)
    assert res.outcome is outcome
    assert res.proof_basis is basis
    assert res.reason_code is reason
    if expected_upper is not None:
        assert res.details["inferred_upper"] == expected_upper


def test_complexity_refutation_message_is_ascii_cp1252_and_cp437_safe() -> None:
    src = """
from guarantees import complexity, O

@complexity(O("n"))
def quad(n: int) -> int:
    s = 0
    for i in range(n):
        for j in range(n):
            s += i + j
    return s
"""
    res = find_check(analyze_source(src), "complexity", function="quad")
    assert res.outcome is Outcome.REFUTED
    assert res.reason_code is ReasonCode.COMPLEXITY_EXCEEDED
    res.message.encode("cp1252")
    res.message.encode("cp437")
    assert "Omega(" in res.message


@pytest.mark.parametrize(
    ("fn_name", "src", "outcome", "basis", "reason"),
    [
        (
            "recursive_decreases_zero_rejected",
            """
from guarantees import max_memory

@max_memory(bytes=1024)
def recursive_decreases_zero_rejected(n: int) -> int:
    # decreases: 0
    if n <= 0:
        return 0
    return 1 + recursive_decreases_zero_rejected(n - 1)
""",
            Outcome.INCONCLUSIVE,
            ProofBasis.UNPROVEN_SUBSET,
            ReasonCode.NON_DECREASING_RANK,
        ),
        (
            "callee_allocation_billed",
            """
from guarantees import max_memory

def _boom(n: int) -> list[int]:
    return [0] * n

@max_memory(bytes=512)
def callee_allocation_billed(n: int) -> int:
    return len(_boom(n))
""",
            Outcome.REFUTED,
            ProofBasis.COUNTEREXAMPLE_SMT,
            ReasonCode.MEMORY_EXCEEDED,
        ),
        (
            "nested_len_alloc_billed",
            """
from guarantees import max_memory

@max_memory(bytes=512)
def nested_len_alloc_billed(n: int) -> int:
    return len([0] * n)
""",
            Outcome.REFUTED,
            ProofBasis.COUNTEREXAMPLE_SMT,
            ReasonCode.MEMORY_EXCEEDED,
        ),
        (
            "local_size_var_alloc_billed",
            """
from guarantees import max_memory

@max_memory(bytes=512)
def local_size_var_alloc_billed(n: int) -> list[int]:
    k = n
    return [0] * k
""",
            Outcome.REFUTED,
            ProofBasis.COUNTEREXAMPLE_SMT,
            ReasonCode.MEMORY_EXCEEDED,
        ),
        (
            "dict_copy_cpython64_bound",
            """
from guarantees import max_memory

@max_memory(bytes=lambda d: 512 + 128 * len(d))
def dict_copy_cpython64_bound(d: dict[str, int]) -> dict[str, int]:
    return dict(d)
""",
            Outcome.VERIFIED,
            ProofBasis.DEDUCTIVE_SMT,
            None,
        ),
        (
            "dict_copy_tiny_budget_refuted",
            """
from guarantees import max_memory

@max_memory(bytes=256)
def dict_copy_tiny_budget_refuted(d: dict[str, int]) -> dict[str, int]:
    return d.copy()
""",
            Outcome.REFUTED,
            ProofBasis.COUNTEREXAMPLE_SMT,
            ReasonCode.MEMORY_EXCEEDED,
        ),
        (
            "for_iter_alloc_billed",
            """
from guarantees import max_memory

@max_memory(bytes=512)
def for_iter_alloc_billed(n: int) -> int:
    c = 0
    for _ in [0] * n:
        c += 1
    return c
""",
            Outcome.REFUTED,
            ProofBasis.COUNTEREXAMPLE_SMT,
            ReasonCode.MEMORY_EXCEEDED,
        ),
        (
            "try_handler_and_finally_billed",
            """
from guarantees import max_memory

@max_memory(bytes=512)
def try_handler_and_finally_billed(n: int, y: int) -> int:
    try:
        return 1 // y
    except ZeroDivisionError:
        _tmp = [0] * n
        return 0
    finally:
        _fin = [0] * 1
""",
            Outcome.INCONCLUSIVE,
            ProofBasis.UNPROVEN_SUBSET,
            ReasonCode.MEMORY_UNPROVEN,
        ),
        (
            "bigint_self_add_loop",
            """
from guarantees import max_memory

@max_memory(bytes=1024)
def bigint_self_add_loop(n: int) -> int:
    x = 1
    for _ in range(n):
        x += x
    return x
""",
            Outcome.INCONCLUSIVE,
            ProofBasis.UNPROVEN_SUBSET,
            ReasonCode.BIGINT_GROWTH_UNBOUNDED,
        ),
        (
            "bigint_pow_square_loop",
            """
from guarantees import max_memory

@max_memory(bytes=1024)
def bigint_pow_square_loop(n: int) -> int:
    x = 2
    for _ in range(n):
        x = pow(x, 2)
    return x
""",
            Outcome.INCONCLUSIVE,
            ProofBasis.UNPROVEN_SUBSET,
            ReasonCode.BIGINT_GROWTH_UNBOUNDED,
        ),
        (
            "bigint_lshift_n",
            """
from guarantees import max_memory

@max_memory(bytes=1024)
def bigint_lshift_n(n: int) -> int:
    return 1 << n
""",
            Outcome.INCONCLUSIVE,
            ProofBasis.UNPROVEN_SUBSET,
            ReasonCode.BIGINT_GROWTH_UNBOUNDED,
        ),
        (
            "bigint_const_30_squaring",
            """
from guarantees import max_memory

@max_memory(bytes=1024)
def bigint_const_30_squaring() -> int:
    x = 2
    for _ in range(30):
        x *= x
    return x
""",
            Outcome.INCONCLUSIVE,
            ProofBasis.UNPROVEN_SUBSET,
            ReasonCode.BIGINT_GROWTH_UNBOUNDED,
        ),
        (
            "bigint_fibonacci_indirect_cycle",
            """
from guarantees import max_memory

@max_memory(bytes=1024)
def bigint_fibonacci_indirect_cycle(n: int) -> int:
    a = 0
    b = 1
    for _ in range(n):
        a, b = b, a + b
    return a
""",
            Outcome.INCONCLUSIVE,
            ProofBasis.UNPROVEN_SUBSET,
            ReasonCode.BIGINT_GROWTH_UNBOUNDED,
        ),
        (
            "dead_branch_alloc_not_refuted",
            """
from guarantees import max_memory, requires

@requires(lambda n: n >= 0)
@max_memory(bytes=512)
def dead_branch_alloc_not_refuted(n: int) -> int:
    if n < 0:
        _big = [0] * 1000
    return n
""",
            Outcome.VERIFIED,
            ProofBasis.DEDUCTIVE_SMT,
            None,
        ),
        (
            "callable_bytes_positional_remap",
            """
from guarantees import max_memory

@max_memory(bytes=lambda m: 512 + 16 * len(m))
def callable_bytes_positional_remap(items: list[int]) -> list[int]:
    return list(items)
""",
            Outcome.VERIFIED,
            ProofBasis.DEDUCTIVE_SMT,
            None,
        ),
    ],
)
def test_memory_regressions(
    fn_name: str,
    src: str,
    outcome: Outcome,
    basis: ProofBasis,
    reason: ReasonCode | None,
) -> None:
    res = find_check(analyze_source(src, filename="mem_case.py"), "max_memory", function=fn_name)
    assert res.outcome is outcome
    assert res.proof_basis is basis
    assert res.reason_code is reason
    assert res.location.file == "mem_case.py"


@pytest.mark.parametrize(
    ("guarantee", "fn_name", "src", "outcome", "basis", "reason"),
    [
        (
            "idempotent",
            "noop_loop_idempotent_not_false_refuted",
            """
from guarantees import idempotent

@idempotent
def noop_loop_idempotent_not_false_refuted(n: int) -> int:
    acc = n
    for i in range(n):
        acc += 0
    return acc
""",
            Outcome.INCONCLUSIVE,
            ProofBasis.UNPROVEN_SUBSET,
            ReasonCode.WEAK_INVARIANT,
        ),
        (
            "monotonic",
            "noop_loop_monotonic_not_false_refuted",
            """
from guarantees import monotonic

@monotonic
def noop_loop_monotonic_not_false_refuted(n: int) -> int:
    acc = n
    for i in range(n):
        acc += 0
    return acc
""",
            Outcome.INCONCLUSIVE,
            ProofBasis.UNPROVEN_SUBSET,
            ReasonCode.WEAK_INVARIANT,
        ),
        (
            "roundtrip",
            "noop_loop_roundtrip_not_false_refuted",
            """
from guarantees import roundtrip

def _id(y: int) -> int:
    return y

@roundtrip(_id)
def noop_loop_roundtrip_not_false_refuted(n: int) -> int:
    acc = n
    for i in range(n):
        acc += 0
    return acc
""",
            Outcome.INCONCLUSIVE,
            ProofBasis.UNPROVEN_SUBSET,
            ReasonCode.WEAK_INVARIANT,
        ),
        (
            "no_leak",
            "noop_loop_no_leak_not_false_refuted",
            """
from guarantees import no_leak

@no_leak(["secret"])
def noop_loop_no_leak_not_false_refuted(n: int, secret: int) -> int:
    acc = n
    for i in range(n):
        acc += secret - secret
    return acc
""",
            Outcome.INCONCLUSIVE,
            ProofBasis.UNPROVEN_SUBSET,
            ReasonCode.WEAK_INVARIANT,
        ),
        (
            "no_leak",
            "crash_div_zero_return_secret_side_channel",
            """
from guarantees import no_leak

@no_leak(["secret"])
def crash_div_zero_return_secret_side_channel(secret: int) -> int:
    if secret == 0:
        return 1 // 0
    return 0
""",
            Outcome.REFUTED,
            ProofBasis.COUNTEREXAMPLE_SMT,
            ReasonCode.SECRET_LEAK,
        ),
        (
            "no_leak",
            "crash_div_by_secret_side_channel",
            """
from guarantees import no_leak

@no_leak(["secret"])
def crash_div_by_secret_side_channel(secret: int) -> int:
    _ = 1 // secret
    return 0
""",
            Outcome.REFUTED,
            ProofBasis.COUNTEREXAMPLE_SMT,
            ReasonCode.SECRET_LEAK,
        ),
        (
            "no_leak",
            "assert_secret_side_channel",
            """
from guarantees import no_leak

@no_leak(["secret"])
def assert_secret_side_channel(secret: int) -> int:
    assert secret == 42
    return 0
""",
            Outcome.REFUTED,
            ProofBasis.COUNTEREXAMPLE_STATIC,
            ReasonCode.IMPLICIT_SECRET_LEAK,
        ),
        (
            "idempotent",
            "always_raising_idempotent_not_vacuous",
            """
from guarantees import idempotent

@idempotent
def always_raising_idempotent_not_vacuous(x: int) -> int:
    raise ValueError("always")
""",
            Outcome.REFUTED,
            ProofBasis.COUNTEREXAMPLE_SMT,
            ReasonCode.NOT_IDEMPOTENT,
        ),
        (
            "monotonic",
            "always_raising_monotonic_not_vacuous",
            """
from guarantees import monotonic

@monotonic
def always_raising_monotonic_not_vacuous(x: int) -> int:
    raise ValueError("always")
""",
            Outcome.REFUTED,
            ProofBasis.COUNTEREXAMPLE_SMT,
            ReasonCode.NOT_MONOTONIC,
        ),
        (
            "roundtrip",
            "always_raising_roundtrip_not_vacuous",
            """
from guarantees import roundtrip

def _id(y: int) -> int:
    return y

@roundtrip(_id)
def always_raising_roundtrip_not_vacuous(x: int) -> int:
    raise ValueError("always")
""",
            Outcome.REFUTED,
            ProofBasis.COUNTEREXAMPLE_SMT,
            ReasonCode.ROUNDTRIP_FAILED,
        ),
        (
            "constant_time",
            "ct_smt_dead_secret_product_verified",
            """
from guarantees import constant_time

@constant_time(["secret"])
def ct_smt_dead_secret_product_verified(pub: int, secret: int) -> int:
    if pub == 0:
        if secret * pub > 0:
            return 1
    return 0
""",
            Outcome.VERIFIED,
            ProofBasis.DEDUCTIVE_SMT,
            None,
        ),
        (
            "constant_time",
            "ct_for_over_secret_not_verified",
            """
from guarantees import constant_time

@constant_time(["secret"])
def ct_for_over_secret_not_verified(secret: list[int]) -> int:
    c = 0
    for _ in secret:
        c += 1
    return c
""",
            Outcome.REFUTED,
            ProofBasis.COUNTEREXAMPLE_SMT,
            ReasonCode.SECRET_BRANCH,
        ),
        (
            "constant_time",
            "ct_match_secret_not_verified",
            """
from guarantees import constant_time

@constant_time(["secret"])
def ct_match_secret_not_verified(secret: int) -> int:
    match secret:
        case 0:
            return 1
        case _:
            return 2
""",
            Outcome.REFUTED,
            ProofBasis.COUNTEREXAMPLE_SMT,
            ReasonCode.SECRET_BRANCH,
        ),
        (
            "constant_time",
            "ct_secret_membership_not_verified",
            """
from guarantees import constant_time

@constant_time(["secret"])
def ct_secret_membership_not_verified(secret: int) -> bool:
    return secret in [1, 2]
""",
            Outcome.REFUTED,
            ProofBasis.COUNTEREXAMPLE_STATIC,
            ReasonCode.SECRET_INDEX,
        ),
        (
            "constant_time",
            "ct_secret_stored_in_pub_branch_not_verified",
            """
from guarantees import constant_time, requires

@requires(lambda pub: len(pub) >= 1)
@constant_time(["secret"])
def ct_secret_stored_in_pub_branch_not_verified(pub: list[int], secret: int) -> int:
    local = list(pub)
    local[0] = secret
    if local[0] > 0:
        return 1
    return 0
""",
            Outcome.REFUTED,
            ProofBasis.COUNTEREXAMPLE_STATIC,
            ReasonCode.SECRET_BRANCH,
        ),
        (
            "no_leak",
            "float_pub_nan_and_neg_zero_obs_eq",
            """
from guarantees import no_leak

@no_leak(["secret"])
def float_pub_nan_and_neg_zero_obs_eq(pub: float, secret: float) -> float:
    return pub + (secret - secret) * 0.0 if pub == pub else pub
""",
            Outcome.REFUTED,
            ProofBasis.COUNTEREXAMPLE_SMT,
            ReasonCode.SECRET_LEAK,
        ),
        (
            "no_leak",
            "float_pub_echo_with_nan_safe",
            """
from guarantees import no_leak

@no_leak(["secret"])
def float_pub_echo_with_nan_safe(pub: float, secret: int) -> float:
    _ = secret - secret
    return pub
""",
            Outcome.VERIFIED,
            ProofBasis.DEDUCTIVE_EFFECT,
            None,
        ),
        (
            "roundtrip",
            "roundtrip_impure_inverse_rejected",
            """
import random
from guarantees import roundtrip

def bad_inv(y: float) -> float:
    return y + random.random()

@roundtrip(bad_inv)
def roundtrip_impure_inverse_rejected(x: float) -> float:
    return x
""",
            Outcome.REFUTED,
            ProofBasis.COUNTEREXAMPLE_STATIC,
            ReasonCode.REQUIRES_DETERMINISM,
        ),
        (
            "roundtrip",
            "roundtrip_type_mismatch_rejected",
            """
from guarantees import roundtrip

def str_inv(y: str) -> int:
    return len(y)

@roundtrip(str_inv)
def roundtrip_type_mismatch_rejected(x: int) -> int:
    return x
""",
            Outcome.INCONCLUSIVE,
            ProofBasis.UNPROVEN_SUBSET,
            ReasonCode.RETURN_TYPE_MISMATCH,
        ),
        (
            "monotonic",
            "tuple_lexicographic_order_verified",
            """
from guarantees import monotonic

@monotonic
def tuple_lexicographic_order_verified(p: tuple[int, int]) -> tuple[int, int]:
    return (p[0] + 1, p[1] + 2)
""",
            Outcome.VERIFIED,
            ProofBasis.DEDUCTIVE_SMT,
            None,
        ),
        (
            "roundtrip",
            "roundtrip_inherits_container_len_axiom",
            """
from guarantees import roundtrip

def _dec(ys: list[int]) -> list[int]:
    if len(ys) < 0:
        return [999]
    return ys

@roundtrip(_dec)
def roundtrip_inherits_container_len_axiom(xs: list[int]) -> list[int]:
    return xs
""",
            Outcome.VERIFIED,
            ProofBasis.DEDUCTIVE_SMT,
            None,
        ),
    ],
)
def test_relational_smt_regressions(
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
    "body_stmt",
    [
        "1 // 0",
        "_ = xs[0]",
        "_ = 0 ** -1",
    ],
)
def test_no_leak_secret_guarded_constant_or_public_fault_side_channel(body_stmt: str) -> None:
    src = f"""
from guarantees import no_leak

@no_leak(["secret"])
def fault_branch(secret: int, xs: list[int]) -> int:
    if secret == 0:
        {body_stmt}
    return 0
"""
    res = find_check(analyze_source(src), "no_leak", function="fault_branch")
    assert res.outcome is Outcome.REFUTED
    assert res.proof_basis is ProofBasis.COUNTEREXAMPLE_SMT
    assert res.reason_code is ReasonCode.SECRET_LEAK


def test_refine_no_leak_smt_catches_exception_side_channel_directly() -> None:
    from guarantees.analyzer.backends.smt_relational import refine_no_leak_smt
    from guarantees.analyzer.parser import parse_source
    from guarantees.analyzer.stubs import StubRegistry
    from guarantees.specs import GuaranteeKind

    src = """
from guarantees import no_leak

@no_leak(["secret"])
def fault_branch(secret: int) -> int:
    if secret == 0:
        return 1 // 0
    return 0
"""
    mod = parse_source(src)
    fn = mod.functions_by_qualname["fault_branch"]
    spec = fn.get_guarantees(GuaranteeKind.NO_LEAK)[0]
    res = refine_no_leak_smt(fn, mod, spec, StubRegistry.load())
    assert res is not None
    assert res.outcome is Outcome.REFUTED
    assert res.proof_basis is ProofBasis.COUNTEREXAMPLE_SMT
    assert res.reason_code is ReasonCode.SECRET_LEAK


def test_relational_uses_renamed_ssa_cfg_clone() -> None:
    src = """
from guarantees import idempotent

@idempotent
def clamp_nonneg(x: int) -> int:
    return 0 if x < 0 else x
"""
    mod = parse_source(src)
    cfg = lower_to_ssa(mod.functions[0], mod)
    renamed = cfg.clone_renamed("_r2")
    assert "x_r2" in renamed.param_types
    res = find_check(analyze_source(src), "idempotent", function="clamp_nonneg")
    assert res.outcome is Outcome.VERIFIED
    assert res.proof_basis is ProofBasis.DEDUCTIVE_SMT
    assert res.reason_code is None


def test_probabilistic_constants_and_step_limit_base_exception() -> None:
    assert DEFAULT_SPRT_DELTA == 0.01
    assert issubclass(StepLimitExceededError, BaseException)
    assert not issubclass(StepLimitExceededError, Exception)


@pytest.mark.parametrize(
    ("fn_name", "guarantee", "src", "outcome", "basis", "reason"),
    [
        (
            "duplicate_input_dist_rejected",
            "percentile_complexity",
            """
from guarantees import percentile_complexity, input_dist, DiscreteUniform, O

@input_dist(x=DiscreteUniform(0, 1))
@input_dist(x=DiscreteUniform(0, 2))
@percentile_complexity(0.90, O("1"))
def duplicate_input_dist_rejected(x: int) -> int:
    return x
""",
            Outcome.INCONCLUSIVE,
            ProofBasis.GATEKEEPER_REJECTED,
            ReasonCode.INVALID_SPEC,
        ),
        (
            "recursive_bails_out_of_exact_uniform",
            "percentile_complexity",
            """
from guarantees import percentile_complexity, input_dist, Uniform, O

@input_dist(p=Uniform(0.0, 1.0))
@percentile_complexity(0.90, O("1"), delta=0.05, seed=3)
def recursive_bails_out_of_exact_uniform(p: float) -> int:
    if p < 0.99:
        return 1
    return recursive_bails_out_of_exact_uniform(0.0)
""",
            Outcome.INCONCLUSIVE,
            ProofBasis.UNPROVEN_SUBSET,
            ReasonCode.EXEC_DISABLED,
        ),
        (
            "huge_uniform_exact_fraction_no_overflow",
            "percentile_complexity",
            """
from guarantees import percentile_complexity, input_dist, Uniform, DiscreteUniform, O

@input_dist(p=Uniform(-1e308, 1e308), n=DiscreteUniform(4, 4))
@percentile_complexity(0.5, O("1"))
def huge_uniform_exact_fraction_no_overflow(p: float, n: int) -> int:
    if p <= 0.0:
        return 1
    else:
        s = 0
        for i in range(n):
            s += i
        return s
""",
            Outcome.VERIFIED,
            ProofBasis.EXACT_SYMBOLIC_PROBABILITY,
            None,
        ),
        (
            "percentile_one_refutes_single_failure",
            "percentile_complexity",
            """
from guarantees import percentile_complexity, input_dist, DiscreteUniform, O

@input_dist(tag=DiscreteUniform(0, 99), n=DiscreteUniform(4, 4))
@percentile_complexity(1.0, O("1"))
def percentile_one_refutes_single_failure(tag: int, n: int) -> int:
    if tag == 99:
        s = 0
        for i in range(n):
            s += i
        return s
    return 1
""",
            Outcome.REFUTED,
            ProofBasis.COUNTEREXAMPLE_STATIC,
            ReasonCode.PERCENTILE_VIOLATED,
        ),
        (
            "percentile_one_near_one_uniform_refuted",
            "percentile_complexity",
            """
from guarantees import percentile_complexity, input_dist, Uniform, Geometric, O

@input_dist(p=Uniform(0.0, 1.0), n=Geometric(0.5))
@percentile_complexity(1.0, O("1"))
def percentile_one_near_one_uniform_refuted(p: float, n: int) -> int:
    if p < 0.9999999999999:
        return 1
    else:
        s = 0
        for i in range(n):
            s += i
        return s
""",
            Outcome.REFUTED,
            ProofBasis.COUNTEREXAMPLE_STATIC,
            ReasonCode.PERCENTILE_VIOLATED,
        ),
        (
            "tiny_percentile_no_sprt_sign_inversion",
            "percentile_complexity",
            """
from guarantees import percentile_complexity, input_dist, Normal, O

@input_dist(z=Normal(0.0, 1.0))
@percentile_complexity(1e-7, O("1"), max_samples=50, seed=1)
def tiny_percentile_no_sprt_sign_inversion(z: float) -> int:
    return 1
""",
            Outcome.VERIFIED,
            ProofBasis.STATISTICAL_SPRT,
            None,
        ),
        (
            "invalid_sprt_alpha_zero",
            "decorator",
            """
from guarantees import percentile_complexity, input_dist, Normal, O

@input_dist(z=Normal(0.0, 1.0))
@percentile_complexity(0.90, O("1"), alpha=0.0)
def invalid_sprt_alpha_zero(z: float) -> int:
    return 1
""",
            Outcome.INCONCLUSIVE,
            ProofBasis.GATEKEEPER_REJECTED,
            ReasonCode.INVALID_SPEC,
        ),
        (
            "invalid_sprt_alpha_plus_beta_ge_one",
            "decorator",
            """
from guarantees import percentile_complexity, input_dist, Normal, O

@input_dist(z=Normal(0.0, 1.0))
@percentile_complexity(0.90, O("1"), alpha=0.6, beta=0.6)
def invalid_sprt_alpha_plus_beta_ge_one(z: float) -> int:
    return 1
""",
            Outcome.INCONCLUSIVE,
            ProofBasis.GATEKEEPER_REJECTED,
            ReasonCode.INVALID_SPEC,
        ),
        (
            "while_quadratic_not_misclassified_linear",
            "percentile_complexity",
            """
from guarantees import percentile_complexity, input_dist, DiscreteUniform, O

@input_dist(n=DiscreteUniform(3, 3))
@percentile_complexity(0.90, O("n"))
def while_quadratic_not_misclassified_linear(n: int) -> int:
    i = 0
    while i < n * n:
        # decreases: n * n - i
        i += 1
    return i
""",
            Outcome.REFUTED,
            ProofBasis.COUNTEREXAMPLE_STATIC,
            ReasonCode.PERCENTILE_VIOLATED,
        ),
        (
            "substring_var_name_not_misclassified",
            "percentile_complexity",
            """
from guarantees import percentile_complexity, input_dist, DiscreteUniform, O

@input_dist(count=DiscreteUniform(3, 3), n=DiscreteUniform(3, 3))
@percentile_complexity(0.90, O("1"))
def substring_var_name_not_misclassified(count: int, n: int) -> int:
    s = 0
    for i in range(n):
        s += count
    return s
""",
            Outcome.REFUTED,
            ProofBasis.COUNTEREXAMPLE_STATIC,
            ReasonCode.PERCENTILE_VIOLATED,
        ),
        (
            "comprehension_complexity_charged",
            "percentile_complexity",
            """
from guarantees import percentile_complexity, input_dist, DiscreteUniform, O

@input_dist(n=DiscreteUniform(4, 4))
@percentile_complexity(0.90, O("1"))
def comprehension_complexity_charged(n: int) -> list[int]:
    return [i for i in range(n)]
""",
            Outcome.REFUTED,
            ProofBasis.COUNTEREXAMPLE_STATIC,
            ReasonCode.PERCENTILE_VIOLATED,
        ),
        (
            "slice_complexity_charged",
            "percentile_complexity",
            """
from guarantees import percentile_complexity, input_dist, ListDist, DiscreteUniform, O

@input_dist(arr=ListDist(DiscreteUniform(0, 1), DiscreteUniform(3, 3)))
@percentile_complexity(0.90, O("1"), delta=0.05, seed=1)
def slice_complexity_charged(arr: list[int]) -> list[int]:
    return arr[:]
""",
            Outcome.REFUTED,
            ProofBasis.COUNTEREXAMPLE_STATIC,
            ReasonCode.PERCENTILE_VIOLATED,
        ),
        (
            "recursion_complexity_fails_closed_without_exec",
            "percentile_complexity",
            """
from guarantees import percentile_complexity, input_dist, DiscreteUniform, O

@input_dist(n=DiscreteUniform(4, 4))
@percentile_complexity(0.90, O("1"))
def recursion_complexity_fails_closed_without_exec(n: int) -> int:
    if n <= 0:
        return 0
    return 1 + recursion_complexity_fails_closed_without_exec(n - 1)
""",
            Outcome.INCONCLUSIVE,
            ProofBasis.UNPROVEN_SUBSET,
            ReasonCode.EXEC_DISABLED,
        ),
        (
            "joint_dist_extra_key_rejected",
            "percentile_complexity",
            """
from guarantees import percentile_complexity, JointDist, DiscreteUniform, O

@percentile_complexity(0.90, O("1"), dist=JointDist(x=DiscreteUniform(0, 1), extra=DiscreteUniform(0, 1)))
def joint_dist_extra_key_rejected(x: int) -> int:
    return x
""",
            Outcome.INCONCLUSIVE,
            ProofBasis.UNPROVEN_SUBSET,
            ReasonCode.UNSUPPORTED_DISTRIBUTION,
        ),
        (
            "posonly_param_accepted",
            "percentile_complexity",
            """
from guarantees import percentile_complexity, input_dist, DiscreteUniform, O

@input_dist(x=DiscreteUniform(0, 3))
@percentile_complexity(0.90, O("1"))
def posonly_param_accepted(x: int, /) -> int:
    return x + 1
""",
            Outcome.VERIFIED,
            ProofBasis.EXACT_SYMBOLIC_PROBABILITY,
            None,
        ),
        (
            "crashing_sample_not_counted_as_passing",
            "percentile_complexity",
            """
from guarantees import percentile_complexity, input_dist, DiscreteUniform, O

@input_dist(x=DiscreteUniform(0, 0))
@percentile_complexity(0.90, O("1"))
def crashing_sample_not_counted_as_passing(x: int) -> int:
    return 1 // x
""",
            Outcome.INCONCLUSIVE,
            ProofBasis.UNPROVEN_SUBSET,
            ReasonCode.UNHANDLED_RAISE,
        ),
        (
            "negative_categorical_key_ok",
            "percentile_complexity",
            """
from guarantees import percentile_complexity, input_dist, Categorical, O

@input_dist(k=Categorical({-1: 0.5, -2: 0.5}))
@percentile_complexity(0.95, O("1"))
def negative_categorical_key_ok(k: int) -> int:
    return k
""",
            Outcome.VERIFIED,
            ProofBasis.EXACT_SYMBOLIC_PROBABILITY,
            None,
        ),
        (
            "discrete_uniform_singleton_zero",
            "percentile_complexity",
            """
from guarantees import percentile_complexity, input_dist, DiscreteUniform, O

@input_dist(x=DiscreteUniform(0, 0))
@percentile_complexity(1.0, O("1"))
def discrete_uniform_singleton_zero(x: int) -> int:
    return x
""",
            Outcome.VERIFIED,
            ProofBasis.EXACT_SYMBOLIC_PROBABILITY,
            None,
        ),
        (
            "for_range_immediate_break_constant",
            "percentile_complexity",
            """
from guarantees import percentile_complexity, input_dist, DiscreteUniform, O

@input_dist(n=DiscreteUniform(5, 5))
@percentile_complexity(1.0, O("1"))
def for_range_immediate_break_constant(n: int) -> int:
    for i in range(n):
        break
    return 0
""",
            Outcome.VERIFIED,
            ProofBasis.EXACT_SYMBOLIC_PROBABILITY,
            None,
        ),
        (
            "bare_annotation_stmt_noop",
            "percentile_complexity",
            """
from guarantees import percentile_complexity, input_dist, DiscreteUniform, O

@input_dist(n=DiscreteUniform(1, 2))
@percentile_complexity(1.0, O("1"))
def bare_annotation_stmt_noop(n: int) -> int:
    x: int
    x = n
    return x
""",
            Outcome.VERIFIED,
            ProofBasis.EXACT_SYMBOLIC_PROBABILITY,
            None,
        ),
    ],
)
def test_probabilistic_regressions(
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
    if fn_name == "tiny_percentile_no_sprt_sign_inversion":
        assert res.details["effective_delta"] == pytest.approx(5e-8)


def test_probabilistic_allow_exec_requires_filtering_and_zero_valid_hint() -> None:
    src = """
from guarantees import percentile_complexity, input_dist, requires, Normal, O

@input_dist(z=Normal(0.0, 1.0))
@requires(lambda z: z > 0.0)
@percentile_complexity(0.90, O("1"), delta=0.05, seed=2)
def exec_with_requires(z: float) -> int:
    import math
    if z <= 0.0:
        raise RuntimeError("requires violated")
    return 1 if math.isfinite(z) else 0
"""
    res = find_check(
        analyze_source(src, config=AnalyzerConfig(allow_exec=True)),
        "percentile_complexity",
        function="exec_with_requires",
    )
    assert res.outcome is Outcome.VERIFIED
    assert res.proof_basis is ProofBasis.STATISTICAL_SPRT
    assert res.details["backend"] == "direct_exec"

    fallback_src = """
from guarantees import percentile_complexity, input_dist, Normal, O

@input_dist(z=Normal(0.0, 1.0))
@percentile_complexity(0.90, O("1"), delta=0.05, seed=1)
def mid_run_exec_fallback(z: float) -> int:
    if z > 1.0:
        import math
        return 1 if math.isfinite(z) else 0
    return 1
"""
    fb_res = find_check(
        analyze_source(fallback_src, config=AnalyzerConfig(allow_exec=True)),
        "percentile_complexity",
        function="mid_run_exec_fallback",
    )
    assert fb_res.outcome is Outcome.VERIFIED
    assert fb_res.proof_basis is ProofBasis.STATISTICAL_SPRT
    assert fb_res.details["backend"] == "direct_exec"
    assert fb_res.details["samples"] == 81

    empty_src = """
from guarantees import percentile_complexity, input_dist, requires, Normal, O

@input_dist(z=Normal(0.0, 1.0))
@requires(lambda z: z > 100.0)
@percentile_complexity(0.90, O("1"), max_samples=20, seed=1)
def zero_valid_samples(z: float) -> int:
    return 1
"""
    empty_res = find_check(analyze_source(empty_src), "percentile_complexity", function="zero_valid_samples")
    assert empty_res.outcome is Outcome.INCONCLUSIVE
    assert empty_res.proof_basis is ProofBasis.UNPROVEN_SUBSET
    assert empty_res.reason_code is ReasonCode.SPRT_UNDECIDED
    assert "indifference zone" not in empty_res.message.lower()


@pytest.mark.parametrize(
    "expr",
    [
        "1 << 10**8",
        "pow(2, 10**8)",
        "'a' * 10**9",
        "[0] * 10**9",
    ],
)
def test_ir_interpreter_oom_dos_guards(expr: str) -> None:
    src = f"""
def dos() -> object:
    return {expr}
"""
    mod = parse_source(src)
    fn = mod.functions[0]
    cg = CallGraph.build([mod])
    stubs = StubRegistry.load()
    with pytest.raises(StepLimitExceededError):
        run_safe_sample(fn, mod, {}, {}, cg, stubs, max_steps=1000)


def test_ir_interpreter_deep_copies_nested_sample_inputs() -> None:
    src = """
def mutate_nested(mat: list[list[int]]) -> int:
    mat[0][0] = 99
    return mat[0][0]
"""
    mod = parse_source(src)
    fn = mod.functions[0]
    cg = CallGraph.build([mod])
    stubs = StubRegistry.load()
    original = [[1, 2]]
    trace = run_safe_sample(fn, mod, {"mat": original}, {"mat": "n"}, cg, stubs, max_steps=1000)
    assert trace.result == 99
    assert original == [[1, 2]]


def test_all_proof_basis_values_are_producible_and_reason_codes_are_referenced() -> None:
    """Every ProofBasis member is produced end-to-end, and every ReasonCode exists in analyzer source."""
    produced: set[ProofBasis] = set()

    produced.add(
        find_check(
            analyze_source("from guarantees import ensures\n@ensures(lambda x, result: result == x)\ndef f(x: int) -> int:\n    return x\n"),
            "ensures",
        ).proof_basis
    )
    produced.add(
        find_check(
            analyze_source("from guarantees import pure\n@pure\ndef f(x: int) -> int:\n    return x\n"),
            "pure",
        ).proof_basis
    )
    produced.add(
        find_check(
            analyze_source(
                "from guarantees import percentile_complexity, input_dist, DiscreteUniform, O\n"
                "@input_dist(x=DiscreteUniform(0, 1))\n@percentile_complexity(0.9, O('1'))\n"
                "def f(x: int) -> int:\n    return x\n"
            ),
            "percentile_complexity",
        ).proof_basis
    )
    produced.add(
        find_check(
            analyze_source(
                "from guarantees import percentile_complexity, input_dist, Normal, O\n"
                "@input_dist(z=Normal(0.0, 1.0))\n@percentile_complexity(0.9, O('1'), delta=0.05, seed=1)\n"
                "def f(z: float) -> int:\n    return 1\n"
            ),
            "percentile_complexity",
        ).proof_basis
    )
    produced.add(
        find_check(
            analyze_source("from guarantees import no_raise\n@no_raise\ndef f(x: int) -> int:\n    return 1 // x\n"),
            "no_raise",
        ).proof_basis
    )
    produced.add(
        find_check(
            analyze_source("from guarantees import pure\n@pure\ndef f(x: int) -> int:\n    print(x)\n    return x\n"),
            "pure",
        ).proof_basis
    )
    produced.add(
        find_check(
            analyze_source(
                "from guarantees import percentile_complexity, input_dist, Normal, DiscreteUniform, O\n"
                "@input_dist(z=Normal(0.0, 1.0), n=DiscreteUniform(4, 4))\n"
                "@percentile_complexity(0.95, O('1'), delta=0.05, seed=7)\n"
                "def f(z: float, n: int) -> int:\n    s = 0\n    for i in range(n):\n        s += i\n    return s\n"
            ),
            "percentile_complexity",
        ).proof_basis
    )
    produced.add(
        find_check(
            analyze_source("from guarantees import pure\n@pure\ndef f(x: int) -> int:\n    return eval('x')\n"),
            "pure",
        ).proof_basis
    )
    produced.add(
        find_check(
            analyze_source("import os\nfrom guarantees import pure\n@pure\ndef f() -> str:\n    return os.getcwd()\n"),
            "pure",
        ).proof_basis
    )
    produced.add(
        find_check(
            analyze_source("from guarantees import terminates\n@terminates\ndef f(n: int) -> int:\n    while n > 0:\n        n -= 1\n    return n\n"),
            "terminates",
        ).proof_basis
    )

    with patch.object(smt_expr, "require_z3", side_effect=MissingBackendError("z3 unavailable")):
        produced.add(
            find_check(
                analyze_source("from guarantees import no_raise\n@no_raise\ndef f(x: int) -> int:\n    return x\n"),
                "no_raise",
            ).proof_basis
        )

    z3 = smt_expr.require_z3()

    class _FakeSolver:
        def __init__(self, reason: str) -> None:
            self._reason = reason

        def set(self, *_args: object, **_kwargs: object) -> None:
            pass

        def add(self, *_args: object, **_kwargs: object) -> None:
            pass

        def push(self) -> None:
            pass

        def pop(self) -> None:
            pass

        def check(self, *_args: object, **_kwargs: object) -> object:
            return z3.unknown

        def reason_unknown(self) -> str:
            return self._reason

    with patch("guarantees.analyzer.backends.smt_single.make_solver", return_value=_FakeSolver("incomplete")):
        produced.add(
            find_check(
                analyze_source("from guarantees import ensures\n@ensures(lambda x, result: result == x)\ndef f(x: int) -> int:\n    return x\n"),
                "ensures",
            ).proof_basis
        )

    with patch("guarantees.analyzer.backends.smt_single.make_solver", return_value=_FakeSolver("timeout")):
        produced.add(
            find_check(
                analyze_source("from guarantees import ensures\n@ensures(lambda x, result: result == x)\ndef f(x: int) -> int:\n    return x\n"),
                "ensures",
            ).proof_basis
        )

    assert len(ProofBasis) == 13
    assert produced == set(ProofBasis)

    src_root = pathlib.Path("src/guarantees/analyzer")
    referenced_codes: set[str] = set()
    for py_file in src_root.rglob("*.py"):
        if py_file.name == "results.py":
            continue
        text = py_file.read_text(encoding="utf-8")
        referenced_codes.update(re.findall(r"ReasonCode\.([A-Z_]+)", text))
    declared_codes = {rc.name for rc in ReasonCode}
    assert referenced_codes == declared_codes


@pytest.mark.parametrize("n", [0, 1, 5, 6, 85, 86, 171, 21_846])
def test_dict_table_bytes_upper_bounds_cpython_64bit_dict_copy(n: int) -> None:
    from guarantees.analyzer.cost_model import DEFAULT_MEMORY_MODEL

    predicted = DEFAULT_MEMORY_MODEL.dict_table_bytes(n)
    if platform.python_implementation() == "CPython" and struct.calcsize("P") == 8:
        actual = sys.getsizeof({i: i for i in range(n)}.copy())
        assert predicted >= actual
        if n > 0:
            assert predicted == actual


@pytest.mark.parametrize(
    "n",
    [0, 1, 5, 6, 86, 171, 21_846, 174_763, 1_431_655_766],
)
def test_dict_linear_memory_bound_dominates_exact_table_across_index_widths(n: int) -> None:
    from guarantees.analyzer.cost_model import DEFAULT_MEMORY_MODEL

    linear = DEFAULT_MEMORY_MODEL.dict_header_bytes + DEFAULT_MEMORY_MODEL.dict_entry_bytes * n
    assert linear >= DEFAULT_MEMORY_MODEL.dict_table_bytes(n)


@pytest.mark.parametrize(
    ("budget", "expected_outcome", "expected_reason"),
    [
        (4500, Outcome.INCONCLUSIVE, ReasonCode.MEMORY_UNPROVEN),
        (5000, Outcome.VERIFIED, None),
    ],
    ids=["tight_budget_below_resize_table", "sufficient_budget_verifies"],
)
def test_dict_copy_memory_check_accounts_for_table_resize_at_86_entries(
    budget: int, expected_outcome: Outcome, expected_reason: ReasonCode | None
) -> None:
    src = f"""
from guarantees import max_memory, requires

@requires(lambda d: len(d) == 86)
@max_memory(bytes={budget})
def clone_dict(d: dict[int, int]) -> dict[int, int]:
    return dict(d)
"""
    res = find_check(analyze_source(src), "max_memory", function="clone_dict")
    assert res.outcome is expected_outcome
    assert res.reason_code is expected_reason


def test_dict_copy_symbolic_large_table_rejects_48b_per_entry_budget() -> None:
    # At n = 174_763, 4-byte dk_indices push CPython dict(d) to 10_485_848 B (~60 B/entry).
    src_tight = """
from guarantees import max_memory, requires

@requires(lambda d: len(d) <= 174763)
@max_memory(bytes=9000000)
def clone_large(d: dict[int, int]) -> dict[int, int]:
    return dict(d)
"""
    res = find_check(analyze_source(src_tight), "max_memory", function="clone_large")
    assert res.outcome is Outcome.INCONCLUSIVE
    assert res.reason_code is ReasonCode.MEMORY_UNPROVEN

    src_ok = """
from guarantees import max_memory, requires

@requires(lambda d: len(d) <= 174763)
@max_memory(bytes=11000000)
def clone_large_ok(d: dict[int, int]) -> dict[int, int]:
    return dict(d)
"""
    assert find_check(analyze_source(src_ok), "max_memory", function="clone_large_ok").outcome is Outcome.VERIFIED


@pytest.mark.parametrize(
    ("src", "expected_outcome", "expected_reason"),
    [
        (
            """
from guarantees import max_memory, requires

@requires(lambda d: len(d) == 85)
@max_memory(bytes=4500)
def f(d: dict[int, int]) -> dict[int, int]:
    return d.copy()
""",
            Outcome.INCONCLUSIVE,
            ReasonCode.MEMORY_UNPROVEN,
        ),
        (
            """
from guarantees import max_memory

@max_memory(bytes=lambda d: 512 + 128 * len(d))
def f(d: dict[int, int]) -> dict[int, int]:
    return d.copy()
""",
            Outcome.INCONCLUSIVE,
            ReasonCode.MEMORY_UNPROVEN,
        ),
        (
            """
from guarantees import max_memory, requires

@requires(lambda d: len(d) == 85)
@max_memory(bytes=4500)
def f(d: dict[int, int]) -> dict[int, int]:
    return d | {}
""",
            Outcome.INCONCLUSIVE,
            ReasonCode.MEMORY_UNPROVEN,
        ),
        (
            """
from guarantees import max_memory

@max_memory(bytes=12000)
def f() -> dict[int, int]:
    d = {i: 0 for i in range(86)}
    del d[85]
    return d.copy()
""",
            Outcome.INCONCLUSIVE,
            ReasonCode.MEMORY_UNPROVEN,
        ),
        (
            """
from guarantees import max_memory

@max_memory(bytes=12000)
def f() -> dict[int, int]:
    d = {i: 0 for i in range(86)}
    d.popitem()
    return d.copy()
""",
            Outcome.INCONCLUSIVE,
            ReasonCode.MEMORY_UNPROVEN,
        ),
        (
            """
from guarantees import max_memory

@max_memory(bytes=12000)
def f() -> dict[int, int]:
    d = {i: 0 for i in range(86)}
    alias = d
    del alias[85]
    return d.copy()
""",
            Outcome.INCONCLUSIVE,
            ReasonCode.MEMORY_UNPROVEN,
        ),
        (
            """
from guarantees import max_memory, requires

@requires(lambda d: len(d) == 0)
@max_memory(bytes=256)
def f(d: dict[int, int]) -> dict[int, int]:
    return d.copy()
""",
            Outcome.VERIFIED,
            None,
        ),
        (
            """
from guarantees import max_memory, requires

@requires(lambda d: len(d) == 85)
@max_memory(bytes=4700)
def f(d: dict[int, int]) -> dict[int, int]:
    return {} | d
""",
            Outcome.VERIFIED,
            None,
        ),
        (
            """
from guarantees import max_memory

@max_memory(bytes=16000)
def f() -> dict[int, int]:
    d = {i: 0 for i in range(86)}
    return d.copy()
""",
            Outcome.VERIFIED,
            None,
        ),
    ],
    ids=[
        "param_copy_85_retained_cap",
        "param_copy_linear_formula_popitem_unsafe",
        "param_bitor_left_retained_cap",
        "local_del_invalidates_compact_copy",
        "local_popitem_invalidates_compact_copy",
        "local_alias_del_invalidates_compact_copy",
        "empty_param_copy_verified",
        "empty_left_bitor_compact_verified",
        "fresh_local_unmutated_copy_verified",
    ],
)
def test_dict_copy_and_merge_account_for_retained_table_capacity(
    src: str, expected_outcome: Outcome, expected_reason: ReasonCode | None
) -> None:
    res = find_check(analyze_source(src), "max_memory", function="f")
    assert res.outcome is expected_outcome
    assert res.reason_code is expected_reason
    if expected_outcome is Outcome.INCONCLUSIVE and "del " not in src:
        assert any("dict(d)" in h.suggestion for h in res.hints)


@pytest.mark.parametrize(
    ("body", "check_terminates"),
    [
        ("_ = lambda: f(x)\n    return x", True),
        ("lambda: f(x)\n    return x", True),
        ("return lambda: f(x)", False),
        ("cb = lambda: f(x)\n    return cb", False),
        ("g = (f(i) for i in range(x))\n    return x", True),
    ],
    ids=[
        "discarded_lambda_assignment",
        "bare_lambda_expr",
        "returned_lambda",
        "returned_lambda_local",
        "unconsumed_generator_expr",
    ],
)
def test_callgraph_keeps_unactivated_deferred_self_calls_non_recursive(
    body: str, check_terminates: bool
) -> None:
    ret_ann = "int" if check_terminates else "object"
    src = f"""
from guarantees import terminates

@terminates
def f(x: int) -> {ret_ann}:
    {body}
"""
    mod = parse_source(src)
    cg = CallGraph.build([mod])
    key = cg.key_for_function(mod.functions[0])
    assert cg.is_recursive(key) is False
    assert any(s.callee_key == key and s.is_deferred for s in cg.deferred_call_sites(key))
    assert all(s.callee_key != key for s in cg.call_sites(key))
    assert any(
        s.callee_key == key and s.is_deferred
        for s in cg.call_sites(key, include_deferred=True)
    )
    if check_terminates:
        res = find_check(analyze_source(src), "terminates", function="f")
        assert res.outcome is Outcome.VERIFIED


@pytest.mark.parametrize(
    "body",
    [
        "return (lambda: f(x))()",
        "cb = lambda: f(x)\n    return cb()",
        "a = lambda: f(x)\n    b = a\n    return b()",
        "inner = lambda: f(x)\n    outer = lambda: inner()\n    return outer()",
        "cb = lambda: f(x)\n    def inner() -> int:\n        return cb()\n    return inner()",
        "cb = lambda fn: f(x)\n    @cb\n    def inner() -> int:\n        return 0\n    return x",
        "xs = [x]\n    return len(sorted(xs, key=lambda y: f(y)))",
        "return len(list(f(i) for i in range(x)))",
        "g = (f(i) for i in range(x))\n    return sum(g)",
        "for y in (f(i) for i in range(x)):\n        return y\n    return x",
        "return 1 if x in (f(i) for i in range(x)) else 0",
        "_ = lambda y=f(x): y\n    return x",
        "g = (i for i in f(x))\n    return x",
    ],
    ids=[
        "immediate_lambda_call",
        "local_lambda_call",
        "aliased_lambda_call",
        "nested_activated_lambda",
        "closure_captured_lambda",
        "decorator_activated_lambda",
        "callback_passed_to_sorted",
        "generator_passed_to_list",
        "generator_local_passed_to_sum",
        "generator_in_for_loop",
        "generator_in_membership_test",
        "eager_lambda_default_arg",
        "eager_generator_outer_iterable",
    ],
)
def test_callgraph_marks_activated_and_eager_deferred_parts_recursive(body: str) -> None:
    src = f"""
def f(x: int) -> int:
    {body}
"""
    mod = parse_source(src)
    cg = CallGraph.build([mod])
    fn = next(fn for fn in mod.functions if fn.qualname == "f")
    key = cg.key_for_function(fn)
    assert cg.is_recursive(key) is True
    assert any(s.callee_key == key and not s.is_deferred for s in cg.call_sites(key))


def test_effects_scc_ordering_independent_of_deferred_helper_name() -> None:
    def _run(helper_name: str) -> Outcome:
        src = f"""
from guarantees import pure

@pure
def m_caller(n: int) -> int:
    g = ({helper_name}(i) for i in range(n))
    return n

def {helper_name}(x: int) -> int:
    print(x)
    return x
"""
        return find_check(analyze_source(src), "pure", function="m_caller").outcome

    assert _run("_a_impure") is _run("_z_impure")


@pytest.mark.parametrize(
    "src",
    [
        """
from guarantees import complexity, O

@complexity(O("n"))
def f(n: int) -> list[int]:
    return sum(([i] for i in range(n)), [])
""",
        """
from guarantees import complexity, O

@complexity(O("n"))
def f(matrix: list[list[int]]) -> list[int]:
    return sum(matrix, [])
""",
        """
from guarantees import complexity, O

@complexity(O("n"))
def f(matrix: list[list[int]]) -> list[int]:
    return sum(matrix, start=[])
""",
        """
from guarantees import complexity, O

@complexity(O("n"))
def f(rows: list[tuple[int, ...]]) -> tuple[int, ...]:
    return sum(rows, ())
""",
        """
from guarantees import complexity, O

@complexity(O("n"))
def f(xs: list[int], acc: object) -> object:
    return sum(xs, acc)
""",
        """
from guarantees import complexity, O

@complexity(O("n"))
def f(xs: list[object]) -> object:
    return sum(xs)
""",
        """
from guarantees import complexity, O

@complexity(O("n"))
def f(matrix: list[list[int]]) -> object:
    return sum(matrix)
""",
    ],
    ids=[
        "generator_list_concat",
        "matrix_positional_list_start",
        "matrix_keyword_list_start",
        "tuple_concat",
        "unknown_start_type",
        "unknown_element_type",
        "nested_list_element_type",
    ],
)
def test_sum_complexity_rejects_sequence_and_non_numeric_sums(src: str) -> None:
    res = find_check(analyze_source(src), "complexity", function="f")
    assert res.outcome is Outcome.INCONCLUSIVE
    assert res.reason_code is ReasonCode.COMPLEXITY_UNPROVEN


@pytest.mark.parametrize(
    "src",
    [
        """
from guarantees import complexity, O

@complexity(O("n"))
def f(xs: list[int]) -> int:
    return sum(xs)
""",
        """
from guarantees import complexity, O

@complexity(O("n"))
def f(xs: list[int]) -> int:
    return sum(xs, 0)
""",
        """
from guarantees import complexity, O

@complexity(O("n"))
def f(xs: list[int], base: float) -> float:
    return sum(xs, start=base)
""",
        """
from guarantees import complexity, O

@complexity(O("n"))
def f(n: int) -> int:
    return sum(range(n))
""",
        """
from guarantees import complexity, O

@complexity(O("n"))
def f(n: int) -> int:
    return sum(i * i for i in range(n))
""",
        """
from guarantees import complexity, O

@complexity(O("n"))
def f(xs: list[int]) -> int:
    return sum(x + 1 for x in xs)
""",
        """
from guarantees import complexity, O

@complexity(O("n"))
def f(data: bytes) -> int:
    return sum(data)
""",
    ],
    ids=[
        "list_int",
        "list_int_positional_zero",
        "list_int_keyword_float_start",
        "range_n",
        "genexpr_range_int",
        "genexpr_list_int",
        "bytes_param",
    ],
)
def test_sum_complexity_verifies_linear_for_numeric_summands(src: str) -> None:
    res = find_check(analyze_source(src), "complexity", function="f")
    assert res.outcome is Outcome.VERIFIED
    assert res.reason_code is None


def test_sum_lowering_marks_sequence_sum_tick_unknown_and_numeric_linear() -> None:
    from guarantees.analyzer.ir import GhostTick

    bad_mod = parse_source("def f(matrix: list[list[int]]) -> list[int]:\n    return sum(matrix, [])\n")
    bad_cfg = lower_to_ssa(bad_mod.functions[0], bad_mod)
    bad_ticks = [
        ins
        for bb in bad_cfg.blocks.values()
        for ins in bb.instrs
        if isinstance(ins, GhostTick) and ins.canonical_callee == "builtins.sum"
    ]
    assert len(bad_ticks) == 1
    assert bad_ticks[0].is_unknown is True

    ok_mod = parse_source("def f(xs: list[int]) -> int:\n    return sum(xs, 0)\n")
    ok_cfg = lower_to_ssa(ok_mod.functions[0], ok_mod)
    ok_ticks = [
        ins
        for bb in ok_cfg.blocks.values()
        for ins in bb.instrs
        if isinstance(ins, GhostTick) and ins.canonical_callee == "builtins.sum"
    ]
    assert len(ok_ticks) == 1
    assert ok_ticks[0].is_unknown is False
    assert ok_ticks[0].cost_expr == "n"


def test_percentile_complexity_rejects_sequence_sum_linear_bound() -> None:
    src = """
from guarantees import DiscreteUniform, O, input_dist, percentile_complexity

@input_dist(n=DiscreteUniform(1, 5))
@percentile_complexity(0.9, O("n"))
def f(n: int) -> list[int]:
    return sum(([i] for i in range(n)), [])
"""
    res = find_check(analyze_source(src), "percentile_complexity", function="f")
    assert res.outcome is not Outcome.VERIFIED


def test_json_loads_cls_hook_blocks_complexity_and_termination() -> None:
    src_custom = """
import json
from guarantees import O, complexity, terminates

class CustomDecoder(json.JSONDecoder):
    pass

@terminates
@complexity(O("n"))
def f(s: str) -> object:
    return json.loads(s, cls=CustomDecoder)
"""
    rep = analyze_source(src_custom)
    assert find_check(rep, "complexity", function="f").outcome is Outcome.INCONCLUSIVE
    assert find_check(rep, "complexity", function="f").reason_code is ReasonCode.COMPLEXITY_UNPROVEN
    assert find_check(rep, "terminates", function="f").outcome is Outcome.INCONCLUSIVE
    assert find_check(rep, "terminates", function="f").reason_code is ReasonCode.MISSING_CALLEE_SPEC

    src_none = """
import json
from guarantees import O, complexity, terminates

@terminates
@complexity(O("n"))
def f(s: str) -> object:
    return json.loads(s, cls=None)
"""
    rep_none = analyze_source(src_none)
    assert find_check(rep_none, "complexity", function="f").outcome is Outcome.VERIFIED
    assert find_check(rep_none, "terminates", function="f").outcome is Outcome.VERIFIED


@pytest.mark.parametrize(
    ("method", "bound", "expected_outcome"),
    [
        ("update", "1", Outcome.INCONCLUSIVE),
        ("update", "n", Outcome.VERIFIED),
        ("difference_update", "1", Outcome.INCONCLUSIVE),
        ("difference_update", "n", Outcome.VERIFIED),
        ("intersection_update", "1", Outcome.INCONCLUSIVE),
        ("intersection_update", "n", Outcome.VERIFIED),
    ],
    ids=[
        "update_multi_not_O1",
        "update_multi_On",
        "difference_update_multi_not_O1",
        "difference_update_multi_On",
        "intersection_update_multi_not_O1",
        "intersection_update_multi_On",
    ],
)
def test_set_multi_iterable_methods_account_for_all_arguments(
    method: str, bound: str, expected_outcome: Outcome
) -> None:
    src = f"""
from guarantees import O, complexity

@complexity(O("{bound}"))
def f(xs: list[int]) -> set[int]:
    s = {{1}}
    s.{method}((), xs)
    return s
"""
    res = find_check(analyze_source(src), "complexity", function="f")
    assert res.outcome is expected_outcome


def test_set_multi_iterable_update_memory_and_lowering_cover_later_args() -> None:
    from guarantees.analyzer.ir import GhostAlloc, GhostTick

    src = """
from guarantees import max_memory

@max_memory(bytes=512)
def f(xs: list[int]) -> set[int]:
    s = {1}
    s.update((), xs)
    return s
"""
    res = find_check(analyze_source(src), "max_memory", function="f")
    assert res.outcome is Outcome.INCONCLUSIVE
    assert res.reason_code is ReasonCode.MEMORY_UNPROVEN

    mod = parse_source(src)
    cfg = lower_to_ssa(mod.functions[0], mod)
    ticks = [
        ins
        for bb in cfg.blocks.values()
        for ins in bb.instrs
        if isinstance(ins, GhostTick) and ins.canonical_callee == "set.update"
    ]
    allocs = [
        ins
        for bb in cfg.blocks.values()
        for ins in bb.instrs
        if isinstance(ins, GhostAlloc) and ins.kind == "set_update"
    ]
    assert len(ticks) == 3
    assert len(allocs) == 2


@pytest.mark.parametrize(
    ("src", "expected_outcome"),
    [
        (
            """
from guarantees import O, complexity

@complexity(O("1"))
def f(chars: str) -> str:
    return "x".strip(chars)
""",
            Outcome.INCONCLUSIVE,
        ),
        (
            """
from guarantees import O, complexity

@complexity(O("1"))
def f(chars: str) -> str:
    return "x".lstrip(chars)
""",
            Outcome.INCONCLUSIVE,
        ),
        (
            """
from guarantees import O, complexity

@complexity(O("1"))
def f(chars: str) -> str:
    return "x".rstrip(chars)
""",
            Outcome.INCONCLUSIVE,
        ),
        (
            """
from guarantees import O, complexity

@complexity(O("n"))
def f(chars: str) -> str:
    return "x".strip(chars)
""",
            Outcome.VERIFIED,
        ),
        (
            """
from guarantees import O, complexity

@complexity(O("s"))
def f(s: str, chars: str) -> str:
    return s.strip(chars)
""",
            Outcome.INCONCLUSIVE,
        ),
        (
            """
from guarantees import O, complexity

@complexity(O("s * chars"))
def f(s: str, chars: str) -> str:
    return s.strip(chars)
""",
            Outcome.VERIFIED,
        ),
        (
            """
from guarantees import O, complexity

@complexity(O("n"))
def f(s: str) -> str:
    return s.strip()
""",
            Outcome.VERIFIED,
        ),
        (
            """
from guarantees import O, complexity

@complexity(O("n"))
def f(s: str) -> str:
    return s.strip(None)
""",
            Outcome.VERIFIED,
        ),
        (
            """
from guarantees import O, complexity

@complexity(O("n"))
def f(s: str) -> str:
    return s.strip("abc")
""",
            Outcome.VERIFIED,
        ),
        (
            """
from guarantees import O, complexity

@complexity(O("1"))
def f(prefixes: tuple[str, ...]) -> bool:
    return "x".startswith(prefixes)
""",
            Outcome.INCONCLUSIVE,
        ),
        (
            """
from guarantees import O, complexity

@complexity(O("n"))
def f(prefixes: tuple[str, ...]) -> bool:
    return "x".startswith(prefixes)
""",
            Outcome.VERIFIED,
        ),
    ],
    ids=[
        "strip_chars_not_O1",
        "lstrip_chars_not_O1",
        "rstrip_chars_not_O1",
        "const_recv_strip_chars_On",
        "strip_s_chars_not_Os",
        "strip_s_chars_Os_times_chars",
        "strip_no_arg_On",
        "strip_none_On",
        "strip_const_chars_On",
        "startswith_tuple_not_O1",
        "startswith_tuple_On",
    ],
)
def test_str_strip_and_startswith_account_for_argument_size(
    src: str, expected_outcome: Outcome
) -> None:
    res = find_check(analyze_source(src), "complexity", function="f")
    assert res.outcome is expected_outcome


@pytest.mark.parametrize(
    ("src", "expected_outcome"),
    [
        (
            """
from guarantees import O, complexity

@complexity(O("1"))
def f(arr: list[int], x: int) -> None:
    arr.append(x)
""",
            Outcome.INCONCLUSIVE,
        ),
        (
            """
from guarantees import O, complexity

@complexity(O("n"))
def f(arr: list[int], x: int) -> None:
    arr.append(x)
""",
            Outcome.VERIFIED,
        ),
        (
            """
from guarantees import O, complexity

@complexity(O("1"))
def f(arr: list[int], x: int) -> None:
    arr.extend([x])
""",
            Outcome.INCONCLUSIVE,
        ),
        (
            """
from guarantees import O, complexity

@complexity(O("n"))
def f(arr: list[int], x: int) -> None:
    arr.extend([x])
""",
            Outcome.VERIFIED,
        ),
        (
            """
from guarantees import O, complexity

@complexity(O("1"))
def f(s: set[int], x: int) -> None:
    s.add(x)
""",
            Outcome.INCONCLUSIVE,
        ),
        (
            """
from guarantees import O, complexity

@complexity(O("n"))
def f(s: set[int], x: int) -> None:
    s.add(x)
""",
            Outcome.VERIFIED,
        ),
        (
            """
from guarantees import O, complexity

@complexity(O("1"))
def f(d: dict[int, int], k: int) -> int:
    return d.setdefault(k, 0)
""",
            Outcome.INCONCLUSIVE,
        ),
        (
            """
from guarantees import O, complexity

@complexity(O("n"))
def f(d: dict[int, int], k: int) -> int:
    return d.setdefault(k, 0)
""",
            Outcome.VERIFIED,
        ),
        (
            """
from guarantees import O, complexity

@complexity(O("1"))
def f(d: dict[str, int]) -> None:
    d.update(a=1)
""",
            Outcome.INCONCLUSIVE,
        ),
        (
            """
from guarantees import O, complexity

@complexity(O("n"))
def f(d: dict[str, int]) -> None:
    d.update(a=1)
""",
            Outcome.VERIFIED,
        ),
    ],
    ids=[
        "list_append_not_worst_case_O1",
        "list_append_worst_case_On",
        "list_extend_const_not_worst_case_O1",
        "list_extend_const_worst_case_On",
        "set_add_not_worst_case_O1",
        "set_add_worst_case_On",
        "dict_setdefault_not_worst_case_O1",
        "dict_setdefault_worst_case_On",
        "dict_update_kw_not_worst_case_O1",
        "dict_update_kw_worst_case_On",
    ],
)
def test_container_resizing_insertions_charge_worst_case_self_cost(
    src: str, expected_outcome: Outcome
) -> None:
    res = find_check(analyze_source(src), "complexity", function="f")
    assert res.outcome is expected_outcome


def test_list_append_stub_declares_linear_worst_case_complexity() -> None:
    from guarantees.complexity import O
    from guarantees.specs import GuaranteeKind

    entry = StubRegistry.load().lookup("list.append")
    assert entry is not None
    specs = entry.get(GuaranteeKind.COMPLEXITY)
    assert any(s.complexity_bound == O("n") for s in specs)


@pytest.mark.parametrize(
    ("src", "expected_outcome"),
    [
        (
            """
import json
from guarantees import O, complexity

@complexity(O("1"))
def f(payload: str) -> object:
    return json.loads(s=payload)
""",
            Outcome.INCONCLUSIVE,
        ),
        (
            """
import json
from guarantees import O, complexity

@complexity(O("n"))
def f(payload: str) -> object:
    return json.loads(s=payload)
""",
            Outcome.VERIFIED,
        ),
        (
            """
import json
from guarantees import O, complexity

@complexity(O("n"))
def f(payload: str) -> object:
    return json.loads(s=payload, cls=None)
""",
            Outcome.VERIFIED,
        ),
        (
            """
import html
from guarantees import O, complexity

@complexity(O("1"))
def f(payload: str) -> str:
    return html.escape(s=payload)
""",
            Outcome.INCONCLUSIVE,
        ),
        (
            """
import html
from guarantees import O, complexity

@complexity(O("n"))
def f(payload: str) -> str:
    return html.escape(s=payload, quote=False)
""",
            Outcome.VERIFIED,
        ),
        (
            """
import html
from guarantees import O, complexity

@complexity(O("1"))
def f(payload: str) -> str:
    return html.unescape(s=payload)
""",
            Outcome.INCONCLUSIVE,
        ),
        (
            """
import html
from guarantees import O, complexity

@complexity(O("n"))
def f(payload: str) -> str:
    return html.unescape(s=payload)
""",
            Outcome.VERIFIED,
        ),
        (
            """
import shlex
from guarantees import O, complexity

@complexity(O("1"))
def f(payload: str) -> str:
    return shlex.quote(s=payload)
""",
            Outcome.INCONCLUSIVE,
        ),
        (
            """
import shlex
from guarantees import O, complexity

@complexity(O("n"))
def f(payload: str) -> str:
    return shlex.quote(s=payload)
""",
            Outcome.VERIFIED,
        ),
        (
            """
import re
from guarantees import O, complexity

@complexity(O("1"))
def f(payload: str) -> str:
    return re.escape(pattern=payload)
""",
            Outcome.INCONCLUSIVE,
        ),
        (
            """
import re
from guarantees import O, complexity

@complexity(O("n"))
def f(payload: str) -> str:
    return re.escape(pattern=payload)
""",
            Outcome.VERIFIED,
        ),
        (
            """
import random
from guarantees import O, complexity

@complexity(O("1"))
def f(xs: list[int]) -> None:
    random.shuffle(x=xs)
""",
            Outcome.INCONCLUSIVE,
        ),
        (
            """
import random
from guarantees import O, complexity

@complexity(O("n"))
def f(xs: list[int]) -> None:
    random.shuffle(x=xs)
""",
            Outcome.VERIFIED,
        ),
        (
            """
from guarantees import O, complexity

@complexity(O("1"))
def f(payload: str) -> str:
    return str(object=payload)
""",
            Outcome.INCONCLUSIVE,
        ),
        (
            """
from guarantees import O, complexity

@complexity(O("n^2"))
def f(payload: str) -> str:
    return str(object=payload)
""",
            Outcome.VERIFIED,
        ),
        (
            """
import json
from guarantees import O, complexity

@complexity(O("n"))
def f(payload: str) -> object:
    return json.loads(cls=None)
""",
            Outcome.INCONCLUSIVE,
        ),
        (
            """
import json
from guarantees import O, complexity

@complexity(O("n"))
def f(payload: str) -> object:
    return json.loads(payload, s=payload)
""",
            Outcome.INCONCLUSIVE,
        ),
        (
            """
from guarantees import O, complexity

@complexity(O("1"))
def f() -> str:
    return str(encoding="utf-8")
""",
            Outcome.INCONCLUSIVE,
        ),
        (
            """
from guarantees import O, complexity

@complexity(O("1"))
def f(xs: list[int]) -> int:
    return xs.pop(index=0)
""",
            Outcome.INCONCLUSIVE,
        ),
        (
            """
from guarantees import O, complexity

@complexity(O("1"))
def f() -> tuple[str, list[int], dict[str, int]]:
    return (str(), list(), dict(a=1, b=2))
""",
            Outcome.VERIFIED,
        ),
        (
            """
from guarantees import O, complexity

@complexity(O("1"))
def f(d: dict[str, int]) -> dict[str, int]:
    return dict(**d)
""",
            Outcome.INCONCLUSIVE,
        ),
    ],
    ids=[
        "json_loads_kw_not_O1",
        "json_loads_kw_On",
        "json_loads_kw_cls_none_On",
        "html_escape_kw_not_O1",
        "html_escape_kw_quote_false_On",
        "html_unescape_kw_not_O1",
        "html_unescape_kw_On",
        "shlex_quote_kw_not_O1",
        "shlex_quote_kw_On",
        "re_escape_kw_not_O1",
        "re_escape_kw_On",
        "random_shuffle_kw_not_O1",
        "random_shuffle_kw_On",
        "str_object_kw_not_O1",
        "str_object_kw_On2",
        "json_loads_missing_s_inconclusive",
        "json_loads_duplicate_s_inconclusive",
        "str_encoding_without_object_inconclusive",
        "list_pop_kw_inconclusive",
        "zero_arg_ctors_and_dict_literal_kwargs_O1",
        "dict_kw_unpack_inconclusive",
    ],
)
def test_keyword_argument_primitives_infer_operand_complexity(
    src: str, expected_outcome: Outcome
) -> None:
    res = find_check(analyze_source(src), "complexity", function="f")
    assert res.outcome is expected_outcome


@pytest.mark.parametrize(
    ("src", "expected_cost", "expected_size_id", "expected_unknown"),
    [
        (
            "import json\ndef f(payload: str) -> object:\n    return json.loads(s=payload)\n",
            "n",
            "payload",
            False,
        ),
        (
            "import html\ndef f(payload: str) -> str:\n    return html.escape(s=payload, quote=False)\n",
            "n",
            "payload",
            False,
        ),
        (
            "def f(payload: str) -> str:\n    return str(object=payload)\n",
            "n^2",
            "payload",
            False,
        ),
        (
            "def f() -> str:\n    return str()\n",
            "1",
            None,
            False,
        ),
        (
            "import json\ndef f() -> object:\n    return json.loads(cls=None)\n",
            "unknown",
            None,
            True,
        ),
        (
            "import json\ndef f(kw: dict[str, str]) -> object:\n    return json.loads(**kw)\n",
            "unknown",
            None,
            True,
        ),
    ],
    ids=[
        "json_loads_kw_size_expr",
        "html_escape_kw_size_expr",
        "str_object_kw_size_expr",
        "str_zero_arg_const",
        "json_loads_missing_s_unknown",
        "json_loads_kw_unpack_unknown",
    ],
)
def test_lowering_ghost_ticks_bind_keyword_operands_and_flag_unresolved(
    src: str,
    expected_cost: str,
    expected_size_id: str | None,
    expected_unknown: bool,
) -> None:
    import ast

    mod = parse_source(src)
    cfg = lower_to_ssa(mod.functions[0], mod)
    ticks = [t for t in cfg.all_ghost_ticks() if t.canonical_callee is not None]
    assert len(ticks) == 1
    tick = ticks[0]
    assert tick.cost_expr == expected_cost
    assert tick.is_unknown is expected_unknown
    if expected_size_id is None:
        assert tick.size_expr is None
    else:
        assert isinstance(tick.size_expr, ast.Name)
        assert tick.size_expr.id == expected_size_id


@pytest.mark.parametrize(
    ("src", "expected_outcome"),
    [
        (
            """
from guarantees import max_memory

@max_memory(bytes=512)
def f(xs: list[int]) -> str:
    return str(object=xs)
""",
            Outcome.INCONCLUSIVE,
        ),
        (
            """
from guarantees import max_memory

@max_memory(bytes=512)
def f(s: str) -> str:
    return str(object=s)
""",
            Outcome.VERIFIED,
        ),
        (
            """
from guarantees import max_memory

@max_memory(bytes=512)
def f(d: dict[str, int], other: dict[str, int]) -> None:
    d.update(**other)
""",
            Outcome.INCONCLUSIVE,
        ),
    ],
    ids=[
        "str_object_kw_dynamic_list_inconclusive",
        "str_object_kw_existing_str_verified",
        "dict_update_kw_unpack_inconclusive",
    ],
)
def test_memory_backend_binds_str_object_keyword_and_rejects_update_kw_unpack(
    src: str, expected_outcome: Outcome
) -> None:
    res = find_check(analyze_source(src), "max_memory", function="f")
    assert res.outcome is expected_outcome


@pytest.mark.parametrize(
    "canonical",
    ["list.count", "list.index", "list.remove"],
    ids=["list_count", "list_index", "list_remove"],
)
def test_list_search_stubs_omit_unconditional_linear_complexity(canonical: str) -> None:
    from guarantees.specs import GuaranteeKind

    entry = StubRegistry.load().lookup(canonical)
    assert entry is not None
    assert entry.get(GuaranteeKind.COMPLEXITY) == ()


@pytest.mark.parametrize(
    ("src", "expected_outcome"),
    [
        (
            """
from guarantees import O, complexity

@complexity(O("n"))
def f(xs: list[int], x: int) -> int:
    return xs.count(x)
""",
            Outcome.VERIFIED,
        ),
        (
            """
from guarantees import O, complexity

@complexity(O("n"))
def f(xs: list[int], x: int) -> int:
    return xs.index(x, 0, 5)
""",
            Outcome.VERIFIED,
        ),
        (
            """
from guarantees import O, complexity

@complexity(O("n"))
def f(xs: list[int], x: int) -> None:
    xs.remove(x)
""",
            Outcome.VERIFIED,
        ),
        (
            """
from guarantees import O, complexity

@complexity(O("n"))
def f(xs: list[int], x: int) -> bool:
    return x in xs
""",
            Outcome.VERIFIED,
        ),
        (
            """
from guarantees import O, complexity

@complexity(O("xs"))
def f(xs: list[int], target: list[list[int]]) -> int:
    return xs.count(target)
""",
            Outcome.VERIFIED,
        ),
        (
            """
from guarantees import O, complexity

@complexity(O("n"))
def f(rows: list[list[int]]) -> int:
    return rows.count([1, 2])
""",
            Outcome.VERIFIED,
        ),
        (
            """
from guarantees import O, complexity

@complexity(O("n"))
def f(rows: list[list[int]]) -> None:
    rows.remove(1)
""",
            Outcome.VERIFIED,
        ),
        (
            """
from guarantees import O, complexity

@complexity(O("n"))
def f(rows: list[str]) -> int:
    return rows.count("ok")
""",
            Outcome.VERIFIED,
        ),
        (
            """
from guarantees import O, complexity

@complexity(O("n"))
def f(text: str) -> bool:
    return "ab" in text
""",
            Outcome.VERIFIED,
        ),
        (
            """
from guarantees import O, complexity

@complexity(O("1"))
def f(c: str) -> bool:
    return c in "aeiou"
""",
            Outcome.VERIFIED,
        ),
        (
            """
from guarantees import O, complexity

@complexity(O("rows"))
def f(rows: list[list[int]], target: list[int]) -> int:
    return rows.count(target)
""",
            Outcome.INCONCLUSIVE,
        ),
        (
            """
from guarantees import O, complexity

@complexity(O("rows * target"))
def f(rows: list[list[int]], target: list[int]) -> int:
    return rows.count(target)
""",
            Outcome.VERIFIED,
        ),
        (
            """
from guarantees import O, complexity

@complexity(O("rows"))
def f(rows: list[list[int]], target: list[int]) -> int:
    return rows.index(target)
""",
            Outcome.INCONCLUSIVE,
        ),
        (
            """
from guarantees import O, complexity

@complexity(O("rows * target"))
def f(rows: list[list[int]], target: list[int]) -> int:
    return rows.index(target)
""",
            Outcome.VERIFIED,
        ),
        (
            """
from guarantees import O, complexity

@complexity(O("rows"))
def f(rows: list[list[int]], target: list[int]) -> None:
    rows.remove(target)
""",
            Outcome.INCONCLUSIVE,
        ),
        (
            """
from guarantees import O, complexity

@complexity(O("rows * target"))
def f(rows: list[list[int]], target: list[int]) -> None:
    rows.remove(target)
""",
            Outcome.VERIFIED,
        ),
        (
            """
from guarantees import O, complexity

@complexity(O("rows"))
def f(rows: list[str], target: str) -> int:
    return rows.count(target)
""",
            Outcome.INCONCLUSIVE,
        ),
        (
            """
from guarantees import O, complexity

@complexity(O("rows * target"))
def f(rows: list[str], target: str) -> int:
    return rows.count(target)
""",
            Outcome.VERIFIED,
        ),
        (
            """
from guarantees import O, complexity

@complexity(O("rows"))
def f(rows: list[list[int]], target: list[int]) -> bool:
    return target in rows
""",
            Outcome.INCONCLUSIVE,
        ),
        (
            """
from guarantees import O, complexity

@complexity(O("rows * target"))
def f(rows: list[list[int]], target: list[int]) -> bool:
    return target in rows
""",
            Outcome.VERIFIED,
        ),
        (
            """
from guarantees import O, complexity

@complexity(O("text"))
def f(sub: str, text: str) -> bool:
    return sub in text
""",
            Outcome.INCONCLUSIVE,
        ),
        (
            """
from guarantees import O, complexity

@complexity(O("sub * text"))
def f(sub: str, text: str) -> bool:
    return sub in text
""",
            Outcome.VERIFIED,
        ),
        (
            """
from guarantees import O, complexity

@complexity(O("rows"))
def f(rows: list[list[int]], n: int) -> int:
    return rows.count([0] * n)
""",
            Outcome.INCONCLUSIVE,
        ),
        (
            """
from guarantees import O, complexity

@complexity(O("rows * n"))
def f(rows: list[list[int]], n: int) -> int:
    return rows.count([0] * n)
""",
            Outcome.VERIFIED,
        ),
        (
            """
from guarantees import O, complexity

@complexity(O("n"))
def f(rows: list[list[int]]) -> int:
    return rows.count(rows[0])
""",
            Outcome.INCONCLUSIVE,
        ),
        (
            """
from guarantees import O, complexity

@complexity(O("n^2"))
def f(rows: list[list[int]]) -> int:
    return rows.count(rows[0])
""",
            Outcome.INCONCLUSIVE,
        ),
        (
            """
from guarantees import O, complexity

@complexity(O("n"))
def f(rows: list[list[int]]) -> int:
    return rows.index(rows[0])
""",
            Outcome.INCONCLUSIVE,
        ),
        (
            """
from guarantees import O, complexity

@complexity(O("n"))
def f(rows: list[list[int]]) -> None:
    rows.remove(rows[0])
""",
            Outcome.INCONCLUSIVE,
        ),
        (
            """
from guarantees import O, complexity

@complexity(O("n"))
def f(rows: list[list[int]]) -> bool:
    return rows[0] in rows
""",
            Outcome.INCONCLUSIVE,
        ),
        (
            """
from guarantees import O, complexity

@complexity(O("rows * target"))
def f(rows: list[list[list[int]]], target: list[list[int]]) -> int:
    return rows.count(target)
""",
            Outcome.INCONCLUSIVE,
        ),
        (
            """
from guarantees import O, complexity

@complexity(O("rows * target"))
def f(rows: list[list[str]], target: list[str]) -> int:
    return rows.index(target)
""",
            Outcome.INCONCLUSIVE,
        ),
        (
            """
from guarantees import O, complexity

@complexity(O("rows"))
def f(rows: list[object], target: object) -> None:
    rows.remove(target)
""",
            Outcome.INCONCLUSIVE,
        ),
        (
            """
from guarantees import O, complexity

@complexity(O("rows^2"))
def f(x: list[int], y: int, rows: list[list[list[int]]]) -> list[int]:
    return [x.count(y) for x in rows for y in x]
""",
            Outcome.INCONCLUSIVE,
        ),
        (
            """
from guarantees import O, complexity

@complexity(O("n"))
def f(xs: list[int]) -> int:
    return xs.count(item=1)
""",
            Outcome.INCONCLUSIVE,
        ),
        (
            """
from guarantees import O, complexity

@complexity(O("n"))
def f(xs: list[int]) -> int:
    return xs.index(1, 0, 1, 2)
""",
            Outcome.INCONCLUSIVE,
        ),
    ],
    ids=[
        "count_scalar_list_On",
        "index_scalar_list_with_bounds_On",
        "remove_scalar_list_On",
        "in_scalar_list_On",
        "count_scalar_recv_nested_target_On",
        "count_nested_recv_const_literal_On",
        "remove_nested_recv_scalar_literal_On",
        "count_str_list_const_literal_On",
        "in_str_const_needle_On",
        "in_const_str_haystack_O1",
        "count_nested_flat_target_not_linear",
        "count_nested_flat_target_bilinear",
        "index_nested_flat_target_not_linear",
        "index_nested_flat_target_bilinear",
        "remove_nested_flat_target_not_linear",
        "remove_nested_flat_target_bilinear",
        "count_str_list_dynamic_target_not_linear",
        "count_str_list_dynamic_target_bilinear",
        "in_nested_flat_target_not_linear",
        "in_nested_flat_target_bilinear",
        "in_str_dynamic_substring_not_linear",
        "in_str_dynamic_substring_bilinear",
        "count_repeated_flat_list_not_linear",
        "count_repeated_flat_list_bilinear",
        "count_unsized_inner_row_not_linear",
        "count_unsized_inner_row_not_quadratic",
        "index_unsized_inner_row_inconclusive",
        "remove_unsized_inner_row_inconclusive",
        "in_unsized_inner_row_inconclusive",
        "count_deeply_nested_inconclusive",
        "index_list_of_str_lists_inconclusive",
        "remove_object_list_inconclusive",
        "count_shadowed_comp_vars_inconclusive",
        "count_unexpected_kwarg_inconclusive",
        "index_too_many_args_inconclusive",
    ],
)
def test_list_search_and_membership_account_for_element_comparison_cost(
    src: str, expected_outcome: Outcome
) -> None:
    res = find_check(analyze_source(src), "complexity", function="f")
    assert res.outcome is expected_outcome


@pytest.mark.parametrize(
    ("src", "expected_cost", "expected_unknown"),
    [
        ("def f(xs: list[int], x: int) -> int:\n    return xs.count(x)\n", "n", False),
        ("def f(rows: list[list[int]]) -> int:\n    return rows.count([1, 2])\n", "n", False),
        (
            "def f(rows: list[list[int]], target: list[int]) -> int:\n    return rows.count(target)\n",
            "n^2",
            False,
        ),
        (
            "def f(rows: list[list[int]], target: list[int]) -> int:\n    return rows.index(target)\n",
            "n^2",
            False,
        ),
        (
            "def f(rows: list[list[int]], target: list[int]) -> None:\n    rows.remove(target)\n",
            "n^2",
            False,
        ),
        ("def f(rows: list[list[int]]) -> int:\n    return rows.count(rows[0])\n", "unknown", True),
        (
            "def f(rows: list[list[list[int]]], target: list[list[int]]) -> int:\n    return rows.count(target)\n",
            "unknown",
            True,
        ),
        (
            "def f(rows: list[list[int]], target: list[int]) -> bool:\n    return target in rows\n",
            "n^2",
            False,
        ),
        ("def f(rows: list[list[int]]) -> bool:\n    return rows[0] in rows\n", "unknown", True),
        ("def f(sub: str, text: str) -> bool:\n    return sub in text\n", "n^2", False),
        ('def f(c: str) -> bool:\n    return c in "aeiou"\n', "1", False),
    ],
    ids=[
        "count_scalar_linear",
        "count_const_literal_linear",
        "count_flat_list_quadratic_tick",
        "index_flat_list_quadratic_tick",
        "remove_flat_list_quadratic_tick",
        "count_unsized_subscript_unknown",
        "count_deeply_nested_unknown",
        "in_flat_list_quadratic_tick",
        "in_unsized_subscript_unknown",
        "in_dynamic_substring_quadratic_tick",
        "in_const_str_constant_tick",
    ],
)
def test_lowering_ghost_ticks_reflect_list_search_element_comparison_cost(
    src: str, expected_cost: str, expected_unknown: bool
) -> None:
    mod = parse_source(src)
    cfg = lower_to_ssa(mod.functions[0], mod)
    ticks = list(cfg.all_ghost_ticks())
    assert len(ticks) == 2
    op_tick = ticks[-1]
    assert op_tick.cost_expr == expected_cost
    assert op_tick.is_unknown is expected_unknown


@pytest.mark.parametrize(
    ("body", "check_terminates"),
    [
        ("closure = lambda: f(x)\n    values = [closure for closure in (1,)]\n    return x", True),
        ("closure = lambda: f(x)\n    values = {closure for closure in (1,)}\n    return x", True),
        ("closure = lambda: f(x)\n    values = {closure: 1 for closure in (1,)}\n    return x", True),
        (
            "closure = lambda: f(x)\n    g = (closure for closure in (1,))\n    _ = sum(g)\n    return x",
            False,
        ),
        (
            "a = lambda: f(x)\n    b = a\n    values = [b for b in (1,)]\n    return x",
            True,
        ),
        ("closure = lambda: f(x)\n    _ = (lambda closure: closure)(1)\n    return x", False),
        (
            "closure = lambda: f(x)\n    def inner(closure: int) -> int:\n        return closure\n    return inner(1)",
            False,
        ),
        (
            "closure = lambda: f(x)\n    def inner() -> int:\n        closure = 1\n        return closure\n    return inner()",
            False,
        ),
        (
            "closure = lambda: f(x)\n    def inner() -> object:\n        global closure\n        def deeper() -> object:\n            return closure\n        return deeper()\n    return x",
            False,
        ),
        (
            "closure = lambda: f(x)\n    class C:\n        closure = 1\n        y = closure\n    return x",
            False,
        ),
        (
            "closure = lambda: f(x)\n    values = [(closure := 1) for _ in (1,)]\n    return x",
            False,
        ),
    ],
    ids=[
        "listcomp_target_shadows_lambda",
        "setcomp_target_shadows_lambda",
        "dictcomp_target_shadows_lambda",
        "consumed_genexpr_target_shadows_lambda",
        "listcomp_target_shadows_alias",
        "inner_lambda_param_shadows_lambda",
        "nested_def_param_shadows_lambda",
        "nested_def_local_shadows_lambda",
        "intermediate_global_decl_blocks_outer_lambda",
        "class_body_attr_shadows_lambda",
        "walrus_overwrite_without_load",
    ],
)
def test_callgraph_lexical_binding_isolates_shadowed_deferred_names(
    body: str, check_terminates: bool
) -> None:
    src = f"""
from guarantees import terminates

@terminates
def f(x: int) -> int:
    {body}
"""
    mod = parse_source(src)
    cg = CallGraph.build([mod])
    fn = next(fn for fn in mod.functions if fn.qualname == "f")
    key = cg.key_for_function(fn)
    assert cg.is_recursive(key) is False
    assert all(s.callee_key != key for s in cg.call_sites(key))
    assert any(s.callee_key == key and s.is_deferred for s in cg.deferred_call_sites(key))
    if check_terminates:
        res = find_check(analyze_source(src), "terminates", function="f")
        assert res.outcome is Outcome.VERIFIED


@pytest.mark.parametrize(
    "body",
    [
        "closure = lambda: f(x)\n    values = [closure for closure in (closure,)]\n    return x",
        "closure = lambda: f(x)\n    values = [closure for _ in (1,)]\n    return x",
        "closure = lambda: f(x)\n    _ = (lambda closure=closure: closure)()\n    return x",
        "closure = lambda: f(x)\n    def inner() -> int:\n        nonlocal closure\n        return closure()\n    return inner()",
        "closure = lambda: f(x)\n    class C:\n        closure = 1\n        def m(self) -> int:\n            return closure()\n    return x",
        "closure = lambda: f(x)\n    class C:\n        global closure\n        def m(self) -> int:\n            return closure()\n    return x",
        "closure = lambda: f(x)\n    class C:\n        y = closure()\n    return x",
        "closure = lambda: f(x)\n    values = [(alias := closure) for _ in (1,)]\n    return x",
    ],
    ids=[
        "listcomp_outer_iter_reads_outer_despite_same_target_name",
        "listcomp_elt_captures_outer_lambda",
        "lambda_default_reads_outer_despite_same_param_name",
        "nested_def_nonlocal_captures_outer_lambda",
        "class_method_skips_class_attr_and_captures_outer",
        "class_method_skips_class_global_and_captures_outer",
        "class_body_captures_outer_lambda",
        "walrus_rhs_loads_outer_lambda",
    ],
)
def test_callgraph_lexical_binding_still_activates_real_enclosing_reads(body: str) -> None:
    src = f"""
def f(x: int) -> int:
    {body}
"""
    mod = parse_source(src)
    cg = CallGraph.build([mod])
    fn = next(fn for fn in mod.functions if fn.qualname == "f")
    key = cg.key_for_function(fn)
    assert cg.is_recursive(key) is True
    assert any(s.callee_key == key and not s.is_deferred for s in cg.call_sites(key))


def test_ir_interpreter_rejects_nested_list_count_under_track_bigo() -> None:
    from guarantees.analyzer.backends.ir_interpreter import (
        InterpreterUnsupportedError,
        run_safe_sample,
    )
    from guarantees.complexity import O

    nested_src = """
def f(rows: list[list[list[int]]], target: list[list[int]]) -> int:
    return rows.count(target)
"""
    nested_mod = parse_source(nested_src)
    nested_cg = CallGraph.build([nested_mod])
    stubs = StubRegistry.load()
    with pytest.raises(InterpreterUnsupportedError, match="nested element comparison"):
        run_safe_sample(
            nested_mod.functions[0],
            nested_mod,
            {"rows": [[[1, 2]]], "target": [[1, 2]]},
            {"rows": "rows", "target": "target"},
            nested_cg,
            stubs,
        )

    flat_src = """
def f(rows: list[list[int]], target: list[int]) -> int:
    return rows.count(target)
"""
    flat_mod = parse_source(flat_src)
    flat_cg = CallGraph.build([flat_mod])
    trace = run_safe_sample(
        flat_mod.functions[0],
        flat_mod,
        {"rows": [[1, 2, 3], [4, 5, 6]], "target": [1, 2, 3]},
        {"rows": "rows", "target": "target"},
        flat_cg,
        stubs,
    )
    assert trace.executed_complexity == O("rows * target")
