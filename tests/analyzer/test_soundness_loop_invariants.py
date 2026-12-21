"""Soundness tests for ``for``-loop invariants and exit target variable semantics."""

from __future__ import annotations

import pytest

from guarantees.analyzer import Outcome, ProofBasis, ReasonCode, analyze_source
from tests.conftest import find_check


@pytest.mark.parametrize(
    ("fn_name", "src", "expected_outcome", "expected_reason"),
    [
        (
            "preloop_x_div_zero",
            """
from guarantees import no_raise

@no_raise
def preloop_x_div_zero(xs: list[int]) -> int:
    x = 1
    total = 0
    for x in xs:
        # invariant: x != 0
        total += 1 // x
    return total
""",
            Outcome.REFUTED,
            ReasonCode.DIVISION_BY_ZERO,
        ),
        (
            "second_elem_violates_preservation",
            """
from guarantees import no_raise, requires

@requires(lambda xs: len(xs) >= 1 and xs[0] != 0)
@no_raise
def second_elem_violates_preservation(xs: list[int]) -> int:
    total = 0
    for x in xs:
        # invariant: x != 0
        total += 1 // x
    return total
""",
            Outcome.REFUTED,
            ReasonCode.DIVISION_BY_ZERO,
        ),
        (
            "str_preloop_char_div_zero",
            """
from guarantees import no_raise

@no_raise
def str_preloop_char_div_zero(s: str) -> int:
    ch = "a"
    total = 0
    for ch in s:
        # invariant: ch == "a"
        if ch != "a":
            total += 1 // 0
    return total
""",
            Outcome.REFUTED,
            ReasonCode.DIVISION_BY_ZERO,
        ),
        (
            "deep_second_elem_beyond_bmc",
            """
from guarantees import no_raise, requires

@requires(lambda xs: len(xs) >= 100 and all(xs[i] != 0 for i in range(20)))
@no_raise
def deep_second_elem_beyond_bmc(xs: list[int]) -> int:
    x = 1
    total = 0
    for x in xs:
        # invariant: x != 0
        total += 1 // x
    return total
""",
            Outcome.INCONCLUSIVE,
            ReasonCode.WEAK_INVARIANT,
        ),
    ],
)
def test_for_seq_target_invariant_cannot_bypass_no_raise(
    fn_name: str,
    src: str,
    expected_outcome: Outcome,
    expected_reason: ReasonCode,
) -> None:
    """`for x in seq:` invariants on `x` must check `seq[0]` on entry and `seq[idx + 1]` on step."""
    rep = analyze_source(src)
    chk = find_check(rep, "no_raise", function=fn_name)
    assert chk.outcome is expected_outcome
    assert chk.reason_code is expected_reason


@pytest.mark.parametrize(
    ("fn_name", "src"),
    [
        (
            "preloop_zero_spoofs_ensures",
            """
from guarantees import ensures

@ensures(lambda xs, result: result == 0)
def preloop_zero_spoofs_ensures(xs: list[int]) -> int:
    x = 0
    acc = 0
    for x in xs:
        # invariant: x == 0 and acc == 0
        acc += x
    return acc
""",
        ),
        (
            "single_element_seq_breaks_state_invariant",
            """
from guarantees import ensures, requires

@requires(lambda xs: len(xs) == 1)
@ensures(lambda xs, result: result == 0)
def single_element_seq_breaks_state_invariant(xs: list[int]) -> int:
    acc = 0
    for x in xs:
        # invariant: acc == 0
        acc = 1
    return acc
""",
        ),
        (
            "last_iteration_breaks_mixed_target_invariant",
            """
from guarantees import ensures, requires

@requires(lambda xs: len(xs) == 1 and xs[0] > 0)
@ensures(lambda xs, result: result > 0)
def last_iteration_breaks_mixed_target_invariant(xs: list[int]) -> int:
    acc = 1
    for x in xs:
        # invariant: x > 0 and acc > 0
        acc = -1
    return acc
""",
        ),
    ],
)
def test_for_seq_invariant_cannot_spoof_ensures(fn_name: str, src: str) -> None:
    """False or exit-violated `for x in seq:` invariants must never prove `@ensures`."""
    rep = analyze_source(src)
    chk = find_check(rep, "ensures", function=fn_name)
    assert chk.outcome is Outcome.REFUTED
    assert chk.reason_code is ReasonCode.POSTCONDITION_FAILED


@pytest.mark.parametrize(
    ("fn_name", "src", "expected_outcome", "expected_reason"),
    [
        (
            "mutated_seq_direct_preloop",
            """
from guarantees import no_raise

@no_raise
def mutated_seq_direct_preloop(xs: list[int]) -> int:
    x = 1
    total = 0
    for x in xs:
        # invariant: x != 0
        xs.append(0)
        total += 1 // x
    return total
""",
            Outcome.REFUTED,
            ReasonCode.DIVISION_BY_ZERO,
        ),
        (
            "mutated_seq_direct_init_ok",
            """
from guarantees import no_raise, requires

@requires(lambda xs: len(xs) >= 1 and xs[0] != 0)
@no_raise
def mutated_seq_direct_init_ok(xs: list[int]) -> int:
    total = 0
    for x in xs:
        # invariant: x != 0
        xs.append(0)
        total += 1 // x
    return total
""",
            Outcome.REFUTED,
            ReasonCode.DIVISION_BY_ZERO,
        ),
        (
            "mutated_seq_direct_beyond_bmc",
            """
from guarantees import no_raise, requires

@requires(lambda xs: len(xs) >= 100 and all(xs[i] > 0 for i in range(len(xs))))
@no_raise
def mutated_seq_direct_beyond_bmc(xs: list[int]) -> int:
    total = 0
    for x in xs:
        # invariant: x != 0
        xs.append(0)
        total += 1 // x
    return total
""",
            Outcome.INCONCLUSIVE,
            ReasonCode.WEAK_INVARIANT,
        ),
        (
            "mutated_seq_via_alias",
            """
from guarantees import no_raise, requires

@requires(lambda xs: len(xs) >= 1 and xs[0] != 0)
@no_raise
def mutated_seq_via_alias(xs: list[int]) -> int:
    ys = xs
    total = 0
    for x in xs:
        # invariant: x != 0
        ys.append(0)
        total += 1 // x
    return total
""",
            Outcome.INCONCLUSIVE,
            ReasonCode.ALIASING_UNSUPPORTED,
        ),
    ],
)
def test_for_seq_mutated_sequence_rejects_target_constraint(
    fn_name: str,
    src: str,
    expected_outcome: Outcome,
    expected_reason: ReasonCode,
) -> None:
    """Mutating the iterated list (directly or via alias) must havoc the next element in preservation."""
    rep = analyze_source(src)
    chk = find_check(rep, "no_raise", function=fn_name)
    assert chk.outcome is expected_outcome
    assert chk.reason_code is expected_reason


@pytest.mark.parametrize(
    ("fn_name", "guarantee", "src"),
    [
        (
            "all_positive_div_with_target_inv",
            "no_raise",
            """
from guarantees import no_raise, requires

@requires(lambda xs: all(xs[i] > 0 for i in range(len(xs))))
@no_raise
def all_positive_div_with_target_inv(xs: list[int]) -> int:
    total = 0
    for x in xs:
        # invariant: x > 0
        total += 100 // x
    return total
""",
        ),
        (
            "combined_target_and_state_inv_ensures",
            "ensures",
            """
from guarantees import ensures, requires

@requires(lambda xs: all(xs[i] > 0 for i in range(len(xs))))
@ensures(lambda xs, result: result >= 0)
def combined_target_and_state_inv_ensures(xs: list[int]) -> int:
    total = 0
    for x in xs:
        # invariant: total >= 0 and x > 0
        total += 100 // x
    return total
""",
        ),
        (
            "non_target_state_invariant",
            "ensures",
            """
from guarantees import ensures, requires

@requires(lambda xs: all(xs[i] >= 0 for i in range(len(xs))))
@ensures(lambda xs, result: result >= 0)
def non_target_state_invariant(xs: list[int]) -> int:
    total = 0
    for x in xs:
        # invariant: total >= 0
        total += x
    return total
""",
        ),
        (
            "empty_seq_vacuous_target_inv",
            "ensures",
            """
from guarantees import ensures, requires

@requires(lambda xs: len(xs) == 0)
@ensures(lambda xs, result: result == 0)
def empty_seq_vacuous_target_inv(xs: list[int]) -> int:
    acc = 0
    for x in xs:
        # invariant: x > 0
        acc += 1 // x
    return acc
""",
        ),
        (
            "for_seq_break_with_valid_inv",
            "no_raise",
            """
from guarantees import no_raise, requires

@requires(lambda xs: all(xs[i] > 0 for i in range(len(xs))))
@no_raise
def for_seq_break_with_valid_inv(xs: list[int]) -> int:
    total = 0
    for x in xs:
        # invariant: x > 0 and total >= 0
        if x == 5:
            break
        total += 100 // x
    return total
""",
        ),
        (
            "reassigned_target_after_safe_use_returns_acc",
            "no_raise",
            """
from guarantees import no_raise, requires

@requires(lambda xs: all(xs[i] > 0 for i in range(len(xs))))
@no_raise
def reassigned_target_after_safe_use_returns_acc(xs: list[int]) -> int:
    total = 0
    for x in xs:
        # invariant: x > 0
        total += 1 // x
        x = 0
    return total
""",
        ),
    ],
)
def test_for_seq_legitimate_invariants_verify(
    fn_name: str, guarantee: str, src: str
) -> None:
    """Sound `for x in seq:` invariants (with or without target references) still verify."""
    rep = analyze_source(src)
    chk = find_check(rep, guarantee, function=fn_name)
    assert chk.outcome is Outcome.VERIFIED
    assert chk.proof_basis is ProofBasis.DEDUCTIVE_SMT
    assert chk.reason_code is None


@pytest.mark.parametrize(
    ("fn_name", "src", "expected_outcome", "expected_reason"),
    [
        (
            "range_preloop_spoof",
            """
from guarantees import no_raise

@no_raise
def range_preloop_spoof(n: int) -> int:
    i = 1
    total = 0
    for i in range(n):
        # invariant: i != 0
        total += 1 // i
    return total
""",
            Outcome.REFUTED,
            ReasonCode.DIVISION_BY_ZERO,
        ),
        (
            "range_step_hits_zero",
            """
from guarantees import no_raise

@no_raise
def range_step_hits_zero(n: int) -> int:
    total = 0
    for i in range(-1, n):
        # invariant: i != 0
        total += 1 // i
    return total
""",
            Outcome.REFUTED,
            ReasonCode.DIVISION_BY_ZERO,
        ),
        (
            "range_positive_start_verified",
            """
from guarantees import no_raise

@no_raise
def range_positive_start_verified(n: int) -> int:
    total = 0
    for i in range(1, n):
        # invariant: i >= 1
        total += 1 // i
    return total
""",
            Outcome.VERIFIED,
            None,
        ),
    ],
)
def test_for_range_target_invariant_soundness(
    fn_name: str,
    src: str,
    expected_outcome: Outcome,
    expected_reason: ReasonCode | None,
) -> None:
    """`for i in range(...)` binds `lo` on entry and `ivar + step` on preservation."""
    rep = analyze_source(src)
    chk = find_check(rep, "no_raise", function=fn_name)
    assert chk.outcome is expected_outcome
    assert chk.reason_code is expected_reason


@pytest.mark.parametrize(
    ("fn_name", "body_stmt", "expected_outcome", "expected_reason"),
    [
        ("range_direct_assign", "i = 999", Outcome.REFUTED, ReasonCode.POSTCONDITION_FAILED),
        ("range_augassign", "i += 10", Outcome.REFUTED, ReasonCode.POSTCONDITION_FAILED),
        (
            "range_walrus",
            "_ = (i := 999)",
            Outcome.INCONCLUSIVE,
            ReasonCode.UNSUPPORTED_CONSTRUCT,
        ),
        (
            "range_tuple_unpack",
            "a, i = 1, 999",
            Outcome.REFUTED,
            ReasonCode.POSTCONDITION_FAILED,
        ),
        (
            "range_nested_for_same_target",
            "for i in range(2):\n            pass",
            Outcome.REFUTED,
            ReasonCode.POSTCONDITION_FAILED,
        ),
        ("range_annassign", "i: int = 999", Outcome.REFUTED, ReasonCode.POSTCONDITION_FAILED),
    ],
)
def test_for_range_reassigned_target_refutes_stale_exit_bound(
    fn_name: str,
    body_stmt: str,
    expected_outcome: Outcome,
    expected_reason: ReasonCode,
) -> None:
    """Reassigning a `for i in range(n)` target inside the body invalidates `i == n - 1` at exit."""
    src = f"""
from guarantees import ensures, requires

@requires(lambda n: n >= 1)
@ensures(lambda n, result: result == n - 1)
def {fn_name}(n: int) -> int:
    i = -1
    for i in range(n):
        {body_stmt}
    return i
"""
    rep = analyze_source(src)
    chk = find_check(rep, "ensures", function=fn_name)
    assert chk.outcome is expected_outcome
    assert chk.reason_code is expected_reason


@pytest.mark.parametrize(
    ("fn_name", "sig", "req", "ens", "init", "body_stmt", "expected_outcome", "expected_reason"),
    [
        (
            "seq_direct_assign",
            "xs: list[int]",
            "len(xs) >= 1",
            "result == xs[len(xs) - 1]",
            "x = -1",
            "x = 999",
            Outcome.REFUTED,
            ReasonCode.POSTCONDITION_FAILED,
        ),
        (
            "seq_augassign",
            "xs: list[int]",
            "len(xs) >= 1",
            "result == xs[len(xs) - 1]",
            "x = -1",
            "x += 1",
            Outcome.REFUTED,
            ReasonCode.POSTCONDITION_FAILED,
        ),
        (
            "seq_walrus",
            "xs: list[int]",
            "len(xs) >= 1",
            "result == xs[len(xs) - 1]",
            "x = -1",
            "_ = (x := 999)",
            Outcome.INCONCLUSIVE,
            ReasonCode.UNSUPPORTED_CONSTRUCT,
        ),
        (
            "seq_nested_for_same_target",
            "xs: list[int]",
            "len(xs) >= 1",
            "result == xs[len(xs) - 1]",
            "x = -1",
            "for x in range(2):\n            pass",
            Outcome.REFUTED,
            ReasonCode.POSTCONDITION_FAILED,
        ),
        (
            "str_direct_assign",
            "s: str",
            "len(s) >= 1",
            "result == s[len(s) - 1]",
            'x = ""',
            'x = "z"',
            Outcome.REFUTED,
            ReasonCode.POSTCONDITION_FAILED,
        ),
    ],
)
def test_for_seq_reassigned_target_refutes_stale_exit_elem(
    fn_name: str,
    sig: str,
    req: str,
    ens: str,
    init: str,
    body_stmt: str,
    expected_outcome: Outcome,
    expected_reason: ReasonCode,
) -> None:
    """Reassigning a `for x in seq` target inside the body invalidates `x == seq[-1]` at exit."""
    param = sig.split(":")[0]
    ret_t = "str" if "str" in sig else "int"
    src = f"""
from guarantees import ensures, requires

@requires(lambda {param}: {req})
@ensures(lambda {param}, result: {ens})
def {fn_name}({sig}) -> {ret_t}:
    {init}
    for x in {param}:
        {body_stmt}
    return x
"""
    rep = analyze_source(src)
    chk = find_check(rep, "ensures", function=fn_name)
    assert chk.outcome is expected_outcome
    assert chk.reason_code is expected_reason


@pytest.mark.parametrize(
    ("fn_name", "src"),
    [
        (
            "range_conditional_none_deep",
            """
from guarantees import no_raise, requires

@requires(lambda n: n >= 100)
@no_raise
def range_conditional_none_deep(n: int) -> int:
    i = 0
    for i in range(n):
        if i == n - 1:
            i = None
    return i + 1
""",
        ),
        (
            "range_conditional_str_deep",
            """
from guarantees import no_raise, requires

@requires(lambda n: n >= 100)
@no_raise
def range_conditional_str_deep(n: int) -> int:
    i = 0
    for i in range(n):
        if i == n - 1:
            i = "bad"
    return i + 1
""",
        ),
        (
            "range_conditional_del_deep",
            """
from guarantees import no_raise, requires

@requires(lambda n: n >= 100)
@no_raise
def range_conditional_del_deep(n: int) -> int:
    i = 0
    for i in range(n):
        if i == n - 1:
            del i
    return i + 1
""",
        ),
        (
            "seq_conditional_none_deep",
            """
from guarantees import no_raise, requires

@requires(lambda xs: len(xs) >= 100)
@no_raise
def seq_conditional_none_deep(xs: list[int]) -> int:
    x = 0
    for x in xs:
        if x == 42:
            x = None
    return x + 1
""",
        ),
        (
            "seq_conditional_del_deep",
            """
from guarantees import no_raise, requires

@requires(lambda xs: len(xs) >= 100)
@no_raise
def seq_conditional_del_deep(xs: list[int]) -> int:
    x = 0
    for x in xs:
        if x == 42:
            del x
    return x + 1
""",
        ),
    ],
)
def test_for_target_type_change_or_deletion_beyond_bmc_not_verified(
    fn_name: str, src: str
) -> None:
    """Changing the static type of or deleting a `for` target in the body must never verify `no_raise`."""
    rep = analyze_source(src)
    chk = find_check(rep, "no_raise", function=fn_name)
    assert chk.outcome is Outcome.INCONCLUSIVE


@pytest.mark.parametrize(
    ("fn_name", "src"),
    [
        (
            "range_break_early",
            """
from guarantees import ensures, requires

@requires(lambda n: n >= 1)
@ensures(lambda n, result: result == n - 1)
def range_break_early(n: int) -> int:
    i = -1
    for i in range(n):
        if i == 0:
            i = 999
            break
    return i
""",
        ),
        (
            "seq_break_reassigned",
            """
from guarantees import ensures, requires

@requires(lambda xs: len(xs) >= 1)
@ensures(lambda xs, result: result == xs[len(xs) - 1])
def seq_break_reassigned(xs: list[int]) -> int:
    x = -1
    for x in xs:
        if x == 0:
            x = 999
            break
    return x
""",
        ),
    ],
)
def test_for_break_with_reassigned_target_refuted(fn_name: str, src: str) -> None:
    """`break` paths preserve body assignments to the loop target variable."""
    rep = analyze_source(src)
    chk = find_check(rep, "ensures", function=fn_name)
    assert chk.outcome is Outcome.REFUTED
    assert chk.reason_code is ReasonCode.POSTCONDITION_FAILED


@pytest.mark.parametrize(
    ("fn_name", "src"),
    [
        (
            "unmodified_range_target",
            """
from guarantees import ensures, requires

@requires(lambda n: n >= 1)
@ensures(lambda n, result: result == n - 1)
def unmodified_range_target(n: int) -> int:
    i = -1
    for i in range(n):
        pass
    return i
""",
        ),
        (
            "unmodified_list_target",
            """
from guarantees import ensures, requires

@requires(lambda xs: len(xs) >= 1)
@ensures(lambda xs, result: result == xs[len(xs) - 1])
def unmodified_list_target(xs: list[int]) -> int:
    x = -1
    for x in xs:
        pass
    return x
""",
        ),
        (
            "unmodified_str_target",
            """
from guarantees import ensures, requires

@requires(lambda s: len(s) >= 1)
@ensures(lambda s, result: result == s[len(s) - 1])
def unmodified_str_target(s: str) -> str:
    ch = ""
    for ch in s:
        pass
    return ch
""",
        ),
        (
            "unrolled_const_range_reassigned_target",
            """
from guarantees import ensures

@ensures(lambda result: result == 999)
def unrolled_const_range_reassigned_target() -> int:
    i = -1
    for i in range(3):
        i = 999
    return i
""",
        ),
        (
            "unrolled_tuple_reassigned_target",
            """
from guarantees import ensures

@ensures(lambda result: result == 999)
def unrolled_tuple_reassigned_target() -> int:
    x = -1
    for x in (1, 2):
        x = 999
    return x
""",
        ),
    ],
)
def test_unmodified_and_unrolled_for_targets_verify(fn_name: str, src: str) -> None:
    """Unmodified `for` targets retain exact final-element bounds, and unrolled loops preserve reassignments."""
    rep = analyze_source(src)
    chk = find_check(rep, "ensures", function=fn_name)
    assert chk.outcome is Outcome.VERIFIED
    assert chk.proof_basis is ProofBasis.DEDUCTIVE_SMT
    assert chk.reason_code is None
