"""Soundness tests for strict returns in_set typing, bool-as-int indexing, loop exits, interpreter loop context, and recursive bigint growth."""

from __future__ import annotations

import pytest

from guarantees.analyzer.engine import analyze_source
from guarantees.analyzer.results import Outcome, ReasonCode


def _find_check(report, guarantee: str, *, function: str | None = None):
    matches = [
        r
        for r in report.results
        if r.guarantee == guarantee and (function is None or r.function == function)
    ]
    assert matches, (
        f"Expected check `{guarantee}` (function={function}), got {report.results!r}"
    )
    return matches[0]


# ---------------------------------------------------------------------------
# 1. Strict type compatibility in @returns(in_set=...)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("ret_ann", "body", "in_set", "expected"),
    [
        ("bool", "return True", "{1, 2}", Outcome.REFUTED),
        ("float", "return 1.0", "{1, 2}", Outcome.REFUTED),
        ("int", "return 1", "{1, 2}", Outcome.VERIFIED),
        ("int | None", "return None", "{None, 1}", Outcome.VERIFIED),
        ("int | None", "return 1", "{None, 1}", Outcome.VERIFIED),
        ("int | None", "return 2", "{None, 1}", Outcome.REFUTED),
        ("int | None", "return 1", "{None, 1.0}", Outcome.REFUTED),
        ("int | None", "return 1", "{None, True}", Outcome.REFUTED),
    ],
)
def test_returns_in_set_strict_type_compatibility(
    ret_ann: str, body: str, in_set: str, expected: Outcome
) -> None:
    src = f"""
from guarantees import returns

@returns(in_set={in_set})
def f() -> {ret_ann}:
    {body}
"""
    report = analyze_source(src)
    res = _find_check(report, "returns", function="f")
    assert res.outcome == expected, res


# ---------------------------------------------------------------------------
# 2. Bool-as-int coercion in range quantifiers, sequence subscripts, and list mutations
# ---------------------------------------------------------------------------


def test_quantifier_range_accepts_bool_bound() -> None:
    src = """
from guarantees import ensures, no_raise

@no_raise
@ensures(lambda flag, result: result is True)
def f(flag: bool) -> bool:
    return all(i >= 0 for i in range(flag))
"""
    report = analyze_source(src)
    assert _find_check(report, "no_raise", function="f").outcome == Outcome.VERIFIED
    assert _find_check(report, "ensures", function="f").outcome == Outcome.VERIFIED


def test_list_subscript_accepts_bool_index() -> None:
    src = """
from guarantees import ensures, no_raise, requires

@requires(lambda xs: len(xs) >= 2)
@no_raise
@ensures(lambda xs, flag, result: result == (xs[1] if flag else xs[0]))
def pick(xs: list[int], flag: bool) -> int:
    return xs[flag]
"""
    report = analyze_source(src)
    assert _find_check(report, "no_raise", function="pick").outcome == Outcome.VERIFIED
    assert _find_check(report, "ensures", function="pick").outcome == Outcome.VERIFIED


def test_str_subscript_accepts_bool_index() -> None:
    src = """
from guarantees import no_raise, requires

@requires(lambda s: len(s) >= 2)
@no_raise
def pick_char(s: str, flag: bool) -> str:
    return s[flag]
"""
    report = analyze_source(src)
    assert _find_check(report, "no_raise", function="pick_char").outcome == Outcome.VERIFIED


def test_list_pop_accepts_bool_index() -> None:
    src = """
from guarantees import no_raise, requires

@requires(lambda xs: len(xs) >= 2)
@no_raise
def pop_flag(xs: list[int], flag: bool) -> int:
    return xs.pop(flag)
"""
    report = analyze_source(src)
    assert _find_check(report, "no_raise", function="pop_flag").outcome == Outcome.VERIFIED


def test_list_insert_accepts_bool_index() -> None:
    src = """
from guarantees import no_raise

@no_raise
def insert_flag(xs: list[int], flag: bool, v: int) -> None:
    xs.insert(flag, v)
"""
    report = analyze_source(src)
    assert _find_check(report, "no_raise", function="insert_flag").outcome == Outcome.VERIFIED


# ---------------------------------------------------------------------------
# 3. For-loop fallthrough exit gated on continuing body states
# ---------------------------------------------------------------------------


def test_for_seq_unconditional_return_with_nonempty_pre() -> None:
    src = """
from guarantees import ensures, requires

@requires(lambda xs: len(xs) >= 1)
@ensures(lambda xs, result: result == 1)
def first_is_one(xs: list[int]) -> int:
    for x in xs:
        return 1
    return 0
"""
    report = analyze_source(src)
    assert _find_check(report, "ensures", function="first_is_one").outcome == Outcome.VERIFIED


def test_for_seq_unconditional_return_with_invariant_and_nonempty_pre() -> None:
    src = """
from guarantees import ensures, requires

@requires(lambda xs: len(xs) >= 1)
@ensures(lambda xs, result: result == xs[0])
def first(xs: list[int]) -> int:
    for x in xs:
        # invariant: x == xs[0]
        return x
    return 0
"""
    report = analyze_source(src)
    assert _find_check(report, "ensures", function="first").outcome == Outcome.VERIFIED


def test_for_seq_unconditional_return_without_nonempty_pre_not_verified() -> None:
    src = """
from guarantees import ensures

@ensures(lambda xs, result: result == xs[0])
def first(xs: list[int]) -> int:
    for x in xs:
        return x
    return 0
"""
    report = analyze_source(src)
    assert _find_check(report, "ensures", function="first").outcome != Outcome.VERIFIED


def test_for_range_unconditional_return_with_positive_bound() -> None:
    src = """
from guarantees import ensures, requires

@requires(lambda n: n >= 1)
@ensures(lambda n, result: result >= 0)
def first_idx(n: int) -> int:
    for i in range(n):
        return i
    return -1
"""
    report = analyze_source(src)
    assert _find_check(report, "ensures", function="first_idx").outcome == Outcome.VERIFIED


def test_for_range_unconditional_return_with_invariant_and_positive_bound() -> None:
    src = """
from guarantees import ensures, requires

@requires(lambda n: n >= 1)
@ensures(lambda n, result: result == 0)
def first_idx(n: int) -> int:
    for i in range(n):
        # invariant: i == 0
        return i
    return -1
"""
    report = analyze_source(src)
    assert _find_check(report, "ensures", function="first_idx").outcome == Outcome.VERIFIED


def test_for_range_unconditional_return_without_positive_bound_not_verified() -> None:
    src = """
from guarantees import ensures

@ensures(lambda n, result: result == 0)
def first_idx(n: int) -> int:
    for i in range(n):
        return i
    return -1
"""
    report = analyze_source(src)
    assert _find_check(report, "ensures", function="first_idx").outcome != Outcome.VERIFIED


def test_check_seq_exit_invariant_false_without_continuing_states() -> None:
    import ast
    from unittest.mock import MagicMock

    from guarantees.analyzer.backends._smt_try_loop import _check_seq_exit_invariant
    from guarantees.analyzer.backends.smt_single import _PathState

    runner = MagicMock()
    inv = ast.parse("x == x", mode="eval").body
    b_out = [_PathState(path_cond=None, env={}, branch_path=(), status="return")]
    assert _check_seq_exit_invariant(runner, inv, b_out, 0, 1) is False


# ---------------------------------------------------------------------------
# 4. Nested SSA interpreter inherits enclosing loop context
# ---------------------------------------------------------------------------


def test_helper_mutation_inside_loop_invalidates_constant_copy_cost() -> None:
    src = """
from guarantees import O, percentile_complexity

def _push(buf: list[int], x: int) -> None:
    buf.append(x)

@percentile_complexity(0.95, O("1"))
def f(n: int) -> list[int]:
    buf: list[int] = []
    for i in range(n):
        _push(buf, i)
    return buf.copy()
"""
    report = analyze_source(src)
    res = _find_check(report, "percentile_complexity", function="f")
    assert res.outcome != Outcome.VERIFIED, res


# ---------------------------------------------------------------------------
# 5. Recursive bigint growth bound check at shallow constant depth
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "rec_expr",
    [
        "f(n - 1) ** 10",
        "(1 << 40) * f(n - 1)",
    ],
)
def test_recursive_bigint_growth_at_depth_three_is_inconclusive(rec_expr: str) -> None:
    src = f"""
from guarantees import max_memory, requires

@requires(lambda n: 0 <= n <= 3)
@max_memory(bytes=512)
def f(n: int) -> int:
    # decreases: n
    if n <= 0:
        return 1
    return {rec_expr}
"""
    report = analyze_source(src)
    res = _find_check(report, "max_memory", function="f")
    assert res.outcome == Outcome.INCONCLUSIVE, res
    assert any(h.code == ReasonCode.BIGINT_GROWTH_UNBOUNDED for h in res.hints), res.hints


def test_recursive_small_doubling_at_depth_three_verifies() -> None:
    src = """
from guarantees import max_memory, requires

@requires(lambda n: 0 <= n <= 3)
@max_memory(bytes=512)
def f(n: int) -> int:
    # decreases: n
    if n <= 0:
        return 1
    return 2 * f(n - 1)
"""
    report = analyze_source(src)
    res = _find_check(report, "max_memory", function="f")
    assert res.outcome == Outcome.VERIFIED, res
