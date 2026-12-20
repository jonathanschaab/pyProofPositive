"""Soundness and precision tests for memory lower bounds, Uniform overflow guards, and str.replace cost."""

from __future__ import annotations

import pytest

from guarantees.analyzer import Outcome, ProofBasis, analyze_source
from guarantees.analyzer.lowering import lower_to_ssa
from guarantees.analyzer.parser import parse_source
from guarantees.analyzer.ir import GhostTick
from tests.conftest import find_check


# ---------------------------------------------------------------------------
# 1. @max_memory lower bounds for compact ASCII strings, set.copy, list mutation
# ---------------------------------------------------------------------------


def test_max_memory_ascii_str_repeat_not_refuted_under_compact_budget() -> None:
    src = """
from guarantees import max_memory

@max_memory(bytes=300)
def make_str() -> str:
    return "a" * 100
"""
    report = analyze_source(src)
    res = find_check(report, "max_memory", function="make_str")
    # Default frame=64, compact-ASCII lo=64+41+100=205 <= 300 < UCS-4 up=64+76+400=540.
    assert res.outcome is Outcome.INCONCLUSIVE


def test_max_memory_fstring_and_const_str_use_compact_ascii_lower_bound() -> None:
    src = """
from guarantees import max_memory

@max_memory(bytes=400)
def make_fstr() -> str:
    return f"{'a' * 100}"
"""
    report = analyze_source(src)
    res = find_check(report, "max_memory", function="make_fstr")
    # Default frame=64, inner 'a'*100 lo=141, JoinedStr lo=141 -> 346 <= 400 < UCS-4 up=1016.
    assert res.outcome is Outcome.INCONCLUSIVE


def test_max_memory_str_of_long_constant_uses_compact_ascii_lower_bound() -> None:
    literal = "a" * 100
    src = f"""
from guarantees import max_memory

@max_memory(bytes=300)
def fmt_const() -> str:
    return repr("{literal}")
"""
    report = analyze_source(src)
    res = find_check(report, "max_memory", function="fmt_const")
    assert res.outcome is not Outcome.REFUTED


def test_max_memory_set_copy_uses_header_only_lower_bound() -> None:
    src = """
from guarantees import max_memory, requires

@requires(lambda s: len(s) == 20)
@max_memory(bytes=400)
def copy_set(s: set[int]) -> set[int]:
    return s.copy()
"""
    report = analyze_source(src)
    res = find_check(report, "max_memory", function="copy_set")
    # frame=64 + set_header=216 = 280 <= 400 < 64 + 216 + 20*128.
    assert res.outcome is not Outcome.REFUTED


@pytest.mark.parametrize(
    ("body", "budget"),
    [
        ("xs.append(1)", 80),  # frame=64 + 2 params*8=16, 0 for xs backing array
        ("xs.insert(0, 1)", 80),
        ("xs.extend(ys)", 80),
        ("xs += ys", 80),
        ("xs.extend([1, 2])", 152),  # frame=80 + literal [1, 2]=72, 0 for xs backing array
        ("xs += [1]", 144),  # frame=80 + literal [1]=64, 0 for xs backing array
    ],
)
def test_max_memory_non_fresh_list_mutation_allows_spare_capacity(
    body: str, budget: int
) -> None:
    src = f"""
from guarantees import max_memory, requires

@requires(lambda xs, ys: len(xs) >= 0 and len(ys) == 2)
@max_memory(bytes={budget})
def mutate(xs: list[int], ys: list[int]) -> list[int]:
    {body}
    return xs
"""
    report = analyze_source(src)
    res = find_check(report, "max_memory", function="mutate")
    assert res.outcome is Outcome.INCONCLUSIVE


def test_max_memory_list_mutation_after_pop_invalidates_freshness() -> None:
    src = """
from guarantees import max_memory

@max_memory(bytes=160)
def pop_then_append() -> list[int]:
    xs = [1, 2, 3, 4]
    xs.pop()
    xs.append(5)
    return xs
"""
    report = analyze_source(src)
    res = find_check(report, "max_memory", function="pop_then_append")
    # frame=64 + local slot=8 + list [1,2,3,4]=88 -> 160 B; pop drops freshness so append adds 0 to lo.
    assert res.outcome is Outcome.INCONCLUSIVE


def test_max_memory_fresh_list_append_keeps_slot_lower_bound() -> None:
    src = """
from guarantees import max_memory

@max_memory(bytes=127)
def fresh_append() -> list[int]:
    xs = []
    xs.append(1)
    return xs
"""
    report = analyze_source(src)
    res = find_check(report, "max_memory", function="fresh_append")
    # frame=64 + []=56 + append slot=8 -> 128 B > 127 B.
    assert res.outcome is Outcome.REFUTED


def test_max_memory_large_list_repeat_still_refuted() -> None:
    src = """
from guarantees import max_memory

@max_memory(bytes=64)
def too_big() -> list[int]:
    return [0] * 1000
"""
    report = analyze_source(src)
    res = find_check(report, "max_memory", function="too_big")
    assert res.outcome is Outcome.REFUTED


# ---------------------------------------------------------------------------
# 2. Tier 1a exact Uniform crash guards for Pow and LShift
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("dist", "guard", "expr"),
    [
        ("x=Uniform(1e200, 2e200)", "x < 1.5e200", "return x ** 2"),
        ("x=Uniform(0.0, 1.0)", "x < 0.5", "return x << 2"),
        ("x=Uniform(1e200, 2e200)", "x < 1.5e200", "x **= 2\n        return x"),
        ("x=Uniform(0.0, 1.0)", "x < 0.5", "x <<= 2\n        return x"),
    ],
)
def test_exact_uniform_rejects_float_pow_and_lshift(
    dist: str, guard: str, expr: str
) -> None:
    src = f"""
from guarantees import input_dist, percentile_complexity
from guarantees.complexity import O
from guarantees.distributions import Uniform

@input_dist({dist})
@percentile_complexity(0.9, O("1"))
def f(x: float) -> float:
    if {guard}:
        {expr}
    return 0.0
"""
    report = analyze_source(src)
    res = find_check(report, "percentile_complexity", function="f")
    assert res.outcome is not Outcome.VERIFIED
    assert res.proof_basis is not ProofBasis.EXACT_SYMBOLIC_PROBABILITY


def test_exact_uniform_accepts_simple_float_addition() -> None:
    src = """
from guarantees import input_dist, percentile_complexity
from guarantees.complexity import O
from guarantees.distributions import Uniform

@input_dist(x=Uniform(0.0, 1.0))
@percentile_complexity(0.9, O("1"))
def f(x: float) -> float:
    if x < 0.5:
        return x + 1.0
    return 0.0
"""
    report = analyze_source(src)
    res = find_check(report, "percentile_complexity", function="f")
    assert res.outcome is Outcome.VERIFIED
    assert res.proof_basis is ProofBasis.EXACT_SYMBOLIC_PROBABILITY


# ---------------------------------------------------------------------------
# 3. str.replace(old, new) search cost accounting in complexity & lowering
# ---------------------------------------------------------------------------


def test_str_replace_dynamic_old_not_verified_as_linear() -> None:
    src = """
from guarantees import complexity
from guarantees.complexity import O

@complexity(O("n"))
def f(s: str) -> str:
    return s.replace(s, "")
"""
    report = analyze_source(src)
    res = find_check(report, "complexity", function="f")
    assert res.outcome is not Outcome.VERIFIED
    assert "ambiguous" not in res.message.lower()


def test_str_replace_two_param_not_verified_as_receiver_linear() -> None:
    src = """
from guarantees import complexity
from guarantees.complexity import O

@complexity(O("s"))
def f(s: str, pat: str) -> str:
    return s.replace(pat, "")
"""
    report = analyze_source(src)
    res = find_check(report, "complexity", function="f")
    assert res.outcome is not Outcome.VERIFIED
    assert "ambiguous" not in res.message.lower()


def test_str_replace_dynamic_old_verified_as_quadratic() -> None:
    src = """
from guarantees import complexity
from guarantees.complexity import O

@complexity(O("n^2"))
def f(s: str) -> str:
    return s.replace(s, "")
"""
    report = analyze_source(src)
    res = find_check(report, "complexity", function="f")
    assert res.outcome is Outcome.VERIFIED


def test_str_replace_two_param_verified_with_old_times_self() -> None:
    src = """
from guarantees import complexity
from guarantees.complexity import O

@complexity(O("s * pat + s + pat"))
def f(s: str, pat: str) -> str:
    return s.replace(pat, "")
"""
    report = analyze_source(src)
    res = find_check(report, "complexity", function="f")
    assert res.outcome is Outcome.VERIFIED


def test_str_replace_constant_args_verified_as_linear() -> None:
    src = """
from guarantees import complexity
from guarantees.complexity import O

@complexity(O("n"))
def f(s: str) -> str:
    return s.replace("a", "b")
"""
    report = analyze_source(src)
    res = find_check(report, "complexity", function="f")
    assert res.outcome is Outcome.VERIFIED


@pytest.mark.parametrize(
    ("sig", "call", "expected_cost"),
    [
        ("s: str", 's.replace("a", "b")', "n"),
        ("s: str, pat: str", 's.replace(pat, "")', "n^2"),
        ("s: str, rep: str", 's.replace("a", rep)', "n^2"),
    ],
)
def test_lowering_str_replace_emits_expected_ghost_tick_cost(
    sig: str, call: str, expected_cost: str
) -> None:
    src = f"""
def f({sig}) -> str:
    return {call}
"""
    mod = parse_source(src)
    fn = mod.functions[0]
    cfg = lower_to_ssa(fn, mod)
    ticks = [
        instr.cost_expr
        for block in cfg.blocks.values()
        for instr in block.instrs
        if isinstance(instr, GhostTick)
    ]
    assert expected_cost in ticks
