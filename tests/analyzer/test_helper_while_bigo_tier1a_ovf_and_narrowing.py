"""Tests for helper while-loop Big-O projection, Tier 1a float-coercion overflow guards, and compound-statement narrowing."""

from __future__ import annotations

import pytest

from guarantees.analyzer import Outcome, ProofBasis, analyze_source
from guarantees.analyzer.backends.ir_interpreter import (
    InterpreterUnsupportedError,
    run_safe_sample,
)
from guarantees.analyzer.backends.probabilistic import _stmts_may_raise_at_runtime
from guarantees.analyzer.backends.resources import build_size_var_map
from guarantees.analyzer.callgraph import CallGraph
from guarantees.analyzer.lowering import lower_to_ssa
from guarantees.analyzer.parser import parse_source
from guarantees.analyzer.stubs import StubRegistry
from guarantees.complexity import O
from tests.conftest import find_check


# ---------------------------------------------------------------------------
# 1. ir_interpreter.py — helper while-loop Big-O projection & cache safety
# ---------------------------------------------------------------------------


def test_helper_while_loop_projects_onto_caller_size_var_mismatch_rejected() -> None:
    src = """
from guarantees import input_dist, percentile_complexity
from guarantees.complexity import O
from guarantees.distributions import DiscreteUniform, ListDist

def _helper(k: int) -> int:
    total = 0
    while k > 0:  # decreases: k
        total += k
        k -= 1
    return total

@input_dist(
    arr=ListDist(DiscreteUniform(0, 5), DiscreteUniform(0, 8)),
    k=DiscreteUniform(0, 4),
)
@percentile_complexity(0.95, O("k"))
def caller(arr: list[int], k: int) -> int:
    return _helper(len(arr))
"""
    mod = parse_source(src)
    cg = CallGraph.build([mod])
    caller = next(f for f in mod.functions if f.name == "caller")
    smap = build_size_var_map(caller)
    trace = run_safe_sample(caller, mod, {"arr": [1, 2, 3], "k": 1}, smap, cg, StubRegistry())
    assert trace.executed_complexity == O(smap["arr"])
    assert trace.executed_complexity != O(smap["k"])

    report = analyze_source(src)
    res = find_check(report, "percentile_complexity", function="caller")
    assert res.outcome is Outcome.REFUTED


def test_helper_while_loop_projects_onto_caller_size_var_match_verified() -> None:
    src = """
from guarantees import input_dist, percentile_complexity
from guarantees.complexity import O
from guarantees.distributions import DiscreteUniform

def _helper(k: int) -> int:
    total = 0
    while k > 0:  # decreases: k
        total += k
        k -= 1
    return total

@input_dist(n=DiscreteUniform(0, 8))
@percentile_complexity(0.95, O("n"))
def caller(n: int) -> int:
    return _helper(n)
"""
    report = analyze_source(src)
    res = find_check(report, "percentile_complexity", function="caller")
    assert res.outcome is Outcome.VERIFIED
    assert res.proof_basis is ProofBasis.EXACT_SYMBOLIC_PROBABILITY


def test_helper_while_loop_repeated_calls_do_not_alias_while_cache() -> None:
    src_bad = """
from guarantees import input_dist, percentile_complexity
from guarantees.complexity import O
from guarantees.distributions import DiscreteUniform, ListDist

def _helper(k: int) -> int:
    total = 0
    while k > 0:  # decreases: k
        total += k
        k -= 1
    return total

@input_dist(
    arr=ListDist(DiscreteUniform(0, 5), DiscreteUniform(0, 8)),
    k=DiscreteUniform(0, 4),
)
@percentile_complexity(0.95, O("k"))
def caller_bad(arr: list[int], k: int) -> int:
    return _helper(k) + _helper(len(arr))
"""
    res_bad = find_check(analyze_source(src_bad), "percentile_complexity", function="caller_bad")
    assert res_bad.outcome is Outcome.REFUTED

    src_ok = """
from guarantees import input_dist, percentile_complexity
from guarantees.complexity import O
from guarantees.distributions import DiscreteUniform, ListDist

def _helper(k: int) -> int:
    total = 0
    while k > 0:  # decreases: k
        total += k
        k -= 1
    return total

@input_dist(
    arr=ListDist(DiscreteUniform(0, 5), DiscreteUniform(0, 8)),
    k=DiscreteUniform(0, 4),
)
@percentile_complexity(0.95, O("arr + k"))
def caller_ok(arr: list[int], k: int) -> int:
    return _helper(k) + _helper(len(arr))
"""
    mod = parse_source(src_ok)
    cg = CallGraph.build([mod])
    caller_ok = next(f for f in mod.functions if f.name == "caller_ok")
    smap = build_size_var_map(caller_ok)
    trace = run_safe_sample(caller_ok, mod, {"arr": [1, 2, 3], "k": 2}, smap, cg, StubRegistry())
    assert trace.executed_complexity == O("arr + k")

    res_ok = find_check(analyze_source(src_ok), "percentile_complexity", function="caller_ok")
    assert res_ok.outcome is Outcome.VERIFIED


def test_helper_while_loop_nested_projection_and_unmapped_rejection() -> None:
    src_nested = """
def _leaf(m: int) -> int:
    s = 0
    while m > 0:  # decreases: m
        s += m
        m -= 1
    return s

def _mid(k: int) -> int:
    return _leaf(k)

def caller(arr: list[int], k: int) -> int:
    return _mid(len(arr))
"""
    mod = parse_source(src_nested)
    cg = CallGraph.build([mod])
    caller = next(f for f in mod.functions if f.name == "caller")
    smap = build_size_var_map(caller)
    trace = run_safe_sample(caller, mod, {"arr": [1, 2, 3], "k": 1}, smap, cg, StubRegistry())
    assert trace.executed_complexity == O(smap["arr"])

    src_unmapped = """
def _helper(k: int) -> int:
    s = 0
    while k > 0:  # decreases: k
        s += k
        k -= 1
    return s

def caller(arr: list[int]) -> int:
    return _helper(arr[0])
"""
    mod2 = parse_source(src_unmapped)
    cg2 = CallGraph.build([mod2])
    caller2 = next(f for f in mod2.functions if f.name == "caller")
    smap2 = build_size_var_map(caller2)
    with pytest.raises(InterpreterUnsupportedError, match="Cannot project helper"):
        run_safe_sample(caller2, mod2, {"arr": [3]}, smap2, cg2, StubRegistry())


# ---------------------------------------------------------------------------
# 2. probabilistic.py — Tier 1a float-coercion OverflowError guards
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("sig", "body", "expected_may_raise"),
    [
        # Unsafe int-to-float coercions (can raise OverflowError for large ints).
        ("x: int", "return x / 2", True),
        ("x: int", "return x + 1.0", True),
        ("x: int", "return x - 1.0", True),
        ("x: int", "return x * 1.0", True),
        ("x: int", "return 1.0 + x", True),
        ("x: int", "return x // 2.0", True),
        ("x: int", "return x % 2.0", True),
        ("xs: list[int]", "return sum(xs, 0.0)", True),
        ("x: int", "return sum([x, 1.0])", True),
        ("a: int, b: int", "return sum(range(a, b), 0.0)", True),
        ("fs: list[float], x: int", "return sum(fs, x)", True),
        ("x: int", "return (10**400) / 2", True),
        ("x: int", "return (10**400) + 1.0", True),
        ("x: int", "return sum([10**400, 1.0])", True),
        # Safe operations (positive controls).
        ("p: float", "return p / 2.0", False),
        ("p: float", "return p + 1", False),
        ("p: float", "return 1 + p", False),
        ("p: float", "return p * 2", False),
        ("n: int", "return n // 2", False),
        ("n: int", "return n % 3", False),
        ("n: int", "return n + 1", False),
        ("xs: list[int]", "return sum(xs)", False),
        ("xs: list[int], n: int", "return sum(xs, n)", False),
        ("fs: list[float]", "return sum(fs)", False),
        ("fs: list[float]", "return sum(fs, 0.0)", False),
        ("x: int", "return sum([1, 2.0])", False),
        ("x: int", "return sum([], 0.0)", False),
    ],
)
def test_tier1a_stmts_may_raise_float_coercion_overflow(
    sig: str, body: str, expected_may_raise: bool
) -> None:
    src = f"""
def target({sig}) -> object:
    {body}
"""
    mod = parse_source(src)
    fn = mod.functions[0]
    assert mod.scope is not None
    cg = CallGraph.build([mod])
    cfg = lower_to_ssa(fn, mod)
    fn_sid = mod.scope.get_scope(fn.node).node_id
    assert (
        _stmts_may_raise_at_runtime(fn.node.body, mod, fn_sid, cg, StubRegistry(), cfg)
        is expected_may_raise
    )


@pytest.mark.parametrize(
    ("name", "expr"),
    [
        ("div_int", "x / 2"),
        ("add_mixed", "x + 1.0"),
        ("sub_mixed", "x - 1.0"),
        ("mul_mixed", "x * 1.0"),
        ("floordiv_mixed", "x // 2.0"),
        ("mod_mixed", "x % 2.0"),
        ("sum_int_list_float_start", "sum(xs, 0.0)"),
    ],
)
def test_tier1a_bigint_float_coercion_not_verified_exact_symbolic(name: str, expr: str) -> None:
    src = f"""
from guarantees import input_dist, percentile_complexity
from guarantees.complexity import O
from guarantees.distributions import DiscreteUniform, ListDist, Uniform

@input_dist(
    p=Uniform(0.0, 1.0),
    x=DiscreteUniform(10**400, 10**400 + 10),
    xs=ListDist(DiscreteUniform(10**400, 10**400 + 10), DiscreteUniform(1, 3)),
)
@percentile_complexity(0.9, O("1"))
def {name}(p: float, x: int, xs: list[int]) -> object:
    if p < 0.05:
        return {expr}
    return 0
"""
    report = analyze_source(src)
    res = find_check(report, "percentile_complexity", function=name)
    assert not (
        res.outcome is Outcome.VERIFIED and res.proof_basis is ProofBasis.EXACT_SYMBOLIC_PROBABILITY
    )


@pytest.mark.parametrize(
    ("name", "sig", "dist", "expr"),
    [
        ("float_div", "p: float", "p=Uniform(0.0, 1.0)", "p / 2.0"),
        ("float_add_small_int", "p: float", "p=Uniform(0.0, 1.0)", "p + 1"),
        (
            "int_floordiv",
            "p: float, n: int",
            "p=Uniform(0.0, 1.0), n=DiscreteUniform(0, 10)",
            "n // 2",
        ),
        (
            "sum_int_list",
            "p: float, xs: list[int]",
            "p=Uniform(0.0, 1.0), xs=ListDist(DiscreteUniform(0, 4), DiscreteUniform(0, 5))",
            "sum(xs)",
        ),
    ],
)
def test_tier1a_safe_numeric_ops_verify_exact_symbolic(
    name: str, sig: str, dist: str, expr: str
) -> None:
    src = f"""
from guarantees import input_dist, percentile_complexity
from guarantees.complexity import O
from guarantees.distributions import DiscreteUniform, ListDist, Uniform

@input_dist({dist})
@percentile_complexity(0.9, O("1"))
def {name}({sig}) -> object:
    if p < 0.05:
        return {expr}
    return 0
"""
    report = analyze_source(src)
    res = find_check(report, "percentile_complexity", function=name)
    assert res.outcome is Outcome.VERIFIED
    assert res.proof_basis is ProofBasis.EXACT_SYMBOLIC_PROBABILITY


# ---------------------------------------------------------------------------
# 3. complexity.py — extra_modified passed into With, Try, and Match bodies
# ---------------------------------------------------------------------------


def test_complexity_with_as_target_does_not_narrow_param() -> None:
    src = """
from guarantees import complexity
from guarantees.complexity import O

class _CM:
    def __enter__(self) -> int:
        return 0
    def __exit__(self, exc_type: object, exc: object, tb: object) -> bool:
        return False

@complexity(O("n"))
def shadowed_in_with(n: int) -> int:
    orig = n
    with _CM() as n:
        if n > 10:
            return 0
        total = 0
        for i in range(orig):
            for j in range(orig):
                total += 1
        return total
"""
    res = find_check(analyze_source(src), "complexity", function="shadowed_in_with")
    assert res.outcome is not Outcome.VERIFIED


def test_complexity_except_as_target_does_not_narrow_param() -> None:
    src = """
from guarantees import complexity
from guarantees.complexity import O

@complexity(O("n"))
def shadowed_in_except(n: int) -> int:
    orig = n
    try:
        x = orig
    except ValueError as n:
        if n > 10:
            return 0
        total = 0
        for i in range(orig):
            for j in range(orig):
                total += 1
        return total
    return x
"""
    res = find_check(analyze_source(src), "complexity", function="shadowed_in_except")
    assert res.outcome is not Outcome.VERIFIED


def test_complexity_try_body_mutation_does_not_narrow_param_in_else_handler_or_finally() -> None:
    src_else = """
from guarantees import complexity
from guarantees.complexity import O

@complexity(O("n"))
def mutated_in_try_else(n: int) -> int:
    orig = n
    try:
        n = 0
    except ValueError:
        return 0
    else:
        if n > 10:
            return 0
        total = 0
        for i in range(orig):
            for j in range(orig):
                total += 1
        return total
"""
    assert find_check(analyze_source(src_else), "complexity", function="mutated_in_try_else").outcome is not Outcome.VERIFIED

    src_handler = """
from guarantees import complexity
from guarantees.complexity import O

@complexity(O("n"))
def mutated_in_try_handler(n: int) -> int:
    orig = n
    try:
        n = 0
    except ValueError:
        if n > 10:
            return 0
        total = 0
        for i in range(orig):
            for j in range(orig):
                total += 1
        return total
    return 0
"""
    assert find_check(analyze_source(src_handler), "complexity", function="mutated_in_try_handler").outcome is not Outcome.VERIFIED

    src_finally = """
from guarantees import complexity
from guarantees.complexity import O

@complexity(O("n"))
def mutated_in_try_finally(n: int) -> int:
    orig = n
    try:
        n = 0
    finally:
        if n > 10:
            return 0
        total = 0
        for i in range(orig):
            for j in range(orig):
                total += 1
        return total
"""
    assert find_check(analyze_source(src_finally), "complexity", function="mutated_in_try_finally").outcome is not Outcome.VERIFIED


def test_complexity_match_pattern_binding_does_not_narrow_param() -> None:
    src = """
from guarantees import complexity
from guarantees.complexity import O

@complexity(O("n"))
def shadowed_in_match(n: int, val: int) -> int:
    orig = n
    match val:
        case n:
            if n > 10:
                return 0
            total = 0
            for i in range(orig):
                for j in range(orig):
                    total += 1
            return total
"""
    res = find_check(analyze_source(src), "complexity", function="shadowed_in_match")
    assert res.outcome is not Outcome.VERIFIED
