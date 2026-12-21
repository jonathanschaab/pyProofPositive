"""Soundness tests for walrus tracking in complexity/memory and Tier 1a comparison/container checks."""

from __future__ import annotations

import pytest

from guarantees.analyzer import Outcome, ProofBasis, analyze_source
from tests.conftest import find_check


# ---------------------------------------------------------------------------
# 1. complexity.py — ast.NamedExpr tracking across statements and expressions
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "body"),
    [
        (
            "walrus_assign_loop",
            """
    k = 1
    _ = (k := n)
    s = 0
    for i in range(k):
        s += i
    return s
""",
        ),
        (
            "walrus_if_test_loop",
            """
    k = 1
    s = 0
    if (k := n):
        for i in range(k):
            s += i
    return s
""",
        ),
        (
            "walrus_tuple_sibling",
            """
    k = 1
    return (k := n, [0] * k)
""",
        ),
        (
            "walrus_boolop_conditional_loop",
            """
    k = 1
    s = 0
    if flag and (k := n):
        for i in range(k):
            s += i
    return s
""",
        ),
        (
            "walrus_ifexp_arm_sibling",
            """
    k = 1
    return ((k := n) if flag else 0, [0] * k)
""",
        ),
        (
            "walrus_expr_stmt_loop",
            """
    k = 1
    (k := n)
    s = 0
    for i in range(k):
        s += i
    return s
""",
        ),
    ],
)
def test_complexity_walrus_rebinding_not_verified_o1(name: str, body: str) -> None:
    sig = "n: int, flag: bool" if "flag" in body else "n: int"
    ret = "tuple[int, list[int]]" if "tuple" in name or "ifexp" in name else "int"
    src = f"""
from guarantees import complexity
from guarantees.complexity import O

@complexity(O("1"))
def {name}({sig}) -> {ret}:{body}
"""
    report = analyze_source(src)
    res = find_check(report, "complexity", function=name)
    assert res.outcome is not Outcome.VERIFIED


@pytest.mark.parametrize(
    ("name", "body"),
    [
        (
            "walrus_assign_loop_linear",
            """
    k = 1
    _ = (k := n)
    s = 0
    for i in range(k):
        s += i
    return s
""",
        ),
        (
            "walrus_if_test_loop_linear",
            """
    k = 1
    s = 0
    if (k := n):
        for i in range(k):
            s += i
    return s
""",
        ),
        (
            "walrus_tuple_sibling_linear",
            """
    k = 1
    return (k := n, [0] * k)
""",
        ),
    ],
)
def test_complexity_walrus_rebinding_verified_on(name: str, body: str) -> None:
    ret = "tuple[int, list[int]]" if "tuple" in name else "int"
    src = f"""
from guarantees import complexity
from guarantees.complexity import O

@complexity(O("n"))
def {name}(n: int) -> {ret}:{body}
"""
    report = analyze_source(src)
    res = find_check(report, "complexity", function=name)
    assert res.outcome is Outcome.VERIFIED


def test_complexity_walrus_constant_rebinding_verified_o1() -> None:
    src = """
from guarantees import complexity
from guarantees.complexity import O

@complexity(O("1"))
def walrus_const(n: int) -> int:
    k = n
    _ = (k := 2)
    s = 0
    for i in range(k):
        s += i
    return s
"""
    report = analyze_source(src)
    res = find_check(report, "complexity", function="walrus_const")
    assert res.outcome is Outcome.VERIFIED


def test_complexity_walrus_in_nested_lambda_does_not_overwrite_outer() -> None:
    src = """
from guarantees import complexity
from guarantees.complexity import O

@complexity(O("1"))
def walrus_lambda_scoped(n: int) -> int:
    k = 1
    _ = lambda: (k := n)
    s = 0
    for i in range(k):
        s += i
    return s
"""
    report = analyze_source(src)
    res = find_check(report, "complexity", function="walrus_lambda_scoped")
    assert res.outcome is Outcome.VERIFIED


# ---------------------------------------------------------------------------
# 2. memory.py — ast.NamedExpr tracking across statements and expressions
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "sig", "body"),
    [
        (
            "mem_walrus_assign_alloc",
            "n: int",
            """
    k = 1
    _ = (k := n)
    return [0] * k
""",
        ),
        (
            "mem_walrus_if_test_alloc",
            "n: int",
            """
    k = 1
    if (k := n):
        return [0] * k
    return []
""",
        ),
        (
            "mem_walrus_boolop_cond_alloc",
            "n: int, flag: bool",
            """
    k = 1
    if (flag and (k := n)):
        return [0] * k
    return []
""",
        ),
        (
            "mem_walrus_tuple_sibling_alloc",
            "n: int",
            """
    k = 1
    return (k := n, [0] * k)
""",
        ),
        (
            "mem_walrus_ifexp_sibling_alloc",
            "n: int, flag: bool",
            """
    k = 1
    return ((k := n) if flag else 0, [0] * k)
""",
        ),
        (
            "mem_walrus_while_test_alloc",
            "n: int",
            """
    k = 1
    i = 0
    while (k := n) > 0 and i < 0:  # decreases: 0 - i
        i += 1
    return [0] * k
""",
        ),
    ],
)
def test_memory_walrus_rebinding_not_verified_under_512b(
    name: str, sig: str, body: str
) -> None:
    ret = "tuple[int, list[int]]" if "sibling" in name else "list[int]"
    src = f"""
from guarantees import max_memory

@max_memory(bytes=512)
def {name}({sig}) -> {ret}:{body}
"""
    report = analyze_source(src)
    res = find_check(report, "max_memory", function=name)
    assert res.outcome is not Outcome.VERIFIED


def test_memory_walrus_constant_rebinding_verified_under_512b() -> None:
    src = """
from guarantees import max_memory

@max_memory(bytes=512)
def mem_walrus_const(n: int) -> list[int]:
    k = 1
    _ = (k := 2)
    return [0] * k
"""
    report = analyze_source(src)
    res = find_check(report, "max_memory", function="mem_walrus_const")
    assert res.outcome is Outcome.VERIFIED


def test_memory_walrus_in_assert_test_not_verified_under_512b() -> None:
    src = """
from guarantees import max_memory

@max_memory(bytes=512)
def mem_walrus_assert(n: int) -> list[int]:
    k = 1
    assert (k := n) >= 0
    return [0] * k
"""
    report = analyze_source(src)
    res = find_check(report, "max_memory", function="mem_walrus_assert")
    assert res.outcome is not Outcome.VERIFIED


def test_memory_walrus_in_lambda_does_not_clobber_outer() -> None:
    src = """
from guarantees import max_memory

@max_memory(bytes=512)
def mem_walrus_lambda(n: int) -> list[int]:
    k = 1
    _ = lambda: (k := n)
    return [0] * k
"""
    report = analyze_source(src)
    res = find_check(report, "max_memory", function="mem_walrus_lambda")
    assert res.outcome is Outcome.VERIFIED


# ---------------------------------------------------------------------------
# 3. probabilistic.py — Tier 1a Compare compatibility & Set/Dict hashability
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "expr"),
    [
        ("cmp_float_lt_str", 'p < "boom"'),
        ("set_unhashable_list", "{[1]}"),
        ("dict_unhashable_list_key", "{[1]: 0}"),
        ("in_non_container_int", "1 in 5"),
        ("in_set_unhashable_list", "[1] in {1}"),
        ("in_dict_unhashable_list", "[1] in {1: 2}"),
        ("chained_cmp_bad_second", '0.0 < p < "boom"'),
        ("in_set_tuple_with_list", "([1], 2) in {(1, 2)}"),
    ],
)
def test_tier1a_uniform_rejects_raising_compare_and_unhashable_literals(
    name: str, expr: str
) -> None:
    src = f"""
from guarantees import input_dist, percentile_complexity
from guarantees.complexity import O
from guarantees.distributions import Uniform

@input_dist(p=Uniform(0.0, 1.0))
@percentile_complexity(0.9, O("1"))
def {name}(p: float) -> object:
    if p < 0.95:
        return {expr}
    return None
"""
    report = analyze_source(src)
    res = find_check(report, "percentile_complexity", function=name)
    assert res.outcome is not Outcome.VERIFIED


@pytest.mark.parametrize(
    ("name", "expr"),
    [
        ("set_starred_unpack", "{*[1]}"),
        ("dict_double_star_unpack", "{**{1: 2}}"),
    ],
)
def test_tier1a_uniform_falls_back_on_starred_set_and_dict_unpack(
    name: str, expr: str
) -> None:
    src = f"""
from guarantees import input_dist, percentile_complexity
from guarantees.complexity import O
from guarantees.distributions import Uniform

@input_dist(p=Uniform(0.0, 1.0))
@percentile_complexity(0.9, O("1"))
def {name}(p: float) -> object:
    if p < 0.95:
        return {expr}
    return None
"""
    report = analyze_source(src)
    res = find_check(report, "percentile_complexity", function=name)
    assert res.proof_basis is not ProofBasis.EXACT_SYMBOLIC_PROBABILITY


@pytest.mark.parametrize(
    ("name", "expr"),
    [
        ("valid_float_cmp", "p < 0.5"),
        ("valid_set_ints", "{1, 2}"),
        ("valid_dict_tuple_key", "{(1, 2): 3}"),
        ("valid_str_in_str", '"a" in "abc"'),
        ("valid_int_in_list", "1 in [1, 2]"),
        ("valid_list_in_list", "[1] in [[1], [2]]"),
        ("valid_tuple_in_set", "(1, 2) in {(1, 2)}"),
    ],
)
def test_tier1a_uniform_accepts_total_compare_and_hashable_literals(
    name: str, expr: str
) -> None:
    src = f"""
from guarantees import input_dist, percentile_complexity
from guarantees.complexity import O
from guarantees.distributions import Uniform

@input_dist(p=Uniform(0.0, 1.0))
@percentile_complexity(0.9, O("1"))
def {name}(p: float) -> object:
    if p < 0.95:
        return {expr}
    return None
"""
    report = analyze_source(src)
    res = find_check(report, "percentile_complexity", function=name)
    assert res.outcome is Outcome.VERIFIED
    assert res.proof_basis is ProofBasis.EXACT_SYMBOLIC_PROBABILITY
