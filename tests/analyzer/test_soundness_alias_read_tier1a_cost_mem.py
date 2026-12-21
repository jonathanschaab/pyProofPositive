"""Soundness and precision tests for aliased mutable reads, Tier 1a guards, math.gcd cost, and dict lower bounds."""

from __future__ import annotations

import pytest

from guarantees.analyzer import Outcome, ProofBasis, ReasonCode, analyze_source
from guarantees.analyzer.ir import GhostTick
from guarantees.analyzer.lowering import lower_to_ssa
from guarantees.analyzer.parser import parse_source
from tests.conftest import find_check


# ---------------------------------------------------------------------------
# 1. @thread_safe: unsynchronized reads through aliased mutable containers
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "read_stmt",
    [
        "return len(alias)",
        "return sum(alias)",
        "return len(sorted(alias))",
        "return 1 in alias",
        "return alias == []",
        "total = 0\n    for x in alias:\n        total += x\n    return total",
    ],
)
def test_thread_safe_refutes_unsynchronized_read_through_mutable_alias(read_stmt: str) -> None:
    src = f"""
import threading
from guarantees import thread_safe

LOCK = threading.Lock()
SHARED_LIST: list[int] = [1, 2, 3]

@thread_safe
def read_alias() -> int | bool:
    with LOCK:
        alias = SHARED_LIST
    {read_stmt}
"""
    res = find_check(analyze_source(src), "thread_safe", function="read_alias")
    assert res.outcome is Outcome.REFUTED
    assert res.reason_code is ReasonCode.UNSYNCHRONIZED_STATE


def test_thread_safe_allows_scalar_global_snapshot_after_unlock() -> None:
    src = """
import threading
from guarantees import thread_safe

LOCK = threading.Lock()
COUNTER = 0

@thread_safe
def read_snapshot() -> int:
    with LOCK:
        val = COUNTER
    return val
"""
    res = find_check(analyze_source(src), "thread_safe", function="read_snapshot")
    assert res.outcome is Outcome.VERIFIED


def test_thread_safe_allows_immutable_instance_attr_snapshot_after_unlock() -> None:
    src = """
import threading
from guarantees import thread_safe

class Account:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.balance = 0

    @thread_safe
    def get_balance(self) -> int:
        with self.lock:
            bal = self.balance
        return bal
"""
    res = find_check(analyze_source(src), "thread_safe", function="get_balance")
    assert res.outcome is Outcome.VERIFIED


def test_thread_safe_refutes_mutable_instance_attr_alias_read_after_unlock() -> None:
    src = """
import threading
from guarantees import thread_safe

class Bag:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.items = []

    @thread_safe
    def count(self) -> int:
        with self.lock:
            alias = self.items
        return len(alias)
"""
    res = find_check(analyze_source(src), "thread_safe", function="count")
    assert res.outcome is Outcome.REFUTED
    assert res.reason_code is ReasonCode.UNSYNCHRONIZED_STATE


# ---------------------------------------------------------------------------
# 2. Tier 1a exact uniform probability crash guards
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "body_stmt",
    [
        "if x < 0.95:\n        y = 1 >> -1\n        return y\n    return 0.0",
        "if x < 0.95:\n        y = x.attr\n        return 0.0\n    return 0.0",
        "if x < 0.95:\n        del x\n        return x\n    return 0.0",
        'if x < 0.95:\n        y = "a" + 1\n        return 0.0\n    return 0.0',
    ],
)
def test_tier1a_rejects_potentially_raising_operations(body_stmt: str) -> None:
    src = f"""
from guarantees import percentile_complexity, input_dist, Uniform, O

@input_dist(x=Uniform(0.0, 1.0))
@percentile_complexity(0.9, O("1"))
def risky(x: float) -> float:
    {body_stmt}
"""
    res = find_check(analyze_source(src), "percentile_complexity", function="risky")
    assert res.outcome is not Outcome.VERIFIED
    assert res.proof_basis is not ProofBasis.EXACT_SYMBOLIC_PROBABILITY


def test_tier1a_verifies_safe_float_addition() -> None:
    src = """
from guarantees import percentile_complexity, input_dist, Uniform, DiscreteUniform, O

@input_dist(x=Uniform(0.0, 1.0), n=DiscreteUniform(4, 4))
@percentile_complexity(0.9, O("1"))
def safe_add(x: float, n: int) -> float | int:
    if x < 0.95:
        return x + 1.0
    else:
        s = 0
        for i in range(n):
            s += i
        return s
"""
    res = find_check(analyze_source(src), "percentile_complexity", function="safe_add")
    assert res.outcome is Outcome.VERIFIED
    assert res.proof_basis is ProofBasis.EXACT_SYMBOLIC_PROBABILITY


def test_tier1a_verifies_int_loop_accumulator() -> None:
    src = """
from guarantees import percentile_complexity, input_dist, Uniform, DiscreteUniform, O

@input_dist(p=Uniform(0.0, 1.0), n=DiscreteUniform(4, 4))
@percentile_complexity(0.9, O("1"))
def safe_loop(p: float, n: int) -> int:
    if p < 0.95:
        return 1
    else:
        s = 0
        for i in range(n):
            s += i
        return s
"""
    res = find_check(analyze_source(src), "percentile_complexity", function="safe_loop")
    assert res.outcome is Outcome.VERIFIED
    assert res.proof_basis is ProofBasis.EXACT_SYMBOLIC_PROBABILITY


def test_tier1a_rejects_loop_accumulator_clobbered_with_str() -> None:
    src = """
from guarantees import percentile_complexity, input_dist, Uniform, DiscreteUniform, O

@input_dist(p=Uniform(0.0, 1.0), n=DiscreteUniform(4, 4))
@percentile_complexity(0.9, O("1"))
def bad_loop(p: float, n: int) -> int:
    if p < 0.95:
        return 1
    else:
        s = 0
        for i in range(n):
            s = "bad"
            s += i
        return 0
"""
    res = find_check(analyze_source(src), "percentile_complexity", function="bad_loop")
    assert res.outcome is not Outcome.VERIFIED


# ---------------------------------------------------------------------------
# 3. math.gcd complexity across all positional arguments
# ---------------------------------------------------------------------------


def test_math_gcd_two_arg_not_constant() -> None:
    src = """
import math
from guarantees import complexity, O

@complexity(O("1"))
def f(n: int) -> int:
    return math.gcd(0, n)
"""
    res = find_check(analyze_source(src), "complexity", function="f")
    assert res.outcome is not Outcome.VERIFIED


def test_math_gcd_two_arg_log_n_verified() -> None:
    src = """
import math
from guarantees import complexity, O

@complexity(O("log n"))
def f(n: int) -> int:
    return math.gcd(0, n)
"""
    res = find_check(analyze_source(src), "complexity", function="f")
    assert res.outcome is Outcome.VERIFIED


def test_math_gcd_three_arg_log_sum_verified() -> None:
    src = """
import math
from guarantees import complexity, O

@complexity(O("log n + log m"))
def f(n: int, m: int) -> int:
    return math.gcd(0, n, m)
"""
    res = find_check(analyze_source(src), "complexity", function="f")
    assert res.outcome is Outcome.VERIFIED


def test_math_gcd_lowering_emits_log_n_ticks() -> None:
    src = """
import math

def f(a: int, b: int) -> int:
    return math.gcd(a, b)
"""
    mod = parse_source(src)
    fn = mod.functions[0]
    cfg = lower_to_ssa(fn, mod)
    ticks = [
        ins
        for bb in cfg.blocks.values()
        for ins in bb.instrs
        if isinstance(ins, GhostTick) and ins.canonical_callee == "math.gcd"
    ]
    assert len(ticks) == 2
    assert all(t.cost_expr == "log n" for t in ticks)


# ---------------------------------------------------------------------------
# 4. builtins.dict(...) duplicate-key lower bound
# ---------------------------------------------------------------------------


def test_max_memory_dict_from_pairs_allows_duplicate_keys() -> None:
    src = """
from guarantees import max_memory, requires

@requires(lambda pairs: len(pairs) == 100)
@max_memory(bytes=300)
def build_dict(pairs: list[tuple[int, int]]) -> dict[int, int]:
    return dict(pairs)
"""
    res = find_check(analyze_source(src), "max_memory", function="build_dict")
    assert res.outcome is Outcome.INCONCLUSIVE
    assert res.proof_basis is not ProofBasis.GATEKEEPER_REJECTED
