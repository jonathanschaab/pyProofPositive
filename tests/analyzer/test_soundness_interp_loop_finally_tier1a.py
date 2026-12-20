"""Soundness tests for bounded-loop container growth, finally unwind, and Tier 1a allowlist."""

from __future__ import annotations

import textwrap
from fractions import Fraction

import pytest

from guarantees.analyzer import Outcome, ProofBasis, analyze_source
from guarantees.analyzer.backends.ir_interpreter import (
    InterpreterUnsupportedError,
    _SSAInterpreter,
    run_safe_sample,
)
from guarantees.analyzer.backends.probabilistic import _stmts_may_raise_at_runtime
from guarantees.analyzer.callgraph import CallGraph
from guarantees.analyzer.lowering import lower_to_ssa
from guarantees.analyzer.parser import parse_source
from guarantees.analyzer.stubs import StubRegistry
from guarantees.complexity import BigO, Term
from tests.conftest import find_check


def _run_with_interpreter(
    src: str, fn_name: str, inputs: dict[str, object], *, max_steps: int = 5000
):
    mod = parse_source(textwrap.dedent(src), filename="<test>")
    cg = CallGraph.build([mod])
    fn = next(f for f in mod.functions if f.name == fn_name)
    cfg = lower_to_ssa(fn, mod)
    size_map = {k: k for k in inputs}
    runner = _SSAInterpreter(
        fn=fn,
        mod=mod,
        cfg=cfg,
        cfgs={cg.key_for_function(fn): cfg},
        size_map=size_map,
        callgraph=cg,
        stubs=StubRegistry(),
        max_steps=max_steps,
        timeout_ms=2000,
        bmc_depth=8,
        track_bigo=True,
        active_calls=frozenset({cg.key_for_function(fn)}),
        root_scc=frozenset(cg.scc_of(cg.key_for_function(fn))),
        while_cache={},
    )
    var_sizes = {
        k: BigO.from_terms([Term.from_maps(poly_exps={k: Fraction(1)})]) for k in inputs
    }
    trace = runner.execute_cfg(dict(inputs), var_sizes=var_sizes)
    return (runner, trace)


def _run_safe(src: str, fn_name: str, inputs: dict[str, object], *, max_steps: int = 5000):
    mod = parse_source(textwrap.dedent(src), filename="<test>")
    cg = CallGraph.build([mod])
    fn = next(f for f in mod.functions if f.name == fn_name)
    size_map = {k: k for k in inputs}
    return run_safe_sample(fn, mod, inputs, size_map, cg, StubRegistry(), max_steps=max_steps)


# ---------------------------------------------------------------------------
# 1. Bounded for-loop container growth in ir_interpreter
# ---------------------------------------------------------------------------


def test_bounded_for_loop_append_verifies_quadratic_without_exec() -> None:
    src = """
from guarantees import input_dist, percentile_complexity, DiscreteUniform, O

@input_dist(n=DiscreteUniform(1, 5))
@percentile_complexity(0.95, O("n^2"))
def build(n: int) -> list[int]:
    out: list[int] = []
    for i in range(n):
        out.append(i)
    return out
"""
    res = find_check(analyze_source(src), "percentile_complexity", function="build")
    assert res.outcome is Outcome.VERIFIED
    assert res.proof_basis is ProofBasis.EXACT_SYMBOLIC_PROBABILITY


@pytest.mark.parametrize(
    ("bound", "expected_outcome"),
    [
        ('O("1")', Outcome.REFUTED),
        ('O("n^2")', Outcome.VERIFIED),
    ],
)
def test_helper_push_in_for_loop_then_copy_tracks_enclosing_iterations(
    bound: str, expected_outcome: Outcome
) -> None:
    src = f"""
from guarantees import input_dist, percentile_complexity, DiscreteUniform, O

def _push(buf: list[int], item: int) -> None:
    buf.append(item)

@input_dist(n=DiscreteUniform(2, 5))
@percentile_complexity(0.95, {bound})
def collect_copy(n: int) -> list[int]:
    buf: list[int] = []
    for i in range(n):
        _push(buf, i)
    return buf.copy()
"""
    res = find_check(analyze_source(src), "percentile_complexity", function="collect_copy")
    assert res.outcome is expected_outcome


def test_nested_bounded_for_loops_multiply_growth_factor() -> None:
    src = """
def grid(n: int, m: int) -> list[int]:
    out: list[int] = []
    for i in range(n):
        for j in range(m):
            out.append(j)
    return out.copy()
"""
    runner, trace = _run_with_interpreter(src, "grid", {"n": 2, "m": 3})
    assert trace.raised is None
    assert trace.result == [0, 1, 2, 0, 1, 2]
    assert runner._obj_sizes[id(trace.result)] is not None
    # out grows by O(n * m), so the final copy is at least Omega(n * m).
    nm = BigO.from_terms([Term.from_maps(poly_exps={"n": Fraction(1), "m": Fraction(1)})])
    assert nm <= trace.executed_complexity
    assert not (trace.executed_complexity <= BigO.from_terms([Term.from_maps(poly_exps={"n": Fraction(1)})]))


@pytest.mark.parametrize(
    "mutation",
    [
        "out.extend(out)",
        "out += out",
        "out[len(out):] = out",
    ],
)
def test_self_referential_list_growth_in_nonconst_loop_fails_closed(mutation: str) -> None:
    src = f"""
def double_list(n: int) -> list[int]:
    out = [1]
    for i in range(n):
        {mutation}
    return out
"""
    with pytest.raises(InterpreterUnsupportedError):
        _run_safe(src, "double_list", {"n": 3})


@pytest.mark.parametrize(
    "body",
    [
        "s = {1}\n    for i in range(n):\n        s |= s\n    return s",
        "s = {1}\n    for i in range(n):\n        s.update(s)\n    return s",
        "d = {1: 1}\n    for i in range(n):\n        d |= d\n    return d",
        "d = {1: 1}\n    for i in range(n):\n        d.update(d)\n    return d",
    ],
)
def test_self_referential_set_dict_growth_in_nonconst_loop_fails_closed(body: str) -> None:
    src = f"""
def self_grow(n: int) -> object:
    {body}
"""
    with pytest.raises(InterpreterUnsupportedError):
        _run_safe(src, "self_grow", {"n": 3})


def test_self_referential_extend_in_loop_is_inconclusive_in_percentile_check() -> None:
    src = """
from guarantees import input_dist, percentile_complexity, DiscreteUniform, O

@input_dist(n=DiscreteUniform(2, 4))
@percentile_complexity(0.95, O("n^2"))
def bad_double(n: int) -> list[int]:
    out = [1]
    for i in range(n):
        out.extend(out)
    return out
"""
    res = find_check(analyze_source(src), "percentile_complexity", function="bad_double")
    assert res.outcome is Outcome.INCONCLUSIVE


# ---------------------------------------------------------------------------
# 2. Pop pending_finally_exc on BREAK/CONTINUE exiting a finally region
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("jump_stmt", ["break", "continue"])
def test_finally_break_or_continue_clears_pending_exception_for_later_try(
    jump_stmt: str,
) -> None:
    src = f"""
def suppress_then_try(n: int) -> int:
    for i in range(n):
        try:
            raise ValueError("suppressed")
        finally:
            {jump_stmt}
    x = 0
    try:
        x = 7
    finally:
        x += 1
    return x
"""
    runner, trace = _run_with_interpreter(src, "suppress_then_try", {"n": 2})
    assert trace.raised is None
    assert trace.result == 8
    assert runner._in_exc_region is False
    assert runner.pending_finally_exc == []


def test_inner_loop_break_inside_finally_preserves_outer_pending_exception() -> None:
    src = """
def inner_break_keeps_outer_exc(n: int) -> int:
    try:
        raise ValueError("outer")
    finally:
        for j in range(n):
            break
    return 0
"""
    runner, trace = _run_with_interpreter(src, "inner_break_keeps_outer_exc", {"n": 3})
    assert trace.raised == "ValueError"
    assert trace.raised_message == "outer"
    assert runner.pending_finally_exc == []
    assert runner._in_exc_region is False


def test_nested_finally_break_clears_all_suppressed_exceptions() -> None:
    src = """
def nested_suppress(n: int) -> int:
    for i in range(n):
        try:
            raise ValueError("outer")
        finally:
            try:
                raise KeyError("inner")
            finally:
                break
    try:
        val = 10
    finally:
        val = 11
    return val
"""
    runner, trace = _run_with_interpreter(src, "nested_suppress", {"n": 2})
    assert trace.raised is None
    assert trace.result == 11
    assert runner._in_exc_region is False
    assert runner.pending_finally_exc == []


# ---------------------------------------------------------------------------
# 3. Tier 1a fail-closed AST allowlist in probabilistic.py
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "sig", "dist", "body"),
    [
        (
            "fstring_fallback",
            "p: float",
            "p=Uniform(0.0, 1.0)",
            'return f"{p}"',
        ),
        (
            "str_slice_bounds_fallback",
            "p: float, xs: list[int]",
            "p=Uniform(0.0, 1.0), xs=ListDist(DiscreteUniform(1, 3), DiscreteUniform(0, 5))",
            'return xs["a":"b"]',
        ),
        (
            "while_stmt_fallback",
            "p: float",
            "p=Uniform(0.0, 1.0)",
            "q = p\n        while q > 0:\n            q -= 1.0\n        return q",
        ),
        (
            "non_range_for_fallback",
            "p: float, xs: list[int]",
            "p=Uniform(0.0, 1.0), xs=ListDist(DiscreteUniform(1, 3), DiscreteUniform(0, 5))",
            "s = 0\n        for x in xs:\n            s += x\n        return s",
        ),
        (
            "genexp_fallback",
            "p: float",
            "p=Uniform(0.0, 1.0)",
            "return (i for i in range(2))",
        ),
        (
            "unhashable_dictcomp_key_fallback",
            "p: float",
            "p=Uniform(0.0, 1.0)",
            "return {[i]: i for i in range(2)}",
        ),
        (
            "unhashable_setcomp_elt_fallback",
            "p: float",
            "p=Uniform(0.0, 1.0)",
            "return {[i] for i in range(2)}",
        ),
    ],
)
def test_tier1a_allowlist_falls_back_on_disallowed_ast_nodes(
    name: str, sig: str, dist: str, body: str
) -> None:
    src = f"""
from guarantees import input_dist, percentile_complexity
from guarantees.complexity import O
from guarantees.distributions import DiscreteUniform, ListDist, Uniform

@input_dist({dist})
@percentile_complexity(0.9, O("1"))
def {name}({sig}) -> object:
    if p < 0.95:
        {body}
    return 0
"""
    mod = parse_source(src, filename="<test>")
    fn = next(f for f in mod.functions if f.name == name)
    cfg = lower_to_ssa(fn, mod)
    cg = CallGraph.build([mod])
    if_stmt = fn.node.body[0]
    assert _stmts_may_raise_at_runtime(
        if_stmt.body, mod, id(fn.node), cg, StubRegistry(), cfg
    ) is True
    res = find_check(analyze_source(src), "percentile_complexity", function=name)
    assert res.proof_basis is not ProofBasis.EXACT_SYMBOLIC_PROBABILITY


@pytest.mark.parametrize(
    ("name", "sig", "dist", "bound", "body"),
    [
        (
            "int_slice_ok",
            "p: float, xs: list[int]",
            "p=Uniform(0.0, 1.0), xs=ListDist(DiscreteUniform(1, 3), DiscreteUniform(0, 5))",
            'O("n")',
            "return xs[0:2]",
        ),
        (
            "range_listcomp_ok",
            "p: float, n: int",
            "p=Uniform(0.0, 1.0), n=DiscreteUniform(2, 2)",
            'O("n")',
            "return [i for i in range(n)]",
        ),
        (
            "range_setcomp_ok",
            "p: float, n: int",
            "p=Uniform(0.0, 1.0), n=DiscreteUniform(2, 2)",
            'O("n")',
            "return {i for i in range(n)}",
        ),
        (
            "range_dictcomp_ok",
            "p: float, n: int",
            "p=Uniform(0.0, 1.0), n=DiscreteUniform(2, 2)",
            'O("n")',
            "return {i: i + 1 for i in range(n)}",
        ),
    ],
)
def test_tier1a_allowlist_preserves_verified_exact_symbolic_positive_controls(
    name: str, sig: str, dist: str, bound: str, body: str
) -> None:
    src = f"""
from guarantees import input_dist, percentile_complexity
from guarantees.complexity import O
from guarantees.distributions import DiscreteUniform, ListDist, Uniform

@input_dist({dist})
@percentile_complexity(0.9, {bound})
def {name}({sig}) -> object:
    if p < 0.95:
        {body}
    return 0
"""
    res = find_check(analyze_source(src), "percentile_complexity", function=name)
    assert res.outcome is Outcome.VERIFIED
    assert res.proof_basis is ProofBasis.EXACT_SYMBOLIC_PROBABILITY
