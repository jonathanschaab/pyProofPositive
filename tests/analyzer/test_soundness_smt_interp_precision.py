"""Regression tests for roundtrip workspace normalization, Optional numeric @returns bounds, and interpreter str.replace/constant precision."""

from __future__ import annotations

import pytest

from guarantees.analyzer.backends.ir_interpreter import (
    InterpreterUnsupportedError,
    run_safe_sample,
)
from guarantees.analyzer.backends.smt_relational import check_roundtrip
from guarantees.analyzer.callgraph import CallGraph
from guarantees.analyzer.engine import analyze_source
from guarantees.analyzer.parser import parse_source
from guarantees.analyzer.results import Outcome, ReasonCode
from guarantees.analyzer.stubs import StubRegistry
from guarantees.complexity import O
from guarantees.specs import GuaranteeKind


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
# 1. Bare ParsedFunction values in check_roundtrip workspace_funcs
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("decode_body", "expected_outcome", "expected_reason"),
    [
        ("return y - 1", Outcome.VERIFIED, None),
        (
            "def inner(v: int) -> int:\n        return v - 1\n    return inner(y)",
            Outcome.INCONCLUSIVE,
            ReasonCode.UNSUPPORTED_CONSTRUCT,
        ),
    ],
)
def test_check_roundtrip_accepts_bare_parsed_function_workspace_map(
    decode_body: str,
    expected_outcome: Outcome,
    expected_reason: ReasonCode | None,
) -> None:
    src = f"""
from guarantees import roundtrip

def decode(y: int) -> int:
    {decode_body}

@roundtrip(decode)
def encode(x: int) -> int:
    return x + 1
"""
    mod = parse_source(src, filename="rt_mod.py", module_name="rt_mod")
    callgraph = CallGraph.build([mod])
    stubs = StubRegistry.load()
    encode_fn = next(f for f in mod.functions if f.name == "encode")
    decode_fn = next(f for f in mod.functions if f.name == "decode")
    rt_spec = encode_fn.get_guarantees(GuaranteeKind.ROUNDTRIP)[0]

    res = check_roundtrip(
        encode_fn,
        mod,
        rt_spec,
        callgraph,
        stubs,
        workspace_funcs={"rt_mod.decode": decode_fn},
    )
    assert res.outcome is expected_outcome, res
    if expected_reason is not None:
        assert res.reason_code is expected_reason, res


# ---------------------------------------------------------------------------
# 2. @returns numeric bounds on Optional[int] / Optional[float]
# ---------------------------------------------------------------------------


def test_optional_int_returns_ge_zero_verifies_callee_and_caller() -> None:
    src = """
from guarantees import ensures, no_raise, returns

@no_raise
@returns(ge=0)
def nonneg(x: int) -> int | None:
    return x if x >= 0 else 0

@ensures(lambda x, result: result >= 0)
def use_nonneg(x: int) -> int:
    val = nonneg(x)
    assert val is not None
    return val
"""
    report = analyze_source(src)
    assert _find_check(report, "returns", function="nonneg").outcome is Outcome.VERIFIED
    assert _find_check(report, "ensures", function="use_nonneg").outcome is Outcome.VERIFIED


def test_optional_int_returns_ge_zero_proves_not_none_at_caller() -> None:
    src = """
from guarantees import ensures, no_raise, returns

@no_raise
@returns(ge=0)
def nonneg(x: int) -> int | None:
    return x if x >= 0 else 0

@ensures(lambda x, result: result is not None and result >= 0)
def use_nonneg(x: int) -> int | None:
    return nonneg(x)
"""
    report = analyze_source(src)
    assert _find_check(report, "returns", function="nonneg").outcome is Outcome.VERIFIED
    assert _find_check(report, "ensures", function="use_nonneg").outcome is Outcome.VERIFIED


@pytest.mark.parametrize("ret_ann", ["int | None", "float | None"])
def test_optional_numeric_returns_ge_zero_refutes_none(ret_ann: str) -> None:
    src = f"""
from guarantees import returns

@returns(ge=0)
def maybe_none(x: int) -> {ret_ann}:
    if x < 0:
        return None
    return 0
"""
    report = analyze_source(src)
    res = _find_check(report, "returns", function="maybe_none")
    assert res.outcome is Outcome.REFUTED, res


# ---------------------------------------------------------------------------
# 3. str.replace pattern length metering and Big-O tracking
# ---------------------------------------------------------------------------


def test_percentile_complexity_str_replace_variable_pattern_not_verified() -> None:
    src = """
from guarantees import O, input_dist, percentile_complexity
from guarantees.distributions import DiscreteUniform

@input_dist(n=DiscreteUniform(3, 6))
@percentile_complexity(0.95, O("n"))
def strip_pat(n: int) -> str:
    s: str = "a" * n
    pat: str = "b" * n
    return s.replace(pat, "")
"""
    report = analyze_source(src)
    res = _find_check(report, "percentile_complexity", function="strip_pat")
    assert res.outcome is Outcome.REFUTED, res


def test_percentile_complexity_str_replace_constant_pattern_verified() -> None:
    src = """
from guarantees import O, input_dist, percentile_complexity
from guarantees.distributions import DiscreteUniform

@input_dist(n=DiscreteUniform(3, 6))
@percentile_complexity(0.95, O("n"))
def swap_char(n: int) -> str:
    s: str = "a" * n
    return s.replace("a", "b")
"""
    report = analyze_source(src)
    res = _find_check(report, "percentile_complexity", function="swap_char")
    assert res.outcome is Outcome.VERIFIED, res


def test_ir_interpreter_str_replace_meters_pattern_length() -> None:
    src = """
def strip_pat(s: str, pat: str) -> str:
    return s.replace(pat, "")
"""
    mod = parse_source(src, filename="rep_mod.py", module_name="rep_mod")
    fn = next(f for f in mod.functions if f.name == "strip_pat")
    callgraph = CallGraph.build([mod])
    stubs = StubRegistry.load()
    short_trace = run_safe_sample(
        fn, mod, {"s": "a" * 20, "pat": "b"}, {"s": "n", "pat": "m"}, callgraph, stubs
    )
    long_trace = run_safe_sample(
        fn, mod, {"s": "a" * 20, "pat": "b" * 15}, {"s": "n", "pat": "m"}, callgraph, stubs
    )
    assert long_trace.ticks >= short_trace.ticks + 20 * (15 - 1)
    assert long_trace.executed_complexity == O("m * n")


# ---------------------------------------------------------------------------
# 4. Module-level immutable constants in IR interpreter without --allow-exec
# ---------------------------------------------------------------------------


def test_percentile_complexity_reads_module_immutable_constant_without_exec() -> None:
    src = """
from guarantees import O, input_dist, percentile_complexity
from guarantees.distributions import DiscreteUniform

LIMIT = 10
NEG_OFFSET: int = -2

@input_dist(n=DiscreteUniform(0, 5))
@percentile_complexity(0.95, O("1"))
def bounded_add(n: int) -> int:
    return n + LIMIT + NEG_OFFSET
"""
    report = analyze_source(src)
    res = _find_check(report, "percentile_complexity", function="bounded_add")
    assert res.outcome is Outcome.VERIFIED, res
    assert res.reason_code is not ReasonCode.EXEC_DISABLED, res


def test_ir_interpreter_does_not_leak_global_constant_over_unbound_local() -> None:
    src = """
LIMIT = 10

def f() -> int:
    x = LIMIT
    LIMIT = 5
    return x
"""
    mod = parse_source(src, filename="shadow_const.py", module_name="shadow_const")
    fn = next(f for f in mod.functions if f.name == "f")
    callgraph = CallGraph.build([mod])
    stubs = StubRegistry.load()
    with pytest.raises(InterpreterUnsupportedError):
        run_safe_sample(fn, mod, {}, {}, callgraph, stubs)
