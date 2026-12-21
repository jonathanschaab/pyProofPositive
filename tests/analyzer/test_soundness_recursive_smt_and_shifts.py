"""Soundness tests for recursive SMT assume-guarantee termination and negative bit shifts."""

from __future__ import annotations

import pytest

from guarantees.analyzer.backends.smt_single import check_ensures, check_no_raise
from guarantees.analyzer.config import AnalyzerConfig
from guarantees.analyzer.engine import analyze_source
from guarantees.analyzer.parser import parse_source
from guarantees.analyzer.results import Outcome, ReasonCode
from guarantees.analyzer.stubs import StubRegistry
from guarantees.specs import GuaranteeKind
from tests.conftest import find_check


def test_self_recursive_false_ensures_not_verified_by_engine() -> None:
    src = """
from guarantees import ensures, no_raise

@ensures(lambda x, result: False)
@no_raise
def contradiction(x: int) -> int:
    return contradiction(x)
"""
    rep = analyze_source(src)
    r_ens = find_check(rep, "ensures", function="contradiction")
    r_nr = find_check(rep, "no_raise", function="contradiction")

    assert r_ens.outcome is Outcome.INCONCLUSIVE
    assert r_ens.outcome is not Outcome.VERIFIED
    assert r_nr.outcome is Outcome.INCONCLUSIVE
    assert r_nr.outcome is not Outcome.VERIFIED


def test_self_recursive_false_ensures_not_verified_directly_by_smt_backends() -> None:
    src = """
from guarantees import ensures, no_raise

@ensures(lambda x, result: False)
@no_raise
def contradiction(x: int) -> int:
    return contradiction(x)
"""
    mod = parse_source(src)
    fn = mod.functions[0]
    stubs = StubRegistry.load()
    ws = {fn.canonical_name: (fn, mod)}

    ens_spec = fn.get_guarantees(GuaranteeKind.ENSURES)[0]
    nr_spec = fn.get_guarantees(GuaranteeKind.NO_RAISE)[0]

    r_ens = check_ensures(fn, mod, ens_spec, stubs, workspace_funcs=ws)
    r_nr = check_no_raise(fn, mod, nr_spec, stubs, workspace_funcs=ws)

    assert r_ens.outcome is Outcome.INCONCLUSIVE
    assert r_ens.reason_code is ReasonCode.UNSUPPORTED_CONSTRUCT
    assert r_nr.outcome is Outcome.INCONCLUSIVE
    assert r_nr.reason_code is ReasonCode.UNSUPPORTED_CONSTRUCT


def test_mutual_recursion_without_terminates_cannot_prove_false_ensures() -> None:
    src = """
from guarantees import ensures, no_raise

@ensures(lambda x, result: False)
@no_raise
def ping(x: int) -> int:
    return pong(x)

@ensures(lambda x, result: False)
@no_raise
def pong(x: int) -> int:
    return ping(x)
"""
    rep = analyze_source(src)
    for fn_name in ("ping", "pong"):
        r_ens = find_check(rep, "ensures", function=fn_name)
        assert r_ens.outcome is Outcome.INCONCLUSIVE
        assert r_ens.reason_code is ReasonCode.UNVERIFIED_CALLEE_CONTRACT
        assert any("terminates" in h.message for h in r_ens.hints)


def test_terminating_self_recursive_function_verifies_smt_contracts() -> None:
    src = """
from guarantees import ensures, no_raise, terminates

@terminates
@no_raise
@ensures(lambda n, result: result >= 0)
def countdown(n: int) -> int:
    # decreases: n
    if n <= 0:
        return 0
    return countdown(n - 1)
"""
    rep = analyze_source(src)
    assert find_check(rep, "terminates", function="countdown").outcome is Outcome.VERIFIED
    assert find_check(rep, "no_raise", function="countdown").outcome is Outcome.VERIFIED
    assert find_check(rep, "ensures", function="countdown").outcome is Outcome.VERIFIED


def test_only_filter_still_verifies_terminates_on_recursive_cycle() -> None:
    src = """
from guarantees import no_raise, terminates

@terminates
@no_raise
def countdown(n: int) -> int:
    # decreases: n
    if n <= 0:
        return 0
    return countdown(n - 1)
"""
    rep = analyze_source(src, config=AnalyzerConfig(only_guarantees=frozenset({"no_raise"})))
    assert len(rep.results) == 1
    assert rep.results[0].guarantee == "no_raise"
    assert rep.results[0].outcome is Outcome.VERIFIED


@pytest.mark.parametrize(
    ("bad_decorator", "bad_kind", "preamble", "extra_body"),
    [
        ("@no_raise\n@returns(type=int, gt=0)", "returns", "", ""),
        ("@pure", "pure", "_count: int = 0\n", "    global _count\n    _count = n\n"),
    ],
    ids=["refuted_returns", "refuted_pure"],
)
def test_recursive_function_refuted_unrelated_guarantee_does_not_downgrade_non_smt_guarantees(
    bad_decorator: str,
    bad_kind: str,
    preamble: str,
    extra_body: str,
) -> None:
    src = f"""
from guarantees import O, complexity, no_raise, pure, returns, terminates

{preamble}
@terminates
@complexity(O("n"))
{bad_decorator}
def recurse(n: int) -> int:
    # decreases: n
{extra_body}    if n <= 0:
        return 0
    return recurse(n - 1)
"""
    rep = analyze_source(src)
    assert find_check(rep, bad_kind, function="recurse").outcome is Outcome.REFUTED
    assert find_check(rep, "terminates", function="recurse").outcome is Outcome.VERIFIED
    assert find_check(rep, "complexity", function="recurse").outcome is Outcome.VERIFIED


@pytest.mark.parametrize(
    "shift_expr",
    ["x << -1", "x >> -1"],
    ids=["lshift_neg", "rshift_neg"],
)
def test_caught_constant_negative_shift_verifies_no_raise(shift_expr: str) -> None:
    src = f"""
from guarantees import no_raise

@no_raise
def safe_neg_shift(x: int) -> int:
    try:
        return {shift_expr}
    except ValueError:
        return 0
"""
    rep = analyze_source(src)
    r = find_check(rep, "no_raise", function="safe_neg_shift")
    assert r.outcome is Outcome.VERIFIED


@pytest.mark.parametrize(
    "shift_expr",
    ["x << -1", "x >> -1"],
    ids=["lshift_neg", "rshift_neg"],
)
def test_uncaught_constant_negative_shift_refutes_no_raise(shift_expr: str) -> None:
    src = f"""
from guarantees import no_raise

@no_raise
def bad_neg_shift(x: int) -> int:
    return {shift_expr}
"""
    rep = analyze_source(src)
    r = find_check(rep, "no_raise", function="bad_neg_shift")
    assert r.outcome is Outcome.REFUTED
    assert r.reason_code is ReasonCode.DOMAIN_ERROR
