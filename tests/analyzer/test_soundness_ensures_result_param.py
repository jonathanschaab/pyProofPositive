"""Static analysis tests rejecting @ensures on functions with a 'result' parameter."""

from __future__ import annotations

import pytest

from guarantees.analyzer import Outcome, ReasonCode, analyze_source
from guarantees.analyzer.parser import parse_source
from tests.conftest import find_check


@pytest.mark.parametrize(
    "signature",
    [
        "def f(result: int) -> int:",
        "def f(result: int, /) -> int:",
        "def f(*, result: int) -> int:",
    ],
    ids=["positional_or_keyword", "positional_only", "keyword_only"],
)
def test_ensures_with_result_parameter_reports_invalid_spec(signature: str) -> None:
    src = f"""
from guarantees import ensures

@ensures(lambda result: result > 0)
{signature}
    return result + 1
"""
    report = analyze_source(src)
    res = find_check(report, "decorator", function="f")
    assert res.outcome is Outcome.INCONCLUSIVE
    assert res.reason_code is ReasonCode.INVALID_SPEC
    assert "reserved for the return value" in res.message
    ensures_line = next(
        idx for idx, line in enumerate(src.splitlines(), start=1) if line.startswith("@ensures")
    )
    assert res.location.line == ensures_line


def test_parser_records_invalid_spec_for_ensures_with_result_parameter() -> None:
    src = """
from guarantees import ensures

@ensures(lambda result: result >= 0)
def compute(x: int, *, result: int) -> int:
    return x + result
"""
    parsed = parse_source(src)
    fn = parsed.functions_by_qualname["compute"]
    assert len(fn.diagnostics) == 1
    diag = fn.diagnostics[0]
    assert diag.code is ReasonCode.INVALID_SPEC
    assert "result" in diag.message


def test_ensures_without_result_parameter_verifies() -> None:
    src = """
from guarantees import ensures

@ensures(lambda x, result: result == x + 1)
def inc(x: int) -> int:
    return x + 1
"""
    res = find_check(analyze_source(src), "ensures", function="inc")
    assert res.outcome is Outcome.VERIFIED
