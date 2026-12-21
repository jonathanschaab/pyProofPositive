"""Tests for loop freshness preservation on fresh containers and decorator diagnostic dedup."""

from __future__ import annotations

import pytest

from guarantees.analyzer import Outcome, ProofBasis, ReasonCode, analyze_source
from tests.conftest import find_check


@pytest.mark.parametrize(
    ("fn_name", "body"),
    [
        (
            "grow_append",
            """\
    out: list[int] = []
    for i in range(n):
        out.append(i)
    return out""",
        ),
        (
            "grow_extend",
            """\
    out: list[int] = []
    for i in range(n):
        out.extend([i, i + 1])
    return out""",
        ),
    ],
)
def test_loop_fresh_container_growth_refutes_fixed_memory_bound(
    fn_name: str,
    body: str,
) -> None:
    src = f"""\
from guarantees import max_memory

@max_memory(bytes=512)
def {fn_name}(n: int) -> list[int]:
{body}
"""
    report = analyze_source(src)
    res = find_check(report, "max_memory", function=fn_name)
    assert res.outcome is Outcome.REFUTED
    assert res.reason_code is ReasonCode.MEMORY_EXCEEDED


@pytest.mark.parametrize(
    ("fn_name", "body"),
    [
        (
            "grow_and_clear",
            """\
    out: list[int] = []
    for i in range(n):
        out.append(i)
        out.clear()
    return out""",
        ),
        (
            "grow_and_pop",
            """\
    out: list[int] = []
    for i in range(n):
        out.append(i)
        out.pop()
    return out""",
        ),
    ],
)
def test_loop_shrunk_or_reassigned_container_does_not_falsely_refute(
    fn_name: str,
    body: str,
) -> None:
    src = f"""\
from guarantees import max_memory

@max_memory(bytes=512)
def {fn_name}(n: int) -> list[int]:
{body}
"""
    report = analyze_source(src)
    res = find_check(report, "max_memory", function=fn_name)
    assert res.outcome is not Outcome.REFUTED


def test_loop_reassigned_to_param_discards_fresh_container_lower_bound() -> None:
    src = """\
from guarantees import max_memory

@max_memory(bytes=512)
def reassigned_to_param(n: int, other: list[int]) -> list[int]:
    out: list[int] = []
    for i in range(n):
        out = other
        out.append(i)
    return out
"""
    report = analyze_source(src)
    res = find_check(report, "max_memory", function="reassigned_to_param")
    assert res.outcome is not Outcome.REFUTED


def test_malformed_decorator_with_surviving_pure_reports_once_on_decorator() -> None:
    src = """\
from guarantees import pure, returns

@returns()
@pure
def f(x: int) -> int:
    return x + 1
"""
    report = analyze_source(src)
    f_results = [r for r in report.results if r.function == "f"]
    assert len(f_results) == 1
    res = f_results[0]
    assert res.guarantee == "decorator"
    assert res.outcome is Outcome.INCONCLUSIVE
    assert res.proof_basis is ProofBasis.GATEKEEPER_REJECTED
    assert not any(r.guarantee == "pure" for r in f_results)


def test_malformed_decorator_alone_surfaces_decorator_result() -> None:
    src = """\
from guarantees import returns

@returns()
def f(x: int) -> int:
    return x + 1
"""
    report = analyze_source(src)
    f_results = [r for r in report.results if r.function == "f"]
    assert len(f_results) == 1
    res = f_results[0]
    assert res.guarantee == "decorator"
    assert res.outcome is Outcome.INCONCLUSIVE


def test_malformed_decorator_with_metadata_only_survivor_surfaces_decorator_result() -> None:
    src = """\
from guarantees import returns, sanitizer

@returns()
@sanitizer("sql")
def f(s: str) -> str:
    return s
"""
    report = analyze_source(src)
    f_results = [r for r in report.results if r.function == "f"]
    assert len(f_results) == 1
    res = f_results[0]
    assert res.guarantee == "decorator"
    assert res.outcome is Outcome.INCONCLUSIVE
