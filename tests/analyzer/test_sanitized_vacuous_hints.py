"""Tests for vacuous @sanitized verification hints and mismatched sink reporting."""

from __future__ import annotations

import pytest

from guarantees.analyzer import Outcome, ProofBasis, ReasonCode, analyze_source
from tests.conftest import find_check


def test_sanitized_vacuous_reports_mismatched_workspace_sink() -> None:
    src = """
from guarantees import sanitized, sink

@sink("html")
def render_html(body: str) -> str:
    return body

@sanitized(arg="q", sink="sql")
def handle_query(q: str) -> str:
    return render_html(q)
"""
    res = find_check(analyze_source(src), "sanitized", function="handle_query")
    assert res.outcome is Outcome.VERIFIED
    assert res.proof_basis is ProofBasis.DEDUCTIVE_EFFECT
    assert res.details["vacuous"] is True
    assert res.details["sinks_reached"] == 0
    assert res.details["other_sinks_reached"] == ["html"]
    assert "'html'" in res.message
    assert "'sql'" in res.message
    assert len(res.hints) == 1
    hint = res.hints[0]
    assert hint.code is ReasonCode.INVALID_SPEC
    assert "'html'" in hint.message
    assert "'sql'" in hint.message
    assert "'html'" in hint.suggestion
    assert "'sql'" in hint.suggestion


@pytest.mark.parametrize(
    ("fn_name", "src", "expected_other"),
    [
        (
            "stub_sink_mismatch",
            """
import os
from guarantees import sanitized

@sanitized(arg="q", sink="sql")
def stub_sink_mismatch(q: str) -> int:
    return os.system(q)
""",
            ["shell"],
        ),
        (
            "workspace_callback_sink_mismatch",
            """
from guarantees import sanitized, sink

@sink("html")
def render_item(item: str) -> str:
    return item

@sanitized(arg="q", sink="sql")
def workspace_callback_sink_mismatch(q: str) -> list[str]:
    return sorted([q], key=render_item)
""",
            ["html"],
        ),
        (
            "stub_callback_sink_mismatch",
            """
import os
from guarantees import sanitized

@sanitized(arg="q", sink="sql")
def stub_callback_sink_mismatch(q: str) -> list[str]:
    return sorted([q], key=os.system)
""",
            ["shell"],
        ),
        (
            "multiple_mismatched_sinks_sorted",
            """
import os
from guarantees import sanitized, sink

@sink("html")
def render_html(body: str) -> str:
    return body

@sanitized(arg="q", sink="sql")
def multiple_mismatched_sinks_sorted(q: str) -> int:
    render_html(q)
    return os.system(q)
""",
            ["html", "shell"],
        ),
    ],
)
def test_sanitized_vacuous_reports_other_sinks_across_call_forms(
    fn_name: str,
    src: str,
    expected_other: list[str],
) -> None:
    res = find_check(analyze_source(src), "sanitized", function=fn_name)
    assert res.outcome is Outcome.VERIFIED
    assert res.proof_basis is ProofBasis.DEDUCTIVE_EFFECT
    assert res.details["vacuous"] is True
    assert res.details["sinks_reached"] == 0
    assert res.details["other_sinks_reached"] == expected_other
    assert len(res.hints) == 1
    assert res.hints[0].code is ReasonCode.INVALID_SPEC
    for sk in expected_other:
        assert repr(sk) in res.hints[0].message
        assert repr(sk) in res.message


def test_sanitized_vacuous_without_any_sink_omits_other_sinks_reached() -> None:
    src = """
from guarantees import sanitized

@sanitized(arg="q", sink="sql")
def no_sink_called(q: str) -> str:
    return q.strip()
"""
    res = find_check(analyze_source(src), "sanitized", function="no_sink_called")
    assert res.outcome is Outcome.VERIFIED
    assert res.proof_basis is ProofBasis.DEDUCTIVE_EFFECT
    assert res.details["vacuous"] is True
    assert res.details["sinks_reached"] == 0
    assert "other_sinks_reached" not in res.details
    assert len(res.hints) == 1
    assert res.hints[0].code is ReasonCode.INVALID_SPEC
    assert "reached other sink kind(s)" not in res.hints[0].message


def test_sanitized_unsanitized_matching_sink_refutes() -> None:
    src = """
from guarantees import sanitized, sink

@sink("sql")
def exec_sql(query: str) -> str:
    return query

@sanitized(arg="q", sink="sql")
def unsafe_query(q: str) -> str:
    return exec_sql(q)
"""
    res = find_check(analyze_source(src), "sanitized", function="unsafe_query")
    assert res.outcome is Outcome.REFUTED
    assert res.proof_basis is ProofBasis.COUNTEREXAMPLE_STATIC
    assert res.reason_code is ReasonCode.UNSANITIZED_SINK


def test_sanitized_matching_sink_via_sanitizer_verifies_non_vacuously() -> None:
    src = """
from guarantees import sanitized, sanitizer, sink

@sanitizer(sink="sql")
def escape_sql(raw: str) -> str:
    return raw

@sink("sql")
def exec_sql(query: str) -> str:
    return query

@sanitized(arg="q", sink="sql")
def safe_query(q: str) -> str:
    return exec_sql(escape_sql(q))
"""
    res = find_check(analyze_source(src), "sanitized", function="safe_query")
    assert res.outcome is Outcome.VERIFIED
    assert res.proof_basis is ProofBasis.DEDUCTIVE_EFFECT
    assert res.details["sinks_reached"] == 1
    assert "vacuous" not in res.details
    assert "other_sinks_reached" not in res.details
    assert res.hints == ()


def test_sanitized_other_sinks_do_not_increment_target_sinks_reached() -> None:
    src = """
import os
from guarantees import sanitized, sanitizer, sink

@sanitizer(sink="sql")
def escape_sql(raw: str) -> str:
    return raw

@sink("sql")
def exec_sql(query: str) -> str:
    return query

@sink("html")
def render_html(body: str) -> str:
    return body

@sanitized(arg="q", sink="sql")
def mixed_sinks(q: str) -> str:
    render_html(q)
    os.system(q)
    return exec_sql(escape_sql(q))
"""
    res = find_check(analyze_source(src), "sanitized", function="mixed_sinks")
    assert res.outcome is Outcome.VERIFIED
    assert res.proof_basis is ProofBasis.DEDUCTIVE_EFFECT
    assert res.details["sinks_reached"] == 1
    assert "vacuous" not in res.details
    assert "other_sinks_reached" not in res.details
    assert res.hints == ()
