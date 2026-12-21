"""Shared test helpers using marker comments instead of brittle magic line numbers."""

from __future__ import annotations

import re

from guarantees.analyzer.results import AnalysisReport, CheckResult


def marker_line(source: str, marker: str) -> int:
    """Return the 1-based line number containing an exact ``# <marker>`` comment tag."""
    pattern = re.compile(rf"#\s*{re.escape(marker)}(?:\s|$)")
    for lineno, line in enumerate(source.splitlines(), start=1):
        if pattern.search(line):
            return lineno
    raise AssertionError(f"Marker '# {marker}' not found in source fixture.")


def find_check(
    report: AnalysisReport,
    guarantee: str,
    *,
    function: str | None = None,
) -> CheckResult:
    """Return the unique CheckResult matching ``guarantee`` (and optional ``function``)."""
    matches = [
        r
        for r in report.results
        if r.guarantee == guarantee and (function is None or r.function == function or r.qualname == function)
    ]
    assert len(matches) == 1, (
        f"Expected 1 result for guarantee={guarantee!r}, function={function!r}; "
        f"got {len(matches)}: {[(r.qualname, r.guarantee, r.outcome.value, r.message) for r in report.results]}"
    )
    return matches[0]
