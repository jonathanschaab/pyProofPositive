"""Human-readable text and schema-versioned JSON reporters."""

from __future__ import annotations

import json
import os
import sys
from typing import TextIO

from guarantees.analyzer.results import AnalysisReport, CheckResult, Outcome
from guarantees.exceptions import safe_repr

_SYNTHETIC_GUARANTEES = frozenset({"parse", "decorator"})


def _supports_color(stream: TextIO | None = None) -> bool:
    if os.environ.get("NO_COLOR"):
        return False
    term = os.environ.get("TERM", "")
    if term.strip().lower() == "dumb":
        return False
    target = sys.stdout if stream is None else stream
    isatty = getattr(target, "isatty", None)
    return bool(isatty()) if callable(isatty) else False


def format_json(report: AnalysisReport, *, indent: int = 2) -> str:
    """Serialize ``report`` as strict RFC 8259 JSON (``schema_version: "1.0"``)."""
    return json.dumps(report.to_dict(), indent=indent, sort_keys=False, allow_nan=False)


def format_text(
    report: AnalysisReport,
    *,
    color: bool | None = None,
    verbose: bool = False,
    stream: TextIO | None = None,
) -> str:
    """Render a deterministic, ASCII-safe human-readable verification summary."""
    use_color = _supports_color(stream) if color is None else color

    def _badge(res: CheckResult) -> str:
        if res.outcome is Outcome.VERIFIED:
            label = (
                "VERIFIED (Statistically Verified)"
                if res.is_statistically_verified
                else "VERIFIED"
            )
            return f"\033[32m[{label}]\033[0m" if use_color else f"[{label}]"
        if res.outcome is Outcome.REFUTED:
            return "\033[31m[REFUTED]\033[0m" if use_color else "[REFUTED]"
        return "\033[33m[INCONCLUSIVE]\033[0m" if use_color else "[INCONCLUSIVE]"

    lines: list[str] = []
    for res in report.results:
        loc_txt = res.location.format_short()
        g_label = res.guarantee if res.guarantee in _SYNTHETIC_GUARANTEES else f"@{res.guarantee}"
        lines.append(f"{_badge(res)} {res.qualname} {g_label} ({loc_txt})")
        lines.append(f"  {res.message}")
        if res.counterexample is not None:
            inline = res.counterexample.format_inline()
            if inline:
                lines.append(f"  Counterexample: {inline}")
        if res.hints:
            for hint in res.hints:
                code_str = hint.code.value
                lines.append(f"  Hint [{code_str}] ({hint.location.format_short()}): {hint.message}")
                for sline in hint.suggestion.splitlines():
                    lines.append(f"    -> {sline}")
        if verbose and res.details:
            detail_str = ", ".join(f"{k}={safe_repr(v)}" for k, v in res.details.items())
            lines.append(f"  Details: {detail_str}")

    if report.warnings:
        if lines:
            lines.append("")
        for warn in report.warnings:
            lines.append(f"Warning: {warn}")

    s = report.summary
    check_word = "check" if s.total == 1 else "checks"
    stat_note = f" ({s.statistically_verified} statistically)" if s.statistically_verified else ""
    if lines:
        lines.append("")
    lines.append(
        f"Summary: {s.total} {check_word} -- "
        f"{s.verified} verified{stat_note}, "
        f"{s.refuted} refuted, "
        f"{s.inconclusive} inconclusive."
    )
    return "\n".join(lines)
