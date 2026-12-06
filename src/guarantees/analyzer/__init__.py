"""Static verification engine for pyProofPositive (``guarantees.analyzer``)."""

from __future__ import annotations

from guarantees.analyzer.config import AnalyzerConfig, ConfigError, FailOn
from guarantees.analyzer.engine import analyze_file, analyze_paths, analyze_source
from guarantees.analyzer.reporter import format_json, format_text
from guarantees.analyzer.results import (
    REPORT_SCHEMA_VERSION,
    AnalysisReport,
    CheckResult,
    Counterexample,
    Hint,
    MissingBackendError,
    Outcome,
    ProofBasis,
    ReasonCode,
    ReportSummary,
    SourceLocation,
)

__all__ = [
    "REPORT_SCHEMA_VERSION",
    "AnalysisReport",
    "AnalyzerConfig",
    "CheckResult",
    "ConfigError",
    "Counterexample",
    "FailOn",
    "Hint",
    "MissingBackendError",
    "Outcome",
    "ProofBasis",
    "ReasonCode",
    "ReportSummary",
    "SourceLocation",
    "analyze_file",
    "analyze_paths",
    "analyze_source",
    "format_json",
    "format_text",
]
