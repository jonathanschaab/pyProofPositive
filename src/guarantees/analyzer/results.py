"""Structured tri-state verification result schema (version 1.0)."""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

REPORT_SCHEMA_VERSION = "1.0"


class MissingBackendError(RuntimeError):
    """Raised when an optional verification backend (e.g. z3-solver) is unavailable."""


class Outcome(Enum):
    """Deterministic tri-state verification classification."""

    VERIFIED = "VERIFIED"
    REFUTED = "REFUTED"
    INCONCLUSIVE = "INCONCLUSIVE"


class ProofBasis(Enum):
    """How a verification outcome was established."""

    DEDUCTIVE_SMT = "DEDUCTIVE_SMT"
    DEDUCTIVE_EFFECT = "DEDUCTIVE_EFFECT"
    EXACT_SYMBOLIC_PROBABILITY = "EXACT_SYMBOLIC_PROBABILITY"
    STATISTICAL_SPRT = "STATISTICAL_SPRT"
    COUNTEREXAMPLE_SMT = "COUNTEREXAMPLE_SMT"
    COUNTEREXAMPLE_STATIC = "COUNTEREXAMPLE_STATIC"
    COUNTEREXAMPLE_SPRT = "COUNTEREXAMPLE_SPRT"
    GATEKEEPER_REJECTED = "GATEKEEPER_REJECTED"
    MISSING_STUB = "MISSING_STUB"
    UNPROVEN_SUBSET = "UNPROVEN_SUBSET"
    SOLVER_UNKNOWN = "SOLVER_UNKNOWN"
    SOLVER_TIMEOUT = "SOLVER_TIMEOUT"
    MISSING_BACKEND = "MISSING_BACKEND"


class ReasonCode(Enum):
    """Machine-readable diagnostic codes for refutations and inconclusive stops."""

    # Stage 1 / parse / spec diagnostics
    SYNTAX_ERROR = "SYNTAX_ERROR"
    INVALID_SPEC = "INVALID_SPEC"
    INVALID_ANNOTATION_COMMENT = "INVALID_ANNOTATION_COMMENT"
    SHADOWED_DECORATOR = "SHADOWED_DECORATOR"
    MISSING_BACKEND = "MISSING_BACKEND"

    # Stage 2 gatekeeper rejections
    DYNAMIC_EXEC = "DYNAMIC_EXEC"
    DYNAMIC_REFLECTION = "DYNAMIC_REFLECTION"
    STAR_ARGS = "STAR_ARGS"
    DYNAMIC_UNPACK = "DYNAMIC_UNPACK"
    UNANNOTATED_PARAM = "UNANNOTATED_PARAM"
    UNANNOTATED_RETURN = "UNANNOTATED_RETURN"
    BROAD_EXCEPT = "BROAD_EXCEPT"
    STAR_IMPORT = "STAR_IMPORT"
    SHADOWED_BUILTIN = "SHADOWED_BUILTIN"
    UNSUPPORTED_CONSTRUCT = "UNSUPPORTED_CONSTRUCT"
    MISSING_CALLEE_SPEC = "MISSING_CALLEE_SPEC"
    DYNAMIC_CALL = "DYNAMIC_CALL"
    ALIASING_UNSUPPORTED = "ALIASING_UNSUPPORTED"

    # Correctness, types & exceptions
    POSTCONDITION_FAILED = "POSTCONDITION_FAILED"
    RETURN_TYPE_MISMATCH = "RETURN_TYPE_MISMATCH"
    RETURN_BOUND_VIOLATED = "RETURN_BOUND_VIOLATED"
    RETURN_SET_VIOLATED = "RETURN_SET_VIOLATED"
    DIVISION_BY_ZERO = "DIVISION_BY_ZERO"
    INDEX_OUT_OF_BOUNDS = "INDEX_OUT_OF_BOUNDS"
    KEY_ERROR = "KEY_ERROR"
    NONE_DEREFERENCE = "NONE_DEREFERENCE"
    DOMAIN_ERROR = "DOMAIN_ERROR"
    OVERFLOW_ERROR = "OVERFLOW_ERROR"
    UNHANDLED_RAISE = "UNHANDLED_RAISE"
    CALLEE_PRECONDITION_FAILED = "CALLEE_PRECONDITION_FAILED"
    NAN_OR_INF = "NAN_OR_INF"

    # Loops, termination & resources
    MISSING_DECREASES = "MISSING_DECREASES"
    MISSING_INVARIANT = "MISSING_INVARIANT"
    INVALID_INVARIANT = "INVALID_INVARIANT"
    WEAK_INVARIANT = "WEAK_INVARIANT"
    NEGATIVE_RANK = "NEGATIVE_RANK"
    NON_DECREASING_RANK = "NON_DECREASING_RANK"
    NON_TERMINATING = "NON_TERMINATING"
    MUTATED_ITERABLE = "MUTATED_ITERABLE"
    COMPLEXITY_EXCEEDED = "COMPLEXITY_EXCEEDED"
    COMPLEXITY_UNPROVEN = "COMPLEXITY_UNPROVEN"
    MEMORY_EXCEEDED = "MEMORY_EXCEEDED"
    MEMORY_UNPROVEN = "MEMORY_UNPROVEN"
    BIGINT_GROWTH_UNBOUNDED = "BIGINT_GROWTH_UNBOUNDED"

    # Probabilistic
    PERCENTILE_VIOLATED = "PERCENTILE_VIOLATED"
    MISSING_DISTRIBUTION = "MISSING_DISTRIBUTION"
    UNSUPPORTED_DISTRIBUTION = "UNSUPPORTED_DISTRIBUTION"
    SPRT_UNDECIDED = "SPRT_UNDECIDED"
    EXEC_DISABLED = "EXEC_DISABLED"

    # Purity, effects & concurrency
    GLOBAL_READ = "GLOBAL_READ"
    GLOBAL_WRITE = "GLOBAL_WRITE"
    NONLOCAL_READ = "NONLOCAL_READ"
    NONLOCAL_WRITE = "NONLOCAL_WRITE"
    ARG_MUTATION = "ARG_MUTATION"
    IO_CALL = "IO_CALL"
    IMPURE_CALL = "IMPURE_CALL"
    NONDETERMINISTIC_OP = "NONDETERMINISTIC_OP"
    BLOCKING_CALL = "BLOCKING_CALL"
    UNBOUNDED_CPU_LOOP = "UNBOUNDED_CPU_LOOP"
    NOT_ASYNC_FUNCTION = "NOT_ASYNC_FUNCTION"
    UNSYNCHRONIZED_STATE = "UNSYNCHRONIZED_STATE"
    LOCK_ORDER_CYCLE = "LOCK_ORDER_CYCLE"
    SELF_DEADLOCK = "SELF_DEADLOCK"
    DYNAMIC_LOCK = "DYNAMIC_LOCK"
    UNMATCHED_LOCK = "UNMATCHED_LOCK"

    # Information flow & security
    SECRET_LEAK = "SECRET_LEAK"
    IMPLICIT_SECRET_LEAK = "IMPLICIT_SECRET_LEAK"
    SECRET_BRANCH = "SECRET_BRANCH"
    SECRET_INDEX = "SECRET_INDEX"
    SECRET_DIVISOR = "SECRET_DIVISOR"
    UNSANITIZED_SINK = "UNSANITIZED_SINK"
    UNKNOWN_PARAM = "UNKNOWN_PARAM"

    # Relational hyperproperties
    NOT_IDEMPOTENT = "NOT_IDEMPOTENT"
    NOT_MONOTONIC = "NOT_MONOTONIC"
    NOT_ANTI_MONOTONIC = "NOT_ANTI_MONOTONIC"
    ROUNDTRIP_FAILED = "ROUNDTRIP_FAILED"
    INVERSE_UNRESOLVED = "INVERSE_UNRESOLVED"
    REQUIRES_DETERMINISM = "REQUIRES_DETERMINISM"

    # Shapes & numerical stability
    SHAPE_MISMATCH = "SHAPE_MISMATCH"
    BROADCAST_INCOMPATIBLE = "BROADCAST_INCOMPATIBLE"
    MISSING_SHAPE_ANNOTATION = "MISSING_SHAPE_ANNOTATION"

    # Solver limits
    SOLVER_TIMEOUT = "SOLVER_TIMEOUT"
    SOLVER_UNKNOWN = "SOLVER_UNKNOWN"


@dataclass(frozen=True)
class SourceLocation:
    """Exact source span for a check, violation, or hint."""

    file: str
    line: int
    col: int = 0
    end_line: int | None = None
    end_col: int | None = None

    @classmethod
    def from_node(cls, file: str, node: ast.AST) -> SourceLocation:
        return cls(
            file=file,
            line=getattr(node, "lineno", 1),
            col=getattr(node, "col_offset", 0),
            end_line=getattr(node, "end_lineno", None),
            end_col=getattr(node, "end_col_offset", None),
        )

    def format_short(self) -> str:
        return f"{self.file}:{self.line}:{self.col + 1}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "file": self.file,
            "line": self.line,
            "col": self.col,
            "end_line": self.end_line,
            "end_col": self.end_col,
        }


@dataclass(frozen=True)
class Counterexample:
    """Concrete witness demonstrating a guarantee violation (Outcome B)."""

    inputs: dict[str, Any] = field(default_factory=dict)
    violating_value: Any = None
    exception_type: str | None = None
    branch_path: tuple[str, ...] = ()
    witness_pair: dict[str, Any] | None = None

    def format_inline(self) -> str:
        parts: list[str] = []
        if self.inputs:
            parts.append(", ".join(f"{k} = {v!r}" for k, v in self.inputs.items()))
        if self.witness_pair:
            parts.append(", ".join(f"{k} = {v!r}" for k, v in self.witness_pair.items()))
        if self.exception_type:
            parts.append(f"raises {self.exception_type}")
        if self.violating_value is not None:
            parts.append(f"value = {self.violating_value!r}")
        if self.branch_path:
            parts.append("path: " + " -> ".join(self.branch_path))
        return "; ".join(parts)

    def to_dict(self) -> dict[str, Any]:
        return {
            "inputs": {k: _json_safe(v) for k, v in self.inputs.items()},
            "violating_value": _json_safe(self.violating_value),
            "exception_type": self.exception_type,
            "branch_path": list(self.branch_path),
            "witness_pair": (
                {k: _json_safe(v) for k, v in self.witness_pair.items()}
                if self.witness_pair is not None
                else None
            ),
        }


@dataclass(frozen=True)
class Hint:
    """Actionable diagnostic guidance when a guarantee cannot be verified."""

    code: ReasonCode
    message: str
    location: SourceLocation
    suggestion: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code.value,
            "message": self.message,
            "location": self.location.to_dict(),
            "suggestion": self.suggestion,
        }


@dataclass(frozen=True)
class CheckResult:
    """Outcome of verifying a single guarantee attached to a function."""

    function: str
    qualname: str
    guarantee: str
    outcome: Outcome
    proof_basis: ProofBasis
    message: str
    location: SourceLocation
    reason_code: ReasonCode | None = None
    counterexample: Counterexample | None = None
    hints: tuple[Hint, ...] = ()
    details: dict[str, Any] = field(default_factory=dict)

    @property
    def is_statistically_verified(self) -> bool:
        return (
            self.outcome is Outcome.VERIFIED
            and self.proof_basis is ProofBasis.STATISTICAL_SPRT
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "function": self.function,
            "qualname": self.qualname,
            "guarantee": self.guarantee,
            "outcome": self.outcome.value,
            "proof_basis": self.proof_basis.value,
            "reason_code": self.reason_code.value if self.reason_code is not None else None,
            "message": self.message,
            "location": self.location.to_dict(),
            "counterexample": (
                self.counterexample.to_dict() if self.counterexample is not None else None
            ),
            "hints": [h.to_dict() for h in self.hints],
            "details": {k: _json_safe(v) for k, v in self.details.items()},
        }


@dataclass(frozen=True)
class ReportSummary:
    """Aggregate outcome counters across an analysis run."""

    total: int
    verified: int
    statistically_verified: int
    refuted: int
    inconclusive: int

    @classmethod
    def from_results(cls, results: tuple[CheckResult, ...]) -> ReportSummary:
        verified = sum(1 for r in results if r.outcome is Outcome.VERIFIED)
        stat_ver = sum(1 for r in results if r.is_statistically_verified)
        refuted = sum(1 for r in results if r.outcome is Outcome.REFUTED)
        inconclusive = sum(1 for r in results if r.outcome is Outcome.INCONCLUSIVE)
        return cls(
            total=len(results),
            verified=verified,
            statistically_verified=stat_ver,
            refuted=refuted,
            inconclusive=inconclusive,
        )

    def to_dict(self) -> dict[str, int]:
        return {
            "total": self.total,
            "verified": self.verified,
            "statistically_verified": self.statistically_verified,
            "refuted": self.refuted,
            "inconclusive": self.inconclusive,
        }


@dataclass(frozen=True)
class AnalysisReport:
    """Top-level report returned by the analyzer API and JSON serializer."""

    schema_version: str
    results: tuple[CheckResult, ...]
    summary: ReportSummary
    warnings: tuple[str, ...] = ()

    @classmethod
    def create(
        cls,
        results: list[CheckResult] | tuple[CheckResult, ...],
        warnings: list[str] | tuple[str, ...] = (),
    ) -> AnalysisReport:
        res_tuple = tuple(results)
        return cls(
            schema_version=REPORT_SCHEMA_VERSION,
            results=res_tuple,
            summary=ReportSummary.from_results(res_tuple),
            warnings=tuple(warnings),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "summary": self.summary.to_dict(),
            "results": [r.to_dict() for r in self.results],
            "warnings": list(self.warnings),
        }

    def exit_code(self, fail_on: str = "inconclusive") -> int:
        """Compute deterministic CLI exit code.

        - ``1`` when any check is ``REFUTED``
        - ``2`` when no check is ``REFUTED``, at least one is ``INCONCLUSIVE``,
          and ``fail_on == "inconclusive"``
        - ``0`` otherwise
        """
        if self.summary.refuted > 0:
            return 1
        if self.summary.inconclusive > 0 and fail_on == "inconclusive":
            return 2
        return 0


def _json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if value != value:  # NaN
            return "NaN"
        if value == float("inf"):
            return "Infinity"
        if value == float("-inf"):
            return "-Infinity"
        return value
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    return repr(value)
