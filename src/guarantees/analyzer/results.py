"""Structured tri-state verification result schema (version 1.0)."""

from __future__ import annotations

import ast
import json
import sys
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum, StrEnum
from types import MappingProxyType
from typing import Any

from guarantees.exceptions import safe_repr
from guarantees.specs import UNSET

REPORT_SCHEMA_VERSION = "1.0"


class MissingBackendError(RuntimeError):
    """Raised when an optional verification backend (e.g. z3-solver) is unavailable."""


class FailOn(StrEnum):
    """CLI failure threshold policy."""

    INCONCLUSIVE = "inconclusive"
    REFUTED = "refuted"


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
    UNVERIFIED_CALLEE_CONTRACT = "UNVERIFIED_CALLEE_CONTRACT"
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


@dataclass(frozen=True, slots=True)
class SourceLocation:
    """Exact source span for a check, violation, or hint.

    ``line`` and ``end_line`` are 1-based line numbers. ``col`` and ``end_col``
    follow Python AST semantics and store **0-based** UTF-8 byte column offsets
    (serialized verbatim in :meth:`to_dict`), whereas :meth:`format_short`
    displays human-readable **1-based** columns (``col + 1``).
    """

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
        """Render ``file:line:column`` with 1-based line and column indices."""
        return f"{self.file}:{self.line}:{self.col + 1}"

    def to_dict(self) -> dict[str, Any]:
        """Serialize with 1-based lines and 0-based AST column offsets."""
        return {
            "file": self.file,
            "line": self.line,
            "col": self.col,
            "end_line": self.end_line,
            "end_col": self.end_col,
        }


@dataclass(frozen=True, slots=True)
class Counterexample:
    """Immutable concrete witness demonstrating a guarantee violation (Outcome B)."""

    inputs: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))
    violating_value: Any = UNSET
    exception_type: str | None = None
    branch_path: tuple[str, ...] = ()
    witness_pair: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.inputs, MappingProxyType):
            object.__setattr__(self, "inputs", MappingProxyType(dict(self.inputs)))
        if self.witness_pair is not None and not isinstance(self.witness_pair, MappingProxyType):
            object.__setattr__(self, "witness_pair", MappingProxyType(dict(self.witness_pair)))

    def format_inline(self) -> str:
        parts: list[str] = []
        if self.inputs:
            parts.append(", ".join(f"{k} = {safe_repr(v)}" for k, v in self.inputs.items()))
        if self.witness_pair:
            parts.append(", ".join(f"{k} = {safe_repr(v)}" for k, v in self.witness_pair.items()))
        if self.exception_type:
            parts.append(f"raises {self.exception_type}")
        if self.violating_value is not UNSET:
            parts.append(f"value = {safe_repr(self.violating_value)}")
        if self.branch_path:
            parts.append("path: " + " -> ".join(self.branch_path))
        return "; ".join(parts)

    def to_dict(self) -> dict[str, Any]:
        return {
            "inputs": _json_safe_mapping(self.inputs, set()),
            "violating_value": (
                None if self.violating_value is UNSET else _json_safe(self.violating_value)
            ),
            "exception_type": self.exception_type,
            "branch_path": list(self.branch_path),
            "witness_pair": (
                _json_safe_mapping(self.witness_pair, set())
                if self.witness_pair is not None
                else None
            ),
        }


@dataclass(frozen=True, slots=True)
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


@dataclass(frozen=True, slots=True)
class CheckResult:
    """Immutable outcome of verifying a single guarantee attached to a function."""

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
    details: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))

    def __post_init__(self) -> None:
        if not isinstance(self.details, MappingProxyType):
            object.__setattr__(self, "details", MappingProxyType(dict(self.details)))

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
            "details": _json_safe_mapping(self.details, set()),
        }


@dataclass(frozen=True, slots=True)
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


@dataclass(frozen=True, slots=True)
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

    def exit_code(self, fail_on: str | FailOn = FailOn.INCONCLUSIVE) -> int:
        """Compute deterministic CLI exit code.

        - ``1`` when any check is ``REFUTED``
        - ``2`` when no check is ``REFUTED``, at least one is ``INCONCLUSIVE``,
          and ``fail_on`` is ``FailOn.INCONCLUSIVE`` (``"inconclusive"``)
        - ``0`` otherwise

        Raises :class:`ValueError` if ``fail_on`` is not a recognized policy.
        """
        if isinstance(fail_on, FailOn):
            policy = fail_on
        elif isinstance(fail_on, str):
            try:
                policy = FailOn(fail_on)
            except ValueError as exc:
                raise ValueError(
                    f"Invalid fail_on policy {fail_on!r}; expected 'inconclusive' or 'refuted'."
                ) from exc
        else:
            raise ValueError(
                f"Invalid fail_on policy {fail_on!r}; expected FailOn, 'inconclusive', or 'refuted'."
            )
        if self.summary.refuted > 0:
            return 1
        if self.summary.inconclusive > 0 and policy is FailOn.INCONCLUSIVE:
            return 2
        return 0


def _safe_int_json(value: int) -> int | str:
    limit = sys.get_int_max_str_digits()
    if limit > 0:
        # Upper estimate: bit_length * log10(2) + 1
        est_digits = (value.bit_length() * 30103) // 100000 + 1
        if est_digits >= limit:
            try:
                text = str(value)
            except ValueError:
                return safe_repr(value)
            if len(text) > limit:
                return safe_repr(value)
    return value


def _json_safe_key(key: Any) -> str:
    if isinstance(key, str):
        return key
    if isinstance(key, int) and not isinstance(key, bool):
        conv = _safe_int_json(key)
        return str(conv)
    return safe_repr(key)


def _json_safe_mapping(mapping: Mapping[Any, Any], seen: set[int]) -> dict[str, Any]:
    obj_id = id(mapping)
    if obj_id in seen:
        return {"<cycle>": "<cycle>"}
    seen.add(obj_id)
    try:
        raw_items = list(mapping.items())
        base_keys = [_json_safe_key(k) for k, _ in raw_items]
        counts: dict[str, int] = {}
        for bk in base_keys:
            counts[bk] = counts.get(bk, 0) + 1
        out: dict[str, Any] = {}
        # Reserve every unambiguous serialized key up front so generated
        # disambiguation names can never overwrite a literal key.
        used: set[str] = {bk for bk in base_keys if counts[bk] == 1}
        for (orig_k, orig_v), bk in zip(raw_items, base_keys):
            if counts[bk] == 1:
                final_k = bk
            else:
                final_k = f"{type(orig_k).__name__}:{bk}"
                suffix = 1
                while final_k in used:
                    final_k = f"{type(orig_k).__name__}:{bk}#{suffix}"
                    suffix += 1
                used.add(final_k)
            out[final_k] = _json_safe(orig_v, _seen=seen)
        return out
    finally:
        seen.discard(obj_id)


def _json_safe(value: Any, *, _seen: set[int] | None = None) -> Any:
    seen = _seen if _seen is not None else set()
    if value is UNSET or value is None or isinstance(value, (bool, str)):
        return None if value is UNSET else value
    if isinstance(value, int):
        return _safe_int_json(value)
    if isinstance(value, float):
        if value != value:  # NaN
            return "NaN"
        if value == float("inf"):
            return "Infinity"
        if value == float("-inf"):
            return "-Infinity"
        return value
    if isinstance(value, (list, tuple)):
        obj_id = id(value)
        if obj_id in seen:
            return "<cycle>"
        seen.add(obj_id)
        try:
            return [_json_safe(item, _seen=seen) for item in value]
        finally:
            seen.discard(obj_id)
    if isinstance(value, (set, frozenset)):
        obj_id = id(value)
        if obj_id in seen:
            return "<cycle>"
        seen.add(obj_id)
        try:
            items = [_json_safe(item, _seen=seen) for item in value]
            return sorted(
                items,
                key=lambda x: (type(x).__name__, json.dumps(x, sort_keys=True, allow_nan=False)),
            )
        finally:
            seen.discard(obj_id)
    if isinstance(value, Mapping):
        return _json_safe_mapping(value, seen)
    return safe_repr(value)
