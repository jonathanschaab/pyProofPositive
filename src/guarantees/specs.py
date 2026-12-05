"""Typed immutable guarantee specification records."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum
from typing import Any

from guarantees.complexity import BigO
from guarantees.distributions import Distribution


class GuaranteeKind(Enum):
    """Canonical identifiers for all guarantee decorators and stub markers."""

    REQUIRES = "requires"
    ENSURES = "ensures"
    RETURNS = "returns"
    NO_RAISE = "no_raise"
    TERMINATES = "terminates"
    COMPLEXITY = "complexity"
    PERCENTILE_COMPLEXITY = "percentile_complexity"
    INPUT_DIST = "input_dist"
    MAX_MEMORY = "max_memory"
    PURE = "pure"
    READ_ONLY = "read_only"
    NO_IO = "no_io"
    NON_BLOCKING = "non_blocking"
    THREAD_SAFE = "thread_safe"
    NO_LEAK = "no_leak"
    SANITIZED = "sanitized"
    SANITIZER = "sanitizer"
    CONSTANT_TIME = "constant_time"
    IDEMPOTENT = "idempotent"
    MONOTONIC = "monotonic"
    ANTI_MONOTONIC = "anti_monotonic"
    DETERMINISTIC = "deterministic"
    ROUNDTRIP = "roundtrip"
    NO_NAN_OR_INF = "no_nan_or_inf"
    PRESERVES_SHAPE = "preserves_shape"
    BROADCAST_SAFE = "broadcast_safe"
    # Negative / external effect markers primarily used in .guarantees.pyi stubs
    IO = "io"
    IMPURE = "impure"
    BLOCKING = "blocking"
    NONDETERMINISTIC = "nondeterministic"
    SINK = "sink"


@dataclass(frozen=True)
class GuaranteeSpec:
    """Base immutable metadata record attached to ``fn.__guarantees__``."""

    kind: GuaranteeKind


@dataclass(frozen=True)
class PredicateSpec(GuaranteeSpec):
    predicate: Callable[..., Any]


@dataclass(frozen=True)
class ReturnsSpec(GuaranteeSpec):
    expected_type: Any = None
    lt: int | float | None = None
    le: int | float | None = None
    gt: int | float | None = None
    ge: int | float | None = None
    in_set: frozenset[Any] | None = None


@dataclass(frozen=True)
class NoRaiseSpec(GuaranteeSpec):
    allowed: tuple[type[BaseException], ...] = ()


@dataclass(frozen=True)
class ComplexitySpec(GuaranteeSpec):
    bound: BigO


@dataclass(frozen=True)
class PercentileComplexitySpec(GuaranteeSpec):
    percentile: float
    bound: BigO
    dist: Distribution | None = None
    alpha: float = 0.01
    beta: float = 0.01
    delta: float = 0.01
    max_samples: int = 10_000
    seed: int = 0


@dataclass(frozen=True)
class InputDistSpec(GuaranteeSpec):
    params: tuple[tuple[str, Distribution], ...]


@dataclass(frozen=True)
class MaxMemorySpec(GuaranteeSpec):
    limit: int | Callable[..., int]


@dataclass(frozen=True)
class ThreadSafeSpec(GuaranteeSpec):
    locks: tuple[str, ...] = ()
    lock_order: tuple[str, ...] = ()


@dataclass(frozen=True)
class SecretArgsSpec(GuaranteeSpec):
    secret_args: tuple[str, ...]


@dataclass(frozen=True)
class SanitizedSpec(GuaranteeSpec):
    arg: str
    sink: str


@dataclass(frozen=True)
class SinkMarkerSpec(GuaranteeSpec):
    sink: str


@dataclass(frozen=True)
class RoundtripSpec(GuaranteeSpec):
    inverse_fn: Callable[..., Any]


@dataclass(frozen=True)
class PreservesShapeSpec(GuaranteeSpec):
    arg: str | None = None
