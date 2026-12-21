"""Typed immutable guarantee specification records and shared defaults."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum
from typing import Any

from guarantees.complexity import BigO
from guarantees.distributions import Distribution
from guarantees.exceptions import InvalidSpecError

DEFAULT_SPRT_ALPHA: float = 0.01
DEFAULT_SPRT_BETA: float = 0.01
DEFAULT_SPRT_DELTA: float = 0.01
DEFAULT_SPRT_MAX_SAMPLES: int = 10_000
DEFAULT_SPRT_SEED: int = 0


class _UnsetType:
    """Singleton sentinel distinguishing omitted arguments from explicit ``None``."""

    __slots__ = ()

    def __repr__(self) -> str:
        return "UNSET"

    def __reduce__(self) -> str:
        return "UNSET"


UNSET: Any = _UnsetType()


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


def _require_kind(spec_cls: str, kind: GuaranteeKind, allowed: frozenset[GuaranteeKind]) -> None:
    if kind not in allowed:
        names = ", ".join(sorted(k.name for k in allowed))
        raise InvalidSpecError(f"{spec_cls} requires kind in {{{names}}}, got {kind!r}.")


@dataclass(frozen=True, slots=True)
class GuaranteeSpec:
    """Base immutable metadata record attached to ``fn.__guarantees__``."""

    kind: GuaranteeKind


@dataclass(frozen=True, slots=True)
class PredicateSpec(GuaranteeSpec):
    predicate: Callable[..., Any]

    def __post_init__(self) -> None:
        _require_kind(
            "PredicateSpec",
            self.kind,
            frozenset({GuaranteeKind.REQUIRES, GuaranteeKind.ENSURES}),
        )


@dataclass(frozen=True, slots=True)
class ReturnsSpec(GuaranteeSpec):
    expected_type: Any = UNSET
    lt: int | float | None = None
    le: int | float | None = None
    gt: int | float | None = None
    ge: int | float | None = None
    in_set: tuple[Any, ...] | None = None

    def __post_init__(self) -> None:
        _require_kind("ReturnsSpec", self.kind, frozenset({GuaranteeKind.RETURNS}))


@dataclass(frozen=True, slots=True)
class NoRaiseSpec(GuaranteeSpec):
    allowed: tuple[type[BaseException], ...] = ()

    def __post_init__(self) -> None:
        _require_kind("NoRaiseSpec", self.kind, frozenset({GuaranteeKind.NO_RAISE}))


@dataclass(frozen=True, slots=True)
class ComplexitySpec(GuaranteeSpec):
    bound: BigO

    def __post_init__(self) -> None:
        _require_kind("ComplexitySpec", self.kind, frozenset({GuaranteeKind.COMPLEXITY}))


@dataclass(frozen=True, slots=True)
class PercentileComplexitySpec(GuaranteeSpec):
    percentile: float
    bound: BigO
    dist: Distribution | None = None
    alpha: float = DEFAULT_SPRT_ALPHA
    beta: float = DEFAULT_SPRT_BETA
    delta: float = DEFAULT_SPRT_DELTA
    max_samples: int = DEFAULT_SPRT_MAX_SAMPLES
    seed: int = DEFAULT_SPRT_SEED

    def __post_init__(self) -> None:
        _require_kind(
            "PercentileComplexitySpec",
            self.kind,
            frozenset({GuaranteeKind.PERCENTILE_COMPLEXITY}),
        )


@dataclass(frozen=True, slots=True)
class InputDistSpec(GuaranteeSpec):
    params: tuple[tuple[str, Distribution], ...]

    def __post_init__(self) -> None:
        _require_kind("InputDistSpec", self.kind, frozenset({GuaranteeKind.INPUT_DIST}))


@dataclass(frozen=True, slots=True)
class MaxMemorySpec(GuaranteeSpec):
    limit: int | Callable[..., int]

    def __post_init__(self) -> None:
        _require_kind("MaxMemorySpec", self.kind, frozenset({GuaranteeKind.MAX_MEMORY}))


@dataclass(frozen=True, slots=True)
class ThreadSafeSpec(GuaranteeSpec):
    locks: tuple[str, ...] = ()
    lock_order: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _require_kind("ThreadSafeSpec", self.kind, frozenset({GuaranteeKind.THREAD_SAFE}))


@dataclass(frozen=True, slots=True)
class SecretArgsSpec(GuaranteeSpec):
    secret_args: tuple[str, ...]

    def __post_init__(self) -> None:
        _require_kind(
            "SecretArgsSpec",
            self.kind,
            frozenset({GuaranteeKind.NO_LEAK, GuaranteeKind.CONSTANT_TIME}),
        )


@dataclass(frozen=True, slots=True)
class SanitizedSpec(GuaranteeSpec):
    arg: str
    sink: str

    def __post_init__(self) -> None:
        _require_kind("SanitizedSpec", self.kind, frozenset({GuaranteeKind.SANITIZED}))


@dataclass(frozen=True, slots=True)
class SinkMarkerSpec(GuaranteeSpec):
    sink: str
    arg: str | int | None = None

    def __post_init__(self) -> None:
        _require_kind(
            "SinkMarkerSpec",
            self.kind,
            frozenset({GuaranteeKind.SANITIZER, GuaranteeKind.SINK}),
        )


@dataclass(frozen=True, slots=True)
class RoundtripSpec(GuaranteeSpec):
    inverse_fn: Callable[..., Any]

    def __post_init__(self) -> None:
        _require_kind("RoundtripSpec", self.kind, frozenset({GuaranteeKind.ROUNDTRIP}))


@dataclass(frozen=True, slots=True)
class PreservesShapeSpec(GuaranteeSpec):
    arg: str | None = None

    def __post_init__(self) -> None:
        _require_kind(
            "PreservesShapeSpec",
            self.kind,
            frozenset({GuaranteeKind.PRESERVES_SHAPE}),
        )
