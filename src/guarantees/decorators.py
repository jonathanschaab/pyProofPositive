"""Public decorator API for attaching static and optional runtime guarantees."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Sequence
from typing import Any, TypeVar, overload

from guarantees._runtime import attach_guarantee
from guarantees.complexity import BigO
from guarantees.distributions import Distribution
from guarantees.exceptions import InvalidSpecError
from guarantees.specs import (
    ComplexitySpec,
    GuaranteeKind,
    GuaranteeSpec,
    InputDistSpec,
    MaxMemorySpec,
    NoRaiseSpec,
    PercentileComplexitySpec,
    PredicateSpec,
    PreservesShapeSpec,
    ReturnsSpec,
    RoundtripSpec,
    SanitizedSpec,
    SecretArgsSpec,
    SinkMarkerSpec,
    ThreadSafeSpec,
)

F = TypeVar("F", bound=Callable[..., Any])


def _validate_bound(name: str, value: int | float | None) -> int | float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise InvalidSpecError(f"@returns {name} must be int or float, got {type(value).__name__}.")
    if isinstance(value, float) and math.isnan(value):
        raise InvalidSpecError(f"@returns {name} cannot be NaN.")
    return value


def _validate_identifier_seq(decorator_name: str, field: str, values: Sequence[str]) -> tuple[str, ...]:
    if isinstance(values, str) or not isinstance(values, Iterable):
        raise InvalidSpecError(f"@{decorator_name} {field} must be a sequence of parameter names.")
    out: list[str] = []
    for item in values:
        if not isinstance(item, str) or not item.isidentifier():
            raise InvalidSpecError(f"@{decorator_name} {field} contains invalid identifier {item!r}.")
        if item not in out:
            out.append(item)
    return tuple(out)


# ---------------------------------------------------------------------------
# Category 1: Correctness, Types & Exceptions
# ---------------------------------------------------------------------------


def requires(predicate: Callable[..., Any]) -> Callable[[F], F]:
    """Attach a precondition predicate over input parameters."""
    if not callable(predicate):
        raise InvalidSpecError("@requires expects a callable predicate.")
    spec = PredicateSpec(kind=GuaranteeKind.REQUIRES, predicate=predicate)
    return lambda fn: attach_guarantee(fn, spec)


def ensures(predicate: Callable[..., Any]) -> Callable[[F], F]:
    """Attach a postcondition predicate over input parameters and ``result``."""
    if not callable(predicate):
        raise InvalidSpecError("@ensures expects a callable predicate.")
    spec = PredicateSpec(kind=GuaranteeKind.ENSURES, predicate=predicate)
    return lambda fn: attach_guarantee(fn, spec)


def returns(
    *,
    type: Any = None,  # noqa: A002 — matches public specification signature
    lt: int | float | None = None,
    le: int | float | None = None,
    gt: int | float | None = None,
    ge: int | float | None = None,
    in_set: Iterable[Any] | None = None,
) -> Callable[[F], F]:
    """Enforce strict return type and optional numeric or finite-set bounds."""
    v_lt = _validate_bound("lt", lt)
    v_le = _validate_bound("le", le)
    v_gt = _validate_bound("gt", gt)
    v_ge = _validate_bound("ge", ge)
    if v_gt is not None and v_lt is not None and v_gt >= v_lt:
        raise InvalidSpecError(f"@returns has unsatisfiable bounds: gt={v_gt} >= lt={v_lt}.")
    if v_ge is not None and v_le is not None and v_ge > v_le:
        raise InvalidSpecError(f"@returns has unsatisfiable bounds: ge={v_ge} > le={v_le}.")
    if v_ge is not None and v_lt is not None and v_ge >= v_lt:
        raise InvalidSpecError(f"@returns has unsatisfiable bounds: ge={v_ge} >= lt={v_lt}.")
    if v_gt is not None and v_le is not None and v_gt >= v_le:
        raise InvalidSpecError(f"@returns has unsatisfiable bounds: gt={v_gt} >= le={v_le}.")
    frozen_set: frozenset[Any] | None = None
    if in_set is not None:
        frozen_set = frozenset(in_set)
        if not frozen_set:
            raise InvalidSpecError("@returns in_set cannot be empty.")
    spec = ReturnsSpec(
        kind=GuaranteeKind.RETURNS,
        expected_type=type,
        lt=v_lt,
        le=v_le,
        gt=v_gt,
        ge=v_ge,
        in_set=frozen_set,
    )
    return lambda fn: attach_guarantee(fn, spec)


@overload
def no_raise(fn: F, /) -> F: ...


@overload
def no_raise(
    *, allowed: tuple[type[BaseException], ...] = ()
) -> Callable[[F], F]: ...


@overload
def no_raise(
    allowed: tuple[type[BaseException], ...], /
) -> Callable[[F], F]: ...


def no_raise(
    fn_or_allowed: F | tuple[type[BaseException], ...] | None = None,
    *,
    allowed: tuple[type[BaseException], ...] = (),
) -> F | Callable[[F], F]:
    """Prove no unhandled exceptions escape (other than ``allowed``)."""
    if callable(fn_or_allowed) and not isinstance(fn_or_allowed, type):
        spec = NoRaiseSpec(kind=GuaranteeKind.NO_RAISE, allowed=())
        return attach_guarantee(fn_or_allowed, spec)

    exc_tuple = fn_or_allowed if isinstance(fn_or_allowed, tuple) else allowed
    if fn_or_allowed is not None and not isinstance(fn_or_allowed, tuple):
        raise InvalidSpecError("@no_raise allowed must be a tuple of exception classes.")
    for exc_cls in exc_tuple:
        if not isinstance(exc_cls, type) or not issubclass(exc_cls, BaseException):
            raise InvalidSpecError(
                f"@no_raise allowed entries must be exception classes, got {exc_cls!r}."
            )
    spec = NoRaiseSpec(kind=GuaranteeKind.NO_RAISE, allowed=tuple(exc_tuple))
    return lambda fn: attach_guarantee(fn, spec)


def terminates(fn: F) -> F:
    """Prove all loops and recursive calls eventually halt."""
    return attach_guarantee(fn, GuaranteeSpec(kind=GuaranteeKind.TERMINATES))


# ---------------------------------------------------------------------------
# Category 2: Resource & Algorithmic Complexity
# ---------------------------------------------------------------------------


def complexity(bound: BigO) -> Callable[[F], F]:
    """Prove worst-case asymptotic time complexity does not exceed ``bound``."""
    if not isinstance(bound, BigO):
        raise InvalidSpecError(f"@complexity expects a BigO created via O(...), got {bound!r}.")
    spec = ComplexitySpec(kind=GuaranteeKind.COMPLEXITY, bound=bound)
    return lambda fn: attach_guarantee(fn, spec)


def percentile_complexity(
    percentile: float,
    bound: BigO,
    dist: Distribution | None = None,
    *,
    alpha: float = 0.01,
    beta: float = 0.01,
    delta: float = 0.01,
    max_samples: int = 10_000,
    seed: int = 0,
) -> Callable[[F], F]:
    """Verify at least ``percentile`` of inputs under ``dist`` meet ``bound``."""
    if isinstance(percentile, bool) or not isinstance(percentile, (int, float)):
        raise InvalidSpecError("@percentile_complexity percentile must be a float in (0, 1].")
    p = float(percentile)
    if not math.isfinite(p) or not (0.0 < p <= 1.0):
        raise InvalidSpecError(f"@percentile_complexity percentile must be in (0, 1], got {p!r}.")
    if not isinstance(bound, BigO):
        raise InvalidSpecError(
            f"@percentile_complexity bound must be a BigO from O(...), got {bound!r}."
        )
    if dist is not None and not isinstance(dist, Distribution):
        raise InvalidSpecError("@percentile_complexity dist must be a Distribution instance.")
    for label, val in (("alpha", alpha), ("beta", beta), ("delta", delta)):
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not (0.0 < float(val) < 1.0):
            raise InvalidSpecError(f"@percentile_complexity {label} must be in (0, 1), got {val!r}.")
    if isinstance(max_samples, bool) or not isinstance(max_samples, int) or max_samples < 1:
        raise InvalidSpecError("@percentile_complexity max_samples must be a positive int.")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise InvalidSpecError("@percentile_complexity seed must be an int.")
    spec = PercentileComplexitySpec(
        kind=GuaranteeKind.PERCENTILE_COMPLEXITY,
        percentile=p,
        bound=bound,
        dist=dist,
        alpha=float(alpha),
        beta=float(beta),
        delta=float(delta),
        max_samples=max_samples,
        seed=seed,
    )
    return lambda fn: attach_guarantee(fn, spec)


def input_dist(**param_dists: Distribution) -> Callable[[F], F]:
    """Attach parameter input probability distributions for probabilistic checks."""
    if not param_dists:
        raise InvalidSpecError("@input_dist requires at least one parameter distribution.")
    for name, dist in param_dists.items():
        if not isinstance(dist, Distribution):
            raise InvalidSpecError(
                f"@input_dist argument {name!r} must be a Distribution, got {type(dist).__name__}."
            )
    spec = InputDistSpec(kind=GuaranteeKind.INPUT_DIST, params=tuple(param_dists.items()))
    return lambda fn: attach_guarantee(fn, spec)


def max_memory(
    *, bytes: int | Callable[..., int]  # noqa: A002 — matches public specification signature
) -> Callable[[F], F]:
    """Prove peak allocated memory and stack frame bytes stay within ``bytes``."""
    if callable(bytes):
        limit: int | Callable[..., int] = bytes
    elif isinstance(bytes, int) and not isinstance(bytes, bool) and bytes >= 0:
        limit = bytes
    else:
        raise InvalidSpecError("@max_memory bytes must be a non-negative int or callable.")
    spec = MaxMemorySpec(kind=GuaranteeKind.MAX_MEMORY, limit=limit)
    return lambda fn: attach_guarantee(fn, spec)


# ---------------------------------------------------------------------------
# Category 3: Purity & Concurrency Safety
# ---------------------------------------------------------------------------


def pure(fn: F) -> F:
    """Prove no global/nonlocal reads or writes, no input mutation, no I/O, and determinism."""
    return attach_guarantee(fn, GuaranteeSpec(kind=GuaranteeKind.PURE))


def read_only(fn: F) -> F:
    """Allow reading external state and mutating local objects; forbid caller mutation and I/O."""
    return attach_guarantee(fn, GuaranteeSpec(kind=GuaranteeKind.READ_ONLY))


def no_io(fn: F) -> F:
    """Forbid disk, network, console, and process I/O transitively."""
    return attach_guarantee(fn, GuaranteeSpec(kind=GuaranteeKind.NO_IO))


def non_blocking(fn: F) -> F:
    """Prove an ``async def`` function never executes blocking I/O or unbounded CPU loops."""
    return attach_guarantee(fn, GuaranteeSpec(kind=GuaranteeKind.NON_BLOCKING))


@overload
def thread_safe(fn: F, /) -> F: ...


@overload
def thread_safe(
    *,
    locks: Sequence[str] = (),
    lock_order: Sequence[str] = (),
) -> Callable[[F], F]: ...


def thread_safe(
    fn: F | None = None,
    *,
    locks: Sequence[str] = (),
    lock_order: Sequence[str] = (),
) -> F | Callable[[F], F]:
    """Prove synchronized access to shared mutable state and acyclic lock acquisition order."""
    if fn is not None:
        return attach_guarantee(fn, ThreadSafeSpec(kind=GuaranteeKind.THREAD_SAFE))
    v_locks = _validate_identifier_seq("thread_safe", "locks", locks)
    v_order = _validate_identifier_seq("thread_safe", "lock_order", lock_order)
    spec = ThreadSafeSpec(kind=GuaranteeKind.THREAD_SAFE, locks=v_locks, lock_order=v_order)
    return lambda target: attach_guarantee(target, spec)


# ---------------------------------------------------------------------------
# Category 4: Dataflow & Security (Information Flow Control)
# ---------------------------------------------------------------------------


def no_leak(secret_args: Sequence[str]) -> Callable[[F], F]:
    """Prove non-interference from ``secret_args`` into returns, logs, exceptions, or sinks."""
    args = _validate_identifier_seq("no_leak", "secret_args", secret_args)
    if not args:
        raise InvalidSpecError("@no_leak requires at least one secret parameter name.")
    spec = SecretArgsSpec(kind=GuaranteeKind.NO_LEAK, secret_args=args)
    return lambda fn: attach_guarantee(fn, spec)


def sanitized(arg: str, sink: str) -> Callable[[F], F]:
    """Prove every path from ``arg`` to ``sink`` passes through an approved ``@sanitizer``."""
    if not isinstance(arg, str) or not arg.isidentifier():
        raise InvalidSpecError(f"@sanitized arg must be a valid parameter name, got {arg!r}.")
    if not isinstance(sink, str) or not sink.strip():
        raise InvalidSpecError(f"@sanitized sink must be a non-empty string, got {sink!r}.")
    spec = SanitizedSpec(kind=GuaranteeKind.SANITIZED, arg=arg, sink=sink.strip())
    return lambda fn: attach_guarantee(fn, spec)


def sanitizer(*, sink: str) -> Callable[[F], F]:
    """Mark a function as an approved sanitizer for ``sink`` (e.g., ``"sql"``, ``"html"``)."""
    if not isinstance(sink, str) or not sink.strip():
        raise InvalidSpecError(f"@sanitizer sink must be a non-empty string, got {sink!r}.")
    spec = SinkMarkerSpec(kind=GuaranteeKind.SANITIZER, sink=sink.strip())
    return lambda fn: attach_guarantee(fn, spec)


def constant_time(secret_args: Sequence[str]) -> Callable[[F], F]:
    """Prove branches, loops, divisors, and array indices never depend on ``secret_args``."""
    args = _validate_identifier_seq("constant_time", "secret_args", secret_args)
    if not args:
        raise InvalidSpecError("@constant_time requires at least one secret parameter name.")
    spec = SecretArgsSpec(kind=GuaranteeKind.CONSTANT_TIME, secret_args=args)
    return lambda fn: attach_guarantee(fn, spec)


# ---------------------------------------------------------------------------
# Category 5: Relational & Algebraic Hyperproperties
# ---------------------------------------------------------------------------


def idempotent(fn: F) -> F:
    """Prove ``f(f(x)) == f(x)`` across all valid inputs."""
    return attach_guarantee(fn, GuaranteeSpec(kind=GuaranteeKind.IDEMPOTENT))


def monotonic(fn: F) -> F:
    """Prove ``x <= y`` implies ``f(x) <= f(y)`` across all valid inputs."""
    return attach_guarantee(fn, GuaranteeSpec(kind=GuaranteeKind.MONOTONIC))


def anti_monotonic(fn: F) -> F:
    """Prove ``x <= y`` implies ``f(x) >= f(y)`` across all valid inputs."""
    return attach_guarantee(fn, GuaranteeSpec(kind=GuaranteeKind.ANTI_MONOTONIC))


def deterministic(fn: F) -> F:
    """Prove output is independent of unseeded RNG, clocks, hash order, and scheduling."""
    return attach_guarantee(fn, GuaranteeSpec(kind=GuaranteeKind.DETERMINISTIC))


def roundtrip(inverse_fn: Callable[..., Any]) -> Callable[[F], F]:
    """Prove ``inverse_fn(f(x)) == x`` across all valid inputs."""
    if not callable(inverse_fn):
        raise InvalidSpecError("@roundtrip expects a callable inverse function.")
    spec = RoundtripSpec(kind=GuaranteeKind.ROUNDTRIP, inverse_fn=inverse_fn)
    return lambda fn: attach_guarantee(fn, spec)


# ---------------------------------------------------------------------------
# Category 6: Numerical & Domain Stability
# ---------------------------------------------------------------------------


def no_nan_or_inf(fn: F) -> F:
    """Prove IEEE-754 float operations never produce NaN or ±inf."""
    return attach_guarantee(fn, GuaranteeSpec(kind=GuaranteeKind.NO_NAN_OR_INF))


@overload
def preserves_shape(fn: F, /) -> F: ...


@overload
def preserves_shape(*, arg: str | None = None) -> Callable[[F], F]: ...


def preserves_shape(
    fn: F | None = None, *, arg: str | None = None
) -> F | Callable[[F], F]:
    """Prove symbolic output array/tensor shape matches input ``arg`` (default: first arg)."""
    if fn is not None:
        return attach_guarantee(fn, PreservesShapeSpec(kind=GuaranteeKind.PRESERVES_SHAPE))
    if arg is not None and (not isinstance(arg, str) or not arg.isidentifier()):
        raise InvalidSpecError(f"@preserves_shape arg must be an identifier, got {arg!r}.")
    spec = PreservesShapeSpec(kind=GuaranteeKind.PRESERVES_SHAPE, arg=arg)
    return lambda target: attach_guarantee(target, spec)


def broadcast_safe(fn: F) -> F:
    """Prove every broadcast/elementwise tensor operation has compatible symbolic dimensions."""
    return attach_guarantee(fn, GuaranteeSpec(kind=GuaranteeKind.BROADCAST_SAFE))


# ---------------------------------------------------------------------------
# External / Stub Effect Markers (used in .guarantees.pyi and trusted decls)
# ---------------------------------------------------------------------------


def io(fn: F) -> F:
    """Mark an external function as performing I/O."""
    return attach_guarantee(fn, GuaranteeSpec(kind=GuaranteeKind.IO))


def impure(fn: F) -> F:
    """Mark an external function as mutating external or caller-owned state."""
    return attach_guarantee(fn, GuaranteeSpec(kind=GuaranteeKind.IMPURE))


def blocking(fn: F) -> F:
    """Mark an external function as performing synchronous blocking work."""
    return attach_guarantee(fn, GuaranteeSpec(kind=GuaranteeKind.BLOCKING))


def nondeterministic(fn: F) -> F:
    """Mark an external function as producing nondeterministic output."""
    return attach_guarantee(fn, GuaranteeSpec(kind=GuaranteeKind.NONDETERMINISTIC))


def sink(kind: str) -> Callable[[F], F]:
    """Mark an external function as a sensitive sink (e.g., ``"sql"``, ``"html"``, ``"shell"``)."""
    if not isinstance(kind, str) or not kind.strip():
        raise InvalidSpecError(f"@sink kind must be a non-empty string, got {kind!r}.")
    spec = SinkMarkerSpec(kind=GuaranteeKind.SINK, sink=kind.strip())
    return lambda fn: attach_guarantee(fn, spec)
