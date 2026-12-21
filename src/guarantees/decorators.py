"""Public decorator API for attaching static and optional runtime guarantees."""

from __future__ import annotations

import keyword
import math
from collections.abc import Callable, Iterable, Sequence
from typing import Any, TypeVar, overload

from guarantees._runtime import (
    attach_guarantee,
    validate_ensures_target,
    validate_runtime_type_spec,
)
from guarantees.complexity import BigO
from guarantees.distributions import Distribution
from guarantees.exceptions import InvalidSpecError
from guarantees.specs import (
    DEFAULT_SPRT_ALPHA,
    DEFAULT_SPRT_BETA,
    DEFAULT_SPRT_DELTA,
    DEFAULT_SPRT_MAX_SAMPLES,
    DEFAULT_SPRT_SEED,
    UNSET,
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


def _is_valid_identifier(value: object) -> bool:
    return isinstance(value, str) and value.isidentifier() and not keyword.iskeyword(value)


def _is_valid_dotted_identifier(value: object) -> bool:
    if not isinstance(value, str) or not value:
        return False
    parts = value.split(".")
    return all(part.isidentifier() and not keyword.iskeyword(part) for part in parts)


def _validate_bound(name: str, value: int | float | None) -> int | float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise InvalidSpecError(f"@returns {name} must be int or float, got {type(value).__name__}.")
    if isinstance(value, float) and math.isnan(value):
        raise InvalidSpecError(f"@returns {name} cannot be NaN.")
    if name == "gt" and value == float("inf"):
        raise InvalidSpecError("@returns gt=+inf is unsatisfiable.")
    if name == "lt" and value == float("-inf"):
        raise InvalidSpecError("@returns lt=-inf is unsatisfiable.")
    return value


def _validate_identifier_seq(
    decorator_name: str,
    field: str,
    values: Sequence[str],
    *,
    allow_dotted: bool = False,
    reject_duplicates: bool = False,
) -> tuple[str, ...]:
    if isinstance(values, (str, bytes, bytearray)) or not isinstance(values, Sequence):
        raise InvalidSpecError(
            f"@{decorator_name} {field} must be an ordered sequence (list or tuple) of names."
        )
    check = _is_valid_dotted_identifier if allow_dotted else _is_valid_identifier
    out: list[str] = []
    for item in values:
        if not check(item):
            raise InvalidSpecError(f"@{decorator_name} {field} contains invalid identifier {item!r}.")
        if item in out:
            if reject_duplicates:
                raise InvalidSpecError(
                    f"@{decorator_name} {field} contains duplicate entry {item!r} (cyclic order)."
                )
            continue
        out.append(item)
    return tuple(out)


def _validate_sink_name(decorator_name: str, sink_name: str) -> str:
    if not isinstance(sink_name, str) or not sink_name.strip():
        raise InvalidSpecError(
            f"@{decorator_name} sink must be a non-empty string, got {sink_name!r}."
        )
    return sink_name.strip()


def _normalize_in_set(in_set: Iterable[Any]) -> tuple[Any, ...]:
    if isinstance(in_set, (str, bytes, bytearray)) or not isinstance(in_set, Iterable):
        raise InvalidSpecError(
            "@returns in_set must be a non-string iterable of allowed return values."
        )
    items: list[Any] = []
    seen_tags: list[tuple[type, Any]] = []
    for item in in_set:
        if isinstance(item, float) and math.isnan(item):
            raise InvalidSpecError("@returns in_set cannot contain NaN.")
        tag = (type(item), item)
        try:
            hash(item)
        except TypeError as exc:
            raise InvalidSpecError(
                f"@returns in_set contains unhashable element of type {type(item).__name__!r}."
            ) from exc
        if not any(t is tag[0] and v == tag[1] for t, v in seen_tags):
            seen_tags.append(tag)
            items.append(item)
    if not items:
        raise InvalidSpecError("@returns in_set cannot be empty.")
    return tuple(items)


def _to_float_in_range(
    decorator: str, label: str, value: Any, *, lo: float, hi: float, hi_inclusive: bool = False
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        bracket = "]" if hi_inclusive else ")"
        raise InvalidSpecError(f"@{decorator} {label} must be a number in ({lo}, {hi}{bracket}.")
    try:
        fv = float(value)
    except OverflowError as exc:
        raise InvalidSpecError(f"@{decorator} {label} overflows float64.") from exc
    ok_hi = fv <= hi if hi_inclusive else fv < hi
    if not math.isfinite(fv) or not (fv > lo and ok_hi):
        bracket = "]" if hi_inclusive else ")"
        raise InvalidSpecError(f"@{decorator} {label} must be in ({lo}, {hi}{bracket}, got {fv!r}.")
    return fv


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

    def _decorate(fn: F) -> F:
        validate_ensures_target(fn)
        return attach_guarantee(fn, spec)

    return _decorate


def returns(
    *,
    type: Any = UNSET,  # noqa: A002 — matches public specification signature
    lt: int | float | None = None,
    le: int | float | None = None,
    gt: int | float | None = None,
    ge: int | float | None = None,
    in_set: Iterable[Any] | None = None,
) -> Callable[[F], F]:
    """Enforce strict return type and optional numeric or finite-set bounds."""
    validate_runtime_type_spec(type)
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
    normalized_set = _normalize_in_set(in_set) if in_set is not None else None
    if (
        type is UNSET
        and v_lt is None
        and v_le is None
        and v_gt is None
        and v_ge is None
        and normalized_set is None
    ):
        raise InvalidSpecError(
            "@returns requires at least one constraint (type, lt, le, gt, ge, or in_set)."
        )
    spec = ReturnsSpec(
        kind=GuaranteeKind.RETURNS,
        expected_type=type,
        lt=v_lt,
        le=v_le,
        gt=v_gt,
        ge=v_ge,
        in_set=normalized_set,
    )
    return lambda fn: attach_guarantee(fn, spec)


@overload
def no_raise(fn: F, /) -> F: ...


@overload
def no_raise(
    *, allowed: tuple[type[BaseException], ...] = ()
) -> Callable[[F], F]: ...


def no_raise(
    fn: F | None = None,
    /,
    *,
    allowed: tuple[type[BaseException], ...] = (),
) -> F | Callable[[F], F]:
    """Prove no unhandled exceptions escape (other than ``allowed``)."""
    if not isinstance(allowed, tuple):
        raise InvalidSpecError("@no_raise allowed must be a tuple of exception classes.")
    for exc_cls in allowed:
        if not isinstance(exc_cls, type) or not issubclass(exc_cls, BaseException):
            raise InvalidSpecError(
                f"@no_raise allowed entries must be exception classes, got {exc_cls!r}."
            )
    if fn is not None:
        if allowed:
            raise InvalidSpecError(
                "@no_raise cannot take both a target function and allowed=; use @no_raise(allowed=(...))."
            )
        return attach_guarantee(fn, NoRaiseSpec(kind=GuaranteeKind.NO_RAISE, allowed=()))
    spec = NoRaiseSpec(kind=GuaranteeKind.NO_RAISE, allowed=allowed)
    return lambda target: attach_guarantee(target, spec)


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
    alpha: float = DEFAULT_SPRT_ALPHA,
    beta: float = DEFAULT_SPRT_BETA,
    delta: float = DEFAULT_SPRT_DELTA,
    max_samples: int = DEFAULT_SPRT_MAX_SAMPLES,
    seed: int = DEFAULT_SPRT_SEED,
) -> Callable[[F], F]:
    """Verify at least ``percentile`` of inputs under ``dist`` meet ``bound``."""
    p = _to_float_in_range("percentile_complexity", "percentile", percentile, lo=0.0, hi=1.0, hi_inclusive=True)
    if not isinstance(bound, BigO):
        raise InvalidSpecError(
            f"@percentile_complexity bound must be a BigO from O(...), got {bound!r}."
        )
    if dist is not None and not isinstance(dist, Distribution):
        raise InvalidSpecError("@percentile_complexity dist must be a Distribution instance.")
    v_alpha = _to_float_in_range("percentile_complexity", "alpha", alpha, lo=0.0, hi=1.0)
    v_beta = _to_float_in_range("percentile_complexity", "beta", beta, lo=0.0, hi=1.0)
    if v_alpha + v_beta >= 1.0:
        raise InvalidSpecError(
            f"@percentile_complexity requires alpha + beta < 1.0, got {v_alpha + v_beta!r}."
        )
    v_delta = _to_float_in_range("percentile_complexity", "delta", delta, lo=0.0, hi=1.0)
    if isinstance(max_samples, bool) or not isinstance(max_samples, int) or max_samples < 1:
        raise InvalidSpecError("@percentile_complexity max_samples must be a positive int.")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise InvalidSpecError("@percentile_complexity seed must be an int.")
    spec = PercentileComplexitySpec(
        kind=GuaranteeKind.PERCENTILE_COMPLEXITY,
        percentile=p,
        bound=bound,
        dist=dist,
        alpha=v_alpha,
        beta=v_beta,
        delta=v_delta,
        max_samples=max_samples,
        seed=seed,
    )
    return lambda fn: attach_guarantee(fn, spec)


def input_dist(**param_dists: Distribution) -> Callable[[F], F]:
    """Attach parameter input probability distributions for probabilistic checks."""
    if not param_dists:
        raise InvalidSpecError("@input_dist requires at least one parameter distribution.")
    for name, dist in param_dists.items():
        if not _is_valid_identifier(name):
            raise InvalidSpecError(f"@input_dist parameter name {name!r} is not a valid identifier.")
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
    if callable(bytes) and not isinstance(bytes, type):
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
    /,
    *,
    locks: Sequence[str] = (),
    lock_order: Sequence[str] = (),
) -> F | Callable[[F], F]:
    """Prove synchronized access to shared mutable state and acyclic lock acquisition order."""
    v_locks = _validate_identifier_seq("thread_safe", "locks", locks, allow_dotted=True)
    v_order = _validate_identifier_seq(
        "thread_safe", "lock_order", lock_order, allow_dotted=True, reject_duplicates=True
    )
    if fn is not None:
        if v_locks or v_order:
            raise InvalidSpecError(
                "@thread_safe cannot take both a target function and keyword options; "
                "use @thread_safe(locks=..., lock_order=...)."
            )
        return attach_guarantee(fn, ThreadSafeSpec(kind=GuaranteeKind.THREAD_SAFE))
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
    if not _is_valid_identifier(arg):
        raise InvalidSpecError(f"@sanitized arg must be a valid parameter name, got {arg!r}.")
    cleaned_sink = _validate_sink_name("sanitized", sink)
    spec = SanitizedSpec(kind=GuaranteeKind.SANITIZED, arg=arg, sink=cleaned_sink)
    return lambda fn: attach_guarantee(fn, spec)


def sanitizer(sink: str, *, arg: str | int | None = None) -> Callable[[F], F]:
    """Mark a function as an approved sanitizer for ``sink`` (e.g., ``"sql"``, ``"html"``).

    When ``arg`` is supplied (parameter name or 0-based non-receiver index), only that
    parameter is treated as sanitized; by default the first non-receiver parameter is cleaned.
    """
    cleaned_sink = _validate_sink_name("sanitizer", sink)
    if arg is not None:
        if isinstance(arg, bool) or not (
            (isinstance(arg, int) and arg >= 0) or _is_valid_identifier(arg)
        ):
            raise InvalidSpecError(
                f"@sanitizer arg must be a valid parameter name or non-negative int, got {arg!r}."
            )
    spec = SinkMarkerSpec(kind=GuaranteeKind.SANITIZER, sink=cleaned_sink, arg=arg)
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
    if not callable(inverse_fn) or isinstance(inverse_fn, type):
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
    fn: F | None = None, /, *, arg: str | None = None
) -> F | Callable[[F], F]:
    """Prove symbolic output array/tensor shape matches input ``arg`` (default: first non-receiver arg)."""
    if arg is not None and not _is_valid_identifier(arg):
        raise InvalidSpecError(f"@preserves_shape arg must be a valid identifier, got {arg!r}.")
    if fn is not None:
        if arg is not None:
            raise InvalidSpecError(
                "@preserves_shape cannot take both a target function and arg=; "
                "use @preserves_shape(arg=...)."
            )
        return attach_guarantee(fn, PreservesShapeSpec(kind=GuaranteeKind.PRESERVES_SHAPE))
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


def sink(sink: str) -> Callable[[F], F]:
    """Mark an external function as a sensitive sink (e.g., ``"sql"``, ``"html"``, ``"shell"``)."""
    cleaned = _validate_sink_name("sink", sink)
    spec = SinkMarkerSpec(kind=GuaranteeKind.SINK, sink=cleaned)
    return lambda fn: attach_guarantee(fn, spec)
