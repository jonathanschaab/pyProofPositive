"""Metadata attachment and optional runtime contract wrapper compilation."""

from __future__ import annotations

import functools
import inspect
import math
import threading
import types
from collections.abc import Callable
from typing import Any, TypeVar, Union, get_args, get_origin
from weakref import WeakSet

from guarantees._config import is_runtime_check_enabled
from guarantees.exceptions import GuaranteeViolationError, InvalidSpecError
from guarantees.shapes import get_runtime_shape
from guarantees.specs import (
    GuaranteeKind,
    GuaranteeSpec,
    NoRaiseSpec,
    PercentileComplexitySpec,
    PredicateSpec,
    PreservesShapeSpec,
    ReturnsSpec,
)

F = TypeVar("F", bound=Callable[..., Any])

_ATTACH_LOCK = threading.RLock()
_GENERATED_WRAPPERS: WeakSet[Callable[..., Any]] = WeakSet()

_RUNTIME_CHECKABLE_KINDS = frozenset(
    {
        GuaranteeKind.REQUIRES,
        GuaranteeKind.ENSURES,
        GuaranteeKind.RETURNS,
        GuaranteeKind.NO_RAISE,
        GuaranteeKind.NO_NAN_OR_INF,
        GuaranteeKind.PRESERVES_SHAPE,
    }
)


def get_guarantees(fn: Callable[..., Any]) -> tuple[GuaranteeSpec, ...]:
    """Return the immutable tuple of guarantees attached to ``fn`` in top-to-bottom order."""
    raw = getattr(fn, "__guarantees__", ())
    return tuple(raw) if raw else ()


def attach_guarantee(fn: F, spec: GuaranteeSpec) -> F:
    """Attach ``spec`` directly to ``fn.__guarantees__`` and optionally compile a wrapper."""
    if not callable(fn):
        raise InvalidSpecError(f"Guarantee @{spec.kind.value} can only decorate callables.")

    with _ATTACH_LOCK:
        target: Callable[..., Any] = fn
        if fn in _GENERATED_WRAPPERS:
            target = getattr(fn, "__wrapped__", fn)

        existing = get_guarantees(target)
        _validate_spec_combination(existing, spec)
        updated = (spec, *existing)
        target.__guarantees__ = updated  # type: ignore[attr-defined]

        if not is_runtime_check_enabled():
            return fn

        if not any(s.kind in _RUNTIME_CHECKABLE_KINDS for s in updated):
            return fn

        wrapper = _build_wrapper(target, updated)
        return wrapper  # type: ignore[return-value]


def enforce_runtime(fn: F) -> F:
    """Explicitly wrap a decorated callable with runtime contract assertions.

    Returns ``fn`` unchanged under ``PYTHONOPTIMIZE=1`` (``python -O``) or when
    no single-call runtime-checkable guarantees are attached.
    """
    if not __debug__:
        return fn
    with _ATTACH_LOCK:
        target: Callable[..., Any] = getattr(fn, "__wrapped__", fn) if fn in _GENERATED_WRAPPERS else fn
        specs = get_guarantees(target)
        if not any(s.kind in _RUNTIME_CHECKABLE_KINDS for s in specs):
            return fn
        return _build_wrapper(target, specs)  # type: ignore[return-value]


def _validate_spec_combination(
    existing: tuple[GuaranteeSpec, ...], new_spec: GuaranteeSpec
) -> None:
    has_input_dist = any(s.kind is GuaranteeKind.INPUT_DIST for s in existing)
    has_pct_with_dist = any(
        isinstance(s, PercentileComplexitySpec) and s.dist is not None for s in existing
    )
    if new_spec.kind is GuaranteeKind.INPUT_DIST and has_pct_with_dist:
        raise InvalidSpecError(
            "Cannot combine @input_dist with @percentile_complexity(..., dist=...); "
            "specify the distribution in one place."
        )
    if (
        isinstance(new_spec, PercentileComplexitySpec)
        and new_spec.dist is not None
        and has_input_dist
    ):
        raise InvalidSpecError(
            "Cannot combine @percentile_complexity(..., dist=...) with @input_dist; "
            "specify the distribution in one place."
        )


def _call_predicate(
    predicate: Callable[..., Any],
    bound_args: dict[str, Any],
    *,
    extra: dict[str, Any] | None = None,
) -> bool:
    sig = inspect.signature(predicate)
    pool = dict(bound_args)
    if extra:
        pool.update(extra)
    params = list(sig.parameters.values())
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params):
        return bool(predicate(**pool))
    call_kwargs: dict[str, Any] = {}
    for p in params:
        if p.name in pool:
            call_kwargs[p.name] = pool[p.name]
        elif p.default is inspect.Parameter.empty:
            raise GuaranteeViolationError(
                function="<predicate>",
                guarantee="predicate",
                detail=f"Predicate parameter {p.name!r} does not match function signature.",
                inputs=bound_args,
            )
    return bool(predicate(**call_kwargs))


def _matches_strict_type(value: Any, expected: Any) -> bool:
    if expected is None or expected is Any:
        return True
    if expected is type(None):
        return value is None
    if expected is int:
        return isinstance(value, int) and not isinstance(value, bool)
    origin = get_origin(expected)
    if origin is Union or origin is types.UnionType:
        return any(_matches_strict_type(value, arm) for arm in get_args(expected))
    if origin is not None:
        return isinstance(value, origin)
    if isinstance(expected, tuple):
        return any(_matches_strict_type(value, arm) for arm in expected)
    return isinstance(value, expected)


def _contains_nan_or_inf(value: Any) -> bool:
    if isinstance(value, float):
        return math.isnan(value) or math.isinf(value)
    if isinstance(value, (list, tuple)):
        return any(_contains_nan_or_inf(item) for item in value)
    if isinstance(value, dict):
        return any(
            _contains_nan_or_inf(k) or _contains_nan_or_inf(v) for k, v in value.items()
        )
    return False


def _build_wrapper(
    orig: Callable[..., Any], specs: tuple[GuaranteeSpec, ...]
) -> Callable[..., Any]:
    sig = inspect.signature(orig)
    qualname = getattr(orig, "__qualname__", repr(orig))
    requires_specs = [s for s in specs if isinstance(s, PredicateSpec) and s.kind is GuaranteeKind.REQUIRES]
    ensures_specs = [s for s in specs if isinstance(s, PredicateSpec) and s.kind is GuaranteeKind.ENSURES]
    returns_specs = [s for s in specs if isinstance(s, ReturnsSpec)]
    no_raise_specs = [s for s in specs if isinstance(s, NoRaiseSpec)]
    check_finite = any(s.kind is GuaranteeKind.NO_NAN_OR_INF for s in specs)
    shape_specs = [s for s in specs if isinstance(s, PreservesShapeSpec)]

    def _run_checks_and_call(*args: Any, **kwargs: Any) -> Any:
        bound = sig.bind(*args, **kwargs)
        bound.apply_defaults()
        arg_map = dict(bound.arguments)

        for req in requires_specs:
            if not _call_predicate(req.predicate, arg_map):
                raise GuaranteeViolationError(
                    function=qualname,
                    guarantee="requires",
                    detail="Precondition predicate returned False.",
                    inputs=arg_map,
                )

        saved_shapes: list[tuple[str, tuple[int, ...] | None]] = []
        for sspec in shape_specs:
            arg_name = sspec.arg
            if arg_name is None and arg_map:
                arg_name = next(iter(arg_map))
            if arg_name is not None and arg_name in arg_map:
                saved_shapes.append((arg_name, get_runtime_shape(arg_map[arg_name])))

        try:
            result = orig(*args, **kwargs)
        except Exception as exc:
            for nr in no_raise_specs:
                if not isinstance(exc, nr.allowed):
                    raise GuaranteeViolationError(
                        function=qualname,
                        guarantee="no_raise",
                        detail=f"Unexpected {type(exc).__name__}: {exc}",
                        inputs=arg_map,
                    ) from exc
            raise

        _check_postconditions(
            qualname=qualname,
            arg_map=arg_map,
            result=result,
            returns_specs=returns_specs,
            check_finite=check_finite,
            saved_shapes=saved_shapes,
            ensures_specs=ensures_specs,
        )
        return result

    if inspect.iscoroutinefunction(orig):

        @functools.wraps(orig)
        async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
            bound = sig.bind(*args, **kwargs)
            bound.apply_defaults()
            arg_map = dict(bound.arguments)
            for req in requires_specs:
                if not _call_predicate(req.predicate, arg_map):
                    raise GuaranteeViolationError(
                        function=qualname,
                        guarantee="requires",
                        detail="Precondition predicate returned False.",
                        inputs=arg_map,
                    )
            saved_shapes: list[tuple[str, tuple[int, ...] | None]] = []
            for sspec in shape_specs:
                arg_name = sspec.arg or (next(iter(arg_map)) if arg_map else None)
                if arg_name is not None and arg_name in arg_map:
                    saved_shapes.append((arg_name, get_runtime_shape(arg_map[arg_name])))
            try:
                result = await orig(*args, **kwargs)
            except Exception as exc:
                for nr in no_raise_specs:
                    if not isinstance(exc, nr.allowed):
                        raise GuaranteeViolationError(
                            function=qualname,
                            guarantee="no_raise",
                            detail=f"Unexpected {type(exc).__name__}: {exc}",
                            inputs=arg_map,
                        ) from exc
                raise
            _check_postconditions(
                qualname=qualname,
                arg_map=arg_map,
                result=result,
                returns_specs=returns_specs,
                check_finite=check_finite,
                saved_shapes=saved_shapes,
                ensures_specs=ensures_specs,
            )
            return result

        async_wrapper.__guarantees__ = specs  # type: ignore[attr-defined]
        _GENERATED_WRAPPERS.add(async_wrapper)
        return async_wrapper

    wrapper = functools.wraps(orig)(_run_checks_and_call)
    wrapper.__guarantees__ = specs  # type: ignore[attr-defined]
    _GENERATED_WRAPPERS.add(wrapper)
    return wrapper


def _check_postconditions(
    *,
    qualname: str,
    arg_map: dict[str, Any],
    result: Any,
    returns_specs: list[ReturnsSpec],
    check_finite: bool,
    saved_shapes: list[tuple[str, tuple[int, ...] | None]],
    ensures_specs: list[PredicateSpec],
) -> None:
    for rspec in returns_specs:
        if rspec.expected_type is not None and not _matches_strict_type(
            result, rspec.expected_type
        ):
            raise GuaranteeViolationError(
                function=qualname,
                guarantee="returns",
                detail=(
                    f"Expected return type {rspec.expected_type!r}, "
                    f"got {type(result).__name__} ({result!r})."
                ),
                inputs=arg_map,
                result=result,
            )
        if rspec.lt is not None and not (result < rspec.lt):
            raise GuaranteeViolationError(
                function=qualname,
                guarantee="returns",
                detail=f"Return value {result!r} violates lt={rspec.lt!r}.",
                inputs=arg_map,
                result=result,
            )
        if rspec.le is not None and not (result <= rspec.le):
            raise GuaranteeViolationError(
                function=qualname,
                guarantee="returns",
                detail=f"Return value {result!r} violates le={rspec.le!r}.",
                inputs=arg_map,
                result=result,
            )
        if rspec.gt is not None and not (result > rspec.gt):
            raise GuaranteeViolationError(
                function=qualname,
                guarantee="returns",
                detail=f"Return value {result!r} violates gt={rspec.gt!r}.",
                inputs=arg_map,
                result=result,
            )
        if rspec.ge is not None and not (result >= rspec.ge):
            raise GuaranteeViolationError(
                function=qualname,
                guarantee="returns",
                detail=f"Return value {result!r} violates ge={rspec.ge!r}.",
                inputs=arg_map,
                result=result,
            )
        if rspec.in_set is not None and result not in rspec.in_set:
            raise GuaranteeViolationError(
                function=qualname,
                guarantee="returns",
                detail=f"Return value {result!r} not in allowed set {sorted(rspec.in_set, key=repr)!r}.",
                inputs=arg_map,
                result=result,
            )

    if check_finite and _contains_nan_or_inf(result):
        raise GuaranteeViolationError(
            function=qualname,
            guarantee="no_nan_or_inf",
            detail=f"Return value contains NaN or Inf: {result!r}.",
            inputs=arg_map,
            result=result,
        )

    for arg_name, before_shape in saved_shapes:
        after_shape = get_runtime_shape(result)
        if before_shape is not None and after_shape != before_shape:
            raise GuaranteeViolationError(
                function=qualname,
                guarantee="preserves_shape",
                detail=(
                    f"Return shape {after_shape!r} differs from input {arg_name!r} "
                    f"shape {before_shape!r}."
                ),
                inputs=arg_map,
                result=result,
            )

    for ens in ensures_specs:
        if not _call_predicate(ens.predicate, arg_map, extra={"result": result}):
            raise GuaranteeViolationError(
                function=qualname,
                guarantee="ensures",
                detail=f"Postcondition predicate returned False for result={result!r}.",
                inputs=arg_map,
                result=result,
            )
