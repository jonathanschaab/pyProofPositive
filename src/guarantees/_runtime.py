"""Metadata attachment and optional runtime contract wrapper compilation."""

from __future__ import annotations

import array
import ast
import cmath
import collections
import collections.abc
import decimal
import functools
import inspect
import math
import threading
import types
from collections.abc import Callable
from typing import Annotated, Any, Literal, TypeVar, Union, get_args, get_origin, get_type_hints
from weakref import WeakKeyDictionary, WeakSet

from guarantees._config import is_runtime_check_enabled
from guarantees.exceptions import GuaranteeViolationError, InvalidSpecError, safe_repr
from guarantees.shapes import (
    Shape,
    eval_dim_expr,
    extract_dim_expr_names,
    get_runtime_shape,
    solve_single_unknown_linear_dim,
)
from guarantees.specs import (
    UNSET,
    GuaranteeKind,
    GuaranteeSpec,
    InputDistSpec,
    NoRaiseSpec,
    PercentileComplexitySpec,
    PredicateSpec,
    PreservesShapeSpec,
    ReturnsSpec,
    SecretArgsSpec,
)

F = TypeVar("F", bound=Callable[..., Any])

_ATTACH_LOCK = threading.RLock()
_GENERATED_WRAPPERS: WeakSet[Callable[..., Any]] = WeakSet()
_STATICMETHOD_WRAPPERS: WeakSet[Any] = WeakSet()
_ENFORCED_SPEC_IDS: WeakKeyDictionary[Callable[..., Any], frozenset[int]] = WeakKeyDictionary()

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

_CONFLICTING_EFFECT_PAIRS: tuple[tuple[GuaranteeKind, GuaranteeKind], ...] = (
    (GuaranteeKind.PURE, GuaranteeKind.IO),
    (GuaranteeKind.PURE, GuaranteeKind.IMPURE),
    (GuaranteeKind.PURE, GuaranteeKind.NONDETERMINISTIC),
    (GuaranteeKind.READ_ONLY, GuaranteeKind.IO),
    (GuaranteeKind.NO_IO, GuaranteeKind.IO),
    (GuaranteeKind.NON_BLOCKING, GuaranteeKind.BLOCKING),
    (GuaranteeKind.DETERMINISTIC, GuaranteeKind.NONDETERMINISTIC),
)


def _is_generated_wrapper(fn: Any) -> bool:
    if not isinstance(fn, types.FunctionType):
        return False
    try:
        return fn in _GENERATED_WRAPPERS
    except TypeError:
        return False


def _is_staticmethod_target(fn: Any) -> bool:
    try:
        return fn in _STATICMETHOD_WRAPPERS
    except TypeError:
        return False


def _mark_staticmethod_target(fn: Any) -> None:
    try:
        _STATICMETHOD_WRAPPERS.add(fn)
    except TypeError:
        pass


def _collect_downstream_enforced_ids(fn: Callable[..., Any]) -> frozenset[int]:
    """Collect ``id(spec)`` already enforced by inner guarantee wrappers across ``__wrapped__``."""
    ids: set[int] = set()
    cur: Any = fn
    seen: set[int] = set()
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        if _is_generated_wrapper(cur):
            ids.update(_ENFORCED_SPEC_IDS.get(cur, frozenset()))
        cur = getattr(cur, "__wrapped__", None)
    return frozenset(ids)


def _has_active_runtime_check(specs: tuple[GuaranteeSpec, ...]) -> bool:
    for s in specs:
        if s.kind not in _RUNTIME_CHECKABLE_KINDS:
            continue
        if isinstance(s, ReturnsSpec) and (
            s.expected_type is UNSET
            and s.lt is None
            and s.le is None
            and s.gt is None
            and s.ge is None
            and s.in_set is None
        ):
            continue
        return True
    return False


def get_guarantees(fn: Any) -> tuple[GuaranteeSpec, ...]:
    """Return the immutable tuple of guarantees attached to ``fn`` in top-to-bottom order."""
    if isinstance(fn, (staticmethod, classmethod, types.MethodType)):
        fn = fn.__func__
    try:
        obj_dict = object.__getattribute__(fn, "__dict__")
    except AttributeError:
        return ()
    if isinstance(obj_dict, dict):
        raw = obj_dict.get("__guarantees__", ())
        return tuple(raw) if raw else ()
    return ()


def attach_guarantee(fn: F, spec: GuaranteeSpec) -> F:
    """Attach ``spec`` to ``fn.__guarantees__`` and optionally compile a runtime wrapper."""
    return _attach_guarantee(fn, spec, is_staticmethod=False)


def _attach_guarantee(fn: F, spec: GuaranteeSpec, *, is_staticmethod: bool) -> F:
    if isinstance(fn, staticmethod):
        inner = _attach_guarantee(fn.__func__, spec, is_staticmethod=True)
        with _ATTACH_LOCK:
            _mark_staticmethod_target(inner)
        return staticmethod(inner)  # type: ignore[return-value]
    if isinstance(fn, classmethod):
        return classmethod(attach_guarantee(fn.__func__, spec))  # type: ignore[return-value]
    if isinstance(fn, type):
        raise InvalidSpecError(
            f"Guarantee @{spec.kind.value} decorates functions or callables, not class {fn.__name__!r}."
        )
    if not callable(fn):
        raise InvalidSpecError(f"Guarantee @{spec.kind.value} can only decorate callables.")

    with _ATTACH_LOCK:
        was_wrapper = _is_generated_wrapper(fn)
        target: Callable[..., Any] = getattr(fn, "__wrapped__", fn) if was_wrapper else fn
        effective_static = (
            is_staticmethod
            or _is_staticmethod_target(fn)
            or _is_staticmethod_target(target)
        )
        if effective_static:
            _mark_staticmethod_target(target)
        existing = get_guarantees(fn)
        _validate_spec_combination(existing, spec)
        updated = (spec, *existing)

        if was_wrapper and __debug__:
            downstream_ids = _collect_downstream_enforced_ids(target)
            active_specs = tuple(s for s in updated if id(s) not in downstream_ids)
            return _build_wrapper(  # type: ignore[return-value]
                target, updated, active_specs, is_staticmethod=effective_static
            )

        if is_runtime_check_enabled() and _has_active_runtime_check(updated):
            downstream_ids = _collect_downstream_enforced_ids(fn)
            active_specs = tuple(s for s in updated if id(s) not in downstream_ids)
            if _has_active_runtime_check(active_specs):
                return _build_wrapper(  # type: ignore[return-value]
                    target, updated, active_specs, is_staticmethod=effective_static
                )

        try:
            target.__guarantees__ = updated  # type: ignore[attr-defined]
        except (AttributeError, TypeError) as exc:
            raise InvalidSpecError(
                f"Cannot attach @{spec.kind.value} metadata directly to {type(target).__name__!r}."
            ) from exc
        if was_wrapper:
            fn.__guarantees__ = updated  # type: ignore[attr-defined]
        return fn


def enforce_runtime(fn: F) -> F:
    """Explicitly wrap a decorated callable with runtime contract assertions.

    Returns ``fn`` unchanged under ``PYTHONOPTIMIZE=1`` (``python -O``) or when
    no single-call runtime-checkable guarantees are attached.
    """
    return _enforce_runtime(fn, is_staticmethod=False)


def _enforce_runtime(fn: F, *, is_staticmethod: bool) -> F:
    if isinstance(fn, staticmethod):
        inner = _enforce_runtime(fn.__func__, is_staticmethod=True)
        with _ATTACH_LOCK:
            _mark_staticmethod_target(inner)
        return staticmethod(inner)  # type: ignore[return-value]
    if isinstance(fn, classmethod):
        return classmethod(enforce_runtime(fn.__func__))  # type: ignore[return-value]
    if isinstance(fn, type) or not callable(fn):
        raise InvalidSpecError(
            f"enforce_runtime expects a callable function or instance, got {type(fn).__name__}."
        )
    if not __debug__:
        return fn
    with _ATTACH_LOCK:
        was_wrapper = _is_generated_wrapper(fn)
        target: Callable[..., Any] = getattr(fn, "__wrapped__", fn) if was_wrapper else fn
        effective_static = (
            is_staticmethod
            or _is_staticmethod_target(fn)
            or _is_staticmethod_target(target)
        )
        if effective_static:
            _mark_staticmethod_target(target)
        specs = get_guarantees(fn)
        if not _has_active_runtime_check(specs):
            return fn
        downstream_ids = _collect_downstream_enforced_ids(target)
        active_specs = tuple(s for s in specs if id(s) not in downstream_ids)
        if not _has_active_runtime_check(active_specs):
            return fn
        return _build_wrapper(  # type: ignore[return-value]
            target, specs, active_specs, is_staticmethod=effective_static
        )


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
    if isinstance(new_spec, InputDistSpec):
        existing_names = {
            name for s in existing if isinstance(s, InputDistSpec) for name, _ in s.params
        }
        for name, _ in new_spec.params:
            if name in existing_names:
                raise InvalidSpecError(
                    f"Duplicate @input_dist specification for parameter {name!r}."
                )
    existing_kinds = {s.kind for s in existing}
    for left, right in _CONFLICTING_EFFECT_PAIRS:
        if (new_spec.kind is left and right in existing_kinds) or (
            new_spec.kind is right and left in existing_kinds
        ):
            raise InvalidSpecError(
                f"Contradictory guarantees @{left.value} and @{right.value} cannot be combined."
            )
    if isinstance(new_spec, ReturnsSpec):
        _validate_stacked_returns_bounds((*existing, new_spec))


def _validate_stacked_returns_bounds(specs: tuple[GuaranteeSpec, ...]) -> None:
    rspecs = [s for s in specs if isinstance(s, ReturnsSpec)]
    lows: list[tuple[int | float, bool]] = []
    highs: list[tuple[int | float, bool]] = []
    for rs in rspecs:
        if rs.gt is not None:
            lows.append((rs.gt, True))
        if rs.ge is not None:
            lows.append((rs.ge, False))
        if rs.lt is not None:
            highs.append((rs.lt, True))
        if rs.le is not None:
            highs.append((rs.le, False))
    for lo, lo_strict in lows:
        for hi, hi_strict in highs:
            if lo > hi or (lo == hi and (lo_strict or hi_strict)):
                raise InvalidSpecError(
                    f"Stacked @returns bounds are unsatisfiable: lower={lo!r} vs upper={hi!r}."
                )


_RESERVED_ENSURES_PARAM = "result"
_RESERVED_ENSURES_PARAM_KINDS = (
    inspect.Parameter.POSITIONAL_ONLY,
    inspect.Parameter.POSITIONAL_OR_KEYWORD,
    inspect.Parameter.KEYWORD_ONLY,
)


def _validate_ensures_signature(sig: inspect.Signature) -> None:
    param = sig.parameters.get(_RESERVED_ENSURES_PARAM)
    if param is not None and param.kind in _RESERVED_ENSURES_PARAM_KINDS:
        raise InvalidSpecError(
            "@ensures cannot decorate a function with a parameter named 'result' "
            "because 'result' is reserved for the return value."
        )


def validate_ensures_target(fn: Any) -> None:
    """Reject ``@ensures`` on callables declaring a parameter named ``result``."""
    target = fn.__func__ if isinstance(fn, (staticmethod, classmethod)) else fn
    if isinstance(target, type) or not callable(target):
        return
    try:
        sig = inspect.signature(target)
    except (TypeError, ValueError):
        return
    _validate_ensures_signature(sig)


def validate_runtime_type_spec(expected: Any) -> None:
    """Eagerly validate a ``@returns(type=...)`` runtime annotation."""
    if expected is UNSET or expected is None or expected is Any or expected is type(None):
        return
    if isinstance(expected, tuple):
        if not expected:
            raise InvalidSpecError("@returns type tuple cannot be empty.")
        for arm in expected:
            validate_runtime_type_spec(arm)
        return
    origin = get_origin(expected)
    if origin is Annotated:
        args = get_args(expected)
        if not args:
            raise InvalidSpecError("@returns Annotated type requires an underlying type.")
        validate_runtime_type_spec(args[0])
        return
    if origin is Literal:
        if not get_args(expected):
            raise InvalidSpecError("@returns Literal type cannot be empty.")
        return
    if origin is Union or origin is types.UnionType:
        for arm in get_args(expected):
            validate_runtime_type_spec(arm)
        return
    if origin is not None:
        if not isinstance(origin, type):
            raise InvalidSpecError(
                f"@returns type {expected!r} has unsupported non-class origin {origin!r}."
            )
        targs = get_args(expected)
        if origin is tuple and _is_empty_tuple_args(targs):
            return
        for arg in targs:
            if arg is Ellipsis and origin in (tuple, collections.abc.Callable):
                continue
            if origin is collections.abc.Callable and isinstance(arg, list):
                for item in arg:
                    validate_runtime_type_spec(item)
            else:
                validate_runtime_type_spec(arg)
        return
    if not isinstance(expected, type):
        raise InvalidSpecError(
            f"@returns type must be a type, typing form, None, or tuple of types, got {expected!r}."
        )


def _strict_value_equal(a: Any, b: Any) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a is b
    if type(a) is not type(b) and isinstance(a, (int, float, complex)) and isinstance(b, (int, float, complex)):
        return False
    try:
        return bool(a == b)
    except Exception:  # noqa: BLE001
        return False


def _strict_in_set(value: Any, allowed: tuple[Any, ...]) -> bool:
    return any(_strict_value_equal(value, item) for item in allowed)


def _is_empty_tuple_args(raw_args: Any) -> bool:
    """Return True for empty-tuple annotation ``__args__`` across Python versions (``()`` or ``((),)``)."""
    return isinstance(raw_args, tuple) and (
        len(raw_args) == 0
        or (len(raw_args) == 1 and type(raw_args[0]) is tuple and len(raw_args[0]) == 0)
    )


def _matches_strict_type(value: Any, expected: Any) -> bool:
    if expected is UNSET or expected is Any:
        return True
    if expected is None or expected is type(None):
        return value is None
    if expected is int:
        return isinstance(value, int) and not isinstance(value, bool)
    origin = get_origin(expected)
    if origin is Annotated:
        args = get_args(expected)
        return _matches_strict_type(value, args[0]) if args else True
    if origin is Literal:
        return _strict_in_set(value, get_args(expected))
    if origin is Union or origin is types.UnionType:
        return any(_matches_strict_type(value, arm) for arm in get_args(expected))
    if origin is not None:
        if not isinstance(value, origin):
            return False
        targs = get_args(expected)
        if origin is tuple and _is_empty_tuple_args(getattr(expected, "__args__", None)):
            return len(value) == 0
        if not targs:
            return True
        if origin is tuple:
            if len(targs) == 2 and targs[1] is Ellipsis:
                return all(_matches_strict_type(item, targs[0]) for item in value)
            return len(value) == len(targs) and all(
                _matches_strict_type(item, arm) for item, arm in zip(value, targs)
            )
        if len(targs) == 1 and (
            origin in (list, set, frozenset)
            or issubclass(
                origin,
                (
                    collections.abc.Sequence,
                    collections.abc.MutableSequence,
                    collections.abc.Set,
                    collections.abc.MutableSet,
                ),
            )
        ):
            return all(_matches_strict_type(item, targs[0]) for item in value)
        if len(targs) == 2 and (
            origin is dict
            or issubclass(origin, (collections.abc.Mapping, collections.abc.MutableMapping))
        ):
            return all(
                _matches_strict_type(k, targs[0]) and _matches_strict_type(v, targs[1])
                for k, v in value.items()
            )
        return True
    if isinstance(expected, tuple):
        return any(_matches_strict_type(value, arm) for arm in expected)
    return isinstance(value, expected)


def _contains_nan_or_inf(value: Any, _seen: set[int] | None = None) -> bool:
    if isinstance(value, float):
        return math.isnan(value) or math.isinf(value)
    if isinstance(value, complex):
        return cmath.isnan(value) or cmath.isinf(value)
    if isinstance(value, decimal.Decimal):
        return not value.is_finite()
    if isinstance(value, array.array):
        if value.typecode in ("f", "d"):
            return any(math.isnan(x) or math.isinf(x) for x in value)
        return False
    if isinstance(value, (list, tuple, set, frozenset, collections.deque, dict)):
        seen = _seen if _seen is not None else set()
        oid = id(value)
        if oid in seen:
            return False
        seen.add(oid)
        try:
            if isinstance(value, dict):
                return any(
                    _contains_nan_or_inf(k, seen) or _contains_nan_or_inf(v, seen)
                    for k, v in value.items()
                )
            return any(_contains_nan_or_inf(item, seen) for item in value)
        finally:
            seen.remove(oid)
    return False


def _is_async_callable(orig: Callable[..., Any]) -> bool:
    if inspect.iscoroutinefunction(orig):
        return True
    if not isinstance(orig, type):
        call_attr = getattr(type(orig), "__call__", None)
        if call_attr is not None and inspect.iscoroutinefunction(call_attr):
            return True
    return False


def _default_shape_param(
    orig: Callable[..., Any],
    sig: inspect.Signature,
    *,
    is_staticmethod: bool = False,
) -> str | None:
    names = list(sig.parameters.keys())
    if not names:
        return None
    if is_staticmethod:
        return names[0]
    qual = getattr(orig, "__qualname__", "")
    # Skip implicit receiver on methods when a subsequent parameter exists.
    parts = qual.split(".")
    is_method_like = len(parts) >= 2 and parts[-2] != "<locals>"
    if is_method_like and names[0] in ("self", "cls") and len(names) >= 2:
        return names[1]
    return names[0]


def _compile_predicate(
    predicate: Callable[..., Any],
) -> tuple[Callable[..., Any], tuple[inspect.Parameter, ...]]:
    try:
        sig = inspect.signature(predicate)
    except (TypeError, ValueError) as exc:
        raise InvalidSpecError(f"Cannot inspect predicate signature for {predicate!r}.") from exc
    return (predicate, tuple(sig.parameters.values()))


def _call_predicate(
    compiled: tuple[Callable[..., Any], tuple[inspect.Parameter, ...]],
    bound_args: dict[str, Any],
    *,
    qualname: str,
    guarantee: str,
    redacted: frozenset[str],
    result: Any = UNSET,
) -> bool:
    predicate, params = compiled
    pool = dict(bound_args)
    if result is not UNSET:
        pool["result"] = result

    pos_args: list[Any] = []
    kw_args: dict[str, Any] = {}
    used: set[str] = set()
    has_var_kw = False
    has_var_pos = any(p.kind is inspect.Parameter.VAR_POSITIONAL for p in params)
    kw_only_names = {p.name for p in params if p.kind is inspect.Parameter.KEYWORD_ONLY}
    seen_var_pos = False
    for p in params:
        if p.kind is inspect.Parameter.POSITIONAL_ONLY or (
            has_var_pos and not seen_var_pos and p.kind is inspect.Parameter.POSITIONAL_OR_KEYWORD
        ):
            if p.name in pool:
                pos_args.append(pool[p.name])
                used.add(p.name)
            elif p.default is not inspect.Parameter.empty:
                pos_args.append(p.default)
            else:
                raise GuaranteeViolationError(
                    function=qualname,
                    guarantee=guarantee,
                    detail=f"Predicate parameter {p.name!r} does not match function signature.",
                    inputs=bound_args,
                    result=None if result is UNSET else result,
                    redacted_keys=redacted,
                )
        elif p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY):
            if p.name in pool:
                kw_args[p.name] = pool[p.name]
                used.add(p.name)
            elif p.default is inspect.Parameter.empty:
                raise GuaranteeViolationError(
                    function=qualname,
                    guarantee=guarantee,
                    detail=f"Predicate parameter {p.name!r} does not match function signature.",
                    inputs=bound_args,
                    result=None if result is UNSET else result,
                    redacted_keys=redacted,
                )
        elif p.kind is inspect.Parameter.VAR_POSITIONAL:
            seen_var_pos = True
            for k, v in pool.items():
                if k not in used and k not in kw_only_names:
                    pos_args.append(v)
                    used.add(k)
        elif p.kind is inspect.Parameter.VAR_KEYWORD:
            has_var_kw = True

    if has_var_kw:
        for k, v in pool.items():
            if k not in used:
                kw_args[k] = v

    pending_err: GuaranteeViolationError | None = None
    try:
        return bool(predicate(*pos_args, **kw_args))
    except GuaranteeViolationError:
        raise
    except Exception as exc:  # noqa: BLE001
        if redacted:
            pending_err = GuaranteeViolationError(
                function=qualname,
                guarantee=guarantee,
                detail=f"Predicate raised {type(exc).__name__} (details redacted).",
                inputs=bound_args,
                result=None if result is UNSET else result,
                redacted_keys=redacted,
            )
        else:
            raise GuaranteeViolationError(
                function=qualname,
                guarantee=guarantee,
                detail=f"Predicate raised {type(exc).__name__}: {exc}",
                inputs=bound_args,
                result=None if result is UNSET else result,
                redacted_keys=redacted,
            ) from exc
    raise pending_err


def _is_named_or_attr(node: ast.expr, target: str) -> bool:
    return (isinstance(node, ast.Name) and node.id == target) or (
        isinstance(node, ast.Attribute) and node.attr == target
    )


def _eval_shape_dim_literal(node: ast.expr) -> int | str | None:
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool):
            return None
        if isinstance(node.value, (int, str)):
            return node.value
        return None
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        operand = node.operand
        if (
            isinstance(operand, ast.Constant)
            and isinstance(operand.value, int)
            and not isinstance(operand.value, bool)
        ):
            return +operand.value if isinstance(node.op, ast.UAdd) else -operand.value
    return None


def _extract_shapes_from_annotation_str(raw_ann: str) -> list[Shape]:
    """Extract ``Shape(...)`` metadata from a stringified ``Annotated[...]`` expression."""
    try:
        tree = ast.parse(raw_ann, mode="eval")
    except (SyntaxError, ValueError):
        return []
    node = tree.body
    if not isinstance(node, ast.Subscript) or not _is_named_or_attr(node.value, "Annotated"):
        return []
    if not isinstance(node.slice, ast.Tuple) or len(node.slice.elts) < 2:
        return []
    shapes: list[Shape] = []
    for meta in node.slice.elts[1:]:
        if not isinstance(meta, ast.Call) or meta.keywords:
            continue
        if not _is_named_or_attr(meta.func, "Shape"):
            continue
        dims: list[int | str] = []
        valid = True
        for arg in meta.args:
            val = _eval_shape_dim_literal(arg)
            if val is None:
                valid = False
                break
            dims.append(val)
        if not valid:
            continue
        try:
            shapes.append(Shape(*dims))
        except (ValueError, TypeError):
            continue
    return shapes


def _build_wrapper(
    orig: Callable[..., Any],
    all_specs: tuple[GuaranteeSpec, ...],
    active_specs: tuple[GuaranteeSpec, ...],
    *,
    is_staticmethod: bool = False,
) -> Callable[..., Any]:
    sig = inspect.signature(orig)
    if any(
        isinstance(s, PredicateSpec) and s.kind is GuaranteeKind.ENSURES for s in all_specs
    ):
        _validate_ensures_signature(sig)
    qualname = getattr(orig, "__qualname__", safe_repr(orig))
    redacted = frozenset(
        name
        for s in all_specs
        if isinstance(s, SecretArgsSpec)
        for name in s.secret_args
    )
    requires_compiled = [
        _compile_predicate(s.predicate)
        for s in active_specs
        if isinstance(s, PredicateSpec) and s.kind is GuaranteeKind.REQUIRES
    ]
    ensures_compiled = [
        _compile_predicate(s.predicate)
        for s in active_specs
        if isinstance(s, PredicateSpec) and s.kind is GuaranteeKind.ENSURES
    ]
    returns_specs = [s for s in active_specs if isinstance(s, ReturnsSpec)]
    no_raise_specs = [s for s in active_specs if isinstance(s, NoRaiseSpec)]
    check_finite = any(s.kind is GuaranteeKind.NO_NAN_OR_INF for s in active_specs)
    shape_specs = [s for s in active_specs if isinstance(s, PreservesShapeSpec)]

    default_shape_arg = _default_shape_param(orig, sig, is_staticmethod=is_staticmethod)
    resolved_shape_args: list[str] = []
    for sspec in shape_specs:
        if sspec.arg is not None:
            if sspec.arg not in sig.parameters:
                raise InvalidSpecError(
                    f"@preserves_shape arg {sspec.arg!r} is not a parameter of {qualname}."
                )
            resolved_shape_args.append(sspec.arg)
        elif default_shape_arg is not None:
            resolved_shape_args.append(default_shape_arg)

    param_shape_specs: list[tuple[str, Shape]] = []
    sym_dims: set[str] = set()
    try:
        type_hints = get_type_hints(orig, include_extras=True)
    except Exception:  # noqa: BLE001
        raw_anns = getattr(orig, "__annotations__", {})
        anns_by_param = raw_anns if isinstance(raw_anns, collections.abc.Mapping) else {}
        use_raw_fallback = True
    else:
        anns_by_param = type_hints
        use_raw_fallback = False
    for pname in sig.parameters:
        raw = anns_by_param.get(pname)
        if raw is None:
            continue
        if use_raw_fallback and isinstance(raw, str):
            shapes = _extract_shapes_from_annotation_str(raw)
        elif get_origin(raw) is Annotated:
            shapes = [meta for meta in get_args(raw)[1:] if isinstance(meta, Shape)]
        else:
            continue
        for meta in shapes:
            param_shape_specs.append((pname, meta))
            for d in meta.dims:
                sym_dims.update(extract_dim_expr_names(d))

    fn_param_names = set(sig.parameters.keys())
    val_requires: list[tuple[Callable[..., Any], tuple[inspect.Parameter, ...]]] = []
    dim_requires: list[tuple[Callable[..., Any], tuple[inspect.Parameter, ...]]] = []
    _dim_param_kinds = (
        inspect.Parameter.POSITIONAL_ONLY,
        inspect.Parameter.POSITIONAL_OR_KEYWORD,
        inspect.Parameter.KEYWORD_ONLY,
    )
    for compiled in requires_compiled:
        _, params = compiled
        if (
            sym_dims
            and params
            and all(
                p.kind in _dim_param_kinds
                and p.name in sym_dims
                and p.name not in fn_param_names
                for p in params
            )
        ):
            dim_requires.append(compiled)
        else:
            val_requires.append(compiled)

    def _run_pre(args: tuple[Any, ...], kwargs: dict[str, Any]) -> tuple[dict[str, Any], list[tuple[str, tuple[int, ...] | None]]]:
        bound = sig.bind(*args, **kwargs)
        bound.apply_defaults()
        arg_map = dict(bound.arguments)
        for compiled in val_requires:
            if not _call_predicate(
                compiled, arg_map, qualname=qualname, guarantee="requires", redacted=redacted
            ):
                raise GuaranteeViolationError(
                    function=qualname,
                    guarantee="requires",
                    detail="Precondition predicate returned False.",
                    inputs=arg_map,
                    redacted_keys=redacted,
                )
        if dim_requires:
            dim_pool: dict[str, int] = {}
            pending_compound: list[tuple[str, int, str, int]] = []
            for pname, shape_spec in param_shape_specs:
                if pname not in arg_map:
                    continue
                actual_shape = get_runtime_shape(arg_map[pname])
                if actual_shape is None or len(actual_shape) != len(shape_spec.dims):
                    raise GuaranteeViolationError(
                        function=qualname,
                        guarantee="requires",
                        detail=(
                            f"Argument {pname!r} does not have a runtime shape matching "
                            f"{shape_spec!r} (got {actual_shape!r})."
                        ),
                        inputs=arg_map,
                        redacted_keys=redacted,
                    )
                for axis, (dim_spec, actual_dim) in enumerate(
                    zip(shape_spec.dims, actual_shape)
                ):
                    dim_val = int(actual_dim)
                    if isinstance(dim_spec, str) and dim_spec.isidentifier():
                        prev = dim_pool.get(dim_spec)
                        if prev is not None and prev != dim_val:
                            raise GuaranteeViolationError(
                                function=qualname,
                                guarantee="requires",
                                detail=(
                                    f"Conflicting runtime sizes for symbolic dimension "
                                    f"{dim_spec!r}: {prev} vs {dim_val} "
                                    f"(argument {pname!r}, axis {axis})."
                                ),
                                inputs=arg_map,
                                redacted_keys=redacted,
                            )
                        dim_pool[dim_spec] = dim_val
                    elif isinstance(dim_spec, str):
                        pending_compound.append((pname, axis, dim_spec, dim_val))
                    elif isinstance(dim_spec, int) and dim_val != dim_spec:
                        raise GuaranteeViolationError(
                            function=qualname,
                            guarantee="requires",
                            detail=(
                                f"Argument {pname!r} axis {axis} has runtime size {dim_val}, "
                                f"expected {dim_spec}."
                            ),
                            inputs=arg_map,
                            redacted_keys=redacted,
                        )
            progress = True
            while progress:
                progress = False
                for pname, axis, dim_spec, dim_val in pending_compound:
                    try:
                        solved = solve_single_unknown_linear_dim(dim_spec, dim_val, dim_pool)
                    except ValueError as exc:
                        raise GuaranteeViolationError(
                            function=qualname,
                            guarantee="requires",
                            detail=f"Argument {pname!r} axis {axis}: {exc}",
                            inputs=arg_map,
                            redacted_keys=redacted,
                        ) from exc
                    if solved is None:
                        continue
                    sym_name, sym_val = solved
                    prev = dim_pool.get(sym_name)
                    if prev is not None and prev != sym_val:
                        raise GuaranteeViolationError(
                            function=qualname,
                            guarantee="requires",
                            detail=(
                                f"Conflicting runtime sizes for symbolic dimension "
                                f"{sym_name!r}: {prev} vs {sym_val} "
                                f"(argument {pname!r}, axis {axis})."
                            ),
                            inputs=arg_map,
                            redacted_keys=redacted,
                        )
                    if prev is None:
                        dim_pool[sym_name] = sym_val
                        progress = True
            for pname, axis, dim_spec, dim_val in pending_compound:
                names = extract_dim_expr_names(dim_spec)
                if not names.issubset(dim_pool):
                    continue
                expected = eval_dim_expr(dim_spec, dim_pool)
                if expected is None or expected != dim_val:
                    raise GuaranteeViolationError(
                        function=qualname,
                        guarantee="requires",
                        detail=(
                            f"Argument {pname!r} axis {axis} has runtime size {dim_val}, "
                            f"expected {dim_spec!r} ({expected!r})."
                        ),
                        inputs=arg_map,
                        redacted_keys=redacted,
                    )
            for compiled in dim_requires:
                _, params = compiled
                missing = [p.name for p in params if p.name not in dim_pool]
                if missing:
                    missing_str = ", ".join(repr(name) for name in missing)
                    raise GuaranteeViolationError(
                        function=qualname,
                        guarantee="requires",
                        detail=(
                            f"Could not determine symbolic dimension(s) {missing_str} "
                            "from runtime shapes."
                        ),
                        inputs=arg_map,
                        redacted_keys=redacted,
                    )
                if not _call_predicate(
                    compiled, dim_pool, qualname=qualname, guarantee="requires", redacted=redacted
                ):
                    raise GuaranteeViolationError(
                        function=qualname,
                        guarantee="requires",
                        detail="Shape-dimension precondition predicate returned False.",
                        inputs=arg_map,
                        redacted_keys=redacted,
                    )
        saved_shapes = [(name, get_runtime_shape(arg_map[name])) for name in resolved_shape_args if name in arg_map]
        return arg_map, saved_shapes

    def _check_exc(exc: BaseException, arg_map: dict[str, Any]) -> GuaranteeViolationError | None:
        if isinstance(exc, (GuaranteeViolationError, KeyboardInterrupt)):
            return None
        for nr in no_raise_specs:
            if not isinstance(exc, nr.allowed):
                if redacted:
                    # Returned and raised outside the `except` handler so neither
                    # `__cause__` nor `__context__` retains the secret-bearing exception.
                    return GuaranteeViolationError(
                        function=qualname,
                        guarantee="no_raise",
                        detail=f"Unexpected {type(exc).__name__} (details redacted).",
                        inputs=arg_map,
                        redacted_keys=redacted,
                    )
                raise GuaranteeViolationError(
                    function=qualname,
                    guarantee="no_raise",
                    detail=f"Unexpected {type(exc).__name__}: {exc}",
                    inputs=arg_map,
                    redacted_keys=redacted,
                ) from exc
        return None

    def _register(fn_obj: Callable[..., Any]) -> Callable[..., Any]:
        fn_obj.__guarantees__ = all_specs  # type: ignore[attr-defined]
        fn_obj.__wrapped__ = orig  # type: ignore[attr-defined]
        _GENERATED_WRAPPERS.add(fn_obj)
        if is_staticmethod:
            _mark_staticmethod_target(fn_obj)
        _ENFORCED_SPEC_IDS[fn_obj] = frozenset(id(s) for s in active_specs)
        return fn_obj

    if inspect.isasyncgenfunction(orig):

        @functools.wraps(orig)
        def asyncgen_wrapper(*args: Any, **kwargs: Any) -> Any:
            arg_map, _ = _run_pre(args, kwargs)

            async def _agen() -> Any:
                agen = orig(*args, **kwargs)
                try:
                    while True:
                        pending: GuaranteeViolationError | None = None
                        try:
                            item = await agen.__anext__()
                        except StopAsyncIteration:
                            return
                        except GeneratorExit:
                            raise
                        except BaseException as exc:  # noqa: BLE001
                            pending = _check_exc(exc, arg_map)
                            if pending is None:
                                raise
                        if pending is not None:
                            raise pending
                        yield item
                finally:
                    close_pending: GuaranteeViolationError | None = None
                    try:
                        await agen.aclose()
                    except GeneratorExit:
                        raise
                    except BaseException as exc:  # noqa: BLE001
                        close_pending = _check_exc(exc, arg_map)
                        if close_pending is None:
                            raise
                    if close_pending is not None:
                        raise close_pending

            return _agen()

        return _register(asyncgen_wrapper)

    if inspect.isgeneratorfunction(orig):

        @functools.wraps(orig)
        def gen_wrapper(*args: Any, **kwargs: Any) -> Any:
            arg_map, _ = _run_pre(args, kwargs)

            def _gen() -> Any:
                pending: GuaranteeViolationError | None = None
                try:
                    return (yield from orig(*args, **kwargs))
                except GeneratorExit:
                    raise
                except BaseException as exc:  # noqa: BLE001
                    pending = _check_exc(exc, arg_map)
                    if pending is None:
                        raise
                if pending is not None:
                    raise pending

            return _gen()

        return _register(gen_wrapper)

    if _is_async_callable(orig):

        @functools.wraps(orig)
        async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
            arg_map, saved_shapes = _run_pre(args, kwargs)
            pending: GuaranteeViolationError | None = None
            try:
                result = await orig(*args, **kwargs)
            except BaseException as exc:  # noqa: BLE001
                pending = _check_exc(exc, arg_map)
                if pending is None:
                    raise
            if pending is not None:
                raise pending
            _check_postconditions(
                qualname=qualname,
                arg_map=arg_map,
                result=result,
                returns_specs=returns_specs,
                check_finite=check_finite,
                saved_shapes=saved_shapes,
                ensures_compiled=ensures_compiled,
                redacted=redacted,
            )
            return result

        return _register(async_wrapper)

    @functools.wraps(orig)
    def sync_wrapper(*args: Any, **kwargs: Any) -> Any:
        arg_map, saved_shapes = _run_pre(args, kwargs)
        pending: GuaranteeViolationError | None = None
        try:
            result = orig(*args, **kwargs)
        except BaseException as exc:  # noqa: BLE001
            pending = _check_exc(exc, arg_map)
            if pending is None:
                raise
        if pending is not None:
            raise pending
        _check_postconditions(
            qualname=qualname,
            arg_map=arg_map,
            result=result,
            returns_specs=returns_specs,
            check_finite=check_finite,
            saved_shapes=saved_shapes,
            ensures_compiled=ensures_compiled,
            redacted=redacted,
        )
        return result

    return _register(sync_wrapper)


def _check_numeric_bound(
    *,
    result: Any,
    bound: int | float,
    op_name: str,
    cmp_fn: Callable[[Any, Any], Any],
    qualname: str,
    arg_map: dict[str, Any],
    redacted: frozenset[str],
) -> None:
    shown_res = "<redacted>" if redacted else safe_repr(result)
    if isinstance(result, bool):
        raise GuaranteeViolationError(
            function=qualname,
            guarantee="returns",
            detail=f"Boolean return value {shown_res} is not valid for numeric bound {op_name}={bound!r}.",
            inputs=arg_map,
            result=result,
            redacted_keys=redacted,
        )
    pending_cmp_err: GuaranteeViolationError | None = None
    try:
        ok = bool(cmp_fn(result, bound))
    except (TypeError, ValueError, decimal.InvalidOperation) as exc:
        if redacted:
            pending_cmp_err = GuaranteeViolationError(
                function=qualname,
                guarantee="returns",
                detail=(
                    f"Return value <redacted> ({type(result).__name__}) "
                    f"cannot be compared against {op_name}={bound!r} (details redacted)."
                ),
                inputs=arg_map,
                result=result,
                redacted_keys=redacted,
            )
        else:
            raise GuaranteeViolationError(
                function=qualname,
                guarantee="returns",
                detail=(
                    f"Return value {safe_repr(result)} ({type(result).__name__}) "
                    f"cannot be compared against {op_name}={bound!r}: {exc}"
                ),
                inputs=arg_map,
                result=result,
                redacted_keys=redacted,
            ) from exc
    if pending_cmp_err is not None:
        raise pending_cmp_err
    if not ok:
        raise GuaranteeViolationError(
            function=qualname,
            guarantee="returns",
            detail=f"Return value {shown_res} violates {op_name}={bound!r}.",
            inputs=arg_map,
            result=result,
            redacted_keys=redacted,
        )


def _check_postconditions(
    *,
    qualname: str,
    arg_map: dict[str, Any],
    result: Any,
    returns_specs: list[ReturnsSpec],
    check_finite: bool,
    saved_shapes: list[tuple[str, tuple[int, ...] | None]],
    ensures_compiled: list[tuple[Callable[..., Any], tuple[inspect.Parameter, ...]]],
    redacted: frozenset[str],
) -> None:
    shown_res = "<redacted>" if redacted else safe_repr(result)
    # Check expected return types across all stacked @returns specs before ordering bounds.
    for rspec in returns_specs:
        if rspec.expected_type is not UNSET and not _matches_strict_type(
            result, rspec.expected_type
        ):
            raise GuaranteeViolationError(
                function=qualname,
                guarantee="returns",
                detail=(
                    f"Expected return type {rspec.expected_type!r}, "
                    f"got {type(result).__name__} ({shown_res})."
                ),
                inputs=arg_map,
                result=result,
                redacted_keys=redacted,
            )

    for rspec in returns_specs:
        if rspec.lt is not None:
            _check_numeric_bound(
                result=result, bound=rspec.lt, op_name="lt", cmp_fn=lambda a, b: a < b,
                qualname=qualname, arg_map=arg_map, redacted=redacted,
            )
        if rspec.le is not None:
            _check_numeric_bound(
                result=result, bound=rspec.le, op_name="le", cmp_fn=lambda a, b: a <= b,
                qualname=qualname, arg_map=arg_map, redacted=redacted,
            )
        if rspec.gt is not None:
            _check_numeric_bound(
                result=result, bound=rspec.gt, op_name="gt", cmp_fn=lambda a, b: a > b,
                qualname=qualname, arg_map=arg_map, redacted=redacted,
            )
        if rspec.ge is not None:
            _check_numeric_bound(
                result=result, bound=rspec.ge, op_name="ge", cmp_fn=lambda a, b: a >= b,
                qualname=qualname, arg_map=arg_map, redacted=redacted,
            )
        if rspec.in_set is not None and not _strict_in_set(result, rspec.in_set):
            raise GuaranteeViolationError(
                function=qualname,
                guarantee="returns",
                detail=(
                    f"Return value {shown_res} not in allowed set "
                    f"{sorted(rspec.in_set, key=safe_repr)!r}."
                ),
                inputs=arg_map,
                result=result,
                redacted_keys=redacted,
            )

    if check_finite and _contains_nan_or_inf(result):
        raise GuaranteeViolationError(
            function=qualname,
            guarantee="no_nan_or_inf",
            detail=f"Return value contains NaN or Inf: {shown_res}.",
            inputs=arg_map,
            result=result,
            redacted_keys=redacted,
        )

    for arg_name, before_shape in saved_shapes:
        if before_shape is None:
            raise GuaranteeViolationError(
                function=qualname,
                guarantee="preserves_shape",
                detail=f"Input argument {arg_name!r} has no well-defined runtime shape.",
                inputs=arg_map,
                result=result,
                redacted_keys=redacted,
            )
        after_shape = get_runtime_shape(result)
        if after_shape != before_shape:
            raise GuaranteeViolationError(
                function=qualname,
                guarantee="preserves_shape",
                detail=(
                    f"Return shape {after_shape!r} differs from input {arg_name!r} "
                    f"shape {before_shape!r}."
                ),
                inputs=arg_map,
                result=result,
                redacted_keys=redacted,
            )

    for compiled in ensures_compiled:
        if not _call_predicate(
            compiled, arg_map, qualname=qualname, guarantee="ensures", redacted=redacted, result=result
        ):
            raise GuaranteeViolationError(
                function=qualname,
                guarantee="ensures",
                detail=f"Postcondition predicate returned False for result={shown_res}.",
                inputs=arg_map,
                result=result,
                redacted_keys=redacted,
            )
