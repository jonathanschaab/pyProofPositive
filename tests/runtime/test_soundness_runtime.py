"""Runtime soundness tests for generator @no_raise wrappers and empty-tuple type matching."""

from __future__ import annotations

import asyncio
import collections.abc
import gc
import types
import typing
from typing import (
    AbstractSet,
    Annotated,
    Any,
    Callable,
    Literal,
    Mapping,
    MutableMapping,
    MutableSequence,
    MutableSet,
    Sequence,
    Tuple,
    Union,
)

import pytest

from guarantees import (
    Categorical,
    DiscreteUniform,
    GuaranteeKind,
    GuaranteeViolationError,
    InvalidSpecError,
    ListDist,
    enforce_runtime,
    ensures,
    get_guarantees,
    no_raise,
    pure,
    requires,
    returns,
)
from guarantees._runtime import _matches_strict_type
from guarantees.specs import PredicateSpec


# ---------------------------------------------------------------------------
# 3. @no_raise generator and async generator wrappers
# ---------------------------------------------------------------------------


def test_no_raise_sync_generator_close_runs_cleanup_without_violation() -> None:
    cleaned = False

    @no_raise()
    def gen():
        nonlocal cleaned
        try:
            yield 1
            yield 2
        finally:
            cleaned = True

    wrapped = enforce_runtime(gen)
    g = wrapped()
    assert next(g) == 1
    g.close()
    assert cleaned is True


def test_no_raise_sync_generator_break_and_gc_do_not_error() -> None:
    cleaned = False

    @no_raise()
    def gen():
        nonlocal cleaned
        try:
            yield 10
            yield 20
            yield 30
        finally:
            cleaned = True

    wrapped = enforce_runtime(gen)
    seen: list[int] = []
    for item in wrapped():
        seen.append(item)
        break
    gc.collect()
    assert seen == [10]
    assert cleaned is True


def test_no_raise_sync_generator_preserves_stopiteration_return_value() -> None:
    @no_raise()
    def gen():
        yield "a"
        yield "b"
        return "final-payload"

    wrapped = enforce_runtime(gen)
    g = wrapped()
    assert next(g) == "a"
    assert next(g) == "b"
    with pytest.raises(StopIteration) as exc_info:
        next(g)
    assert exc_info.value.value == "final-payload"


def test_no_raise_sync_generator_still_catches_disallowed_exception() -> None:
    @no_raise()
    def bad_gen():
        yield 1
        raise ValueError("disallowed")

    wrapped = enforce_runtime(bad_gen)
    g = wrapped()
    assert next(g) == 1
    with pytest.raises(GuaranteeViolationError) as exc_info:
        next(g)
    assert exc_info.value.guarantee == "no_raise"


def test_no_raise_async_generator_aclose_runs_cleanup_without_violation() -> None:
    cleaned = False

    @no_raise()
    async def agen():
        nonlocal cleaned
        try:
            yield 1
            yield 2
        finally:
            cleaned = True

    wrapped = enforce_runtime(agen)

    async def _run() -> None:
        ag = wrapped()
        assert await ag.__anext__() == 1
        await ag.aclose()

    asyncio.run(_run())
    assert cleaned is True


def test_no_raise_async_generator_task_cancel_at_yield_propagates_and_cleans_up() -> None:
    cleaned = False
    ready = asyncio.Event()

    @no_raise()
    async def agen():
        nonlocal cleaned
        try:
            yield 1
            yield 2
        finally:
            cleaned = True

    wrapped = enforce_runtime(agen)

    async def _run() -> None:
        g = wrapped()

        async def _consume() -> None:
            try:
                async for item in g:
                    assert item == 1
                    ready.set()
                    await asyncio.sleep(10)
            finally:
                await g.aclose()

        task = asyncio.create_task(_consume())
        await ready.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(_run())
    assert cleaned is True


def test_no_raise_async_generator_athrow_cancelled_at_yield_propagates_and_cleans_up() -> None:
    cleaned = False

    @no_raise()
    async def agen():
        nonlocal cleaned
        try:
            yield 1
            yield 2
        finally:
            cleaned = True

    wrapped = enforce_runtime(agen)

    async def _run() -> None:
        g = wrapped()
        assert await g.__anext__() == 1
        with pytest.raises(asyncio.CancelledError):
            await g.athrow(asyncio.CancelledError("cancelled"))

    asyncio.run(_run())
    assert cleaned is True


def test_no_raise_async_generator_break_and_aclose_runs_cleanup() -> None:
    cleaned = False

    @no_raise()
    async def agen():
        nonlocal cleaned
        try:
            yield 1
            yield 2
            yield 3
        finally:
            cleaned = True

    wrapped = enforce_runtime(agen)

    async def _run() -> list[int]:
        seen: list[int] = []
        g = wrapped()
        async for item in g:
            seen.append(item)
            break
        await g.aclose()
        return seen

    assert asyncio.run(_run()) == [1]
    assert cleaned is True


def test_no_raise_async_generator_still_catches_disallowed_exception() -> None:
    cleaned = False

    @no_raise()
    async def bad_agen():
        nonlocal cleaned
        try:
            yield 1
            raise ValueError("disallowed")
        finally:
            cleaned = True

    wrapped = enforce_runtime(bad_agen)

    async def _run() -> None:
        ag = wrapped()
        assert await ag.__anext__() == 1
        with pytest.raises(GuaranteeViolationError) as exc_info:
            await ag.__anext__()
        assert exc_info.value.guarantee == "no_raise"

    asyncio.run(_run())
    assert cleaned is True


def test_no_raise_sync_passes_through_keyboard_interrupt() -> None:
    sentinel = KeyboardInterrupt("ctrl-c")

    @no_raise()
    def interrupted() -> None:
        raise sentinel

    wrapped = enforce_runtime(interrupted)
    with pytest.raises(KeyboardInterrupt) as exc_info:
        wrapped()
    assert exc_info.value is sentinel


def test_no_raise_async_passes_through_keyboard_interrupt() -> None:
    sentinel = KeyboardInterrupt("ctrl-c")

    @no_raise()
    async def interrupted() -> None:
        raise sentinel

    wrapped = enforce_runtime(interrupted)
    with pytest.raises(KeyboardInterrupt) as exc_info:
        asyncio.run(wrapped())
    assert exc_info.value is sentinel


def test_no_raise_sync_generator_passes_through_keyboard_interrupt() -> None:
    sentinel = KeyboardInterrupt("ctrl-c")

    @no_raise()
    def interrupted_gen():
        yield 1
        raise sentinel

    wrapped = enforce_runtime(interrupted_gen)
    g = wrapped()
    assert next(g) == 1
    with pytest.raises(KeyboardInterrupt) as exc_info:
        next(g)
    assert exc_info.value is sentinel


def test_no_raise_async_generator_passes_through_keyboard_interrupt() -> None:
    sentinel = KeyboardInterrupt("ctrl-c")

    @no_raise()
    async def interrupted_agen():
        yield 1
        raise sentinel

    wrapped = enforce_runtime(interrupted_agen)

    async def _run() -> None:
        ag = wrapped()
        assert await ag.__anext__() == 1
        with pytest.raises(KeyboardInterrupt) as exc_info:
            await ag.__anext__()
        assert exc_info.value is sentinel

    asyncio.run(_run())


def test_no_raise_wraps_runtime_error_as_violation() -> None:
    sentinel = RuntimeError("boom")

    @no_raise()
    def fails() -> None:
        raise sentinel

    wrapped = enforce_runtime(fails)
    with pytest.raises(GuaranteeViolationError) as exc_info:
        wrapped()
    assert exc_info.value.guarantee == "no_raise"
    assert exc_info.value.__cause__ is sentinel


def test_no_raise_wraps_system_exit_unless_allowed() -> None:
    sentinel = SystemExit(2)

    @no_raise()
    def exits() -> None:
        raise sentinel

    wrapped = enforce_runtime(exits)
    with pytest.raises(GuaranteeViolationError) as exc_info:
        wrapped()
    assert exc_info.value.guarantee == "no_raise"
    assert exc_info.value.__cause__ is sentinel


def test_no_raise_allows_system_exit_when_listed_in_allowed() -> None:
    sentinel = SystemExit(3)

    @no_raise(allowed=(SystemExit,))
    def exits_allowed() -> None:
        raise sentinel

    wrapped = enforce_runtime(exits_allowed)
    with pytest.raises(SystemExit) as exc_info:
        wrapped()
    assert exc_info.value is sentinel


# ---------------------------------------------------------------------------
# 4. Empty-tuple runtime type checking (tuple[()] and typing.Tuple[()])
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("annotation", [tuple[()], Tuple[()]])
def test_returns_empty_tuple_accepts_empty_and_rejects_non_empty(annotation: object) -> None:
    @returns(type=annotation)
    def make_tuple(items: tuple[int, ...]) -> tuple[int, ...]:
        return items

    wrapped = enforce_runtime(make_tuple)
    assert wrapped(()) == ()
    with pytest.raises(GuaranteeViolationError) as exc_info:
        wrapped((1, 2, 3))
    assert exc_info.value.guarantee == "returns"


def test_matches_strict_type_handles_legacy_nested_empty_tuple_args() -> None:
    """Python 3.11-style ``typing.Tuple[()]`` stores ``__args__ == ((),)`` while ``get_args`` is ``()``."""
    legacy_empty_tuple = typing._GenericAlias(tuple, ((),))  # type: ignore[attr-defined]
    assert getattr(legacy_empty_tuple, "__args__", None) == ((),)
    assert _matches_strict_type((), legacy_empty_tuple) is True
    assert _matches_strict_type((1, 2, 3), legacy_empty_tuple) is False
    assert _matches_strict_type([], legacy_empty_tuple) is False


@pytest.mark.parametrize("annotation", [tuple, Tuple])
def test_bare_tuple_annotations_still_accept_any_length(annotation: object) -> None:
    assert _matches_strict_type((), annotation) is True
    assert _matches_strict_type((1, "a"), annotation) is True
    assert _matches_strict_type([1, 2], annotation) is False


def test_nested_empty_tuple_annotation_matches_singleton_of_empty_tuple() -> None:
    assert _matches_strict_type(((),), tuple[tuple[()]]) is True
    assert _matches_strict_type((), tuple[tuple[()]]) is False
    assert _matches_strict_type(((1,),), tuple[tuple[()]]) is False
    assert _matches_strict_type(((),), Tuple[Tuple[()]]) is True
    assert _matches_strict_type((), Tuple[Tuple[()]]) is False


# ---------------------------------------------------------------------------
# 5. get_guarantees unwrapping bound methods and descriptors
# ---------------------------------------------------------------------------


def test_get_guarantees_unwraps_bound_methods_and_descriptors() -> None:
    class Service:
        @pure
        @requires(lambda self, x: x >= 0)
        def compute(self, x: int) -> int:
            return x + 1

        @pure
        @classmethod
        def from_value(cls, x: int) -> int:
            return x

        @pure
        @staticmethod
        def helper(x: int) -> int:
            return x

        def undecorated(self, x: int) -> int:
            return x

    svc = Service()
    assert isinstance(svc.compute, types.MethodType)
    assert [s.kind for s in get_guarantees(svc.compute)] == [
        GuaranteeKind.PURE,
        GuaranteeKind.REQUIRES,
    ]
    assert [s.kind for s in get_guarantees(Service.compute)] == [
        GuaranteeKind.PURE,
        GuaranteeKind.REQUIRES,
    ]
    assert [s.kind for s in get_guarantees(Service.from_value)] == [GuaranteeKind.PURE]
    assert [s.kind for s in get_guarantees(svc.from_value)] == [GuaranteeKind.PURE]
    assert [s.kind for s in get_guarantees(Service.helper)] == [GuaranteeKind.PURE]
    assert [s.kind for s in get_guarantees(svc.helper)] == [GuaranteeKind.PURE]
    assert get_guarantees(svc.undecorated) == ()
    assert get_guarantees(Service.undecorated) == ()


# ---------------------------------------------------------------------------
# 6. Eager call-time @requires enforcement on sync and async generators
# ---------------------------------------------------------------------------


def test_sync_generator_checks_requires_eagerly_at_call_time() -> None:
    entered = False

    @requires(lambda n: n >= 0)
    @no_raise()
    def count(n: int):
        """Count from zero."""
        nonlocal entered
        entered = True
        for i in range(n):
            yield i

    wrapped = enforce_runtime(count)
    assert wrapped.__name__ == "count"
    assert wrapped.__doc__ == "Count from zero."
    assert wrapped.__wrapped__ is count

    with pytest.raises(GuaranteeViolationError) as exc_info:
        wrapped(-1)
    assert exc_info.value.guarantee == "requires"
    assert entered is False

    g = wrapped(2)
    assert entered is False
    assert list(g) == [0, 1]
    assert entered is True


def test_async_generator_checks_requires_eagerly_at_call_time() -> None:
    entered = False

    @requires(lambda n: n >= 0)
    @no_raise()
    async def acount(n: int):
        """Async count from zero."""
        nonlocal entered
        entered = True
        for i in range(n):
            yield i

    wrapped = enforce_runtime(acount)
    assert wrapped.__name__ == "acount"
    assert wrapped.__doc__ == "Async count from zero."
    assert wrapped.__wrapped__ is acount

    # Call raises synchronously before creating or advancing the async generator.
    with pytest.raises(GuaranteeViolationError) as exc_info:
        wrapped(-1)
    assert exc_info.value.guarantee == "requires"
    assert entered is False

    async def _collect() -> list[int]:
        ag = wrapped(2)
        assert entered is False
        return [item async for item in ag]

    assert asyncio.run(_collect()) == [0, 1]
    assert entered is True


# ---------------------------------------------------------------------------
# 7. collections.abc generic runtime element validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("annotation", "valid_value", "invalid_value"),
    [
        (collections.abc.Sequence[int], [1, 2], [1, "x"]),
        (collections.abc.Sequence[int], (1, 2), [1, True]),
        (collections.abc.Sequence[int], b"ab", "ab"),
        (collections.abc.Sequence[str], "ab", [1, 2]),
        (Sequence[int], [1, 2], {1, 2}),
        (collections.abc.MutableSequence[int], [1, 2], (1, 2)),
        (MutableSequence[int], [1, 2], [1, False]),
        (collections.abc.Mapping[str, int], {"a": 1}, {"a": True}),
        (collections.abc.Mapping[str, int], types.MappingProxyType({"a": 1}), {1: 1}),
        (Mapping[str, int], {"a": 1}, [("a", 1)]),
        (collections.abc.MutableMapping[str, int], {"a": 1}, types.MappingProxyType({"a": 1})),
        (MutableMapping[str, int], {"a": 1}, {"a": True}),
        (collections.abc.Set[int], {1, 2}, {2, True}),
        (collections.abc.Set[int], frozenset({1, 2}), [1, 2]),
        (AbstractSet[int], frozenset({1, 2}), {1, "x"}),
        (collections.abc.MutableSet[int], {1, 2}, frozenset({1, 2})),
        (MutableSet[int], {1, 2}, {1, False}),
    ],
)
def test_returns_validates_collections_abc_generic_elements(
    annotation: object, valid_value: object, invalid_value: object
) -> None:
    @returns(type=annotation)
    def echo(value: object) -> object:
        return value

    wrapped = enforce_runtime(echo)
    assert wrapped(valid_value) == valid_value
    with pytest.raises(GuaranteeViolationError) as exc_info:
        wrapped(invalid_value)
    assert exc_info.value.guarantee == "returns"


def test_fixed_length_singleton_tuple_not_widened_by_sequence_check() -> None:
    assert _matches_strict_type((1,), tuple[int]) is True
    assert _matches_strict_type((1, 2), tuple[int]) is False
    assert _matches_strict_type((True,), tuple[int]) is False


# ---------------------------------------------------------------------------
# 8. ListDist.enumerate_pmf mutable element non-aliasing
# ---------------------------------------------------------------------------


def test_list_dist_enumerate_pmf_singleton_support_does_not_alias_mutable_elements() -> None:
    source = [1]
    dist = ListDist(Categorical([(source, 1.0)]), DiscreteUniform(2, 2))
    out = dist.enumerate_pmf()
    assert out is not None
    assert len(out) == 1
    values, prob = out[0]
    assert prob == pytest.approx(1.0)
    assert values == [[1], [1]]

    values[0].append(99)
    assert values[0] == [1, 99]
    assert values[1] == [1]
    assert source == [1]


def test_list_dist_enumerate_pmf_multi_support_does_not_alias_mutable_elements() -> None:
    src_a = [1]
    src_b = [2]
    dist = ListDist(Categorical([(src_a, 0.5), (src_b, 0.5)]), DiscreteUniform(2, 2))
    out = dist.enumerate_pmf()
    assert out is not None
    assert len(out) == 4
    assert sum(p for _, p in out) == pytest.approx(1.0)

    seen_ids: set[int] = set()
    for values, _ in out:
        for elem in values:
            assert id(elem) not in seen_ids
            seen_ids.add(id(elem))

    out[0][0][0].append(99)
    assert out[0][0][1] == [1]
    assert all(99 not in elem for values, _ in out[1:] for elem in values)
    assert src_a == [1]
    assert src_b == [2]


def test_list_dist_enumerate_pmf_deep_copies_nested_mutable_in_tuple() -> None:
    inner = [10]
    dist = ListDist(Categorical([((inner,), 1.0)]), DiscreteUniform(2, 2))
    out = dist.enumerate_pmf()
    assert out is not None
    values, _ = out[0]
    values[0][0].append(20)
    assert values[1][0] == [10]
    assert inner == [10]


# ---------------------------------------------------------------------------
# 9. Predicate dispatch with *args and keyword-only parameters
# ---------------------------------------------------------------------------


def test_ensures_var_positional_with_keyword_only_result_binds_once() -> None:
    @ensures(lambda *args, result: result == sum(args))
    def sum_three(a: int, b: int, c: int) -> int:
        return a + b + c

    wrapped = enforce_runtime(sum_three)
    assert wrapped(1, 2, 3) == 6


def test_ensures_var_positional_with_keyword_only_result_reports_violation() -> None:
    @ensures(lambda *args, result: result == sum(args))
    def bad_sum_three(a: int, b: int, c: int) -> int:
        return a + b + c + 1

    wrapped = enforce_runtime(bad_sum_three)
    with pytest.raises(GuaranteeViolationError) as exc_info:
        wrapped(1, 2, 3)
    assert exc_info.value.guarantee == "ensures"
    assert "multiple values" not in exc_info.value.detail


def test_requires_var_positional_with_keyword_only_flag_binds_once() -> None:
    @requires(lambda *args, flag: flag and all(x >= 0 for x in args))
    def gated_sum(a: int, b: int, flag: bool = True) -> int:
        return a + b

    wrapped = enforce_runtime(gated_sum)
    assert wrapped(2, 3, flag=True) == 5
    with pytest.raises(GuaranteeViolationError) as exc_info:
        wrapped(2, 3, flag=False)
    assert exc_info.value.guarantee == "requires"
    assert "multiple values" not in exc_info.value.detail


# ---------------------------------------------------------------------------
# 10. Eager recursive generic-argument validation in @returns(type=...)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_annotation",
    [
        list[123],
        dict[str, 42],
        tuple[int, "bad"],
        Sequence[object()],
        Callable[[123], str],
        Callable[[int], 42],
        list[((),)],
        list[[]],
        list[...],
        Annotated[list[123], "meta"],
        list[dict[str, 42]],
    ],
)
def test_returns_rejects_malformed_generic_type_args_eagerly(bad_annotation: object) -> None:
    with pytest.raises(InvalidSpecError):
        returns(type=bad_annotation)


@pytest.mark.parametrize(
    "valid_annotation",
    [
        None,
        type(None),
        Any,
        Union[int, str, None],
        tuple[()],
        Tuple[()],
        tuple[int, ...],
        list[int],
        list[dict[str, int]],
        dict[str, list[int]],
        Sequence[int],
        Mapping[str, int],
        Callable[[int], str],
        Callable[..., str],
        Callable[[], None],
        Literal["a", 1],
        list[Literal["a", 1]],
        Annotated[list[int], "meta"],
    ],
)
def test_returns_accepts_valid_generic_and_special_type_annotations(
    valid_annotation: object,
) -> None:
    decorator = returns(type=valid_annotation)
    assert callable(decorator)


# ---------------------------------------------------------------------------
# 11. Reserved 'result' parameter rejection for @ensures
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "make_fn",
    [
        lambda: (lambda result: result),
        lambda: (lambda result, /: result),
        lambda: (lambda *, result: result),
    ],
    ids=["positional_or_keyword", "positional_only", "keyword_only"],
)
def test_ensures_rejects_reserved_result_parameter_eagerly(make_fn: Callable[[], Any]) -> None:
    fn = make_fn()
    with pytest.raises(InvalidSpecError, match="reserved for the return value"):
        ensures(lambda result: result > 0)(fn)


def test_ensures_rejects_reserved_result_parameter_on_def_and_staticmethod() -> None:
    with pytest.raises(InvalidSpecError, match="reserved for the return value"):

        @ensures(lambda result: result > 0)
        def pos_or_kw(result: int) -> int:
            return result

    with pytest.raises(InvalidSpecError, match="reserved for the return value"):

        @ensures(lambda result: result > 0)
        def pos_only(result: int, /) -> int:
            return result

    with pytest.raises(InvalidSpecError, match="reserved for the return value"):

        @ensures(lambda result: result > 0)
        def kw_only(*, result: int) -> int:
            return result

    def static_target(result: int) -> int:
        return result

    with pytest.raises(InvalidSpecError, match="reserved for the return value"):
        ensures(lambda result: result > 0)(staticmethod(static_target))


@pytest.mark.parametrize(
    "sig_kind",
    ["positional_or_keyword", "positional_only", "keyword_only"],
)
def test_enforce_runtime_rejects_manually_attached_ensures_with_result_param(
    sig_kind: str,
) -> None:
    if sig_kind == "positional_or_keyword":

        def target(result: int) -> int:
            return result
    elif sig_kind == "positional_only":

        def target(result: int, /) -> int:
            return result
    else:

        def target(*, result: int) -> int:
            return result

    target.__guarantees__ = (  # type: ignore[attr-defined]
        PredicateSpec(kind=GuaranteeKind.ENSURES, predicate=lambda result: result > 0),
    )
    with pytest.raises(InvalidSpecError, match="reserved for the return value"):
        enforce_runtime(target)


def test_ensures_allows_non_reserved_parameter_name() -> None:
    @ensures(lambda val, result: result == val + 1)
    def inc(val: int) -> int:
        return val + 1

    wrapped = enforce_runtime(inc)
    assert wrapped(4) == 5
