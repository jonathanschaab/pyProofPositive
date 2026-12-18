"""Runtime soundness tests for generator @no_raise wrappers and empty-tuple type matching."""

from __future__ import annotations

import asyncio
import gc
import typing
from typing import Tuple

import pytest

from guarantees import GuaranteeViolationError, enforce_runtime, no_raise, returns
from guarantees._runtime import _matches_strict_type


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


def test_no_raise_async_generator_still_catches_disallowed_exception() -> None:
    @no_raise()
    async def bad_agen():
        yield 1
        raise ValueError("disallowed")

    wrapped = enforce_runtime(bad_agen)

    async def _run() -> None:
        ag = wrapped()
        assert await ag.__anext__() == 1
        with pytest.raises(GuaranteeViolationError) as exc_info:
            await ag.__anext__()
        assert exc_info.value.guarantee == "no_raise"

    asyncio.run(_run())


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
