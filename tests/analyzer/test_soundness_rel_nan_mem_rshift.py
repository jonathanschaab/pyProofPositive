"""Tests for container NaN identity in relational checks, while-probe rollback/walrus tracking, and rshift raising guards."""

from __future__ import annotations

import pytest

from guarantees.analyzer import Outcome, ReasonCode, analyze_source
from tests.conftest import find_check


# ---------------------------------------------------------------------------
# 1. @idempotent — list[float], tuple[float, float], and dict[str, float]
# ---------------------------------------------------------------------------


def test_idempotent_list_float_identity_verified() -> None:
    src = """
from guarantees import idempotent, pure

@pure
@idempotent
def f(xs: list[float]) -> list[float]:
    return xs
"""
    rep = analyze_source(src)
    assert find_check(rep, "idempotent", function="f").outcome is Outcome.VERIFIED


def test_idempotent_list_float_shallow_copy_verified() -> None:
    # Shallow copy preserves element object identity in CPython, so copy == orig even for NaN.
    src = """
from guarantees import idempotent, pure

@pure
@idempotent
def f(xs: list[float]) -> list[float]:
    return xs.copy()
"""
    rep = analyze_source(src)
    assert find_check(rep, "idempotent", function="f").outcome is Outcome.VERIFIED


def test_idempotent_list_float_reconstructed_without_nan_guard_inconclusive() -> None:
    src = """
from guarantees import idempotent, pure, requires

@pure
@requires(lambda xs: len(xs) == 1)
@idempotent
def f(xs: list[float]) -> list[float]:
    return [xs[0]]
"""
    rep = analyze_source(src)
    res = find_check(rep, "idempotent", function="f")
    assert res.outcome is Outcome.INCONCLUSIVE
    assert res.outcome is not Outcome.REFUTED
    assert any(h.code is ReasonCode.UNSUPPORTED_CONSTRUCT for h in res.hints)


def test_idempotent_list_float_reconstructed_with_nan_free_precondition_verified() -> None:
    src = """
from guarantees import idempotent, pure, requires

@pure
@requires(lambda xs: len(xs) == 1 and xs[0] == xs[0])
@idempotent
def f(xs: list[float]) -> list[float]:
    return [xs[0]]
"""
    rep = analyze_source(src)
    res = find_check(rep, "idempotent", function="f")
    assert res.outcome is Outcome.VERIFIED


def test_idempotent_list_float_append_on_copy_refuted() -> None:
    src = """
from guarantees import idempotent, pure

@pure
@idempotent
def f(xs: list[float]) -> list[float]:
    ys: list[float] = xs.copy()
    ys.append(1.0)
    return ys
"""
    rep = analyze_source(src)
    assert find_check(rep, "idempotent", function="f").outcome is Outcome.REFUTED


def test_idempotent_scalar_float_identity_still_refuted_for_nan() -> None:
    src = """
from guarantees import idempotent, pure

@pure
@idempotent
def f(x: float) -> float:
    return x
"""
    rep = analyze_source(src)
    assert find_check(rep, "idempotent", function="f").outcome is Outcome.REFUTED


def test_idempotent_tuple_float_identity_verified() -> None:
    src = """
from guarantees import idempotent, pure

@pure
@idempotent
def f(t: tuple[float, float]) -> tuple[float, float]:
    return t
"""
    rep = analyze_source(src)
    assert find_check(rep, "idempotent", function="f").outcome is Outcome.VERIFIED


def test_idempotent_tuple_float_reconstructed_inconclusive() -> None:
    src = """
from guarantees import idempotent, pure

@pure
@idempotent
def f(t: tuple[float, float]) -> tuple[float, float]:
    return (t[0], t[1])
"""
    rep = analyze_source(src)
    res = find_check(rep, "idempotent", function="f")
    assert res.outcome is Outcome.INCONCLUSIVE
    assert res.outcome is not Outcome.REFUTED
    assert any(h.code is ReasonCode.UNSUPPORTED_CONSTRUCT for h in res.hints)


def test_idempotent_dict_str_float_identity_verified() -> None:
    src = """
from guarantees import idempotent, pure

@pure
@idempotent
def f(d: dict[str, float]) -> dict[str, float]:
    return d
"""
    rep = analyze_source(src)
    assert find_check(rep, "idempotent", function="f").outcome is Outcome.VERIFIED


def test_idempotent_dict_str_float_reconstructed_inconclusive() -> None:
    src = """
from guarantees import idempotent, pure, requires

@pure
@requires(lambda d: len(d) == 1 and "a" in d)
@idempotent
def f(d: dict[str, float]) -> dict[str, float]:
    return {"a": d["a"]}
"""
    rep = analyze_source(src)
    res = find_check(rep, "idempotent", function="f")
    assert res.outcome is Outcome.INCONCLUSIVE
    assert res.outcome is not Outcome.REFUTED
    assert any(h.code is ReasonCode.UNSUPPORTED_CONSTRUCT for h in res.hints)


# ---------------------------------------------------------------------------
# 2. @roundtrip — container equality emits UNSUPPORTED_CONSTRUCT on NaN guard
# ---------------------------------------------------------------------------


def test_roundtrip_dict_str_float_identity_verified() -> None:
    src = """
from guarantees import pure, roundtrip

@pure
def dec(d: dict[str, float]) -> dict[str, float]:
    return d

@pure
@roundtrip(dec)
def enc(d: dict[str, float]) -> dict[str, float]:
    return d
"""
    rep = analyze_source(src)
    assert find_check(rep, "roundtrip", function="enc").outcome is Outcome.VERIFIED


def test_roundtrip_list_float_identity_verified() -> None:
    src = """
from guarantees import pure, roundtrip

@pure
def dec(xs: list[float]) -> list[float]:
    return xs

@pure
@roundtrip(dec)
def enc(xs: list[float]) -> list[float]:
    return xs
"""
    rep = analyze_source(src)
    assert find_check(rep, "roundtrip", function="enc").outcome is Outcome.VERIFIED


@pytest.mark.parametrize(
    ("pre", "typ", "rebuild_expr"),
    [
        ('lambda d: len(d) == 1 and "a" in d', "dict[str, float]", '{"a": d["a"]}'),
        ("lambda d: len(d) == 1", "list[float]", "[d[0]]"),
    ],
)
def test_roundtrip_float_container_rebuilt_inconclusive_unsupported_construct(
    pre: str, typ: str, rebuild_expr: str
) -> None:
    src = f"""
from guarantees import pure, requires, roundtrip

@pure
@requires({pre})
def dec(d: {typ}) -> {typ}:
    return {rebuild_expr}

@pure
@requires({pre})
@roundtrip(dec)
def enc(d: {typ}) -> {typ}:
    return d
"""
    rep = analyze_source(src)
    res = find_check(rep, "roundtrip", function="enc")
    assert res.outcome is Outcome.INCONCLUSIVE
    assert res.outcome is not Outcome.REFUTED
    assert any(h.code is ReasonCode.UNSUPPORTED_CONSTRUCT for h in res.hints)
    assert not any(h.code is ReasonCode.RETURN_TYPE_MISMATCH for h in res.hints)


# ---------------------------------------------------------------------------
# 3. @max_memory — while-loop zero-alloc probe rollback and test walrus tracking
# ---------------------------------------------------------------------------


def test_max_memory_bounded_allocating_while_no_stale_probe_hint() -> None:
    src = """
from guarantees import max_memory, requires

@requires(lambda n: 0 <= n <= 5)
@max_memory(bytes=4096)
def build(n: int) -> list[int]:
    out: list[int] = []
    i = 0
    while i < n:  # decreases: n - i
        out.append(i)
        i = i + 1
    return out
"""
    rep = analyze_source(src)
    res = find_check(rep, "max_memory", function="build")
    assert res.outcome is Outcome.VERIFIED
    assert not any(h.code is ReasonCode.MEMORY_UNPROVEN for h in res.hints)


def test_max_memory_while_probe_rolls_back_hints_and_unsupported() -> None:
    # Inner `out` is mutated across iterations so the havoced probe cannot bound
    # `len(out)` and emits a probe hint / unsupported marker, while bounded
    # unrolling proves the total allocation fits in budget without stale hints.
    src = """
from guarantees import max_memory, requires

@requires(lambda n: 0 <= n <= 3)
@max_memory(bytes=4096)
def build_copy(n: int) -> list[int]:
    out: list[int] = []
    i = 0
    while i < n:  # decreases: n - i
        out.append(i)
        tmp = out.copy()
        i = i + 1
    return out
"""
    rep = analyze_source(src)
    res = find_check(rep, "max_memory", function="build_copy")
    assert res.outcome is Outcome.VERIFIED
    assert not any(h.code is ReasonCode.MEMORY_UNPROVEN for h in res.hints)


def test_max_memory_while_walrus_in_test_tracks_modified_target() -> None:
    src = """
from guarantees import max_memory

@max_memory(bytes=128)
def shift_walrus(k: int) -> int:
    x = 1
    y = 0
    while (x := x + 1) < k:
        y = 1 << x
    return y
"""
    rep = analyze_source(src)
    res = find_check(rep, "max_memory", function="shift_walrus")
    assert res.outcome is not Outcome.VERIFIED


def test_max_memory_while_walrus_shift_growth_not_treated_as_constant() -> None:
    src = """
from guarantees import max_memory

@max_memory(bytes=128)
def grow_walrus(n: int) -> int:
    while (n := n - 1) > 0:
        x = 1 << n
    return n
"""
    rep = analyze_source(src)
    res = find_check(rep, "max_memory", function="grow_walrus")
    assert res.outcome is not Outcome.VERIFIED


# ---------------------------------------------------------------------------
# 4. @non_blocking / @terminates — right shift with non-constant count may raise
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("op_stmt",),
    [
        ("y = 1 >> k",),
        ("y >>= k",),
    ],
)
def test_non_blocking_while_true_variable_rshift_not_refuted(op_stmt: str) -> None:
    src = f"""
from guarantees import non_blocking

@non_blocking
async def f(k: int) -> int:
    y = 1
    while True:
        {op_stmt}
    return y
"""
    rep = analyze_source(src)
    res = find_check(rep, "non_blocking", function="f")
    assert res.outcome is not Outcome.REFUTED


@pytest.mark.parametrize(
    ("op_stmt",),
    [
        ("y = 1 >> 1",),
        ("y >>= 1",),
    ],
)
def test_non_blocking_while_true_nonneg_const_rshift_refuted(op_stmt: str) -> None:
    src = f"""
from guarantees import non_blocking

@non_blocking
async def f() -> int:
    y = 1
    while True:
        {op_stmt}
    return y
"""
    rep = analyze_source(src)
    res = find_check(rep, "non_blocking", function="f")
    assert res.outcome is Outcome.REFUTED
    assert res.reason_code is not ReasonCode.NOT_ASYNC_FUNCTION


@pytest.mark.parametrize(
    ("op_stmt",),
    [
        ("y = 1 >> k",),
        ("y >>= k",),
    ],
)
def test_terminates_for_append_variable_rshift_not_refuted(op_stmt: str) -> None:
    src = f"""
from guarantees import terminates

@terminates
def f(xs: list[int], k: int) -> int:
    y = 1
    for x in xs:
        xs.append(x)
        {op_stmt}
    return y
"""
    rep = analyze_source(src)
    res = find_check(rep, "terminates", function="f")
    assert res.outcome is not Outcome.REFUTED


@pytest.mark.parametrize(
    ("op_stmt",),
    [
        ("y = 1 >> 1",),
        ("y >>= 1",),
    ],
)
def test_terminates_for_append_nonneg_const_rshift_refuted(op_stmt: str) -> None:
    src = f"""
from guarantees import terminates

@terminates
def f(xs: list[int]) -> int:
    y = 1
    for x in xs:
        xs.append(x)
        {op_stmt}
    return y
"""
    rep = analyze_source(src)
    assert find_check(rep, "terminates", function="f").outcome is Outcome.REFUTED
