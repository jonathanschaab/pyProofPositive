"""Tests for the zero-dependency guarantees runtime package."""

from __future__ import annotations

import array
import asyncio
import collections
import copy
import dataclasses
import decimal
import functools
import math
import os
import pickle
import random
import subprocess
import sys
import threading
from fractions import Fraction
from typing import Annotated, Any, Literal

import pytest

import guarantees
from guarantees import (
    DEFAULT_SPRT_ALPHA,
    DEFAULT_SPRT_BETA,
    DEFAULT_SPRT_DELTA,
    DEFAULT_SPRT_MAX_SAMPLES,
    DEFAULT_SPRT_SEED,
    UNSET,
    Bernoulli,
    BigO,
    Categorical,
    ComplexitySpec,
    DiscreteUniform,
    Geometric,
    GuaranteeKind,
    GuaranteeSpec,
    GuaranteeViolationError,
    InputDistSpec,
    InvalidSpecError,
    JointDist,
    ListDist,
    MaxMemorySpec,
    NoRaiseSpec,
    Normal,
    O,
    PercentileComplexitySpec,
    PredicateSpec,
    PreservesShapeSpec,
    ReturnsSpec,
    RoundtripSpec,
    SanitizedSpec,
    SecretArgsSpec,
    Shape,
    SinkMarkerSpec,
    ThreadSafeSpec,
    Uniform,
    anti_monotonic,
    blocking,
    broadcast_safe,
    complexity,
    constant_time,
    deterministic,
    enforce_runtime,
    ensures,
    get_guarantees,
    idempotent,
    impure,
    input_dist,
    io,
    is_runtime_check_enabled,
    max_memory,
    monotonic,
    no_io,
    no_leak,
    no_nan_or_inf,
    no_raise,
    non_blocking,
    nondeterministic,
    percentile_complexity,
    preserves_shape,
    pure,
    read_only,
    requires,
    returns,
    roundtrip,
    sanitized,
    sanitizer,
    sink,
    terminates,
    thread_safe,
)
from guarantees._runtime import _contains_nan_or_inf
from guarantees.complexity import Term
from guarantees.exceptions import safe_repr
from guarantees.shapes import get_runtime_shape


def _identity_inverse(x: int) -> int:
    return x


class _CustomBaseExit(BaseException):
    """Non-Exception BaseException subclass for testing @no_raise interception."""


class _FaultyRepr:
    def __repr__(self) -> str:
        raise RuntimeError("repr exploded")


# ---------------------------------------------------------------------------
# Import isolation, public exports, and all 31 decorators
# ---------------------------------------------------------------------------


def test_runtime_package_has_zero_third_party_imports() -> None:
    """Importing guarantees works with z3 blocked and never imports guarantees.analyzer."""
    script = (
        "import sys\n"
        "class BlockZ3:\n"
        "    def find_spec(self, name, path, target=None):\n"
        "        if name == 'z3' or name.startswith('z3.'):\n"
        "            raise ImportError('z3 blocked')\n"
        "        return None\n"
        "sys.meta_path.insert(0, BlockZ3())\n"
        "import guarantees\n"
        "assert 'z3' not in sys.modules\n"
        "assert 'guarantees.analyzer' not in sys.modules\n"
        "@guarantees.pure\n"
        "def f(x: int) -> int: return x + 1\n"
        "assert f(2) == 3\n"
        "assert len(f.__guarantees__) == 1\n"
    )
    proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


def test_public_all_exports_all_spec_subclasses_unset_and_sprt_defaults() -> None:
    exported = set(guarantees.__all__)
    expected_specs = {GuaranteeSpec.__name__, *(cls.__name__ for cls in GuaranteeSpec.__subclasses__())}
    expected_constants = {
        "UNSET",
        "DEFAULT_SPRT_ALPHA",
        "DEFAULT_SPRT_BETA",
        "DEFAULT_SPRT_DELTA",
        "DEFAULT_SPRT_MAX_SAMPLES",
        "DEFAULT_SPRT_SEED",
    }
    assert expected_specs <= exported
    assert expected_constants <= exported
    assert DEFAULT_SPRT_ALPHA > 0 and DEFAULT_SPRT_BETA > 0 and DEFAULT_SPRT_DELTA > 0
    assert DEFAULT_SPRT_MAX_SAMPLES >= 1 and isinstance(DEFAULT_SPRT_SEED, int)
    assert pickle.loads(pickle.dumps(UNSET)) is UNSET


_ALL_DECORATOR_CASES: list[tuple[Any, GuaranteeKind, type[GuaranteeSpec]]] = [
    # 24 guarantee decorators
    (requires(lambda x: x >= 0), GuaranteeKind.REQUIRES, PredicateSpec),
    (ensures(lambda x, result: result >= 0), GuaranteeKind.ENSURES, PredicateSpec),
    (returns(type=int), GuaranteeKind.RETURNS, ReturnsSpec),
    (no_raise, GuaranteeKind.NO_RAISE, NoRaiseSpec),
    (terminates, GuaranteeKind.TERMINATES, GuaranteeSpec),
    (complexity(O("n")), GuaranteeKind.COMPLEXITY, ComplexitySpec),
    (
        percentile_complexity(0.95, O("1"), dist=DiscreteUniform(0, 1)),
        GuaranteeKind.PERCENTILE_COMPLEXITY,
        PercentileComplexitySpec,
    ),
    (max_memory(bytes=512), GuaranteeKind.MAX_MEMORY, MaxMemorySpec),
    (pure, GuaranteeKind.PURE, GuaranteeSpec),
    (read_only, GuaranteeKind.READ_ONLY, GuaranteeSpec),
    (no_io, GuaranteeKind.NO_IO, GuaranteeSpec),
    (non_blocking, GuaranteeKind.NON_BLOCKING, GuaranteeSpec),
    (thread_safe, GuaranteeKind.THREAD_SAFE, ThreadSafeSpec),
    (no_leak(["x"]), GuaranteeKind.NO_LEAK, SecretArgsSpec),
    (sanitized("x", "sql"), GuaranteeKind.SANITIZED, SanitizedSpec),
    (constant_time(["x"]), GuaranteeKind.CONSTANT_TIME, SecretArgsSpec),
    (idempotent, GuaranteeKind.IDEMPOTENT, GuaranteeSpec),
    (monotonic, GuaranteeKind.MONOTONIC, GuaranteeSpec),
    (anti_monotonic, GuaranteeKind.ANTI_MONOTONIC, GuaranteeSpec),
    (deterministic, GuaranteeKind.DETERMINISTIC, GuaranteeSpec),
    (roundtrip(_identity_inverse), GuaranteeKind.ROUNDTRIP, RoundtripSpec),
    (no_nan_or_inf, GuaranteeKind.NO_NAN_OR_INF, GuaranteeSpec),
    (preserves_shape, GuaranteeKind.PRESERVES_SHAPE, PreservesShapeSpec),
    (broadcast_safe, GuaranteeKind.BROADCAST_SAFE, GuaranteeSpec),
    # 2 auxiliary metadata decorators
    (input_dist(x=DiscreteUniform(0, 1)), GuaranteeKind.INPUT_DIST, InputDistSpec),
    (sanitizer("sql"), GuaranteeKind.SANITIZER, SinkMarkerSpec),
    # 5 external/stub effect markers
    (io, GuaranteeKind.IO, GuaranteeSpec),
    (impure, GuaranteeKind.IMPURE, GuaranteeSpec),
    (blocking, GuaranteeKind.BLOCKING, GuaranteeSpec),
    (nondeterministic, GuaranteeKind.NONDETERMINISTIC, GuaranteeSpec),
    (sink("sql"), GuaranteeKind.SINK, SinkMarkerSpec),
]


def test_decorator_table_covers_all_31_guarantee_kinds() -> None:
    assert len(_ALL_DECORATOR_CASES) == 31
    assert {kind for _, kind, _ in _ALL_DECORATOR_CASES} == set(GuaranteeKind)


@pytest.mark.parametrize(
    ("decorator", "expected_kind", "expected_cls"),
    _ALL_DECORATOR_CASES,
    ids=[k.value for _, k, _ in _ALL_DECORATOR_CASES],
)
def test_decorator_attaches_expected_spec_subclass(
    monkeypatch: pytest.MonkeyPatch,
    decorator: Any,
    expected_kind: GuaranteeKind,
    expected_cls: type[GuaranteeSpec],
) -> None:
    monkeypatch.delenv("GUARANTEES_RUNTIME_CHECK", raising=False)

    def sample(x: int) -> int:
        return x

    decorated = decorator(sample)
    assert decorated is sample
    specs = get_guarantees(decorated)
    assert len(specs) == 1
    assert type(specs[0]) is expected_cls
    assert specs[0].kind is expected_kind


@pytest.mark.parametrize(
    "factory",
    [
        lambda: PredicateSpec(kind=GuaranteeKind.PURE, predicate=lambda x: True),
        lambda: ReturnsSpec(kind=GuaranteeKind.PURE),
        lambda: NoRaiseSpec(kind=GuaranteeKind.PURE),
        lambda: ComplexitySpec(kind=GuaranteeKind.PURE, bound=O("1")),
        lambda: PercentileComplexitySpec(kind=GuaranteeKind.PURE, percentile=0.9, bound=O("1")),
        lambda: InputDistSpec(kind=GuaranteeKind.PURE, params=()),
        lambda: MaxMemorySpec(kind=GuaranteeKind.PURE, limit=16),
        lambda: ThreadSafeSpec(kind=GuaranteeKind.PURE),
        lambda: SecretArgsSpec(kind=GuaranteeKind.PURE, secret_args=("x",)),
        lambda: SanitizedSpec(kind=GuaranteeKind.PURE, arg="x", sink="sql"),
        lambda: SinkMarkerSpec(kind=GuaranteeKind.PURE, sink="sql"),
        lambda: RoundtripSpec(kind=GuaranteeKind.PURE, inverse_fn=_identity_inverse),
        lambda: PreservesShapeSpec(kind=GuaranteeKind.PURE),
    ],
)
def test_spec_subclass_rejects_mismatched_kind(factory: Any) -> None:
    with pytest.raises(InvalidSpecError):
        factory()


def test_direct_dunder_guarantees_and_zero_cost_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GUARANTEES_RUNTIME_CHECK", raising=False)
    assert not is_runtime_check_enabled()

    def orig(x: int) -> int:
        return x * 2

    decorated = pure(returns(type=int, ge=0)(requires(lambda x: x >= 0)(orig)))
    assert decorated is orig
    specs = orig.__guarantees__  # type: ignore[attr-defined]
    assert [s.kind for s in specs] == [
        GuaranteeKind.PURE,
        GuaranteeKind.RETURNS,
        GuaranteeKind.REQUIRES,
    ]
    assert get_guarantees(orig) == specs
    assert decorated(-5) == -10


def test_python_optimize_disables_runtime_checks_even_with_env_var() -> None:
    env = {**os.environ, "GUARANTEES_RUNTIME_CHECK": "1"}
    script = (
        "from guarantees import requires, enforce_runtime, is_runtime_check_enabled\n"
        "assert not is_runtime_check_enabled()\n"
        "def base(x: int) -> int: return x\n"
        "dec = requires(lambda x: x > 0)(base)\n"
        "assert dec is base\n"
        "assert enforce_runtime(dec) is base\n"
        "assert dec(-99) == -99\n"
    )
    proc = subprocess.run(
        [sys.executable, "-O", "-c", script], env=env, capture_output=True, text=True, check=False
    )
    assert proc.returncode == 0, proc.stderr


# ---------------------------------------------------------------------------
# Runtime enforcement: @requires, @ensures, @returns, @no_nan_or_inf
# ---------------------------------------------------------------------------


def test_opt_in_runtime_checks_via_env_var(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GUARANTEES_RUNTIME_CHECK", "1")
    assert is_runtime_check_enabled()

    @requires(lambda x: x >= 0)
    @ensures(lambda x, result: result >= x)
    @returns(type=int, ge=0)
    @no_raise
    def inc(x: int) -> int:
        return x + 1

    assert inc(3) == 4
    assert len(get_guarantees(inc)) == 4
    with pytest.raises(GuaranteeViolationError) as exc_info:
        inc(-1)
    assert exc_info.value.guarantee == "requires"


def test_ensures_violation_on_false_predicate(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GUARANTEES_RUNTIME_CHECK", raising=False)

    @ensures(lambda x, result: result > x)
    def bad_inc(x: int) -> int:
        return x

    checked = enforce_runtime(bad_inc)
    with pytest.raises(GuaranteeViolationError) as exc:
        checked(7)
    assert exc.value.guarantee == "ensures"
    assert exc.value.result == 7


def test_ensures_violation_when_predicate_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GUARANTEES_RUNTIME_CHECK", raising=False)

    @ensures(lambda result: (1 // result) > 0)
    def zero() -> int:
        return 0

    with pytest.raises(GuaranteeViolationError) as exc:
        enforce_runtime(zero)()
    assert exc.value.guarantee == "ensures"
    assert "ZeroDivisionError" in exc.value.detail


def test_ensures_violation_on_unmatched_predicate_parameter(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GUARANTEES_RUNTIME_CHECK", raising=False)

    @ensures(lambda missing, result: result == missing)
    def f(x: int) -> int:
        return x

    with pytest.raises(GuaranteeViolationError) as exc:
        enforce_runtime(f)(1)
    assert exc.value.guarantee == "ensures"
    assert "missing" in exc.value.detail


@pytest.mark.parametrize(
    ("kwargs", "ok_val", "bad_val"),
    [
        ({"lt": 10}, 9, 10),
        ({"le": 10}, 10, 11),
        ({"gt": 0}, 1, 0),
        ({"ge": 0}, 0, -1),
        ({"ge": 0.0}, 0.0, float("nan")),
        ({"le": 10.0}, 1.0, float("nan")),
        ({"ge": 0}, 1, True),
        ({"lt": 5}, 1, False),
        ({"ge": 0}, 1, "not-a-number"),
    ],
)
def test_returns_numeric_bounds(
    monkeypatch: pytest.MonkeyPatch,
    kwargs: dict[str, Any],
    ok_val: Any,
    bad_val: Any,
) -> None:
    monkeypatch.delenv("GUARANTEES_RUNTIME_CHECK", raising=False)

    @returns(**kwargs)
    def echo(v: Any) -> Any:
        return v

    checked = enforce_runtime(echo)
    assert checked(ok_val) == ok_val
    with pytest.raises(GuaranteeViolationError) as exc:
        checked(bad_val)
    assert exc.value.guarantee == "returns"


@pytest.mark.parametrize(
    ("allowed", "value", "should_pass"),
    [
        ({1, 2}, 1, True),
        ({1, 2}, True, False),
        ({1, 2}, 1.0, False),
        ({1, 2}, 1 + 0j, False),
        ({True}, True, True),
        ({True}, 1, False),
        ({1.0}, 1.0, True),
        ({1.0}, 1, False),
        ({1.0}, 1 + 0j, False),
        ({1 + 0j}, 1 + 0j, True),
        ({1 + 0j}, 1.0, False),
        ({0}, False, False),
        ({0}, 0.0, False),
        ({0}, 0j, False),
        (("ok", "err"), "ok", True),
        (("ok", "err"), "other", False),
    ],
)
def test_returns_in_set_strict_numeric_and_bool_equality(
    monkeypatch: pytest.MonkeyPatch,
    allowed: Any,
    value: Any,
    should_pass: bool,
) -> None:
    monkeypatch.delenv("GUARANTEES_RUNTIME_CHECK", raising=False)

    @returns(in_set=allowed)
    def echo(v: Any) -> Any:
        return v

    checked = enforce_runtime(echo)
    if should_pass:
        assert checked(value) == value
    else:
        with pytest.raises(GuaranteeViolationError) as exc:
            checked(value)
        assert exc.value.guarantee == "returns"


@pytest.mark.parametrize(
    ("expected_type", "good", "bad"),
    [
        (int, 42, True),
        (None, None, 0),
        (type(None), None, False),
        (list[int], [1, 2], [1, True]),
        (list[int], [], "abc"),
        (dict[str, int], {"a": 1}, {"a": True}),
        (dict[str, int], {"a": 1}, {1: 1}),
        (tuple[int, str], (1, "x"), (1, 2)),
        (tuple[int, str], (1, "x"), (1,)),
        (tuple[int, ...], (1, 2, 3), (1, False)),
        (tuple[()], (), (1,)),
        (Literal[1, "a"], 1, True),
        (Literal[1, "a"], "a", 1.0),
        (Annotated[int, "positive"], 5, False),
        (int | str, "hi", 3.14),
        ((int, str), 3, True),
    ],
)
def test_returns_parameterized_and_strict_types(
    monkeypatch: pytest.MonkeyPatch,
    expected_type: Any,
    good: Any,
    bad: Any,
) -> None:
    monkeypatch.delenv("GUARANTEES_RUNTIME_CHECK", raising=False)

    @returns(type=expected_type)
    def echo(v: Any) -> Any:
        return v

    checked = enforce_runtime(echo)
    assert checked(good) == good
    with pytest.raises(GuaranteeViolationError) as exc:
        checked(bad)
    assert exc.value.guarantee == "returns"


def test_no_nan_or_inf_runtime_violation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GUARANTEES_RUNTIME_CHECK", raising=False)

    @no_nan_or_inf
    def produce(v: Any) -> Any:
        return v

    checked = enforce_runtime(produce)
    assert checked(1.5) == 1.5
    with pytest.raises(GuaranteeViolationError) as exc:
        checked(float("inf"))
    assert exc.value.guarantee == "no_nan_or_inf"


# ---------------------------------------------------------------------------
# Callable kinds, descriptors, wrapper composition, and shared-base isolation
# ---------------------------------------------------------------------------


def test_async_function_runtime_enforcement(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GUARANTEES_RUNTIME_CHECK", "1")

    @requires(lambda x: x > 0)
    @returns(type=int, gt=0)
    async def async_inc(x: int) -> int:
        return x + 1

    assert asyncio.run(async_inc(4)) == 5
    with pytest.raises(GuaranteeViolationError) as exc:
        asyncio.run(async_inc(0))
    assert exc.value.guarantee == "requires"


def test_async_callable_instance_runtime_enforcement(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GUARANTEES_RUNTIME_CHECK", "1")

    class AsyncAdder:
        def __init__(self, delta: int) -> None:
            self.delta = delta

        async def __call__(self, x: int) -> int:
            return x + self.delta

    adder = returns(type=int, gt=0)(AsyncAdder(1))
    assert asyncio.run(adder(2)) == 3
    with pytest.raises(GuaranteeViolationError) as exc:
        asyncio.run(adder(-5))
    assert exc.value.guarantee == "returns"


def test_generator_runtime_enforcement(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GUARANTEES_RUNTIME_CHECK", "1")

    @requires(lambda n: n >= 0)
    @no_raise
    def count_up(n: int, boom: bool = False):  # type: ignore[no-untyped-def]
        for i in range(n):
            if boom and i == 1:
                raise RuntimeError("boom")
            yield i

    assert list(count_up(3)) == [0, 1, 2]
    with pytest.raises(GuaranteeViolationError) as e_req:
        list(count_up(-1))
    assert e_req.value.guarantee == "requires"
    with pytest.raises(GuaranteeViolationError) as e_nr:
        list(count_up(3, boom=True))
    assert e_nr.value.guarantee == "no_raise"


def test_async_generator_runtime_enforcement(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GUARANTEES_RUNTIME_CHECK", "1")

    @requires(lambda n: n >= 0)
    @no_raise
    async def acount(n: int, boom: bool = False):  # type: ignore[no-untyped-def]
        for i in range(n):
            if boom and i == 1:
                raise RuntimeError("boom")
            yield i

    async def _collect(n: int, boom: bool = False) -> list[int]:
        return [item async for item in acount(n, boom=boom)]

    assert asyncio.run(_collect(3)) == [0, 1, 2]
    with pytest.raises(GuaranteeViolationError) as e_req:
        asyncio.run(_collect(-1))
    assert e_req.value.guarantee == "requires"
    with pytest.raises(GuaranteeViolationError) as e_nr:
        asyncio.run(_collect(3, boom=True))
    assert e_nr.value.guarantee == "no_raise"


def test_staticmethod_and_classmethod_decoration_and_enforcement(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("GUARANTEES_RUNTIME_CHECK", raising=False)

    class Ops:
        scale = 10

        @returns(type=int, ge=0)
        @staticmethod
        def s_fn(x: int) -> int:
            return x

        @returns(type=int, ge=0)
        @classmethod
        def c_fn(cls, x: int) -> int:
            return x * cls.scale

    assert len(get_guarantees(Ops.__dict__["s_fn"])) == 1
    assert len(get_guarantees(Ops.__dict__["c_fn"])) == 1

    enforced_s = enforce_runtime(Ops.__dict__["s_fn"])
    enforced_c = enforce_runtime(Ops.__dict__["c_fn"])
    assert isinstance(enforced_s, staticmethod)
    assert isinstance(enforced_c, classmethod)
    assert enforced_s.__get__(None, Ops)(2) == 2
    assert enforced_c.__get__(None, Ops)(2) == 20
    with pytest.raises(GuaranteeViolationError):
        enforced_s.__get__(None, Ops)(-1)
    with pytest.raises(GuaranteeViolationError):
        enforced_c.__get__(None, Ops)(-1)


def test_unhashable_callable_dataclass(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GUARANTEES_RUNTIME_CHECK", "1")

    @dataclasses.dataclass
    class MutableAdder:
        bias: int
        tags: list[str] = dataclasses.field(default_factory=list)

        def __call__(self, x: int) -> int:
            return x + self.bias

    inst = MutableAdder(bias=3)
    with pytest.raises(TypeError):
        hash(inst)
    wrapped = returns(type=int, gt=0)(inst)
    assert wrapped(1) == 4
    with pytest.raises(GuaranteeViolationError):
        wrapped(-10)


def test_decorators_and_enforce_runtime_reject_classes_and_non_callables() -> None:
    class Sample:
        pass

    with pytest.raises(InvalidSpecError):
        pure(Sample)  # type: ignore[arg-type]
    with pytest.raises(InvalidSpecError):
        returns(type=int)(Sample)  # type: ignore[arg-type]
    with pytest.raises(InvalidSpecError):
        pure(123)  # type: ignore[arg-type]
    with pytest.raises(InvalidSpecError):
        enforce_runtime(Sample)  # type: ignore[arg-type]
    with pytest.raises(InvalidSpecError):
        enforce_runtime("not_callable")  # type: ignore[arg-type]


def test_interposed_functools_wraps_executes_once(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GUARANTEES_RUNTIME_CHECK", "1")
    user_calls = 0
    inner_req_calls = 0

    def count_calls(fn: Any) -> Any:
        @functools.wraps(fn)
        def inner(x: int) -> int:
            nonlocal user_calls
            user_calls += 1
            return fn(x)

        return inner

    def check_pos(x: int) -> bool:
        nonlocal inner_req_calls
        inner_req_calls += 1
        return x > 0

    @returns(type=int, gt=0)
    @count_calls
    @requires(check_pos)
    def double(x: int) -> int:
        return x * 2

    assert double(5) == 10
    assert user_calls == 1
    assert inner_req_calls == 1


def test_shared_undecorated_base_not_mutated_under_runtime_mode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GUARANTEES_RUNTIME_CHECK", "1")

    def base(x: int) -> int:
        return x

    wrapped_a = returns(type=int, gt=0)(base)
    wrapped_b = returns(type=int, lt=0)(base)

    assert wrapped_a is not base
    assert wrapped_b is not base
    assert get_guarantees(base) == ()
    assert wrapped_a(5) == 5
    assert wrapped_b(-5) == -5
    with pytest.raises(GuaranteeViolationError):
        wrapped_a(-1)
    with pytest.raises(GuaranteeViolationError):
        wrapped_b(1)


def test_decorating_existing_wrapper_with_env_off_recompiles_wrapper(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GUARANTEES_RUNTIME_CHECK", "1")

    @requires(lambda x: x >= 0)
    def identity(x: int) -> int:
        return x

    monkeypatch.delenv("GUARANTEES_RUNTIME_CHECK", raising=False)
    assert not is_runtime_check_enabled()

    recompiled = returns(type=int, le=10)(identity)
    assert recompiled is not identity
    assert len(get_guarantees(recompiled)) == 2
    assert recompiled(5) == 5
    with pytest.raises(GuaranteeViolationError) as e_req:
        recompiled(-1)
    assert e_req.value.guarantee == "requires"
    with pytest.raises(GuaranteeViolationError) as e_ret:
        recompiled(11)
    assert e_ret.value.guarantee == "returns"


# ---------------------------------------------------------------------------
# Decorator-specific runtime contracts and signature rules
# ---------------------------------------------------------------------------


def test_no_raise_catches_base_exception_and_preserves_guarantee_violation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("GUARANTEES_RUNTIME_CHECK", raising=False)

    @no_raise(allowed=(ValueError,))
    def action(mode: str) -> int:
        if mode == "value":
            raise ValueError("allowed")
        if mode == "base":
            raise _CustomBaseExit("fatal")
        if mode == "violation":
            raise GuaranteeViolationError(
                function="inner", guarantee="requires", detail="inner precond"
            )
        return 1

    checked = enforce_runtime(action)
    assert checked("ok") == 1
    with pytest.raises(ValueError, match="allowed"):
        checked("value")
    with pytest.raises(GuaranteeViolationError) as e_base:
        checked("base")
    assert e_base.value.guarantee == "no_raise"
    assert "_CustomBaseExit" in e_base.value.detail
    with pytest.raises(GuaranteeViolationError) as e_inner:
        checked("violation")
    assert e_inner.value.guarantee == "requires"
    assert e_inner.value.function == "inner"


def test_no_raise_strict_keyword_only_allowed() -> None:
    def f() -> int:
        return 1

    with pytest.raises(InvalidSpecError):
        no_raise((ValueError,))  # type: ignore[call-overload]
    with pytest.raises(InvalidSpecError):
        no_raise(f, allowed=(ValueError,))  # type: ignore[call-overload]
    with pytest.raises(InvalidSpecError):
        no_raise(allowed=[ValueError])  # type: ignore[arg-type]
    with pytest.raises(InvalidSpecError):
        no_raise(allowed=(int,))  # type: ignore[arg-type]


def test_max_memory_keyword_only_and_callable_limit() -> None:
    with pytest.raises(TypeError):
        max_memory(1024)  # type: ignore[misc]
    with pytest.raises(InvalidSpecError):
        max_memory(bytes=int)  # type: ignore[arg-type]
    with pytest.raises(InvalidSpecError):
        max_memory(bytes=-1)
    with pytest.raises(InvalidSpecError):
        max_memory(bytes=True)

    fn_limit = lambda n: 64 + 8 * n  # noqa: E731

    @max_memory(bytes=fn_limit)
    def alloc(n: int) -> int:
        return n

    spec = get_guarantees(alloc)[0]
    assert isinstance(spec, MaxMemorySpec)
    assert spec.limit is fn_limit


def test_thread_safe_dotted_locks_and_validation() -> None:
    @thread_safe(locks=("self.lock", "pkg.LOCK", "self.lock"), lock_order=("self.a", "self.b"))
    def sync_op() -> None:
        pass

    spec = get_guarantees(sync_op)[0]
    assert isinstance(spec, ThreadSafeSpec)
    assert spec.locks == ("self.lock", "pkg.LOCK")
    assert spec.lock_order == ("self.a", "self.b")

    with pytest.raises(InvalidSpecError):
        thread_safe(lock_order=("lock_a", "lock_a"))
    with pytest.raises(InvalidSpecError):
        thread_safe(locks={"lock_a"})  # type: ignore[arg-type]
    with pytest.raises(InvalidSpecError):
        thread_safe(lock_order={"lock_a", "lock_b"})  # type: ignore[arg-type]
    with pytest.raises(InvalidSpecError):
        thread_safe(sync_op, locks=("lock_a",))  # type: ignore[call-overload]
    with pytest.raises(InvalidSpecError):
        thread_safe(locks=("self.1bad",))


def test_preserves_shape_skips_receiver_and_validates_arg(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("GUARANTEES_RUNTIME_CHECK", raising=False)

    class Layer:
        @preserves_shape
        def forward(self, x: list[int]) -> list[int]:
            return [v + 1 for v in x]

        @preserves_shape
        def shrink(self, x: list[int]) -> list[int]:
            return x[:-1]

        @preserves_shape
        @classmethod
        def scale_cls(cls, x: list[int]) -> list[int]:
            return [v * 2 for v in x]

    layer = Layer()
    assert enforce_runtime(Layer.forward)(layer, [1, 2, 3]) == [2, 3, 4]
    with pytest.raises(GuaranteeViolationError) as exc:
        enforce_runtime(Layer.shrink)(layer, [1, 2, 3])
    assert exc.value.guarantee == "preserves_shape"
    assert enforce_runtime(Layer.__dict__["scale_cls"]).__get__(None, Layer)([1, 2]) == [2, 4]

    monkeypatch.setenv("GUARANTEES_RUNTIME_CHECK", "1")

    class CheckedLayer:
        @preserves_shape
        def shrink(self, x: list[int]) -> list[int]:
            return x[:-1]

    with pytest.raises(GuaranteeViolationError) as exc_env:
        CheckedLayer().shrink([1, 2, 3])
    assert exc_env.value.guarantee == "preserves_shape"
    monkeypatch.delenv("GUARANTEES_RUNTIME_CHECK", raising=False)

    @preserves_shape(arg="b")
    def match_second(a: list[int], b: list[int]) -> list[int]:
        return [0] * len(b)

    assert enforce_runtime(match_second)([1], [10, 20, 30]) == [0, 0, 0]

    @preserves_shape(arg="nonexistent")
    def bad_arg(x: list[int]) -> list[int]:
        return x

    with pytest.raises(InvalidSpecError, match="nonexistent"):
        enforce_runtime(bad_arg)
    with pytest.raises(InvalidSpecError):
        preserves_shape("x")  # type: ignore[call-overload]


def test_sanitizer_and_sink_decorator_contracts() -> None:
    @sanitizer(" sql ", arg="query")
    def clean_sql(query: str) -> str:
        return query

    s_spec = get_guarantees(clean_sql)[0]
    assert isinstance(s_spec, SinkMarkerSpec)
    assert s_spec.kind is GuaranteeKind.SANITIZER
    assert s_spec.sink == "sql"
    assert s_spec.arg == "query"

    @sanitizer("html", arg=0)
    def clean_html(text: str) -> str:
        return text

    assert get_guarantees(clean_html)[0] == SinkMarkerSpec(
        kind=GuaranteeKind.SANITIZER, sink="html", arg=0
    )

    @sink(" shell ")
    def run_cmd(cmd: str) -> None:
        pass

    assert get_guarantees(run_cmd)[0] == SinkMarkerSpec(kind=GuaranteeKind.SINK, sink="shell")

    with pytest.raises(TypeError):
        sanitizer("sql", "query")  # type: ignore[misc]
    for bad_arg in (True, -1, "1bad", "class"):
        with pytest.raises(InvalidSpecError):
            sanitizer("sql", arg=bad_arg)  # type: ignore[arg-type]
    with pytest.raises(InvalidSpecError):
        sanitizer("   ")
    with pytest.raises(InvalidSpecError):
        sink("")


@pytest.mark.parametrize(
    "factory",
    [
        lambda: returns(),
        lambda: returns(gt=float("inf")),
        lambda: returns(lt=float("-inf")),
        lambda: returns(gt=float("nan")),
        lambda: returns(ge=True),  # type: ignore[arg-type]
        lambda: returns(gt=5, lt=5),
        lambda: returns(ge=5, le=4),
        lambda: returns(ge=5, lt=5),
        lambda: returns(gt=5, le=5),
        lambda: returns(in_set=set()),
        lambda: returns(in_set="abc"),
        lambda: returns(in_set=b"abc"),
        lambda: returns(in_set=[[1]]),
        lambda: returns(in_set=[float("nan")]),
        lambda: returns(type=()),
        lambda: returns(type=123),
        lambda: requires("not_callable"),  # type: ignore[arg-type]
        lambda: ensures(123),  # type: ignore[arg-type]
        lambda: complexity("n"),  # type: ignore[arg-type]
        lambda: percentile_complexity(0.0, O("1")),
        lambda: percentile_complexity(1.5, O("1")),
        lambda: percentile_complexity(0.5, O("1"), alpha=0.6, beta=0.4),
        lambda: percentile_complexity(0.5, O("1"), max_samples=0),
        lambda: percentile_complexity(0.5, O("1"), seed=True),
        lambda: percentile_complexity(10**400, O("1")),
        lambda: input_dist(),
        lambda: input_dist(x=123),  # type: ignore[arg-type]
        lambda: no_leak([]),
        lambda: no_leak("x"),  # type: ignore[arg-type]
        lambda: constant_time([]),
        lambda: constant_time("x"),  # type: ignore[arg-type]
        lambda: sanitized("1bad", "sql"),
        lambda: sanitized("x", ""),
        lambda: roundtrip(int),
        lambda: roundtrip("not_callable"),  # type: ignore[arg-type]
        lambda: thread_safe(lock_order=("1bad",)),
    ],
)
def test_eager_invalid_decorator_spec_validation(factory: Any) -> None:
    with pytest.raises(InvalidSpecError):
        factory()


def test_conflicting_percentile_and_input_dist_rejected() -> None:
    with pytest.raises(InvalidSpecError):

        @input_dist(x=DiscreteUniform(0, 10))
        @percentile_complexity(0.9, O("1"), dist=DiscreteUniform(0, 10))
        def f(x: int) -> int:
            return x

    with pytest.raises(InvalidSpecError):

        @percentile_complexity(0.9, O("1"), dist=DiscreteUniform(0, 10))
        @input_dist(x=DiscreteUniform(0, 10))
        def g(x: int) -> int:
            return x

    with pytest.raises(InvalidSpecError):

        @input_dist(x=DiscreteUniform(0, 5))
        @input_dist(x=DiscreteUniform(0, 10))
        def h(x: int) -> int:
            return x


@pytest.mark.parametrize(
    ("first", "second"),
    [
        (pure, io),
        (pure, impure),
        (pure, nondeterministic),
        (read_only, io),
        (no_io, io),
        (non_blocking, blocking),
        (deterministic, nondeterministic),
    ],
)
def test_contradictory_effect_decorators_rejected(first: Any, second: Any) -> None:
    with pytest.raises(InvalidSpecError):

        @first
        @second
        def f(x: int) -> int:
            return x


def test_stacked_unsatisfiable_returns_bounds_rejected() -> None:
    with pytest.raises(InvalidSpecError):

        @returns(ge=10)
        @returns(le=5)
        def f(x: int) -> int:
            return x


# ---------------------------------------------------------------------------
# GuaranteeViolationError redaction, safe_repr, and pickling
# ---------------------------------------------------------------------------


def test_violation_error_redacts_secret_params_and_pickles(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GUARANTEES_RUNTIME_CHECK", "1")

    @no_leak(["token"])
    @constant_time(["key"])
    @requires(lambda public, token, key: public > 0)
    def verify(public: int, token: str, key: str) -> int:
        return public

    with pytest.raises(GuaranteeViolationError) as exc_info:
        verify(-1, "super-secret-token", "top-secret-key")

    err = exc_info.value
    assert err.inputs == {"public": -1, "token": "<redacted>", "key": "<redacted>"}
    assert "super-secret-token" not in str(err)
    assert "top-secret-key" not in str(err)
    assert "<redacted>" in str(err)

    restored = pickle.loads(pickle.dumps(err))
    assert isinstance(restored, GuaranteeViolationError)
    assert restored.function == err.function
    assert restored.guarantee == err.guarantee
    assert restored.detail == err.detail
    assert restored.inputs == err.inputs
    assert restored.result == err.result
    assert str(restored) == str(err)


def test_safe_repr_handles_faulty_repr_and_oversized_integers() -> None:
    assert safe_repr(_FaultyRepr()) == "<unreprable _FaultyRepr>"

    huge_pos = 1 << 14_001
    huge_neg = -(1 << 14_001)
    assert safe_repr(huge_pos) == f"<int of {huge_pos.bit_length()} bits>"
    assert safe_repr(huge_neg) == f"<-int of {huge_neg.bit_length()} bits>"

    err = GuaranteeViolationError(
        function="demo",
        guarantee="returns",
        detail="too large",
        inputs={"bad": _FaultyRepr(), "big": huge_pos},
        result=huge_neg,
    )
    assert "<unreprable _FaultyRepr>" in str(err)
    assert f"<int of {huge_pos.bit_length()} bits>" in str(err)


# ---------------------------------------------------------------------------
# BigO / O(...) and Term canonicalization
# ---------------------------------------------------------------------------


def test_bigo_partial_order_and_algebra() -> None:
    chain = [O("1"), O("log n"), O("sqrt n"), O("n"), O("n log n"), O("n^2"), O("n^3"), O("2^n")]
    for i in range(len(chain)):
        assert chain[i] <= chain[i]
        for j in range(i + 1, len(chain)):
            assert chain[i] < chain[j]
            assert not (chain[j] <= chain[i])
    assert not (O("n") <= O("m"))
    assert not (O("m") <= O("n"))
    assert O("n") <= O("n + m")
    assert O("n").mul(O("log n")) == O("n log n")
    assert O("sqrt n").mul(O("sqrt n")) == O("n")
    assert O("n + n^2") == O("n^2")
    assert O("n").add(O("m")) == O("m + n")
    assert O("n").rename_vars({"n": "k"}) == O("k")
    assert O("n log m").variables() == frozenset({"n", "m"})


def test_bigo_log_variants_constants_and_roundtrip() -> None:
    assert O("log10 n") == O("log n")
    assert O("log2 n") == O("log n")
    assert O("ln n") == O("log n")
    assert O("(2)^n") == O("2^n")
    assert O("1^n") == O("1")
    assert O("2^3") == O("1")
    assert O("log^2 n") == O("(log n)^2")
    assert O("log(n)^2") == O("(log n)^2")
    assert O("(sqrt n)^2") == O("n")
    assert O("sqrt(n)^2") == O("n")

    frac_exp = O("1.5^n")
    assert frac_exp.format_inner() == "(3/2)^n"
    assert O(frac_exp.format_inner()) == frac_exp
    assert str(frac_exp) == "O((3/2)^n)"


def test_bigo_repeated_squaring_and_overflow_caps() -> None:
    expanded = O("(a + b)^30")
    assert O("a^30") <= expanded
    assert O("b^30") <= expanded
    assert len(expanded.terms) == 31

    with pytest.raises(InvalidSpecError):
        O("(2^n)^100000000")
    with pytest.raises(InvalidSpecError):
        O("(32^n)^1024")
    with pytest.raises(InvalidSpecError):
        O("n^1025")


@pytest.mark.parametrize(
    "bad_expr",
    [
        "",
        "   ",
        "0",
        "-n",
        "O(n)",
        "O",
        "log",
        "log log n",
        "log2 log n",
        "log10 log n",
        "sqrt sqrt n",
        "sqrt",
        "log + n",
        "0.5^n",
        "(1/2)^n",
        "n^-1",
        "n^0",
        "log n^2",
        "log10 n^2",
        "sqrt n^2",
        "log^2 (n)^3",
        "1e5",
        "2.5E-3",
        "n @ m",
        "n^(1/0)",
        "(1/0)^n",
    ],
)
def test_bigo_rejects_invalid_expressions(bad_expr: str) -> None:
    with pytest.raises(InvalidSpecError):
        O(bad_expr)


def test_direct_term_and_bigo_canonicalization_and_validation() -> None:
    t_n = Term(poly_exps=(("n", Fraction(1)),))
    t_n2 = Term(poly_exps=(("n", Fraction(2)),))
    t_m = Term(poly_exps=(("m", Fraction(1)),))
    b = BigO(terms=(t_n, t_n2, t_m, t_m))
    assert b.terms == (t_m, t_n2)

    with pytest.raises(InvalidSpecError):
        BigO(terms=())
    with pytest.raises(InvalidSpecError):
        BigO(terms=("not_a_term",))  # type: ignore[arg-type]
    with pytest.raises(InvalidSpecError):
        Term(poly_exps=(("b", Fraction(1)), ("a", Fraction(1))))
    with pytest.raises(InvalidSpecError):
        Term(poly_exps=(("n", Fraction(0)),))
    with pytest.raises(InvalidSpecError):
        Term(exp_bases=(("n", Fraction(1)),))
    with pytest.raises(InvalidSpecError):
        Term(log_exps=(("log", Fraction(1)),))
    with pytest.raises(InvalidSpecError):
        Term(poly_exps=(("n", 1),))  # type: ignore[arg-type]
    with pytest.raises(InvalidSpecError):
        t_n.power(Fraction(-1))
    with pytest.raises(InvalidSpecError):
        Term.from_maps(exp_bases={"n": Fraction(1, 2)})
    with pytest.raises(InvalidSpecError):
        Term.from_maps(poly_exps={"n": Fraction(-1)})


# ---------------------------------------------------------------------------
# Input probability distributions
# ---------------------------------------------------------------------------


def test_uniform_extreme_range_samples_without_overflow_or_nan() -> None:
    dist = Uniform(-1e308, 1e308)
    rng = random.Random(123)
    samples = [dist.sample(rng) for _ in range(50)]
    assert all(math.isfinite(s) and -1e308 <= s <= 1e308 for s in samples)


def test_bernoulli_degenerate_pmf_respects_max_points() -> None:
    assert Bernoulli(1.0).enumerate_pmf(max_points=1) == [(True, 1.0)]
    assert Bernoulli(0.0).enumerate_pmf(max_points=1) == [(False, 1.0)]
    assert Bernoulli(0.5).enumerate_pmf(max_points=1) is None
    assert Bernoulli(0.5).enumerate_pmf(max_points=2) == [(True, 0.5), (False, 0.5)]


def test_categorical_scaling_strict_keys_replace_and_repr() -> None:
    huge = Categorical({"a": 1e308, "b": 1e308})
    pmf = huge.enumerate_pmf()
    assert pmf is not None
    assert all(math.isfinite(p) for _, p in pmf)
    assert pytest.approx(pmf[0][1]) == 0.5
    assert pytest.approx(pmf[1][1]) == 0.5

    tiny = Categorical({"a": 1e-320, "b": 3e-320})
    t_pmf = tiny.enumerate_pmf()
    assert t_pmf is not None
    assert pytest.approx(sum(p for _, p in t_pmf)) == 1.0

    # Strict key tags keep True, 1, and 1.0 distinct
    mixed = Categorical([(True, 1.0), (1, 1.0), (1.0, 2.0)])
    assert len(mixed.entries) == 3

    replaced = dataclasses.replace(huge, entries={"x": 1.0, "y": 3.0})
    assert replaced.entries == (("x", 0.25), ("y", 0.75))
    with pytest.raises(TypeError):
        dataclasses.replace(huge, unknown=1)  # type: ignore[call-arg]

    roundtripped = eval(repr(replaced), {"Categorical": Categorical})  # noqa: S307
    assert roundtripped == replaced

    with pytest.raises(InvalidSpecError):
        Categorical([("a", 1.0), ("a", 2.0)])
    with pytest.raises(InvalidSpecError):
        Categorical([(float("nan"), 1.0), (float("nan"), 2.0)])
    with pytest.raises(InvalidSpecError):
        Categorical([([1], 1.0), ([1], 2.0)])


@pytest.mark.parametrize("p", [1.0, 1e-17, 1e-320])
def test_geometric_extreme_small_p_no_zero_div_or_overflow(p: float) -> None:
    dist = Geometric(p)
    rng = random.Random(7)
    for _ in range(10):
        val = dist.sample(rng)
        assert isinstance(val, int) and not isinstance(val, bool)
        assert val >= 1
        if p == 1.0:
            assert val == 1


def test_list_dist_validation_and_finite_pmf() -> None:
    ld = ListDist(Bernoulli(0.5), DiscreteUniform(0, 2))
    assert ld.is_finite_discrete() is True
    pmf = ld.enumerate_pmf()
    assert pmf is not None
    # 1 (len 0) + 2 (len 1) + 4 (len 2) = 7 lists
    assert len(pmf) == 7
    assert pytest.approx(sum(p for _, p in pmf)) == 1.0
    assert ld.enumerate_pmf(max_points=6) is None

    cont = ListDist(Uniform(0.0, 1.0), DiscreteUniform(0, 2))
    assert cont.is_finite_discrete() is False
    assert cont.enumerate_pmf() is None

    for bad_len in (
        Uniform(0.0, 2.0),
        Normal(1.0, 0.5),
        Bernoulli(0.5),
        JointDist({"k": DiscreteUniform(0, 1)}),
        ListDist(DiscreteUniform(0, 1), DiscreteUniform(0, 1)),
        DiscreteUniform(-1, 2),
        Categorical({True: 1.0}),
        Categorical({-1: 1.0}),
        Categorical({"bad": 1.0}),
    ):
        with pytest.raises(InvalidSpecError):
            ListDist(DiscreteUniform(0, 1), bad_len)


def test_joint_dist_seeded_determinism_pmf_and_validation() -> None:
    joint = JointDist({"a": Bernoulli(0.25), "b": DiscreteUniform(1, 2)})
    assert joint.is_finite_discrete() is True
    pmf = joint.enumerate_pmf()
    assert pmf is not None
    assert len(pmf) == 4
    assert pytest.approx(sum(p for _, p in pmf)) == 1.0

    r1 = random.Random(42)
    r2 = random.Random(42)
    assert [joint.sample(r1) for _ in range(10)] == [joint.sample(r2) for _ in range(10)]

    for bad_params in (
        {},
        {"class": Bernoulli(0.5)},
        {"for": Bernoulli(0.5)},
        {"1bad": Bernoulli(0.5)},
        [("a", Bernoulli(0.5)), ("a", Bernoulli(0.5))],
        {"a": "not_a_dist"},
    ):
        with pytest.raises(InvalidSpecError):
            JointDist(bad_params)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "factory",
    [
        lambda: DiscreteUniform(5, 3),
        lambda: DiscreteUniform(True, 3),
        lambda: Uniform(2.0, 1.0),
        lambda: Uniform(0, 10**400),
        lambda: Uniform(-(10**400), 0),
        lambda: Bernoulli(1.2),
        lambda: Bernoulli(10**400),
        lambda: Categorical({}),
        lambda: Categorical({"a": -1.0}),
        lambda: Categorical({"a": 10**400}),
        lambda: Normal(0.0, 0.0),
        lambda: Normal(10**400, 1.0),
        lambda: Normal(0.0, 10**400),
        lambda: Geometric(0.0),
        lambda: Geometric(10**400),
    ],
)
def test_distribution_invalid_and_overflowing_inputs(factory: Any) -> None:
    with pytest.raises(InvalidSpecError):
        factory()


# ---------------------------------------------------------------------------
# Shape descriptors, get_runtime_shape, and _contains_nan_or_inf
# ---------------------------------------------------------------------------


def test_shape_immutability_replace_and_validation() -> None:
    s = Shape("batch", 3, "n + 1")
    assert s.rank == 3
    assert s.dims == ("batch", 3, "n + 1")
    assert hash(s) == hash(Shape("batch", 3, "n + 1"))

    with pytest.raises(AttributeError):
        s.dims = (1,)
    with pytest.raises(AttributeError):
        del s.dims

    s2 = s.__replace__(dims=(2, "m // 2"))
    assert s2 == Shape(2, "m // 2")
    with pytest.raises(TypeError):
        s.__replace__(bad=1)
    with pytest.raises(InvalidSpecError):
        s.__replace__(dims=(-1,))

    for bad_dim in (-1, True, "", "   ", "import os", "-3", "2 - 5", "n // 0", "4 // (2 - 2)", 1.5):
        with pytest.raises(InvalidSpecError):
            Shape(bad_dim)  # type: ignore[arg-type]


@pytest.mark.skipif(
    sys.version_info < (3, 13),
    reason="copy.replace requires Python 3.13+",
)
def test_shape_copy_replace() -> None:
    s = Shape("batch", 3, "n + 1")
    assert copy.replace(s, dims=(2, "m // 2")) == Shape(2, "m // 2")
    with pytest.raises(TypeError):
        copy.replace(s, bad=1)
    with pytest.raises(InvalidSpecError):
        copy.replace(s, dims=(-1,))


def test_get_runtime_shape_handles_arrays_cycles_and_invalid_values() -> None:
    class FakeArray:
        def __init__(self, shape: Any) -> None:
            self.shape = shape

    assert get_runtime_shape([[1, 2], [3, 4]]) == (2, 2)
    assert get_runtime_shape([]) == (0,)
    assert get_runtime_shape(FakeArray((3, 4))) == (3, 4)

    cyclic: list[Any] = []
    cyclic.append(cyclic)
    assert get_runtime_shape(cyclic) is None

    for invalid in (
        "abc",
        b"abc",
        {"a": 1},
        {1, 2},
        True,
        42,
        [[1, 2], [3]],
        [[1], 2],
        FakeArray((True, 2)),
        FakeArray((1.5, 2)),
        FakeArray((-1, 2)),
        FakeArray("23"),
        FakeArray(lambda: (2,)),
    ):
        assert get_runtime_shape(invalid) is None


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (float("nan"), True),
        (float("inf"), True),
        (float("-inf"), True),
        (1.0, False),
        (complex(1.0, float("nan")), True),
        (complex(float("inf"), 0.0), True),
        (complex(1.0, 2.0), False),
        (decimal.Decimal("NaN"), True),
        (decimal.Decimal("sNaN"), True),
        (decimal.Decimal("Infinity"), True),
        (decimal.Decimal("-Infinity"), True),
        (decimal.Decimal("3.14"), False),
        ({1.0, float("inf")}, True),
        ({1.0, 2.0}, False),
        (frozenset({float("nan")}), True),
        (collections.deque([1.0, float("-inf")]), True),
        (collections.deque([1.0, 2.0]), False),
        (array.array("f", [1.0, float("nan")]), True),
        (array.array("d", [1.0, float("inf")]), True),
        (array.array("d", [1.0, 2.0]), False),
        (array.array("i", [1, 2, 3]), False),
    ],
)
def test_contains_nan_or_inf_across_numeric_and_container_types(value: Any, expected: bool) -> None:
    assert _contains_nan_or_inf(value) is expected


def test_contains_nan_or_inf_cycle_guard() -> None:
    cyc_list: list[Any] = [1.0]
    cyc_list.append(cyc_list)
    assert _contains_nan_or_inf(cyc_list) is False

    cyc_list_bad: list[Any] = []
    cyc_list_bad.append(cyc_list_bad)
    cyc_list_bad.append(float("nan"))
    assert _contains_nan_or_inf(cyc_list_bad) is True

    cyc_dict: dict[str, Any] = {}
    cyc_dict["self"] = cyc_dict
    assert _contains_nan_or_inf(cyc_dict) is False

    cyc_dict["bad"] = float("inf")
    assert _contains_nan_or_inf(cyc_dict) is True


# ---------------------------------------------------------------------------
# Thread safety
# ---------------------------------------------------------------------------


def test_concurrent_decoration_thread_safety(monkeypatch: pytest.MonkeyPatch) -> None:
    """Decorate a shared function concurrently and re-raise any worker exception."""
    monkeypatch.delenv("GUARANTEES_RUNTIME_CHECK", raising=False)
    errors: list[BaseException] = []
    barrier = threading.Barrier(8)

    def target(x: int) -> int:
        return x

    def worker() -> None:
        try:
            barrier.wait()
            for _ in range(25):
                terminates(target)
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    if errors:
        raise errors[0]
    assert len(get_guarantees(target)) == 8 * 25


def test_concurrent_runtime_wrapping_thread_safety(monkeypatch: pytest.MonkeyPatch) -> None:
    """Wrap a shared undecorated function concurrently under runtime checking."""
    monkeypatch.setenv("GUARANTEES_RUNTIME_CHECK", "1")
    errors: list[BaseException] = []
    results: list[int] = []
    lock = threading.Lock()
    barrier = threading.Barrier(8)

    def base(x: int) -> int:
        return x + 1

    def worker(offset: int) -> None:
        try:
            barrier.wait()
            wrapped = returns(type=int, ge=offset)(base)
            val = wrapped(offset)
            with lock:
                results.append(val)
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    if errors:
        raise errors[0]
    assert sorted(results) == list(range(1, 9))
    assert get_guarantees(base) == ()


def test_list_dist_singleton_element_pmf_builds_long_list_directly() -> None:
    dist = ListDist(DiscreteUniform(0, 0), DiscreteUniform(100_000, 100_000))
    pmf = dist.enumerate_pmf()
    assert pmf is not None
    assert len(pmf) == 1
    values, prob = pmf[0]
    assert values == [0] * 100_000
    assert prob == 1.0


def test_list_dist_singleton_element_pmf_keeps_length_weights() -> None:
    dist = ListDist(DiscreteUniform(7, 7), Categorical({0: 1.0, 2: 3.0}))
    pmf = dist.enumerate_pmf()
    assert pmf is not None
    assert sorted((tuple(v), p) for v, p in pmf) == [((), 0.25), ((7, 7), 0.75)]


def test_categorical_rejects_weight_underflow_to_zero() -> None:
    with pytest.raises(InvalidSpecError):
        Categorical({"a": 1e308, "b": 1e-320})

    c = Categorical({"a": 1e300, "b": 1e299})
    assert {k for k, _ in c.entries} == {"a", "b"}
    assert all(p > 0.0 and math.isfinite(p) for _, p in c.entries)
    assert eval(repr(c), {"Categorical": Categorical}) == c
    assert c.__replace__() == c


def test_runtime_no_raise_redacts_secret_exception_text_and_clears_chaining(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GUARANTEES_RUNTIME_CHECK", "1")
    secret = "s3cr3t-bearer-token-xyz"

    @no_leak(["token"])
    @no_raise
    def fail_sync(token: str) -> int:
        raise ValueError(f"bad token: {secret}")

    with pytest.raises(GuaranteeViolationError) as exc_info:
        fail_sync(secret)

    err = exc_info.value
    assert secret not in str(err)
    assert secret not in err.detail
    assert err.inputs == {"token": "<redacted>"}
    assert secret.encode() not in pickle.dumps(err)
    assert err.__cause__ is None
    assert err.__context__ is None

    @no_leak(["token"])
    @no_raise
    async def fail_async(token: str) -> int:
        raise ValueError(token)

    with pytest.raises(GuaranteeViolationError) as async_info:
        asyncio.run(fail_async(secret))
    assert secret not in str(async_info.value)
    assert async_info.value.__cause__ is None
    assert async_info.value.__context__ is None

    @no_leak(["token"])
    @no_raise
    def fail_gen(token: str):
        yield 1
        raise ValueError(token)

    with pytest.raises(GuaranteeViolationError) as gen_info:
        list(fail_gen(secret))
    assert secret not in str(gen_info.value)
    assert gen_info.value.__cause__ is None
    assert gen_info.value.__context__ is None

    @no_leak(["token"])
    @no_raise
    async def fail_agen(token: str):
        yield 1
        raise ValueError(token)

    async def _drain_agen() -> None:
        async for _ in fail_agen(secret):
            pass

    with pytest.raises(GuaranteeViolationError) as agen_info:
        asyncio.run(_drain_agen())
    assert secret not in str(agen_info.value)
    assert agen_info.value.__cause__ is None
    assert agen_info.value.__context__ is None


def test_runtime_redacts_predicate_exception_and_secret_return_value(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GUARANTEES_RUNTIME_CHECK", "1")
    secret = "private-api-key-9876"

    def _boom(token: str) -> bool:
        raise RuntimeError(token)

    @no_leak(["token"])
    @requires(_boom)
    def with_bad_pred(token: str) -> int:
        return 1

    with pytest.raises(GuaranteeViolationError) as pred_info:
        with_bad_pred(secret)
    assert secret not in str(pred_info.value)
    assert pred_info.value.__cause__ is None
    assert pred_info.value.__context__ is None

    @no_leak(["token"])
    @returns(type=int)
    def leak_type(token: str) -> Any:
        return token

    with pytest.raises(GuaranteeViolationError) as type_info:
        leak_type(secret)
    assert type_info.value.result == "<redacted>"
    assert secret not in str(type_info.value)
    assert secret not in type_info.value.detail

    @constant_time(["pin"])
    @returns(ge=100)
    def leak_bound(pin: int) -> int:
        return pin

    with pytest.raises(GuaranteeViolationError) as bound_info:
        leak_bound(42)
    assert bound_info.value.result == "<redacted>"
    assert "42" not in str(bound_info.value)
    assert "42" not in bound_info.value.detail

    # Negative control: functions without secret-parameter annotations preserve detail and cause.
    @no_raise
    def public_fail(msg: str) -> int:
        raise ValueError(msg)

    with pytest.raises(GuaranteeViolationError) as pub_info:
        public_fail("visible-error-detail")
    assert "visible-error-detail" in pub_info.value.detail
    assert isinstance(pub_info.value.__cause__, ValueError)
