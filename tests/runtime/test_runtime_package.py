"""Tests for the zero-dependency guarantees runtime package."""

from __future__ import annotations

import asyncio
import functools
import os
import random
import subprocess
import sys
import threading

import pytest

from guarantees import (
    Bernoulli,
    Categorical,
    DiscreteUniform,
    Geometric,
    GuaranteeKind,
    GuaranteeViolationError,
    InvalidSpecError,
    JointDist,
    ListDist,
    Normal,
    O,
    Shape,
    Uniform,
    constant_time,
    enforce_runtime,
    ensures,
    get_guarantees,
    input_dist,
    is_runtime_check_enabled,
    max_memory,
    no_leak,
    no_nan_or_inf,
    no_raise,
    percentile_complexity,
    preserves_shape,
    pure,
    requires,
    returns,
    sanitized,
    terminates,
    thread_safe,
)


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
    # Default mode does NOT intercept failing contracts (zero-cost no-op).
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
    assert len(inc.__guarantees__) == 4  # type: ignore[attr-defined]
    with pytest.raises(GuaranteeViolationError) as exc_info:
        inc(-1)
    assert exc_info.value.guarantee == "requires"


def test_enforce_runtime_strict_bool_vs_int_and_nan(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GUARANTEES_RUNTIME_CHECK", raising=False)

    @returns(type=int)
    def returns_bool() -> int:
        return True  # type: ignore[return-value]

    checked = enforce_runtime(returns_bool)
    with pytest.raises(GuaranteeViolationError) as e1:
        checked()
    assert e1.value.guarantee == "returns"

    @returns(type=float, ge=0.0)
    def returns_nan() -> float:
        return float("nan")

    with pytest.raises(GuaranteeViolationError):
        enforce_runtime(returns_nan)()

    @no_nan_or_inf
    def returns_inf() -> float:
        return float("inf")

    with pytest.raises(GuaranteeViolationError) as e2:
        enforce_runtime(returns_inf)()
    assert e2.value.guarantee == "no_nan_or_inf"


def test_enforce_runtime_no_raise_allowed_and_shape(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GUARANTEES_RUNTIME_CHECK", raising=False)

    @no_raise(allowed=(ValueError,))
    def maybe_fail(flag: int) -> int:
        if flag == 1:
            raise ValueError("expected")
        if flag == 2:
            raise KeyError("unexpected")
        return 0

    wrapped = enforce_runtime(maybe_fail)
    assert wrapped(0) == 0
    with pytest.raises(ValueError):
        wrapped(1)
    with pytest.raises(GuaranteeViolationError) as exc:
        wrapped(2)
    assert exc.value.guarantee == "no_raise"

    @preserves_shape
    def drop_last(xs: list[int]) -> list[int]:
        return xs[:-1]

    with pytest.raises(GuaranteeViolationError) as sexc:
        enforce_runtime(drop_last)([1, 2, 3])
    assert sexc.value.guarantee == "preserves_shape"


def test_enforce_runtime_preserves_user_wrapper_and_async(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GUARANTEES_RUNTIME_CHECK", "1")
    calls = 0

    def count_calls(fn):  # type: ignore[no-untyped-def]
        @functools.wraps(fn)
        def inner(x: int) -> int:
            nonlocal calls
            calls += 1
            return fn(x)

        return inner

    @requires(lambda x: x > 0)
    @returns(type=int, gt=0)
    @count_calls
    def double(x: int) -> int:
        return x * 2

    assert double(5) == 10
    assert calls == 1

    @requires(lambda x: x > 0)
    @returns(type=int, gt=0)
    async def async_inc(x: int) -> int:
        return x + 1

    assert asyncio.run(async_inc(4)) == 5
    with pytest.raises(GuaranteeViolationError):
        asyncio.run(async_inc(0))


@pytest.mark.parametrize(
    "factory",
    [
        lambda: O(""),
        lambda: O("0"),
        lambda: O("-n"),
        lambda: O("O(n)"),
        lambda: O("n @ m"),
        lambda: returns(gt=5, lt=5),
        lambda: returns(ge=5, le=4),
        lambda: returns(in_set=set()),
        lambda: requires("not_callable"),  # type: ignore[arg-type]
        lambda: ensures(123),  # type: ignore[arg-type]
        lambda: no_raise(allowed=(int,)),  # type: ignore[arg-type]
        lambda: max_memory(bytes=-1),
        lambda: max_memory(bytes=True),
        lambda: percentile_complexity(0.0, O("1")),
        lambda: percentile_complexity(1.5, O("1")),
        lambda: no_leak([]),
        lambda: constant_time("x"),  # type: ignore[arg-type]
        lambda: sanitized("1bad", "sql"),
        lambda: sanitized("x", ""),
        lambda: thread_safe(lock_order=("1bad",)),
        lambda: DiscreteUniform(5, 3),
        lambda: Uniform(2.0, 1.0),
        lambda: Bernoulli(1.2),
        lambda: Categorical({}),
        lambda: Categorical({"a": -1.0}),
        lambda: Normal(0.0, 0.0),
        lambda: Geometric(0.0),
        lambda: ListDist(DiscreteUniform(0, 1), DiscreteUniform(-1, 2)),
        lambda: Shape(-1),
        lambda: Shape(True),
        lambda: Shape("import os"),
    ],
)
def test_eager_invalid_spec_validation(factory) -> None:  # type: ignore[no-untyped-def]
    with pytest.raises(InvalidSpecError):
        factory()


def test_conflicting_percentile_and_input_dist_rejected() -> None:
    with pytest.raises(InvalidSpecError):

        @input_dist(x=DiscreteUniform(0, 10))
        @percentile_complexity(0.9, O("1"), dist=DiscreteUniform(0, 10))
        def f(x: int) -> int:
            return x


def test_bigo_partial_order_and_algebra() -> None:
    chain = [O("1"), O("log n"), O("sqrt n"), O("n"), O("n log n"), O("n^2"), O("n^3"), O("2^n")]
    for i in range(len(chain)):
        assert chain[i] <= chain[i]
        for j in range(i + 1, len(chain)):
            assert chain[i] < chain[j]
            assert not (chain[j] <= chain[i])
    # Multivariate incomparability
    assert not (O("n") <= O("m"))
    assert not (O("m") <= O("n"))
    assert O("n") <= O("n + m")
    assert O("n").mul(O("log n")) == O("n log n")
    assert O("sqrt n").mul(O("sqrt n")) == O("n")
    assert O("n + n^2") == O("n^2")


def test_distributions_seeded_determinism_and_pmf() -> None:
    joint = JointDist({"a": Bernoulli(0.25), "b": DiscreteUniform(1, 2)})
    pmf = joint.enumerate_pmf()
    assert pmf is not None
    assert len(pmf) == 4
    assert pytest.approx(sum(p for _, p in pmf)) == 1.0

    r1 = random.Random(42)
    r2 = random.Random(42)
    assert [joint.sample(r1) for _ in range(10)] == [joint.sample(r2) for _ in range(10)]


def test_concurrent_decoration_thread_safety() -> None:
    """Decorate shared functions concurrently and re-raise any worker thread exceptions."""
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
