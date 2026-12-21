"""Tests for divisor constraints in dim predicates, asyncgen aclose checks, and qualified method calls."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from guarantees import (
    GuaranteeViolationError,
    enforce_runtime,
    no_leak,
    no_raise,
)
from guarantees.analyzer import Outcome, ProofBasis, analyze_paths, analyze_source
from guarantees.analyzer.backends.shapes import encode_shape_dim_requires_z3
from guarantees.analyzer.backends.smt_expr import require_z3
from guarantees.analyzer.parser import parse_source
from guarantees.specs import GuaranteeKind
from tests.conftest import find_check


def _parse_dim_requires(src: str, fn_name: str):
    mod = parse_source(src)
    fn = next(f for f in mod.functions if f.name == fn_name)
    return [g for g in fn.guarantees if g.kind is GuaranteeKind.REQUIRES]


# ---------------------------------------------------------------------------
# 1. shapes.py: non-zero divisor constraints in _eval_dim_bool
# ---------------------------------------------------------------------------


def test_dim_requires_floor_div_constrains_divisor_nonzero() -> None:
    z3 = require_z3()
    src = """
from typing import Annotated, Any
from guarantees import Shape, preserves_shape, requires

@requires(lambda N, K: N // K == 2)
@preserves_shape
def f(x: Annotated[Any, Shape("N", "K")]) -> Annotated[Any, Shape("N", "K")]:
    return x
"""
    dim_reqs = _parse_dim_requires(src, "f")
    clauses, hints = encode_shape_dim_requires_z3(dim_reqs, frozenset({"N", "K"}))
    assert hints == []

    k_sym = z3.Int("K")
    solver = z3.Solver()
    solver.add(*clauses)
    assert solver.check() == z3.sat

    solver.push()
    solver.add(k_sym == 0)
    assert solver.check() == z3.unsat
    solver.pop()


def test_dim_requires_negated_floor_div_still_constrains_divisor_nonzero() -> None:
    z3 = require_z3()
    src = """
from typing import Annotated, Any
from guarantees import Shape, preserves_shape, requires

@requires(lambda N, K: not (N // K == 2))
@preserves_shape
def f(x: Annotated[Any, Shape("N", "K")]) -> Annotated[Any, Shape("N", "K")]:
    return x
"""
    dim_reqs = _parse_dim_requires(src, "f")
    clauses, hints = encode_shape_dim_requires_z3(dim_reqs, frozenset({"N", "K"}))
    assert hints == []

    k_sym = z3.Int("K")
    solver = z3.Solver()
    solver.add(*clauses)
    assert solver.check() == z3.sat

    solver.push()
    solver.add(k_sym == 0)
    assert solver.check() == z3.unsat
    solver.pop()


def test_dim_requires_or_short_circuit_allows_zero_divisor() -> None:
    z3 = require_z3()
    src = """
from typing import Annotated, Any
from guarantees import Shape, preserves_shape, requires

@requires(lambda N, K: K == 0 or N // K == 2)
@preserves_shape
def f(x: Annotated[Any, Shape("N", "K")]) -> Annotated[Any, Shape("N", "K")]:
    return x
"""
    dim_reqs = _parse_dim_requires(src, "f")
    clauses, hints = encode_shape_dim_requires_z3(dim_reqs, frozenset({"N", "K"}))
    assert hints == []

    k_sym = z3.Int("K")
    solver = z3.Solver()
    solver.add(*clauses)
    solver.add(k_sym == 0)
    assert solver.check() == z3.sat


def test_dim_requires_and_short_circuit_allows_zero_when_first_operand_false() -> None:
    z3 = require_z3()
    src = """
from typing import Annotated, Any
from guarantees import Shape, preserves_shape, requires

@requires(lambda N, K: (K > 0 and N // K == 2) or K == 0)
@preserves_shape
def f(x: Annotated[Any, Shape("N", "K")]) -> Annotated[Any, Shape("N", "K")]:
    return x
"""
    dim_reqs = _parse_dim_requires(src, "f")
    clauses, hints = encode_shape_dim_requires_z3(dim_reqs, frozenset({"N", "K"}))
    assert hints == []

    k_sym = z3.Int("K")
    solver = z3.Solver()
    solver.add(*clauses)
    solver.add(k_sym == 0)
    assert solver.check() == z3.sat


def test_dim_requires_floor_div_end_to_end_preserves_shape_verifies() -> None:
    src = """
from typing import Annotated, Any
from guarantees import Shape, preserves_shape, requires

@requires(lambda N, K: N // K == 2)
@preserves_shape
def keep_shape(x: Annotated[Any, Shape("N", "K")]) -> Annotated[Any, Shape("N", "K")]:
    return x
"""
    report = analyze_source(src)
    req_res = find_check(report, "requires", function="keep_shape")
    shape_res = find_check(report, "preserves_shape", function="keep_shape")
    assert req_res.outcome is Outcome.VERIFIED
    assert req_res.proof_basis is ProofBasis.DEDUCTIVE_SMT
    assert shape_res.outcome is Outcome.VERIFIED
    assert shape_res.proof_basis is ProofBasis.DEDUCTIVE_SMT


# ---------------------------------------------------------------------------
# 2. _runtime.py: asyncgen_wrapper checks exceptions from await agen.aclose()
# ---------------------------------------------------------------------------


def test_no_raise_asyncgen_explicit_aclose_finally_exception_raises_violation() -> None:
    @no_raise()
    async def agen():
        try:
            yield 1
            yield 2
        finally:
            raise RuntimeError("cleanup boom")

    wrapped = enforce_runtime(agen)

    async def _run() -> None:
        g = wrapped()
        assert await g.__anext__() == 1
        with pytest.raises(GuaranteeViolationError) as exc_info:
            await g.aclose()
        assert exc_info.value.guarantee == "no_raise"
        assert "RuntimeError" in exc_info.value.detail
        assert isinstance(exc_info.value.__cause__, RuntimeError)

    asyncio.run(_run())


def test_no_raise_asyncgen_early_break_then_aclose_raises_violation() -> None:
    @no_raise()
    async def agen():
        try:
            yield 10
            yield 20
        finally:
            raise RuntimeError("break cleanup boom")

    wrapped = enforce_runtime(agen)

    async def _run() -> None:
        g = wrapped()
        seen: list[int] = []
        async for item in g:
            seen.append(item)
            break
        assert seen == [10]
        with pytest.raises(GuaranteeViolationError) as exc_info:
            await g.aclose()
        assert exc_info.value.guarantee == "no_raise"
        assert "RuntimeError" in exc_info.value.detail

    asyncio.run(_run())


def test_no_raise_asyncgen_aclose_redacts_secret_and_clears_chaining() -> None:
    secret_value = "super-secret-token-xyz"

    @no_leak(secret_args=("secret",))
    @no_raise()
    async def agen(secret: str):
        try:
            yield "ok"
        finally:
            raise RuntimeError(f"leaked {secret}")

    wrapped = enforce_runtime(agen)

    async def _run() -> None:
        g = wrapped(secret_value)
        assert await g.__anext__() == "ok"
        with pytest.raises(GuaranteeViolationError) as exc_info:
            await g.aclose()
        err = exc_info.value
        assert err.guarantee == "no_raise"
        assert err.__cause__ is None
        # Inside `finally:` triggered by `aclose()`, Python keeps GeneratorExit active
        # as `__context__`; the secret-bearing RuntimeError must not be chained.
        assert not isinstance(err.__context__, RuntimeError)
        assert isinstance(err.__context__, GeneratorExit)
        assert secret_value not in str(err)
        assert secret_value not in err.detail
        assert "redacted" in err.detail.lower()
        assert err.inputs["secret"] == "<redacted>"

    asyncio.run(_run())


def test_no_raise_asyncgen_normal_exit_finally_redacts_and_clears_chaining() -> None:
    secret_value = "super-secret-token-abc"

    @no_leak(secret_args=("secret",))
    @no_raise()
    async def agen(secret: str):
        try:
            yield "ok"
        finally:
            raise RuntimeError(f"leaked {secret}")

    wrapped = enforce_runtime(agen)

    async def _run() -> None:
        g = wrapped(secret_value)
        assert await g.__anext__() == "ok"
        with pytest.raises(GuaranteeViolationError) as exc_info:
            await g.__anext__()
        err = exc_info.value
        assert err.guarantee == "no_raise"
        assert err.__cause__ is None
        assert err.__context__ is None
        assert secret_value not in str(err)
        assert secret_value not in err.detail
        assert "redacted" in err.detail.lower()
        assert err.inputs["secret"] == "<redacted>"

    asyncio.run(_run())


def test_no_raise_asyncgen_aclose_allowed_exception_propagates() -> None:
    @no_raise(allowed=(RuntimeError,))
    async def agen():
        try:
            yield 1
        finally:
            raise RuntimeError("allowed cleanup error")

    wrapped = enforce_runtime(agen)

    async def _run() -> None:
        g = wrapped()
        assert await g.__anext__() == 1
        with pytest.raises(RuntimeError, match="allowed cleanup error"):
            await g.aclose()

    asyncio.run(_run())


def test_no_raise_asyncgen_clean_aclose_succeeds() -> None:
    closed = False

    @no_raise()
    async def agen():
        nonlocal closed
        try:
            yield 1
            yield 2
        finally:
            closed = True

    wrapped = enforce_runtime(agen)

    async def _run() -> None:
        g = wrapped()
        assert await g.__anext__() == 1
        await g.aclose()

    asyncio.run(_run())
    assert closed is True


# ---------------------------------------------------------------------------
# 3. effects.py: module-qualified flow-sensitive receiver class methods
# ---------------------------------------------------------------------------


def test_effects_flow_sensitive_branch_local_method_verifies_pure() -> None:
    src = """
from guarantees import pure

class Box:
    @pure
    def compute(self) -> int:
        return 7

@pure
def caller(flag: bool, a: Box, b: Box) -> int:
    if flag:
        obj = a
    else:
        obj = b
    return obj.compute()
"""
    report = analyze_source(src)
    res = find_check(report, "pure", function="caller")
    assert res.outcome is Outcome.VERIFIED, f"unexpected result: {res}"


def test_effects_flow_sensitive_branch_local_impure_method_refuted() -> None:
    src = """
from guarantees import impure, pure

class Box:
    @impure
    def compute(self) -> int:
        return 7

@pure
def caller(flag: bool, a: Box, b: Box) -> int:
    if flag:
        obj = a
    else:
        obj = b
    return obj.compute()
"""
    report = analyze_source(src)
    res = find_check(report, "pure", function="caller")
    assert res.outcome is Outcome.REFUTED, f"unexpected result: {res}"


def test_effects_flow_sensitive_branch_local_io_method_refuted() -> None:
    src = """
from guarantees import pure

class Box:
    def _compute(self) -> int:
        print("side effect")
        return 7

@pure
def caller(flag: bool, a: Box, b: Box) -> int:
    if flag:
        obj = a
    else:
        obj = b
    return obj._compute()
"""
    report = analyze_source(src)
    res = find_check(report, "pure", function="caller")
    assert res.outcome is Outcome.REFUTED, f"unexpected result: {res}"


def test_effects_flow_sensitive_imported_class_method_verifies_pure(tmp_path: Path) -> None:
    (tmp_path / "models.py").write_text(
        """
from guarantees import pure

class Box:
    @pure
    def compute(self) -> int:
        return 42
""",
        encoding="utf-8",
    )
    caller_path = tmp_path / "app.py"
    caller_path.write_text(
        """
from guarantees import pure
from models import Box as B

@pure
def use_box(flag: bool, a: B, b: B) -> int:
    if flag:
        obj = a
    else:
        obj = b
    return obj.compute()
""",
        encoding="utf-8",
    )
    report = analyze_paths([tmp_path])
    res = find_check(report, "pure", function="use_box")
    assert res.outcome is Outcome.VERIFIED, f"unexpected result: {res}"


def test_effects_flow_sensitive_imported_class_impure_method_refuted(tmp_path: Path) -> None:
    (tmp_path / "models.py").write_text(
        """
from guarantees import impure

class Box:
    @impure
    def compute(self) -> int:
        return 42
""",
        encoding="utf-8",
    )
    caller_path = tmp_path / "app.py"
    caller_path.write_text(
        """
from guarantees import pure
from models import Box as B

@pure
def use_box(flag: bool, a: B, b: B) -> int:
    if flag:
        obj = a
    else:
        obj = b
    return obj.compute()
""",
        encoding="utf-8",
    )
    report = analyze_paths([tmp_path])
    res = find_check(report, "pure", function="use_box")
    assert res.outcome is Outcome.REFUTED, f"unexpected result: {res}"
