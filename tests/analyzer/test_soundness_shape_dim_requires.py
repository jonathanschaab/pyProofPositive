"""Tests for symbolic shape-dimension @requires preconditions across static SMT and runtime."""

from __future__ import annotations

from typing import Annotated, Any

import pytest

from guarantees import (
    GuaranteeViolationError,
    Shape,
    broadcast_safe,
    enforce_runtime,
    preserves_shape,
    requires,
)
from guarantees.analyzer import Outcome, ProofBasis, ReasonCode, analyze_source
from guarantees.analyzer.backends.shapes import (
    encode_shape_dim_requires_z3,
    extract_shape_dim_names,
    is_shape_dim_requires,
)
from guarantees.analyzer.backends.smt_expr import require_z3
from guarantees.analyzer.parser import parse_source
from guarantees.specs import GuaranteeKind
from tests.conftest import find_check


class _ArrayStub:
    """Minimal array-like object exposing a ``.shape`` tuple."""

    def __init__(self, shape: tuple[int, ...]) -> None:
        self.shape = shape


def test_shape_dim_requires_verifies_alongside_preserves_shape() -> None:
    src = """
from typing import Annotated, Any
from guarantees import Shape, preserves_shape, requires

@requires(lambda N: N > 0)
@preserves_shape
def identity(x: Annotated[Any, Shape("N")]) -> Annotated[Any, Shape("N")]:
    return x
"""
    report = analyze_source(src)
    req_res = find_check(report, "requires", function="identity")
    shape_res = find_check(report, "preserves_shape", function="identity")

    assert req_res.outcome is Outcome.VERIFIED
    assert req_res.proof_basis is ProofBasis.DEDUCTIVE_SMT
    assert req_res.reason_code is None
    assert shape_res.outcome is Outcome.VERIFIED
    assert shape_res.proof_basis is ProofBasis.DEDUCTIVE_SMT


def test_multi_dim_shape_requires_verifies_broadcast_and_preserves_shape() -> None:
    src = """
from typing import Annotated, Any
from guarantees import Shape, broadcast_safe, preserves_shape, requires

@requires(lambda N, M: N == M and N > 0)
@broadcast_safe
@preserves_shape
def add_equal(
    x: Annotated[Any, Shape("B", "N")],
    y: Annotated[Any, Shape("B", "M")],
) -> Annotated[Any, Shape("B", "N")]:
    return x + y
"""
    report = analyze_source(src)
    for guarantee in ("requires", "broadcast_safe", "preserves_shape"):
        res = find_check(report, guarantee, function="add_equal")
        assert res.outcome is Outcome.VERIFIED
        assert res.proof_basis is ProofBasis.DEDUCTIVE_SMT


def test_contradictory_shape_dim_requires_is_refuted() -> None:
    src = """
from typing import Annotated, Any
from guarantees import Shape, preserves_shape, requires

@requires(lambda N: N > 5 and N < 3)
@preserves_shape
def impossible(x: Annotated[Any, Shape("N")]) -> Annotated[Any, Shape("N")]:
    return x
"""
    report = analyze_source(src)
    req_res = find_check(report, "requires", function="impossible")
    shape_res = find_check(report, "preserves_shape", function="impossible")

    assert req_res.outcome is Outcome.REFUTED
    assert req_res.proof_basis is ProofBasis.COUNTEREXAMPLE_SMT
    assert req_res.reason_code is ReasonCode.INVALID_SPEC
    assert shape_res.outcome is Outcome.INCONCLUSIVE
    assert shape_res.reason_code is ReasonCode.INVALID_SPEC


def test_mixed_value_and_shape_dim_requires_both_verify() -> None:
    src = """
from typing import Annotated, Any
from guarantees import Shape, preserves_shape, requires

@requires(lambda k: k >= 0)
@requires(lambda N: N > 0)
@preserves_shape
def scale(x: Annotated[Any, Shape("N")], k: int) -> Annotated[Any, Shape("N")]:
    return x
"""
    report = analyze_source(src)
    req_res = find_check(report, "requires", function="scale")
    shape_res = find_check(report, "preserves_shape", function="scale")

    assert req_res.outcome is Outcome.VERIFIED
    assert req_res.proof_basis is ProofBasis.DEDUCTIVE_SMT
    assert shape_res.outcome is Outcome.VERIFIED
    assert shape_res.proof_basis is ProofBasis.DEDUCTIVE_SMT


def test_mixed_value_contradiction_still_refutes_requires() -> None:
    src = """
from typing import Annotated, Any
from guarantees import Shape, preserves_shape, requires

@requires(lambda k: k > 5 and k < 2)
@requires(lambda N: N > 0)
@preserves_shape
def bad_scalar_pre(x: Annotated[Any, Shape("N")], k: int) -> Annotated[Any, Shape("N")]:
    return x
"""
    req_res = find_check(analyze_source(src), "requires", function="bad_scalar_pre")
    assert req_res.outcome is Outcome.REFUTED
    assert req_res.reason_code is ReasonCode.INVALID_SPEC


def test_unencodable_shape_dim_requires_is_inconclusive() -> None:
    src = """
from typing import Annotated, Any
from guarantees import Shape, preserves_shape, requires

@requires(lambda N: N % 2 == 0)
@preserves_shape
def even_only(x: Annotated[Any, Shape("N")]) -> Annotated[Any, Shape("N")]:
    return x
"""
    req_res = find_check(analyze_source(src), "requires", function="even_only")
    assert req_res.outcome is Outcome.INCONCLUSIVE
    assert req_res.reason_code is ReasonCode.UNSUPPORTED_CONSTRUCT


def test_shape_dim_helpers_classification_and_encoding() -> None:
    src = """
from typing import Annotated, Any
from guarantees import Shape, requires

@requires(lambda N: N > 0)
@requires(lambda n: n == 3)
def fn(
    x: Annotated[Any, Shape("N - 1", "n")],
    y: Annotated[Any, Shape("M")],
    n: int,
) -> Any:
    return x
"""
    mod = parse_source(src)
    fn = mod.functions[0]
    sym_dims = extract_shape_dim_names(fn, mod)
    assert sym_dims == frozenset({"N", "n", "M"})

    all_params = frozenset({"x", "y", "n"})
    reqs = fn.get_guarantees(GuaranteeKind.REQUIRES)
    assert len(reqs) == 2

    dim_reqs = [r for r in reqs if is_shape_dim_requires(r, all_params, sym_dims)]
    val_reqs = [r for r in reqs if not is_shape_dim_requires(r, all_params, sym_dims)]
    assert len(dim_reqs) == 1
    assert len(val_reqs) == 1

    z3 = require_z3()
    clauses, hints = encode_shape_dim_requires_z3(dim_reqs, sym_dims)
    assert not hints
    assert len(clauses) == len(sym_dims) + len(dim_reqs)
    solver = z3.Solver()
    solver.add(*clauses)
    assert solver.check() == z3.sat


def test_runtime_shape_dim_requires_positive_and_nonpositive() -> None:
    @requires(lambda N: N > 0)
    @preserves_shape
    def keep_shape(x: Annotated[Any, Shape("N")]) -> Annotated[Any, Shape("N")]:
        return x

    wrapped = enforce_runtime(keep_shape)
    arr_ok = _ArrayStub((4,))
    assert wrapped(arr_ok) is arr_ok

    with pytest.raises(GuaranteeViolationError) as exc_zero:
        wrapped(_ArrayStub((0,)))
    assert exc_zero.value.guarantee == "requires"

    with pytest.raises(GuaranteeViolationError) as exc_rank:
        wrapped(_ArrayStub((2, 2)))
    assert exc_rank.value.guarantee == "requires"

    with pytest.raises(GuaranteeViolationError) as exc_missing:
        wrapped(42)
    assert exc_missing.value.guarantee == "requires"


def test_runtime_shape_dim_requires_rejects_conflicting_shared_dim() -> None:
    @requires(lambda N: N > 0)
    @preserves_shape
    def pair(
        x: Annotated[Any, Shape("N")],
        y: Annotated[Any, Shape("N")],
    ) -> Annotated[Any, Shape("N")]:
        return x

    wrapped = enforce_runtime(pair)
    a = _ArrayStub((4,))
    b = _ArrayStub((4,))
    assert wrapped(a, b) is a

    with pytest.raises(GuaranteeViolationError) as exc_mismatch:
        wrapped(_ArrayStub((3,)), _ArrayStub((4,)))
    assert exc_mismatch.value.guarantee == "requires"
    assert "N" in str(exc_mismatch.value)


def test_runtime_mixed_value_and_dim_requires_and_shadowed_param() -> None:
    @requires(lambda n: n == 3)
    @requires(lambda N: N > 0)
    @preserves_shape
    def shadowed_and_dim(
        x: Annotated[Any, Shape("N", "n")],
        n: int,
    ) -> Annotated[Any, Shape("N", "n")]:
        return x

    wrapped = enforce_runtime(shadowed_and_dim)
    arr = _ArrayStub((2, 5))
    assert wrapped(arr, 3) is arr

    with pytest.raises(GuaranteeViolationError) as exc_val:
        wrapped(arr, 2)
    assert exc_val.value.guarantee == "requires"

    with pytest.raises(GuaranteeViolationError) as exc_dim:
        wrapped(_ArrayStub((0, 5)), 3)
    assert exc_dim.value.guarantee == "requires"


def test_runtime_unresolvable_forward_ref_does_not_break_decoration() -> None:
    @requires(lambda k: k >= 0)
    def with_bad_ref(x: MissingForwardRef, k: int) -> int:  # type: ignore[name-defined]  # noqa: F821
        return k

    wrapped = enforce_runtime(with_bad_ref)
    assert wrapped(None, 2) == 2
    with pytest.raises(GuaranteeViolationError):
        wrapped(None, -1)
