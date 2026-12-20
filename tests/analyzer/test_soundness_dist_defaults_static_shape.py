"""Tests for JointDist PMF cloning, literal negative defaults, and staticmethod @preserves_shape."""

from __future__ import annotations

import ast
import textwrap

import pytest

from guarantees import (
    GuaranteeViolationError,
    enforce_runtime,
    preserves_shape,
)
from guarantees._config import RUNTIME_CHECK_ENV
from guarantees.analyzer import Outcome, analyze_source
from guarantees.analyzer.backends.ir_interpreter import (
    InterpreterUnsupportedError,
    eval_predicate_safe,
    run_safe_sample,
)
from guarantees.analyzer.callgraph import CallGraph
from guarantees.analyzer.parser import parse_source
from guarantees.analyzer.stubs import StubRegistry
from guarantees.distributions import DiscreteUniform, JointDist, ListDist
from tests.conftest import find_check


# ---------------------------------------------------------------------------
# JointDist.enumerate_pmf mutable element isolation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("param_order", [("xs", "k"), ("k", "xs")])
def test_joint_dist_enumerate_pmf_does_not_alias_mutable_lists(
    param_order: tuple[str, str],
) -> None:
    dists = {
        "xs": ListDist(DiscreteUniform(0, 1), DiscreteUniform(2, 2)),
        "k": DiscreteUniform(0, 1),
    }
    ordered = [(name, dists[name]) for name in param_order]
    pmf = JointDist(ordered).enumerate_pmf()
    assert pmf is not None
    assert len(pmf) == 8

    snapshots = [list(sample["xs"]) for sample, _ in pmf]
    pmf[0][0]["xs"].append(99)

    for idx, (sample, _) in enumerate(pmf[1:], start=1):
        assert sample["xs"] == snapshots[idx]
        assert 99 not in sample["xs"]
        assert sample["xs"] is not pmf[0][0]["xs"]


# ---------------------------------------------------------------------------
# Literal unary/tuple/None defaults in ir_interpreter
# ---------------------------------------------------------------------------


def _run_fn(src: str, fn_name: str, inputs: dict[str, object]):
    mod = parse_source(textwrap.dedent(src), filename="<test>")
    cg = CallGraph.build([mod])
    fn = next(f for f in mod.functions if f.name == fn_name)
    size_map = {k: k for k in inputs}
    return run_safe_sample(fn, mod, inputs, size_map, cg, StubRegistry(), max_steps=2000)


def test_workspace_helper_negative_default_runs_in_safe_interpreter() -> None:
    src = """
    def _step(x: int, delta: int = -1) -> int:
        return x + delta

    def caller(x: int) -> int:
        return _step(x)
    """
    trace = _run_fn(src, "caller", {"x": 5})
    assert trace.raised is None
    assert trace.result == 4


@pytest.mark.parametrize(
    ("default_expr", "expected"),
    [
        ("-1", -1),
        ("-2.5", -2.5),
        ("+1", 1),
        ("~0", -1),
        ("(-1, 2)", (-1, 2)),
        ("None", None),
    ],
)
def test_workspace_helper_literal_defaults_supported(
    default_expr: str, expected: object
) -> None:
    src = f"""
    def _helper(x: int, val={default_expr}):
        return val

    def caller(x: int):
        return _helper(x)
    """
    trace = _run_fn(src, "caller", {"x": 1})
    assert trace.raised is None
    assert trace.result == expected


def test_workspace_helper_non_literal_default_still_unsupported() -> None:
    src = """
    BASE = 1

    def _helper(x: int, val: int = BASE) -> int:
        return x + val

    def caller(x: int) -> int:
        return _helper(x)
    """
    with pytest.raises(InterpreterUnsupportedError):
        _run_fn(src, "caller", {"x": 1})


def test_requires_lambda_negative_default_evaluated_safely() -> None:
    src = """
    def f(x: int) -> int:
        return x
    """
    mod = parse_source(textwrap.dedent(src), filename="<test>")
    cg = CallGraph.build([mod])
    fn = mod.functions[0]
    lam = ast.parse("lambda x, d=-1: x + d >= 0", mode="eval").body
    assert isinstance(lam, ast.Lambda)

    assert eval_predicate_safe(lam, {"x": 1}, fn, mod, cg, StubRegistry()) is True
    assert eval_predicate_safe(lam, {"x": 0}, fn, mod, cg, StubRegistry()) is False


def test_requires_lambda_kwonly_negative_and_none_defaults() -> None:
    src = """
    def f(x: int) -> int:
        return x
    """
    mod = parse_source(textwrap.dedent(src), filename="<test>")
    cg = CallGraph.build([mod])
    fn = mod.functions[0]
    lam = ast.parse("lambda x, *, d=-1, tag=None: tag is None and x + d >= 0", mode="eval").body
    assert isinstance(lam, ast.Lambda)

    assert eval_predicate_safe(lam, {"x": 1}, fn, mod, cg, StubRegistry()) is True
    assert eval_predicate_safe(lam, {"x": 0}, fn, mod, cg, StubRegistry()) is False


def test_requires_lambda_non_literal_default_still_unsupported() -> None:
    src = """
    def f(x: int) -> int:
        return x
    """
    mod = parse_source(textwrap.dedent(src), filename="<test>")
    cg = CallGraph.build([mod])
    fn = mod.functions[0]
    lam = ast.parse("lambda x, d=BASE: x + d >= 0", mode="eval").body
    assert isinstance(lam, ast.Lambda)

    with pytest.raises(InterpreterUnsupportedError):
        eval_predicate_safe(lam, {"x": 1}, fn, mod, cg, StubRegistry())


def test_percentile_complexity_with_negative_defaults_in_helper_and_lambda() -> None:
    src = """
    from guarantees import DiscreteUniform, O, input_dist, percentile_complexity, requires

    def _step(x: int, delta: int = -1) -> int:
        return x + delta

    @requires(lambda x, d=-1: x + d >= 0)
    @input_dist(x=DiscreteUniform(1, 5))
    @percentile_complexity(0.95, O("1"))
    def caller(x: int) -> int:
        return _step(x)
    """
    report = analyze_source(textwrap.dedent(src))
    check = find_check(report, "percentile_complexity", function="caller")
    assert check.outcome is Outcome.VERIFIED


# ---------------------------------------------------------------------------
# @preserves_shape stacked above @staticmethod
# ---------------------------------------------------------------------------


def test_preserves_shape_above_staticmethod_enforces_first_param_named_self() -> None:
    class Box:
        @preserves_shape
        @staticmethod
        def keep_first(self: list[int], x: list[int]) -> list[int]:
            return self

        @preserves_shape
        @staticmethod
        def break_first_match_second(self: list[int], x: list[int]) -> list[int]:
            return x

    keep_wrapped = enforce_runtime(Box.keep_first)
    assert keep_wrapped([1, 2], [10, 20, 30]) == [1, 2]

    break_wrapped = enforce_runtime(Box.break_first_match_second)
    with pytest.raises(GuaranteeViolationError, match="preserves_shape|self"):
        break_wrapped([1, 2], [10, 20, 30])


def test_preserves_shape_above_staticmethod_with_runtime_check_enabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(RUNTIME_CHECK_ENV, "1")

    class Box:
        @preserves_shape
        @staticmethod
        def keep_first(self: list[int], x: list[int]) -> list[int]:
            return self

        @preserves_shape
        @staticmethod
        def break_first_match_second(self: list[int], x: list[int]) -> list[int]:
            return x

    assert Box.keep_first([1, 2], [10, 20, 30]) == [1, 2]
    with pytest.raises(GuaranteeViolationError, match="self"):
        Box.break_first_match_second([1, 2], [10, 20, 30])
