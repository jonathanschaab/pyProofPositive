"""Tests for strict ``@requires`` lambda parameter binding and lexical builtin shadowing."""

from __future__ import annotations

import ast
import textwrap

import pytest

from guarantees.analyzer import Outcome, analyze_source
from guarantees.analyzer.backends.ir_interpreter import (
    InterpreterUnsupportedError,
    _bind_lambda_env,
)
from guarantees.analyzer.scope import _AMBIGUOUS_TYPE, build_module_scope
from tests.conftest import find_check


def _parse_lambda(expr: str) -> ast.Lambda:
    node = ast.parse(expr, mode="eval").body
    assert isinstance(node, ast.Lambda)
    return node


def _find_scope_by_name(src: str, target_name: str, scope_type: str | None = None):
    cleaned = textwrap.dedent(src)
    tree = ast.parse(cleaned, filename="sample.py")
    mod_scope = build_module_scope(tree, cleaned, "sample.py", "sample")
    matches = [
        sc
        for sc in mod_scope.scopes.values()
        if sc.name == target_name and (scope_type is None or sc.scope_type == scope_type)
    ]
    assert len(matches) == 1, f"Expected exactly one scope named {target_name!r}, found {len(matches)}"
    return matches[0]


# ---------------------------------------------------------------------------
# Strict name-based binding in _bind_lambda_env
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("expr", "inputs", "expected"),
    [
        ("lambda x: x > 0", {"x": 5}, {"x": 5}),
        ("lambda b, a: a < b", {"a": 1, "b": 2}, {"b": 2, "a": 1}),
        ("lambda x, limit=10: x < limit", {"x": 3}, {"x": 3, "limit": 10}),
        ("lambda *, flag=True: flag", {"x": 1}, {"flag": True}),
    ],
)
def test_bind_lambda_env_exact_name_and_defaults(
    expr: str,
    inputs: dict[str, object],
    expected: dict[str, object],
) -> None:
    lam = _parse_lambda(expr)
    assert _bind_lambda_env(lam, inputs) == expected


@pytest.mark.parametrize(
    ("expr", "inputs", "missing_name"),
    [
        ("lambda wrong: wrong > 0", {"x": 5}, "wrong"),
        ("lambda x, wrong: x < wrong", {"x": 5, "y": 9}, "wrong"),
        ("lambda *, wrong: wrong > 0", {"x": 5}, "wrong"),
    ],
)
def test_bind_lambda_env_rejects_mismatched_parameter_name(
    expr: str,
    inputs: dict[str, object],
    missing_name: str,
) -> None:
    lam = _parse_lambda(expr)
    with pytest.raises(InterpreterUnsupportedError, match=missing_name):
        _bind_lambda_env(lam, inputs)


@pytest.mark.parametrize(
    ("requires_expr", "expected_outcome"),
    [
        ("lambda x: x > 0", Outcome.VERIFIED),
        ("lambda wrong: wrong > 0", Outcome.INCONCLUSIVE),
    ],
)
def test_percentile_complexity_requires_lambda_name_matching(
    requires_expr: str,
    expected_outcome: Outcome,
) -> None:
    src = f"""
from guarantees import DiscreteUniform, O, input_dist, percentile_complexity, requires

@requires({requires_expr})
@input_dist(x=DiscreteUniform(1, 5))
@percentile_complexity(0.95, O("1"))
def f(x: int) -> int:
    return x + 1
"""
    report = analyze_source(src)
    res = find_check(report, "percentile_complexity", function="f")
    assert res.outcome is expected_outcome


# ---------------------------------------------------------------------------
# Builtin constructor type inference under enclosing and forward shadowing
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("src", "scope_name", "var_name"),
    [
        (
            """
            class CustomList:
                pass

            list = CustomList

            def f() -> object:
                x = list()
                return x
            """,
            "f",
            "x",
        ),
        (
            """
            def f() -> object:
                x = list()
                return x

            class CustomList:
                pass

            list = CustomList
            """,
            "f",
            "x",
        ),
        (
            """
            def outer() -> object:
                class CustomDict:
                    pass

                dict = CustomDict

                def inner() -> object:
                    x = dict()
                    return x

                return inner()
            """,
            "inner",
            "x",
        ),
        (
            """
            def outer() -> object:
                def inner() -> object:
                    x = dict()
                    return x

                class CustomDict:
                    pass

                dict = CustomDict
                return inner()
            """,
            "inner",
            "x",
        ),
        (
            """
            def f() -> object:
                x = dict()
                dict = object
                return x
            """,
            "f",
            "x",
        ),
        (
            """
            def f() -> object:
                a = list()
                b = a
                return b

            list = object
            """,
            "f",
            "b",
        ),
        (
            """
            def f() -> object:
                a = list()
                b = a[:]
                return b

            list = object
            """,
            "f",
            "b",
        ),
        (
            """
            class C:
                list = object
                x = list()
            """,
            "C",
            "x",
        ),
    ],
)
def test_shadowed_builtin_ctor_clears_inferred_var_type(
    src: str,
    scope_name: str,
    var_name: str,
) -> None:
    sc = _find_scope_by_name(src, scope_name)
    assert sc.var_types.get(var_name) == _AMBIGUOUS_TYPE


@pytest.mark.parametrize(
    ("src", "scope_name", "var_name", "expected_type"),
    [
        (
            """
            def f() -> object:
                x = list()
                return x
            """,
            "f",
            "x",
            "list",
        ),
        (
            """
            def f() -> object:
                x = dict()
                return x
            """,
            "f",
            "x",
            "dict",
        ),
        (
            """
            from builtins import list

            def f() -> object:
                x = list()
                return x
            """,
            "f",
            "x",
            "list",
        ),
        (
            """
            class C:
                list = object

                def m(self) -> object:
                    x = list()
                    return x
            """,
            "m",
            "x",
            "list",
        ),
    ],
)
def test_unshadowed_builtin_ctor_infers_expected_type(
    src: str,
    scope_name: str,
    var_name: str,
    expected_type: str,
) -> None:
    sc = _find_scope_by_name(src, scope_name)
    assert sc.var_types.get(var_name) == expected_type
