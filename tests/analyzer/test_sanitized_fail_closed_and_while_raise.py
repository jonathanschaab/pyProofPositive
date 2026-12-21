"""Tests for fail-closed may-text tracking in @sanitized and raise guards in loop non-termination."""

from __future__ import annotations

import pytest

from guarantees.analyzer import Outcome, ReasonCode, analyze_source
from tests.conftest import find_check


@pytest.mark.parametrize(
    ("fn_name", "src"),
    [
        (
            "join_identity_callee_on_escaped",
            """
import html
from guarantees import sanitized, sink

@sink("html")
def render(s: str) -> str:
    return s

def _id(v):
    return v

@sanitized(arg="x", sink="html")
def join_identity_callee_on_escaped(x: str) -> str:
    return render("<".join(_id(html.escape(x))))
""",
        ),
        (
            "join_subscript_of_escaped_list",
            """
import html
from guarantees import sanitized, sink

@sink("html")
def render(s: str) -> str:
    return s

@sanitized(arg="x", sink="html")
def join_subscript_of_escaped_list(x: str) -> str:
    items = [html.escape(x)]
    return render("<".join(items[0]))
""",
        ),
        (
            "join_assigned_subscript_of_escaped_list",
            """
import html
from guarantees import sanitized, sink

@sink("html")
def render(s: str) -> str:
    return s

@sanitized(arg="x", sink="html")
def join_assigned_subscript_of_escaped_list(x: str) -> str:
    items = [html.escape(x)]
    s = items[0]
    return render("<".join(s))
""",
        ),
        (
            "subscript_of_assigned_subscript_element",
            """
import html
from guarantees import sanitized, sink

@sink("html")
def render(s: str) -> str:
    return s

@sanitized(arg="x", sink="html")
def subscript_of_assigned_subscript_element(x: str) -> str:
    items = [html.escape(x)]
    s = items[0]
    return render(s[0])
""",
        ),
        (
            "join_unpacked_non_literal_rhs",
            """
import html
from guarantees import sanitized, sink

@sink("html")
def render(s: str) -> str:
    return s

@sanitized(arg="x", sink="html")
def join_unpacked_non_literal_rhs(x: str) -> str:
    items = [html.escape(x), html.escape(x)]
    a, b = items
    return render("<".join(a))
""",
        ),
        (
            "join_for_loop_element",
            """
import html
from guarantees import sanitized, sink

@sink("html")
def render(s: str) -> str:
    return s

@sanitized(arg="x", sink="html")
def join_for_loop_element(x: str) -> str:
    items = [html.escape(x)]
    out = ""
    for s in items:
        out = "<".join(s)
    return render(out)
""",
        ),
        (
            "join_unannotated_param_after_one_branch_binds_list",
            """
import html
from guarantees import sanitized, sink

@sink("html")
def render(s: str) -> str:
    return s

def _maybe_wrap_and_join(x, flag: bool) -> str:
    if flag:
        x = [x]
    return "<".join(x)

@sanitized(arg="x", sink="html")
def join_unannotated_param_after_one_branch_binds_list(x: str, flag: bool) -> str:
    return render(_maybe_wrap_and_join(html.escape(x), flag))
""",
        ),
    ],
)
def test_sanitized_fail_closed_may_text_refutes(fn_name: str, src: str) -> None:
    report = analyze_source(src)
    res = find_check(report, "sanitized", function=fn_name)
    assert res.outcome is Outcome.REFUTED
    assert res.reason_code is ReasonCode.UNSANITIZED_SINK


@pytest.mark.parametrize(
    ("fn_name", "src"),
    [
        (
            "render_escaped_list_element",
            """
import html
from guarantees import sanitized, sink

@sink("html")
def render(s: str) -> str:
    return s

@sanitized(arg="x", sink="html")
def render_escaped_list_element(x: str) -> str:
    items = [html.escape(x)]
    return render(items[0])
""",
        ),
        (
            "join_callee_returning_list_literal",
            """
import html
from guarantees import sanitized, sink

@sink("html")
def render(s: str) -> str:
    return s

def _wrap_list(s):
    return [s]

@sanitized(arg="x", sink="html")
def join_callee_returning_list_literal(x: str) -> str:
    return render("".join(_wrap_list(html.escape(x))))
""",
        ),
        (
            "join_typed_list_param",
            """
import html
from guarantees import sanitized, sink

@sink("html")
def render(s: str) -> str:
    return s

@sanitized(arg="x", sink="html")
def join_typed_list_param(x: str, parts: list[str]) -> str:
    parts.append(html.escape(x))
    return render("".join(parts))
""",
        ),
    ],
)
def test_sanitized_known_non_text_verifies(fn_name: str, src: str) -> None:
    report = analyze_source(src)
    res = find_check(report, "sanitized", function=fn_name)
    assert res.outcome is Outcome.VERIFIED


@pytest.mark.parametrize(
    ("fn_name", "src"),
    [
        (
            "while_true_subscript",
            """
from guarantees import terminates

@terminates
def while_true_subscript(arr: list[int]) -> None:
    i = 0
    while True:
        _ = arr[i]
        i += 1
""",
        ),
        (
            "while_true_floor_div",
            """
from guarantees import terminates

@terminates
def while_true_floor_div(n: int) -> None:
    while True:
        _ = 1 // n
""",
        ),
        (
            "while_true_attr_access",
            """
from guarantees import terminates

@terminates
def while_true_attr_access(opt) -> None:
    while True:
        _ = opt.attr
""",
        ),
        (
            "while_cond_invariant_subscript",
            """
from guarantees import terminates

@terminates
def while_cond_invariant_subscript(arr: list[int], n: int) -> None:
    while n > 0:
        _ = arr[n]
""",
        ),
    ],
)
def test_while_may_raise_is_inconclusive(fn_name: str, src: str) -> None:
    report = analyze_source(src)
    res = find_check(report, "terminates", function=fn_name)
    assert res.outcome is Outcome.INCONCLUSIVE


@pytest.mark.parametrize(
    ("fn_name", "expected_reason", "src"),
    [
        (
            "while_true_pure_increment",
            ReasonCode.NON_TERMINATING,
            """
from guarantees import terminates

@terminates
def while_true_pure_increment() -> None:
    i = 0
    while True:
        i += 1
""",
        ),
        (
            "for_loop_unconditional_append",
            ReasonCode.MUTATED_ITERABLE,
            """
from guarantees import terminates

@terminates
def for_loop_unconditional_append(xs: list[int]) -> None:
    for x in xs:
        xs.append(x)
""",
        ),
    ],
)
def test_unconditional_non_terminating_loop_refutes(
    fn_name: str, expected_reason: ReasonCode, src: str
) -> None:
    report = analyze_source(src)
    res = find_check(report, "terminates", function=fn_name)
    assert res.outcome is Outcome.REFUTED
    assert res.reason_code is expected_reason


def test_non_blocking_while_true_attr_access_is_inconclusive() -> None:
    src = """
from guarantees import non_blocking

@non_blocking
async def f(opt) -> None:
    while True:
        x = opt.attr
"""
    report = analyze_source(src)
    res = find_check(report, "non_blocking", function="f")
    assert res.outcome is Outcome.INCONCLUSIVE


def test_non_blocking_while_true_pure_increment_refutes() -> None:
    src = """
from guarantees import non_blocking

@non_blocking
async def g() -> None:
    x = 0
    while True:
        x += 1
"""
    report = analyze_source(src)
    res = find_check(report, "non_blocking", function="g")
    assert res.outcome is Outcome.REFUTED
