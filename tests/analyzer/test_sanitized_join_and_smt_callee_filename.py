"""Tests for str.join/text-tracking soundness in @sanitized and callee filenames in SMT hints."""

from __future__ import annotations

from pathlib import Path

import pytest

from guarantees.analyzer import Outcome, ReasonCode, analyze_paths, analyze_source
from tests.conftest import find_check


@pytest.mark.parametrize(
    ("fn_name", "src"),
    [
        (
            "join_escaped_str_literal_sep",
            """
import html
from guarantees import sanitized, sink

@sink("html")
def render(s: str) -> str:
    return s

@sanitized(arg="user", sink="html")
def join_escaped_str_literal_sep(user: str) -> str:
    return render(" ".join(html.escape(user)))
""",
        ),
        (
            "unbound_str_join_escaped_str",
            """
import html
from guarantees import sanitized, sink

@sink("html")
def render(s: str) -> str:
    return s

@sanitized(arg="user", sink="html")
def unbound_str_join_escaped_str(user: str) -> str:
    return render(str.join(" ", html.escape(user)))
""",
        ),
        (
            "unbound_builtins_str_join_escaped_str",
            """
import builtins
import html
from guarantees import sanitized, sink

@sink("html")
def render(s: str) -> str:
    return s

@sanitized(arg="user", sink="html")
def unbound_builtins_str_join_escaped_str(user: str) -> str:
    return render(builtins.str.join(" ", html.escape(user)))
""",
        ),
        (
            "join_escaped_local_var",
            """
import html
from guarantees import sanitized, sink

@sink("html")
def render(s: str) -> str:
    return s

@sanitized(arg="user", sink="html")
def join_escaped_local_var(user: str) -> str:
    esc = html.escape(user)
    return render(" ".join(esc))
""",
        ),
        (
            "join_mixed_branch_str_or_list",
            """
import html
from guarantees import sanitized, sink

@sink("html")
def render(s: str) -> str:
    return s

@sanitized(arg="user", sink="html")
def join_mixed_branch_str_or_list(user: str, flag: bool) -> str:
    if flag:
        x = html.escape(user)
    else:
        x = [html.escape(user)]
    return render(" ".join(x))
""",
        ),
        (
            "join_ifexp_str_or_list",
            """
import html
from guarantees import sanitized, sink

@sink("html")
def render(s: str) -> str:
    return s

@sanitized(arg="user", sink="html")
def join_ifexp_str_or_list(user: str, flag: bool) -> str:
    x = html.escape(user) if flag else [html.escape(user)]
    return render(" ".join(x))
""",
        ),
        (
            "subscript_mixed_branch_str_or_list",
            """
import html
from guarantees import sanitized, sink

@sink("html")
def render(s: str) -> str:
    return s

@sanitized(arg="user", sink="html")
def subscript_mixed_branch_str_or_list(user: str, flag: bool) -> str:
    if flag:
        x = html.escape(user)
    else:
        x = [html.escape(user)]
    return render(x[0])
""",
        ),
        (
            "subscript_ifexp_str_or_list",
            """
import html
from guarantees import sanitized, sink

@sink("html")
def render(s: str) -> str:
    return s

@sanitized(arg="user", sink="html")
def subscript_ifexp_str_or_list(user: str, flag: bool) -> str:
    x = html.escape(user) if flag else [html.escape(user)]
    return render(x[0])
""",
        ),
        (
            "unbound_str_join_with_kwarg_demotes",
            """
import html
from guarantees import sanitized, sink

@sink("html")
def render(s: str) -> str:
    return s

@sanitized(arg="user", sink="html")
def unbound_str_join_with_kwarg_demotes(user: str) -> str:
    return render(str.join(" ", iterable=[html.escape(user)]))
""",
        ),
    ],
)
def test_sanitized_join_and_subscript_demote_text_iterables(fn_name: str, src: str) -> None:
    res = find_check(analyze_source(src), "sanitized", function=fn_name)
    assert res.outcome is Outcome.REFUTED
    assert res.reason_code is ReasonCode.UNSANITIZED_SINK


def test_sanitized_join_with_starred_args_demotes_directly() -> None:
    from guarantees.analyzer.backends.sanitized import check_sanitized
    from guarantees.analyzer.callgraph import CallGraph
    from guarantees.analyzer.parser import parse_source
    from guarantees.analyzer.stubs import StubRegistry

    src = """
import html
from guarantees import sanitized, sink

@sink("html")
def render(s: str) -> str:
    return s

@sanitized(arg="user", sink="html")
def f(user: str) -> str:
    args = [html.escape(user)]
    return render(" ".join(*args))
"""
    mod = parse_source(src, filename="<test>")
    fn = next(f for f in mod.functions if f.name == "f")
    spec = fn.guarantees[0]
    stubs = StubRegistry.load()
    assert stubs.lookup("html.escape") is not None
    cg = CallGraph.build([mod])
    res = check_sanitized(fn, mod, spec, cg, stubs)
    assert res.outcome is Outcome.REFUTED
    assert res.reason_code is ReasonCode.UNSANITIZED_SINK


@pytest.mark.parametrize(
    ("fn_name", "src"),
    [
        (
            "join_list_of_escaped_strings",
            """
import html
from guarantees import sanitized, sink

@sink("html")
def render(s: str) -> str:
    return s

@sanitized(arg="a", sink="html")
def join_list_of_escaped_strings(a: str, b: str) -> str:
    return render("".join([html.escape(a), html.escape(b)]))
""",
        ),
        (
            "unbound_str_join_list_of_escaped_strings",
            """
import html
from guarantees import sanitized, sink

@sink("html")
def render(s: str) -> str:
    return s

@sanitized(arg="a", sink="html")
def unbound_str_join_list_of_escaped_strings(a: str, b: str) -> str:
    return render(str.join("", [html.escape(a), html.escape(b)]))
""",
        ),
        (
            "unbound_builtins_str_join_list_of_escaped_strings",
            """
import builtins
import html
from guarantees import sanitized, sink

@sink("html")
def render(s: str) -> str:
    return s

@sanitized(arg="a", sink="html")
def unbound_builtins_str_join_list_of_escaped_strings(a: str, b: str) -> str:
    return render(builtins.str.join("", [html.escape(a), html.escape(b)]))
""",
        ),
        (
            "join_list_local_var",
            """
import html
from guarantees import sanitized, sink

@sink("html")
def render(s: str) -> str:
    return s

@sanitized(arg="a", sink="html")
def join_list_local_var(a: str) -> str:
    parts = [html.escape(a)]
    return render(",".join(parts))
""",
        ),
        (
            "join_clean_literal_str",
            """
from guarantees import sanitized, sink

@sink("html")
def render(s: str) -> str:
    return s

@sanitized(arg="user", sink="html")
def join_clean_literal_str(user: str) -> str:
    return render(" ".join("clean_literal"))
""",
        ),
        (
            "escaped_separator_joins_clean_list",
            """
import html
from guarantees import sanitized, sink

@sink("html")
def render(s: str) -> str:
    return s

@sanitized(arg="user", sink="html")
def escaped_separator_joins_clean_list(user: str) -> str:
    sep: str = html.escape(user)
    return render(sep.join(["a", "b"]))
""",
        ),
        (
            "subscript_list_local_var",
            """
import html
from guarantees import sanitized, sink

@sink("html")
def render(s: str) -> str:
    return s

@sanitized(arg="user", sink="html")
def subscript_list_local_var(user: str) -> str:
    parts = [html.escape(user)]
    return render(parts[0])
""",
        ),
    ],
)
def test_sanitized_join_and_subscript_preserve_safe_forms(fn_name: str, src: str) -> None:
    res = find_check(analyze_source(src), "sanitized", function=fn_name)
    assert res.outcome is Outcome.VERIFIED


def _write_pkg(tmp_path: Path, callee_src: str, caller_src: str) -> tuple[Path, Path, Path]:
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    callee_path = pkg / "callee_mod.py"
    caller_path = pkg / "caller_mod.py"
    callee_path.write_text(callee_src, encoding="utf-8")
    caller_path.write_text(caller_src, encoding="utf-8")
    return pkg, callee_path.resolve(), caller_path.resolve()


@pytest.mark.parametrize(
    ("callee_src", "caller_src", "caller_fn", "callee_marker", "caller_marker"),
    [
        (
            """
from guarantees import ensures

@ensures(lambda result: result >= 0)
def callee(x: int = 1 ^ 2) -> int:
    return 0
""",
            """
from guarantees import ensures
from pkg.callee_mod import callee

@ensures(lambda result: result >= 0)
def caller(flag: bool) -> int:
    if flag:
        return callee()
    b = 3 ^ 4
    return b
""",
            "caller",
            "1 ^ 2",
            "3 ^ 4",
        ),
        (
            """
from guarantees import requires

@requires(lambda x: x > 0 and (x ^ 1) >= 0)
def callee(x: int) -> int:
    return x
""",
            """
from guarantees import ensures
from pkg.callee_mod import callee

@ensures(lambda result: result >= 0)
def caller(x: int) -> int:
    a = callee(x)
    b = 3 ^ 4
    return a
""",
            "caller",
            "x ^ 1",
            "3 ^ 4",
        ),
        (
            """
from guarantees import ensures

@ensures(lambda x, result: result >= x and (result ^ 1) >= 0)
def callee(x: int) -> int:
    return x
""",
            """
from guarantees import ensures
from pkg.callee_mod import callee

@ensures(lambda result: result >= 0)
def caller(x: int) -> int:
    a = callee(x)
    b = 3 ^ 4
    return a
""",
            "caller",
            "result ^ 1",
            "3 ^ 4",
        ),
    ],
)
def test_smt_callee_hints_report_callee_filename_and_restore_caller(
    tmp_path: Path,
    callee_src: str,
    caller_src: str,
    caller_fn: str,
    callee_marker: str,
    caller_marker: str,
) -> None:
    pkg, callee_path, caller_path = _write_pkg(tmp_path, callee_src, caller_src)
    report = analyze_paths([pkg])
    res = find_check(report, "ensures", function=caller_fn)
    assert res.outcome is Outcome.INCONCLUSIVE

    hint_files = [Path(h.location.file).resolve() for h in res.hints]
    assert callee_path in hint_files, f"Expected callee hint in {callee_path}, got {res.hints!r}"
    assert caller_path in hint_files, f"Expected caller hint in {caller_path}, got {res.hints!r}"

    callee_lines = callee_src.splitlines()
    caller_lines = caller_src.splitlines()
    expected_callee_line = next(i + 1 for i, line in enumerate(callee_lines) if callee_marker in line)
    expected_caller_line = next(i + 1 for i, line in enumerate(caller_lines) if caller_marker in line)

    callee_hints = [h for h in res.hints if Path(h.location.file).resolve() == callee_path]
    caller_hints = [h for h in res.hints if Path(h.location.file).resolve() == caller_path]
    assert any(h.location.line == expected_callee_line for h in callee_hints)
    assert any(h.location.line == expected_caller_line for h in caller_hints)


def test_smt_non_lambda_requires_hint_keeps_caller_filename(tmp_path: Path) -> None:
    callee_src = """
def is_pos(x: int) -> bool:
    return x > 0

from guarantees import requires

@requires(is_pos)
def callee(x: int) -> int:
    return x
"""
    caller_src = """
from guarantees import ensures
from pkg.callee_mod import callee

@ensures(lambda result: result >= 0)
def caller(x: int) -> int:
    return callee(x)
"""
    pkg, callee_path, caller_path = _write_pkg(tmp_path, callee_src, caller_src)
    report = analyze_paths([pkg])
    res = find_check(report, "ensures", function="caller")
    assert res.outcome is Outcome.INCONCLUSIVE

    non_lambda_hints = [h for h in res.hints if "non-lambda" in h.message]
    assert len(non_lambda_hints) == 1
    assert Path(non_lambda_hints[0].location.file).resolve() == caller_path
    assert Path(non_lambda_hints[0].location.file).resolve() != callee_path
