"""Soundness tests for function/class rebinding, global mutation, and unreachable guarantee discovery."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from guarantees.analyzer.cli import main
from guarantees.analyzer.config import AnalyzerConfig
from guarantees.analyzer.engine import analyze_paths, analyze_source
from guarantees.analyzer.parser import parse_source
from guarantees.analyzer.reporter import format_json, format_text
from guarantees.analyzer.results import Outcome, ProofBasis, ReasonCode
from tests.conftest import find_check


# ---------------------------------------------------------------------------
# Function and enclosing-class rebinding / global mutation soundness
# ---------------------------------------------------------------------------


def test_module_level_rebind_downgrades_target_and_caller() -> None:
    src = """
from guarantees import no_raise

@no_raise
def f(x: int) -> int:
    return 1

def bad(x: int) -> int:
    return 10 // x

f = bad

@no_raise
def g(x: int) -> int:
    return f(x) + 1
"""
    rep = analyze_source(src)
    r_f = find_check(rep, "no_raise", function="f")
    r_g = find_check(rep, "no_raise", function="g")

    assert r_f.outcome is Outcome.INCONCLUSIVE
    assert r_f.proof_basis is ProofBasis.GATEKEEPER_REJECTED
    assert r_f.reason_code is ReasonCode.INVALID_SPEC
    assert r_g.outcome is Outcome.INCONCLUSIVE
    assert rep.exit_code() == 2

    # Filtering to only the caller must still refuse to trust the rebound callee.
    rep_g = analyze_source(src, config=AnalyzerConfig(only_functions=frozenset({"g"})))
    assert len(rep_g.results) == 1
    assert rep_g.results[0].function == "g"
    assert rep_g.results[0].outcome is Outcome.INCONCLUSIVE


@pytest.mark.parametrize(
    "mutator_stmt",
    [
        "f = bad",
        "del f",
        "f += bad",
        "for f in [bad]:\n        pass",
        "with ctx as f:\n        pass",
        "from os.path import join as f",
        "import math as f",
        "def f(x: int) -> int:\n        return 10 // x",
        "class f:\n        pass",
        "_ = (f := bad)",
        "_ = [f := bad for _ in range(1)]",
        "try:\n        pass\n    except ValueError as f:\n        pass",
        "match bad:\n        case f:\n            pass",
    ],
)
def test_global_mutation_inside_function_downgrades_target_and_caller(mutator_stmt: str) -> None:
    src = f"""
from guarantees import no_raise

@no_raise
def f(x: int) -> int:
    return 1

def bad(x: int) -> int:
    return 10 // x

def mutator(ctx: object) -> None:
    global f
    {mutator_stmt}

@no_raise
def g(x: int) -> int:
    return f(x) + 1
"""
    rep = analyze_source(src)
    r_f = find_check(rep, "no_raise", function="f")
    r_g = find_check(rep, "no_raise", function="g")

    assert r_f.outcome is Outcome.INCONCLUSIVE
    assert r_g.outcome is Outcome.INCONCLUSIVE


def test_global_declaration_read_only_does_not_invalidate_function() -> None:
    src = """
from guarantees import no_raise

@no_raise
def f(x: int) -> int:
    return 1

def reader(x: int) -> int:
    global f
    return f(x)

def local_shadow(x: int) -> int:
    f = x + 1
    return f

@no_raise
def g(x: int) -> int:
    return f(x) + 1
"""
    rep = analyze_source(src)
    assert find_check(rep, "no_raise", function="f").outcome is Outcome.VERIFIED
    assert find_check(rep, "no_raise", function="g").outcome is Outcome.VERIFIED


def test_import_rebind_after_def_downgrades_both_without_false_refutation() -> None:
    src = """
from guarantees import no_raise

@no_raise
def f(x: int) -> int:
    return 1

from os.path import join as f

@no_raise
def g(x: int) -> int:
    return f(x) + 1
"""
    rep = analyze_source(src)
    r_f = find_check(rep, "no_raise", function="f")
    r_g = find_check(rep, "no_raise", function="g")

    assert r_f.outcome is Outcome.INCONCLUSIVE
    assert r_g.outcome is Outcome.INCONCLUSIVE
    assert rep.summary.verified == 0
    assert rep.summary.refuted == 0


@pytest.mark.parametrize(
    "rebind_stmt",
    [
        "f: object = bad",
        "del f",
        "_ = (f := bad)",
        "for f in [bad]:\n    pass",
        "with ctx as f:\n    pass",
        "try:\n    pass\nexcept ValueError as f:\n    pass",
        "class f:\n    pass",
        "import os as f",
        "match bad:\n    case f:\n        pass",
    ],
)
def test_module_level_non_def_bindings_invalidate_function_and_caller(rebind_stmt: str) -> None:
    src = f"""
from guarantees import no_raise

ctx: object = None

@no_raise
def f(x: int) -> int:
    return 1

def bad(x: int) -> int:
    return 10 // x

{rebind_stmt}

@no_raise
def g(x: int) -> int:
    return f(x) + 1
"""
    rep = analyze_source(src)
    assert find_check(rep, "no_raise", function="f").outcome is Outcome.INCONCLUSIVE
    assert find_check(rep, "no_raise", function="g").outcome is Outcome.INCONCLUSIVE


def test_class_method_rebind_downgrades_method_and_caller() -> None:
    src = """
from guarantees import no_raise

class C:
    @no_raise
    def m(self, x: int) -> int:
        return 1

    def bad(self, x: int) -> int:
        return 10 // x

    m = bad

@no_raise
def g(c: C, x: int) -> int:
    return c.m(x) + 1
"""
    rep = analyze_source(src)
    r_m = find_check(rep, "no_raise", function="C.m")
    r_g = find_check(rep, "no_raise", function="g")

    assert r_m.outcome is Outcome.INCONCLUSIVE
    assert r_g.outcome is Outcome.INCONCLUSIVE


def test_nested_class_rebind_downgrades_inner_method() -> None:
    src = """
from guarantees import no_raise

class Other:
    pass

class Outer:
    class Inner:
        @no_raise
        def m(self, x: int) -> int:
            return 1

    Inner = Other
"""
    rep = analyze_source(src)
    assert find_check(rep, "no_raise", function="Outer.Inner.m").outcome is Outcome.INCONCLUSIVE


def test_rebound_private_helper_downgrades_caller() -> None:
    src = """
from guarantees import no_raise

def _helper(x: int) -> int:
    return 1

def bad(x: int) -> int:
    return 10 // x

_helper = bad

@no_raise
def g(x: int) -> int:
    return _helper(x) + 1
"""
    rep = analyze_source(src)
    assert find_check(rep, "no_raise", function="g").outcome is Outcome.INCONCLUSIVE


@pytest.mark.parametrize(
    "class_mutation",
    [
        "C = Other",
        "del C",
        "def mutator() -> None:\n    global C\n    C = Other",
    ],
)
def test_enclosing_class_rebind_downgrades_method_and_callers(class_mutation: str) -> None:
    src = f"""
from guarantees import no_raise

class Other:
    @staticmethod
    def m(x: int) -> int:
        return 10 // x

class C:
    @staticmethod
    @no_raise
    def m(x: int) -> int:
        return 1

{class_mutation}

@no_raise
def call_via_cls(x: int) -> int:
    return C.m(x) + 1

@no_raise
def call_via_inst(c: C, x: int) -> int:
    return c.m(x) + 1
"""
    rep = analyze_source(src)
    assert find_check(rep, "no_raise", function="C.m").outcome is Outcome.INCONCLUSIVE
    assert find_check(rep, "no_raise", function="call_via_cls").outcome is Outcome.INCONCLUSIVE
    assert find_check(rep, "no_raise", function="call_via_inst").outcome is Outcome.INCONCLUSIVE


def test_unrebound_class_method_verifies_normally() -> None:
    src = """
from guarantees import no_raise

class C:
    @staticmethod
    @no_raise
    def m(x: int) -> int:
        return 1

@no_raise
def call_via_cls(x: int) -> int:
    return C.m(x) + 1
"""
    rep = analyze_source(src)
    assert find_check(rep, "no_raise", function="C.m").outcome is Outcome.VERIFIED
    assert find_check(rep, "no_raise", function="call_via_cls").outcome is Outcome.VERIFIED


def test_duplicate_def_marks_all_definitions_and_downgrades_caller() -> None:
    src = """
from guarantees import no_raise

@no_raise
def f(x: int) -> int:
    return 1

@no_raise
def f(x: int) -> int:
    return 10 // x

@no_raise
def g(x: int) -> int:
    return f(x) + 1
"""
    parsed = parse_source(src)
    f_defs = [fn for fn in parsed.functions if fn.name == "f"]
    assert len(f_defs) == 2
    assert all(fn.is_duplicate_def for fn in f_defs)

    rep = analyze_source(src)
    f_results = [r for r in rep.results if r.function == "f"]
    assert len(f_results) == 2
    assert all(r.outcome is Outcome.INCONCLUSIVE for r in f_results)
    assert find_check(rep, "no_raise", function="g").outcome is Outcome.INCONCLUSIVE


def test_cross_module_rebound_callee_downgrades_importing_caller(tmp_path: Path) -> None:
    mod_a = tmp_path / "mod_a.py"
    mod_b = tmp_path / "mod_b.py"
    mod_a.write_text(
        """
from guarantees import no_raise

@no_raise
def f(x: int) -> int:
    return 1

def bad(x: int) -> int:
    return 10 // x

f = bad
""",
        encoding="utf-8",
    )
    mod_b.write_text(
        """
from guarantees import no_raise
from mod_a import f

@no_raise
def g(x: int) -> int:
    return f(x) + 1
""",
        encoding="utf-8",
    )

    rep = analyze_paths([tmp_path])
    assert find_check(rep, "no_raise", function="f").outcome is Outcome.INCONCLUSIVE
    assert find_check(rep, "no_raise", function="g").outcome is Outcome.INCONCLUSIVE

    rep_only_g = analyze_paths(
        [tmp_path], config=AnalyzerConfig(only_functions=frozenset({"g"}))
    )
    assert len(rep_only_g.results) == 1
    assert rep_only_g.results[0].outcome is Outcome.INCONCLUSIVE


def test_cross_module_unrebound_callee_verifies_importing_caller(tmp_path: Path) -> None:
    mod_a = tmp_path / "mod_a.py"
    mod_b = tmp_path / "mod_b.py"
    mod_a.write_text(
        """
from guarantees import no_raise

@no_raise
def f(x: int) -> int:
    return 1
""",
        encoding="utf-8",
    )
    mod_b.write_text(
        """
from guarantees import no_raise
from mod_a import f

@no_raise
def g(x: int) -> int:
    return f(x) + 1
""",
        encoding="utf-8",
    )

    rep = analyze_paths([tmp_path])
    assert find_check(rep, "no_raise", function="f").outcome is Outcome.VERIFIED
    assert find_check(rep, "no_raise", function="g").outcome is Outcome.VERIFIED


# ---------------------------------------------------------------------------
# Unreachable guarantee diagnostics and empty directory discovery warnings
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("src", "module_name"),
    [
        (
            """
from guarantees import *

@no_raise
def f(x: int) -> int:
    return 10 // x
""",
            "__main__",
        ),
        (
            """
from guarantees.decorators import *

@pure
def f(x: int) -> int:
    return x
""",
            "__main__",
        ),
        (
            """
if True:
    from guarantees import *

@no_raise
def f(x: int) -> int:
    return 10 // x
""",
            "__main__",
        ),
        (
            """
from . import *

@no_raise
def f(x: int) -> int:
    return 10 // x
""",
            "guarantees.sub",
        ),
    ],
)
def test_star_import_from_guarantees_reports_inconclusive(src: str, module_name: str) -> None:
    rep = analyze_source(src, module_name=module_name)
    assert len(rep.results) >= 1
    assert any(
        r.outcome is Outcome.INCONCLUSIVE and r.reason_code is ReasonCode.STAR_IMPORT
        for r in rep.results
    )
    assert rep.exit_code() == 2


def test_non_guarantees_star_import_without_decorated_functions_emits_no_diagnostic() -> None:
    src = """
from math import *

def plain(x: int) -> int:
    return x + 1
"""
    rep = analyze_source(src)
    assert rep.results == ()
    assert rep.exit_code() == 0


@pytest.mark.parametrize(
    ("src", "expected_qual"),
    [
        (
            """
from guarantees import no_raise

def outer() -> int:
    @no_raise
    def inner(x: int) -> int:
        return 10 // x
    return inner(1)
""",
            "outer.<locals>.inner",
        ),
        (
            """
from guarantees import no_raise

def outer() -> int:
    @no_raise(allowed=(ValueError,))
    def inner(x: int) -> int:
        return 10 // x
    return inner(1)
""",
            "outer.<locals>.inner",
        ),
        (
            """
from guarantees import no_raise

def factory() -> object:
    class Local:
        @no_raise
        def m(self, x: int) -> int:
            return 10 // x
    return Local
""",
            "factory.<locals>.Local.m",
        ),
        (
            """
from guarantees import no_raise

def outer(flag: bool) -> int:
    if flag:
        @no_raise
        def inner(x: int) -> int:
            return 10 // x
        return inner(1)
    return 0
""",
            "outer.<locals>.inner",
        ),
        (
            """
def outer() -> int:
    from guarantees import pure
    @pure
    def inner(x: int) -> int:
        return x + 1
    return inner(1)
""",
            "outer.<locals>.inner",
        ),
        (
            """
from guarantees import no_raise

def outer() -> int:
    no_raise = lambda fn: fn
    @no_raise
    def inner(x: int) -> int:
        return 10 // x
    return inner(1)
""",
            "outer.<locals>.inner",
        ),
    ],
)
def test_nested_decorated_function_emits_single_inconclusive_diagnostic(
    src: str, expected_qual: str
) -> None:
    rep = analyze_source(src)
    assert len(rep.results) == 1
    res = rep.results[0]
    assert res.qualname == expected_qual
    assert res.outcome is Outcome.INCONCLUSIVE
    assert res.proof_basis is ProofBasis.GATEKEEPER_REJECTED
    assert res.reason_code is ReasonCode.UNSUPPORTED_CONSTRUCT
    assert rep.exit_code() == 2


def test_undecorated_and_non_guarantee_nested_functions_emit_no_diagnostic() -> None:
    src = """
import functools
from guarantees import no_raise

def outer(fn):
    def plain_helper(x: int) -> int:
        return x + 1

    @functools.wraps(fn)
    def wrapped(x: int) -> int:
        return plain_helper(x)

    return wrapped
"""
    rep = analyze_source(src)
    assert rep.results == ()
    assert rep.exit_code() == 0


@pytest.mark.parametrize(
    ("src", "expected_func"),
    [
        (
            """
from guarantees import no_raise

def g(x: int) -> int:
    return 10 // x

wrapped = no_raise(g)
""",
            "<module>",
        ),
        (
            """
from guarantees import no_raise

wrapped = no_raise(lambda x: 10 // x)
""",
            "<module>",
        ),
        (
            """
import guarantees

def g(x: int) -> int:
    return x + 1

wrapped = guarantees.pure(g)
""",
            "<module>",
        ),
        (
            """
from guarantees import ensures

def g(x: int) -> int:
    return x + 1

wrapped = ensures(lambda x, r: r > 0)(g)
""",
            "<module>",
        ),
        (
            """
from guarantees import no_raise

def make() -> object:
    return no_raise(lambda x: 10 // x)
""",
            "make",
        ),
    ],
)
def test_call_form_guarantee_decorator_emits_inconclusive_diagnostic(
    src: str, expected_func: str
) -> None:
    rep = analyze_source(src)
    assert len(rep.results) == 1
    res = rep.results[0]
    assert res.qualname == expected_func
    assert res.outcome is Outcome.INCONCLUSIVE
    assert res.proof_basis is ProofBasis.GATEKEEPER_REJECTED
    assert res.reason_code is ReasonCode.UNSUPPORTED_CONSTRUCT
    assert rep.exit_code() == 2


def test_call_form_scan_negative_controls() -> None:
    src = """
from typing import Annotated
import guarantees
from guarantees import DiscreteUniform, O, Shape, complexity, enforce_runtime, no_raise

@no_raise(allowed=(ValueError,))
def safe(x: int) -> int:
    if x < 0:
        raise ValueError("neg")
    return x

@complexity(O("1"))
def const_time(x: int) -> int:
    return x + 1

def pure(x: int) -> int:
    return x * 2

def uses_helpers(x: Annotated[object, Shape("n")]) -> object:
    _d = DiscreteUniform(0, 10)
    _b = guarantees.O("n")
    _v = pure(3)
    return enforce_runtime(safe)
"""
    rep = analyze_source(src)
    parse_diags = [r for r in rep.results if r.guarantee == "parse"]
    assert parse_diags == []
    assert find_check(rep, "no_raise", function="safe").outcome is Outcome.VERIFIED
    assert find_check(rep, "complexity", function="const_time").outcome is Outcome.VERIFIED


def test_empty_directory_emits_warning_in_json_and_text_output(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rep = analyze_paths([tmp_path])
    assert rep.results == ()
    assert rep.warnings
    assert any(".py" in w for w in rep.warnings)

    json_payload = json.loads(format_json(rep))
    assert json_payload["warnings"] == list(rep.warnings)

    text_output = format_text(rep, color=False)
    assert "Warning:" in text_output
    assert rep.warnings[0] in text_output

    code = main(["check", str(tmp_path), "--format", "json"])
    assert code == 0
    cli_payload = json.loads(capsys.readouterr().out)
    assert cli_payload["warnings"] == list(rep.warnings)

    code_text = main(["check", str(tmp_path), "--format", "text"])
    assert code_text == 0
    assert "Warning:" in capsys.readouterr().out


def test_non_empty_directory_does_not_emit_empty_directory_warning(tmp_path: Path) -> None:
    (tmp_path / "sample.py").write_text(
        """
from guarantees import no_raise

@no_raise
def ok(x: int) -> int:
    return x + 1
""",
        encoding="utf-8",
    )
    rep = analyze_paths([tmp_path])
    assert find_check(rep, "no_raise", function="ok").outcome is Outcome.VERIFIED
    assert rep.warnings == ()
