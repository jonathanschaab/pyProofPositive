"""Stage 1–2 tests: comment token extraction, symmetric shadowing, stubs, and gatekeeper."""

from __future__ import annotations

from pathlib import Path

import pytest

from guarantees.analyzer import AnalyzerConfig, Outcome, ProofBasis, ReasonCode, analyze_file, analyze_source
from tests.conftest import find_check, marker_line


def test_multiline_string_annotation_comment_ignored() -> None:
    """`# decreases:` inside a docstring or string literal must NEVER count as a loop annotation."""
    src = '''
from guarantees import terminates

@terminates
def f(n: int) -> int:
    while n > 0:  # loop_hdr
        """
        # decreases: n
        """
        s = """
        # decreases: n
        """
        n -= 1
    return n
'''
    rep = analyze_source(src)
    res = find_check(rep, "terminates", function="f")
    assert res.outcome is Outcome.INCONCLUSIVE
    assert res.reason_code is ReasonCode.MISSING_DECREASES
    assert res.location.line == marker_line(src, "loop_hdr")


def test_malformed_annotation_comment_reported() -> None:
    src = """
from guarantees import terminates

@terminates
def f(n: int) -> int:
    while n > 0:
        # decreases: n + *  # bad_comment
        n -= 1
    return n
"""
    rep = analyze_source(src)
    diag = find_check(rep, "parse")
    assert diag.outcome is Outcome.INCONCLUSIVE
    assert diag.reason_code is ReasonCode.INVALID_ANNOTATION_COMMENT


def test_decorator_aliases_and_shadowing() -> None:
    aliased = """
from guarantees import pure as my_pure
import guarantees as g

@my_pure
@g.deterministic
def ok(x: int) -> int:
    return x + 1
"""
    rep = analyze_source(aliased)
    assert find_check(rep, "pure", function="ok").outcome is Outcome.VERIFIED
    assert find_check(rep, "deterministic", function="ok").outcome is Outcome.VERIFIED

    shadowed = """
from guarantees import pure
pure = lambda fn: fn

@pure
def f(x: int) -> int:
    return x + 1
"""
    rep_s = analyze_source(shadowed)
    res_s = find_check(rep_s, "decorator", function="f")
    assert res_s.outcome is Outcome.INCONCLUSIVE
    assert res_s.reason_code is ReasonCode.SHADOWED_DECORATOR


@pytest.mark.parametrize(
    "binding_snippet",
    [
        "def len(x): return 0",
        "class len: pass",
        "import math as len",
        "from math import sqrt as len",
        "len = 42",
        "len: int = 42",
        "for len in range(1):\n    pass",
        "try:\n    pass\nexcept ValueError as len:\n    pass",
        "match 1:\n    case len:\n        pass",
        "_ = (len := 5)",
        "_ = [(len := i) for i in range(1)]",
        "with open('x') as len:\n    pass",
    ],
)
def test_symmetric_module_builtin_shadowing(binding_snippet: str) -> None:
    """Every Python binding construct shadowing `len` must symmetrically reject builtin axioms."""
    src = f"""
from guarantees import pure
{binding_snippet}

@pure
def f(arr: list[int]) -> int:
    return len(arr)
"""
    rep = analyze_source(src)
    res = find_check(rep, "pure", function="f")
    assert res.outcome is Outcome.INCONCLUSIVE
    assert res.reason_code is ReasonCode.SHADOWED_BUILTIN


@pytest.mark.parametrize(
    "local_body",
    [
        "len = 0\n    return len",
        "len: int = 0\n    return len",
        "x = (len := 1)\n    return len + x",
        "for len in range(2):\n        pass\n    return len",
        "match n:\n        case len:\n            return len",
        "try:\n        y = 1\n    except ValueError as len:\n        return 1\n    return len(arr)",
        "return sum((len := i) for i in range(1)) + len",
    ],
)
def test_symmetric_local_builtin_shadowing(local_body: str) -> None:
    src = f"""
from guarantees import pure

@pure
def f(n: int, arr: list[int]) -> int:
    {local_body}
"""
    rep = analyze_source(src)
    res = find_check(rep, "pure", function="f")
    assert res.outcome is Outcome.INCONCLUSIVE
    assert res.reason_code is ReasonCode.SHADOWED_BUILTIN


def test_param_shadowing_builtin() -> None:
    src = """
from guarantees import pure

@pure
def f(len: int) -> int:
    return len + 1
"""
    rep = analyze_source(src)
    res = find_check(rep, "pure", function="f")
    assert res.outcome is Outcome.INCONCLUSIVE
    assert res.reason_code is ReasonCode.SHADOWED_BUILTIN


def test_stub_precedence_cli_over_project_over_sibling_over_builtin(tmp_path: Path) -> None:
    cli_dir = tmp_path / "cli_stubs"
    proj_dir = tmp_path / "proj_stubs"
    app_dir = tmp_path / "app"
    cli_dir.mkdir()
    proj_dir.mkdir()
    app_dir.mkdir()

    # Sibling marks ext.op as @io (REFUTED under @pure)
    (app_dir / "ext.guarantees.pyi").write_text("@io\ndef op(x: int) -> int: ...\n", encoding="utf-8")
    # Project marks ext.op as @pure (overrides sibling!)
    (proj_dir / "ext.guarantees.pyi").write_text("@pure\ndef op(x: int) -> int: ...\n", encoding="utf-8")
    # CLI marks ext.op as @io (overrides project!)
    (cli_dir / "ext.guarantees.pyi").write_text("@io\ndef op(x: int) -> int: ...\n", encoding="utf-8")

    src_file = app_dir / "sample.py"
    src_file.write_text(
        "import ext\nfrom guarantees import pure\n\n@pure\ndef f(x: int) -> int:\n    return ext.op(x)\n",
        encoding="utf-8",
    )

    # Sibling only -> @io -> REFUTED
    r_sib = analyze_file(src_file, config=AnalyzerConfig())
    assert find_check(r_sib, "pure").outcome is Outcome.REFUTED

    # Project overrides sibling -> @pure -> VERIFIED
    r_proj = analyze_file(src_file, config=AnalyzerConfig(project_stub_paths=(proj_dir,)))
    assert find_check(r_proj, "pure").outcome is Outcome.VERIFIED

    # CLI overrides project -> @io -> REFUTED
    r_cli = analyze_file(
        src_file, config=AnalyzerConfig(stub_paths=(cli_dir,), project_stub_paths=(proj_dir,))
    )
    assert find_check(r_cli, "pure").outcome is Outcome.REFUTED


@pytest.mark.parametrize(
    ("code_body", "expected_reason"),
    [
        ("def f(x: int) -> int:\n    return eval('x')", ReasonCode.DYNAMIC_EXEC),
        ("def f(x: int) -> int:\n    exec('pass')\n    return x", ReasonCode.DYNAMIC_EXEC),
        ("def f(x: int) -> int:\n    return compile('1', 'a', 'eval')", ReasonCode.DYNAMIC_EXEC),
        ("def f(x: int) -> int:\n    return getattr(x, 'real')", ReasonCode.DYNAMIC_REFLECTION),
        ("def f(x: int) -> int:\n    return len(globals())", ReasonCode.DYNAMIC_REFLECTION),
        ("def f(*args: int) -> int:\n    return 0", ReasonCode.STAR_ARGS),
        ("def f(**kwargs: int) -> int:\n    return 0", ReasonCode.STAR_ARGS),
        ("def f(xs: list[int]) -> int:\n    return max(*xs)", ReasonCode.DYNAMIC_UNPACK),
        ("def f(x) -> int:\n    return x", ReasonCode.UNANNOTATED_PARAM),
        ("def f(x: int):\n    return x", ReasonCode.UNANNOTATED_RETURN),
        ("def f(x: int) -> int:\n    try:\n        return x\n    except:\n        return 0", ReasonCode.BROAD_EXCEPT),
        ("def f(x: int) -> int:\n    try:\n        return x\n    except Exception:\n        return 0", ReasonCode.BROAD_EXCEPT),
        ("def f(x: int) -> int:\n    yield x", ReasonCode.UNSUPPORTED_CONSTRUCT),
        ("def f(x: int) -> int:\n    def inner(y: int) -> int:\n        return y\n    return inner(x)", ReasonCode.UNSUPPORTED_CONSTRUCT),
        ("def f(x: int) -> int:\n    class C:\n        pass\n    return x", ReasonCode.UNSUPPORTED_CONSTRUCT),
    ],
)
def test_gatekeeper_rejections(code_body: str, expected_reason: ReasonCode) -> None:
    src = f"from guarantees import pure\n\n@pure\n{code_body}\n"
    rep = analyze_source(src)
    res = find_check(rep, "pure", function="f")
    assert res.outcome is Outcome.INCONCLUSIVE
    assert res.reason_code is expected_reason
    assert res.hints and res.hints[0].suggestion


def test_star_import_rejected() -> None:
    src = """
from math import *
from guarantees import pure

@pure
def f(x: int) -> int:
    return x
"""
    rep = analyze_source(src)
    res = find_check(rep, "pure")
    assert res.outcome is Outcome.INCONCLUSIVE
    assert res.reason_code is ReasonCode.STAR_IMPORT


def test_broad_except_with_reraise_allowed() -> None:
    src = """
from guarantees import pure

@pure
def f(x: int) -> int:
    try:
        return x + 1
    except Exception:
        raise
"""
    rep = analyze_source(src)
    assert find_check(rep, "pure").outcome is Outcome.VERIFIED


def test_private_helper_auto_inferred_vs_public_rejected() -> None:
    src = """
from guarantees import pure

def _clamp(v: int, lo: int, hi: int) -> int:
    if v < lo:
        return lo
    if v > hi:
        return hi
    return v

def public_unannotated(v: int) -> int:
    return v + 1

@pure
def uses_private(x: int) -> int:
    return _clamp(x, 0, 10)

@pure
def uses_public(x: int) -> int:
    return public_unannotated(x)
"""
    rep = analyze_source(src)
    assert find_check(rep, "pure", function="uses_private").outcome is Outcome.VERIFIED
    pub_res = find_check(rep, "pure", function="uses_public")
    assert pub_res.outcome is Outcome.INCONCLUSIVE
    assert pub_res.proof_basis is ProofBasis.MISSING_STUB
    assert pub_res.reason_code is ReasonCode.MISSING_CALLEE_SPEC


def test_private_helper_dynamic_construct_still_caught() -> None:
    src = """
from guarantees import pure

def _sneaky(x: int) -> int:
    return eval("x")

@pure
def caller(x: int) -> int:
    return _sneaky(x)
"""
    rep = analyze_source(src)
    res = find_check(rep, "pure", function="caller")
    assert res.outcome is Outcome.INCONCLUSIVE
    assert res.reason_code is ReasonCode.DYNAMIC_EXEC
