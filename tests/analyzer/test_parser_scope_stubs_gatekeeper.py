"""Stage 1-2 tests: parser, comment alignment, scope resolution, stubs, and gatekeeper."""

from __future__ import annotations

import ast
import sys
from pathlib import Path

import pytest

from guarantees.analyzer import (
    AnalyzerConfig,
    Outcome,
    ProofBasis,
    ReasonCode,
    analyze_file,
    analyze_source,
)
from guarantees.analyzer.gatekeeper import check_verifiable_subset
from guarantees.analyzer.parser import infer_module_name, parse_file, parse_source
from guarantees.analyzer.stubs import StubRegistry, format_stub_hint
from guarantees.specs import GuaranteeKind
from tests.conftest import find_check, marker_line


# ---------------------------------------------------------------------------
# Test helper boundary safety (conftest.marker_line)
# ---------------------------------------------------------------------------


def test_marker_line_requires_exact_comment_token_boundary() -> None:
    src = "x = 1  # loop_hdr\ny = 2  # loop\nz = 3  # loop extra\n"
    assert marker_line(src, "loop_hdr") == 1
    assert marker_line(src, "loop") == 2
    with pytest.raises(AssertionError):
        marker_line("x = 1  # loop_hdr\n", "loop")


# ---------------------------------------------------------------------------
# Stage 1: parser, encoding, annotation comment alignment, decorator schemas
# ---------------------------------------------------------------------------


def test_multiline_string_annotation_comment_ignored() -> None:
    """`# decreases:` inside a docstring or string literal must never annotate a loop."""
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
    assert res.proof_basis is ProofBasis.UNPROVEN_SUBSET
    assert res.reason_code is ReasonCode.MISSING_DECREASES
    assert res.location.line == marker_line(src, "loop_hdr")


def test_malformed_annotation_comment_reported() -> None:
    src = """
from guarantees import terminates

@terminates
def f(n: int) -> int:
    while n > 0:  # loop_hdr
        # decreases: n + *
        n -= 1
    return n
"""
    rep = analyze_source(src)
    diag = find_check(rep, "parse")
    assert diag.outcome is Outcome.INCONCLUSIVE
    assert diag.proof_basis is ProofBasis.GATEKEEPER_REJECTED
    assert diag.reason_code is ReasonCode.INVALID_ANNOTATION_COMMENT
    assert diag.location.line == marker_line(src, "loop_hdr") + 1


def test_whitespace_only_decreases_comment_reported() -> None:
    src = """
from guarantees import terminates

@terminates
def f(n: int) -> int:
    while n > 0:  # loop_hdr
        # decreases:   
        n -= 1
    return n
"""
    rep = analyze_source(src)
    diag = find_check(rep, "parse")
    assert diag.outcome is Outcome.INCONCLUSIVE
    assert diag.proof_basis is ProofBasis.GATEKEEPER_REJECTED
    assert diag.reason_code is ReasonCode.INVALID_ANNOTATION_COMMENT
    assert diag.location.line == marker_line(src, "loop_hdr") + 1


def test_symtable_syntax_error_becomes_diagnostic_without_crash() -> None:
    src = """
from guarantees import pure

@pure
def f(x: int) -> int:
    nonlocal missing_outer
    missing_outer = x
    return x
"""
    # Confirm ast.parse alone accepts it so symtable is the raising stage.
    ast.parse(src)
    mod = parse_source(src)
    assert mod.tree is None
    assert mod.scope is None
    assert len(mod.diagnostics) == 1
    assert mod.diagnostics[0].code is ReasonCode.SYNTAX_ERROR

    rep = analyze_source(src)
    diag = find_check(rep, "parse")
    assert diag.outcome is Outcome.INCONCLUSIVE
    assert diag.proof_basis is ProofBasis.GATEKEEPER_REJECTED
    assert diag.reason_code is ReasonCode.SYNTAX_ERROR


def test_pep263_latin1_file_and_invalid_utf8_handling(tmp_path: Path) -> None:
    latin1_file = tmp_path / "latin1_mod.py"
    latin1_bytes = (
        "# coding: latin-1\n"
        "from guarantees import pure\n"
        "@pure\n"
        'def greet(x: int) -> str:\n'
        '    return "caf\xe9"\n'
    ).encode("latin-1")
    latin1_file.write_bytes(latin1_bytes)
    mod = parse_file(latin1_file)
    assert mod.diagnostics == ()
    rep = analyze_file(latin1_file)
    res = find_check(rep, "pure", function="greet")
    assert res.outcome is Outcome.VERIFIED
    assert res.proof_basis is ProofBasis.DEDUCTIVE_EFFECT

    bad_utf8 = tmp_path / "bad_utf8.py"
    bad_utf8.write_bytes(b"from guarantees import pure\n# \xff\xfe\n@pure\ndef f(x: int) -> int: return x\n")
    bad_rep = analyze_file(bad_utf8)
    diag = find_check(bad_rep, "parse")
    assert diag.outcome is Outcome.INCONCLUSIVE
    assert diag.reason_code is ReasonCode.SYNTAX_ERROR


def test_nested_loop_and_trailing_comment_single_owner_alignment() -> None:
    src = """
def nested(n: int, m: int) -> int:
    total = 0  # decreases: n
    while n > 0:
        # decreases: m
        while m > 0:
            m -= 1
        n -= 1
    return total
"""
    mod = parse_source(src)
    fn = mod.functions_by_qualname["nested"]
    loops = [node for node in ast.walk(fn.node) if isinstance(node, ast.While)]
    loops.sort(key=lambda w: w.lineno)
    outer, inner = loops[0], loops[1]

    # Inner loop owns `# decreases: m`; outer loop must NOT steal inner's comment
    # nor the trailing inline comment on `total = 0`.
    assert id(outer) not in fn.loop_annotations
    assert id(inner) in fn.loop_annotations
    assert [c.raw_expr for c in fn.loop_annotations[id(inner)].decreases] == ["m"]


def test_decorator_to_def_decreases_comment_alignment() -> None:
    src = """
from guarantees import terminates

@terminates
# decreases: n
def countdown(n: int) -> int:
    if n <= 0:
        return 0
    return countdown(n - 1)
"""
    mod = parse_source(src)
    fn = mod.functions_by_qualname["countdown"]
    assert [c.raw_expr for c in fn.fn_decreases] == ["n"]


@pytest.mark.parametrize(
    "decorator_line",
    [
        "@max_memory(1024)",
        "@returns()",
        "@returns(ge=10, le=5)",
        "@pure()",
    ],
)
def test_parser_rejects_invalid_decorator_signatures(decorator_line: str) -> None:
    src = f"""
from guarantees import max_memory, pure, returns

{decorator_line}
def f(x: int) -> int:
    return x
"""
    rep = analyze_source(src)
    diag = find_check(rep, "decorator", function="f")
    assert diag.outcome is Outcome.INCONCLUSIVE
    assert diag.proof_basis is ProofBasis.GATEKEEPER_REJECTED
    assert diag.reason_code is ReasonCode.INVALID_SPEC


def test_parser_accepts_sanitizer_arg_and_sink_forms() -> None:
    src = """
from guarantees import sanitizer, sink

@sanitizer("sql", arg="x")
def clean(x: str, flag: bool) -> str:
    return x

@sink("sql")
def exec_pos(q: str) -> None:
    pass

@sink(sink="html")
def exec_kw(body: str) -> None:
    pass
"""
    mod = parse_source(src)
    assert mod.diagnostics == ()
    clean_fn = mod.functions_by_qualname["clean"]
    assert clean_fn.diagnostics == ()
    assert clean_fn.guarantees[0].kind is GuaranteeKind.SANITIZER
    assert clean_fn.guarantees[0].sink == "sql"
    assert clean_fn.guarantees[0].sanitizer_arg == "x"

    pos_fn = mod.functions_by_qualname["exec_pos"]
    assert pos_fn.diagnostics == ()
    assert pos_fn.guarantees[0].kind is GuaranteeKind.SINK
    assert pos_fn.guarantees[0].sink == "sql"

    kw_fn = mod.functions_by_qualname["exec_kw"]
    assert kw_fn.diagnostics == ()
    assert kw_fn.guarantees[0].kind is GuaranteeKind.SINK
    assert kw_fn.guarantees[0].sink == "html"


def test_infer_module_name_with_init_packages(tmp_path: Path) -> None:
    pkg = tmp_path / "pkg"
    sub = pkg / "sub"
    sub.mkdir(parents=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (sub / "__init__.py").write_text("", encoding="utf-8")
    mod_file = sub / "helpers.py"
    mod_file.write_text("x = 1\n", encoding="utf-8")
    stub_file = tmp_path / "urllib.parse.guarantees.pyi"
    stub_file.write_text("", encoding="utf-8")

    assert infer_module_name(mod_file) == "pkg.sub.helpers"
    assert infer_module_name(sub / "__init__.py") == "pkg.sub"
    assert infer_module_name(pkg / "__init__.py") == "pkg"
    assert infer_module_name(stub_file) == "urllib.parse"


# ---------------------------------------------------------------------------
# Stage 1: scope resolution and symmetric binding guards
# ---------------------------------------------------------------------------


def test_decorator_aliases_and_guarantees_decorators_submodule() -> None:
    src = """
from guarantees import pure as my_pure
import guarantees as g
from guarantees.decorators import deterministic
import guarantees.decorators as gd

@my_pure
@g.no_io
@g.decorators.read_only
@deterministic
@gd.terminates
def ok(x: int) -> int:
    return x + 1
"""
    rep = analyze_source(src)
    for gname in ("pure", "no_io", "read_only", "deterministic", "terminates"):
        assert find_check(rep, gname, function="ok").outcome is Outcome.VERIFIED


@pytest.mark.parametrize(
    "shadow_src",
    [
        """
from guarantees import pure
pure = lambda fn: fn

@pure
def f(x: int) -> int:
    return x + 1
""",
        """
from guarantees import pure

@pure
def f(x: int) -> int:
    return x + 1

pure = lambda fn: fn
""",
        """
from guarantees import pure

class Box:
    pure = staticmethod(lambda fn: fn)

    @pure
    def f(self, x: int) -> int:
        return x + 1
""",
        """
import guarantees as g
g = object()

@g.decorators.pure
def f(x: int) -> int:
    return x + 1
""",
    ],
)
def test_resolve_decorator_shadowing_and_declaration_order(shadow_src: str) -> None:
    rep = analyze_source(shadow_src)
    diags = [r for r in rep.results if r.guarantee == "decorator"]
    assert len(diags) == 1
    assert diags[0].outcome is Outcome.INCONCLUSIVE
    assert diags[0].proof_basis is ProofBasis.GATEKEEPER_REJECTED
    assert diags[0].reason_code is ReasonCode.SHADOWED_DECORATOR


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
        pytest.param(
            "type len = int",
            marks=pytest.mark.skipif(
                sys.version_info < (3, 12),
                reason="PEP 695 type alias syntax requires Python 3.12+",
            ),
        ),
        "_ = (len := 5)",
        "_ = [(len := i) for i in range(1)]",
        "with open('x') as len:\n    pass",
        "def _mutator() -> None:\n    global len\n    len = 0",
        "class _KwWalrus(flag=(len := 1)):\n    pass",
    ],
)
def test_symmetric_module_builtin_shadowing(binding_snippet: str) -> None:
    """Every Python binding construct shadowing `len` symmetrically rejects builtin axioms."""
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
    assert res.proof_basis is ProofBasis.GATEKEEPER_REJECTED
    assert res.reason_code is ReasonCode.SHADOWED_BUILTIN


@pytest.mark.parametrize(
    "local_body",
    [
        "len = 0\n    return len",
        "len: int = 0\n    return len",
        "x = (len := 1)\n    return len + x",
        "for len in range(2):\n        pass\n    return len",
        "match n:\n        case len:\n            return len",
        pytest.param(
            "type len = int\n    return n + (0 if len else 1)",
            marks=pytest.mark.skipif(
                sys.version_info < (3, 12),
                reason="PEP 695 type alias syntax requires Python 3.12+",
            ),
        ),
        "import math as len\n    return len.floor(n)",
        "from math import floor as len\n    return len(n)",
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
    assert res.proof_basis is ProofBasis.GATEKEEPER_REJECTED
    assert res.reason_code is ReasonCode.SHADOWED_BUILTIN


def test_param_shadowing_builtin() -> None:
    param_src = """
from guarantees import pure

@pure
def f(len: int) -> int:
    return len + 1
"""
    rep = analyze_source(param_src)
    assert find_check(rep, "pure", function="f").reason_code is ReasonCode.SHADOWED_BUILTIN


@pytest.mark.skipif(
    sys.version_info < (3, 12),
    reason="PEP 695 type parameter syntax requires Python 3.12+",
)
def test_pep695_type_param_shadowing_builtin() -> None:
    fn_tp_src = """
from guarantees import pure

@pure
def g[len](arr: list[int]) -> int:
    return len(arr)
"""
    assert (
        find_check(analyze_source(fn_tp_src), "pure", function="g").reason_code
        is ReasonCode.SHADOWED_BUILTIN
    )

    cls_tp_src = """
from guarantees import pure

class Box[len]:
    @pure
    def size(self, arr: list[int]) -> int:
        return len(arr)
"""
    rep_cls = analyze_source(cls_tp_src)
    res_cls = find_check(rep_cls, "pure", function="Box.size")
    assert res_cls.outcome is Outcome.INCONCLUSIVE
    assert res_cls.reason_code is ReasonCode.SHADOWED_BUILTIN


def test_comprehension_and_lambda_shadowing_non_builtins() -> None:
    src = """
from guarantees import pure

@pure
def f(xs: list[int]) -> int:
    fn = lambda xs: xs + 1
    ys = [xs for xs in xs]
    return len(ys) + fn(1)
"""
    mod = parse_source(src)
    assert mod.scope is not None
    fn = mod.functions_by_qualname["f"]
    lam = next(n for n in ast.walk(fn.node) if isinstance(n, ast.Lambda))
    comp = next(n for n in ast.walk(fn.node) if isinstance(n, ast.ListComp))

    lam_ref = mod.scope.resolve_name("xs", id(lam))
    assert lam_ref.kind == "param"
    assert lam_ref.is_shadowed_builtin is False

    comp_ref = mod.scope.resolve_name("xs", id(comp))
    assert comp_ref.kind == "local"
    assert comp_ref.is_shadowed_builtin is False

    outer_ref = mod.scope.resolve_name("xs", id(fn.node))
    assert outer_ref.kind == "param"


def test_relative_imports_and_identical_duplicate_imports() -> None:
    src = """
from . import sibling
from .sub import leaf
from ..top import root_fn
import math
import math
from math import sqrt
from math import sqrt
"""
    mod = parse_source(src, module_name="pkg.mid.current")
    assert mod.scope is not None
    msid = mod.scope.module_scope_id
    assert mod.scope.resolve_name("sibling", msid).canonical == "pkg.mid.sibling"
    assert mod.scope.resolve_name("leaf", msid).canonical == "pkg.mid.sub.leaf"
    assert mod.scope.resolve_name("root_fn", msid).canonical == "pkg.top.root_fn"
    assert ".." not in (mod.scope.resolve_name("sibling", msid).canonical or "")

    math_ref = mod.scope.resolve_name("math", msid)
    sqrt_ref = mod.scope.resolve_name("sqrt", msid)
    assert math_ref.kind == "import" and math_ref.canonical == "math"
    assert sqrt_ref.kind == "import" and sqrt_ref.canonical == "math.sqrt"

    # Relative import exceeding module depth keeps exact dot count without extras.
    shallow = parse_source("from ..up import item\nfrom . import local\n", module_name="mod")
    assert shallow.scope is not None
    smsid = shallow.scope.module_scope_id
    assert shallow.scope.resolve_name("item", smsid).canonical == "..up.item"
    assert shallow.scope.resolve_name("local", smsid).canonical == "local"


def test_strict_mutex_only_lock_and_reentrant_lock_globals() -> None:
    src = """
import threading
from threading import Lock, RLock, Semaphore

LOCK_A = threading.Lock()
LOCK_B = Lock()
RLOCK_A = threading.RLock()
RLOCK_B = RLock()
SEM = Semaphore(2)
EVT = threading.Event()
COND = threading.Condition()
REBOUND = threading.Lock()
REBOUND = object()
"""
    mod = parse_source(src)
    assert mod.scope is not None
    assert mod.scope.lock_globals == frozenset({"LOCK_A", "LOCK_B", "RLOCK_A", "RLOCK_B"})
    assert mod.scope.reentrant_lock_globals == frozenset({"RLOCK_A", "RLOCK_B"})


# ---------------------------------------------------------------------------
# Stage 1: StubRegistry precedence, recursion, diagnostics, and hints
# ---------------------------------------------------------------------------


def test_stub_precedence_cli_over_project_over_sibling_over_builtin(tmp_path: Path) -> None:
    """Override the bundled stdlib stub `math.sqrt` across all four precedence tiers."""
    cli_dir = tmp_path / "cli_stubs"
    proj_dir = tmp_path / "proj_stubs"
    app_dir = tmp_path / "app"
    cli_dir.mkdir()
    proj_dir.mkdir()
    app_dir.mkdir()

    src_file = app_dir / "sample.py"
    src_file.write_text(
        "import math\n"
        "from guarantees import pure\n\n"
        "@pure\n"
        "def f(x: float) -> float:\n"
        "    return math.sqrt(x)\n",
        encoding="utf-8",
    )

    # 4. Bundled builtin stub marks math.sqrt as @pure -> VERIFIED
    reg_builtin = StubRegistry.load(sibling_dirs=(app_dir,))
    entry_b = reg_builtin.lookup("math.sqrt")
    assert entry_b is not None and entry_b.precedence_tier == "builtin"
    assert find_check(analyze_file(src_file, config=AnalyzerConfig()), "pure").outcome is Outcome.VERIFIED

    # 3. Sibling overrides builtin -> @io -> REFUTED
    (app_dir / "math.guarantees.pyi").write_text("@io\ndef sqrt(x: float) -> float: ...\n", encoding="utf-8")
    reg_sib = StubRegistry.load(sibling_dirs=(app_dir,))
    entry_s = reg_sib.lookup("math.sqrt")
    assert entry_s is not None and entry_s.precedence_tier == "sibling"
    r_sib = analyze_file(src_file, config=AnalyzerConfig())
    res_sib = find_check(r_sib, "pure")
    assert res_sib.outcome is Outcome.REFUTED
    assert res_sib.reason_code is ReasonCode.IO_CALL

    # 2. Project overrides sibling -> @pure -> VERIFIED
    (proj_dir / "math.guarantees.pyi").write_text("@pure\ndef sqrt(x: float) -> float: ...\n", encoding="utf-8")
    reg_proj = StubRegistry.load(project_dirs=(proj_dir,), sibling_dirs=(app_dir,))
    entry_p = reg_proj.lookup("math.sqrt")
    assert entry_p is not None and entry_p.precedence_tier == "project"
    r_proj = analyze_file(src_file, config=AnalyzerConfig(project_stub_paths=(proj_dir,)))
    assert find_check(r_proj, "pure").outcome is Outcome.VERIFIED

    # 1. CLI overrides project -> @io -> REFUTED
    (cli_dir / "math.guarantees.pyi").write_text("@io\ndef sqrt(x: float) -> float: ...\n", encoding="utf-8")
    reg_cli = StubRegistry.load(cli_dirs=(cli_dir,), project_dirs=(proj_dir,), sibling_dirs=(app_dir,))
    entry_c = reg_cli.lookup("math.sqrt")
    assert entry_c is not None and entry_c.precedence_tier == "cli"
    r_cli = analyze_file(
        src_file, config=AnalyzerConfig(stub_paths=(cli_dir,), project_stub_paths=(proj_dir,))
    )
    res_cli = find_check(r_cli, "pure")
    assert res_cli.outcome is Outcome.REFUTED
    assert res_cli.reason_code is ReasonCode.IO_CALL


def test_stub_registry_recursive_cli_and_project_vs_non_recursive_sibling(tmp_path: Path) -> None:
    cli_nested = tmp_path / "cli" / "deep"
    proj_nested = tmp_path / "proj" / "deep"
    sib_nested = tmp_path / "sib" / "deep"
    cli_nested.mkdir(parents=True)
    proj_nested.mkdir(parents=True)
    sib_nested.mkdir(parents=True)

    (cli_nested / "cli_only.guarantees.pyi").write_text("@pure\ndef fn() -> int: ...\n", encoding="utf-8")
    (proj_nested / "proj_only.guarantees.pyi").write_text("@pure\ndef fn() -> int: ...\n", encoding="utf-8")
    (sib_nested / "sib_nested.guarantees.pyi").write_text("@pure\ndef fn() -> int: ...\n", encoding="utf-8")
    (tmp_path / "sib" / "sib_top.guarantees.pyi").write_text("@pure\ndef fn() -> int: ...\n", encoding="utf-8")

    reg = StubRegistry.load(
        cli_dirs=(tmp_path / "cli",),
        project_dirs=(tmp_path / "proj",),
        sibling_dirs=(tmp_path / "sib",),
        include_builtins=False,
    )
    assert reg.lookup("cli_only.fn") is not None
    assert reg.lookup("proj_only.fn") is not None
    assert reg.lookup("sib_top.fn") is not None
    assert reg.lookup("sib_nested.fn") is None


def test_stub_registry_surfaces_function_and_duplicate_def_diagnostics(tmp_path: Path) -> None:
    stub_file = tmp_path / "ext.guarantees.pyi"
    stub_file.write_text(
        "@returns()\n"
        "def bad_sig(x: int) -> int: ...\n\n"
        "@pure\n"
        "def dup(x: int) -> int: ...\n\n"
        "@io\n"
        "def dup(x: int) -> int: ...\n",
        encoding="utf-8",
    )
    reg = StubRegistry.load(cli_dirs=(stub_file,), include_builtins=False)
    assert any("bad_sig" in d for d in reg.diagnostics)
    assert any("Duplicate stub definition" in d and "ext.dup" in d for d in reg.diagnostics)
    # First definition wins for duplicate stub entries.
    dup_entry = reg.lookup("ext.dup")
    assert dup_entry is not None
    assert dup_entry.has(GuaranteeKind.PURE)
    assert not dup_entry.has(GuaranteeKind.IO)


def test_format_stub_hint_dotted_submodule_filename() -> None:
    hint = format_stub_hint("urllib.parse.quote")
    assert "`urllib.parse.guarantees.pyi`" in hint
    assert "def quote(" in hint


# ---------------------------------------------------------------------------
# Stage 2: verifiable subset gatekeeper
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("header", "code_body", "expected_reason"),
    [
        ("", "def f(x: int) -> int:\n    return eval('x')", ReasonCode.DYNAMIC_EXEC),
        ("", "def f(x: int) -> int:\n    exec('pass')\n    return x", ReasonCode.DYNAMIC_EXEC),
        ("", "def f(x: int) -> int:\n    return compile('1', 'a', 'eval')", ReasonCode.DYNAMIC_EXEC),
        ("import builtins\n", "def f(x: int) -> int:\n    return builtins.eval('x')", ReasonCode.DYNAMIC_EXEC),
        ("from builtins import eval as e\n", "def f(x: int) -> int:\n    return e('x')", ReasonCode.DYNAMIC_EXEC),
        ("", "def f(x: int) -> int:\n    breakpoint()\n    return x", ReasonCode.DYNAMIC_EXEC),
        ("", "def f(x: int) -> int:\n    return getattr(x, 'real')", ReasonCode.DYNAMIC_REFLECTION),
        ("", "def f(x: int) -> bool:\n    return hasattr(x, 'real')", ReasonCode.DYNAMIC_REFLECTION),
        ("", "def f(x: int) -> int:\n    return len(globals())", ReasonCode.DYNAMIC_REFLECTION),
        ("", "def f(x: object) -> object:\n    return x.__dict__", ReasonCode.DYNAMIC_REFLECTION),
        ("", "def f(x: object) -> object:\n    return x.__class__", ReasonCode.DYNAMIC_REFLECTION),
        ("", "def f(*args: int) -> int:\n    return 0", ReasonCode.STAR_ARGS),
        ("", "def f(**kwargs: int) -> int:\n    return 0", ReasonCode.STAR_ARGS),
        ("", "def f(x: int) -> int:\n    g = lambda *a: 0\n    return x", ReasonCode.STAR_ARGS),
        ("", "def f(x: int) -> int:\n    g = lambda **kw: 0\n    return x", ReasonCode.STAR_ARGS),
        ("", "def f(xs: list[int]) -> int:\n    return max(*xs)", ReasonCode.DYNAMIC_UNPACK),
        ("", "def f(x) -> int:\n    return x", ReasonCode.UNANNOTATED_PARAM),
        ("", "def f(x: int):\n    return x", ReasonCode.UNANNOTATED_RETURN),
        ("", "def f(x: int) -> int:\n    try:\n        return x\n    except:\n        return 0", ReasonCode.BROAD_EXCEPT),
        ("", "def f(x: int) -> int:\n    try:\n        return x\n    except Exception:\n        return 0", ReasonCode.BROAD_EXCEPT),
        (
            "",
            "def f(x: int) -> int:\n"
            "    try:\n        return x\n"
            "    except Exception:\n"
            "        if x == 0:\n            return 0\n"
            "        raise",
            ReasonCode.BROAD_EXCEPT,
        ),
        (
            "",
            "def f(x: int) -> int:\n"
            "    try:\n        return x\n"
            "    except ((Exception,),):\n        return 0",
            ReasonCode.BROAD_EXCEPT,
        ),
        (
            "E = Exception\n",
            "def f(x: int) -> int:\n"
            "    try:\n        return x\n"
            "    except E:\n        return 0",
            ReasonCode.BROAD_EXCEPT,
        ),
        (
            "",
            "def f(x: int) -> int:\n"
            "    try:\n        return x\n"
            "    except* ValueError:\n        return 0",
            ReasonCode.UNSUPPORTED_CONSTRUCT,
        ),
        (
            "",
            "async def f(xs: list[int]) -> int:\n"
            "    total = 0\n"
            "    async for item in xs:\n        total += item\n"
            "    return total",
            ReasonCode.UNSUPPORTED_CONSTRUCT,
        ),
        ("", "def f(x: int) -> int:\n    yield x", ReasonCode.UNSUPPORTED_CONSTRUCT),
        (
            "",
            "def f(x: int) -> int:\n    def inner(y: int) -> int:\n        return y\n    return inner(x)",
            ReasonCode.UNSUPPORTED_CONSTRUCT,
        ),
        ("", "def f(x: int) -> int:\n    class C:\n        pass\n    return x", ReasonCode.UNSUPPORTED_CONSTRUCT),
    ],
)
def test_gatekeeper_rejections(header: str, code_body: str, expected_reason: ReasonCode) -> None:
    src = f"from guarantees import pure\n{header}\n@pure\n{code_body}\n"
    rep = analyze_source(src)
    res = find_check(rep, "pure", function="f")
    assert res.outcome is Outcome.INCONCLUSIVE
    assert res.proof_basis is ProofBasis.GATEKEEPER_REJECTED
    assert res.reason_code is expected_reason
    assert res.hints and res.hints[0].suggestion


def test_unknown_wrapping_decorator_rejected() -> None:
    src = """
from guarantees import pure

def evil(fn):
    return fn

@evil
@pure
def f(x: int) -> int:
    return x + 1
"""
    rep = analyze_source(src)
    res = find_check(rep, "pure", function="f")
    assert res.outcome is Outcome.INCONCLUSIVE
    assert res.proof_basis is ProofBasis.GATEKEEPER_REJECTED
    assert res.reason_code is ReasonCode.UNSUPPORTED_CONSTRUCT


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
    assert res.proof_basis is ProofBasis.GATEKEEPER_REJECTED
    assert res.reason_code is ReasonCode.STAR_IMPORT


def test_broad_except_with_unconditional_reraise_allowed() -> None:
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
    res = find_check(rep, "pure")
    assert res.outcome is Outcome.VERIFIED
    assert res.proof_basis is ProofBasis.DEDUCTIVE_EFFECT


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
    assert res.proof_basis is ProofBasis.GATEKEEPER_REJECTED
    assert res.reason_code is ReasonCode.DYNAMIC_EXEC


def test_stubbed_workspace_function_lookup_precedence(tmp_path: Path) -> None:
    helper_file = tmp_path / "helper_mod.py"
    helper_file.write_text("def unannotated_pub(x: int) -> int:\n    return x + 1\n", encoding="utf-8")
    caller_file = tmp_path / "caller_mod.py"
    caller_file.write_text(
        "import helper_mod\n"
        "from guarantees import pure\n\n"
        "def local_pub(x: int) -> int:\n"
        "    return x + 1\n\n"
        "@pure\n"
        "def run_cross(x: int) -> int:\n"
        "    return helper_mod.unannotated_pub(x)\n\n"
        "@pure\n"
        "def run_local(x: int) -> int:\n"
        "    return local_pub(x)\n",
        encoding="utf-8",
    )
    helper_mod = parse_file(helper_file)
    caller_mod = parse_file(caller_file)
    ws = {
        "helper_mod.unannotated_pub": helper_mod.functions_by_qualname["unannotated_pub"],
        "caller_mod.local_pub": caller_mod.functions_by_qualname["local_pub"],
    }

    # Without stubs, both unannotated public callees are rejected by the gatekeeper.
    no_stubs = StubRegistry.load(sibling_dirs=(tmp_path,))
    gate_cross_missing = check_verifiable_subset(
        caller_mod.functions_by_qualname["run_cross"], caller_mod, no_stubs, ws
    )
    assert not gate_cross_missing.accepted
    assert gate_cross_missing.hints[0].code is ReasonCode.MISSING_CALLEE_SPEC

    gate_local_missing = check_verifiable_subset(
        caller_mod.functions_by_qualname["run_local"], caller_mod, no_stubs, ws
    )
    assert not gate_local_missing.accepted
    assert gate_local_missing.hints[0].code is ReasonCode.MISSING_CALLEE_SPEC

    # Adding `.guarantees.pyi` stubs takes precedence over unannotated workspace defs.
    (tmp_path / "helper_mod.guarantees.pyi").write_text(
        "@pure\ndef unannotated_pub(x: int) -> int: ...\n",
        encoding="utf-8",
    )
    (tmp_path / "caller_mod.guarantees.pyi").write_text(
        "@pure\ndef local_pub(x: int) -> int: ...\n",
        encoding="utf-8",
    )
    with_stubs = StubRegistry.load(sibling_dirs=(tmp_path,))
    assert check_verifiable_subset(
        caller_mod.functions_by_qualname["run_cross"], caller_mod, with_stubs, ws
    ).accepted
    assert check_verifiable_subset(
        caller_mod.functions_by_qualname["run_local"], caller_mod, with_stubs, ws
    ).accepted

    from guarantees.analyzer import analyze_paths

    e2e = analyze_paths([helper_file, caller_file])
    assert find_check(e2e, "pure", function="run_cross").outcome is Outcome.VERIFIED
    assert find_check(e2e, "pure", function="run_local").outcome is Outcome.VERIFIED


def test_metadata_only_callee_body_inspected_by_gatekeeper() -> None:
    src = """
from guarantees import pure, sanitizer

@sanitizer("sql")
def clean(q: str) -> str:
    return eval("q")

@pure
def caller(q: str) -> str:
    return clean(q)
"""
    rep = analyze_source(src)
    res = find_check(rep, "pure", function="caller")
    assert res.outcome is Outcome.INCONCLUSIVE
    assert res.proof_basis is ProofBasis.GATEKEEPER_REJECTED
    assert res.reason_code is ReasonCode.DYNAMIC_EXEC


def test_staticmethod_unannotated_self_rejected() -> None:
    src = """
from guarantees import pure

class Svc:
    @pure
    def instance_ok(self, x: int) -> int:
        return x + 1

    @staticmethod
    @pure
    def static_bad(self, x: int) -> int:
        return x + 1
"""
    rep = analyze_source(src)
    assert find_check(rep, "pure", function="Svc.instance_ok").outcome is Outcome.VERIFIED
    bad = find_check(rep, "pure", function="Svc.static_bad")
    assert bad.outcome is Outcome.INCONCLUSIVE
    assert bad.proof_basis is ProofBasis.GATEKEEPER_REJECTED
    assert bad.reason_code is ReasonCode.UNANNOTATED_PARAM


def test_module_global_variable_call_flagged_dynamic_call() -> None:
    src = """
from guarantees import pure

def _impl(x: int) -> int:
    return x + 1

dispatch = _impl

@pure
def f(x: int) -> int:
    return dispatch(x)
"""
    rep = analyze_source(src)
    res = find_check(rep, "pure", function="f")
    assert res.outcome is Outcome.INCONCLUSIVE
    assert res.proof_basis is ProofBasis.GATEKEEPER_REJECTED
    assert res.reason_code is ReasonCode.DYNAMIC_CALL


def test_gatekeeper_hint_dedup_keeps_distinct_messages_at_same_location() -> None:
    src = """
from guarantees import pure

def _len_alias(x: int) -> int:
    return x

len = _len_alias

@pure
def f(xs: list[int]) -> int:
    return len(xs)
"""
    mod = parse_source(src)
    fn = mod.functions_by_qualname["f"]
    gate = check_verifiable_subset(fn, mod, StubRegistry.load(), {})
    assert not gate.accepted
    # Both the `ast.Call` (`Call to shadowed builtin ...`) and inner `ast.Name`
    # (`Builtin name ... is shadowed ...`) share line/col with distinct messages.
    same_pos_msgs = {
        h.message
        for h in gate.hints
        if h.code is ReasonCode.SHADOWED_BUILTIN
    }
    assert len(same_pos_msgs) == 2


# ---------------------------------------------------------------------------
# Malformed stub contracts and trusted stdlib exception sets
# ---------------------------------------------------------------------------

_EXT_CALLER_SRC = (
    "import ext\n"
    "from guarantees import returns\n\n"
    "@returns(type=int, ge=0)\n"
    "def f(x: int) -> int:\n"
    "    return ext.g(x)\n"
)


@pytest.mark.parametrize(
    ("stub_src", "outcome", "basis", "reason"),
    [
        (
            "@requires(42)\n@returns(type=int, ge=0)\n@no_raise\ndef g(x: int) -> int: ...\n",
            Outcome.INCONCLUSIVE,
            ProofBasis.GATEKEEPER_REJECTED,
            ReasonCode.INVALID_SPEC,
        ),
        (
            "@returns(type=int, ge=0)\n@no_raise\ndef g(x: int) -> int: ...\n",
            Outcome.VERIFIED,
            ProofBasis.DEDUCTIVE_SMT,
            None,
        ),
    ],
    ids=["malformed_requires_rejected", "well_formed_stub_trusted"],
)
def test_malformed_stub_contract_is_not_trusted_by_callers(
    tmp_path: Path,
    stub_src: str,
    outcome: Outcome,
    basis: ProofBasis,
    reason: ReasonCode | None,
) -> None:
    (tmp_path / "ext.guarantees.pyi").write_text(stub_src, encoding="utf-8")
    caller = tmp_path / "m.py"
    caller.write_text(_EXT_CALLER_SRC, encoding="utf-8")
    res = find_check(analyze_file(caller), "returns", function="f")
    assert res.outcome is outcome
    assert res.proof_basis is basis
    assert res.reason_code is reason


def test_malformed_stub_override_shadows_lower_precedence_stub(tmp_path: Path) -> None:
    assert StubRegistry.load().lookup("math.sqrt") is not None
    (tmp_path / "math.guarantees.pyi").write_text(
        "@requires(42)\n@pure\ndef sqrt(x: float) -> float: ...\n",
        encoding="utf-8",
    )
    reg = StubRegistry.load(sibling_dirs=(tmp_path,))
    assert reg.lookup("math.sqrt") is None
    reason = reg.invalid_reason("math.sqrt")
    assert reason is not None and "@requires" in reason


@pytest.mark.parametrize(
    ("allowed", "outcome", "reason", "expected_exc"),
    [
        (
            "re.PatternError, TypeError, ValueError, OverflowError, RecursionError",
            Outcome.INCONCLUSIVE,
            ReasonCode.UNHANDLED_RAISE,
            "IndexError",
        ),
        (
            "re.PatternError, TypeError, ValueError, IndexError, OverflowError, RecursionError",
            Outcome.VERIFIED,
            None,
            None,
        ),
    ],
    ids=["unknown_group_index_error_escapes", "all_declared_exceptions_allowed"],
)
def test_re_sub_stub_declares_unknown_group_index_error(
    allowed: str, outcome: Outcome, reason: ReasonCode | None, expected_exc: str | None
) -> None:
    src = (
        "import re\n"
        "from guarantees import no_raise\n\n"
        f"@no_raise(allowed=({allowed}))\n"
        "def f(s: str) -> str:\n"
        '    return re.sub("(a)", "b", s)\n'
    )
    res = find_check(analyze_source(src), "no_raise", function="f")
    assert res.outcome is outcome
    assert res.reason_code is reason
    assert res.counterexample is None
    if expected_exc is not None:
        assert any(f"`{expected_exc}`" in h.message for h in res.hints)


@pytest.mark.parametrize(
    ("canonical", "call_stmt", "base_allowed", "ret_type", "allowed_outcome", "allowed_reason"),
    [
        (
            "re.match",
            "return re.match(pat, s) is not None",
            "re.PatternError, TypeError, ValueError, RecursionError",
            "bool",
            Outcome.INCONCLUSIVE,
            ReasonCode.UNSUPPORTED_CONSTRUCT,
        ),
        (
            "re.search",
            "return re.search(pat, s) is not None",
            "re.PatternError, TypeError, ValueError, RecursionError",
            "bool",
            Outcome.INCONCLUSIVE,
            ReasonCode.UNSUPPORTED_CONSTRUCT,
        ),
        (
            "re.sub",
            'return re.sub(pat, "x", s)',
            "re.PatternError, TypeError, ValueError, IndexError, RecursionError",
            "str",
            Outcome.VERIFIED,
            None,
        ),
    ],
    ids=["re_match", "re_search", "re_sub"],
)
def test_re_stubs_declare_overflow_error_for_large_quantifiers(
    canonical: str,
    call_stmt: str,
    base_allowed: str,
    ret_type: str,
    allowed_outcome: Outcome,
    allowed_reason: ReasonCode | None,
) -> None:
    entry = StubRegistry.load().lookup(canonical)
    assert entry is not None
    no_raise_specs = entry.get(GuaranteeKind.NO_RAISE)
    assert any("OverflowError" in spec.allowed_exceptions for spec in no_raise_specs)

    src_missing = (
        "import re\n"
        "from guarantees import no_raise\n\n"
        f"@no_raise(allowed=({base_allowed}))\n"
        f"def f(pat: str, s: str) -> {ret_type}:\n"
        f"    {call_stmt}\n"
    )
    unproven = find_check(analyze_source(src_missing), "no_raise", function="f")
    assert unproven.outcome is Outcome.INCONCLUSIVE
    assert unproven.reason_code is ReasonCode.UNHANDLED_RAISE
    assert unproven.counterexample is None
    assert any("`OverflowError`" in h.message for h in unproven.hints)

    src_allowed = (
        "import re\n"
        "from guarantees import no_raise\n\n"
        f"@no_raise(allowed=({base_allowed}, OverflowError))\n"
        f"def f(pat: str, s: str) -> {ret_type}:\n"
        f"    {call_stmt}\n"
    )
    with_allowed = find_check(analyze_source(src_allowed), "no_raise", function="f")
    assert with_allowed.outcome is allowed_outcome
    assert with_allowed.reason_code is allowed_reason


@pytest.mark.parametrize(
    ("canonical", "call_stmt", "base_allowed", "ret_type", "allowed_outcome", "allowed_reason"),
    [
        (
            "re.match",
            "return re.match(pat, s) is not None",
            "re.PatternError, TypeError, ValueError, OverflowError",
            "bool",
            Outcome.INCONCLUSIVE,
            ReasonCode.UNSUPPORTED_CONSTRUCT,
        ),
        (
            "re.search",
            "return re.search(pat, s) is not None",
            "re.PatternError, TypeError, ValueError, OverflowError",
            "bool",
            Outcome.INCONCLUSIVE,
            ReasonCode.UNSUPPORTED_CONSTRUCT,
        ),
        (
            "re.sub",
            'return re.sub(pat, "x", s)',
            "re.PatternError, TypeError, ValueError, IndexError, OverflowError",
            "str",
            Outcome.VERIFIED,
            None,
        ),
    ],
    ids=["re_match", "re_search", "re_sub"],
)
def test_re_stubs_declare_recursion_error_for_nested_patterns(
    canonical: str,
    call_stmt: str,
    base_allowed: str,
    ret_type: str,
    allowed_outcome: Outcome,
    allowed_reason: ReasonCode | None,
) -> None:
    entry = StubRegistry.load().lookup(canonical)
    assert entry is not None
    no_raise_specs = entry.get(GuaranteeKind.NO_RAISE)
    assert any("RecursionError" in spec.allowed_exceptions for spec in no_raise_specs)

    src_missing = (
        "import re\n"
        "from guarantees import no_raise\n\n"
        f"@no_raise(allowed=({base_allowed}))\n"
        f"def f(pat: str, s: str) -> {ret_type}:\n"
        f"    {call_stmt}\n"
    )
    unproven = find_check(analyze_source(src_missing), "no_raise", function="f")
    assert unproven.outcome is Outcome.INCONCLUSIVE
    assert unproven.reason_code is ReasonCode.UNHANDLED_RAISE
    assert unproven.counterexample is None
    assert any("`RecursionError`" in h.message for h in unproven.hints)

    src_allowed = (
        "import re\n"
        "from guarantees import no_raise\n\n"
        f"@no_raise(allowed=({base_allowed}, RecursionError))\n"
        f"def f(pat: str, s: str) -> {ret_type}:\n"
        f"    {call_stmt}\n"
    )
    with_allowed = find_check(analyze_source(src_allowed), "no_raise", function="f")
    assert with_allowed.outcome is allowed_outcome
    assert with_allowed.reason_code is allowed_reason


@pytest.mark.parametrize(
    ("allowed", "expected_outcome", "expected_exc"),
    [
        (
            "EOFError, OSError, UnicodeDecodeError, RuntimeError, KeyboardInterrupt",
            Outcome.INCONCLUSIVE,
            "UnicodeEncodeError",
        ),
        (
            "EOFError, OSError, UnicodeDecodeError, UnicodeEncodeError, RuntimeError, KeyboardInterrupt",
            Outcome.INCONCLUSIVE,
            "ValueError",
        ),
        (
            "EOFError, OSError, UnicodeDecodeError, UnicodeEncodeError, ValueError, RuntimeError, KeyboardInterrupt",
            Outcome.VERIFIED,
            None,
        ),
    ],
    ids=["missing_unicode_encode_error", "missing_value_error", "all_input_exceptions_allowed"],
)
def test_input_stub_declares_unicode_encode_error_and_value_error(
    allowed: str, expected_outcome: Outcome, expected_exc: str | None
) -> None:
    src = (
        "from guarantees import no_raise\n\n"
        f"@no_raise(allowed=({allowed}))\n"
        "def f(prompt: str) -> str:\n"
        "    return input(prompt)\n"
    )
    res = find_check(analyze_source(src), "no_raise", function="f")
    assert res.outcome is expected_outcome
    assert res.counterexample is None
    if expected_exc is not None:
        assert res.reason_code is ReasonCode.UNHANDLED_RAISE
        assert any(f"`{expected_exc}`" in h.message for h in res.hints)
    else:
        assert res.reason_code is None


@pytest.mark.parametrize(
    "raw_bytes",
    [
        b"def sqrt(x: float -> float: ...\n",
        b"\xff\xfe\x00invalid utf-8 stub",
    ],
    ids=["syntax_error", "invalid_utf8"],
)
def test_invalid_cli_stub_file_blocks_lower_precedence_fallback(
    tmp_path: Path, raw_bytes: bytes
) -> None:
    bad_stub = tmp_path / "math.guarantees.pyi"
    bad_stub.write_bytes(raw_bytes)

    reg = StubRegistry.load(cli_dirs=(tmp_path,))
    assert reg.lookup("math.sqrt") is None
    reason = reg.invalid_reason("math.sqrt")
    assert reason is not None and "math.guarantees.pyi" in reason

    src = """
import math
from guarantees import pure

@pure
def f(x: float) -> float:
    return math.sqrt(x)
"""
    cfg = AnalyzerConfig(stub_paths=(tmp_path,))
    res = find_check(analyze_source(src, config=cfg), "pure", function="f")
    assert res.outcome is Outcome.INCONCLUSIVE
    assert res.proof_basis is ProofBasis.GATEKEEPER_REJECTED
    assert res.reason_code is ReasonCode.INVALID_SPEC


def test_invalid_builtins_and_container_stub_files_block_scoped_namespaces(
    tmp_path: Path,
) -> None:
    builtins_dir = tmp_path / "builtins_bad"
    builtins_dir.mkdir()
    (builtins_dir / "builtins.guarantees.pyi").write_text(
        "def len(x -> int: ...\n", encoding="utf-8"
    )
    reg_b = StubRegistry.load(cli_dirs=(builtins_dir,))
    assert reg_b.lookup("builtins.len") is None
    assert reg_b.invalid_reason("builtins.len") is not None
    assert reg_b.lookup("list.append") is None
    assert reg_b.invalid_reason("list.append") is not None
    assert reg_b.lookup("builtins.list.append") is None
    assert reg_b.invalid_reason("builtins.list.append") is not None

    list_dir = tmp_path / "list_bad"
    list_dir.mkdir()
    (list_dir / "list.guarantees.pyi").write_text(
        "def append(self, x -> None: ...\n", encoding="utf-8"
    )
    reg_l = StubRegistry.load(cli_dirs=(list_dir,))
    assert reg_l.lookup("list.append") is None
    assert reg_l.invalid_reason("list.append") is not None
    assert reg_l.lookup("builtins.list.append") is None
    assert reg_l.invalid_reason("builtins.list.append") is not None
    assert reg_l.lookup("builtins.len") is not None
    assert reg_l.invalid_reason("builtins.len") is None


def test_invalid_lower_precedence_stub_file_preserves_valid_higher_precedence_entry(
    tmp_path: Path,
) -> None:
    cli_dir = tmp_path / "cli"
    sib_dir = tmp_path / "sibling"
    cli_dir.mkdir()
    sib_dir.mkdir()
    (cli_dir / "math.guarantees.pyi").write_text(
        "from guarantees import pure\n@pure\ndef sqrt(x: float) -> float: ...\n",
        encoding="utf-8",
    )
    (sib_dir / "math.guarantees.pyi").write_text(
        "def floor(x: float -> int: ...\n", encoding="utf-8"
    )

    reg = StubRegistry.load(cli_dirs=(cli_dir,), sibling_dirs=(sib_dir,))
    sqrt_entry = reg.lookup("math.sqrt")
    assert sqrt_entry is not None
    assert sqrt_entry.precedence_tier == "cli"
    assert reg.invalid_reason("math.sqrt") is None

    assert reg.lookup("math.floor") is None
    assert reg.invalid_reason("math.floor") is not None


@pytest.mark.parametrize(
    "src",
    [
        """
from guarantees import no_raise
int = str

@no_raise
def f(x: 'int') -> 'int':
    return x + 1
""",
        """
from guarantees import no_raise
int = str

@no_raise
def f(xs: list['int']) -> int:
    return len(xs)
""",
        """
from guarantees import no_raise
int = str

@no_raise
def f(xs: 'list[int]') -> int:
    return len(xs)
""",
        """
from guarantees import no_raise
int = str

@no_raise
def f(x: float) -> float:
    y: 'int' = 'a'
    return x + (0.0 if y else 1.0)
""",
        """
from guarantees import returns
int = str

@returns(type='int')
def f(x: float) -> float:
    return x
""",
    ],
    ids=[
        "param_and_return_forward_ref",
        "generic_arg_forward_ref",
        "whole_generic_forward_ref",
        "local_annassign_forward_ref",
        "returns_decorator_forward_ref",
    ],
)
def test_string_forward_ref_annotation_respects_builtin_shadowing(src: str) -> None:
    rep = analyze_source(src)
    res = rep.results[0]
    assert res.outcome is Outcome.INCONCLUSIVE
    assert res.proof_basis is ProofBasis.GATEKEEPER_REJECTED
    assert res.reason_code is ReasonCode.SHADOWED_BUILTIN


@pytest.mark.parametrize(
    "ann_literal",
    [
        "\"eval('int')\"",
        "'int.__class__'",
    ],
    ids=["dynamic_eval_in_forward_ref", "reflection_dunder_in_forward_ref"],
)
def test_string_forward_ref_rejects_dynamic_and_reflection_constructs(
    ann_literal: str,
) -> None:
    src = f"""
from guarantees import no_raise

@no_raise
def f(x: {ann_literal}) -> int:
    return 1
"""
    res = find_check(analyze_source(src), "no_raise", function="f")
    assert res.outcome is Outcome.INCONCLUSIVE
    assert res.proof_basis is ProofBasis.GATEKEEPER_REJECTED


def test_string_forward_ref_positive_controls_and_literal_annotated_strings() -> None:
    from guarantees.analyzer.static_types import IntType, UnknownType, parse_type_annotation

    clean_src = """
from guarantees import no_raise

@no_raise
def f(x: 'int') -> 'int':
    return x + 1
"""
    assert find_check(analyze_source(clean_src), "no_raise", function="f").outcome is Outcome.VERIFIED

    literal_src = """
from typing import Annotated, Literal
from guarantees import no_raise
len = 99

@no_raise
def f(mode: Literal['len'], x: Annotated[int, 'len']) -> int:
    return x + (1 if mode == 'len' else 0)
"""
    lit_res = find_check(analyze_source(literal_src), "no_raise", function="f")
    assert lit_res.reason_code is not ReasonCode.SHADOWED_BUILTIN

    shadow_mod = parse_source("int = str\ndef f(x: 'int') -> 'int':\n    return x\n")
    assert shadow_mod.scope is not None
    parsed_shadow = parse_type_annotation(
        ast.Constant("int"), scope=shadow_mod.scope, scope_id=shadow_mod.scope.module_scope_id
    )
    assert isinstance(parsed_shadow, UnknownType)

    plain_mod = parse_source("def f(x: 'int') -> 'int':\n    return x\n")
    assert plain_mod.scope is not None
    parsed_plain = parse_type_annotation(
        ast.Constant("int"), scope=plain_mod.scope, scope_id=plain_mod.scope.module_scope_id
    )
    assert isinstance(parsed_plain, IntType)


def test_analyzer_pipeline_succeeds_without_ast_type_alias_node(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from guarantees.analyzer import lowering, scope
    from guarantees.analyzer.backends import complexity, memory, termination

    for mod in (scope, lowering, complexity, memory, termination):
        monkeypatch.setattr(mod, "_TYPE_ALIAS_NODE", None)
    monkeypatch.setattr(complexity, "_TYPE_ALIAS_NODES", ())

    src = """
from guarantees import complexity, max_memory, no_raise, terminates, O

@no_raise
@terminates
@complexity(O("1"))
@max_memory(bytes=512)
def f(x: int) -> int:
    return x + 1
"""
    rep = analyze_source(src)
    assert all(r.outcome is Outcome.VERIFIED for r in rep.results)


def test_aliased_typing_imports_resolve_by_canonical_symbol() -> None:
    from guarantees.analyzer.static_types import (
        INT_T,
        STR_T,
        ListType,
        MappingType,
        OptionalType,
        annotation_scope_id,
        parse_type_annotation,
    )

    # `Optional as List`: `List[int]` is `int | None`, so `len(x)` raises TypeError.
    src_optional_as_list = """
from typing import Optional as List
from guarantees import no_raise

@no_raise
def f(x: List[int]) -> int:
    return len(x)
"""
    mod = parse_source(src_optional_as_list)
    fn = mod.functions[0]
    parsed_param = parse_type_annotation(
        fn.node.args.args[0].annotation,
        scope=mod.scope,
        scope_id=annotation_scope_id(fn.node, mod.scope),
    )
    assert parsed_param == OptionalType(INT_T)
    res = find_check(analyze_source(src_optional_as_list), "no_raise", function="f")
    assert res.outcome is Outcome.REFUTED

    # Positive aliases resolve to their canonical generic representations.
    alias_src = """
from typing import List as MyList
from collections.abc import Mapping as Sequence

def g(xs: MyList[int], m: Sequence[str, int]) -> int:
    return len(xs) + len(m)
"""
    amod = parse_source(alias_src)
    afn = amod.functions[0]
    asid = annotation_scope_id(afn.node, amod.scope)
    assert parse_type_annotation(
        afn.node.args.args[0].annotation, scope=amod.scope, scope_id=asid
    ) == ListType(INT_T)
    assert parse_type_annotation(
        afn.node.args.args[1].annotation, scope=amod.scope, scope_id=asid
    ) == MappingType(STR_T, INT_T)

    # `Optional as Literal` must NOT bypass string forward-ref shadowing checks.
    spoofed_literal = """
from typing import Optional as Literal
from guarantees import no_raise
int = str

@no_raise
def f(x: Literal['int']) -> int:
    return 1
"""
    spoof_res = find_check(analyze_source(spoofed_literal), "no_raise", function="f")
    assert spoof_res.outcome is Outcome.INCONCLUSIVE
    assert spoof_res.reason_code is ReasonCode.SHADOWED_BUILTIN

    # True `Literal as Lit` still skips literal string values.
    aliased_literal = """
from typing import Literal as Lit
from guarantees import no_raise
len = 99

@no_raise
def f(mode: Lit['len']) -> int:
    return 1 if mode == 'len' else 0
"""
    assert (
        find_check(analyze_source(aliased_literal), "no_raise", function="f").reason_code
        is not ReasonCode.SHADOWED_BUILTIN
    )


def test_top_type_distinguished_from_shadowed_and_unresolved_any() -> None:
    from guarantees.analyzer.static_types import (
        ANY_T,
        INT_T,
        OBJECT_T,
        ListType,
        TopType,
        UnknownType,
        parse_type_annotation,
        strict_types_compatible,
    )

    assert strict_types_compatible(INT_T, ANY_T) is True
    assert strict_types_compatible(INT_T, OBJECT_T) is True
    assert strict_types_compatible(INT_T, UnknownType("Any")) is None
    assert strict_types_compatible(INT_T, UnknownType("object")) is None
    assert strict_types_compatible(INT_T, UnknownType()) is None
    assert strict_types_compatible(ListType(INT_T), ListType(ANY_T)) is True
    assert strict_types_compatible(ListType(INT_T), ListType(UnknownType("Any"))) is None

    for bad_src in (
        """
from guarantees import returns

class Any:
    pass

@returns(type=Any)
def f() -> int:
    return 1
""",
        """
from guarantees import returns

@returns(type=Any)
def f() -> int:
    return 1
""",
        """
from guarantees import returns

class Any:
    pass

@returns(type=list[Any])
def f() -> list[int]:
    return [1]
""",
    ):
        res = find_check(analyze_source(bad_src), "returns", function="f")
        assert res.outcome is Outcome.INCONCLUSIVE

    for ok_src in (
        """
from typing import Any
from guarantees import returns

@returns(type=Any)
def f() -> int:
    return 1
""",
        """
from typing import Any as Anything
from guarantees import returns

@returns(type=Anything)
def f() -> int:
    return 1
""",
        """
import typing as t
from guarantees import returns

@returns(type=t.Any)
def f() -> int:
    return 1
""",
        """
from guarantees import returns

@returns(type=object)
def f() -> int:
    return 1
""",
        """
from guarantees import returns

@returns(type=list)
def f() -> list[int]:
    return [1, 2]
""",
    ):
        res = find_check(analyze_source(ok_src), "returns", function="f")
        assert res.outcome is Outcome.VERIFIED

    local_any_mod = parse_source("class Any:\n    pass\n")
    assert local_any_mod.scope is not None
    assert isinstance(
        parse_type_annotation(
            ast.Name(id="Any", ctx=ast.Load()),
            scope=local_any_mod.scope,
            scope_id=local_any_mod.scope.module_scope_id,
        ),
        UnknownType,
    )
    typing_any_mod = parse_source("from typing import Any\n")
    assert typing_any_mod.scope is not None
    assert isinstance(
        parse_type_annotation(
            ast.Name(id="Any", ctx=ast.Load()),
            scope=typing_any_mod.scope,
            scope_id=typing_any_mod.scope.module_scope_id,
        ),
        TopType,
    )


def test_parse_type_annotation_forwards_scope_to_shape_extraction() -> None:
    from guarantees.analyzer.static_types import (
        ANY_T,
        TensorType,
        annotation_scope_id,
        parse_type_annotation,
    )

    shadowed_src = """
from typing import Annotated, Any

class Shape:
    def __init__(self, *dims: int) -> None:
        self.dims = dims

def f(x: Annotated[Any, Shape(2, 3)]) -> int:
    return 0
"""
    smod = parse_source(shadowed_src)
    sfn = next(fn for fn in smod.functions if fn.qualname == "f")
    parsed_shadow = parse_type_annotation(
        sfn.node.args.args[0].annotation,
        scope=smod.scope,
        scope_id=annotation_scope_id(sfn.node, smod.scope),
    )
    assert not isinstance(parsed_shadow, TensorType)
    assert parsed_shadow == ANY_T

    aliased_src = """
from typing import Annotated as Ann, Any
from guarantees import Shape as S, preserves_shape

@preserves_shape
def f(x: Ann[Any, S(2, 3)], y: 'Ann[Any, S(2, 3)]') -> Ann[Any, S(2, 3)]:
    return x
"""
    amod = parse_source(aliased_src)
    afn = amod.functions[0]
    asid = annotation_scope_id(afn.node, amod.scope)
    px = parse_type_annotation(afn.node.args.args[0].annotation, scope=amod.scope, scope_id=asid)
    py = parse_type_annotation(afn.node.args.args[1].annotation, scope=amod.scope, scope_id=asid)
    assert isinstance(px, TensorType) and px.dims == (2, 3)
    assert isinstance(py, TensorType) and py.dims == (2, 3)
    assert find_check(analyze_source(aliased_src), "preserves_shape", function="f").outcome is Outcome.VERIFIED

    shadowed_check_src = """
from typing import Annotated, Any
from guarantees import preserves_shape

class Shape:
    def __init__(self, *dims: int) -> None:
        self.dims = dims

@preserves_shape
def f(x: Annotated[Any, Shape(2, 3)]) -> Annotated[Any, Shape(2, 3)]:
    return x
"""
    assert (
        find_check(analyze_source(shadowed_check_src), "preserves_shape", function="f").outcome
        is Outcome.INCONCLUSIVE
    )


@pytest.mark.parametrize(
    ("call_expr", "expected_outcome", "expected_exc"),
    [
        ("sys.exit()", Outcome.VERIFIED, None),
        ("sys.exit(0)", Outcome.VERIFIED, None),
        ('sys.exit("boom")', Outcome.VERIFIED, None),
        ("sys.exit(code=0)", Outcome.INCONCLUSIVE, None),
        ("sys.exit(status=0)", Outcome.INCONCLUSIVE, None),
    ],
    ids=[
        "zero_args",
        "positional_int",
        "positional_str",
        "keyword_code_inconclusive",
        "keyword_status_inconclusive",
    ],
)
def test_sys_exit_stub_is_positional_only_with_optional_default(
    call_expr: str, expected_outcome: Outcome, expected_exc: str | None
) -> None:
    src = f"""
import sys
from guarantees import no_raise

@no_raise(allowed=(SystemExit,))
def f() -> None:
    {call_expr}
"""
    res = find_check(analyze_source(src), "no_raise", function="f")
    assert res.outcome is expected_outcome
    if expected_exc is not None:
        assert res.counterexample is not None
        assert res.counterexample.exception_type == expected_exc
    if expected_outcome is Outcome.INCONCLUSIVE:
        assert res.reason_code is ReasonCode.UNSUPPORTED_CONSTRUCT
        assert res.counterexample is None


@pytest.mark.parametrize(
    "canonical",
    [
        "builtins.str",
        "builtins.tuple",
        "builtins.set",
        "builtins.frozenset",
        "builtins.list",
        "builtins.dict",
        "builtins.int",
        "builtins.float",
        "builtins.bool",
    ],
    ids=["str", "tuple", "set", "frozenset", "list", "dict", "int", "float", "bool"],
)
def test_zero_arg_builtin_constructor_stubs_bind_without_missing_arg_error(
    canonical: str,
) -> None:
    from guarantees.analyzer.backends._smt_calls import bind_sym_args
    from guarantees.analyzer.backends.smt_expr import EncodeContext, require_z3

    z3 = require_z3()
    reg = StubRegistry.load()
    entry = reg.lookup(canonical)
    assert entry is not None

    caller_mod = parse_source("def caller() -> None:\n    pass\n")
    call_node = ast.parse(f"{canonical.split('.')[-1]}()", mode="eval").body
    assert isinstance(call_node, ast.Call)
    ctx = EncodeContext(
        filename="<test>",
        module=caller_mod,
        stubs=reg,
        caller=caller_mod.functions[0],
    )
    bound = bind_sym_args(
        entry.function,
        [],
        {},
        call_node,
        ctx,
        z3.BoolVal(True),
        ("caller",),
        record_checks=True,
        env={},
    )
    assert bound is not None
    assert ctx.obligations == []


def test_bundled_stubs_load_without_diagnostics_and_special_builtin_rejects_posonly_kwargs() -> None:
    reg = StubRegistry.load()
    assert reg.diagnostics == ()

    # `math.sqrt` is a hand-modeled builtin whose keyword rejection matches CPython exactly,
    # so `math.sqrt(x=4.0)` is a definite TypeError (unlike approximate stub signatures).
    src = """
import math
from guarantees import no_raise

@no_raise(allowed=(ValueError, OverflowError))
def f() -> float:
    return math.sqrt(x=4.0)
"""
    res = find_check(analyze_source(src), "no_raise", function="f")
    assert res.outcome is Outcome.REFUTED
    assert res.counterexample is not None
    assert res.counterexample.exception_type == "TypeError"


@pytest.mark.parametrize(
    ("canonical", "call_src", "expect_bound"),
    [
        ("builtins.pow", "pow(2, 3)", True),
        ("builtins.pow", "pow(2, 3, 5)", True),
        ("builtins.pow", "pow(2, 3, None)", True),
        ("builtins.pow", "pow(base=2, exp=3, mod=5)", True),
        ("builtins.pow", "pow(2)", False),
        ("builtins.pow", "pow(2, 3, 5, 7)", False),
        ("builtins.pow", "pow(2, 3, bad=1)", False),
        ("random.shuffle", "shuffle([1, 2])", True),
        ("random.shuffle", "shuffle(x=[1, 2])", True),
        ("random.shuffle", "shuffle(seq=[1, 2])", False),
        ("re.match", 'match("a", "A", flags=0)', True),
        ("re.search", 'search("a", "A", flags=0)', True),
        ("re.sub", 'sub("a", "b", "aa", count=1, flags=0)', True),
        ("os.getenv", 'getenv("K", "default")', True),
        ("builtins.round", "round(number=3.5, ndigits=1)", True),
        ("builtins.range", "range(3)", True),
        ("builtins.range", "range(1, 3)", True),
        ("builtins.range", "range(0, 10, 2)", True),
        ("builtins.range", "range(0, 10, 2, 1)", False),
        ("json.dumps", "dumps([1], indent=2, allow_nan=False, sort_keys=True)", True),
        ("json.loads", 'loads("[]", strict=False)', True),
        ("json.loads", 'loads("[]", bogus=1)', False),
    ],
    ids=[
        "pow_two_pos",
        "pow_three_pos_mod",
        "pow_mod_none",
        "pow_all_keywords",
        "pow_missing_exp",
        "pow_too_many_args",
        "pow_unexpected_kw",
        "shuffle_pos",
        "shuffle_kw_x",
        "shuffle_kw_seq_rejected",
        "re_match_flags_kw",
        "re_search_flags_kw",
        "re_sub_count_flags_kw",
        "os_getenv_default",
        "round_keywords",
        "range_one_arg",
        "range_two_arg",
        "range_three_arg",
        "range_four_arg_rejected",
        "json_dumps_keyword_options",
        "json_loads_strict",
        "json_loads_unknown_kw_rejected",
    ],
)
def test_stdlib_stub_argument_binding_matches_cpython_signatures(
    canonical: str, call_src: str, expect_bound: bool
) -> None:
    from guarantees.analyzer.backends._smt_calls import ArityMismatchPolicy, bind_sym_args
    from guarantees.analyzer.backends.smt_expr import EncodeContext, encode_expr, require_z3

    z3 = require_z3()
    reg = StubRegistry.load()
    entry = reg.lookup(canonical)
    assert entry is not None

    caller_mod = parse_source("def caller() -> None:\n    pass\n")
    call_node = ast.parse(call_src, mode="eval").body
    assert isinstance(call_node, ast.Call)
    ctx = EncodeContext(
        filename="<test>",
        module=caller_mod,
        stubs=reg,
        caller=caller_mod.functions[0],
    )
    pc = z3.BoolVal(True)
    pos_svs = [encode_expr(a, {}, ctx, pc, record_checks=False) for a in call_node.args]
    kw_svs = {
        kw.arg: encode_expr(kw.value, {}, ctx, pc, record_checks=False)
        for kw in call_node.keywords
        if kw.arg is not None
    }
    assert all(sv is not None for sv in pos_svs)
    assert all(sv is not None for sv in kw_svs.values())

    bound = bind_sym_args(
        entry.function,
        [sv for sv in pos_svs if sv is not None],
        {k: sv for k, sv in kw_svs.items() if sv is not None},
        call_node,
        ctx,
        pc,
        ("caller",),
        record_checks=True,
        env={},
        arity_mismatch=ArityMismatchPolicy.UNSUPPORTED,
    )
    assert ctx.obligations == []
    if expect_bound:
        assert bound is not None
        assert not ctx.unsupported
    else:
        assert bound is None
        assert any(code is ReasonCode.UNSUPPORTED_CONSTRUCT for code, *_ in ctx.unsupported)


def test_pow_three_arg_call_reaches_contract_instead_of_unconditional_type_error() -> None:
    # A valid 3-arg call reaches pow's exception contract; an unbindable 4-arg call is
    # reported as INCONCLUSIVE rather than as an unconditional TypeError.
    three_arg_src = """
from guarantees import no_raise

@no_raise(allowed=(TypeError,))
def f() -> None:
    pow(2, 3, 5)
"""
    three_arg = find_check(analyze_source(three_arg_src), "no_raise", function="f")
    assert three_arg.outcome is Outcome.INCONCLUSIVE
    assert three_arg.reason_code is ReasonCode.UNHANDLED_RAISE
    assert three_arg.counterexample is None
    assert any(
        any(f"`{exc}`" in h.message for exc in ("ZeroDivisionError", "OverflowError", "ValueError"))
        for h in three_arg.hints
    )

    four_arg_src = """
from guarantees import no_raise

@no_raise(allowed=(TypeError,))
def f() -> None:
    pow(2, 3, 5, 7)
"""
    four_arg = find_check(analyze_source(four_arg_src), "no_raise", function="f")
    assert four_arg.outcome is Outcome.INCONCLUSIVE
    assert four_arg.reason_code is ReasonCode.UNSUPPORTED_CONSTRUCT

    all_allowed_src = """
from guarantees import no_raise

@no_raise(allowed=(ZeroDivisionError, OverflowError, ValueError, TypeError))
def f() -> None:
    pow(2, 3, 5)
"""
    all_allowed = find_check(analyze_source(all_allowed_src), "no_raise", function="f")
    assert all_allowed.outcome is Outcome.INCONCLUSIVE
    assert all_allowed.reason_code is ReasonCode.UNSUPPORTED_CONSTRUCT


@pytest.mark.parametrize(
    ("allowed", "expected_outcome", "expected_exc"),
    [
        ("TypeError,", Outcome.INCONCLUSIVE, "ValueError"),
        ("TypeError, ValueError", Outcome.VERIFIED, None),
    ],
    ids=["missing_value_error_inconclusive", "value_error_allowed_verified"],
)
def test_html_unescape_stub_declares_value_error_for_int_digit_limit(
    allowed: str, expected_outcome: Outcome, expected_exc: str | None
) -> None:
    src = f"""
import html
from guarantees import no_raise

@no_raise(allowed=({allowed}))
def f(s: str) -> str:
    return html.unescape(s)
"""
    res = find_check(analyze_source(src), "no_raise", function="f")
    assert res.outcome is expected_outcome
    assert res.counterexample is None
    if expected_exc is not None:
        assert res.reason_code is ReasonCode.UNHANDLED_RAISE
        assert any(f"`{expected_exc}`" in h.message for h in res.hints)


@pytest.mark.parametrize(
    ("canonical", "call_stmt", "base_allowed", "ret_type", "allowed_outcome", "allowed_reason"),
    [
        (
            "re.match",
            "return re.match(pat, s) is not None",
            "re.PatternError, TypeError, OverflowError, RecursionError",
            "bool",
            Outcome.INCONCLUSIVE,
            ReasonCode.UNSUPPORTED_CONSTRUCT,
        ),
        (
            "re.search",
            "return re.search(pat, s) is not None",
            "re.PatternError, TypeError, OverflowError, RecursionError",
            "bool",
            Outcome.INCONCLUSIVE,
            ReasonCode.UNSUPPORTED_CONSTRUCT,
        ),
        (
            "re.sub",
            'return re.sub(pat, "x", s)',
            "re.PatternError, TypeError, IndexError, OverflowError, RecursionError",
            "str",
            Outcome.VERIFIED,
            None,
        ),
    ],
    ids=["re_match", "re_search", "re_sub"],
)
def test_re_stubs_declare_value_error_for_int_digit_limit(
    canonical: str,
    call_stmt: str,
    base_allowed: str,
    ret_type: str,
    allowed_outcome: Outcome,
    allowed_reason: ReasonCode | None,
) -> None:
    entry = StubRegistry.load().lookup(canonical)
    assert entry is not None
    assert any("ValueError" in spec.allowed_exceptions for spec in entry.get(GuaranteeKind.NO_RAISE))

    src_missing = (
        "import re\n"
        "from guarantees import no_raise\n\n"
        f"@no_raise(allowed=({base_allowed}))\n"
        f"def f(pat: str, s: str) -> {ret_type}:\n"
        f"    {call_stmt}\n"
    )
    unproven = find_check(analyze_source(src_missing), "no_raise", function="f")
    assert unproven.outcome is Outcome.INCONCLUSIVE
    assert unproven.reason_code is ReasonCode.UNHANDLED_RAISE
    assert unproven.counterexample is None
    assert any("`ValueError`" in h.message for h in unproven.hints)

    src_allowed = (
        "import re\n"
        "from guarantees import no_raise\n\n"
        f"@no_raise(allowed=({base_allowed}, ValueError))\n"
        f"def f(pat: str, s: str) -> {ret_type}:\n"
        f"    {call_stmt}\n"
    )
    with_allowed = find_check(analyze_source(src_allowed), "no_raise", function="f")
    assert with_allowed.outcome is allowed_outcome
    assert with_allowed.reason_code is allowed_reason


def _no_raise_src(imports: str, allowed: str, body: str) -> str:
    return f"{imports}from guarantees import no_raise\n\n@no_raise(allowed=({allowed}))\n{body}"


@pytest.mark.parametrize(
    ("imports", "allowed", "body", "expected_outcome", "expected_reason", "expected_exc"),
    [
        (
            "",
            "TypeError,",
            "def f(x: int) -> int:\n    r = range(1, 3)\n    return 1 // x\n",
            Outcome.INCONCLUSIVE,
            ReasonCode.UNHANDLED_RAISE,
            "ValueError",
        ),
        (
            "",
            "TypeError,",
            "def f(x: int) -> int:\n    r = range(0, 10, 2)\n    return 1 // x\n",
            Outcome.INCONCLUSIVE,
            ReasonCode.UNHANDLED_RAISE,
            "ValueError",
        ),
        (
            "",
            "TypeError, OSError, UnicodeEncodeError, ValueError",
            "def f(x: int) -> int:\n    print(1, 2)\n    return 1 // x\n",
            Outcome.INCONCLUSIVE,
            ReasonCode.STAR_ARGS,
            None,
        ),
        (
            "import json\n",
            "TypeError,",
            "def f(v: float) -> str:\n    return json.dumps(v, allow_nan=False)\n",
            Outcome.INCONCLUSIVE,
            ReasonCode.UNHANDLED_RAISE,
            "ValueError",
        ),
        (
            "import json\n",
            "TypeError, ValueError, RecursionError",
            "def f() -> str:\n    return json.dumps([1], indent=2, sort_keys=True)\n",
            Outcome.VERIFIED,
            None,
            None,
        ),
        (
            "import json\n",
            "TypeError, ValueError, RecursionError",
            "def f() -> str:\n    return json.dumps([1], default=repr)\n",
            Outcome.INCONCLUSIVE,
            ReasonCode.UNSUPPORTED_CONSTRUCT,
            None,
        ),
        (
            "import json\n",
            "TypeError,",
            "def f(s: str) -> object:\n    return json.loads(s, strict=False)\n",
            Outcome.INCONCLUSIVE,
            ReasonCode.UNHANDLED_RAISE,
            "ValueError",
        ),
        (
            "import json\n",
            "TypeError, ValueError, RecursionError",
            "def f(s: str) -> object:\n    return json.loads(s, object_hook=dict)\n",
            Outcome.INCONCLUSIVE,
            ReasonCode.UNSUPPORTED_CONSTRUCT,
            None,
        ),
        (
            "import json\n",
            "TypeError, ValueError, RecursionError",
            "def f(s: str) -> object:\n    return json.loads(s, bogus=1)\n",
            Outcome.INCONCLUSIVE,
            ReasonCode.UNSUPPORTED_CONSTRUCT,
            None,
        ),
    ],
    ids=[
        "range_two_arg_reaches_contract",
        "range_three_arg_reaches_contract",
        "print_variadic_fails_closed",
        "json_dumps_allow_nan_false_value_error",
        "json_dumps_supported_keywords_verified",
        "json_dumps_default_callback_inconclusive",
        "json_loads_strict_kw_value_error",
        "json_loads_object_hook_callback_inconclusive",
        "json_loads_unknown_kw_inconclusive",
    ],
)
def test_stub_calls_do_not_collapse_valid_forms_into_unconditional_type_error(
    imports: str,
    allowed: str,
    body: str,
    expected_outcome: Outcome,
    expected_reason: ReasonCode | None,
    expected_exc: str | None,
) -> None:
    res = find_check(analyze_source(_no_raise_src(imports, allowed, body)), "no_raise", function="f")
    assert res.outcome is expected_outcome
    assert res.reason_code is expected_reason
    assert res.counterexample is None
    if expected_exc is not None:
        assert any(f"`{expected_exc}`" in h.message for h in res.hints)


def test_workspace_function_arity_mismatch_still_raises_type_error() -> None:
    src = _no_raise_src(
        "",
        "ZeroDivisionError,",
        "def f() -> int:\n    return g(1, 2)\n\n"
        "@no_raise\ndef g(a: int) -> int:\n    return a\n",
    )
    res = find_check(analyze_source(src), "no_raise", function="f")
    assert res.outcome is Outcome.REFUTED
    assert res.counterexample is not None
    assert res.counterexample.exception_type == "TypeError"


@pytest.mark.parametrize(
    ("override_name", "override_src"),
    [
        (
            "builtins.list.guarantees.pyi",
            "@impure\n@no_io\n@terminates\n@no_raise(allowed=(MemoryError,))\n@complexity(O(\"n\"))\n"
            "def append(self, item: object, /) -> None: ...\n",
        ),
        (
            "list.guarantees.pyi",
            "@impure\n@no_io\n@terminates\n@no_raise(allowed=(MemoryError,))\n@complexity(O(\"n\"))\n"
            "def append(self, item: object, /) -> None: ...\n",
        ),
        (
            "builtins.guarantees.pyi",
            "class list:\n    @impure\n    @no_io\n    @terminates\n    @no_raise(allowed=(MemoryError,))\n"
            "    @complexity(O(\"n\"))\n    def append(self, item: object, /) -> None: ...\n",
        ),
    ],
    ids=["builtins_list_module", "list_module", "builtins_class_list"],
)
def test_cli_container_override_wins_for_every_alias_spelling(
    tmp_path: Path, override_name: str, override_src: str
) -> None:
    (tmp_path / override_name).write_text(override_src, encoding="utf-8")
    reg = StubRegistry.load(cli_dirs=(tmp_path,))
    short = reg.lookup("list.append")
    qualified = reg.lookup("builtins.list.append")
    assert short is not None and qualified is not None
    assert short is qualified
    assert short.precedence_tier == "cli"
    assert any("MemoryError" in g.allowed_exceptions for g in short.get(GuaranteeKind.NO_RAISE))


@pytest.mark.parametrize(
    "override_name",
    ["builtins.list.guarantees.pyi", "list.guarantees.pyi"],
    ids=["builtins_list_module", "list_module"],
)
def test_malformed_cli_container_override_blocks_every_alias_spelling(
    tmp_path: Path, override_name: str
) -> None:
    (tmp_path / override_name).write_text(
        "@requires(1)\ndef append(self, item: object, /) -> None: ...\n", encoding="utf-8"
    )
    reg = StubRegistry.load(cli_dirs=(tmp_path,))
    assert reg.lookup("list.append") is None
    assert reg.lookup("builtins.list.append") is None
    assert reg.invalid_reason("list.append") is not None
    assert reg.invalid_reason("builtins.list.append") is not None
