"""Regression tests for transitive gatekeeper propagation, alias resolution, stubs, lowering, and cross-module inspection."""

from __future__ import annotations

from pathlib import Path

import pytest

from guarantees.analyzer.callgraph import CallGraph
from guarantees.analyzer.config import AnalyzerConfig
from guarantees.analyzer.engine import _plan_analysis_targets, analyze_paths, analyze_source
from guarantees.analyzer.gatekeeper import check_verifiable_subset
from guarantees.analyzer.ir import MatchCaseInstr, PhiInstr
from guarantees.analyzer.lowering import lower_to_ssa
from guarantees.analyzer.parser import parse_file, parse_source
from guarantees.analyzer.results import Outcome, ProofBasis, ReasonCode
from guarantees.analyzer.stubs import StubRegistry, _registry_key
from tests.conftest import find_check


# ---------------------------------------------------------------------------
# 1. Transitive BFS expansion and gatekeeper_failures propagation
# ---------------------------------------------------------------------------


def test_transitive_gatekeeper_failure_downgrades_only_function_caller() -> None:
    src = """
from guarantees import no_raise, pure

def evil(fn):
    return fn

@evil
@no_raise
def leaf(x: int) -> int:
    return x + 1

@no_raise
def mid_two(x: int) -> int:
    return leaf(x)

@no_raise
def mid_one(x: int) -> int:
    return mid_two(x)

@pure
def entry(x: int) -> int:
    return mid_one(x)
"""
    mod = parse_source(src)
    cg = CallGraph.build([mod])
    plan = _plan_analysis_targets([mod], cg, AnalyzerConfig(only_functions=("entry",)))
    gk_names = {cg.functions[k][0].name for k in plan.gatekeeper_check_keys}
    assert {"mid_one", "mid_two", "leaf"}.issubset(gk_names)

    rep = analyze_source(src, config=AnalyzerConfig(only_functions=("entry",)))
    res = find_check(rep, "pure", function="entry")
    assert res.outcome is Outcome.INCONCLUSIVE
    assert res.proof_basis is ProofBasis.UNPROVEN_SUBSET
    assert res.reason_code is ReasonCode.UNVERIFIED_CALLEE_CONTRACT
    assert any("leaf" in h.message for h in res.hints)


def test_transitive_clean_orthogonal_chain_stays_verified() -> None:
    src = """
from guarantees import no_raise, pure

@no_raise
def leaf(x: int) -> int:
    return x + 1

@no_raise
def mid_two(x: int) -> int:
    return leaf(x)

@no_raise
def mid_one(x: int) -> int:
    return mid_two(x)

@pure
def entry(x: int) -> int:
    return mid_one(x)
"""
    rep = analyze_source(src, config=AnalyzerConfig(only_functions=("entry",)))
    res = find_check(rep, "pure", function="entry")
    assert res.outcome is Outcome.VERIFIED


def test_transitive_gatekeeper_failure_through_private_helper() -> None:
    src = """
from guarantees import no_raise, pure

def evil(fn):
    return fn

@evil
@no_raise
def leaf(x: int) -> int:
    return x + 1

def _bridge(x: int) -> int:
    return leaf(x)

@no_raise
def mid(x: int) -> int:
    return _bridge(x)

@pure
def entry(x: int) -> int:
    return mid(x)
"""
    rep = analyze_source(src, config=AnalyzerConfig(only_functions=("entry",)))
    res = find_check(rep, "pure", function="entry")
    assert res.outcome is Outcome.INCONCLUSIVE
    assert res.reason_code is ReasonCode.UNVERIFIED_CALLEE_CONTRACT
    assert any("leaf" in h.message for h in res.hints)


# ---------------------------------------------------------------------------
# 2. Aliased exception classes in @no_raise(allowed=...)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("header", "allowed_expr", "expected"),
    [
        ("", "(ValueError,)", ("ValueError",)),
        ("from builtins import ValueError as VE\n", "(VE,)", ("ValueError",)),
        ("from re import PatternError as RegexErr\n", "(RegexErr,)", ("re.PatternError",)),
        ("import json as j\n", "(j.JSONDecodeError,)", ("json.JSONDecodeError",)),
        ("class MyErr(Exception):\n    pass\n", "(MyErr,)", ("MyErr",)),
    ],
)
def test_no_raise_allowed_resolves_aliased_exception_names(
    header: str,
    allowed_expr: str,
    expected: tuple[str, ...],
) -> None:
    src = f"""{header}from guarantees import no_raise

@no_raise(allowed={allowed_expr})
def f(x: int) -> int:
    return x
"""
    mod = parse_source(src)
    fn = mod.functions_by_qualname["f"]
    assert not fn.diagnostics
    spec = fn.guarantees[0]
    assert spec.allowed_exceptions == expected


def test_no_raise_allowed_rejects_non_name_entry() -> None:
    src = """
from guarantees import no_raise

@no_raise(allowed=(123,))
def f(x: int) -> int:
    return x
"""
    mod = parse_source(src)
    fn = mod.functions_by_qualname["f"]
    assert any(d.code is ReasonCode.INVALID_SPEC for d in fn.diagnostics)


def test_no_raise_allowed_in_stub_preserves_literal_dotted_name() -> None:
    src = """
from re import PatternError as RegexErr
from guarantees import no_raise

@no_raise(allowed=(RegexErr,))
def f(x: int) -> int: ...
"""
    mod = parse_source(src, is_stub=True)
    fn = mod.functions_by_qualname["f"]
    assert not fn.diagnostics
    assert fn.guarantees[0].allowed_exceptions == ("RegexErr",)


# ---------------------------------------------------------------------------
# 3. StubRegistry normalization for frozenset and bytearray
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("short_name", "qualified_name"),
    [
        ("frozenset.union", "builtins.frozenset.union"),
        ("bytearray.clear", "builtins.bytearray.clear"),
    ],
)
def test_stub_registry_normalizes_frozenset_and_bytearray(
    tmp_path: Path,
    short_name: str,
    qualified_name: str,
) -> None:
    assert _registry_key(short_name) == qualified_name
    assert _registry_key(qualified_name) == qualified_name

    stub_file = tmp_path / "builtins.guarantees.pyi"
    cls_name, method_name = short_name.split(".", 1)
    stub_file.write_text(
        "from guarantees import pure\n"
        f"class {cls_name}:\n"
        "    @pure\n"
        f"    def {method_name}(self): ...\n",
        encoding="utf-8",
    )
    reg = StubRegistry.load(cli_dirs=(tmp_path,))
    by_short = reg.lookup(short_name)
    by_qualified = reg.lookup(qualified_name)
    assert by_short is not None
    assert by_qualified is not None
    assert by_short.canonical_name == by_qualified.canonical_name == qualified_name


def test_stub_registry_does_not_prefix_non_container_type() -> None:
    assert _registry_key("custommod.clear") == "custommod.clear"


# ---------------------------------------------------------------------------
# 4. Match guard walrus isolation and try/except PhiInstr invariant
# ---------------------------------------------------------------------------


def test_match_guard_walrus_does_not_leak_into_subsequent_case() -> None:
    src = """
def f(x: int) -> int:
    match x:
        case 0 if (y := x + 1) > 0:
            return y
        case _ if y > 0:
            return y
    return 0
"""
    mod = parse_source(src)
    fn = mod.functions_by_qualname["f"]
    cfg = lower_to_ssa(fn, mod)
    match_instrs = [
        ins
        for bb in cfg.blocks.values()
        for ins in bb.instrs
        if isinstance(ins, MatchCaseInstr)
    ]
    assert len(match_instrs) == 2
    first_guard, second_guard = match_instrs
    assert any(v.name == "y" for v in first_guard.walrus_defs)
    # `y` from case 0's guard must not leak into pre_env used by case 1's reads.
    assert not any(v.name == "y" for v in second_guard.reads)


def test_match_guard_walrus_sees_pattern_bound_var_type() -> None:
    src = """
def f(x: int) -> int:
    match x:
        case int() as a if (b := a) > 0:
            return b
    return 0
"""
    mod = parse_source(src)
    fn = mod.functions_by_qualname["f"]
    cfg = lower_to_ssa(fn, mod)
    match_instrs = [
        ins
        for bb in cfg.blocks.values()
        for ins in bb.instrs
        if isinstance(ins, MatchCaseInstr)
    ]
    assert len(match_instrs) == 1
    assert any(v.name == "b" for v in match_instrs[0].walrus_defs)
    assert any(v.name == "a" for v in match_instrs[0].bound_vars)


def test_try_except_entry_phi_pairs_body_entry_and_body_end() -> None:
    src = """
def f(x: int) -> int:
    y = 0
    try:
        if x > 0:
            y = x + 1
        y = y * 2
    except ValueError:
        return y
    return y
"""
    mod = parse_source(src)
    fn = mod.functions_by_qualname["f"]
    cfg = lower_to_ssa(fn, mod)
    assert len(cfg.trys) == 1
    try_ir = cfg.trys[0]
    assert len(try_ir.body_ids) > 2
    handler_bb = cfg.blocks[try_ir.handler_entry_ids[0]]
    phis = [ins for ins in handler_bb.instrs if isinstance(ins, PhiInstr)]
    assert any(phi.target.name == "y" for phi in phis)
    y_phi = next(phi for phi in phis if phi.target.name == "y")
    assert len(y_phi.incoming) == 2
    pred_ids = {pid for pid, _ in y_phi.incoming}
    assert try_ir.body_entry_id in pred_ids
    assert len(pred_ids) == 2
    # Summary edge omits intermediate blocks inside body_ids.
    assert pred_ids.issubset(try_ir.body_ids)
    assert len(pred_ids) < len(try_ir.body_ids)


# ---------------------------------------------------------------------------
# 5. Gatekeeper decorator lambda scope & cross-module metadata-only callees
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "decorator",
    [
        "@requires(lambda len: len > 0)",
        "@requires(lambda int: int(1) > 0)",
        "@requires(lambda xs: all(len > 0 for len in xs))",
    ],
)
def test_gatekeeper_rejects_builtin_shadowing_in_decorator_child_scopes(decorator: str) -> None:
    src = f"""
from guarantees import pure, requires

{decorator}
@pure
def f(x: int) -> int:
    return x
"""
    mod = parse_source(src)
    fn = mod.functions_by_qualname["f"]
    gate = check_verifiable_subset(fn, mod, StubRegistry.load(), {})
    assert not gate.accepted
    assert any(h.code is ReasonCode.SHADOWED_BUILTIN for h in gate.hints)


def test_gatekeeper_accepts_non_shadowing_decorator_lambda() -> None:
    src = """
from guarantees import pure, requires

@requires(lambda x: x > 0)
@pure
def f(x: int) -> int:
    return x
"""
    mod = parse_source(src)
    fn = mod.functions_by_qualname["f"]
    gate = check_verifiable_subset(fn, mod, StubRegistry.load(), {})
    assert gate.accepted


def test_gatekeeper_inspects_cross_module_metadata_only_callee_body(tmp_path: Path) -> None:
    san_file = tmp_path / "san_mod.py"
    san_file.write_text(
        "from guarantees import sanitizer\n\n"
        '@sanitizer("sql")\n'
        "def bad_clean(q: str) -> str:\n"
        '    return eval("q")\n\n'
        '@sanitizer("sql")\n'
        "def good_clean(q: str) -> str:\n"
        "    return q\n",
        encoding="utf-8",
    )
    caller_file = tmp_path / "caller_mod.py"
    caller_file.write_text(
        "import san_mod\n"
        "from guarantees import pure\n\n"
        "@pure\n"
        "def call_bad(q: str) -> str:\n"
        "    return san_mod.bad_clean(q)\n\n"
        "@pure\n"
        "def call_good(q: str) -> str:\n"
        "    return san_mod.good_clean(q)\n",
        encoding="utf-8",
    )

    san_mod = parse_file(san_file)
    caller_mod = parse_file(caller_file)
    ws_funcs = {
        "san_mod.bad_clean": san_mod.functions_by_qualname["bad_clean"],
        "san_mod.good_clean": san_mod.functions_by_qualname["good_clean"],
    }
    ws_mods = {
        "san_mod.bad_clean": san_mod,
        "san_mod.good_clean": san_mod,
    }
    stubs = StubRegistry.load(sibling_dirs=(tmp_path,))

    # With workspace_modules: evil body rejected, clean body accepted.
    gate_bad = check_verifiable_subset(
        caller_mod.functions_by_qualname["call_bad"],
        caller_mod,
        stubs,
        ws_funcs,
        workspace_modules=ws_mods,
    )
    assert not gate_bad.accepted
    assert any(h.code is ReasonCode.DYNAMIC_EXEC for h in gate_bad.hints)

    gate_good = check_verifiable_subset(
        caller_mod.functions_by_qualname["call_good"],
        caller_mod,
        stubs,
        ws_funcs,
        workspace_modules=ws_mods,
    )
    assert gate_good.accepted

    # Standalone call without workspace_modules refuses to blindly trust metadata-only callee.
    gate_no_mods = check_verifiable_subset(
        caller_mod.functions_by_qualname["call_good"],
        caller_mod,
        stubs,
        ws_funcs,
    )
    assert not gate_no_mods.accepted
    assert any(h.code is ReasonCode.MISSING_CALLEE_SPEC for h in gate_no_mods.hints)

    # End-to-end engine passes workspace_modules and rejects call_bad.
    rep = analyze_paths([san_file, caller_file])
    assert find_check(rep, "pure", function="call_bad").outcome is Outcome.INCONCLUSIVE
    assert any(
        h.code is ReasonCode.DYNAMIC_EXEC
        for h in find_check(rep, "pure", function="call_bad").hints
    )


def test_gatekeeper_cross_module_metadata_callee_uses_callee_module_scope(tmp_path: Path) -> None:
    san_file = tmp_path / "san_helper_mod.py"
    san_file.write_text(
        "from guarantees import sanitizer\n\n"
        "def _inner(q: str) -> str:\n"
        '    return eval("q")\n\n'
        '@sanitizer("sql")\n'
        "def clean_via_helper(q: str) -> str:\n"
        "    return _inner(q)\n",
        encoding="utf-8",
    )
    caller_file = tmp_path / "caller_helper_mod.py"
    caller_file.write_text(
        "import san_helper_mod\n"
        "from guarantees import pure\n\n"
        "@pure\n"
        "def run(q: str) -> str:\n"
        "    return san_helper_mod.clean_via_helper(q)\n",
        encoding="utf-8",
    )
    san_mod = parse_file(san_file)
    caller_mod = parse_file(caller_file)
    ws_funcs = {"san_helper_mod.clean_via_helper": san_mod.functions_by_qualname["clean_via_helper"]}
    ws_mods = {"san_helper_mod.clean_via_helper": san_mod}
    gate = check_verifiable_subset(
        caller_mod.functions_by_qualname["run"],
        caller_mod,
        StubRegistry.load(sibling_dirs=(tmp_path,)),
        ws_funcs,
        workspace_modules=ws_mods,
    )
    assert not gate.accepted
    assert any(h.code is ReasonCode.DYNAMIC_EXEC for h in gate.hints)
