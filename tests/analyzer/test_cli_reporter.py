"""Tests for CLI, pyproject config, engine orchestration, results schema, and reporters."""

from __future__ import annotations

import contextlib
import importlib.abc
import io
import json
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from types import MappingProxyType
from typing import Any

import pytest

from guarantees import __version__
from guarantees.analyzer import (
    REPORT_SCHEMA_VERSION,
    AnalysisReport,
    AnalyzerConfig,
    CheckResult,
    ConfigError,
    Counterexample,
    FailOn,
    Outcome,
    ProofBasis,
    ReasonCode,
    SourceLocation,
    analyze_paths,
    analyze_source,
)
from guarantees.analyzer.cli import EXIT_USAGE_ERROR, main
from guarantees.analyzer.reporter import format_json, format_text
from tests.conftest import find_check


class _Z3ImportBlocker(importlib.abc.MetaPathFinder):
    """Meta-path hook simulating an environment without ``z3-solver`` installed."""

    def find_spec(self, fullname: str, path: Any, target: Any = None) -> None:
        if fullname == "z3" or fullname.startswith("z3."):
            raise ModuleNotFoundError("No module named 'z3'")
        return None


@contextlib.contextmanager
def _block_z3_imports() -> Iterator[None]:
    """Hide any cached ``z3`` modules and block re-imports for the duration of a test."""
    saved_modules = {
        name: mod
        for name, mod in list(sys.modules.items())
        if name == "z3" or name.startswith("z3.")
    }
    blocker = _Z3ImportBlocker()
    for name in list(saved_modules):
        sys.modules.pop(name, None)
    sys.modules["z3"] = None  # type: ignore[assignment]
    sys.meta_path.insert(0, blocker)
    try:
        yield
    finally:
        if blocker in sys.meta_path:
            sys.meta_path.remove(blocker)
        for name in [k for k in list(sys.modules) if k == "z3" or k.startswith("z3.")]:
            sys.modules.pop(name, None)
        sys.modules.update(saved_modules)


class _FakeTTYStream:
    def isatty(self) -> bool:
        return True


class _FakeNonTTYStream:
    def isatty(self) -> bool:
        return False


# ---------------------------------------------------------------------------
# Missing Z3 backend graceful degradation across ALL Z3-using guarantee families
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("guarantee_name", "func_name", "source"),
    [
        (
            "ensures",
            "f",
            "from guarantees import ensures\n"
            "@ensures(lambda x, result: result >= x)\n"
            "def f(x: int) -> int:\n    return x + 1\n",
        ),
        (
            "returns",
            "f",
            "from guarantees import returns\n"
            "@returns(type=int, ge=0)\n"
            "def f(x: int) -> int:\n    return x * x\n",
        ),
        (
            "no_raise",
            "f",
            "from guarantees import no_raise\n"
            "@no_raise\n"
            "def f(x: int) -> int:\n    return x + 1\n",
        ),
        (
            "no_nan_or_inf",
            "f",
            "from guarantees import no_nan_or_inf\n"
            "@no_nan_or_inf\n"
            "def f(x: float) -> float:\n    return x + 1.0\n",
        ),
        (
            "requires",
            "f",
            "from guarantees import requires\n"
            "@requires(lambda x: x >= 0)\n"
            "def f(x: int) -> int:\n    return x\n",
        ),
        (
            "terminates",
            "f",
            "from guarantees import terminates\n"
            "@terminates\n"
            "def f(n: int) -> int:\n"
            "    while n > 0:\n"
            "        # decreases: n\n"
            "        n -= 1\n"
            "    return n\n",
        ),
        (
            "complexity",
            "f",
            "from guarantees import O, complexity\n"
            "@complexity(O('n'))\n"
            "def f(n: int) -> int:\n"
            "    total = 0\n"
            "    while n > 0:\n"
            "        # decreases: n\n"
            "        total += 1\n"
            "        n -= 1\n"
            "    return total\n",
        ),
        (
            "max_memory",
            "f",
            "from guarantees import max_memory\n"
            "@max_memory(bytes=512)\n"
            "def f(x: int) -> list[int]:\n"
            "    return [x, x + 1]\n",
        ),
        (
            "idempotent",
            "f",
            "from guarantees import idempotent\n"
            "@idempotent\n"
            "def f(x: int) -> int:\n    return abs(x)\n",
        ),
        (
            "monotonic",
            "f",
            "from guarantees import monotonic\n"
            "@monotonic\n"
            "def f(x: int) -> int:\n    return x + 1\n",
        ),
        (
            "anti_monotonic",
            "f",
            "from guarantees import anti_monotonic\n"
            "@anti_monotonic\n"
            "def f(x: int) -> int:\n    return -x\n",
        ),
        (
            "roundtrip",
            "enc",
            "from guarantees import pure, roundtrip\n"
            "@pure\n"
            "def dec(y: int) -> int:\n    return y - 1\n"
            "@roundtrip(dec)\n"
            "def enc(x: int) -> int:\n    return x + 1\n",
        ),
        (
            "no_leak",
            "f",
            "from guarantees import no_leak\n"
            "@no_leak(['secret'])\n"
            "def f(pub: int, secret: int) -> int:\n"
            "    return pub + (secret - secret)\n",
        ),
        (
            "constant_time",
            "f",
            "from guarantees import constant_time\n"
            "@constant_time(['secret'])\n"
            "def f(pub: int, secret: int) -> int:\n"
            "    if secret - secret == 0:\n"
            "        return pub\n"
            "    return pub + 1\n",
        ),
        (
            "preserves_shape",
            "f",
            "from typing import Annotated\n"
            "from guarantees import Shape, preserves_shape\n"
            "@preserves_shape\n"
            "def f(x: Annotated[list[float], Shape('n')]) -> Annotated[list[float], Shape('n')]:\n"
            "    return x + x\n",
        ),
        (
            "broadcast_safe",
            "f",
            "from typing import Annotated\n"
            "from guarantees import Shape, broadcast_safe\n"
            "@broadcast_safe\n"
            "def f(\n"
            "    a: Annotated[list[float], Shape('n', 1)],\n"
            "    b: Annotated[list[float], Shape(1, 'm')],\n"
            ") -> Annotated[list[float], Shape('n', 'm')]:\n"
            "    return a + b\n",
        ),
    ],
    ids=[
        "ensures",
        "returns",
        "no_raise",
        "no_nan_or_inf",
        "requires",
        "terminates",
        "complexity",
        "max_memory",
        "idempotent",
        "monotonic",
        "anti_monotonic",
        "roundtrip",
        "no_leak",
        "constant_time",
        "preserves_shape",
        "broadcast_safe",
    ],
)
def test_missing_z3_backend_graceful_fallback_all_families(
    guarantee_name: str, func_name: str, source: str
) -> None:
    """Blocking ``z3`` cleanly yields INCONCLUSIVE/MISSING_BACKEND for every SMT family."""
    with _block_z3_imports():
        rep = analyze_source(source)
    res = find_check(rep, guarantee_name, function=func_name)
    assert res.outcome is Outcome.INCONCLUSIVE
    assert res.reason_code is ReasonCode.MISSING_BACKEND
    assert res.proof_basis is ProofBasis.MISSING_BACKEND


def test_pure_still_verifies_when_z3_is_blocked() -> None:
    src = """
from guarantees import pure, no_raise

@pure
@no_raise
def f(x: int) -> int:
    return x + 1
"""
    with _block_z3_imports():
        rep = analyze_source(src)
    pure_res = find_check(rep, "pure", function="f")
    assert pure_res.outcome is Outcome.VERIFIED
    assert pure_res.proof_basis is ProofBasis.DEDUCTIVE_EFFECT

    nr_res = find_check(rep, "no_raise", function="f")
    assert nr_res.outcome is Outcome.INCONCLUSIVE
    assert nr_res.reason_code is ReasonCode.MISSING_BACKEND
    assert nr_res.proof_basis is ProofBasis.MISSING_BACKEND


# ---------------------------------------------------------------------------
# CLI version, exit codes, filters, and argument/config validation
# ---------------------------------------------------------------------------


def test_cli_version_flag_and_module_entrypoint(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["--version"]) == 0
    assert capsys.readouterr().out.strip() == f"guarantees {__version__}"

    proc = subprocess.run(
        [sys.executable, "-m", "guarantees.analyzer", "--version"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == f"guarantees {__version__}"

    assert main([]) == EXIT_USAGE_ERROR
    capsys.readouterr()


def test_cli_exit_codes_default_fail_on_inconclusive(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ok_file = tmp_path / "ok.py"
    ok_file.write_text(
        "from guarantees import pure\n@pure\ndef f(x: int) -> int:\n    return x + 1\n",
        encoding="utf-8",
    )
    assert main(["check", str(ok_file), "--no-color"]) == 0
    assert "[VERIFIED]" in capsys.readouterr().out

    inc_file = tmp_path / "inc.py"
    inc_file.write_text(
        "import unknown_pkg\nfrom guarantees import pure\n"
        "@pure\ndef f(x: int) -> int:\n    return unknown_pkg.fetch(x)\n"
        "@pure\ndef g(x: int) -> int:\n    return unknown_pkg.fetch(x)\n",
        encoding="utf-8",
    )
    assert main(["check", str(inc_file), "--format", "json"]) == 2
    payload = json.loads(capsys.readouterr().out)
    assert payload["schema_version"] == REPORT_SCHEMA_VERSION
    assert payload["summary"]["inconclusive"] == 2
    assert len(payload["warnings"]) == 1
    assert "unknown_pkg.fetch" in payload["warnings"][0]

    assert main(["check", str(inc_file), "--fail-on", "refuted", "--no-color"]) == 0
    out_txt = capsys.readouterr().out
    assert "[INCONCLUSIVE]" in out_txt
    assert "Hint [MISSING_CALLEE_SPEC]" in out_txt

    ref_file = tmp_path / "ref.py"
    ref_file.write_text(
        "from guarantees import no_raise\n@no_raise\ndef div(x: int, y: int) -> int:\n    return x // y\n",
        encoding="utf-8",
    )
    assert main(["check", str(ref_file), "--no-color"]) == 1
    ref_out = capsys.readouterr().out
    assert "[REFUTED]" in ref_out
    assert "Counterexample:" in ref_out


def test_cli_filters_only_and_function(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    f = tmp_path / "multi.py"
    f.write_text(
        "from guarantees import pure, no_raise\n"
        "@pure\n@no_raise\ndef a(x: int, y: int) -> int:\n    return x // y\n"
        "@pure\ndef b(x: int) -> int:\n    return x\n",
        encoding="utf-8",
    )
    code = main(["check", str(f), "--only", "pure", "--function", "a", "--format", "json"])
    assert code == 0
    data = json.loads(capsys.readouterr().out)
    assert data["summary"]["total"] == 1
    assert data["results"][0]["function"] == "a"
    assert data["results"][0]["guarantee"] == "pure"


@pytest.mark.parametrize(
    "bad_args",
    [
        ["--only", "nonexistent_guarantee"],
        ["--stubs", "does_not_exist_stubs"],
        ["--timeout-ms", "0"],
        ["--timeout-ms", "-10"],
        ["--bmc-depth", "-1"],
    ],
)
def test_cli_invalid_flags_exit_usage_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], bad_args: list[str]
) -> None:
    target = tmp_path / "ok.py"
    target.write_text("from guarantees import pure\n@pure\ndef f(x: int) -> int:\n    return x\n", encoding="utf-8")
    resolved = [str(tmp_path / a) if a == "does_not_exist_stubs" else a for a in bad_args]
    assert main(["check", str(target), *resolved]) == EXIT_USAGE_ERROR
    assert "Error:" in capsys.readouterr().err


def test_cli_rejects_missing_path_and_explicit_non_py_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["check", str(tmp_path / "missing.py")]) == EXIT_USAGE_ERROR
    assert "not found" in capsys.readouterr().err

    txt_file = tmp_path / "notes.txt"
    txt_file.write_text("hello\n", encoding="utf-8")
    assert main(["check", str(txt_file)]) == EXIT_USAGE_ERROR
    assert ".py" in capsys.readouterr().err


@pytest.mark.parametrize(
    "raw_bytes",
    [
        b"[tool.guarantees]\ntimeout_ms = true\n",
        b"[tool.guarantees]\ntimeout_ms = 0\n",
        b'[tool.guarantees]\ntimeout_ms = "abc"\n',
        b'[tool.guarantees]\nstub_paths = "stubs"\n',
        b'[tool.guarantees]\nstub_paths = [""]\n',
        b'[tool.guarantees]\ninfer_private_helpers = "false"\n',
        b'[tool.guarantees]\nfail_on = "refute"\n',
        b"[tool.guarantees]\nbmc_depth = -1\n",
        b"[tool.guarantees]\nsprt_max_steps = 10\n",
        b"[tool.guarantees]\nunknown_option = 42\n",
        b"[tool.guarantees\n",
        b'[tool]\nguarantees = "not_a_table"\n',
        b"\xff\xfe[tool.guarantees]\n",
    ],
    ids=[
        "timeout_bool",
        "timeout_zero",
        "timeout_str",
        "stub_paths_str",
        "stub_paths_empty_entry",
        "infer_private_str",
        "fail_on_typo",
        "bmc_depth_neg",
        "sprt_max_steps_small",
        "unknown_key",
        "invalid_toml",
        "non_table_section",
        "invalid_utf8",
    ],
)
def test_malformed_pyproject_toml_raises_config_error_and_exits_3(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], raw_bytes: bytes
) -> None:
    (tmp_path / "pyproject.toml").write_bytes(raw_bytes)
    mod = tmp_path / "sample.py"
    mod.write_text("from guarantees import pure\n@pure\ndef f(x: int) -> int:\n    return x\n", encoding="utf-8")

    with pytest.raises(ConfigError):
        AnalyzerConfig.from_project(tmp_path)

    assert main(["check", str(mod)]) == EXIT_USAGE_ERROR
    assert "Error:" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# Engine orchestration behaviors
# ---------------------------------------------------------------------------


def test_engine_does_not_skip_build_ancestor_and_skips_nested_build_and_dot_py_dir(
    tmp_path: Path,
) -> None:
    proj = tmp_path / "build" / "workspace"
    proj.mkdir(parents=True)
    ok_file = proj / "mod.py"
    ok_file.write_text(
        "from guarantees import pure\n@pure\ndef kept(x: int) -> int:\n    return x\n",
        encoding="utf-8",
    )
    # Nested `build/` inside target root SHOULD be skipped.
    nested_build = proj / "build"
    nested_build.mkdir()
    (nested_build / "ignored.py").write_text(
        "from guarantees import pure\n@pure\ndef skipped(x: int) -> int:\n    return x\n",
        encoding="utf-8",
    )
    # Directory whose name ends with `.py` SHOULD be skipped cleanly.
    (proj / "weird.py").mkdir()

    rep = analyze_paths([proj])
    assert [r.function for r in rep.results] == ["kept"]
    assert rep.results[0].outcome is Outcome.VERIFIED


def test_engine_dotted_packages_disambiguate_and_function_filter_matches_canonical_name(
    tmp_path: Path,
) -> None:
    for pkg in ("pkg_a", "pkg_b"):
        pdir = tmp_path / pkg
        pdir.mkdir()
        (pdir / "__init__.py").write_text("", encoding="utf-8")
        (pdir / "utils.py").write_text(
            "from guarantees import pure\n@pure\ndef helper(x: int) -> int:\n    return x + 1\n",
            encoding="utf-8",
        )

    rep = analyze_paths([tmp_path])
    assert len(rep.results) == 2
    assert all(r.outcome is Outcome.VERIFIED for r in rep.results)

    filtered = analyze_paths(
        [tmp_path],
        config=AnalyzerConfig(only_functions=frozenset({"pkg_a.utils.helper"})),
    )
    assert len(filtered.results) == 1
    assert filtered.results[0].location.file.endswith(str(Path("pkg_a") / "utils.py"))


def test_engine_flags_colliding_unpackaged_files_and_duplicate_defs(tmp_path: Path) -> None:
    dir_a = tmp_path / "a"
    dir_b = tmp_path / "b"
    dir_a.mkdir()
    dir_b.mkdir()
    fa = dir_a / "utils.py"
    fb = dir_b / "utils.py"
    body = "from guarantees import pure\n@pure\ndef helper(x: int) -> int:\n    return x\n"
    fa.write_text(body, encoding="utf-8")
    fb.write_text(body, encoding="utf-8")

    rep_col = analyze_paths([fa, fb])
    assert len(rep_col.results) == 2
    for res in rep_col.results:
        assert res.outcome is Outcome.INCONCLUSIVE
        assert res.proof_basis is ProofBasis.GATEKEEPER_REJECTED
        assert res.reason_code is ReasonCode.INVALID_SPEC

    dup_src = """
from guarantees import pure

@pure
def dup(x: int) -> int:
    return x

@pure
def dup(x: int) -> int:
    return x + 1
"""
    rep_dup = analyze_source(dup_src)
    dup_results = [r for r in rep_dup.results if r.function == "dup"]
    assert any(
        r.outcome is Outcome.INCONCLUSIVE
        and r.proof_basis is ProofBasis.GATEKEEPER_REJECTED
        and r.reason_code is ReasonCode.INVALID_SPEC
        for r in dup_results
    )


def test_engine_surfaces_fn_diagnostics_when_only_sanitizer_survives() -> None:
    src = """
from guarantees import pure, sanitizer

pure = lambda fn: fn

@pure
@sanitizer("sql")
def clean(q: str) -> str:
    return q
"""
    rep = analyze_source(src)
    diag = find_check(rep, "decorator", function="clean")
    assert diag.outcome is Outcome.INCONCLUSIVE
    assert diag.proof_basis is ProofBasis.GATEKEEPER_REJECTED
    assert diag.reason_code is ReasonCode.SHADOWED_DECORATOR


def test_engine_deduplicates_stacked_thread_safe_and_requires_and_supports_only_requires() -> None:
    src = """
from guarantees import pure, requires, thread_safe

@thread_safe
@thread_safe
def sync_fn(x: int) -> int:
    return x + 1

@requires(lambda x: x >= 0)
@requires(lambda x: x <= 10)
def req_only(x: int) -> int:
    return x

@requires(lambda x: x > 0)
@pure
def multi(x: int) -> int:
    return x + 1
"""
    rep = analyze_source(src)
    ts_res = [r for r in rep.results if r.function == "sync_fn" and r.guarantee == "thread_safe"]
    req_res = [r for r in rep.results if r.function == "req_only" and r.guarantee == "requires"]
    assert len(ts_res) == 1
    assert len(req_res) == 1
    assert req_res[0].outcome is Outcome.VERIFIED

    rep_only = analyze_source(src, config=AnalyzerConfig(only_guarantees=frozenset({"requires"})))
    assert [(r.function, r.guarantee) for r in rep_only.results] == [
        ("req_only", "requires"),
        ("multi", "requires"),
    ]
    assert all(r.outcome is Outcome.VERIFIED for r in rep_only.results)


def test_engine_missing_stub_basis_only_when_all_hints_are_missing_callee() -> None:
    only_missing = """
import mystery
from guarantees import pure

@pure
def f(x: int) -> int:
    return mystery.op(x)
"""
    r_stub = find_check(analyze_source(only_missing), "pure", function="f")
    assert r_stub.outcome is Outcome.INCONCLUSIVE
    assert r_stub.proof_basis is ProofBasis.MISSING_STUB
    assert r_stub.reason_code is ReasonCode.MISSING_CALLEE_SPEC

    mixed = """
import mystery
from guarantees import pure

@pure
def f(x: int) -> int:
    y = mystery.op(x)
    return eval("y")
"""
    r_mix = find_check(analyze_source(mixed), "pure", function="f")
    assert r_mix.outcome is Outcome.INCONCLUSIVE
    assert r_mix.proof_basis is ProofBasis.GATEKEEPER_REJECTED
    codes = {h.code for h in r_mix.hints}
    assert {ReasonCode.MISSING_CALLEE_SPEC, ReasonCode.DYNAMIC_EXEC} <= codes


def test_engine_strict_shape_allowlist_and_warning_suppression() -> None:
    allowlisted_src = """
from typing import Annotated
import numpy as np
from guarantees import Shape, preserves_shape

@preserves_shape
def ok_relu(x: Annotated[list[float], Shape("n", "m")]) -> Annotated[list[float], Shape("n", "m")]:
    return np.exp(x)
"""
    rep_ok = analyze_source(allowlisted_src)
    res_ok = find_check(rep_ok, "preserves_shape", function="ok_relu")
    assert res_ok.outcome is Outcome.VERIFIED
    assert rep_ok.warnings == ()

    for bad_call, expected_code in (
        ("import evil_pkg\n", "evil_pkg.relu(x)", ),
        ("import evil_pkg\n", "evil_pkg.crash(x)", ),
    ):
        bad_src = (
            "from typing import Annotated\n"
            f"{bad_call}"
            "from guarantees import Shape, preserves_shape\n"
            "@preserves_shape\n"
            'def f(x: Annotated[list[float], Shape("n")]) -> Annotated[list[float], Shape("n")]:\n'
            f"    return {expected_code}\n"
        )
        rep_bad = analyze_source(bad_src)
        r_bad = find_check(rep_bad, "preserves_shape", function="f")
        assert r_bad.outcome is Outcome.INCONCLUSIVE
        assert r_bad.reason_code is ReasonCode.MISSING_CALLEE_SPEC

    cb_src = """
from typing import Annotated
import evil_pkg
from guarantees import Shape, preserves_shape

@preserves_shape
def f(x: Annotated[list[float], Shape("n")]) -> Annotated[list[float], Shape("n")]:
    return x.reshape((evil_pkg.cb(),))
"""
    rep_cb = analyze_source(cb_src)
    r_cb = find_check(rep_cb, "preserves_shape", function="f")
    assert r_cb.outcome is Outcome.INCONCLUSIVE
    assert r_cb.reason_code is ReasonCode.MISSING_CALLEE_SPEC


def test_engine_requires_only_sat_unsat_and_unsupported_predicate() -> None:
    sat_src = """
from guarantees import requires

@requires(lambda x: x > 0)
def ok(x: int) -> int:
    return x
"""
    r_sat = find_check(analyze_source(sat_src), "requires", function="ok")
    assert r_sat.outcome is Outcome.VERIFIED
    assert r_sat.proof_basis is ProofBasis.DEDUCTIVE_SMT

    unsat_src = """
from guarantees import requires

@requires(lambda x: x > 5 and x < 3)
def impossible(x: int) -> int:
    return x
"""
    rep_unsat = analyze_source(unsat_src)
    r_unsat = find_check(rep_unsat, "requires", function="impossible")
    assert r_unsat.outcome is Outcome.REFUTED
    assert r_unsat.proof_basis is ProofBasis.COUNTEREXAMPLE_SMT
    assert r_unsat.reason_code is ReasonCode.INVALID_SPEC
    assert rep_unsat.warnings

    non_lambda_src = """
from guarantees import pure, requires

@pure
def is_pos(x: int) -> bool:
    return x > 0

@requires(is_pos)
def f(x: int) -> int:
    return x
"""
    r_unsup = find_check(analyze_source(non_lambda_src), "requires", function="f")
    assert r_unsup.outcome is Outcome.INCONCLUSIVE
    assert r_unsup.proof_basis is ProofBasis.UNPROVEN_SUBSET


# ---------------------------------------------------------------------------
# results.py and reporter.py
# ---------------------------------------------------------------------------


def test_fail_on_enum_and_invalid_policy_in_exit_code() -> None:
    loc = SourceLocation(file="a.py", line=1, col=0)
    inc = CheckResult(
        function="f",
        qualname="f",
        guarantee="pure",
        outcome=Outcome.INCONCLUSIVE,
        proof_basis=ProofBasis.MISSING_STUB,
        reason_code=ReasonCode.MISSING_CALLEE_SPEC,
        message="missing stub",
        location=loc,
    )
    rep = AnalysisReport.create([inc])
    assert rep.exit_code(FailOn.INCONCLUSIVE) == 2
    assert rep.exit_code(FailOn.REFUTED) == 0
    assert rep.exit_code("inconclusive") == 2
    assert rep.exit_code("refuted") == 0

    with pytest.raises(ValueError, match="Invalid fail_on"):
        rep.exit_code("refute")
    with pytest.raises(ValueError, match="Invalid fail_on"):
        rep.exit_code(123)  # type: ignore[arg-type]


def test_counterexample_and_check_result_details_are_immutable() -> None:
    ce = Counterexample(inputs={"x": 1}, witness_pair={"x1": 0, "x2": 1})
    assert isinstance(ce.inputs, MappingProxyType)
    assert isinstance(ce.witness_pair, MappingProxyType)
    with pytest.raises(TypeError):
        ce.inputs["x"] = 2  # type: ignore[index]
    with pytest.raises(TypeError):
        ce.witness_pair["x1"] = 9  # type: ignore[index]

    res = CheckResult(
        function="f",
        qualname="f",
        guarantee="pure",
        outcome=Outcome.VERIFIED,
        proof_basis=ProofBasis.DEDUCTIVE_EFFECT,
        message="ok",
        location=SourceLocation(file="a.py", line=1, col=0),
        details={"steps": 3},
    )
    assert isinstance(res.details, MappingProxyType)
    with pytest.raises(TypeError):
        res.details["steps"] = 9  # type: ignore[index]


def test_counterexample_format_distinguishes_none_value_from_unset() -> None:
    ce_none = Counterexample(inputs={"x": 0}, violating_value=None)
    assert "value = None" in ce_none.format_inline()

    ce_exc = Counterexample(inputs={"x": 0}, exception_type="ZeroDivisionError")
    inline_exc = ce_exc.format_inline()
    assert "raises ZeroDivisionError" in inline_exc
    assert "value =" not in inline_exc


def test_format_json_handles_big_ints_cycles_sets_key_collisions_and_non_finite_floats() -> None:
    cyc_list: list[Any] = [1]
    cyc_list.append(cyc_list)

    cyc_dict: dict[str, Any] = {}
    cyc_dict["self"] = cyc_dict

    details_a: dict[str, Any] = {
        "huge": 10**5000,
        "cyc_list": cyc_list,
        "cyc_dict": cyc_dict,
        "unordered": {3, "a", 2, True},
        "colliding": {1: "int_val", "1": "str_val"},
        "nan": float("nan"),
        "pinf": float("inf"),
        "ninf": float("-inf"),
    }
    details_b = {**details_a, "unordered": {"a", True, 2, 3}}

    loc = SourceLocation(file="a.py", line=1, col=0)
    rep_a = AnalysisReport.create(
        [
            CheckResult(
                function="f",
                qualname="f",
                guarantee="returns",
                outcome=Outcome.REFUTED,
                proof_basis=ProofBasis.COUNTEREXAMPLE_SMT,
                message="failed",
                location=loc,
                details=details_a,
            )
        ]
    )
    rep_b = AnalysisReport.create(
        [
            CheckResult(
                function="f",
                qualname="f",
                guarantee="returns",
                outcome=Outcome.REFUTED,
                proof_basis=ProofBasis.COUNTEREXAMPLE_SMT,
                message="failed",
                location=loc,
                details=details_b,
            )
        ]
    )

    raw_a = format_json(rep_a)
    raw_b = format_json(rep_b)
    assert raw_a == raw_b

    parsed = json.loads(raw_a)
    d = parsed["results"][0]["details"]
    assert isinstance(d["huge"], str) and "bits>" in d["huge"]
    assert d["cyc_list"] == [1, "<cycle>"]
    assert d["cyc_dict"] == {"self": {"<cycle>": "<cycle>"}}
    assert d["colliding"] == {"int:1": "int_val", "str:1": "str_val"}
    assert d["nan"] == "NaN"
    assert d["pinf"] == "Infinity"
    assert d["ninf"] == "-Infinity"


def test_format_text_color_env_and_tty_handling(monkeypatch: pytest.MonkeyPatch) -> None:
    rep = analyze_source("from guarantees import pure\n@pure\ndef f(x: int) -> int:\n    return x\n")

    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setenv("TERM", "xterm-256color")
    colored = format_text(rep, stream=_FakeTTYStream())  # type: ignore[arg-type]
    assert "\033[32m[VERIFIED]\033[0m" in colored

    plain_non_tty = format_text(rep, stream=_FakeNonTTYStream())  # type: ignore[arg-type]
    assert "\033[" not in plain_non_tty

    monkeypatch.setenv("TERM", "dumb")
    assert "\033[" not in format_text(rep, stream=_FakeTTYStream())  # type: ignore[arg-type]

    monkeypatch.setenv("TERM", "xterm-256color")
    monkeypatch.setenv("NO_COLOR", "1")
    assert "\033[" not in format_text(rep, stream=_FakeTTYStream())  # type: ignore[arg-type]


def test_format_text_empty_singular_synthetic_prefix_and_console_encodings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    empty_txt = format_text(AnalysisReport.create([]), color=False)
    assert not empty_txt.startswith("\n")
    assert empty_txt == "Summary: 0 checks -- 0 verified, 0 refuted, 0 inconclusive."

    loc = SourceLocation(file="sample.py", line=3, col=0)
    one_res = CheckResult(
        function="f",
        qualname="f",
        guarantee="pure",
        outcome=Outcome.VERIFIED,
        proof_basis=ProofBasis.DEDUCTIVE_EFFECT,
        message="Verified @pure on `f`.",
        location=loc,
    )
    one_txt = format_text(AnalysisReport.create([one_res]), color=False)
    assert "f @pure (sample.py:3:1)" in one_txt
    assert "Summary: 1 check --" in one_txt
    assert "1 checks" not in one_txt

    syn_results = [
        CheckResult(
            function="<module>",
            qualname="<module>",
            guarantee="parse",
            outcome=Outcome.INCONCLUSIVE,
            proof_basis=ProofBasis.GATEKEEPER_REJECTED,
            reason_code=ReasonCode.SYNTAX_ERROR,
            message="SyntaxError: invalid syntax",
            location=loc,
        ),
        CheckResult(
            function="f",
            qualname="f",
            guarantee="decorator",
            outcome=Outcome.INCONCLUSIVE,
            proof_basis=ProofBasis.GATEKEEPER_REJECTED,
            reason_code=ReasonCode.INVALID_SPEC,
            message="Bad decorator",
            location=loc,
        ),
    ]
    syn_txt = format_text(AnalysisReport.create(syn_results), color=False)
    assert "<module> parse (sample.py:3:1)" in syn_txt
    assert "f decorator (sample.py:3:1)" in syn_txt
    assert "@parse" not in syn_txt
    assert "@decorator" not in syn_txt
    assert "Summary: 2 checks --" in syn_txt

    # Standard reporter text encodes strictly on cp1252 and cp437.
    syn_txt.encode("cp1252")
    syn_txt.encode("cp437")
    one_txt.encode("cp1252")
    one_txt.encode("cp437")

    # CLI stdout fallback safely writes non-cp437 characters (e.g. CJK identifier) without crashing.
    uni_file = tmp_path / "uni.py"
    uni_file.write_text(
        "from guarantees import pure\n"
        "@pure\n"
        "def 関数(x: int) -> int:\n"
        "    return x + 1\n",
        encoding="utf-8",
    )
    buf = io.BytesIO()
    narrow_stdout = io.TextIOWrapper(buf, encoding="cp437", errors="strict")
    monkeypatch.setattr(sys, "stdout", narrow_stdout)
    rc = main(["check", str(uni_file), "--no-color"])
    narrow_stdout.flush()
    assert rc == 0
    decoded = buf.getvalue().decode("cp437")
    assert "[VERIFIED]" in decoded
    assert "Summary: 1 check -- 1 verified" in decoded


@pytest.mark.parametrize(
    ("mapping", "expected"),
    [
        (
            {1: "integer", "1": "string", "int:1": "literal"},
            {"int:1#1": "integer", "str:1": "string", "int:1": "literal"},
        ),
        (
            {"int:1": "literal", 1: "integer", "1": "string"},
            {"int:1": "literal", "int:1#1": "integer", "str:1": "string"},
        ),
        ({1: "integer", "1": "string"}, {"int:1": "integer", "str:1": "string"}),
    ],
    ids=["literal_after", "literal_before", "no_literal_conflict"],
)
def test_json_disambiguated_keys_never_overwrite_literal_keys(
    mapping: dict[Any, str], expected: dict[str, str]
) -> None:
    serialized = Counterexample(inputs=mapping).to_dict()["inputs"]
    assert serialized == expected
    assert len(serialized) == len(mapping)
