"""Tests for CLI exit codes, JSON schema v1.0, text reporter, and missing z3 handling."""

from __future__ import annotations

import json
from pathlib import Path
from unittest import mock

import pytest

from guarantees.analyzer import REPORT_SCHEMA_VERSION, MissingBackendError, Outcome, ReasonCode, analyze_source
from guarantees.analyzer.cli import EXIT_USAGE_ERROR, main


def test_cli_exit_codes_default_fail_on_inconclusive(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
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
    # Default --fail-on is inconclusive -> exit code 2
    assert main(["check", str(inc_file), "--format", "json"]) == 2
    payload = json.loads(capsys.readouterr().out)
    assert payload["schema_version"] == REPORT_SCHEMA_VERSION
    assert payload["summary"]["inconclusive"] == 2
    # Aggregated into ONE summary warning instead of noisy per-item spam
    assert len(payload["warnings"]) == 1
    assert "unknown_pkg.fetch" in payload["warnings"][0]

    # Explicit --fail-on refuted -> exit code 0 when only inconclusive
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

    # Missing file -> exit code 3
    assert main(["check", str(tmp_path / "does_not_exist.py")]) == EXIT_USAGE_ERROR
    capsys.readouterr()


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


def test_missing_z3_backend_graceful_fallback() -> None:
    src = """
from guarantees import pure, no_raise

@pure
@no_raise
def f(x: int) -> int:
    return x + 1
"""
    with mock.patch(
        "guarantees.analyzer.backends.smt_expr.require_z3",
        side_effect=MissingBackendError("z3 not installed"),
    ):
        with mock.patch(
            "guarantees.analyzer.backends.smt_single.require_z3",
            side_effect=MissingBackendError("z3 not installed"),
        ):
            rep = analyze_source(src)
    by_g = {r.guarantee: r for r in rep.results}
    assert by_g["pure"].outcome is Outcome.VERIFIED
    assert by_g["no_raise"].outcome is Outcome.INCONCLUSIVE
    assert by_g["no_raise"].reason_code is ReasonCode.MISSING_BACKEND
