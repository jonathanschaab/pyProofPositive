"""Tests for SMT `dict(...)` TypeError emission and non-builtin stub complexity overrides."""

from __future__ import annotations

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
from tests.conftest import find_check

# ---------------------------------------------------------------------------
# SMT `builtins.dict(...)` TypeError on None and scalar non-iterables
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("arg", "expected_reason"),
    [
        ("None", ReasonCode.NONE_DEREFERENCE),
        ("1", ReasonCode.UNHANDLED_RAISE),
        ("1.5", ReasonCode.UNHANDLED_RAISE),
        ("True", ReasonCode.UNHANDLED_RAISE),
    ],
    ids=["none", "int", "float", "bool"],
)
def test_dict_non_iterable_arg_refuted(arg: str, expected_reason: ReasonCode) -> None:
    src = f"""
from guarantees import no_raise

@no_raise
def f() -> dict[str, int]:
    return dict({arg})
"""
    report = analyze_source(src)
    res = find_check(report, "no_raise", function="f")
    assert res.outcome is Outcome.REFUTED
    assert res.proof_basis is ProofBasis.COUNTEREXAMPLE_SMT
    assert res.reason_code is expected_reason
    assert "TypeError" in res.message


@pytest.mark.parametrize(
    ("sig", "call_expr"),
    [
        ("", "dict()"),
        ("d: dict[str, int]", "dict(d)"),
    ],
    ids=["empty", "mapping"],
)
def test_dict_valid_forms_verify(sig: str, call_expr: str) -> None:
    src = f"""
from guarantees import no_raise

@no_raise
def f({sig}) -> dict[str, int]:
    return {call_expr}
"""
    report = analyze_source(src)
    res = find_check(report, "no_raise", function="f")
    assert res.outcome is Outcome.VERIFIED
    assert res.proof_basis is ProofBasis.DEDUCTIVE_SMT


def test_dict_kwargs_stays_inconclusive_not_typeerror() -> None:
    src = """
from guarantees import no_raise

@no_raise
def f() -> dict[str, int]:
    return dict(a=1)
"""
    report = analyze_source(src)
    res = find_check(report, "no_raise", function="f")
    assert res.outcome is Outcome.INCONCLUSIVE
    assert res.reason_code is not ReasonCode.UNHANDLED_RAISE
    assert res.reason_code is not ReasonCode.NONE_DEREFERENCE


def test_dict_arg_error_gates_typeerror() -> None:
    src = """
from guarantees import no_raise

@no_raise
def f() -> dict[str, int]:
    return dict(1 // 0)
"""
    report = analyze_source(src)
    res = find_check(report, "no_raise", function="f")
    assert res.outcome is Outcome.REFUTED
    assert res.proof_basis is ProofBasis.COUNTEREXAMPLE_SMT
    assert res.reason_code is ReasonCode.DIVISION_BY_ZERO


# ---------------------------------------------------------------------------
# Non-builtin stub `@complexity` overrides ahead of PRIMITIVE_COST_SPECS
# ---------------------------------------------------------------------------


def _make_config(tier: str, stub_dir: Path) -> AnalyzerConfig:
    if tier == "cli":
        return AnalyzerConfig(stub_paths=(stub_dir,))
    if tier == "project":
        return AnalyzerConfig(project_stub_paths=(stub_dir,))
    raise AssertionError(f"Unexpected tier: {tier!r}")


@pytest.mark.parametrize("tier", ["cli", "project"])
def test_user_stub_complexity_overrides_primitive_spec_refutes_o1(
    tmp_path: Path, tier: str
) -> None:
    stub_dir = tmp_path / "stubs"
    app_dir = tmp_path / "app"
    stub_dir.mkdir()
    app_dir.mkdir()

    (stub_dir / "math.guarantees.pyi").write_text(
        "from guarantees import complexity\n"
        "from guarantees.complexity import O\n\n"
        '@complexity(O("n"))\n'
        "def sqrt(n: int) -> float: ...\n",
        encoding="utf-8",
    )
    src_file = app_dir / "caller.py"
    src_file.write_text(
        "import math\n"
        "from guarantees import complexity\n"
        "from guarantees.complexity import O\n\n"
        '@complexity(O("1"))\n'
        "def f(n: int) -> float:\n"
        "    return math.sqrt(n)\n",
        encoding="utf-8",
    )

    report = analyze_file(src_file, config=_make_config(tier, stub_dir))
    res = find_check(report, "complexity", function="f")
    assert res.outcome is Outcome.INCONCLUSIVE
    assert res.reason_code is ReasonCode.COMPLEXITY_UNPROVEN
    assert res.details["inferred_upper"] == "O(n)"
    assert res.details["target"] == "O(1)"


@pytest.mark.parametrize("tier", ["cli", "project"])
def test_user_stub_complexity_overrides_primitive_spec_verifies_on(
    tmp_path: Path, tier: str
) -> None:
    stub_dir = tmp_path / "stubs"
    app_dir = tmp_path / "app"
    stub_dir.mkdir()
    app_dir.mkdir()

    (stub_dir / "math.guarantees.pyi").write_text(
        "from guarantees import complexity\n"
        "from guarantees.complexity import O\n\n"
        '@complexity(O("n"))\n'
        "def sqrt(n: int) -> float: ...\n",
        encoding="utf-8",
    )
    src_file = app_dir / "caller.py"
    src_file.write_text(
        "import math\n"
        "from guarantees import complexity\n"
        "from guarantees.complexity import O\n\n"
        '@complexity(O("n"))\n'
        "def f(n: int) -> float:\n"
        "    return math.sqrt(n)\n",
        encoding="utf-8",
    )

    report = analyze_file(src_file, config=_make_config(tier, stub_dir))
    res = find_check(report, "complexity", function="f")
    assert res.outcome is Outcome.VERIFIED


@pytest.mark.parametrize("tier", ["cli", "project"])
def test_user_stub_without_complexity_falls_through_to_primitive_spec(
    tmp_path: Path, tier: str
) -> None:
    stub_dir = tmp_path / "stubs"
    app_dir = tmp_path / "app"
    stub_dir.mkdir()
    app_dir.mkdir()

    (stub_dir / "math.guarantees.pyi").write_text(
        "from guarantees import pure\n\n"
        "@pure\n"
        "def sqrt(x: float) -> float: ...\n",
        encoding="utf-8",
    )
    src_file = app_dir / "caller.py"
    src_file.write_text(
        "import math\n"
        "from guarantees import complexity\n"
        "from guarantees.complexity import O\n\n"
        '@complexity(O("1"))\n'
        "def f(x: float) -> float:\n"
        "    return math.sqrt(x)\n",
        encoding="utf-8",
    )

    report = analyze_file(src_file, config=_make_config(tier, stub_dir))
    res = find_check(report, "complexity", function="f")
    assert res.outcome is Outcome.VERIFIED
