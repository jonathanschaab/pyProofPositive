"""Tests for runtime Shape extraction fallback and missing stub path handling."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Annotated

import pytest

from guarantees import GuaranteeViolationError, Shape, enforce_runtime, requires
from guarantees._runtime import _extract_shapes_from_annotation_str
from guarantees.analyzer import AnalyzerConfig, ConfigError, analyze_file
from guarantees.analyzer.cli import EXIT_USAGE_ERROR, main
from guarantees.analyzer.stubs import StubRegistry


def _load_module_from_source(tmp_path: Path, name: str, source: str):
    path = tmp_path / f"{name}.py"
    path.write_text(source, encoding="utf-8")
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except Exception:
        sys.modules.pop(name, None)
        raise
    return module


# ---------------------------------------------------------------------------
# _extract_shapes_from_annotation_str
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw_ann", "expected"),
    [
        ('Annotated[FakeArray, Shape("N", "M")]', [Shape("N", "M")]),
        ('typing.Annotated[FakeArray, guarantees.Shape(+3, "N")]', [Shape(3, "N")]),
        ("Annotated[FakeArray, Shape()]", [Shape()]),
        (
            'Annotated[FakeArray, "tag", Shape("N"), Shape(4)]',
            [Shape("N"), Shape(4)],
        ),
        ('Annotated[FakeArray, Shape("N + 1")]', [Shape("N + 1")]),
    ],
)
def test_extract_shapes_from_annotation_str_valid(
    raw_ann: str, expected: list[Shape]
) -> None:
    assert _extract_shapes_from_annotation_str(raw_ann) == expected


@pytest.mark.parametrize(
    "raw_ann",
    [
        "Annotated[",
        "Annotated[FakeArray, Shape('N')]\x00",
        "list[Shape('N')]",
        "Annotated[FakeArray]",
        "Annotated[FakeArray, Shape(n=3)]",
        "Annotated[FakeArray, Shape(True)]",
        "Annotated[FakeArray, Shape(False)]",
        "Annotated[FakeArray, Shape(-1)]",
        "Annotated[FakeArray, Shape(N)]",
        "Annotated[FakeArray, Shape(1.5)]",
        "Annotated[FakeArray, Other('N')]",
        "Annotated[FakeArray, 'Shape(\"N\")']",
    ],
)
def test_extract_shapes_from_annotation_str_rejects_invalid(raw_ann: str) -> None:
    assert _extract_shapes_from_annotation_str(raw_ann) == []


# ---------------------------------------------------------------------------
# Runtime Shape enforcement when get_type_hints fails
# ---------------------------------------------------------------------------


def test_runtime_shape_requires_with_future_annotations_and_type_checking_import(
    tmp_path: Path,
) -> None:
    mod_name = "_test_future_shape_mod"
    src = """
from __future__ import annotations
from typing import TYPE_CHECKING, Annotated
from guarantees import Shape, enforce_runtime, requires

if TYPE_CHECKING:
    class FakeArray:
        shape: tuple[int, ...]

@enforce_runtime
@requires(lambda N, M: N > 0 and M > 0)
def identity(x: Annotated[FakeArray, Shape("N", "M")]) -> FakeArray:
    return x
"""
    try:
        mod = _load_module_from_source(tmp_path, mod_name, src)
        valid = SimpleNamespace(shape=(2, 3))
        assert mod.identity(valid) is valid

        empty = SimpleNamespace(shape=(0, 3))
        with pytest.raises(GuaranteeViolationError) as exc_info:
            mod.identity(empty)
        assert "Shape-dimension precondition predicate returned False." in str(exc_info.value)
        assert "does not match function signature" not in str(exc_info.value)

        wrong_rank = SimpleNamespace(shape=(2,))
        with pytest.raises(GuaranteeViolationError) as rank_exc:
            mod.identity(wrong_rank)
        assert "does not have a runtime shape matching" in str(rank_exc.value)
    finally:
        sys.modules.pop(mod_name, None)


def test_runtime_shape_requires_on_local_function_with_unresolvable_alias() -> None:
    local_alias = object

    @enforce_runtime
    @requires(lambda N: N > 0)
    def take_vector(x: Annotated[local_alias, Shape("N")]) -> int:  # type: ignore[valid-type]
        return len(x.shape)

    assert take_vector(SimpleNamespace(shape=(4,))) == 1
    with pytest.raises(GuaranteeViolationError) as exc_info:
        take_vector(SimpleNamespace(shape=(0,)))
    assert "Shape-dimension precondition predicate returned False." in str(exc_info.value)


def test_runtime_non_shape_requires_still_enforced_when_type_hints_fail(
    tmp_path: Path,
) -> None:
    mod_name = "_test_future_non_shape_mod"
    src = """
from __future__ import annotations
from typing import TYPE_CHECKING
from guarantees import enforce_runtime, requires

if TYPE_CHECKING:
    class UnresolvedReturn: ...

@enforce_runtime
@requires(lambda x: x > 0)
def positive(x: int) -> UnresolvedReturn:
    return x  # type: ignore[return-value]
"""
    try:
        mod = _load_module_from_source(tmp_path, mod_name, src)
        assert mod.positive(3) == 3
        with pytest.raises(GuaranteeViolationError) as exc_info:
            mod.positive(0)
        assert "Precondition predicate returned False." in str(exc_info.value)
    finally:
        sys.modules.pop(mod_name, None)


def test_runtime_mixed_non_string_and_unresolvable_annotations_enforces_shape() -> None:
    @requires(lambda N: N >= 2)
    def check_vec(x) -> int:
        return x.shape[0]

    # Direct non-string Annotated object paired with an unresolvable string return
    # annotation forces get_type_hints to raise while leaving x's annotation live.
    check_vec.__annotations__ = {
        "x": Annotated[object, Shape("N")],
        "return": "MissingType",
    }
    wrapped = enforce_runtime(check_vec)

    assert wrapped(SimpleNamespace(shape=(3,))) == 3
    with pytest.raises(GuaranteeViolationError) as exc_info:
        wrapped(SimpleNamespace(shape=(1,)))
    assert "Shape-dimension precondition predicate returned False." in str(exc_info.value)


# ---------------------------------------------------------------------------
# Missing stub paths in pyproject.toml, CLI, and StubRegistry / engine API
# ---------------------------------------------------------------------------


def test_from_project_rejects_missing_stub_path(tmp_path: Path) -> None:
    (tmp_path / "pyproject.toml").write_text(
        '[tool.guarantees]\nstub_paths = ["does_not_exist"]\n',
        encoding="utf-8",
    )
    with pytest.raises(ConfigError, match="does_not_exist"):
        AnalyzerConfig.from_project(tmp_path)


def test_from_project_accepts_existing_stub_path(tmp_path: Path) -> None:
    stubs_dir = tmp_path / "my_stubs"
    stubs_dir.mkdir()
    (tmp_path / "pyproject.toml").write_text(
        '[tool.guarantees]\nstub_paths = ["my_stubs"]\n',
        encoding="utf-8",
    )
    cfg = AnalyzerConfig.from_project(tmp_path)
    assert cfg.project_stub_paths == (stubs_dir.resolve(),)


def test_cli_missing_pyproject_stub_path_matches_missing_cli_stub_path(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    mod = tmp_path / "sample.py"
    mod.write_text("def f(x: int) -> int:\n    return x\n", encoding="utf-8")

    # Control: missing CLI --stubs path exits with EXIT_USAGE_ERROR and Error: on stderr.
    cli_code = main(["check", str(mod), "--stubs", str(tmp_path / "does_not_exist")])
    cli_err = capsys.readouterr().err
    assert cli_code == EXIT_USAGE_ERROR
    assert cli_err.startswith("Error:")

    # Missing pyproject.toml stub_paths matches the same exit code and stderr prefix.
    (tmp_path / "pyproject.toml").write_text(
        '[tool.guarantees]\nstub_paths = ["does_not_exist"]\n',
        encoding="utf-8",
    )
    proj_code = main(["check", str(mod)])
    proj_err = capsys.readouterr().err
    assert proj_code == EXIT_USAGE_ERROR
    assert proj_err.startswith("Error:")
    assert "does_not_exist" in proj_err


def test_direct_api_missing_project_stub_path_warns(tmp_path: Path) -> None:
    mod = tmp_path / "sample.py"
    mod.write_text("def f(x: int) -> int:\n    return x\n", encoding="utf-8")
    missing = tmp_path / "missing_stubs"

    report = analyze_file(mod, config=AnalyzerConfig(project_stub_paths=(missing,)))
    assert any("diagnostic" in w for w in report.warnings)


@pytest.mark.parametrize("tier", ["cli", "project"])
def test_stub_registry_records_diagnostic_for_missing_explicit_tier(
    tmp_path: Path, tier: str
) -> None:
    missing = tmp_path / f"missing_{tier}"
    kwargs = {f"{tier}_dirs": (missing,)}
    registry = StubRegistry.load(**kwargs, include_builtins=False)
    assert len(registry.diagnostics) == 1
    assert tier in registry.diagnostics[0]
    assert str(missing) in registry.diagnostics[0]


def test_stub_registry_does_not_record_diagnostic_for_missing_sibling_dir(
    tmp_path: Path,
) -> None:
    missing = tmp_path / "missing_sibling"
    registry = StubRegistry.load(sibling_dirs=(missing,), include_builtins=False)
    assert registry.diagnostics == ()
