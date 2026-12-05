"""Configuration objects and pyproject.toml loader for guarantees.analyzer."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any


class FailOn(Enum):
    """CLI failure threshold policy."""

    INCONCLUSIVE = "inconclusive"
    REFUTED = "refuted"


@dataclass(frozen=True)
class AnalyzerConfig:
    """Explicit analyzer configuration passed through all verification stages."""

    stub_paths: tuple[Path, ...] = ()
    project_stub_paths: tuple[Path, ...] = ()
    timeout_ms: int = 5_000
    bmc_depth: int = 16
    fail_on: FailOn = FailOn.INCONCLUSIVE
    allow_exec: bool = False
    infer_private_helpers: bool = True
    only_guarantees: frozenset[str] = frozenset()
    only_functions: frozenset[str] = frozenset()
    sprt_max_steps: int = 50_000

    @classmethod
    def from_project(
        cls,
        start_dir: Path | None = None,
        *,
        stub_paths: tuple[Path, ...] = (),
        timeout_ms: int | None = None,
        bmc_depth: int | None = None,
        fail_on: FailOn | None = None,
        allow_exec: bool = False,
        only_guarantees: frozenset[str] = frozenset(),
        only_functions: frozenset[str] = frozenset(),
    ) -> AnalyzerConfig:
        raw, root = load_project_config(start_dir)
        proj_stubs = tuple(
            (root / p).resolve() for p in raw.get("stub_paths", []) if isinstance(p, str)
        )
        raw_fail_on = raw.get("fail_on")
        resolved_fail_on = fail_on or (
            FailOn(raw_fail_on) if raw_fail_on in ("inconclusive", "refuted") else FailOn.INCONCLUSIVE
        )
        resolved_timeout = timeout_ms if timeout_ms is not None else int(raw.get("timeout_ms", 5_000))
        resolved_bmc = bmc_depth if bmc_depth is not None else int(raw.get("bmc_depth", 16))
        infer_private = bool(raw.get("infer_private_helpers", True))
        sprt_steps = int(raw.get("sprt_max_steps", 50_000))
        return cls(
            stub_paths=stub_paths,
            project_stub_paths=proj_stubs,
            timeout_ms=max(1, resolved_timeout),
            bmc_depth=max(0, resolved_bmc),
            fail_on=resolved_fail_on,
            allow_exec=allow_exec,
            infer_private_helpers=infer_private,
            only_guarantees=only_guarantees,
            only_functions=only_functions,
            sprt_max_steps=max(100, sprt_steps),
        )


def load_project_config(start_dir: Path | None = None) -> tuple[dict[str, Any], Path]:
    """Locate the nearest ``pyproject.toml`` and read its ``[tool.guarantees]`` table."""
    cur = (start_dir or Path.cwd()).resolve()
    for directory in (cur, *cur.parents):
        candidate = directory / "pyproject.toml"
        if candidate.is_file():
            try:
                data = tomllib.loads(candidate.read_text(encoding="utf-8"))
            except (OSError, tomllib.TOMLDecodeError):
                return ({}, directory)
            tool = data.get("tool", {})
            section = tool.get("guarantees", {}) if isinstance(tool, dict) else {}
            if isinstance(section, dict):
                return (section, directory)
            return ({}, directory)
    return ({}, cur)
