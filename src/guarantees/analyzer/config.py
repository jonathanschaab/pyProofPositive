"""Configuration objects and strict pyproject.toml loader for guarantees.analyzer."""

from __future__ import annotations

import os
import tomllib
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from guarantees.analyzer.results import FailOn

_KNOWN_CONFIG_KEYS = frozenset(
    {
        "stub_paths",
        "timeout_ms",
        "bmc_depth",
        "fail_on",
        "infer_private_helpers",
        "sprt_max_steps",
    }
)


class ConfigError(ValueError):
    """Raised when ``[tool.guarantees]`` or explicit configuration values are invalid."""


def _require_strict_int(value: Any, key: str, *, minimum: int, source: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(
            f"Invalid {source} setting '{key}': expected integer, got {type(value).__name__} ({value!r})."
        )
    if value < minimum:
        raise ConfigError(
            f"Invalid {source} setting '{key}': expected integer >= {minimum}, got {value}."
        )
    return value


def _require_strict_bool(value: Any, key: str, *, source: str) -> bool:
    if not isinstance(value, bool):
        raise ConfigError(
            f"Invalid {source} setting '{key}': expected boolean, got {type(value).__name__} ({value!r})."
        )
    return value


def _require_stub_paths(value: Any, root: Path, *, source: str) -> tuple[Path, ...]:
    if not isinstance(value, list):
        raise ConfigError(
            f"Invalid {source} setting 'stub_paths': expected list of path strings, "
            f"got {type(value).__name__}."
        )
    paths: list[Path] = []
    for idx, entry in enumerate(value):
        if not isinstance(entry, str) or not entry.strip():
            raise ConfigError(
                f"Invalid {source} setting 'stub_paths[{idx}]': expected non-empty string, "
                f"got {entry!r}."
            )
        resolved = (root / entry).resolve()
        if not resolved.exists():
            raise ConfigError(
                f"Invalid {source} setting 'stub_paths[{idx}]': "
                f"path not found: {entry!r} (resolved to {resolved})."
            )
        paths.append(resolved)
    return tuple(paths)


def _require_fail_on(value: Any, *, source: str) -> FailOn:
    if isinstance(value, FailOn):
        return value
    if isinstance(value, str):
        try:
            return FailOn(value)
        except ValueError as exc:
            raise ConfigError(
                f"Invalid {source} setting 'fail_on': {value!r}; "
                "expected 'inconclusive' or 'refuted'."
            ) from exc
    raise ConfigError(
        f"Invalid {source} setting 'fail_on': expected 'inconclusive' or 'refuted', "
        f"got {type(value).__name__}."
    )


def find_config_start_dir(paths: Sequence[Path]) -> Path:
    """Choose the deepest shared directory covering ``paths`` for config discovery."""
    if not paths:
        return Path.cwd().resolve()
    dirs = [p.resolve().parent if p.resolve().is_file() else p.resolve() for p in paths]
    if len(dirs) == 1:
        return dirs[0]
    try:
        common = Path(os.path.commonpath([str(d) for d in dirs]))
    except ValueError:
        return dirs[0]
    return common if common.is_dir() else common.parent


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
        cfg_file = str(root / "pyproject.toml")

        unknown_keys = sorted(set(raw) - _KNOWN_CONFIG_KEYS)
        if unknown_keys:
            raise ConfigError(
                f"Unknown key(s) in [tool.guarantees] ({cfg_file}): {', '.join(unknown_keys)}."
            )

        proj_stubs = (
            _require_stub_paths(raw["stub_paths"], root, source=cfg_file)
            if "stub_paths" in raw
            else ()
        )

        if fail_on is not None:
            resolved_fail_on = _require_fail_on(fail_on, source="CLI/API")
        elif "fail_on" in raw:
            resolved_fail_on = _require_fail_on(raw["fail_on"], source=cfg_file)
        else:
            resolved_fail_on = FailOn.INCONCLUSIVE

        if timeout_ms is not None:
            resolved_timeout = _require_strict_int(
                timeout_ms, "timeout_ms", minimum=1, source="CLI/API"
            )
        elif "timeout_ms" in raw:
            resolved_timeout = _require_strict_int(
                raw["timeout_ms"], "timeout_ms", minimum=1, source=cfg_file
            )
        else:
            resolved_timeout = 5_000

        if bmc_depth is not None:
            resolved_bmc = _require_strict_int(bmc_depth, "bmc_depth", minimum=0, source="CLI/API")
        elif "bmc_depth" in raw:
            resolved_bmc = _require_strict_int(
                raw["bmc_depth"], "bmc_depth", minimum=0, source=cfg_file
            )
        else:
            resolved_bmc = 16

        infer_private = (
            _require_strict_bool(
                raw["infer_private_helpers"], "infer_private_helpers", source=cfg_file
            )
            if "infer_private_helpers" in raw
            else True
        )
        sprt_steps = (
            _require_strict_int(raw["sprt_max_steps"], "sprt_max_steps", minimum=100, source=cfg_file)
            if "sprt_max_steps" in raw
            else 50_000
        )

        return cls(
            stub_paths=stub_paths,
            project_stub_paths=proj_stubs,
            timeout_ms=resolved_timeout,
            bmc_depth=resolved_bmc,
            fail_on=resolved_fail_on,
            allow_exec=allow_exec,
            infer_private_helpers=infer_private,
            only_guarantees=only_guarantees,
            only_functions=only_functions,
            sprt_max_steps=sprt_steps,
        )


def load_project_config(start_dir: Path | None = None) -> tuple[dict[str, Any], Path]:
    """Locate the nearest ``pyproject.toml`` and return its ``[tool.guarantees]`` table.

    Raises :class:`ConfigError` if the discovered file cannot be decoded as UTF-8,
    contains malformed TOML, or defines a non-table ``[tool.guarantees]`` entry.
    """
    cur = (start_dir or Path.cwd()).resolve()
    for directory in (cur, *cur.parents):
        candidate = directory / "pyproject.toml"
        if candidate.is_file():
            try:
                text = candidate.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError) as exc:
                raise ConfigError(f"Could not read configuration file {candidate}: {exc}") from exc
            try:
                data = tomllib.loads(text)
            except tomllib.TOMLDecodeError as exc:
                raise ConfigError(f"Malformed TOML in {candidate}: {exc}") from exc
            tool = data.get("tool")
            if tool is None:
                return ({}, directory)
            if not isinstance(tool, dict):
                raise ConfigError(
                    f"Invalid [tool] table in {candidate}: expected table, got {type(tool).__name__}."
                )
            section = tool.get("guarantees")
            if section is None:
                return ({}, directory)
            if not isinstance(section, dict):
                raise ConfigError(
                    f"Invalid [tool.guarantees] in {candidate}: expected table, "
                    f"got {type(section).__name__}."
                )
            return (section, directory)
    return ({}, cur)
