"""Loader and single-precedence registry for ``.guarantees.pyi`` stub files."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

from guarantees.analyzer.parser import ParsedFunction, ParsedGuarantee, parse_file
from guarantees.specs import GuaranteeKind

_LOG = logging.getLogger(__name__)
_BUILTINS_STUBS_DIR = Path(__file__).parent / "builtins_stubs"
_CONTAINER_TYPES: frozenset[str] = frozenset(
    {"list", "dict", "set", "frozenset", "str", "tuple", "bytes", "bytearray"}
)


def _registry_key(name: str) -> str:
    """Normalize a stub or module name to a single registry key.

    Builtin container methods have two spellings (``list.append`` and
    ``builtins.list.append``); both map to the ``builtins.``-qualified form so
    precedence is decided once per method regardless of which spelling a stub
    file or caller uses.
    """
    head = name.split(".", 1)[0]
    return f"builtins.{name}" if head in _CONTAINER_TYPES else name


def _name_prefixes(key: str) -> list[str]:
    """Return ``key`` and each enclosing dotted prefix, innermost first."""
    parts = key.split(".")
    return [".".join(parts[:end]) for end in range(len(parts), 0, -1)]


@dataclass(frozen=True, slots=True)
class StubEntry:
    """Trusted external guarantee signature loaded from a ``.guarantees.pyi`` file.

    ``invalid_reason`` is set when the stub declaration produced parse
    diagnostics (for example a malformed decorator that the parser dropped).
    Such entries are never trusted as axioms: :meth:`StubRegistry.lookup`
    returns ``None`` for them, while still shadowing lower-precedence stubs so
    a broken override cannot silently fall back to a weaker contract.
    """

    canonical_name: str
    function: ParsedFunction
    source_file: str
    precedence_tier: str  # "cli" | "project" | "sibling" | "builtin"
    invalid_reason: str | None = None

    @property
    def guarantees(self) -> tuple[ParsedGuarantee, ...]:
        return self.function.guarantees

    def has(self, kind: GuaranteeKind) -> bool:
        return any(g.kind is kind for g in self.guarantees)

    def get(self, kind: GuaranteeKind) -> tuple[ParsedGuarantee, ...]:
        return tuple(g for g in self.guarantees if g.kind is kind)

    def sanitizer_sinks(self) -> frozenset[str]:
        return frozenset(
            g.sink for g in self.guarantees if g.kind is GuaranteeKind.SANITIZER and g.sink
        )

    def sink_kinds(self) -> frozenset[str]:
        return frozenset(
            g.sink for g in self.guarantees if g.kind is GuaranteeKind.SINK and g.sink
        )


class StubRegistry:
    """Lookup table for external stub definitions following explicit precedence.

    Precedence (highest to lowest):
    1. CLI ``--stubs`` directories (in supplied order)
    2. Project ``pyproject.toml`` ``[tool.guarantees].stub_paths``
    3. Sibling ``*.guarantees.pyi`` files next to analyzed modules
    4. Bundled stdlib stubs shipped in ``guarantees.analyzer.builtins_stubs``
    """

    def __init__(self) -> None:
        self._entries: dict[str, StubEntry] = {}
        self._invalid_modules: dict[str, str] = {}
        self._diagnostics: list[str] = []

    @classmethod
    def load(
        cls,
        *,
        cli_dirs: tuple[Path, ...] = (),
        project_dirs: tuple[Path, ...] = (),
        sibling_dirs: tuple[Path, ...] = (),
        include_builtins: bool = True,
    ) -> StubRegistry:
        registry = cls()
        tiers: list[tuple[str, tuple[Path, ...]]] = [
            ("cli", cli_dirs),
            ("project", project_dirs),
            ("sibling", sibling_dirs),
        ]
        if include_builtins and _BUILTINS_STUBS_DIR.is_dir():
            tiers.append(("builtin", (_BUILTINS_STUBS_DIR,)))

        seen_files: set[Path] = set()
        for tier_name, dirs in tiers:
            for root in dirs:
                if not root.exists():
                    if tier_name in ("cli", "project"):
                        msg = f"Configured {tier_name} stub path does not exist: {root}"
                        _LOG.info(msg)
                        registry._diagnostics.append(msg)
                    else:
                        _LOG.debug("Stub path does not exist (%s): %s", tier_name, root)
                    continue
                if root.is_file():
                    files = [root]
                else:
                    # Sibling dirs scan non-recursively next to analyzed files;
                    # explicit CLI/project/builtin roots scan recursively.
                    globber = root.glob if tier_name == "sibling" else root.rglob
                    files = sorted(f for f in globber("*.guarantees.pyi") if f.is_file())
                for stub_file in files:
                    resolved = stub_file.resolve()
                    if resolved in seen_files:
                        continue
                    seen_files.add(resolved)
                    registry._load_stub_file(resolved, tier_name)
        return registry

    def _load_stub_file(self, path: Path, tier: str) -> None:
        parsed = parse_file(path, is_stub=True)
        file_msgs: list[str] = []
        for diag in parsed.diagnostics:
            msg = f"Stub diagnostic in {path.name}:{diag.location.line}: {diag.message}"
            _LOG.info(msg)
            self._diagnostics.append(msg)
            file_msgs.append(msg)
        if file_msgs:
            # Block this module from silently falling back to lower-precedence stubs
            # (e.g. a syntax-invalid CLI `math.guarantees.pyi` must shadow bundled math).
            file_reason = "; ".join(file_msgs)
            self._invalid_modules.setdefault(_registry_key(parsed.module_name), file_reason)
            for fn in parsed.functions:
                for diag in fn.diagnostics:
                    msg = (
                        f"Stub diagnostic in {path.name}:{diag.location.line} "
                        f"({fn.qualname}): {diag.message}"
                    )
                    _LOG.info(msg)
                    self._diagnostics.append(msg)
            return
        if self._module_blocked(parsed.module_name):
            return
        seen_in_file: set[str] = set()
        for fn in parsed.functions:
            fn_msgs: list[str] = []
            for diag in fn.diagnostics:
                msg = (
                    f"Stub diagnostic in {path.name}:{diag.location.line} "
                    f"({fn.qualname}): {diag.message}"
                )
                _LOG.info(msg)
                self._diagnostics.append(msg)
                fn_msgs.append(msg)
            canonical = f"{parsed.module_name}.{fn.qualname}"
            if canonical in seen_in_file:
                msg = (
                    f"Duplicate stub definition for `{canonical}` in "
                    f"{path.name}:{fn.location.line}; keeping first definition."
                )
                _LOG.info(msg)
                self._diagnostics.append(msg)
                continue
            seen_in_file.add(canonical)
            entry = StubEntry(
                canonical_name=canonical,
                function=fn,
                source_file=str(path),
                precedence_tier=tier,
                invalid_reason="; ".join(fn_msgs) if fn_msgs else None,
            )
            if self._module_invalid_reason(canonical) is not None:
                continue
            # One registry key per method: `list.append`, `builtins.list.append`, and a
            # `builtins.list` module stub all resolve to the same highest-precedence entry.
            self._entries.setdefault(_registry_key(canonical), entry)

    def _module_blocked(self, module_name: str) -> bool:
        return any(p in self._invalid_modules for p in _name_prefixes(_registry_key(module_name)))

    def _module_invalid_reason(self, canonical_name: str | None) -> str | None:
        if not canonical_name or not self._invalid_modules:
            return None
        for prefix in _name_prefixes(_registry_key(canonical_name))[1:]:
            reason = self._invalid_modules.get(prefix)
            if reason is not None:
                return reason
        return None

    def _resolve(self, canonical_name: str | None) -> StubEntry | None:
        if not canonical_name:
            return None
        return self._entries.get(_registry_key(canonical_name))

    def lookup(self, canonical_name: str | None) -> StubEntry | None:
        """Return the trusted stub for ``canonical_name``, or ``None`` if absent or invalid."""
        entry = self._resolve(canonical_name)
        if entry is not None:
            return None if entry.invalid_reason is not None else entry
        return None

    def invalid_reason(self, canonical_name: str | None) -> str | None:
        """Return the diagnostic text when the highest-precedence stub is malformed."""
        entry = self._resolve(canonical_name)
        if entry is not None:
            return entry.invalid_reason
        return self._module_invalid_reason(canonical_name)

    @property
    def diagnostics(self) -> tuple[str, ...]:
        return tuple(self._diagnostics)


def format_stub_hint(callee: str) -> str:
    """Render an actionable ``.guarantees.pyi`` stub template for an unknown callee."""
    parts = callee.split(".")
    if len(parts) >= 2:
        mod_file = f"{'.'.join(parts[:-1])}.guarantees.pyi"
        fn_name = parts[-1]
        return (
            f"Add a stub declaration for `{callee}` in `{mod_file}`, e.g.:\n"
            f"  @pure\n  def {fn_name}(...) -> ...: ..."
        )
    return (
        f"Decorate `{callee}` with explicit guarantees, rename it to a private helper "
        f"`_{callee}` for same-module inference, or declare it in a `.guarantees.pyi` stub."
    )
