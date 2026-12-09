"""Loader and single-precedence registry for ``.guarantees.pyi`` stub files."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

from guarantees.analyzer.parser import ParsedFunction, ParsedGuarantee, parse_file
from guarantees.specs import GuaranteeKind

_LOG = logging.getLogger(__name__)
_BUILTINS_STUBS_DIR = Path(__file__).parent / "builtins_stubs"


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
        container_mods = ("list", "dict", "set", "str", "tuple", "bytes")
        if file_msgs:
            # Block this module from silently falling back to lower-precedence stubs
            # (e.g. a syntax-invalid CLI `math.guarantees.pyi` must shadow bundled math).
            file_reason = "; ".join(file_msgs)
            self._invalid_modules.setdefault(parsed.module_name, file_reason)
            if parsed.module_name in container_mods:
                self._invalid_modules.setdefault(f"builtins.{parsed.module_name}", file_reason)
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
            if canonical not in self._entries:
                self._entries[canonical] = entry
            # Keep builtin container aliases consistent between `list.m` and `builtins.list.m`.
            if parsed.module_name == "builtins" and "." in fn.qualname:
                if fn.qualname not in self._entries and self._module_invalid_reason(fn.qualname) is None:
                    self._entries[fn.qualname] = entry
            elif parsed.module_name in container_mods:
                b_key = f"builtins.{canonical}"
                if b_key not in self._entries and self._module_invalid_reason(b_key) is None:
                    self._entries[b_key] = entry

    def _module_blocked(self, module_name: str) -> bool:
        if module_name in self._invalid_modules:
            return True
        if module_name in ("list", "dict", "set", "str", "tuple", "bytes"):
            return "builtins" in self._invalid_modules or f"builtins.{module_name}" in self._invalid_modules
        return False

    def _module_invalid_reason(self, canonical_name: str | None) -> str | None:
        if not canonical_name or not self._invalid_modules:
            return None
        parts = canonical_name.split(".")
        for end in range(len(parts) - 1, 0, -1):
            prefix = ".".join(parts[:end])
            reason = self._invalid_modules.get(prefix)
            if reason is not None:
                return reason
        if not canonical_name.startswith("builtins."):
            head = parts[0]
            if head in ("list", "dict", "set", "str", "tuple", "bytes") and "builtins" in self._invalid_modules:
                return self._invalid_modules["builtins"]
        else:
            short = canonical_name[len("builtins.") :]
            short_parts = short.split(".")
            for end in range(len(short_parts) - 1, 0, -1):
                prefix = ".".join(short_parts[:end])
                reason = self._invalid_modules.get(prefix)
                if reason is not None:
                    return reason
        return None

    def _resolve(self, canonical_name: str | None) -> StubEntry | None:
        if not canonical_name:
            return None
        direct = self._entries.get(canonical_name)
        if direct is not None:
            return direct
        if not canonical_name.startswith("builtins."):
            return self._entries.get(f"builtins.{canonical_name}")
        short = canonical_name[len("builtins.") :]
        return self._entries.get(short)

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
