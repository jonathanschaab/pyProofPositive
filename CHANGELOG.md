# Changelog

All notable changes to `pyProofPositive` (`guarantees`) are documented here.

## [0.1.0] - 2026-12-05

### Added
- **Zero-dependency runtime package (`guarantees`)**:
  - All 20 guarantee decorators across 6 categories (`@requires`, `@ensures`, `@returns`, `@no_raise`, `@terminates`, `@complexity`, `@percentile_complexity`, `@max_memory`, `@pure`, `@read_only`, `@no_io`, `@non_blocking`, `@thread_safe`, `@no_leak`, `@sanitized`, `@constant_time`, `@idempotent`, `@monotonic`, `@anti_monotonic`, `@deterministic`, `@roundtrip`, `@no_nan_or_inf`, `@preserves_shape`, `@broadcast_safe`), plus `@input_dist`, `@sanitizer`, and stub effect markers (`@io`, `@impure`, `@blocking`, `@nondeterministic`, `@sink`).
  - Direct metadata storage on `fn.__guarantees__` (accessible via `get_guarantees(fn)`), zero-cost no-op default and unconditional no-op under `PYTHONOPTIMIZE=1` (`python -O`).
  - Explicit opt-in runtime contract checking via `GUARANTEES_RUNTIME_CHECK=1` (in debug mode) or `enforce_runtime(fn)`.
  - Symbolic `BigO` / `O(...)` parser and partial order, stdlib-only probability `Distribution` descriptors, and `Shape(...)` annotations for `typing.Annotated`.
- **Static verification engine & CLI (`guarantees.analyzer`, optional `[analyzer]` extra requiring `z3-solver`)**:
  - Tri-state reporting (`VERIFIED`, `REFUTED`, `INCONCLUSIVE`) with explicit `ProofBasis`, `ReasonCode`, `Counterexample`, and actionable `Hint` records in text and JSON (`schema_version: "1.0"`).
  - Token-based `# decreases:` and `# invariant:` comment parser and aligner.
  - Unified `ScopeResolver` backed by `symtable` with symmetric binding and builtin/decorator shadowing guards across all Python binding constructs.
  - `.guarantees.pyi` stub loader with explicit precedence (CLI `--stubs` > `pyproject.toml` > sibling > 16 bundled stdlib stubs).
  - Stage 2 verifiable subset gatekeeper with automatic same-module inference for undecorated private `_helper` functions.
  - Stage 3 SSA CFG lowering (`lower_to_ssa`) with ghost `__ticks`, `__bytes_allocated`, and `__taint_bits` instrumentation and variable renaming (`clone_renamed`).
  - Stage 4 backends: bottom-up call-graph effect checker (alias-aware), concurrency & lock-order cycle checker, information-flow security checker (`@sanitized` must-analysis, explicit/implicit taint with Z3 refinement), single-run Z3 backend with exact Python floor division/modulo, negative indexing, IEEE-754 `FPSort(11, 53)`, inductive loop VCs, and BMC-guarded refutation, resource backend (`@terminates`, `@complexity`, `@max_memory`), 2-way self-composition Z3 backend, symbolic probability mass + seeded Wald SPRT engine (safe pure step-capped interpreter by default, optional `--allow-exec`), and symbolic tensor shape/broadcast Z3 backend.
  - CLI `guarantees check` defaulting to `--fail-on inconclusive` (exit codes: `0` pass, `1` refuted, `2` inconclusive, `3` usage error).
- **Documentation**:
  - `README.md` quickstart and guarantee catalog.
  - `docs/soundness.md` detailing exact Python SMT encodings, cost tables, trust assumptions, and residual unsoundness.
