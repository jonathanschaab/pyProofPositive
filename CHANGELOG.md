# Changelog

All notable changes to `pyProofPositive` (`guarantees`) are documented here.

## [0.1.0] - 2026-12-05

### Added
- **Zero-dependency runtime package (`guarantees`)**:
  - 24 guarantee decorators across 6 categories (`@requires`, `@ensures`, `@returns`, `@no_raise`, `@terminates`, `@complexity`, `@percentile_complexity`, `@max_memory`, `@pure`, `@read_only`, `@no_io`, `@non_blocking`, `@thread_safe`, `@no_leak`, `@sanitized`, `@constant_time`, `@idempotent`, `@monotonic`, `@anti_monotonic`, `@deterministic`, `@roundtrip`, `@no_nan_or_inf`, `@preserves_shape`, `@broadcast_safe`), plus 2 auxiliary decorators (`@input_dist`, `@sanitizer`) and 5 stub effect markers (`@io`, `@impure`, `@blocking`, `@nondeterministic`, `@sink`) -- 31 decorators total.
  - Direct metadata storage on `fn.__guarantees__` (accessible via `get_guarantees(fn)`), exported `GuaranteeSpec` dataclasses, `UNSET` sentinel, and shared default SPRT parameters (`DEFAULT_SPRT_ALPHA`, `DEFAULT_SPRT_BETA`, `DEFAULT_SPRT_DELTA`, `DEFAULT_SPRT_MAX_SAMPLES`, `DEFAULT_SPRT_SEED`).
  - Zero-cost no-op default and unconditional no-op under `PYTHONOPTIMIZE=1` (`python -O`).
  - Opt-in single-call runtime contract checks via `GUARANTEES_RUNTIME_CHECK=1` (in debug mode) or `enforce_runtime(fn)` enforcing 6 guarantees (`@requires`, `@ensures`, `@returns`, `@no_raise`, `@no_nan_or_inf`, `@preserves_shape`), with secret-parameter redaction and pickle support on `GuaranteeViolationError`.
  - Symbolic `BigO` / `O(...)` parser and partial order, stdlib-only probability `Distribution` descriptors (`Uniform`, `DiscreteUniform`, `Bernoulli`, `Categorical`, `Normal`, `Geometric`, `ListDist`, `JointDist`), and immutable `Shape(...)` annotations for `typing.Annotated`.
- **Static verification engine & CLI (`guarantees.analyzer`, optional `[analyzer]` extra requiring `z3-solver`)**:
  - Tri-state reporting (`VERIFIED`, `REFUTED`, `INCONCLUSIVE`) with immutable `CheckResult` and `Counterexample` records, `FailOn` (`StrEnum`), `ConfigError`, explicit `ProofBasis`, `ReasonCode`, and actionable `Hint` entries in ASCII-safe text and strict RFC 8259 JSON (`schema_version: "1.0"`).
  - Token-based `# decreases:` and `# invariant:` comment parser with single-owner innermost-first loop alignment and PEP 263 source encoding support.
  - Lexical scope analysis backed by `symtable` with symmetric binding tracking and builtin/decorator shadowing guards across all Python binding constructs, comprehensions, lambdas, and package-relative imports.
  - `.guarantees.pyi` stub loader with strict precedence (CLI `--stubs` > `pyproject.toml` > sibling > 16 bundled stdlib stubs) and per-function diagnostic propagation; malformed stub declarations are never trusted and calls through them are reported `INCONCLUSIVE` (`INVALID_SPEC`).
  - Stage 2 verifiable subset gatekeeper enforcing dunder/reflection guards, exception-swallow checks, decorator/annotation validation, and automatic same-module inference for undecorated private `_helper` functions.
  - Stage 3 immutable SSA control-flow graph (`SSACFG`) lowering with explicit normal/exceptional/cleanup edges, loop and exit phi-nodes, non-mutating lexical renaming for self-composition, and lazy-aware ghost resource instrumentation consumed directly by all Stage 4 backends.
  - Stage 4 verification backends:
    - Flow-sensitive call-graph effect checker with per-guarantee unknown buckets and shallow/deep alias separation.
    - Concurrency checker with must/may lockset analysis across normal and exceptional exits, strict mutex typing (`threading.Lock`/`RLock`), and multi-SCC lock-order cycle detection.
    - Information-flow security checkers (`@sanitized` must-analysis with `@sanitizer(sink, *, arg=None)` targeting and sanitization demotion; explicit/implicit `@no_leak` and `@constant_time` taint with post-dominator control dependence and Z3 refinement).
    - Single-run Z3 SMT backend with exact Python floor division/modulo, negative indexing, IEEE-754 `FPSort(11, 53)` with `RealSort` cross-type `int`/`float` comparison and single-rounded `int / int`, structured `try`/`except`/`else`/`finally`, inductive loop VCs, and BMC-guarded refutation.
    - Split resource backends (`@terminates`, `@complexity`, `@max_memory`) with receiver-aware primitive cost tables and conservative 64-bit CPython 3.11-3.14 memory bounds.
    - 2-way relational self-composition Z3 backend using renamed SSA CFGs with BMC fallback, exception-channel equivalence, observational float equality, and Python lexicographic tuple ordering.
    - Probabilistic complexity backend combining exact `Fraction` probability mass partitioning and seeded Wald SPRT over a step-capped SSA interpreter (with optional `--allow-exec` traced fallback).
    - Symbolic tensor shape and broadcasting Z3 backend over SSA CFG paths.
  - CLI `guarantees check` (and `python -m guarantees.analyzer check`) defaulting to `--fail-on inconclusive` with strict `[tool.guarantees]` validation (exit codes: `0` pass, `1` refuted, `2` inconclusive, `3` usage/config error).
- **Documentation**:
  - `README.md` quickstart, CLI flags, unified decorator signatures, and full 31-decorator catalog.
  - `docs/soundness.md` detailing exact Python SMT encodings, cost tables, trust assumptions, and residual soundness disclosures.
