# pyProofPositive (`guarantees`)

A lightweight, Python-native static guarantee verification library and CLI analyzer. Attach formal behavioral, resource, purity, concurrency, security, relational, and numerical guarantees to Python functions and verify them statically into one of three deterministic outcomes:

- **`VERIFIED`** -- Mathematically proved across all valid inputs permitted by PEP 484 type hints and `@requires` preconditions (or accepted via Wald SPRT, labeled `VERIFIED (Statistically Verified)` with `proof_basis: "STATISTICAL_SPRT"`).
- **`REFUTED`** -- Concrete execution path, static trace, or Z3 counterexample model violating the guarantee, including exact line number and inputs.
- **`INCONCLUSIVE`** -- Code falls outside the verifiable subset, calls an unstubbed external function, lacks a loop invariant/`# decreases:` ranking expression, or hits solver limits -- always paired with a `ReasonCode` and actionable refactoring hints.

## Installation

The runtime package `guarantees` has **zero third-party dependencies**:

```bash
pip install pyProofPositive
```

Install the static analyzer and CLI (adds `z3-solver`):

```bash
pip install "pyProofPositive[analyzer]"
```

For local development:

```bash
python -m venv .venv
# POSIX (Linux / macOS)
.venv/bin/python -m pip install -e ".[analyzer,dev]"
# Windows
.venv\Scripts\python -m pip install -e ".[analyzer,dev]"
```

## Quick Example

```python
from guarantees import (
    O,
    complexity,
    max_memory,
    no_raise,
    pure,
    requires,
    returns,
    terminates,
)

@pure
@terminates
@no_raise
@complexity(O("log n"))
@max_memory(bytes=1024)
@requires(lambda arr: all(arr[i] <= arr[i + 1] for i in range(len(arr) - 1)))
@returns(type=int, ge=-1)
def binary_search(arr: list[int], target: int) -> int:
    low, high = 0, len(arr) - 1
    while low <= high:
        # decreases: high - low
        # invariant: 0 <= low and high < len(arr)
        mid = (low + high) // 2
        if arr[mid] == target:
            return mid
        elif arr[mid] < target:
            low = mid + 1
        else:
            high = mid - 1
    return -1
```

Run the CLI verifier (either via the console script or module invocation):

```bash
guarantees --version
guarantees check path/to/module.py
guarantees check path/to/module.py --format json
python -m guarantees.analyzer check path/to/module.py
```

## CLI Options & Exit Codes

```text
guarantees [--version]
guarantees check <paths...>
  --format {text,json}              Output format (JSON includes schema_version: "1.0")
  --stubs <path>                    Stub file or directory (repeatable, highest precedence)
  --timeout-ms <int>                Per-check Z3 timeout in ms (default: 5000)
  --bmc-depth <int>                 Bounded loop unrolling depth for counterexamples (default: 16)
  --fail-on {inconclusive,refuted}  Failure threshold (default: inconclusive)
  --allow-exec                      Allow traced direct Python execution for SPRT fallback
  --only <guarantee>                Filter checks by guarantee name (repeatable; validated)
  --function <name>                 Filter checks by function name, qualname, or canonical name
  --no-color                        Disable ANSI color escapes in text output
  --verbose                         Include check detail metadata and INFO diagnostic logs
```

- Exit `0`: All checks passed threshold.
- Exit `1`: At least one check was `REFUTED`.
- Exit `2`: No check was `REFUTED`, at least one was `INCONCLUSIVE` (when `--fail-on inconclusive`).
- Exit `3`: Usage, invalid `--only` name, non-`.py` explicit file, missing path/stub, or malformed `pyproject.toml` `[tool.guarantees]` configuration error.

Project defaults can be configured under `[tool.guarantees]` in `pyproject.toml` (`stub_paths`, `timeout_ms`, `bmc_depth`, `fail_on`, `infer_private_helpers`, `sprt_max_steps`). Types and bounds are strictly validated (booleans are not accepted for integers, `stub_paths` must be a list of strings, and unknown keys fail with exit `3`).

## Runtime Behavior

- Metadata is stored directly on `fn.__guarantees__` (readable via `get_guarantees(fn)`).
- By default and unconditionally under `PYTHONOPTIMIZE=1` (`python -O`), decorators return the original function unmodified (**zero runtime call overhead**).
- To enable opt-in single-call runtime contract checks in debug/test runs (`__debug__` must be `True`), set `GUARANTEES_RUNTIME_CHECK=1` (truthy values: `1`, `true`, `yes`, `on`) before importing, or wrap explicitly with `enforce_runtime(fn)`.
- Opt-in runtime wrappers enforce **6 of the 24** guarantee decorators: `@requires`, `@ensures`, `@returns`, `@no_raise`, `@no_nan_or_inf`, and `@preserves_shape`. The remaining 18 guarantees (termination, complexity, memory, purity/effects, concurrency, information flow, relational hyperproperties, and broadcasting) are verified statically and kept as attached metadata at runtime.
- Unified decorator keyword parameters (enforced identically at runtime and by the static parser):
  - `@max_memory(*, bytes=...)`
  - `@no_raise(*, allowed=())` (or bare `@no_raise`)
  - `@thread_safe(*, locks=(), lock_order=())` (or bare `@thread_safe`)
  - `@preserves_shape(*, arg=None)` (or bare `@preserves_shape`)
  - `@sanitizer(sink, *, arg=None)`
  - `@sink(sink)`

## Supported Decorators (31 Total)

### 24 Guarantee Decorators (6 Categories)

1. **Correctness, Types & Exceptions (5)**: `@requires`, `@ensures`, `@returns`, `@no_raise`, `@terminates`
2. **Resource & Algorithmic Complexity (3)**: `@complexity`, `@percentile_complexity`, `@max_memory`
3. **Purity & Concurrency Safety (5)**: `@pure`, `@read_only`, `@no_io`, `@non_blocking`, `@thread_safe`
4. **Dataflow & Security (3)**: `@no_leak`, `@sanitized`, `@constant_time`
5. **Relational & Algebraic Hyperproperties (5)**: `@idempotent`, `@monotonic`, `@anti_monotonic`, `@deterministic`, `@roundtrip`
6. **Numerical & Domain Stability (3)**: `@no_nan_or_inf`, `@preserves_shape`, `@broadcast_safe`

### 2 Auxiliary Decorators

- `@input_dist(...)` -- Attaches parameter input distributions for `@percentile_complexity`.
- `@sanitizer(sink, *, arg=None)` -- Declares a trusted sanitizer for `@sanitized` (targeting the named parameter, 0-based non-receiver index, or first non-receiver parameter by default).

### 5 Stub Effect Markers

- `@io` -- Marks functions performing I/O.
- `@impure` -- Marks functions with side effects or mutable state changes.
- `@blocking` -- Marks synchronous blocking functions disallowed inside `@non_blocking` async functions.
- `@nondeterministic` -- Marks functions whose output depends on external entropy, clocks, or unstable ordering.
- `@sink(sink)` -- Marks sensitive security sinks (e.g. `"sql"`, `"html"`, `"shell"`, `"io"`) checked by `@sanitized` and `@no_leak`.

## Private Helpers & `.guarantees.pyi` Stubs

- Undecorated private same-module utility functions (`_clamp`, `_swap`, `_is_sorted`) are automatically checked by the gatekeeper, inferred for effects, and inlined symbolically where applicable.
- Third-party and standard-library functions use `.guarantees.pyi` stub files with strict precedence:
  1. CLI `--stubs` (recursive for directories)
  2. `pyproject.toml` `[tool.guarantees].stub_paths` (recursive for directories)
  3. Sibling `*.guarantees.pyi` files (same directory only)
  4. Bundled stdlib stubs (`builtins`, `math`, `time`, `asyncio`, `os`, `sys`, `json`, `random`, `re`, `html`, `shlex`, `socket`, `subprocess`, `sqlite3`, `threading`, `logging`)

## Soundness & Limitations

See [docs/soundness.md](docs/soundness.md) for the exact Python-to-Z3 semantics, ghost cost tables, trust assumptions, and residual unsoundness disclosures.
