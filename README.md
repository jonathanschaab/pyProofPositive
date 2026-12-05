# pyProofPositive (`guarantees`)

A lightweight, Python-native static guarantee verification library and CLI analyzer. Attach formal behavioral, resource, purity, concurrency, security, relational, and numerical guarantees to Python functions and verify them statically into one of three deterministic outcomes:

- **`VERIFIED`** — Mathematically proved across all valid inputs permitted by PEP 484 type hints and `@requires` preconditions (or accepted via Wald SPRT, labeled `VERIFIED (Statistically Verified)` with `proof_basis: "STATISTICAL_SPRT"`).
- **`REFUTED`** — Concrete execution path, static trace, or Z3 counterexample model violating the guarantee, including exact line number and inputs.
- **`INCONCLUSIVE`** — Code falls outside the verifiable subset, calls an unstubbed external function, lacks a loop invariant/`# decreases:` ranking expression, or hits solver limits—always paired with a `ReasonCode` and actionable refactoring hints.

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

Run the CLI verifier:

```bash
guarantees check path/to/module.py
guarantees check path/to/module.py --format json
```

## CLI Options & Exit Codes

```text
guarantees check <paths...>
  --format {text,json}          Output format (JSON includes schema_version: "1.0")
  --stubs <path>                Stub file or directory (repeatable, highest precedence)
  --timeout-ms <int>            Per-check Z3 timeout in ms (default: 5000)
  --bmc-depth <int>             Bounded loop unrolling depth for counterexamples (default: 16)
  --fail-on {inconclusive,refuted}  Failure threshold (default: inconclusive)
  --allow-exec                  Allow traced direct Python execution for SPRT fallback
  --only <guarantee>            Filter checks by guarantee name (repeatable)
  --function <name>             Filter checks by function name (repeatable)
  --no-color / --verbose        Text output controls
```

- Exit `0`: All checks passed threshold.
- Exit `1`: At least one check was `REFUTED`.
- Exit `2`: No check was `REFUTED`, at least one was `INCONCLUSIVE` (when `--fail-on inconclusive`).
- Exit `3`: Usage or missing-path error.

Project defaults can also be configured under `[tool.guarantees]` in `pyproject.toml` (`stub_paths`, `timeout_ms`, `bmc_depth`, `fail_on`, `infer_private_helpers`, `sprt_max_steps`).

## Runtime Behavior

- Metadata is stored directly on `fn.__guarantees__` (readable via `get_guarantees(fn)`).
- By default and unconditionally under `PYTHONOPTIMIZE=1` (`python -O`), decorators return the original function unmodified (**zero runtime call overhead**).
- To enable single-call runtime contract checks in debug/test runs (`__debug__` must be `True`), set `GUARANTEES_RUNTIME_CHECK=1` before importing, or wrap explicitly with `enforce_runtime(fn)`.

## Supported Guarantees

1. **Correctness, Types & Exceptions**: `@requires`, `@ensures`, `@returns`, `@no_raise`, `@terminates`
2. **Resource & Algorithmic Complexity**: `@complexity`, `@percentile_complexity` (+ `@input_dist`), `@max_memory`
3. **Purity & Concurrency Safety**: `@pure`, `@read_only`, `@no_io`, `@non_blocking`, `@thread_safe`
4. **Dataflow & Security**: `@no_leak`, `@sanitized` (+ `@sanitizer`), `@constant_time`
5. **Relational & Algebraic Hyperproperties**: `@idempotent`, `@monotonic`, `@anti_monotonic`, `@deterministic`, `@roundtrip`
6. **Numerical & Domain Stability**: `@no_nan_or_inf`, `@preserves_shape`, `@broadcast_safe`

## Private Helpers & `.guarantees.pyi` Stubs

- Undecorated private same-module utility functions (`_clamp`, `_swap`, `_is_sorted`) are automatically checked by the gatekeeper, inferred for effects, and inlined symbolically where applicable.
- Third-party and standard-library functions use `.guarantees.pyi` stub files with precedence:
  1. CLI `--stubs`
  2. `pyproject.toml` `[tool.guarantees].stub_paths`
  3. Sibling `*.guarantees.pyi` files
  4. Bundled stdlib stubs (`builtins`, `math`, `time`, `asyncio`, `os`, `sys`, `json`, `random`, `re`, `html`, `shlex`, `socket`, `subprocess`, `sqlite3`, `threading`, `logging`)

## Soundness & Limitations

See [docs/soundness.md](docs/soundness.md) for the exact Python-to-Z3 semantics, ghost cost tables, trust assumptions, and residual unsoundness disclosures.
