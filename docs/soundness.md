# Soundness Model, Cost Tables & Residual Limitations

This document states the exact verification semantics, trust assumptions, ghost resource models, and known residual unsoundness boundaries of `guarantees.analyzer`.

## 1. Tri-State Semantics

Every verification check returns one of three `Outcome` values paired with a machine-readable `ProofBasis`:

| `Outcome` | Meaning | `ProofBasis` values |
|---|---|---|
| `VERIFIED` | Guarantee proved across all inputs permitted by PEP 484 type annotations and `@requires` preconditions (or accepted by Wald SPRT when tagged `STATISTICAL_SPRT`). | `DEDUCTIVE_SMT`, `DEDUCTIVE_EFFECT`, `EXACT_SYMBOLIC_PROBABILITY`, `STATISTICAL_SPRT` |
| `REFUTED` | Concrete execution path, static trace, Z3 model, or SPRT rejection violating the guarantee. | `COUNTEREXAMPLE_SMT`, `COUNTEREXAMPLE_STATIC`, `COUNTEREXAMPLE_SPRT` |
| `INCONCLUSIVE` | Construct falls outside the verifiable subset, callee lacks a guarantee/stub, loop lacks a strong enough invariant or ranking function, or solver returned `unknown`/timed out. | `GATEKEEPER_REJECTED`, `MISSING_STUB`, `UNPROVEN_SUBSET`, `SOLVER_UNKNOWN`, `SOLVER_TIMEOUT`, `MISSING_BACKEND` |

> **Distinguishing deductive and statistical proofs**: `@percentile_complexity` uses `ProofBasis.EXACT_SYMBOLIC_PROBABILITY` for finite discrete PMFs (up to 1,024 support points) and 1-D piecewise-linear `Uniform(a, b)` threshold splits. When it falls back to Wald SPRT, `outcome` is `VERIFIED` with `proof_basis == "STATISTICAL_SPRT"` and text output explicitly reads `[VERIFIED (Statistically Verified)]` along with `alpha`, `beta`, `delta`, `samples`, `empirical_rate`, and `seed`.

## 2. Exact Python Semantics Encoded in Z3

- **Arbitrary-precision `int`**: Encoded in `IntSort()`.
- **Floor division (`//`) and modulo (`%`)**: Python rounds toward $-\infty$, whereas Z3's `Int` `/` is Euclidean (diverging when the divisor is negative). `smt_expr.py` encodes explicit floor semantics satisfying $a = b \cdot q + r$ with $(b > 0 \land 0 \le r < b) \lor (b < 0 \land b < r \le 0)$.
- **Negative sequence indexing**: `arr[idx]` checks $-n \le \text{idx} < n$ and reads effective index `n + idx` when `idx < 0`.
- **Strict `bool` vs `int`**: Although Python's `bool` subclasses `int`, `@returns(type=int)` strictly rejects `bool` values both statically and under opt-in runtime checks.
- **IEEE-754 binary64 `float`**: Encoded in `FPSort(11, 53)` with round-to-nearest-even (`RNE()`). Models Python-specific exceptions (`x / 0.0` raises `ZeroDivisionError`, not IEEE `inf`; `math.sqrt(x)` raises `ValueError` for `x < 0.0`; `int` → `float` raises `OverflowError` beyond `sys.float_info.max`) and IEEE-754 `NaN` comparison semantics (`NaN <= NaN` is `False`).
- **Short-circuiting & chained comparisons**: `and`, `or`, `a if c else b`, and chained comparisons thread left-to-right path conditions so guarded divisions like `y != 0 and x // y > 0` do not produce false refutations.
- **Inductive loops & BMC-guarded refutation**: `VERIFIED` on `while` loops requires initiation (`pre => I`), inductive consecution over havoc'd loop-modified variables (`I ∧ cond => I'`), body safety, and (for `@terminates`) non-negativity (`R >= 0`) plus strict decrease (`R' < R`) on every back-edge including `continue`. Failed induction triggers bounded model checking (up to `--bmc-depth`, default 16): `REFUTED` is emitted **only** when a genuinely reachable counterexample is found; otherwise the analyzer reports `INCONCLUSIVE` (`WEAK_INVARIANT` / `MISSING_INVARIANT`).
- **Exception hierarchy**: `try/except` matching and `@no_raise(allowed=...)` use the static standard-library exception subclass DAG in `exceptions_hierarchy.py`. Bare `except:` and broad `except Exception:`/`except BaseException:` handlers that do not unconditionally re-raise are rejected by Stage 2. `finally` blocks containing unconditional `return` or `break` are flagged conservatively as `INCONCLUSIVE`.
- **Symmetric binding & shadowing guards**: `scope.py` uses `symtable` and a single binding extractor covering `def`, `async def`, `class`, `import`, `from ... import`, `=`, `+=`, annotated assignments, `:=` (with PEP 572 comprehension scoping), `for`/`async for`/comprehension targets, `with`/`async with`, `except as`, PEP 634 `match` patterns, `global`, and `nonlocal`. Rebinding a shadowable builtin or an imported `guarantees` decorator suppresses builtin/decorator axioms (`SHADOWED_BUILTIN` / `SHADOWED_DECORATOR`).
- **Same-module private helpers**: Undecorated private functions (`_helper`, excluding `__dunder__`) in the same AST module are validated by the gatekeeper, auto-inferred for effect summaries (including per-parameter mutation indices), and inlined symbolically up to the depth cap. Public unannotated functions and external unstubbed callees require explicit decorators or `.guarantees.pyi` stubs.

## 3. Ghost Resource Cost Models

`guarantees/analyzer/cost_model.py` defines a single source of truth for ghost counters:

- **Time (`__ticks`)**:
  - Scalar ops, `len`, `abs`, indexing, `list.append`, `dict.get`, `set.add`, `x in set/dict`, `math.sqrt`: `O(1)`
  - `math.gcd`: `O(log n)`
  - `min`/`max` (iterable), `sum`, `all`, `any`, `list.copy`, slicing, `x in list/str/tuple`, `str.*`, `json.dumps`/`loads`: `O(n)`
  - `sorted`, `list.sort`: `O(n log n)`
- **Memory (`__bytes_allocated`, CPython 64-bit conservative upper bounds)**:
  - Base activation frame: 64 B
  - `int`: 28 B, `float`: 24 B, `bool` / `None`: 0 B (singletons), ref slot: 8 B
  - `list`: 56 B header + 8 B/slot
  - `tuple`: 40 B header + 8 B/slot
  - `dict`: 64 B header + 24 B/entry
  - `set`: 216 B header + 16 B/entry
  - `str`: 49 B header + 4 B/char (worst-case UCS-4)

## 4. Trust Assumptions & Residual Unsoundness

1. **Trusted `.guarantees.pyi` stubs**: Stub annotations are assumed as axioms. An inaccurate stub (user-supplied or bundled) can cause unsound proofs. Stub lookup uses strict precedence: CLI `--stubs` > `pyproject.toml` `[tool.guarantees].stub_paths` > sibling `*.guarantees.pyi` > bundled stdlib stubs.
2. **Caller type & precondition discipline**: Static proofs assume external callers pass values matching the PEP 484 type annotations and `@requires` preconditions.
3. **Runtime reflection & native extensions**: `ctypes`, `gc`, frame manipulation, monkey-patching of module globals after import, signal handlers, and C-extension memory mutation are outside the verification model.
4. **Custom subclasses & descriptors**: Primitive cost, purity, and arithmetic axioms assume exact builtin types (`int`, `float`, `bool`, `str`, `list`, `tuple`, `dict`, `set`), not subclasses overriding `__add__`, `__eq__`, `__lt__`, `__len__`, or `__hash__`.
5. **Arbitrary-precision integer size & multiplication**: The base memory model assigns 28 B per `int` local slot and unit cost to scalar arithmetic. Loops containing unguarded multiplicative, left-shift, or exponentiation growth (`x *= 2`, `x <<= 1`, `x = x * x`) are flagged `INCONCLUSIVE` (`BIGINT_GROWTH_UNBOUNDED`) under `@max_memory`, while huge input integers passed by callers are not bounded in byte width unless restricted via `@requires`.
6. **Hash-table worst-case complexity**: `dict` and `set` lookups are modeled as expected `O(1)`; adversarial hash collisions degrade CPython lookups to `O(n)`.
7. **Microarchitectural timing (`@constant_time`)**: `@constant_time` proves *program-level* secret independence of branches, loop bounds, short-circuit boolean left operands, division/modulo divisors, and container indices/lookups. It does **not** eliminate CPU cache eviction, speculative execution, hardware instruction timing outside branch/div/index, or Python interpreter allocator/GC jitter.
8. **Statistical verification (`@percentile_complexity` SPRT)**: SPRT results carry bounded Type I error `alpha`, Type II error `beta`, and indifference region `[percentile - delta, percentile]`. By default, SPRT evaluates samples inside a safe pure step-capped SSA/AST interpreter; passing `--allow-exec` opts into traced direct Python execution using an empirical line-step envelope.
9. **GC reclamation (`@max_memory`)**: Peak memory tracks cumulative frame + heap allocations without assuming mid-function garbage collection (conservative over-approximation).
10. **Lock analysis (`@thread_safe`)**: Analyzes workspace `@thread_safe` functions jointly. Unannotated code in external threads writing the same module globals without locks is outside the analyzed scope.
11. **BMC depth (`--bmc-depth`)**: Reachable counterexample discovery for loops with weak/missing invariants terminates at depth `bmc_depth` (default 16); violations reachable only after more iterations yield `INCONCLUSIVE`.
12. **Unsatisfiable preconditions**: When `@requires` predicates are mutually contradictory, postconditions hold vacuously; the analyzer detects unsatisfiable `@requires` via Z3 and emits a warning in `AnalysisReport.warnings`.
