"""Soundness regression and negative-control tests for effects, probabilistic PMF, gatekeeper, and scope."""

from __future__ import annotations

import time
from fractions import Fraction
from pathlib import Path

import pytest

from guarantees.analyzer import AnalyzerConfig, Outcome, ProofBasis, ReasonCode, analyze_source
from guarantees.analyzer.backends.probabilistic import _enumerate_exact_dist_pmf
from guarantees.analyzer.gatekeeper import check_verifiable_subset
from guarantees.analyzer.parser import parse_source
from guarantees.analyzer.stubs import StubRegistry
from guarantees.distributions import Categorical, DiscreteUniform, ListDist
from guarantees.specs import GuaranteeKind
from tests.conftest import find_check


# ---------------------------------------------------------------------------
# 1. @non_blocking yielding await verification (loops and recursion)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("fn_name", "src", "expected_outcome", "expected_reason"),
    [
        (
            "spin_await_noop",
            """
from guarantees import non_blocking

@non_blocking
async def noop() -> int:
    return 1

@non_blocking
async def spin_await_noop() -> None:
    while True:
        await noop()
""",
            Outcome.INCONCLUSIVE,
            ReasonCode.UNBOUNDED_CPU_LOOP,
        ),
        (
            "spin_await_conditional_yield",
            """
import asyncio
from guarantees import non_blocking

@non_blocking
async def maybe_yield(flag: bool) -> None:
    if flag:
        await asyncio.sleep(0)

@non_blocking
async def spin_await_conditional_yield(flag: bool) -> None:
    while True:
        await maybe_yield(flag)
""",
            Outcome.INCONCLUSIVE,
            ReasonCode.UNBOUNDED_CPU_LOOP,
        ),
        (
            "spin_await_raising_before_yield",
            """
import asyncio
from guarantees import non_blocking

@non_blocking
async def raise_or_yield(flag: bool) -> None:
    if flag:
        raise ValueError("no yield")
    await asyncio.sleep(0)

@non_blocking
async def spin_await_raising_before_yield(flag: bool) -> None:
    while True:
        await raise_or_yield(flag)
""",
            Outcome.INCONCLUSIVE,
            ReasonCode.UNBOUNDED_CPU_LOOP,
        ),
        (
            "spin_try_except_skips_sleep",
            """
import asyncio
from guarantees import non_blocking

@non_blocking
async def spin_try_except_skips_sleep(x: int) -> None:
    while True:
        try:
            _ = 1 // x
            await asyncio.sleep(0)
        except ZeroDivisionError:
            pass
""",
            Outcome.INCONCLUSIVE,
            ReasonCode.UNBOUNDED_CPU_LOOP,
        ),
        (
            "for_loop_await_noop",
            """
from guarantees import non_blocking

async def _noop() -> int:
    return 1

@non_blocking
async def for_loop_await_noop(items: list[int]) -> int:
    total = 0
    for item in items:
        await _noop()
        total += item
    return total
""",
            Outcome.INCONCLUSIVE,
            ReasonCode.UNBOUNDED_CPU_LOOP,
        ),
        (
            "recursive_await_noop",
            """
from guarantees import non_blocking

@non_blocking
async def noop() -> int:
    return 1

@non_blocking
async def recursive_await_noop(n: int) -> int:
    await noop()
    if n <= 0:
        return 0
    return await recursive_await_noop(n - 1)
""",
            Outcome.INCONCLUSIVE,
            ReasonCode.UNBOUNDED_CPU_LOOP,
        ),
        # Negative controls: genuine yielding primitives and proven-yielding coroutines verify.
        (
            "spin_await_sleep",
            """
import asyncio
from guarantees import non_blocking

@non_blocking
async def spin_await_sleep() -> None:
    while True:
        await asyncio.sleep(0)
""",
            Outcome.VERIFIED,
            None,
        ),
        (
            "spin_await_proven_helper",
            """
import asyncio
from guarantees import non_blocking

async def _always_yield() -> None:
    await asyncio.sleep(0)

@non_blocking
async def spin_await_proven_helper() -> None:
    while True:
        await _always_yield()
""",
            Outcome.VERIFIED,
            None,
        ),
        (
            "spin_await_transitive_helper",
            """
import asyncio
from guarantees import non_blocking

async def _leaf_yield(flag: bool) -> None:
    if flag:
        await asyncio.sleep(0)
    else:
        await asyncio.sleep(0.01)

async def _mid_yield(flag: bool) -> None:
    await _leaf_yield(flag)

@non_blocking
async def spin_await_transitive_helper(flag: bool) -> None:
    while True:
        await _mid_yield(flag)
""",
            Outcome.VERIFIED,
            None,
        ),
        (
            "recursive_await_proven_helper",
            """
import asyncio
from guarantees import non_blocking

async def _always_yield() -> None:
    await asyncio.sleep(0)

@non_blocking
async def recursive_await_proven_helper(n: int) -> int:
    await _always_yield()
    if n <= 0:
        return 0
    return await recursive_await_proven_helper(n - 1)
""",
            Outcome.VERIFIED,
            None,
        ),
    ],
)
def test_non_blocking_requires_proven_yielding_await(
    fn_name: str,
    src: str,
    expected_outcome: Outcome,
    expected_reason: ReasonCode | None,
) -> None:
    res = find_check(analyze_source(src), "non_blocking", function=fn_name)
    assert res.outcome is expected_outcome
    assert res.reason_code is expected_reason


def test_non_blocking_accepts_async_non_blocking_user_stub(tmp_path: Path) -> None:
    stub_dir = tmp_path / "stubs"
    stub_dir.mkdir()
    (stub_dir / "netio.guarantees.pyi").write_text(
        "@non_blocking\n@no_io\nasync def next_packet() -> int: ...\n",
        encoding="utf-8",
    )
    src = """
import netio
from guarantees import non_blocking

@non_blocking
async def poll_packets() -> None:
    while True:
        await netio.next_packet()
"""
    res = find_check(
        analyze_source(src, config=AnalyzerConfig(stub_paths=(stub_dir,))),
        "non_blocking",
        function="poll_packets",
    )
    assert res.outcome is Outcome.VERIFIED


# ---------------------------------------------------------------------------
# 2. @deterministic & relational guarantees on local container mutators
# ---------------------------------------------------------------------------


def test_builtin_container_mutator_stubs_determinism_consistency() -> None:
    stubs = StubRegistry.load()
    assert not stubs.diagnostics

    deterministic_mutators = [
        "builtins.list.append",
        "builtins.list.extend",
        "builtins.list.pop",
        "builtins.list.insert",
        "builtins.list.remove",
        "builtins.list.clear",
        "builtins.list.sort",
        "builtins.list.reverse",
        "builtins.dict.update",
        "builtins.dict.pop",
        "builtins.dict.popitem",
        "builtins.dict.clear",
        "builtins.dict.setdefault",
        "builtins.set.add",
        "builtins.set.discard",
        "builtins.set.remove",
        "builtins.set.clear",
        "builtins.set.update",
        "builtins.set.intersection_update",
        "builtins.set.difference_update",
        "builtins.set.symmetric_difference_update",
    ]
    for name in deterministic_mutators:
        entry = stubs.lookup(name)
        assert entry is not None, f"Missing stub {name}"
        assert entry.has(GuaranteeKind.DETERMINISTIC), f"{name} missing @deterministic"
        assert not entry.has(GuaranteeKind.NONDETERMINISTIC), f"{name} must not be @nondeterministic"

    set_pop = stubs.lookup("builtins.set.pop")
    assert set_pop is not None
    assert set_pop.has(GuaranteeKind.NONDETERMINISTIC)
    assert not set_pop.has(GuaranteeKind.DETERMINISTIC)

    for cname, entry in stubs._entries.items():
        assert not (
            entry.has(GuaranteeKind.DETERMINISTIC)
            and entry.has(GuaranteeKind.NONDETERMINISTIC)
        ), f"Conflicting @deterministic and @nondeterministic on {cname}"


@pytest.mark.parametrize(
    ("fn_name", "body"),
    [
        (
            "local_list_mutators",
            """
    out: list[int] = []
    out.append(x)
    out.extend([1, 2])
    out.insert(0, x)
    out.reverse()
    out.sort()
    _ = out.pop()
    return out
""",
        ),
        (
            "local_dict_mutators",
            """
    d: dict[str, int] = {}
    d.setdefault("a", x)
    d.update({"b": x + 1})
    _ = d.popitem()
    return d
""",
        ),
        (
            "local_set_mutators",
            """
    s: set[int] = set()
    s.add(x)
    s.discard(0)
    s.update([1, 2])
    return len(s)
""",
        ),
    ],
)
def test_deterministic_verifies_local_container_mutators(fn_name: str, body: str) -> None:
    ret_type = "list[int]" if "list" in fn_name else ("dict[str, int]" if "dict" in fn_name else "int")
    src = f"""
from guarantees import deterministic

@deterministic
def {fn_name}(x: int) -> {ret_type}:
{body}
"""
    res = find_check(analyze_source(src), "deterministic", function=fn_name)
    assert res.outcome is Outcome.VERIFIED
    assert res.proof_basis is ProofBasis.DEDUCTIVE_EFFECT


def test_deterministic_still_refutes_set_pop() -> None:
    src = """
from guarantees import deterministic

@deterministic
def pop_from_set(x: int) -> int:
    s: set[int] = {x, x + 1}
    val = s.pop()
    return val
"""
    res = find_check(analyze_source(src), "deterministic", function="pop_from_set")
    assert res.outcome is Outcome.REFUTED
    assert res.reason_code is ReasonCode.NONDETERMINISTIC_OP


def test_idempotent_verifies_function_using_local_list_append() -> None:
    src = """
from guarantees import idempotent

@idempotent
def keep_first(xs: list[int]) -> list[int]:
    out: list[int] = []
    if len(xs) > 0:
        out.append(xs[0])
    return out
"""
    res = find_check(analyze_source(src), "idempotent", function="keep_first")
    assert res.outcome is Outcome.VERIFIED
    assert res.proof_basis is ProofBasis.DEDUCTIVE_SMT


# ---------------------------------------------------------------------------
# 5. Probabilistic exact PMF singleton ListDist fast path
# ---------------------------------------------------------------------------


def test_exact_pmf_singleton_listdist_large_length_is_linear() -> None:
    dist = ListDist(DiscreteUniform(0, 0), DiscreteUniform(100_000, 100_000))
    t0 = time.perf_counter()
    pmf = _enumerate_exact_dist_pmf(dist, {}, max_points=1024)
    elapsed = time.perf_counter() - t0
    assert pmf is not None
    assert len(pmf) == 1
    val, prob = pmf[0]
    assert len(val) == 100_000
    assert val[0] == 0 and val[-1] == 0
    assert prob == Fraction(1, 1)
    assert elapsed < 1.0, f"Singleton ListDist L=100_000 took {elapsed:.3f}s"


def test_exact_pmf_singleton_nested_listdist_avoids_aliasing() -> None:
    inner = ListDist(DiscreteUniform(7, 7), DiscreteUniform(2, 2))
    outer = ListDist(inner, DiscreteUniform(3, 3))
    pmf = _enumerate_exact_dist_pmf(outer, {}, max_points=1024)
    assert pmf is not None
    assert len(pmf) == 1
    rows, prob = pmf[0]
    assert rows == [[7, 7], [7, 7], [7, 7]]
    assert prob == Fraction(1, 1)
    assert rows[0] is not rows[1]


def test_exact_pmf_non_singleton_listdist_preserved() -> None:
    dist = ListDist(Categorical({1: 1, 2: 3}), DiscreteUniform(2, 2))
    pmf = _enumerate_exact_dist_pmf(dist, {}, max_points=1024)
    assert pmf is not None
    assert len(pmf) == 4
    assert sum((p for _, p in pmf), Fraction(0)) == Fraction(1, 1)


# ---------------------------------------------------------------------------
# 6. Gatekeeper: guarantee decorator calls & `with` inside broad `except`
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("decorator_src", "expected_reason"),
    [
        ('@requires(lambda x: eval("x > 0"))', ReasonCode.DYNAMIC_EXEC),
        ('@ensures(lambda x, result: exec("pass") is None)', ReasonCode.DYNAMIC_EXEC),
        ('@requires(lambda x: getattr(x, "__class__") is int)', ReasonCode.DYNAMIC_REFLECTION),
        ('@requires(lambda x: __import__("os") is not None)', ReasonCode.DYNAMIC_EXEC),
    ],
)
def test_gatekeeper_rejects_dynamic_exec_or_reflection_in_guarantee_decorators(
    decorator_src: str, expected_reason: ReasonCode
) -> None:
    src = f"""
from guarantees import requires, ensures

{decorator_src}
def f(x: int) -> int:
    return x
"""
    mod = parse_source(src)
    res = check_verifiable_subset(mod.functions[0], mod, StubRegistry.load(), {})
    assert not res.accepted
    assert any(h.code is expected_reason for h in res.hints)


def test_gatekeeper_accepts_normal_guarantee_decorator_calls() -> None:
    src = """
from guarantees import requires, ensures

@requires(lambda xs: len(xs) > 0)
@ensures(lambda xs, result: len(result) == len(xs))
def copy_items(xs: list[int]) -> list[int]:
    return list(xs)
"""
    mod = parse_source(src)
    res = check_verifiable_subset(mod.functions[0], mod, StubRegistry.load(), {})
    assert res.accepted
    assert res.hints == ()


@pytest.mark.parametrize(
    ("src", "expect_broad_except"),
    [
        (
            """
import contextlib
from guarantees import pure

@pure
def f(x: int) -> int:
    try:
        return x
    except Exception:
        with contextlib.suppress(ValueError):
            raise ValueError("suppressed")
    return 0
""",
            True,
        ),
        (
            """
import contextlib
from guarantees import non_blocking

@non_blocking
async def f(x: int) -> int:
    try:
        return x
    except Exception:
        async with contextlib.nullcontext():
            raise ValueError("may be suppressed")
    return 0
""",
            True,
        ),
        # Negative control: `raise` AFTER the `with` block always raises.
        (
            """
import contextlib
from guarantees import pure

@pure
def f(x: int) -> int:
    try:
        return x
    except Exception:
        with contextlib.nullcontext():
            y = x + 1
        raise
""",
            False,
        ),
    ],
)
def test_gatekeeper_broad_except_does_not_trust_raise_inside_with(
    src: str, expect_broad_except: bool
) -> None:
    mod = parse_source(src)
    res = check_verifiable_subset(mod.functions[0], mod, StubRegistry.load(), {})
    has_broad = any(h.code is ReasonCode.BROAD_EXCEPT for h in res.hints)
    assert has_broad is expect_broad_except


# ---------------------------------------------------------------------------
# 7. Scope: enclosing `global`/`nonlocal` in resolve_name & conditional constants
# ---------------------------------------------------------------------------


def test_scope_resolve_name_respects_enclosing_global_in_comprehension_and_lambda() -> None:
    src = """
x = 100

def outer() -> int:
    x = 1
    def inner() -> tuple[list[int], int]:
        global x
        comp = [x for _ in range(1)]
        lam = (lambda: x)()
        return comp, lam
    return inner()[1]
"""
    mod = parse_source(src)
    assert mod.scope is not None
    comp_sids = [sid for sid, sc in mod.scope.scopes.items() if sc.scope_type == "comprehension"]
    lam_sids = [sid for sid, sc in mod.scope.scopes.items() if sc.scope_type == "lambda"]
    assert len(comp_sids) == 1
    assert len(lam_sids) == 1

    for sid in (comp_sids[0], lam_sids[0]):
        ref = mod.scope.resolve_name("x", sid)
        assert ref.kind == "global"
        assert ref.canonical == f"{mod.module_name}.x"
        assert mod.scope.resolve_binding_scope("x", sid) == mod.scope.module_scope_id


def test_scope_resolve_name_skips_enclosing_class_global_declaration() -> None:
    src = """
x = 100

def outer() -> int:
    x = 1
    class Box:
        global x
        def get(self) -> int:
            return x
    return Box().get()
"""
    mod = parse_source(src)
    assert mod.scope is not None
    get_sids = [
        sid
        for sid, sc in mod.scope.scopes.items()
        if sc.scope_type == "function" and sc.name == "get"
    ]
    assert len(get_sids) == 1
    ref = mod.scope.resolve_name("x", get_sids[0])
    assert ref.kind == "local"
    assert mod.scope.resolve_binding_scope("x", get_sids[0]) != mod.scope.module_scope_id


@pytest.mark.parametrize(
    "cond_block",
    [
        "if cond:\n    X = 1\n",
        "if cond:\n    X: int = 1\n",
        "for _ in range(1):\n    X = 1\n",
        "while cond:\n    X = 1\n",
        "try:\n    X = 1\nexcept ValueError:\n    pass\n",
        "with ctx:\n    X = 1\n",
        "match cond:\n    case True:\n        X = 1\n",
    ],
)
def test_scope_excludes_conditional_module_assignments_from_immutable_constants(
    cond_block: str,
) -> None:
    src = f"""
from guarantees import pure

cond = True
ctx = object()
{cond_block}
@pure
def read_x() -> int:
    return X
"""
    mod = parse_source(src)
    assert mod.scope is not None
    assert "X" not in mod.scope.immutable_constants

    res = find_check(analyze_source(src), "pure", function="read_x")
    assert res.outcome is Outcome.REFUTED
    assert res.reason_code is ReasonCode.GLOBAL_READ


def test_scope_retains_unconditional_top_level_immutable_constant() -> None:
    src = """
from guarantees import pure

CONST = 42
PAIR: tuple[int, int] = (1, 2)

@pure
def read_const() -> int:
    return CONST + PAIR[0]
"""
    mod = parse_source(src)
    assert mod.scope is not None
    assert "CONST" in mod.scope.immutable_constants
    assert "PAIR" in mod.scope.immutable_constants

    res = find_check(analyze_source(src), "pure", function="read_const")
    assert res.outcome is Outcome.VERIFIED
    assert res.proof_basis is ProofBasis.DEDUCTIVE_EFFECT
