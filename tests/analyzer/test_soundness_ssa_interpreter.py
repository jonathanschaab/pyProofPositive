"""Soundness regression and negative-control tests for SSA lowering, IR interpreter, and unbound calls."""

from __future__ import annotations

import ast
import textwrap

import pytest

from guarantees.analyzer import Outcome, analyze_source
from guarantees.analyzer.backends.ir_interpreter import (
    InterpreterUnsupportedError,
    run_safe_sample,
)
from guarantees.analyzer.backends.termination import is_unbound_container_call
from guarantees.analyzer.callgraph import CallGraph
from guarantees.analyzer.ir import BranchInstr, PhiInstr, ReturnInstr
from guarantees.analyzer.lowering import lower_to_ssa
from guarantees.analyzer.parser import parse_source
from guarantees.analyzer.stubs import StubRegistry
from tests.conftest import find_check


def _run_fn(src: str, fn_name: str, inputs: dict[str, object], *, max_steps: int = 2000):
    mod = parse_source(textwrap.dedent(src), filename="<test>")
    cg = CallGraph.build([mod])
    fn = next(f for f in mod.functions if f.name == fn_name)
    size_map = {k: k for k in inputs}
    return run_safe_sample(fn, mod, inputs, size_map, cg, StubRegistry(), max_steps=max_steps)


# ---------------------------------------------------------------------------
# 1. Object-identity container size tracking in ir_interpreter
# ---------------------------------------------------------------------------


def test_percentile_complexity_rejects_sort_via_extend_and_verifies_nlogn() -> None:
    src = """
from guarantees import input_dist, percentile_complexity, O
from guarantees.distributions import ListDist, DiscreteUniform

@input_dist(xs=ListDist(DiscreteUniform(0, 1), DiscreteUniform(3, 3)))
@percentile_complexity(0.95, O("n"))
def sort_via_extend_too_tight(xs: list[int]) -> list[int]:
    local = []
    local.extend(xs)
    local.sort()
    return local

@input_dist(xs=ListDist(DiscreteUniform(0, 1), DiscreteUniform(3, 3)))
@percentile_complexity(0.95, O("n log n"))
def sort_via_extend_tight_ok(xs: list[int]) -> list[int]:
    local = []
    local.extend(xs)
    local.sort()
    return local
"""
    report = analyze_source(src)
    bad = find_check(report, "percentile_complexity", function="sort_via_extend_too_tight")
    assert bad.outcome is Outcome.REFUTED
    good = find_check(report, "percentile_complexity", function="sort_via_extend_tight_ok")
    assert good.outcome is Outcome.VERIFIED


def test_percentile_complexity_rejects_aliased_extend_and_verifies_nlogn() -> None:
    src = """
from guarantees import input_dist, percentile_complexity, O
from guarantees.distributions import ListDist, DiscreteUniform

@input_dist(xs=ListDist(DiscreteUniform(0, 1), DiscreteUniform(3, 3)))
@percentile_complexity(0.95, O("n"))
def aliased_extend_too_tight(xs: list[int]) -> list[int]:
    local = []
    alias = local
    alias.extend(xs)
    local.sort()
    return local

@input_dist(xs=ListDist(DiscreteUniform(0, 1), DiscreteUniform(3, 3)))
@percentile_complexity(0.95, O("n log n"))
def aliased_extend_ok(xs: list[int]) -> list[int]:
    local = []
    alias = local
    alias.extend(xs)
    local.sort()
    return local
"""
    report = analyze_source(src)
    assert find_check(report, "percentile_complexity", function="aliased_extend_too_tight").outcome is Outcome.REFUTED
    assert find_check(report, "percentile_complexity", function="aliased_extend_ok").outcome is Outcome.VERIFIED


def test_percentile_complexity_rejects_intra_expression_extend_and_sort() -> None:
    src = """
from guarantees import input_dist, percentile_complexity, O
from guarantees.distributions import ListDist, DiscreteUniform

@input_dist(xs=ListDist(DiscreteUniform(0, 1), DiscreteUniform(3, 3)))
@percentile_complexity(0.95, O("n"))
def inline_extend_and_sort(xs: list[int]) -> list[int]:
    local = []
    _ = (local.extend(xs), local.sort())
    return local

@input_dist(xs=ListDist(DiscreteUniform(0, 1), DiscreteUniform(3, 3)))
@percentile_complexity(0.95, O("n log n"))
def inline_extend_and_sort_ok(xs: list[int]) -> list[int]:
    local = []
    _ = (local.extend(xs), local.sort())
    return local
"""
    report = analyze_source(src)
    assert find_check(report, "percentile_complexity", function="inline_extend_and_sort").outcome is Outcome.REFUTED
    assert find_check(report, "percentile_complexity", function="inline_extend_and_sort_ok").outcome is Outcome.VERIFIED


def test_percentile_complexity_rejects_cross_helper_aliased_extend() -> None:
    src = """
from guarantees import input_dist, percentile_complexity, O
from guarantees.distributions import ListDist, DiscreteUniform

def _fill_buf(buf: list[int], xs: list[int]) -> None:
    buf.extend(xs)

@input_dist(xs=ListDist(DiscreteUniform(0, 1), DiscreteUniform(3, 3)))
@percentile_complexity(0.95, O("n"))
def sort_via_helper_extend(xs: list[int]) -> list[int]:
    local = []
    _fill_buf(local, xs)
    local.sort()
    return local

@input_dist(xs=ListDist(DiscreteUniform(0, 1), DiscreteUniform(3, 3)))
@percentile_complexity(0.95, O("n log n"))
def sort_via_helper_extend_ok(xs: list[int]) -> list[int]:
    local = []
    _fill_buf(local, xs)
    local.sort()
    return local
"""
    report = analyze_source(src)
    assert find_check(report, "percentile_complexity", function="sort_via_helper_extend").outcome is Outcome.REFUTED
    assert find_check(report, "percentile_complexity", function="sort_via_helper_extend_ok").outcome is Outcome.VERIFIED


@pytest.mark.parametrize(
    ("case_id", "body", "list_len"),
    [
        (
            "append_loop_len3",
            """
    local = []
    for x in xs:
        local.append(x)
    total = 0
    for a in local:
        for b in local:
            total += a + b
    return total
""",
            3,
        ),
        (
            "append_loop_len1",
            """
    local = []
    for x in xs:
        local.append(x)
    total = 0
    for a in local:
        for b in local:
            total += a + b
    return total
""",
            1,
        ),
        (
            "insert_loop",
            """
    local = []
    for x in xs:
        local.insert(0, x)
    total = 0
    for a in local:
        for b in local:
            total += a + b
    return total
""",
            3,
        ),
        (
            "set_add_loop",
            """
    local = set()
    for x in xs:
        local.add(x)
    total = 0
    for a in local:
        for b in local:
            total += a + b
    return total
""",
            3,
        ),
        (
            "dict_setdefault_loop",
            """
    local = {}
    for x in xs:
        local.setdefault(x, 1)
    total = 0
    for a in local:
        for b in local:
            total += a + b
    return total
""",
            3,
        ),
        (
            "dict_subscript_assign_loop",
            """
    local = {}
    for x in xs:
        local[x] = 1
    total = 0
    for a in local:
        for b in local:
            total += a + b
    return total
""",
            3,
        ),
        (
            "list_iadd_loop",
            """
    local = []
    for x in xs:
        local += [x]
    total = 0
    for a in local:
        for b in local:
            total += a + b
    return total
""",
            3,
        ),
        (
            "list_imul_loop",
            """
    local = [1]
    for _ in xs:
        local *= 2
    total = 0
    for a in local:
        total += a
    return total
""",
            3,
        ),
        (
            "slice_assign_then_sort",
            """
    local = []
    local[:] = xs
    local.sort()
    return len(local)
""",
            3,
        ),
        (
            "set_update_then_double_loop",
            """
    local = set()
    local.update(xs)
    total = 0
    for a in local:
        for b in local:
            total += a + b
    return total
""",
            3,
        ),
        (
            "set_symdiff_update_then_double_loop",
            """
    local = set()
    local.symmetric_difference_update(xs)
    total = 0
    for a in local:
        for b in local:
            total += a + b
    return total
""",
            3,
        ),
        (
            "dict_update_then_double_loop",
            """
    local = {}
    pairs = [(x, x) for x in xs]
    local.update(pairs)
    total = 0
    for a in local:
        for b in local:
            total += a + b
    return total
""",
            3,
        ),
        (
            "list_iadd_xs_then_sort",
            """
    local = []
    local += xs
    local.sort()
    return len(local)
""",
            3,
        ),
    ],
)
def test_percentile_complexity_never_underbills_mutated_containers(
    case_id: str, body: str, list_len: int
) -> None:
    src = f"""
from guarantees import input_dist, percentile_complexity, O
from guarantees.distributions import ListDist, DiscreteUniform

@input_dist(xs=ListDist(DiscreteUniform(0, 1), DiscreteUniform({list_len}, {list_len})))
@percentile_complexity(0.95, O("n"))
def target_fn(xs: list[int]) -> int:
{body}
"""
    report = analyze_source(src)
    res = find_check(report, "percentile_complexity", function="target_fn")
    assert res.outcome is not Outcome.VERIFIED, f"{case_id} falsely verified as O(n): {res.message}"


def test_container_clear_and_shrinking_ops_controls() -> None:
    src = """
from guarantees import input_dist, percentile_complexity, O
from guarantees.distributions import ListDist, DiscreteUniform

@input_dist(xs=ListDist(DiscreteUniform(0, 3), DiscreteUniform(3, 3)))
@percentile_complexity(0.95, O("n log n"))
def pop_then_sort_ok(xs: list[int]) -> list[int]:
    xs.pop()
    xs.sort()
    return xs

@input_dist(xs=ListDist(DiscreteUniform(0, 3), DiscreteUniform(3, 3)))
@percentile_complexity(0.95, O("n"))
def pop_then_sort_too_tight(xs: list[int]) -> list[int]:
    xs.pop()
    xs.sort()
    return xs

@input_dist(xs=ListDist(DiscreteUniform(0, 3), DiscreteUniform(3, 3)))
@percentile_complexity(0.95, O("n"))
def extend_then_clear_then_sort_ok(xs: list[int]) -> list[int]:
    local = []
    local.extend(xs)
    local.clear()
    local.sort()
    return local

@input_dist(xs=ListDist(DiscreteUniform(0, 3), DiscreteUniform(3, 3)))
@percentile_complexity(0.95, O("n"))
def set_shrink_still_quadratic(xs: list[int]) -> int:
    s = set()
    s.update(xs)
    s.intersection_update(xs)
    s.difference_update([])
    s.discard(-99)
    total = 0
    for a in s:
        for b in s:
            total += a + b
    return total
"""
    report = analyze_source(src)
    assert find_check(report, "percentile_complexity", function="pop_then_sort_ok").outcome is Outcome.VERIFIED
    assert find_check(report, "percentile_complexity", function="pop_then_sort_too_tight").outcome is Outcome.REFUTED
    assert (
        find_check(report, "percentile_complexity", function="extend_then_clear_then_sort_ok").outcome
        is Outcome.VERIFIED
    )
    assert (
        find_check(report, "percentile_complexity", function="set_shrink_still_quadratic").outcome
        is Outcome.REFUTED
    )


def test_temporary_container_allocations_do_not_collide_via_id_reuse() -> None:
    src = """
from guarantees import input_dist, percentile_complexity, O
from guarantees.distributions import ListDist, DiscreteUniform

@input_dist(xs=ListDist(DiscreteUniform(0, 1), DiscreteUniform(3, 3)))
@percentile_complexity(0.95, O("n"))
def churn_and_sort(xs: list[int]) -> list[int]:
    for _ in range(5):
        tmp = [1, 2, 3]
        tmp.clear()
    local = []
    local.extend(xs)
    local.sort()
    return local
"""
    report = analyze_source(src)
    assert find_check(report, "percentile_complexity", function="churn_and_sort").outcome is Outcome.REFUTED


# ---------------------------------------------------------------------------
# 2. Walrus operator (:=) SSA lowering and interpretation
# ---------------------------------------------------------------------------


def test_walrus_in_if_and_elif_updates_ssa_and_returns_new_value() -> None:
    src = """
def walrus_if(x: int) -> int:
    if (x := x + 1) > 0:
        return x
    return x

def walrus_elif(a: int, b: int) -> int:
    if (x := a) > 10:
        return x
    elif (x := b) > 5:
        return x
    else:
        return x
"""
    assert _run_fn(src, "walrus_if", {"x": 5}).result == 6
    assert _run_fn(src, "walrus_if", {"x": -1}).result == 0
    assert _run_fn(src, "walrus_elif", {"a": 12, "b": 1}).result == 12
    assert _run_fn(src, "walrus_elif", {"a": 2, "b": 8}).result == 8
    assert _run_fn(src, "walrus_elif", {"a": 2, "b": 3}).result == 3

    mod = parse_source(textwrap.dedent(src), filename="<walrus_if>")
    fn = next(f for f in mod.functions if f.name == "walrus_if")
    cfg = lower_to_ssa(fn, mod)
    branches = [ins for _, ins in cfg.iter_instructions() if isinstance(ins, BranchInstr)]
    assert len(branches) == 1
    assert len(branches[0].walrus_defs) == 1
    wvar = branches[0].walrus_defs[0]
    assert wvar.name == "x" and wvar.version > 0
    returns = [ins for _, ins in cfg.iter_instructions() if isinstance(ins, ReturnInstr) and not ins.is_implicit]
    assert all(wvar in r.reads for r in returns)


@pytest.mark.parametrize(
    ("fn_name", "inputs", "expected"),
    [
        ("short_and", {"flag": True, "x": 5}, 6),
        ("short_and", {"flag": False, "x": 5}, 5),
        ("short_or", {"flag": True, "x": 5}, 5),
        ("short_or", {"flag": False, "x": 5}, 6),
    ],
)
def test_walrus_short_circuit_preserves_prior_value(
    fn_name: str, inputs: dict[str, object], expected: int
) -> None:
    src = """
def short_and(flag: bool, x: int) -> int:
    if flag and (x := x + 1) > 0:
        return x
    return x

def short_or(flag: bool, x: int) -> int:
    if flag or (x := x + 1) > 0:
        return x
    return x
"""
    assert _run_fn(src, fn_name, inputs).result == expected


def test_walrus_in_while_terminates_and_builds_loop_phi() -> None:
    src = """
def walrus_while_const() -> tuple[int, int]:
    x = 5
    c = 0
    while (x := x - 1) > 0:
        c += 1
    return (c, x)

def walrus_while_early_return(x: int) -> int:
    while (x := x - 1) > 0:
        return x
    return x
"""
    assert _run_fn(src, "walrus_while_const", {}).result == (4, 0)
    assert _run_fn(src, "walrus_while_early_return", {"x": 5}).result == 4
    assert _run_fn(src, "walrus_while_early_return", {"x": 1}).result == 0

    mod = parse_source(textwrap.dedent(src), filename="<walrus_while>")
    fn = next(f for f in mod.functions if f.name == "walrus_while_const")
    cfg = lower_to_ssa(fn, mod)
    assert len(cfg.loops) == 1
    loop_ir = cfg.loops[0]
    assert "x" in loop_ir.modified_vars
    hdr_bb = cfg.blocks[loop_ir.header_id]
    phi_names = {ins.target.name for ins in hdr_bb.instrs if isinstance(ins, PhiInstr)}
    assert "x" in phi_names
    branch = hdr_bb.terminator
    assert isinstance(branch, BranchInstr)
    assert any(v.name == "x" for v in branch.walrus_defs)


def test_walrus_in_while_symbolic_param_does_not_infinite_loop() -> None:
    src = """
def walrus_while_param(x: int) -> int:
    c = 0
    while (x := x - 1) > 0:
        c += 1
    return c
"""
    # Must terminate the loop in 4 iterations (raising InterpreterUnsupportedError for
    # unannotated symbolic while bound, NOT StepLimitExceededError from an infinite loop).
    with pytest.raises(InterpreterUnsupportedError):
        _run_fn(src, "walrus_while_param", {"x": 5}, max_steps=500)


def test_termination_does_not_falsely_refute_walrus_while() -> None:
    src = """
from guarantees import terminates

@terminates
def countdown_walrus(x: int) -> int:
    while (x := x - 1) > 0:
        pass
    return x
"""
    report = analyze_source(src)
    res = find_check(report, "terminates", function="countdown_walrus")
    assert res.outcome is not Outcome.REFUTED


@pytest.mark.parametrize(
    ("fn_name", "inputs", "expected"),
    [
        ("multi_walrus", {"x": 5}, (22, 16)),
        ("self_assign_walrus", {"x": 5}, 16),
        ("aug_assign_walrus", {"x": 5}, 15),
        ("chained_assign_walrus", {"x": 5}, (6, 6, 6)),
        ("expr_stmt_walrus", {"x": 5}, 6),
        ("assert_walrus", {"x": 5}, 6),
        ("for_iter_walrus_unmodified", {"xs": [1, 2, 3]}, (6, [1, 2, 3])),
        ("for_iter_walrus_modified_in_body", {}, [3]),
        ("comp_walrus", {}, ([1, 3, 6], 6)),
        ("match_walrus", {"a": 4}, (5, 10)),
    ],
)
def test_walrus_across_statements_and_expressions(
    fn_name: str, inputs: dict[str, object], expected: object
) -> None:
    src = """
def multi_walrus(x: int) -> tuple[int, int]:
    y = (x := x + 1) + (x := x + 10)
    return (y, x)

def self_assign_walrus(x: int) -> int:
    x = (x := x + 1) + 10
    return x

def aug_assign_walrus(x: int) -> int:
    x += (x := 10)
    return x

def chained_assign_walrus(x: int) -> tuple[int, int, int]:
    a = b = (x := x + 1)
    return (a, b, x)

def expr_stmt_walrus(x: int) -> int:
    (x := x + 1)
    return x

def assert_walrus(x: int) -> int:
    assert (x := x + 1) > 0
    return x

def for_iter_walrus_unmodified(xs: list[int]) -> tuple[int, list[int]]:
    total = 0
    for i in (ys := xs):
        total += i
    return (total, ys)

def for_iter_walrus_modified_in_body() -> list[int]:
    ys = []
    for i in (ys := [1, 2, 3]):
        ys = [i]
    return ys

def comp_walrus() -> tuple[list[int], int]:
    acc = 0
    out = [acc := acc + i for i in [1, 2, 3]]
    return (out, acc)

def match_walrus(a: int) -> tuple[int, int]:
    match (x := a + 1):
        case v if (z := v * 2) > 5:
            return (x, z)
        case _:
            return (x, -1)
"""
    assert _run_fn(src, fn_name, inputs).result == expected


# ---------------------------------------------------------------------------
# 3. Unbound container/string/bytes calls & shadowing
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("src", "expected"),
    [
        ("def f(xs: list[int]) -> None:\n    list.append(xs, 1)\n", True),
        ("def f(d: dict[int, int], e: dict[int, int]) -> None:\n    dict.update(d, e)\n", True),
        ("def f(s: set[int]) -> None:\n    set.add(s, 1)\n", True),
        ("def f(fs: frozenset[int]) -> frozenset[int]:\n    return frozenset.copy(fs)\n", True),
        ("def f(t: tuple[int, ...]) -> int:\n    return tuple.count(t, 1)\n", True),
        ("def f(ba: bytearray) -> None:\n    bytearray.append(ba, 1)\n", True),
        ("def f(s: str) -> str:\n    return str.lower(s)\n", True),
        ("def f(b: bytes) -> bytes:\n    return bytes.lower(b)\n", True),
        ("import builtins\ndef f(xs: list[int]) -> None:\n    builtins.list.append(xs, 1)\n", True),
        ("import builtins\ndef f(s: str) -> str:\n    return builtins.str.lower(s)\n", True),
        ("import builtins\ndef f(b: bytes) -> bytes:\n    return builtins.bytes.lower(b)\n", True),
        ("import builtins as b\ndef f(s: str) -> str:\n    return b.str.lower(s)\n", True),
        ("from builtins import list as L\ndef f(xs: list[int]) -> None:\n    L.append(xs, 1)\n", True),
        ("def f(xs: list[int]) -> dict[int, None]:\n    return dict.fromkeys(xs)\n", False),
        ("def f(s: str) -> bytes:\n    return bytes.fromhex(s)\n", False),
        ("def f(a: str, b: str) -> dict[int, int]:\n    return str.maketrans(a, b)\n", False),
        ("def f(s: str) -> str:\n    str = s\n    return str.lower()\n", False),
        ("class MyObj:\n    def lower(self, x: str) -> str:\n        return x\ndef f(s: str) -> str:\n    str = MyObj()\n    return str.lower(s)\n", False),
        ("def f(list, xs: list[int]) -> None:\n    list.append(xs)\n", False),
        ("class Fake:\n    def lower(self, b: bytes) -> bytes:\n        return b\nbytes = Fake()\ndef f(b: bytes) -> bytes:\n    return bytes.lower(b)\n", False),
        ("class FakeB:\n    list = None\ndef f(xs: list[int]) -> None:\n    builtins = FakeB()\n    builtins.list.append(xs, 1)\n", False),
    ],
)
def test_is_unbound_container_call_scope_aware(src: str, expected: bool) -> None:
    mod = parse_source(src, filename="<unbound>")
    fn = next(f for f in mod.functions if f.name == "f")
    calls = [n for n in ast.walk(fn.node) if isinstance(n, ast.Call)]
    # Pick the method-attribute call being tested.
    attr_calls = [c for c in calls if isinstance(c.func, ast.Attribute)]
    assert len(attr_calls) == 1
    assert is_unbound_container_call(attr_calls[0], mod, id(fn.node)) is expected


def test_lowering_ghost_ticks_and_allocs_for_unbound_calls() -> None:
    src = """
import builtins

def f_str(s: str) -> str:
    return str.lower(s)

def f_bstr(s: str) -> str:
    return builtins.str.lower(s)

def f_blist_append(xs: list[int]) -> None:
    builtins.list.append(xs, 1)

def f_blist_extend(xs: list[int], ys: list[int]) -> None:
    builtins.list.extend(xs, ys)

def f_bdict_update(d: dict[int, int], other: dict[int, int]) -> None:
    builtins.dict.update(d, other)

def f_bset_update(s: set[int], other: set[int]) -> None:
    builtins.set.update(s, other)

def f_shadowed_str(s: str) -> str:
    str = s
    return str.lower()
"""
    mod = parse_source(textwrap.dedent(src), filename="<ghosts>")
    by_name = {f.name: lower_to_ssa(f, mod) for f in mod.functions}

    for fname in ("f_str", "f_bstr"):
        ticks = [t for t in by_name[fname].all_ghost_ticks() if t.canonical_callee]
        assert len(ticks) == 1
        assert ticks[0].size_expr is not None and ast.unparse(ticks[0].size_expr) == "s"

    app_ticks = [t for t in by_name["f_blist_append"].all_ghost_ticks() if t.canonical_callee]
    assert len(app_ticks) == 1
    assert app_ticks[0].size_expr is not None and ast.unparse(app_ticks[0].size_expr) == "xs"

    ext_allocs = [a for a in by_name["f_blist_extend"].all_ghost_allocs() if a.kind == "list_extend"]
    assert len(ext_allocs) == 1
    assert ext_allocs[0].count_expr is not None and ast.unparse(ext_allocs[0].count_expr) == "len(ys)"

    dupd_allocs = [a for a in by_name["f_bdict_update"].all_ghost_allocs() if a.kind == "dict_update"]
    assert len(dupd_allocs) == 1
    assert dupd_allocs[0].count_expr is not None and ast.unparse(dupd_allocs[0].count_expr) == "len(other)"

    supd_allocs = [a for a in by_name["f_bset_update"].all_ghost_allocs() if a.kind == "set_update"]
    assert len(supd_allocs) == 1
    assert supd_allocs[0].count_expr is not None and ast.unparse(supd_allocs[0].count_expr) == "len(other)"

    sh_ticks = [t for t in by_name["f_shadowed_str"].all_ghost_ticks() if t.canonical_callee]
    assert len(sh_ticks) == 1
    assert sh_ticks[0].size_expr is not None and ast.unparse(sh_ticks[0].size_expr) == "str"


def test_interpreter_executes_builtins_unbound_calls_and_checks_receiver_type() -> None:
    src = """
import builtins

def append_qualified(xs: list[int]) -> list[int]:
    builtins.list.append(xs, 99)
    return xs

def lower_qualified(s: str) -> str:
    return builtins.str.lower(s)

def wrong_receiver(xs: list[int]) -> str:
    return str.lower(xs)
"""
    tr1 = _run_fn(src, "append_qualified", {"xs": [1, 2]})
    assert tr1.result == [1, 2, 99]

    tr2 = _run_fn(src, "lower_qualified", {"s": "AbC"})
    assert tr2.result == "abc"
    assert str(tr2.executed_complexity) != "O(1)"

    tr3 = _run_fn(src, "wrong_receiver", {"xs": [1, 2]})
    assert tr3.raised == "TypeError"


def test_complexity_and_termination_with_unbound_str_and_builtins_list() -> None:
    src = """
import builtins
from guarantees import O, complexity, terminates

@complexity(O("1"))
def str_lower_not_o1(s: str) -> str:
    return str.lower(s)

@complexity(O("n"))
def str_lower_is_on(s: str) -> str:
    return str.lower(s)

@complexity(O("1"))
def builtins_str_lower_not_o1(s: str) -> str:
    return builtins.str.lower(s)

@complexity(O("n"))
def builtins_str_lower_is_on(s: str) -> str:
    return builtins.str.lower(s)

@terminates
def infinite_builtins_append(xs: list[int]) -> None:
    for x in xs:
        builtins.list.append(xs, x)
"""
    report = analyze_source(src)
    assert find_check(report, "complexity", function="str_lower_not_o1").outcome is not Outcome.VERIFIED
    assert find_check(report, "complexity", function="str_lower_is_on").outcome is Outcome.VERIFIED
    assert find_check(report, "complexity", function="builtins_str_lower_not_o1").outcome is not Outcome.VERIFIED
    assert find_check(report, "complexity", function="builtins_str_lower_is_on").outcome is Outcome.VERIFIED
    assert find_check(report, "terminates", function="infinite_builtins_append").outcome is Outcome.REFUTED
