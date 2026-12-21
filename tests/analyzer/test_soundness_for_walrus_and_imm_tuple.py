"""Soundness tests for newly bound walrus targets in ``for`` iterables and
recursive tuple/global/local immutability tracking in concurrency analysis."""

from __future__ import annotations

import textwrap

import pytest

from guarantees.analyzer.backends.concurrency import (
    _is_known_immutable_type,
    check_thread_safe_all,
)
from guarantees.analyzer.backends.ir_interpreter import run_safe_sample
from guarantees.analyzer.callgraph import CallGraph
from guarantees.analyzer.engine import analyze_source
from guarantees.analyzer.ir import AssignInstr, BranchInstr, PhiInstr
from guarantees.analyzer.lowering import lower_to_ssa
from guarantees.analyzer.parser import parse_source
from guarantees.analyzer.results import Outcome, ReasonCode
from guarantees.analyzer.stubs import StubRegistry
from tests.conftest import find_check


def _run_fn(src: str, fn_name: str, inputs: dict[str, object], *, max_steps: int = 2000):
    mod = parse_source(textwrap.dedent(src), filename="<test>")
    cg = CallGraph.build([mod])
    fn = next(f for f in mod.functions if f.name == fn_name)
    size_map = {k: k for k in inputs}
    return run_safe_sample(fn, mod, inputs, size_map, cg, StubRegistry(), max_steps=max_steps)


# ---------------------------------------------------------------------------
# 1. Walrus targets newly bound in `for` iterables and mutated in the body
# ---------------------------------------------------------------------------


def test_for_iter_newly_bound_walrus_reassigned_in_body_returns_3() -> None:
    src = """
def sum_len_then_clear() -> int:
    total = 0
    for x in (xs := [1, 2, 3]):
        total += len(xs)
        xs = []
    return total
"""
    assert _run_fn(src, "sum_len_then_clear", {}).result == 3

    mod = parse_source(textwrap.dedent(src), filename="<for_walrus>")
    fn = mod.functions_by_qualname["sum_len_then_clear"]
    cfg = lower_to_ssa(fn, mod)
    loop = cfg.loops[0]
    hdr_bb = cfg.blocks[loop.header_id]
    phis = [ins for ins in hdr_bb.instrs if isinstance(ins, PhiInstr)]
    xs_phis = [p for p in phis if p.target.name == "xs"]
    assert len(xs_phis) == 1
    branch = next(ins for ins in hdr_bb.instrs if isinstance(ins, BranchInstr))
    assert xs_phis[0].target not in branch.walrus_defs
    pre_incoming = [
        (bid, sv) for bid, sv in xs_phis[0].incoming if bid not in loop.body_ids
    ]
    assert len(pre_incoming) == 1
    pre_bid, pre_xs_var = pre_incoming[0]
    pre_bb = cfg.blocks[pre_bid]
    pre_assigns = [ins for ins in pre_bb.instrs if isinstance(ins, AssignInstr)]
    assert any(pre_xs_var in ins.walrus_defs for ins in pre_assigns)


@pytest.mark.parametrize(
    ("src", "fn_name", "expected"),
    [
        (
            """
def for_walrus_zero_iters() -> list[int]:
    for x in (xs := []):
        xs = [1]
    return xs
""",
            "for_walrus_zero_iters",
            [],
        ),
        (
            """
def for_walrus_early_break() -> int:
    total = 0
    for x in (xs := [1, 2, 3]):
        total += len(xs)
        xs = []
        break
    return total
""",
            "for_walrus_early_break",
            3,
        ),
        (
            """
def for_walrus_continue_uses_updated() -> int:
    total = 0
    for x in (xs := [1, 2, 3]):
        total += len(xs)
        xs = []
        if x == 1:
            continue
    return total
""",
            "for_walrus_continue_uses_updated",
            3,
        ),
        (
            """
def for_walrus_conditional_reassign() -> int:
    total = 0
    for x in (xs := [1, 2, 3]):
        total += len(xs)
        if x == 2:
            xs = []
    return total
""",
            "for_walrus_conditional_reassign",
            6,
        ),
        (
            """
def for_walrus_orelse_sees_final_binding() -> int:
    for x in (xs := [1, 2, 3]):
        xs = []
    else:
        return len(xs)
    return -1
""",
            "for_walrus_orelse_sees_final_binding",
            0,
        ),
        (
            """
def for_walrus_in_nested_loop() -> int:
    total = 0
    for _ in range(2):
        for x in (xs := [1, 2, 3]):
            total += len(xs)
            xs = []
    return total
""",
            "for_walrus_in_nested_loop",
            6,
        ),
        (
            """
def for_walrus_target_same_name() -> int:
    for xs in (xs := [1, 2, 3]):
        pass
    return xs
""",
            "for_walrus_target_same_name",
            3,
        ),
    ],
)
def test_for_iter_newly_bound_walrus_control_flow_variants(
    src: str, fn_name: str, expected: object
) -> None:
    assert _run_fn(src, fn_name, {}).result == expected


def test_for_iter_newly_bound_walrus_percentile_and_ensures() -> None:
    src = """
from guarantees import O, ensures, input_dist, percentile_complexity
from guarantees.distributions import DiscreteUniform

@input_dist(n=DiscreteUniform(0, 0))
@percentile_complexity(0.95, O("1"))
@ensures(lambda n, result: result == 3)
def sum_len_then_clear(n: int) -> int:
    total = 0
    for x in (xs := [1, 2, 3]):
        total += len(xs)
        xs = []
    return total
"""
    report = analyze_source(src)
    pct = find_check(report, "percentile_complexity", function="sum_len_then_clear")
    assert pct.outcome is Outcome.VERIFIED
    ens = find_check(report, "ensures", function="sum_len_then_clear")
    assert ens.outcome is not Outcome.REFUTED


# ---------------------------------------------------------------------------
# 2. Recursive tuple immutability type checks
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw_type", "expected"),
    [
        ("tuple", False),
        ("builtins.tuple", False),
        ("typing.Tuple", False),
        ("tuple[]", False),
        ("tuple[...]", False),
        ("tuple[()]", True),
        ("builtins.tuple[()]", True),
        ("typing.Tuple[()]", True),
        ("tuple[int, int]", True),
        ("tuple[int, ...]", True),
        ("tuple[str, tuple[int, float]]", True),
        ("tuple[list[int], ...]", False),
        ("tuple[int, list[int]]", False),
        ("tuple[dict[str, int], str]", False),
        ("tuple[str, tuple[int, list[int]]]", False),
        ("tuple[int, str] | None", False),
        ("tuple[int, ...", False),
        ("int", True),
        ("str", True),
    ],
)
def test_is_known_immutable_type_recursive_tuples(raw_type: str, expected: bool) -> None:
    assert _is_known_immutable_type(raw_type) is expected


# ---------------------------------------------------------------------------
# 3. Concurrency soundness for mutable tuples, tuple() calls, and aliases
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "src",
    [
        """
import threading
from guarantees import thread_safe

LOCK = threading.Lock()
ROWS: tuple[list[int], ...] = ([1],)

@thread_safe
def mutate_aliased_tuple_elem() -> None:
    with LOCK:
        local = ROWS
    local[0].append(1)
""",
        """
import threading
from guarantees import thread_safe

LOCK = threading.Lock()
SHARED_ROWS: list[list[int]] = [[1]]

@thread_safe
def mutate_tuple_copy_elem() -> None:
    with LOCK:
        local = tuple(SHARED_ROWS)
    local[0].append(1)
""",
        """
import threading
from guarantees import thread_safe

LOCK = threading.Lock()
SHARED_ROW: list[int] = [1]

@thread_safe
def mutate_tuple_literal_elem() -> None:
    with LOCK:
        local = (SHARED_ROW, 0)
    local[0].append(1)
""",
    ],
)
def test_mutable_tuple_alias_outside_lock_is_refuted(src: str) -> None:
    mod = parse_source(textwrap.dedent(src), filename="<tuple_alias>")
    cg = CallGraph.build([mod])
    res_map = check_thread_safe_all(cg)
    assert len(res_map) == 1
    res = next(iter(res_map.values()))
    assert res.outcome is Outcome.REFUTED
    assert res.reason_code is ReasonCode.UNSYNCHRONIZED_STATE


@pytest.mark.parametrize(
    "src",
    [
        """
import threading
from guarantees import thread_safe

LOCK = threading.Lock()
ROWS: tuple[list[int], ...] = ([1],)

@thread_safe
def write_aliased_tuple_elem() -> None:
    with LOCK:
        local = ROWS
    local[0][0] = 2
""",
        """
import threading
from guarantees import thread_safe

LOCK = threading.Lock()
SHARED_ROWS: list[list[int]] = [[1]]

@thread_safe
def write_tuple_copy_elem() -> None:
    with LOCK:
        local = tuple(SHARED_ROWS)
    local[0][0] = 2
""",
        """
import threading
from guarantees import thread_safe

LOCK = threading.Lock()
SHARED_ROW: list[int] = [1]

@thread_safe
def write_tuple_literal_elem() -> None:
    with LOCK:
        local = (SHARED_ROW, 0)
    local[0][0] = 2
""",
    ],
)
def test_mutable_tuple_alias_index_write_outside_lock_is_refuted_end_to_end(src: str) -> None:
    report = analyze_source(src)
    res = find_check(report, "thread_safe")
    assert res.outcome is Outcome.REFUTED
    assert res.reason_code is ReasonCode.UNSYNCHRONIZED_STATE


def test_immutable_tuple_coords_alias_outside_lock_is_verified() -> None:
    src = """
import threading
from guarantees import thread_safe

LOCK = threading.Lock()
COORDS: tuple[int, int] = (1, 2)

@thread_safe
def read_coords() -> int:
    with LOCK:
        c = COORDS
    return c[0]
"""
    report = analyze_source(src)
    res = find_check(report, "thread_safe", function="read_coords")
    assert res.outcome is Outcome.VERIFIED


# ---------------------------------------------------------------------------
# 4. Module-level compound statements and local NamedExpr/Match rebinds
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "module_init",
    [
        """
COND: bool = True
G = 0
if COND:
    G = []
""",
        """
ITEMS: list[object] = [[]]
G = 0
for G in ITEMS:
    pass
""",
        """
COND: bool = True
G = 0
if COND:
    if (G := []):
        pass
""",
        """
OBJ: object = []
G = 0
match OBJ:
    case G:
        pass
""",
    ],
)
def test_global_rebound_mutably_in_module_compound_stmt_is_refuted(module_init: str) -> None:
    src = f"""
import threading
from guarantees import thread_safe

LOCK = threading.Lock()
{module_init}

@thread_safe
def read_global_alias() -> object:
    with LOCK:
        local = G
    return local
"""
    report = analyze_source(src)
    res = find_check(report, "thread_safe", function="read_global_alias")
    assert res.outcome is Outcome.REFUTED
    assert res.reason_code is ReasonCode.UNSYNCHRONIZED_STATE


@pytest.mark.parametrize(
    "mutator_body",
    [
        """
    y = 0
    if (y := SHARED_LIST):
        _state = y
""",
        """
    y = 0
    match obj:
        case y:
            _state = y
""",
    ],
)
def test_local_rebound_via_walrus_or_match_taints_global_state(mutator_body: str) -> None:
    src = f"""
import threading
from guarantees import thread_safe

LOCK = threading.Lock()
SHARED_LIST: list[int] = [1]
_state = 0

def update_state(obj: object) -> None:
    global _state
{mutator_body}

@thread_safe
def read_state_alias() -> object:
    with LOCK:
        local = _state
    return local
"""
    report = analyze_source(src)
    res = find_check(report, "thread_safe", function="read_state_alias")
    assert res.outcome is Outcome.REFUTED
    assert res.reason_code is ReasonCode.UNSYNCHRONIZED_STATE
