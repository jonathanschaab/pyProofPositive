"""Soundness and precision edge-case tests across analyzer backends."""

from __future__ import annotations

import pytest

from guarantees.analyzer import Outcome, ReasonCode, analyze_source
from tests.conftest import find_check


# ---------------------------------------------------------------------------
# 1. @thread_safe instance lock remapping across callees
# ---------------------------------------------------------------------------


def test_thread_safe_other_instance_unlocked_write_refuted() -> None:
    src = """
from __future__ import annotations
import threading
from guarantees import thread_safe

class Account:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.balance = 0

    def _credit(self, amt: int) -> None:
        self.balance += amt

    @thread_safe
    def transfer(self, other: Account, amt: int) -> None:
        with self.lock:
            self.balance -= amt
            other._credit(amt)
"""
    report = analyze_source(src)
    res = find_check(report, "thread_safe", function="transfer")
    assert res.outcome is Outcome.REFUTED
    assert res.reason_code is ReasonCode.UNSYNCHRONIZED_STATE


def test_thread_safe_other_instance_lock_order_deadlock_not_self_deadlock() -> None:
    src = """
from __future__ import annotations
import threading
from guarantees import thread_safe

class Account:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.balance = 0

    def _credit(self, amt: int) -> None:
        with self.lock:
            self.balance += amt

    @thread_safe
    def transfer(self, other: Account, amt: int) -> None:
        with self.lock:
            self.balance -= amt
            other._credit(amt)
"""
    report = analyze_source(src)
    res = find_check(report, "thread_safe", function="transfer")
    assert res.outcome is Outcome.REFUTED
    assert res.reason_code is ReasonCode.LOCK_ORDER_CYCLE
    assert res.reason_code is not ReasonCode.SELF_DEADLOCK


def test_thread_safe_same_instance_callee_under_held_lock_verified() -> None:
    src = """
import threading
from guarantees import thread_safe

class Account:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.balance = 0

    def _credit(self, amt: int) -> None:
        self.balance += amt

    @thread_safe
    def deposit(self, amt: int) -> None:
        with self.lock:
            self._credit(amt)
"""
    report = analyze_source(src)
    res = find_check(report, "thread_safe", function="deposit")
    assert res.outcome is Outcome.VERIFIED


# ---------------------------------------------------------------------------
# 2. @terminates iterable growth with exits, shrinks, or raising operations
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("fn_name", "src"),
    [
        (
            "grow_with_break",
            """
from guarantees import terminates

@terminates
def grow_with_break(arr: list[int]) -> int:
    count = 0
    for x in arr:
        arr.append(x)
        count += 1
        if count > 3:
            break
    return count
""",
        ),
        (
            "grow_with_shrink_pop",
            """
from guarantees import terminates

@terminates
def grow_with_shrink_pop(arr: list[int]) -> None:
    for x in arr:
        arr.append(x)
        arr.pop()
        arr.pop()
""",
        ),
        (
            "grow_with_shrink_clear",
            """
from guarantees import terminates

@terminates
def grow_with_shrink_clear(arr: list[int]) -> None:
    for x in arr:
        arr.append(x)
        if x == 0:
            arr.clear()
""",
        ),
        (
            "grow_with_shrink_del",
            """
from guarantees import terminates

@terminates
def grow_with_shrink_del(arr: list[int]) -> None:
    for x in arr:
        arr.append(x)
        del arr[0]
""",
        ),
        (
            "grow_with_shrink_slice_assign",
            """
from guarantees import terminates

@terminates
def grow_with_shrink_slice_assign(arr: list[int]) -> None:
    for x in arr:
        arr.append(x)
        arr[:] = []
""",
        ),
        (
            "grow_with_possible_raise",
            """
from guarantees import terminates

@terminates
def grow_with_possible_raise(arr: list[int]) -> int:
    acc = 0
    for x in arr:
        arr.append(x)
        acc += 10 // x
    return acc
""",
        ),
    ],
)
def test_terminates_iterable_growth_with_exit_shrink_or_raise_inconclusive(
    fn_name: str, src: str
) -> None:
    report = analyze_source(src)
    res = find_check(report, "terminates", function=fn_name)
    assert res.outcome is Outcome.INCONCLUSIVE


def test_terminates_unconditional_iterable_growth_still_refuted() -> None:
    src = """
from guarantees import terminates

@terminates
def grow_forever(arr: list[int]) -> None:
    for x in arr:
        arr.append(x)
"""
    report = analyze_source(src)
    res = find_check(report, "terminates", function="grow_forever")
    assert res.outcome is Outcome.REFUTED


# ---------------------------------------------------------------------------
# 3. @max_memory big-int bit-width bound on constant loops
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("fn_name", "src"),
    [
        (
            "mul_huge_constant",
            """
from guarantees import max_memory

@max_memory(bytes=lambda: 1024)
def mul_huge_constant() -> int:
    x = 1
    for _ in range(10):
        x *= 10 ** 18
    return x
""",
        ),
        (
            "shift_large_constant",
            """
from guarantees import max_memory

@max_memory(bytes=lambda: 1024)
def shift_large_constant() -> int:
    x = 1
    for _ in range(10):
        x <<= 20
    return x
""",
        ),
        (
            "square_large_init",
            """
from guarantees import max_memory

@max_memory(bytes=lambda: 1024)
def square_large_init() -> int:
    x = 1 << 40
    for _ in range(3):
        x *= x
    return x
""",
        ),
        (
            "mul_unknown_init_param",
            """
from guarantees import max_memory

@max_memory(bytes=lambda x: 1024)
def mul_unknown_init_param(x: int) -> int:
    for _ in range(10):
        x *= 2
    return x
""",
        ),
    ],
)
def test_max_memory_bigint_bit_width_overflow_inconclusive(fn_name: str, src: str) -> None:
    report = analyze_source(src)
    res = find_check(report, "max_memory", function=fn_name)
    assert res.outcome is Outcome.INCONCLUSIVE
    assert any(h.code is ReasonCode.BIGINT_GROWTH_UNBOUNDED for h in res.hints)


def test_max_memory_small_bounded_doubling_loop_verified() -> None:
    src = """
from guarantees import max_memory

@max_memory(bytes=lambda: 1024)
def bounded_double() -> int:
    x = 1
    for _ in range(10):
        x *= 2
    return x
"""
    report = analyze_source(src)
    res = find_check(report, "max_memory", function="bounded_double")
    assert res.outcome is Outcome.VERIFIED


# ---------------------------------------------------------------------------
# 4. Nested-sequence comparison costing in @complexity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("fn_name", "src"),
    [
        (
            "min_nested_lists",
            """
from guarantees import O, complexity

@complexity(O("a + b"))
def min_nested_lists(a: list[list[int]], b: list[list[int]]) -> list[list[int]]:
    return min(a, b)
""",
        ),
        (
            "max_list_of_str",
            """
from guarantees import O, complexity

@complexity(O("a + b"))
def max_list_of_str(a: list[str], b: list[str]) -> list[str]:
    return max(a, b)
""",
        ),
        (
            "min_tuple_of_lists",
            """
from guarantees import O, complexity

@complexity(O("a + b"))
def min_tuple_of_lists(a: tuple[list[int], ...], b: tuple[list[int], ...]) -> tuple[list[int], ...]:
    return min(a, b)
""",
        ),
        (
            "min_untyped_args",
            """
from typing import Any
from guarantees import O, complexity

@complexity(O("a + b"))
def min_untyped_args(a: Any, b: Any) -> Any:
    return min(a, b)
""",
        ),
    ],
)
def test_complexity_min_max_nested_or_unknown_sequences_inconclusive(
    fn_name: str, src: str
) -> None:
    report = analyze_source(src)
    res = find_check(report, "complexity", function=fn_name)
    assert res.outcome is Outcome.INCONCLUSIVE


@pytest.mark.parametrize(
    ("fn_name", "src"),
    [
        (
            "min_int_lists",
            """
from guarantees import O, complexity

@complexity(O("xs + ys"))
def min_int_lists(xs: list[int], ys: list[int]) -> list[int]:
    return min(xs, ys)
""",
        ),
        (
            "min_strings",
            """
from guarantees import O, complexity

@complexity(O("a + b"))
def min_strings(a: str, b: str) -> str:
    return min(a, b)
""",
        ),
        (
            "min_scalars",
            """
from guarantees import O, complexity

@complexity(O("1"))
def min_scalars(a: int, b: float) -> float:
    return min(a, b)
""",
        ),
    ],
)
def test_complexity_min_max_scalar_and_flat_sequences_verified(
    fn_name: str, src: str
) -> None:
    report = analyze_source(src)
    res = find_check(report, "complexity", function=fn_name)
    assert res.outcome is Outcome.VERIFIED


# ---------------------------------------------------------------------------
# 5. Tier 1a exact Uniform interval crash guard
# ---------------------------------------------------------------------------


def test_percentile_complexity_uniform_div_by_zero_not_falsely_verified() -> None:
    src = """
from guarantees import O, Uniform, input_dist, percentile_complexity

@input_dist(x=Uniform(0.0, 1.0))
@percentile_complexity(0.9, O("1"), seed=1)
def uniform_zero_div(x: float) -> float:
    if x < 0.5:
        return 1.0 / 0.0
    return x
"""
    report = analyze_source(src)
    res = find_check(report, "percentile_complexity", function="uniform_zero_div")
    assert res.outcome is not Outcome.VERIFIED
    assert res.reason_code is ReasonCode.UNHANDLED_RAISE


def test_percentile_complexity_uniform_safe_branch_verified() -> None:
    src = """
from guarantees import O, Uniform, input_dist, percentile_complexity

@input_dist(x=Uniform(0.0, 1.0))
@percentile_complexity(0.5, O("1"))
def uniform_safe(x: float) -> float:
    if x < 0.5:
        return x * 2.0
    return x / 2.0
"""
    report = analyze_source(src)
    res = find_check(report, "percentile_complexity", function="uniform_safe")
    assert res.outcome is Outcome.VERIFIED


# ---------------------------------------------------------------------------
# 6. @non_blocking while True with potential exception exit
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("fn_name", "src"),
    [
        (
            "loop_with_call",
            """
from guarantees import non_blocking

def maybe_stop() -> None:
    pass

@non_blocking
async def loop_with_call() -> None:
    while True:
        maybe_stop()
""",
        ),
        (
            "loop_with_subscript",
            """
from guarantees import non_blocking

@non_blocking
async def loop_with_subscript(xs: list[int]) -> int:
    i = 0
    acc = 0
    while True:
        acc += xs[i]
        i += 1
    return acc
""",
        ),
        (
            "loop_with_var_div",
            """
from guarantees import non_blocking

@non_blocking
async def loop_with_var_div(d: int) -> int:
    x = 10
    while True:
        x = x // d
    return x
""",
        ),
    ],
)
def test_non_blocking_while_true_with_raising_construct_inconclusive(
    fn_name: str, src: str
) -> None:
    report = analyze_source(src)
    res = find_check(report, "non_blocking", function=fn_name)
    assert res.outcome is Outcome.INCONCLUSIVE


@pytest.mark.parametrize(
    ("fn_name", "src"),
    [
        (
            "pure_pass_loop",
            """
from guarantees import non_blocking

@non_blocking
async def pure_pass_loop() -> None:
    while True:
        pass
""",
        ),
        (
            "pure_arith_loop",
            """
from guarantees import non_blocking

@non_blocking
async def pure_arith_loop() -> int:
    x = 0
    while True:
        x += 1
    return x
""",
        ),
    ],
)
def test_non_blocking_pure_while_true_still_refuted(fn_name: str, src: str) -> None:
    report = analyze_source(src)
    res = find_check(report, "non_blocking", function=fn_name)
    assert res.outcome is Outcome.REFUTED


# ---------------------------------------------------------------------------
# 7. @sanitized augmented non-+ LHS demotion
# ---------------------------------------------------------------------------


def test_sanitized_aug_mod_demotes_lhs_name() -> None:
    src = """
import html
from guarantees import sanitized, sink

@sink("html")
def render_html(body: str) -> str:
    return body

@sanitized(arg="user", sink="html")
def bad_mod_aug(user: str) -> str:
    safe = html.escape(user)
    safe %= ()
    return render_html(safe)
"""
    report = analyze_source(src)
    res = find_check(report, "sanitized", function="bad_mod_aug")
    assert res.outcome is not Outcome.VERIFIED


def test_sanitized_aug_mul_demotes_subscript_cell() -> None:
    src = """
import html
from guarantees import sanitized, sink

@sink("html")
def render_html(body: str) -> str:
    return body

@sanitized(arg="user", sink="html")
def bad_subscript_aug(user: str) -> str:
    items = [html.escape(user)]
    items[0] *= 2
    return render_html(items[0])
"""
    report = analyze_source(src)
    res = find_check(report, "sanitized", function="bad_subscript_aug")
    assert res.outcome is not Outcome.VERIFIED


def test_sanitized_aug_add_preserves_sanitized_lhs() -> None:
    src = """
import html
from guarantees import sanitized, sink

@sink("html")
def render_html(body: str) -> str:
    return body

@sanitized(arg="user", sink="html")
def good_add_aug(user: str) -> str:
    safe = html.escape(user)
    safe += "!"
    return render_html(safe)
"""
    report = analyze_source(src)
    res = find_check(report, "sanitized", function="good_add_aug")
    assert res.outcome is Outcome.VERIFIED


# ---------------------------------------------------------------------------
# 8. shapes.py UnaryOp(Not) and constant-branch pruning
# ---------------------------------------------------------------------------


def test_shapes_unary_not_reports_unsupported() -> None:
    src = """
from typing import Annotated, Any
from guarantees import Shape, preserves_shape

@preserves_shape
def bad_not(x: Annotated[Any, Shape("N")]) -> Annotated[Any, Shape("N")]:
    return not x
"""
    report = analyze_source(src)
    res = find_check(report, "preserves_shape", function="bad_not")
    assert res.outcome is Outcome.INCONCLUSIVE
    assert any(h.code is ReasonCode.UNSUPPORTED_CONSTRUCT for h in res.hints)


def test_shapes_constant_true_branch_prunes_dead_else() -> None:
    src = """
from typing import Annotated, Any
from guarantees import Shape, preserves_shape

@preserves_shape
def const_branch(
    x: Annotated[Any, Shape("N")],
    y: Annotated[Any, Shape("M")],
) -> Annotated[Any, Shape("N")]:
    flag = 2
    if flag > 1:
        return x
    return x + y
"""
    report = analyze_source(src)
    res = find_check(report, "preserves_shape", function="const_branch")
    assert res.outcome is Outcome.VERIFIED


def test_shapes_constant_false_branch_prunes_dead_then() -> None:
    src = """
from typing import Annotated, Any
from guarantees import Shape, preserves_shape

@preserves_shape
def const_false_branch(
    x: Annotated[Any, Shape("N")],
    y: Annotated[Any, Shape("M")],
) -> Annotated[Any, Shape("N")]:
    if False and True:
        return x + y
    return x
"""
    report = analyze_source(src)
    res = find_check(report, "preserves_shape", function="const_false_branch")
    assert res.outcome is Outcome.VERIFIED
