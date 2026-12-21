"""Soundness and precision tests for complexity and memory resource bounds."""

from __future__ import annotations

import pytest

from guarantees.analyzer.engine import analyze_source
from guarantees.analyzer.results import Outcome, ReasonCode


def _check_result(source: str, guarantee: str):
    report = analyze_source(source)
    matches = [r for r in report.results if r.guarantee == guarantee]
    assert len(matches) == 1, f"Expected 1 `{guarantee}` result, got: {report.results}"
    return matches[0]


# ---------------------------------------------------------------------------
# Nested-loop container growth: time complexity
# ---------------------------------------------------------------------------


def test_complexity_nested_dict_growth_not_verified_as_quadratic() -> None:
    source = """
from guarantees import O, complexity

@complexity(O("n^2"))
def quartic_via_nested_dict(n: int) -> int:
    d: dict[tuple[int, int], int] = {}
    for i in range(n):
        for j in range(n):
            d[(i, j)] = 1
    total = 0
    for a in d:
        for b in d:
            total += 1
    return total
"""
    res = _check_result(source, "complexity")
    assert res.outcome is not Outcome.VERIFIED
    assert res.details.get("inferred_upper") == "O(n^4)"


def test_complexity_nested_dict_growth_verifies_at_quartic() -> None:
    source = """
from guarantees import O, complexity

@complexity(O("n^4"))
def quartic_via_nested_dict(n: int) -> int:
    d: dict[tuple[int, int], int] = {}
    for i in range(n):
        for j in range(n):
            d[(i, j)] = 1
    total = 0
    for a in d:
        for b in d:
            total += 1
    return total
"""
    res = _check_result(source, "complexity")
    assert res.outcome is Outcome.VERIFIED


def test_complexity_nested_list_append_growth_rejects_quadratic() -> None:
    source = """
from guarantees import O, complexity

@complexity(O("n^2"))
def quartic_via_nested_list(n: int) -> int:
    out: list[int] = []
    for i in range(n):
        for j in range(n):
            out.append(1)
    total = 0
    for a in out:
        for b in out:
            total += 1
    return total
"""
    res = _check_result(source, "complexity")
    assert res.outcome is not Outcome.VERIFIED
    assert res.details.get("inferred_upper") == "O(n^4)"


def test_complexity_nested_str_concat_rejects_cubic() -> None:
    source = """
from guarantees import O, complexity

@complexity(O("n^3"))
def nested_str_concat(n: int) -> str:
    s: str = ""
    for i in range(n):
        for j in range(n):
            s += "a"
    return s
"""
    res = _check_result(source, "complexity")
    assert res.outcome is not Outcome.VERIFIED
    assert res.details.get("inferred_upper") == "O(n^4)"


def test_complexity_nested_while_container_growth_fails_closed() -> None:
    source = """
from guarantees import O, complexity, requires

@requires(lambda n: n >= 0)
@complexity(O("n^2"))
def inner_while_growth(n: int) -> int:
    out: list[int] = []
    for i in range(n):
        k = n
        while k > 0:
            # decreases: k
            out.append(k)
            k -= 1
    total = 0
    for x in out:
        total += x
    return total
"""
    res = _check_result(source, "complexity")
    assert res.outcome is Outcome.INCONCLUSIVE


def test_complexity_loop_modified_chunk_growth_fails_closed() -> None:
    source = """
from guarantees import O, complexity

@complexity(O("n^2"))
def growing_chunk_extend(n: int) -> int:
    chunk: list[int] = []
    out: list[int] = []
    for i in range(n):
        chunk.append(i)
        out.extend(chunk)
    total = 0
    for a in out:
        for b in out:
            total += 1
    return total
"""
    res = _check_result(source, "complexity")
    assert res.outcome is Outcome.INCONCLUSIVE


def test_complexity_nested_multiplicative_growth_fails_closed() -> None:
    source = """
from guarantees import O, complexity

@complexity(O("n^2"))
def nested_doubling(n: int) -> int:
    out: list[int] = [1]
    for i in range(n):
        for j in range(n):
            out *= 2
    return len(out)
"""
    res = _check_result(source, "complexity")
    assert res.outcome is Outcome.INCONCLUSIVE


def test_complexity_single_level_container_growth_remains_precise() -> None:
    dict_src = """
from guarantees import O, complexity

@complexity(O("n"))
def single_loop_dict(n: int) -> int:
    d: dict[int, int] = {}
    for i in range(n):
        d[i] = i
    total = 0
    for k in d:
        total += k
    return total
"""
    list_src = """
from guarantees import O, complexity

@complexity(O("n^2"))
def single_loop_list_quadratic_scan(n: int) -> int:
    out: list[int] = []
    for i in range(n):
        out.append(i)
    total = 0
    for a in out:
        for b in out:
            total += a + b
    return total
"""
    assert _check_result(dict_src, "complexity").outcome is Outcome.VERIFIED
    assert _check_result(list_src, "complexity").outcome is Outcome.VERIFIED


def test_complexity_triangular_nested_growth_verifies_quadratic() -> None:
    source = """
from guarantees import O, complexity

@complexity(O("n^2"))
def triangular_dict_growth(n: int) -> int:
    d: dict[tuple[int, int], int] = {}
    for i in range(n):
        for j in range(i):
            d[(i, j)] = j
    total = 0
    for k in d:
        total += 1
    return total
"""
    res = _check_result(source, "complexity")
    assert res.outcome is Outcome.VERIFIED


# ---------------------------------------------------------------------------
# Nested-loop container growth: peak memory
# ---------------------------------------------------------------------------


def test_memory_nested_list_growth_refutes_quadratic_post_copy_budget() -> None:
    source = """
from guarantees import max_memory, requires

@requires(lambda n: n >= 0)
@max_memory(bytes=lambda n: 1024 + 1000 * n * n)
def nested_list_growth(n: int) -> list[int]:
    out: list[int] = []
    for i in range(n):
        for j in range(n):
            out.append(1)
    res: list[int] = []
    for k in range(n):
        res = list(out)
    return res
"""
    res = _check_result(source, "max_memory")
    assert res.outcome is Outcome.REFUTED
    assert res.reason_code is ReasonCode.MEMORY_EXCEEDED


def test_memory_nested_str_concat_refutes_cubic_budget() -> None:
    source = """
from guarantees import max_memory, requires

@requires(lambda n: n >= 0)
@max_memory(bytes=lambda n: 1024 + 1000 * n * n * n)
def nested_str_concat(n: int) -> str:
    s: str = ""
    for i in range(n):
        for j in range(n):
            s += "a"
    return s
"""
    res = _check_result(source, "max_memory")
    assert res.outcome is Outcome.REFUTED
    assert res.reason_code is ReasonCode.MEMORY_EXCEEDED


def test_memory_nested_list_growth_verifies_with_quadratic_budget() -> None:
    source = """
from guarantees import max_memory, requires

@requires(lambda n: n >= 0)
@max_memory(bytes=lambda n: 1024 + 256 * n * n)
def nested_list_copy(n: int) -> list[int]:
    out: list[int] = []
    for i in range(n):
        for j in range(n):
            out.append(1)
    return list(out)
"""
    res = _check_result(source, "max_memory")
    assert res.outcome is Outcome.VERIFIED


def test_memory_nested_while_container_growth_fails_closed() -> None:
    source = """
from guarantees import max_memory, requires

@requires(lambda n: n >= 0)
@max_memory(bytes=lambda n: 1024 + 1000 * n * n)
def inner_while_list_growth(n: int) -> list[int]:
    out: list[int] = []
    for i in range(n):
        k = n
        while k > 0:
            # decreases: k
            out.append(k)
            k -= 1
    return list(out)
"""
    res = _check_result(source, "max_memory")
    assert res.outcome is Outcome.INCONCLUSIVE


def test_memory_nested_multiplicative_growth_fails_closed() -> None:
    source = """
from guarantees import max_memory, requires

@requires(lambda n: n >= 0)
@max_memory(bytes=lambda n: 1024 + 1000 * n * n)
def nested_str_doubling(n: int) -> str:
    s: str = "a"
    for i in range(n):
        for j in range(n):
            s += s
    return s
"""
    res = _check_result(source, "max_memory")
    assert res.outcome is Outcome.INCONCLUSIVE


def test_memory_single_level_list_and_str_growth_remain_precise() -> None:
    list_src = """
from guarantees import max_memory, requires

@requires(lambda n: n >= 0)
@max_memory(bytes=lambda n: 1024 + 256 * n)
def single_list_copy(n: int) -> list[int]:
    out: list[int] = []
    for i in range(n):
        out.append(1)
    return list(out)
"""
    str_src = """
from guarantees import max_memory, requires

@requires(lambda n: n >= 0)
@max_memory(bytes=lambda n: 1024 + 128 * n * n + 128 * n)
def single_str_concat(n: int) -> str:
    s: str = ""
    for i in range(n):
        s += "a"
    return s
"""
    assert _check_result(list_src, "max_memory").outcome is Outcome.VERIFIED
    assert _check_result(str_src, "max_memory").outcome is Outcome.VERIFIED


# ---------------------------------------------------------------------------
# Unknown-typed, subscript, and Sequence `+`, `*`, `+=`, `*=`
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("case_name", "source"),
    [
        (
            "nested_list_subscript_add",
            """
from guarantees import O, complexity

@complexity(O("1"))
def f(rows: list[list[int]]) -> list[int]:
    return rows[0] + rows[1]
""",
        ),
        (
            "nested_list_subscript_mul",
            """
from guarantees import O, complexity

@complexity(O("1"))
def f(rows: list[list[int]], n: int) -> list[int]:
    return rows[0] * n
""",
        ),
        (
            "local_from_subscript_iadd",
            """
from guarantees import O, complexity

@complexity(O("1"))
def f(rows: list[list[int]]) -> list[int]:
    x = rows[0]
    x += rows[1]
    return x
""",
        ),
        (
            "local_from_subscript_imul",
            """
from guarantees import O, complexity

@complexity(O("1"))
def f(rows: list[list[int]], n: int) -> list[int]:
    x = rows[0]
    x *= n
    return x
""",
        ),
        (
            "subscript_target_iadd",
            """
from guarantees import O, complexity

@complexity(O("1"))
def f(rows: list[list[int]]) -> None:
    rows[0] += rows[1]
""",
        ),
        (
            "subscript_target_imul",
            """
from guarantees import O, complexity

@complexity(O("1"))
def f(rows: list[list[int]], n: int) -> None:
    rows[0] *= n
""",
        ),
        (
            "dict_list_value_add",
            """
from guarantees import O, complexity

@complexity(O("1"))
def f(d: dict[str, list[int]], k1: str, k2: str) -> list[int]:
    return d[k1] + d[k2]
""",
        ),
        (
            "any_elem_add",
            """
from typing import Any
from guarantees import O, complexity

@complexity(O("1"))
def f(xs: list[Any]) -> Any:
    return xs[0] + xs[1]
""",
        ),
        (
            "any_elem_mul",
            """
from typing import Any
from guarantees import O, complexity

@complexity(O("1"))
def f(xs: list[Any], n: int) -> Any:
    return xs[0] * n
""",
        ),
        (
            "sequence_add_under_o1",
            """
from collections.abc import Sequence
from guarantees import O, complexity

@complexity(O("1"))
def f(a: Sequence[int], b: Sequence[int]) -> Sequence[int]:
    return a + b
""",
        ),
        (
            "sequence_mul_under_o1",
            """
from collections.abc import Sequence
from guarantees import O, complexity

@complexity(O("1"))
def f(a: Sequence[int], n: int) -> Sequence[int]:
    return a * n
""",
        ),
    ],
    ids=lambda item: item if isinstance(item, str) else None,
)
def test_complexity_unbounded_or_unknown_add_mul_fails_closed(
    case_name: str, source: str
) -> None:
    del case_name
    res = _check_result(source, "complexity")
    assert res.outcome is Outcome.INCONCLUSIVE
    assert res.hints


@pytest.mark.parametrize(
    ("case_name", "source"),
    [
        (
            "nested_list_subscript_add",
            """
from guarantees import max_memory

@max_memory(bytes=256)
def f(rows: list[list[int]]) -> list[int]:
    return rows[0] + rows[1]
""",
        ),
        (
            "nested_list_subscript_mul",
            """
from guarantees import max_memory

@max_memory(bytes=256)
def f(rows: list[list[int]], n: int) -> list[int]:
    return rows[0] * n
""",
        ),
        (
            "local_from_subscript_iadd",
            """
from guarantees import max_memory

@max_memory(bytes=256)
def f(rows: list[list[int]]) -> list[int]:
    x = rows[0]
    x += rows[1]
    return x
""",
        ),
        (
            "local_from_subscript_imul",
            """
from guarantees import max_memory

@max_memory(bytes=256)
def f(rows: list[list[int]], n: int) -> list[int]:
    x = rows[0]
    x *= n
    return x
""",
        ),
        (
            "subscript_target_iadd",
            """
from guarantees import max_memory

@max_memory(bytes=256)
def f(rows: list[list[int]]) -> None:
    rows[0] += rows[1]
""",
        ),
        (
            "subscript_target_imul",
            """
from guarantees import max_memory

@max_memory(bytes=256)
def f(rows: list[list[int]], n: int) -> None:
    rows[0] *= n
""",
        ),
        (
            "any_elem_add",
            """
from typing import Any
from guarantees import max_memory

@max_memory(bytes=256)
def f(xs: list[Any]) -> Any:
    return xs[0] + xs[1]
""",
        ),
        (
            "any_elem_mul",
            """
from typing import Any
from guarantees import max_memory

@max_memory(bytes=256)
def f(xs: list[Any], n: int) -> Any:
    return xs[0] * n
""",
        ),
        (
            "sequence_add",
            """
from collections.abc import Sequence
from guarantees import max_memory

@max_memory(bytes=256)
def f(a: Sequence[int], b: Sequence[int]) -> Sequence[int]:
    return a + b
""",
        ),
        (
            "sequence_mul",
            """
from collections.abc import Sequence
from guarantees import max_memory

@max_memory(bytes=256)
def f(a: Sequence[int], n: int) -> Sequence[int]:
    return a * n
""",
        ),
    ],
    ids=lambda item: item if isinstance(item, str) else None,
)
def test_memory_unbounded_or_unknown_add_mul_fails_closed(
    case_name: str, source: str
) -> None:
    del case_name
    res = _check_result(source, "max_memory")
    assert res.outcome is not Outcome.VERIFIED
    if res.outcome is Outcome.INCONCLUSIVE:
        assert res.hints


def test_numeric_and_subscript_scalar_ops_verify() -> None:
    comp_src = """
from guarantees import O, complexity

@complexity(O("1"))
def scalar_ops(xs: list[int], d: dict[str, int], k: str, f: float, flag: bool) -> float:
    a = xs[0] + xs[1]
    a *= 2
    xs[0] += 1
    b = d[k] + int(flag)
    return (a + b) * f
"""
    mem_src = """
from guarantees import max_memory

@max_memory(bytes=512)
def scalar_ops(xs: list[int], d: dict[str, int], k: str, f: float, flag: bool) -> float:
    a = xs[0] + xs[1]
    a *= 2
    xs[0] += 1
    b = d[k] + int(flag)
    return (a + b) * f
"""
    assert _check_result(comp_src, "complexity").outcome is Outcome.VERIFIED
    assert _check_result(mem_src, "max_memory").outcome is Outcome.VERIFIED


def test_sized_sequence_and_list_ops_verify() -> None:
    list_comp = """
from guarantees import O, complexity

@complexity(O("a + b"))
def concat_lists(a: list[int], b: list[int]) -> list[int]:
    return a + b
"""
    list_mem = """
from guarantees import max_memory

@max_memory(bytes=lambda a, b: 512 + 8 * (len(a) + len(b)))
def concat_lists(a: list[int], b: list[int]) -> list[int]:
    return a + b
"""
    seq_comp_add = """
from collections.abc import Sequence
from guarantees import O, complexity

@complexity(O("a + b"))
def concat_seq(a: Sequence[int], b: Sequence[int]) -> Sequence[int]:
    return a + b
"""
    seq_comp_mul = """
from collections.abc import Sequence
from guarantees import O, complexity

@complexity(O("a * n"))
def repeat_seq(a: Sequence[int], n: int) -> Sequence[int]:
    return a * n
"""
    assert _check_result(list_comp, "complexity").outcome is Outcome.VERIFIED
    assert _check_result(list_mem, "max_memory").outcome is Outcome.VERIFIED
    assert _check_result(seq_comp_add, "complexity").outcome is Outcome.VERIFIED
    assert _check_result(seq_comp_mul, "complexity").outcome is Outcome.VERIFIED


def test_memory_bigint_growth_guard_remains_intact() -> None:
    source = """
from guarantees import max_memory, requires

@requires(lambda n: n >= 0)
@max_memory(bytes=1024)
def doubling_int(n: int) -> int:
    x: int = 1
    for i in range(n):
        x *= 2
    return x
"""
    res = _check_result(source, "max_memory")
    assert res.outcome is Outcome.INCONCLUSIVE
    assert res.reason_code is ReasonCode.BIGINT_GROWTH_UNBOUNDED


def test_unbound_builtins_list_calls_tracked_in_complexity_and_memory() -> None:
    comp_src = """
import builtins
from guarantees import O, complexity

@complexity(O("1"))
def copy_via_builtins(xs: list[int]) -> list[int]:
    return builtins.list.copy(xs)
"""
    mem_src = """
import builtins
from guarantees import max_memory

@max_memory(bytes=256)
def copy_via_builtins(xs: list[int]) -> list[int]:
    return builtins.list.copy(xs)
"""
    assert _check_result(comp_src, "complexity").outcome is not Outcome.VERIFIED
    assert _check_result(mem_src, "max_memory").outcome is not Outcome.VERIFIED
