"""Analyzer tests for @non_blocking on O(1) pure stubs and complexity implication."""

from __future__ import annotations

from pathlib import Path

import pytest

from guarantees.analyzer.engine import analyze_file, analyze_source
from guarantees.analyzer.results import Outcome, ReasonCode
from tests.conftest import find_check


@pytest.mark.parametrize(
    ("fn_name", "src"),
    [
        (
            "calls_len",
            """
from guarantees import non_blocking

@non_blocking
async def calls_len(xs: list[int]) -> int:
    return len(xs)
""",
        ),
        (
            "calls_abs",
            """
from guarantees import non_blocking

@non_blocking
async def calls_abs(x: int) -> int:
    return abs(x)
""",
        ),
        (
            "calls_math_sqrt",
            """
import math
from guarantees import non_blocking

@non_blocking
async def calls_math_sqrt(x: float) -> float:
    return math.sqrt(x)
""",
        ),
        (
            "const_range_loop",
            """
from guarantees import non_blocking

@non_blocking
async def const_range_loop() -> int:
    total = 0
    for i in range(4):
        total += i
    return total
""",
        ),
        (
            "yielding_range_loop",
            """
import asyncio
from guarantees import non_blocking

@non_blocking
async def yielding_range_loop(n: int) -> int:
    total = 0
    for i in range(n):
        await asyncio.sleep(0)
        total += i
    return total
""",
        ),
    ],
)
def test_non_blocking_o1_pure_builtin_and_math_stubs_verified(fn_name: str, src: str) -> None:
    report = analyze_source(src)
    res = find_check(report, "non_blocking", function=fn_name)
    assert res.outcome is Outcome.VERIFIED


def test_non_blocking_infers_from_custom_pure_o1_stub(tmp_path: Path) -> None:
    stub = tmp_path / "fastmath.guarantees.pyi"
    stub.write_text(
        "@pure\n"
        '@complexity(O("1"))\n'
        "def fast_op(x: int) -> int: ...\n",
        encoding="utf-8",
    )
    mod = tmp_path / "app.py"
    mod.write_text(
        "import fastmath\n"
        "from guarantees import non_blocking\n\n"
        "@non_blocking\n"
        "async def run(x: int) -> int:\n"
        "    return fastmath.fast_op(x)\n",
        encoding="utf-8",
    )
    report = analyze_file(mod)
    res = find_check(report, "non_blocking", function="run")
    assert res.outcome is Outcome.VERIFIED


@pytest.mark.parametrize(
    ("stub_decorators", "expected_reason"),
    [
        ('@pure\n@complexity(O("n"))', ReasonCode.MISSING_CALLEE_SPEC),
        ('@pure\n@complexity(O("1"))\n@blocking', ReasonCode.BLOCKING_CALL),
        ('@pure\n@complexity(O("1"))\n@io', ReasonCode.INVALID_SPEC),
        ('@pure\n@complexity(O("1"))\n@complexity(O("n"))', ReasonCode.MISSING_CALLEE_SPEC),
    ],
    ids=["linear_pure", "blocking_overrides_o1", "io_overrides_o1", "mixed_complexity_bounds"],
)
def test_non_blocking_does_not_infer_from_non_o1_or_blocking_custom_stub(
    tmp_path: Path,
    stub_decorators: str,
    expected_reason: ReasonCode,
) -> None:
    stub = tmp_path / "extlib.guarantees.pyi"
    stub.write_text(
        f"{stub_decorators}\n"
        "def op(x: int) -> int: ...\n",
        encoding="utf-8",
    )
    mod = tmp_path / "app.py"
    mod.write_text(
        "import extlib\n"
        "from guarantees import non_blocking\n\n"
        "@non_blocking\n"
        "async def run(x: int) -> int:\n"
        "    return extlib.op(x)\n",
        encoding="utf-8",
    )
    report = analyze_file(mod)
    res = find_check(report, "non_blocking", function="run")
    assert res.outcome is not Outcome.VERIFIED
    assert res.reason_code is expected_reason


@pytest.mark.parametrize(
    ("fn_name", "src"),
    [
        (
            "calls_sorted",
            """
from guarantees import non_blocking

@non_blocking
async def calls_sorted(xs: list[int]) -> list[int]:
    return sorted(xs)
""",
        ),
        (
            "calls_time_sleep",
            """
import time
from guarantees import non_blocking

@non_blocking
async def calls_time_sleep() -> None:
    time.sleep(1)
""",
        ),
    ],
)
def test_non_blocking_rejects_on_or_blocking_calls(fn_name: str, src: str) -> None:
    report = analyze_source(src)
    res = find_check(report, "non_blocking", function=fn_name)
    assert res.outcome is not Outcome.VERIFIED
