"""Tests for runtime preserves_shape rejection, parser decreases alignment, concurrency edge joins, and builtin stubs."""

from __future__ import annotations

import ast
import textwrap

import pytest

from guarantees import GuaranteeViolationError, enforce_runtime, preserves_shape
from guarantees.analyzer import analyze_source
from guarantees.analyzer.backends.concurrency import (
    _analyze_fn_concurrency,
    _build_mutex_index,
)
from guarantees.analyzer.callgraph import CallGraph
from guarantees.analyzer.ir import SSACFG, BasicBlock, BranchInstr, ReturnInstr
from guarantees.analyzer.parser import GuaranteeKind, parse_source
from guarantees.analyzer.results import Outcome, SourceLocation
from guarantees.analyzer.stubs import StubRegistry
from tests.conftest import find_check


@pytest.mark.parametrize(
    "bad_input",
    [
        [[1], [1, 2]],
        42,
    ],
)
def test_runtime_preserves_shape_rejects_unshaped_input(bad_input: object) -> None:
    @preserves_shape
    def identity(x: object) -> object:
        return x

    wrapped = enforce_runtime(identity)
    with pytest.raises(GuaranteeViolationError) as exc_info:
        wrapped(bad_input)
    assert exc_info.value.guarantee == "preserves_shape"
    assert "no well-defined runtime shape" in str(exc_info.value)


def test_runtime_preserves_shape_checks_matching_and_mismatched_shapes() -> None:
    @preserves_shape
    def keep(xs: list[int]) -> list[int]:
        return [v + 3 for v in xs]

    @preserves_shape
    def shrink(xs: list[int]) -> list[int]:
        return xs[:-1]

    wrapped_keep = enforce_runtime(keep)
    wrapped_shrink = enforce_runtime(shrink)
    assert wrapped_keep([1, 2, 3]) == [4, 5, 6]
    with pytest.raises(GuaranteeViolationError) as exc_info:
        wrapped_shrink([1, 2, 3])
    assert exc_info.value.guarantee == "preserves_shape"


@pytest.mark.parametrize("loop_hdr", ["for _ in range(1): pass", "while False: pass"])
def test_parser_attaches_function_decreases_separated_from_leading_loop(loop_hdr: str) -> None:
    src = textwrap.dedent(
        f"""\
        from guarantees import requires, terminates

        @terminates
        @requires(lambda n: n >= 0)
        def rec(n: int) -> int:
            # decreases: n

            {loop_hdr}
            if n <= 0:
                return 0
            return rec(n - 1)
        """
    )
    mod = parse_source(src)
    fn = mod.functions_by_qualname["rec"]
    assert [c.raw_expr for c in fn.fn_decreases] == ["n"]
    loops = [node for node in ast.walk(fn.node) if isinstance(node, (ast.For, ast.While))]
    assert len(loops) == 1
    assert id(loops[0]) not in fn.loop_annotations


def test_terminates_verifies_recursive_fn_with_separated_decreases_before_leading_for() -> None:
    src = textwrap.dedent(
        """\
        from guarantees import requires, terminates

        @terminates
        @requires(lambda n: n >= 0)
        def rec(n: int) -> int:
            # decreases: n

            for _ in range(1):
                pass
            if n <= 0:
                return 0
            return rec(n - 1)
        """
    )
    rep = analyze_source(src)
    assert find_check(rep, "terminates", function="rec").outcome is Outcome.VERIFIED


@pytest.mark.parametrize("loop_hdr", ["for _ in range(1): pass", "while False: pass"])
def test_parser_keeps_contiguous_decreases_on_leading_loop(loop_hdr: str) -> None:
    src = textwrap.dedent(
        f"""\
        from guarantees import terminates

        @terminates
        def f(n: int) -> int:
            # decreases: n
            {loop_hdr}
            return n
        """
    )
    mod = parse_source(src)
    fn = mod.functions_by_qualname["f"]
    assert fn.fn_decreases == ()
    loops = [node for node in ast.walk(fn.node) if isinstance(node, (ast.For, ast.While))]
    assert len(loops) == 1
    assert [c.raw_expr for c in fn.loop_annotations[id(loops[0])].decreases] == ["n"]


def test_branch_instr_coinciding_targets_joins_non_blocking_acquire_state() -> None:
    src = textwrap.dedent(
        """\
        import threading

        _lock = threading.Lock()

        def try_lock() -> None:
            return None
        """
    )
    mod = parse_source(src, module_name="m")
    fn = mod.functions_by_qualname["try_lock"]
    callgraph = CallGraph.build([mod])
    mutex_index = _build_mutex_index(callgraph)
    stubs = StubRegistry.load()
    loc = SourceLocation.from_node(mod.filename, fn.node)
    cond = ast.parse("_lock.acquire(False)", mode="eval").body

    entry_bb = BasicBlock(
        id=0,
        label="entry",
        instrs=(BranchInstr(cond=cond, true_bb=1, false_bb=1, location=loc),),
        preds=(),
        succs=(1,),
    )
    exit_bb = BasicBlock(
        id=1,
        label="exit",
        instrs=(ReturnInstr(value=None, location=loc, is_implicit=True),),
        preds=(0,),
        succs=(),
    )
    cfg = SSACFG(
        function=fn,
        param_types={},
        return_type=None,  # type: ignore[arg-type]
        blocks={0: entry_bb, 1: exit_bb},
        entry_id=0,
        loops=(),
    )

    data = _analyze_fn_concurrency(
        fn_key="m.try_lock",
        owner_key="m.try_lock",
        fn=fn,
        mod=mod,
        cfg=cfg,
        callgraph=callgraph,
        mutex_index=mutex_index,
        stubs=stubs,
        locks_may_acquire={},
        get_cfg=lambda _k: cfg,
        active=frozenset({"m.try_lock"}),
        initial_min={},
        initial_max={},
        param_lock_aliases={},
        param_shared_aliases={},
        extra_reentrant=frozenset(),
        is_entrypoint=True,
    )

    lock_id = "m._lock"
    assert data.has_normal_exit
    assert data.exit_min_depth.get(lock_id, 0) == 0
    assert data.exit_max_depth.get(lock_id, 0) == 1


def test_non_blocking_acquire_branch_positive_and_negative_controls() -> None:
    ok_src = textwrap.dedent(
        """\
        import threading
        from guarantees import thread_safe

        _lock: threading.Lock = threading.Lock()
        _count = 0

        @thread_safe
        def inc_if_free() -> bool:
            global _count
            if _lock.acquire(False):
                try:
                    _count += 1
                finally:
                    _lock.release()
                return True
            return False
        """
    )
    assert find_check(analyze_source(ok_src), "thread_safe", function="inc_if_free").outcome is Outcome.VERIFIED

    leak_src = textwrap.dedent(
        """\
        import threading
        from guarantees import thread_safe

        _lock: threading.Lock = threading.Lock()
        _count = 0

        @thread_safe
        def inc_and_leak() -> bool:
            global _count
            if _lock.acquire(False):
                _count += 1
                return True
            return False
        """
    )
    assert find_check(analyze_source(leak_src), "thread_safe", function="inc_and_leak").outcome is Outcome.REFUTED


def test_rlock_parameter_thread_safe_marks_lock_dynamic() -> None:
    src = textwrap.dedent(
        """\
        import threading
        from guarantees import thread_safe

        @thread_safe
        def with_rlock(lk: threading.RLock) -> None:
            with lk:
                pass
        """
    )
    res = find_check(analyze_source(src), "thread_safe", function="with_rlock")
    assert res.outcome is not Outcome.VERIFIED


@pytest.mark.parametrize(
    ("symbol", "expected_allowed"),
    [
        ("list.index", {"ValueError", "TypeError"}),
        ("str.strip", {"TypeError"}),
        ("str.lstrip", {"TypeError"}),
        ("str.rstrip", {"TypeError"}),
        ("str.startswith", {"TypeError"}),
        ("str.endswith", {"TypeError"}),
        ("str.find", {"TypeError"}),
    ],
)
def test_builtin_stub_no_raise_allowed_exceptions(symbol: str, expected_allowed: set[str]) -> None:
    registry = StubRegistry.load()
    assert registry.diagnostics == ()
    entry = registry.lookup(symbol)
    assert entry is not None, f"Missing builtin stub for {symbol}"
    assert entry.invalid_reason is None
    no_raise_specs = entry.get(GuaranteeKind.NO_RAISE)
    assert len(no_raise_specs) == 1
    assert set(no_raise_specs[0].allowed_exceptions) == expected_allowed
