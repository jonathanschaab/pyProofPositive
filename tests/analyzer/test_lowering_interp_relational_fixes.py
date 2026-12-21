"""Regression tests for SSA synthetic-temp collision avoidance, unbound builtin
container dispatch in the safe interpreter, and relational witness validation."""

from __future__ import annotations

import textwrap

import pytest

from guarantees.analyzer import Outcome, ReasonCode, analyze_source
from guarantees.analyzer.backends.ir_interpreter import (
    InterpreterUnsupportedError,
    run_safe_sample,
)
from guarantees.analyzer.callgraph import CallGraph
from guarantees.analyzer.ir import AssignInstr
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
# 1. Lowering synthetic temp names must avoid collisions with user identifiers
# ---------------------------------------------------------------------------


def test_lowering_avoids_user_ret_0_and_thread_safe_refutes_unlocked_read() -> None:
    src = textwrap.dedent(
        """
        import threading
        from guarantees import thread_safe

        LOCK = threading.Lock()
        SHARED_LIST: list[int] = [1, 2, 3]

        @thread_safe
        def leak_via_ret_0(flag: bool) -> int:
            with LOCK:
                __ret_0 = SHARED_LIST
                if flag:
                    return 1 + 0
            return len(__ret_0)
        """
    )
    mod = parse_source(src)
    fn = next(f for f in mod.functions if f.name == "leak_via_ret_0")
    cfg = lower_to_ssa(fn, mod)
    synthetic_ret_temps = {
        ins.target.name
        for bb in cfg.blocks.values()
        for ins in bb.instrs
        if isinstance(ins, AssignInstr) and ins.is_synthetic and ins.target.name.startswith("__ret_")
    }
    assert synthetic_ret_temps, "expected a synthetic __ret_* temp for non-constant return inside with-block"
    assert "__ret_0" not in synthetic_ret_temps

    res = find_check(analyze_source(src), "thread_safe", function="leak_via_ret_0")
    assert res.outcome is Outcome.REFUTED
    assert res.reason_code is ReasonCode.UNSYNCHRONIZED_STATE


def test_lowering_avoids_user_assign_0_and_for_iter_0_temp_collisions() -> None:
    src = textwrap.dedent(
        """
        def uses_temp_like_locals(xs: list[int], flag: int) -> int:
            __assign_0 = 10
            __for_iter_0 = 20
            a = b = flag + 1
            total = __assign_0 + __for_iter_0 + a + b
            for item in (buf := xs):
                total += item + len(buf)
            return total
        """
    )
    mod = parse_source(src)
    fn = next(f for f in mod.functions if f.name == "uses_temp_like_locals")
    cfg = lower_to_ssa(fn, mod)

    synthetic_assign_temps = {
        ins.target.name
        for bb in cfg.blocks.values()
        for ins in bb.instrs
        if isinstance(ins, AssignInstr) and ins.is_synthetic and ins.target.name.startswith("__assign_")
    }
    assert synthetic_assign_temps, "expected a synthetic __assign_* temp for chained assignment"
    assert "__assign_0" not in synthetic_assign_temps

    synthetic_for_iter_temps = {
        ins.target.name
        for bb in cfg.blocks.values()
        for ins in bb.instrs
        if isinstance(ins, AssignInstr) and ins.is_synthetic and ins.target.name.startswith("__for_iter_")
    }
    assert synthetic_for_iter_temps, "expected a synthetic __for_iter_* temp for walrus-bearing for-iterable"
    assert "__for_iter_0" not in synthetic_for_iter_temps


# ---------------------------------------------------------------------------
# 2. Safe interpreter unbound builtin type method dispatch
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("fn_name", "body", "inputs"),
    [
        ("call_dict_fromkeys", 'return dict.fromkeys(["a", "b"])', {}),
        ("call_bytes_fromhex", 'return bytes.fromhex("ff")', {}),
        ("call_str_maketrans", 'return str.maketrans("a", "b")', {}),
    ],
)
def test_safe_interpreter_rejects_non_descriptor_builtin_classmethods(
    fn_name: str, body: str, inputs: dict[str, object]
) -> None:
    src = f"""
def {fn_name}():
    {body}
"""
    with pytest.raises(InterpreterUnsupportedError):
        _run_fn(src, fn_name, inputs)


def test_safe_interpreter_rejects_shadowed_global_list_method_call() -> None:
    src = """
class CustomList:
    @staticmethod
    def append(xs: list[int], v: int) -> None:
        return None

list = CustomList()

def call_shadowed(xs: list[int]) -> list[int]:
    list.append(xs, 1)
    return xs
"""
    with pytest.raises(InterpreterUnsupportedError):
        _run_fn(src, "call_shadowed", {"xs": [0]})


def test_safe_interpreter_allows_genuine_unbound_list_append() -> None:
    src = """
def call_unbound_append(xs: list[int]) -> list[int]:
    list.append(xs, 1)
    return xs
"""
    trace = _run_fn(src, "call_unbound_append", {"xs": [0]})
    assert trace.raised is None
    assert trace.result == [0, 1]


# ---------------------------------------------------------------------------
# 3. Relational witness validation for special headers and mutated public params
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("fn_name", "src"),
    [
        (
            "ct_while_header_overapprox",
            """
from guarantees import constant_time

@constant_time(secret_args=("secret",))
def ct_while_header_overapprox(secret: int) -> int:
    xs = [1, 2]
    xs.reverse()
    s = secret - secret
    z = 1 if (xs[0] == 2 and s == 0) else 0
    while z > 0:
        return 1
    return 0
""",
        ),
        (
            "ct_match_header_overapprox",
            """
from guarantees import constant_time

@constant_time(secret_args=("secret",))
def ct_match_header_overapprox(secret: int) -> int:
    xs = [1, 2]
    xs.reverse()
    s = secret - secret
    z = 1 if (xs[0] == 2 and s == 0) else 0
    match z:
        case 0:
            return 10
        case _:
            return 20
""",
        ),
    ],
)
def test_constant_time_header_overapprox_inconclusive(fn_name: str, src: str) -> None:
    res = find_check(analyze_source(src), "constant_time", function=fn_name)
    assert res.outcome is Outcome.INCONCLUSIVE
    assert res.counterexample is None
    assert "over-approximated" in res.message


def test_no_leak_mutated_public_param_overapprox_not_refuted() -> None:
    from guarantees.analyzer.backends import smt_relational as sr

    src = textwrap.dedent(
        """
        from guarantees import no_leak

        @no_leak(secret_args=("secret",))
        def mutate_pub_via_reverse(out: list[int], secret: int) -> int:
            out.reverse()
            return secret - secret
        """
    )
    mod = parse_source(src)
    fn = next(f for f in mod.functions if f.name == "mutate_pub_via_reverse")
    spec = fn.guarantees[0]
    stubs = StubRegistry()

    z3 = sr.require_z3()
    base_cfg = lower_to_ssa(fn, mod)
    pass_out = sr._eval_no_leak_pass(
        fn,
        mod,
        spec,
        stubs,
        base_cfg.clone_renamed("_1"),
        base_cfg.clone_renamed("_2"),
        None,
        None,
        "inductive",
        16,
        5_000,
        z3,
    )
    assert pass_out.result is None
    assert any("over-approximated" in h.message for h in pass_out.hints)

    refined = sr.refine_no_leak_smt(fn, mod, spec, stubs)
    assert refined is None
