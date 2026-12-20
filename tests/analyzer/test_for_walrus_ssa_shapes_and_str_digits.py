"""Tests for single-assignment for-iterable walrus SSA lowering, constant/guard
branch refinement in symbolic shape checking, and the exact 10**640 str(int) limit."""

from __future__ import annotations

import textwrap
from collections import Counter

import pytest

from guarantees.analyzer import Outcome, ProofBasis, analyze_source
from guarantees.analyzer.ir import (
    AssignInstr,
    AugAssignInstr,
    BranchInstr,
    ForIterStepInstr,
    PhiInstr,
    SSAVar,
    UnpackAssignInstr,
    WithEnterInstr,
)
from guarantees.analyzer.lowering import lower_to_ssa
from guarantees.analyzer.parser import parse_source
from tests.conftest import find_check


def _collect_ssa_defs(cfg) -> list[tuple[str, int]]:
    """Collect every defined (name, version) pair across all instructions in a CFG."""
    defs: list[tuple[str, int]] = []
    for blk in cfg.blocks.values():
        for ins in blk.instrs:
            if isinstance(ins, PhiInstr):
                defs.append((ins.target.name, ins.target.version))
            elif isinstance(ins, AssignInstr):
                if not ins.is_ann_only:
                    defs.append((ins.target.name, ins.target.version))
                defs.extend((sv.name, sv.version) for sv in ins.walrus_defs)
            elif isinstance(ins, UnpackAssignInstr):
                defs.extend((sv.name, sv.version) for sv in ins.defined_vars)
                defs.extend((sv.name, sv.version) for sv in ins.walrus_defs)
            elif isinstance(ins, AugAssignInstr):
                if isinstance(ins.target_var, SSAVar):
                    defs.append((ins.target_var.name, ins.target_var.version))
                defs.extend((sv.name, sv.version) for sv in ins.walrus_defs)
            elif isinstance(ins, ForIterStepInstr):
                defs.extend((sv.name, sv.version) for sv in ins.defined_vars)
                defs.extend((sv.name, sv.version) for sv in ins.walrus_defs)
            elif isinstance(ins, BranchInstr):
                defs.extend((sv.name, sv.version) for sv in ins.walrus_defs)
            elif isinstance(ins, WithEnterInstr):
                defs.extend((sv.name, sv.version) for sv in ins.defined_vars)
                defs.extend((sv.name, sv.version) for sv in ins.walrus_defs)
            elif hasattr(ins, "walrus_defs"):
                defs.extend((sv.name, sv.version) for sv in ins.walrus_defs)
    return defs


# ---------------------------------------------------------------------------
# 1. Single-assignment SSA for walrus targets in `for` iterables
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "body_stmt",
    [
        "xs.append(x)",
        "xs = []",
    ],
    ids=["mutated_via_append", "reassigned_in_body"],
)
def test_for_iterable_walrus_has_single_assignment_ssa(body_stmt: str) -> None:
    src = textwrap.dedent(
        f"""
        def f() -> list[int]:
            for x in (xs := [1, 2]):
                {body_stmt}
            return xs
        """
    )
    mod = parse_source(src, filename="<for_walrus_ssa>")
    fn = mod.functions_by_qualname["f"]
    cfg = lower_to_ssa(fn, mod)

    counts = Counter(_collect_ssa_defs(cfg))
    duplicates = {k: v for k, v in counts.items() if v > 1}
    assert duplicates == {}, f"Duplicate SSA definitions found: {duplicates}"

    loop = cfg.loops[0]
    hdr_bb = cfg.blocks[loop.header_id]
    branch = next(ins for ins in hdr_bb.instrs if isinstance(ins, BranchInstr))
    assert branch.walrus_defs == ()

    xs_phis = [
        ins for ins in hdr_bb.instrs if isinstance(ins, PhiInstr) and ins.target.name == "xs"
    ]
    if xs_phis:
        pre_incoming = [
            (bid, sv) for bid, sv in xs_phis[0].incoming if bid not in loop.body_ids
        ]
        assert len(pre_incoming) == 1
        pre_bid, pre_xs_var = pre_incoming[0]
        pre_assigns = [
            ins for ins in cfg.blocks[pre_bid].instrs if isinstance(ins, AssignInstr)
        ]
        assert any(pre_xs_var in ins.walrus_defs for ins in pre_assigns)
    else:
        all_assigns = [
            ins
            for bid, blk in cfg.blocks.items()
            if bid not in loop.body_ids and bid != loop.header_id
            for ins in blk.instrs
            if isinstance(ins, AssignInstr)
        ]
        assert any(any(sv.name == "xs" for sv in ins.walrus_defs) for ins in all_assigns)


# ---------------------------------------------------------------------------
# 2. Constant bool/arithmetic propagation and simple branch-guard refinement
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("fn_body", "expected"),
    [
        (
            """
            flag = False
            if flag:
                return a + b
            return a
            """,
            Outcome.VERIFIED,
        ),
        (
            """
            flag = not True
            if flag:
                return a + b
            return a
            """,
            Outcome.VERIFIED,
        ),
        (
            """
            n = 1 + 1
            if n == 3:
                return a + b
            return a
            """,
            Outcome.VERIFIED,
        ),
        (
            """
            if x == 1:
                if x == 2:
                    return a + b
            return a
            """,
            Outcome.VERIFIED,
        ),
        (
            """
            if x != 1:
                return a
            else:
                if x == 2:
                    return a + b
            return a
            """,
            Outcome.VERIFIED,
        ),
        (
            """
            if not (x == 1):
                return a
            else:
                if x == 2:
                    return a + b
            return a
            """,
            Outcome.VERIFIED,
        ),
        # Negative controls: reachable incompatible additions must still refute.
        (
            """
            flag = True
            if flag:
                return a + b
            return a
            """,
            Outcome.REFUTED,
        ),
        (
            """
            if x == 1:
                if x == 1:
                    return a + b
            return a
            """,
            Outcome.REFUTED,
        ),
        (
            """
            s = "hello"
            if s != 1:
                return a + b
            return a
            """,
            Outcome.REFUTED,
        ),
        (
            """
            n = 2 and 3
            if n != 1:
                return a + b
            return a
            """,
            Outcome.REFUTED,
        ),
    ],
    ids=[
        "flag_false_pruned",
        "flag_not_true_pruned",
        "arith_const_mismatch_pruned",
        "contradictory_eq_branch_pruned",
        "neq_else_contradictory_eq_pruned",
        "not_eq_else_contradictory_eq_pruned",
        "flag_true_refuted",
        "consistent_eq_branch_refuted",
        "str_const_not_coerced_to_int_refuted",
        "non_bool_and_not_coerced_to_one_refuted",
    ],
)
def test_shapes_const_eval_and_branch_guard_refinement(
    fn_body: str, expected: Outcome
) -> None:
    indented = textwrap.indent(textwrap.dedent(fn_body).strip("\n"), "    ")
    src = (
        "from typing import Annotated, Any\n"
        "from guarantees import Shape, preserves_shape\n\n"
        "@preserves_shape\n"
        "def f(\n"
        "    a: Annotated[Any, Shape(2)],\n"
        "    b: Annotated[Any, Shape(3)],\n"
        "    x: int,\n"
        ") -> Annotated[Any, Shape(2)]:\n"
        f"{indented}\n"
    )
    res = find_check(analyze_source(src), "preserves_shape", function="f")
    assert res.outcome is expected


# ---------------------------------------------------------------------------
# 3. Exact 10**640 str(int) digit-limit floor
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (10**639, Outcome.VERIFIED),
        (10**640 - 1, Outcome.VERIFIED),
        (10**640, Outcome.INCONCLUSIVE),
    ],
    ids=["10**639_verified", "10**640_minus_1_verified", "10**640_inconclusive"],
)
def test_no_raise_str_int_exact_640_digit_boundary(
    value: int, expected: Outcome
) -> None:
    src = f"""
from guarantees import no_raise, requires

@no_raise
def const_str() -> str:
    return str({value})

@requires(lambda n: n == {value})
@no_raise
def sym_str(n: int) -> str:
    return str(n)
"""
    report = analyze_source(src)
    for fn_name in ("const_str", "sym_str"):
        res = find_check(report, "no_raise", function=fn_name)
        assert res.outcome is expected
        if expected is Outcome.VERIFIED:
            assert res.proof_basis is ProofBasis.DEDUCTIVE_SMT
        else:
            assert res.counterexample is None
