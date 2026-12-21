"""Tests for probabilistic Tier 1a for...else type propagation and shape BoolOp short-circuiting."""

from __future__ import annotations

import ast
import textwrap

import pytest

from guarantees.analyzer.backends.probabilistic import _stmts_may_raise_at_runtime
from guarantees.analyzer.backends.shapes import _eval_const_bool
from guarantees.analyzer.callgraph import CallGraph
from guarantees.analyzer.engine import analyze_source
from guarantees.analyzer.lowering import lower_to_ssa
from guarantees.analyzer.parser import parse_source
from guarantees.analyzer.results import Outcome, ProofBasis, ReasonCode
from tests.conftest import find_check


def _may_raise_for(src: str, fn_name: str) -> bool:
    mod = parse_source(src, module_name="prob_for_else_case")
    cg = CallGraph.build([mod])
    fn = next(f for f in mod.functions if f.name == fn_name)
    cfg = lower_to_ssa(fn, mod)
    assert mod.scope is not None
    return _stmts_may_raise_at_runtime(fn.node.body, mod, id(fn.node), cg, cfg)


# ---------------------------------------------------------------------------
# 1. Probabilistic Tier 1a: for ... else: runs after the loop body
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "loop_block"),
    [
        (
            "body_breaks_type_before_else_return",
            """\
        a = 1
        for _ in range(3):
            a = "oops"
        else:
            return a + 1""",
        ),
        (
            "body_breaks_type_before_else_assign",
            """\
        a = 1
        b = 0
        for _ in range(3):
            a = "oops"
        else:
            b = a + 1
        return b""",
        ),
        (
            "else_breaks_type_before_post_loop_use",
            """\
        for _ in range(3):
            a = 2
        else:
            a = "oops"
        return a + 1""",
        ),
    ],
)
def test_tier1a_for_else_rejects_type_change_from_body_or_else(
    name: str, loop_block: str
) -> None:
    src = f"""
from guarantees import Uniform, input_dist, percentile_complexity
from guarantees.complexity import O

@input_dist(p=Uniform(0.0, 1.0))
@percentile_complexity(0.9, O("1"))
def {name}(p: float) -> object:
    if p < 0.05:
{loop_block}
    return 0
"""
    assert _may_raise_for(src, name) is True
    res = find_check(analyze_source(src), "percentile_complexity", function=name)
    assert res.outcome is Outcome.INCONCLUSIVE
    assert res.proof_basis is not ProofBasis.EXACT_SYMBOLIC_PROBABILITY


def test_tier1a_for_else_accepts_type_preserving_body_and_else() -> None:
    src = textwrap.dedent(
        """
        from guarantees import Uniform, input_dist, percentile_complexity
        from guarantees.complexity import O

        @input_dist(p=Uniform(0.0, 1.0))
        @percentile_complexity(0.9, O("1"))
        def stable_for_else(p: float) -> object:
            if p < 0.05:
                a = 1
                b = 0
                for _ in range(3):
                    a = a + 1
                else:
                    b = a + 1
                return b
            return 0
        """
    )
    assert _may_raise_for(src, "stable_for_else") is False
    res = find_check(analyze_source(src), "percentile_complexity", function="stable_for_else")
    assert res.outcome is Outcome.VERIFIED
    assert res.proof_basis is ProofBasis.EXACT_SYMBOLIC_PROBABILITY


# ---------------------------------------------------------------------------
# 2. Shapes: _eval_const_bool must not short-circuit past unknown left operands
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("expr_src", "expected"),
    [
        ("unknown_flag and False", None),
        ("unknown_flag or True", None),
        ("unknown_flag and (1 == 2)", None),
        ("unknown_flag or (1 == 1)", None),
        ("False and unknown_flag", False),
        ("True or unknown_flag", True),
        ("(1 == 2) and unknown_flag", False),
        ("(1 == 1) or unknown_flag", True),
        ("True and False", False),
        ("False or True", True),
        ("True and unknown_flag and False", None),
        ("False or unknown_flag or True", None),
    ],
)
def test_eval_const_bool_respects_left_to_right_short_circuit(
    expr_src: str, expected: bool | None
) -> None:
    expr = ast.parse(expr_src, mode="eval").body
    assert _eval_const_bool(expr, {}) is expected


@pytest.mark.parametrize(
    "flag_expr",
    [
        "((a + b) == 0) and (1 == 2)",
        "((a + b) == 0) or (1 == 1)",
    ],
)
def test_shape_checks_do_not_verify_incompatible_left_operand_in_boolop_assign(
    flag_expr: str,
) -> None:
    """Assigning a BoolOp with an unknown left tensor comparison must not short-circuit.

    Because ``_eval_shape`` does not evaluate ``ast.BoolOp``, the assignment currently
    reports ``INCONCLUSIVE`` (``UNSUPPORTED_CONSTRUCT``) rather than ``REFUTED``
    (``SHAPE_MISMATCH``), whereas a branch condition directly invokes
    ``_check_cond_expr`` and refutes.
    """
    src = textwrap.dedent(
        f"""
        import numpy as np
        from typing import Annotated
        from guarantees import Shape, broadcast_safe, preserves_shape

        @preserves_shape
        @broadcast_safe
        def f(
            a: Annotated[np.ndarray, Shape("N", 3)],
            b: Annotated[np.ndarray, Shape("N", 4)],
        ) -> Annotated[np.ndarray, Shape("N", 3)]:
            flag = {flag_expr}
            if flag:
                return a
            return a
        """
    )
    report = analyze_source(src)
    for contract in ("preserves_shape", "broadcast_safe"):
        chk = find_check(report, contract, function="f")
        assert chk.outcome is Outcome.INCONCLUSIVE, f"{contract}: {chk}"
        assert chk.outcome is not Outcome.VERIFIED, f"{contract}: {chk}"
        assert chk.reason_code is ReasonCode.UNSUPPORTED_CONSTRUCT, f"{contract}: {chk}"


@pytest.mark.parametrize(
    "cond_expr",
    [
        "((a + b) == 0) and (1 == 2)",
        "((a + b) == 0) or (1 == 1)",
    ],
)
def test_shape_checks_refute_incompatible_left_operand_in_boolop_branch(
    cond_expr: str,
) -> None:
    src = textwrap.dedent(
        f"""
        import numpy as np
        from typing import Annotated
        from guarantees import Shape, broadcast_safe, preserves_shape

        @preserves_shape
        @broadcast_safe
        def f(
            a: Annotated[np.ndarray, Shape("N", 3)],
            b: Annotated[np.ndarray, Shape("N", 4)],
        ) -> Annotated[np.ndarray, Shape("N", 3)]:
            if {cond_expr}:
                return a
            return a
        """
    )
    report = analyze_source(src)
    for contract in ("preserves_shape", "broadcast_safe"):
        chk = find_check(report, contract, function="f")
        assert chk.outcome is Outcome.REFUTED, f"{contract}: {chk}"
        assert chk.reason_code is ReasonCode.BROADCAST_INCOMPATIBLE, f"{contract}: {chk}"


@pytest.mark.parametrize(
    "cond_expr",
    [
        "flag and False",
        "not (flag or True)",
    ],
)
def test_preserves_shape_does_not_prune_branch_when_left_operand_is_unknown(
    cond_expr: str,
) -> None:
    src = textwrap.dedent(
        f"""
        import numpy as np
        from typing import Annotated
        from guarantees import Shape, preserves_shape

        @preserves_shape
        def f(
            x: Annotated[np.ndarray, Shape("N", "M")],
            flag: bool,
        ) -> Annotated[np.ndarray, Shape("N", "M")]:
            if {cond_expr}:
                return x.reshape(1, -1)
            return x
        """
    )
    report = analyze_source(src)
    chk = find_check(report, "preserves_shape", function="f")
    assert chk.outcome is Outcome.REFUTED, chk
    assert chk.reason_code is ReasonCode.SHAPE_MISMATCH, chk


@pytest.mark.parametrize(
    "flag_expr",
    [
        "(1 == 2) and ((a + b) == 0)",
        "(1 == 1) or ((a + b) == 0)",
        "True and False",
    ],
)
def test_shape_checks_fold_constant_left_operand_before_incompatible_right(
    flag_expr: str,
) -> None:
    src = textwrap.dedent(
        f"""
        import numpy as np
        from typing import Annotated
        from guarantees import Shape, broadcast_safe, preserves_shape

        @preserves_shape
        @broadcast_safe
        def f(
            a: Annotated[np.ndarray, Shape("N", 3)],
            b: Annotated[np.ndarray, Shape("N", 4)],
        ) -> Annotated[np.ndarray, Shape("N", 3)]:
            flag = {flag_expr}
            if flag:
                return a
            return a
        """
    )
    report = analyze_source(src)
    for contract in ("preserves_shape", "broadcast_safe"):
        chk = find_check(report, contract, function="f")
        assert chk.outcome is Outcome.VERIFIED, f"{contract}: {chk}"
