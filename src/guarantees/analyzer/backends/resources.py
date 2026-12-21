"""Facade re-exporting termination, complexity, and peak memory verification backends."""

from __future__ import annotations

from guarantees.analyzer.backends.complexity import (
    CostBound,
    build_size_var_map,
    check_complexity,
    expr_size_bigo,
    infer_expr_complexity,
    infer_stmts_complexity,
    infer_while_iters,
    iter_size_bigo,
    select_strictest_complexity,
)
from guarantees.analyzer.backends.memory import check_max_memory
from guarantees.analyzer.backends.termination import check_terminates

__all__ = [
    "CostBound",
    "build_size_var_map",
    "check_complexity",
    "check_max_memory",
    "check_terminates",
    "expr_size_bigo",
    "infer_expr_complexity",
    "infer_stmts_complexity",
    "infer_while_iters",
    "iter_size_bigo",
    "select_strictest_complexity",
]
