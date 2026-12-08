"""Stage 3 tests: SSA CFG lowering, modified-var collection, renaming, and ghost costs."""

from __future__ import annotations

import ast
import sys
from types import MappingProxyType

import pytest

from guarantees.analyzer.cost_model import DEFAULT_MEMORY_MODEL
from guarantees.analyzer.ir import (
    AssignInstr,
    AttrSetInstr,
    EdgeKind,
    ExceptMatchInstr,
    IndexSetInstr,
    MatchCaseInstr,
    PhiInstr,
    ReturnInstr,
    SSAVar,
    TryPopInstr,
    TryPushInstr,
    UnpackAssignInstr,
    UnsupportedStmtInstr,
    WithEnterInstr,
    WithExitInstr,
    versioned_expr,
)
from guarantees.analyzer.lowering import collect_modified_vars, lower_to_ssa
from guarantees.analyzer.parser import parse_source


def _lower_fn(source: str, name: str = "f"):  # type: ignore[no-untyped-def]
    mod = parse_source(source)
    assert mod.diagnostics == (), mod.diagnostics
    fn = mod.functions_by_qualname[name]
    return lower_to_ssa(fn, mod)


# ---------------------------------------------------------------------------
# collect_modified_vars
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("snippet", "expected_subset"),
    [
        ("a, b = b, a", {"a", "b"}),
        ("(a, [b, *c]) = src", {"a", "b", "c"}),
        ("b = a\nb[0] = 99", {"a", "b"}),
        ("del x\ndel arr[0]", {"x", "arr"}),
        ("with ctx as handle:\n    handle.append(1)", {"handle", "ctx"}),
        ("try:\n    pass\nexcept ValueError as err:\n    pass", {"err"}),
        ("match val:\n    case [head, *tail]:\n        pass", {"head", "tail"}),
        ("import json\nfrom math import sqrt as s", {"json", "s"}),
        ("for arr[0] in items:\n    pass", {"arr"}),
        ("d.popitem()", {"d"}),
        ("s.update(other)", {"s"}),
        ("s.intersection_update(other)", {"s"}),
        ("s.difference_update(other)", {"s"}),
        ("s.symmetric_difference_update(other)", {"s"}),
        ("list.append(xs, 1)", {"xs"}),
        ("builtins.list.append(xs, 1)", {"xs"}),
        pytest.param(
            "type Alias = int",
            {"Alias"},
            marks=pytest.mark.skipif(
                sys.version_info < (3, 12),
                reason="PEP 695 type alias syntax requires Python 3.12+",
            ),
        ),
    ],
)
def test_collect_modified_vars_captures_binding_and_mutation_forms(
    snippet: str, expected_subset: set[str]
) -> None:
    stmts = ast.parse(snippet).body
    modified = collect_modified_vars(stmts)
    assert expected_subset <= modified


def test_collect_modified_vars_respects_alias_map_and_callee_callback() -> None:
    # Caller-provided alias origins propagate mutations symmetrically.
    stmts = ast.parse("alias[0] = 1\n").body
    mod = collect_modified_vars(
        stmts, alias_map={"orig": {"orig"}, "alias": {"orig"}, "peer": {"orig"}}
    )
    assert {"alias", "orig", "peer"} <= mod

    # Selective callee mutation callback marks only indicated argument index.
    call_stmts = ast.parse("mutate(readonly_arg, target_arg)\n").body
    selective = collect_modified_vars(call_stmts, callee_mutates_arg=lambda _c: {1})
    assert "target_arg" in selective
    assert "readonly_arg" not in selective

    # Conservative callback returning None marks every passed root.
    conservative = collect_modified_vars(call_stmts, callee_mutates_arg=lambda _c: None)
    assert {"readonly_arg", "target_arg"} <= conservative

    # Deferred lambda body is not executed; default arguments are eager.
    lam_stmts = ast.parse("fn = lambda a=eager.append(1): deferred.append(2)\n").body
    lam_mod = collect_modified_vars(lam_stmts)
    assert {"fn", "eager"} <= lam_mod
    assert "deferred" not in lam_mod


# ---------------------------------------------------------------------------
# clone_renamed and versioned_expr (non-mutating AST guarantees)
# ---------------------------------------------------------------------------


def test_clone_renamed_rewrites_locals_loops_containers_and_ghosts_without_mutating_ast() -> None:
    src = """
def f(xs: list[int], obj: object, n: int) -> int:
    # decreases: n
    # invariant: total >= 0
    total = 0
    while n > 0:
        # decreases: n
        # invariant: total >= 0
        xs[0] = len(xs)
        obj.val = total
        ys = [i + n for i in xs]
        total += len(ys)
        n -= 1
    return total
"""
    mod = parse_source(src)
    fn = mod.functions_by_qualname["f"]
    ast_before = ast.dump(fn.node)
    cfg = lower_to_ssa(fn, mod)

    cloned = cfg.clone_renamed("__r")

    # Original AST must remain completely untouched.
    assert ast.dump(fn.node) == ast_before
    assert cloned.rename_suffix == "__r"
    assert set(cloned.param_types) == {"xs__r", "obj__r", "n__r"}
    assert set(cloned.param_vars) == {"xs__r", "obj__r", "n__r"}
    assert cloned.ghost_ticks_var == "__ticks__r"
    assert cloned.ghost_bytes_var == "__bytes_allocated__r"
    assert cloned.ghost_taint_var == "__taint_bits__r"

    idx_sets = [ins for _, ins in cloned.iter_instructions() if isinstance(ins, IndexSetInstr)]
    assert len(idx_sets) == 1
    assert idx_sets[0].container == "xs__r"
    assert ast.unparse(idx_sets[0].value) == "len(xs__r)"

    attr_sets = [ins for _, ins in cloned.iter_instructions() if isinstance(ins, AttrSetInstr)]
    assert len(attr_sets) == 1
    assert attr_sets[0].obj_root == "obj__r"

    # Comprehension-bound `i` stays `i` while free `n` and `xs` get suffixed; builtin `len` untouched.
    ys_assigns = [
        ins for _, ins in cloned.iter_instructions()
        if isinstance(ins, AssignInstr) and ins.target.name == "ys__r"
    ]
    assert len(ys_assigns) == 1
    assert ys_assigns[0].expr is not None
    assert ast.unparse(ys_assigns[0].expr) == "[i + n__r for i in xs__r]"

    # Loop descriptor renamed consistently.
    assert len(cloned.loops) == 1
    loop = cloned.loops[0]
    assert {"total__r", "n__r", "xs__r", "obj__r", "ys__r"} <= loop.modified_vars
    assert [ast.unparse(e) for e in loop.decreases] == ["n__r"]
    assert [ast.unparse(e) for e in loop.invariants] == ["total__r >= 0"]
    assert loop.cond_expr is not None and ast.unparse(loop.cond_expr) == "n__r > 0"

    # Ghost instructions carry suffixed ghost counter names.
    assert all(t.var_name == "__ticks__r" for t in cloned.all_ghost_ticks())
    assert all(a.var_name == "__bytes_allocated__r" for a in cloned.all_ghost_allocs())
    assert all(gt.var_name == "__taint_bits__r" for gt in cloned.all_ghost_taints())


def test_versioned_expr_replaces_free_reads_without_mutating_original() -> None:
    expr = ast.parse("x + len([x for x in xs]) + y", mode="eval").body
    before = ast.dump(expr)
    reads = (SSAVar("x", 2), SSAVar("xs", 1), SSAVar("y", 0))
    rewritten = versioned_expr(expr, reads)

    assert ast.dump(expr) == before
    assert ast.unparse(rewritten) == "x_2 + len([x for x in xs_1]) + y_0"


# ---------------------------------------------------------------------------
# CFG structure: loops, phi nodes, unreachable joins, with, try, match, unpack
# ---------------------------------------------------------------------------


def test_loop_header_phi_with_continue_and_exit_phi_with_break() -> None:
    src = """
def f(n: int) -> int:
    acc = 0
    while n > 0:
        n -= 1
        if n == 5:
            acc += 10
            continue
        if n == 2:
            acc += 100
            break
        acc += 1
    return acc
"""
    cfg = _lower_fn(src)
    assert len(cfg.loops) == 1
    loop = cfg.loops[0]
    assert loop.continue_preds
    assert loop.break_preds
    assert loop.exit_id is not None

    hdr_phis = [ins for ins in cfg.blocks[loop.header_id].instrs if isinstance(ins, PhiInstr)]
    acc_hdr = next(p for p in hdr_phis if p.target.name == "acc")
    incoming_hdr_preds = {pred for pred, _ in acc_hdr.incoming}
    assert set(loop.continue_preds) <= incoming_hdr_preds

    exit_phis = [ins for ins in cfg.blocks[loop.exit_id].instrs if isinstance(ins, PhiInstr)]
    acc_exit = next(p for p in exit_phis if p.target.name == "acc")
    incoming_exit_preds = {pred for pred, _ in acc_exit.incoming}
    assert set(loop.break_preds) <= incoming_exit_preds


def test_unconditionally_terminating_loop_has_no_phantom_back_edge() -> None:
    src = """
def f(n: int) -> int:
    while n > 0:
        return n
    return 0
"""
    cfg = _lower_fn(src)
    assert len(cfg.loops) == 1
    loop = cfg.loops[0]
    assert loop.back_edge_preds == ()
    all_edges = [edge for bb in cfg.blocks.values() for edge in bb.edges]
    assert not any(e.dst == loop.header_id and e.kind is EdgeKind.LOOP_BACK for e in all_edges)


def test_exhaustive_if_else_emits_no_orphan_join_or_implicit_return_none() -> None:
    src = """
def f(x: int) -> int:
    if x > 0:
        return 1
    else:
        return -1
"""
    cfg = _lower_fn(src)
    assert not any(bb.label.startswith("if_join_") for bb in cfg.blocks.values())
    returns = [ins for _, ins in cfg.iter_instructions(reachable_only=False) if isinstance(ins, ReturnInstr)]
    assert len(returns) == 2
    assert all(not r.is_implicit and r.value is not None for r in returns)


def test_with_statement_emits_normal_and_exceptional_exit_instrs() -> None:
    src = """
def f(lock: object) -> int:
    with lock as guard:
        x = 1
    return x
"""
    cfg = _lower_fn(src)
    all_instrs = [ins for _, ins in cfg.iter_instructions(reachable_only=False)]
    enters = [ins for ins in all_instrs if isinstance(ins, WithEnterInstr)]
    exits = [ins for ins in all_instrs if isinstance(ins, WithExitInstr)]
    assert len(enters) == 1
    assert any(ex.with_id == enters[0].with_id and not ex.is_exceptional for ex in exits)
    assert any(ex.with_id == enters[0].with_id and ex.is_exceptional for ex in exits)
    assert any(
        edge.kind is EdgeKind.EXCEPTION
        for bb in cfg.blocks.values()
        for edge in bb.edges
    )


def test_try_except_else_finally_lowering() -> None:
    src = """
def f(x: int) -> int:
    out = 0
    try:
        out = 10 // x
    except ZeroDivisionError as err:
        out = -1
    else:
        out += 1
    finally:
        done = True
    return out
"""
    cfg = _lower_fn(src)
    assert len(cfg.trys) == 1
    tr = cfg.trys[0]
    assert len(tr.handler_entry_ids) == 1
    assert tr.orelse_entry_id is not None
    assert tr.finally_normal_entry_id is not None
    assert tr.finally_exc_entry_id is not None

    all_instrs = [ins for _, ins in cfg.iter_instructions(reachable_only=False)]
    assert any(isinstance(i, TryPushInstr) and i.try_id == tr.try_id for i in all_instrs)
    assert any(isinstance(i, TryPopInstr) and i.try_id == tr.try_id for i in all_instrs)
    matches = [i for i in all_instrs if isinstance(i, ExceptMatchInstr) and i.try_id == tr.try_id]
    assert len(matches) == 1
    assert matches[0].alias_var is not None and matches[0].alias_var.name == "err"


def test_match_exhaustive_vs_non_exhaustive() -> None:
    exhaustive_src = """
def f(x: int) -> int:
    match x:
        case 1:
            return 10
        case _:
            return 20
"""
    ex_cfg = _lower_fn(exhaustive_src)
    assert not any(bb.label.startswith("match_join_") for bb in ex_cfg.blocks.values())
    ex_returns = [
        ins for _, ins in ex_cfg.iter_instructions(reachable_only=False) if isinstance(ins, ReturnInstr)
    ]
    assert all(not r.is_implicit for r in ex_returns)
    wildcard_instrs = [
        ins for _, ins in ex_cfg.iter_instructions()
        if isinstance(ins, MatchCaseInstr)
        and isinstance(ins.pattern, ast.MatchAs)
        and ins.pattern.pattern is None
    ]
    assert len(wildcard_instrs) == 1
    assert wildcard_instrs[0].true_bb == wildcard_instrs[0].false_bb

    non_ex_src = """
def f(x: int) -> int:
    y = 0
    match x:
        case 1:
            y = 10
    return y
"""
    ne_cfg = _lower_fn(non_ex_src)
    assert any(bb.label.startswith("match_join_") for bb in ne_cfg.blocks.values())
    assert any(
        edge.kind is EdgeKind.MATCH_FALLTHROUGH
        for bb in ne_cfg.blocks.values()
        for edge in bb.edges
    )


def test_unpack_assign_instr_captures_defined_vars_and_mutated_roots() -> None:
    src = """
def f(pair: list[int], buf: list[int]) -> int:
    buf[0], *rest, last = pair
    return last
"""
    cfg = _lower_fn(src)
    unpacks = [ins for _, ins in cfg.iter_instructions() if isinstance(ins, UnpackAssignInstr)]
    assert len(unpacks) == 1
    u = unpacks[0]
    assert {v.name for v in u.defined_vars} == {"rest", "last"}
    assert "buf" in u.mutated_roots
    assert u.target.kind == "sequence"
    assert any(child.kind == "starred" for child in u.target.children)


# ---------------------------------------------------------------------------
# Lazy-aware ghost resource instrumentation
# ---------------------------------------------------------------------------


def test_ghost_membership_cost_set_constant_vs_list_linear() -> None:
    set_cfg = _lower_fn("def f(x: int, s: set[int]) -> bool:\n    return x in s\n")
    list_cfg = _lower_fn("def f(x: int, xs: list[int]) -> bool:\n    return x in xs\n")

    set_ticks = set_cfg.all_ghost_ticks()
    assert all(t.cost_expr == "1" for t in set_ticks)

    list_ticks = list_cfg.all_ghost_ticks()
    assert any(t.cost_expr == "n" for t in list_ticks)


def test_ghost_alloc_list_of_generator_does_not_emit_len_of_gen() -> None:
    cfg = _lower_fn("def f(xs: list[int]) -> list[int]:\n    return list(x * 2 for x in xs)\n")
    copies = [a for a in cfg.all_ghost_allocs() if a.kind == "list_copy"]
    assert len(copies) == 1
    assert copies[0].count_expr is None
    assert copies[0].is_unknown is True


def test_ghost_alloc_str_slice_uses_four_byte_per_char_bound() -> None:
    cfg = _lower_fn("def f(s: str) -> str:\n    return s[1:4]\n")
    slices = [a for a in cfg.all_ghost_allocs() if a.kind == "slice"]
    assert len(slices) == 1
    assert slices[0].per_item_bytes == 4
    assert slices[0].per_item_bytes == DEFAULT_MEMORY_MODEL.str_char_bytes


def test_ghost_tick_list_pop_tail_constant_vs_index_zero_linear() -> None:
    tail_cfg = _lower_fn("def f(xs: list[int]) -> int:\n    return xs.pop()\n")
    neg1_cfg = _lower_fn("def f(xs: list[int]) -> int:\n    return xs.pop(-1)\n")
    head_cfg = _lower_fn("def f(xs: list[int]) -> int:\n    return xs.pop(0)\n")

    tail_pop = [t for t in tail_cfg.all_ghost_ticks() if t.canonical_callee == "list.pop"]
    neg1_pop = [t for t in neg1_cfg.all_ghost_ticks() if t.canonical_callee == "list.pop"]
    head_pop = [t for t in head_cfg.all_ghost_ticks() if t.canonical_callee == "list.pop"]
    assert len(tail_pop) == 1 and tail_pop[0].cost_expr == "1"
    assert len(neg1_pop) == 1 and neg1_pop[0].cost_expr == "1"
    assert len(head_pop) == 1 and head_pop[0].cost_expr == "n"


def test_ghost_instrumentation_skips_lambda_body_and_bills_defaults_and_conditionals() -> None:
    src = """
def f(xs: list[int], flag: bool) -> int:
    fn = lambda a=[1, 2]: sorted(xs)
    ys = [3] if flag else [4]
    return 1 if (flag and (1 in xs)) else 0
"""
    cfg = _lower_fn(src)
    ticks = cfg.all_ghost_ticks()
    allocs = cfg.all_ghost_allocs()

    # Deferred `sorted(xs)` inside lambda body must NOT be billed.
    assert not any(t.canonical_callee == "builtins.sorted" for t in ticks)
    # Default `[1, 2]` IS billed unconditionally.
    uncond_lists = [a for a in allocs if a.kind == "list" and not a.is_conditional]
    assert len(uncond_lists) == 1
    # Ternary branches `[3]` and `[4]` and short-circuit `1 in xs` are conditional.
    cond_lists = [a for a in allocs if a.kind == "list" and a.is_conditional]
    assert len(cond_lists) == 2
    assert any(t.cost_expr == "n" and t.is_conditional for t in ticks)


# ---------------------------------------------------------------------------
# Fail-closed UnsupportedStmtInstr and MappingProxyType immutability
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    sys.version_info < (3, 12),
    reason="PEP 695 type alias syntax requires Python 3.12+",
)
def test_type_alias_lowers_to_unsupported_stmt_instr() -> None:
    cfg = _lower_fn("def f(x: int) -> int:\n    type X = int\n    return x\n")
    unsup = cfg.unsupported_stmts()
    assert len(unsup) == 1
    assert isinstance(unsup[0], UnsupportedStmtInstr)
    assert unsup[0].stmt_kind == "TypeAlias"


def test_ssacfg_mappings_are_immutable_mapping_proxies() -> None:
    cfg = _lower_fn("def f(x: int) -> int:\n    return x + 1\n")
    assert isinstance(cfg.blocks, MappingProxyType)
    assert isinstance(cfg.param_types, MappingProxyType)
    assert isinstance(cfg.param_vars, MappingProxyType)

    with pytest.raises(TypeError):
        cfg.blocks[999] = cfg.blocks[cfg.entry_id]  # type: ignore[index]
    with pytest.raises(TypeError):
        cfg.param_types["y"] = cfg.return_type  # type: ignore[index]
    with pytest.raises(TypeError):
        cfg.param_vars["y"] = SSAVar("y", 0)  # type: ignore[index]
    with pytest.raises(AttributeError):
        cfg.entry_id = 123  # type: ignore[misc]
