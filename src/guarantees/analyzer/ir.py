"""Typed Static Single Assignment (SSA) CFG intermediate representation.

Static type definitions live in :mod:`guarantees.analyzer.static_types` and are
re-exported here so callers have a single IR import surface without duplicate
type classes.
"""

from __future__ import annotations

import ast
import copy
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from enum import Enum
from types import MappingProxyType
from typing import Union

from guarantees.analyzer.parser import ParsedFunction
from guarantees.analyzer.results import SourceLocation
from guarantees.analyzer.scope import collect_target_names
from guarantees.analyzer.static_types import (
    ANY_T,
    BOOL_T,
    BYTES_T,
    EMPTY_DICT_T,
    EMPTY_LIST_T,
    FLOAT_T,
    INT_T,
    NONE_T,
    OBJECT_T,
    STR_T,
    BoolType,
    BytesType,
    DictType,
    EmptyDictType,
    EmptyListType,
    FloatType,
    FrozenSetType,
    IntType,
    ListType,
    MappingType,
    NoneType,
    OptionalType,
    SequenceType,
    SetType,
    StaticType,
    StrType,
    TensorType,
    TopType,
    TupleType,
    UnknownType,
    annotation_scope_id,
    format_static_type,
    make_optional,
    parse_type_annotation,
    strict_types_compatible,
)

__all__ = [
    "ANY_T",
    "BOOL_T",
    "BYTES_T",
    "EMPTY_DICT_T",
    "EMPTY_LIST_T",
    "FLOAT_T",
    "INT_T",
    "NONE_T",
    "OBJECT_T",
    "STR_T",
    "AssertInstr",
    "AssignInstr",
    "AttrSetInstr",
    "AugAssignInstr",
    "BasicBlock",
    "BoolType",
    "BranchInstr",
    "BytesType",
    "CFGEdge",
    "DeleteInstr",
    "DictType",
    "EdgeKind",
    "EmptyDictType",
    "EmptyListType",
    "ExceptMatchInstr",
    "ExprInstr",
    "FloatType",
    "ForIterStepInstr",
    "FrozenSetType",
    "FuncOrClassDefInstr",
    "GhostAlloc",
    "GhostTaint",
    "GhostTick",
    "IRInstr",
    "ImportInstr",
    "IndexSetInstr",
    "IntType",
    "JumpInstr",
    "ListType",
    "LoopIR",
    "MappingType",
    "MatchCaseInstr",
    "NoneType",
    "OptionalType",
    "PhiInstr",
    "RaiseInstr",
    "ReturnInstr",
    "SSACFG",
    "SSAVar",
    "ScopeDeclInstr",
    "SequenceType",
    "SetType",
    "StaticType",
    "StrType",
    "TERMINATOR_TYPES",
    "TensorType",
    "TopType",
    "TryIR",
    "TryPopInstr",
    "TryPushInstr",
    "TupleType",
    "UnknownType",
    "UnpackAssignInstr",
    "UnpackTarget",
    "UnsupportedStmtInstr",
    "WithEnterInstr",
    "WithExitInstr",
    "annotation_scope_id",
    "collect_free_reads",
    "format_static_type",
    "make_optional",
    "parse_type_annotation",
    "rename_expr_ast",
    "rename_pattern_ast",
    "strict_types_compatible",
    "versioned_expr",
]


# ---------------------------------------------------------------------------
# AST free-read collection and non-mutating lexical renaming
# ---------------------------------------------------------------------------


def collect_free_reads(node: ast.AST) -> tuple[str, ...]:
    """Return free ``ast.Load`` variable names in deterministic first-seen order.

    Respects comprehension-local targets and lambda parameters (while honoring
    first-generator ``iter`` evaluation in the enclosing scope and PEP 572
    walrus writes to the enclosing scope).
    """
    seen: list[str] = []
    seen_set: set[str] = set()

    def _record(name: str) -> None:
        if name not in seen_set:
            seen_set.add(name)
            seen.append(name)

    def _visit(cur: ast.AST, bound: frozenset[str]) -> None:
        if isinstance(cur, ast.Name):
            if isinstance(cur.ctx, ast.Load) and cur.id not in bound:
                _record(cur.id)
            return
        if isinstance(cur, ast.Lambda):
            for d in cur.args.defaults:
                _visit(d, bound)
            for d in cur.args.kw_defaults:
                if d is not None:
                    _visit(d, bound)
            lam_params = {
                a.arg for a in (*cur.args.posonlyargs, *cur.args.args, *cur.args.kwonlyargs)
            }
            if cur.args.vararg is not None:
                lam_params.add(cur.args.vararg.arg)
            if cur.args.kwarg is not None:
                lam_params.add(cur.args.kwarg.arg)
            _visit(cur.body, bound | lam_params)
            return
        if isinstance(cur, (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)):
            inner_bound = set(bound)
            for idx, gen in enumerate(cur.generators):
                _visit(gen.iter, bound if idx == 0 else frozenset(inner_bound))
                for tname, _ in collect_target_names(gen.target):
                    inner_bound.add(tname)
                frozen_inner = frozenset(inner_bound)
                for cond in gen.ifs:
                    _visit(cond, frozen_inner)
            frozen_inner = frozenset(inner_bound)
            if isinstance(cur, ast.DictComp):
                _visit(cur.key, frozen_inner)
                _visit(cur.value, frozen_inner)
            else:
                _visit(cur.elt, frozen_inner)
            return
        if isinstance(cur, ast.NamedExpr):
            _visit(cur.value, bound)
            return
        for child in ast.iter_child_nodes(cur):
            _visit(child, bound)

    _visit(node, frozenset())
    return tuple(seen)


def _clone_ast_with_map(
    node: ast.AST,
    name_map: Mapping[str, str],
    bound: frozenset[str],
    *,
    rename_stores: bool,
) -> ast.AST:
    """Shallow-copy AST nodes recursively, rewriting unshadowed identifiers."""
    if not name_map:
        return copy.deepcopy(node)

    if isinstance(node, ast.Name):
        cloned = copy.copy(node)
        if node.id not in bound and node.id in name_map:
            if isinstance(node.ctx, ast.Load) or rename_stores:
                cloned.id = name_map[node.id]
        return cloned

    if isinstance(node, ast.Lambda):
        cloned = copy.copy(node)
        args_copy = copy.copy(node.args)
        args_copy.defaults = [
            _clone_ast_with_map(d, name_map, bound, rename_stores=rename_stores)  # type: ignore[misc]
            for d in node.args.defaults
        ]
        args_copy.kw_defaults = [
            _clone_ast_with_map(d, name_map, bound, rename_stores=rename_stores)  # type: ignore[misc]
            if d is not None
            else None
            for d in node.args.kw_defaults
        ]
        cloned.args = args_copy
        lam_params = {
            a.arg for a in (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs)
        }
        if node.args.vararg is not None:
            lam_params.add(node.args.vararg.arg)
        if node.args.kwarg is not None:
            lam_params.add(node.args.kwarg.arg)
        cloned.body = _clone_ast_with_map(  # type: ignore[assignment]
            node.body, name_map, bound | lam_params, rename_stores=rename_stores
        )
        return cloned

    if isinstance(node, (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)):
        cloned = copy.copy(node)
        inner_bound = set(bound)
        new_gens: list[ast.comprehension] = []
        for idx, gen in enumerate(node.generators):
            gcopy = copy.copy(gen)
            iter_scope = bound if idx == 0 else frozenset(inner_bound)
            gcopy.iter = _clone_ast_with_map(  # type: ignore[assignment]
                gen.iter, name_map, iter_scope, rename_stores=rename_stores
            )
            gcopy.target = copy.deepcopy(gen.target)
            for tname, _ in collect_target_names(gen.target):
                inner_bound.add(tname)
            frozen_inner = frozenset(inner_bound)
            gcopy.ifs = [
                _clone_ast_with_map(c, name_map, frozen_inner, rename_stores=rename_stores)  # type: ignore[misc]
                for c in gen.ifs
            ]
            new_gens.append(gcopy)
        cloned.generators = new_gens
        frozen_inner = frozenset(inner_bound)
        if isinstance(node, ast.DictComp):
            cloned.key = _clone_ast_with_map(  # type: ignore[assignment]
                node.key, name_map, frozen_inner, rename_stores=rename_stores
            )
            cloned.value = _clone_ast_with_map(  # type: ignore[assignment]
                node.value, name_map, frozen_inner, rename_stores=rename_stores
            )
        else:
            cloned.elt = _clone_ast_with_map(  # type: ignore[assignment]
                node.elt, name_map, frozen_inner, rename_stores=rename_stores
            )
        return cloned

    if isinstance(node, ast.NamedExpr):
        # Walrus targets bind in the enclosing function scope even inside comprehensions.
        cloned = copy.copy(node)
        tgt_copy = copy.copy(node.target)
        if rename_stores and tgt_copy.id in name_map:
            tgt_copy.id = name_map[tgt_copy.id]
        cloned.target = tgt_copy
        cloned.value = _clone_ast_with_map(  # type: ignore[assignment]
            node.value, name_map, bound, rename_stores=rename_stores
        )
        return cloned

    cloned = copy.copy(node)
    for field_name, val in ast.iter_fields(node):
        if isinstance(val, ast.AST):
            setattr(
                cloned,
                field_name,
                _clone_ast_with_map(val, name_map, bound, rename_stores=rename_stores),
            )
        elif isinstance(val, list):
            new_list = [
                _clone_ast_with_map(item, name_map, bound, rename_stores=rename_stores)
                if isinstance(item, ast.AST)
                else item
                for item in val
            ]
            setattr(cloned, field_name, new_list)
    return cloned


def rename_expr_ast(
    expr: ast.expr,
    name_map: Mapping[str, str],
    *,
    rename_stores: bool = True,
) -> ast.expr:
    """Return a cloned expression AST with unshadowed local names remapped.

    Never mutates ``expr`` in place. Comprehension targets and lambda
    parameters shield inner occurrences; PEP 572 walrus targets still bind in
    the enclosing scope.
    """
    return _clone_ast_with_map(  # type: ignore[return-value]
        expr, name_map, frozenset(), rename_stores=rename_stores
    )


def rename_pattern_ast(pattern: ast.pattern, name_map: Mapping[str, str]) -> ast.pattern:
    """Return a cloned ``match`` pattern AST with captured variable names remapped."""
    if not name_map:
        return copy.deepcopy(pattern)
    cloned = copy.copy(pattern)
    if isinstance(cloned, ast.MatchAs):
        if cloned.name is not None and cloned.name in name_map:
            cloned.name = name_map[cloned.name]
        if cloned.pattern is not None:
            cloned.pattern = rename_pattern_ast(cloned.pattern, name_map)
        return cloned
    if isinstance(cloned, ast.MatchStar):
        if cloned.name is not None and cloned.name in name_map:
            cloned.name = name_map[cloned.name]
        return cloned
    if isinstance(cloned, ast.MatchMapping):
        cloned.keys = [rename_expr_ast(k, name_map, rename_stores=False) for k in cloned.keys]
        cloned.patterns = [rename_pattern_ast(p, name_map) for p in cloned.patterns]
        if cloned.rest is not None and cloned.rest in name_map:
            cloned.rest = name_map[cloned.rest]
        return cloned
    if isinstance(cloned, ast.MatchSequence):
        cloned.patterns = [rename_pattern_ast(p, name_map) for p in cloned.patterns]
        return cloned
    if isinstance(cloned, ast.MatchClass):
        cloned.cls = rename_expr_ast(cloned.cls, name_map, rename_stores=False)
        cloned.patterns = [rename_pattern_ast(p, name_map) for p in cloned.patterns]
        cloned.kwd_patterns = [rename_pattern_ast(p, name_map) for p in cloned.kwd_patterns]
        return cloned
    if isinstance(cloned, ast.MatchOr):
        cloned.patterns = [rename_pattern_ast(p, name_map) for p in cloned.patterns]
        return cloned
    if isinstance(cloned, ast.MatchValue):
        cloned.value = rename_expr_ast(cloned.value, name_map, rename_stores=False)
        return cloned
    return cloned


def versioned_expr(expr: ast.expr, reads: tuple[SSAVar, ...]) -> ast.expr:
    """Return a copy of ``expr`` with every read replaced by its SSA ``name_version``."""
    vmap = {v.name: v.ssa_name for v in reads}
    return rename_expr_ast(expr, vmap, rename_stores=False)


# ---------------------------------------------------------------------------
# CFG edges, SSA variables, and unpack targets
# ---------------------------------------------------------------------------


class EdgeKind(str, Enum):
    """Semantic classification for a directed edge between basic blocks."""

    NORMAL = "normal"
    TRUE = "true"
    FALSE = "false"
    EXCEPTION = "exception"
    FINALLY = "finally"
    BREAK = "break"
    CONTINUE = "continue"
    LOOP_BACK = "loop_back"
    LOOP_EXIT = "loop_exit"
    MATCH_CASE = "match_case"
    MATCH_FALLTHROUGH = "match_fallthrough"


@dataclass(frozen=True, slots=True)
class CFGEdge:
    src: int
    dst: int
    kind: EdgeKind = EdgeKind.NORMAL


@dataclass(frozen=True, slots=True)
class SSAVar:
    name: str
    version: int
    typ: StaticType = field(default_factory=UnknownType)

    @property
    def ssa_name(self) -> str:
        return f"{self.name}_{self.version}"

    def renamed(self, suffix: str) -> SSAVar:
        return SSAVar(name=f"{self.name}{suffix}", version=self.version, typ=self.typ)


@dataclass(frozen=True, slots=True)
class UnpackTarget:
    """Structured assignment target supporting nested tuple/list/starred unpacking."""

    kind: str  # "name" | "subscript" | "attr" | "starred" | "sequence"
    var: SSAVar | None = None
    container: str | None = None
    target_ast: ast.expr | None = None
    children: tuple[UnpackTarget, ...] = ()

    def renamed(self, suffix: str, name_map: Mapping[str, str]) -> UnpackTarget:
        return UnpackTarget(
            kind=self.kind,
            var=self.var.renamed(suffix) if self.var is not None else None,
            container=name_map.get(self.container, self.container)
            if self.container is not None
            else None,
            target_ast=rename_expr_ast(self.target_ast, name_map)
            if self.target_ast is not None
            else None,
            children=tuple(c.renamed(suffix, name_map) for c in self.children),
        )


# ---------------------------------------------------------------------------
# SSA CFG instructions
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class PhiInstr:
    """SSA merge node joining predecessor definitions into ``target``.

    Note: for exception-handler entry blocks produced by ``_lower_try``,
    ``incoming`` records a conservative summary edge pairing ``body_entry_bb``
    with ``b_end`` rather than every intermediate potentially-raising block.
    Consumers must not assume strict SSA dominance on exception-entry phis.
    """

    target: SSAVar
    incoming: tuple[tuple[int, SSAVar], ...]
    location: SourceLocation
    scope_id: int = 0


@dataclass(frozen=True, slots=True)
class AssignInstr:
    target: SSAVar
    expr: ast.expr | None
    location: SourceLocation
    reads: tuple[SSAVar, ...] = ()
    annotation: StaticType | None = None
    is_ann_only: bool = False
    is_synthetic: bool = False
    scope_id: int = 0
    walrus_defs: tuple[SSAVar, ...] = ()


@dataclass(frozen=True, slots=True)
class UnpackAssignInstr:
    target: UnpackTarget
    expr: ast.expr
    location: SourceLocation
    reads: tuple[SSAVar, ...] = ()
    defined_vars: tuple[SSAVar, ...] = ()
    mutated_roots: tuple[str, ...] = ()
    scope_id: int = 0
    walrus_defs: tuple[SSAVar, ...] = ()


@dataclass(frozen=True, slots=True)
class AugAssignInstr:
    target_ast: ast.expr
    target_var: SSAVar | None
    target_root: str | None
    op: ast.operator
    value: ast.expr
    location: SourceLocation
    prev_var: SSAVar | None = None
    reads: tuple[SSAVar, ...] = ()
    scope_id: int = 0
    walrus_defs: tuple[SSAVar, ...] = ()


@dataclass(frozen=True, slots=True)
class IndexSetInstr:
    container: str | None
    target_ast: ast.Subscript
    index_chain: tuple[ast.expr, ...]
    value: ast.expr
    location: SourceLocation
    reads: tuple[SSAVar, ...] = ()
    scope_id: int = 0
    walrus_defs: tuple[SSAVar, ...] = ()

    @property
    def index(self) -> ast.expr:
        return self.target_ast.slice


@dataclass(frozen=True, slots=True)
class AttrSetInstr:
    obj_root: str | None
    target_ast: ast.Attribute
    attr: str
    value: ast.expr
    location: SourceLocation
    reads: tuple[SSAVar, ...] = ()
    scope_id: int = 0
    walrus_defs: tuple[SSAVar, ...] = ()


@dataclass(frozen=True, slots=True)
class DeleteInstr:
    targets: tuple[ast.expr, ...]
    deleted_names: tuple[str, ...]
    mutated_roots: tuple[str, ...]
    location: SourceLocation
    reads: tuple[SSAVar, ...] = ()
    scope_id: int = 0
    walrus_defs: tuple[SSAVar, ...] = ()


@dataclass(frozen=True, slots=True)
class ForIterStepInstr:
    target: UnpackTarget
    iter_expr: ast.expr
    is_async: bool
    loop_node_id: int
    location: SourceLocation
    reads: tuple[SSAVar, ...] = ()
    defined_vars: tuple[SSAVar, ...] = ()
    mutated_roots: tuple[str, ...] = ()
    scope_id: int = 0
    walrus_defs: tuple[SSAVar, ...] = ()


@dataclass(frozen=True, slots=True)
class ExprInstr:
    expr: ast.expr
    location: SourceLocation
    reads: tuple[SSAVar, ...] = ()
    scope_id: int = 0
    walrus_defs: tuple[SSAVar, ...] = ()


@dataclass(frozen=True, slots=True)
class AssertInstr:
    test: ast.expr
    msg: ast.expr | None
    location: SourceLocation
    reads: tuple[SSAVar, ...] = ()
    scope_id: int = 0
    walrus_defs: tuple[SSAVar, ...] = ()


@dataclass(frozen=True, slots=True)
class WithEnterInstr:
    context_expr: ast.expr
    optional_var: UnpackTarget | None
    is_async: bool
    with_id: int
    location: SourceLocation
    reads: tuple[SSAVar, ...] = ()
    defined_vars: tuple[SSAVar, ...] = ()
    mutated_roots: tuple[str, ...] = ()
    scope_id: int = 0
    walrus_defs: tuple[SSAVar, ...] = ()


@dataclass(frozen=True, slots=True)
class WithExitInstr:
    context_expr: ast.expr
    is_async: bool
    with_id: int
    is_exceptional: bool
    location: SourceLocation
    reads: tuple[SSAVar, ...] = ()
    scope_id: int = 0


@dataclass(frozen=True, slots=True)
class TryPushInstr:
    try_id: int
    handler_bbs: tuple[int, ...]
    finally_bb: int | None
    is_star: bool
    location: SourceLocation
    scope_id: int = 0


@dataclass(frozen=True, slots=True)
class TryPopInstr:
    try_id: int
    location: SourceLocation
    scope_id: int = 0


@dataclass(frozen=True, slots=True)
class ExceptMatchInstr:
    try_id: int
    exc_type: ast.expr | None
    alias_var: SSAVar | None
    is_star: bool
    location: SourceLocation
    reads: tuple[SSAVar, ...] = ()
    scope_id: int = 0
    walrus_defs: tuple[SSAVar, ...] = ()


@dataclass(frozen=True, slots=True)
class ImportInstr:
    stmt: ast.Import | ast.ImportFrom
    bound_vars: tuple[SSAVar, ...]
    location: SourceLocation
    scope_id: int = 0


@dataclass(frozen=True, slots=True)
class FuncOrClassDefInstr:
    stmt: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef
    target: SSAVar
    location: SourceLocation
    scope_id: int = 0


@dataclass(frozen=True, slots=True)
class ScopeDeclInstr:
    kind: str  # "global" | "nonlocal"
    names: tuple[str, ...]
    location: SourceLocation
    scope_id: int = 0


@dataclass(frozen=True, slots=True)
class UnsupportedStmtInstr:
    """Explicit fail-closed marker emitted for unhandled statement kinds."""

    stmt_kind: str
    stmt: ast.stmt
    reason: str
    location: SourceLocation
    scope_id: int = 0


@dataclass(frozen=True, slots=True)
class GhostTick:
    """Increment to the ``__ticks`` ghost time counter."""

    cost_expr: str
    units: int
    location: SourceLocation
    var_name: str = "__ticks"
    size_expr: ast.expr | None = None
    canonical_callee: str | None = None
    is_conditional: bool = False
    is_unknown: bool = False


@dataclass(frozen=True, slots=True)
class GhostAlloc:
    """Increment to the ``__bytes_allocated`` ghost memory counter."""

    kind: str
    base_bytes: int
    per_item_bytes: int
    count_expr: ast.expr | None
    location: SourceLocation
    var_name: str = "__bytes_allocated"
    is_conditional: bool = False
    is_unknown: bool = False


@dataclass(frozen=True, slots=True)
class GhostTaint:
    """Update to the ``__taint_bits`` ghost taint propagation table."""

    target: str
    sources: tuple[str, ...]
    location: SourceLocation
    var_name: str = "__taint_bits"
    is_mutation: bool = False


@dataclass(frozen=True, slots=True)
class ReturnInstr:
    value: ast.expr | None
    location: SourceLocation
    reads: tuple[SSAVar, ...] = ()
    is_implicit: bool = False
    scope_id: int = 0
    walrus_defs: tuple[SSAVar, ...] = ()


@dataclass(frozen=True, slots=True)
class RaiseInstr:
    exc: ast.expr | None
    location: SourceLocation
    cause: ast.expr | None = None
    reads: tuple[SSAVar, ...] = ()
    is_finally_reraise: bool = False
    scope_id: int = 0
    walrus_defs: tuple[SSAVar, ...] = ()


@dataclass(frozen=True, slots=True)
class BranchInstr:
    cond: ast.expr
    true_bb: int
    false_bb: int
    location: SourceLocation
    reads: tuple[SSAVar, ...] = ()
    scope_id: int = 0
    walrus_defs: tuple[SSAVar, ...] = ()


@dataclass(frozen=True, slots=True)
class MatchCaseInstr:
    subject: ast.expr
    pattern: ast.pattern
    guard: ast.expr | None
    bound_vars: tuple[SSAVar, ...]
    true_bb: int
    false_bb: int
    location: SourceLocation
    reads: tuple[SSAVar, ...] = ()
    scope_id: int = 0
    walrus_defs: tuple[SSAVar, ...] = ()


@dataclass(frozen=True, slots=True)
class JumpInstr:
    target_bb: int
    location: SourceLocation
    edge_kind: EdgeKind = EdgeKind.NORMAL
    scope_id: int = 0


TERMINATOR_TYPES = (ReturnInstr, RaiseInstr, BranchInstr, MatchCaseInstr, JumpInstr)

IRInstr = Union[
    PhiInstr,
    AssignInstr,
    UnpackAssignInstr,
    AugAssignInstr,
    IndexSetInstr,
    AttrSetInstr,
    DeleteInstr,
    ForIterStepInstr,
    ExprInstr,
    AssertInstr,
    WithEnterInstr,
    WithExitInstr,
    TryPushInstr,
    TryPopInstr,
    ExceptMatchInstr,
    ImportInstr,
    FuncOrClassDefInstr,
    ScopeDeclInstr,
    UnsupportedStmtInstr,
    GhostTick,
    GhostAlloc,
    GhostTaint,
    ReturnInstr,
    RaiseInstr,
    BranchInstr,
    MatchCaseInstr,
    JumpInstr,
]


# ---------------------------------------------------------------------------
# Basic blocks, structured region metadata, and SSACFG
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class BasicBlock:
    id: int
    label: str
    instrs: tuple[IRInstr, ...]
    preds: tuple[int, ...]
    succs: tuple[int, ...]
    edges: tuple[CFGEdge, ...] = ()

    @property
    def terminator(self) -> IRInstr | None:
        if self.instrs and isinstance(self.instrs[-1], TERMINATOR_TYPES):
            return self.instrs[-1]
        return None

    @property
    def normal_succs(self) -> tuple[int, ...]:
        if not self.edges:
            return self.succs
        out: list[int] = []
        for edge in self.edges:
            if edge.kind is not EdgeKind.EXCEPTION and edge.dst not in out:
                out.append(edge.dst)
        return tuple(out)

    @property
    def exception_succs(self) -> tuple[int, ...]:
        out: list[int] = []
        for edge in self.edges:
            if edge.kind is EdgeKind.EXCEPTION and edge.dst not in out:
                out.append(edge.dst)
        return tuple(out)


@dataclass(frozen=True, slots=True)
class LoopIR:
    header_id: int
    body_entry_id: int
    body_ids: tuple[int, ...]
    exit_id: int | None
    node_id: int
    kind: str  # "while" | "for"
    modified_vars: frozenset[str]
    decreases: tuple[ast.expr, ...]
    invariants: tuple[ast.expr, ...]
    location: SourceLocation
    stmt: ast.While | ast.For | ast.AsyncFor
    is_async: bool = False
    cond_expr: ast.expr | None = None
    iter_expr: ast.expr | None = None
    target_ast: ast.expr | None = None
    orelse_entry_id: int | None = None
    orelse_ids: tuple[int, ...] = ()
    back_edge_preds: tuple[int, ...] = ()
    break_preds: tuple[int, ...] = ()
    continue_preds: tuple[int, ...] = ()

    def renamed(self, name_map: Mapping[str, str]) -> LoopIR:
        return LoopIR(
            header_id=self.header_id,
            body_entry_id=self.body_entry_id,
            body_ids=self.body_ids,
            exit_id=self.exit_id,
            node_id=self.node_id,
            kind=self.kind,
            modified_vars=frozenset(name_map.get(v, v) for v in self.modified_vars),
            decreases=tuple(rename_expr_ast(e, name_map, rename_stores=False) for e in self.decreases),
            invariants=tuple(rename_expr_ast(e, name_map, rename_stores=False) for e in self.invariants),
            location=self.location,
            stmt=self.stmt,
            is_async=self.is_async,
            cond_expr=rename_expr_ast(self.cond_expr, name_map) if self.cond_expr is not None else None,
            iter_expr=rename_expr_ast(self.iter_expr, name_map) if self.iter_expr is not None else None,
            target_ast=rename_expr_ast(self.target_ast, name_map) if self.target_ast is not None else None,
            orelse_entry_id=self.orelse_entry_id,
            orelse_ids=self.orelse_ids,
            back_edge_preds=self.back_edge_preds,
            break_preds=self.break_preds,
            continue_preds=self.continue_preds,
        )


@dataclass(frozen=True, slots=True)
class TryIR:
    """Structured metadata describing a lowered ``try`` / ``try*`` statement.

    Invariant on ``handler_entry_ids``: entry ``PhiInstr`` nodes placed in
    each handler block use a conservative summary edge pairing
    ``body_entry_id`` and the body-exit block (``b_end``) rather than enumerating
    every intermediate potentially-raising block inside ``body_ids``.
    Downstream consumers must not assume strict SSA dominance on exception-entry
    phis.

    Invariant on ``finally_exc_entry_id``: the exceptional-finally entry block
    (``finally_exc_bb``) is lowered using ``dict(pre_env)``, so ``ins.reads``
    inside ``finally_exc_bb`` carry pre-try SSA versions rather than merged
    post-body/post-handler versions. Downstream consumers must not assume strict
    SSA version dominance across exception-triggered ``finally`` blocks.
    """

    try_id: int
    body_entry_id: int
    body_ids: tuple[int, ...]
    handler_entry_ids: tuple[int, ...]
    orelse_entry_id: int | None
    finally_normal_entry_id: int | None
    finally_exc_entry_id: int | None
    exit_id: int | None
    is_star: bool
    node_id: int
    location: SourceLocation
    stmt: ast.Try | ast.TryStar


def _rename_instr(ins: IRInstr, suffix: str, name_map: Mapping[str, str]) -> IRInstr:
    """Return a copy of ``ins`` with all local SSA variables and reads renamed."""
    if isinstance(ins, PhiInstr):
        return PhiInstr(
            target=ins.target.renamed(suffix),
            incoming=tuple((p, v.renamed(suffix)) for p, v in ins.incoming),
            location=ins.location,
            scope_id=ins.scope_id,
        )
    if isinstance(ins, AssignInstr):
        return AssignInstr(
            target=ins.target.renamed(suffix),
            expr=rename_expr_ast(ins.expr, name_map) if ins.expr is not None else None,
            location=ins.location,
            reads=tuple(v.renamed(suffix) for v in ins.reads),
            annotation=ins.annotation,
            is_ann_only=ins.is_ann_only,
            is_synthetic=ins.is_synthetic,
            scope_id=ins.scope_id,
            walrus_defs=tuple(v.renamed(suffix) for v in ins.walrus_defs),
        )
    if isinstance(ins, UnpackAssignInstr):
        return UnpackAssignInstr(
            target=ins.target.renamed(suffix, name_map),
            expr=rename_expr_ast(ins.expr, name_map),
            location=ins.location,
            reads=tuple(v.renamed(suffix) for v in ins.reads),
            defined_vars=tuple(v.renamed(suffix) for v in ins.defined_vars),
            mutated_roots=tuple(name_map.get(r, r) for r in ins.mutated_roots),
            scope_id=ins.scope_id,
            walrus_defs=tuple(v.renamed(suffix) for v in ins.walrus_defs),
        )
    if isinstance(ins, AugAssignInstr):
        return AugAssignInstr(
            target_ast=rename_expr_ast(ins.target_ast, name_map),
            target_var=ins.target_var.renamed(suffix) if ins.target_var is not None else None,
            target_root=name_map.get(ins.target_root, ins.target_root)
            if ins.target_root is not None
            else None,
            op=ins.op,
            value=rename_expr_ast(ins.value, name_map),
            location=ins.location,
            prev_var=ins.prev_var.renamed(suffix) if ins.prev_var is not None else None,
            reads=tuple(v.renamed(suffix) for v in ins.reads),
            scope_id=ins.scope_id,
            walrus_defs=tuple(v.renamed(suffix) for v in ins.walrus_defs),
        )
    if isinstance(ins, IndexSetInstr):
        return IndexSetInstr(
            container=name_map.get(ins.container, ins.container)
            if ins.container is not None
            else None,
            target_ast=rename_expr_ast(ins.target_ast, name_map),  # type: ignore[arg-type]
            index_chain=tuple(rename_expr_ast(ix, name_map) for ix in ins.index_chain),
            value=rename_expr_ast(ins.value, name_map),
            location=ins.location,
            reads=tuple(v.renamed(suffix) for v in ins.reads),
            scope_id=ins.scope_id,
            walrus_defs=tuple(v.renamed(suffix) for v in ins.walrus_defs),
        )
    if isinstance(ins, AttrSetInstr):
        return AttrSetInstr(
            obj_root=name_map.get(ins.obj_root, ins.obj_root)
            if ins.obj_root is not None
            else None,
            target_ast=rename_expr_ast(ins.target_ast, name_map),  # type: ignore[arg-type]
            attr=ins.attr,
            value=rename_expr_ast(ins.value, name_map),
            location=ins.location,
            reads=tuple(v.renamed(suffix) for v in ins.reads),
            scope_id=ins.scope_id,
            walrus_defs=tuple(v.renamed(suffix) for v in ins.walrus_defs),
        )
    if isinstance(ins, DeleteInstr):
        return DeleteInstr(
            targets=tuple(rename_expr_ast(t, name_map) for t in ins.targets),
            deleted_names=tuple(name_map.get(n, n) for n in ins.deleted_names),
            mutated_roots=tuple(name_map.get(r, r) for r in ins.mutated_roots),
            location=ins.location,
            reads=tuple(v.renamed(suffix) for v in ins.reads),
            scope_id=ins.scope_id,
            walrus_defs=tuple(v.renamed(suffix) for v in ins.walrus_defs),
        )
    if isinstance(ins, ForIterStepInstr):
        return ForIterStepInstr(
            target=ins.target.renamed(suffix, name_map),
            iter_expr=rename_expr_ast(ins.iter_expr, name_map),
            is_async=ins.is_async,
            loop_node_id=ins.loop_node_id,
            location=ins.location,
            reads=tuple(v.renamed(suffix) for v in ins.reads),
            defined_vars=tuple(v.renamed(suffix) for v in ins.defined_vars),
            mutated_roots=tuple(name_map.get(r, r) for r in ins.mutated_roots),
            scope_id=ins.scope_id,
            walrus_defs=tuple(v.renamed(suffix) for v in ins.walrus_defs),
        )
    if isinstance(ins, ExprInstr):
        return ExprInstr(
            expr=rename_expr_ast(ins.expr, name_map),
            location=ins.location,
            reads=tuple(v.renamed(suffix) for v in ins.reads),
            scope_id=ins.scope_id,
            walrus_defs=tuple(v.renamed(suffix) for v in ins.walrus_defs),
        )
    if isinstance(ins, AssertInstr):
        return AssertInstr(
            test=rename_expr_ast(ins.test, name_map),
            msg=rename_expr_ast(ins.msg, name_map) if ins.msg is not None else None,
            location=ins.location,
            reads=tuple(v.renamed(suffix) for v in ins.reads),
            scope_id=ins.scope_id,
            walrus_defs=tuple(v.renamed(suffix) for v in ins.walrus_defs),
        )
    if isinstance(ins, WithEnterInstr):
        return WithEnterInstr(
            context_expr=rename_expr_ast(ins.context_expr, name_map),
            optional_var=ins.optional_var.renamed(suffix, name_map)
            if ins.optional_var is not None
            else None,
            is_async=ins.is_async,
            with_id=ins.with_id,
            location=ins.location,
            reads=tuple(v.renamed(suffix) for v in ins.reads),
            defined_vars=tuple(v.renamed(suffix) for v in ins.defined_vars),
            mutated_roots=tuple(name_map.get(r, r) for r in ins.mutated_roots),
            scope_id=ins.scope_id,
            walrus_defs=tuple(v.renamed(suffix) for v in ins.walrus_defs),
        )
    if isinstance(ins, WithExitInstr):
        return WithExitInstr(
            context_expr=rename_expr_ast(ins.context_expr, name_map),
            is_async=ins.is_async,
            with_id=ins.with_id,
            is_exceptional=ins.is_exceptional,
            location=ins.location,
            reads=tuple(v.renamed(suffix) for v in ins.reads),
            scope_id=ins.scope_id,
        )
    if isinstance(ins, ExceptMatchInstr):
        return ExceptMatchInstr(
            try_id=ins.try_id,
            exc_type=rename_expr_ast(ins.exc_type, name_map, rename_stores=False)
            if ins.exc_type is not None
            else None,
            alias_var=ins.alias_var.renamed(suffix) if ins.alias_var is not None else None,
            is_star=ins.is_star,
            location=ins.location,
            reads=tuple(v.renamed(suffix) for v in ins.reads),
            scope_id=ins.scope_id,
            walrus_defs=tuple(v.renamed(suffix) for v in ins.walrus_defs),
        )
    if isinstance(ins, ImportInstr):
        return ImportInstr(
            stmt=ins.stmt,
            bound_vars=tuple(v.renamed(suffix) for v in ins.bound_vars),
            location=ins.location,
            scope_id=ins.scope_id,
        )
    if isinstance(ins, FuncOrClassDefInstr):
        return FuncOrClassDefInstr(
            stmt=ins.stmt,
            target=ins.target.renamed(suffix),
            location=ins.location,
            scope_id=ins.scope_id,
        )
    if isinstance(ins, GhostTick):
        return GhostTick(
            cost_expr=ins.cost_expr,
            units=ins.units,
            location=ins.location,
            var_name=f"{ins.var_name}{suffix}",
            size_expr=rename_expr_ast(ins.size_expr, name_map, rename_stores=False)
            if ins.size_expr is not None
            else None,
            canonical_callee=ins.canonical_callee,
            is_conditional=ins.is_conditional,
            is_unknown=ins.is_unknown,
        )
    if isinstance(ins, GhostAlloc):
        return GhostAlloc(
            kind=ins.kind,
            base_bytes=ins.base_bytes,
            per_item_bytes=ins.per_item_bytes,
            count_expr=rename_expr_ast(ins.count_expr, name_map, rename_stores=False)
            if ins.count_expr is not None
            else None,
            location=ins.location,
            var_name=f"{ins.var_name}{suffix}",
            is_conditional=ins.is_conditional,
            is_unknown=ins.is_unknown,
        )
    if isinstance(ins, GhostTaint):
        return GhostTaint(
            target=name_map.get(ins.target, ins.target),
            sources=tuple(name_map.get(s, s) for s in ins.sources),
            location=ins.location,
            var_name=f"{ins.var_name}{suffix}",
            is_mutation=ins.is_mutation,
        )
    if isinstance(ins, ReturnInstr):
        return ReturnInstr(
            value=rename_expr_ast(ins.value, name_map) if ins.value is not None else None,
            location=ins.location,
            reads=tuple(v.renamed(suffix) for v in ins.reads),
            is_implicit=ins.is_implicit,
            scope_id=ins.scope_id,
            walrus_defs=tuple(v.renamed(suffix) for v in ins.walrus_defs),
        )
    if isinstance(ins, RaiseInstr):
        return RaiseInstr(
            exc=rename_expr_ast(ins.exc, name_map) if ins.exc is not None else None,
            cause=rename_expr_ast(ins.cause, name_map) if ins.cause is not None else None,
            location=ins.location,
            reads=tuple(v.renamed(suffix) for v in ins.reads),
            is_finally_reraise=ins.is_finally_reraise,
            scope_id=ins.scope_id,
            walrus_defs=tuple(v.renamed(suffix) for v in ins.walrus_defs),
        )
    if isinstance(ins, BranchInstr):
        return BranchInstr(
            cond=rename_expr_ast(ins.cond, name_map),
            true_bb=ins.true_bb,
            false_bb=ins.false_bb,
            location=ins.location,
            reads=tuple(v.renamed(suffix) for v in ins.reads),
            scope_id=ins.scope_id,
            walrus_defs=tuple(v.renamed(suffix) for v in ins.walrus_defs),
        )
    if isinstance(ins, MatchCaseInstr):
        return MatchCaseInstr(
            subject=rename_expr_ast(ins.subject, name_map),
            pattern=rename_pattern_ast(ins.pattern, name_map),
            guard=rename_expr_ast(ins.guard, name_map) if ins.guard is not None else None,
            bound_vars=tuple(v.renamed(suffix) for v in ins.bound_vars),
            true_bb=ins.true_bb,
            false_bb=ins.false_bb,
            location=ins.location,
            reads=tuple(v.renamed(suffix) for v in ins.reads),
            scope_id=ins.scope_id,
            walrus_defs=tuple(v.renamed(suffix) for v in ins.walrus_defs),
        )
    # TryPushInstr, TryPopInstr, ScopeDeclInstr, UnsupportedStmtInstr, JumpInstr
    return ins


@dataclass(frozen=True, slots=True)
class SSACFG:
    """Immutable SSA control-flow graph with explicit edges and ghost instrumentation."""

    function: ParsedFunction
    param_types: Mapping[str, StaticType]
    return_type: StaticType
    blocks: Mapping[int, BasicBlock]
    entry_id: int
    loops: tuple[LoopIR, ...]
    trys: tuple[TryIR, ...] = ()
    param_vars: Mapping[str, SSAVar] = field(default_factory=lambda: MappingProxyType({}))
    local_names: frozenset[str] = frozenset()
    rename_suffix: str = ""
    ghost_ticks_var: str = "__ticks"
    ghost_bytes_var: str = "__bytes_allocated"
    ghost_taint_var: str = "__taint_bits"

    def __post_init__(self) -> None:
        if not isinstance(self.param_types, MappingProxyType):
            object.__setattr__(self, "param_types", MappingProxyType(dict(self.param_types)))
        if not isinstance(self.blocks, MappingProxyType):
            object.__setattr__(self, "blocks", MappingProxyType(dict(self.blocks)))
        if not isinstance(self.param_vars, MappingProxyType):
            object.__setattr__(self, "param_vars", MappingProxyType(dict(self.param_vars)))

    def reachable_blocks(self, *, include_exceptions: bool = True) -> tuple[int, ...]:
        """Return reachable block IDs from ``entry_id`` in reverse postorder."""
        return tuple(bb.id for bb in self.rpo_blocks(include_exceptions=include_exceptions))

    def rpo_blocks(self, *, include_exceptions: bool = True) -> tuple[BasicBlock, ...]:
        """Return reachable basic blocks in iterative reverse postorder."""
        if self.entry_id not in self.blocks:
            return ()
        visited: set[int] = {self.entry_id}
        postorder: list[int] = []
        stack: list[tuple[int, int, tuple[int, ...]]] = []

        def _succs(bid: int) -> tuple[int, ...]:
            bb = self.blocks[bid]
            return bb.succs if include_exceptions else bb.normal_succs

        stack.append((self.entry_id, 0, _succs(self.entry_id)))
        while stack:
            bid, idx, succs = stack[-1]
            if idx < len(succs):
                stack[-1] = (bid, idx + 1, succs)
                nxt = succs[idx]
                if nxt in self.blocks and nxt not in visited:
                    visited.add(nxt)
                    stack.append((nxt, 0, _succs(nxt)))
            else:
                stack.pop()
                postorder.append(bid)
        postorder.reverse()
        return tuple(self.blocks[bid] for bid in postorder)

    def iter_instructions(
        self,
        *,
        reachable_only: bool = True,
        include_exceptions: bool = True,
    ) -> Iterator[tuple[BasicBlock, IRInstr]]:
        """Yield ``(block, instr)`` pairs in reverse postorder."""
        ordered = (
            self.rpo_blocks(include_exceptions=include_exceptions)
            if reachable_only
            else tuple(self.blocks[bid] for bid in sorted(self.blocks))
        )
        for bb in ordered:
            for ins in bb.instrs:
                yield (bb, ins)

    def all_ghost_ticks(self) -> list[GhostTick]:
        return [ins for _, ins in self.iter_instructions() if isinstance(ins, GhostTick)]

    def all_ghost_allocs(self) -> list[GhostAlloc]:
        return [ins for _, ins in self.iter_instructions() if isinstance(ins, GhostAlloc)]

    def all_ghost_taints(self) -> list[GhostTaint]:
        return [ins for _, ins in self.iter_instructions() if isinstance(ins, GhostTaint)]

    def unsupported_stmts(self) -> tuple[UnsupportedStmtInstr, ...]:
        return tuple(
            ins for _, ins in self.iter_instructions() if isinstance(ins, UnsupportedStmtInstr)
        )

    def loop_by_header(self, header_id: int) -> LoopIR | None:
        for loop in self.loops:
            if loop.header_id == header_id:
                return loop
        return None

    def loop_by_node_id(self, node_id: int) -> LoopIR | None:
        for loop in self.loops:
            if loop.node_id == node_id:
                return loop
        return None

    def try_by_id(self, try_id: int) -> TryIR | None:
        for tr in self.trys:
            if tr.try_id == try_id:
                return tr
        return None

    def clone_renamed(self, suffix: str) -> SSACFG:
        """Clone this CFG with every local/param SSA var, expression read, container,
        loop descriptor, and ghost variable consistently suffixed for self-composition.

        Globals, builtins, and imported module names are left untouched so cloned
        AST expressions remain valid for scope resolution and SMT encoding.
        """
        if not suffix:
            return self
        all_locals = set(self.local_names) | set(self.param_types) | set(self.param_vars)
        name_map = {n: f"{n}{suffix}" for n in all_locals}
        new_blocks: dict[int, BasicBlock] = {}
        for bid, bb in self.blocks.items():
            new_blocks[bid] = BasicBlock(
                id=bid,
                label=f"{bb.label}{suffix}",
                instrs=tuple(_rename_instr(ins, suffix, name_map) for ins in bb.instrs),
                preds=bb.preds,
                succs=bb.succs,
                edges=bb.edges,
            )
        new_loops = tuple(loop.renamed(name_map) for loop in self.loops)
        return SSACFG(
            function=self.function,
            param_types=MappingProxyType({f"{k}{suffix}": v for k, v in self.param_types.items()}),
            return_type=self.return_type,
            blocks=MappingProxyType(new_blocks),
            entry_id=self.entry_id,
            loops=new_loops,
            trys=self.trys,
            param_vars=MappingProxyType(
                {f"{k}{suffix}": v.renamed(suffix) for k, v in self.param_vars.items()}
            ),
            local_names=frozenset(name_map.values()),
            rename_suffix=f"{self.rename_suffix}{suffix}",
            ghost_ticks_var=f"{self.ghost_ticks_var}{suffix}",
            ghost_bytes_var=f"{self.ghost_bytes_var}{suffix}",
            ghost_taint_var=f"{self.ghost_taint_var}{suffix}",
        )
