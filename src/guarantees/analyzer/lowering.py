"""Stage 3 lowering: restricted Python AST -> SSA CFG + ghost resource instrumentation."""

from __future__ import annotations

import ast
from collections.abc import Callable, Mapping, Sequence, Set as AbstractSet
from dataclasses import dataclass, field
from types import MappingProxyType

from guarantees.analyzer.cost_model import (
    DEFAULT_MEMORY_MODEL,
    Arg0ResolutionStatus,
    ElemEqCostKind,
    MemoryModel,
    classify_elem_eq_cost,
    is_scalar_eq_type,
    list_search_max_pos_args,
    lookup_primitive_cost_spec,
    resolve_primitive_arg0,
)
from guarantees.analyzer.ir import (
    BYTES_T,
    STR_T,
    TERMINATOR_TYPES,
    AssertInstr,
    AssignInstr,
    AttrSetInstr,
    AugAssignInstr,
    BasicBlock,
    BoolType,
    BranchInstr,
    BytesType,
    CFGEdge,
    DeleteInstr,
    DictType,
    EdgeKind,
    ExceptMatchInstr,
    ExprInstr,
    FloatType,
    ForIterStepInstr,
    FrozenSetType,
    FuncOrClassDefInstr,
    GhostAlloc,
    GhostTaint,
    GhostTick,
    IRInstr,
    ImportInstr,
    IndexSetInstr,
    IntType,
    JumpInstr,
    ListType,
    LoopIR,
    MappingType,
    MatchCaseInstr,
    PhiInstr,
    RaiseInstr,
    ReturnInstr,
    SSACFG,
    SSAVar,
    ScopeDeclInstr,
    SequenceType,
    SetType,
    StaticType,
    StrType,
    TryIR,
    TryPopInstr,
    TryPushInstr,
    TupleType,
    UnknownType,
    UnpackAssignInstr,
    UnpackTarget,
    UnsupportedStmtInstr,
    WithEnterInstr,
    WithExitInstr,
    collect_free_reads,
    parse_type_annotation,
)
from guarantees.analyzer.parser import ParsedFunction, ParsedModule
from guarantees.analyzer.results import SourceLocation
from guarantees.analyzer.scope import collect_pattern_names

MUTATING_CONTAINER_METHODS: frozenset[str] = frozenset(
    {
        "append",
        "extend",
        "pop",
        "popitem",
        "insert",
        "remove",
        "clear",
        "sort",
        "reverse",
        "update",
        "setdefault",
        "add",
        "discard",
        "intersection_update",
        "difference_update",
        "symmetric_difference_update",
    }
)

_BUILTIN_CONTAINER_TYPE_NAMES: frozenset[str] = frozenset(
    {"list", "dict", "set", "frozenset", "tuple", "bytearray", "str", "bytes"}
)
_BUILTIN_CONTAINER_CANONICALS: frozenset[str] = frozenset(
    f"builtins.{t}" for t in _BUILTIN_CONTAINER_TYPE_NAMES
)
_BUILTIN_NON_INSTANCE_METHODS: frozenset[str] = frozenset({"fromkeys", "fromhex", "maketrans"})
_UNSIZED_ITERATOR_CALLS: frozenset[str] = frozenset(
    {
        "builtins.iter",
        "builtins.zip",
        "builtins.enumerate",
        "builtins.map",
        "builtins.filter",
        "builtins.reversed",
    }
)
_MAX_FINALLY_INLINE_DEPTH = 4
_TYPE_ALIAS_NODE: type[ast.AST] | None = getattr(ast, "TypeAlias", None)


def lower_to_ssa(
    fn: ParsedFunction,
    mod: ParsedModule,
    *,
    memory_model: MemoryModel = DEFAULT_MEMORY_MODEL,
) -> SSACFG:
    """Lower ``fn`` into an immutable :class:`SSACFG` with ghost tick/alloc/taint counters."""
    builder = _SSABuilder(fn, mod, memory_model)
    return builder.build()


def _root_name(node: ast.AST) -> str | None:
    cur = node
    while isinstance(cur, (ast.Subscript, ast.Attribute)):
        cur = cur.value
    return cur.id if isinstance(cur, ast.Name) else None


def _subscript_chain(node: ast.Subscript) -> tuple[str | None, tuple[ast.expr, ...]]:
    slices: list[ast.expr] = []
    cur: ast.AST = node
    while isinstance(cur, ast.Subscript):
        slices.append(cur.slice)
        cur = cur.value
    slices.reverse()
    return (_root_name(cur), tuple(slices))


def _add_modified_target(tgt: ast.AST, out: set[str], *, mutated_out: set[str] | None = None) -> None:
    """Recursively collect bound names and mutated container roots from ``tgt``."""
    if isinstance(tgt, ast.Name):
        out.add(tgt.id)
    elif isinstance(tgt, (ast.Subscript, ast.Attribute)):
        root = _root_name(tgt.value)
        if root is not None:
            out.add(root)
            if mutated_out is not None:
                mutated_out.add(root)
    elif isinstance(tgt, (ast.Tuple, ast.List)):
        for elt in tgt.elts:
            _add_modified_target(elt, out, mutated_out=mutated_out)
    elif isinstance(tgt, ast.Starred):
        _add_modified_target(tgt.value, out, mutated_out=mutated_out)


def is_unbound_container_call(
    call: ast.Call, mod: ParsedModule | None, scope_id: int | None
) -> bool:
    """Return True for unbound builtin container/sequence method calls (e.g. ``str.lower(s)``, ``builtins.list.append(xs, x)``).

    Resolves the receiver expression through :class:`ModuleScope` when available so
    shadowed local/parameter/global names (e.g. ``str = MyObj()``) are never
    misclassified as unbound builtin calls. Builtin classmethods and staticmethods
    (``fromkeys``, ``fromhex``, ``maketrans``) are excluded because their first
    argument is not an instance receiver.
    """
    if not isinstance(call.func, ast.Attribute):
        return False
    if call.func.attr in _BUILTIN_NON_INSTANCE_METHODS:
        return False
    val = call.func.value
    if (
        mod is not None
        and mod.scope is not None
        and scope_id is not None
        and scope_id in mod.scope.scopes
    ):
        if isinstance(val, ast.Name):
            vref = mod.scope.resolve_name(val.id, scope_id)
            return vref.kind == "builtin" and vref.canonical in _BUILTIN_CONTAINER_CANONICALS
        if (
            isinstance(val, ast.Attribute)
            and isinstance(val.value, ast.Name)
            and val.attr in _BUILTIN_CONTAINER_TYPE_NAMES
        ):
            mref = mod.scope.resolve_name(val.value.id, scope_id)
            return mref.kind == "import" and mref.canonical == "builtins"
        return False
    if isinstance(val, ast.Name) and val.id in _BUILTIN_CONTAINER_TYPE_NAMES:
        return True
    return (
        isinstance(val, ast.Attribute)
        and isinstance(val.value, ast.Name)
        and val.value.id == "builtins"
        and val.attr in _BUILTIN_CONTAINER_TYPE_NAMES
    )


def collect_walrus_targets(node: ast.AST) -> tuple[ast.NamedExpr, ...]:
    """Return ``ast.NamedExpr`` nodes executing in the enclosing scope in evaluation order.

    Descends into comprehensions (PEP 572 walrus targets bind in the enclosing
    function scope) and eager ``lambda`` default values, while skipping deferred
    ``lambda`` bodies and nested ``def``/``class`` statements.
    """
    found: list[ast.NamedExpr] = []

    def _visit(cur: ast.AST) -> None:
        if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            return
        if isinstance(cur, ast.Lambda):
            for d in cur.args.defaults:
                _visit(d)
            for d in cur.args.kw_defaults:
                if d is not None:
                    _visit(d)
            return
        if isinstance(cur, ast.NamedExpr):
            _visit(cur.value)
            found.append(cur)
            return
        for child in ast.iter_child_nodes(cur):
            _visit(child)

    _visit(node)
    return tuple(found)


def collect_modified_vars(
    stmts: Sequence[ast.stmt],
    *,
    alias_map: Mapping[str, AbstractSet[str]] | None = None,
    callee_mutates_arg: Callable[[ast.Call], AbstractSet[int] | None] | None = None,
    mod: ParsedModule | None = None,
    scope_id: int | None = None,
) -> frozenset[str]:
    """Collect every variable assigned, bound, deleted, or mutated inside ``stmts``.

    Recursively walks tuple/list/starred unpacking targets (including nested
    subscript/attribute targets), tracks ``Delete``, ``With``/``AsyncWith``,
    ``ExceptHandler``, ``Match``, ``Import``/``ImportFrom``, ``TypeAlias``,
    local ``def``/``class`` bindings, ``For``/``AsyncFor`` subscript/attr
    targets, bound and unbound container-mutating method calls, optional callee
    mutation summaries, and symmetric alias closure over ``alias_map`` plus
    intra-body direct assignments (``b = a; b[0] = v``).
    """
    modified: set[str] = set()
    mutated: set[str] = set()
    local_alias_edges: dict[str, set[str]] = {}

    def _link_alias(dst: str, src: str) -> None:
        if dst == src:
            return
        local_alias_edges.setdefault(dst, set()).add(src)
        local_alias_edges.setdefault(src, set()).add(dst)

    stack: list[ast.AST] = list(stmts)
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            modified.add(node.name)
            # Decorators, annotations, and defaults execute in the enclosing scope.
            stack.extend(node.decorator_list)
            stack.extend(node.args.defaults)
            stack.extend(d for d in node.args.kw_defaults if d is not None)
            if node.returns is not None:
                stack.append(node.returns)
            for a in (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs):
                if a.annotation is not None:
                    stack.append(a.annotation)
            continue
        if isinstance(node, ast.ClassDef):
            modified.add(node.name)
            stack.extend(node.decorator_list)
            stack.extend(node.bases)
            stack.extend(node.keywords)
            continue
        if isinstance(node, ast.Lambda):
            # Defaults execute eagerly; lambda body is deferred.
            stack.extend(node.args.defaults)
            stack.extend(d for d in node.args.kw_defaults if d is not None)
            continue

        if isinstance(node, ast.Assign):
            rhs_root = _root_name(node.value) if isinstance(node.value, (ast.Name, ast.Subscript, ast.Attribute)) else None
            for tgt in node.targets:
                _add_modified_target(tgt, modified, mutated_out=mutated)
                if isinstance(tgt, ast.Name) and rhs_root is not None:
                    _link_alias(tgt.id, rhs_root)
        elif isinstance(node, ast.AugAssign):
            _add_modified_target(node.target, modified, mutated_out=mutated)
            root = _root_name(node.target)
            if root is not None:
                mutated.add(root)
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            _add_modified_target(node.target, modified, mutated_out=mutated)
            if isinstance(node.target, ast.Name):
                rhs_root = _root_name(node.value)
                if rhs_root is not None:
                    _link_alias(node.target.id, rhs_root)
        elif isinstance(node, ast.NamedExpr):
            modified.add(node.target.id)
            rhs_root = _root_name(node.value)
            if rhs_root is not None:
                _link_alias(node.target.id, rhs_root)
        elif isinstance(node, (ast.For, ast.AsyncFor)):
            _add_modified_target(node.target, modified, mutated_out=mutated)
        elif isinstance(node, ast.Delete):
            for tgt in node.targets:
                _add_modified_target(tgt, modified, mutated_out=mutated)
                if isinstance(tgt, ast.Name):
                    mutated.add(tgt.id)
        elif isinstance(node, (ast.With, ast.AsyncWith)):
            for item in node.items:
                if item.optional_vars is not None:
                    _add_modified_target(item.optional_vars, modified, mutated_out=mutated)
                    if isinstance(item.optional_vars, ast.Name):
                        ctx_root = _root_name(item.context_expr)
                        if ctx_root is not None:
                            _link_alias(item.optional_vars.id, ctx_root)
        elif isinstance(node, ast.ExceptHandler):
            if node.name is not None:
                modified.add(node.name)
        elif isinstance(node, ast.Match):
            for case in node.cases:
                for pname, _ in collect_pattern_names(case.pattern):
                    modified.add(pname)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                if alias.name == "*":
                    continue
                bound = alias.asname or alias.name.split(".", 1)[0]
                modified.add(bound)
        elif _TYPE_ALIAS_NODE is not None and isinstance(node, _TYPE_ALIAS_NODE):
            if isinstance(node.name, ast.Name):
                modified.add(node.name.id)
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Attribute) and node.func.attr in MUTATING_CONTAINER_METHODS:
                if is_unbound_container_call(node, mod, scope_id):
                    if node.args:
                        arg_root = _root_name(node.args[0])
                        if arg_root is not None:
                            modified.add(arg_root)
                            mutated.add(arg_root)
                else:
                    root = _root_name(node.func.value)
                    if root is not None:
                        modified.add(root)
                        mutated.add(root)
            if callee_mutates_arg is not None:
                mut_idxs = callee_mutates_arg(node)
                if mut_idxs is None:
                    # Unknown/conservative callee: any passed root may be mutated.
                    for arg in node.args:
                        r = _root_name(arg.value if isinstance(arg, ast.Starred) else arg)
                        if r is not None:
                            modified.add(r)
                            mutated.add(r)
                    for kw in node.keywords:
                        r = _root_name(kw.value)
                        if r is not None:
                            modified.add(r)
                            mutated.add(r)
                else:
                    for idx in mut_idxs:
                        if 0 <= idx < len(node.args):
                            arg = node.args[idx]
                            r = _root_name(arg.value if isinstance(arg, ast.Starred) else arg)
                            if r is not None:
                                modified.add(r)
                                mutated.add(r)

        stack.extend(ast.iter_child_nodes(node))

    # Propagate container mutations across intra-body direct alias edges.
    if mutated and local_alias_edges:
        work = list(mutated)
        seen_mut = set(mutated)
        while work:
            cur = work.pop()
            for nbr in local_alias_edges.get(cur, ()):
                if nbr not in seen_mut:
                    seen_mut.add(nbr)
                    modified.add(nbr)
                    mutated.add(nbr)
                    work.append(nbr)

    # Close over caller-provided alias origins: if any mutated variable shares
    # an origin root with another live variable, mark that alias modified too.
    if alias_map and mutated:
        changed = True
        while changed:
            changed = False
            dirty_origins: set[str] = set()
            for m in mutated:
                dirty_origins.update(alias_map.get(m, ()))
                dirty_origins.add(m)
            for var, origins in alias_map.items():
                if var not in mutated and (origins & dirty_origins):
                    mutated.add(var)
                    modified.add(var)
                    changed = True

    return frozenset(modified)


# ---------------------------------------------------------------------------
# Mutable CFG builder structures
# ---------------------------------------------------------------------------


class _MutableBlock:
    __slots__ = ("id", "label", "instrs", "preds", "succs", "edges")

    def __init__(self, bid: int, label: str) -> None:
        self.id = bid
        self.label = label
        self.instrs: list[IRInstr] = []
        self.preds: list[int] = []
        self.succs: list[int] = []
        self.edges: list[CFGEdge] = []

    def is_terminated(self) -> bool:
        return bool(self.instrs) and isinstance(self.instrs[-1], TERMINATOR_TYPES)


@dataclass
class _LoopContext:
    hdr_bb: _MutableBlock
    exit_bb: _MutableBlock
    cleanup_depth: int
    continue_edges: list[tuple[int, dict[str, SSAVar]]] = field(default_factory=list)
    break_edges: list[tuple[int, dict[str, SSAVar]]] = field(default_factory=list)


@dataclass
class _WithCleanup:
    with_id: int
    item: ast.withitem
    is_async: bool
    location: SourceLocation


@dataclass
class _FinallyCleanup:
    try_id: int
    finalbody: list[ast.stmt]
    location: SourceLocation
    outer_handlers: tuple[_MutableBlock, ...]


_CleanupFrame = _WithCleanup | _FinallyCleanup


def _replace_ssa_var_in_instr(ins: IRInstr, old_to_new: Mapping[SSAVar, SSAVar]) -> IRInstr:
    """Remap ``SSAVar`` occurrences in ``reads`` / ``incoming`` / ``prev_var``."""
    if not old_to_new:
        return ins

    def _sub(v: SSAVar) -> SSAVar:
        return old_to_new.get(v, v)

    def _sub_tuple(vs: tuple[SSAVar, ...]) -> tuple[SSAVar, ...]:
        return tuple(_sub(v) for v in vs)

    if isinstance(ins, PhiInstr):
        return PhiInstr(
            target=ins.target,
            incoming=tuple((p, _sub(v)) for p, v in ins.incoming),
            location=ins.location,
            scope_id=ins.scope_id,
        )
    if isinstance(ins, AssignInstr):
        return AssignInstr(
            target=ins.target,
            expr=ins.expr,
            location=ins.location,
            reads=_sub_tuple(ins.reads),
            annotation=ins.annotation,
            is_ann_only=ins.is_ann_only,
            is_synthetic=ins.is_synthetic,
            scope_id=ins.scope_id,
            walrus_defs=ins.walrus_defs,
        )
    if isinstance(ins, UnpackAssignInstr):
        return UnpackAssignInstr(
            target=ins.target,
            expr=ins.expr,
            location=ins.location,
            reads=_sub_tuple(ins.reads),
            defined_vars=ins.defined_vars,
            mutated_roots=ins.mutated_roots,
            scope_id=ins.scope_id,
            walrus_defs=ins.walrus_defs,
        )
    if isinstance(ins, AugAssignInstr):
        return AugAssignInstr(
            target_ast=ins.target_ast,
            target_var=ins.target_var,
            target_root=ins.target_root,
            op=ins.op,
            value=ins.value,
            location=ins.location,
            prev_var=_sub(ins.prev_var) if ins.prev_var is not None else None,
            reads=_sub_tuple(ins.reads),
            scope_id=ins.scope_id,
            walrus_defs=ins.walrus_defs,
        )
    if isinstance(ins, IndexSetInstr):
        return IndexSetInstr(
            container=ins.container,
            target_ast=ins.target_ast,
            index_chain=ins.index_chain,
            value=ins.value,
            location=ins.location,
            reads=_sub_tuple(ins.reads),
            scope_id=ins.scope_id,
            walrus_defs=ins.walrus_defs,
        )
    if isinstance(ins, AttrSetInstr):
        return AttrSetInstr(
            obj_root=ins.obj_root,
            target_ast=ins.target_ast,
            attr=ins.attr,
            value=ins.value,
            location=ins.location,
            reads=_sub_tuple(ins.reads),
            scope_id=ins.scope_id,
            walrus_defs=ins.walrus_defs,
        )
    if isinstance(ins, DeleteInstr):
        return DeleteInstr(
            targets=ins.targets,
            deleted_names=ins.deleted_names,
            mutated_roots=ins.mutated_roots,
            location=ins.location,
            reads=_sub_tuple(ins.reads),
            scope_id=ins.scope_id,
            walrus_defs=ins.walrus_defs,
        )
    if isinstance(ins, ForIterStepInstr):
        return ForIterStepInstr(
            target=ins.target,
            iter_expr=ins.iter_expr,
            is_async=ins.is_async,
            loop_node_id=ins.loop_node_id,
            location=ins.location,
            reads=_sub_tuple(ins.reads),
            defined_vars=ins.defined_vars,
            mutated_roots=ins.mutated_roots,
            scope_id=ins.scope_id,
            walrus_defs=ins.walrus_defs,
        )
    if isinstance(ins, ExprInstr):
        return ExprInstr(
            ins.expr, ins.location, _sub_tuple(ins.reads), ins.scope_id, ins.walrus_defs
        )
    if isinstance(ins, AssertInstr):
        return AssertInstr(
            ins.test, ins.msg, ins.location, _sub_tuple(ins.reads), ins.scope_id, ins.walrus_defs
        )
    if isinstance(ins, WithEnterInstr):
        return WithEnterInstr(
            ins.context_expr,
            ins.optional_var,
            ins.is_async,
            ins.with_id,
            ins.location,
            _sub_tuple(ins.reads),
            ins.defined_vars,
            ins.mutated_roots,
            ins.scope_id,
            ins.walrus_defs,
        )
    if isinstance(ins, WithExitInstr):
        return WithExitInstr(
            ins.context_expr,
            ins.is_async,
            ins.with_id,
            ins.is_exceptional,
            ins.location,
            _sub_tuple(ins.reads),
            ins.scope_id,
        )
    if isinstance(ins, ExceptMatchInstr):
        return ExceptMatchInstr(
            ins.try_id,
            ins.exc_type,
            ins.alias_var,
            ins.is_star,
            ins.location,
            _sub_tuple(ins.reads),
            ins.scope_id,
            ins.walrus_defs,
        )
    if isinstance(ins, ReturnInstr):
        return ReturnInstr(
            ins.value,
            ins.location,
            _sub_tuple(ins.reads),
            ins.is_implicit,
            ins.scope_id,
            ins.walrus_defs,
        )
    if isinstance(ins, RaiseInstr):
        return RaiseInstr(
            ins.exc,
            ins.location,
            ins.cause,
            _sub_tuple(ins.reads),
            ins.is_finally_reraise,
            ins.scope_id,
            ins.walrus_defs,
        )
    if isinstance(ins, BranchInstr):
        return BranchInstr(
            ins.cond,
            ins.true_bb,
            ins.false_bb,
            ins.location,
            _sub_tuple(ins.reads),
            ins.scope_id,
            ins.walrus_defs,
        )
    if isinstance(ins, MatchCaseInstr):
        return MatchCaseInstr(
            ins.subject,
            ins.pattern,
            ins.guard,
            ins.bound_vars,
            ins.true_bb,
            ins.false_bb,
            ins.location,
            _sub_tuple(ins.reads),
            ins.scope_id,
            ins.walrus_defs,
        )
    return ins


def _is_const_neg_one(node: ast.expr) -> bool:
    return (
        isinstance(node, ast.UnaryOp)
        and isinstance(node.op, ast.USub)
        and isinstance(node.operand, ast.Constant)
        and type(node.operand.value) is int
        and node.operand.value == 1
    ) or (isinstance(node, ast.Constant) and type(node.value) is int and node.value == -1)


def _is_unsized_expr(node: ast.expr, canonical_call: str | None) -> bool:
    if isinstance(node, ast.GeneratorExp):
        return True
    if canonical_call in _UNSIZED_ITERATOR_CALLS:
        return True
    return False


def _collect_used_names(fn_node: ast.AST) -> set[str]:
    """Collect all user-referenced and bound identifiers inside ``fn_node``."""
    used: set[str] = set()
    for node in ast.walk(fn_node):
        if isinstance(node, ast.Name):
            used.add(node.id)
        elif isinstance(node, ast.arg):
            used.add(node.arg)
        elif isinstance(node, ast.ExceptHandler):
            if node.name is not None:
                used.add(node.name)
        elif isinstance(node, (ast.MatchAs, ast.MatchStar)):
            if node.name is not None:
                used.add(node.name)
        elif isinstance(node, ast.MatchMapping):
            if node.rest is not None:
                used.add(node.rest)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            used.add(node.name)
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            used.update(node.names)
        elif isinstance(node, ast.alias):
            bound = node.asname or node.name.split(".", 1)[0]
            if bound and bound != "*":
                used.add(bound)
        elif _TYPE_ALIAS_NODE is not None and isinstance(node, _TYPE_ALIAS_NODE):
            alias_name = getattr(node, "name", None)
            if isinstance(alias_name, ast.Name):
                used.add(alias_name.id)
    return used


class _SSABuilder:
    def __init__(self, fn: ParsedFunction, mod: ParsedModule, mem: MemoryModel) -> None:
        self.fn = fn
        self.mod = mod
        self.mem = mem
        self._fn_scope_id = id(fn.node)
        self._next_bb = 0
        self._next_with_id = 0
        self._next_try_id = 0
        self._next_temp = 0
        self._versions: dict[str, int] = {}
        self._blocks: dict[int, _MutableBlock] = {}
        self._loops: list[LoopIR] = []
        self._trys: list[TryIR] = []
        self._used_names: set[str] = _collect_used_names(fn.node)
        self._local_names: set[str] = set()
        self._cleanups: list[_CleanupFrame] = []
        self._active_handlers: list[tuple[_MutableBlock, ...]] = []
        self._finally_inline_depth = 0
        self.param_types: dict[str, StaticType] = {}
        ann_scope = mod.scope
        ann_scope_id: int | None = None
        if ann_scope is not None:
            fscope = ann_scope.scopes.get(self._fn_scope_id)
            ann_scope_id = (
                fscope.parent_id
                if fscope is not None and fscope.parent_id is not None
                else ann_scope.module_scope_id
            )
        args = fn.node.args
        for arg in (*args.posonlyargs, *args.args, *args.kwonlyargs):
            self.param_types[arg.arg] = parse_type_annotation(
                arg.annotation, scope=ann_scope, scope_id=ann_scope_id
            )
            self._local_names.add(arg.arg)
        if args.vararg is not None:
            self.param_types[args.vararg.arg] = parse_type_annotation(
                args.vararg.annotation, scope=ann_scope, scope_id=ann_scope_id
            )
            self._local_names.add(args.vararg.arg)
        if args.kwarg is not None:
            self.param_types[args.kwarg.arg] = parse_type_annotation(
                args.kwarg.annotation, scope=ann_scope, scope_id=ann_scope_id
            )
            self._local_names.add(args.kwarg.arg)
        self.return_type = parse_type_annotation(
            fn.node.returns, scope=ann_scope, scope_id=ann_scope_id
        )

    def _loc(self, node: ast.AST) -> SourceLocation:
        return SourceLocation.from_node(self.fn.filename, node)

    def _new_block(self, label: str, *, wire_handlers: bool = True) -> _MutableBlock:
        bb = _MutableBlock(self._next_bb, label)
        self._next_bb += 1
        self._blocks[bb.id] = bb
        if wire_handlers and self._active_handlers:
            for hbb in self._active_handlers[-1]:
                self._connect(bb, hbb, EdgeKind.EXCEPTION)
        return bb

    def _fresh_var(self, name: str, typ: StaticType | None = None) -> SSAVar:
        ver = self._versions.get(name, 0)
        self._versions[name] = ver + 1
        self._local_names.add(name)
        return SSAVar(
            name=name,
            version=ver,
            typ=typ if typ is not None else self.param_types.get(name, UnknownType()),
        )

    def _fresh_temp_name(self, prefix: str) -> str:
        while True:
            name = f"__{prefix}_{self._next_temp}"
            self._next_temp += 1
            if name not in self._used_names:
                self._used_names.add(name)
                self._local_names.add(name)
                return name

    def _connect(
        self,
        src: _MutableBlock,
        dst: _MutableBlock,
        kind: EdgeKind = EdgeKind.NORMAL,
    ) -> None:
        if dst.id not in src.succs:
            src.succs.append(dst.id)
        if src.id not in dst.preds:
            dst.preds.append(src.id)
        edge = CFGEdge(src=src.id, dst=dst.id, kind=kind)
        if edge not in src.edges:
            src.edges.append(edge)

    def _reads_for(self, *nodes: ast.AST | None, env: Mapping[str, SSAVar]) -> tuple[SSAVar, ...]:
        out: list[SSAVar] = []
        seen: set[str] = set()
        for node in nodes:
            if node is None:
                continue
            for name in collect_free_reads(node):
                if name not in seen and name in env:
                    seen.add(name)
                    out.append(env[name])
        return tuple(out)

    def _define_walrus_vars(
        self,
        *nodes: ast.AST | None,
        env: dict[str, SSAVar],
        existing: Mapping[str, SSAVar] | None = None,
    ) -> tuple[SSAVar, ...]:
        """Allocate SSA definitions for every ``ast.NamedExpr`` target in ``nodes`` and update ``env``."""
        defs: dict[str, SSAVar] = {}
        order: list[str] = []
        for node in nodes:
            if node is None:
                continue
            for ne in collect_walrus_targets(node):
                name = ne.target.id
                if name in defs:
                    continue
                if existing is not None and name in existing:
                    sv = existing[name]
                else:
                    sv = self._fresh_var(name, self._infer_expr_type(ne.value, env))
                env[name] = sv
                defs[name] = sv
                order.append(name)
        return tuple(defs[n] for n in order)

    def _infer_expr_type(self, expr: ast.expr, env: Mapping[str, SSAVar]) -> StaticType:
        if isinstance(expr, ast.NamedExpr):
            return self._infer_expr_type(expr.value, env)
        if isinstance(expr, ast.Name):
            sv = env.get(expr.id)
            if sv is not None and not isinstance(sv.typ, UnknownType):
                return sv.typ
            if expr.id in self.param_types:
                return self.param_types[expr.id]
            return UnknownType()
        if isinstance(expr, ast.Constant):
            if isinstance(expr.value, str):
                return STR_T
            if isinstance(expr.value, bytes):
                return BYTES_T
            return UnknownType()
        if isinstance(expr, (ast.List, ast.ListComp)):
            return ListType(UnknownType())
        if isinstance(expr, ast.Tuple):
            return TupleType((), homogeneous=False)
        if isinstance(expr, (ast.Set, ast.SetComp)):
            return SetType(UnknownType())
        if isinstance(expr, (ast.Dict, ast.DictComp)):
            return DictType(UnknownType(), UnknownType())
        if isinstance(expr, ast.JoinedStr):
            return STR_T
        if isinstance(expr, ast.Call) and self.mod.scope is not None:
            ref = self.mod.scope.resolve_call(expr.func, self._fn_scope_id)
            if ref.canonical == "builtins.set":
                return SetType(UnknownType())
            if ref.canonical == "builtins.frozenset":
                return FrozenSetType(UnknownType())
            if ref.canonical == "builtins.dict":
                return DictType(UnknownType(), UnknownType())
            if ref.canonical == "builtins.list":
                return ListType(UnknownType())
            if ref.canonical == "builtins.tuple":
                return TupleType((), homogeneous=False)
            if ref.canonical == "builtins.str":
                return STR_T
            if ref.canonical == "builtins.bytes":
                return BYTES_T
        return UnknownType()

    def _emit_len_count(self, src_arg: ast.expr | None, scope_id: int) -> tuple[ast.expr | None, bool]:
        if src_arg is None:
            return (ast.Constant(value=0), False)
        canon: str | None = None
        if isinstance(src_arg, ast.Call) and self.mod.scope is not None:
            canon = self.mod.scope.resolve_call(src_arg.func, scope_id).canonical
        if _is_unsized_expr(src_arg, canon):
            return (None, True)
        return (
            ast.Call(func=ast.Name(id="len", ctx=ast.Load()), args=[src_arg], keywords=[]),
            False,
        )

    def _emit_expr_ghosts(
        self,
        expr: ast.expr,
        bb: _MutableBlock,
        env: Mapping[str, SSAVar],
        *,
        scope_id: int | None = None,
    ) -> None:
        """Emit ghost ``__ticks`` and ``__bytes_allocated`` honoring lazy evaluation."""
        sid = self._fn_scope_id if scope_id is None else scope_id
        bb.instrs.append(GhostTick(cost_expr="1", units=1, location=self._loc(expr)))
        self._walk_expr_ghosts(expr, bb, env, sid, conditional=False)

    def _walk_expr_ghosts(
        self,
        node: ast.AST,
        bb: _MutableBlock,
        env: Mapping[str, SSAVar],
        scope_id: int,
        *,
        conditional: bool,
    ) -> None:
        if isinstance(node, ast.Lambda):
            # Defaults evaluate eagerly; lambda body executes only when invoked.
            for d in node.args.defaults:
                self._walk_expr_ghosts(d, bb, env, scope_id, conditional=conditional)
            for d in node.args.kw_defaults:
                if d is not None:
                    self._walk_expr_ghosts(d, bb, env, scope_id, conditional=conditional)
            return

        if isinstance(node, ast.IfExp):
            self._walk_expr_ghosts(node.test, bb, env, scope_id, conditional=conditional)
            self._walk_expr_ghosts(node.body, bb, env, scope_id, conditional=True)
            self._walk_expr_ghosts(node.orelse, bb, env, scope_id, conditional=True)
            return

        if isinstance(node, ast.BoolOp):
            for idx, val in enumerate(node.values):
                self._walk_expr_ghosts(val, bb, env, scope_id, conditional=(conditional or idx > 0))
            return

        if isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp)):
            child_scope = id(node)
            for idx, gen in enumerate(node.generators):
                self._walk_expr_ghosts(
                    gen.iter,
                    bb,
                    env,
                    scope_id if idx == 0 else child_scope,
                    conditional=(conditional or idx > 0),
                )
                for cond in gen.ifs:
                    self._walk_expr_ghosts(cond, bb, env, child_scope, conditional=True)
            if isinstance(node, ast.DictComp):
                self._walk_expr_ghosts(node.key, bb, env, child_scope, conditional=True)
                self._walk_expr_ghosts(node.value, bb, env, child_scope, conditional=True)
            else:
                self._walk_expr_ghosts(node.elt, bb, env, child_scope, conditional=True)

            if len(node.generators) == 1:
                cnt, is_unk = self._emit_len_count(node.generators[0].iter, scope_id)
                size_expr: ast.expr | None = node.generators[0].iter
            else:
                cnt, is_unk = (None, True)
                size_expr = None
            bb.instrs.append(
                GhostTick(
                    cost_expr="n" if not is_unk else "unknown",
                    units=1,
                    location=self._loc(node),
                    size_expr=size_expr,
                    is_conditional=conditional,
                    is_unknown=is_unk,
                )
            )
            if isinstance(node, ast.ListComp):
                bb.instrs.append(
                    GhostAlloc(
                        kind="list_comp",
                        base_bytes=self.mem.list_header_bytes,
                        per_item_bytes=self.mem.list_append_slot_bytes,
                        count_expr=cnt,
                        location=self._loc(node),
                        is_conditional=conditional,
                        is_unknown=is_unk,
                    )
                )
            elif isinstance(node, ast.SetComp):
                bb.instrs.append(
                    GhostAlloc(
                        kind="set_comp",
                        base_bytes=self.mem.set_header_bytes,
                        per_item_bytes=self.mem.set_entry_bytes,
                        count_expr=cnt,
                        location=self._loc(node),
                        is_conditional=conditional,
                        is_unknown=is_unk,
                    )
                )
            else:
                bb.instrs.append(
                    GhostAlloc(
                        kind="dict_comp",
                        base_bytes=self.mem.dict_header_bytes,
                        per_item_bytes=self.mem.dict_entry_bytes,
                        count_expr=cnt,
                        location=self._loc(node),
                        is_conditional=conditional,
                        is_unknown=is_unk,
                    )
                )
            return

        if isinstance(node, ast.GeneratorExp):
            # Only the first generator iterable is evaluated eagerly on creation.
            if node.generators:
                self._walk_expr_ghosts(
                    node.generators[0].iter, bb, env, scope_id, conditional=conditional
                )
            bb.instrs.append(
                GhostAlloc(
                    kind="genexpr",
                    base_bytes=self.mem.base_frame_bytes,
                    per_item_bytes=0,
                    count_expr=ast.Constant(value=0),
                    location=self._loc(node),
                    is_conditional=conditional,
                )
            )
            return

        if isinstance(node, ast.List):
            has_starred = any(isinstance(e, ast.Starred) for e in node.elts)
            bb.instrs.append(
                GhostAlloc(
                    kind="list",
                    base_bytes=self.mem.list_header_bytes,
                    per_item_bytes=self.mem.list_slot_bytes,
                    count_expr=None if has_starred else ast.Constant(value=len(node.elts)),
                    location=self._loc(node),
                    is_conditional=conditional,
                    is_unknown=has_starred,
                )
            )
        elif isinstance(node, ast.Tuple):
            has_starred = any(isinstance(e, ast.Starred) for e in node.elts)
            bb.instrs.append(
                GhostAlloc(
                    kind="tuple",
                    base_bytes=self.mem.tuple_header_bytes,
                    per_item_bytes=self.mem.tuple_slot_bytes,
                    count_expr=None if has_starred else ast.Constant(value=len(node.elts)),
                    location=self._loc(node),
                    is_conditional=conditional,
                    is_unknown=has_starred,
                )
            )
        elif isinstance(node, ast.Dict):
            has_unpack = any(k is None for k in node.keys)
            n_entries = len(node.keys)
            base = self.mem.dict_empty_bytes if (n_entries == 0 and not has_unpack) else self.mem.dict_header_bytes
            bb.instrs.append(
                GhostAlloc(
                    kind="dict",
                    base_bytes=base,
                    per_item_bytes=self.mem.dict_entry_bytes,
                    count_expr=None if has_unpack else ast.Constant(value=n_entries),
                    location=self._loc(node),
                    is_conditional=conditional,
                    is_unknown=has_unpack,
                )
            )
        elif isinstance(node, ast.Set):
            has_starred = any(isinstance(e, ast.Starred) for e in node.elts)
            bb.instrs.append(
                GhostAlloc(
                    kind="set",
                    base_bytes=self.mem.set_header_bytes,
                    per_item_bytes=self.mem.set_entry_bytes,
                    count_expr=None if has_starred else ast.Constant(value=len(node.elts)),
                    location=self._loc(node),
                    is_conditional=conditional,
                    is_unknown=has_starred,
                )
            )
        elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
            lt = self._infer_expr_type(node.left, env)
            rt = self._infer_expr_type(node.right, env)
            seq_t: StaticType | None = None
            rep_expr: ast.expr | None = None
            if isinstance(lt, (ListType, TupleType, StrType, BytesType)):
                seq_t, rep_expr = lt, node.right
            elif isinstance(rt, (ListType, TupleType, StrType, BytesType)):
                seq_t, rep_expr = rt, node.left
            if seq_t is not None:
                kind, base_b, item_b = self._seq_alloc_params(seq_t, suffix="repeat")
                bb.instrs.append(
                    GhostTick(
                        cost_expr="n",
                        units=1,
                        location=self._loc(node),
                        size_expr=rep_expr,
                        is_conditional=conditional,
                    )
                )
                bb.instrs.append(
                    GhostAlloc(
                        kind=kind,
                        base_bytes=base_b,
                        per_item_bytes=item_b,
                        count_expr=rep_expr,
                        location=self._loc(node),
                        is_conditional=conditional,
                    )
                )
        elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            lt = self._infer_expr_type(node.left, env)
            rt = self._infer_expr_type(node.right, env)
            seq_t = lt if isinstance(lt, (ListType, TupleType, StrType, BytesType)) else (
                rt if isinstance(rt, (ListType, TupleType, StrType, BytesType)) else None
            )
            if seq_t is not None:
                kind, base_b, item_b = self._seq_alloc_params(seq_t, suffix="concat")
                sum_len = ast.BinOp(
                    left=ast.Call(func=ast.Name(id="len", ctx=ast.Load()), args=[node.left], keywords=[]),
                    op=ast.Add(),
                    right=ast.Call(func=ast.Name(id="len", ctx=ast.Load()), args=[node.right], keywords=[]),
                )
                bb.instrs.append(
                    GhostTick(
                        cost_expr="n",
                        units=1,
                        location=self._loc(node),
                        size_expr=sum_len,
                        is_conditional=conditional,
                    )
                )
                bb.instrs.append(
                    GhostAlloc(
                        kind=kind,
                        base_bytes=base_b,
                        per_item_bytes=item_b,
                        count_expr=sum_len,
                        location=self._loc(node),
                        is_conditional=conditional,
                    )
                )
        elif isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Slice):
            seq_t = self._infer_expr_type(node.value, env)
            _, base_b, item_b = self._seq_alloc_params(seq_t, suffix="slice")
            cnt, is_unk = self._emit_len_count(node.value, scope_id)
            bb.instrs.append(
                GhostTick(
                    cost_expr="n",
                    units=1,
                    location=self._loc(node),
                    size_expr=node.value,
                    is_conditional=conditional,
                )
            )
            bb.instrs.append(
                GhostAlloc(
                    kind="slice",
                    base_bytes=base_b,
                    per_item_bytes=item_b,
                    count_expr=cnt,
                    location=self._loc(node),
                    is_conditional=conditional,
                    is_unknown=is_unk,
                )
            )
        elif isinstance(node, ast.Compare):
            for idx, (op, comp) in enumerate(zip(node.ops, node.comparators)):
                if isinstance(op, (ast.In, ast.NotIn)):
                    left_expr = node.left if idx == 0 else node.comparators[idx - 1]
                    ct = self._infer_expr_type(comp, env)
                    if isinstance(ct, (SetType, FrozenSetType, DictType, MappingType)):
                        bb.instrs.append(
                            GhostTick(
                                cost_expr="1",
                                units=1,
                                location=self._loc(node),
                                is_conditional=conditional,
                            )
                        )
                    elif isinstance(comp, ast.Constant) and isinstance(comp.value, (str, bytes)):
                        bb.instrs.append(
                            GhostTick(
                                cost_expr="1",
                                units=1,
                                location=self._loc(node),
                                is_conditional=conditional,
                            )
                        )
                    else:
                        is_sub = isinstance(ct, (StrType, BytesType))
                        eq_kind = self._classify_elem_eq_cost(
                            comp, left_expr, env, scope_id, is_substring=is_sub
                        )
                        is_unsized_sub = (
                            eq_kind is ElemEqCostKind.LINEAR_ARG0
                            and isinstance(left_expr, ast.Subscript)
                            and not isinstance(left_expr.slice, ast.Slice)
                        )
                        if eq_kind is ElemEqCostKind.CONST:
                            tick_cost, tick_sz, tick_unk = "n", comp, False
                        elif eq_kind is ElemEqCostKind.LINEAR_ARG0 and not is_unsized_sub:
                            tick_cost, tick_sz, tick_unk = "n^2", comp, False
                        else:
                            tick_cost, tick_sz, tick_unk = "unknown", None, True
                        bb.instrs.append(
                            GhostTick(
                                cost_expr=tick_cost,
                                units=1,
                                location=self._loc(node),
                                size_expr=tick_sz,
                                is_conditional=conditional,
                                is_unknown=tick_unk,
                            )
                        )
        elif isinstance(node, ast.Call) and self.mod.scope is not None:
            self._emit_call_ghosts(node, bb, env, scope_id, conditional=conditional)

        for child in ast.iter_child_nodes(node):
            self._walk_expr_ghosts(child, bb, env, scope_id, conditional=conditional)

    def _seq_alloc_params(self, typ: StaticType, *, suffix: str) -> tuple[str, int, int]:
        if isinstance(typ, StrType):
            return (f"str_{suffix}", self.mem.str_header_bytes, self.mem.str_char_bytes)
        if isinstance(typ, BytesType):
            return (f"bytes_{suffix}", self.mem.bytes_header_bytes, 1)
        if isinstance(typ, TupleType):
            return (f"tuple_{suffix}", self.mem.tuple_header_bytes, self.mem.tuple_slot_bytes)
        return (f"list_{suffix}", self.mem.list_header_bytes, self.mem.list_slot_bytes)

    def _is_provably_numeric_sum_call(
        self, node: ast.Call, env: Mapping[str, SSAVar], scope_id: int
    ) -> bool:
        if any(isinstance(a, ast.Starred) for a in node.args) or any(
            kw.arg is None or kw.arg != "start" for kw in node.keywords
        ):
            return False
        if not node.args or len(node.args) > 2:
            return False
        start_kws = [kw.value for kw in node.keywords if kw.arg == "start"]
        if len(start_kws) > 1 or (len(node.args) == 2 and start_kws):
            return False
        modified_vars = collect_modified_vars(
            self.fn.node.body, mod=self.mod, scope_id=self._fn_scope_id
        )
        start_expr = node.args[1] if len(node.args) == 2 else (start_kws[0] if start_kws else None)
        if start_expr is not None and not self._expr_is_numeric(
            start_expr, env, {}, scope_id, modified_vars
        ):
            return False
        return self._iter_has_numeric_elems(node.args[0], env, {}, scope_id, modified_vars)

    def _classify_elem_eq_cost(
        self,
        recv_expr: ast.expr,
        item_expr: ast.expr,
        env: Mapping[str, SSAVar],
        scope_id: int,
        *,
        is_substring: bool = False,
    ) -> ElemEqCostKind:
        modified_vars = collect_modified_vars(
            self.fn.node.body, mod=self.mod, scope_id=self._fn_scope_id
        )

        def _is_scalar(e: ast.expr, sid: int) -> bool:
            if isinstance(e, ast.Name):
                if e.id in modified_vars:
                    return False
                sv = env.get(e.id)
                return sv is not None and is_scalar_eq_type(sv.typ)
            return self._expr_is_numeric(e, env, {}, sid, modified_vars)

        def _is_char_seq(e: ast.expr, _sid: int) -> bool:
            if isinstance(e, ast.Name):
                if e.id in modified_vars:
                    return False
                sv = env.get(e.id)
                return sv is not None and isinstance(sv.typ, (StrType, BytesType))
            return isinstance(self._infer_expr_type(e, env), (StrType, BytesType))

        return classify_elem_eq_cost(
            recv_expr,
            item_expr,
            is_substring=is_substring,
            fn_scope_id=id(self.fn.node),
            cur_scope_id=scope_id,
            mod_scope=self.mod.scope,
            param_types=self.param_types,
            modified_vars=modified_vars,
            expr_is_scalar=_is_scalar,
            expr_is_int=lambda e, _sid: isinstance(self._infer_expr_type(e, env), IntType),
            expr_is_char_seq=_is_char_seq,
        )

    def _expr_is_numeric(
        self,
        expr: ast.expr,
        env: Mapping[str, SSAVar],
        bound_num: Mapping[str, bool],
        scope_id: int,
        modified_vars: AbstractSet[str],
        depth: int = 0,
    ) -> bool:
        if depth > 6:
            return False
        if isinstance(expr, ast.Constant):
            return isinstance(expr.value, (int, float, bool))
        if isinstance(expr, ast.Name):
            if expr.id in bound_num:
                return bound_num[expr.id]
            sv = env.get(expr.id)
            if sv is not None and isinstance(sv.typ, (IntType, FloatType, BoolType)):
                return expr.id not in modified_vars
            if expr.id not in modified_vars and expr.id in self.param_types:
                return isinstance(self.param_types[expr.id], (IntType, FloatType, BoolType))
            return False
        if isinstance(expr, ast.UnaryOp):
            if isinstance(expr.op, ast.Not):
                return True
            return self._expr_is_numeric(
                expr.operand, env, bound_num, scope_id, modified_vars, depth + 1
            )
        if isinstance(expr, ast.BinOp):
            return self._expr_is_numeric(
                expr.left, env, bound_num, scope_id, modified_vars, depth + 1
            ) and self._expr_is_numeric(
                expr.right, env, bound_num, scope_id, modified_vars, depth + 1
            )
        if isinstance(expr, ast.IfExp):
            return self._expr_is_numeric(
                expr.body, env, bound_num, scope_id, modified_vars, depth + 1
            ) and self._expr_is_numeric(
                expr.orelse, env, bound_num, scope_id, modified_vars, depth + 1
            )
        if isinstance(expr, ast.Compare):
            return True
        if isinstance(expr, ast.Call) and self.mod.scope is not None:
            ref = self.mod.scope.resolve_call(expr.func, scope_id)
            if not ref.is_shadowed_builtin and ref.canonical in (
                "builtins.len",
                "builtins.int",
                "builtins.float",
                "builtins.bool",
                "builtins.abs",
                "builtins.round",
                "builtins.ord",
            ):
                return True
        return False

    def _iter_has_numeric_elems(
        self,
        it_expr: ast.expr,
        env: Mapping[str, SSAVar],
        bound_num: Mapping[str, bool],
        scope_id: int,
        modified_vars: AbstractSet[str],
        depth: int = 0,
    ) -> bool:
        if depth > 6:
            return False
        if isinstance(it_expr, ast.Constant) and isinstance(it_expr.value, bytes):
            return True
        if (
            isinstance(it_expr, ast.Name)
            and it_expr.id not in bound_num
            and it_expr.id not in modified_vars
        ):
            pt = self.param_types.get(it_expr.id)
            if isinstance(pt, BytesType):
                return True
            if isinstance(pt, (ListType, SequenceType, SetType, FrozenSetType)):
                return isinstance(pt.elem, (IntType, FloatType, BoolType))
            if isinstance(pt, (DictType, MappingType)):
                return isinstance(pt.key, (IntType, FloatType, BoolType))
            if isinstance(pt, TupleType):
                return all(isinstance(e, (IntType, FloatType, BoolType)) for e in pt.elems)
            return False
        if isinstance(it_expr, ast.Subscript) and isinstance(it_expr.slice, ast.Slice):
            return self._iter_has_numeric_elems(
                it_expr.value, env, bound_num, scope_id, modified_vars, depth + 1
            )
        if isinstance(it_expr, (ast.List, ast.Tuple, ast.Set)):
            return all(
                not isinstance(e, ast.Starred)
                and self._expr_is_numeric(e, env, bound_num, scope_id, modified_vars, depth + 1)
                for e in it_expr.elts
            )
        if isinstance(it_expr, (ast.ListComp, ast.SetComp, ast.GeneratorExp)):
            inner_num = dict(bound_num)
            comp_sid = (
                id(it_expr)
                if (self.mod.scope is not None and id(it_expr) in self.mod.scope.scopes)
                else scope_id
            )
            for gi, gen in enumerate(it_expr.generators):
                iter_sid = scope_id if gi == 0 else comp_sid
                elem_is_num = self._iter_has_numeric_elems(
                    gen.iter, env, inner_num, iter_sid, modified_vars, depth + 1
                )
                for tgt in ast.walk(gen.target):
                    if isinstance(tgt, ast.Name):
                        inner_num[tgt.id] = False
                if isinstance(gen.target, ast.Name):
                    inner_num[gen.target.id] = elem_is_num
            return self._expr_is_numeric(
                it_expr.elt, env, inner_num, comp_sid, modified_vars, depth + 1
            )
        if isinstance(it_expr, ast.Call) and self.mod.scope is not None:
            ref = self.mod.scope.resolve_call(it_expr.func, scope_id)
            if ref.is_shadowed_builtin:
                return False
            if ref.canonical == "builtins.range":
                return True
            if (
                ref.canonical
                in (
                    "builtins.reversed",
                    "builtins.sorted",
                    "builtins.iter",
                    "builtins.list",
                    "builtins.tuple",
                    "builtins.set",
                    "builtins.frozenset",
                )
                and len(it_expr.args) == 1
                and not isinstance(it_expr.args[0], ast.Starred)
                and not any(kw.arg is None or kw.arg == "key" for kw in it_expr.keywords)
            ):
                return self._iter_has_numeric_elems(
                    it_expr.args[0], env, bound_num, scope_id, modified_vars, depth + 1
                )
        return False

    def _emit_call_ghosts(
        self,
        node: ast.Call,
        bb: _MutableBlock,
        env: Mapping[str, SSAVar],
        scope_id: int,
        *,
        conditional: bool,
    ) -> None:
        assert self.mod.scope is not None
        ref = self.mod.scope.resolve_call(node.func, scope_id)
        canon = ref.canonical
        if not canon:
            return
        spec = lookup_primitive_cost_spec(canon)
        loc = self._loc(node)
        is_unbound = is_unbound_container_call(node, self.mod, scope_id)
        recv = (
            (node.args[0] if node.args else None)
            if is_unbound
            else (node.func.value if isinstance(node.func, ast.Attribute) else None)
        )
        pos_args = node.args[1:] if is_unbound else node.args
        if spec is not None:
            def _emit_tick(
                cost_expr: str,
                size_expr: ast.expr | None = None,
                *,
                is_unknown: bool = False,
            ) -> None:
                bb.instrs.append(
                    GhostTick(
                        cost_expr=cost_expr,
                        units=1,
                        location=loc,
                        size_expr=size_expr,
                        canonical_callee=canon,
                        is_conditional=conditional,
                        is_unknown=is_unknown,
                    )
                )

            has_callback = any(
                kw.arg in spec.callback_kwargs
                and not (isinstance(kw.value, ast.Constant) and kw.value.value is None)
                for kw in node.keywords
                if kw.arg
            )
            has_kw_unpack = any(kw.arg is None for kw in node.keywords)
            has_variadic = has_kw_unpack or any(isinstance(a, ast.Starred) for a in node.args)
            if has_callback or spec.bound is None or spec.size_source == "unknown":
                _emit_tick("unknown", is_unknown=True)
            elif spec.size_source == "pop_method":
                if has_variadic or node.keywords or len(pos_args) > 1 or recv is None:
                    _emit_tick("unknown", is_unknown=True)
                else:
                    is_tail = (not pos_args) or (
                        len(pos_args) == 1 and _is_const_neg_one(pos_args[0])
                    )
                    _emit_tick("1" if is_tail else "n", None if is_tail else recv)
            elif spec.size_source == "arg0_or_const":
                if has_variadic or not pos_args:
                    _emit_tick("unknown", is_unknown=True)
                elif len(pos_args) >= 2:
                    _emit_tick("1")
                else:
                    _emit_tick(spec.bound.format_inner(), pos_args[0])
            elif spec.size_source == "numeric_sum":
                is_num = (not has_variadic) and self._is_provably_numeric_sum_call(node, env, scope_id)
                _emit_tick(
                    "n" if is_num else "unknown",
                    pos_args[0] if (is_num and pos_args) else None,
                    is_unknown=not is_num,
                )
            elif spec.size_source in ("all_args", "self_plus_all_args"):
                iter_args = pos_args
                bad_kw = has_kw_unpack or (bool(node.keywords) and not spec.accepts_entry_kwargs)
                bad_dict_arity = canon in ("dict.update", "builtins.dict.update") and len(iter_args) > 1
                arg_bound = spec.bound.format_inner()
                if spec.size_source == "self_plus_all_args" and recv is not None:
                    _emit_tick(arg_bound, recv)
                for arg in iter_args:
                    is_star = isinstance(arg, ast.Starred)
                    _emit_tick("unknown" if is_star else arg_bound, None if is_star else arg, is_unknown=is_star)
                if bad_kw or bad_dict_arity or (spec.size_source == "self_plus_all_args" and recv is None):
                    _emit_tick("unknown", is_unknown=True)
                elif spec.size_source == "all_args" and not iter_args:
                    _emit_tick("1")
            elif spec.size_source == "self_strip_arg0":
                if has_variadic or node.keywords or len(pos_args) > 1 or recv is None:
                    _emit_tick("unknown", is_unknown=True)
                else:
                    has_dynamic_chars = bool(pos_args) and not (
                        isinstance(pos_args[0], ast.Constant)
                        and (pos_args[0].value is None or isinstance(pos_args[0].value, str))
                    )
                    _emit_tick("n^2" if has_dynamic_chars else "n", recv)
            elif spec.size_source == "self_prefix_arg0":
                if has_variadic or node.keywords or not pos_args or recv is None:
                    _emit_tick("unknown", is_unknown=True)
                else:
                    is_const_str = (
                        isinstance(pos_args[0], ast.Constant) and isinstance(pos_args[0].value, str)
                    )
                    _emit_tick("n" if is_const_str else "n^2", recv)
            elif spec.size_source == "self_times_arg0_plus_arg1":
                invalid_replace = (
                    len(pos_args) < 2
                    or len(pos_args) > 3
                    or any(kw.arg != "count" for kw in node.keywords)
                    or (len(pos_args) == 3 and bool(node.keywords))
                )
                if has_variadic or recv is None or invalid_replace:
                    _emit_tick("unknown", is_unknown=True)
                elif (
                    isinstance(pos_args[0], ast.Constant)
                    and isinstance(pos_args[0].value, str)
                    and isinstance(pos_args[1], ast.Constant)
                    and isinstance(pos_args[1].value, str)
                ):
                    _emit_tick("n", recv)
                else:
                    _emit_tick("n^2", recv)
            elif spec.size_source == "self_times_arg0":
                invalid_find = not pos_args or bool(node.keywords)
                if has_variadic or recv is None or invalid_find:
                    _emit_tick("unknown", is_unknown=True)
                else:
                    _emit_tick("n^2", recv)
            elif spec.size_source == "arg0":
                arg0_res = resolve_primitive_arg0(spec, pos_args, node.keywords)
                if arg0_res.status is Arg0ResolutionStatus.BOUND:
                    _emit_tick(spec.bound.format_inner(), arg0_res.expr)
                elif arg0_res.status is Arg0ResolutionStatus.OMITTED_DEFAULT:
                    _emit_tick("1")
                else:
                    _emit_tick("unknown", is_unknown=True)
            elif spec.size_source == "self_plus_arg0":
                if has_variadic or node.keywords or len(pos_args) != 1 or recv is None:
                    _emit_tick("unknown", is_unknown=True)
                else:
                    _emit_tick(spec.bound.format_inner(), recv)
                    _emit_tick(spec.bound.format_inner(), pos_args[0])
            elif spec.size_source == "self_elem_eq_arg0":
                max_pos = list_search_max_pos_args(canon)
                if has_variadic or node.keywords or recv is None or not (1 <= len(pos_args) <= max_pos):
                    _emit_tick("unknown", is_unknown=True)
                else:
                    target_expr = pos_args[0]
                    eq_kind = self._classify_elem_eq_cost(recv, target_expr, env, scope_id)
                    is_unsized_sub = (
                        eq_kind is ElemEqCostKind.LINEAR_ARG0
                        and isinstance(target_expr, ast.Subscript)
                        and not isinstance(target_expr.slice, ast.Slice)
                    )
                    if eq_kind is ElemEqCostKind.CONST:
                        _emit_tick("n", recv)
                    elif eq_kind is ElemEqCostKind.LINEAR_ARG0 and not is_unsized_sub:
                        _emit_tick("n^2", recv)
                    else:
                        _emit_tick("unknown", is_unknown=True)
            elif spec.size_source == "self":
                if has_variadic or recv is None:
                    _emit_tick("unknown", is_unknown=True)
                else:
                    _emit_tick(spec.bound.format_inner(), recv)
            else:
                _emit_tick(spec.bound.format_inner())

        short = canon.removeprefix("builtins.")
        if short == "list.append":
            bb.instrs.append(
                GhostAlloc(
                    kind="list_append",
                    base_bytes=0,
                    per_item_bytes=self.mem.list_append_slot_bytes,
                    count_expr=ast.Constant(value=1),
                    location=loc,
                    is_conditional=conditional,
                )
            )
        elif short == "list.extend":
            src = pos_args[0] if pos_args else None
            cnt, is_unk = self._emit_len_count(src, scope_id)
            bb.instrs.append(
                GhostAlloc(
                    kind="list_extend",
                    base_bytes=self.mem.list_append_overhead_bytes,
                    per_item_bytes=self.mem.list_append_slot_bytes,
                    count_expr=cnt,
                    location=loc,
                    is_conditional=conditional,
                    is_unknown=is_unk,
                )
            )
        elif short in ("list", "list.copy"):
            src = node.args[0] if node.args else (
                node.func.value if isinstance(node.func, ast.Attribute) else None
            )
            cnt, is_unk = self._emit_len_count(src, scope_id)
            bb.instrs.append(
                GhostAlloc(
                    kind="list_copy",
                    base_bytes=self.mem.list_header_bytes,
                    per_item_bytes=self.mem.list_slot_bytes,
                    count_expr=cnt,
                    location=loc,
                    is_conditional=conditional,
                    is_unknown=is_unk,
                )
            )
        elif short == "tuple":
            src = node.args[0] if node.args else None
            cnt, is_unk = self._emit_len_count(src, scope_id)
            bb.instrs.append(
                GhostAlloc(
                    kind="tuple_copy",
                    base_bytes=self.mem.tuple_header_bytes,
                    per_item_bytes=self.mem.tuple_slot_bytes,
                    count_expr=cnt,
                    location=loc,
                    is_conditional=conditional,
                    is_unknown=is_unk,
                )
            )
        elif short in ("dict", "dict.copy"):
            has_var = any(isinstance(a, ast.Starred) for a in node.args) or any(
                kw.arg is None for kw in node.keywords
            )
            src = node.args[0] if node.args else (
                node.func.value if isinstance(node.func, ast.Attribute) else None
            )
            cnt, is_unk = (None, True) if has_var else self._emit_len_count(src, scope_id)
            base = self.mem.dict_empty_bytes if (src is None and not node.keywords) else self.mem.dict_header_bytes
            bb.instrs.append(
                GhostAlloc(
                    kind="dict_copy",
                    base_bytes=base,
                    per_item_bytes=self.mem.dict_entry_bytes,
                    count_expr=cnt,
                    location=loc,
                    is_conditional=conditional,
                    is_unknown=is_unk,
                )
            )
        elif short == "dict.update":
            has_var = any(isinstance(a, ast.Starred) for a in node.args) or any(
                kw.arg is None for kw in node.keywords
            )
            src = pos_args[0] if pos_args else None
            cnt, is_unk = (None, True) if has_var else self._emit_len_count(src, scope_id)
            bb.instrs.append(
                GhostAlloc(
                    kind="dict_update",
                    base_bytes=0,
                    per_item_bytes=self.mem.dict_entry_bytes,
                    count_expr=cnt,
                    location=loc,
                    is_conditional=conditional,
                    is_unknown=is_unk,
                )
            )
        elif short == "set.add":
            bb.instrs.append(
                GhostAlloc(
                    kind="set_add",
                    base_bytes=0,
                    per_item_bytes=self.mem.set_entry_bytes,
                    count_expr=ast.Constant(value=1),
                    location=loc,
                    is_conditional=conditional,
                )
            )
        elif short in ("set", "frozenset", "set.copy", "frozenset.copy"):
            src = node.args[0] if node.args else (
                node.func.value if isinstance(node.func, ast.Attribute) else None
            )
            cnt, is_unk = self._emit_len_count(src, scope_id)
            bb.instrs.append(
                GhostAlloc(
                    kind="set_copy",
                    base_bytes=self.mem.set_header_bytes,
                    per_item_bytes=self.mem.set_entry_bytes,
                    count_expr=cnt,
                    location=loc,
                    is_conditional=conditional,
                    is_unknown=is_unk,
                )
            )
        elif short == "set.update":
            for src in pos_args:
                if isinstance(src, ast.Starred):
                    bb.instrs.append(
                        GhostAlloc(
                            kind="set_update",
                            base_bytes=0,
                            per_item_bytes=self.mem.set_entry_bytes,
                            count_expr=None,
                            location=loc,
                            is_conditional=conditional,
                            is_unknown=True,
                        )
                    )
                else:
                    cnt, is_unk = self._emit_len_count(src, scope_id)
                    bb.instrs.append(
                        GhostAlloc(
                            kind="set_update",
                            base_bytes=0,
                            per_item_bytes=self.mem.set_entry_bytes,
                            count_expr=cnt,
                            location=loc,
                            is_conditional=conditional,
                            is_unknown=is_unk,
                        )
                    )
        del env  # reserved for receiver/argument type refinements

    def _build_unpack_target(
        self,
        tgt: ast.expr,
        env: dict[str, SSAVar],
        defined: list[SSAVar],
        mutated: list[str],
    ) -> UnpackTarget:
        if isinstance(tgt, ast.Name):
            sv = self._fresh_var(tgt.id)
            env[tgt.id] = sv
            defined.append(sv)
            return UnpackTarget(kind="name", var=sv, target_ast=tgt)
        if isinstance(tgt, ast.Subscript):
            root = _root_name(tgt.value)
            if root is not None and root not in mutated:
                mutated.append(root)
            return UnpackTarget(kind="subscript", container=root, target_ast=tgt)
        if isinstance(tgt, ast.Attribute):
            root = _root_name(tgt.value)
            if root is not None and root not in mutated:
                mutated.append(root)
            return UnpackTarget(kind="attr", container=root, target_ast=tgt)
        if isinstance(tgt, ast.Starred):
            inner = self._build_unpack_target(tgt.value, env, defined, mutated)
            return UnpackTarget(kind="starred", target_ast=tgt, children=(inner,))
        if isinstance(tgt, (ast.Tuple, ast.List)):
            kids = tuple(
                self._build_unpack_target(elt, env, defined, mutated) for elt in tgt.elts
            )
            return UnpackTarget(kind="sequence", target_ast=tgt, children=kids)
        return UnpackTarget(kind="expr", target_ast=tgt)

    def _emit_single_target_store(
        self,
        tgt: ast.expr,
        value_expr: ast.expr,
        rhs_reads: tuple[SSAVar, ...],
        rhs_srcs: tuple[str, ...],
        cur_bb: _MutableBlock,
        cur_env: dict[str, SSAVar],
        loc: SourceLocation,
        *,
        annotation: StaticType | None = None,
    ) -> None:
        if isinstance(tgt, ast.Name):
            walrus_defs = self._define_walrus_vars(value_expr, env=cur_env)
            inferred = annotation if annotation is not None else self._infer_expr_type(value_expr, cur_env)
            sv = self._fresh_var(tgt.id, inferred)
            cur_env[tgt.id] = sv
            cur_bb.instrs.append(
                AssignInstr(
                    target=sv,
                    expr=value_expr,
                    location=loc,
                    reads=rhs_reads,
                    annotation=annotation,
                    scope_id=self._fn_scope_id,
                    walrus_defs=walrus_defs,
                )
            )
            cur_bb.instrs.append(GhostTaint(target=tgt.id, sources=rhs_srcs, location=loc))
        elif isinstance(tgt, ast.Subscript):
            root, chain = _subscript_chain(tgt)
            reads = self._reads_for(tgt.value, *chain, value_expr, env=cur_env)
            walrus_defs = self._define_walrus_vars(value_expr, tgt.value, *chain, env=cur_env)
            cur_bb.instrs.append(
                IndexSetInstr(
                    container=root,
                    target_ast=tgt,
                    index_chain=chain,
                    value=value_expr,
                    location=loc,
                    reads=reads,
                    scope_id=self._fn_scope_id,
                    walrus_defs=walrus_defs,
                )
            )
            if root is not None:
                idx_srcs = tuple(
                    n for s in chain for n in collect_free_reads(s) if n not in rhs_srcs
                )
                cur_bb.instrs.append(
                    GhostTaint(
                        target=root,
                        sources=(root, *idx_srcs, *rhs_srcs),
                        location=loc,
                        is_mutation=True,
                    )
                )
        elif isinstance(tgt, ast.Attribute):
            root = _root_name(tgt.value)
            reads = self._reads_for(tgt.value, value_expr, env=cur_env)
            walrus_defs = self._define_walrus_vars(value_expr, tgt.value, env=cur_env)
            cur_bb.instrs.append(
                AttrSetInstr(
                    obj_root=root,
                    target_ast=tgt,
                    attr=tgt.attr,
                    value=value_expr,
                    location=loc,
                    reads=reads,
                    scope_id=self._fn_scope_id,
                    walrus_defs=walrus_defs,
                )
            )
            if root is not None:
                cur_bb.instrs.append(
                    GhostTaint(
                        target=root,
                        sources=(root, *rhs_srcs),
                        location=loc,
                        is_mutation=True,
                    )
                )
        else:
            # Tuple/list/starred destructuring: evaluate any subscript indices before binding.
            tgt_reads = self._reads_for(tgt, value_expr, env=cur_env)
            walrus_defs = self._define_walrus_vars(value_expr, tgt, env=cur_env)
            defined: list[SSAVar] = []
            mutated: list[str] = []
            utgt = self._build_unpack_target(tgt, cur_env, defined, mutated)
            cur_bb.instrs.append(
                UnpackAssignInstr(
                    target=utgt,
                    expr=value_expr,
                    location=loc,
                    reads=tgt_reads,
                    defined_vars=tuple(defined),
                    mutated_roots=tuple(mutated),
                    scope_id=self._fn_scope_id,
                    walrus_defs=walrus_defs,
                )
            )
            for sv in defined:
                cur_bb.instrs.append(GhostTaint(target=sv.name, sources=rhs_srcs, location=loc))
            for mr in mutated:
                cur_bb.instrs.append(
                    GhostTaint(target=mr, sources=(mr, *rhs_srcs), location=loc, is_mutation=True)
                )

    def _emit_cleanups_down_to(
        self,
        target_depth: int,
        cur_bb: _MutableBlock,
        cur_env: dict[str, SSAVar],
        loop_ctx: _LoopContext | None,
        *,
        is_exceptional: bool,
        loc: SourceLocation,
    ) -> tuple[_MutableBlock, dict[str, SSAVar]]:
        """Emit enclosing ``with`` exits and ``finally`` blocks down to ``target_depth``."""
        if len(self._cleanups) <= target_depth:
            return (cur_bb, cur_env)
        frames = list(reversed(self._cleanups[target_depth:]))
        saved_cleanups = self._cleanups
        self._cleanups = list(saved_cleanups[:target_depth])
        try:
            for idx, frame in enumerate(frames):
                if cur_bb.is_terminated():
                    break
                if isinstance(frame, _WithCleanup):
                    cur_bb.instrs.append(
                        WithExitInstr(
                            context_expr=frame.item.context_expr,
                            is_async=frame.is_async,
                            with_id=frame.with_id,
                            is_exceptional=is_exceptional,
                            location=frame.location,
                            reads=self._reads_for(frame.item.context_expr, env=cur_env),
                            scope_id=self._fn_scope_id,
                        )
                    )
                else:
                    cur_bb.instrs.append(
                        TryPopInstr(
                            try_id=frame.try_id,
                            location=frame.location,
                            scope_id=self._fn_scope_id,
                        )
                    )
                    if self._finally_inline_depth >= _MAX_FINALLY_INLINE_DEPTH:
                        cur_bb.instrs.append(
                            UnsupportedStmtInstr(
                                stmt_kind="Try",
                                stmt=frame.finalbody[0],
                                reason="Nested try/finally cleanup depth exceeds lowering bound.",
                                location=loc,
                                scope_id=self._fn_scope_id,
                            )
                        )
                        continue
                    # Restore remaining outer cleanups for any abrupt exit inside finalbody.
                    outer_remaining = list(reversed(frames[idx + 1 :]))
                    prev_cleanups = self._cleanups
                    self._cleanups = list(saved_cleanups[:target_depth]) + outer_remaining
                    self._finally_inline_depth += 1
                    self._active_handlers.append(frame.outer_handlers)
                    try:
                        fin_bb = self._new_block(f"finally_exit_L{frame.location.line}")
                        cur_bb.instrs.append(
                            JumpInstr(
                                target_bb=fin_bb.id,
                                location=frame.location,
                                edge_kind=EdgeKind.FINALLY,
                                scope_id=self._fn_scope_id,
                            )
                        )
                        self._connect(cur_bb, fin_bb, EdgeKind.FINALLY)
                        cur_bb, cur_env = self._lower_stmts(
                            frame.finalbody, fin_bb, cur_env, loop_ctx
                        )
                    finally:
                        self._active_handlers.pop()
                        self._finally_inline_depth -= 1
                        self._cleanups = prev_cleanups
        finally:
            self._cleanups = saved_cleanups
        return (cur_bb, cur_env)

    def _merge_envs(
        self,
        join_bb: _MutableBlock,
        preds: list[tuple[int, dict[str, SSAVar]]],
        base_env: Mapping[str, SSAVar],
        loc: SourceLocation,
    ) -> dict[str, SSAVar]:
        if not preds:
            return dict(base_env)
        if len(preds) == 1:
            return dict(preds[0][1])
        all_names = sorted({n for _, penv in preds for n in penv})
        merged: dict[str, SSAVar] = {}
        for vname in all_names:
            incoming_pairs: list[tuple[int, SSAVar]] = []
            for pid, penv in preds:
                sv = penv.get(vname)
                if sv is None:
                    sv = base_env.get(vname)
                if sv is not None:
                    incoming_pairs.append((pid, sv))
            if not incoming_pairs:
                continue
            unique_vars = {sv for _, sv in incoming_pairs}
            if len(unique_vars) == 1:
                merged[vname] = incoming_pairs[0][1]
            else:
                first_t = incoming_pairs[0][1].typ
                phi_t = first_t if all(v.typ == first_t for _, v in incoming_pairs) else UnknownType()
                phi_var = self._fresh_var(vname, phi_t)
                join_bb.instrs.append(
                    PhiInstr(
                        target=phi_var,
                        incoming=tuple(incoming_pairs),
                        location=loc,
                        scope_id=self._fn_scope_id,
                    )
                )
                merged[vname] = phi_var
        return merged

    def _lower_stmts(
        self,
        stmts: Sequence[ast.stmt],
        bb: _MutableBlock,
        env: dict[str, SSAVar],
        loop_ctx: _LoopContext | None = None,
    ) -> tuple[_MutableBlock, dict[str, SSAVar]]:
        cur_bb = bb
        cur_env = dict(env)

        for stmt in stmts:
            if cur_bb.is_terminated():
                break
            loc = self._loc(stmt)

            if isinstance(stmt, ast.Pass):
                continue

            if isinstance(stmt, ast.Assign):
                self._emit_expr_ghosts(stmt.value, cur_bb, cur_env)
                rhs_expr: ast.expr = stmt.value
                # Chained assignments (a = b = f()) evaluate the RHS strictly once.
                if len(stmt.targets) > 1 and not isinstance(stmt.value, (ast.Name, ast.Constant)):
                    tmp_name = self._fresh_temp_name("assign")
                    tmp_reads = self._reads_for(stmt.value, env=cur_env)
                    tmp_walrus = self._define_walrus_vars(stmt.value, env=cur_env)
                    tmp_var = self._fresh_var(tmp_name, self._infer_expr_type(stmt.value, cur_env))
                    cur_env[tmp_name] = tmp_var
                    cur_bb.instrs.append(
                        AssignInstr(
                            target=tmp_var,
                            expr=stmt.value,
                            location=loc,
                            reads=tmp_reads,
                            is_synthetic=True,
                            scope_id=self._fn_scope_id,
                            walrus_defs=tmp_walrus,
                        )
                    )
                    cur_bb.instrs.append(
                        GhostTaint(
                            target=tmp_name,
                            sources=collect_free_reads(stmt.value),
                            location=loc,
                        )
                    )
                    rhs_expr = ast.Name(id=tmp_name, ctx=ast.Load())
                    ast.copy_location(rhs_expr, stmt.value)
                rhs_reads = self._reads_for(rhs_expr, env=cur_env)
                rhs_srcs = collect_free_reads(rhs_expr)
                for tgt in stmt.targets:
                    self._emit_single_target_store(
                        tgt, rhs_expr, rhs_reads, rhs_srcs, cur_bb, cur_env, loc
                    )

            elif isinstance(stmt, ast.AnnAssign):
                ann_t = parse_type_annotation(
                    stmt.annotation, scope=self.mod.scope, scope_id=self._fn_scope_id
                )
                if stmt.value is not None:
                    self._emit_expr_ghosts(stmt.value, cur_bb, cur_env)
                    rhs_reads = self._reads_for(stmt.value, env=cur_env)
                    rhs_srcs = collect_free_reads(stmt.value)
                    self._emit_single_target_store(
                        stmt.target,
                        stmt.value,
                        rhs_reads,
                        rhs_srcs,
                        cur_bb,
                        cur_env,
                        loc,
                        annotation=ann_t,
                    )
                elif isinstance(stmt.target, ast.Name):
                    sv = self._fresh_var(stmt.target.id, ann_t)
                    cur_bb.instrs.append(
                        AssignInstr(
                            target=sv,
                            expr=None,
                            location=loc,
                            annotation=ann_t,
                            is_ann_only=True,
                            scope_id=self._fn_scope_id,
                        )
                    )

            elif isinstance(stmt, ast.AugAssign):
                self._emit_expr_ghosts(stmt.value, cur_bb, cur_env)
                root = _root_name(stmt.target)
                reads = self._reads_for(stmt.target, stmt.value, env=cur_env)
                prev_var = cur_env.get(stmt.target.id) if isinstance(stmt.target, ast.Name) else None
                walrus_defs = self._define_walrus_vars(stmt.value, stmt.target, env=cur_env)
                if isinstance(stmt.target, ast.Name):
                    new_var: SSAVar | None = self._fresh_var(
                        stmt.target.id,
                        prev_var.typ if prev_var is not None else UnknownType(),
                    )
                    cur_env[stmt.target.id] = new_var
                else:
                    new_var = None
                cur_bb.instrs.append(
                    AugAssignInstr(
                        target_ast=stmt.target,
                        target_var=new_var,
                        target_root=root,
                        op=stmt.op,
                        value=stmt.value,
                        location=loc,
                        prev_var=prev_var,
                        reads=reads,
                        scope_id=self._fn_scope_id,
                        walrus_defs=walrus_defs,
                    )
                )
                val_srcs = collect_free_reads(stmt.value)
                if root is not None:
                    cur_bb.instrs.append(
                        GhostTaint(
                            target=root,
                            sources=(root, *val_srcs),
                            location=loc,
                            is_mutation=not isinstance(stmt.target, ast.Name),
                        )
                    )

            elif isinstance(stmt, ast.Delete):
                reads = self._reads_for(*stmt.targets, env=cur_env)
                walrus_defs = self._define_walrus_vars(*stmt.targets, env=cur_env)
                del_names: list[str] = []
                mut_roots: list[str] = []
                for tgt in stmt.targets:
                    if isinstance(tgt, ast.Name):
                        del_names.append(tgt.id)
                        cur_env.pop(tgt.id, None)
                    else:
                        tmp_all: set[str] = set()
                        tmp_mut: set[str] = set()
                        _add_modified_target(tgt, tmp_all, mutated_out=tmp_mut)
                        for n in sorted(tmp_all - tmp_mut):
                            del_names.append(n)
                            cur_env.pop(n, None)
                        for r in sorted(tmp_mut):
                            if r not in mut_roots:
                                mut_roots.append(r)
                cur_bb.instrs.append(
                    DeleteInstr(
                        targets=tuple(stmt.targets),
                        deleted_names=tuple(del_names),
                        mutated_roots=tuple(mut_roots),
                        location=loc,
                        reads=reads,
                        scope_id=self._fn_scope_id,
                        walrus_defs=walrus_defs,
                    )
                )

            elif isinstance(stmt, ast.Return):
                ret_expr = stmt.value
                if ret_expr is not None:
                    self._emit_expr_ghosts(ret_expr, cur_bb, cur_env)
                if self._cleanups:
                    # Python evaluates the return expression before running with.__exit__ / finally.
                    if ret_expr is not None and not isinstance(ret_expr, ast.Constant):
                        tmp_name = self._fresh_temp_name("ret")
                        tmp_reads = self._reads_for(ret_expr, env=cur_env)
                        tmp_walrus = self._define_walrus_vars(ret_expr, env=cur_env)
                        tmp_var = self._fresh_var(tmp_name, self._infer_expr_type(ret_expr, cur_env))
                        cur_env[tmp_name] = tmp_var
                        cur_bb.instrs.append(
                            AssignInstr(
                                target=tmp_var,
                                expr=ret_expr,
                                location=loc,
                                reads=tmp_reads,
                                is_synthetic=True,
                                scope_id=self._fn_scope_id,
                                walrus_defs=tmp_walrus,
                            )
                        )
                        cur_bb.instrs.append(
                            GhostTaint(
                                target=tmp_name,
                                sources=collect_free_reads(ret_expr),
                                location=loc,
                            )
                        )
                        ret_expr = ast.Name(id=tmp_name, ctx=ast.Load())
                        ast.copy_location(ret_expr, stmt)
                    cur_bb, cur_env = self._emit_cleanups_down_to(
                        0, cur_bb, cur_env, loop_ctx, is_exceptional=False, loc=loc
                    )
                if not cur_bb.is_terminated():
                    ret_reads = self._reads_for(ret_expr, env=cur_env)
                    ret_walrus = self._define_walrus_vars(ret_expr, env=cur_env)
                    cur_bb.instrs.append(
                        ReturnInstr(
                            value=ret_expr,
                            location=loc,
                            reads=ret_reads,
                            scope_id=self._fn_scope_id,
                            walrus_defs=ret_walrus,
                        )
                    )

            elif isinstance(stmt, ast.Raise):
                exc_expr = stmt.exc
                cause_expr = stmt.cause
                if exc_expr is not None:
                    self._emit_expr_ghosts(exc_expr, cur_bb, cur_env)
                if cause_expr is not None:
                    self._emit_expr_ghosts(cause_expr, cur_bb, cur_env)
                raise_reads = self._reads_for(exc_expr, cause_expr, env=cur_env)
                raise_walrus = self._define_walrus_vars(exc_expr, cause_expr, env=cur_env)
                cur_bb.instrs.append(
                    RaiseInstr(
                        exc=exc_expr,
                        cause=cause_expr,
                        location=loc,
                        reads=raise_reads,
                        scope_id=self._fn_scope_id,
                        walrus_defs=raise_walrus,
                    )
                )

            elif isinstance(stmt, ast.Break) and loop_ctx is not None:
                cur_bb, cur_env = self._emit_cleanups_down_to(
                    loop_ctx.cleanup_depth,
                    cur_bb,
                    cur_env,
                    loop_ctx,
                    is_exceptional=False,
                    loc=loc,
                )
                if not cur_bb.is_terminated():
                    cur_bb.instrs.append(
                        JumpInstr(
                            target_bb=loop_ctx.exit_bb.id,
                            location=loc,
                            edge_kind=EdgeKind.BREAK,
                            scope_id=self._fn_scope_id,
                        )
                    )
                    self._connect(cur_bb, loop_ctx.exit_bb, EdgeKind.BREAK)
                    loop_ctx.break_edges.append((cur_bb.id, dict(cur_env)))

            elif isinstance(stmt, ast.Continue) and loop_ctx is not None:
                cur_bb, cur_env = self._emit_cleanups_down_to(
                    loop_ctx.cleanup_depth,
                    cur_bb,
                    cur_env,
                    loop_ctx,
                    is_exceptional=False,
                    loc=loc,
                )
                if not cur_bb.is_terminated():
                    cur_bb.instrs.append(
                        JumpInstr(
                            target_bb=loop_ctx.hdr_bb.id,
                            location=loc,
                            edge_kind=EdgeKind.CONTINUE,
                            scope_id=self._fn_scope_id,
                        )
                    )
                    self._connect(cur_bb, loop_ctx.hdr_bb, EdgeKind.CONTINUE)
                    loop_ctx.continue_edges.append((cur_bb.id, dict(cur_env)))

            elif isinstance(stmt, ast.If):
                cur_bb, cur_env = self._lower_if(stmt, cur_bb, cur_env, loop_ctx, loc)

            elif isinstance(stmt, (ast.While, ast.For, ast.AsyncFor)):
                cur_bb, cur_env = self._lower_loop(stmt, cur_bb, cur_env, loop_ctx, loc)

            elif isinstance(stmt, ast.Assert):
                self._emit_expr_ghosts(stmt.test, cur_bb, cur_env)
                if stmt.msg is not None:
                    self._walk_expr_ghosts(
                        stmt.msg, cur_bb, cur_env, self._fn_scope_id, conditional=True
                    )
                assert_reads = self._reads_for(stmt.test, stmt.msg, env=cur_env)
                assert_walrus = self._define_walrus_vars(stmt.test, stmt.msg, env=cur_env)
                cur_bb.instrs.append(
                    AssertInstr(
                        test=stmt.test,
                        msg=stmt.msg,
                        location=loc,
                        reads=assert_reads,
                        scope_id=self._fn_scope_id,
                        walrus_defs=assert_walrus,
                    )
                )

            elif isinstance(stmt, ast.Expr):
                self._emit_expr_ghosts(stmt.value, cur_bb, cur_env)
                expr_reads = self._reads_for(stmt.value, env=cur_env)
                expr_walrus = self._define_walrus_vars(stmt.value, env=cur_env)
                cur_bb.instrs.append(
                    ExprInstr(
                        expr=stmt.value,
                        location=loc,
                        reads=expr_reads,
                        scope_id=self._fn_scope_id,
                        walrus_defs=expr_walrus,
                    )
                )

            elif isinstance(stmt, (ast.With, ast.AsyncWith)):
                cur_bb, cur_env = self._lower_with(stmt, cur_bb, cur_env, loop_ctx, loc)

            elif isinstance(stmt, (ast.Try, ast.TryStar)):
                cur_bb, cur_env = self._lower_try(stmt, cur_bb, cur_env, loop_ctx, loc)

            elif isinstance(stmt, ast.Match):
                cur_bb, cur_env = self._lower_match(stmt, cur_bb, cur_env, loop_ctx, loc)

            elif isinstance(stmt, (ast.Import, ast.ImportFrom)):
                bound_vars: list[SSAVar] = []
                for alias in stmt.names:
                    if alias.name == "*":
                        continue
                    bname = alias.asname or alias.name.split(".", 1)[0]
                    sv = self._fresh_var(bname)
                    cur_env[bname] = sv
                    bound_vars.append(sv)
                cur_bb.instrs.append(
                    ImportInstr(
                        stmt=stmt,
                        bound_vars=tuple(bound_vars),
                        location=loc,
                        scope_id=self._fn_scope_id,
                    )
                )

            elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                sv = self._fresh_var(stmt.name)
                cur_env[stmt.name] = sv
                cur_bb.instrs.append(
                    FuncOrClassDefInstr(
                        stmt=stmt,
                        target=sv,
                        location=loc,
                        scope_id=self._fn_scope_id,
                    )
                )

            elif isinstance(stmt, ast.Global):
                cur_bb.instrs.append(
                    ScopeDeclInstr(
                        kind="global",
                        names=tuple(stmt.names),
                        location=loc,
                        scope_id=self._fn_scope_id,
                    )
                )

            elif isinstance(stmt, ast.Nonlocal):
                cur_bb.instrs.append(
                    ScopeDeclInstr(
                        kind="nonlocal",
                        names=tuple(stmt.names),
                        location=loc,
                        scope_id=self._fn_scope_id,
                    )
                )

            else:
                cur_bb.instrs.append(
                    UnsupportedStmtInstr(
                        stmt_kind=type(stmt).__name__,
                        stmt=stmt,
                        reason=f"Statement {type(stmt).__name__} is outside the lowered SSA subset.",
                        location=loc,
                        scope_id=self._fn_scope_id,
                    )
                )

        return (cur_bb, cur_env)

    def _lower_if(
        self,
        stmt: ast.If,
        cur_bb: _MutableBlock,
        cur_env: dict[str, SSAVar],
        loop_ctx: _LoopContext | None,
        loc: SourceLocation,
    ) -> tuple[_MutableBlock, dict[str, SSAVar]]:
        self._emit_expr_ghosts(stmt.test, cur_bb, cur_env)
        then_bb = self._new_block(f"if_then_L{stmt.lineno}")
        else_bb = self._new_block(f"if_else_L{stmt.lineno}")
        test_reads = self._reads_for(stmt.test, env=cur_env)
        test_walrus = self._define_walrus_vars(stmt.test, env=cur_env)
        post_test_env = dict(cur_env)
        cur_bb.instrs.append(
            BranchInstr(
                cond=stmt.test,
                true_bb=then_bb.id,
                false_bb=else_bb.id,
                location=loc,
                reads=test_reads,
                scope_id=self._fn_scope_id,
                walrus_defs=test_walrus,
            )
        )
        self._connect(cur_bb, then_bb, EdgeKind.TRUE)
        self._connect(cur_bb, else_bb, EdgeKind.FALSE)

        t_end, t_env = self._lower_stmts(stmt.body, then_bb, dict(post_test_env), loop_ctx)
        e_end, e_env = self._lower_stmts(stmt.orelse, else_bb, dict(post_test_env), loop_ctx)

        live_preds: list[tuple[int, dict[str, SSAVar]]] = []
        live_blocks: list[_MutableBlock] = []
        if not t_end.is_terminated():
            live_blocks.append(t_end)
            live_preds.append((t_end.id, t_env))
        if not e_end.is_terminated():
            live_blocks.append(e_end)
            live_preds.append((e_end.id, e_env))

        if not live_preds:
            # Both branches terminated; do not create an orphan join block with synthetic Return(None).
            return (t_end, post_test_env)

        join_bb = self._new_block(f"if_join_L{stmt.lineno}")
        for lb in live_blocks:
            lb.instrs.append(
                JumpInstr(target_bb=join_bb.id, location=loc, scope_id=self._fn_scope_id)
            )
            self._connect(lb, join_bb, EdgeKind.NORMAL)
        merged = self._merge_envs(join_bb, live_preds, post_test_env, loc)
        return (join_bb, merged)

    def _lower_loop(
        self,
        stmt: ast.While | ast.For | ast.AsyncFor,
        cur_bb: _MutableBlock,
        cur_env: dict[str, SSAVar],
        outer_loop_ctx: _LoopContext | None,
        loc: SourceLocation,
    ) -> tuple[_MutableBlock, dict[str, SSAVar]]:
        is_for = isinstance(stmt, (ast.For, ast.AsyncFor))
        is_async = isinstance(stmt, ast.AsyncFor)
        iter_ref: ast.expr | None = None
        if is_for:
            # The iterable expression of a for-loop is evaluated once before loop entry.
            self._emit_expr_ghosts(stmt.iter, cur_bb, cur_env)
            if collect_walrus_targets(stmt.iter):
                # Hoist walrus-bearing iterables into a pre-loop synthetic binding so
                # any loop-carried phi for the walrus target has a single SSA definition.
                iter_tmp = self._fresh_var(
                    self._fresh_temp_name("for_iter"),
                    self._infer_expr_type(stmt.iter, cur_env),
                )
                iter_reads = self._reads_for(stmt.iter, env=cur_env)
                iter_walrus = self._define_walrus_vars(stmt.iter, env=cur_env)
                cur_bb.instrs.append(
                    AssignInstr(
                        target=iter_tmp,
                        expr=stmt.iter,
                        location=loc,
                        reads=iter_reads,
                        is_synthetic=True,
                        scope_id=self._fn_scope_id,
                        walrus_defs=iter_walrus,
                    )
                )
                cur_env[iter_tmp.name] = iter_tmp
                iter_ref = ast.Name(id=iter_tmp.name, ctx=ast.Load())
                ast.copy_location(iter_ref, stmt.iter)

        pre_bb = cur_bb
        pre_env = dict(cur_env)
        hdr_bb = self._new_block(f"loop_hdr_L{stmt.lineno}")
        body_bb = self._new_block(f"loop_body_L{stmt.lineno}")
        orelse_bb = self._new_block(f"loop_else_L{stmt.lineno}") if stmt.orelse else None
        exit_bb = self._new_block(f"loop_exit_L{stmt.lineno}")

        pre_bb.instrs.append(
            JumpInstr(target_bb=hdr_bb.id, location=loc, scope_id=self._fn_scope_id)
        )
        self._connect(pre_bb, hdr_bb, EdgeKind.NORMAL)

        mod_stmts: list[ast.stmt] = list(stmt.body)
        if isinstance(stmt, ast.While):
            mod_stmts.append(ast.Expr(value=stmt.test))
        else:
            mod_stmts.append(ast.Expr(value=stmt.target))
        mod_set = set(
            collect_modified_vars(mod_stmts, mod=self.mod, scope_id=self._fn_scope_id)
        )
        if is_for:
            _add_modified_target(stmt.target, mod_set)
        mod_vars = frozenset(mod_set)

        hdr_env = dict(pre_env)
        phi_placeholders: dict[str, SSAVar] = {}
        for vname in sorted(mod_vars):
            if vname in pre_env:
                phi_v = self._fresh_var(vname, pre_env[vname].typ)
                hdr_env[vname] = phi_v
                phi_placeholders[vname] = phi_v

        loop_iter_expr = (iter_ref if iter_ref is not None else stmt.iter) if is_for else None
        head_expr = stmt.test if isinstance(stmt, ast.While) else loop_iter_expr
        assert head_expr is not None
        if isinstance(stmt, ast.While):
            self._emit_expr_ghosts(stmt.test, hdr_bb, hdr_env)
        else:
            hdr_bb.instrs.append(GhostTick(cost_expr="1", units=1, location=loc))
        false_target = orelse_bb if orelse_bb is not None else exit_bb
        head_reads = self._reads_for(head_expr, env=hdr_env)
        head_walrus = () if is_for else self._define_walrus_vars(stmt.test, env=hdr_env)
        hdr_bb.instrs.append(
            BranchInstr(
                cond=head_expr,
                true_bb=body_bb.id,
                false_bb=false_target.id,
                location=loc,
                reads=head_reads,
                scope_id=self._fn_scope_id,
                walrus_defs=head_walrus,
            )
        )
        self._connect(hdr_bb, body_bb, EdgeKind.TRUE)
        self._connect(hdr_bb, false_target, EdgeKind.LOOP_EXIT)

        body_env = dict(hdr_env)
        if is_for:
            assert loop_iter_expr is not None
            defined: list[SSAVar] = []
            mutated: list[str] = []
            iter_reads = self._reads_for(loop_iter_expr, stmt.target, env=body_env)
            step_walrus = self._define_walrus_vars(stmt.target, env=body_env)
            utgt = self._build_unpack_target(stmt.target, body_env, defined, mutated)
            body_bb.instrs.append(
                ForIterStepInstr(
                    target=utgt,
                    iter_expr=loop_iter_expr,
                    is_async=is_async,
                    loop_node_id=id(stmt),
                    location=loc,
                    reads=iter_reads,
                    defined_vars=tuple(defined),
                    mutated_roots=tuple(mutated),
                    scope_id=self._fn_scope_id,
                    walrus_defs=step_walrus,
                )
            )
            iter_srcs = collect_free_reads(stmt.iter)
            for sv in defined:
                body_bb.instrs.append(GhostTaint(target=sv.name, sources=iter_srcs, location=loc))
            for mr in mutated:
                body_bb.instrs.append(
                    GhostTaint(target=mr, sources=(mr, *iter_srcs), location=loc, is_mutation=True)
                )

        inner_ctx = _LoopContext(
            hdr_bb=hdr_bb,
            exit_bb=exit_bb,
            cleanup_depth=len(self._cleanups),
        )
        before_ids = set(self._blocks)
        b_end, b_env = self._lower_stmts(stmt.body, body_bb, body_env, inner_ctx)

        back_edges: list[tuple[int, dict[str, SSAVar]]] = list(inner_ctx.continue_edges)
        if not b_end.is_terminated():
            b_end.instrs.append(
                JumpInstr(
                    target_bb=hdr_bb.id,
                    location=loc,
                    edge_kind=EdgeKind.LOOP_BACK,
                    scope_id=self._fn_scope_id,
                )
            )
            self._connect(b_end, hdr_bb, EdgeKind.LOOP_BACK)
            back_edges.append((b_end.id, b_env))
        body_ids = tuple(sorted((set(self._blocks) - before_ids) | {body_bb.id}))

        if back_edges:
            phis: list[IRInstr] = []
            for vname, phi_v in phi_placeholders.items():
                incoming = [
                    *((pre_bb.id, pre_env[vname]) for _ in (0,) if vname in pre_env),
                    *((bid, benv.get(vname, phi_v)) for bid, benv in back_edges),
                ]
                phis.append(
                    PhiInstr(
                        target=phi_v,
                        incoming=tuple(incoming),
                        location=loc,
                        scope_id=self._fn_scope_id,
                    )
                )
            hdr_bb.instrs = phis + hdr_bb.instrs
        else:
            # Body never loops back: eliminate phantom loop phis by substituting pre-loop vars.
            remap = {
                phi_v: pre_env[vname]
                for vname, phi_v in phi_placeholders.items()
                if vname in pre_env
            }
            if remap:
                for bid in (hdr_bb.id, *body_ids):
                    blk = self._blocks[bid]
                    blk.instrs = [_replace_ssa_var_in_instr(ins, remap) for ins in blk.instrs]
                for vname, cur_v in list(hdr_env.items()):
                    if cur_v in remap:
                        hdr_env[vname] = remap[cur_v]
                inner_ctx.break_edges = [
                    (pid, {k: remap.get(v, v) for k, v in penv.items()})
                    for pid, penv in inner_ctx.break_edges
                ]

        exit_preds: list[tuple[int, dict[str, SSAVar]]] = []
        orelse_ids: tuple[int, ...] = ()
        if orelse_bb is not None:
            before_else = set(self._blocks)
            o_end, o_env = self._lower_stmts(stmt.orelse, orelse_bb, dict(hdr_env), outer_loop_ctx)
            if not o_end.is_terminated():
                o_end.instrs.append(
                    JumpInstr(target_bb=exit_bb.id, location=loc, scope_id=self._fn_scope_id)
                )
                self._connect(o_end, exit_bb, EdgeKind.NORMAL)
                exit_preds.append((o_end.id, o_env))
            orelse_ids = tuple(sorted((set(self._blocks) - before_else) | {orelse_bb.id}))
        else:
            exit_preds.append((hdr_bb.id, dict(hdr_env)))

        exit_preds.extend(inner_ctx.break_edges)

        if not exit_preds:
            # orelse terminated unconditionally and there were zero breaks; drop empty exit_bb.
            del self._blocks[exit_bb.id]
            resolved_exit_id: int | None = None
            out_bb = b_end if b_end.is_terminated() else hdr_bb
            out_env = hdr_env
        else:
            resolved_exit_id = exit_bb.id
            out_env = self._merge_envs(exit_bb, exit_preds, hdr_env, loc)
            out_bb = exit_bb

        anns = self.fn.loop_annotations.get(id(stmt))
        self._loops.append(
            LoopIR(
                header_id=hdr_bb.id,
                body_entry_id=body_bb.id,
                body_ids=body_ids,
                exit_id=resolved_exit_id,
                node_id=id(stmt),
                kind="for" if is_for else "while",
                modified_vars=mod_vars,
                decreases=tuple(c.expr for c in anns.decreases) if anns else (),
                invariants=tuple(c.expr for c in anns.invariants) if anns else (),
                location=loc,
                stmt=stmt,
                is_async=is_async,
                cond_expr=stmt.test if isinstance(stmt, ast.While) else None,
                iter_expr=loop_iter_expr if is_for else None,
                target_ast=stmt.target if is_for else None,
                orelse_entry_id=orelse_bb.id if orelse_bb is not None else None,
                orelse_ids=orelse_ids,
                back_edge_preds=tuple(pid for pid, _ in back_edges),
                break_preds=tuple(pid for pid, _ in inner_ctx.break_edges),
                continue_preds=tuple(pid for pid, _ in inner_ctx.continue_edges),
            )
        )
        return (out_bb, out_env)

    def _lower_with(
        self,
        stmt: ast.With | ast.AsyncWith,
        cur_bb: _MutableBlock,
        cur_env: dict[str, SSAVar],
        loop_ctx: _LoopContext | None,
        loc: SourceLocation,
    ) -> tuple[_MutableBlock, dict[str, SSAVar]]:
        is_async = isinstance(stmt, ast.AsyncWith)
        pushed_frames: list[_WithCleanup] = []
        try:
            for idx, item in enumerate(stmt.items):
                wid = self._next_with_id
                self._next_with_id += 1
                self._emit_expr_ghosts(item.context_expr, cur_bb, cur_env)
                reads = self._reads_for(item.context_expr, item.optional_vars, env=cur_env)
                with_walrus = self._define_walrus_vars(item.context_expr, item.optional_vars, env=cur_env)
                defined: list[SSAVar] = []
                mutated: list[str] = []
                opt_var = (
                    self._build_unpack_target(item.optional_vars, cur_env, defined, mutated)
                    if item.optional_vars is not None
                    else None
                )
                cur_bb.instrs.append(
                    WithEnterInstr(
                        context_expr=item.context_expr,
                        optional_var=opt_var,
                        is_async=is_async,
                        with_id=wid,
                        location=loc,
                        reads=reads,
                        defined_vars=tuple(defined),
                        mutated_roots=tuple(mutated),
                        scope_id=self._fn_scope_id,
                        walrus_defs=with_walrus,
                    )
                )
                ctx_srcs = collect_free_reads(item.context_expr)
                for sv in defined:
                    cur_bb.instrs.append(GhostTaint(target=sv.name, sources=ctx_srcs, location=loc))
                for mr in mutated:
                    cur_bb.instrs.append(
                        GhostTaint(target=mr, sources=(mr, *ctx_srcs), location=loc, is_mutation=True)
                    )
                # Create an exceptional unwind block wired to the enclosing handler stack.
                exc_bb = self._new_block(f"with_exc_exit_{wid}_L{stmt.lineno}")
                exc_bb.instrs.append(
                    WithExitInstr(
                        context_expr=item.context_expr,
                        is_async=is_async,
                        with_id=wid,
                        is_exceptional=True,
                        location=loc,
                        reads=self._reads_for(item.context_expr, env=cur_env),
                        scope_id=self._fn_scope_id,
                    )
                )
                exc_bb.instrs.append(
                    RaiseInstr(
                        exc=None,
                        location=loc,
                        is_finally_reraise=True,
                        scope_id=self._fn_scope_id,
                    )
                )
                self._active_handlers.append((exc_bb,))
                frame = _WithCleanup(with_id=wid, item=item, is_async=is_async, location=loc)
                self._cleanups.append(frame)
                pushed_frames.append(frame)
                if idx + 1 < len(stmt.items):
                    next_enter_bb = self._new_block(f"with_enter_{wid}_L{stmt.lineno}")
                    cur_bb.instrs.append(
                        JumpInstr(target_bb=next_enter_bb.id, location=loc, scope_id=self._fn_scope_id)
                    )
                    self._connect(cur_bb, next_enter_bb, EdgeKind.NORMAL)
                    cur_bb = next_enter_bb

            body_bb = self._new_block(f"with_body_L{stmt.lineno}")
            cur_bb.instrs.append(
                JumpInstr(target_bb=body_bb.id, location=loc, scope_id=self._fn_scope_id)
            )
            self._connect(cur_bb, body_bb, EdgeKind.NORMAL)
            body_end, body_env = self._lower_stmts(stmt.body, body_bb, cur_env, loop_ctx)
        finally:
            for _ in pushed_frames:
                self._active_handlers.pop()
                self._cleanups.pop()

        if not body_end.is_terminated():
            after_bb = self._new_block(f"with_exit_L{stmt.lineno}")
            body_end.instrs.append(
                JumpInstr(target_bb=after_bb.id, location=loc, scope_id=self._fn_scope_id)
            )
            self._connect(body_end, after_bb, EdgeKind.NORMAL)
            for frame in reversed(pushed_frames):
                after_bb.instrs.append(
                    WithExitInstr(
                        context_expr=frame.item.context_expr,
                        is_async=frame.is_async,
                        with_id=frame.with_id,
                        is_exceptional=False,
                        location=frame.location,
                        reads=self._reads_for(frame.item.context_expr, env=body_env),
                        scope_id=self._fn_scope_id,
                    )
                )
            return (after_bb, body_env)
        return (body_end, body_env)

    def _lower_try(
        self,
        stmt: ast.Try | ast.TryStar,
        cur_bb: _MutableBlock,
        cur_env: dict[str, SSAVar],
        loop_ctx: _LoopContext | None,
        loc: SourceLocation,
    ) -> tuple[_MutableBlock, dict[str, SSAVar]]:
        try_id = self._next_try_id
        self._next_try_id += 1
        is_star = isinstance(stmt, ast.TryStar)
        pre_env = dict(cur_env)
        outer_handlers = self._active_handlers[-1] if self._active_handlers else ()

        # Create exceptional-finally landing block first if finalbody exists.
        finally_exc_bb: _MutableBlock | None = None
        if stmt.finalbody:
            finally_exc_bb = self._new_block(f"try_finally_exc_L{stmt.lineno}")

        # Exceptions inside handlers/orelse skip this try's handlers and go to finally_exc (or outer).
        post_body_handlers: tuple[_MutableBlock, ...] = (
            (finally_exc_bb,) if finally_exc_bb is not None else outer_handlers
        )

        if post_body_handlers:
            self._active_handlers.append(post_body_handlers)
        try:
            handler_bbs = [
                self._new_block(f"except_{idx}_L{h.lineno}")
                for idx, h in enumerate(stmt.handlers)
            ]
        finally:
            if post_body_handlers:
                self._active_handlers.pop()

        body_exc_targets: tuple[_MutableBlock, ...] = (
            tuple(handler_bbs) if handler_bbs else post_body_handlers
        )

        cur_bb.instrs.append(
            TryPushInstr(
                try_id=try_id,
                handler_bbs=tuple(h.id for h in handler_bbs),
                finally_bb=finally_exc_bb.id if finally_exc_bb is not None else None,
                is_star=is_star,
                location=loc,
                scope_id=self._fn_scope_id,
            )
        )

        if stmt.finalbody:
            fin_cleanup = _FinallyCleanup(
                try_id=try_id,
                finalbody=stmt.finalbody,
                location=loc,
                outer_handlers=outer_handlers,
            )
            self._cleanups.append(fin_cleanup)

        before_body = set(self._blocks)
        if body_exc_targets:
            self._active_handlers.append(body_exc_targets)
        try:
            body_entry_bb = self._new_block(f"try_body_L{stmt.lineno}")
            cur_bb.instrs.append(
                JumpInstr(target_bb=body_entry_bb.id, location=loc, scope_id=self._fn_scope_id)
            )
            self._connect(cur_bb, body_entry_bb, EdgeKind.NORMAL)
            b_end, b_env = self._lower_stmts(stmt.body, body_entry_bb, dict(pre_env), loop_ctx)
        finally:
            if body_exc_targets:
                self._active_handlers.pop()
        body_ids = tuple(sorted((set(self._blocks) - before_body) | {body_entry_bb.id}))

        normal_preds: list[tuple[int, dict[str, SSAVar]]] = []
        normal_blocks: list[_MutableBlock] = []
        orelse_entry_id: int | None = None

        if post_body_handlers:
            self._active_handlers.append(post_body_handlers)
        try:
            if not b_end.is_terminated():
                b_end.instrs.append(
                    TryPopInstr(try_id=try_id, location=loc, scope_id=self._fn_scope_id)
                )
                if stmt.orelse:
                    orelse_bb = self._new_block(f"try_else_L{stmt.lineno}")
                    orelse_entry_id = orelse_bb.id
                    b_end.instrs.append(
                        JumpInstr(target_bb=orelse_bb.id, location=loc, scope_id=self._fn_scope_id)
                    )
                    self._connect(b_end, orelse_bb, EdgeKind.NORMAL)
                    o_end, o_env = self._lower_stmts(stmt.orelse, orelse_bb, dict(b_env), loop_ctx)
                    if not o_end.is_terminated():
                        normal_blocks.append(o_end)
                        normal_preds.append((o_end.id, o_env))
                else:
                    normal_blocks.append(b_end)
                    normal_preds.append((b_end.id, b_env))

            for h, hbb in zip(stmt.handlers, handler_bbs):
                h_loc = self._loc(h)
                h_env = dict(pre_env)
                # Conservative summary-edge merge pairing body_entry_bb and b_end
                # rather than every intermediate potentially-raising block.
                # Consumers must not assume strict SSA dominance on these
                # exception-entry PhiInstr nodes.
                body_mod = collect_modified_vars(
                    stmt.body, mod=self.mod, scope_id=self._fn_scope_id
                )
                for mname in sorted(body_mod):
                    if mname in b_env and b_env[mname] != pre_env.get(mname):
                        mv = self._fresh_var(mname)
                        h_env[mname] = mv
                        inc = [(body_entry_bb.id, pre_env[mname])] if mname in pre_env else []
                        inc.append((b_end.id, b_env[mname]))
                        if len(inc) >= 2:
                            hbb.instrs.append(
                                PhiInstr(
                                    target=mv,
                                    incoming=tuple(inc),
                                    location=h_loc,
                                    scope_id=self._fn_scope_id,
                                )
                            )
                exc_reads = self._reads_for(h.type, env=h_env)
                exc_walrus = self._define_walrus_vars(h.type, env=h_env)
                alias_var: SSAVar | None = None
                if h.name is not None:
                    alias_var = self._fresh_var(h.name)
                    h_env[h.name] = alias_var
                hbb.instrs.append(
                    ExceptMatchInstr(
                        try_id=try_id,
                        exc_type=h.type,
                        alias_var=alias_var,
                        is_star=is_star,
                        location=h_loc,
                        reads=exc_reads,
                        scope_id=self._fn_scope_id,
                        walrus_defs=exc_walrus,
                    )
                )
                h_end, h_out_env = self._lower_stmts(h.body, hbb, h_env, loop_ctx)
                if not h_end.is_terminated():
                    normal_blocks.append(h_end)
                    normal_preds.append((h_end.id, h_out_env))
        finally:
            if post_body_handlers:
                self._active_handlers.pop()

        if stmt.finalbody:
            self._cleanups.pop()
            assert finally_exc_bb is not None
            fe_end, _ = self._lower_stmts(stmt.finalbody, finally_exc_bb, dict(pre_env), loop_ctx)
            if not fe_end.is_terminated():
                fe_end.instrs.append(
                    RaiseInstr(
                        exc=None,
                        location=loc,
                        is_finally_reraise=True,
                        scope_id=self._fn_scope_id,
                    )
                )

        finally_normal_entry_id: int | None = None
        if not normal_preds:
            out_bb = b_end if b_end.is_terminated() else (
                handler_bbs[0] if handler_bbs else body_entry_bb
            )
            out_env = pre_env
            exit_id: int | None = None
        else:
            join_bb = self._new_block(f"try_join_L{stmt.lineno}")
            for nb in normal_blocks:
                nb.instrs.append(
                    JumpInstr(target_bb=join_bb.id, location=loc, scope_id=self._fn_scope_id)
                )
                self._connect(nb, join_bb, EdgeKind.NORMAL)
            merged = self._merge_envs(join_bb, normal_preds, pre_env, loc)
            if stmt.finalbody:
                finally_normal_entry_id = join_bb.id
                out_bb, out_env = self._lower_stmts(stmt.finalbody, join_bb, merged, loop_ctx)
                exit_id = None if out_bb.is_terminated() else out_bb.id
            else:
                out_bb, out_env = join_bb, merged
                exit_id = join_bb.id

        self._trys.append(
            TryIR(
                try_id=try_id,
                body_entry_id=body_entry_bb.id,
                body_ids=body_ids,
                handler_entry_ids=tuple(h.id for h in handler_bbs),
                orelse_entry_id=orelse_entry_id,
                finally_normal_entry_id=finally_normal_entry_id,
                finally_exc_entry_id=finally_exc_bb.id if finally_exc_bb is not None else None,
                exit_id=exit_id,
                is_star=is_star,
                node_id=id(stmt),
                location=loc,
                stmt=stmt,
            )
        )
        return (out_bb, out_env)

    def _lower_match(
        self,
        stmt: ast.Match,
        cur_bb: _MutableBlock,
        cur_env: dict[str, SSAVar],
        loop_ctx: _LoopContext | None,
        loc: SourceLocation,
    ) -> tuple[_MutableBlock, dict[str, SSAVar]]:
        self._emit_expr_ghosts(stmt.subject, cur_bb, cur_env)
        subj_reads = self._reads_for(stmt.subject, env=cur_env)
        subj_walrus = self._define_walrus_vars(stmt.subject, env=cur_env)
        pre_env = dict(cur_env)
        subj_srcs = collect_free_reads(stmt.subject)
        live_blocks: list[_MutableBlock] = []
        live_preds: list[tuple[int, dict[str, SSAVar]]] = []
        test_bb = cur_bb

        exhaustive = False
        for idx, case in enumerate(stmt.cases):
            c_loc = self._loc(case.pattern)
            is_wildcard = (
                case.guard is None
                and isinstance(case.pattern, ast.MatchAs)
                and case.pattern.pattern is None
            )
            case_bb = self._new_block(f"match_case_{idx}_L{c_loc.line}")
            fall_bb = None if is_wildcard else self._new_block(f"match_next_{idx}_L{c_loc.line}")
            guard_reads = self._reads_for(case.guard, env=pre_env)
            if idx == 0:
                seen_r = {v.name for v in subj_reads}
                case_reads = (*subj_reads, *(v for v in guard_reads if v.name not in seen_r))
            else:
                case_reads = self._reads_for(stmt.subject, case.guard, env=pre_env)
            case_env = dict(pre_env)
            bound_vars: list[SSAVar] = []
            for pname, _ in collect_pattern_names(case.pattern):
                sv = self._fresh_var(pname)
                case_env[pname] = sv
                bound_vars.append(sv)
            guard_walrus = self._define_walrus_vars(case.guard, env=case_env)
            case_walrus = (*subj_walrus, *guard_walrus) if idx == 0 else guard_walrus
            if case.guard is not None:
                self._walk_expr_ghosts(
                    case.guard, test_bb, case_env, self._fn_scope_id, conditional=True
                )
            test_bb.instrs.append(
                MatchCaseInstr(
                    subject=stmt.subject,
                    pattern=case.pattern,
                    guard=case.guard,
                    bound_vars=tuple(bound_vars),
                    true_bb=case_bb.id,
                    false_bb=case_bb.id if fall_bb is None else fall_bb.id,
                    location=c_loc,
                    reads=case_reads,
                    scope_id=self._fn_scope_id,
                    walrus_defs=case_walrus,
                )
            )
            self._connect(test_bb, case_bb, EdgeKind.MATCH_CASE)
            if fall_bb is not None:
                self._connect(test_bb, fall_bb, EdgeKind.MATCH_FALLTHROUGH)

            for sv in bound_vars:
                case_bb.instrs.append(GhostTaint(target=sv.name, sources=subj_srcs, location=c_loc))
            c_end, c_env = self._lower_stmts(case.body, case_bb, case_env, loop_ctx)
            if not c_end.is_terminated():
                live_blocks.append(c_end)
                live_preds.append((c_end.id, c_env))
            if fall_bb is None:
                exhaustive = True
                break
            test_bb = fall_bb

        if not exhaustive:
            live_blocks.append(test_bb)
            live_preds.append((test_bb.id, dict(pre_env)))

        if not live_preds:
            return (c_end, pre_env)

        join_bb = self._new_block(f"match_join_L{stmt.lineno}")
        for lb in live_blocks:
            lb.instrs.append(
                JumpInstr(target_bb=join_bb.id, location=loc, scope_id=self._fn_scope_id)
            )
            self._connect(lb, join_bb, EdgeKind.NORMAL)
        merged = self._merge_envs(join_bb, live_preds, pre_env, loc)
        return (join_bb, merged)

    def build(self) -> SSACFG:
        entry = self._new_block("entry")
        entry.instrs.append(
            GhostAlloc(
                kind="frame",
                base_bytes=self.mem.base_frame_bytes,
                per_item_bytes=0,
                count_expr=None,
                location=self.fn.location,
            )
        )
        init_env: dict[str, SSAVar] = {}
        for pname, ptype in self.param_types.items():
            init_env[pname] = self._fresh_var(pname, ptype)
        param_vars = dict(init_env)

        end_bb, _ = self._lower_stmts(self.fn.node.body, entry, init_env)
        if not end_bb.is_terminated():
            end_bb.instrs.append(
                ReturnInstr(
                    value=None,
                    location=self.fn.location,
                    is_implicit=True,
                    scope_id=self._fn_scope_id,
                )
            )

        frozen_blocks = {
            bid: BasicBlock(
                id=bid,
                label=bb.label,
                instrs=tuple(bb.instrs),
                preds=tuple(bb.preds),
                succs=tuple(bb.succs),
                edges=tuple(bb.edges),
            )
            for bid, bb in self._blocks.items()
        }
        return SSACFG(
            function=self.fn,
            param_types=MappingProxyType(dict(self.param_types)),
            return_type=self.return_type,
            blocks=MappingProxyType(frozen_blocks),
            entry_id=entry.id,
            loops=tuple(self._loops),
            trys=tuple(self._trys),
            param_vars=MappingProxyType(param_vars),
            local_names=frozenset(self._local_names),
        )
