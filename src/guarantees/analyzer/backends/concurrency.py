"""Thread safety and strict lock-acquisition ordering verifier over SSA CFGs."""

from __future__ import annotations

import ast
import math
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import NamedTuple

from guarantees.analyzer.callgraph import CallGraph
from guarantees.analyzer.exceptions_hierarchy import exception_is_covered, normalize_exc_name
from guarantees.analyzer.ir import (
    AssertInstr,
    AssignInstr,
    AttrSetInstr,
    AugAssignInstr,
    BasicBlock,
    BranchInstr,
    DeleteInstr,
    ExceptMatchInstr,
    ExprInstr,
    ForIterStepInstr,
    FuncOrClassDefInstr,
    ImportInstr,
    IndexSetInstr,
    IntType,
    JumpInstr,
    MatchCaseInstr,
    PhiInstr,
    RaiseInstr,
    ReturnInstr,
    SSACFG,
    ScopeDeclInstr,
    TryIR,
    TryPopInstr,
    TryPushInstr,
    UnpackAssignInstr,
    UnpackTarget,
    UnsupportedStmtInstr,
    WithEnterInstr,
    WithExitInstr,
)
from guarantees.analyzer.lowering import (
    MUTATING_CONTAINER_METHODS,
    collect_walrus_targets,
    lower_to_ssa,
)
from guarantees.analyzer.parser import ParsedFunction, ParsedModule
from guarantees.analyzer.results import (
    CheckResult,
    Counterexample,
    Hint,
    Outcome,
    ProofBasis,
    ReasonCode,
    SourceLocation,
)
from guarantees.analyzer.scope import (
    BindingKind,
    ModuleScope,
    ScopeInfo,
    collect_pattern_names,
    collect_target_names,
    extract_attr_chain,
)
from guarantees.analyzer.stubs import StubRegistry
from guarantees.specs import GuaranteeKind

_MAX_LOCK_DEPTH = 8
_MAX_WORKLIST_FACTOR = 24
_MIN_WORKLIST_STEPS = 128
_DYNAMIC_SENTINEL = "<dynamic>"
_BUILTIN_CONTAINER_TYPE_NAMES: frozenset[str] = frozenset({"list", "dict", "set", "bytearray"})
_IMMUTABLE_PRIMITIVE_TYPES: frozenset[str] = frozenset(
    {
        "int",
        "float",
        "bool",
        "str",
        "bytes",
        "None",
        "NoneType",
        "builtins.int",
        "builtins.float",
        "builtins.bool",
        "builtins.str",
        "builtins.bytes",
    }
)
_TUPLE_TYPE_NAMES: frozenset[str] = frozenset({"tuple", "builtins.tuple", "typing.Tuple"})
_FROZENSET_TYPE_NAMES: frozenset[str] = frozenset(
    {"frozenset", "builtins.frozenset", "typing.FrozenSet"}
)


@dataclass(frozen=True)
class LockEdge:
    """Directed lock-ordering edge ``src -> dst`` attributed to a top-level function key."""

    src: str
    dst: str
    location: SourceLocation
    func_qualname: str
    owner_key: str = ""


@dataclass(frozen=True)
class SharedAccess:
    """Observed read or write to shared mutable state with its must-held lockset."""

    var_name: str
    held_locks: frozenset[str]
    location: SourceLocation
    func_qualname: str
    is_write: bool
    owner_key: str = ""
    under_dynamic_lock: bool = False
    raw_held_locks: frozenset[str] = frozenset()


@dataclass
class _FnConcurrencyData:
    """Per-function concurrency summary.

    Callee-boundary invariant: when merging a callee summary into its caller
    inside ``_scan_expr``, every lock-ID-bearing field (``accesses`` — both
    ``held_locks`` and ``raw_held_locks`` — ``edges``, ``acquired_locks``,
    ``self_deadlocks``, ``multi_instance_deadlocks``, ``unmatched``,
    ``exit_min_depth``, ``exit_max_depth``, ``exc_exit_min_depth``, and
    ``exc_exit_max_depth``) must be mapped back into the caller's lock
    namespace via ``_map_callee_lock_back`` / ``_map_lock_pair_back``.
    (``dynamic_locks`` holds raw expression text, ``spec_violations`` is only
    populated on entrypoints, and ``unsupported`` carries no lock IDs.)
    """

    accesses: list[SharedAccess] = field(default_factory=list)
    edges: list[LockEdge] = field(default_factory=list)
    acquired_locks: set[str] = field(default_factory=set)
    self_deadlocks: list[tuple[str, SourceLocation]] = field(default_factory=list)
    multi_instance_deadlocks: list[tuple[str, str, SourceLocation]] = field(default_factory=list)
    unmatched: list[tuple[str, SourceLocation, str]] = field(default_factory=list)
    dynamic_locks: list[tuple[str, SourceLocation]] = field(default_factory=list)
    spec_violations: list[tuple[str, SourceLocation]] = field(default_factory=list)
    unsupported: list[tuple[ReasonCode, str, SourceLocation]] = field(default_factory=list)
    exit_min_depth: dict[str, int] = field(default_factory=dict)
    exit_max_depth: dict[str, int] = field(default_factory=dict)
    has_normal_exit: bool = False
    exc_exit_min_depth: dict[str, int] = field(default_factory=dict)
    exc_exit_max_depth: dict[str, int] = field(default_factory=dict)
    has_exc_exit: bool = False
    exc_exit_names: set[str] = field(default_factory=set)
    exc_exit_unbounded: bool = False
    exc_exit_loc: SourceLocation | None = None


@dataclass(frozen=True, slots=True)
class _WorkspaceMutexIndex:
    """Workspace-wide mutex registry built strictly from ``threading.Lock`` and ``threading.RLock``."""

    modules_by_name: Mapping[str, ParsedModule]
    global_locks: frozenset[str]  # "mod.LOCK" or "mod.Cls.LOCK"
    reentrant_locks: frozenset[str]  # "mod.RLOCK", "mod.Cls.RLOCK", or "mod.Cls.<inst>.attr"
    instance_mutex_attrs: Mapping[tuple[str, str], Mapping[str, str]]  # (mod, cls) -> {attr: "lock"|"rlock"}
    class_mutex_attrs: Mapping[tuple[str, str], Mapping[str, str]]  # (mod, cls) -> {attr: "lock"|"rlock"}


def _lock_ctor_kind(node: ast.AST, aliases: Mapping[str, str]) -> str | None:
    if not isinstance(node, ast.Call):
        return None
    chain = extract_attr_chain(node.func)
    if chain is None:
        return None
    resolved = aliases.get(chain[0], chain[0])
    full = ".".join([resolved, *chain[1:]])
    if full == "threading.Lock":
        return "lock"
    if full == "threading.RLock":
        return "rlock"
    return None


def _lock_ann_kind(node: ast.AST | None, aliases: Mapping[str, str]) -> str | None:
    if node is None:
        return None
    chain = extract_attr_chain(node)
    if chain is None:
        return None
    resolved = aliases.get(chain[0], chain[0])
    full = ".".join([resolved, *chain[1:]])
    if full == "threading.Lock":
        return "lock"
    if full == "threading.RLock":
        return "rlock"
    return None


def _build_mutex_index(callgraph: CallGraph) -> _WorkspaceMutexIndex:
    modules_by_name: dict[str, ParsedModule] = {}
    global_locks: set[str] = set()
    reentrant_locks: set[str] = set()
    inst_attrs: dict[tuple[str, str], dict[str, str]] = {}
    poisoned_inst_attrs: dict[tuple[str, str], set[str]] = {}
    class_attrs: dict[tuple[str, str], dict[str, str]] = {}
    poisoned_class_attrs: dict[tuple[str, str], set[str]] = {}

    for _, mod in callgraph.functions.values():
        if mod.module_name in modules_by_name:
            continue
        modules_by_name[mod.module_name] = mod
        if mod.scope is None:
            continue
        for lname in mod.scope.lock_globals:
            fq = f"{mod.module_name}.{lname}"
            global_locks.add(fq)
            if lname in mod.scope.reentrant_lock_globals:
                reentrant_locks.add(fq)
        if mod.tree is None:
            continue
        aliases = mod.scope.module_scope().import_aliases
        _scan_class_mutex_attrs(
            mod.tree.body,
            mod.module_name,
            aliases,
            "",
            inst_attrs,
            poisoned_inst_attrs,
            class_attrs,
            poisoned_class_attrs,
        )
        # Reconcile with ModuleScope.reentrant_self_attrs (which clears on non-RLock rebind).
        for cls_name, r_attrs in mod.scope.reentrant_self_attrs.items():
            key = (mod.module_name, cls_name)
            poison = poisoned_inst_attrs.get(key, set())
            for attr in r_attrs:
                if attr not in poison:
                    inst_attrs.setdefault(key, {})[attr] = "rlock"

    for (mname, cls_name), amap in inst_attrs.items():
        for attr, kind in amap.items():
            if kind == "rlock":
                reentrant_locks.add(f"{mname}.{cls_name}.<inst>.{attr}")

    for (mname, cls_name), cmap in class_attrs.items():
        for attr, kind in cmap.items():
            fq = f"{mname}.{cls_name}.{attr}"
            global_locks.add(fq)
            if kind == "rlock":
                reentrant_locks.add(fq)

    return _WorkspaceMutexIndex(
        modules_by_name=modules_by_name,
        global_locks=frozenset(global_locks),
        reentrant_locks=frozenset(reentrant_locks),
        instance_mutex_attrs=inst_attrs,
        class_mutex_attrs=class_attrs,
    )


def _record_mutex_attr_kind(
    attr: str,
    kind: str | None,
    key: tuple[str, str],
    target_map: dict[tuple[str, str], dict[str, str]],
    poisoned: dict[tuple[str, str], set[str]],
) -> None:
    if kind is not None and attr not in poisoned.get(key, ()):
        prev = target_map.setdefault(key, {}).get(attr)
        if prev is None or prev == kind:
            target_map[key][attr] = kind
        else:
            # Reassigned between Lock and RLock -> conservatively non-reentrant mutex.
            target_map[key][attr] = "lock"
    else:
        poisoned.setdefault(key, set()).add(attr)
        target_map.get(key, {}).pop(attr, None)


def _scan_class_mutex_attrs(
    body: list[ast.stmt],
    mod_name: str,
    aliases: Mapping[str, str],
    prefix: str,
    inst_attrs: dict[tuple[str, str], dict[str, str]],
    poisoned: dict[tuple[str, str], set[str]],
    class_attrs: dict[tuple[str, str], dict[str, str]],
    poisoned_class: dict[tuple[str, str], set[str]],
) -> None:
    for stmt in body:
        if not isinstance(stmt, ast.ClassDef):
            continue
        cls_qual = f"{prefix}{stmt.name}"
        key = (mod_name, cls_qual)
        for member in stmt.body:
            if isinstance(member, ast.ClassDef):
                _scan_class_mutex_attrs(
                    [member],
                    mod_name,
                    aliases,
                    f"{cls_qual}.",
                    inst_attrs,
                    poisoned,
                    class_attrs,
                    poisoned_class,
                )
            elif isinstance(member, ast.AnnAssign) and isinstance(member.target, ast.Name):
                if member.value is None:
                    ak = _lock_ann_kind(member.annotation, aliases)
                    if ak is not None and member.target.id not in poisoned.get(key, ()):
                        prev = inst_attrs.setdefault(key, {}).get(member.target.id)
                        if prev is None or prev == ak:
                            inst_attrs[key][member.target.id] = ak
                        else:
                            inst_attrs[key][member.target.id] = "lock"
                else:
                    ck = _lock_ctor_kind(member.value, aliases)
                    if ck is not None:
                        _record_mutex_attr_kind(
                            member.target.id, ck, key, class_attrs, poisoned_class
                        )
                    else:
                        poisoned_class.setdefault(key, set()).add(member.target.id)
                        class_attrs.get(key, {}).pop(member.target.id, None)
                        poisoned.setdefault(key, set()).add(member.target.id)
                        inst_attrs.get(key, {}).pop(member.target.id, None)
            elif isinstance(member, ast.Assign):
                ck = _lock_ctor_kind(member.value, aliases)
                for tgt in member.targets:
                    if isinstance(tgt, ast.Name):
                        _record_mutex_attr_kind(tgt.id, ck, key, class_attrs, poisoned_class)
            elif isinstance(member, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for node in ast.walk(member):
                    if isinstance(node, ast.Assign):
                        lk = _lock_ctor_kind(node.value, aliases)
                        for tgt in node.targets:
                            _record_self_attr_kind(tgt, lk, key, inst_attrs, poisoned)
                    elif isinstance(node, ast.AnnAssign) and node.value is not None:
                        lk = _lock_ctor_kind(node.value, aliases)
                        _record_self_attr_kind(node.target, lk, key, inst_attrs, poisoned)


def _record_self_attr_kind(
    tgt: ast.AST,
    lk: str | None,
    key: tuple[str, str],
    inst_attrs: dict[tuple[str, str], dict[str, str]],
    poisoned: dict[tuple[str, str], set[str]],
) -> None:
    if (
        isinstance(tgt, ast.Attribute)
        and isinstance(tgt.value, ast.Name)
        and tgt.value.id == "self"
    ):
        attr = tgt.attr
        if lk is not None and attr not in poisoned.get(key, ()):
            prev = inst_attrs.setdefault(key, {}).get(attr)
            if prev is None or prev == lk:
                inst_attrs[key][attr] = lk
            else:
                # Reassigned between Lock and RLock -> conservatively non-reentrant mutex.
                inst_attrs[key][attr] = "lock"
        else:
            poisoned.setdefault(key, set()).add(attr)
            inst_attrs.get(key, {}).pop(attr, None)


def _instance_lock_parts(lock_id: str) -> tuple[str, str, str] | None:
    """Split ``'mod.Cls@recv.attr'`` into ``('mod.Cls', 'recv', 'attr')`` if an instance lock."""
    if "@" not in lock_id:
        return None
    cls_part, rest = lock_id.split("@", 1)
    if "." not in rest:
        return None
    recv, attr = rest.split(".", 1)
    return (cls_part, recv, attr)


def _normalize_lock_for_graph(lock_id: str) -> str:
    """Normalize an instance lock ``'mod.Cls@recv.attr'`` to ``'mod.Cls@<inst>.attr'``."""
    parts = _instance_lock_parts(lock_id)
    if parts is not None:
        return f"{parts[0]}@<inst>.{parts[2]}"
    return lock_id


_INSTANCE_SELF_PRESERVING_DECORATORS: frozenset[str] = frozenset(
    {
        "builtins.property",
        "functools.cached_property",
        "typing.override",
        "abc.abstractmethod",
    }
)


def _decorators_preserve_instance_self(
    fn_node: ast.FunctionDef | ast.AsyncFunctionDef,
    scope: ModuleScope | None,
    cls_sid: int | None,
) -> bool:
    """Return True only when every decorator preserves instance ``self`` binding."""
    if not fn_node.decorator_list:
        return True
    if scope is None or cls_sid is None:
        return False
    for dec in fn_node.decorator_list:
        target = dec.func if isinstance(dec, ast.Call) else dec
        ref = scope.resolve_call(target, cls_sid)
        if ref.is_shadowed_builtin or ref.canonical is None:
            return False
        if ref.canonical in _INSTANCE_SELF_PRESERVING_DECORATORS:
            if ref.kind not in ("builtin", "import"):
                return False
            continue
        if ref.kind == "import" and ref.canonical.startswith("guarantees."):
            continue
        return False
    return True


def _has_nested_nonlocal_self(fn_node: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    """Return True if any nested function inside ``fn_node.body`` declares ``nonlocal self``."""
    stack: list[ast.AST] = list(fn_node.body)
    while stack:
        cur = stack.pop()
        if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef)):
            inner_stack: list[ast.AST] = list(cur.body)
            while inner_stack:
                in_node = inner_stack.pop()
                if isinstance(in_node, ast.Nonlocal) and "self" in in_node.names:
                    return True
                inner_stack.extend(ast.iter_child_nodes(in_node))
            continue
        stack.extend(ast.iter_child_nodes(cur))
    return False


def _split_top_level_type_args(text: str) -> list[str] | None:
    """Split comma-separated generic type arguments respecting nested brackets."""
    parts: list[str] = []
    depth = 0
    start = 0
    for i, ch in enumerate(text):
        if ch in "[(":
            depth += 1
        elif ch in "])":
            depth -= 1
            if depth < 0:
                return None
        elif ch == "," and depth == 0:
            parts.append(text[start:i].strip())
            start = i + 1
    if depth != 0:
        return None
    parts.append(text[start:].strip())
    return parts


def _is_known_immutable_type(raw_type: str | None) -> bool:
    """Return True when ``raw_type`` names an immutable primitive or recursively immutable tuple/frozenset."""
    if not raw_type:
        return False
    stripped = raw_type.strip()
    if "[" not in stripped:
        return stripped in _IMMUTABLE_PRIMITIVE_TYPES
    if not stripped.endswith("]"):
        return False
    base, rest = stripped.split("[", 1)
    base = base.strip()
    if base in _TUPLE_TYPE_NAMES:
        inner = rest[:-1].strip()
        if not inner:
            return False
        if inner == "()":
            return True
        args = _split_top_level_type_args(inner)
        if not args:
            return False
        elem_args = [a for a in args if a != "..."]
        if not elem_args or any(not a for a in elem_args):
            return False
        return all(_is_known_immutable_type(a) for a in elem_args)
    if base in _FROZENSET_TYPE_NAMES:
        args = _split_top_level_type_args(rest[:-1].strip())
        return bool(args and len(args) == 1 and args[0] and _is_known_immutable_type(args[0]))
    return base in _IMMUTABLE_PRIMITIVE_TYPES


_IMMUTABLE_RETURNING_BUILTINS: frozenset[str] = frozenset(
    {
        "builtins.len",
        "builtins.int",
        "builtins.float",
        "builtins.bool",
        "builtins.str",
        "builtins.bytes",
    }
)


def _is_immutable_collection_call(
    expr: ast.Call,
    elem_check: Callable[[ast.AST], bool],
    *,
    is_ctor_fn: Callable[[ast.expr], bool],
    is_range_fn: Callable[[ast.expr], bool],
    is_str_or_bytes_expr: Callable[[ast.expr], bool],
) -> bool:
    """Return True when a ``tuple(...)`` or ``frozenset(...)`` call contains only immutable elements."""
    if expr.keywords or not is_ctor_fn(expr.func):
        return False
    if not expr.args:
        return True
    if len(expr.args) != 1:
        return False
    arg = expr.args[0]
    if isinstance(arg, ast.Starred):
        return False
    if isinstance(arg, ast.Call) and is_range_fn(arg.func):
        return True
    if is_str_or_bytes_expr(arg):
        return True
    if isinstance(arg, (ast.List, ast.Tuple, ast.Set)):
        return all(not isinstance(e, ast.Starred) and elem_check(e) for e in arg.elts)
    return False


def _is_builtin_unshadowed(
    cname: str,
    scope: ModuleScope | None,
    scope_id: int | None,
    shadowed_builtins: frozenset[str],
) -> bool:
    if cname in shadowed_builtins:
        return False
    if scope is not None and scope_id is not None:
        return scope.is_builtin_shadowed(cname, scope_id) is None
    return True


def _is_literal_immutable_expr(
    expr: ast.AST,
    *,
    scope: ModuleScope | None = None,
    scope_id: int | None = None,
    shadowed_builtins: frozenset[str] = frozenset(),
) -> bool:
    """Return True for literal or pure-operator expressions that yield immutable values."""
    if isinstance(expr, ast.Constant):
        return True
    if isinstance(expr, ast.UnaryOp) and isinstance(
        expr.op, (ast.UAdd, ast.USub, ast.Invert, ast.Not)
    ):
        return _is_literal_immutable_expr(
            expr.operand,
            scope=scope,
            scope_id=scope_id,
            shadowed_builtins=shadowed_builtins,
        )
    if isinstance(expr, ast.Tuple):
        return all(
            not isinstance(e, ast.Starred)
            and _is_literal_immutable_expr(
                e,
                scope=scope,
                scope_id=scope_id,
                shadowed_builtins=shadowed_builtins,
            )
            for e in expr.elts
        )
    if isinstance(expr, ast.Call):
        return _is_immutable_collection_call(
            expr,
            lambda e: _is_literal_immutable_expr(
                e,
                scope=scope,
                scope_id=scope_id,
                shadowed_builtins=shadowed_builtins,
            ),
            is_ctor_fn=lambda f: (
                isinstance(f, ast.Name)
                and f.id in ("tuple", "frozenset")
                and _is_builtin_unshadowed(f.id, scope, scope_id, shadowed_builtins)
            ),
            is_range_fn=lambda f: (
                isinstance(f, ast.Name)
                and f.id == "range"
                and _is_builtin_unshadowed("range", scope, scope_id, shadowed_builtins)
            ),
            is_str_or_bytes_expr=lambda a: (
                isinstance(a, ast.Constant) and isinstance(a.value, (str, bytes))
            ),
        )
    if isinstance(expr, ast.BinOp):
        return _is_literal_immutable_expr(
            expr.left,
            scope=scope,
            scope_id=scope_id,
            shadowed_builtins=shadowed_builtins,
        ) and _is_literal_immutable_expr(
            expr.right,
            scope=scope,
            scope_id=scope_id,
            shadowed_builtins=shadowed_builtins,
        )
    return False


_IMMUTABLE_BINOPS = (
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.FloorDiv,
    ast.Mod,
    ast.Pow,
    ast.LShift,
    ast.RShift,
    ast.BitOr,
    ast.BitXor,
    ast.BitAnd,
)

_IMMUTABLE_BUILTIN_SHORT_NAMES: frozenset[str] = frozenset(
    name.removeprefix("builtins.") for name in _IMMUTABLE_RETURNING_BUILTINS
)
_SHADOW_TRACKED_BUILTINS: frozenset[str] = _IMMUTABLE_BUILTIN_SHORT_NAMES | frozenset(
    {"tuple", "frozenset", "range"}
)


def _is_immutable_rebind_expr(
    expr: ast.AST,
    self_name: str,
    known_imm_names: frozenset[str] = frozenset(),
    *,
    scope: ModuleScope | None = None,
    scope_id: int | None = None,
    shadowed_builtins: frozenset[str] = frozenset(),
) -> bool:
    """Return True when a rebind of ``self_name`` preserves an immutable value."""
    if isinstance(expr, ast.Name):
        return expr.id == self_name or expr.id in known_imm_names
    if isinstance(expr, ast.Constant):
        return True
    if isinstance(expr, ast.UnaryOp) and isinstance(
        expr.op, (ast.UAdd, ast.USub, ast.Invert, ast.Not)
    ):
        return _is_immutable_rebind_expr(
            expr.operand,
            self_name,
            known_imm_names,
            scope=scope,
            scope_id=scope_id,
            shadowed_builtins=shadowed_builtins,
        )
    if isinstance(expr, ast.Tuple):
        return all(
            not isinstance(e, ast.Starred)
            and _is_immutable_rebind_expr(
                e,
                self_name,
                known_imm_names,
                scope=scope,
                scope_id=scope_id,
                shadowed_builtins=shadowed_builtins,
            )
            for e in expr.elts
        )
    if isinstance(expr, ast.BinOp) and isinstance(expr.op, _IMMUTABLE_BINOPS):
        return _is_immutable_rebind_expr(
            expr.left,
            self_name,
            known_imm_names,
            scope=scope,
            scope_id=scope_id,
            shadowed_builtins=shadowed_builtins,
        ) and _is_immutable_rebind_expr(
            expr.right,
            self_name,
            known_imm_names,
            scope=scope,
            scope_id=scope_id,
            shadowed_builtins=shadowed_builtins,
        )
    if isinstance(expr, ast.Compare):
        return True
    if isinstance(expr, ast.BoolOp):
        return all(
            _is_immutable_rebind_expr(
                v,
                self_name,
                known_imm_names,
                scope=scope,
                scope_id=scope_id,
                shadowed_builtins=shadowed_builtins,
            )
            for v in expr.values
        )
    if isinstance(expr, ast.IfExp):
        return _is_immutable_rebind_expr(
            expr.body,
            self_name,
            known_imm_names,
            scope=scope,
            scope_id=scope_id,
            shadowed_builtins=shadowed_builtins,
        ) and _is_immutable_rebind_expr(
            expr.orelse,
            self_name,
            known_imm_names,
            scope=scope,
            scope_id=scope_id,
            shadowed_builtins=shadowed_builtins,
        )
    if isinstance(expr, ast.Call) and isinstance(expr.func, ast.Name):
        cname = expr.func.id
        if cname in _IMMUTABLE_BUILTIN_SHORT_NAMES:
            return _is_builtin_unshadowed(cname, scope, scope_id, shadowed_builtins)
        if cname in ("tuple", "frozenset"):
            return _is_builtin_unshadowed(
                cname, scope, scope_id, shadowed_builtins
            ) and _is_immutable_collection_call(
                expr,
                lambda e: _is_immutable_rebind_expr(
                    e,
                    self_name,
                    known_imm_names,
                    scope=scope,
                    scope_id=scope_id,
                    shadowed_builtins=shadowed_builtins,
                ),
                is_ctor_fn=lambda _: True,
                is_range_fn=lambda f: (
                    isinstance(f, ast.Name)
                    and f.id == "range"
                    and _is_builtin_unshadowed("range", scope, scope_id, shadowed_builtins)
                ),
                is_str_or_bytes_expr=lambda a: (
                    (isinstance(a, ast.Constant) and isinstance(a.value, (str, bytes)))
                    or (
                        isinstance(a, ast.Call)
                        and isinstance(a.func, ast.Name)
                        and a.func.id in ("str", "bytes")
                        and _is_builtin_unshadowed(a.func.id, scope, scope_id, shadowed_builtins)
                    )
                ),
            )
    return False


_TYPE_ALIAS_NODE: type[ast.AST] | None = getattr(ast, "TypeAlias", None)

# Immutability proving uses ModuleScope binding kinds as the fail-closed
# structural gate for non-value bindings (def, class, import, with, except,
# match, del, type params) and inspects only each function's own scope rather
# than enumerating arbitrary AST statements across nested scopes.
_ALLOWED_IMMUTABLE_BINDING_KINDS: frozenset[BindingKind] = frozenset(
    {
        BindingKind.ASSIGN,
        BindingKind.ANN_ASSIGN,
        BindingKind.AUG_ASSIGN,
        BindingKind.WALRUS,
    }
)
_ALLOWED_LOCAL_IMMUTABLE_BINDING_KINDS: frozenset[BindingKind] = (
    _ALLOWED_IMMUTABLE_BINDING_KINDS | {BindingKind.PARAM, BindingKind.FOR_TARGET}
)


def _collect_local_immutable_names(
    fn_node: ast.FunctionDef | ast.AsyncFunctionDef,
    *,
    scope: ModuleScope | None = None,
    scope_id: int | None = None,
) -> frozenset[str]:
    """Compute local variable and parameter names in ``fn_node`` proven to hold immutable values."""
    param_imm: set[str] = set()
    param_all: set[str] = set()
    all_args = [
        *fn_node.args.posonlyargs,
        *fn_node.args.args,
        *fn_node.args.kwonlyargs,
    ]
    for arg in all_args:
        param_all.add(arg.arg)
        if arg.annotation is not None and _is_known_immutable_type(ast.unparse(arg.annotation)):
            param_imm.add(arg.arg)

    shadowed_builtins: set[str] = param_all & _SHADOW_TRACKED_BUILTINS
    bindings: dict[str, list[ast.expr | tuple[str, ...]]] = {}
    declared_nonlocal_or_global: set[str] = set()
    disallowed_by_scope: set[str] = set()

    if scope is not None and scope_id is not None and scope_id in scope.scopes:
        fn_scope = scope.scopes[scope_id]
        declared_nonlocal_or_global.update(fn_scope.globals_declared)
        declared_nonlocal_or_global.update(fn_scope.nonlocals_declared)
        for bname, recs in fn_scope.bindings.items():
            if any(b.kind not in _ALLOWED_LOCAL_IMMUTABLE_BINDING_KINDS for b in recs):
                disallowed_by_scope.add(bname)

    def _add_binding(name: str, val: ast.expr | tuple[str, ...]) -> None:
        bindings.setdefault(name, []).append(val)
        if name in _SHADOW_TRACKED_BUILTINS:
            shadowed_builtins.add(name)

    def _scan_expr_walrus(expr: ast.AST | None) -> None:
        if expr is None:
            return
        for ne in collect_walrus_targets(expr):
            _add_binding(ne.target.id, ne.value)

    def _collect_nested_nonlocals(stmts: Sequence[ast.stmt]) -> None:
        for nested_stmt in stmts:
            for node in ast.walk(nested_stmt):
                if isinstance(node, ast.Nonlocal):
                    declared_nonlocal_or_global.update(node.names)

    def _walk_body(nodes: Sequence[ast.stmt]) -> None:
        for stmt in nodes:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for dec in stmt.decorator_list:
                    _scan_expr_walrus(dec)
                for d in stmt.args.defaults:
                    _scan_expr_walrus(d)
                for d in stmt.args.kw_defaults:
                    _scan_expr_walrus(d)
                _collect_nested_nonlocals(stmt.body)
                _add_binding(stmt.name, ("unknown",))
                continue
            if isinstance(stmt, ast.ClassDef):
                for dec in stmt.decorator_list:
                    _scan_expr_walrus(dec)
                for base in stmt.bases:
                    _scan_expr_walrus(base)
                for kw in stmt.keywords:
                    _scan_expr_walrus(kw.value)
                _collect_nested_nonlocals(stmt.body)
                _add_binding(stmt.name, ("unknown",))
                continue
            if isinstance(stmt, (ast.Global, ast.Nonlocal)):
                declared_nonlocal_or_global.update(stmt.names)
                continue
            if isinstance(stmt, ast.Assign):
                _scan_expr_walrus(stmt.value)
                for t in stmt.targets:
                    _scan_expr_walrus(t)
                if len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
                    _add_binding(stmt.targets[0].id, stmt.value)
                else:
                    for t in stmt.targets:
                        for tname, _ in collect_target_names(t):
                            _add_binding(tname, ("unknown",))
                continue
            if isinstance(stmt, ast.AnnAssign):
                _scan_expr_walrus(stmt.target)
                _scan_expr_walrus(stmt.value)
                if isinstance(stmt.target, ast.Name):
                    if stmt.value is not None:
                        _add_binding(stmt.target.id, stmt.value)
                    elif not _is_known_immutable_type(ast.unparse(stmt.annotation)):
                        _add_binding(stmt.target.id, ("unknown",))
                continue
            if isinstance(stmt, ast.AugAssign):
                _scan_expr_walrus(stmt.target)
                _scan_expr_walrus(stmt.value)
                if isinstance(stmt.target, ast.Name):
                    if isinstance(stmt.op, _IMMUTABLE_BINOPS):
                        _add_binding(stmt.target.id, stmt.value)
                    else:
                        _add_binding(stmt.target.id, ("unknown",))
                continue
            if isinstance(stmt, ast.Expr):
                _scan_expr_walrus(stmt.value)
                continue
            if isinstance(stmt, ast.Return):
                _scan_expr_walrus(stmt.value)
                continue
            if isinstance(stmt, ast.Assert):
                _scan_expr_walrus(stmt.test)
                _scan_expr_walrus(stmt.msg)
                continue
            if isinstance(stmt, ast.Raise):
                _scan_expr_walrus(stmt.exc)
                _scan_expr_walrus(stmt.cause)
                continue
            if isinstance(stmt, ast.Import):
                for alias in stmt.names:
                    _add_binding(alias.asname or alias.name.split(".", 1)[0], ("unknown",))
                continue
            if isinstance(stmt, ast.ImportFrom):
                for alias in stmt.names:
                    if alias.name != "*":
                        _add_binding(alias.asname or alias.name, ("unknown",))
                continue
            if _TYPE_ALIAS_NODE is not None and isinstance(stmt, _TYPE_ALIAS_NODE):
                if isinstance(stmt.name, ast.Name):
                    _add_binding(stmt.name.id, ("unknown",))
                continue
            if isinstance(stmt, ast.Delete):
                for t in stmt.targets:
                    _scan_expr_walrus(t)
                    for tname, _ in collect_target_names(t):
                        _add_binding(tname, ("unknown",))
                continue
            if isinstance(stmt, (ast.For, ast.AsyncFor)):
                _scan_expr_walrus(stmt.iter)
                _scan_expr_walrus(stmt.target)
                is_range_call = (
                    isinstance(stmt.iter, ast.Call)
                    and isinstance(stmt.iter.func, ast.Name)
                    and stmt.iter.func.id == "range"
                )
                if is_range_call and isinstance(stmt.target, ast.Name):
                    _add_binding(stmt.target.id, ("range_target",))
                else:
                    for tname, _ in collect_target_names(stmt.target):
                        _add_binding(tname, ("unknown",))
                _walk_body(stmt.body)
                _walk_body(stmt.orelse)
                continue
            if isinstance(stmt, ast.If):
                _scan_expr_walrus(stmt.test)
                _walk_body(stmt.body)
                _walk_body(stmt.orelse)
                continue
            if isinstance(stmt, ast.While):
                _scan_expr_walrus(stmt.test)
                _walk_body(stmt.body)
                _walk_body(stmt.orelse)
                continue
            if isinstance(stmt, (ast.With, ast.AsyncWith)):
                for item in stmt.items:
                    _scan_expr_walrus(item.context_expr)
                    if item.optional_vars is not None:
                        _scan_expr_walrus(item.optional_vars)
                        for tname, _ in collect_target_names(item.optional_vars):
                            _add_binding(tname, ("unknown",))
                _walk_body(stmt.body)
                continue
            if isinstance(stmt, ast.Try):
                _walk_body(stmt.body)
                for h in stmt.handlers:
                    _scan_expr_walrus(h.type)
                    if h.name is not None:
                        _add_binding(h.name, ("unknown",))
                    _walk_body(h.body)
                _walk_body(stmt.orelse)
                _walk_body(stmt.finalbody)
                continue
            if isinstance(stmt, ast.Match):
                _scan_expr_walrus(stmt.subject)
                for case in stmt.cases:
                    for pname, _ in collect_pattern_names(case.pattern):
                        _add_binding(pname, ("unknown",))
                    _scan_expr_walrus(case.guard)
                    _walk_body(case.body)
                continue
            if hasattr(ast, "TryStar") and isinstance(stmt, ast.TryStar):
                _walk_body(stmt.body)
                for h in stmt.handlers:
                    _scan_expr_walrus(h.type)
                    if h.name is not None:
                        _add_binding(h.name, ("unknown",))
                    _walk_body(h.body)
                _walk_body(stmt.orelse)
                _walk_body(stmt.finalbody)

    _walk_body(fn_node.body)

    frozen_shadowed = frozenset(shadowed_builtins)
    range_is_builtin = _is_builtin_unshadowed("range", scope, scope_id, frozen_shadowed)

    def _entry_is_imm(
        entry: ast.expr | tuple[str, ...], self_name: str, cur_imm: frozenset[str]
    ) -> bool:
        if isinstance(entry, tuple):
            return entry == ("range_target",) and range_is_builtin
        return _is_immutable_rebind_expr(
            entry,
            self_name,
            cur_imm,
            scope=scope,
            scope_id=scope_id,
            shadowed_builtins=frozen_shadowed,
        )

    known: set[str] = set(param_imm - set(bindings.keys()))
    known -= disallowed_by_scope
    known -= declared_nonlocal_or_global
    # Include annotated params only if all in-body rebinds also preserve immutability.
    candidates: set[str] = (param_imm | set(bindings.keys())) - declared_nonlocal_or_global
    candidates -= disallowed_by_scope
    # Any unannotated parameter cannot be proven immutable even if locally overwritten later.
    candidates -= param_all - param_imm
    changed = True
    while changed:
        changed = False
        frozen = frozenset(known)
        for name in candidates - known:
            bs = bindings.get(name, [])
            if not bs:
                continue
            has_base = any(
                not isinstance(b, ast.Name) or b.id != name for b in bs
            ) or name in param_imm
            if has_base and all(_entry_is_imm(b, name, frozen) for b in bs):
                known.add(name)
                changed = True
    return frozenset(known)


def _iter_direct_scope_stmts(stmts: Sequence[ast.stmt]) -> Iterator[ast.stmt]:
    """Yield statements executing directly in the enclosing lexical scope.

    Descends into compound statement blocks while stopping before nested
    ``FunctionDef``, ``AsyncFunctionDef``, and ``ClassDef`` bodies (yielding
    the header node itself so its bound name and header expressions remain
    checked in the enclosing scope).
    """
    for stmt in stmts:
        yield stmt
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        if isinstance(stmt, (ast.If, ast.For, ast.AsyncFor, ast.While)):
            yield from _iter_direct_scope_stmts(stmt.body)
            yield from _iter_direct_scope_stmts(stmt.orelse)
        elif isinstance(stmt, (ast.With, ast.AsyncWith)):
            yield from _iter_direct_scope_stmts(stmt.body)
        elif isinstance(stmt, ast.Try) or (
            hasattr(ast, "TryStar") and isinstance(stmt, ast.TryStar)
        ):
            yield from _iter_direct_scope_stmts(stmt.body)
            for handler in stmt.handlers:
                yield from _iter_direct_scope_stmts(handler.body)
            yield from _iter_direct_scope_stmts(stmt.orelse)
            yield from _iter_direct_scope_stmts(stmt.finalbody)
        elif isinstance(stmt, ast.Match):
            for case in stmt.cases:
                yield from _iter_direct_scope_stmts(case.body)


def _iter_direct_stmt_walrus(stmt: ast.stmt) -> Iterator[ast.NamedExpr]:
    """Yield walrus targets bound in the enclosing scope by ``stmt``'s own expressions."""
    if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
        for dec in stmt.decorator_list:
            yield from collect_walrus_targets(dec)
        for d in stmt.args.defaults:
            yield from collect_walrus_targets(d)
        for d in stmt.args.kw_defaults:
            if d is not None:
                yield from collect_walrus_targets(d)
        return
    if isinstance(stmt, ast.ClassDef):
        for dec in stmt.decorator_list:
            yield from collect_walrus_targets(dec)
        for base in stmt.bases:
            yield from collect_walrus_targets(base)
        for kw in stmt.keywords:
            yield from collect_walrus_targets(kw.value)
        return
    if isinstance(stmt, ast.Assign):
        yield from collect_walrus_targets(stmt.value)
        for t in stmt.targets:
            yield from collect_walrus_targets(t)
    elif isinstance(stmt, ast.AnnAssign):
        yield from collect_walrus_targets(stmt.target)
        if stmt.value is not None:
            yield from collect_walrus_targets(stmt.value)
    elif isinstance(stmt, ast.AugAssign):
        yield from collect_walrus_targets(stmt.target)
        yield from collect_walrus_targets(stmt.value)
    elif isinstance(stmt, ast.Expr):
        yield from collect_walrus_targets(stmt.value)
    elif isinstance(stmt, ast.Return):
        if stmt.value is not None:
            yield from collect_walrus_targets(stmt.value)
    elif isinstance(stmt, ast.Assert):
        yield from collect_walrus_targets(stmt.test)
        if stmt.msg is not None:
            yield from collect_walrus_targets(stmt.msg)
    elif isinstance(stmt, ast.Raise):
        if stmt.exc is not None:
            yield from collect_walrus_targets(stmt.exc)
        if stmt.cause is not None:
            yield from collect_walrus_targets(stmt.cause)
    elif isinstance(stmt, ast.Delete):
        for t in stmt.targets:
            yield from collect_walrus_targets(t)
    elif isinstance(stmt, (ast.If, ast.While)):
        yield from collect_walrus_targets(stmt.test)
    elif isinstance(stmt, (ast.For, ast.AsyncFor)):
        yield from collect_walrus_targets(stmt.iter)
        yield from collect_walrus_targets(stmt.target)
    elif isinstance(stmt, (ast.With, ast.AsyncWith)):
        for item in stmt.items:
            yield from collect_walrus_targets(item.context_expr)
            if item.optional_vars is not None:
                yield from collect_walrus_targets(item.optional_vars)
    elif isinstance(stmt, ast.Try) or (
        hasattr(ast, "TryStar") and isinstance(stmt, ast.TryStar)
    ):
        for h in stmt.handlers:
            if h.type is not None:
                yield from collect_walrus_targets(h.type)
    elif isinstance(stmt, ast.Match):
        yield from collect_walrus_targets(stmt.subject)
        for case in stmt.cases:
            if case.guard is not None:
                yield from collect_walrus_targets(case.guard)


def _target_writes_module_attr(
    target: ast.AST,
    oscope: ModuleScope,
    scope_id: int,
    target_mod_name: str,
    attr_name: str,
) -> bool:
    if isinstance(target, ast.Attribute):
        chain = extract_attr_chain(target)
        if chain is not None and len(chain) >= 2 and chain[-1] == attr_name:
            root = chain[0]
            bind_sid = oscope.resolve_binding_scope(root, scope_id)
            if bind_sid is not None:
                recs = oscope.scopes[bind_sid].bindings.get(root, ())
                for rec in recs:
                    if rec.kind not in (BindingKind.IMPORT, BindingKind.IMPORT_FROM):
                        continue
                    if rec.import_target is None:
                        continue
                    resolved = ".".join([rec.import_target, *chain[1:-1]])
                    if resolved == target_mod_name:
                        return True
        return False
    if isinstance(target, (ast.Tuple, ast.List)):
        return any(
            _target_writes_module_attr(elt, oscope, scope_id, target_mod_name, attr_name)
            for elt in target.elts
        )
    if isinstance(target, ast.Starred):
        return _target_writes_module_attr(
            target.value, oscope, scope_id, target_mod_name, attr_name
        )
    return False


def _tree_writes_module_attr(
    tree: ast.Module,
    oscope: ModuleScope,
    target_mod_name: str,
    attr_name: str,
) -> bool:
    stack: list[tuple[ast.AST, int]] = [(tree, id(tree))]
    while stack:
        node, sid = stack.pop()
        cur_sid = id(node) if id(node) in oscope.scopes else sid
        if isinstance(node, ast.Assign):
            if any(
                _target_writes_module_attr(t, oscope, cur_sid, target_mod_name, attr_name)
                for t in node.targets
            ):
                return True
        elif isinstance(node, ast.AnnAssign):
            if node.value is not None and _target_writes_module_attr(
                node.target, oscope, cur_sid, target_mod_name, attr_name
            ):
                return True
        elif isinstance(node, ast.AugAssign):
            if _target_writes_module_attr(
                node.target, oscope, cur_sid, target_mod_name, attr_name
            ):
                return True
        elif isinstance(node, ast.Delete):
            if any(
                _target_writes_module_attr(t, oscope, cur_sid, target_mod_name, attr_name)
                for t in node.targets
            ):
                return True
        elif isinstance(node, (ast.For, ast.AsyncFor)):
            if _target_writes_module_attr(
                node.target, oscope, cur_sid, target_mod_name, attr_name
            ):
                return True
        elif isinstance(node, (ast.With, ast.AsyncWith)):
            if any(
                item.optional_vars is not None
                and _target_writes_module_attr(
                    item.optional_vars, oscope, cur_sid, target_mod_name, attr_name
                )
                for item in node.items
            ):
                return True
        elif isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            if any(
                _target_writes_module_attr(
                    gen.target, oscope, cur_sid, target_mod_name, attr_name
                )
                for gen in node.generators
            ):
                return True
        for child in ast.iter_child_nodes(node):
            stack.append((child, cur_sid))
    return False


def _has_cross_module_attr_write(
    name: str,
    target_mod: ParsedModule,
    modules_by_name: Mapping[str, ParsedModule] | None,
) -> bool:
    """Return True if another module imports ``target_mod`` and writes to ``<alias>.<name>``."""
    if not modules_by_name:
        return False
    target_name = target_mod.module_name
    for omod in modules_by_name.values():
        if omod is target_mod or omod.module_name == target_name:
            continue
        if omod.scope is None or omod.tree is None:
            continue
        oscope = omod.scope
        has_candidate_import = any(
            rec.kind in (BindingKind.IMPORT, BindingKind.IMPORT_FROM)
            and rec.import_target is not None
            and (
                rec.import_target == target_name
                or target_name.startswith(f"{rec.import_target}.")
            )
            for sc in oscope.scopes.values()
            for recs in sc.bindings.values()
            for rec in recs
        )
        if not has_candidate_import:
            continue
        if _tree_writes_module_attr(omod.tree, oscope, target_name, name):
            return True
    return False


def _is_global_init_immutable(
    name: str,
    mod: ParsedModule,
    *,
    modules_by_name: Mapping[str, ParsedModule] | None = None,
) -> bool:
    """Return True when module-level binding ``name`` is initialized to (and only rebound as) an immutable value.

    Convergence invariant: rely on ``ModuleScope`` ``BindingRecord`` kinds as the
    single source of truth for non-value bindings (``def``, ``class``, ``import``,
    ``for``, ``with``, ``except``, ``match``, ``del``, type params) plus a
    cross-module attribute write scan, rather than enumerating AST statement
    kinds ad hoc.
    """
    if mod.tree is None:
        return False
    mod_scope = mod.scope
    mod_sid = mod_scope.module_scope_id if mod_scope is not None else None
    if mod_scope is not None:
        for rec in mod_scope.module_scope().bindings.get(name, ()):
            if rec.kind not in _ALLOWED_IMMUTABLE_BINDING_KINDS:
                return False
        for sc in mod_scope.scopes.values():
            if name in sc.globals_declared:
                for rec in sc.bindings.get(name, ()):
                    if rec.kind not in _ALLOWED_IMMUTABLE_BINDING_KINDS:
                        return False
    if _has_cross_module_attr_write(name, mod, modules_by_name):
        return False
    saw_assign = False
    rebound_mutable = False

    def _scan_expr_walrus(expr: ast.AST | None) -> None:
        nonlocal saw_assign, rebound_mutable
        if expr is None or rebound_mutable:
            return
        for ne in collect_walrus_targets(expr):
            if ne.target.id == name:
                saw_assign = True
                if not _is_literal_immutable_expr(ne.value, scope=mod_scope, scope_id=mod_sid):
                    rebound_mutable = True
                    return

    def _scan_mod_stmts(stmts: Sequence[ast.stmt]) -> None:
        nonlocal saw_assign, rebound_mutable
        for stmt in stmts:
            if rebound_mutable:
                return
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for dec in stmt.decorator_list:
                    _scan_expr_walrus(dec)
                for d in stmt.args.defaults:
                    _scan_expr_walrus(d)
                for d in stmt.args.kw_defaults:
                    _scan_expr_walrus(d)
                if stmt.name == name:
                    rebound_mutable = True
                continue
            if isinstance(stmt, ast.ClassDef):
                for dec in stmt.decorator_list:
                    _scan_expr_walrus(dec)
                for base in stmt.bases:
                    _scan_expr_walrus(base)
                for kw in stmt.keywords:
                    _scan_expr_walrus(kw.value)
                if stmt.name == name:
                    rebound_mutable = True
                continue
            if isinstance(stmt, ast.Assign):
                _scan_expr_walrus(stmt.value)
                hits = False
                for t in stmt.targets:
                    _scan_expr_walrus(t)
                    if isinstance(t, ast.Name) and t.id == name:
                        hits = True
                    elif any(tname == name for tname, _ in collect_target_names(t)):
                        rebound_mutable = True
                        return
                if hits:
                    saw_assign = True
                    if not _is_literal_immutable_expr(
                        stmt.value, scope=mod_scope, scope_id=mod_sid
                    ):
                        rebound_mutable = True
                        return
            elif isinstance(stmt, ast.AnnAssign):
                _scan_expr_walrus(stmt.target)
                _scan_expr_walrus(stmt.value)
                if isinstance(stmt.target, ast.Name) and stmt.target.id == name:
                    saw_assign = True
                    if stmt.value is not None:
                        if not _is_literal_immutable_expr(
                            stmt.value, scope=mod_scope, scope_id=mod_sid
                        ):
                            rebound_mutable = True
                            return
                    elif not _is_known_immutable_type(ast.unparse(stmt.annotation)):
                        rebound_mutable = True
                        return
            elif isinstance(stmt, ast.AugAssign):
                _scan_expr_walrus(stmt.target)
                _scan_expr_walrus(stmt.value)
                if isinstance(stmt.target, ast.Name) and stmt.target.id == name:
                    if not isinstance(stmt.op, _IMMUTABLE_BINOPS) or not _is_literal_immutable_expr(
                        stmt.value, scope=mod_scope, scope_id=mod_sid
                    ):
                        rebound_mutable = True
                        return
            elif isinstance(stmt, ast.If):
                _scan_expr_walrus(stmt.test)
                _scan_mod_stmts(stmt.body)
                _scan_mod_stmts(stmt.orelse)
            elif isinstance(stmt, (ast.For, ast.AsyncFor)):
                _scan_expr_walrus(stmt.iter)
                _scan_expr_walrus(stmt.target)
                if any(tname == name for tname, _ in collect_target_names(stmt.target)):
                    rebound_mutable = True
                    return
                _scan_mod_stmts(stmt.body)
                _scan_mod_stmts(stmt.orelse)
            elif isinstance(stmt, ast.While):
                _scan_expr_walrus(stmt.test)
                _scan_mod_stmts(stmt.body)
                _scan_mod_stmts(stmt.orelse)
            elif isinstance(stmt, (ast.With, ast.AsyncWith)):
                for item in stmt.items:
                    _scan_expr_walrus(item.context_expr)
                    if item.optional_vars is not None:
                        _scan_expr_walrus(item.optional_vars)
                        if any(tname == name for tname, _ in collect_target_names(item.optional_vars)):
                            rebound_mutable = True
                            return
                _scan_mod_stmts(stmt.body)
            elif isinstance(stmt, ast.Try) or (hasattr(ast, "TryStar") and isinstance(stmt, ast.TryStar)):
                _scan_mod_stmts(stmt.body)
                for h in stmt.handlers:
                    _scan_expr_walrus(h.type)
                    if h.name == name:
                        rebound_mutable = True
                        return
                    _scan_mod_stmts(h.body)
                _scan_mod_stmts(stmt.orelse)
                _scan_mod_stmts(stmt.finalbody)
            elif isinstance(stmt, ast.Match):
                _scan_expr_walrus(stmt.subject)
                for case in stmt.cases:
                    if any(pname == name for pname, _ in collect_pattern_names(case.pattern)):
                        rebound_mutable = True
                        return
                    _scan_expr_walrus(case.guard)
                    _scan_mod_stmts(case.body)
            elif isinstance(stmt, ast.Expr):
                _scan_expr_walrus(stmt.value)
            elif isinstance(stmt, ast.Assert):
                _scan_expr_walrus(stmt.test)
                _scan_expr_walrus(stmt.msg)
            elif isinstance(stmt, ast.Raise):
                _scan_expr_walrus(stmt.exc)
                _scan_expr_walrus(stmt.cause)
            elif isinstance(stmt, ast.Delete):
                for t in stmt.targets:
                    _scan_expr_walrus(t)
            elif isinstance(stmt, (ast.Import, ast.ImportFrom)):
                for alias in stmt.names:
                    bound = alias.asname or alias.name.split(".", 1)[0]
                    if bound == name:
                        rebound_mutable = True
                        return

    _scan_mod_stmts(mod.tree.body)
    if rebound_mutable or not saw_assign:
        return False
    for node in ast.walk(mod.tree):
        if isinstance(node, ast.ClassDef):
            cls_declares_global = (
                name in mod_scope.scopes[id(node)].globals_declared
                if mod_scope is not None and id(node) in mod_scope.scopes
                else any(
                    isinstance(sub, ast.Global) and name in sub.names
                    for sub in _iter_direct_scope_stmts(node.body)
                )
            )
            if cls_declares_global:
                return False
            continue
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        direct_stmts = list(_iter_direct_scope_stmts(node.body))
        if mod_scope is not None and id(node) in mod_scope.scopes:
            fn_scope = mod_scope.scopes[id(node)]
            declares_global = name in fn_scope.globals_declared
        else:
            fn_scope = None
            declares_global = any(
                isinstance(sub, ast.Global) and name in sub.names
                for sub in direct_stmts
            )
        if not declares_global:
            continue
        if fn_scope is not None:
            for rec in fn_scope.bindings.get(name, ()):
                if rec.kind not in _ALLOWED_IMMUTABLE_BINDING_KINDS:
                    return False
        fn_sid = id(node) if fn_scope is not None else mod_sid
        local_imm = _collect_local_immutable_names(node, scope=mod_scope, scope_id=fn_sid)
        for sub in direct_stmts:
            for ne in _iter_direct_stmt_walrus(sub):
                if ne.target.id == name and not _is_immutable_rebind_expr(
                    ne.value, name, local_imm, scope=mod_scope, scope_id=fn_sid
                ):
                    return False
            if isinstance(sub, ast.Assign):
                if any(tname == name for t in sub.targets for tname, _ in collect_target_names(t)):
                    if not (
                        len(sub.targets) == 1
                        and isinstance(sub.targets[0], ast.Name)
                        and _is_immutable_rebind_expr(
                            sub.value, name, local_imm, scope=mod_scope, scope_id=fn_sid
                        )
                    ):
                        return False
            elif isinstance(sub, ast.AnnAssign) and isinstance(sub.target, ast.Name) and sub.target.id == name:
                if sub.value is not None and not _is_immutable_rebind_expr(
                    sub.value, name, local_imm, scope=mod_scope, scope_id=fn_sid
                ):
                    return False
            elif isinstance(sub, ast.AugAssign) and isinstance(sub.target, ast.Name) and sub.target.id == name:
                if not isinstance(sub.op, _IMMUTABLE_BINOPS) or not _is_immutable_rebind_expr(
                    sub.value, name, local_imm, scope=mod_scope, scope_id=fn_sid
                ):
                    return False
            elif isinstance(sub, ast.Match):
                for case in sub.cases:
                    if any(pname == name for pname, _ in collect_pattern_names(case.pattern)):
                        return False
            elif isinstance(sub, (ast.For, ast.AsyncFor)):
                if any(tname == name for tname, _ in collect_target_names(sub.target)):
                    return False
            elif isinstance(sub, (ast.With, ast.AsyncWith)):
                for item in sub.items:
                    if item.optional_vars is not None and any(
                        tname == name for tname, _ in collect_target_names(item.optional_vars)
                    ):
                        return False
            elif isinstance(sub, ast.Try) or (
                hasattr(ast, "TryStar") and isinstance(sub, ast.TryStar)
            ):
                if any(h.name == name for h in sub.handlers):
                    return False
            elif isinstance(sub, (ast.Import, ast.ImportFrom)):
                for alias in sub.names:
                    bound = alias.asname or alias.name.split(".", 1)[0]
                    if bound == name:
                        return False
            elif isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and sub.name == name:
                return False
            elif _TYPE_ALIAS_NODE is not None and isinstance(sub, _TYPE_ALIAS_NODE):
                if isinstance(sub.name, ast.Name) and sub.name.id == name:
                    return False
    return True


def _find_class_def(body: Sequence[ast.stmt], qual_name: str) -> ast.ClassDef | None:
    parts = qual_name.split(".")
    cur_body = body
    found: ast.ClassDef | None = None
    for part in parts:
        found = next(
            (s for s in cur_body if isinstance(s, ast.ClassDef) and s.name == part),
            None,
        )
        if found is None:
            return None
        cur_body = found.body
    return found


def _iter_direct_ast_nodes(stmts: Sequence[ast.stmt]) -> Iterator[ast.AST]:
    """Yield AST nodes executing directly in the enclosing lexical scope.

    Stops before descending into nested ``FunctionDef``, ``AsyncFunctionDef``,
    and ``ClassDef`` bodies while still yielding their header expressions
    (decorators, defaults, bases, and class keywords).
    """
    stack: list[ast.AST] = list(stmts)
    while stack:
        node = stack.pop()
        yield node
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            stack.extend(node.decorator_list)
            stack.extend(node.args.defaults)
            stack.extend(d for d in node.args.kw_defaults if d is not None)
            continue
        if isinstance(node, ast.ClassDef):
            stack.extend(node.decorator_list)
            stack.extend(node.bases)
            stack.extend(kw.value for kw in node.keywords)
            continue
        stack.extend(ast.iter_child_nodes(node))


def _is_self_attr_binop_update(
    target: ast.Attribute,
    value: ast.expr,
    attr: str,
    local_imm: frozenset[str],
    *,
    scope: ModuleScope | None,
    scope_id: int | None,
) -> bool:
    """Return True for ``self.<attr> = self.<attr> <op> <imm>`` (or commuted operands)."""
    if not (isinstance(target.value, ast.Name) and target.value.id == "self"):
        return False
    if not (isinstance(value, ast.BinOp) and isinstance(value.op, _IMMUTABLE_BINOPS)):
        return False

    def _is_self_attr(node: ast.expr) -> bool:
        return (
            isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Name)
            and node.value.id == "self"
            and node.attr == attr
        )

    if _is_self_attr(value.left) and _is_immutable_rebind_expr(
        value.right, "", local_imm, scope=scope, scope_id=scope_id
    ):
        return True
    if _is_self_attr(value.right) and _is_immutable_rebind_expr(
        value.left, "", local_imm, scope=scope, scope_id=scope_id
    ):
        return True
    return False


def _class_enclosing_scope_id(cls_node: ast.ClassDef, cmod: ParsedModule) -> int | None:
    cscope = cmod.scope
    if cscope is None:
        return None
    cls_scope = cscope.scopes.get(id(cls_node))
    if cls_scope is not None and cls_scope.parent_id is not None:
        return cls_scope.parent_id
    return cscope.module_scope_id


def _resolve_canonical_class(
    canonical: str,
    mutex_index: _WorkspaceMutexIndex,
) -> tuple[ast.ClassDef, ParsedModule] | None:
    """Resolve a dotted canonical name to a workspace ``(ClassDef, ParsedModule)``."""
    if canonical in mutex_index.modules_by_name:
        return None
    parts = canonical.split(".")
    for idx in range(len(parts) - 1, 0, -1):
        mod_name = ".".join(parts[:idx])
        target_mod = mutex_index.modules_by_name.get(mod_name)
        if target_mod is not None and target_mod.tree is not None:
            target_cls = _find_class_def(target_mod.tree.body, ".".join(parts[idx:]))
            if target_cls is not None:
                return target_cls, target_mod
            return None
    return None


def _unique_top_level_class(mod: ParsedModule, name: str) -> ast.ClassDef | None:
    """Return the unique module-level ``ClassDef`` named ``name`` if not rebound."""
    if mod.tree is None:
        return None
    matches = [s for s in mod.tree.body if isinstance(s, ast.ClassDef) and s.name == name]
    if len(matches) != 1:
        return None
    if mod.scope is not None:
        recs = mod.scope.module_scope().bindings.get(name, ())
        if len(recs) != 1 or recs[0].kind is not BindingKind.CLASS:
            return None
    return matches[0]


def _resolve_base_class(
    base: ast.expr,
    cmod: ParsedModule,
    parent_sid: int,
    mutex_index: _WorkspaceMutexIndex,
) -> tuple[ast.ClassDef, ParsedModule] | None:
    """Resolve a single class base expression to ``(ClassDef, ParsedModule)``, or None."""
    cscope = cmod.scope
    if cscope is None:
        return None
    if isinstance(base, ast.Name):
        ref = cscope.resolve_name(base.id, parent_sid)
        if ref.kind == "import" and ref.canonical:
            return _resolve_canonical_class(ref.canonical, mutex_index)
        if ref.kind == "global":
            local_cls = _unique_top_level_class(cmod, base.id)
            if local_cls is not None:
                return local_cls, cmod
        return None
    if isinstance(base, ast.Attribute):
        chain = extract_attr_chain(base)
        if chain is None or len(chain) < 2:
            return None
        ref = cscope.resolve_name(chain[0], parent_sid)
        if ref.kind == "import" and ref.canonical:
            return _resolve_canonical_class(".".join([ref.canonical, *chain[1:]]), mutex_index)
        if ref.kind == "global":
            if _unique_top_level_class(cmod, chain[0]) is None or cmod.tree is None:
                return None
            target_cls = _find_class_def(cmod.tree.body, ".".join(chain))
            if target_cls is not None:
                return target_cls, cmod
        return None
    return None


def _collect_class_ancestors(
    cls_node: ast.ClassDef,
    cmod: ParsedModule,
    mutex_index: _WorkspaceMutexIndex,
) -> list[tuple[ast.ClassDef, ParsedModule]] | None:
    """Recursively collect ancestor ``(ClassDef, ParsedModule)`` pairs, failing closed on cycles or unresolved bases."""
    ancestors: list[tuple[ast.ClassDef, ParsedModule]] = []
    in_stack: set[int] = {id(cls_node)}
    collected_ids: set[int] = {id(cls_node)}

    def _visit(cur_cls: ast.ClassDef, cur_mod: ParsedModule) -> bool:
        if not cur_cls.bases:
            return True
        cur_scope = cur_mod.scope
        parent_sid = _class_enclosing_scope_id(cur_cls, cur_mod)
        if cur_scope is None or parent_sid is None:
            return False
        for base in cur_cls.bases:
            if (
                isinstance(base, ast.Name)
                and base.id == "object"
                and cur_scope.is_builtin_shadowed("object", parent_sid) is None
            ):
                continue
            resolved = _resolve_base_class(base, cur_mod, parent_sid, mutex_index)
            if resolved is None:
                return False
            base_cls, base_mod = resolved
            base_id = id(base_cls)
            if base_id in in_stack:
                return False
            if base_id in collected_ids:
                continue
            collected_ids.add(base_id)
            ancestors.append((base_cls, base_mod))
            in_stack.add(base_id)
            if not _visit(base_cls, base_mod):
                return False
            in_stack.remove(base_id)
        return True

    if not _visit(cls_node, cmod):
        return None
    return ancestors


def _check_class_body_attr_bindings(
    cls_node: ast.ClassDef,
    attr: str,
    *,
    scope: ModuleScope | None,
    cls_sid: int | None,
) -> tuple[bool, bool]:
    """Check direct bindings in ``cls_node.body`` for ``attr``; return ``(ok, saw_evidence)``."""
    saw_evidence = False
    for member in _iter_direct_scope_stmts(cls_node.body):
        if isinstance(member, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if member.name == attr:
                return False, saw_evidence
            continue
        for ne in _iter_direct_stmt_walrus(member):
            if ne.target.id == attr:
                return False, saw_evidence
        if (
            isinstance(member, ast.AnnAssign)
            and isinstance(member.target, ast.Name)
            and member.target.id == attr
        ):
            if _is_known_immutable_type(ast.unparse(member.annotation)):
                saw_evidence = True
            elif member.value is None:
                return False, saw_evidence
            if member.value is not None:
                if not _is_literal_immutable_expr(
                    member.value, scope=scope, scope_id=cls_sid
                ):
                    return False, saw_evidence
                saw_evidence = True
        elif isinstance(member, ast.Assign):
            for t in member.targets:
                if isinstance(t, ast.Name) and t.id == attr:
                    if not _is_literal_immutable_expr(
                        member.value, scope=scope, scope_id=cls_sid
                    ):
                        return False, saw_evidence
                    saw_evidence = True
                elif any(tname == attr for tname, _ in collect_target_names(t)):
                    return False, saw_evidence
        elif isinstance(member, ast.AugAssign):
            if any(tname == attr for tname, _ in collect_target_names(member.target)):
                return False, saw_evidence
        elif isinstance(member, (ast.For, ast.AsyncFor)):
            if any(tname == attr for tname, _ in collect_target_names(member.target)):
                return False, saw_evidence
        elif isinstance(member, (ast.With, ast.AsyncWith)):
            for item in member.items:
                if item.optional_vars is not None and any(
                    tname == attr for tname, _ in collect_target_names(item.optional_vars)
                ):
                    return False, saw_evidence
        elif isinstance(member, ast.Delete):
            for t in member.targets:
                if any(tname == attr for tname, _ in collect_target_names(t)):
                    return False, saw_evidence
        elif isinstance(member, ast.Match):
            for case in member.cases:
                if any(pname == attr for pname, _ in collect_pattern_names(case.pattern)):
                    return False, saw_evidence
        elif isinstance(member, ast.Try) or (
            hasattr(ast, "TryStar") and isinstance(member, ast.TryStar)
        ):
            if any(h.name == attr for h in member.handlers):
                return False, saw_evidence
        elif isinstance(member, (ast.Import, ast.ImportFrom)):
            for alias in member.names:
                bound = alias.asname or alias.name.split(".", 1)[0]
                if bound == attr:
                    return False, saw_evidence
        elif _TYPE_ALIAS_NODE is not None and isinstance(member, _TYPE_ALIAS_NODE):
            if isinstance(member.name, ast.Name) and member.name.id == attr:
                return False, saw_evidence
    return True, saw_evidence


def _is_class_attr_immutable(
    cls_pair: tuple[str, str],
    attr: str,
    mutex_index: _WorkspaceMutexIndex,
) -> bool:
    """Return True when class/instance attribute ``attr`` is annotated immutable or only assigned immutable values across its hierarchy."""
    cmod = mutex_index.modules_by_name.get(cls_pair[0])
    if cmod is None or cmod.tree is None:
        return False
    cls_node = _find_class_def(cmod.tree.body, cls_pair[1])
    if cls_node is None:
        return False
    ancestors = _collect_class_ancestors(cls_node, cmod, mutex_index)
    if ancestors is None:
        return False
    hierarchy = [(cls_node, cmod), *ancestors]
    vetted_cls_ids = frozenset(id(hc) for hc, _ in hierarchy)
    target_hierarchy_names = frozenset((hm.module_name, hc.name) for hc, hm in hierarchy)
    saw_evidence = False

    def _check_fn_attr_writes(
        fn_node: ast.FunctionDef | ast.AsyncFunctionDef,
        *,
        h_scope: ModuleScope | None,
        fn_sid: int | None,
    ) -> bool:
        nonlocal saw_evidence
        local_imm = _collect_local_immutable_names(
            fn_node, scope=h_scope, scope_id=fn_sid
        )
        vetted_attr_ids: set[int] = set()
        for sub in _iter_direct_scope_stmts(fn_node.body):
            if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                nested_sid = (
                    id(sub)
                    if h_scope is not None and id(sub) in h_scope.scopes
                    else fn_sid
                )
                if not _check_fn_attr_writes(sub, h_scope=h_scope, fn_sid=nested_sid):
                    return False
                continue
            if isinstance(sub, ast.ClassDef):
                if any(
                    isinstance(n, ast.Attribute)
                    and n.attr == attr
                    and isinstance(n.ctx, (ast.Store, ast.Del))
                    for n in ast.walk(sub)
                ):
                    return False
                continue
            if isinstance(sub, ast.Assign):
                if (
                    len(sub.targets) == 1
                    and isinstance(sub.targets[0], ast.Attribute)
                    and sub.targets[0].attr == attr
                ):
                    t = sub.targets[0]
                    is_imm_expr = _is_immutable_rebind_expr(
                        sub.value, "", local_imm, scope=h_scope, scope_id=fn_sid
                    )
                    if not is_imm_expr and not _is_self_attr_binop_update(
                        t,
                        sub.value,
                        attr,
                        local_imm,
                        scope=h_scope,
                        scope_id=fn_sid,
                    ):
                        return False
                    if is_imm_expr:
                        saw_evidence = True
                    vetted_attr_ids.add(id(t))
            elif (
                isinstance(sub, ast.AnnAssign)
                and isinstance(sub.target, ast.Attribute)
                and sub.target.attr == attr
            ):
                if _is_known_immutable_type(ast.unparse(sub.annotation)):
                    saw_evidence = True
                elif sub.value is None:
                    return False
                if sub.value is not None:
                    if not _is_immutable_rebind_expr(
                        sub.value, "", local_imm, scope=h_scope, scope_id=fn_sid
                    ):
                        return False
                    saw_evidence = True
                vetted_attr_ids.add(id(sub.target))
            elif (
                isinstance(sub, ast.AugAssign)
                and isinstance(sub.target, ast.Attribute)
                and sub.target.attr == attr
            ):
                if not isinstance(sub.op, _IMMUTABLE_BINOPS) or not _is_immutable_rebind_expr(
                    sub.value, "", local_imm, scope=h_scope, scope_id=fn_sid
                ):
                    return False
                vetted_attr_ids.add(id(sub.target))
        for node in _iter_direct_ast_nodes(fn_node.body):
            if (
                isinstance(node, ast.Attribute)
                and node.attr == attr
                and isinstance(node.ctx, (ast.Store, ast.Del))
                and id(node) not in vetted_attr_ids
            ):
                return False
        return True

    for h_cls, h_mod in hierarchy:
        h_scope = h_mod.scope
        h_cls_sid = (
            id(h_cls)
            if h_scope is not None and id(h_cls) in h_scope.scopes
            else (h_scope.module_scope_id if h_scope is not None else None)
        )
        body_ok, body_evidence = _check_class_body_attr_bindings(
            h_cls, attr, scope=h_scope, cls_sid=h_cls_sid
        )
        if not body_ok:
            return False
        if body_evidence:
            saw_evidence = True
        for member in _iter_direct_scope_stmts(h_cls.body):
            if isinstance(member, (ast.FunctionDef, ast.AsyncFunctionDef)):
                m_sid = (
                    id(member)
                    if h_scope is not None and id(member) in h_scope.scopes
                    else h_cls_sid
                )
                if not _check_fn_attr_writes(member, h_scope=h_scope, fn_sid=m_sid):
                    return False
                continue
            if isinstance(member, ast.ClassDef):
                if any(
                    isinstance(n, ast.Attribute)
                    and n.attr == attr
                    and isinstance(n.ctx, (ast.Store, ast.Del))
                    for n in ast.walk(member)
                ):
                    return False
                continue
        for node in _iter_direct_ast_nodes(h_cls.body):
            if (
                isinstance(node, ast.Attribute)
                and node.attr == attr
                and isinstance(node.ctx, (ast.Store, ast.Del))
            ):
                return False
    if not saw_evidence:
        return False
    return _no_external_mutable_attr_writes(
        vetted_cls_ids, target_hierarchy_names, attr, mutex_index
    )


def _is_unrelated_class(
    other_cls: ast.ClassDef,
    omod: ParsedModule,
    target_cls_ids: frozenset[int],
    target_hierarchy_names: frozenset[tuple[str, str]],
    local_classes: Mapping[str, list[ast.ClassDef]],
    visited: set[int] | None = None,
    mutex_index: _WorkspaceMutexIndex | None = None,
) -> bool:
    """Return True if ``other_cls`` is provably not in ``target_cls_ids`` or a subclass of any."""
    if id(other_cls) in target_cls_ids:
        return False
    if (omod.module_name, other_cls.name) in target_hierarchy_names:
        return False
    seen = set() if visited is None else visited
    if id(other_cls) in seen:
        return False
    seen.add(id(other_cls))
    hierarchy_short_names = {name for _, name in target_hierarchy_names}
    oscope = omod.scope
    parent_sid = _class_enclosing_scope_id(other_cls, omod)
    for base in other_cls.bases:
        if (
            isinstance(base, ast.Name)
            and base.id == "object"
            and oscope is not None
            and parent_sid is not None
            and oscope.is_builtin_shadowed("object", parent_sid) is None
        ):
            continue
        if isinstance(base, ast.Name) and base.id in hierarchy_short_names:
            return False
        if mutex_index is not None and oscope is not None and parent_sid is not None:
            resolved = _resolve_base_class(base, omod, parent_sid, mutex_index)
            if resolved is None:
                return False
            base_cls, base_mod = resolved
            if id(base_cls) in target_cls_ids:
                return False
            if not _is_unrelated_class(
                base_cls,
                base_mod,
                target_cls_ids,
                target_hierarchy_names,
                local_classes if base_mod is omod else {},
                seen,
                mutex_index,
            ):
                return False
            continue
        if not isinstance(base, ast.Name):
            return False
        if base.id == "object":
            return False
        candidates = local_classes.get(base.id)
        if not candidates or len(candidates) != 1:
            return False
        base_cls = candidates[0]
        if id(base_cls) in target_cls_ids:
            return False
        if not _is_unrelated_class(
            base_cls,
            omod,
            target_cls_ids,
            target_hierarchy_names,
            local_classes,
            seen,
        ):
            return False
    return True


def _collect_resolvable_ancestors(
    cls_node: ast.ClassDef,
    cmod: ParsedModule,
    mutex_index: _WorkspaceMutexIndex,
) -> list[tuple[ast.ClassDef, ParsedModule]]:
    """Recursively collect every resolvable ancestor ``(ClassDef, ParsedModule)`` pair."""
    ancestors: list[tuple[ast.ClassDef, ParsedModule]] = []
    visited: set[int] = {id(cls_node)}

    def _visit(cur_cls: ast.ClassDef, cur_mod: ParsedModule) -> None:
        if not cur_cls.bases:
            return
        cur_scope = cur_mod.scope
        parent_sid = _class_enclosing_scope_id(cur_cls, cur_mod)
        if cur_scope is None or parent_sid is None:
            return
        for base in cur_cls.bases:
            if (
                isinstance(base, ast.Name)
                and base.id == "object"
                and cur_scope.is_builtin_shadowed("object", parent_sid) is None
            ):
                continue
            resolved = _resolve_base_class(base, cur_mod, parent_sid, mutex_index)
            if resolved is None:
                continue
            base_cls, base_mod = resolved
            base_id = id(base_cls)
            if base_id in visited:
                continue
            visited.add(base_id)
            ancestors.append((base_cls, base_mod))
            _visit(base_cls, base_mod)

    _visit(cls_node, cmod)
    return ancestors


def _collect_co_base_classes(
    vetted_cls_ids: frozenset[int],
    target_hierarchy_names: frozenset[tuple[str, str]],
    mutex_index: _WorkspaceMutexIndex,
) -> tuple[frozenset[int], frozenset[tuple[str, str]]]:
    """Collect ancestor classes of subclasses that co-inherit with any vetted class."""
    co_ids: set[int] = set()
    co_names: set[tuple[str, str]] = set()
    for omod in mutex_index.modules_by_name.values():
        if omod.tree is None:
            continue
        local_classes: dict[str, list[ast.ClassDef]] = {}
        for stmt in omod.tree.body:
            if isinstance(stmt, ast.ClassDef):
                local_classes.setdefault(stmt.name, []).append(stmt)
        for cls_def in ast.walk(omod.tree):
            if not isinstance(cls_def, ast.ClassDef):
                continue
            if id(cls_def) in vetted_cls_ids:
                continue
            if not _is_unrelated_class(
                cls_def,
                omod,
                vetted_cls_ids,
                target_hierarchy_names,
                local_classes,
                mutex_index=mutex_index,
            ):
                for anc_cls, anc_mod in _collect_resolvable_ancestors(
                    cls_def, omod, mutex_index
                ):
                    co_ids.add(id(anc_cls))
                    co_names.add((anc_mod.module_name, anc_cls.name))
    return frozenset(co_ids), frozenset(co_names)


def _no_external_mutable_attr_writes(
    vetted_cls_ids: frozenset[int],
    target_hierarchy_names: frozenset[tuple[str, str]],
    attr: str,
    mutex_index: _WorkspaceMutexIndex,
) -> bool:
    """Return True if no code outside ``vetted_cls_ids`` across the workspace mutably writes or deletes ``.<attr>``."""
    co_ids, co_names = _collect_co_base_classes(
        vetted_cls_ids, target_hierarchy_names, mutex_index
    )
    related_cls_ids = vetted_cls_ids | co_ids
    related_hierarchy_names = target_hierarchy_names | co_names
    for omod in mutex_index.modules_by_name.values():
        if omod.tree is None:
            continue
        oscope = omod.scope
        mod_sid = oscope.module_scope_id if oscope is not None else None
        local_classes: dict[str, list[ast.ClassDef]] = {}
        for stmt in omod.tree.body:
            if isinstance(stmt, ast.ClassDef):
                local_classes.setdefault(stmt.name, []).append(stmt)

        def _check_node(
            node: ast.AST,
            cur_sid: int | None,
            unrelated_self_ok: bool,
        ) -> bool:
            if id(node) in vetted_cls_ids:
                return True
            if isinstance(node, ast.ClassDef):
                for dec in node.decorator_list:
                    if not _check_node(dec, cur_sid, unrelated_self_ok):
                        return False
                for base in node.bases:
                    if not _check_node(base, cur_sid, unrelated_self_ok):
                        return False
                for kw in node.keywords:
                    if not _check_node(kw.value, cur_sid, unrelated_self_ok):
                        return False
                cls_is_unrelated = _is_unrelated_class(
                    node,
                    omod,
                    related_cls_ids,
                    related_hierarchy_names,
                    local_classes,
                    mutex_index=mutex_index,
                )
                next_sid = (
                    id(node)
                    if oscope is not None and id(node) in oscope.scopes
                    else cur_sid
                )
                if not cls_is_unrelated:
                    body_ok, _ = _check_class_body_attr_bindings(
                        node, attr, scope=oscope, cls_sid=next_sid
                    )
                    if not body_ok:
                        return False
                for member in node.body:
                    if isinstance(member, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        fn_sc = (
                            oscope.scopes.get(id(member))
                            if oscope is not None
                            else None
                        )
                        self_recs = (
                            fn_sc.bindings.get("self", ())
                            if fn_sc is not None
                            else ()
                        )
                        pos_args = (*member.args.posonlyargs, *member.args.args)
                        member_self_ok = (
                            cls_is_unrelated
                            and fn_sc is not None
                            and not fn_sc.is_staticmethod
                            and not fn_sc.is_classmethod
                            and _decorators_preserve_instance_self(
                                member, oscope, next_sid
                            )
                            and bool(pos_args)
                            and pos_args[0].arg == "self"
                            and bool(self_recs)
                            and all(r.kind is BindingKind.PARAM for r in self_recs)
                            and "self" not in fn_sc.globals_declared
                            and "self" not in fn_sc.nonlocals_declared
                            and not _has_nested_nonlocal_self(member)
                        )
                        m_sid = (
                            id(member)
                            if oscope is not None and id(member) in oscope.scopes
                            else next_sid
                        )
                        for dec in member.decorator_list:
                            if not _check_node(dec, next_sid, False):
                                return False
                        for d in (*member.args.defaults, *member.args.kw_defaults):
                            if d is not None and not _check_node(d, next_sid, False):
                                return False
                        for s in member.body:
                            if not _check_node(s, m_sid, member_self_ok):
                                return False
                    else:
                        if not _check_node(member, next_sid, False):
                            return False
                return True
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                all_param_names = {
                    *(a.arg for a in node.args.posonlyargs),
                    *(a.arg for a in node.args.args),
                    *(a.arg for a in node.args.kwonlyargs),
                }
                if node.args.vararg is not None:
                    all_param_names.add(node.args.vararg.arg)
                if node.args.kwarg is not None:
                    all_param_names.add(node.args.kwarg.arg)
                nested_sc = (
                    oscope.scopes.get(id(node)) if oscope is not None else None
                )
                next_self_ok = (
                    unrelated_self_ok
                    and ("self" not in all_param_names)
                    and nested_sc is not None
                    and "self" not in nested_sc.bindings
                    and "self" not in nested_sc.globals_declared
                    and "self" not in nested_sc.nonlocals_declared
                )
                next_sid = (
                    id(node)
                    if oscope is not None and id(node) in oscope.scopes
                    else cur_sid
                )
                for dec in node.decorator_list:
                    if not _check_node(dec, cur_sid, unrelated_self_ok):
                        return False
                for d in (*node.args.defaults, *node.args.kw_defaults):
                    if d is not None and not _check_node(d, cur_sid, unrelated_self_ok):
                        return False
                for s in node.body:
                    if not _check_node(s, next_sid, next_self_ok):
                        return False
                return True
            if isinstance(node, ast.Assign):
                if not _check_node(node.value, cur_sid, unrelated_self_ok):
                    return False
                rhs_imm = _is_literal_immutable_expr(
                    node.value, scope=oscope, scope_id=cur_sid
                )
                for t in node.targets:
                    if isinstance(t, ast.Attribute) and t.attr == attr:
                        if unrelated_self_ok and isinstance(t.value, ast.Name) and t.value.id == "self":
                            continue
                        if not rhs_imm:
                            return False
                        if not _check_node(t.value, cur_sid, unrelated_self_ok):
                            return False
                    else:
                        if not _check_node(t, cur_sid, unrelated_self_ok):
                            return False
                return True
            if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Attribute) and node.target.attr == attr:
                if node.value is not None and not _check_node(node.value, cur_sid, unrelated_self_ok):
                    return False
                if unrelated_self_ok and isinstance(node.target.value, ast.Name) and node.target.value.id == "self":
                    return True
                if node.value is None:
                    if not _is_known_immutable_type(ast.unparse(node.annotation)):
                        return False
                elif not _is_literal_immutable_expr(
                    node.value, scope=oscope, scope_id=cur_sid
                ):
                    return False
                return _check_node(node.target.value, cur_sid, unrelated_self_ok)
            if (
                isinstance(node, ast.Attribute)
                and node.attr == attr
                and isinstance(node.ctx, (ast.Store, ast.Del))
            ):
                if unrelated_self_ok and isinstance(node.value, ast.Name) and node.value.id == "self":
                    return True
                return False
            for child in ast.iter_child_nodes(node):
                if not _check_node(child, cur_sid, unrelated_self_ok):
                    return False
            return True

        if not _check_node(omod.tree, mod_sid, False):
            return False
    return True


def _format_lock_label(lock_id: str) -> str:
    parts = _instance_lock_parts(lock_id)
    if parts is not None and parts[1].startswith("<caller:") and parts[1].endswith(">"):
        inner = parts[1][1:-1].split(":", 2)
        orig = inner[2] if len(inner) == 3 else parts[1]
        return f"{parts[0]}.{orig}.{parts[2]} (caller)"
    return lock_id.replace("@", ".")


def _is_lock_reentrant(
    lock_id: str,
    mutex_index: _WorkspaceMutexIndex,
    extra_reentrant: frozenset[str],
) -> bool:
    if lock_id in mutex_index.reentrant_locks or lock_id in extra_reentrant:
        return True
    parts = _instance_lock_parts(lock_id)
    if parts is not None:
        cls_part, _, attr = parts
        if f"{cls_part}.<inst>.{attr}" in mutex_index.reentrant_locks:
            return True
    return False


# ---------------------------------------------------------------------------
# Flow-sensitive abstract lock state
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _LockState:
    min_depth: tuple[tuple[str, int], ...]
    max_depth: tuple[tuple[str, int], ...]
    lock_aliases: tuple[tuple[str, frozenset[str]], ...]
    shared_aliases: tuple[tuple[str, frozenset[str]], ...]
    with_locks: tuple[tuple[int, str], ...]
    with_dyn: frozenset[int]
    dyn_acq: bool = False

    def min_map(self) -> dict[str, int]:
        return dict(self.min_depth)

    def max_map(self) -> dict[str, int]:
        return dict(self.max_depth)

    def must_held(self) -> frozenset[str]:
        return frozenset(k for k, v in self.min_depth if v > 0)

    def may_held(self) -> frozenset[str]:
        return frozenset(k for k, v in self.max_depth if v > 0)

    def has_dynamic_lock(self) -> bool:
        return self.dyn_acq or bool(self.with_dyn)


def _pack_depths(d: Mapping[str, int]) -> tuple[tuple[str, int], ...]:
    return tuple(sorted((k, min(_MAX_LOCK_DEPTH, v)) for k, v in d.items() if v > 0))


def _pack_aliases(d: Mapping[str, frozenset[str]]) -> tuple[tuple[str, frozenset[str]], ...]:
    return tuple(sorted((k, v) for k, v in d.items() if v))


def _join_lock_state(a: _LockState, b: _LockState) -> _LockState:
    if a == b:
        return a
    a_min, b_min = a.min_map(), b.min_map()
    a_max, b_max = a.max_map(), b.max_map()
    all_keys = set(a_min) | set(b_min) | set(a_max) | set(b_max)
    new_min = {k: min(a_min.get(k, 0), b_min.get(k, 0)) for k in all_keys}
    new_max = {k: max(a_max.get(k, 0), b_max.get(k, 0)) for k in all_keys}

    a_la = dict(a.lock_aliases)
    b_la = dict(b.lock_aliases)
    la: dict[str, frozenset[str]] = {
        k: a_la.get(k, frozenset({_DYNAMIC_SENTINEL}))
        | b_la.get(k, frozenset({_DYNAMIC_SENTINEL}))
        for k in set(a_la) | set(b_la)
    }

    sa: dict[str, frozenset[str]] = dict(a.shared_aliases)
    for k, v in b.shared_aliases:
        sa[k] = sa.get(k, frozenset()) | v

    wl: dict[int, str] = dict(a.with_locks)
    for wid, lk in b.with_locks:
        if wid in wl and wl[wid] != lk:
            wl[wid] = _DYNAMIC_SENTINEL
        else:
            wl[wid] = lk

    return _LockState(
        min_depth=_pack_depths(new_min),
        max_depth=_pack_depths(new_max),
        lock_aliases=_pack_aliases(la),
        shared_aliases=_pack_aliases(sa),
        with_locks=tuple(sorted(wl.items())),
        with_dyn=a.with_dyn | b.with_dyn,
        dyn_acq=a.dyn_acq or b.dyn_acq,
    )


# ---------------------------------------------------------------------------
# Public entrypoint
# ---------------------------------------------------------------------------


def check_thread_safe_all(
    callgraph: CallGraph,
    *,
    cfgs: Mapping[str, SSACFG] | None = None,
    stubs: StubRegistry | None = None,
) -> dict[str, CheckResult]:
    """Verify ``@thread_safe`` across all annotated workspace functions jointly."""
    target_keys = [
        key
        for key, (fn, _) in callgraph.functions.items()
        if fn.get_guarantees(GuaranteeKind.THREAD_SAFE)
    ]
    if not target_keys:
        return {}

    effective_stubs = stubs if stubs is not None else StubRegistry.load()
    mutex_index = _build_mutex_index(callgraph)
    cfg_cache: dict[str, SSACFG] = dict(cfgs) if cfgs is not None else {}

    def _get_cfg(key: str, fn: ParsedFunction, mod: ParsedModule) -> SSACFG:
        existing = cfg_cache.get(key)
        if existing is not None:
            return existing
        built = lower_to_ssa(fn, mod)
        cfg_cache[key] = built
        return built

    # Step 1: Bottom-up SCC fixed-point of locks each function may acquire (for recursive deadlock checks).
    locks_may_acquire: dict[str, set[str]] = {k: set() for k in callgraph.functions}
    for scc in callgraph.tarjan_scc(include_deferred=True):
        changed = True
        iters = 0
        cap = max(32, len(scc) * 2 + 8)
        while changed and iters < cap:
            changed = False
            iters += 1
            for key in scc:
                fn, mod = callgraph.functions[key]
                if mod.scope is None:
                    continue
                direct = _collect_direct_locks(fn, mod, mutex_index, callgraph, locks_may_acquire)
                if not direct.issubset(locks_may_acquire[key]):
                    locks_may_acquire[key].update(direct)
                    changed = True

    # Step 2: Analyze every @thread_safe entrypoint flow-sensitively over its SSACFG.
    per_fn: dict[str, _FnConcurrencyData] = {}
    results: dict[str, CheckResult] = {}
    valid_targets: list[str] = []

    for key in target_keys:
        fn, mod = callgraph.functions[key]
        spec = fn.get_guarantees(GuaranteeKind.THREAD_SAFE)[0]
        if mod.scope is None:
            results[key] = CheckResult(
                function=fn.name,
                qualname=fn.qualname,
                guarantee="thread_safe",
                outcome=Outcome.INCONCLUSIVE,
                proof_basis=ProofBasis.UNPROVEN_SUBSET,
                reason_code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                message=f"Cannot verify @thread_safe: missing scope information for `{fn.qualname}`.",
                location=spec.location,
                hints=(
                    Hint(
                        code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                        message="Module scope could not be built.",
                        location=spec.location,
                        suggestion="Fix syntax/parse errors before running concurrency analysis.",
                    ),
                ),
            )
            continue
        valid_targets.append(key)
        fn_cfg = _get_cfg(key, fn, mod)
        per_fn[key] = _analyze_fn_concurrency(
            fn_key=key,
            owner_key=key,
            fn=fn,
            mod=mod,
            cfg=fn_cfg,
            callgraph=callgraph,
            mutex_index=mutex_index,
            stubs=effective_stubs,
            locks_may_acquire=locks_may_acquire,
            get_cfg=_get_cfg,
            active=frozenset({key}),
            initial_min={},
            initial_max={},
            param_lock_aliases={},
            param_shared_aliases={},
            extra_reentrant=frozenset(),
            is_entrypoint=True,
        )

    # Step 3: Build global lock-order graph & per-variable access index across all @thread_safe functions.
    global_edges: dict[str, list[LockEdge]] = {}
    var_accesses: dict[str, list[SharedAccess]] = {}
    declared_order_cycles: dict[str, tuple[list[str], list[LockEdge]]] = {}

    for key in valid_targets:
        fn, mod = callgraph.functions[key]
        assert mod.scope is not None
        data = per_fn[key]
        for edge in data.edges:
            global_edges.setdefault(edge.src, []).append(edge)
        for acc in data.accesses:
            var_accesses.setdefault(acc.var_name, []).append(acc)
        for spec in fn.get_guarantees(GuaranteeKind.THREAD_SAFE):
            # Validate & enforce declared spec.locks and spec.lock_order.
            resolved_declared: set[str] = set()
            for raw_lk in spec.locks:
                canon_lk = _resolve_declared_lock_name(raw_lk, fn, mod, mutex_index)
                if canon_lk is None:
                    data.dynamic_locks.append((raw_lk, spec.location))
                else:
                    resolved_declared.add(canon_lk)
            if spec.locks and resolved_declared:
                for acq in sorted(data.acquired_locks):
                    if acq not in resolved_declared:
                        data.spec_violations.append(
                            (
                                f"acquires undeclared lock `{_format_lock_label(acq)}` "
                                f"outside declared `locks={list(spec.locks)!r}`",
                                spec.location,
                            )
                        )
                for acc in data.accesses:
                    if not acc.under_dynamic_lock and not (acc.raw_held_locks & resolved_declared):
                        data.spec_violations.append(
                            (
                                f"accesses shared state `{acc.var_name}` without holding any "
                                f"declared lock from `locks={list(spec.locks)!r}`",
                                acc.location,
                            )
                        )

            order_resolved: list[str] = []
            for raw_lk in spec.lock_order:
                canon_lk = _resolve_declared_lock_name(raw_lk, fn, mod, mutex_index)
                if canon_lk is None:
                    data.dynamic_locks.append((raw_lk, spec.location))
                else:
                    order_resolved.append(canon_lk)
            order_normalized = [_normalize_lock_for_graph(lk) for lk in order_resolved]
            if (
                len(order_resolved) != len(set(order_resolved))
                or len(order_normalized) != len(set(order_normalized))
            ):
                e = LockEdge(
                    src=order_resolved[0],
                    dst=order_resolved[0],
                    location=spec.location,
                    func_qualname=f"{fn.qualname}[declared lock_order]",
                    owner_key=key,
                )
                declared_order_cycles[key] = (order_resolved, [e])
            for i in range(len(order_normalized) - 1):
                norm_src = order_normalized[i]
                norm_dst = order_normalized[i + 1]
                if norm_src == norm_dst:
                    continue
                edge = LockEdge(
                    src=norm_src,
                    dst=norm_dst,
                    location=spec.location,
                    func_qualname=f"{fn.qualname}[declared lock_order]",
                    owner_key=key,
                )
                global_edges.setdefault(edge.src, []).append(edge)

    # Step 4: Find ALL cyclic strongly connected components in the global lock-order graph.
    cyclic_sccs = _find_all_lock_cycles(global_edges)
    cycle_by_owner: dict[str, tuple[list[str], list[LockEdge]]] = dict(declared_order_cycles)
    for nodes, edges, owners in cyclic_sccs:
        for okey in owners:
            cycle_by_owner.setdefault(okey, (nodes, edges))

    # Step 5: Compute shared-state consistency (including unsynchronized peer writers & accurate witnesses).
    inconsistent_vars: dict[str, tuple[SharedAccess, ...]] = {}
    dynamic_writer_vars: dict[str, tuple[SharedAccess, ...]] = {}
    for var_name, acc_list in var_accesses.items():
        if any(a.under_dynamic_lock for a in acc_list) and any(a.is_write for a in acc_list):
            all_common = set(acc_list[0].held_locks)
            for a in acc_list[1:]:
                all_common &= a.held_locks
            if not all_common:
                dynamic_writer_vars[var_name] = tuple(a for a in acc_list if a.under_dynamic_lock)
        concrete = [a for a in acc_list if not a.under_dynamic_lock]
        if not concrete or not any(a.is_write for a in concrete):
            continue
        unsync_list = [a for a in concrete if not a.held_locks]
        if unsync_list:
            # An unsynchronized writer (or unsynchronized reader racing with a writer) invalidates all peers!
            unsync_writer = next((a for a in unsync_list if a.is_write), None)
            if unsync_writer is not None:
                peer = next((a for a in concrete if a is not unsync_writer), None)
                if peer is not None:
                    inconsistent_vars[var_name] = (peer, unsync_writer)
            else:
                writer = next(a for a in concrete if a.is_write)
                inconsistent_vars[var_name] = (writer, unsync_list[0])
            continue
        if len(concrete) >= 2:
            common = set(concrete[0].held_locks)
            for a in concrete[1:]:
                common &= a.held_locks
            if not common:
                inconsistent_vars[var_name] = _minimal_disjoint_witness(concrete)

    # Step 6: Emit tri-state CheckResult per @thread_safe target key.
    for key in valid_targets:
        fn, _ = callgraph.functions[key]
        spec = fn.get_guarantees(GuaranteeKind.THREAD_SAFE)[0]
        data = per_fn[key]

        if data.self_deadlocks:
            lname, loc = data.self_deadlocks[0]
            disp = _format_lock_label(lname)
            results[key] = CheckResult(
                function=fn.name,
                qualname=fn.qualname,
                guarantee="thread_safe",
                outcome=Outcome.REFUTED,
                proof_basis=ProofBasis.COUNTEREXAMPLE_STATIC,
                reason_code=ReasonCode.SELF_DEADLOCK,
                message=(
                    f"Refuted @thread_safe: non-reentrant lock `{disp}` may be acquired while "
                    f"already held on line {loc.line}."
                ),
                location=loc,
                counterexample=Counterexample(branch_path=(f"acquire {disp}", f"acquire {disp}")),
            )
            continue

        if data.multi_instance_deadlocks:
            lk1, lk2, loc = data.multi_instance_deadlocks[0]
            d1, d2 = _format_lock_label(lk1), _format_lock_label(lk2)
            results[key] = CheckResult(
                function=fn.name,
                qualname=fn.qualname,
                guarantee="thread_safe",
                outcome=Outcome.REFUTED,
                proof_basis=ProofBasis.COUNTEREXAMPLE_STATIC,
                reason_code=ReasonCode.LOCK_ORDER_CYCLE,
                message=(
                    f"Refuted @thread_safe: nested acquisition of same-class instance locks "
                    f"`{d1}` -> `{d2}` on line {loc.line} creates a multi-instance AB-BA deadlock "
                    "under concurrent swapped-argument calls."
                ),
                location=loc,
                counterexample=Counterexample(
                    branch_path=(f"thread1: {d1} -> {d2}", f"thread2: {d2} -> {d1}")
                ),
            )
            continue

        definite_unsync = [a for a in data.accesses if not a.held_locks and not a.under_dynamic_lock]
        if definite_unsync:
            first = definite_unsync[0]
            op = "writes" if first.is_write else "reads"
            results[key] = CheckResult(
                function=fn.name,
                qualname=fn.qualname,
                guarantee="thread_safe",
                outcome=Outcome.REFUTED,
                proof_basis=ProofBasis.COUNTEREXAMPLE_STATIC,
                reason_code=ReasonCode.UNSYNCHRONIZED_STATE,
                message=(
                    f"Refuted @thread_safe: unsynchronized access {op} shared state "
                    f"`{first.var_name}` on line {first.location.line} without holding a lock."
                ),
                location=first.location,
                counterexample=Counterexample(branch_path=(fn.qualname, f"unsync {first.var_name}")),
            )
            continue

        if data.spec_violations:
            msg, loc = data.spec_violations[0]
            results[key] = CheckResult(
                function=fn.name,
                qualname=fn.qualname,
                guarantee="thread_safe",
                outcome=Outcome.REFUTED,
                proof_basis=ProofBasis.COUNTEREXAMPLE_STATIC,
                reason_code=ReasonCode.UNSYNCHRONIZED_STATE,
                message=f"Refuted @thread_safe: {msg} (line {loc.line}).",
                location=loc,
                counterexample=Counterexample(branch_path=(fn.qualname, msg)),
            )
            continue

        fn_inconsistent = next(
            (
                (v, witnesses)
                for v, witnesses in inconsistent_vars.items()
                if any(a.var_name == v and not a.under_dynamic_lock for a in data.accesses)
            ),
            None,
        )
        if fn_inconsistent is not None:
            v, witnesses = fn_inconsistent
            parts_desc = " vs ".join(
                f"{sorted(_format_lock_label(lk) for lk in w.held_locks) or ['<no lock>']} "
                f"in `{w.func_qualname}`"
                for w in witnesses
            )
            own_acc = next((w.location for w in witnesses if w.owner_key == key), None)
            if own_acc is None:
                own_acc = next(
                    (a.location for a in data.accesses if a.var_name == v), witnesses[0].location
                )
            has_unsync_peer = any(not w.held_locks for w in witnesses)
            reason_txt = (
                f"shared state `{v}` has an unsynchronized peer access ({parts_desc})."
                if has_unsync_peer
                else f"shared state `{v}` lacks a single common protecting lock ({parts_desc})."
            )
            results[key] = CheckResult(
                function=fn.name,
                qualname=fn.qualname,
                guarantee="thread_safe",
                outcome=Outcome.REFUTED,
                proof_basis=ProofBasis.COUNTEREXAMPLE_STATIC,
                reason_code=ReasonCode.UNSYNCHRONIZED_STATE,
                message=f"Refuted @thread_safe: {reason_txt}",
                location=own_acc,
                counterexample=Counterexample(
                    branch_path=tuple(
                        f"{w.func_qualname}:{w.location.line} "
                        f"{sorted(_format_lock_label(lk) for lk in w.held_locks)}"
                        for w in witnesses
                    )
                ),
            )
            continue

        if key in cycle_by_owner:
            cycle_nodes, cycle_edges = cycle_by_owner[key]
            loc = next(
                (e.location for e in cycle_edges if e.owner_key == key),
                cycle_edges[0].location,
            )
            chain_str = " -> ".join(_format_lock_label(n) for n in cycle_nodes)
            results[key] = CheckResult(
                function=fn.name,
                qualname=fn.qualname,
                guarantee="thread_safe",
                outcome=Outcome.REFUTED,
                proof_basis=ProofBasis.COUNTEREXAMPLE_STATIC,
                reason_code=ReasonCode.LOCK_ORDER_CYCLE,
                message=(
                    f"Refuted @thread_safe: inconsistent lock-acquisition order creates "
                    f"potential deadlock cycle `{chain_str}`."
                ),
                location=loc,
                counterexample=Counterexample(
                    branch_path=tuple(
                        f"{e.func_qualname}:{e.location.line} "
                        f"({_format_lock_label(e.src)} -> {_format_lock_label(e.dst)})"
                        for e in cycle_edges
                    )
                ),
            )
            continue

        if data.unmatched:
            lname, loc, detail = data.unmatched[0]
            results[key] = CheckResult(
                function=fn.name,
                qualname=fn.qualname,
                guarantee="thread_safe",
                outcome=Outcome.REFUTED,
                proof_basis=ProofBasis.COUNTEREXAMPLE_STATIC,
                reason_code=ReasonCode.UNMATCHED_LOCK,
                message=f"Refuted @thread_safe: {detail} (line {loc.line}; use `with lock:`).",
                location=loc,
                counterexample=Counterexample(branch_path=(fn.qualname, _format_lock_label(lname))),
            )
            continue

        if data.dynamic_locks:
            expr_txt, loc = data.dynamic_locks[0]
            results[key] = CheckResult(
                function=fn.name,
                qualname=fn.qualname,
                guarantee="thread_safe",
                outcome=Outcome.INCONCLUSIVE,
                proof_basis=ProofBasis.UNPROVEN_SUBSET,
                reason_code=ReasonCode.DYNAMIC_LOCK,
                message=(
                    f"Cannot verify @thread_safe: lock expression `{expr_txt}` "
                    f"on line {loc.line} is not a statically resolved `threading.Lock`/`RLock`."
                ),
                location=loc,
                hints=(
                    Hint(
                        code=ReasonCode.DYNAMIC_LOCK,
                        message=f"Lock expression `{expr_txt}` could not be proven a static threading mutex.",
                        location=loc,
                        suggestion="Use a module-level or `self.<lock>` `threading.Lock` or `threading.RLock` directly in `with lock:`.",
                    ),
                ),
            )
            continue

        peer_dyn = next(
            (
                (v, dyn_accs)
                for v, dyn_accs in dynamic_writer_vars.items()
                if any(a.var_name == v for a in data.accesses)
            ),
            None,
        )
        if peer_dyn is not None:
            v, dyn_accs = peer_dyn
            peer_acc = next((a for a in dyn_accs if a.is_write), dyn_accs[0])
            own_loc = next(
                (a.location for a in data.accesses if a.var_name == v),
                peer_acc.location,
            )
            results[key] = CheckResult(
                function=fn.name,
                qualname=fn.qualname,
                guarantee="thread_safe",
                outcome=Outcome.INCONCLUSIVE,
                proof_basis=ProofBasis.UNPROVEN_SUBSET,
                reason_code=ReasonCode.DYNAMIC_LOCK,
                message=(
                    f"Cannot verify @thread_safe: shared state `{v}` is accessed under a "
                    f"dynamic lock in peer `{peer_acc.func_qualname}` "
                    f"(line {peer_acc.location.line})."
                ),
                location=own_loc,
                hints=(
                    Hint(
                        code=ReasonCode.DYNAMIC_LOCK,
                        message=(
                            f"Peer access to shared state `{v}` in `{peer_acc.func_qualname}` "
                            f"(line {peer_acc.location.line}) uses a lock that could not be "
                            f"statically resolved."
                        ),
                        location=peer_acc.location,
                        suggestion=(
                            "Guard all accesses to shared state with the same statically "
                            "resolved `threading.Lock` or `threading.RLock`."
                        ),
                    ),
                ),
            )
            continue

        if data.unsupported:
            code, msg, loc = data.unsupported[0]
            results[key] = CheckResult(
                function=fn.name,
                qualname=fn.qualname,
                guarantee="thread_safe",
                outcome=Outcome.INCONCLUSIVE,
                proof_basis=ProofBasis.UNPROVEN_SUBSET,
                reason_code=code,
                message=f"Cannot verify @thread_safe: {msg}",
                location=loc,
                hints=(
                    Hint(
                        code=code,
                        message=msg,
                        location=loc,
                        suggestion="Simplify unsupported statements or complex control flow.",
                    ),
                ),
            )
            continue

        results[key] = CheckResult(
            function=fn.name,
            qualname=fn.qualname,
            guarantee="thread_safe",
            outcome=Outcome.VERIFIED,
            proof_basis=ProofBasis.DEDUCTIVE_EFFECT,
            message=f"Verified @thread_safe for `{fn.qualname}`.",
            location=spec.location,
        )

    return results


def _minimal_disjoint_witness(accesses: list[SharedAccess]) -> tuple[SharedAccess, ...]:
    """Return an actually disjoint pair if one exists, else a minimal empty-intersection subset."""
    # Prefer a disjoint pair involving at least one write.
    for i, a1 in enumerate(accesses):
        for a2 in accesses[i + 1 :]:
            if (a1.is_write or a2.is_write) and not (a1.held_locks & a2.held_locks):
                return (a1, a2)
    for i, a1 in enumerate(accesses):
        for a2 in accesses[i + 1 :]:
            if not (a1.held_locks & a2.held_locks):
                return (a1, a2)
    # Every pair shares at least one lock, yet the full intersection is empty (e.g. {A,B},{A,C},{B,C}).
    chosen: list[SharedAccess] = [accesses[0]]
    common = set(accesses[0].held_locks)
    for acc in accesses[1:]:
        nxt = common & acc.held_locks
        if len(nxt) < len(common):
            chosen.append(acc)
            common = nxt
            if not common:
                break
    return tuple(chosen)


def _resolve_declared_lock_name(
    raw: str,
    fn: ParsedFunction,
    mod: ParsedModule,
    mutex_index: _WorkspaceMutexIndex,
) -> str | None:
    if mod.scope is None:
        return None
    parts = raw.split(".")
    if len(parts) == 1:
        name = parts[0]
        ref = mod.scope.resolve_name(name, id(fn.node))
        if ref.kind == "global":
            fq = f"{mod.module_name}.{name}"
            return fq if fq in mutex_index.global_locks else None
        if ref.kind == "import" and ref.canonical is not None:
            return ref.canonical if ref.canonical in mutex_index.global_locks else None
        return None
    if len(parts) == 2 and parts[0] == "self" and fn.enclosing_class is not None:
        key = (mod.module_name, fn.enclosing_class)
        if parts[1] in mutex_index.instance_mutex_attrs.get(key, {}):
            return f"{mod.module_name}.{fn.enclosing_class}@self.{parts[1]}"
        if parts[1] in mutex_index.class_mutex_attrs.get(key, {}):
            return f"{mod.module_name}.{fn.enclosing_class}.{parts[1]}"
        return None
    if len(parts) == 2 and parts[0] in mod.scope.class_scope_ids:
        rref = mod.scope.resolve_name(parts[0], id(fn.node))
        if rref.kind == "global":
            fq = f"{mod.module_name}.{parts[0]}.{parts[1]}"
            if fq in mutex_index.global_locks:
                return fq
    if len(parts) >= 2:
        rref = mod.scope.resolve_name(parts[0], id(fn.node))
        if rref.kind == "import" and rref.canonical is not None:
            fq = ".".join([rref.canonical, *parts[1:]])
            return fq if fq in mutex_index.global_locks else None
    return None


def _collect_direct_locks(
    fn: ParsedFunction,
    mod: ParsedModule,
    mutex_index: _WorkspaceMutexIndex,
    callgraph: CallGraph,
    locks_may_acquire: Mapping[str, set[str]],
) -> set[str]:
    out: set[str] = set()
    if mod.scope is None:
        return out
    scope = mod.scope
    fn_sid = id(fn.node)
    stack: list[ast.AST] = list(reversed(fn.node.body))
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        if isinstance(node, (ast.With, ast.AsyncWith)):
            for item in node.items:
                lks = _resolve_lock_expr(item.context_expr, {}, fn, mod, scope, fn_sid, mutex_index)
                out.update(lk for lk in lks if lk != _DYNAMIC_SENTINEL)
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Attribute) and node.func.attr == "acquire":
                lks = _resolve_lock_expr(node.func.value, {}, fn, mod, scope, fn_sid, mutex_index)
                out.update(lk for lk in lks if lk != _DYNAMIC_SENTINEL)
            ref = scope.resolve_call(node.func, fn_sid)
            ckey = _resolve_callee_key(ref, mod, callgraph)
            if ckey is not None and ckey in locks_may_acquire:
                out.update(locks_may_acquire[ckey])
        stack.extend(reversed(list(ast.iter_child_nodes(node))))
    return out


def _resolve_callee_key(
    ref: object, mod: ParsedModule, callgraph: CallGraph
) -> str | None:
    node_id = getattr(ref, "local_func_node_id", None)
    if node_id is not None:
        local_fn = mod.functions_by_id.get(node_id)
        if local_fn is not None:
            return callgraph.key_for_function(local_fn)
    canon = getattr(ref, "canonical", None)
    if canon is not None:
        if canon in callgraph.canonical_to_key:
            return callgraph.canonical_to_key[canon]
        if canon in callgraph.functions:
            return canon
    return None


def _normalize_class_type(
    raw: str | None, scope: ModuleScope, scope_id: int, mod_name: str
) -> tuple[str, str] | None:
    """Resolve an annotated parameter/var type to ``(module_name, class_qualname)``."""
    if not raw:
        return None
    parts = raw.split(".")
    rref = scope.resolve_name(parts[0], scope_id)
    if rref.kind == "import" and rref.canonical is not None:
        full = ".".join([rref.canonical, *parts[1:]])
        if "." in full:
            m_part, c_part = full.rsplit(".", 1)
            return (m_part, c_part)
        return None
    if raw in scope.class_scope_ids:
        return (mod_name, raw)
    return None


def _resolve_lock_expr(
    expr: ast.expr,
    lock_aliases: Mapping[str, frozenset[str]],
    fn: ParsedFunction,
    mod: ParsedModule,
    scope: ModuleScope,
    scope_id: int,
    mutex_index: _WorkspaceMutexIndex,
) -> frozenset[str]:
    """Resolve ``expr`` strictly to proven ``threading.Lock``/``RLock`` identifiers."""
    if isinstance(expr, ast.Name):
        name = expr.id
        if name in lock_aliases:
            return lock_aliases[name]
        ref = scope.resolve_name(name, scope_id)
        if ref.kind == "global":
            fq = f"{mod.module_name}.{name}"
            if fq in mutex_index.global_locks:
                return frozenset({fq})
            return frozenset()
        if ref.kind == "import" and ref.canonical is not None:
            if ref.canonical in mutex_index.global_locks:
                return frozenset({ref.canonical})
            return frozenset()
        return frozenset()

    chain = extract_attr_chain(expr)
    if chain is None or len(chain) < 2:
        return frozenset()

    root = chain[0]
    if len(chain) == 2:
        attr = chain[1]
        if root == "self" and fn.has_implicit_receiver() and fn.enclosing_class is not None:
            key = (mod.module_name, fn.enclosing_class)
            if attr in mutex_index.instance_mutex_attrs.get(key, {}):
                return frozenset({f"{mod.module_name}.{fn.enclosing_class}@self.{attr}"})
            if attr in mutex_index.class_mutex_attrs.get(key, {}):
                return frozenset({f"{mod.module_name}.{fn.enclosing_class}.{attr}"})
            return frozenset()
        ref = scope.resolve_name(root, scope_id)
        if ref.kind in ("param", "local"):
            raw_t = scope._lookup_receiver_type(root, ref, scope_id)
            cls_pair = _normalize_class_type(raw_t, scope, scope_id, mod.module_name)
            if cls_pair is not None:
                if attr in mutex_index.instance_mutex_attrs.get(cls_pair, {}):
                    return frozenset({f"{cls_pair[0]}.{cls_pair[1]}@{root}.{attr}"})
                if attr in mutex_index.class_mutex_attrs.get(cls_pair, {}):
                    return frozenset({f"{cls_pair[0]}.{cls_pair[1]}.{attr}"})
            return frozenset()
        if ref.kind == "global" and root in scope.class_scope_ids:
            fq = f"{mod.module_name}.{root}.{attr}"
            if fq in mutex_index.global_locks:
                return frozenset({fq})

    rref = scope.resolve_name(root, scope_id)
    if rref.kind == "import" and rref.canonical is not None:
        full = ".".join([rref.canonical, *chain[1:]])
        if full in mutex_index.global_locks:
            return frozenset({full})
    return frozenset()


class _AcquireSemantics(NamedTuple):
    must_block: bool
    may_block: bool


def _eval_num_const(expr: ast.expr) -> int | float | None:
    if isinstance(expr, ast.Constant) and type(expr.value) in (int, float):
        return expr.value
    if isinstance(expr, ast.UnaryOp) and isinstance(expr.op, (ast.UAdd, ast.USub)):
        inner = _eval_num_const(expr.operand)
        if inner is None:
            return None
        return inner if isinstance(expr.op, ast.UAdd) else -inner
    return None


def _classify_acquire_call(call: ast.Call) -> _AcquireSemantics:
    """Classify whether ``lock.acquire(...)`` must block and whether it may block."""
    if len(call.args) > 2 or any(isinstance(a, ast.Starred) for a in call.args):
        return _AcquireSemantics(must_block=False, may_block=True)
    blocking_expr: ast.expr | None = call.args[0] if len(call.args) >= 1 else None
    timeout_expr: ast.expr | None = call.args[1] if len(call.args) >= 2 else None
    for kw in call.keywords:
        if kw.arg == "blocking":
            if blocking_expr is not None:
                return _AcquireSemantics(must_block=False, may_block=True)
            blocking_expr = kw.value
        elif kw.arg == "timeout":
            if timeout_expr is not None:
                return _AcquireSemantics(must_block=False, may_block=True)
            timeout_expr = kw.value
        else:
            return _AcquireSemantics(must_block=False, may_block=True)

    if blocking_expr is None:
        blk_val: bool | None = True
    elif isinstance(blocking_expr, ast.Constant) and isinstance(
        blocking_expr.value, (bool, int)
    ):
        blk_val = bool(blocking_expr.value)
    else:
        blk_val = None

    if timeout_expr is None:
        to_val: int | float | None = -1
    elif isinstance(timeout_expr, ast.Constant) and isinstance(
        timeout_expr.value, bool
    ):
        to_val = int(timeout_expr.value)
    else:
        to_val = _eval_num_const(timeout_expr)

    is_neg_one = to_val is not None and to_val == -1
    try:
        is_finite_nonneg = (
            to_val is not None and math.isfinite(float(to_val)) and to_val >= 0
        )
    except OverflowError:
        is_finite_nonneg = False
    must_block = (blk_val is True) and is_neg_one
    may_block = not (blk_val is False or is_finite_nonneg)
    return _AcquireSemantics(must_block=must_block, may_block=may_block)


def _eval_int_const(expr: ast.expr) -> int | None:
    if isinstance(expr, ast.Constant) and type(expr.value) is int:
        return expr.value
    if isinstance(expr, ast.UnaryOp) and isinstance(expr.op, (ast.UAdd, ast.USub)):
        inner = _eval_int_const(expr.operand)
        if inner is None:
            return None
        return inner if isinstance(expr.op, ast.UAdd) else -inner
    return None


def _is_nonneg_int_const(expr: ast.expr) -> bool:
    val = _eval_int_const(expr)
    return val is not None and val >= 0


def _is_small_nonneg_int_const(expr: ast.expr, *, limit: int = 60) -> bool:
    val = _eval_int_const(expr)
    return val is not None and 0 <= val <= limit


def _node_own_exceptions(
    expr: ast.AST | None,
    fn: ParsedFunction,
    cfg: SSACFG,
    scope: ModuleScope,
    scope_id: int,
    mutex_index: _WorkspaceMutexIndex,
    lock_aliases: Mapping[str, frozenset[str]],
    min_depth: Mapping[str, int],
) -> frozenset[str] | None:
    """Return exceptions raised by ``expr`` itself after its children evaluate, or None if unknown."""
    if expr is None or isinstance(
        expr,
        (
            ast.Constant,
            ast.UnaryOp,
            ast.Compare,
            ast.BoolOp,
            ast.Tuple,
            ast.List,
            ast.Set,
            ast.Dict,
            ast.IfExp,
            ast.NamedExpr,
            ast.ListComp,
            ast.SetComp,
            ast.DictComp,
            ast.GeneratorExp,
            ast.Lambda,
        ),
    ):
        return frozenset()
    if isinstance(expr, ast.Name):
        # Local parameters and bound module globals/locks are assumed defined; NameError possible if unknown.
        ref = scope.resolve_name(expr.id, scope_id)
        if ref.kind in ("param", "local", "global", "import", "builtin", "local_func"):
            return frozenset()
        return frozenset({"NameError"})
    if isinstance(expr, ast.BinOp):
        out: set[str] = set()
        if isinstance(expr.op, (ast.Div, ast.FloorDiv, ast.Mod)):
            if not (isinstance(expr.right, ast.Constant) and expr.right.value not in (0, 0.0, False)):
                out.add("ZeroDivisionError")
        elif isinstance(expr.op, ast.LShift):
            if not _is_small_nonneg_int_const(expr.right):
                out.add("ValueError")
                out.add("OverflowError")
        elif isinstance(expr.op, ast.RShift):
            if not _is_nonneg_int_const(expr.right):
                out.add("ValueError")
        elif isinstance(expr.op, ast.Pow):
            if not _is_small_nonneg_int_const(expr.right):
                out.add("ZeroDivisionError")
                out.add("OverflowError")
                out.add("ValueError")
        both_int = _is_known_int_expr(expr.left, cfg) and _is_known_int_expr(expr.right, cfg)
        if isinstance(expr.op, ast.Div) and both_int:
            out.add("OverflowError")
        elif not both_int:
            if not (
                isinstance(expr.left, ast.Constant)
                and isinstance(expr.right, ast.Constant)
                and type(expr.left.value) is type(expr.right.value)
            ):
                out.add("TypeError")
        return frozenset(out)
    if isinstance(expr, ast.Subscript):
        return frozenset({"IndexError", "KeyError", "TypeError"})
    if isinstance(expr, ast.Attribute):
        if isinstance(expr.value, ast.Name) and expr.value.id == "self":
            return frozenset()
        return frozenset({"AttributeError"})
    if isinstance(expr, ast.Call):
        if isinstance(expr.func, ast.Attribute) and expr.func.attr == "acquire":
            if not expr.args and not expr.keywords:
                lks = _resolve_lock_expr(
                    expr.func.value, lock_aliases, fn, _mod_placeholder(scope), scope, scope_id, mutex_index
                )
                if lks and _DYNAMIC_SENTINEL not in lks:
                    return frozenset()
        if isinstance(expr.func, ast.Attribute) and expr.func.attr == "release":
            if not expr.args and not expr.keywords:
                lks = _resolve_lock_expr(
                    expr.func.value, lock_aliases, fn, _mod_placeholder(scope), scope, scope_id, mutex_index
                )
                if len(lks) == 1:
                    only = next(iter(lks))
                    if only != _DYNAMIC_SENTINEL and min_depth.get(only, 0) >= 1:
                        return frozenset()
                return frozenset({"RuntimeError"})
        return None
    return None


def _mod_placeholder(scope: ModuleScope) -> ParsedModule:
    return ParsedModule(
        filename=scope.filename,
        module_name=scope.module_name,
        source="",
        source_lines=(),
        tree=None,
        scope=scope,
        functions=(),
        functions_by_id={},
        functions_by_qualname={},
        diagnostics=(),
    )


def _is_known_int_expr(expr: ast.expr, cfg: SSACFG) -> bool:
    if isinstance(expr, ast.Constant) and type(expr.value) is int:
        return True
    if isinstance(expr, ast.Name):
        return isinstance(cfg.param_types.get(expr.id), IntType)
    return False


def _raised_exc_names(exc_expr: ast.expr | None, scope: ModuleScope, scope_id: int) -> frozenset[str] | None:
    if exc_expr is None:
        return None
    target = exc_expr.func if isinstance(exc_expr, ast.Call) else exc_expr
    ref = scope.resolve_call(target, scope_id)
    if ref.canonical is not None:
        return frozenset({normalize_exc_name(ref.canonical)})
    if isinstance(target, ast.Name):
        return frozenset({normalize_exc_name(target.id)})
    return None


def _handler_caught_names(
    bb: BasicBlock, scope: ModuleScope, scope_id: int
) -> tuple[str, ...] | None:
    """Return caught exception names for an ``except`` block, ``()`` if catch-all, or ``None`` if not a handler."""
    for ins in bb.instrs:
        if isinstance(ins, ExceptMatchInstr):
            if ins.exc_type is None:
                return ()
            nodes = ins.exc_type.elts if isinstance(ins.exc_type, ast.Tuple) else [ins.exc_type]
            names: list[str] = []
            for n in nodes:
                ref = scope.resolve_call(n, scope_id)
                if ref.canonical is not None:
                    names.append(normalize_exc_name(ref.canonical))
                elif isinstance(n, ast.Name):
                    names.append(normalize_exc_name(n.id))
                else:
                    names.append("<unknown>")
            return tuple(names)
    return None


def _is_always_unwind_block(bb: BasicBlock) -> bool:
    """Return True if ``bb`` is a ``with`` exit unwind or ``finally`` exceptional block."""
    if not bb.instrs:
        return False
    first = bb.instrs[0]
    if isinstance(first, WithExitInstr) and first.is_exceptional:
        return True
    return not any(isinstance(ins, ExceptMatchInstr) for ins in bb.instrs)


def _find_bypass_handler(
    bid: int, cfg: SSACFG
) -> int | None:
    """Find the enclosing ``finally_exc`` or outer handler block when a typed ``except`` misses."""
    containing: list[TryIR] = [tr for tr in cfg.trys if bid in tr.body_ids]
    # Innermost try has the fewest body blocks.
    containing.sort(key=lambda tr: len(tr.body_ids))
    for tr in containing:
        if tr.finally_exc_entry_id is not None:
            return tr.finally_exc_entry_id
    # Check if any handler block itself has an exception edge (pointing to outer with/try).
    for tr in containing:
        for hbid in tr.handler_entry_ids:
            hbb = cfg.blocks.get(hbid)
            if hbb is not None and hbb.exception_succs:
                return hbb.exception_succs[0]
    return None


# ---------------------------------------------------------------------------
# Intra-procedural SSACFG concurrency analyzer
# ---------------------------------------------------------------------------


def _analyze_fn_concurrency(
    *,
    fn_key: str,
    owner_key: str,
    fn: ParsedFunction,
    mod: ParsedModule,
    cfg: SSACFG,
    callgraph: CallGraph,
    mutex_index: _WorkspaceMutexIndex,
    stubs: StubRegistry,
    locks_may_acquire: Mapping[str, set[str]],
    get_cfg: object,
    active: frozenset[str],
    initial_min: Mapping[str, int],
    initial_max: Mapping[str, int],
    param_lock_aliases: Mapping[str, frozenset[str]],
    param_shared_aliases: Mapping[str, frozenset[str]],
    extra_reentrant: frozenset[str],
    is_entrypoint: bool,
) -> _FnConcurrencyData:
    data = _FnConcurrencyData()
    assert mod.scope is not None
    scope = mod.scope
    fn_sid = id(fn.node)
    fn_scope: ScopeInfo = scope.get_scope(fn.node)
    aliases = scope.module_scope().import_aliases
    synthetic_names: frozenset[str] = frozenset(
        ins.target.name
        for _, ins in cfg.iter_instructions(reachable_only=False)
        if isinstance(ins, AssignInstr) and ins.is_synthetic
    )

    # Mark unaliased lock-annotated parameters as unknown dynamic locks across callers.
    reentrant_set = extra_reentrant
    init_lock_aliases: dict[str, frozenset[str]] = dict(param_lock_aliases)
    for arg in fn.iter_arg_nodes():
        if arg.arg in init_lock_aliases:
            continue
        ak = _lock_ann_kind(arg.annotation, aliases)
        if ak is not None:
            # An unaliased lock parameter passed from outside cannot be assumed equal across callers.
            init_lock_aliases[arg.arg] = frozenset({_DYNAMIC_SENTINEL})

    init_state = _LockState(
        min_depth=_pack_depths(initial_min),
        max_depth=_pack_depths(initial_max),
        lock_aliases=_pack_aliases(init_lock_aliases),
        shared_aliases=_pack_aliases(param_shared_aliases),
        with_locks=(),
        with_dyn=frozenset(),
        dyn_acq=False,
    )

    rpo = cfg.rpo_blocks(include_exceptions=True)
    if not rpo:
        return data
    rpo_rank = {bb.id: i for i, bb in enumerate(rpo)}
    in_states: dict[int, _LockState] = {cfg.entry_id: init_state}
    worklist: list[int] = [cfg.entry_id]
    queued: set[int] = {cfg.entry_id}
    max_steps = max(_MIN_WORKLIST_STEPS, len(rpo) * _MAX_WORKLIST_FACTOR)
    steps = 0
    converged = True

    seen_accesses: set[tuple[str, frozenset[str], int, int, bool, bool, frozenset[str]]] = set()
    seen_edges: set[tuple[str, str, int, int, str]] = set()
    seen_self_dl: set[tuple[str, int]] = set()
    seen_multi_dl: set[tuple[str, str, int]] = set()
    seen_unmatched: set[tuple[str, int, str]] = set()
    seen_dyn: set[tuple[str, int]] = set()

    def _loc(node: ast.AST) -> SourceLocation:
        return SourceLocation.from_node(fn.filename, node)

    def _record_access(
        var_name: str,
        must_held: frozenset[str],
        loc: SourceLocation,
        *,
        is_write: bool,
        under_dyn: bool,
        expected_recv: tuple[str, str] | None = None,  # (mod.Cls, recv_name)
    ) -> None:
        # For instance fields `mod.Cls@recv.attr`, only global locks or locks on the SAME
        # receiver (`mod.Cls@recv.<lock>`) synchronize that instance; normalize instance locks
        # to `mod.Cls@<inst>.<lock>` so consistent per-instance locking matches across methods.
        if expected_recv is not None:
            cls_fq, recv_name = expected_recv
            effective: set[str] = set()
            for lk in must_held:
                parts = _instance_lock_parts(lk)
                if parts is None:
                    effective.add(lk)  # Global lock guards all instances.
                elif parts[0] == cls_fq and parts[1] == recv_name:
                    effective.add(f"{cls_fq}@<inst>.{parts[2]}")
            eff_held = frozenset(effective)
        else:
            # Module globals, class attributes, and nonlocals are shared across all instances,
            # so per-instance mutexes (`mod.Cls@recv.attr`) cannot synchronize them.
            eff_held = frozenset(lk for lk in must_held if _instance_lock_parts(lk) is None)
        k = (var_name, eff_held, loc.line, loc.col, is_write, under_dyn, must_held)
        if k in seen_accesses:
            return
        seen_accesses.add(k)
        data.accesses.append(
            SharedAccess(
                var_name=var_name,
                held_locks=eff_held,
                location=loc,
                func_qualname=fn.qualname,
                is_write=is_write,
                owner_key=owner_key,
                under_dynamic_lock=under_dyn,
                raw_held_locks=must_held,
            )
        )

    def _record_edge(src: str, dst: str, loc: SourceLocation) -> None:
        if src == dst:
            return
        sp = _instance_lock_parts(src)
        dp = _instance_lock_parts(dst)
        if sp is not None and dp is not None and sp[0] == dp[0] and sp[2] == dp[2] and sp[1] != dp[1]:
            mk = (src, dst, loc.line)
            if mk not in seen_multi_dl:
                seen_multi_dl.add(mk)
                data.multi_instance_deadlocks.append((src, dst, loc))
        norm_src = _normalize_lock_for_graph(src)
        norm_dst = _normalize_lock_for_graph(dst)
        if norm_src == norm_dst:
            return
        ek = (norm_src, norm_dst, loc.line, loc.col, owner_key)
        if ek not in seen_edges:
            seen_edges.add(ek)
            data.edges.append(
                LockEdge(
                    src=norm_src,
                    dst=norm_dst,
                    location=loc,
                    func_qualname=fn.qualname,
                    owner_key=owner_key,
                )
            )

    def _record_self_dl(lname: str, loc: SourceLocation) -> None:
        sk = (lname, loc.line)
        if sk not in seen_self_dl:
            seen_self_dl.add(sk)
            data.self_deadlocks.append((lname, loc))

    def _record_unmatched(lname: str, loc: SourceLocation, detail: str) -> None:
        uk = (lname, loc.line, detail)
        if uk not in seen_unmatched:
            seen_unmatched.add(uk)
            data.unmatched.append((lname, loc, detail))

    def _record_dyn(txt: str, loc: SourceLocation) -> None:
        dk = (txt, loc.line)
        if dk not in seen_dyn:
            seen_dyn.add(dk)
            data.dynamic_locks.append((txt, loc))

    def _record_exc_exit(
        snap: _LockState, exc_names: frozenset[str] | None, loc: SourceLocation
    ) -> None:
        if is_entrypoint:
            return
        s_min = snap.min_map()
        s_max = snap.max_map()
        if not data.has_exc_exit:
            data.exc_exit_min_depth = dict(s_min)
            data.exc_exit_max_depth = dict(s_max)
            data.exc_exit_loc = loc
            data.has_exc_exit = True
        else:
            all_min_k = set(data.exc_exit_min_depth) | set(s_min)
            data.exc_exit_min_depth = {
                k: min(data.exc_exit_min_depth.get(k, 0), s_min.get(k, 0))
                for k in all_min_k
                if min(data.exc_exit_min_depth.get(k, 0), s_min.get(k, 0)) > 0
            }
            all_max_k = set(data.exc_exit_max_depth) | set(s_max)
            data.exc_exit_max_depth = {
                k: max(data.exc_exit_max_depth.get(k, 0), s_max.get(k, 0))
                for k in all_max_k
                if max(data.exc_exit_max_depth.get(k, 0), s_max.get(k, 0)) > 0
            }
        if exc_names is None:
            data.exc_exit_unbounded = True
        else:
            data.exc_exit_names.update(exc_names)

    def _check_exit_leaks(max_d: Mapping[str, int], loc: SourceLocation, reason: str) -> None:
        if not is_entrypoint:
            return
        for lk, depth in sorted(max_d.items()):
            base = initial_max.get(lk, 0)
            if depth > base:
                _record_unmatched(
                    lk,
                    loc,
                    f"lock `{_format_lock_label(lk)}` may remain held on {reason}",
                )

    def _do_acquire(
        lks: frozenset[str],
        loc: SourceLocation,
        expr_txt: str,
        min_d: dict[str, int],
        max_d: dict[str, int],
        *,
        guaranteed: bool,
        blocking: bool = True,
    ) -> str | None:
        if not lks or _DYNAMIC_SENTINEL in lks:
            _record_dyn(expr_txt, loc)
            return None
        may = {k for k, v in max_d.items() if v > 0}
        for lk in sorted(lks):
            data.acquired_locks.add(lk)
            if blocking:
                if lk in may and not _is_lock_reentrant(lk, mutex_index, reentrant_set):
                    _record_self_dl(lk, loc)
                for prev in sorted(may):
                    if prev != lk:
                        _record_edge(prev, lk, loc)
            max_d[lk] = min(_MAX_LOCK_DEPTH, max_d.get(lk, 0) + 1)
        if guaranteed and len(lks) == 1:
            only = next(iter(lks))
            min_d[only] = min(_MAX_LOCK_DEPTH, min_d.get(only, 0) + 1)
            return only
        return None

    def _do_release(
        lks: frozenset[str],
        loc: SourceLocation,
        expr_txt: str,
        min_d: dict[str, int],
        max_d: dict[str, int],
    ) -> None:
        if not lks or _DYNAMIC_SENTINEL in lks:
            _record_dyn(expr_txt, loc)
            return
        if len(lks) == 1:
            lk = next(iter(lks))
            if min_d.get(lk, 0) <= 0:
                _record_unmatched(
                    lk,
                    loc,
                    f"`{_format_lock_label(lk)}.release()` called when lock is not guaranteed held",
                )
            else:
                min_d[lk] -= 1
                if min_d[lk] <= 0:
                    min_d.pop(lk, None)
            if max_d.get(lk, 0) > 0:
                max_d[lk] -= 1
                if max_d[lk] <= 0:
                    max_d.pop(lk, None)
        else:
            for lk in sorted(lks):
                if min_d.get(lk, 0) <= 0:
                    _record_unmatched(
                        lk,
                        loc,
                        f"`release()` on ambiguous lock alias `{expr_txt}` may release unheld `{_format_lock_label(lk)}`",
                    )
                min_d.pop(lk, None)

    def _shared_targets_of_name(
        name: str, shared_aliases: Mapping[str, frozenset[str]], scope_id: int
    ) -> frozenset[str]:
        if name in shared_aliases:
            return shared_aliases[name]
        if name in synthetic_names:
            return frozenset()
        if name in scope.lock_globals:
            return frozenset()
        if name in scope.class_bases:
            return frozenset()
        if name in scope.immutable_constants and not _is_cross_mod_written(name):
            return frozenset()
        if name in fn_scope.nonlocals_declared or name in fn_scope.free_vars:
            return frozenset({f"{mod.module_name}.<nonlocal>.{name}"})
        ref = scope.resolve_name(name, scope_id)
        if ref.kind == "global":
            fq = f"{mod.module_name}.{name}"
            if fq in mutex_index.global_locks:
                return frozenset()
            return frozenset({fq})
        if ref.kind == "import" and ref.canonical is not None:
            if ref.canonical in mutex_index.global_locks:
                return frozenset()
            if _is_immutable_or_callable_import(ref.canonical, mutex_index, callgraph):
                return frozenset()
            mod_recs = scope.module_scope().bindings.get(name, ())
            if mod_recs and all(r.kind.value == "import" for r in mod_recs):
                return frozenset()
            return frozenset({ref.canonical})
        if ref.kind == "unknown":
            return frozenset({f"{mod.module_name}.<unknown>.{name}"})
        return frozenset()

    def _instance_field_of_attr(
        attr_node: ast.Attribute, scope_id: int
    ) -> tuple[str, tuple[str, str]] | None:
        if not isinstance(attr_node.value, ast.Name):
            return None
        root = attr_node.value.id
        attr = attr_node.attr
        if root == "self" and fn.has_implicit_receiver() and fn.enclosing_class is not None:
            cls_fq = f"{mod.module_name}.{fn.enclosing_class}"
            if (fn.enclosing_class, attr) in scope.class_methods:
                return None
            key = (mod.module_name, fn.enclosing_class)
            if (
                attr in mutex_index.instance_mutex_attrs.get(key, {})
                or attr in mutex_index.class_mutex_attrs.get(key, {})
            ):
                return None
            return (f"{cls_fq}.{attr}", (cls_fq, "self"))
        ref = scope.resolve_name(root, scope_id)
        if ref.kind == "param":
            raw_t = scope._lookup_receiver_type(root, ref, scope_id)
            cls_pair = _normalize_class_type(raw_t, scope, scope_id, mod.module_name)
            if cls_pair is not None:
                cmod = mutex_index.modules_by_name.get(cls_pair[0])
                if cmod is not None and cmod.scope is not None:
                    if (cls_pair[1], attr) in cmod.scope.class_methods:
                        return None
                if (
                    attr in mutex_index.instance_mutex_attrs.get(cls_pair, {})
                    or attr in mutex_index.class_mutex_attrs.get(cls_pair, {})
                ):
                    return None
                cls_fq = f"{cls_pair[0]}.{cls_pair[1]}"
                return (f"{cls_fq}.{attr}", (cls_fq, root))
            # Unannotated peer instance parameter inside a class method (e.g. `transfer(self, other)`).
            if (
                fn.has_implicit_receiver()
                and fn.enclosing_class is not None
                and raw_t is None
                and root != "self"
            ):
                if (fn.enclosing_class, attr) in scope.class_methods:
                    return None
                key = (mod.module_name, fn.enclosing_class)
                if (
                    attr in mutex_index.instance_mutex_attrs.get(key, {})
                    or attr in mutex_index.class_mutex_attrs.get(key, {})
                ):
                    return None
                cls_fq = f"{mod.module_name}.{fn.enclosing_class}"
                return (f"{cls_fq}.{attr}", (cls_fq, root))
        return None

    global_imm_cache: dict[str, bool] = {}
    cross_mod_write_cache: dict[str, bool] = {}
    class_attr_imm_cache: dict[tuple[str, str, str], bool] = {}

    def _is_cross_mod_written(name: str) -> bool:
        cached = cross_mod_write_cache.get(name)
        if cached is None:
            cached = _has_cross_module_attr_write(name, mod, mutex_index.modules_by_name)
            cross_mod_write_cache[name] = cached
        return cached

    def _is_expr_known_immutable(expr: ast.AST, scope_obj: ModuleScope, scope_id: int) -> bool:
        if isinstance(expr, ast.Constant):
            return True
        if isinstance(expr, ast.Tuple):
            return all(
                not isinstance(e, ast.Starred) and _is_expr_known_immutable(e, scope_obj, scope_id)
                for e in expr.elts
            )
        if isinstance(expr, ast.Call):
            cref = scope_obj.resolve_call(expr.func, scope_id)
            if cref.is_shadowed_builtin:
                return False
            if cref.canonical in _IMMUTABLE_RETURNING_BUILTINS:
                return True
            if cref.canonical in ("builtins.tuple", "builtins.frozenset"):

                def _is_range_fn(f: ast.expr) -> bool:
                    rc = scope_obj.resolve_call(f, scope_id)
                    return not rc.is_shadowed_builtin and rc.canonical == "builtins.range"

                def _is_str_bytes(a: ast.expr) -> bool:
                    if isinstance(a, ast.Constant) and isinstance(a.value, (str, bytes)):
                        return True
                    if isinstance(a, ast.Call):
                        ac = scope_obj.resolve_call(a.func, scope_id)
                        return not ac.is_shadowed_builtin and ac.canonical in (
                            "builtins.str",
                            "builtins.bytes",
                        )
                    if isinstance(a, ast.Name):
                        anref = scope_obj.resolve_name(a.id, scope_id)
                        araw = scope_obj._lookup_receiver_type(a.id, anref, scope_id)
                        return araw is not None and araw.strip() in (
                            "str",
                            "bytes",
                            "builtins.str",
                            "builtins.bytes",
                        )
                    return False

                return _is_immutable_collection_call(
                    expr,
                    lambda e: _is_expr_known_immutable(e, scope_obj, scope_id),
                    is_ctor_fn=lambda _: True,
                    is_range_fn=_is_range_fn,
                    is_str_or_bytes_expr=_is_str_bytes,
                )
            return False
        if isinstance(expr, ast.UnaryOp):
            if isinstance(expr.op, ast.Not):
                return True
            return _is_expr_known_immutable(expr.operand, scope_obj, scope_id)
        if isinstance(expr, ast.Compare):
            return True
        if isinstance(expr, ast.BoolOp):
            return all(_is_expr_known_immutable(v, scope_obj, scope_id) for v in expr.values)
        if isinstance(expr, ast.BinOp):
            return _is_expr_known_immutable(
                expr.left, scope_obj, scope_id
            ) and _is_expr_known_immutable(expr.right, scope_obj, scope_id)
        if isinstance(expr, ast.IfExp):
            return _is_expr_known_immutable(
                expr.body, scope_obj, scope_id
            ) and _is_expr_known_immutable(expr.orelse, scope_obj, scope_id)
        if isinstance(expr, ast.NamedExpr):
            return _is_expr_known_immutable(expr.value, scope_obj, scope_id)
        if isinstance(expr, ast.Attribute):
            cls_pair: tuple[str, str] | None = None
            attr_name = expr.attr
            if isinstance(expr.value, ast.Name):
                root = expr.value.id
                if root == "self" and fn.has_implicit_receiver() and fn.enclosing_class is not None:
                    cls_pair = (mod.module_name, fn.enclosing_class)
                else:
                    nref = scope_obj.resolve_name(root, scope_id)
                    raw_t = scope_obj._lookup_receiver_type(root, nref, scope_id)
                    cls_pair = _normalize_class_type(raw_t, scope_obj, scope_id, mod.module_name)
                    if (
                        cls_pair is None
                        and nref.kind == "param"
                        and fn.has_implicit_receiver()
                        and fn.enclosing_class is not None
                        and raw_t is None
                    ):
                        cls_pair = (mod.module_name, fn.enclosing_class)
            if cls_pair is not None:
                ckey = (cls_pair[0], cls_pair[1], attr_name)
                cached_a = class_attr_imm_cache.get(ckey)
                if cached_a is None:
                    cached_a = _is_class_attr_immutable(cls_pair, attr_name, mutex_index)
                    class_attr_imm_cache[ckey] = cached_a
                return cached_a
            return False
        if isinstance(expr, ast.Name):
            nref = scope_obj.resolve_name(expr.id, scope_id)
            if nref.kind == "global":
                if _is_cross_mod_written(expr.id):
                    return False
                if expr.id in scope_obj.immutable_constants:
                    return True
                raw_t = scope_obj._lookup_receiver_type(expr.id, nref, scope_id)
                if _is_known_immutable_type(raw_t):
                    return True
                if (
                    raw_t is None
                    or raw_t in _TUPLE_TYPE_NAMES
                    or raw_t in _FROZENSET_TYPE_NAMES
                ):
                    cached = global_imm_cache.get(expr.id)
                    if cached is None:
                        cached = _is_global_init_immutable(
                            expr.id, mod, modules_by_name=mutex_index.modules_by_name
                        )
                        global_imm_cache[expr.id] = cached
                    return cached
                return False
            if expr.id in scope_obj.immutable_constants:
                return True
            raw_t = scope_obj._lookup_receiver_type(expr.id, nref, scope_id)
            if _is_known_immutable_type(raw_t):
                return True
            return False
        return False

    def _expr_shared_origins(
        expr: ast.AST, shared_aliases: Mapping[str, frozenset[str]], scope_id: int
    ) -> frozenset[str]:
        if isinstance(expr, ast.Name):
            return _shared_targets_of_name(expr.id, shared_aliases, scope_id)
        if isinstance(expr, ast.Subscript):
            return _expr_shared_origins(expr.value, shared_aliases, scope_id)
        if isinstance(expr, ast.Attribute):
            inst = _instance_field_of_attr(expr, scope_id)
            if inst is not None:
                return frozenset({inst[0]})
            chain = extract_attr_chain(expr)
            if chain is not None:
                rref = scope.resolve_name(chain[0], scope_id)
                if rref.kind == "global" and chain[0] in scope.class_scope_ids:
                    fq = f"{mod.module_name}.{'.'.join(chain)}"
                    if (
                        fq not in mutex_index.global_locks
                        and not (len(chain) == 2 and (chain[0], chain[1]) in scope.class_methods)
                    ):
                        return frozenset({fq})
                if rref.kind == "import" and rref.canonical is not None:
                    full = ".".join([rref.canonical, *chain[1:]])
                    if full not in mutex_index.global_locks and not _is_immutable_or_callable_import(
                        full, mutex_index, callgraph
                    ):
                        return frozenset({full})
            return _expr_shared_origins(expr.value, shared_aliases, scope_id)
        if isinstance(expr, ast.IfExp):
            return _expr_shared_origins(expr.body, shared_aliases, scope_id) | _expr_shared_origins(
                expr.orelse, shared_aliases, scope_id
            )
        if isinstance(expr, ast.BoolOp):
            out: set[str] = set()
            for v in expr.values:
                out.update(_expr_shared_origins(v, shared_aliases, scope_id))
            return frozenset(out)
        if isinstance(expr, ast.NamedExpr):
            return _expr_shared_origins(expr.value, shared_aliases, scope_id)
        if isinstance(expr, ast.Tuple):
            tup_out: set[str] = set()
            for e in expr.elts:
                inner_e = e.value if isinstance(e, ast.Starred) else e
                tup_out.update(_expr_shared_origins(inner_e, shared_aliases, scope_id))
            return frozenset(tup_out)
        if isinstance(expr, ast.Call):
            cref = scope.resolve_call(expr.func, scope_id)
            if not cref.is_shadowed_builtin and cref.canonical == "builtins.tuple":
                call_out: set[str] = set()
                for a in expr.args:
                    inner_a = a.value if isinstance(a, ast.Starred) else a
                    call_out.update(_expr_shared_origins(inner_a, shared_aliases, scope_id))
                return frozenset(call_out)
            return frozenset()
        if isinstance(expr, ast.Await):
            return _expr_shared_origins(expr.value, shared_aliases, scope_id)
        return frozenset()

    def _record_write_ast(
        tgt: ast.AST,
        min_d: dict[str, int],
        max_d: dict[str, int],
        lock_al: dict[str, frozenset[str]],
        shared_al: dict[str, frozenset[str]],
        under_dyn: bool,
        scope_id: int,
        rhs_expr: ast.expr | None = None,
    ) -> None:
        loc = _loc(tgt)
        must = frozenset(k for k, v in min_d.items() if v > 0)
        if isinstance(tgt, ast.Name):
            name = tgt.id
            if name in fn_scope.globals_declared:
                fq = f"{mod.module_name}.{name}"
                _record_access(fq, must, loc, is_write=True, under_dyn=under_dyn)
            elif name in fn_scope.nonlocals_declared:
                _record_access(
                    f"{mod.module_name}.<nonlocal>.{name}",
                    must,
                    loc,
                    is_write=True,
                    under_dyn=under_dyn,
                )
            else:
                if rhs_expr is not None:
                    new_lks = _resolve_lock_expr(rhs_expr, lock_al, fn, mod, scope, scope_id, mutex_index)
                    if new_lks:
                        lock_al[name] = new_lks
                    else:
                        lock_al.pop(name, None)
                    new_sh = _expr_shared_origins(rhs_expr, shared_al, scope_id)
                    if new_sh and not _is_expr_known_immutable(rhs_expr, scope, scope_id):
                        shared_al[name] = new_sh
                    else:
                        shared_al.pop(name, None)
                else:
                    lock_al.pop(name, None)
                    shared_al.pop(name, None)
            return
        if isinstance(tgt, ast.Subscript):
            _scan_expr(tgt.slice, min_d, max_d, lock_al, shared_al, under_dyn, scope_id)
            _scan_write_base(tgt.value, loc, must, min_d, max_d, lock_al, shared_al, under_dyn, scope_id)
            return
        if isinstance(tgt, ast.Attribute):
            inst = _instance_field_of_attr(tgt, scope_id)
            if inst is not None:
                _record_access(inst[0], must, loc, is_write=True, under_dyn=under_dyn, expected_recv=inst[1])
                return
            chain = extract_attr_chain(tgt)
            if chain is not None:
                rref = scope.resolve_name(chain[0], scope_id)
                if rref.kind == "global" and chain[0] in scope.class_scope_ids:
                    _record_access(
                        f"{mod.module_name}.{'.'.join(chain)}", must, loc, is_write=True, under_dyn=under_dyn
                    )
                    return
                if rref.kind == "import" and rref.canonical is not None:
                    _record_access(
                        ".".join([rref.canonical, *chain[1:]]), must, loc, is_write=True, under_dyn=under_dyn
                    )
                    return
            _scan_write_base(tgt.value, loc, must, min_d, max_d, lock_al, shared_al, under_dyn, scope_id)
            return
        if isinstance(tgt, (ast.Tuple, ast.List)):
            if (
                isinstance(rhs_expr, (ast.Tuple, ast.List))
                and len(rhs_expr.elts) == len(tgt.elts)
                and not any(isinstance(e, ast.Starred) for e in (*tgt.elts, *rhs_expr.elts))
            ):
                for c_tgt, c_rhs in zip(tgt.elts, rhs_expr.elts):
                    _record_write_ast(c_tgt, min_d, max_d, lock_al, shared_al, under_dyn, scope_id, c_rhs)
            else:
                for c_tgt in tgt.elts:
                    _record_write_ast(c_tgt, min_d, max_d, lock_al, shared_al, under_dyn, scope_id, None)
            return
        if isinstance(tgt, ast.Starred):
            _record_write_ast(tgt.value, min_d, max_d, lock_al, shared_al, under_dyn, scope_id, None)

    def _scan_write_base(
        base: ast.expr,
        loc: SourceLocation,
        must: frozenset[str],
        min_d: dict[str, int],
        max_d: dict[str, int],
        lock_al: dict[str, frozenset[str]],
        shared_al: dict[str, frozenset[str]],
        under_dyn: bool,
        scope_id: int,
    ) -> None:
        # Walk down nested Subscript/Attribute to find root shared container & scan intermediate slices.
        cur: ast.expr = base
        while isinstance(cur, (ast.Subscript, ast.Attribute)):
            if isinstance(cur, ast.Subscript):
                _scan_expr(cur.slice, min_d, max_d, lock_al, shared_al, under_dyn, scope_id)
                cur = cur.value
            else:
                inst = _instance_field_of_attr(cur, scope_id)
                if inst is not None:
                    _record_access(
                        inst[0], must, loc, is_write=True, under_dyn=under_dyn, expected_recv=inst[1]
                    )
                    return
                chain = extract_attr_chain(cur)
                if chain is not None:
                    rref = scope.resolve_name(chain[0], scope_id)
                    if rref.kind == "global" and chain[0] in scope.class_scope_ids:
                        _record_access(
                            f"{mod.module_name}.{'.'.join(chain)}",
                            must,
                            loc,
                            is_write=True,
                            under_dyn=under_dyn,
                        )
                        return
                    if rref.kind == "import" and rref.canonical is not None:
                        _record_access(
                            ".".join([rref.canonical, *chain[1:]]),
                            must,
                            loc,
                            is_write=True,
                            under_dyn=under_dyn,
                        )
                        return
                cur = cur.value
        if isinstance(cur, ast.Name):
            for sh in sorted(_shared_targets_of_name(cur.id, shared_al, scope_id)):
                _record_access(sh, must, loc, is_write=True, under_dyn=under_dyn)
        else:
            _scan_expr(cur, min_d, max_d, lock_al, shared_al, under_dyn, scope_id)

    def _record_unpack_target(
        utgt: UnpackTarget,
        rhs_expr: ast.expr | None,
        min_d: dict[str, int],
        max_d: dict[str, int],
        lock_al: dict[str, frozenset[str]],
        shared_al: dict[str, frozenset[str]],
        under_dyn: bool,
        scope_id: int,
        loc: SourceLocation,
        *,
        is_element_bind: bool = False,
    ) -> None:
        must = frozenset(k for k, v in min_d.items() if v > 0)
        if utgt.kind == "name" and utgt.var is not None:
            name = utgt.var.name
            if name in fn_scope.globals_declared:
                _record_access(f"{mod.module_name}.{name}", must, loc, is_write=True, under_dyn=under_dyn)
            elif name in fn_scope.nonlocals_declared:
                _record_access(
                    f"{mod.module_name}.<nonlocal>.{name}", must, loc, is_write=True, under_dyn=under_dyn
                )
            elif rhs_expr is not None and not is_element_bind:
                nl = _resolve_lock_expr(rhs_expr, lock_al, fn, mod, scope, scope_id, mutex_index)
                if nl:
                    lock_al[name] = nl
                else:
                    lock_al.pop(name, None)
                ns = _expr_shared_origins(rhs_expr, shared_al, scope_id)
                if ns and not _is_expr_known_immutable(rhs_expr, scope, scope_id):
                    shared_al[name] = ns
                else:
                    shared_al.pop(name, None)
            elif rhs_expr is not None and is_element_bind:
                lock_al.pop(name, None)
                ns = _expr_shared_origins(rhs_expr, shared_al, scope_id)
                if ns and not _is_expr_known_immutable(rhs_expr, scope, scope_id):
                    shared_al[name] = ns
                else:
                    shared_al.pop(name, None)
            else:
                lock_al.pop(name, None)
                shared_al.pop(name, None)
            return
        if utgt.kind in ("subscript", "attr") and utgt.target_ast is not None:
            _record_write_ast(utgt.target_ast, min_d, max_d, lock_al, shared_al, under_dyn, scope_id)
            return
        if utgt.kind == "starred" and utgt.children:
            _record_unpack_target(
                utgt.children[0],
                rhs_expr,
                min_d,
                max_d,
                lock_al,
                shared_al,
                under_dyn,
                scope_id,
                loc,
                is_element_bind=True,
            )
            return
        if utgt.kind == "sequence":
            if (
                not is_element_bind
                and isinstance(rhs_expr, (ast.Tuple, ast.List))
                and len(rhs_expr.elts) == len(utgt.children)
                and not any(isinstance(e, ast.Starred) for e in rhs_expr.elts)
                and not any(c.kind == "starred" for c in utgt.children)
            ):
                for c_tgt, c_expr in zip(utgt.children, rhs_expr.elts):
                    _record_unpack_target(
                        c_tgt, c_expr, min_d, max_d, lock_al, shared_al, under_dyn, scope_id, loc
                    )
            else:
                for c_tgt in utgt.children:
                    _record_unpack_target(
                        c_tgt,
                        rhs_expr,
                        min_d,
                        max_d,
                        lock_al,
                        shared_al,
                        under_dyn,
                        scope_id,
                        loc,
                        is_element_bind=True,
                    )

    callee_exc_exits: list[
        tuple[
            dict[str, int],
            dict[str, int],
            frozenset[str] | None,
            SourceLocation,
            tuple[tuple[str, frozenset[str]], ...],
            tuple[tuple[str, frozenset[str]], ...],
            bool,
        ]
    ] = []

    def _merge_branch_maps(
        out_min: dict[str, int],
        out_max: dict[str, int],
        out_la: dict[str, frozenset[str]],
        out_sa: dict[str, frozenset[str]],
        b_min: dict[str, int],
        b_max: dict[str, int],
        b_la: dict[str, frozenset[str]],
        b_sa: dict[str, frozenset[str]],
    ) -> None:
        all_k = set(out_min) | set(b_min) | set(out_max) | set(b_max)
        new_min = {
            k: min(out_min.get(k, 0), b_min.get(k, 0))
            for k in all_k
            if min(out_min.get(k, 0), b_min.get(k, 0)) > 0
        }
        new_max = {
            k: max(out_max.get(k, 0), b_max.get(k, 0))
            for k in all_k
            if max(out_max.get(k, 0), b_max.get(k, 0)) > 0
        }
        out_min.clear()
        out_min.update(new_min)
        out_max.clear()
        out_max.update(new_max)
        new_la = {
            k: out_la.get(k, frozenset({_DYNAMIC_SENTINEL}))
            | b_la.get(k, frozenset({_DYNAMIC_SENTINEL}))
            for k in set(out_la) | set(b_la)
        }
        out_la.clear()
        out_la.update(new_la)
        for k, v in b_sa.items():
            out_sa[k] = out_sa.get(k, frozenset()) | v

    def _scan_expr(
        expr: ast.AST,
        min_d: dict[str, int],
        max_d: dict[str, int],
        lock_al: dict[str, frozenset[str]],
        shared_al: dict[str, frozenset[str]],
        under_dyn: bool,
        scope_id: int,
        *,
        is_call_target: bool = False,
        skip_acquire_call_id: int | None = None,
        route_exc: Callable[
            [
                frozenset[str] | None,
                SourceLocation,
                dict[str, int],
                dict[str, int],
                dict[str, frozenset[str]],
                dict[str, frozenset[str]],
                bool,
            ],
            None,
        ]
        | None = None,
    ) -> bool:
        """Scan ``expr`` in evaluation order; returns True if an unresolvable lock was acquired."""
        dyn_acquired = False
        must = frozenset(k for k, v in min_d.items() if v > 0)

        def _emit_own(
            node: ast.AST,
            dyn_now: bool,
            c_min: dict[str, int] | None = None,
            c_max: dict[str, int] | None = None,
            c_la: dict[str, frozenset[str]] | None = None,
            c_sa: dict[str, frozenset[str]] | None = None,
        ) -> None:
            if route_exc is None:
                return
            use_min = min_d if c_min is None else c_min
            use_max = max_d if c_max is None else c_max
            use_la = lock_al if c_la is None else c_la
            use_sa = shared_al if c_sa is None else c_sa
            own = _node_own_exceptions(node, fn, cfg, scope, scope_id, mutex_index, use_la, use_min)
            if own is None or own:
                route_exc(own, _loc(node), use_min, use_max, use_la, use_sa, under_dyn or dyn_now)

        if isinstance(expr, ast.Constant):
            return False
        if isinstance(expr, ast.Name):
            if isinstance(expr.ctx, ast.Load) and not is_call_target:
                if expr.id in synthetic_names:
                    return False
                if expr.id in shared_al:
                    for sh in sorted(shared_al[expr.id]):
                        _record_access(sh, must, _loc(expr), is_write=False, under_dyn=under_dyn)
                else:
                    for sh in sorted(_shared_targets_of_name(expr.id, {}, scope_id)):
                        _record_access(sh, must, _loc(expr), is_write=False, under_dyn=under_dyn)
                _emit_own(expr, dyn_acquired)
            return False
        if isinstance(expr, ast.BinOp):
            dyn_acquired |= _scan_expr(
                expr.left, min_d, max_d, lock_al, shared_al, under_dyn, scope_id, route_exc=route_exc
            )
            dyn_acquired |= _scan_expr(
                expr.right, min_d, max_d, lock_al, shared_al, under_dyn or dyn_acquired, scope_id, route_exc=route_exc
            )
            _emit_own(expr, dyn_acquired)
            return dyn_acquired
        if isinstance(expr, ast.BoolOp):
            # Each operand sees locks acquired by earlier operands on the non-short-circuiting path;
            # post-expression state joins all short-circuit exits with the full path.
            cur_min, cur_max = dict(min_d), dict(max_d)
            cur_la, cur_sa = dict(lock_al), dict(shared_al)
            cur_dyn = False
            out_min: dict[str, int] = {}
            out_max: dict[str, int] = {}
            out_la: dict[str, frozenset[str]] = {}
            out_sa: dict[str, frozenset[str]] = {}
            out_dyn = False
            for i, v in enumerate(expr.values):
                cur_dyn |= _scan_expr(
                    v, cur_min, cur_max, cur_la, cur_sa, under_dyn or cur_dyn, scope_id, route_exc=route_exc
                )
                if i == 0:
                    out_min, out_max = dict(cur_min), dict(cur_max)
                    out_la, out_sa = dict(cur_la), dict(cur_sa)
                    out_dyn = cur_dyn
                else:
                    _merge_branch_maps(out_min, out_max, out_la, out_sa, cur_min, cur_max, cur_la, cur_sa)
                    out_dyn = out_dyn or cur_dyn
            min_d.clear()
            min_d.update(out_min)
            max_d.clear()
            max_d.update(out_max)
            lock_al.clear()
            lock_al.update(out_la)
            shared_al.clear()
            shared_al.update(out_sa)
            return out_dyn
        if isinstance(expr, ast.IfExp):
            dyn_acquired |= _scan_expr(
                expr.test, min_d, max_d, lock_al, shared_al, under_dyn, scope_id, route_exc=route_exc
            )
            b_min, b_max = dict(min_d), dict(max_d)
            b_la, b_sa = dict(lock_al), dict(shared_al)
            b_dyn = dyn_acquired | _scan_expr(
                expr.body, b_min, b_max, b_la, b_sa, under_dyn or dyn_acquired, scope_id, route_exc=route_exc
            )
            e_min, e_max = dict(min_d), dict(max_d)
            e_la, e_sa = dict(lock_al), dict(shared_al)
            e_dyn = dyn_acquired | _scan_expr(
                expr.orelse, e_min, e_max, e_la, e_sa, under_dyn or dyn_acquired, scope_id, route_exc=route_exc
            )
            _merge_branch_maps(b_min, b_max, b_la, b_sa, e_min, e_max, e_la, e_sa)
            min_d.clear()
            min_d.update(b_min)
            max_d.clear()
            max_d.update(b_max)
            lock_al.clear()
            lock_al.update(b_la)
            shared_al.clear()
            shared_al.update(b_sa)
            return b_dyn or e_dyn
        if isinstance(expr, ast.Dict):
            for k, v in zip(expr.keys, expr.values):
                if k is not None:
                    dyn_acquired |= _scan_expr(
                        k, min_d, max_d, lock_al, shared_al, under_dyn or dyn_acquired, scope_id, route_exc=route_exc
                    )
                dyn_acquired |= _scan_expr(
                    v, min_d, max_d, lock_al, shared_al, under_dyn or dyn_acquired, scope_id, route_exc=route_exc
                )
            return dyn_acquired
        if isinstance(expr, ast.Subscript):
            # Dereferencing a local alias to a shared container reads the underlying shared state.
            if isinstance(expr.ctx, ast.Load):
                for sh in sorted(_expr_shared_origins(expr.value, shared_al, scope_id)):
                    if isinstance(expr.value, ast.Name) and expr.value.id in shared_al:
                        _record_access(sh, must, _loc(expr), is_write=False, under_dyn=under_dyn)
            dyn_acquired |= _scan_expr(
                expr.value, min_d, max_d, lock_al, shared_al, under_dyn, scope_id, route_exc=route_exc
            )
            dyn_acquired |= _scan_expr(
                expr.slice, min_d, max_d, lock_al, shared_al, under_dyn or dyn_acquired, scope_id, route_exc=route_exc
            )
            _emit_own(expr, dyn_acquired)
            return dyn_acquired
        if isinstance(expr, ast.Attribute):
            if isinstance(expr.ctx, ast.Load) and not is_call_target:
                if isinstance(expr.value, ast.Name) and expr.value.id in shared_al:
                    for sh in sorted(shared_al[expr.value.id]):
                        _record_access(sh, must, _loc(expr), is_write=False, under_dyn=under_dyn)
                    _emit_own(expr, dyn_acquired)
                    return False
                inst = _instance_field_of_attr(expr, scope_id)
                if inst is not None:
                    _record_access(
                        inst[0],
                        must,
                        _loc(expr),
                        is_write=False,
                        under_dyn=under_dyn,
                        expected_recv=inst[1],
                    )
                    _emit_own(expr, dyn_acquired)
                    return False
                chain = extract_attr_chain(expr)
                if chain is not None:
                    rref = scope.resolve_name(chain[0], scope_id)
                    if rref.kind == "global" and chain[0] in scope.class_scope_ids:
                        fq = f"{mod.module_name}.{'.'.join(chain)}"
                        if (
                            fq not in mutex_index.global_locks
                            and not (len(chain) == 2 and (chain[0], chain[1]) in scope.class_methods)
                        ):
                            _record_access(
                                fq,
                                must,
                                _loc(expr),
                                is_write=False,
                                under_dyn=under_dyn,
                            )
                        _emit_own(expr, dyn_acquired)
                        return False
                    if rref.kind == "import" and rref.canonical is not None:
                        full = ".".join([rref.canonical, *chain[1:]])
                        if full not in mutex_index.global_locks and not _is_immutable_or_callable_import(
                            full, mutex_index, callgraph
                        ):
                            _record_access(full, must, _loc(expr), is_write=False, under_dyn=under_dyn)
                        _emit_own(expr, dyn_acquired)
                        return False
            dyn_acquired |= _scan_expr(
                expr.value,
                min_d,
                max_d,
                lock_al,
                shared_al,
                under_dyn,
                scope_id,
                is_call_target=is_call_target,
                skip_acquire_call_id=skip_acquire_call_id,
                route_exc=route_exc,
            )
            if not is_call_target:
                _emit_own(expr, dyn_acquired)
            return dyn_acquired
        if isinstance(expr, ast.NamedExpr):
            dyn_acquired |= _scan_expr(
                expr.value, min_d, max_d, lock_al, shared_al, under_dyn, scope_id, route_exc=route_exc
            )
            _record_write_ast(
                expr.target,
                min_d,
                max_d,
                lock_al,
                shared_al,
                under_dyn or dyn_acquired,
                scope_id,
                expr.value,
            )
            return dyn_acquired
        if isinstance(expr, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            child_sid = id(expr) if id(expr) in scope.scopes else scope_id
            comp_la = dict(lock_al)
            comp_sa = dict(shared_al)
            for gi, gen in enumerate(expr.generators):
                iter_sid = scope_id if gi == 0 else child_sid
                dyn_acquired |= _scan_expr(
                    gen.iter, min_d, max_d, lock_al if gi == 0 else comp_la,
                    shared_al if gi == 0 else comp_sa, under_dyn or dyn_acquired, iter_sid,
                    route_exc=route_exc,
                )
                sh_elem = _expr_shared_origins(gen.iter, comp_sa, iter_sid)
                for tname, _ in collect_target_names(gen.target):
                    comp_la.pop(tname, None)
                    if sh_elem:
                        comp_sa[tname] = sh_elem
                    else:
                        comp_sa.pop(tname, None)
                for cond in gen.ifs:
                    dyn_acquired |= _scan_expr(
                        cond, min_d, max_d, comp_la, comp_sa, under_dyn or dyn_acquired, child_sid,
                        route_exc=route_exc,
                    )
            if isinstance(expr, ast.DictComp):
                dyn_acquired |= _scan_expr(
                    expr.key, min_d, max_d, comp_la, comp_sa, under_dyn or dyn_acquired, child_sid,
                    route_exc=route_exc,
                )
                dyn_acquired |= _scan_expr(
                    expr.value, min_d, max_d, comp_la, comp_sa, under_dyn or dyn_acquired, child_sid,
                    route_exc=route_exc,
                )
            else:
                dyn_acquired |= _scan_expr(
                    expr.elt, min_d, max_d, comp_la, comp_sa, under_dyn or dyn_acquired, child_sid,
                    route_exc=route_exc,
                )
            return dyn_acquired
        if isinstance(expr, ast.Lambda):
            for d in expr.args.defaults:
                dyn_acquired |= _scan_expr(
                    d, min_d, max_d, lock_al, shared_al, under_dyn, scope_id, route_exc=route_exc
                )
            for d in expr.args.kw_defaults:
                if d is not None:
                    dyn_acquired |= _scan_expr(
                        d, min_d, max_d, lock_al, shared_al, under_dyn, scope_id, route_exc=route_exc
                    )
            return dyn_acquired
        if isinstance(expr, ast.Call):
            loc = _loc(expr)
            # Check explicit lock.acquire() / lock.release() calls inside ANY expression.
            if isinstance(expr.func, ast.Attribute) and expr.func.attr in ("acquire", "release"):
                for a in expr.args:
                    dyn_acquired |= _scan_expr(
                        a, min_d, max_d, lock_al, shared_al, under_dyn or dyn_acquired, scope_id,
                        route_exc=route_exc,
                    )
                for kw in expr.keywords:
                    dyn_acquired |= _scan_expr(
                        kw.value, min_d, max_d, lock_al, shared_al, under_dyn or dyn_acquired, scope_id,
                        route_exc=route_exc,
                    )
                if id(expr) == skip_acquire_call_id:
                    _emit_own(expr, dyn_acquired)
                    return dyn_acquired
                lks = _resolve_lock_expr(expr.func.value, lock_al, fn, mod, scope, scope_id, mutex_index)
                recv_txt = ast.unparse(expr.func.value)
                if expr.func.attr == "acquire":
                    if not lks or _DYNAMIC_SENTINEL in lks:
                        _emit_own(expr, True)
                        _record_dyn(recv_txt, loc)
                        return True
                    _emit_own(expr, dyn_acquired)
                    acq = _classify_acquire_call(expr)
                    _do_acquire(
                        lks,
                        loc,
                        recv_txt,
                        min_d,
                        max_d,
                        guaranteed=acq.must_block,
                        blocking=acq.may_block,
                    )
                    return dyn_acquired
                else:
                    if not lks or _DYNAMIC_SENTINEL in lks:
                        _emit_own(expr, dyn_acquired)
                        _record_dyn(recv_txt, loc)
                        return dyn_acquired
                    _emit_own(expr, dyn_acquired)
                    _do_release(lks, loc, recv_txt, min_d, max_d)
                    return dyn_acquired

            # Check bound and unbound container-mutating method calls -> record is_write=True!
            if isinstance(expr.func, ast.Attribute) and expr.func.attr in MUTATING_CONTAINER_METHODS:
                is_unbound_builtin = False
                if isinstance(expr.func.value, ast.Name):
                    bref = scope.resolve_name(expr.func.value.id, scope_id)
                    if bref.kind == "builtin" and expr.func.value.id in _BUILTIN_CONTAINER_TYPE_NAMES:
                        is_unbound_builtin = True
                elif (ch := extract_attr_chain(expr.func.value)) is not None and len(ch) == 2:
                    if scope.resolve_name(ch[0], scope_id).canonical == "builtins" and ch[1] in _BUILTIN_CONTAINER_TYPE_NAMES:
                        is_unbound_builtin = True

                for i, a in enumerate(expr.args):
                    if is_unbound_builtin and i == 0:
                        _scan_write_base(
                            a, loc, must, min_d, max_d, lock_al, shared_al, under_dyn, scope_id
                        )
                    else:
                        dyn_acquired |= _scan_expr(
                            a, min_d, max_d, lock_al, shared_al, under_dyn or dyn_acquired, scope_id,
                            route_exc=route_exc,
                        )
                for kw in expr.keywords:
                    dyn_acquired |= _scan_expr(
                        kw.value, min_d, max_d, lock_al, shared_al, under_dyn or dyn_acquired, scope_id,
                        route_exc=route_exc,
                    )
                if not is_unbound_builtin:
                    _scan_write_base(
                        expr.func.value, loc, must, min_d, max_d, lock_al, shared_al, under_dyn, scope_id
                    )
                _emit_own(expr, dyn_acquired)
                return dyn_acquired

            # Evaluate call receiver & arguments first.
            if isinstance(expr.func, ast.Attribute):
                dyn_acquired |= _scan_expr(
                    expr.func.value,
                    min_d,
                    max_d,
                    lock_al,
                    shared_al,
                    under_dyn,
                    scope_id,
                    is_call_target=True,
                    route_exc=route_exc,
                )
            elif not isinstance(expr.func, ast.Name):
                dyn_acquired |= _scan_expr(
                    expr.func, min_d, max_d, lock_al, shared_al, under_dyn, scope_id, route_exc=route_exc
                )
            for a in expr.args:
                dyn_acquired |= _scan_expr(
                    a, min_d, max_d, lock_al, shared_al, under_dyn or dyn_acquired, scope_id, route_exc=route_exc
                )
            for kw in expr.keywords:
                dyn_acquired |= _scan_expr(
                    kw.value, min_d, max_d, lock_al, shared_al, under_dyn or dyn_acquired, scope_id, route_exc=route_exc
                )

            # Resolve workspace callee (intra-module AND cross-module!).
            ref = scope.resolve_call(expr.func, scope_id)
            ckey = _resolve_callee_key(ref, mod, callgraph)
            if ckey is not None and ckey in callgraph.functions:
                callee_fn, callee_mod = callgraph.functions[ckey]
                if callee_mod.scope is None:
                    _emit_own(expr, dyn_acquired)
                    data.unsupported.append(
                        (
                            ReasonCode.UNSUPPORTED_CONSTRUCT,
                            f"callee `{callee_fn.qualname}` lacks scope information",
                            loc,
                        )
                    )
                    return dyn_acquired

                # Build call-site parameter lock & shared-state alias bindings.
                c_params = callee_fn.param_names()
                is_bound = (
                    isinstance(expr.func, ast.Attribute)
                    and callee_fn.has_implicit_receiver()
                    and not (
                        isinstance(expr.func.value, ast.Name)
                        and expr.func.value.id in scope.class_scope_ids
                        and not callee_fn.is_classmethod
                    )
                )
                offset = 1 if is_bound else 0
                c_lock_al: dict[str, frozenset[str]] = {}
                c_shared_al: dict[str, frozenset[str]] = {}
                name_to_callee_params: dict[str, list[tuple[int, str]]] = {}
                callee_param_to_caller_name: dict[str, str] = {}
                for pi, pname in enumerate(c_params):
                    a_expr: ast.expr | None = None
                    if offset == 1 and pi == 0 and isinstance(expr.func, ast.Attribute):
                        a_expr = expr.func.value
                    else:
                        pos = pi - offset
                        if 0 <= pos < len(expr.args) and not isinstance(expr.args[pos], ast.Starred):
                            a_expr = expr.args[pos]
                        else:
                            for kw in expr.keywords:
                                if kw.arg == pname:
                                    a_expr = kw.value
                                    break
                    if a_expr is not None:
                        if isinstance(a_expr, ast.Name):
                            name_to_callee_params.setdefault(a_expr.id, []).append((pi, pname))
                            callee_param_to_caller_name[pname] = a_expr.id
                        lks = _resolve_lock_expr(a_expr, lock_al, fn, mod, scope, scope_id, mutex_index)
                        if lks:
                            c_lock_al[pname] = lks
                        shs = _expr_shared_origins(a_expr, shared_al, scope_id)
                        if shs:
                            c_shared_al[pname] = shs

                # Map caller instance-lock receivers onto callee parameter names so unrelated
                # instances (e.g., `self.lock` across `other._credit(...)`) stay distinct.
                recv_to_callee_param: dict[str, str] = {}
                for caller_recv, matches in name_to_callee_params.items():
                    if len(matches) == 1:
                        recv_to_callee_param[caller_recv] = matches[0][1]
                    elif is_bound:
                        bound_hit = next((pn for pi, pn in matches if pi == 0), None)
                        if bound_hit is not None:
                            recv_to_callee_param[caller_recv] = bound_hit

                caller_to_callee: dict[str, str] = {}
                callee_to_caller: dict[str, str] = {}

                def _remap_lock_to_callee(lk: str) -> str:
                    if lk in caller_to_callee:
                        return caller_to_callee[lk]
                    parts = _instance_lock_parts(lk)
                    if parts is None:
                        mapped = lk
                    else:
                        cls_fq, caller_recv, attr = parts
                        if caller_recv in recv_to_callee_param:
                            mapped = f"{cls_fq}@{recv_to_callee_param[caller_recv]}.{attr}"
                        else:
                            mapped = f"{cls_fq}@<caller:{len(active)}:{caller_recv}>.{attr}"
                    caller_to_callee[lk] = mapped
                    callee_to_caller[mapped] = lk
                    return mapped

                def _map_callee_lock_back(lk: str) -> str:
                    if lk in callee_to_caller:
                        return callee_to_caller[lk]
                    parts = _instance_lock_parts(lk)
                    if parts is not None and parts[1] in callee_param_to_caller_name:
                        return f"{parts[0]}@{callee_param_to_caller_name[parts[1]]}.{parts[2]}"
                    return lk

                def _map_lock_pair_back(l1: str, l2: str) -> tuple[str, str]:
                    m1 = _map_callee_lock_back(l1)
                    m2 = _map_callee_lock_back(l2)
                    if m1 != m2:
                        return (m1, m2)
                    m1 = callee_to_caller.get(l1, l1)
                    m2 = callee_to_caller.get(l2, l2)
                    if m1 != m2:
                        return (m1, m2)
                    return (l1, l2)

                callee_init_min: dict[str, int] = {}
                for lk, d in min_d.items():
                    mapped = _remap_lock_to_callee(lk)
                    callee_init_min[mapped] = d
                callee_init_max: dict[str, int] = {}
                for lk, d in max_d.items():
                    mapped = _remap_lock_to_callee(lk)
                    callee_init_max[mapped] = d
                remapped_c_lock_al: dict[str, frozenset[str]] = {
                    pname: frozenset(
                        lk if lk == _DYNAMIC_SENTINEL else _remap_lock_to_callee(lk)
                        for lk in lks
                    )
                    for pname, lks in c_lock_al.items()
                }

                if ckey in active:
                    # Recursive edge: check SCC locks_may_acquire + passed lock aliases using remapped locks.
                    _emit_own(expr, dyn_acquired)
                    may_acq = set(locks_may_acquire.get(ckey, ()))
                    for passed_lks in remapped_c_lock_al.values():
                        may_acq.update(lk for lk in passed_lks if lk != _DYNAMIC_SENTINEL)
                    remapped_cur_may = {_remap_lock_to_callee(k) for k, v in max_d.items() if v > 0}
                    for lk in sorted(may_acq):
                        if lk in remapped_cur_may and not _is_lock_reentrant(lk, mutex_index, reentrant_set):
                            _record_self_dl(_map_callee_lock_back(lk), loc)
                        for prev in sorted(remapped_cur_may):
                            if prev != lk:
                                m_prev, m_lk = _map_lock_pair_back(prev, lk)
                                _record_edge(m_prev, m_lk, loc)
                    return dyn_acquired

                sub_cfg = get_cfg(ckey, callee_fn, callee_mod)  # type: ignore[operator]
                sub = _analyze_fn_concurrency(
                    fn_key=ckey,
                    owner_key=owner_key,
                    fn=callee_fn,
                    mod=callee_mod,
                    cfg=sub_cfg,
                    callgraph=callgraph,
                    mutex_index=mutex_index,
                    stubs=stubs,
                    locks_may_acquire=locks_may_acquire,
                    get_cfg=get_cfg,
                    active=active | {ckey},
                    initial_min=callee_init_min,
                    initial_max=callee_init_max,
                    param_lock_aliases=remapped_c_lock_al,
                    param_shared_aliases=c_shared_al,
                    extra_reentrant=reentrant_set,
                    is_entrypoint=False,
                )
                for lk in sub.acquired_locks:
                    data.acquired_locks.add(_map_callee_lock_back(lk))
                for a in sub.accesses:
                    m_held = frozenset(_map_callee_lock_back(lk) for lk in a.held_locks)
                    m_raw = frozenset(_map_callee_lock_back(lk) for lk in a.raw_held_locks)
                    ak = (
                        a.var_name,
                        m_held,
                        a.location.line,
                        a.location.col,
                        a.is_write,
                        a.under_dynamic_lock,
                        m_raw,
                    )
                    if ak not in seen_accesses:
                        seen_accesses.add(ak)
                        data.accesses.append(
                            SharedAccess(
                                var_name=a.var_name,
                                held_locks=m_held,
                                location=a.location,
                                func_qualname=a.func_qualname,
                                is_write=a.is_write,
                                owner_key=a.owner_key,
                                under_dynamic_lock=a.under_dynamic_lock,
                                raw_held_locks=m_raw,
                            )
                        )
                for e in sub.edges:
                    m_src, m_dst = _map_lock_pair_back(e.src, e.dst)
                    ek = (m_src, m_dst, e.location.line, e.location.col, e.owner_key)
                    if ek not in seen_edges:
                        seen_edges.add(ek)
                        data.edges.append(
                            LockEdge(
                                src=m_src,
                                dst=m_dst,
                                location=e.location,
                                func_qualname=e.func_qualname,
                                owner_key=e.owner_key,
                            )
                        )
                for lname, sloc in sub.self_deadlocks:
                    _record_self_dl(_map_callee_lock_back(lname), sloc)
                for l1, l2, mloc in sub.multi_instance_deadlocks:
                    m1, m2 = _map_lock_pair_back(l1, l2)
                    mk = (m1, m2, mloc.line)
                    if mk not in seen_multi_dl:
                        seen_multi_dl.add(mk)
                        data.multi_instance_deadlocks.append((m1, m2, mloc))
                for lname, uloc, det in sub.unmatched:
                    _record_unmatched(_map_callee_lock_back(lname), uloc, det)
                for txt, dloc in sub.dynamic_locks:
                    _record_dyn(txt, dloc)
                data.unsupported.extend(sub.unsupported)
                if sub.has_normal_exit:
                    min_d.clear()
                    for lk, d in sub.exit_min_depth.items():
                        mapped = _map_callee_lock_back(lk)
                        min_d[mapped] = min(min_d[mapped], d) if mapped in min_d else d
                    max_d.clear()
                    for lk, d in sub.exit_max_depth.items():
                        mapped = _map_callee_lock_back(lk)
                        max_d[mapped] = max(max_d.get(mapped, 0), d)
                if sub.has_exc_exit:
                    remapped_exc_min: dict[str, int] = {}
                    for lk, d in sub.exc_exit_min_depth.items():
                        if d > 0:
                            mapped = _map_callee_lock_back(lk)
                            remapped_exc_min[mapped] = (
                                min(remapped_exc_min[mapped], d) if mapped in remapped_exc_min else d
                            )
                    remapped_exc_max: dict[str, int] = {}
                    for lk, d in sub.exc_exit_max_depth.items():
                        if d > 0:
                            mapped = _map_callee_lock_back(lk)
                            remapped_exc_max[mapped] = max(remapped_exc_max.get(mapped, 0), d)
                    callee_exc_exits.append(
                        (
                            remapped_exc_min,
                            remapped_exc_max,
                            None if sub.exc_exit_unbounded else frozenset(sub.exc_exit_names),
                            sub.exc_exit_loc or loc,
                            _pack_aliases(lock_al),
                            _pack_aliases(shared_al),
                            under_dyn or dyn_acquired,
                        )
                    )
                return dyn_acquired

            stub = stubs.lookup(ref.canonical) if ref.canonical is not None else None
            if stub is not None:
                may_mutate = not (
                    stub.has(GuaranteeKind.PURE) or stub.has(GuaranteeKind.READ_ONLY)
                )
            else:
                may_mutate = True

            if may_mutate:
                call_args: list[ast.expr] = list(expr.args)
                call_args.extend(kw.value for kw in expr.keywords)
                for arg in call_args:
                    target = arg.value if isinstance(arg, ast.Starred) else arg
                    if not isinstance(target, (ast.Name, ast.Attribute, ast.Subscript)):
                        continue
                    if not _expr_shared_origins(target, shared_al, scope_id):
                        continue
                    if isinstance(target, ast.Name):
                        arg_ref = scope.resolve_name(target.id, scope_id)
                        raw_t = scope._lookup_receiver_type(target.id, arg_ref, scope_id)
                        if _is_known_immutable_type(raw_t):
                            continue
                    base: ast.expr = target
                    while isinstance(base, ast.Subscript):
                        base = base.value
                    if isinstance(base, (ast.Name, ast.Attribute)):
                        _scan_write_base(
                            base, loc, must, min_d, max_d, lock_al, shared_al, under_dyn, scope_id
                        )
            _emit_own(expr, dyn_acquired)
            return dyn_acquired

        for child in ast.iter_child_nodes(expr):
            if isinstance(child, ast.expr):
                dyn_acquired |= _scan_expr(
                    child, min_d, max_d, lock_al, shared_al, under_dyn or dyn_acquired, scope_id,
                    route_exc=route_exc,
                )
        return dyn_acquired

    while worklist:
        if steps >= max_steps:
            converged = False
            break
        steps += 1
        worklist.sort(key=lambda bid: rpo_rank.get(bid, len(rpo)))
        bid = worklist.pop(0)
        queued.discard(bid)
        bb = cfg.blocks[bid]

        st_in = in_states[bid]
        min_d = st_in.min_map()
        max_d = st_in.max_map()
        lock_al: dict[str, frozenset[str]] = dict(st_in.lock_aliases)
        shared_al: dict[str, frozenset[str]] = dict(st_in.shared_aliases)
        with_locks: dict[int, str] = dict(st_in.with_locks)
        with_dyn: set[int] = set(st_in.with_dyn)
        dyn_acq = st_in.dyn_acq

        def _snapshot() -> _LockState:
            return _LockState(
                min_depth=_pack_depths(min_d),
                max_depth=_pack_depths(max_d),
                lock_aliases=_pack_aliases(lock_al),
                shared_aliases=_pack_aliases(shared_al),
                with_locks=tuple(sorted(with_locks.items())),
                with_dyn=frozenset(with_dyn),
                dyn_acq=dyn_acq,
            )

        exc_out: dict[int, _LockState] = {}
        edge_out: dict[int, _LockState] = {}
        skip_succs: set[int] = set()

        def _set_edge_out(dst: int, st: _LockState) -> None:
            edge_out[dst] = _join_lock_state(edge_out[dst], st) if dst in edge_out else st

        def _route_exception(
            exc_names: frozenset[str] | None, loc: SourceLocation, snap: _LockState
        ) -> None:
            if not bb.exception_succs:
                _check_exit_leaks(snap.max_map(), loc, f"potential exception at line {loc.line}")
                _record_exc_exit(snap, exc_names, loc)
                return
            any_catch_all = False
            all_covered_names: list[str] = []
            for hbid in bb.exception_succs:
                hbb = cfg.blocks.get(hbid)
                if hbb is None:
                    continue
                if _is_always_unwind_block(hbb):
                    any_catch_all = True
                    exc_out[hbid] = (
                        _join_lock_state(exc_out[hbid], snap) if hbid in exc_out else snap
                    )
                    continue
                caught = _handler_caught_names(hbb, scope, fn_sid)
                if caught is None or caught == ():
                    any_catch_all = True
                    exc_out[hbid] = (
                        _join_lock_state(exc_out[hbid], snap) if hbid in exc_out else snap
                    )
                    continue
                all_covered_names.extend(caught)
                if exc_names is None or any(
                    exception_is_covered(en, caught, class_bases=scope.class_bases)
                    or "<unknown>" in caught
                    for en in exc_names
                ):
                    exc_out[hbid] = (
                        _join_lock_state(exc_out[hbid], snap) if hbid in exc_out else snap
                    )
            if not any_catch_all:
                fully_covered = exc_names is not None and all(
                    exception_is_covered(en, tuple(all_covered_names), class_bases=scope.class_bases)
                    for en in exc_names
                )
                if not fully_covered:
                    bypass = _find_bypass_handler(bid, cfg)
                    if bypass is not None:
                        exc_out[bypass] = (
                            _join_lock_state(exc_out[bypass], snap) if bypass in exc_out else snap
                        )
                    else:
                        _check_exit_leaks(
                            snap.max_map(), loc, f"uncaught exception at line {loc.line}"
                        )
                        _record_exc_exit(snap, exc_names, loc)

        def _flush_callee_exc_exits() -> None:
            if not callee_exc_exits:
                return
            pending = list(callee_exc_exits)
            callee_exc_exits.clear()
            for remapped_min, remapped_max, exc_names, exc_loc, la_packed, sa_packed, exc_dyn in pending:
                exc_snap = _LockState(
                    min_depth=_pack_depths(remapped_min),
                    max_depth=_pack_depths(remapped_max),
                    lock_aliases=la_packed,
                    shared_aliases=sa_packed,
                    with_locks=tuple(sorted(with_locks.items())),
                    with_dyn=frozenset(with_dyn),
                    dyn_acq=exc_dyn,
                )
                _route_exception(exc_names, exc_loc, exc_snap)

        def _route_expr_exc(
            excs: frozenset[str] | None,
            eloc: SourceLocation,
            c_min: dict[str, int],
            c_max: dict[str, int],
            c_la: dict[str, frozenset[str]],
            c_sa: dict[str, frozenset[str]],
            c_dyn: bool,
        ) -> None:
            snap = _LockState(
                min_depth=_pack_depths(c_min),
                max_depth=_pack_depths(c_max),
                lock_aliases=_pack_aliases(c_la),
                shared_aliases=_pack_aliases(c_sa),
                with_locks=tuple(sorted(with_locks.items())),
                with_dyn=frozenset(with_dyn),
                dyn_acq=c_dyn,
            )
            _route_exception(excs, eloc, snap)

        def _aug_assign_own_exceptions(ins: AugAssignInstr) -> frozenset[str]:
            aug_excs: set[str] = set()
            if isinstance(ins.op, (ast.Div, ast.FloorDiv, ast.Mod)):
                if not (
                    isinstance(ins.value, ast.Constant)
                    and ins.value.value not in (0, 0.0, False)
                    and (
                        type(ins.value.value) is int
                        or (type(ins.value.value) is float and math.isfinite(ins.value.value))
                    )
                ):
                    aug_excs.add("ZeroDivisionError")
            elif isinstance(ins.op, ast.LShift):
                if not _is_small_nonneg_int_const(ins.value):
                    aug_excs.update(("ValueError", "OverflowError"))
            elif isinstance(ins.op, ast.RShift):
                if not _is_nonneg_int_const(ins.value):
                    aug_excs.add("ValueError")
            elif isinstance(ins.op, ast.Pow):
                if not _is_small_nonneg_int_const(ins.value):
                    aug_excs.update(("ZeroDivisionError", "OverflowError", "ValueError"))
            if isinstance(ins.target_ast, ast.Subscript):
                aug_excs.update(("IndexError", "KeyError"))
            return frozenset(aug_excs)

        for ins in bb.instrs:
            callee_exc_exits.clear()
            try:
                sid = getattr(ins, "scope_id", 0) or fn_sid
                under_dyn = dyn_acq or bool(with_dyn)

                if isinstance(ins, (PhiInstr, JumpInstr, ScopeDeclInstr, TryPushInstr, TryPopInstr)):
                    continue
                if isinstance(ins, UnsupportedStmtInstr):
                    data.unsupported.append((ReasonCode.UNSUPPORTED_CONSTRUCT, ins.reason, ins.location))
                    continue
                if isinstance(ins, WithEnterInstr):
                    # Scan subexpressions inside context_expr only when it is not a direct lock reference.
                    lks = _resolve_lock_expr(ins.context_expr, lock_al, fn, mod, scope, sid, mutex_index)
                    is_known_non_mutex = _is_known_non_mutex_expr(ins.context_expr, mod, scope, sid)
                    if lks and _DYNAMIC_SENTINEL not in lks and ins.optional_var is not None:
                        _route_exception(None, ins.location, _snapshot())
                    if ins.is_async or not lks or _DYNAMIC_SENTINEL in lks:
                        if _scan_expr(
                            ins.context_expr, min_d, max_d, lock_al, shared_al, under_dyn, sid,
                            route_exc=_route_expr_exc,
                        ):
                            dyn_acq = True
                        _flush_callee_exc_exits()
                        _route_exception(None, ins.location, _snapshot())
                        _record_dyn(ast.unparse(ins.context_expr), ins.location)
                        if not is_known_non_mutex:
                            with_dyn.add(ins.with_id)
                    else:
                        entered = _do_acquire(
                            lks, ins.location, ast.unparse(ins.context_expr), min_d, max_d, guaranteed=True
                        )
                        if entered is not None:
                            with_locks[ins.with_id] = entered
                        else:
                            with_dyn.add(ins.with_id)
                    if ins.optional_var is not None:
                        # threading.Lock/RLock.__enter__() returns bool (True), not the lock object.
                        as_rhs: ast.expr = (
                            ast.Constant(value=True)
                            if (not ins.is_async and lks and _DYNAMIC_SENTINEL not in lks)
                            else ins.context_expr
                        )
                        _record_unpack_target(
                            ins.optional_var,
                            as_rhs,
                            min_d,
                            max_d,
                            lock_al,
                            shared_al,
                            dyn_acq or bool(with_dyn),
                            sid,
                            ins.location,
                        )
                    continue
                if isinstance(ins, WithExitInstr):
                    if ins.with_id in with_locks:
                        lk = with_locks.pop(ins.with_id)
                        if lk != _DYNAMIC_SENTINEL:
                            _do_release(frozenset({lk}), ins.location, lk, min_d, max_d)
                    with_dyn.discard(ins.with_id)
                    continue
                if isinstance(ins, AssignInstr):
                    if ins.is_ann_only or ins.expr is None:
                        continue
                    if _scan_expr(
                        ins.expr, min_d, max_d, lock_al, shared_al, under_dyn, sid,
                        route_exc=_route_expr_exc,
                    ):
                        dyn_acq = True
                    if not ins.is_synthetic:
                        tgt_node = ast.Name(id=ins.target.name, ctx=ast.Store())
                        tgt_node.lineno = ins.location.line
                        tgt_node.col_offset = ins.location.col
                        _record_write_ast(
                            tgt_node, min_d, max_d, lock_al, shared_al, dyn_acq or bool(with_dyn), sid, ins.expr
                        )
                    else:
                        nl = _resolve_lock_expr(ins.expr, lock_al, fn, mod, scope, sid, mutex_index)
                        if nl:
                            lock_al[ins.target.name] = nl
                        ns = _expr_shared_origins(ins.expr, shared_al, sid)
                        if ns and not _is_expr_known_immutable(ins.expr, scope, sid):
                            shared_al[ins.target.name] = ns
                    continue
                if isinstance(ins, UnpackAssignInstr):
                    if _scan_expr(
                        ins.expr, min_d, max_d, lock_al, shared_al, under_dyn, sid,
                        route_exc=_route_expr_exc,
                    ):
                        dyn_acq = True
                    _route_exception(None, ins.location, _snapshot())
                    _record_unpack_target(
                        ins.target, ins.expr, min_d, max_d, lock_al, shared_al, dyn_acq or bool(with_dyn), sid, ins.location
                    )
                    continue
                if isinstance(ins, AugAssignInstr):
                    if _scan_expr(
                        ins.value, min_d, max_d, lock_al, shared_al, under_dyn, sid,
                        route_exc=_route_expr_exc,
                    ):
                        dyn_acq = True
                    aug_excs = _aug_assign_own_exceptions(ins)
                    if aug_excs:
                        _route_exception(aug_excs, ins.location, _snapshot())
                    cur_dyn = dyn_acq or bool(with_dyn)
                    if isinstance(ins.target_ast, ast.Name):
                        # Also handle `alias += [1]` where `alias` aliases a shared mutable container.
                        must_now = frozenset(k for k, v in min_d.items() if v > 0)
                        for sh in sorted(shared_al.get(ins.target_ast.id, ())):
                            _record_access(sh, must_now, ins.location, is_write=True, under_dyn=cur_dyn)
                    _record_write_ast(ins.target_ast, min_d, max_d, lock_al, shared_al, cur_dyn, sid)
                    continue
                if isinstance(ins, IndexSetInstr):
                    if _scan_expr(
                        ins.value, min_d, max_d, lock_al, shared_al, under_dyn, sid,
                        route_exc=_route_expr_exc,
                    ):
                        dyn_acq = True
                    _route_exception(None, ins.location, _snapshot())
                    _record_write_ast(
                        ins.target_ast, min_d, max_d, lock_al, shared_al, dyn_acq or bool(with_dyn), sid
                    )
                    continue
                if isinstance(ins, AttrSetInstr):
                    if _scan_expr(
                        ins.value, min_d, max_d, lock_al, shared_al, under_dyn, sid,
                        route_exc=_route_expr_exc,
                    ):
                        dyn_acq = True
                    _route_exception(None, ins.location, _snapshot())
                    _record_write_ast(
                        ins.target_ast, min_d, max_d, lock_al, shared_al, dyn_acq or bool(with_dyn), sid
                    )
                    continue
                if isinstance(ins, DeleteInstr):
                    _route_exception(None, ins.location, _snapshot())
                    for tgt in ins.targets:
                        _record_write_ast(tgt, min_d, max_d, lock_al, shared_al, under_dyn, sid)
                    continue
                if isinstance(ins, ForIterStepInstr):
                    if _scan_expr(
                        ins.iter_expr, min_d, max_d, lock_al, shared_al, under_dyn, sid,
                        route_exc=_route_expr_exc,
                    ):
                        dyn_acq = True
                    _route_exception(None, ins.location, _snapshot())
                    _record_unpack_target(
                        ins.target,
                        ins.iter_expr,
                        min_d,
                        max_d,
                        lock_al,
                        shared_al,
                        dyn_acq or bool(with_dyn),
                        sid,
                        ins.location,
                        is_element_bind=True,
                    )
                    continue
                if isinstance(ins, ExprInstr):
                    if _scan_expr(
                        ins.expr, min_d, max_d, lock_al, shared_al, under_dyn, sid,
                        route_exc=_route_expr_exc,
                    ):
                        dyn_acq = True
                    continue
                if isinstance(ins, AssertInstr):
                    if _scan_expr(
                        ins.test, min_d, max_d, lock_al, shared_al, under_dyn, sid,
                        route_exc=_route_expr_exc,
                    ):
                        dyn_acq = True
                    if ins.msg is not None:
                        if _scan_expr(
                            ins.msg, min_d, max_d, lock_al, shared_al, dyn_acq or bool(with_dyn), sid,
                            route_exc=_route_expr_exc,
                        ):
                            dyn_acq = True
                    _route_exception(frozenset({"AssertionError"}), ins.location, _snapshot())
                    continue
                if isinstance(ins, ExceptMatchInstr):
                    if ins.exc_type is not None:
                        _scan_expr(ins.exc_type, min_d, max_d, lock_al, shared_al, under_dyn, sid, is_call_target=True)
                    if ins.alias_var is not None:
                        lock_al.pop(ins.alias_var.name, None)
                        shared_al.pop(ins.alias_var.name, None)
                    continue
                if isinstance(ins, BranchInstr):
                    # Recognize `if lock.acquire(...):` and `if not lock.acquire(...):`.
                    # Non-blocking, timed, or dynamic calls split acquired vs unacquired states
                    # across branches; guaranteed-blocking calls on known mutexes always return True
                    # when unexceptional, so only the acquired branch is reachable.
                    negated = (
                        isinstance(ins.cond, ast.UnaryOp)
                        and isinstance(ins.cond.op, ast.Not)
                        and isinstance(ins.cond.operand, ast.Call)
                    )
                    acq_call = ins.cond.operand if negated else ins.cond
                    is_acq_branch = (
                        isinstance(acq_call, ast.Call)
                        and isinstance(acq_call.func, ast.Attribute)
                        and acq_call.func.attr == "acquire"
                    )
                    acq = _classify_acquire_call(acq_call) if is_acq_branch else None
                    if is_acq_branch and acq is not None and not acq.must_block:
                        if _scan_expr(
                            acq_call,
                            min_d,
                            max_d,
                            lock_al,
                            shared_al,
                            under_dyn,
                            sid,
                            skip_acquire_call_id=id(acq_call),
                            route_exc=_route_expr_exc,
                        ):
                            dyn_acq = True
                        lks = _resolve_lock_expr(
                            acq_call.func.value, lock_al, fn, mod, scope, sid, mutex_index
                        )
                        false_snap = _snapshot()
                        t_min = dict(min_d)
                        t_max = dict(max_d)
                        t_dyn = dyn_acq
                        if not lks or _DYNAMIC_SENTINEL in lks:
                            _record_dyn(ast.unparse(acq_call.func.value), ins.location)
                            t_dyn = True
                        else:
                            _do_acquire(
                                lks,
                                ins.location,
                                ast.unparse(acq_call.func.value),
                                t_min,
                                t_max,
                                guaranteed=True,
                                blocking=acq.may_block,
                            )
                        acquired_snap = _LockState(
                            min_depth=_pack_depths(t_min),
                            max_depth=_pack_depths(t_max),
                            lock_aliases=_pack_aliases(lock_al),
                            shared_aliases=_pack_aliases(shared_al),
                            with_locks=tuple(sorted(with_locks.items())),
                            with_dyn=frozenset(with_dyn),
                            dyn_acq=t_dyn,
                        )
                        _set_edge_out(ins.false_bb if negated else ins.true_bb, acquired_snap)
                        _set_edge_out(ins.true_bb if negated else ins.false_bb, false_snap)
                    elif is_acq_branch:
                        lks = _resolve_lock_expr(
                            acq_call.func.value, lock_al, fn, mod, scope, sid, mutex_index
                        )
                        if lks and _DYNAMIC_SENTINEL not in lks:
                            if _scan_expr(
                                acq_call,
                                min_d,
                                max_d,
                                lock_al,
                                shared_al,
                                under_dyn,
                                sid,
                                skip_acquire_call_id=id(acq_call),
                                route_exc=_route_expr_exc,
                            ):
                                dyn_acq = True
                            t_min = dict(min_d)
                            t_max = dict(max_d)
                            _do_acquire(
                                lks,
                                ins.location,
                                ast.unparse(acq_call.func.value),
                                t_min,
                                t_max,
                                guaranteed=True,
                                blocking=True,
                            )
                            acquired_snap = _LockState(
                                min_depth=_pack_depths(t_min),
                                max_depth=_pack_depths(t_max),
                                lock_aliases=_pack_aliases(lock_al),
                                shared_aliases=_pack_aliases(shared_al),
                                with_locks=tuple(sorted(with_locks.items())),
                                with_dyn=frozenset(with_dyn),
                                dyn_acq=dyn_acq,
                            )
                            acquired_bb = ins.false_bb if negated else ins.true_bb
                            unreachable_bb = ins.true_bb if negated else ins.false_bb
                            _set_edge_out(acquired_bb, acquired_snap)
                            if unreachable_bb != acquired_bb:
                                skip_succs.add(unreachable_bb)
                        else:
                            if _scan_expr(
                                ins.cond, min_d, max_d, lock_al, shared_al, under_dyn, sid,
                                route_exc=_route_expr_exc,
                            ):
                                dyn_acq = True
                    else:
                        if _scan_expr(
                            ins.cond, min_d, max_d, lock_al, shared_al, under_dyn, sid,
                            route_exc=_route_expr_exc,
                        ):
                            dyn_acq = True
                    continue
                if isinstance(ins, MatchCaseInstr):
                    if _scan_expr(
                        ins.subject, min_d, max_d, lock_al, shared_al, under_dyn, sid,
                        route_exc=_route_expr_exc,
                    ):
                        dyn_acq = True
                    _route_exception(None, ins.location, _snapshot())
                    cur_dyn = dyn_acq or bool(with_dyn)
                    c_min, c_max = dict(min_d), dict(max_d)
                    c_la, c_sa = dict(lock_al), dict(shared_al)
                    subj_lks = _resolve_lock_expr(ins.subject, lock_al, fn, mod, scope, sid, mutex_index)
                    subj_sh = _expr_shared_origins(ins.subject, shared_al, sid)
                    is_direct = isinstance(ins.pattern, ast.MatchAs) and ins.pattern.pattern is None
                    must_now = frozenset(k for k, v in c_min.items() if v > 0)
                    for bv in ins.bound_vars:
                        if bv.name in fn_scope.globals_declared:
                            _record_access(
                                f"{mod.module_name}.{bv.name}", must_now, ins.location, is_write=True, under_dyn=cur_dyn
                            )
                        elif bv.name in fn_scope.nonlocals_declared:
                            _record_access(
                                f"{mod.module_name}.<nonlocal>.{bv.name}",
                                must_now,
                                ins.location,
                                is_write=True,
                                under_dyn=cur_dyn,
                            )
                        elif is_direct and subj_lks:
                            c_la[bv.name] = subj_lks
                        else:
                            c_la.pop(bv.name, None)
                        if subj_sh and not _is_expr_known_immutable(ins.subject, scope, sid):
                            c_sa[bv.name] = subj_sh
                        else:
                            c_sa.pop(bv.name, None)
                    c_dyn = dyn_acq
                    if ins.guard is not None:
                        if _scan_expr(
                            ins.guard, c_min, c_max, c_la, c_sa, cur_dyn, sid,
                            route_exc=_route_expr_exc,
                        ):
                            c_dyn = True
                    _set_edge_out(
                        ins.true_bb,
                        _LockState(
                            min_depth=_pack_depths(c_min),
                            max_depth=_pack_depths(c_max),
                            lock_aliases=_pack_aliases(c_la),
                            shared_aliases=_pack_aliases(c_sa),
                            with_locks=tuple(sorted(with_locks.items())),
                            with_dyn=frozenset(with_dyn),
                            dyn_acq=c_dyn,
                        ),
                    )
                    _set_edge_out(ins.false_bb, _snapshot())
                    continue
                if isinstance(ins, ReturnInstr):
                    if ins.value is not None:
                        if _scan_expr(
                            ins.value, min_d, max_d, lock_al, shared_al, under_dyn, sid,
                            route_exc=_route_expr_exc,
                        ):
                            dyn_acq = True
                    _check_exit_leaks(max_d, ins.location, "return")
                    if not data.has_normal_exit:
                        data.has_normal_exit = True
                        data.exit_min_depth = dict(min_d)
                        data.exit_max_depth = dict(max_d)
                    else:
                        all_k = set(data.exit_min_depth) | set(min_d) | set(data.exit_max_depth) | set(max_d)
                        data.exit_min_depth = {
                            k: min(data.exit_min_depth.get(k, 0), min_d.get(k, 0))
                            for k in all_k
                            if min(data.exit_min_depth.get(k, 0), min_d.get(k, 0)) > 0
                        }
                        data.exit_max_depth = {
                            k: max(data.exit_max_depth.get(k, 0), max_d.get(k, 0))
                            for k in all_k
                            if max(data.exit_max_depth.get(k, 0), max_d.get(k, 0)) > 0
                        }
                    continue
                if isinstance(ins, RaiseInstr):
                    if ins.exc is not None:
                        if _scan_expr(
                            ins.exc, min_d, max_d, lock_al, shared_al, under_dyn, sid,
                            route_exc=_route_expr_exc,
                        ):
                            dyn_acq = True
                    if ins.cause is not None:
                        if _scan_expr(
                            ins.cause, min_d, max_d, lock_al, shared_al, dyn_acq or bool(with_dyn), sid,
                            route_exc=_route_expr_exc,
                        ):
                            dyn_acq = True
                    excs = _raised_exc_names(ins.exc, scope, sid)
                    _route_exception(excs, ins.location, _snapshot())
                    continue
                if isinstance(ins, ImportInstr):
                    _route_exception(None, ins.location, _snapshot())
                    for bv in ins.bound_vars:
                        lock_al.pop(bv.name, None)
                        shared_al.pop(bv.name, None)
                    continue
                if isinstance(ins, FuncOrClassDefInstr):
                    stmt = ins.stmt
                    for dec in stmt.decorator_list:
                        _scan_expr(dec, min_d, max_d, lock_al, shared_al, under_dyn, sid, route_exc=_route_expr_exc)
                    if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        for d in stmt.args.defaults:
                            _scan_expr(d, min_d, max_d, lock_al, shared_al, under_dyn, sid, route_exc=_route_expr_exc)
                        for d in stmt.args.kw_defaults:
                            if d is not None:
                                _scan_expr(d, min_d, max_d, lock_al, shared_al, under_dyn, sid, route_exc=_route_expr_exc)
                    _route_exception(None, ins.location, _snapshot())
                    lock_al.pop(ins.target.name, None)
                    shared_al.pop(ins.target.name, None)
            finally:
                _flush_callee_exc_exits()

        end_snap = _snapshot()

        def _propagate(dst: int, st: _LockState) -> None:
            if dst not in cfg.blocks:
                return
            if dst not in in_states:
                in_states[dst] = st
                if dst not in queued:
                    queued.add(dst)
                    worklist.append(dst)
                return
            joined = _join_lock_state(in_states[dst], st)
            if joined != in_states[dst]:
                in_states[dst] = joined
                if dst not in queued:
                    queued.add(dst)
                    worklist.append(dst)

        for dst in bb.normal_succs:
            if dst in skip_succs:
                continue
            _propagate(dst, edge_out.get(dst, end_snap))
        for dst, est in exc_out.items():
            _propagate(dst, est)

    if not converged:
        data.unsupported.append(
            (
                ReasonCode.SOLVER_UNKNOWN,
                f"lockset dataflow for `{fn.qualname}` did not converge within {max_steps} iterations",
                fn.location,
            )
        )
    return data


_NON_MUTEX_CTORS: frozenset[str] = frozenset(
    {
        "asyncio.Lock",
        "asyncio.Semaphore",
        "asyncio.BoundedSemaphore",
        "threading.Semaphore",
        "threading.BoundedSemaphore",
        "threading.Event",
        "threading.Barrier",
        "contextlib.nullcontext",
        "builtins.open",
    }
)


def _is_known_non_mutex_expr(
    expr: ast.expr, mod: ParsedModule, scope: ModuleScope, scope_id: int
) -> bool:
    """Return True when ``expr`` clearly constructs or names a non-exclusive context manager."""
    if isinstance(expr, ast.Call):
        ref = scope.resolve_call(expr.func, scope_id)
        return ref.canonical in _NON_MUTEX_CTORS
    if isinstance(expr, ast.Name) and mod.tree is not None:
        aliases = scope.module_scope().import_aliases
        for stmt in mod.tree.body:
            val: ast.expr | None = None
            if isinstance(stmt, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id == expr.id for t in stmt.targets
            ):
                val = stmt.value
            elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name) and stmt.target.id == expr.id:
                val = stmt.value
            if isinstance(val, ast.Call):
                chain = extract_attr_chain(val.func)
                if chain is not None:
                    full = ".".join([aliases.get(chain[0], chain[0]), *chain[1:]])
                    if full in _NON_MUTEX_CTORS:
                        return True
    return False


def _is_immutable_or_callable_import(
    canonical: str,
    mutex_index: _WorkspaceMutexIndex,
    callgraph: CallGraph,
) -> bool:
    if canonical in callgraph.functions or canonical in callgraph.canonical_to_key:
        return True
    if "." in canonical:
        mname, sym = canonical.rsplit(".", 1)
        other = mutex_index.modules_by_name.get(mname)
        if other is not None and other.scope is not None:
            if sym in other.scope.immutable_constants:
                return True
            if sym in other.scope.class_scope_ids:
                return True
            if sym in other.scope.module_scope().local_funcs:
                return True
    if canonical in ("math.pi", "math.e", "math.tau", "math.inf", "math.nan"):
        return True
    return False


# ---------------------------------------------------------------------------
# All cyclic SCCs in the global lock-order graph (iterative Tarjan)
# ---------------------------------------------------------------------------


def _find_all_lock_cycles(
    graph: Mapping[str, list[LockEdge]],
) -> list[tuple[list[str], list[LockEdge], set[str]]]:
    """Return ``(cycle_nodes, cycle_edges, all_owner_keys_in_scc)`` for every cyclic SCC."""
    all_nodes: set[str] = set(graph.keys())
    for edges in graph.values():
        for e in edges:
            all_nodes.add(e.dst)

    index_counter = 0
    index: dict[str, int] = {}
    lowlink: dict[str, int] = {}
    t_stack: list[str] = []
    on_stack: set[str] = set()
    sccs: list[set[str]] = []

    for root in sorted(all_nodes):
        if root in index:
            continue
        call_stack: list[tuple[str, list[str], int]] = []
        index[root] = lowlink[root] = index_counter
        index_counter += 1
        t_stack.append(root)
        on_stack.add(root)
        nbrs_root = sorted({e.dst for e in graph.get(root, ())})
        call_stack.append((root, nbrs_root, 0))

        while call_stack:
            u, nbrs, pos = call_stack[-1]
            if pos < len(nbrs):
                call_stack[-1] = (u, nbrs, pos + 1)
                v = nbrs[pos]
                if v not in index:
                    index[v] = lowlink[v] = index_counter
                    index_counter += 1
                    t_stack.append(v)
                    on_stack.add(v)
                    call_stack.append((v, sorted({e.dst for e in graph.get(v, ())}), 0))
                elif v in on_stack and index[v] < lowlink[u]:
                    lowlink[u] = index[v]
            else:
                call_stack.pop()
                if call_stack:
                    parent = call_stack[-1][0]
                    if lowlink[u] < lowlink[parent]:
                        lowlink[parent] = lowlink[u]
                if lowlink[u] == index[u]:
                    comp: set[str] = set()
                    while True:
                        w = t_stack.pop()
                        on_stack.remove(w)
                        comp.add(w)
                        if w == u:
                            break
                    sccs.append(comp)

    cycles: list[tuple[list[str], list[LockEdge], set[str]]] = []
    for comp in sccs:
        internal_edges: list[LockEdge] = [
            e for u in sorted(comp) for e in graph.get(u, ()) if e.dst in comp
        ]
        if len(comp) == 1 and not internal_edges:
            continue
        owners = {e.owner_key for e in internal_edges if e.owner_key}
        cyc_nodes, cyc_edges = _extract_cycle_in_scc(comp, graph)
        cycles.append((cyc_nodes, cyc_edges, owners))
    return cycles


def _extract_cycle_in_scc(
    comp: set[str], graph: Mapping[str, list[LockEdge]]
) -> tuple[list[str], list[LockEdge]]:
    color: dict[str, int] = {}
    node_stack: list[str] = []
    edge_stack: list[LockEdge] = []

    def _dfs(u: str) -> tuple[list[str], list[LockEdge]] | None:
        color[u] = 1
        node_stack.append(u)
        for edge in graph.get(u, ()):
            v = edge.dst
            if v not in comp:
                continue
            if color.get(v, 0) == 1:
                start = node_stack.index(v)
                return ([*node_stack[start:], v], [*edge_stack[start:], edge])
            if color.get(v, 0) == 0:
                edge_stack.append(edge)
                found = _dfs(v)
                edge_stack.pop()
                if found is not None:
                    return found
        node_stack.pop()
        color[u] = 2
        return None

    for start in sorted(comp):
        if color.get(start, 0) == 0:
            found = _dfs(start)
            if found is not None:
                return found
    ordered = sorted(comp)
    edges = [e for u in ordered for e in graph.get(u, ()) if e.dst in comp]
    return (ordered, edges)


__all__ = [
    "LockEdge",
    "SharedAccess",
    "check_thread_safe_all",
]
