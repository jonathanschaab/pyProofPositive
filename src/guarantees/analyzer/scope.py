"""Unified scope and binding resolver backed by symtable and exhaustive AST binding capture.

Guards every Python binding construct symmetrically (def, async def, class,
import, from-import, assignment, augmented assignment, annotated assignment,
walrus := with PEP 572 comprehension semantics, for/async-for/comprehension
targets, with/async-with, except-as, PEP 634 match patterns, global, nonlocal)
without mutating AST nodes.
"""

from __future__ import annotations

import ast
import symtable
from dataclasses import dataclass
from enum import Enum

from guarantees.analyzer.exceptions_hierarchy import BUILTIN_EXCEPTION_NAMES
from guarantees.analyzer.results import SourceLocation
from guarantees.specs import GuaranteeKind

GUARANTEE_DECORATOR_NAMES: frozenset[str] = frozenset(k.value for k in GuaranteeKind)

SHADOWABLE_BUILTINS: frozenset[str] = (
    frozenset(
        {
            "abs",
            "all",
            "any",
            "ascii",
            "bin",
            "bool",
            "breakpoint",
            "bytearray",
            "bytes",
            "callable",
            "chr",
            "classmethod",
            "compile",
            "complex",
            "delattr",
            "dict",
            "dir",
            "divmod",
            "enumerate",
            "eval",
            "exec",
            "filter",
            "float",
            "format",
            "frozenset",
            "getattr",
            "globals",
            "hasattr",
            "hash",
            "hex",
            "id",
            "input",
            "int",
            "isinstance",
            "issubclass",
            "iter",
            "len",
            "list",
            "locals",
            "map",
            "max",
            "memoryview",
            "min",
            "next",
            "object",
            "oct",
            "open",
            "ord",
            "pow",
            "print",
            "property",
            "range",
            "repr",
            "reversed",
            "round",
            "set",
            "setattr",
            "slice",
            "sorted",
            "staticmethod",
            "str",
            "sum",
            "super",
            "tuple",
            "type",
            "vars",
            "zip",
            "__import__",
        }
    )
    | BUILTIN_EXCEPTION_NAMES
)


class BindingKind(Enum):
    """Kind of lexical binding that introduces or rebinds a name."""

    PARAM = "param"
    DEF = "def"
    CLASS = "class"
    IMPORT = "import"
    IMPORT_FROM = "import_from"
    ASSIGN = "assign"
    AUG_ASSIGN = "aug_assign"
    ANN_ASSIGN = "ann_assign"
    WALRUS = "walrus"
    FOR_TARGET = "for_target"
    COMP_TARGET = "comp_target"
    WITH_TARGET = "with_target"
    EXCEPT_NAME = "except_name"
    MATCH_PATTERN = "match_pattern"
    TYPE_PARAM = "type_param"
    DELETE = "delete"


@dataclass(frozen=True)
class BindingRecord:
    """Single lexical binding site recorded without mutating AST nodes."""

    name: str
    kind: BindingKind
    location: SourceLocation
    import_target: str | None = None


@dataclass(frozen=True)
class ResolvedRef:
    """Resolution result for a call target or identifier expression."""

    canonical: str | None
    kind: str  # "builtin", "import", "local_func", "method", "param", "local", "global", "unknown"
    is_shadowed_builtin: bool = False
    shadow_binding: BindingRecord | None = None
    local_func_node_id: int | None = None


@dataclass(frozen=True)
class ResolvedDecorator:
    """Result of checking whether a decorator AST node targets ``guarantees``."""

    kind: GuaranteeKind | None
    is_shadowed: bool
    name: str
    location: SourceLocation
    shadow_binding: BindingRecord | None = None


@dataclass(frozen=True)
class ScopeInfo:
    """Immutable binding table for a single lexical scope (module, class, or function)."""

    name: str
    scope_type: str  # "module", "class", "function"
    node_id: int
    parent_id: int | None
    bindings: dict[str, tuple[BindingRecord, ...]]
    globals_declared: frozenset[str]
    nonlocals_declared: frozenset[str]
    free_vars: frozenset[str]
    import_aliases: dict[str, str]  # local name -> canonical imported target
    star_imports: tuple[SourceLocation, ...]
    local_funcs: dict[str, int]  # local name -> ast.FunctionDef/AsyncFunctionDef id
    param_types: dict[str, str]  # parameter name -> normalized annotation text
    var_types: dict[str, str]  # local variable name -> normalized annotation text


@dataclass(frozen=True)
class ModuleScope:
    """Complete lexical scope index for a parsed Python module."""

    filename: str
    module_name: str
    module_scope_id: int
    scopes: dict[int, ScopeInfo]
    immutable_constants: frozenset[str]
    global_written_anywhere: frozenset[str]
    class_bases: dict[str, tuple[str, ...]]
    class_methods: dict[tuple[str, str], int]
    lock_globals: frozenset[str]

    def get_scope(self, node: ast.AST) -> ScopeInfo:
        return self.scopes[id(node)]

    def module_scope(self) -> ScopeInfo:
        return self.scopes[self.module_scope_id]

    def scope_chain(self, scope_id: int) -> list[ScopeInfo]:
        chain: list[ScopeInfo] = []
        cur: int | None = scope_id
        while cur is not None:
            info = self.scopes[cur]
            chain.append(info)
            cur = info.parent_id
        return chain

    def is_builtin_shadowed(self, name: str, scope_id: int) -> BindingRecord | None:
        """Return the shadowing BindingRecord if ``name`` is shadowed from ``scope_id``."""
        if name not in SHADOWABLE_BUILTINS:
            return None
        for sc in self.scope_chain(scope_id):
            if sc.scope_type == "class" and sc.node_id != scope_id:
                continue  # Python class bodies are not enclosing scopes for methods
            recs = sc.bindings.get(name, ())
            for rec in recs:
                if rec.kind is BindingKind.IMPORT_FROM and rec.import_target == f"builtins.{name}":
                    continue
                return rec
        return None

    def resolve_decorator(self, dec_node: ast.AST, enclosing_scope_id: int) -> ResolvedDecorator | None:
        """Resolve a decorator expression to a ``GuaranteeKind`` if from ``guarantees``."""
        target = dec_node.func if isinstance(dec_node, ast.Call) else dec_node
        loc = SourceLocation.from_node(self.filename, dec_node)
        if isinstance(target, ast.Name):
            name = target.id
            recs = self._lookup_bindings_visible(name, enclosing_scope_id)
            if not recs:
                return None
            import_rec: BindingRecord | None = None
            non_import_shadow: BindingRecord | None = None
            for r in recs:
                if (
                    r.kind is BindingKind.IMPORT_FROM
                    and r.import_target is not None
                    and r.import_target.startswith("guarantees.")
                ):
                    import_rec = r
                elif import_rec is not None:
                    non_import_shadow = r
                elif r.import_target is None or not r.import_target.startswith("guarantees."):
                    # Could be shadowing before or after; track latest non-guarantees binding
                    non_import_shadow = r
            if import_rec is None:
                return None
            # Latest binding in module/scope determines whether the decorator was shadowed.
            if len(recs) > 1 and recs[-1] is not import_rec:
                return ResolvedDecorator(
                    kind=None,
                    is_shadowed=True,
                    name=name,
                    location=loc,
                    shadow_binding=non_import_shadow or recs[-1],
                )
            attr = import_rec.import_target.split(".", 1)[1] if import_rec.import_target else ""
            if attr in GUARANTEE_DECORATOR_NAMES:
                return ResolvedDecorator(
                    kind=GuaranteeKind(attr),
                    is_shadowed=False,
                    name=attr,
                    location=loc,
                )
            return None

        if isinstance(target, ast.Attribute) and isinstance(target.value, ast.Name):
            mod_alias = target.value.id
            recs = self._lookup_bindings_visible(mod_alias, enclosing_scope_id)
            if not recs:
                return None
            import_rec = next(
                (r for r in recs if r.kind is BindingKind.IMPORT and r.import_target == "guarantees"),
                None,
            )
            if import_rec is None:
                return None
            if len(recs) > 1 and recs[-1] is not import_rec:
                return ResolvedDecorator(
                    kind=None,
                    is_shadowed=True,
                    name=f"{mod_alias}.{target.attr}",
                    location=loc,
                    shadow_binding=recs[-1],
                )
            if target.attr in GUARANTEE_DECORATOR_NAMES:
                return ResolvedDecorator(
                    kind=GuaranteeKind(target.attr),
                    is_shadowed=False,
                    name=target.attr,
                    location=loc,
                )
        return None

    def _lookup_bindings_visible(
        self, name: str, scope_id: int
    ) -> tuple[BindingRecord, ...]:
        for sc in self.scope_chain(scope_id):
            if sc.scope_type == "class" and sc.node_id != scope_id:
                continue
            if name in sc.bindings:
                return sc.bindings[name]
        return ()

    def resolve_name(self, name: str, scope_id: int) -> ResolvedRef:
        """Resolve a bare identifier ``name`` referenced inside ``scope_id``."""
        chain = self.scope_chain(scope_id)
        cur = chain[0]
        if name in cur.globals_declared:
            return self._resolve_in_module(name)
        for idx, sc in enumerate(chain):
            if idx > 0 and sc.scope_type == "class":
                continue
            if name in sc.bindings:
                recs = sc.bindings[name]
                latest = recs[-1]
                if sc.scope_type == "module":
                    return self._resolve_in_module(name)
                if latest.kind is BindingKind.PARAM:
                    return ResolvedRef(
                        canonical=name,
                        kind="param",
                        is_shadowed_builtin=name in SHADOWABLE_BUILTINS,
                        shadow_binding=latest if name in SHADOWABLE_BUILTINS else None,
                    )
                if latest.kind in (BindingKind.IMPORT, BindingKind.IMPORT_FROM) and len(recs) == 1:
                    target = latest.import_target or name
                    if target == f"builtins.{name}":
                        return ResolvedRef(canonical=target, kind="builtin")
                    return ResolvedRef(
                        canonical=target,
                        kind="import",
                        is_shadowed_builtin=name in SHADOWABLE_BUILTINS,
                        shadow_binding=latest if name in SHADOWABLE_BUILTINS else None,
                    )
                if name in sc.local_funcs and len(recs) == 1:
                    return ResolvedRef(
                        canonical=f"{self.module_name}.{sc.name}.{name}",
                        kind="local_func",
                        is_shadowed_builtin=name in SHADOWABLE_BUILTINS,
                        shadow_binding=latest if name in SHADOWABLE_BUILTINS else None,
                        local_func_node_id=sc.local_funcs[name],
                    )
                return ResolvedRef(
                    canonical=name,
                    kind="local",
                    is_shadowed_builtin=name in SHADOWABLE_BUILTINS,
                    shadow_binding=latest if name in SHADOWABLE_BUILTINS else None,
                )
        if name in SHADOWABLE_BUILTINS:
            return ResolvedRef(canonical=f"builtins.{name}", kind="builtin")
        return ResolvedRef(canonical=None, kind="unknown")

    def _resolve_in_module(self, name: str) -> ResolvedRef:
        mod = self.module_scope()
        recs = mod.bindings.get(name, ())
        if not recs:
            if name in SHADOWABLE_BUILTINS:
                return ResolvedRef(canonical=f"builtins.{name}", kind="builtin")
            return ResolvedRef(canonical=None, kind="unknown")
        # If multiple distinct bindings exist (e.g. imported then reassigned), treat as rebound.
        latest = recs[-1]
        if (
            len(recs) == 1
            and latest.kind in (BindingKind.IMPORT, BindingKind.IMPORT_FROM)
            and latest.import_target is not None
        ):
            if latest.import_target == f"builtins.{name}":
                return ResolvedRef(canonical=latest.import_target, kind="builtin")
            return ResolvedRef(
                canonical=latest.import_target,
                kind="import",
                is_shadowed_builtin=name in SHADOWABLE_BUILTINS,
                shadow_binding=latest if name in SHADOWABLE_BUILTINS else None,
            )
        if name in mod.local_funcs and all(r.kind is BindingKind.DEF for r in recs) and len(recs) == 1:
            return ResolvedRef(
                canonical=f"{self.module_name}.{name}",
                kind="local_func",
                is_shadowed_builtin=name in SHADOWABLE_BUILTINS,
                shadow_binding=latest if name in SHADOWABLE_BUILTINS else None,
                local_func_node_id=mod.local_funcs[name],
            )
        return ResolvedRef(
            canonical=f"{self.module_name}.{name}",
            kind="global",
            is_shadowed_builtin=name in SHADOWABLE_BUILTINS,
            shadow_binding=latest if name in SHADOWABLE_BUILTINS else None,
        )

    def resolve_call(self, func_expr: ast.AST, scope_id: int) -> ResolvedRef:
        """Resolve a call expression ``func_expr`` (bare name or attribute chain)."""
        if isinstance(func_expr, ast.Name):
            return self.resolve_name(func_expr.id, scope_id)

        if isinstance(func_expr, ast.Attribute) and isinstance(func_expr.value, ast.Constant):
            if isinstance(func_expr.value.value, str):
                return ResolvedRef(canonical=f"str.{func_expr.attr}", kind="method")
            if isinstance(func_expr.value.value, bytes):
                return ResolvedRef(canonical=f"bytes.{func_expr.attr}", kind="method")

        chain = _extract_attr_chain(func_expr)
        if chain is None:
            return ResolvedRef(canonical=None, kind="unknown")

        root, *attrs = chain
        root_ref = self.resolve_name(root, scope_id)
        if root_ref.kind == "import" and root_ref.canonical is not None:
            return ResolvedRef(
                canonical=".".join([root_ref.canonical, *attrs]),
                kind="import",
            )
        if root_ref.kind == "builtin" and root_ref.canonical is not None:
            return ResolvedRef(
                canonical=".".join([root_ref.canonical, *attrs]),
                kind="method",
            )
        if root_ref.kind in ("param", "local", "global"):
            sc = self.scopes[scope_id]
            recv_type = (
                sc.var_types.get(root)
                or sc.param_types.get(root)
                or (self.module_scope().var_types.get(root) if root_ref.kind == "global" else None)
            )
            if recv_type is None and root == "self" and sc.parent_id is not None:
                parent_sc = self.scopes[sc.parent_id]
                if parent_sc.scope_type == "class":
                    recv_type = parent_sc.name
            if recv_type is None and root in self.lock_globals:
                recv_type = "threading.Lock"
            if recv_type is not None:
                base_type = _normalize_receiver_type(recv_type, self, scope_id)
                if len(attrs) == 1 and (base_type, attrs[0]) in self.class_methods:
                    return ResolvedRef(
                        canonical=f"{self.module_name}.{base_type}.{attrs[0]}",
                        kind="local_func",
                        local_func_node_id=self.class_methods[(base_type, attrs[0])],
                    )
                return ResolvedRef(
                    canonical=".".join([base_type, *attrs]),
                    kind="method",
                )
        return ResolvedRef(canonical=None, kind="unknown")


def build_module_scope(
    tree: ast.Module,
    source: str,
    filename: str,
    module_name: str,
) -> ModuleScope:
    """Build a :class:`ModuleScope` via ``symtable`` plus exhaustive AST binding capture."""
    sym_root = symtable.symtable(source, filename, "exec")
    sym_map = _index_symtable(sym_root)

    builder = _ScopeBuilder(filename=filename, module_name=module_name, sym_map=sym_map)
    builder.visit_module(tree)
    return builder.finalize(tree)


def _index_symtable(root: symtable.SymbolTable) -> dict[tuple[str, int], symtable.SymbolTable]:
    indexed: dict[tuple[str, int], symtable.SymbolTable] = {}
    stack = [root]
    while stack:
        tbl = stack.pop()
        indexed[(tbl.get_name(), tbl.get_lineno())] = tbl
        stack.extend(tbl.get_children())
    return indexed


def _extract_attr_chain(node: ast.AST) -> list[str] | None:
    parts: list[str] = []
    cur: ast.AST = node
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    if isinstance(cur, ast.Name):
        parts.append(cur.id)
        parts.reverse()
        return parts
    return None


def _annotation_base_str(node: ast.AST | None) -> str | None:
    if node is None:
        return None
    if isinstance(node, ast.Subscript):
        if isinstance(node.value, ast.Name) and node.value.id == "Annotated":
            if isinstance(node.slice, ast.Tuple) and node.slice.elts:
                return _annotation_base_str(node.slice.elts[0])
        return _annotation_base_str(node.value)
    chain = _extract_attr_chain(node)
    if chain is not None:
        return ".".join(chain)
    return None


def _normalize_receiver_type(raw_type: str, mod_scope: ModuleScope, scope_id: int) -> str:
    parts = raw_type.split(".")
    root_ref = mod_scope.resolve_name(parts[0], scope_id)
    if root_ref.kind == "import" and root_ref.canonical is not None:
        return ".".join([root_ref.canonical, *parts[1:]])
    return raw_type


def _is_immutable_constant_expr(node: ast.AST) -> bool:
    if isinstance(node, ast.Constant):
        return isinstance(node.value, (int, float, bool, str, bytes, type(None)))
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub, ast.Not, ast.Invert)):
        return _is_immutable_constant_expr(node.operand)
    if isinstance(node, ast.Tuple):
        return all(_is_immutable_constant_expr(e) for e in node.elts)
    if isinstance(node, ast.BinOp) and isinstance(
        node.op, (ast.Add, ast.Sub, ast.Mult, ast.FloorDiv, ast.Mod, ast.LShift, ast.RShift)
    ):
        return _is_immutable_constant_expr(node.left) and _is_immutable_constant_expr(node.right)
    return False


def _is_lock_constructor(node: ast.AST, import_aliases: dict[str, str]) -> bool:
    if not isinstance(node, ast.Call):
        return False
    chain = _extract_attr_chain(node.func)
    if chain is None:
        return False
    root = chain[0]
    resolved_root = import_aliases.get(root, root)
    full = ".".join([resolved_root, *chain[1:]])
    return full in {
        "threading.Lock",
        "threading.RLock",
        "threading.Semaphore",
        "threading.BoundedSemaphore",
        "asyncio.Lock",
    }


def collect_target_names(node: ast.AST) -> list[tuple[str, ast.AST]]:
    """Extract every bound identifier inside any Python assignment/for/with target."""
    out: list[tuple[str, ast.AST]] = []
    if isinstance(node, ast.Name):
        out.append((node.id, node))
    elif isinstance(node, (ast.Tuple, ast.List)):
        for elt in node.elts:
            out.extend(collect_target_names(elt))
    elif isinstance(node, ast.Starred):
        out.extend(collect_target_names(node.value))
    return out


def collect_pattern_names(pattern: ast.pattern) -> list[tuple[str, ast.AST]]:
    """Extract every bound identifier inside any PEP 634 ``match`` pattern."""
    out: list[tuple[str, ast.AST]] = []
    if isinstance(pattern, ast.MatchAs):
        if pattern.pattern is not None:
            out.extend(collect_pattern_names(pattern.pattern))
        if pattern.name is not None:
            out.append((pattern.name, pattern))
    elif isinstance(pattern, ast.MatchStar):
        if pattern.name is not None:
            out.append((pattern.name, pattern))
    elif isinstance(pattern, ast.MatchSequence):
        for p in pattern.patterns:
            out.extend(collect_pattern_names(p))
    elif isinstance(pattern, ast.MatchMapping):
        for p in pattern.patterns:
            out.extend(collect_pattern_names(p))
        if pattern.rest is not None:
            out.append((pattern.rest, pattern))
    elif isinstance(pattern, ast.MatchClass):
        for p in pattern.patterns:
            out.extend(collect_pattern_names(p))
        for p in pattern.kwd_patterns:
            out.extend(collect_pattern_names(p))
    elif isinstance(pattern, ast.MatchOr):
        for p in pattern.patterns:
            out.extend(collect_pattern_names(p))
    return out


class _MutableScope:
    def __init__(self, name: str, scope_type: str, node_id: int, parent_id: int | None) -> None:
        self.name = name
        self.scope_type = scope_type
        self.node_id = node_id
        self.parent_id = parent_id
        self.bindings: dict[str, list[BindingRecord]] = {}
        self.globals_declared: set[str] = set()
        self.nonlocals_declared: set[str] = set()
        self.free_vars: set[str] = set()
        self.import_aliases: dict[str, str] = {}
        self.star_imports: list[SourceLocation] = []
        self.local_funcs: dict[str, int] = {}
        self.param_types: dict[str, str] = {}
        self.param_elem_types: dict[str, str] = {}
        self.var_types: dict[str, str] = {}

    def add_binding(self, record: BindingRecord) -> None:
        self.bindings.setdefault(record.name, []).append(record)
        if record.import_target is not None:
            self.import_aliases[record.name] = record.import_target
        elif record.name in self.import_aliases:
            del self.import_aliases[record.name]

    def freeze(self) -> ScopeInfo:
        return ScopeInfo(
            name=self.name,
            scope_type=self.scope_type,
            node_id=self.node_id,
            parent_id=self.parent_id,
            bindings={k: tuple(v) for k, v in self.bindings.items()},
            globals_declared=frozenset(self.globals_declared),
            nonlocals_declared=frozenset(self.nonlocals_declared),
            free_vars=frozenset(self.free_vars),
            import_aliases=dict(self.import_aliases),
            star_imports=tuple(self.star_imports),
            local_funcs=dict(self.local_funcs),
            param_types=dict(self.param_types),
            var_types=dict(self.var_types),
        )


class _ScopeBuilder:
    def __init__(
        self,
        *,
        filename: str,
        module_name: str,
        sym_map: dict[tuple[str, int], symtable.SymbolTable],
    ) -> None:
        self.filename = filename
        self.module_name = module_name
        self.sym_map = sym_map
        self.scopes: dict[int, _MutableScope] = {}
        self.module_const_candidates: dict[str, bool] = {}
        self.global_written_anywhere: set[str] = set()
        self.class_bases: dict[str, tuple[str, ...]] = {}
        self.class_methods: dict[tuple[str, str], int] = {}
        self.lock_globals: set[str] = set()

    def _loc(self, node: ast.AST) -> SourceLocation:
        return SourceLocation.from_node(self.filename, node)

    def visit_module(self, tree: ast.Module) -> None:
        mod_scope = _MutableScope(self.module_name, "module", id(tree), None)
        self.scopes[id(tree)] = mod_scope
        for stmt in tree.body:
            self._visit_stmt(stmt, mod_scope, enclosing_class=None)

    def _record_target_bindings(
        self,
        target: ast.AST,
        kind: BindingKind,
        scope: _MutableScope,
        *,
        is_const_value: bool = False,
        value_node: ast.AST | None = None,
    ) -> None:
        for name, node in collect_target_names(target):
            if name in scope.globals_declared:
                self.global_written_anywhere.add(name)
                continue
            if name in scope.nonlocals_declared:
                continue
            scope.add_binding(BindingRecord(name=name, kind=kind, location=self._loc(node)))
            if scope.scope_type == "module":
                prev = self.module_const_candidates.get(name)
                if prev is None and is_const_value and isinstance(target, ast.Name):
                    self.module_const_candidates[name] = True
                else:
                    self.module_const_candidates[name] = False
                if (
                    value_node is not None
                    and isinstance(target, ast.Name)
                    and _is_lock_constructor(value_node, scope.import_aliases)
                ):
                    self.lock_globals.add(name)
            if value_node is not None and isinstance(target, ast.Name):
                inferred = _infer_literal_or_ctor_type(value_node, scope)
                if inferred is not None and name not in scope.var_types:
                    scope.var_types[name] = inferred

    def _visit_stmt(
        self,
        stmt: ast.AST,
        scope: _MutableScope,
        *,
        enclosing_class: str | None,
    ) -> None:
        if isinstance(stmt, ast.Import):
            for alias in stmt.names:
                local_name = alias.asname or alias.name.split(".", 1)[0]
                target = alias.name if alias.asname else alias.name.split(".", 1)[0]
                scope.add_binding(
                    BindingRecord(
                        name=local_name,
                        kind=BindingKind.IMPORT,
                        location=self._loc(stmt),
                        import_target=target,
                    )
                )
            return

        if isinstance(stmt, ast.ImportFrom):
            prefix = "." * stmt.level + (stmt.module or "")
            for alias in stmt.names:
                if alias.name == "*":
                    scope.star_imports.append(self._loc(stmt))
                    continue
                local_name = alias.asname or alias.name
                full = f"{prefix}.{alias.name}" if prefix else alias.name
                scope.add_binding(
                    BindingRecord(
                        name=local_name,
                        kind=BindingKind.IMPORT_FROM,
                        location=self._loc(stmt),
                        import_target=full,
                    )
                )
            return

        if isinstance(stmt, ast.Global):
            scope.globals_declared.update(stmt.names)
            return

        if isinstance(stmt, ast.Nonlocal):
            scope.nonlocals_declared.update(stmt.names)
            return

        if isinstance(stmt, ast.Assign):
            self._scan_expr_bindings(stmt.value, scope)
            is_const = _is_immutable_constant_expr(stmt.value)
            for tgt in stmt.targets:
                self._scan_target_subexprs(tgt, scope)
                self._record_target_bindings(
                    tgt,
                    BindingKind.ASSIGN,
                    scope,
                    is_const_value=is_const,
                    value_node=stmt.value,
                )
            return

        if isinstance(stmt, ast.AugAssign):
            self._scan_expr_bindings(stmt.value, scope)
            self._scan_target_subexprs(stmt.target, scope)
            self._record_target_bindings(stmt.target, BindingKind.AUG_ASSIGN, scope)
            return

        if isinstance(stmt, ast.AnnAssign):
            if stmt.annotation is not None:
                self._scan_expr_bindings(stmt.annotation, scope)
            if stmt.value is not None:
                self._scan_expr_bindings(stmt.value, scope)
            if isinstance(stmt.target, ast.Name):
                t_str = _annotation_base_str(stmt.annotation)
                if t_str is not None:
                    scope.var_types[stmt.target.id] = t_str
            self._scan_target_subexprs(stmt.target, scope)
            if stmt.value is not None or isinstance(stmt.target, ast.Name):
                is_const = stmt.value is not None and _is_immutable_constant_expr(stmt.value)
                self._record_target_bindings(
                    stmt.target,
                    BindingKind.ANN_ASSIGN,
                    scope,
                    is_const_value=is_const,
                    value_node=stmt.value,
                )
            return

        if isinstance(stmt, ast.Delete):
            for tgt in stmt.targets:
                self._scan_target_subexprs(tgt, scope)
                self._record_target_bindings(tgt, BindingKind.DELETE, scope)
            return

        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for dec in stmt.decorator_list:
                self._scan_expr_bindings(dec, scope)
            for default in (*stmt.args.defaults, *(d for d in stmt.args.kw_defaults if d is not None)):
                self._scan_expr_bindings(default, scope)
            scope.add_binding(
                BindingRecord(name=stmt.name, kind=BindingKind.DEF, location=self._loc(stmt))
            )
            scope.local_funcs[stmt.name] = id(stmt)
            if scope.scope_type == "module":
                self.module_const_candidates[stmt.name] = False
            if enclosing_class is not None:
                self.class_methods[(enclosing_class, stmt.name)] = id(stmt)
            self._visit_function(stmt, scope)
            return

        if isinstance(stmt, ast.ClassDef):
            for dec in stmt.decorator_list:
                self._scan_expr_bindings(dec, scope)
            for base in stmt.bases:
                self._scan_expr_bindings(base, scope)
            scope.add_binding(
                BindingRecord(name=stmt.name, kind=BindingKind.CLASS, location=self._loc(stmt))
            )
            if scope.scope_type == "module":
                self.module_const_candidates[stmt.name] = False
            self.class_bases[stmt.name] = tuple(
                b for base in stmt.bases if (b := _annotation_base_str(base)) is not None
            )
            cls_scope = _MutableScope(stmt.name, "class", id(stmt), scope.node_id)
            self.scopes[id(stmt)] = cls_scope
            self._add_type_params(stmt, cls_scope)
            for body_stmt in stmt.body:
                self._visit_stmt(body_stmt, cls_scope, enclosing_class=stmt.name)
            return

        if isinstance(stmt, (ast.For, ast.AsyncFor)):
            self._scan_expr_bindings(stmt.iter, scope)
            self._scan_target_subexprs(stmt.target, scope)
            self._record_target_bindings(stmt.target, BindingKind.FOR_TARGET, scope)
            for s in stmt.body:
                self._visit_stmt(s, scope, enclosing_class=None)
            for s in stmt.orelse:
                self._visit_stmt(s, scope, enclosing_class=None)
            return

        if isinstance(stmt, ast.While):
            self._scan_expr_bindings(stmt.test, scope)
            for s in stmt.body:
                self._visit_stmt(s, scope, enclosing_class=None)
            for s in stmt.orelse:
                self._visit_stmt(s, scope, enclosing_class=None)
            return

        if isinstance(stmt, ast.If):
            self._scan_expr_bindings(stmt.test, scope)
            for s in stmt.body:
                self._visit_stmt(s, scope, enclosing_class=None)
            for s in stmt.orelse:
                self._visit_stmt(s, scope, enclosing_class=None)
            return

        if isinstance(stmt, (ast.With, ast.AsyncWith)):
            for item in stmt.items:
                self._scan_expr_bindings(item.context_expr, scope)
                if item.optional_vars is not None:
                    self._scan_target_subexprs(item.optional_vars, scope)
                    self._record_target_bindings(item.optional_vars, BindingKind.WITH_TARGET, scope)
            for s in stmt.body:
                self._visit_stmt(s, scope, enclosing_class=None)
            return

        if isinstance(stmt, ast.Try) or (hasattr(ast, "TryStar") and isinstance(stmt, ast.TryStar)):
            for s in stmt.body:
                self._visit_stmt(s, scope, enclosing_class=None)
            for handler in stmt.handlers:
                if handler.type is not None:
                    self._scan_expr_bindings(handler.type, scope)
                if handler.name is not None:
                    scope.add_binding(
                        BindingRecord(
                            name=handler.name,
                            kind=BindingKind.EXCEPT_NAME,
                            location=self._loc(handler),
                        )
                    )
                for s in handler.body:
                    self._visit_stmt(s, scope, enclosing_class=None)
            for s in stmt.orelse:
                self._visit_stmt(s, scope, enclosing_class=None)
            for s in stmt.finalbody:
                self._visit_stmt(s, scope, enclosing_class=None)
            return

        if isinstance(stmt, ast.Match):
            self._scan_expr_bindings(stmt.subject, scope)
            for case in stmt.cases:
                for name, pnode in collect_pattern_names(case.pattern):
                    scope.add_binding(
                        BindingRecord(
                            name=name,
                            kind=BindingKind.MATCH_PATTERN,
                            location=self._loc(pnode),
                        )
                    )
                if case.guard is not None:
                    self._scan_expr_bindings(case.guard, scope)
                for s in case.body:
                    self._visit_stmt(s, scope, enclosing_class=None)
            return

        if isinstance(stmt, ast.TypeAlias):
            scope.add_binding(
                BindingRecord(name=stmt.name.id, kind=BindingKind.TYPE_PARAM, location=self._loc(stmt))
            )
            return

        # Expression-bearing simple statements: Expr, Return, Raise, Assert
        for child in ast.iter_child_nodes(stmt):
            if isinstance(child, ast.expr):
                self._scan_expr_bindings(child, scope)

    def _visit_function(
        self,
        fn: ast.FunctionDef | ast.AsyncFunctionDef,
        parent_scope: _MutableScope,
    ) -> None:
        fn_scope = _MutableScope(fn.name, "function", id(fn), parent_scope.node_id)
        self.scopes[id(fn)] = fn_scope
        self._add_type_params(fn, fn_scope)
        st = self.sym_map.get((fn.name, fn.lineno))
        if st is not None and isinstance(st, symtable.Function):
            fn_scope.free_vars.update(st.get_frees())

        all_args: list[ast.arg] = [
            *fn.args.posonlyargs,
            *fn.args.args,
            *fn.args.kwonlyargs,
        ]
        if fn.args.vararg is not None:
            all_args.append(fn.args.vararg)
        if fn.args.kwarg is not None:
            all_args.append(fn.args.kwarg)
        for arg in all_args:
            fn_scope.add_binding(
                BindingRecord(name=arg.arg, kind=BindingKind.PARAM, location=self._loc(arg))
            )
            t_str = _annotation_base_str(arg.annotation)
            if t_str is not None:
                fn_scope.param_types[arg.arg] = t_str
            elem_str = _annotation_elem_base_str(arg.annotation)
            if elem_str is not None:
                fn_scope.param_elem_types[arg.arg] = elem_str

        for s in fn.body:
            self._visit_stmt(s, fn_scope, enclosing_class=None)

    def _add_type_params(self, node: ast.AST, scope: _MutableScope) -> None:
        for tp in getattr(node, "type_params", ()):
            name = getattr(tp, "name", None)
            if isinstance(name, str):
                scope.add_binding(
                    BindingRecord(name=name, kind=BindingKind.TYPE_PARAM, location=self._loc(tp))
                )

    def _scan_target_subexprs(self, target: ast.AST, scope: _MutableScope) -> None:
        """Scan expressions embedded in subscript/attribute targets (e.g. ``a[(x := 1)] = 2``)."""
        if isinstance(target, ast.Subscript):
            self._scan_expr_bindings(target.value, scope)
            self._scan_expr_bindings(target.slice, scope)
        elif isinstance(target, ast.Attribute):
            self._scan_expr_bindings(target.value, scope)
        elif isinstance(target, (ast.Tuple, ast.List)):
            for elt in target.elts:
                self._scan_target_subexprs(elt, scope)
        elif isinstance(target, ast.Starred):
            self._scan_target_subexprs(target.value, scope)

    def _scan_expr_bindings(self, expr: ast.AST, scope: _MutableScope) -> None:
        """Capture walrus (``:=``) and comprehension target bindings recursively."""
        if isinstance(expr, ast.NamedExpr):
            # Per PEP 572, walrus inside comprehensions binds in the enclosing non-comp scope.
            self._scan_expr_bindings(expr.value, scope)
            self._record_target_bindings(
                expr.target, BindingKind.WALRUS, scope, value_node=expr.value
            )
            return
        if isinstance(expr, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            # Walrus still leaks to ``scope``; comprehension targets also shadow builtins inside expr.
            for gen in expr.generators:
                self._scan_expr_bindings(gen.iter, scope)
                for name, tnode in collect_target_names(gen.target):
                    if name in SHADOWABLE_BUILTINS:
                        scope.add_binding(
                            BindingRecord(
                                name=name,
                                kind=BindingKind.COMP_TARGET,
                                location=self._loc(tnode),
                            )
                        )
                for cond in gen.ifs:
                    self._scan_expr_bindings(cond, scope)
            if isinstance(expr, ast.DictComp):
                self._scan_expr_bindings(expr.key, scope)
                self._scan_expr_bindings(expr.value, scope)
            else:
                self._scan_expr_bindings(expr.elt, scope)
            return
        if isinstance(expr, ast.Lambda):
            # Lambda params are scoped locally to the lambda; check if they shadow builtins.
            lam_args = [
                *expr.args.posonlyargs,
                *expr.args.args,
                *expr.args.kwonlyargs,
            ]
            if expr.args.vararg is not None:
                lam_args.append(expr.args.vararg)
            if expr.args.kwarg is not None:
                lam_args.append(expr.args.kwarg)
            for arg in lam_args:
                if arg.arg in SHADOWABLE_BUILTINS:
                    scope.add_binding(
                        BindingRecord(
                            name=arg.arg,
                            kind=BindingKind.PARAM,
                            location=self._loc(arg),
                        )
                    )
            for default in (*expr.args.defaults, *(d for d in expr.args.kw_defaults if d is not None)):
                self._scan_expr_bindings(default, scope)
            return
        for child in ast.iter_child_nodes(expr):
            self._scan_expr_bindings(child, scope)

    def finalize(self, tree: ast.Module) -> ModuleScope:
        frozen = {sid: sc.freeze() for sid, sc in self.scopes.items()}
        immut = frozenset(
            name
            for name, ok in self.module_const_candidates.items()
            if ok and name not in self.global_written_anywhere
        )
        return ModuleScope(
            filename=self.filename,
            module_name=self.module_name,
            module_scope_id=id(tree),
            scopes=frozen,
            immutable_constants=immut,
            global_written_anywhere=frozenset(self.global_written_anywhere),
            class_bases=dict(self.class_bases),
            class_methods=dict(self.class_methods),
            lock_globals=frozenset(self.lock_globals),
        )


def _annotation_elem_base_str(node: ast.AST | None) -> str | None:
    if isinstance(node, ast.Subscript):
        base = _annotation_base_str(node.value)
        if base in ("list", "List", "Sequence", "set", "Set"):
            return _annotation_base_str(node.slice)
        if base in ("dict", "Dict", "Mapping") and isinstance(node.slice, ast.Tuple) and len(node.slice.elts) >= 2:
            return _annotation_base_str(node.slice.elts[1])
    return None


def _infer_literal_or_ctor_type(node: ast.AST, scope: _MutableScope | None = None) -> str | None:
    if isinstance(node, ast.List) or isinstance(node, ast.ListComp):
        return "list"
    if isinstance(node, ast.Dict) or isinstance(node, ast.DictComp):
        return "dict"
    if isinstance(node, ast.Set) or isinstance(node, ast.SetComp):
        return "set"
    if isinstance(node, ast.Tuple):
        return "tuple"
    if isinstance(node, ast.Name) and scope is not None:
        return scope.var_types.get(node.id) or scope.param_types.get(node.id)
    if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name) and scope is not None:
        if isinstance(node.slice, ast.Slice):
            return scope.var_types.get(node.value.id) or scope.param_types.get(node.value.id)
        return scope.param_elem_types.get(node.value.id)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool):
            return "bool"
        if isinstance(node.value, int):
            return "int"
        if isinstance(node.value, float):
            return "float"
        if isinstance(node.value, str):
            return "str"
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        if node.func.id in ("list", "dict", "set", "tuple", "str", "int", "float", "bool"):
            return node.func.id
    return None
