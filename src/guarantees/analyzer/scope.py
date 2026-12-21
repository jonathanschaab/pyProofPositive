"""Unified scope and binding resolver backed by symtable and exhaustive AST binding capture.

Guards every Python binding construct symmetrically (def, async def, class,
import, from-import, assignment, augmented assignment, annotated assignment,
walrus := with PEP 572 comprehension semantics, for/async-for/comprehension
targets, lambda parameters, with/async-with, except-as, PEP 634 match patterns,
PEP 695 type parameters and type aliases, del, global, nonlocal) without
mutating AST nodes.
"""

from __future__ import annotations

import ast
import symtable
from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from types import MappingProxyType

from guarantees.analyzer.exceptions_hierarchy import BUILTIN_EXCEPTION_NAMES
from guarantees.analyzer.results import SourceLocation
from guarantees.specs import GuaranteeKind

GUARANTEE_DECORATOR_NAMES: frozenset[str] = frozenset(k.value for k in GuaranteeKind)
_AMBIGUOUS_TYPE = "<ambiguous>"
_BUILTIN_CTOR_TYPES: frozenset[str] = frozenset(
    {"list", "dict", "set", "frozenset", "tuple", "str", "bytes", "int", "float", "bool"}
)
_TYPE_ALIAS_NODE: type[ast.AST] | None = getattr(ast, "TypeAlias", None)

SHADOWABLE_BUILTINS: frozenset[str] = (
    frozenset(
        {
            "Ellipsis",
            "NotImplemented",
            "__build_class__",
            "__import__",
            "abs",
            "aiter",
            "all",
            "anext",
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
            "copyright",
            "credits",
            "delattr",
            "dict",
            "dir",
            "divmod",
            "enumerate",
            "eval",
            "exec",
            "exit",
            "filter",
            "float",
            "format",
            "frozenset",
            "getattr",
            "globals",
            "hasattr",
            "hash",
            "help",
            "hex",
            "id",
            "input",
            "int",
            "isinstance",
            "issubclass",
            "iter",
            "len",
            "license",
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
            "quit",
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


@dataclass(frozen=True, slots=True)
class BindingRecord:
    """Single lexical binding site recorded without mutating AST nodes."""

    name: str
    kind: BindingKind
    location: SourceLocation
    import_target: str | None = None


@dataclass(frozen=True, slots=True)
class ResolvedRef:
    """Resolution result for a call target or identifier expression."""

    canonical: str | None
    kind: str  # "builtin", "import", "local_func", "method", "param", "local", "global", "unknown"
    is_shadowed_builtin: bool = False
    shadow_binding: BindingRecord | None = None
    local_func_node_id: int | None = None


@dataclass(frozen=True, slots=True)
class ResolvedDecorator:
    """Result of checking whether a decorator AST node targets ``guarantees``."""

    kind: GuaranteeKind | None
    is_shadowed: bool
    name: str
    location: SourceLocation
    shadow_binding: BindingRecord | None = None


@dataclass(frozen=True, slots=True)
class StarImportRecord:
    """Resolved target module and source span of a ``from ... import *`` statement."""

    module: str | None
    location: SourceLocation


@dataclass(frozen=True, slots=True)
class ScopeInfo:
    """Immutable binding table for a single lexical scope."""

    name: str
    scope_type: str  # "module", "class", "type_params", "function", "comprehension", "lambda"
    node_id: int
    parent_id: int | None
    bindings: Mapping[str, tuple[BindingRecord, ...]]
    globals_declared: frozenset[str]
    nonlocals_declared: frozenset[str]
    free_vars: frozenset[str]
    import_aliases: Mapping[str, str]
    star_imports: tuple[SourceLocation, ...]
    local_funcs: Mapping[str, int]
    param_types: Mapping[str, str]
    var_types: Mapping[str, str]
    is_staticmethod: bool = False
    is_classmethod: bool = False
    qualname: str = ""
    star_import_records: tuple[StarImportRecord, ...] = ()


def _guarantees_decorator_attr(import_target: str | None) -> str | None:
    if not import_target:
        return None
    if import_target.startswith("guarantees.decorators."):
        attr = import_target[len("guarantees.decorators.") :]
        return attr if "." not in attr and attr in GUARANTEE_DECORATOR_NAMES else None
    if import_target.startswith("guarantees."):
        attr = import_target[len("guarantees.") :]
        return attr if "." not in attr and attr in GUARANTEE_DECORATOR_NAMES else None
    return None


def _is_guarantees_module_target(import_target: str | None) -> bool:
    return import_target in ("guarantees", "guarantees.decorators")


def _all_same_import(recs: tuple[BindingRecord, ...]) -> str | None:
    if not recs:
        return None
    first_target = recs[0].import_target
    if first_target is None:
        return None
    if all(
        r.kind in (BindingKind.IMPORT, BindingKind.IMPORT_FROM) and r.import_target == first_target
        for r in recs
    ):
        return first_target
    return None


@dataclass(frozen=True, slots=True)
class ModuleScope:
    """Complete immutable lexical scope index for a parsed Python module."""

    filename: str
    module_name: str
    module_scope_id: int
    scopes: Mapping[int, ScopeInfo]
    immutable_constants: frozenset[str]
    class_bases: Mapping[str, tuple[str, ...]]
    class_methods: Mapping[tuple[str, str], int]
    class_scope_ids: Mapping[str, int]
    lock_globals: frozenset[str]
    reentrant_lock_globals: frozenset[str]
    reentrant_self_attrs: Mapping[str, frozenset[str]]
    mutated_globals: frozenset[str] = frozenset()
    mutated_class_attr_locs: Mapping[tuple[str, str], SourceLocation] = MappingProxyType({})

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

    def resolve_binding_scope(self, name: str, scope_id: int) -> int | None:
        """Return the ``ScopeInfo.node_id`` owning the lexical binding of ``name`` from ``scope_id``."""
        for idx, sc in enumerate(self.scope_chain(scope_id)):
            if idx > 0 and sc.scope_type == "class":
                continue  # Class bodies are not enclosing lexical scopes for nested defs/lambdas.
            if name in sc.globals_declared:
                return self.module_scope_id
            if name in sc.nonlocals_declared:
                continue
            if name in sc.bindings:
                return sc.node_id
        return None

    def is_builtin_shadowed(self, name: str, scope_id: int) -> BindingRecord | None:
        """Return the shadowing BindingRecord if ``name`` is shadowed from ``scope_id``."""
        if name not in SHADOWABLE_BUILTINS:
            return None
        for sc in self.scope_chain(scope_id):
            if sc.scope_type == "class" and sc.node_id != scope_id:
                continue  # Class bodies are not enclosing scopes (type_params scopes are!).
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
        dec_pos = (loc.line, loc.col)

        if isinstance(target, ast.Name):
            return self._resolve_bare_decorator(target.id, enclosing_scope_id, loc, dec_pos)

        chain = extract_attr_chain(target)
        if chain is not None and len(chain) >= 2:
            mod_alias = chain[0]
            rest = chain[1:]
            return self._resolve_attr_decorator(mod_alias, rest, enclosing_scope_id, loc, dec_pos)
        return None

    def _resolve_bare_decorator(
        self, name: str, enclosing_scope_id: int, loc: SourceLocation, dec_pos: tuple[int, int]
    ) -> ResolvedDecorator | None:
        chain = self.scope_chain(enclosing_scope_id)
        inner_recs = self._lookup_bindings_visible(name, enclosing_scope_id)
        # If an inner scope (e.g. class body) binds `name` to a non-guarantees value while an outer
        # scope imports `guarantees.<name>`, surface SHADOWED_DECORATOR instead of dropping it.
        has_outer_g_import = False
        outer_attr: str | None = None
        for sc in chain:
            if sc.scope_type == "class" and sc.node_id != enclosing_scope_id:
                continue
            for r in sc.bindings.get(name, ()):
                attr = _guarantees_decorator_attr(r.import_target) if r.kind is BindingKind.IMPORT_FROM else None
                if attr is not None:
                    has_outer_g_import = True
                    outer_attr = attr
        if not has_outer_g_import:
            return None

        prior = [r for r in inner_recs if (r.location.line, r.location.col) <= dec_pos]
        effective = prior if prior else list(inner_recs)
        active = effective[-1] if effective else None
        if active is None:
            return None
        active_attr = (
            _guarantees_decorator_attr(active.import_target)
            if active.kind is BindingKind.IMPORT_FROM
            else None
        )
        # Flag shadowing if active binding before the decorator is not guarantees, or any later
        # non-guarantees rebind exists in the same scope (dynamic module mutation).
        non_g = [
            r
            for r in inner_recs
            if not (r.kind is BindingKind.IMPORT_FROM and _guarantees_decorator_attr(r.import_target) is not None)
        ]
        if active_attr is None:
            return ResolvedDecorator(
                kind=None, is_shadowed=True, name=name, location=loc, shadow_binding=active
            )
        if non_g:
            return ResolvedDecorator(
                kind=None, is_shadowed=True, name=name, location=loc, shadow_binding=non_g[-1]
            )
        resolved_attr = active_attr or outer_attr
        if resolved_attr is not None:
            return ResolvedDecorator(
                kind=GuaranteeKind(resolved_attr), is_shadowed=False, name=resolved_attr, location=loc
            )
        return None

    def _resolve_attr_decorator(
        self,
        mod_alias: str,
        rest: list[str],
        enclosing_scope_id: int,
        loc: SourceLocation,
        dec_pos: tuple[int, int],
    ) -> ResolvedDecorator | None:
        if len(rest) == 1:
            attr = rest[0]
            expect_decorators_prefix = False
        elif len(rest) == 2 and rest[0] == "decorators":
            attr = rest[1]
            expect_decorators_prefix = True
        else:
            return None
        if attr not in GUARANTEE_DECORATOR_NAMES:
            return None

        chain = self.scope_chain(enclosing_scope_id)
        has_g_mod = False
        for sc in chain:
            if sc.scope_type == "class" and sc.node_id != enclosing_scope_id:
                continue
            for r in sc.bindings.get(mod_alias, ()):
                if r.kind is BindingKind.IMPORT and _is_guarantees_module_target(r.import_target):
                    has_g_mod = True
                elif r.kind is BindingKind.IMPORT_FROM and r.import_target == "guarantees.decorators":
                    has_g_mod = True
        if not has_g_mod:
            return None

        inner_recs = self._lookup_bindings_visible(mod_alias, enclosing_scope_id)
        prior = [r for r in inner_recs if (r.location.line, r.location.col) <= dec_pos]
        active = (prior or list(inner_recs))[-1] if inner_recs else None
        if active is None:
            return None

        def _matches_mod(r: BindingRecord) -> bool:
            if expect_decorators_prefix:
                return r.kind is BindingKind.IMPORT and r.import_target == "guarantees"
            return (
                (r.kind is BindingKind.IMPORT and _is_guarantees_module_target(r.import_target))
                or (r.kind is BindingKind.IMPORT_FROM and r.import_target == "guarantees.decorators")
            )

        non_g = [r for r in inner_recs if not _matches_mod(r)]
        if not _matches_mod(active) or non_g:
            return ResolvedDecorator(
                kind=None,
                is_shadowed=True,
                name=f"{mod_alias}.{'.'.join(rest)}",
                location=loc,
                shadow_binding=(active if not _matches_mod(active) else non_g[-1]),
            )
        if attr in GUARANTEE_DECORATOR_NAMES:
            return ResolvedDecorator(
                kind=GuaranteeKind(attr), is_shadowed=False, name=attr, location=loc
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
        for idx, sc in enumerate(self.scope_chain(scope_id)):
            if idx > 0 and sc.scope_type == "class":
                continue  # Class bodies are not enclosing lexical scopes for nested defs/lambdas.
            if name in sc.globals_declared:
                return self._resolve_in_module(name)
            if name in sc.nonlocals_declared:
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
                same_imp = _all_same_import(recs)
                if same_imp is not None:
                    if same_imp.startswith("builtins."):
                        return ResolvedRef(
                            canonical=same_imp,
                            kind="builtin",
                            is_shadowed_builtin=(name in SHADOWABLE_BUILTINS and same_imp != f"builtins.{name}"),
                            shadow_binding=latest if (name in SHADOWABLE_BUILTINS and same_imp != f"builtins.{name}") else None,
                        )
                    return ResolvedRef(
                        canonical=same_imp,
                        kind="import",
                        is_shadowed_builtin=name in SHADOWABLE_BUILTINS,
                        shadow_binding=latest if name in SHADOWABLE_BUILTINS else None,
                    )
                if name in sc.local_funcs and len(recs) == 1 and recs[0].kind is BindingKind.DEF:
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
        latest = recs[-1]
        same_imp = _all_same_import(recs)
        if same_imp is not None:
            if same_imp.startswith("builtins."):
                is_sh = name in SHADOWABLE_BUILTINS and same_imp != f"builtins.{name}"
                return ResolvedRef(
                    canonical=same_imp,
                    kind="builtin",
                    is_shadowed_builtin=is_sh,
                    shadow_binding=latest if is_sh else None,
                )
            return ResolvedRef(
                canonical=same_imp,
                kind="import",
                is_shadowed_builtin=name in SHADOWABLE_BUILTINS,
                shadow_binding=latest if name in SHADOWABLE_BUILTINS else None,
            )
        if (
            name in mod.local_funcs
            and len(recs) == 1
            and recs[0].kind is BindingKind.DEF
            and name not in self.mutated_globals
        ):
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

    def _lookup_receiver_type(self, root: str, root_ref: ResolvedRef, scope_id: int) -> str | None:
        if root_ref.kind == "global":
            vt = self.module_scope().var_types.get(root)
            if vt == _AMBIGUOUS_TYPE:
                return None
            if vt is not None:
                return vt
            if root in self.lock_globals:
                return "threading.RLock" if root in self.reentrant_lock_globals else "threading.Lock"
            return None

        for idx, sc in enumerate(self.scope_chain(scope_id)):
            if idx > 0 and sc.scope_type == "class":
                continue
            if root in sc.var_types:
                vt = sc.var_types[root]
                return None if vt == _AMBIGUOUS_TYPE else vt
            if root in sc.param_types:
                pt = sc.param_types[root]
                return None if pt == _AMBIGUOUS_TYPE else pt
            if (
                root in sc.bindings
                and sc.scope_type == "function"
                and not sc.is_staticmethod
                and sc.parent_id is not None
            ):
                parent_sc = self.scopes[sc.parent_id]
                if parent_sc.scope_type == "class":
                    if (root == "self" and not sc.is_classmethod) or (
                        root == "cls" and sc.is_classmethod
                    ):
                        return parent_sc.qualname or parent_sc.name
                return None
            if root in sc.bindings:
                return None
        return None

    def is_class_binding_unambiguous(self, cls_qual: str) -> bool:
        """Return True iff ``cls_qual`` and every enclosing class bind unambiguously to one class def."""
        parts = cls_qual.split(".")
        top = parts[0]
        if top in self.mutated_globals:
            return False
        top_recs = self.module_scope().bindings.get(top, ())
        if len(top_recs) != 1 or top_recs[0].kind is not BindingKind.CLASS:
            return False
        for i in range(1, len(parts)):
            parent_qual = ".".join(parts[:i])
            if (parent_qual, parts[i]) in self.mutated_class_attr_locs:
                return False
            parent_sid = self.class_scope_ids.get(parent_qual)
            if parent_sid is None:
                return False
            sub_recs = self.scopes[parent_sid].bindings.get(parts[i], ())
            if len(sub_recs) != 1 or sub_recs[0].kind is not BindingKind.CLASS:
                return False
        return True

    def _unambiguous_class_method(self, base_type: str, attr: str) -> int | None:
        mid = self.class_methods.get((base_type, attr))
        if mid is None:
            return None
        if not self.is_class_binding_unambiguous(base_type):
            return None
        if (base_type, attr) in self.mutated_class_attr_locs:
            return None
        cls_sid = self.class_scope_ids.get(base_type)
        if cls_sid is not None:
            recs = self.scopes[cls_sid].bindings.get(attr, ())
            if len(recs) != 1 or recs[0].kind is not BindingKind.DEF:
                return None
        return mid

    def resolve_call(self, func_expr: ast.AST, scope_id: int) -> ResolvedRef:
        """Resolve a call expression ``func_expr`` (bare name or attribute chain)."""
        if isinstance(func_expr, ast.Name):
            return self.resolve_name(func_expr.id, scope_id)

        if isinstance(func_expr, ast.Attribute) and isinstance(func_expr.value, ast.Constant):
            if isinstance(func_expr.value.value, str):
                return ResolvedRef(canonical=f"str.{func_expr.attr}", kind="method")
            if isinstance(func_expr.value.value, bytes):
                return ResolvedRef(canonical=f"bytes.{func_expr.attr}", kind="method")

        chain = extract_attr_chain(func_expr)
        if chain is None:
            return ResolvedRef(canonical=None, kind="unknown")

        root, *attrs = chain
        root_ref = self.resolve_name(root, scope_id)
        if root_ref.kind == "import" and root_ref.canonical is not None:
            full = ".".join([root_ref.canonical, *attrs])
            if root_ref.canonical == "builtins":
                return ResolvedRef(canonical=full, kind="builtin")
            return ResolvedRef(canonical=full, kind="import")
        if root_ref.kind == "builtin" and root_ref.canonical is not None:
            return ResolvedRef(
                canonical=".".join([root_ref.canonical, *attrs]),
                kind="method",
            )
        if root_ref.kind in ("param", "local", "global"):
            if root_ref.kind == "global" and len(attrs) == 1 and root in self.class_scope_ids:
                mid = self._unambiguous_class_method(root, attrs[0])
                if mid is not None:
                    return ResolvedRef(
                        canonical=f"{self.module_name}.{root}.{attrs[0]}",
                        kind="local_func",
                        local_func_node_id=mid,
                    )
            recv_type = self._lookup_receiver_type(root, root_ref, scope_id)
            if recv_type is not None:
                base_type = _normalize_receiver_type(recv_type, self, scope_id)
                if len(attrs) == 1:
                    mid = self._unambiguous_class_method(base_type, attrs[0])
                    if mid is not None:
                        return ResolvedRef(
                            canonical=f"{self.module_name}.{base_type}.{attrs[0]}",
                            kind="local_func",
                            local_func_node_id=mid,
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
    is_package: bool = False,
) -> ModuleScope:
    """Build a :class:`ModuleScope` via ``symtable`` plus exhaustive AST binding capture."""
    sym_root = symtable.symtable(source, filename, "exec")
    sym_map = _index_symtable(sym_root)

    builder = _ScopeBuilder(
        filename=filename,
        module_name=module_name,
        sym_map=sym_map,
        is_package=is_package,
    )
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


def extract_attr_chain(node: ast.AST) -> list[str] | None:
    """Return dotted attribute chain parts ``[root, a, b]`` or ``None`` if dynamic."""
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
        base_chain = extract_attr_chain(node.value)
        if base_chain is not None:
            full = ".".join(base_chain)
            if full in ("Annotated", "typing.Annotated", "typing_extensions.Annotated"):
                if isinstance(node.slice, ast.Tuple) and node.slice.elts:
                    return _annotation_base_str(node.slice.elts[0])
            if full in ("Optional", "typing.Optional", "Union", "typing.Union"):
                return None
        return _annotation_base_str(node.value)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
        return None
    chain = extract_attr_chain(node)
    return ".".join(chain) if chain is not None else None


def _normalize_receiver_type(raw_type: str, mod_scope: ModuleScope, scope_id: int) -> str:
    parts = raw_type.split(".")
    root_ref = mod_scope.resolve_name(parts[0], scope_id)
    if root_ref.kind == "import" and root_ref.canonical is not None:
        return ".".join([root_ref.canonical, *parts[1:]])
    if raw_type in ("List", "typing.List"):
        return "list"
    if raw_type in ("Dict", "typing.Dict"):
        return "dict"
    if raw_type in ("Set", "typing.Set"):
        return "set"
    if raw_type in ("FrozenSet", "typing.FrozenSet"):
        return "frozenset"
    if raw_type in ("Tuple", "typing.Tuple"):
        return "tuple"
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


def _lock_ctor_kind(node: ast.AST, import_aliases: Mapping[str, str]) -> str | None:
    """Return ``"lock"`` or ``"rlock"`` only for mutually exclusive threading mutexes."""
    if not isinstance(node, ast.Call):
        return None
    chain = extract_attr_chain(node.func)
    if chain is None:
        return None
    root = chain[0]
    resolved_root = import_aliases.get(root, root)
    full = ".".join([resolved_root, *chain[1:]])
    if full == "threading.Lock":
        return "lock"
    if full == "threading.RLock":
        return "rlock"
    return None


def _resolve_import_from_module(
    module_name: str,
    level: int,
    rel_module: str | None,
    is_package: bool = False,
) -> str | None:
    """Resolve the target module path of a ``from ... import ...`` statement."""
    if level == 0:
        return rel_module
    parts = module_name.split(".") if module_name and module_name != "__main__" else []
    drop = level - 1 if is_package else level
    if len(parts) >= drop:
        base_parts = parts[: len(parts) - drop]
        if rel_module:
            base_parts.extend(rel_module.split("."))
        joined = ".".join(p for p in base_parts if p)
        return joined or None
    dots = "." * level
    return f"{dots}{rel_module}" if rel_module else dots


def _resolve_relative_import(
    module_name: str,
    level: int,
    rel_module: str | None,
    alias_name: str,
    is_package: bool = False,
) -> str:
    if level == 0:
        return f"{rel_module}.{alias_name}" if rel_module else alias_name
    parts = module_name.split(".") if module_name and module_name != "__main__" else []
    drop = level - 1 if is_package else level
    if len(parts) >= drop:
        base_parts = parts[: len(parts) - drop]
        if rel_module:
            base_parts.extend(rel_module.split("."))
        base_parts.append(alias_name)
        return ".".join(p for p in base_parts if p)
    dots = "." * level
    if rel_module:
        return f"{dots}{rel_module}.{alias_name}"
    return f"{dots}{alias_name}"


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


def _fn_descriptor_flags(
    fn: ast.FunctionDef | ast.AsyncFunctionDef, parent_scope: _MutableScope, mod_scope: _MutableScope
) -> tuple[bool, bool]:
    is_static = False
    is_cls = False
    if parent_scope.scope_type != "class":
        return (False, False)
    for dec in fn.decorator_list:
        chain = extract_attr_chain(dec)
        if chain is None:
            continue
        joined = ".".join(chain)
        if joined in ("staticmethod", "builtins.staticmethod"):
            if "staticmethod" not in parent_scope.bindings and "staticmethod" not in mod_scope.bindings:
                is_static = True
        elif joined in ("classmethod", "builtins.classmethod"):
            if "classmethod" not in parent_scope.bindings and "classmethod" not in mod_scope.bindings:
                is_cls = True
    return (is_static, is_cls)


class _MutableScope:
    def __init__(
        self,
        name: str,
        scope_type: str,
        node_id: int,
        parent_id: int | None,
        *,
        qualname: str = "",
        is_staticmethod: bool = False,
        is_classmethod: bool = False,
    ) -> None:
        self.name = name
        self.scope_type = scope_type
        self.node_id = node_id
        self.parent_id = parent_id
        self.qualname = qualname or name
        self.is_staticmethod = is_staticmethod
        self.is_classmethod = is_classmethod
        self.bindings: dict[str, list[BindingRecord]] = {}
        self.globals_declared: set[str] = set()
        self.nonlocals_declared: set[str] = set()
        self.free_vars: set[str] = set()
        self.import_aliases: dict[str, str] = {}
        self.star_imports: list[SourceLocation] = []
        self.star_import_records: list[StarImportRecord] = []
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

    def update_var_type(self, name: str, inferred: str | None) -> None:
        """Record an inferred type or mark ``name`` ambiguous if conflicting/unknown."""
        existing = self.var_types.get(name)
        if existing == _AMBIGUOUS_TYPE:
            return
        if existing is None and name in self.param_types:
            existing = self.param_types[name]
        if inferred is None:
            if existing is not None or name in self.bindings:
                self.var_types[name] = _AMBIGUOUS_TYPE
            return
        if existing is None or existing == inferred:
            self.var_types[name] = inferred
        else:
            self.var_types[name] = _AMBIGUOUS_TYPE

    def freeze(self) -> ScopeInfo:
        return ScopeInfo(
            name=self.name,
            scope_type=self.scope_type,
            node_id=self.node_id,
            parent_id=self.parent_id,
            bindings=MappingProxyType({k: tuple(v) for k, v in self.bindings.items()}),
            globals_declared=frozenset(self.globals_declared),
            nonlocals_declared=frozenset(self.nonlocals_declared),
            free_vars=frozenset(self.free_vars),
            import_aliases=MappingProxyType(dict(self.import_aliases)),
            star_imports=tuple(self.star_imports),
            local_funcs=MappingProxyType(dict(self.local_funcs)),
            param_types=MappingProxyType(dict(self.param_types)),
            var_types=MappingProxyType(dict(self.var_types)),
            is_staticmethod=self.is_staticmethod,
            is_classmethod=self.is_classmethod,
            qualname=self.qualname,
            star_import_records=tuple(self.star_import_records),
        )


class _ScopeBuilder:
    def __init__(
        self,
        *,
        filename: str,
        module_name: str,
        sym_map: dict[tuple[str, int], symtable.SymbolTable],
        is_package: bool = False,
    ) -> None:
        self.filename = filename
        self.module_name = module_name
        self.sym_map = sym_map
        self.is_package = is_package
        self.scopes: dict[int, _MutableScope] = {}
        self._mod_scope: _MutableScope | None = None
        self.module_const_candidates: dict[str, bool] = {}
        self.global_written_anywhere: set[str] = set()
        self.class_bases: dict[str, tuple[str, ...]] = {}
        self.class_methods: dict[tuple[str, str], int] = {}
        self.class_scope_ids: dict[str, int] = {}
        self.lock_globals: set[str] = set()
        self.reentrant_lock_globals: set[str] = set()
        self.reentrant_self_attrs: dict[str, set[str]] = {}
        self._non_reentrant_self_attrs: dict[str, set[str]] = {}
        self._attr_mutation_candidates: list[tuple[tuple[str, ...], str, int, SourceLocation]] = []
        self._builtin_ctor_deps: dict[tuple[int, str], set[str]] = {}

    def _record_attr_mutations(self, target: ast.AST, scope: _MutableScope) -> None:
        if isinstance(target, ast.Attribute):
            chain = extract_attr_chain(target)
            if chain is not None and len(chain) >= 2:
                self._attr_mutation_candidates.append(
                    (tuple(chain[:-1]), chain[-1], scope.node_id, self._loc(target))
                )
        elif isinstance(target, (ast.Tuple, ast.List)):
            for elt in target.elts:
                self._record_attr_mutations(elt, scope)
        elif isinstance(target, ast.Starred):
            self._record_attr_mutations(target.value, scope)

    def _loc(self, node: ast.AST) -> SourceLocation:
        return SourceLocation.from_node(self.filename, node)

    def _walrus_target_scope(self, scope: _MutableScope) -> _MutableScope:
        cur = scope
        while cur.scope_type == "comprehension" and cur.parent_id is not None:
            cur = self.scopes[cur.parent_id]
        return cur

    def _invalidate_nonlocal_type(self, name: str, scope: _MutableScope) -> None:
        pid = scope.parent_id
        while pid is not None:
            psc = self.scopes[pid]
            if psc.scope_type == "module":
                break
            if psc.scope_type != "class" and name in psc.bindings:
                psc.var_types[name] = _AMBIGUOUS_TYPE
                break
            pid = psc.parent_id

    def _resolves_to_global(self, name: str, scope: _MutableScope) -> bool:
        """Return True iff binding ``name`` in non-module ``scope`` writes to module global scope."""
        cur: _MutableScope | None = scope
        while cur is not None and cur.scope_type != "module":
            if name in cur.globals_declared:
                return True
            if name in cur.nonlocals_declared:
                pid = cur.parent_id
                cur = self.scopes[pid] if pid is not None else None
                while cur is not None and cur.scope_type == "class":
                    pid = cur.parent_id
                    cur = self.scopes[pid] if pid is not None else None
                continue
            return False
        return False

    def _bind_name(
        self,
        name: str,
        kind: BindingKind,
        node: ast.AST,
        scope: _MutableScope,
        *,
        import_target: str | None = None,
        is_const_value: bool = False,
        bare_target: bool = True,
        inferred_type: str | None = None,
        value_node: ast.AST | None = None,
        unconditional_module: bool = False,
    ) -> None:
        """Single symmetric binding path enforcing global/nonlocal/const/type/lock guards."""
        assert self._mod_scope is not None
        rec = BindingRecord(name=name, kind=kind, location=self._loc(node), import_target=import_target)

        if scope.scope_type != "module" and self._resolves_to_global(name, scope):
            self.global_written_anywhere.add(name)
            self.module_const_candidates[name] = False
            self._mod_scope.add_binding(rec)
            self._mod_scope.update_var_type(name, None)
            self.lock_globals.discard(name)
            self.reentrant_lock_globals.discard(name)
            return

        if name in scope.nonlocals_declared:
            self._invalidate_nonlocal_type(name, scope)
            return

        scope.add_binding(rec)
        if scope.scope_type == "module":
            prev = self.module_const_candidates.get(name)
            if (
                unconditional_module
                and prev is None
                and is_const_value
                and bare_target
                and kind in (BindingKind.ASSIGN, BindingKind.ANN_ASSIGN)
            ):
                self.module_const_candidates[name] = True
            else:
                self.module_const_candidates[name] = False
            if bare_target and value_node is not None and kind in (BindingKind.ASSIGN, BindingKind.ANN_ASSIGN):
                lk = _lock_ctor_kind(value_node, scope.import_aliases)
                if lk == "lock":
                    self.lock_globals.add(name)
                    self.reentrant_lock_globals.discard(name)
                elif lk == "rlock":
                    self.lock_globals.add(name)
                    self.reentrant_lock_globals.add(name)
                else:
                    self.lock_globals.discard(name)
                    self.reentrant_lock_globals.discard(name)
            elif kind is BindingKind.ANN_ASSIGN and value_node is None:
                pass
            else:
                self.lock_globals.discard(name)
                self.reentrant_lock_globals.discard(name)

        if bare_target and kind in (BindingKind.ASSIGN, BindingKind.ANN_ASSIGN, BindingKind.WALRUS):
            scope.update_var_type(name, inferred_type)
        elif kind is not BindingKind.PARAM:
            scope.update_var_type(name, None)

    def _record_target_bindings(
        self,
        target: ast.AST,
        kind: BindingKind,
        scope: _MutableScope,
        *,
        is_const_value: bool = False,
        value_node: ast.AST | None = None,
        ann_type: str | None = None,
        unconditional_module: bool = False,
    ) -> None:
        bare = isinstance(target, ast.Name)
        inferred = ann_type
        ctor_deps: frozenset[str] = frozenset()
        if bare and inferred is None and value_node is not None:
            inferred = _infer_literal_or_ctor_type(value_node, scope, self.scopes)
            if inferred is not None:
                if (
                    isinstance(value_node, ast.Call)
                    and isinstance(value_node.func, ast.Name)
                    and value_node.func.id == inferred
                ):
                    ctor_deps = frozenset({inferred})
                elif isinstance(value_node, ast.Name):
                    prev_deps = self._builtin_ctor_deps.get((scope.node_id, value_node.id))
                    if prev_deps:
                        ctor_deps = frozenset(prev_deps)
                elif (
                    isinstance(value_node, ast.Subscript)
                    and isinstance(value_node.slice, ast.Slice)
                    and isinstance(value_node.value, ast.Name)
                ):
                    prev_deps = self._builtin_ctor_deps.get((scope.node_id, value_node.value.id))
                    if prev_deps:
                        ctor_deps = frozenset(prev_deps)
        for name, node in collect_target_names(target):
            if bare and ctor_deps:
                self._builtin_ctor_deps.setdefault((scope.node_id, name), set()).update(ctor_deps)
            self._bind_name(
                name,
                kind,
                node,
                scope,
                is_const_value=is_const_value,
                bare_target=bare,
                inferred_type=inferred if bare else None,
                value_node=value_node if bare else None,
                unconditional_module=unconditional_module,
            )

    def _track_self_lock_attr(
        self, target: ast.AST, value_node: ast.AST | None, enclosing_class: str | None
    ) -> None:
        if enclosing_class is None or self._mod_scope is None:
            return
        if (
            isinstance(target, ast.Attribute)
            and isinstance(target.value, ast.Name)
            and target.value.id == "self"
            and value_node is not None
        ):
            lk = _lock_ctor_kind(value_node, self._mod_scope.import_aliases)
            if lk == "rlock":
                if target.attr not in self._non_reentrant_self_attrs.get(enclosing_class, ()):
                    self.reentrant_self_attrs.setdefault(enclosing_class, set()).add(target.attr)
            else:
                self._non_reentrant_self_attrs.setdefault(enclosing_class, set()).add(target.attr)
                if enclosing_class in self.reentrant_self_attrs:
                    self.reentrant_self_attrs[enclosing_class].discard(target.attr)

    def visit_module(self, tree: ast.Module) -> None:
        mod_scope = _MutableScope(self.module_name, "module", id(tree), None)
        self._mod_scope = mod_scope
        self.scopes[id(tree)] = mod_scope
        for stmt in tree.body:
            self._visit_stmt(
                stmt,
                mod_scope,
                enclosing_class=None,
                in_method_of=None,
                unconditional_module=True,
            )

    def _visit_stmt(
        self,
        stmt: ast.AST,
        scope: _MutableScope,
        *,
        enclosing_class: str | None,
        in_method_of: str | None,
        unconditional_module: bool = False,
    ) -> None:
        if isinstance(stmt, ast.Import):
            for alias in stmt.names:
                local_name = alias.asname or alias.name.split(".", 1)[0]
                target = alias.name if alias.asname else alias.name.split(".", 1)[0]
                self._bind_name(local_name, BindingKind.IMPORT, stmt, scope, import_target=target)
            return

        if isinstance(stmt, ast.ImportFrom):
            for alias in stmt.names:
                if alias.name == "*":
                    loc = self._loc(stmt)
                    scope.star_imports.append(loc)
                    resolved_mod = _resolve_import_from_module(
                        self.module_name, stmt.level, stmt.module, is_package=self.is_package
                    )
                    scope.star_import_records.append(
                        StarImportRecord(module=resolved_mod, location=loc)
                    )
                    continue
                local_name = alias.asname or alias.name
                full = _resolve_relative_import(
                    self.module_name,
                    stmt.level,
                    stmt.module,
                    alias.name,
                    is_package=self.is_package,
                )
                self._bind_name(local_name, BindingKind.IMPORT_FROM, stmt, scope, import_target=full)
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
                self._track_self_lock_attr(tgt, stmt.value, in_method_of)
                self._record_attr_mutations(tgt, scope)
                self._record_target_bindings(
                    tgt,
                    BindingKind.ASSIGN,
                    scope,
                    is_const_value=is_const,
                    value_node=stmt.value,
                    unconditional_module=unconditional_module,
                )
            return

        if isinstance(stmt, ast.AugAssign):
            self._scan_expr_bindings(stmt.value, scope)
            self._scan_target_subexprs(stmt.target, scope)
            self._record_attr_mutations(stmt.target, scope)
            self._record_target_bindings(stmt.target, BindingKind.AUG_ASSIGN, scope)
            return

        if isinstance(stmt, ast.AnnAssign):
            if stmt.annotation is not None:
                self._scan_expr_bindings(stmt.annotation, scope)
            if stmt.value is not None:
                self._scan_expr_bindings(stmt.value, scope)
            self._scan_target_subexprs(stmt.target, scope)
            self._track_self_lock_attr(stmt.target, stmt.value, in_method_of)
            if stmt.value is not None:
                self._record_attr_mutations(stmt.target, scope)
            ann_type = _annotation_base_str(stmt.annotation) if isinstance(stmt.target, ast.Name) else None
            if stmt.value is not None or isinstance(stmt.target, ast.Name):
                is_const = stmt.value is not None and _is_immutable_constant_expr(stmt.value)
                self._record_target_bindings(
                    stmt.target,
                    BindingKind.ANN_ASSIGN,
                    scope,
                    is_const_value=is_const,
                    value_node=stmt.value,
                    ann_type=ann_type,
                    unconditional_module=unconditional_module,
                )
            return

        if isinstance(stmt, ast.Delete):
            for tgt in stmt.targets:
                self._scan_target_subexprs(tgt, scope)
                self._record_attr_mutations(tgt, scope)
                self._record_target_bindings(tgt, BindingKind.DELETE, scope)
            return

        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for dec in stmt.decorator_list:
                self._scan_expr_bindings(dec, scope)
            for default in (*stmt.args.defaults, *(d for d in stmt.args.kw_defaults if d is not None)):
                self._scan_expr_bindings(default, scope)
            self._bind_name(stmt.name, BindingKind.DEF, stmt, scope)
            if scope.scope_type == "module" or (
                stmt.name not in scope.globals_declared
                and stmt.name not in scope.nonlocals_declared
            ):
                scope.local_funcs[stmt.name] = id(stmt)
            if enclosing_class is not None:
                self.class_methods[(enclosing_class, stmt.name)] = id(stmt)
            self._visit_function(stmt, scope, owner_class=enclosing_class)
            return

        if isinstance(stmt, ast.ClassDef):
            self._visit_class(stmt, scope, enclosing_class=enclosing_class)
            return

        self._visit_compound_or_simple(stmt, scope, enclosing_class=enclosing_class, in_method_of=in_method_of)

    def _visit_class(
        self, stmt: ast.ClassDef, scope: _MutableScope, *, enclosing_class: str | None
    ) -> None:
        for dec in stmt.decorator_list:
            self._scan_expr_bindings(dec, scope)
        for base in stmt.bases:
            self._scan_expr_bindings(base, scope)
        for kw in stmt.keywords:
            self._scan_expr_bindings(kw.value, scope)
        self._bind_name(stmt.name, BindingKind.CLASS, stmt, scope)
        cls_qual = f"{enclosing_class}.{stmt.name}" if enclosing_class else stmt.name
        self.class_bases[cls_qual] = tuple(
            b for base in stmt.bases if (b := _annotation_base_str(base)) is not None
        )
        parent_id = scope.node_id
        # PEP 695 class type parameters reside in an annotation scope enclosing the class body
        # that IS visible to methods inside the class.
        type_params = getattr(stmt, "type_params", ())
        if type_params:
            tp_id = -id(stmt)
            tp_scope = _MutableScope(f"{cls_qual}[type_params]", "type_params", tp_id, parent_id)
            self.scopes[tp_id] = tp_scope
            self._add_type_params(stmt, tp_scope)
            parent_id = tp_id
        cls_scope = _MutableScope(stmt.name, "class", id(stmt), parent_id, qualname=cls_qual)
        self.scopes[id(stmt)] = cls_scope
        self.class_scope_ids[cls_qual] = id(stmt)
        for body_stmt in stmt.body:
            self._visit_stmt(body_stmt, cls_scope, enclosing_class=cls_qual, in_method_of=None)

    def _visit_compound_or_simple(
        self,
        stmt: ast.AST,
        scope: _MutableScope,
        *,
        enclosing_class: str | None,
        in_method_of: str | None,
    ) -> None:
        if isinstance(stmt, (ast.For, ast.AsyncFor)):
            self._scan_expr_bindings(stmt.iter, scope)
            self._scan_target_subexprs(stmt.target, scope)
            self._record_attr_mutations(stmt.target, scope)
            self._record_target_bindings(stmt.target, BindingKind.FOR_TARGET, scope)
            for s in (*stmt.body, *stmt.orelse):
                self._visit_stmt(s, scope, enclosing_class=enclosing_class, in_method_of=in_method_of)
            return
        if isinstance(stmt, (ast.While, ast.If)):
            self._scan_expr_bindings(stmt.test, scope)
            for s in (*stmt.body, *stmt.orelse):
                self._visit_stmt(s, scope, enclosing_class=enclosing_class, in_method_of=in_method_of)
            return
        if isinstance(stmt, (ast.With, ast.AsyncWith)):
            for item in stmt.items:
                self._scan_expr_bindings(item.context_expr, scope)
                if item.optional_vars is not None:
                    self._scan_target_subexprs(item.optional_vars, scope)
                    self._record_attr_mutations(item.optional_vars, scope)
                    self._record_target_bindings(item.optional_vars, BindingKind.WITH_TARGET, scope)
            for s in stmt.body:
                self._visit_stmt(s, scope, enclosing_class=enclosing_class, in_method_of=in_method_of)
            return
        if isinstance(stmt, ast.Try) or (hasattr(ast, "TryStar") and isinstance(stmt, ast.TryStar)):
            for s in stmt.body:
                self._visit_stmt(s, scope, enclosing_class=enclosing_class, in_method_of=in_method_of)
            for handler in stmt.handlers:
                if handler.type is not None:
                    self._scan_expr_bindings(handler.type, scope)
                if handler.name is not None:
                    self._bind_name(handler.name, BindingKind.EXCEPT_NAME, handler, scope)
                for s in handler.body:
                    self._visit_stmt(s, scope, enclosing_class=enclosing_class, in_method_of=in_method_of)
            for s in (*stmt.orelse, *stmt.finalbody):
                self._visit_stmt(s, scope, enclosing_class=enclosing_class, in_method_of=in_method_of)
            return
        if isinstance(stmt, ast.Match):
            self._scan_expr_bindings(stmt.subject, scope)
            for case in stmt.cases:
                for name, pnode in collect_pattern_names(case.pattern):
                    self._bind_name(name, BindingKind.MATCH_PATTERN, pnode, scope)
                if case.guard is not None:
                    self._scan_expr_bindings(case.guard, scope)
                for s in case.body:
                    self._visit_stmt(s, scope, enclosing_class=enclosing_class, in_method_of=in_method_of)
            return
        if _TYPE_ALIAS_NODE is not None and isinstance(stmt, _TYPE_ALIAS_NODE):
            self._bind_name(stmt.name.id, BindingKind.TYPE_PARAM, stmt, scope)
            return
        for child in ast.iter_child_nodes(stmt):
            if isinstance(child, ast.expr):
                self._scan_expr_bindings(child, scope)

    def _visit_function(
        self,
        fn: ast.FunctionDef | ast.AsyncFunctionDef,
        parent_scope: _MutableScope,
        *,
        owner_class: str | None,
    ) -> None:
        assert self._mod_scope is not None
        is_static, is_cls = _fn_descriptor_flags(fn, parent_scope, self._mod_scope)
        fn_scope = _MutableScope(
            fn.name,
            "function",
            id(fn),
            parent_scope.node_id,
            is_staticmethod=is_static,
            is_classmethod=is_cls,
        )
        self.scopes[id(fn)] = fn_scope
        self._add_type_params(fn, fn_scope)
        st = self.sym_map.get((fn.name, fn.lineno))
        if st is not None and isinstance(st, symtable.Function):
            fn_scope.free_vars.update(st.get_frees())

        all_args: list[ast.arg] = [*fn.args.posonlyargs, *fn.args.args, *fn.args.kwonlyargs]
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

        method_owner = owner_class if (owner_class is not None and not is_static and not is_cls) else None
        for s in fn.body:
            self._visit_stmt(s, fn_scope, enclosing_class=None, in_method_of=method_owner)

    def _add_type_params(self, node: ast.AST, scope: _MutableScope) -> None:
        for tp in getattr(node, "type_params", ()):
            name = getattr(tp, "name", None)
            if isinstance(name, str):
                scope.add_binding(
                    BindingRecord(name=name, kind=BindingKind.TYPE_PARAM, location=self._loc(tp))
                )

    def _scan_target_subexprs(self, target: ast.AST, scope: _MutableScope) -> None:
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
        """Capture walrus (``:=``), comprehension, and lambda child lexical scopes."""
        if isinstance(expr, ast.NamedExpr):
            self._scan_expr_bindings(expr.value, scope)
            target_scope = self._walrus_target_scope(scope)
            self._record_target_bindings(
                expr.target, BindingKind.WALRUS, target_scope, value_node=expr.value
            )
            return
        if isinstance(expr, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            comp_scope = _MutableScope("<comp>", "comprehension", id(expr), scope.node_id)
            self.scopes[id(expr)] = comp_scope
            for gi, gen in enumerate(expr.generators):
                # First generator iterable evaluates in the enclosing scope.
                self._scan_expr_bindings(gen.iter, scope if gi == 0 else comp_scope)
                self._scan_target_subexprs(gen.target, comp_scope)
                self._record_attr_mutations(gen.target, comp_scope)
                for name, tnode in collect_target_names(gen.target):
                    comp_scope.add_binding(
                        BindingRecord(name=name, kind=BindingKind.COMP_TARGET, location=self._loc(tnode))
                    )
                for cond in gen.ifs:
                    self._scan_expr_bindings(cond, comp_scope)
            if isinstance(expr, ast.DictComp):
                self._scan_expr_bindings(expr.key, comp_scope)
                self._scan_expr_bindings(expr.value, comp_scope)
            else:
                self._scan_expr_bindings(expr.elt, comp_scope)
            return
        if isinstance(expr, ast.Lambda):
            for default in (*expr.args.defaults, *(d for d in expr.args.kw_defaults if d is not None)):
                self._scan_expr_bindings(default, scope)
            lam_scope = _MutableScope("<lambda>", "lambda", id(expr), scope.node_id)
            self.scopes[id(expr)] = lam_scope
            lam_args = [*expr.args.posonlyargs, *expr.args.args, *expr.args.kwonlyargs]
            if expr.args.vararg is not None:
                lam_args.append(expr.args.vararg)
            if expr.args.kwarg is not None:
                lam_args.append(expr.args.kwarg)
            for arg in lam_args:
                lam_scope.add_binding(
                    BindingRecord(name=arg.arg, kind=BindingKind.PARAM, location=self._loc(arg))
                )
            self._scan_expr_bindings(expr.body, lam_scope)
            return
        for child in ast.iter_child_nodes(expr):
            self._scan_expr_bindings(child, scope)

    def _resolve_owner_class_qual(
        self,
        owner_parts: tuple[str, ...],
        scope_id: int,
        mod_scope: ModuleScope,
    ) -> str | None:
        root = owner_parts[0]
        bind_sid = mod_scope.resolve_binding_scope(root, scope_id)
        if bind_sid is None:
            return None
        if bind_sid == mod_scope.module_scope_id:
            cand = ".".join(owner_parts)
        else:
            bind_sc = mod_scope.scopes[bind_sid]
            if bind_sc.scope_type != "class" or not bind_sc.qualname:
                return None
            cand = f"{bind_sc.qualname}.{'.'.join(owner_parts)}"
        return cand if cand in self.class_scope_ids else None

    def finalize(self, tree: ast.Module) -> ModuleScope:
        for (sid, var_name), ctor_names in self._builtin_ctor_deps.items():
            sc = self.scopes[sid]
            if var_name in sc.var_types and any(
                _is_builtin_shadowed_in_scopes(cname, sc, self.scopes) for cname in ctor_names
            ):
                sc.var_types[var_name] = _AMBIGUOUS_TYPE
        frozen = MappingProxyType({sid: sc.freeze() for sid, sc in self.scopes.items()})
        immut = frozenset(
            name
            for name, ok in self.module_const_candidates.items()
            if ok and name not in self.global_written_anywhere
        )
        mod_scope = ModuleScope(
            filename=self.filename,
            module_name=self.module_name,
            module_scope_id=id(tree),
            scopes=frozen,
            immutable_constants=immut,
            class_bases=MappingProxyType(dict(self.class_bases)),
            class_methods=MappingProxyType(dict(self.class_methods)),
            class_scope_ids=MappingProxyType(dict(self.class_scope_ids)),
            lock_globals=frozenset(self.lock_globals),
            reentrant_lock_globals=frozenset(self.reentrant_lock_globals),
            reentrant_self_attrs=MappingProxyType(
                {cls: frozenset(attrs) for cls, attrs in self.reentrant_self_attrs.items()}
            ),
            mutated_globals=frozenset(self.global_written_anywhere),
        )
        mutated_class_attrs: dict[tuple[str, str], SourceLocation] = {}
        for owner_parts, attr, sid, loc in self._attr_mutation_candidates:
            cls_qual = self._resolve_owner_class_qual(owner_parts, sid, mod_scope)
            if cls_qual is not None:
                mutated_class_attrs.setdefault((cls_qual, attr), loc)
        if not mutated_class_attrs:
            return mod_scope
        return ModuleScope(
            filename=mod_scope.filename,
            module_name=mod_scope.module_name,
            module_scope_id=mod_scope.module_scope_id,
            scopes=mod_scope.scopes,
            immutable_constants=mod_scope.immutable_constants,
            class_bases=mod_scope.class_bases,
            class_methods=mod_scope.class_methods,
            class_scope_ids=mod_scope.class_scope_ids,
            lock_globals=mod_scope.lock_globals,
            reentrant_lock_globals=mod_scope.reentrant_lock_globals,
            reentrant_self_attrs=mod_scope.reentrant_self_attrs,
            mutated_globals=mod_scope.mutated_globals,
            mutated_class_attr_locs=MappingProxyType(mutated_class_attrs),
        )


def _annotation_elem_base_str(node: ast.AST | None) -> str | None:
    if isinstance(node, ast.Subscript):
        base_chain = extract_attr_chain(node.value)
        if base_chain is not None and ".".join(base_chain) in (
            "Annotated",
            "typing.Annotated",
            "typing_extensions.Annotated",
        ):
            if isinstance(node.slice, ast.Tuple) and node.slice.elts:
                return _annotation_elem_base_str(node.slice.elts[0])
        base = _annotation_base_str(node.value)
        if base in (
            "list",
            "List",
            "typing.List",
            "Sequence",
            "collections.abc.Sequence",
            "set",
            "Set",
            "typing.Set",
            "frozenset",
            "FrozenSet",
            "typing.FrozenSet",
        ):
            return _annotation_base_str(node.slice)
        if (
            base in ("tuple", "Tuple", "typing.Tuple")
            and isinstance(node.slice, ast.Tuple)
            and len(node.slice.elts) == 2
            and isinstance(node.slice.elts[1], ast.Constant)
            and node.slice.elts[1].value is Ellipsis
        ):
            return _annotation_base_str(node.slice.elts[0])
        if (
            base in ("dict", "Dict", "typing.Dict", "Mapping", "collections.abc.Mapping")
            and isinstance(node.slice, ast.Tuple)
            and len(node.slice.elts) >= 2
        ):
            return _annotation_base_str(node.slice.elts[1])
    return None


def _is_builtin_shadowed_in_scopes(
    name: str,
    scope: _MutableScope,
    scopes: Mapping[int, _MutableScope],
) -> bool:
    if name not in SHADOWABLE_BUILTINS:
        return False
    cur: _MutableScope | None = scope
    while cur is not None:
        if cur.scope_type == "class" and cur.node_id != scope.node_id:
            cur = scopes[cur.parent_id] if cur.parent_id is not None else None
            continue
        for rec in cur.bindings.get(name, ()):
            if rec.kind is BindingKind.IMPORT_FROM and rec.import_target == f"builtins.{name}":
                continue
            return True
        cur = scopes[cur.parent_id] if cur.parent_id is not None else None
    return False


def _infer_literal_or_ctor_type(
    node: ast.AST,
    scope: _MutableScope,
    scopes: Mapping[int, _MutableScope],
) -> str | None:
    if isinstance(node, (ast.List, ast.ListComp)):
        return "list"
    if isinstance(node, (ast.Dict, ast.DictComp)):
        return "dict"
    if isinstance(node, (ast.Set, ast.SetComp)):
        return "set"
    if isinstance(node, ast.Tuple):
        return "tuple"
    if isinstance(node, ast.Name):
        vt = scope.var_types.get(node.id)
        if vt == _AMBIGUOUS_TYPE:
            return None
        return vt or scope.param_types.get(node.id)
    if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name):
        if isinstance(node.slice, ast.Slice):
            vt = scope.var_types.get(node.value.id)
            return None if vt == _AMBIGUOUS_TYPE else (vt or scope.param_types.get(node.value.id))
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
        if isinstance(node.value, bytes):
            return "bytes"
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        if node.func.id in _BUILTIN_CTOR_TYPES and not _is_builtin_shadowed_in_scopes(
            node.func.id, scope, scopes
        ):
            return node.func.id
    return None
