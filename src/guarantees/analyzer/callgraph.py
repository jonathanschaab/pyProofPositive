"""Inter-procedural call graph construction and iterative Tarjan SCC ordering."""

from __future__ import annotations

import ast
from dataclasses import dataclass

from guarantees.analyzer.parser import ParsedFunction, ParsedModule
from guarantees.analyzer.results import SourceLocation
from guarantees.analyzer.scope import ModuleScope, ResolvedRef


@dataclass(frozen=True, slots=True)
class CallSite:
    """A single statically inspected call site inside a function body."""

    caller_key: str
    callee_key: str | None
    call_node: ast.Call
    location: SourceLocation
    is_awaited: bool
    resolved: ResolvedRef
    is_deferred: bool = False


class CallGraph:
    """Directed call graph over parsed workspace functions with bottom-up SCC ordering.

    ``edges`` holds calls executed eagerly or inside ``lambda`` bodies and
    generator expressions that are invoked, consumed, passed to a callee, or
    stored outside a bare local variable. Calls inside unactivated ``lambda``
    bodies and unconsumed generator expressions are recorded separately in
    ``deferred_edges`` so unused deferred closures/generators do not introduce
    spurious recursion edges.
    """

    def __init__(
        self,
        functions: dict[str, tuple[ParsedFunction, ParsedModule]],
        edges: dict[str, tuple[CallSite, ...]],
        *,
        deferred_edges: dict[str, tuple[CallSite, ...]] | None = None,
        canonical_collisions: dict[str, tuple[str, ...]] | None = None,
        canonical_to_key: dict[str, str] | None = None,
        rebound_canonicals: frozenset[str] = frozenset(),
    ) -> None:
        self.functions = functions
        self.edges = edges
        self.deferred_edges: dict[str, tuple[CallSite, ...]] = deferred_edges or {}
        self.canonical_collisions: dict[str, tuple[str, ...]] = canonical_collisions or {}
        self.canonical_to_key: dict[str, str] = canonical_to_key or {
            k: k for k in functions
        }
        self.rebound_canonicals: frozenset[str] = rebound_canonicals
        self._sccs: list[tuple[str, ...]] | None = None
        self._sccs_with_deferred: list[tuple[str, ...]] | None = None
        self._scc_index: dict[str, tuple[str, ...]] = {}

    @classmethod
    def build(cls, modules: tuple[ParsedModule, ...] | list[ParsedModule]) -> CallGraph:
        base_counts: dict[str, int] = {}
        rebound_set: set[str] = set()
        for mod in modules:
            for fn in mod.functions:
                base = fn.canonical_name
                base_counts[base] = base_counts.get(base, 0) + 1
                if fn.is_rebound_def:
                    rebound_set.add(base)

        functions: dict[str, tuple[ParsedFunction, ParsedModule]] = {}
        id_to_key: dict[int, str] = {}
        by_canonical: dict[str, list[str]] = {}
        for mod in modules:
            for fn in mod.functions:
                base = fn.canonical_name
                if (
                    fn.is_rebound_def
                    or fn.is_duplicate_def
                    or base_counts[base] > 1
                    or base in functions
                ):
                    key = f"{base}@{fn.filename}:{fn.location.line}:{id(fn.node)}"
                else:
                    key = base
                functions[key] = (fn, mod)
                id_to_key[id(fn.node)] = key
                by_canonical.setdefault(base, []).append(key)

        collisions = {c: tuple(ks) for c, ks in by_canonical.items() if len(ks) > 1}
        rebound_canonicals = frozenset(rebound_set)
        canonical_to_key = {
            c: ks[-1]
            for c, ks in by_canonical.items()
            if len(ks) == 1
            and c not in rebound_canonicals
            and not functions[ks[0]][0].is_duplicate_def
            and not functions[ks[0]][0].is_rebound_def
        }

        edges: dict[str, tuple[CallSite, ...]] = {}
        deferred_edges: dict[str, tuple[CallSite, ...]] = {}
        for key, (fn, mod) in functions.items():
            if mod.scope is None:
                edges[key] = ()
                deferred_edges[key] = ()
                continue
            eager_sites: list[CallSite] = []
            deferred_sites: list[CallSite] = []
            fn_scope = mod.scope.scopes.get(id(fn.node))
            non_local_names = (
                (fn_scope.globals_declared | fn_scope.nonlocals_declared)
                if fn_scope is not None
                else frozenset()
            )
            activated_ids = _find_activated_deferred_ids(
                fn.node.body,
                fn_scope_id=id(fn.node),
                mod_scope=mod.scope,
                non_local_names=non_local_names,
            )
            _collect_call_sites(
                body=fn.node.body,
                caller_key=key,
                scope_id=id(fn.node),
                mod=mod,
                functions=functions,
                id_to_key=id_to_key,
                canonical_to_key=canonical_to_key,
                rebound_canonicals=rebound_canonicals,
                canonical_collisions=collisions,
                awaited_call_ids=_find_awaited_call_ids(fn.node),
                activated_deferred_ids=activated_ids,
                eager_out=eager_sites,
                deferred_out=deferred_sites,
            )
            edges[key] = tuple(eager_sites)
            deferred_edges[key] = tuple(deferred_sites)
        return cls(
            functions=functions,
            edges=edges,
            deferred_edges=deferred_edges,
            canonical_collisions=collisions,
            canonical_to_key=canonical_to_key,
            rebound_canonicals=rebound_canonicals,
        )

    def key_for_function(self, fn: ParsedFunction) -> str:
        """Return the unique call-graph key for ``fn``."""
        direct = self.functions.get(fn.canonical_name)
        if direct is not None and direct[0].node is fn.node:
            return fn.canonical_name
        candidate = f"{fn.canonical_name}@{fn.filename}:{fn.location.line}:{id(fn.node)}"
        if candidate in self.functions:
            return candidate
        for k, (f_obj, _) in self.functions.items():
            if f_obj.node is fn.node:
                return k
        return fn.canonical_name

    def resolve_workspace_key(
        self,
        ref: ResolvedRef,
        mod: ParsedModule,
    ) -> str | None:
        """Resolve a :class:`ResolvedRef` to a unique call-graph key in ``self.functions``."""
        if ref.local_func_node_id is not None:
            local_fn = mod.functions_by_id.get(ref.local_func_node_id)
            if local_fn is not None:
                if local_fn.is_rebound_def or local_fn.is_duplicate_def:
                    return None
                key = self.key_for_function(local_fn)
                if key in self.functions:
                    return key
        if ref.canonical is not None:
            if (
                ref.canonical in self.rebound_canonicals
                or ref.canonical in self.canonical_collisions
            ):
                return None
            mapped = self.canonical_to_key.get(ref.canonical)
            if mapped is not None and mapped in self.functions:
                return mapped
        return None

    def call_sites(self, key: str, *, include_deferred: bool = False) -> tuple[CallSite, ...]:
        if include_deferred:
            return self.edges.get(key, ()) + self.deferred_edges.get(key, ())
        return self.edges.get(key, ())

    def deferred_call_sites(self, key: str) -> tuple[CallSite, ...]:
        """Return calls residing solely inside unactivated ``lambda`` or generator bodies."""
        return self.deferred_edges.get(key, ())

    def workspace_callees(self, key: str, *, include_deferred: bool = False) -> tuple[str, ...]:
        seen: list[str] = []
        for site in self.call_sites(key, include_deferred=include_deferred):
            if site.callee_key is not None and site.callee_key in self.functions:
                if site.callee_key not in seen:
                    seen.append(site.callee_key)
        return tuple(seen)

    def tarjan_scc(self, *, include_deferred: bool = False) -> list[tuple[str, ...]]:
        """Return strongly connected components in bottom-up order (callees before callers)."""
        if include_deferred:
            if self._sccs_with_deferred is not None:
                return self._sccs_with_deferred
        elif self._sccs is not None:
            return self._sccs

        index_counter = 0
        index: dict[str, int] = {}
        lowlink: dict[str, int] = {}
        tarjan_stack: list[str] = []
        on_stack: set[str] = set()
        result: list[tuple[str, ...]] = []

        for root in sorted(self.functions):
            if root in index:
                continue
            call_stack: list[tuple[str, tuple[str, ...], int]] = []
            index[root] = lowlink[root] = index_counter
            index_counter += 1
            tarjan_stack.append(root)
            on_stack.add(root)
            call_stack.append(
                (root, self.workspace_callees(root, include_deferred=include_deferred), 0)
            )

            while call_stack:
                node, nbrs, pos = call_stack[-1]
                if pos < len(nbrs):
                    call_stack[-1] = (node, nbrs, pos + 1)
                    nbr = nbrs[pos]
                    if nbr not in index:
                        index[nbr] = lowlink[nbr] = index_counter
                        index_counter += 1
                        tarjan_stack.append(nbr)
                        on_stack.add(nbr)
                        call_stack.append(
                            (
                                nbr,
                                self.workspace_callees(nbr, include_deferred=include_deferred),
                                0,
                            )
                        )
                    elif nbr in on_stack:
                        if index[nbr] < lowlink[node]:
                            lowlink[node] = index[nbr]
                else:
                    call_stack.pop()
                    if call_stack:
                        parent = call_stack[-1][0]
                        if lowlink[node] < lowlink[parent]:
                            lowlink[parent] = lowlink[node]
                    if lowlink[node] == index[node]:
                        comp: list[str] = []
                        while True:
                            w = tarjan_stack.pop()
                            on_stack.remove(w)
                            comp.append(w)
                            if w == node:
                                break
                        comp_tuple = tuple(sorted(comp))
                        result.append(comp_tuple)
                        if not include_deferred:
                            for member in comp_tuple:
                                self._scc_index[member] = comp_tuple

        if include_deferred:
            self._sccs_with_deferred = result
        else:
            self._sccs = result
        return result

    def scc_of(self, key: str) -> tuple[str, ...]:
        self.tarjan_scc()
        return self._scc_index.get(key, (key,))

    def is_recursive(self, key: str) -> bool:
        comp = self.scc_of(key)
        if len(comp) > 1:
            return True
        return key in self.workspace_callees(key)


_BindingKey = tuple[int, str]


def _find_activated_deferred_ids(
    body: list[ast.stmt],
    *,
    fn_scope_id: int,
    mod_scope: ModuleScope,
    non_local_names: frozenset[str],
) -> set[int]:
    """Return node IDs of ``Lambda`` / ``GeneratorExp`` objects that may execute during a call.

    A ``Lambda`` body or ``GeneratorExp`` (beyond its eager outermost iterable) stays
    deferred only when discarded (bare expression statement), returned directly, or
    assigned exclusively to local variable bindings that are themselves never invoked,
    iterated, passed into a call, unpacked, stored in a container/attribute, or read
    in any other expression context. Variable activation is keyed by lexical
    ``(owner_scope_id, name)`` identity so comprehension targets, lambda parameters,
    and inner ``def``/``class`` bindings stay separate from enclosing locals.
    """
    deferred_nodes: dict[int, tuple[ast.Lambda | ast.GeneratorExp, int]] = {}
    var_to_deferred: dict[_BindingKey, set[int]] = {}
    alias_rev: dict[_BindingKey, set[_BindingKey]] = {}  # dst -> {src} so activating dst activates src
    activated_ids: set[int] = set()
    activated_vars: set[_BindingKey] = set()
    scanned_deferred_bodies: set[int] = set()

    def _child_scope(node: ast.AST, fallback_sid: int) -> int:
        nid = id(node)
        return nid if nid in mod_scope.scopes else fallback_sid

    def _binding_key(name: str, cur_sid: int) -> _BindingKey | None:
        if cur_sid not in mod_scope.scopes:
            return (fn_scope_id, name)
        owner_sid = mod_scope.resolve_binding_scope(name, cur_sid)
        return (owner_sid, name) if owner_sid is not None else None

    def _visit_passive_value(
        expr: ast.expr, bound_targets: tuple[_BindingKey, ...], cur_sid: int
    ) -> None:
        if isinstance(expr, (ast.Lambda, ast.GeneratorExp)):
            nid = id(expr)
            deferred_nodes[nid] = (expr, cur_sid)
            for t in bound_targets:
                var_to_deferred.setdefault(t, set()).add(nid)
            _visit_deferred_eager_parts(expr, cur_sid)
            return
        if isinstance(expr, ast.Name) and isinstance(expr.ctx, ast.Load):
            src_key = _binding_key(expr.id, cur_sid)
            if src_key is not None:
                for t in bound_targets:
                    if t != src_key:
                        alias_rev.setdefault(t, set()).add(src_key)
            return
        if isinstance(expr, ast.IfExp):
            _visit_active_expr(expr.test, cur_sid)
            _visit_passive_value(expr.body, bound_targets, cur_sid)
            _visit_passive_value(expr.orelse, bound_targets, cur_sid)
            return
        _visit_active_expr(expr, cur_sid)

    def _visit_deferred_eager_parts(
        node: ast.Lambda | ast.GeneratorExp, enclosing_sid: int
    ) -> None:
        if isinstance(node, ast.Lambda):
            for d in node.args.defaults:
                _visit_active_expr(d, enclosing_sid)
            for d in node.args.kw_defaults:
                if d is not None:
                    _visit_active_expr(d, enclosing_sid)
        elif node.generators:
            # GeneratorExp's outermost iterable evaluates eagerly in the enclosing scope.
            _visit_active_expr(node.generators[0].iter, enclosing_sid)

    def _visit_deferred_body(
        node: ast.Lambda | ast.GeneratorExp, enclosing_sid: int
    ) -> None:
        inner_sid = _child_scope(node, enclosing_sid)
        if isinstance(node, ast.Lambda):
            _visit_active_expr(node.body, inner_sid)
        else:
            for gi, gen in enumerate(node.generators):
                if gi > 0:
                    _visit_active_expr(gen.iter, inner_sid)
                _visit_active_expr(gen.target, inner_sid)
                for cond in gen.ifs:
                    _visit_active_expr(cond, inner_sid)
            _visit_active_expr(node.elt, inner_sid)

    def _visit_nested_def_or_class_header(
        stmt: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef,
        cur_sid: int,
        *,
        walk_deferred_bodies: bool = False,
    ) -> None:
        for dec in stmt.decorator_list:
            _visit_active_expr(dec, cur_sid, walk_deferred_bodies=walk_deferred_bodies)
        if isinstance(stmt, ast.ClassDef):
            for base in stmt.bases:
                _visit_active_expr(base, cur_sid, walk_deferred_bodies=walk_deferred_bodies)
            for kw in stmt.keywords:
                _visit_active_expr(kw.value, cur_sid, walk_deferred_bodies=walk_deferred_bodies)
        else:
            for default in stmt.args.defaults:
                _visit_active_expr(default, cur_sid, walk_deferred_bodies=walk_deferred_bodies)
            for kw_default in stmt.args.kw_defaults:
                if kw_default is not None:
                    _visit_active_expr(kw_default, cur_sid, walk_deferred_bodies=walk_deferred_bodies)

    def _visit_active_expr(
        node: ast.AST, scope_id: int, *, walk_deferred_bodies: bool = False
    ) -> None:
        stack: list[tuple[ast.AST, int]] = [(node, scope_id)]
        while stack:
            cur, cur_sid = stack.pop()
            if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                if walk_deferred_bodies:
                    _visit_nested_def_or_class_header(cur, cur_sid, walk_deferred_bodies=True)
                    inner_sid = _child_scope(cur, cur_sid)
                    for body_stmt in cur.body:
                        stack.append((body_stmt, inner_sid))
                continue
            if isinstance(cur, (ast.ListComp, ast.SetComp, ast.DictComp)):
                comp_sid = _child_scope(cur, cur_sid)
                for gi, gen in enumerate(cur.generators):
                    stack.append((gen.iter, cur_sid if gi == 0 else comp_sid))
                    stack.append((gen.target, comp_sid))
                    for cond in gen.ifs:
                        stack.append((cond, comp_sid))
                if isinstance(cur, ast.DictComp):
                    stack.append((cur.key, comp_sid))
                    stack.append((cur.value, comp_sid))
                else:
                    stack.append((cur.elt, comp_sid))
                continue
            if isinstance(cur, (ast.Lambda, ast.GeneratorExp)):
                if walk_deferred_bodies:
                    inner_sid = _child_scope(cur, cur_sid)
                    if isinstance(cur, ast.Lambda):
                        for d in cur.args.defaults:
                            stack.append((d, cur_sid))
                        for d in cur.args.kw_defaults:
                            if d is not None:
                                stack.append((d, cur_sid))
                        stack.append((cur.body, inner_sid))
                    else:
                        for gi, gen in enumerate(cur.generators):
                            stack.append((gen.iter, cur_sid if gi == 0 else inner_sid))
                            stack.append((gen.target, inner_sid))
                            for cond in gen.ifs:
                                stack.append((cond, inner_sid))
                        stack.append((cur.elt, inner_sid))
                else:
                    nid = id(cur)
                    deferred_nodes[nid] = (cur, cur_sid)
                    activated_ids.add(nid)
                    _visit_deferred_eager_parts(cur, cur_sid)
                continue
            if isinstance(cur, ast.Name) and isinstance(cur.ctx, ast.Load):
                bkey = _binding_key(cur.id, cur_sid)
                if bkey is not None:
                    activated_vars.add(bkey)
                continue
            if isinstance(cur, ast.NamedExpr):
                stack.append((cur.value, cur_sid))
                continue
            for field_name, field_val in ast.iter_fields(cur):
                if field_name in ("annotation", "returns"):
                    continue
                if isinstance(field_val, ast.AST):
                    stack.append((field_val, cur_sid))
                elif isinstance(field_val, list):
                    for item in field_val:
                        if isinstance(item, ast.AST):
                            stack.append((item, cur_sid))

    def _visit_stmts(stmts: list[ast.stmt], cur_sid: int) -> None:
        for stmt in stmts:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                # Decorators, default arguments, and class headers evaluate eagerly;
                # outer locals read inside a nested def/class body may be captured and invoked.
                _visit_nested_def_or_class_header(stmt, cur_sid)
                inner_sid = _child_scope(stmt, cur_sid)
                for body_stmt in stmt.body:
                    _visit_active_expr(body_stmt, inner_sid, walk_deferred_bodies=True)
                continue
            if isinstance(stmt, ast.Expr):
                _visit_passive_value(stmt.value, (), cur_sid)
                continue
            if isinstance(stmt, ast.Return):
                if stmt.value is not None:
                    _visit_passive_value(stmt.value, (), cur_sid)
                continue
            if isinstance(stmt, ast.Assign):
                if all(
                    isinstance(t, ast.Name) and t.id not in non_local_names
                    for t in stmt.targets
                ):
                    tkeys = tuple(
                        (fn_scope_id, t.id) for t in stmt.targets if isinstance(t, ast.Name)
                    )
                    _visit_passive_value(stmt.value, tkeys, cur_sid)
                else:
                    for t in stmt.targets:
                        _visit_active_expr(t, cur_sid)
                    _visit_active_expr(stmt.value, cur_sid)
                continue
            if isinstance(stmt, ast.AnnAssign):
                if stmt.value is not None:
                    if isinstance(stmt.target, ast.Name) and stmt.target.id not in non_local_names:
                        _visit_passive_value(stmt.value, ((fn_scope_id, stmt.target.id),), cur_sid)
                    else:
                        _visit_active_expr(stmt.target, cur_sid)
                        _visit_active_expr(stmt.value, cur_sid)
                continue
            for field_name, field_val in ast.iter_fields(stmt):
                if isinstance(field_val, list):
                    sub_stmts: list[ast.stmt] = []
                    for item in field_val:
                        if isinstance(item, ast.stmt):
                            sub_stmts.append(item)
                        elif isinstance(item, ast.ExceptHandler):
                            if item.type is not None:
                                _visit_active_expr(item.type, cur_sid)
                            _visit_stmts(item.body, cur_sid)
                        elif isinstance(item, ast.match_case):
                            if item.guard is not None:
                                _visit_active_expr(item.guard, cur_sid)
                            _visit_stmts(item.body, cur_sid)
                        elif isinstance(item, ast.AST):
                            _visit_active_expr(item, cur_sid)
                    if sub_stmts:
                        _visit_stmts(sub_stmts, cur_sid)
                elif isinstance(field_val, ast.AST):
                    if field_name != "annotation":
                        _visit_active_expr(field_val, cur_sid)

    _visit_stmts(body, fn_scope_id)

    # Fixed-point closure over local variable aliases and activated deferred bodies.
    changed = True
    while changed:
        changed = False
        var_work = list(activated_vars)
        while var_work:
            v = var_work.pop()
            for src in alias_rev.get(v, ()):
                if src not in activated_vars:
                    activated_vars.add(src)
                    var_work.append(src)
                    changed = True
            for nid in var_to_deferred.get(v, ()):
                if nid not in activated_ids:
                    activated_ids.add(nid)
                    changed = True
        for nid in list(activated_ids - scanned_deferred_bodies):
            scanned_deferred_bodies.add(nid)
            dnode, d_enclosing_sid = deferred_nodes[nid]
            _visit_deferred_body(dnode, d_enclosing_sid)
            changed = True

    return activated_ids


def _find_awaited_call_ids(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> set[int]:
    awaited: set[int] = set()
    awaited_vars: set[str] = set()
    assigned_calls: dict[str, list[int]] = {}
    for node in ast.walk(fn):
        if isinstance(node, ast.Await):
            if isinstance(node.value, ast.Call):
                awaited.add(id(node.value))
            elif isinstance(node.value, ast.Name):
                awaited_vars.add(node.value.id)
        elif isinstance(node, ast.Assign) and isinstance(node.value, ast.Call):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name):
                    assigned_calls.setdefault(tgt.id, []).append(id(node.value))
        elif (
            isinstance(node, ast.AnnAssign)
            and isinstance(node.target, ast.Name)
            and isinstance(node.value, ast.Call)
        ):
            assigned_calls.setdefault(node.target.id, []).append(id(node.value))
    for vname in awaited_vars:
        awaited.update(assigned_calls.get(vname, ()))
    return awaited


def _collect_call_sites(
    *,
    body: list[ast.stmt],
    caller_key: str,
    scope_id: int,
    mod: ParsedModule,
    functions: dict[str, tuple[ParsedFunction, ParsedModule]],
    id_to_key: dict[int, str],
    canonical_to_key: dict[str, str],
    rebound_canonicals: frozenset[str],
    canonical_collisions: dict[str, tuple[str, ...]],
    awaited_call_ids: set[int],
    activated_deferred_ids: set[int],
    eager_out: list[CallSite],
    deferred_out: list[CallSite],
) -> None:
    assert mod.scope is not None
    # Stack holds (node, active_scope_id, is_deferred) in reverse order so sites emit top-to-bottom.
    stack: list[tuple[ast.AST, int, bool]] = [(s, scope_id, False) for s in reversed(body)]
    while stack:
        node, cur_sid, is_def = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        next_sid = (
            id(node)
            if (
                isinstance(
                    node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp, ast.Lambda)
                )
                and id(node) in mod.scope.scopes
            )
            else cur_sid
        )
        if isinstance(node, ast.Call):
            ref = mod.scope.resolve_call(node.func, cur_sid)
            callee_key: str | None = None
            if ref.local_func_node_id is not None and ref.local_func_node_id in id_to_key:
                cand_key = id_to_key[ref.local_func_node_id]
                cand_fn = functions[cand_key][0]
                if not cand_fn.is_rebound_def and not cand_fn.is_duplicate_def:
                    callee_key = cand_key
            elif ref.canonical is not None:
                if (
                    ref.canonical not in rebound_canonicals
                    and ref.canonical not in canonical_collisions
                ):
                    callee_key = canonical_to_key.get(ref.canonical, ref.canonical)
            site = CallSite(
                caller_key=caller_key,
                callee_key=callee_key,
                call_node=node,
                location=SourceLocation.from_node(mod.filename, node),
                is_awaited=id(node) in awaited_call_ids,
                resolved=ref,
                is_deferred=is_def,
            )
            if is_def:
                deferred_out.append(site)
            else:
                eager_out.append(site)
        if isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            # First generator's iter evaluates eagerly in the enclosing scope;
            # GeneratorExp's inner clauses execute lazily unless activated.
            body_def = is_def or (
                isinstance(node, ast.GeneratorExp) and id(node) not in activated_deferred_ids
            )
            children: list[tuple[ast.AST, int, bool]] = []
            for gi, gen in enumerate(node.generators):
                children.append((gen.iter, cur_sid if gi == 0 else next_sid, is_def if gi == 0 else body_def))
                for cond in gen.ifs:
                    children.append((cond, next_sid, body_def))
            if isinstance(node, ast.DictComp):
                children.append((node.key, next_sid, body_def))
                children.append((node.value, next_sid, body_def))
            else:
                children.append((node.elt, next_sid, body_def))
            stack.extend(reversed(children))
            continue
        if isinstance(node, ast.Lambda):
            body_def = is_def or (id(node) not in activated_deferred_ids)
            children = [(d, cur_sid, is_def) for d in node.args.defaults]
            children.extend((d, cur_sid, is_def) for d in node.args.kw_defaults if d is not None)
            children.append((node.body, next_sid, body_def))
            stack.extend(reversed(children))
            continue
        stack.extend((c, next_sid, is_def) for c in reversed(list(ast.iter_child_nodes(node))))
