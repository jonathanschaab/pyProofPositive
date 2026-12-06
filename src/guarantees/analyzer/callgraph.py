"""Inter-procedural call graph construction and iterative Tarjan SCC ordering."""

from __future__ import annotations

import ast
from dataclasses import dataclass

from guarantees.analyzer.parser import ParsedFunction, ParsedModule
from guarantees.analyzer.results import SourceLocation
from guarantees.analyzer.scope import ResolvedRef


@dataclass(frozen=True, slots=True)
class CallSite:
    """A single statically inspected call site inside a function body."""

    caller_key: str
    callee_key: str | None
    call_node: ast.Call
    location: SourceLocation
    is_awaited: bool
    resolved: ResolvedRef


class CallGraph:
    """Directed call graph over parsed workspace functions with bottom-up SCC ordering."""

    def __init__(
        self,
        functions: dict[str, tuple[ParsedFunction, ParsedModule]],
        edges: dict[str, tuple[CallSite, ...]],
        *,
        canonical_collisions: dict[str, tuple[str, ...]] | None = None,
        canonical_to_key: dict[str, str] | None = None,
    ) -> None:
        self.functions = functions
        self.edges = edges
        self.canonical_collisions: dict[str, tuple[str, ...]] = canonical_collisions or {}
        self.canonical_to_key: dict[str, str] = canonical_to_key or {
            k: k for k in functions
        }
        self._sccs: list[tuple[str, ...]] | None = None
        self._scc_index: dict[str, tuple[str, ...]] = {}

    @classmethod
    def build(cls, modules: tuple[ParsedModule, ...] | list[ParsedModule]) -> CallGraph:
        functions: dict[str, tuple[ParsedFunction, ParsedModule]] = {}
        id_to_key: dict[int, str] = {}
        by_canonical: dict[str, list[str]] = {}
        for mod in modules:
            for fn in mod.functions:
                base = fn.canonical_name
                key = base
                if key in functions:
                    key = f"{base}@{fn.filename}:{fn.location.line}:{id(fn.node)}"
                functions[key] = (fn, mod)
                id_to_key[id(fn.node)] = key
                by_canonical.setdefault(base, []).append(key)

        collisions = {c: tuple(ks) for c, ks in by_canonical.items() if len(ks) > 1}
        canonical_to_key = {c: ks[-1] for c, ks in by_canonical.items() if len(ks) == 1}

        edges: dict[str, tuple[CallSite, ...]] = {}
        for key, (fn, mod) in functions.items():
            if mod.scope is None:
                edges[key] = ()
                continue
            sites: list[CallSite] = []
            _collect_call_sites(
                body=fn.node.body,
                caller_key=key,
                scope_id=id(fn.node),
                mod=mod,
                id_to_key=id_to_key,
                canonical_to_key=canonical_to_key,
                awaited_call_ids=_find_awaited_call_ids(fn.node),
                out=sites,
            )
            edges[key] = tuple(sites)
        return cls(
            functions=functions,
            edges=edges,
            canonical_collisions=collisions,
            canonical_to_key=canonical_to_key,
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

    def call_sites(self, key: str) -> tuple[CallSite, ...]:
        return self.edges.get(key, ())

    def workspace_callees(self, key: str) -> tuple[str, ...]:
        seen: list[str] = []
        for site in self.edges.get(key, ()):
            if site.callee_key is not None and site.callee_key in self.functions:
                if site.callee_key not in seen:
                    seen.append(site.callee_key)
        return tuple(seen)

    def tarjan_scc(self) -> list[tuple[str, ...]]:
        """Return strongly connected components in bottom-up order (callees before callers)."""
        if self._sccs is not None:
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
            call_stack.append((root, self.workspace_callees(root), 0))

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
                        call_stack.append((nbr, self.workspace_callees(nbr), 0))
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
                        for member in comp_tuple:
                            self._scc_index[member] = comp_tuple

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
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and isinstance(node.value, ast.Call):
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
    id_to_key: dict[int, str],
    canonical_to_key: dict[str, str],
    awaited_call_ids: set[int],
    out: list[CallSite],
) -> None:
    assert mod.scope is not None
    # Stack holds (node, active_scope_id) in reverse order so sites emit top-to-bottom.
    stack: list[tuple[ast.AST, int]] = [(s, scope_id) for s in reversed(body)]
    while stack:
        node, cur_sid = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        next_sid = id(node) if (
            isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp, ast.Lambda))
            and id(node) in mod.scope.scopes
        ) else cur_sid
        if isinstance(node, ast.Call):
            ref = mod.scope.resolve_call(node.func, cur_sid)
            callee_key: str | None = None
            if ref.local_func_node_id is not None and ref.local_func_node_id in id_to_key:
                callee_key = id_to_key[ref.local_func_node_id]
            elif ref.canonical is not None:
                callee_key = canonical_to_key.get(ref.canonical, ref.canonical)
            out.append(
                CallSite(
                    caller_key=caller_key,
                    callee_key=callee_key,
                    call_node=node,
                    location=SourceLocation.from_node(mod.filename, node),
                    is_awaited=id(node) in awaited_call_ids,
                    resolved=ref,
                )
            )
        if isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            # First generator's iter evaluates in enclosing scope; everything else in child scope.
            children: list[tuple[ast.AST, int]] = []
            for gi, gen in enumerate(node.generators):
                children.append((gen.iter, cur_sid if gi == 0 else next_sid))
                for cond in gen.ifs:
                    children.append((cond, next_sid))
            if isinstance(node, ast.DictComp):
                children.append((node.key, next_sid))
                children.append((node.value, next_sid))
            else:
                children.append((node.elt, next_sid))
            stack.extend(reversed(children))
            continue
        if isinstance(node, ast.Lambda):
            children = [(d, cur_sid) for d in node.args.defaults]
            children.extend((d, cur_sid) for d in node.args.kw_defaults if d is not None)
            children.append((node.body, next_sid))
            stack.extend(reversed(children))
            continue
        stack.extend((c, next_sid) for c in reversed(list(ast.iter_child_nodes(node))))
