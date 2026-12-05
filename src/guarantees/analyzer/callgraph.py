"""Inter-procedural call graph construction and Tarjan SCC ordering."""

from __future__ import annotations

import ast
from dataclasses import dataclass

from guarantees.analyzer.parser import ParsedFunction, ParsedModule
from guarantees.analyzer.results import SourceLocation
from guarantees.analyzer.scope import ResolvedRef


@dataclass(frozen=True)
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
    ) -> None:
        self.functions = functions
        self.edges = edges
        self._sccs: list[tuple[str, ...]] | None = None
        self._scc_index: dict[str, tuple[str, ...]] = {}

    @classmethod
    def build(cls, modules: tuple[ParsedModule, ...] | list[ParsedModule]) -> CallGraph:
        functions: dict[str, tuple[ParsedFunction, ParsedModule]] = {}
        id_to_key: dict[int, str] = {}
        for mod in modules:
            for fn in mod.functions:
                key = fn.canonical_name
                functions[key] = (fn, mod)
                id_to_key[id(fn.node)] = key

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
                workspace_keys=functions,
                awaited_call_ids=_find_awaited_call_ids(fn.node),
                out=sites,
            )
            edges[key] = tuple(sites)
        return cls(functions=functions, edges=edges)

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
        stack: list[str] = []
        on_stack: set[str] = set()
        result: list[tuple[str, ...]] = []

        def _strongconnect(node: str) -> None:
            nonlocal index_counter
            index[node] = index_counter
            lowlink[node] = index_counter
            index_counter += 1
            stack.append(node)
            on_stack.add(node)

            for nbr in self.workspace_callees(node):
                if nbr not in index:
                    _strongconnect(nbr)
                    lowlink[node] = min(lowlink[node], lowlink[nbr])
                elif nbr in on_stack:
                    lowlink[node] = min(lowlink[node], index[nbr])

            if lowlink[node] == index[node]:
                comp: list[str] = []
                while True:
                    w = stack.pop()
                    on_stack.remove(w)
                    comp.append(w)
                    if w == node:
                        break
                comp_tuple = tuple(sorted(comp))
                result.append(comp_tuple)
                for member in comp_tuple:
                    self._scc_index[member] = comp_tuple

        for key in sorted(self.functions):
            if key not in index:
                _strongconnect(key)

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
    for node in ast.walk(fn):
        if isinstance(node, ast.Await) and isinstance(node.value, ast.Call):
            awaited.add(id(node.value))
    return awaited


def _collect_call_sites(
    *,
    body: list[ast.stmt],
    caller_key: str,
    scope_id: int,
    mod: ParsedModule,
    id_to_key: dict[int, str],
    workspace_keys: dict[str, tuple[ParsedFunction, ParsedModule]],
    awaited_call_ids: set[int],
    out: list[CallSite],
) -> None:
    assert mod.scope is not None
    stack: list[ast.AST] = list(body)
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        if isinstance(node, ast.Call):
            ref = mod.scope.resolve_call(node.func, scope_id)
            callee_key: str | None = None
            if ref.local_func_node_id is not None and ref.local_func_node_id in id_to_key:
                callee_key = id_to_key[ref.local_func_node_id]
            elif ref.canonical is not None and ref.canonical in workspace_keys:
                callee_key = ref.canonical
            elif ref.canonical is not None:
                callee_key = ref.canonical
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
        stack.extend(ast.iter_child_nodes(node))
