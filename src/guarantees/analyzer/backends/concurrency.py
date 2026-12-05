"""Thread safety & strict lock-acquisition ordering verifier for @thread_safe."""

from __future__ import annotations

import ast
from dataclasses import dataclass

from guarantees.analyzer.callgraph import CallGraph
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
from guarantees.analyzer.scope import ModuleScope
from guarantees.specs import GuaranteeKind


@dataclass(frozen=True)
class LockEdge:
    src: str
    dst: str
    location: SourceLocation
    func_qualname: str


@dataclass(frozen=True)
class SharedAccess:
    var_name: str
    held_locks: frozenset[str]
    location: SourceLocation
    func_qualname: str
    is_write: bool


@dataclass
class _FnConcurrencyData:
    accesses: list[SharedAccess]
    edges: list[LockEdge]
    acquired_locks: set[str]
    self_deadlocks: list[tuple[str, SourceLocation]]
    unmatched: list[tuple[str, SourceLocation]]
    dynamic_locks: list[tuple[str, SourceLocation]]


def check_thread_safe_all(
    callgraph: CallGraph,
) -> dict[str, CheckResult]:
    """Verify ``@thread_safe`` across all annotated workspace functions jointly."""
    target_keys = [
        key
        for key, (fn, _) in callgraph.functions.items()
        if fn.get_guarantees(GuaranteeKind.THREAD_SAFE)
    ]
    if not target_keys:
        return {}

    per_fn: dict[str, _FnConcurrencyData] = {}
    for key, (fn, mod) in callgraph.functions.items():
        if mod.scope is None:
            continue
        per_fn[key] = _collect_fn_concurrency(fn, mod, callgraph, set())

    # Global lock-order graph from @thread_safe functions + explicit lock_order declarations.
    global_edges: dict[str, list[LockEdge]] = {}
    var_accesses: dict[str, list[SharedAccess]] = {}

    for key in target_keys:
        fn, _ = callgraph.functions[key]
        data = per_fn[key]
        for edge in data.edges:
            global_edges.setdefault(edge.src, []).append(edge)
        for acc in data.accesses:
            var_accesses.setdefault(acc.var_name, []).append(acc)
        for spec in fn.get_guarantees(GuaranteeKind.THREAD_SAFE):
            order = spec.lock_order
            for i in range(len(order) - 1):
                edge = LockEdge(
                    src=order[i],
                    dst=order[i + 1],
                    location=spec.location,
                    func_qualname=f"{fn.qualname}[declared lock_order]",
                )
                global_edges.setdefault(edge.src, []).append(edge)

    cycle = _find_lock_cycle(global_edges)
    inconsistent_vars: dict[str, tuple[SharedAccess, SharedAccess]] = {}
    for var_name, acc_list in var_accesses.items():
        if not any(a.is_write for a in acc_list):
            continue
        non_empty = [a for a in acc_list if a.held_locks]
        if len(non_empty) >= 2:
            common = set(non_empty[0].held_locks)
            for a in non_empty[1:]:
                common &= a.held_locks
            if not common:
                inconsistent_vars[var_name] = (non_empty[0], non_empty[1])

    results: dict[str, CheckResult] = {}
    for key in target_keys:
        fn, _ = callgraph.functions[key]
        spec = fn.get_guarantees(GuaranteeKind.THREAD_SAFE)[0]
        data = per_fn[key]

        if data.self_deadlocks:
            lname, loc = data.self_deadlocks[0]
            results[key] = CheckResult(
                function=fn.name,
                qualname=fn.qualname,
                guarantee="thread_safe",
                outcome=Outcome.REFUTED,
                proof_basis=ProofBasis.COUNTEREXAMPLE_STATIC,
                reason_code=ReasonCode.SELF_DEADLOCK,
                message=(
                    f"Refuted @thread_safe: non-reentrant lock `{lname}` acquired while "
                    f"already held on line {loc.line}."
                ),
                location=loc,
                counterexample=Counterexample(branch_path=(f"acquire {lname}", f"acquire {lname}")),
            )
            continue

        unsync = [a for a in data.accesses if not a.held_locks]
        if unsync:
            first = unsync[0]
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

        fn_inconsistent = next(
            (
                (v, pair)
                for v, pair in inconsistent_vars.items()
                if any(a.var_name == v for a in data.accesses)
            ),
            None,
        )
        if fn_inconsistent is not None:
            v, (a1, a2) = fn_inconsistent
            results[key] = CheckResult(
                function=fn.name,
                qualname=fn.qualname,
                guarantee="thread_safe",
                outcome=Outcome.REFUTED,
                proof_basis=ProofBasis.COUNTEREXAMPLE_STATIC,
                reason_code=ReasonCode.UNSYNCHRONIZED_STATE,
                message=(
                    f"Refuted @thread_safe: shared state `{v}` is guarded by disjoint locks "
                    f"({sorted(a1.held_locks)} in `{a1.func_qualname}` vs "
                    f"{sorted(a2.held_locks)} in `{a2.func_qualname}`)."
                ),
                location=a1.location if a1.func_qualname == fn.qualname else a2.location,
                counterexample=Counterexample(
                    branch_path=(
                        f"{a1.func_qualname}:{a1.location.line} {sorted(a1.held_locks)}",
                        f"{a2.func_qualname}:{a2.location.line} {sorted(a2.held_locks)}",
                    )
                ),
            )
            continue

        if cycle is not None:
            cycle_nodes, cycle_edges = cycle
            involved = any(e.func_qualname.startswith(fn.qualname) for e in cycle_edges)
            if involved:
                loc = next(
                    (e.location for e in cycle_edges if e.func_qualname == fn.qualname),
                    cycle_edges[0].location,
                )
                chain_str = " -> ".join(cycle_nodes)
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
                            f"{e.func_qualname}:{e.location.line} ({e.src} -> {e.dst})"
                            for e in cycle_edges
                        )
                    ),
                )
                continue

        if data.unmatched:
            lname, loc = data.unmatched[0]
            results[key] = CheckResult(
                function=fn.name,
                qualname=fn.qualname,
                guarantee="thread_safe",
                outcome=Outcome.REFUTED,
                proof_basis=ProofBasis.COUNTEREXAMPLE_STATIC,
                reason_code=ReasonCode.UNMATCHED_LOCK,
                message=(
                    f"Refuted @thread_safe: `{lname}.acquire()` on line {loc.line} "
                    "lacks a guaranteed matching `release()` (use `with lock:`)."
                ),
                location=loc,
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
                    f"Cannot verify @thread_safe: dynamic lock expression `{expr_txt}` "
                    f"on line {loc.line} cannot be resolved statically."
                ),
                location=loc,
                hints=(
                    Hint(
                        code=ReasonCode.DYNAMIC_LOCK,
                        message=f"Lock expression `{expr_txt}` is not a static lock identifier.",
                        location=loc,
                        suggestion="Use a module-level or `self.<lock>` `threading.Lock` directly in `with lock:`.",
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


def _collect_fn_concurrency(
    fn: ParsedFunction,
    mod: ParsedModule,
    callgraph: CallGraph,
    active: set[str],
    initial_held: tuple[str, ...] = (),
) -> _FnConcurrencyData:
    data = _FnConcurrencyData(
        accesses=[],
        edges=[],
        acquired_locks=set(),
        self_deadlocks=[],
        unmatched=[],
        dynamic_locks=[],
    )
    if mod.scope is None or fn.canonical_name in active:
        return data

    scope = mod.scope
    fn_scope_id = id(fn.node)
    fn_scope = scope.get_scope(fn.node)
    reentrant_locks = _find_reentrant_locks(mod)
    declared_locks: set[str] = set(scope.lock_globals)
    for spec in fn.get_guarantees(GuaranteeKind.THREAD_SAFE):
        declared_locks.update(spec.locks)
        declared_locks.update(spec.lock_order)

    def _loc(node: ast.AST) -> SourceLocation:
        return SourceLocation.from_node(fn.filename, node)

    def _acquire(lname: str, loc: SourceLocation, held: list[str]) -> None:
        data.acquired_locks.add(lname)
        if lname in held and lname not in reentrant_locks:
            data.self_deadlocks.append((lname, loc))
        for prev in held:
            if prev != lname:
                data.edges.append(
                    LockEdge(src=prev, dst=lname, location=loc, func_qualname=fn.qualname)
                )
        held.append(lname)

    def _scan_expr(expr: ast.AST, held: tuple[str, ...]) -> None:
        stack: list[ast.AST] = [expr]
        held_set = frozenset(held)
        while stack:
            node = stack.pop()
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
                if _is_shared_mutable_name(node.id, scope, fn_scope_id, declared_locks):
                    data.accesses.append(
                        SharedAccess(
                            var_name=node.id,
                            held_locks=held_set,
                            location=_loc(node),
                            func_qualname=fn.qualname,
                            is_write=False,
                        )
                    )
            elif (
                isinstance(node, ast.Attribute)
                and isinstance(node.value, ast.Name)
                and node.value.id == "self"
                and isinstance(node.ctx, ast.Load)
                and f"self.{node.attr}" not in declared_locks
                and not _is_method_attr(node.attr, fn, scope)
                and not node.attr.endswith("lock")
            ):
                data.accesses.append(
                    SharedAccess(
                        var_name=f"{fn.enclosing_class}.self.{node.attr}",
                        held_locks=held_set,
                        location=_loc(node),
                        func_qualname=fn.qualname,
                        is_write=False,
                    )
                )
            elif isinstance(node, ast.Call):
                ref = scope.resolve_call(node.func, fn_scope_id)
                if ref.local_func_node_id is not None:
                    callee = mod.functions_by_id.get(ref.local_func_node_id)
                    if callee is not None and callee.canonical_name not in active:
                        sub = _collect_fn_concurrency(
                            callee,
                            mod,
                            callgraph,
                            active | {fn.canonical_name},
                            initial_held=held,
                        )
                        data.accesses.extend(sub.accesses)
                        data.edges.extend(sub.edges)
                        data.self_deadlocks.extend(sub.self_deadlocks)
                        data.unmatched.extend(sub.unmatched)
                        data.dynamic_locks.extend(sub.dynamic_locks)
            stack.extend(ast.iter_child_nodes(node))

    def _walk_stmts(stmts: list[ast.stmt], held: tuple[str, ...]) -> tuple[str, ...]:
        cur_held = list(held)
        for stmt in stmts:
            if isinstance(stmt, (ast.With, ast.AsyncWith)):
                entered = list(cur_held)
                for item in stmt.items:
                    lname = _static_lock_name(item.context_expr, declared_locks, scope, fn_scope_id)
                    if lname is not None:
                        _acquire(lname, _loc(item.context_expr), entered)
                    else:
                        data.dynamic_locks.append(
                            (ast.unparse(item.context_expr), _loc(item.context_expr))
                        )
                _walk_stmts(stmt.body, tuple(entered))
                continue

            if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
                acq = _match_lock_method(stmt.value, "acquire")
                if acq is not None:
                    _acquire(acq, _loc(stmt), cur_held)
                    continue
                rel = _match_lock_method(stmt.value, "release")
                if rel is not None:
                    if rel in cur_held:
                        cur_held.remove(rel)
                    else:
                        data.unmatched.append((rel, _loc(stmt)))
                    continue

            if isinstance(stmt, ast.Try):
                before = tuple(cur_held)
                after_try = list(_walk_stmts(stmt.body, before))
                for h in stmt.handlers:
                    _walk_stmts(h.body, before)
                if stmt.orelse:
                    after_try = list(_walk_stmts(stmt.orelse, tuple(after_try)))
                if stmt.finalbody:
                    cur_held = list(_walk_stmts(stmt.finalbody, tuple(after_try)))
                else:
                    cur_held = after_try
                continue

            if isinstance(stmt, ast.If):
                _scan_expr(stmt.test, tuple(cur_held))
                _walk_stmts(stmt.body, tuple(cur_held))
                _walk_stmts(stmt.orelse, tuple(cur_held))
                continue

            if isinstance(stmt, (ast.While, ast.For, ast.AsyncFor)):
                head = stmt.test if isinstance(stmt, ast.While) else stmt.iter
                _scan_expr(head, tuple(cur_held))
                _walk_stmts(stmt.body, tuple(cur_held))
                _walk_stmts(stmt.orelse, tuple(cur_held))
                continue

            held_t = tuple(cur_held)
            held_set = frozenset(cur_held)

            if isinstance(stmt, ast.Assign):
                _scan_expr(stmt.value, held_t)
                for tgt in stmt.targets:
                    _record_write_target(tgt, held_set, fn, scope, fn_scope, declared_locks, data)
            elif isinstance(stmt, ast.AugAssign):
                _scan_expr(stmt.value, held_t)
                _record_write_target(stmt.target, held_set, fn, scope, fn_scope, declared_locks, data)
            elif isinstance(stmt, ast.AnnAssign):
                if stmt.value is not None:
                    _scan_expr(stmt.value, held_t)
                    _record_write_target(
                        stmt.target, held_set, fn, scope, fn_scope, declared_locks, data
                    )
            else:
                for child in ast.iter_child_nodes(stmt):
                    if isinstance(child, ast.expr):
                        _scan_expr(child, held_t)
        return tuple(cur_held)

    end_held = _walk_stmts(fn.node.body, initial_held)
    for leftover in end_held:
        if leftover not in initial_held:
            data.unmatched.append((leftover, fn.location))
    return data


def _record_write_target(
    tgt: ast.AST,
    held_set: frozenset[str],
    fn: ParsedFunction,
    scope: ModuleScope,
    fn_scope: object,
    declared_locks: set[str],
    data: _FnConcurrencyData,
) -> None:
    loc = SourceLocation.from_node(fn.filename, tgt)
    if isinstance(tgt, ast.Name):
        if tgt.id in getattr(fn_scope, "globals_declared", ()) or tgt.id in getattr(
            fn_scope, "nonlocals_declared", ()
        ):
            data.accesses.append(
                SharedAccess(
                    var_name=tgt.id,
                    held_locks=held_set,
                    location=loc,
                    func_qualname=fn.qualname,
                    is_write=True,
                )
            )
    elif isinstance(tgt, ast.Subscript) and isinstance(tgt.value, ast.Name):
        if _is_shared_mutable_name(tgt.value.id, scope, id(fn.node), declared_locks):
            data.accesses.append(
                SharedAccess(
                    var_name=tgt.value.id,
                    held_locks=held_set,
                    location=loc,
                    func_qualname=fn.qualname,
                    is_write=True,
                )
            )
    elif isinstance(tgt, ast.Attribute) and isinstance(tgt.value, ast.Name):
        if tgt.value.id == "self":
            data.accesses.append(
                SharedAccess(
                    var_name=f"{fn.enclosing_class}.self.{tgt.attr}",
                    held_locks=held_set,
                    location=loc,
                    func_qualname=fn.qualname,
                    is_write=True,
                )
            )
        elif _is_shared_mutable_name(tgt.value.id, scope, id(fn.node), declared_locks):
            data.accesses.append(
                SharedAccess(
                    var_name=tgt.value.id,
                    held_locks=held_set,
                    location=loc,
                    func_qualname=fn.qualname,
                    is_write=True,
                )
            )


def _is_shared_mutable_name(
    name: str, scope: ModuleScope, fn_scope_id: int, declared_locks: set[str]
) -> bool:
    if name in declared_locks or name in scope.lock_globals:
        return False
    if name in scope.immutable_constants or name in scope.class_bases:
        return False
    fn_sc = scope.scopes[fn_scope_id]
    if name in fn_sc.nonlocals_declared or name in fn_sc.free_vars:
        return True
    ref = scope.resolve_name(name, fn_scope_id)
    return ref.kind == "global"


def _is_method_attr(attr: str, fn: ParsedFunction, scope: ModuleScope) -> bool:
    if fn.enclosing_class is None:
        return False
    return (fn.enclosing_class, attr) in scope.class_methods


def _static_lock_name(
    expr: ast.expr, declared_locks: set[str], scope: ModuleScope, fn_scope_id: int
) -> str | None:
    if isinstance(expr, ast.Name):
        if expr.id in declared_locks or expr.id in scope.lock_globals:
            return expr.id
        fn_sc = scope.scopes[fn_scope_id]
        t = fn_sc.param_types.get(expr.id) or fn_sc.var_types.get(expr.id) or ""
        if t.endswith(("Lock", "RLock", "Semaphore")):
            return expr.id
        return None
    if isinstance(expr, ast.Attribute) and isinstance(expr.value, ast.Name):
        key = f"{expr.value.id}.{expr.attr}"
        if key in declared_locks or expr.value.id == "self":
            return key
    return None


def _match_lock_method(call: ast.Call, method_name: str) -> str | None:
    if isinstance(call.func, ast.Attribute) and call.func.attr == method_name:
        if isinstance(call.func.value, ast.Name):
            return call.func.value.id
        if isinstance(call.func.value, ast.Attribute) and isinstance(call.func.value.value, ast.Name):
            return f"{call.func.value.value.id}.{call.func.value.attr}"
    return None


def _find_reentrant_locks(mod: ParsedModule) -> set[str]:
    out: set[str] = set()
    if mod.tree is None or mod.scope is None:
        return out
    aliases = mod.scope.module_scope().import_aliases
    for stmt in mod.tree.body:
        if isinstance(stmt, ast.Assign) and isinstance(stmt.value, ast.Call):
            fn_txt = ast.unparse(stmt.value.func)
            root = fn_txt.split(".", 1)[0]
            resolved = aliases.get(root, root)
            full = fn_txt.replace(root, resolved, 1)
            if full == "threading.RLock":
                for tgt in stmt.targets:
                    if isinstance(tgt, ast.Name):
                        out.add(tgt.id)
    return out


def _find_lock_cycle(
    graph: dict[str, list[LockEdge]],
) -> tuple[list[str], list[LockEdge]] | None:
    color: dict[str, int] = {}  # 0=unvisited, 1=visiting, 2=done
    node_stack: list[str] = []
    edge_stack: list[LockEdge] = []

    def _dfs(u: str) -> tuple[list[str], list[LockEdge]] | None:
        color[u] = 1
        node_stack.append(u)
        for edge in graph.get(u, ()):
            v = edge.dst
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

    for node in sorted(graph):
        if color.get(node, 0) == 0:
            found = _dfs(node)
            if found is not None:
                return found
    return None
