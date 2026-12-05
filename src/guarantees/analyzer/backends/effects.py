"""Call-graph effect checker for @pure, @read_only, @no_io, @non_blocking, and @deterministic."""

from __future__ import annotations

import ast
from dataclasses import dataclass, field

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
from guarantees.analyzer.scope import ModuleScope, collect_target_names
from guarantees.analyzer.stubs import StubEntry, StubRegistry, format_stub_hint
from guarantees.specs import GuaranteeKind

_MUTATING_CONTAINER_METHODS: frozenset[str] = frozenset(
    {
        "list.append",
        "list.extend",
        "list.pop",
        "list.insert",
        "list.remove",
        "list.clear",
        "list.sort",
        "list.reverse",
        "builtins.list.append",
        "builtins.list.extend",
        "builtins.list.pop",
        "builtins.list.insert",
        "builtins.list.remove",
        "builtins.list.clear",
        "builtins.list.sort",
        "builtins.list.reverse",
        "dict.update",
        "dict.pop",
        "dict.clear",
        "dict.setdefault",
        "builtins.dict.update",
        "builtins.dict.pop",
        "builtins.dict.clear",
        "builtins.dict.setdefault",
        "set.add",
        "set.discard",
        "set.remove",
        "set.clear",
        "set.update",
        "builtins.set.add",
        "builtins.set.discard",
        "builtins.set.remove",
        "builtins.set.clear",
        "builtins.set.update",
    }
)

_FRESH_CONSTRUCTORS: frozenset[str] = frozenset(
    {
        "builtins.list",
        "builtins.dict",
        "builtins.set",
        "builtins.tuple",
        "builtins.frozenset",
        "builtins.str",
        "builtins.int",
        "builtins.float",
        "builtins.bool",
        "builtins.len",
        "builtins.abs",
        "builtins.sum",
        "builtins.all",
        "builtins.any",
        "builtins.sorted",
        "builtins.round",
        "builtins.ord",
        "builtins.chr",
        "builtins.repr",
        "list.copy",
        "dict.copy",
        "set.copy",
        "builtins.list.copy",
        "builtins.dict.copy",
        "builtins.set.copy",
    }
)


@dataclass(frozen=True)
class AliasOrigin:
    """Abstract ownership tag for alias-aware mutation tracking."""

    kind: str  # "param" | "global" | "nonlocal" | "local" | "unknown"
    name: str


@dataclass(frozen=True)
class EffectWitness:
    """Concrete static witness explaining an effect or unknown stop."""

    code: ReasonCode
    message: str
    location: SourceLocation
    call_chain: tuple[str, ...] = ()
    suggestion: str = ""


@dataclass
class EffectSummary:
    """Computed inter-procedural effect summary for one function."""

    reads_global: list[EffectWitness] = field(default_factory=list)
    writes_global: list[EffectWitness] = field(default_factory=list)
    reads_nonlocal: list[EffectWitness] = field(default_factory=list)
    writes_nonlocal: list[EffectWitness] = field(default_factory=list)
    mutates_param: dict[int, EffectWitness] = field(default_factory=dict)
    performs_io: list[EffectWitness] = field(default_factory=list)
    is_impure: list[EffectWitness] = field(default_factory=list)
    is_blocking: list[EffectWitness] = field(default_factory=list)
    is_nondeterministic: list[EffectWitness] = field(default_factory=list)
    infinite_cpu_loop: list[EffectWitness] = field(default_factory=list)
    unbounded_cpu_loop: list[EffectWitness] = field(default_factory=list)
    unknown_effects: list[EffectWitness] = field(default_factory=list)
    mutates_unknown_owner: list[EffectWitness] = field(default_factory=list)

    def fingerprint(self) -> tuple[int, ...]:
        return (
            len(self.reads_global),
            len(self.writes_global),
            len(self.reads_nonlocal),
            len(self.writes_nonlocal),
            len(self.mutates_param),
            len(self.performs_io),
            len(self.is_impure),
            len(self.is_blocking),
            len(self.is_nondeterministic),
            len(self.infinite_cpu_loop),
            len(self.unbounded_cpu_loop),
            len(self.unknown_effects),
            len(self.mutates_unknown_owner),
        )


def compute_effect_summaries(
    callgraph: CallGraph,
    stubs: StubRegistry,
    *,
    infer_private_helpers: bool = True,
) -> dict[str, EffectSummary]:
    """Compute bottom-up fixed-point effect summaries across all workspace functions."""
    summaries: dict[str, EffectSummary] = {k: EffectSummary() for k in callgraph.functions}

    for scc in callgraph.tarjan_scc():
        changed = True
        iterations = 0
        while changed and iterations < 32:
            changed = False
            iterations += 1
            for key in scc:
                fn, mod = callgraph.functions[key]
                prev_fp = summaries[key].fingerprint()
                new_sum = _analyze_single_function(
                    fn=fn,
                    mod=mod,
                    callgraph=callgraph,
                    summaries=summaries,
                    stubs=stubs,
                    infer_private_helpers=infer_private_helpers,
                )
                summaries[key] = new_sum
                if new_sum.fingerprint() != prev_fp:
                    changed = True
    return summaries


def check_effect_guarantee(
    fn: ParsedFunction,
    kind: GuaranteeKind,
    loc: SourceLocation,
    summary: EffectSummary,
) -> CheckResult:
    """Produce a tri-state :class:`CheckResult` for an effect guarantee using ``summary``."""
    gname = kind.value

    if kind is GuaranteeKind.NON_BLOCKING and not fn.is_async:
        return CheckResult(
            function=fn.name,
            qualname=fn.qualname,
            guarantee=gname,
            outcome=Outcome.REFUTED,
            proof_basis=ProofBasis.COUNTEREXAMPLE_STATIC,
            reason_code=ReasonCode.NOT_ASYNC_FUNCTION,
            message=f"Refuted @non_blocking: `{fn.qualname}` is a synchronous `def`, not `async def`.",
            location=loc,
            hints=(
                Hint(
                    code=ReasonCode.NOT_ASYNC_FUNCTION,
                    message="@non_blocking applies to `async def` functions.",
                    location=loc,
                    suggestion=f"Change `def {fn.name}` to `async def {fn.name}`.",
                ),
            ),
        )

    violations: list[EffectWitness] = []
    inconclusives: list[EffectWitness] = []

    if kind is GuaranteeKind.PURE:
        violations.extend(summary.performs_io)
        violations.extend(summary.writes_global)
        violations.extend(summary.writes_nonlocal)
        violations.extend(summary.mutates_param.values())
        violations.extend(summary.reads_global)
        violations.extend(summary.reads_nonlocal)
        violations.extend(summary.is_nondeterministic)
        violations.extend(summary.is_impure)
        inconclusives.extend(summary.mutates_unknown_owner)
        inconclusives.extend(summary.unknown_effects)
    elif kind is GuaranteeKind.READ_ONLY:
        violations.extend(summary.performs_io)
        violations.extend(summary.writes_global)
        violations.extend(summary.writes_nonlocal)
        violations.extend(summary.mutates_param.values())
        violations.extend(summary.is_impure)
        inconclusives.extend(summary.mutates_unknown_owner)
        inconclusives.extend(summary.unknown_effects)
    elif kind is GuaranteeKind.NO_IO:
        violations.extend(summary.performs_io)
        inconclusives.extend(summary.unknown_effects)
    elif kind is GuaranteeKind.NON_BLOCKING:
        violations.extend(summary.is_blocking)
        violations.extend(summary.infinite_cpu_loop)
        inconclusives.extend(summary.unbounded_cpu_loop)
        inconclusives.extend(summary.unknown_effects)
    elif kind is GuaranteeKind.DETERMINISTIC:
        violations.extend(summary.is_nondeterministic)
        inconclusives.extend(summary.unknown_effects)

    if violations:
        first = violations[0]
        chain = first.call_chain or (fn.qualname,)
        return CheckResult(
            function=fn.name,
            qualname=fn.qualname,
            guarantee=gname,
            outcome=Outcome.REFUTED,
            proof_basis=ProofBasis.COUNTEREXAMPLE_STATIC,
            reason_code=first.code,
            message=f"Refuted @{gname}: {first.message} (line {first.location.line}).",
            location=first.location,
            counterexample=Counterexample(branch_path=chain),
        )

    if inconclusives:
        hints = tuple(
            Hint(
                code=w.code,
                message=w.message,
                location=w.location,
                suggestion=w.suggestion or "Annotate the callee or loop to allow static proof.",
            )
            for w in inconclusives
        )
        first = inconclusives[0]
        basis = (
            ProofBasis.MISSING_STUB
            if first.code is ReasonCode.MISSING_CALLEE_SPEC
            else ProofBasis.UNPROVEN_SUBSET
        )
        return CheckResult(
            function=fn.name,
            qualname=fn.qualname,
            guarantee=gname,
            outcome=Outcome.INCONCLUSIVE,
            proof_basis=basis,
            reason_code=first.code,
            message=f"Cannot verify @{gname}: {first.message} (line {first.location.line}).",
            location=first.location,
            hints=hints,
        )

    return CheckResult(
        function=fn.name,
        qualname=fn.qualname,
        guarantee=gname,
        outcome=Outcome.VERIFIED,
        proof_basis=ProofBasis.DEDUCTIVE_EFFECT,
        message=f"Verified @{gname} for `{fn.qualname}`.",
        location=loc,
    )


def _analyze_single_function(
    *,
    fn: ParsedFunction,
    mod: ParsedModule,
    callgraph: CallGraph,
    summaries: dict[str, EffectSummary],
    stubs: StubRegistry,
    infer_private_helpers: bool,
) -> EffectSummary:
    summary = EffectSummary()
    if mod.scope is None:
        return summary

    scope = mod.scope
    fn_scope_id = id(fn.node)
    fn_scope = scope.get_scope(fn.node)
    param_names = fn.param_names()
    param_index = {name: i for i, name in enumerate(param_names)}

    # Build flow-insensitive/fixed-point alias origin environment (sound over-approximation).
    env: dict[str, set[AliasOrigin]] = {
        p: {AliasOrigin("param", p)} for p in param_names
    }
    set_vars: set[str] = {
        p for p, t in fn_scope.param_types.items() if t.split(".")[-1] == "set"
    }
    for v, t in fn_scope.var_types.items():
        if t.split(".")[-1] == "set":
            set_vars.add(v)

    for _ in range(8):
        prev_size = sum(len(s) for s in env.values()) + len(set_vars)
        _propagate_aliases(fn.node.body, scope, fn_scope_id, env, set_vars)
        if sum(len(s) for s in env.values()) + len(set_vars) == prev_size:
            break

    def _loc(node: ast.AST) -> SourceLocation:
        return SourceLocation.from_node(fn.filename, node)

    def _add_once(bucket: list[EffectWitness], witness: EffectWitness) -> None:
        key = (witness.code, witness.location.line, witness.message)
        if not any((w.code, w.location.line, w.message) == key for w in bucket):
            bucket.append(witness)

    def _record_owner_mutation(
        origins: set[AliasOrigin], loc: SourceLocation, desc: str
    ) -> None:
        for orig in sorted(origins, key=lambda o: (o.kind, o.name)):
            if orig.kind == "param":
                idx = param_index.get(orig.name)
                if idx is not None and idx not in summary.mutates_param:
                    summary.mutates_param[idx] = EffectWitness(
                        code=ReasonCode.ARG_MUTATION,
                        message=f"mutates parameter `{orig.name}` via {desc}",
                        location=loc,
                        call_chain=(fn.qualname,),
                    )
            elif orig.kind == "global":
                _add_once(
                    summary.writes_global,
                    EffectWitness(
                        code=ReasonCode.GLOBAL_WRITE,
                        message=f"mutates global `{orig.name}` via {desc}",
                        location=loc,
                        call_chain=(fn.qualname,),
                    ),
                )
            elif orig.kind == "nonlocal":
                _add_once(
                    summary.writes_nonlocal,
                    EffectWitness(
                        code=ReasonCode.NONLOCAL_WRITE,
                        message=f"mutates nonlocal `{orig.name}` via {desc}",
                        location=loc,
                        call_chain=(fn.qualname,),
                    ),
                )
            elif orig.kind == "unknown":
                _add_once(
                    summary.mutates_unknown_owner,
                    EffectWitness(
                        code=ReasonCode.ALIASING_UNSUPPORTED,
                        message=f"cannot determine ownership of mutated object in {desc}",
                        location=loc,
                        suggestion="Copy external inputs with `list(...)` / `.copy()` before mutating.",
                    ),
                )

    stack: list[ast.AST] = list(fn.node.body)
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue

        # Global / nonlocal name writes & reads
        if isinstance(node, ast.Name):
            name = node.id
            if isinstance(node.ctx, (ast.Store, ast.Del)):
                if name in fn_scope.globals_declared:
                    _add_once(
                        summary.writes_global,
                        EffectWitness(
                            code=ReasonCode.GLOBAL_WRITE,
                            message=f"writes global variable `{name}`",
                            location=_loc(node),
                            call_chain=(fn.qualname,),
                        ),
                    )
                elif name in fn_scope.nonlocals_declared:
                    _add_once(
                        summary.writes_nonlocal,
                        EffectWitness(
                            code=ReasonCode.NONLOCAL_WRITE,
                            message=f"writes nonlocal variable `{name}`",
                            location=_loc(node),
                            call_chain=(fn.qualname,),
                        ),
                    )
            elif isinstance(node.ctx, ast.Load):
                if name in fn_scope.free_vars or name in fn_scope.nonlocals_declared:
                    _add_once(
                        summary.reads_nonlocal,
                        EffectWitness(
                            code=ReasonCode.NONLOCAL_READ,
                            message=f"reads nonlocal variable `{name}`",
                            location=_loc(node),
                            call_chain=(fn.qualname,),
                        ),
                    )
                else:
                    ref = scope.resolve_name(name, fn_scope_id)
                    if ref.kind == "global" and name not in scope.immutable_constants:
                        # Exclude class defs used only as annotations/constructors if stubbed
                        if name not in scope.class_bases:
                            _add_once(
                                summary.reads_global,
                                EffectWitness(
                                    code=ReasonCode.GLOBAL_READ,
                                    message=f"reads mutable global variable `{name}`",
                                    location=_loc(node),
                                    call_chain=(fn.qualname,),
                                ),
                            )

        # Subscript / attribute assignment or deletion (e.g. arr[0] = 1, obj.x = 2)
        if isinstance(node, (ast.Subscript, ast.Attribute)) and isinstance(
            node.ctx, (ast.Store, ast.Del)
        ):
            root_origins = _expr_origins(node.value, scope, fn_scope_id, env)
            _record_owner_mutation(root_origins, _loc(node), f"`{ast.unparse(node)}`")

        # Set iteration nondeterminism (order depends on hash seed / insertion history)
        if isinstance(node, (ast.For, ast.AsyncFor)):
            if _is_set_expr(node.iter, set_vars):
                _add_once(
                    summary.is_nondeterministic,
                    EffectWitness(
                        code=ReasonCode.NONDETERMINISTIC_OP,
                        message=f"iterates over unordered `set` `{ast.unparse(node.iter)}`",
                        location=_loc(node.iter),
                        call_chain=(fn.qualname,),
                    ),
                )
        if isinstance(node, ast.comprehension):
            if _is_set_expr(node.iter, set_vars):
                _add_once(
                    summary.is_nondeterministic,
                    EffectWitness(
                        code=ReasonCode.NONDETERMINISTIC_OP,
                        message=f"comprehension iterates over unordered `set` `{ast.unparse(node.iter)}`",
                        location=_loc(node.iter),
                        call_chain=(fn.qualname,),
                    ),
                )

        # CPU loop checks for @non_blocking
        if isinstance(node, ast.While):
            loop_has_await = _contains_await(node.body)
            anns = fn.loop_annotations.get(id(node))
            if not loop_has_await:
                if _is_unconditional_infinite_while(node):
                    _add_once(
                        summary.infinite_cpu_loop,
                        EffectWitness(
                            code=ReasonCode.UNBOUNDED_CPU_LOOP,
                            message="unbounded `while True` loop without `await`, `break`, or `return` blocks the event loop",
                            location=_loc(node),
                            call_chain=(fn.qualname,),
                        ),
                    )
                elif anns is None or not anns.decreases:
                    _add_once(
                        summary.unbounded_cpu_loop,
                        EffectWitness(
                            code=ReasonCode.UNBOUNDED_CPU_LOOP,
                            message="`while` loop without `await` lacks a `# decreases: <expr>` bound",
                            location=_loc(node),
                            suggestion="Add `# decreases: <int_expr>` or yield control with `await asyncio.sleep(0)`.",
                        ),
                    )

        # Calls (builtins, methods, workspace functions, private helpers, stubs)
        if isinstance(node, ast.Call):
            _process_call_effects(
                call=node,
                caller=fn,
                mod=mod,
                scope=scope,
                fn_scope_id=fn_scope_id,
                env=env,
                callgraph=callgraph,
                summaries=summaries,
                stubs=stubs,
                infer_private_helpers=infer_private_helpers,
                summary=summary,
                record_owner_mutation=_record_owner_mutation,
                add_once=_add_once,
            )

        stack.extend(ast.iter_child_nodes(node))

    return summary


def _process_call_effects(
    *,
    call: ast.Call,
    caller: ParsedFunction,
    mod: ParsedModule,
    scope: ModuleScope,
    fn_scope_id: int,
    env: dict[str, set[AliasOrigin]],
    callgraph: CallGraph,
    summaries: dict[str, EffectSummary],
    stubs: StubRegistry,
    infer_private_helpers: bool,
    summary: EffectSummary,
    record_owner_mutation: object,
    add_once: object,
) -> None:
    loc = SourceLocation.from_node(caller.filename, call)
    ref = scope.resolve_call(call.func, fn_scope_id)

    # 1. Direct container mutator method (e.g. arr.append(1))
    if ref.canonical in _MUTATING_CONTAINER_METHODS and isinstance(call.func, ast.Attribute):
        recv_origins = _expr_origins(call.func.value, scope, fn_scope_id, env)
        record_owner_mutation(recv_origins, loc, f"`{ast.unparse(call)}`")  # type: ignore[operator]
        return

    # 2. Local / workspace function
    callee_key: str | None = None
    if ref.local_func_node_id is not None:
        local_fn = mod.functions_by_id.get(ref.local_func_node_id)
        if local_fn is not None:
            callee_key = local_fn.canonical_name
    elif ref.canonical is not None and ref.canonical in callgraph.functions:
        callee_key = ref.canonical

    if callee_key is not None and callee_key in callgraph.functions:
        callee_fn, callee_mod = callgraph.functions[callee_key]
        same_module = callee_mod.filename == caller.filename
        if callee_fn.has_guarantees or (infer_private_helpers and same_module and callee_fn.is_private):
            _merge_callee_summary(
                caller=caller,
                callee_fn=callee_fn,
                callee_sum=summaries[callee_key],
                call=call,
                loc=loc,
                scope=scope,
                fn_scope_id=fn_scope_id,
                env=env,
                summary=summary,
                record_owner_mutation=record_owner_mutation,
                add_once=add_once,
            )
            return
        add_once(  # type: ignore[operator]
            summary.unknown_effects,
            EffectWitness(
                code=ReasonCode.MISSING_CALLEE_SPEC,
                message=f"calls unannotated function `{callee_fn.qualname}`",
                location=loc,
                suggestion=format_stub_hint(callee_fn.qualname),
            ),
        )
        return

    # 3. Stub lookup (bundled stdlib or user .guarantees.pyi)
    stub: StubEntry | None = stubs.lookup(ref.canonical)
    if stub is not None:
        _apply_stub_effects(
            caller=caller,
            stub=stub,
            loc=loc,
            call=call,
            scope=scope,
            fn_scope_id=fn_scope_id,
            env=env,
            summary=summary,
            record_owner_mutation=record_owner_mutation,
            add_once=add_once,
        )
        return

    # 4. Builtin exception constructor call (pure allocation)
    if ref.kind == "builtin" and ref.canonical is not None:
        from guarantees.analyzer.exceptions_hierarchy import (
            BUILTIN_EXCEPTION_NAMES,
            normalize_exc_name,
        )

        if normalize_exc_name(ref.canonical) in BUILTIN_EXCEPTION_NAMES:
            return

    # 5. Unknown external/dynamic callee
    label = ref.canonical or ast.unparse(call.func)
    add_once(  # type: ignore[operator]
        summary.unknown_effects,
        EffectWitness(
            code=ReasonCode.MISSING_CALLEE_SPEC,
            message=f"calls unannotated external function `{label}`",
            location=loc,
            suggestion=format_stub_hint(label),
        ),
    )


def _merge_callee_summary(
    *,
    caller: ParsedFunction,
    callee_fn: ParsedFunction,
    callee_sum: EffectSummary,
    call: ast.Call,
    loc: SourceLocation,
    scope: ModuleScope,
    fn_scope_id: int,
    env: dict[str, set[AliasOrigin]],
    summary: EffectSummary,
    record_owner_mutation: object,
    add_once: object,
) -> None:
    def _wrap(w: EffectWitness) -> EffectWitness:
        return EffectWitness(
            code=w.code,
            message=f"via `{callee_fn.qualname}`: {w.message}",
            location=loc,
            call_chain=(caller.qualname, *(w.call_chain or (callee_fn.qualname,))),
            suggestion=w.suggestion,
        )

    for w in callee_sum.reads_global:
        add_once(summary.reads_global, _wrap(w))  # type: ignore[operator]
    for w in callee_sum.writes_global:
        add_once(summary.writes_global, _wrap(w))  # type: ignore[operator]
    for w in callee_sum.reads_nonlocal:
        add_once(summary.reads_nonlocal, _wrap(w))  # type: ignore[operator]
    for w in callee_sum.writes_nonlocal:
        add_once(summary.writes_nonlocal, _wrap(w))  # type: ignore[operator]
    for w in callee_sum.performs_io:
        add_once(summary.performs_io, _wrap(w))  # type: ignore[operator]
    for w in callee_sum.is_impure:
        add_once(summary.is_impure, _wrap(w))  # type: ignore[operator]
    for w in callee_sum.is_blocking:
        add_once(summary.is_blocking, _wrap(w))  # type: ignore[operator]
    for w in callee_sum.is_nondeterministic:
        add_once(summary.is_nondeterministic, _wrap(w))  # type: ignore[operator]
    for w in callee_sum.infinite_cpu_loop:
        add_once(summary.infinite_cpu_loop, _wrap(w))  # type: ignore[operator]
    for w in callee_sum.unbounded_cpu_loop:
        add_once(summary.unbounded_cpu_loop, _wrap(w))  # type: ignore[operator]
    for w in callee_sum.unknown_effects:
        add_once(summary.unknown_effects, _wrap(w))  # type: ignore[operator]
    for w in callee_sum.mutates_unknown_owner:
        add_once(summary.mutates_unknown_owner, _wrap(w))  # type: ignore[operator]

    # Map callee mutated parameter indices back to caller argument origins!
    callee_params = callee_fn.param_names()
    offset = 1 if callee_fn.is_method and isinstance(call.func, ast.Attribute) else 0
    for pidx in callee_sum.mutates_param:
        arg_expr: ast.expr | None = None
        if offset == 1 and pidx == 0 and isinstance(call.func, ast.Attribute):
            arg_expr = call.func.value
        else:
            pos = pidx - offset
            if 0 <= pos < len(call.args):
                arg_expr = call.args[pos]
            elif pidx < len(callee_params):
                pname = callee_params[pidx]
                for kw in call.keywords:
                    if kw.arg == pname:
                        arg_expr = kw.value
                        break
        if arg_expr is not None:
            arg_origins = _expr_origins(arg_expr, scope, fn_scope_id, env)
            record_owner_mutation(  # type: ignore[operator]
                arg_origins, loc, f"call to `{callee_fn.qualname}()`"
            )


def _apply_stub_effects(
    *,
    caller: ParsedFunction,
    stub: StubEntry,
    loc: SourceLocation,
    call: ast.Call,
    scope: ModuleScope,
    fn_scope_id: int,
    env: dict[str, set[AliasOrigin]],
    summary: EffectSummary,
    record_owner_mutation: object,
    add_once: object,
) -> None:
    cname = stub.canonical_name
    if stub.has(GuaranteeKind.IO):
        add_once(  # type: ignore[operator]
            summary.performs_io,
            EffectWitness(
                code=ReasonCode.IO_CALL,
                message=f"calls I/O function `{cname}`",
                location=loc,
                call_chain=(caller.qualname, cname),
            ),
        )
    if stub.has(GuaranteeKind.BLOCKING):
        add_once(  # type: ignore[operator]
            summary.is_blocking,
            EffectWitness(
                code=ReasonCode.BLOCKING_CALL,
                message=f"calls synchronous blocking function `{cname}`",
                location=loc,
                call_chain=(caller.qualname, cname),
            ),
        )
    if stub.has(GuaranteeKind.NONDETERMINISTIC):
        add_once(  # type: ignore[operator]
            summary.is_nondeterministic,
            EffectWitness(
                code=ReasonCode.NONDETERMINISTIC_OP,
                message=f"calls nondeterministic function `{cname}`",
                location=loc,
                call_chain=(caller.qualname, cname),
            ),
        )
    if stub.has(GuaranteeKind.IMPURE):
        if isinstance(call.func, ast.Attribute) and stub.function.is_method:
            recv_origins = _expr_origins(call.func.value, scope, fn_scope_id, env)
            record_owner_mutation(recv_origins, loc, f"`{cname}()`")  # type: ignore[operator]
        else:
            add_once(  # type: ignore[operator]
                summary.is_impure,
                EffectWitness(
                    code=ReasonCode.IMPURE_CALL,
                    message=f"calls impure function `{cname}`",
                    location=loc,
                    call_chain=(caller.qualname, cname),
                ),
            )
    # If stub has NEITHER positive nor negative marker for IO/purity, stay conservative.
    has_pure = stub.has(GuaranteeKind.PURE)
    has_ro = stub.has(GuaranteeKind.READ_ONLY)
    has_no_io = stub.has(GuaranteeKind.NO_IO)
    has_nb = stub.has(GuaranteeKind.NON_BLOCKING)
    has_det = stub.has(GuaranteeKind.DETERMINISTIC)
    has_any_neg = (
        stub.has(GuaranteeKind.IO)
        or stub.has(GuaranteeKind.IMPURE)
        or stub.has(GuaranteeKind.BLOCKING)
        or stub.has(GuaranteeKind.NONDETERMINISTIC)
    )
    if not (has_pure or has_ro or has_no_io or has_nb or has_det or has_any_neg):
        add_once(  # type: ignore[operator]
            summary.unknown_effects,
            EffectWitness(
                code=ReasonCode.MISSING_CALLEE_SPEC,
                message=f"stub for `{cname}` does not declare purity/effect guarantees",
                location=loc,
                suggestion=f"Add `@pure`, `@no_io`, `@non_blocking`, or effect markers to `{cname}`.",
            ),
        )


def _propagate_aliases(
    stmts: list[ast.stmt],
    scope: ModuleScope,
    fn_scope_id: int,
    env: dict[str, set[AliasOrigin]],
    set_vars: set[str],
) -> None:
    stack: list[ast.AST] = list(stmts)
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        if isinstance(node, ast.Assign):
            rhs = _expr_origins(node.value, scope, fn_scope_id, env)
            rhs_is_set = _is_set_expr(node.value, set_vars)
            for tgt in node.targets:
                for name, _ in collect_target_names(tgt):
                    env.setdefault(name, set()).update(rhs)
                    if rhs_is_set and isinstance(tgt, ast.Name):
                        set_vars.add(name)
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            rhs = _expr_origins(node.value, scope, fn_scope_id, env)
            for name, _ in collect_target_names(node.target):
                env.setdefault(name, set()).update(rhs)
                if _is_set_expr(node.value, set_vars) and isinstance(node.target, ast.Name):
                    set_vars.add(name)
        elif isinstance(node, ast.NamedExpr):
            rhs = _expr_origins(node.value, scope, fn_scope_id, env)
            env.setdefault(node.target.id, set()).update(rhs)
        elif isinstance(node, (ast.For, ast.AsyncFor)):
            iter_orig = _expr_origins(node.iter, scope, fn_scope_id, env)
            for name, _ in collect_target_names(node.target):
                env.setdefault(name, set()).update(iter_orig)
        stack.extend(ast.iter_child_nodes(node))


def _expr_origins(
    expr: ast.AST,
    scope: ModuleScope,
    fn_scope_id: int,
    env: dict[str, set[AliasOrigin]],
) -> set[AliasOrigin]:
    if isinstance(expr, ast.Constant):
        return {AliasOrigin("local", f"const_{id(expr)}")}
    if isinstance(expr, (ast.List, ast.Dict, ast.Set, ast.Tuple, ast.ListComp, ast.DictComp, ast.SetComp)):
        return {AliasOrigin("local", f"lit_{id(expr)}")}
    if isinstance(expr, ast.Name):
        if expr.id in env:
            return set(env[expr.id])
        fn_sc = scope.scopes[fn_scope_id]
        if expr.id in fn_sc.free_vars or expr.id in fn_sc.nonlocals_declared:
            return {AliasOrigin("nonlocal", expr.id)}
        ref = scope.resolve_name(expr.id, fn_scope_id)
        if ref.kind == "global":
            return {AliasOrigin("global", expr.id)}
        if ref.kind == "param":
            return {AliasOrigin("param", expr.id)}
        return {AliasOrigin("local", f"var_{expr.id}")}
    if isinstance(expr, ast.Subscript):
        if isinstance(expr.slice, ast.Slice):
            # Slicing a list/tuple/str allocates a new shallow container
            return {AliasOrigin("local", f"slice_{id(expr)}")}
        return _expr_origins(expr.value, scope, fn_scope_id, env)
    if isinstance(expr, ast.Attribute):
        return _expr_origins(expr.value, scope, fn_scope_id, env)
    if isinstance(expr, ast.IfExp):
        return _expr_origins(expr.body, scope, fn_scope_id, env) | _expr_origins(
            expr.orelse, scope, fn_scope_id, env
        )
    if isinstance(expr, ast.Call):
        ref = scope.resolve_call(expr.func, fn_scope_id)
        if ref.canonical in _FRESH_CONSTRUCTORS:
            return {AliasOrigin("local", f"call_{id(expr)}")}
        combined: set[AliasOrigin] = set()
        for arg in expr.args:
            combined.update(_expr_origins(arg, scope, fn_scope_id, env))
        for kw in expr.keywords:
            combined.update(_expr_origins(kw.value, scope, fn_scope_id, env))
        if isinstance(expr.func, ast.Attribute):
            combined.update(_expr_origins(expr.func.value, scope, fn_scope_id, env))
        return combined or {AliasOrigin("unknown", ast.unparse(expr))}
    return {AliasOrigin("local", f"expr_{id(expr)}")}


def _is_set_expr(node: ast.AST, set_vars: set[str]) -> bool:
    if isinstance(node, (ast.Set, ast.SetComp)):
        return True
    if isinstance(node, ast.Name) and node.id in set_vars:
        return True
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "set":
        return True
    return False


def _contains_await(stmts: list[ast.stmt]) -> bool:
    stack: list[ast.AST] = list(stmts)
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        if isinstance(node, (ast.Await, ast.AsyncFor, ast.AsyncWith)):
            return True
        stack.extend(ast.iter_child_nodes(node))
    return False


def _is_unconditional_infinite_while(node: ast.While) -> bool:
    if not (isinstance(node.test, ast.Constant) and bool(node.test.value) is True):
        return False
    stack: list[ast.AST] = list(node.body)
    while stack:
        cur = stack.pop()
        if isinstance(cur, (ast.While, ast.For, ast.AsyncFor, ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        if isinstance(cur, (ast.Break, ast.Return, ast.Raise)):
            return False
        stack.extend(ast.iter_child_nodes(cur))
    return True
