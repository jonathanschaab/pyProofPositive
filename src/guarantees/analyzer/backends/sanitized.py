"""Forward SSACFG must-sanitization analysis for ``@sanitized``."""

from __future__ import annotations

import ast
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import IntEnum

from guarantees.analyzer.callgraph import CallGraph
from guarantees.analyzer.ir import (
    AssertInstr,
    AssignInstr,
    AttrSetInstr,
    AugAssignInstr,
    BoolType,
    BranchInstr,
    BytesType,
    DeleteInstr,
    DictType,
    ExceptMatchInstr,
    ExprInstr,
    FloatType,
    ForIterStepInstr,
    FrozenSetType,
    FuncOrClassDefInstr,
    ImportInstr,
    IndexSetInstr,
    IntType,
    JumpInstr,
    ListType,
    MatchCaseInstr,
    NoneType,
    PhiInstr,
    RaiseInstr,
    ReturnInstr,
    SSACFG,
    ScopeDeclInstr,
    SetType,
    StrType,
    TryPopInstr,
    TryPushInstr,
    TupleType,
    UnpackAssignInstr,
    UnpackTarget,
    UnsupportedStmtInstr,
    WithEnterInstr,
    WithExitInstr,
)
from guarantees.analyzer.lowering import MUTATING_CONTAINER_METHODS, lower_to_ssa
from guarantees.analyzer.parser import ParsedFunction, ParsedGuarantee, ParsedModule
from guarantees.analyzer.results import (
    CheckResult,
    Counterexample,
    Hint,
    Outcome,
    ProofBasis,
    ReasonCode,
    SourceLocation,
)
from guarantees.analyzer.scope import ModuleScope, ScopeInfo, collect_target_names, extract_attr_chain
from guarantees.analyzer.stubs import StubRegistry
from guarantees.specs import GuaranteeKind

_MAX_WORKLIST_FACTOR = 24
_MIN_WORKLIST_STEPS = 128
_MAX_MEMO_ENTRIES = 256
_MAX_REC_ROUNDS = 16
_BUILTIN_CONTAINER_TYPES: frozenset[str] = frozenset({"list", "dict", "set", "bytearray"})

# Pure boolean / integer inspectors whose return values carry no raw text from the argument.
_NON_STRING_INSPECTORS: frozenset[str] = frozenset(
    {
        "builtins.len",
        "builtins.bool",
        "builtins.isinstance",
        "builtins.issubclass",
        "builtins.callable",
        "str.isdigit",
        "builtins.str.isdigit",
        "str.isalpha",
        "builtins.str.isalpha",
        "str.isalnum",
        "builtins.str.isalnum",
        "str.isascii",
        "builtins.str.isascii",
        "str.startswith",
        "builtins.str.startswith",
        "str.endswith",
        "builtins.str.endswith",
        "str.find",
        "builtins.str.find",
        "list.count",
        "builtins.list.count",
        "list.index",
        "builtins.list.index",
    }
)

_NON_TEXT_TYPE_CLASSES = (
    ListType,
    TupleType,
    SetType,
    FrozenSetType,
    DictType,
    IntType,
    FloatType,
    BoolType,
    NoneType,
)
_NON_TEXT_TYPE_NAMES: frozenset[str] = frozenset(
    {
        "list",
        "tuple",
        "set",
        "frozenset",
        "dict",
        "int",
        "float",
        "bool",
        "None",
        "List",
        "Tuple",
        "Set",
        "FrozenSet",
        "Dict",
    }
)
_NON_TEXT_BUILTIN_CONSTRUCTORS: frozenset[str] = frozenset(
    {
        "builtins.list",
        "builtins.tuple",
        "builtins.set",
        "builtins.frozenset",
        "builtins.dict",
        "builtins.range",
        "builtins.enumerate",
        "builtins.zip",
        "builtins.reversed",
        "builtins.sorted",
    }
)

from guarantees.analyzer.cost_model import CALLBACK_KWARGS as _CALLBACK_KWARGS


class _SanState(IntEnum):
    """Must-sanitization lattice: CLEAN < SANITIZED < UNSANITIZED."""

    CLEAN = 0
    SANITIZED = 1
    UNSANITIZED = 2


def _join_san(a: _SanState, b: _SanState) -> _SanState:
    return a if a >= b else b


def _demote_sanitized(st: _SanState) -> _SanState:
    """Demote ``SANITIZED`` back to ``UNSANITIZED`` across mutating or unescaping transforms."""
    return _SanState.UNSANITIZED if st is _SanState.SANITIZED else st


def _is_identity_format_spec(spec: ast.expr) -> bool:
    """Return True only when ``spec`` is a constant empty or ``'s'`` format specification."""
    if isinstance(spec, ast.Constant) and isinstance(spec.value, str):
        return spec.value in ("", "s")
    if isinstance(spec, ast.JoinedStr):
        parts: list[str] = []
        for part in spec.values:
            if not (isinstance(part, ast.Constant) and isinstance(part.value, str)):
                return False
            parts.append(part.value)
        return "".join(parts) in ("", "s")
    return False


@dataclass(frozen=True, slots=True)
class _SanVal:
    state: _SanState
    cells: frozenset[str] = frozenset()
    is_text: bool = False
    may_text: bool = True


@dataclass(frozen=True, slots=True)
class _SanBlockState:
    vars_state: tuple[tuple[str, _SanState], ...]
    var_cells: tuple[tuple[str, frozenset[str]], ...]
    cell_state: tuple[tuple[str, _SanState], ...]
    global_state: tuple[tuple[str, _SanState], ...]
    var_may_text: frozenset[str] = frozenset()
    var_non_text: frozenset[str] = frozenset()


@dataclass
class _SanSummary:
    ret_state: _SanState = _SanState.CLEAN
    mutated_arg_states: dict[int, _SanState] = field(default_factory=dict)
    out_globals: dict[str, _SanState] = field(default_factory=dict)
    ret_may_text: bool = True

    def key_tuple(self) -> tuple[object, ...]:
        return (
            self.ret_state,
            tuple(sorted(self.mutated_arg_states.items())),
            tuple(sorted(self.out_globals.items())),
            self.ret_may_text,
        )


@dataclass
class _SanRunContext:
    """Shared inter-procedural context threaded explicitly across all helpers."""

    target_sink: str
    callgraph: CallGraph
    stubs: StubRegistry
    cfg_cache: dict[str, SSACFG]
    violations: list[tuple[SourceLocation, str, tuple[str, ...]]] = field(default_factory=list)
    seen_violations: set[tuple[str, int, int, str]] = field(default_factory=set)
    inconclusives: list[Hint] = field(default_factory=list)
    seen_inconclusives: set[tuple[str, int, str]] = field(default_factory=set)
    memo: dict[tuple[object, ...], _SanSummary] = field(default_factory=dict)
    active_sigs: set[tuple[object, ...]] = field(default_factory=set)
    revisited_sigs: set[tuple[object, ...]] = field(default_factory=set)
    sinks_reached: int = 0
    other_sinks_reached: set[str] = field(default_factory=set)

    def get_cfg(self, key: str, fn: ParsedFunction, mod: ParsedModule) -> SSACFG:
        existing = self.cfg_cache.get(key)
        if existing is not None:
            return existing
        built = lower_to_ssa(fn, mod)
        self.cfg_cache[key] = built
        return built

    def record_violation(self, loc: SourceLocation, sink_name: str, path: tuple[str, ...]) -> None:
        vk = (loc.file, loc.line, loc.col, sink_name)
        if vk not in self.seen_violations:
            self.seen_violations.add(vk)
            self.violations.append((loc, sink_name, path))

    def record_inconclusive(self, hint: Hint) -> None:
        hk = (hint.code.value, hint.location.line, hint.message)
        if hk not in self.seen_inconclusives:
            self.seen_inconclusives.add(hk)
            self.inconclusives.append(hint)


def _pack_san_map(m: Mapping[str, _SanState]) -> tuple[tuple[str, _SanState], ...]:
    return tuple(sorted((k, v) for k, v in m.items() if v is not _SanState.CLEAN))


def _pack_cells(m: Mapping[str, frozenset[str]]) -> tuple[tuple[str, frozenset[str]], ...]:
    return tuple(sorted((k, v) for k, v in m.items() if v))


def _join_block_state(a: _SanBlockState, b: _SanBlockState) -> _SanBlockState:
    if a == b:
        return a
    vs: dict[str, _SanState] = dict(a.vars_state)
    for k, v in b.vars_state:
        vs[k] = _join_san(vs.get(k, _SanState.CLEAN), v)
    vc: dict[str, frozenset[str]] = dict(a.var_cells)
    for k, c in b.var_cells:
        vc[k] = vc.get(k, frozenset()) | c
    cs: dict[str, _SanState] = dict(a.cell_state)
    for k, v in b.cell_state:
        cs[k] = _join_san(cs.get(k, _SanState.CLEAN), v)
    gs: dict[str, _SanState] = dict(a.global_state)
    for k, v in b.global_state:
        gs[k] = _join_san(gs.get(k, _SanState.CLEAN), v)
    return _SanBlockState(
        vars_state=_pack_san_map(vs),
        var_cells=_pack_cells(vc),
        cell_state=_pack_san_map(cs),
        global_state=_pack_san_map(gs),
        var_may_text=a.var_may_text | b.var_may_text,
        var_non_text=a.var_non_text | b.var_non_text,
    )


def _resolve_workspace_target(
    ref: object, mod: ParsedModule, callgraph: CallGraph
) -> tuple[str, ParsedFunction, ParsedModule] | None:
    node_id = getattr(ref, "local_func_node_id", None)
    if node_id is not None:
        local_fn = mod.functions_by_id.get(node_id)
        if local_fn is not None:
            k = callgraph.key_for_function(local_fn)
            if k in callgraph.functions:
                f_obj, m_obj = callgraph.functions[k]
                return (k, f_obj, m_obj)
            return (k, local_fn, mod)
    canon = getattr(ref, "canonical", None)
    if canon is not None:
        k = callgraph.canonical_to_key.get(canon, canon)
        if k in callgraph.functions:
            f_obj, m_obj = callgraph.functions[k]
            return (k, f_obj, m_obj)
    return None


def _is_unbound_method_call(call: ast.Call, scope: ModuleScope, scope_id: int) -> bool:
    if not isinstance(call.func, ast.Attribute):
        return False
    base = call.func.value
    if isinstance(base, ast.Name):
        bref = scope.resolve_name(base.id, scope_id)
        if bref.kind == "builtin" and base.id in _BUILTIN_CONTAINER_TYPES:
            return True
        if bref.kind == "global" and base.id in scope.class_scope_ids:
            return True
    chain = extract_attr_chain(base)
    if chain is not None and len(chain) == 2:
        if scope.resolve_name(chain[0], scope_id).canonical == "builtins" and chain[1] in _BUILTIN_CONTAINER_TYPES:
            return True
    return False


def _is_unbound_str_method_call(call: ast.Call, scope: ModuleScope, scope_id: int) -> bool:
    if not isinstance(call.func, ast.Attribute):
        return False
    if scope.resolve_call(call.func.value, scope_id).canonical == "builtins.str":
        return True
    return _is_unbound_method_call(call, scope, scope_id)


def _html_escape_quotes_enabled(call: ast.Call) -> bool:
    """Return True only when ``html.escape`` provably keeps ``quote=True`` enabled."""
    if any(isinstance(a, ast.Starred) for a in call.args):
        return False
    if any(kw.arg is None for kw in call.keywords):
        return False
    if len(call.args) > 2:
        return False
    quote_kw = [kw.value for kw in call.keywords if kw.arg == "quote"]
    if len(quote_kw) > 1:
        return False
    if any(kw.arg not in ("s", "quote") for kw in call.keywords):
        return False
    has_pos_quote = len(call.args) == 2
    if has_pos_quote and quote_kw:
        return False
    if not has_pos_quote and not quote_kw:
        return True  # Default parameter is quote=True.
    quote_expr = call.args[1] if has_pos_quote else quote_kw[0]
    return isinstance(quote_expr, ast.Constant) and quote_expr.value is True


def _sanitizer_call_preconditions_met(
    stub_canonical: str,
    target_sink: str,
    call: ast.Call,
    *,
    is_builtin_stub: bool,
) -> bool:
    """Return True when builtin sanitizer arguments satisfy the contract's preconditions."""
    if is_builtin_stub and stub_canonical == "html.escape" and target_sink == "html":
        return _html_escape_quotes_enabled(call)
    return True


def _sanitizer_cleaned_param_indices(
    target_fn: ParsedFunction, target_sink: str
) -> set[int] | None:
    """Return the set of 0-based explicit parameter indices sanitized for ``target_sink``."""
    matching = [
        g for g in target_fn.get_guarantees(GuaranteeKind.SANITIZER) if g.sink == target_sink
    ]
    if not matching:
        return None
    params = target_fn.param_names()
    start = 1 if target_fn.has_implicit_receiver() else 0
    indices: set[int] = set()
    for g in matching:
        sel = g.sanitizer_arg
        if sel is None:
            if start < len(params):
                indices.add(start)
        elif isinstance(sel, int):
            idx = start + sel
            if 0 <= idx < len(params):
                indices.add(idx)
        elif isinstance(sel, str):
            if sel in params:
                indices.add(params.index(sel))
    return indices


def _apply_sanitizer_return_state(
    *,
    target_fn: ParsedFunction,
    cleaned_indices: set[int],
    call: ast.Call,
    is_bound: bool,
    recv_state: _SanState,
    arg_states: list[_SanState],
    kw_states: Mapping[str, _SanState],
    extra_kw_state: _SanState,
) -> _SanState:
    """Sanitize only the explicitly designated argument; preserve UNSANITIZED from all others."""
    offset = 1 if is_bound else 0
    params = target_fn.param_names()
    has_star = any(isinstance(a, ast.Starred) for a in call.args)
    has_dstar = extra_kw_state is not _SanState.CLEAN or any(kw.arg is None for kw in call.keywords)

    out = _SanState.CLEAN

    def _clean(st: _SanState) -> _SanState:
        return _SanState.SANITIZED if st is not _SanState.CLEAN else _SanState.CLEAN

    # Receiver (for bound methods).
    if is_bound:
        out = _join_san(out, _clean(recv_state) if 0 in cleaned_indices else _demote_sanitized(recv_state))

    # Positional arguments.
    first_star = next(
        (i for i, a in enumerate(call.args) if isinstance(a, ast.Starred)), len(call.args)
    )
    for i, st in enumerate(arg_states):
        pidx = i + offset
        if i < first_star and pidx in cleaned_indices:
            out = _join_san(out, _clean(st))
        else:
            out = _join_san(out, _demote_sanitized(st))

    # Keyword arguments.
    pidx_by_name = {name: i for i, name in enumerate(params)}
    for kname, st in kw_states.items():
        pidx = pidx_by_name.get(kname, -1)
        if not has_star and pidx in cleaned_indices:
            out = _join_san(out, _clean(st))
        else:
            out = _join_san(out, _demote_sanitized(st))

    # Unpacked **kwargs cannot safely be attributed solely to the sanitized parameter.
    if has_dstar:
        out = _join_san(out, _demote_sanitized(extra_kw_state))
    return out


def check_sanitized(
    fn: ParsedFunction,
    mod: ParsedModule,
    spec: ParsedGuarantee,
    callgraph: CallGraph,
    stubs: StubRegistry,
    *,
    cfg: SSACFG | None = None,
    cfgs: Mapping[str, SSACFG] | None = None,
) -> CheckResult:
    """Forward SSACFG must-analysis verifying every path from ``arg`` to ``sink`` is sanitized."""
    if mod.scope is None:
        return CheckResult(
            function=fn.name,
            qualname=fn.qualname,
            guarantee="sanitized",
            outcome=Outcome.INCONCLUSIVE,
            proof_basis=ProofBasis.UNPROVEN_SUBSET,
            reason_code=ReasonCode.UNSUPPORTED_CONSTRUCT,
            message=f"Cannot verify @sanitized: missing lexical scope for `{fn.qualname}`.",
            location=spec.location,
            hints=(
                Hint(
                    code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                    message="Module scope is unavailable.",
                    location=spec.location,
                    suggestion="Fix syntax/parse errors before running sanitization analysis.",
                ),
            ),
        )

    arg = spec.sanitized_arg or ""
    target_sink = spec.sink or ""
    all_params = list(fn.param_names())
    if fn.node.args.vararg is not None:
        all_params.append(fn.node.args.vararg.arg)
    if fn.node.args.kwarg is not None:
        all_params.append(fn.node.args.kwarg.arg)

    if arg not in all_params:
        return CheckResult(
            function=fn.name,
            qualname=fn.qualname,
            guarantee="sanitized",
            outcome=Outcome.INCONCLUSIVE,
            proof_basis=ProofBasis.UNPROVEN_SUBSET,
            reason_code=ReasonCode.UNKNOWN_PARAM,
            message=f"Cannot verify @sanitized: parameter `{arg}` not found in `{fn.qualname}`.",
            location=spec.location,
            hints=(
                Hint(
                    code=ReasonCode.UNKNOWN_PARAM,
                    message=f"Unknown parameter `{arg}`.",
                    location=spec.location,
                    suggestion=f"Use one of the function parameters: {all_params}.",
                ),
            ),
        )

    fn_key = callgraph.key_for_function(fn)
    cfg_cache: dict[str, SSACFG] = dict(cfgs) if cfgs is not None else {}
    if cfg is not None:
        cfg_cache[fn_key] = cfg

    ctx = _SanRunContext(
        target_sink=target_sink,
        callgraph=callgraph,
        stubs=stubs,
        cfg_cache=cfg_cache,
    )
    init_args = {p: (_SanState.UNSANITIZED if p == arg else _SanState.CLEAN) for p in all_params}
    _analyze_san_function(
        fn_key=fn_key,
        fn=fn,
        mod=mod,
        arg_states=init_args,
        init_globals={},
        path=(fn.qualname,),
        ctx=ctx,
    )

    if ctx.violations:
        loc, sink_name, branch_path = ctx.violations[0]
        return CheckResult(
            function=fn.name,
            qualname=fn.qualname,
            guarantee="sanitized",
            outcome=Outcome.REFUTED,
            proof_basis=ProofBasis.COUNTEREXAMPLE_STATIC,
            reason_code=ReasonCode.UNSANITIZED_SINK,
            message=(
                f"Refuted @sanitized(arg={arg!r}, sink={target_sink!r}): unsanitized value "
                f"reaches `{sink_name}` on line {loc.line}."
            ),
            location=loc,
            counterexample=Counterexample(branch_path=branch_path),
        )

    if ctx.inconclusives:
        first = ctx.inconclusives[0]
        return CheckResult(
            function=fn.name,
            qualname=fn.qualname,
            guarantee="sanitized",
            outcome=Outcome.INCONCLUSIVE,
            proof_basis=ProofBasis.UNPROVEN_SUBSET,
            reason_code=first.code,
            message=f"Cannot verify @sanitized(arg={arg!r}, sink={target_sink!r}): {first.message}",
            location=first.location,
            hints=tuple(ctx.inconclusives),
        )

    if ctx.sinks_reached == 0:
        if ctx.other_sinks_reached:
            other_sinks = sorted(ctx.other_sinks_reached)
            other_str = ", ".join(repr(s) for s in other_sinks)
            hint = Hint(
                code=ReasonCode.INVALID_SPEC,
                message=(
                    f"No reachable call sites annotated with `@sink({target_sink!r})` were found "
                    f"in `{fn.qualname}` (verified vacuously); reached other sink kind(s): {other_str}."
                ),
                location=spec.location,
                suggestion=(
                    f"Verify whether `@sanitized(arg={arg!r}, sink=...)` should target {other_str} "
                    f"or decorate the intended {target_sink!r} sink with `@sink({target_sink!r})`."
                ),
            )
            return CheckResult(
                function=fn.name,
                qualname=fn.qualname,
                guarantee="sanitized",
                outcome=Outcome.VERIFIED,
                proof_basis=ProofBasis.DEDUCTIVE_EFFECT,
                message=(
                    f"Verified @sanitized(arg={arg!r}, sink={target_sink!r}) for `{fn.qualname}` "
                    f"(note: 0 reachable `{target_sink}` sink call sites matched; "
                    f"reached other sink kind(s): {other_str})."
                ),
                location=spec.location,
                hints=(hint,),
                details={
                    "sinks_reached": 0,
                    "vacuous": True,
                    "other_sinks_reached": other_sinks,
                },
            )
        hint = Hint(
            code=ReasonCode.INVALID_SPEC,
            message=(
                f"No reachable call sites annotated with `@sink({target_sink!r})` were found "
                f"in `{fn.qualname}` (verified vacuously)."
            ),
            location=spec.location,
            suggestion=(
                f"Check sink name {target_sink!r} for typos or decorate the target sink "
                f"function/stub with `@sink({target_sink!r})`."
            ),
        )
        return CheckResult(
            function=fn.name,
            qualname=fn.qualname,
            guarantee="sanitized",
            outcome=Outcome.VERIFIED,
            proof_basis=ProofBasis.DEDUCTIVE_EFFECT,
            message=(
                f"Verified @sanitized(arg={arg!r}, sink={target_sink!r}) for `{fn.qualname}` "
                "(note: 0 reachable sink call sites matched)."
            ),
            location=spec.location,
            hints=(hint,),
            details={"sinks_reached": 0, "vacuous": True},
        )

    return CheckResult(
        function=fn.name,
        qualname=fn.qualname,
        guarantee="sanitized",
        outcome=Outcome.VERIFIED,
        proof_basis=ProofBasis.DEDUCTIVE_EFFECT,
        message=f"Verified @sanitized(arg={arg!r}, sink={target_sink!r}) for `{fn.qualname}`.",
        location=spec.location,
        details={"sinks_reached": ctx.sinks_reached},
    )


def _analyze_san_function(
    *,
    fn_key: str,
    fn: ParsedFunction,
    mod: ParsedModule,
    arg_states: Mapping[str, _SanState],
    init_globals: Mapping[str, _SanState],
    path: tuple[str, ...],
    ctx: _SanRunContext,
) -> _SanSummary:
    if mod.scope is None:
        ctx.record_inconclusive(
            Hint(
                code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                message=f"callee `{fn.qualname}` lacks scope information",
                location=fn.location,
                suggestion="Fix parse errors in the callee module.",
            )
        )
        return _SanSummary(ret_state=_SanState.UNSANITIZED)

    sig = (
        fn_key,
        tuple(sorted((k, int(v)) for k, v in arg_states.items() if v is not _SanState.CLEAN)),
        tuple(sorted((k, int(v)) for k, v in init_globals.items() if v is not _SanState.CLEAN)),
    )
    if sig in ctx.active_sigs:
        ctx.revisited_sigs.add(sig)
        return ctx.memo.get(sig, _SanSummary())
    if sig in ctx.memo:
        return ctx.memo[sig]
    if len(ctx.memo) >= _MAX_MEMO_ENTRIES:
        ctx.record_inconclusive(
            Hint(
                code=ReasonCode.SOLVER_UNKNOWN,
                message=f"inter-procedural sanitization context limit ({_MAX_MEMO_ENTRIES}) exceeded at `{fn.qualname}`",
                location=fn.location,
                suggestion="Annotate helper functions with explicit `@sanitizer` / `@sink` decorators.",
            )
        )
        return _SanSummary(ret_state=_SanState.UNSANITIZED)

    ctx.memo[sig] = _SanSummary()
    ctx.active_sigs.add(sig)
    try:
        prev_key = ctx.memo[sig].key_tuple()
        converged_rec = False
        for _ in range(_MAX_REC_ROUNDS):
            ctx.revisited_sigs.discard(sig)
            summary = _run_san_cfg(
                fn_key=fn_key,
                fn=fn,
                mod=mod,
                arg_states=arg_states,
                init_globals=init_globals,
                path=path,
                ctx=ctx,
            )
            ctx.memo[sig] = summary
            new_key = summary.key_tuple()
            if sig not in ctx.revisited_sigs or new_key == prev_key:
                converged_rec = True
                break
            prev_key = new_key
        if not converged_rec:
            ctx.record_inconclusive(
                Hint(
                    code=ReasonCode.SOLVER_UNKNOWN,
                    message=f"recursive sanitization summary for `{fn.qualname}` did not converge",
                    location=fn.location,
                    suggestion="Break mutual recursion or annotate the helper explicitly.",
                )
            )
        return ctx.memo[sig]
    finally:
        ctx.active_sigs.discard(sig)


def _run_san_cfg(
    *,
    fn_key: str,
    fn: ParsedFunction,
    mod: ParsedModule,
    arg_states: Mapping[str, _SanState],
    init_globals: Mapping[str, _SanState],
    path: tuple[str, ...],
    ctx: _SanRunContext,
) -> _SanSummary:
    assert mod.scope is not None
    scope = mod.scope
    fn_sid = id(fn.node)
    fn_scope: ScopeInfo = scope.get_scope(fn.node)
    cfg = ctx.get_cfg(fn_key, fn, mod)
    rpo = cfg.rpo_blocks(include_exceptions=True)
    if not rpo:
        return _SanSummary()

    rpo_rank = {bb.id: i for i, bb in enumerate(rpo)}
    param_names = fn.param_names()
    param_idx = {p: i for i, p in enumerate(param_names)}

    init_vs: dict[str, _SanState] = {}
    init_vc: dict[str, frozenset[str]] = {}
    init_cs: dict[str, _SanState] = {}
    for pname, st in arg_states.items():
        cid = f"param:{pname}"
        init_vc[pname] = frozenset({cid})
        if st is not _SanState.CLEAN:
            init_vs[pname] = st
            init_cs[cid] = st

    max_steps = max(_MIN_WORKLIST_STEPS, len(rpo) * _MAX_WORKLIST_FACTOR)
    steps = 0
    converged = True

    ret_state = _SanState.CLEAN
    ret_may_text = False
    out_mut_args: dict[int, _SanState] = {}
    out_globals: dict[str, _SanState] = dict(init_globals)

    def _is_text_name(name: str, *, param_only: bool = False) -> bool:
        pt = cfg.param_types.get(name)
        if isinstance(pt, (StrType, BytesType)):
            return True
        raw = fn_scope.param_types.get(name) if param_only else (
            fn_scope.param_types.get(name) or fn_scope.var_types.get(name)
        )
        return raw in ("str", "bytes", "builtins.str", "builtins.bytes")

    def _is_known_non_text_name(name: str, *, param_only: bool = False) -> bool:
        pt = cfg.param_types.get(name)
        if isinstance(pt, _NON_TEXT_TYPE_CLASSES):
            return True
        raw = fn_scope.param_types.get(name) if param_only else (
            fn_scope.param_types.get(name) or fn_scope.var_types.get(name)
        )
        if not raw or "|" in raw or raw == "<ambiguous>":
            return False
        base = raw.split("[", 1)[0].strip()
        if base.startswith("builtins."):
            base = base[len("builtins.") :]
        elif base.startswith("typing."):
            base = base[len("typing.") :]
        return base in _NON_TEXT_TYPE_NAMES

    init_vt_may: set[str] = set()
    init_vt_non: set[str] = set()
    for pname in fn.param_names():
        if _is_text_name(pname, param_only=True):
            init_vt_may.add(pname)
        elif _is_known_non_text_name(pname, param_only=True):
            init_vt_non.add(pname)
        else:
            init_vt_may.add(pname)
            init_vt_non.add(pname)

    init_block_state = _SanBlockState(
        vars_state=_pack_san_map(init_vs),
        var_cells=_pack_cells(init_vc),
        cell_state=_pack_san_map(init_cs),
        global_state=_pack_san_map(init_globals),
        var_may_text=frozenset(init_vt_may),
        var_non_text=frozenset(init_vt_non),
    )

    in_states: dict[int, _SanBlockState] = {cfg.entry_id: init_block_state}
    worklist: list[int] = [cfg.entry_id]
    queued: set[int] = {cfg.entry_id}

    def _global_key(name: str, scope_id: int) -> str | None:
        if name in fn_scope.globals_declared:
            return f"{mod.module_name}.{name}"
        if name in fn_scope.nonlocals_declared or name in fn_scope.free_vars:
            return f"{mod.module_name}.<nonlocal>.{name}"
        ref = scope.resolve_name(name, scope_id)
        if ref.kind == "global":
            return f"{mod.module_name}.{name}"
        if ref.kind == "import" and ref.canonical is not None:
            return ref.canonical
        return None

    def _read_cells_state(cells: frozenset[str], cs: Mapping[str, _SanState], gs: Mapping[str, _SanState]) -> _SanState:
        st = _SanState.CLEAN
        for cid in cells:
            st = _join_san(st, cs.get(cid, _SanState.CLEAN))
            if cid.startswith("global:"):
                st = _join_san(st, gs.get(cid[len("global:") :], _SanState.CLEAN))
        return st

    def _taint_cells(
        cells: frozenset[str],
        st: _SanState,
        cs: dict[str, _SanState],
        gs: dict[str, _SanState],
    ) -> None:
        if st is _SanState.CLEAN:
            return
        for cid in cells:
            cs[cid] = _join_san(cs.get(cid, _SanState.CLEAN), st)
            if cid.startswith("global:"):
                gk = cid[len("global:") :]
                gs[gk] = _join_san(gs.get(gk, _SanState.CLEAN), st)
                out_globals[gk] = _join_san(out_globals.get(gk, _SanState.CLEAN), st)
            elif cid.startswith("param:"):
                pname = cid[len("param:") :]
                pi = param_idx.get(pname)
                if pi is not None:
                    out_mut_args[pi] = _join_san(out_mut_args.get(pi, _SanState.CLEAN), st)

    def _bind_local(
        name: str,
        val: _SanVal,
        vs: dict[str, _SanState],
        vc: dict[str, frozenset[str]],
        cs: dict[str, _SanState],
        gs: dict[str, _SanState],
        vt_may: set[str],
        vt_non: set[str],
        *,
        is_synthetic: bool = False,
    ) -> None:
        if not is_synthetic:
            if name in fn_scope.globals_declared:
                gk = f"{mod.module_name}.{name}"
                gs[gk] = val.state
                out_globals[gk] = _join_san(out_globals.get(gk, _SanState.CLEAN), val.state)
                cs[f"global:{gk}"] = _join_san(cs.get(f"global:{gk}", _SanState.CLEAN), val.state)
                return
            if name in fn_scope.nonlocals_declared:
                gk = f"{mod.module_name}.<nonlocal>.{name}"
                gs[gk] = val.state
                out_globals[gk] = _join_san(out_globals.get(gk, _SanState.CLEAN), val.state)
                cs[f"global:{gk}"] = _join_san(cs.get(f"global:{gk}", _SanState.CLEAN), val.state)
                return
        if val.state is _SanState.CLEAN:
            vs.pop(name, None)
        else:
            vs[name] = val.state
        if val.cells:
            vc[name] = val.cells
        else:
            vc.pop(name, None)
        if val.is_text:
            vt_may.add(name)
            vt_non.discard(name)
        elif val.may_text:
            vt_may.add(name)
            vt_non.add(name)
        else:
            vt_may.discard(name)
            vt_non.add(name)

    def _mutate_target_ast(
        tgt: ast.AST,
        rhs: _SanVal,
        vs: dict[str, _SanState],
        vc: dict[str, frozenset[str]],
        cs: dict[str, _SanState],
        gs: dict[str, _SanState],
        scope_id: int,
        vt_may: set[str],
        vt_non: set[str],
        *,
        is_aug: bool = False,
        demote_lhs: bool = False,
    ) -> None:
        if isinstance(tgt, ast.Name):
            if is_aug:
                prev_val = _lookup_name(tgt.id, vs, vc, cs, gs, scope_id, vt_may, vt_non)
                lhs_state = _demote_sanitized(prev_val.state) if demote_lhs else prev_val.state
                merged = _join_san(lhs_state, rhs.state)
                _taint_cells(prev_val.cells, merged, cs, gs)
                _bind_local(
                    tgt.id,
                    _SanVal(
                        merged,
                        prev_val.cells | rhs.cells,
                        prev_val.is_text or rhs.is_text,
                        prev_val.is_text or prev_val.may_text or rhs.is_text or rhs.may_text,
                    ),
                    vs, vc, cs, gs, vt_may, vt_non,
                )
            else:
                _bind_local(tgt.id, rhs, vs, vc, cs, gs, vt_may, vt_non)
            return
        if isinstance(tgt, ast.Subscript):
            sl_val = _eval_expr(tgt.slice, vs, vc, cs, gs, scope_id, vt_may, vt_non)
            base_val = _eval_expr(tgt.value, vs, vc, cs, gs, scope_id, vt_may, vt_non)
            eff = _join_san(rhs.state, sl_val.state)
            if is_aug and demote_lhs:
                eff = _join_san(_demote_sanitized(base_val.state), eff)
            _taint_cells(base_val.cells, eff, cs, gs)
            if isinstance(tgt.value, ast.Name):
                prev_st = vs.get(tgt.value.id, _SanState.CLEAN)
                if is_aug and demote_lhs:
                    prev_st = _demote_sanitized(prev_st)
                vs[tgt.value.id] = _join_san(prev_st, eff)
                if rhs.cells:
                    vc[tgt.value.id] = vc.get(tgt.value.id, frozenset()) | rhs.cells
            return
        if isinstance(tgt, ast.Attribute):
            base_val = _eval_expr(tgt.value, vs, vc, cs, gs, scope_id, vt_may, vt_non)
            eff = (
                _join_san(_demote_sanitized(base_val.state), rhs.state)
                if (is_aug and demote_lhs)
                else rhs.state
            )
            _taint_cells(base_val.cells, eff, cs, gs)
            if isinstance(tgt.value, ast.Name):
                prev_st = vs.get(tgt.value.id, _SanState.CLEAN)
                if is_aug and demote_lhs:
                    prev_st = _demote_sanitized(prev_st)
                vs[tgt.value.id] = _join_san(prev_st, eff)
                if rhs.cells:
                    vc[tgt.value.id] = vc.get(tgt.value.id, frozenset()) | rhs.cells
            return
        if isinstance(tgt, (ast.Tuple, ast.List)):
            for e in tgt.elts:
                _mutate_target_ast(
                    e, rhs, vs, vc, cs, gs, scope_id, vt_may, vt_non, is_aug=is_aug, demote_lhs=demote_lhs
                )
            return
        if isinstance(tgt, ast.Starred):
            _mutate_target_ast(
                tgt.value, rhs, vs, vc, cs, gs, scope_id, vt_may, vt_non, is_aug=is_aug, demote_lhs=demote_lhs
            )

    def _assign_unpack(
        utgt: UnpackTarget,
        rhs_expr: ast.expr | None,
        rhs_val: _SanVal,
        vs: dict[str, _SanState],
        vc: dict[str, frozenset[str]],
        cs: dict[str, _SanState],
        gs: dict[str, _SanState],
        scope_id: int,
        vt_may: set[str],
        vt_non: set[str],
    ) -> None:
        if utgt.kind == "name" and utgt.var is not None:
            _bind_local(utgt.var.name, rhs_val, vs, vc, cs, gs, vt_may, vt_non)
            return
        if utgt.kind in ("subscript", "attr") and utgt.target_ast is not None:
            _mutate_target_ast(utgt.target_ast, rhs_val, vs, vc, cs, gs, scope_id, vt_may, vt_non)
            return
        if utgt.kind == "starred" and utgt.children:
            _assign_unpack(utgt.children[0], None, rhs_val, vs, vc, cs, gs, scope_id, vt_may, vt_non)
            return
        if utgt.kind == "sequence":
            if (
                isinstance(rhs_expr, (ast.Tuple, ast.List))
                and len(rhs_expr.elts) == len(utgt.children)
                and not any(isinstance(e, ast.Starred) for e in rhs_expr.elts)
                and not any(c.kind == "starred" for c in utgt.children)
            ):
                for c_tgt, c_expr in zip(utgt.children, rhs_expr.elts):
                    c_val = _peek_expr_val(c_expr, vs, vc, cs, gs, scope_id, vt_may, vt_non)
                    _assign_unpack(c_tgt, c_expr, c_val, vs, vc, cs, gs, scope_id, vt_may, vt_non)
                return
            elem_val = _SanVal(rhs_val.state, rhs_val.cells, is_text=False, may_text=True)
            for c_tgt in utgt.children:
                _assign_unpack(c_tgt, None, elem_val, vs, vc, cs, gs, scope_id, vt_may, vt_non)

    def _peek_expr_val(
        expr: ast.expr,
        vs: dict[str, _SanState],
        vc: dict[str, frozenset[str]],
        cs: dict[str, _SanState],
        gs: dict[str, _SanState],
        scope_id: int,
        vt_may: set[str],
        vt_non: set[str],
    ) -> _SanVal:
        """Read element value of an already-evaluated tuple/list literal without duplicating sink calls."""
        if isinstance(expr, ast.Constant):
            is_t = isinstance(expr.value, (str, bytes))
            return _SanVal(_SanState.CLEAN, is_text=is_t, may_text=is_t)
        if isinstance(expr, ast.Name):
            return _lookup_name(expr.id, vs, vc, cs, gs, scope_id, vt_may, vt_non)
        return _eval_expr(expr, vs, vc, cs, gs, scope_id, vt_may, vt_non)

    def _lookup_name(
        name: str,
        vs: Mapping[str, _SanState],
        vc: Mapping[str, frozenset[str]],
        cs: Mapping[str, _SanState],
        gs: Mapping[str, _SanState],
        scope_id: int,
        vt_may: set[str],
        vt_non: set[str],
    ) -> _SanVal:
        if name in vt_may or name in vt_non:
            may_t = name in vt_may
            must_t = may_t and (name not in vt_non)
        elif _is_text_name(name):
            must_t = True
            may_t = True
        elif _is_known_non_text_name(name):
            must_t = False
            may_t = False
        else:
            must_t = False
            may_t = True
        if name not in fn_scope.globals_declared and name not in fn_scope.nonlocals_declared:
            if name in vs or name in vc:
                cells = vc.get(name, frozenset())
                st = _join_san(vs.get(name, _SanState.CLEAN), _read_cells_state(cells, cs, gs))
                return _SanVal(st, cells, is_text=must_t, may_text=may_t)
        gk = _global_key(name, scope_id)
        if gk is not None:
            cid = f"global:{gk}"
            st = _join_san(gs.get(gk, _SanState.CLEAN), cs.get(cid, _SanState.CLEAN))
            return _SanVal(st, frozenset({cid}), is_text=must_t, may_text=may_t)
        return _SanVal(_SanState.CLEAN, frozenset(), is_text=must_t, may_text=may_t)

    def _eval_lambda_cb(
        lam: ast.Lambda,
        elem_val: _SanVal,
        vs: dict[str, _SanState],
        vc: dict[str, frozenset[str]],
        cs: dict[str, _SanState],
        gs: dict[str, _SanState],
        scope_id: int,
        vt_may: set[str],
        vt_non: set[str],
    ) -> _SanVal:
        lam_sid = id(lam) if id(lam) in scope.scopes else scope_id
        l_vs = dict(vs)
        l_vc = dict(vc)
        l_vt_may = set(vt_may)
        l_vt_non = set(vt_non)
        for p in (*lam.args.posonlyargs, *lam.args.args, *lam.args.kwonlyargs):
            l_vs[p.arg] = elem_val.state
            if elem_val.cells:
                l_vc[p.arg] = elem_val.cells
            l_vt_may.add(p.arg)
            l_vt_non.add(p.arg)
        if lam.args.vararg is not None:
            l_vs[lam.args.vararg.arg] = elem_val.state
            l_vt_may.add(lam.args.vararg.arg)
            l_vt_non.add(lam.args.vararg.arg)
        if lam.args.kwarg is not None:
            l_vs[lam.args.kwarg.arg] = elem_val.state
            l_vt_may.add(lam.args.kwarg.arg)
            l_vt_non.add(lam.args.kwarg.arg)
        return _eval_expr(lam.body, l_vs, l_vc, cs, gs, lam_sid, l_vt_may, l_vt_non)

    def _eval_expr(
        expr: ast.AST,
        vs: dict[str, _SanState],
        vc: dict[str, frozenset[str]],
        cs: dict[str, _SanState],
        gs: dict[str, _SanState],
        scope_id: int,
        vt_may: set[str],
        vt_non: set[str],
    ) -> _SanVal:
        if isinstance(expr, ast.Constant):
            is_t = isinstance(expr.value, (str, bytes))
            return _SanVal(_SanState.CLEAN, is_text=is_t, may_text=is_t)

        if isinstance(expr, ast.Name):
            return _lookup_name(expr.id, vs, vc, cs, gs, scope_id, vt_may, vt_non)

        if isinstance(expr, ast.JoinedStr):
            st = _SanState.CLEAN
            for v in expr.values:
                st = _join_san(st, _eval_expr(v, vs, vc, cs, gs, scope_id, vt_may, vt_non).state)
            return _SanVal(st, is_text=True)

        if isinstance(expr, ast.FormattedValue):
            st = _eval_expr(expr.value, vs, vc, cs, gs, scope_id, vt_may, vt_non).state
            # `!r` and `!a` wrap values in unescaped quotes/escapes that alter sanitized text.
            if expr.conversion not in (-1, ord("s")):
                st = _demote_sanitized(st)
            if expr.format_spec is not None:
                fs = _eval_expr(expr.format_spec, vs, vc, cs, gs, scope_id, vt_may, vt_non).state
                # Non-identity format specs (e.g. precision `.3`, fill chars, dynamic specs)
                # can truncate escaped entities or inject raw metacharacters.
                if not _is_identity_format_spec(expr.format_spec):
                    st = _demote_sanitized(st)
                st = _join_san(st, _demote_sanitized(fs))
            return _SanVal(st, is_text=True)

        if isinstance(expr, ast.IfExp):
            _eval_expr(expr.test, vs, vc, cs, gs, scope_id, vt_may, vt_non)
            bt = _eval_expr(expr.body, vs, vc, cs, gs, scope_id, vt_may, vt_non)
            et = _eval_expr(expr.orelse, vs, vc, cs, gs, scope_id, vt_may, vt_non)
            return _SanVal(
                _join_san(bt.state, et.state),
                bt.cells | et.cells,
                is_text=bt.is_text and et.is_text,
                may_text=bt.is_text or bt.may_text or et.is_text or et.may_text,
            )

        if isinstance(expr, ast.NamedExpr):
            vv = _eval_expr(expr.value, vs, vc, cs, gs, scope_id, vt_may, vt_non)
            _bind_local(expr.target.id, vv, vs, vc, cs, gs, vt_may, vt_non)
            return vv

        if isinstance(expr, (ast.List, ast.Tuple, ast.Set)):
            st = _SanState.CLEAN
            cells: set[str] = {f"local:{id(expr)}"}
            for e in expr.elts:
                sub = _eval_expr(
                    e.value if isinstance(e, ast.Starred) else e,
                    vs, vc, cs, gs, scope_id, vt_may, vt_non,
                )
                st = _join_san(st, sub.state)
                cells.update(sub.cells)
            if st is not _SanState.CLEAN:
                cs[f"local:{id(expr)}"] = _join_san(cs.get(f"local:{id(expr)}", _SanState.CLEAN), st)
            return _SanVal(st, frozenset(cells), is_text=False, may_text=False)

        if isinstance(expr, ast.Dict):
            st = _SanState.CLEAN
            cells_d: set[str] = {f"local:{id(expr)}"}
            for k, v in zip(expr.keys, expr.values):
                if k is not None:
                    kv = _eval_expr(k, vs, vc, cs, gs, scope_id, vt_may, vt_non)
                    st = _join_san(st, kv.state)
                    cells_d.update(kv.cells)
                vv = _eval_expr(v, vs, vc, cs, gs, scope_id, vt_may, vt_non)
                st = _join_san(st, vv.state)
                cells_d.update(vv.cells)
            if st is not _SanState.CLEAN:
                cs[f"local:{id(expr)}"] = _join_san(cs.get(f"local:{id(expr)}", _SanState.CLEAN), st)
            return _SanVal(st, frozenset(cells_d), is_text=False, may_text=False)

        if isinstance(expr, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            child_sid = id(expr) if id(expr) in scope.scopes else scope_id
            c_vs = dict(vs)
            c_vc = dict(vc)
            c_vt_may = set(vt_may)
            c_vt_non = set(vt_non)
            bound_targets: set[str] = set()
            for gi, gen in enumerate(expr.generators):
                iter_sid = scope_id if gi == 0 else child_sid
                iv = _eval_expr(
                    gen.iter,
                    vs if gi == 0 else c_vs,
                    vc if gi == 0 else c_vc,
                    cs,
                    gs,
                    iter_sid,
                    vt_may if gi == 0 else c_vt_may,
                    vt_non if gi == 0 else c_vt_non,
                )
                for tname, _ in collect_target_names(gen.target):
                    bound_targets.add(tname)
                    c_vs[tname] = iv.state
                    if iv.cells:
                        c_vc[tname] = iv.cells
                    c_vt_may.add(tname)
                    c_vt_non.add(tname)
                for cond in gen.ifs:
                    _eval_expr(cond, c_vs, c_vc, cs, gs, child_sid, c_vt_may, c_vt_non)
            if isinstance(expr, ast.DictComp):
                kv = _eval_expr(expr.key, c_vs, c_vc, cs, gs, child_sid, c_vt_may, c_vt_non)
                vv = _eval_expr(expr.value, c_vs, c_vc, cs, gs, child_sid, c_vt_may, c_vt_non)
                res_st = _join_san(kv.state, vv.state)
                res_cells = kv.cells | vv.cells | {f"local:{id(expr)}"}
            else:
                ev = _eval_expr(expr.elt, c_vs, c_vc, cs, gs, child_sid, c_vt_may, c_vt_non)
                res_st = ev.state
                res_cells = ev.cells | {f"local:{id(expr)}"}
            # Propagate PEP 572 walrus writes back to enclosing function scope.
            for k, v in c_vs.items():
                if k not in bound_targets:
                    vs[k] = _join_san(vs.get(k, _SanState.CLEAN), v)
            for k, c in c_vc.items():
                if k not in bound_targets:
                    vc[k] = vc.get(k, frozenset()) | c
            vt_may.update(c_vt_may - bound_targets)
            vt_non.update(c_vt_non - bound_targets)
            if res_st is not _SanState.CLEAN:
                cs[f"local:{id(expr)}"] = _join_san(cs.get(f"local:{id(expr)}", _SanState.CLEAN), res_st)
            return _SanVal(res_st, frozenset(res_cells), is_text=False, may_text=False)

        if isinstance(expr, ast.Subscript):
            bv = _eval_expr(expr.value, vs, vc, cs, gs, scope_id, vt_may, vt_non)
            sv = _eval_expr(expr.slice, vs, vc, cs, gs, scope_id, vt_may, vt_non)
            st = _join_san(bv.state, sv.state)
            if isinstance(expr.slice, ast.Slice) or bv.is_text or bv.may_text:
                st = _demote_sanitized(st)
            if isinstance(expr.slice, ast.Slice):
                return _SanVal(st, bv.cells, is_text=bv.is_text, may_text=bv.is_text or bv.may_text)
            return _SanVal(st, bv.cells, is_text=bv.is_text, may_text=True)

        if isinstance(expr, ast.Attribute):
            bv = _eval_expr(expr.value, vs, vc, cs, gs, scope_id, vt_may, vt_non)
            return _SanVal(bv.state, bv.cells)

        if isinstance(expr, ast.BinOp):
            lv = _eval_expr(expr.left, vs, vc, cs, gs, scope_id, vt_may, vt_non)
            rv = _eval_expr(expr.right, vs, vc, cs, gs, scope_id, vt_may, vt_non)
            # Plain string concatenation (`+`) preserves SANITIZED when combined with CLEAN.
            is_t = lv.is_text or rv.is_text
            may_t = is_t or lv.may_text or rv.may_text
            if isinstance(expr.op, ast.Add):
                return _SanVal(
                    _join_san(lv.state, rv.state),
                    lv.cells | rv.cells,
                    is_t,
                    may_t,
                )
            return _SanVal(
                _demote_sanitized(_join_san(lv.state, rv.state)),
                lv.cells | rv.cells,
                is_t,
                may_t,
            )

        if isinstance(expr, ast.Lambda):
            for d in expr.args.defaults:
                _eval_expr(d, vs, vc, cs, gs, scope_id, vt_may, vt_non)
            for d in expr.args.kw_defaults:
                if d is not None:
                    _eval_expr(d, vs, vc, cs, gs, scope_id, vt_may, vt_non)
            return _SanVal(_SanState.CLEAN, is_text=False, may_text=False)

        if isinstance(expr, ast.Call):
            return _eval_call(expr, vs, vc, cs, gs, scope_id, vt_may, vt_non)

        st = _SanState.CLEAN
        cells_o: set[str] = set()
        for child in ast.iter_child_nodes(expr):
            if isinstance(child, ast.expr):
                sub = _eval_expr(child, vs, vc, cs, gs, scope_id, vt_may, vt_non)
                st = _join_san(st, sub.state)
                cells_o.update(sub.cells)
        return _SanVal(st, frozenset(cells_o))

    def _eval_call(
        call: ast.Call,
        vs: dict[str, _SanState],
        vc: dict[str, frozenset[str]],
        cs: dict[str, _SanState],
        gs: dict[str, _SanState],
        scope_id: int,
        vt_may: set[str],
        vt_non: set[str],
    ) -> _SanVal:
        loc = SourceLocation.from_node(fn.filename, call)
        if isinstance(call.func, ast.Lambda):
            for d in call.func.args.defaults:
                _eval_expr(d, vs, vc, cs, gs, scope_id, vt_may, vt_non)
            for d in call.func.args.kw_defaults:
                if d is not None:
                    _eval_expr(d, vs, vc, cs, gs, scope_id, vt_may, vt_non)
            comb = _SanState.CLEAN
            comb_cells: set[str] = set()
            for a in call.args:
                av = _eval_expr(
                    a.value if isinstance(a, ast.Starred) else a,
                    vs, vc, cs, gs, scope_id, vt_may, vt_non,
                )
                comb = _join_san(comb, av.state)
                comb_cells.update(av.cells)
            for kw in call.keywords:
                kv = _eval_expr(kw.value, vs, vc, cs, gs, scope_id, vt_may, vt_non)
                comb = _join_san(comb, kv.state)
                comb_cells.update(kv.cells)
            return _eval_lambda_cb(
                call.func, _SanVal(comb, frozenset(comb_cells)), vs, vc, cs, gs, scope_id, vt_may, vt_non
            )

        recv_val = _SanVal(_SanState.CLEAN)
        if isinstance(call.func, ast.Attribute):
            recv_val = _eval_expr(call.func.value, vs, vc, cs, gs, scope_id, vt_may, vt_non)
        elif not isinstance(call.func, ast.Name):
            _eval_expr(call.func, vs, vc, cs, gs, scope_id, vt_may, vt_non)

        arg_vals = [
            _eval_expr(
                a.value if isinstance(a, ast.Starred) else a,
                vs, vc, cs, gs, scope_id, vt_may, vt_non,
            )
            for a in call.args
        ]
        kw_vals: dict[str, _SanVal] = {}
        extra_kw_state = _SanState.CLEAN
        extra_kw_cells: set[str] = set()
        for kw in call.keywords:
            kv = _eval_expr(kw.value, vs, vc, cs, gs, scope_id, vt_may, vt_non)
            if kw.arg is None:
                extra_kw_state = _join_san(extra_kw_state, kv.state)
                extra_kw_cells.update(kv.cells)
            else:
                kw_vals[kw.arg] = kv

        arg_states = [v.state for v in arg_vals]
        kw_states = {k: v.state for k, v in kw_vals.items()}
        combined = _SanState(
            max([recv_val.state, *arg_states, *kw_states.values(), extra_kw_state], default=_SanState.CLEAN)
        )
        all_cells = set(recv_val.cells) | extra_kw_cells
        for av in arg_vals:
            all_cells.update(av.cells)
        for kv in kw_vals.values():
            all_cells.update(kv.cells)

        # Container mutators (both bound `buf.append(x)` and unbound `list.append(buf, x)`).
        if isinstance(call.func, ast.Attribute) and call.func.attr in MUTATING_CONTAINER_METHODS:
            is_unb = _is_unbound_method_call(call, scope, scope_id)
            if is_unb and arg_vals:
                target_val = arg_vals[0]
                payload = _SanState(
                    max([*(v.state for v in arg_vals[1:]), *kw_states.values(), extra_kw_state], default=_SanState.CLEAN)
                )
                target_node = call.args[0]
            else:
                target_val = recv_val
                payload = _SanState(
                    max([*arg_states, *kw_states.values(), extra_kw_state], default=_SanState.CLEAN)
                )
                target_node = call.func.value
            if call.func.attr == "clear":
                if isinstance(target_node, ast.Name):
                    vs.pop(target_node.id, None)
                return _SanVal(_SanState.CLEAN)
            _taint_cells(target_val.cells, payload, cs, gs)
            if isinstance(target_node, ast.Name):
                vs[target_node.id] = _join_san(vs.get(target_node.id, _SanState.CLEAN), payload)
            if call.func.attr in ("pop", "popitem", "setdefault"):
                return _SanVal(_join_san(target_val.state, payload), target_val.cells)

        ref = scope.resolve_call(call.func, scope_id)

        # Evaluate higher-order callbacks (both lambdas and named sink/helper references).
        def _invoke_cb(cb_node: ast.expr, elem_v: _SanVal) -> None:
            if isinstance(cb_node, ast.Constant) and cb_node.value is None:
                return
            if isinstance(cb_node, ast.Lambda):
                _eval_lambda_cb(cb_node, elem_v, vs, vc, cs, gs, scope_id, vt_may, vt_non)
                return
            cb_ref = scope.resolve_call(cb_node, scope_id)
            cb_target = _resolve_workspace_target(cb_ref, mod, ctx.callgraph)
            if cb_target is not None:
                ck, cfn, cmod = cb_target
                c_sinks = {g.sink for g in cfn.get_guarantees(GuaranteeKind.SINK) if g.sink}
                ctx.other_sinks_reached.update(sk for sk in c_sinks if sk != ctx.target_sink)
                if ctx.target_sink in c_sinks:
                    ctx.sinks_reached += 1
                    if elem_v.state is _SanState.UNSANITIZED:
                        ctx.record_violation(loc, cfn.qualname, path)
                if _sanitizer_cleaned_param_indices(cfn, ctx.target_sink) is None:
                    cp = cfn.param_names()
                    synth_call = ast.Call(func=cb_node, args=[], keywords=[])
                    is_bound = (
                        isinstance(cb_node, ast.Attribute)
                        and cfn.has_implicit_receiver()
                        and (cfn.is_classmethod or not _is_unbound_method_call(synth_call, scope, scope_id))
                    )
                    if is_bound:
                        recv_cb = _eval_expr(cb_node.value, vs, vc, cs, gs, scope_id, vt_may, vt_non)
                        ca = {
                            p: (recv_cb.state if i == 0 else (elem_v.state if i == 1 else _SanState.CLEAN))
                            for i, p in enumerate(cp)
                        }
                    else:
                        ca = {p: (elem_v.state if i == 0 else _SanState.CLEAN) for i, p in enumerate(cp)}
                    sub_cb = _analyze_san_function(
                        fn_key=ck,
                        fn=cfn,
                        mod=cmod,
                        arg_states=ca,
                        init_globals=gs,
                        path=(*path, cfn.qualname),
                        ctx=ctx,
                    )
                    for gk, gst in sub_cb.out_globals.items():
                        gs[gk] = _join_san(gs.get(gk, _SanState.CLEAN), gst)
                        out_globals[gk] = _join_san(out_globals.get(gk, _SanState.CLEAN), gst)
                return
            cb_stub = ctx.stubs.lookup(cb_ref.canonical)
            if cb_stub is not None:
                cb_sinks = cb_stub.sink_kinds()
                ctx.other_sinks_reached.update(sk for sk in cb_sinks if sk != ctx.target_sink)
                if ctx.target_sink in cb_sinks:
                    ctx.sinks_reached += 1
                    if elem_v.state is _SanState.UNSANITIZED:
                        ctx.record_violation(loc, cb_stub.canonical_name, path)

        cb_names = _CALLBACK_KWARGS.get(ref.canonical or "")
        elem_for_cb = arg_vals[0] if arg_vals else recv_val
        if cb_names is not None:
            for kw in call.keywords:
                if kw.arg in cb_names:
                    _invoke_cb(kw.value, elem_for_cb)
        if ref.canonical in ("builtins.map", "builtins.filter", "functools.reduce") and len(call.args) >= 2:
            _invoke_cb(call.args[0], arg_vals[1])
        for a in call.args:
            if isinstance(a, ast.Lambda) and ref.canonical not in ("builtins.map", "builtins.filter", "functools.reduce"):
                _eval_lambda_cb(
                    a, _SanVal(combined, frozenset(all_cells)), vs, vc, cs, gs, scope_id, vt_may, vt_non
                )

        # 1. Workspace callee (intra- and cross-module).
        target = _resolve_workspace_target(ref, mod, ctx.callgraph)
        if target is not None:
            callee_key, callee_fn, callee_mod = target
            is_bound = (
                isinstance(call.func, ast.Attribute)
                and callee_fn.has_implicit_receiver()
                and (callee_fn.is_classmethod or not _is_unbound_method_call(call, scope, scope_id))
            )
            # Check @sink BEFORE @sanitizer so dual-decorated functions validate their inputs!
            sink_kinds = {
                g.sink for g in callee_fn.get_guarantees(GuaranteeKind.SINK) if g.sink
            }
            ctx.other_sinks_reached.update(sk for sk in sink_kinds if sk != ctx.target_sink)
            if ctx.target_sink in sink_kinds:
                ctx.sinks_reached += 1
                if combined is _SanState.UNSANITIZED:
                    ctx.record_violation(loc, callee_fn.qualname, path)

            cleaned_idx = _sanitizer_cleaned_param_indices(callee_fn, ctx.target_sink)
            if cleaned_idx is not None:
                ret_st = _apply_sanitizer_return_state(
                    target_fn=callee_fn,
                    cleaned_indices=cleaned_idx,
                    call=call,
                    is_bound=is_bound,
                    recv_state=recv_val.state,
                    arg_states=arg_states,
                    kw_states=kw_states,
                    extra_kw_state=extra_kw_state,
                )
                return _SanVal(ret_st, is_text=True)

            # Bind parameters with accurate bound-method offset (`has_implicit_receiver()`).
            c_params = callee_fn.param_names()
            offset = 1 if is_bound else 0
            c_args: dict[str, _SanState] = {p: _SanState.CLEAN for p in c_params}
            if is_bound and c_params:
                c_args[c_params[0]] = recv_val.state
            first_star = next(
                (i for i, a in enumerate(call.args) if isinstance(a, ast.Starred)), len(call.args)
            )
            for i, st in enumerate(arg_states):
                pidx = i + offset
                if i < first_star and pidx < len(c_params):
                    c_args[c_params[pidx]] = _join_san(c_args[c_params[pidx]], st)
            if first_star < len(arg_states):
                star_st = _SanState(max(arg_states[first_star:]))
                for pi in range(first_star + offset, len(c_params)):
                    c_args[c_params[pi]] = _join_san(c_args[c_params[pi]], star_st)
                if callee_fn.node.args.vararg is not None:
                    c_args[callee_fn.node.args.vararg.arg] = star_st
            elif callee_fn.node.args.vararg is not None:
                n_pos = len(callee_fn.node.args.posonlyargs) + len(callee_fn.node.args.args) - offset
                extras = arg_states[max(0, n_pos) :]
                c_args[callee_fn.node.args.vararg.arg] = _SanState(max(extras, default=_SanState.CLEAN))
            for kname, st in kw_states.items():
                if kname in c_args:
                    c_args[kname] = _join_san(c_args[kname], st)
            if extra_kw_state is not _SanState.CLEAN:
                for p in c_params:
                    c_args[p] = _join_san(c_args[p], extra_kw_state)
            if callee_fn.node.args.kwarg is not None:
                kw_extra = [st for k, st in kw_states.items() if k not in c_args]
                c_args[callee_fn.node.args.kwarg.arg] = _SanState(
                    max([*kw_extra, extra_kw_state], default=_SanState.CLEAN)
                )

            sub = _analyze_san_function(
                fn_key=callee_key,
                fn=callee_fn,
                mod=callee_mod,
                arg_states=c_args,
                init_globals=gs,
                path=(*path, callee_fn.qualname),
                ctx=ctx,
            )
            # Propagate callee global and container-parameter mutations back to caller!
            for gk, gst in sub.out_globals.items():
                gs[gk] = _join_san(gs.get(gk, _SanState.CLEAN), gst)
                out_globals[gk] = _join_san(out_globals.get(gk, _SanState.CLEAN), gst)
            for pidx, mst in sub.mutated_arg_states.items():
                if is_bound and pidx == 0:
                    _taint_cells(recv_val.cells, mst, cs, gs)
                    if isinstance(call.func, ast.Attribute) and isinstance(call.func.value, ast.Name):
                        vs[call.func.value.id] = _join_san(vs.get(call.func.value.id, _SanState.CLEAN), mst)
                else:
                    pos = pidx - offset
                    if 0 <= pos < first_star:
                        _taint_cells(arg_vals[pos].cells, mst, cs, gs)
                        if isinstance(call.args[pos], ast.Name):
                            nm = call.args[pos].id
                            vs[nm] = _join_san(vs.get(nm, _SanState.CLEAN), mst)
                    elif pidx < len(c_params) and c_params[pidx] in kw_vals:
                        _taint_cells(kw_vals[c_params[pidx]].cells, mst, cs, gs)
            return _SanVal(sub.ret_state, is_text=False, may_text=sub.ret_may_text)

        # 2. Stub lookup (check @sink BEFORE @sanitizer!).
        stub = ctx.stubs.lookup(ref.canonical)
        if stub is not None:
            stub_sinks = stub.sink_kinds()
            ctx.other_sinks_reached.update(sk for sk in stub_sinks if sk != ctx.target_sink)
            if ctx.target_sink in stub_sinks:
                ctx.sinks_reached += 1
                if combined is _SanState.UNSANITIZED:
                    ctx.record_violation(loc, stub.canonical_name, path)

            cleaned_idx = _sanitizer_cleaned_param_indices(stub.function, ctx.target_sink)
            if cleaned_idx is not None and _sanitizer_call_preconditions_met(
                stub.canonical_name,
                ctx.target_sink,
                call,
                is_builtin_stub=stub.precedence_tier == "builtin",
            ):
                is_bound_stub = (
                    stub.function.has_implicit_receiver()
                    and isinstance(call.func, ast.Attribute)
                    and not _is_unbound_method_call(call, scope, scope_id)
                )
                ret_st = _apply_sanitizer_return_state(
                    target_fn=stub.function,
                    cleaned_indices=cleaned_idx,
                    call=call,
                    is_bound=is_bound_stub,
                    recv_state=recv_val.state,
                    arg_states=arg_states,
                    kw_states=kw_states,
                    extra_kw_state=extra_kw_state,
                )
                return _SanVal(ret_st, is_text=True)

        if ref.canonical in _NON_STRING_INSPECTORS:
            return _SanVal(_SanState.CLEAN, is_text=False, may_text=False)
        if ref.canonical == "builtins.str" and (
            len(call.args) <= 1
            and not call.keywords
            and not any(isinstance(a, ast.Starred) for a in call.args)
        ):
            if not call.args or arg_vals[0].is_text or combined is _SanState.CLEAN:
                return _SanVal(combined, is_text=True)
            return _SanVal(_demote_sanitized(combined), is_text=True)
        if ref.canonical in ("str.join", "builtins.str.join"):
            has_star_or_kw = bool(call.keywords) or any(isinstance(a, ast.Starred) for a in call.args)
            is_unbound_str = _is_unbound_str_method_call(call, scope, scope_id)
            iter_val: _SanVal | None = None
            if not has_star_or_kw:
                if is_unbound_str and len(arg_vals) == 2:
                    iter_val = arg_vals[1]
                elif not is_unbound_str and len(arg_vals) == 1:
                    iter_val = arg_vals[0]
            if iter_val is None or iter_val.is_text or iter_val.may_text:
                return _SanVal(_demote_sanitized(combined), is_text=True)
            return _SanVal(combined, is_text=True)
        if ref.canonical in _NON_TEXT_BUILTIN_CONSTRUCTORS:
            return _SanVal(_demote_sanitized(combined), frozenset(all_cells), is_text=False, may_text=False)

        # Demote SANITIZED -> UNSANITIZED across unescaping/mutating/unannotated calls
        # (e.g. html.unescape, str.replace, re.sub, codecs.decode).
        return _SanVal(_demote_sanitized(combined), frozenset(all_cells))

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
        vs: dict[str, _SanState] = dict(st_in.vars_state)
        vc: dict[str, frozenset[str]] = dict(st_in.var_cells)
        cs: dict[str, _SanState] = dict(st_in.cell_state)
        gs: dict[str, _SanState] = dict(st_in.global_state)
        vt_may: set[str] = set(st_in.var_may_text)
        vt_non: set[str] = set(st_in.var_non_text)

        def _snap() -> _SanBlockState:
            return _SanBlockState(
                vars_state=_pack_san_map(vs),
                var_cells=_pack_cells(vc),
                cell_state=_pack_san_map(cs),
                global_state=_pack_san_map(gs),
                var_may_text=frozenset(vt_may),
                var_non_text=frozenset(vt_non),
            )

        exc_snap: _SanBlockState | None = None
        edge_out: dict[int, _SanBlockState] = {}

        def _acc_exc() -> None:
            nonlocal exc_snap
            if not bb.exception_succs:
                return
            cur = _snap()
            exc_snap = cur if exc_snap is None else _join_block_state(exc_snap, cur)

        for ins in bb.instrs:
            if bb.exception_succs and not isinstance(
                ins, (PhiInstr, JumpInstr, ScopeDeclInstr, TryPushInstr, TryPopInstr)
            ):
                _acc_exc()
            sid = getattr(ins, "scope_id", 0) or fn_sid

            if isinstance(ins, (PhiInstr, JumpInstr, ScopeDeclInstr, TryPushInstr, TryPopInstr, WithExitInstr)):
                continue
            if isinstance(ins, UnsupportedStmtInstr):
                ctx.record_inconclusive(
                    Hint(
                        code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                        message=ins.reason,
                        location=ins.location,
                        suggestion="Rewrite the statement within the statically supported Python subset.",
                    )
                )
                continue
            if isinstance(ins, AssignInstr):
                if ins.is_ann_only or ins.expr is None:
                    continue
                rv = _eval_expr(ins.expr, vs, vc, cs, gs, sid, vt_may, vt_non)
                _bind_local(
                    ins.target.name, rv, vs, vc, cs, gs, vt_may, vt_non, is_synthetic=ins.is_synthetic
                )
                continue
            if isinstance(ins, UnpackAssignInstr):
                rv = _eval_expr(ins.expr, vs, vc, cs, gs, sid, vt_may, vt_non)
                _assign_unpack(ins.target, ins.expr, rv, vs, vc, cs, gs, sid, vt_may, vt_non)
                continue
            if isinstance(ins, AugAssignInstr):
                rv = _eval_expr(ins.value, vs, vc, cs, gs, sid, vt_may, vt_non)
                demote_op = not isinstance(ins.op, ast.Add)
                if demote_op:
                    rv = _SanVal(_demote_sanitized(rv.state), rv.cells, rv.is_text, rv.may_text)
                _mutate_target_ast(
                    ins.target_ast,
                    rv,
                    vs,
                    vc,
                    cs,
                    gs,
                    sid,
                    vt_may,
                    vt_non,
                    is_aug=True,
                    demote_lhs=demote_op,
                )
                continue
            if isinstance(ins, IndexSetInstr):
                rv = _eval_expr(ins.value, vs, vc, cs, gs, sid, vt_may, vt_non)
                _mutate_target_ast(ins.target_ast, rv, vs, vc, cs, gs, sid, vt_may, vt_non)
                continue
            if isinstance(ins, AttrSetInstr):
                rv = _eval_expr(ins.value, vs, vc, cs, gs, sid, vt_may, vt_non)
                _mutate_target_ast(ins.target_ast, rv, vs, vc, cs, gs, sid, vt_may, vt_non)
                continue
            if isinstance(ins, DeleteInstr):
                for tgt in ins.targets:
                    if isinstance(tgt, ast.Name):
                        vs.pop(tgt.id, None)
                        vc.pop(tgt.id, None)
                        vt_may.discard(tgt.id)
                        vt_non.discard(tgt.id)
                    elif isinstance(tgt, ast.Subscript):
                        _eval_expr(tgt.value, vs, vc, cs, gs, sid, vt_may, vt_non)
                        _eval_expr(tgt.slice, vs, vc, cs, gs, sid, vt_may, vt_non)
                    elif isinstance(tgt, ast.Attribute):
                        _eval_expr(tgt.value, vs, vc, cs, gs, sid, vt_may, vt_non)
                continue
            if isinstance(ins, ForIterStepInstr):
                iv = _eval_expr(ins.iter_expr, vs, vc, cs, gs, sid, vt_may, vt_non)
                elem_val = _SanVal(iv.state, iv.cells, is_text=False, may_text=True)
                _assign_unpack(ins.target, None, elem_val, vs, vc, cs, gs, sid, vt_may, vt_non)
                continue
            if isinstance(ins, ExprInstr):
                _eval_expr(ins.expr, vs, vc, cs, gs, sid, vt_may, vt_non)
                continue
            if isinstance(ins, AssertInstr):
                _eval_expr(ins.test, vs, vc, cs, gs, sid, vt_may, vt_non)
                if ins.msg is not None:
                    _eval_expr(ins.msg, vs, vc, cs, gs, sid, vt_may, vt_non)
                continue
            if isinstance(ins, WithEnterInstr):
                cv = _eval_expr(ins.context_expr, vs, vc, cs, gs, sid, vt_may, vt_non)
                if ins.optional_var is not None:
                    _assign_unpack(ins.optional_var, None, cv, vs, vc, cs, gs, sid, vt_may, vt_non)
                continue
            if isinstance(ins, ExceptMatchInstr):
                if ins.exc_type is not None:
                    _eval_expr(ins.exc_type, vs, vc, cs, gs, sid, vt_may, vt_non)
                if ins.alias_var is not None:
                    vs.pop(ins.alias_var.name, None)
                    vc.pop(ins.alias_var.name, None)
                    vt_may.discard(ins.alias_var.name)
                    vt_non.discard(ins.alias_var.name)
                continue
            if isinstance(ins, BranchInstr):
                _eval_expr(ins.cond, vs, vc, cs, gs, sid, vt_may, vt_non)
                continue
            if isinstance(ins, MatchCaseInstr):
                sv = _eval_expr(ins.subject, vs, vc, cs, gs, sid, vt_may, vt_non)
                _scan_san_pattern(ins.pattern, _eval_expr, vs, vc, cs, gs, sid, vt_may, vt_non)
                c_vs, c_vc, c_cs, c_gs = dict(vs), dict(vc), dict(cs), dict(gs)
                c_vt_may, c_vt_non = set(vt_may), set(vt_non)
                is_bare_capture = (
                    isinstance(ins.pattern, ast.MatchAs)
                    and ins.pattern.pattern is None
                    and ins.pattern.name is not None
                )
                bv_val = (
                    sv
                    if is_bare_capture
                    else _SanVal(sv.state, sv.cells, is_text=False, may_text=True)
                )
                for bv in ins.bound_vars:
                    _bind_local(bv.name, bv_val, c_vs, c_vc, c_cs, c_gs, c_vt_may, c_vt_non)
                if ins.guard is not None:
                    _eval_expr(ins.guard, c_vs, c_vc, c_cs, c_gs, sid, c_vt_may, c_vt_non)
                edge_out[ins.true_bb] = _SanBlockState(
                    vars_state=_pack_san_map(c_vs),
                    var_cells=_pack_cells(c_vc),
                    cell_state=_pack_san_map(c_cs),
                    global_state=_pack_san_map(c_gs),
                    var_may_text=frozenset(c_vt_may),
                    var_non_text=frozenset(c_vt_non),
                )
                if ins.false_bb != ins.true_bb:
                    edge_out[ins.false_bb] = _snap()
                continue
            if isinstance(ins, ReturnInstr):
                if ins.value is not None:
                    rv = _eval_expr(ins.value, vs, vc, cs, gs, sid, vt_may, vt_non)
                    ret_state = _join_san(ret_state, rv.state)
                    ret_may_text = ret_may_text or rv.is_text or rv.may_text
                continue
            if isinstance(ins, RaiseInstr):
                if ins.exc is not None:
                    _eval_expr(ins.exc, vs, vc, cs, gs, sid, vt_may, vt_non)
                if ins.cause is not None:
                    _eval_expr(ins.cause, vs, vc, cs, gs, sid, vt_may, vt_non)
                _acc_exc()
                continue
            if isinstance(ins, ImportInstr):
                for bv in ins.bound_vars:
                    vs.pop(bv.name, None)
                    vc.pop(bv.name, None)
                    vt_may.discard(bv.name)
                    vt_non.discard(bv.name)
                continue
            if isinstance(ins, FuncOrClassDefInstr):
                stmt = ins.stmt
                for dec in stmt.decorator_list:
                    _eval_expr(dec, vs, vc, cs, gs, sid, vt_may, vt_non)
                if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    for d in stmt.args.defaults:
                        _eval_expr(d, vs, vc, cs, gs, sid, vt_may, vt_non)
                    for d in stmt.args.kw_defaults:
                        if d is not None:
                            _eval_expr(d, vs, vc, cs, gs, sid, vt_may, vt_non)
                vs.pop(ins.target.name, None)
                vc.pop(ins.target.name, None)
                vt_may.discard(ins.target.name)
                vt_non.discard(ins.target.name)

        end_snap = _snap()
        if bb.exception_succs:
            _acc_exc()

        def _prop(dst: int, st: _SanBlockState) -> None:
            if dst not in cfg.blocks:
                return
            if dst not in in_states:
                in_states[dst] = st
                if dst not in queued:
                    queued.add(dst)
                    worklist.append(dst)
                return
            joined = _join_block_state(in_states[dst], st)
            if joined != in_states[dst]:
                in_states[dst] = joined
                if dst not in queued:
                    queued.add(dst)
                    worklist.append(dst)

        for dst in bb.normal_succs:
            _prop(dst, edge_out.get(dst, end_snap))
        if bb.exception_succs and exc_snap is not None:
            for dst in bb.exception_succs:
                _prop(dst, exc_snap)

    if not converged:
        ctx.record_inconclusive(
            Hint(
                code=ReasonCode.SOLVER_UNKNOWN,
                message=(
                    f"sanitization dataflow for `{fn.qualname}` did not converge within "
                    f"{max_steps} block iterations"
                ),
                location=fn.location,
                suggestion="Simplify deeply nested loops or split helper functions.",
            )
        )
        ret_state = _SanState.UNSANITIZED
        ret_may_text = True

    return _SanSummary(
        ret_state=ret_state,
        mutated_arg_states=out_mut_args,
        out_globals=out_globals,
        ret_may_text=ret_may_text,
    )


def _scan_san_pattern(
    pattern: ast.pattern,
    eval_fn: object,
    vs: dict[str, _SanState],
    vc: dict[str, frozenset[str]],
    cs: dict[str, _SanState],
    gs: dict[str, _SanState],
    scope_id: int,
    vt_may: set[str],
    vt_non: set[str],
) -> None:
    if isinstance(pattern, ast.MatchValue):
        eval_fn(pattern.value, vs, vc, cs, gs, scope_id, vt_may, vt_non)  # type: ignore[operator]
    elif isinstance(pattern, ast.MatchAs) and pattern.pattern is not None:
        _scan_san_pattern(pattern.pattern, eval_fn, vs, vc, cs, gs, scope_id, vt_may, vt_non)
    elif isinstance(pattern, ast.MatchSequence):
        for p in pattern.patterns:
            _scan_san_pattern(p, eval_fn, vs, vc, cs, gs, scope_id, vt_may, vt_non)
    elif isinstance(pattern, ast.MatchMapping):
        for k in pattern.keys:
            eval_fn(k, vs, vc, cs, gs, scope_id, vt_may, vt_non)  # type: ignore[operator]
        for p in pattern.patterns:
            _scan_san_pattern(p, eval_fn, vs, vc, cs, gs, scope_id, vt_may, vt_non)
    elif isinstance(pattern, ast.MatchClass):
        eval_fn(pattern.cls, vs, vc, cs, gs, scope_id, vt_may, vt_non)  # type: ignore[operator]
        for p in (*pattern.patterns, *pattern.kwd_patterns):
            _scan_san_pattern(p, eval_fn, vs, vc, cs, gs, scope_id, vt_may, vt_non)
    elif isinstance(pattern, ast.MatchOr):
        for p in pattern.patterns:
            _scan_san_pattern(p, eval_fn, vs, vc, cs, gs, scope_id, vt_may, vt_non)


__all__ = [
    "check_sanitized",
]
