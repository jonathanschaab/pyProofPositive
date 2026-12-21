"""Forward SSACFG taint and control-dependence verifier for ``@no_leak`` and ``@constant_time``."""

from __future__ import annotations

import ast
from collections.abc import Mapping
from dataclasses import dataclass, field

from guarantees.analyzer.backends.effects import _RECEIVER_ONLY_MUTATORS
from guarantees.analyzer.callgraph import CallGraph
from guarantees.analyzer.exceptions_hierarchy import exception_is_covered, normalize_exc_name
from guarantees.analyzer.ir import (
    AssertInstr,
    AssignInstr,
    AttrSetInstr,
    AugAssignInstr,
    BasicBlock,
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
    SequenceType,
    SetType,
    StaticType,
    StrType,
    TopType,
    TryPopInstr,
    TryPushInstr,
    TupleType,
    UnknownType,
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

_VIRTUAL_EXIT = -1
_MAX_WORKLIST_FACTOR = 24
_MIN_WORKLIST_STEPS = 128
_MAX_MEMO_ENTRIES = 256
_MAX_REC_ROUNDS = 16
_STUB_EFFECT_KINDS: tuple[GuaranteeKind, ...] = (
    GuaranteeKind.PURE,
    GuaranteeKind.READ_ONLY,
    GuaranteeKind.IO,
    GuaranteeKind.IMPURE,
    GuaranteeKind.SINK,
)
_BUILTIN_CONTAINER_TYPES: frozenset[str] = frozenset({"list", "dict", "set", "bytearray"})

_SCALAR_TYPE_NAMES: frozenset[str] = frozenset(
    {"int", "bool", "float", "builtins.int", "builtins.bool", "builtins.float"}
)
_SEQUENCE_TYPE_NAMES: frozenset[str] = frozenset(
    {
        "str",
        "bytes",
        "bytearray",
        "list",
        "tuple",
        "builtins.str",
        "builtins.bytes",
        "builtins.bytearray",
        "builtins.list",
        "builtins.tuple",
        "List",
        "typing.List",
        "Tuple",
        "typing.Tuple",
        "Sequence",
        "collections.abc.Sequence",
    }
)

# Stdlib / builtin calls permitted on secret operands under @constant_time.
_CONSTANT_TIME_SAFE_CALLS: frozenset[str] = frozenset(
    {
        "hmac.compare_digest",
        "secrets.compare_digest",
        "builtins.len",
        "builtins.abs",
        "builtins.bool",
    }
)

_INDEX_LOOKUP_CALLS: frozenset[str] = frozenset(
    {
        "dict.get",
        "builtins.dict.get",
        "dict.pop",
        "builtins.dict.pop",
        "dict.setdefault",
        "builtins.dict.setdefault",
        "list.index",
        "builtins.list.index",
        "list.count",
        "builtins.list.count",
        "list.remove",
        "builtins.list.remove",
        "set.remove",
        "builtins.set.remove",
        "set.discard",
        "builtins.set.discard",
        "set.add",
        "builtins.set.add",
        "str.find",
        "builtins.str.find",
        "str.index",
        "builtins.str.index",
        "str.count",
        "builtins.str.count",
        "bytes.find",
        "builtins.bytes.find",
    }
)

_DIV_LIKE_CALLS: frozenset[str] = frozenset({"builtins.pow", "builtins.divmod"})

_FAULTY_CONVERSION_CALLS: frozenset[str] = frozenset(
    {"builtins.int", "builtins.float", "builtins.chr", "builtins.ord", "math.sqrt", "math.log", "math.log2"}
)

from guarantees.analyzer.cost_model import CALLBACK_KWARGS as _CALLBACK_KWARGS


@dataclass(frozen=True)
class TaintFinding:
    """Candidate secret leak or constant-time violation."""

    code: ReasonCode
    message: str
    location: SourceLocation
    kind: str  # "return" | "sink" | "exception" | "global" | "param" | "branch" | "index" | "divisor"
    secret_sources: frozenset[str]
    expr: ast.expr | None = None
    smt_refinable: bool = False


@dataclass(frozen=True, slots=True)
class _TaintVal:
    taint: frozenset[str]
    cells: frozenset[str] = frozenset()
    type_name: str | None = None
    static_type: StaticType | None = None


@dataclass(frozen=True, slots=True)
class _TaintBlockState:
    var_taint: tuple[tuple[str, frozenset[str]], ...]
    var_cells: tuple[tuple[str, frozenset[str]], ...]
    var_types: tuple[tuple[str, str], ...]
    cell_taint: tuple[tuple[str, frozenset[str]], ...]
    global_taint: tuple[tuple[str, frozenset[str]], ...]
    var_stypes: tuple[tuple[str, StaticType], ...] = ()


@dataclass
class _TaintCallSummary:
    ret_taint: frozenset[str] = frozenset()
    mutated_arg_taints: dict[int, frozenset[str]] = field(default_factory=dict)
    out_globals: dict[str, frozenset[str]] = field(default_factory=dict)
    may_raise_taint: frozenset[str] = frozenset()
    has_side_effects: bool = False

    def key_tuple(self) -> tuple[object, ...]:
        return (
            tuple(sorted(self.ret_taint)),
            tuple(sorted((i, tuple(sorted(v))) for i, v in self.mutated_arg_taints.items() if v)),
            tuple(sorted((k, tuple(sorted(v))) for k, v in self.out_globals.items() if v)),
            tuple(sorted(self.may_raise_taint)),
            self.has_side_effects,
        )


@dataclass
class _TaintRunContext:
    """Explicit inter-procedural analysis context (no dropped alias maps)."""

    mode: str  # "no_leak" | "constant_time"
    callgraph: CallGraph
    stubs: StubRegistry
    cfg_cache: dict[str, SSACFG]
    findings: list[TaintFinding] = field(default_factory=list)
    seen_findings: set[tuple[str, str, int, int, str, tuple[str, ...]]] = field(default_factory=set)
    inconclusives: list[Hint] = field(default_factory=list)
    seen_inconclusives: set[tuple[str, int, str]] = field(default_factory=set)
    memo: dict[tuple[object, ...], _TaintCallSummary] = field(default_factory=dict)
    active_sigs: set[tuple[object, ...]] = field(default_factory=set)
    revisited_sigs: set[tuple[object, ...]] = field(default_factory=set)
    has_side_effects: bool = False

    def get_cfg(self, key: str, fn: ParsedFunction, mod: ParsedModule) -> SSACFG:
        existing = self.cfg_cache.get(key)
        if existing is not None:
            return existing
        built = lower_to_ssa(fn, mod)
        self.cfg_cache[key] = built
        return built

    def add_finding(self, finding: TaintFinding) -> None:
        fk = (
            finding.code.value,
            finding.location.file,
            finding.location.line,
            finding.location.col,
            finding.kind,
            tuple(sorted(finding.secret_sources)),
        )
        if fk not in self.seen_findings:
            self.seen_findings.add(fk)
            self.findings.append(finding)

    def add_inconclusive(self, hint: Hint) -> None:
        hk = (hint.code.value, hint.location.line, hint.message)
        if hk not in self.seen_inconclusives:
            self.seen_inconclusives.add(hk)
            self.inconclusives.append(hint)


@dataclass(frozen=True, slots=True)
class _ControlDependence:
    """Block-level control dependence derived from exact CFG post-dominators."""

    branch_deps: Mapping[int, frozenset[int]]  # block -> decision blocks controlling its execution
    exc_deps: Mapping[int, frozenset[int]]  # block -> try-body blocks whose exception controls it


def _compute_control_dependence(cfg: SSACFG) -> _ControlDependence:
    rpo = cfg.rpo_blocks(include_exceptions=True)
    if not rpo:
        return _ControlDependence(branch_deps={}, exc_deps={})
    nodes = [bb.id for bb in rpo]
    node_set = set(nodes)

    succs: dict[int, list[int]] = {}
    for bb in rpo:
        out: list[int] = [s for s in bb.normal_succs if s in node_set]
        for s in bb.exception_succs:
            if s in node_set and s not in out:
                out.append(s)
        term = bb.terminator
        if isinstance(term, ReturnInstr) or (isinstance(term, RaiseInstr) and not bb.exception_succs):
            out.append(_VIRTUAL_EXIT)
        elif not out:
            out.append(_VIRTUAL_EXIT)
        succs[bb.id] = out
    succs[_VIRTUAL_EXIT] = []

    # Connect blocks stuck in non-exiting loops to _VIRTUAL_EXIT so post-dominators always exist.
    rev: dict[int, list[int]] = {n: [] for n in nodes}
    rev[_VIRTUAL_EXIT] = []
    for u, outs in succs.items():
        for v in outs:
            rev.setdefault(v, []).append(u)
    can_exit: set[int] = {_VIRTUAL_EXIT}
    stack = [_VIRTUAL_EXIT]
    while stack:
        cur = stack.pop()
        for p in rev.get(cur, ()):
            if p not in can_exit:
                can_exit.add(p)
                stack.append(p)
    for n in nodes:
        if n not in can_exit:
            succs[n].append(_VIRTUAL_EXIT)

    all_ids = frozenset(node_set | {_VIRTUAL_EXIT})
    postdom: dict[int, frozenset[int]] = {n: all_ids for n in nodes}
    postdom[_VIRTUAL_EXIT] = frozenset({_VIRTUAL_EXIT})

    postorder = list(reversed(nodes))
    changed = True
    while changed:
        changed = False
        for n in postorder:
            s_list = succs[n]
            common = set(postdom[s_list[0]])
            for s in s_list[1:]:
                common &= postdom[s]
            common.add(n)
            new_pd = frozenset(common)
            if new_pd != postdom[n]:
                postdom[n] = new_pd
                changed = True

    ipdom: dict[int, int] = {}
    for n in nodes:
        strict = postdom[n] - {n}
        target_len = len(strict)
        for d in strict:
            if len(postdom[d]) == target_len:
                ipdom[n] = d
                break

    branch_deps: dict[int, set[int]] = {n: set() for n in nodes}
    exc_deps: dict[int, set[int]] = {n: set() for n in nodes}

    def _mark(u: int, v: int, target_map: dict[int, set[int]]) -> None:
        if v == _VIRTUAL_EXIT or v not in node_set:
            return
        if v in (postdom[u] - {u}):
            return
        stop = ipdom.get(u, _VIRTUAL_EXIT)
        runner: int | None = v
        visited: set[int] = set()
        while runner is not None and runner != stop and runner != _VIRTUAL_EXIT and runner not in visited:
            visited.add(runner)
            if runner in target_map:
                target_map[runner].add(u)
            runner = ipdom.get(runner)

    for bb in rpo:
        term = bb.terminator
        if isinstance(term, (BranchInstr, MatchCaseInstr)):
            for v in bb.normal_succs:
                _mark(bb.id, v, branch_deps)
        if bb.exception_succs:
            for v in (*bb.normal_succs, *bb.exception_succs):
                _mark(bb.id, v, exc_deps)

    return _ControlDependence(
        branch_deps={k: frozenset(v) for k, v in branch_deps.items() if v},
        exc_deps={k: frozenset(v) for k, v in exc_deps.items() if v},
    )


def _static_type_label(typ: StaticType | None) -> str | None:
    if isinstance(typ, BoolType):
        return "bool"
    if isinstance(typ, IntType):
        return "int"
    if isinstance(typ, FloatType):
        return "float"
    if isinstance(typ, StrType):
        return "str"
    if isinstance(typ, BytesType):
        return "bytes"
    if isinstance(typ, NoneType):
        return "None"
    if isinstance(typ, ListType):
        return "list"
    if isinstance(typ, TupleType):
        return "tuple"
    if isinstance(typ, DictType):
        return "dict"
    if isinstance(typ, SetType):
        return "set"
    if isinstance(typ, FrozenSetType):
        return "frozenset"
    return None


def _const_type_label(value: object) -> str | None:
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, int):
        return "int"
    if isinstance(value, float):
        return "float"
    if isinstance(value, str):
        return "str"
    if isinstance(value, bytes):
        return "bytes"
    if value is None:
        return "None"
    return None


_TYPE_NAME_TO_STATIC_TYPE: dict[str, StaticType] = {
    "int": IntType(),
    "bool": BoolType(),
    "float": FloatType(),
    "str": StrType(),
    "bytes": BytesType(),
    "None": NoneType(),
}


def _known_static_type(st: StaticType | None) -> StaticType | None:
    if st is None or isinstance(st, (UnknownType, TopType)):
        return None
    return st


def _type_name_to_static_type(tn: str | None) -> StaticType | None:
    if tn is None:
        return None
    return _TYPE_NAME_TO_STATIC_TYPE.get(tn)


def _iter_elem_type(val: _TaintVal) -> tuple[str | None, StaticType | None]:
    if val.type_name == "range":
        return ("int", IntType())
    if val.type_name in ("bytes", "bytearray") or isinstance(val.static_type, BytesType):
        return ("int", IntType())
    if val.type_name == "str" or isinstance(val.static_type, StrType):
        return ("str", StrType())
    st = val.static_type
    if isinstance(st, (ListType, SetType, FrozenSetType, SequenceType)):
        el = _known_static_type(st.elem)
        return (_static_type_label(el), el)
    if isinstance(st, DictType):
        k = _known_static_type(st.key)
        return (_static_type_label(k), k)
    if (
        isinstance(st, TupleType)
        and st.elems
        and (st.homogeneous or all(e == st.elems[0] for e in st.elems))
    ):
        el = _known_static_type(st.elems[0])
        return (_static_type_label(el), el)
    return (None, None)


def _const_int_index(sl: ast.AST) -> int | None:
    if isinstance(sl, ast.Constant) and type(sl.value) is int:
        return sl.value
    if (
        isinstance(sl, ast.UnaryOp)
        and isinstance(sl.op, ast.USub)
        and isinstance(sl.operand, ast.Constant)
        and type(sl.operand.value) is int
    ):
        return -sl.operand.value
    return None


def _is_dict_taint_val(tv: _TaintVal) -> bool:
    return tv.type_name in ("dict", "Dict", "builtins.dict") or isinstance(tv.static_type, DictType)


def _is_fixed_tuple_inbounds_index(bv: _TaintVal, sl: ast.expr) -> bool:
    st = bv.static_type
    if not isinstance(st, TupleType) or st.homogeneous:
        return False
    idx = _const_int_index(sl)
    return idx is not None and -len(st.elems) <= idx < len(st.elems)


def _subscript_elem_type(bv: _TaintVal, sl: ast.AST) -> tuple[str | None, StaticType | None]:
    if bv.type_name == "str" or isinstance(bv.static_type, StrType):
        return ("str", StrType())
    if bv.type_name in ("bytes", "bytearray") or isinstance(bv.static_type, BytesType):
        return ("int", IntType())
    st = bv.static_type
    if isinstance(st, (ListType, SequenceType)):
        el = _known_static_type(st.elem)
        return (_static_type_label(el), el)
    if isinstance(st, DictType):
        v = _known_static_type(st.val)
        return (_static_type_label(v), v)
    if isinstance(st, TupleType) and st.elems:
        if st.homogeneous:
            el = _known_static_type(st.elems[0])
            return (_static_type_label(el), el)
        idx = _const_int_index(sl)
        if idx is not None and -len(st.elems) <= idx < len(st.elems):
            el = _known_static_type(st.elems[idx])
            return (_static_type_label(el), el)
        if all(e == st.elems[0] for e in st.elems):
            el = _known_static_type(st.elems[0])
            return (_static_type_label(el), el)
    return (None, None)


def _pack_taint(m: Mapping[str, frozenset[str]]) -> tuple[tuple[str, frozenset[str]], ...]:
    return tuple(sorted((k, v) for k, v in m.items() if v))


def _pack_types(m: Mapping[str, str]) -> tuple[tuple[str, str], ...]:
    return tuple(sorted(m.items()))


def _pack_stypes(m: Mapping[str, StaticType]) -> tuple[tuple[str, StaticType], ...]:
    return tuple(sorted(m.items(), key=lambda kv: kv[0]))


def _join_block_state(a: _TaintBlockState, b: _TaintBlockState) -> _TaintBlockState:
    if a == b:
        return a
    vt: dict[str, frozenset[str]] = dict(a.var_taint)
    for k, v in b.var_taint:
        vt[k] = vt.get(k, frozenset()) | v
    vc: dict[str, frozenset[str]] = dict(a.var_cells)
    for k, c in b.var_cells:
        vc[k] = vc.get(k, frozenset()) | c
    vty_a = dict(a.var_types)
    vty_b = dict(b.var_types)
    vty = {k: vty_a[k] for k in vty_a if vty_b.get(k) == vty_a[k]}
    vst_a = dict(a.var_stypes)
    vst_b = dict(b.var_stypes)
    vst = {k: vst_a[k] for k in vst_a if vst_b.get(k) == vst_a[k]}
    ct: dict[str, frozenset[str]] = dict(a.cell_taint)
    for k, v in b.cell_taint:
        ct[k] = ct.get(k, frozenset()) | v
    gt: dict[str, frozenset[str]] = dict(a.global_taint)
    for k, v in b.global_taint:
        gt[k] = gt.get(k, frozenset()) | v
    return _TaintBlockState(
        var_taint=_pack_taint(vt),
        var_cells=_pack_taint(vc),
        var_types=_pack_types(vty),
        cell_taint=_pack_taint(ct),
        global_taint=_pack_taint(gt),
        var_stypes=_pack_stypes(vst),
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


def _is_exception_caught_in_block(
    bb: BasicBlock,
    exc_names: tuple[str, ...] | None,
    cfg: SSACFG,
    scope: ModuleScope,
    scope_id: int,
) -> bool:
    """Return True only when ``bb.exception_succs`` provably catches every name in ``exc_names``."""
    if not bb.exception_succs:
        return False
    caught_all: list[str] = []
    for hbid in bb.exception_succs:
        hbb = cfg.blocks.get(hbid)
        if hbb is None:
            continue
        for ins in hbb.instrs:
            if isinstance(ins, ExceptMatchInstr):
                if ins.exc_type is None:
                    return True
                nodes = ins.exc_type.elts if isinstance(ins.exc_type, ast.Tuple) else [ins.exc_type]
                for n in nodes:
                    ref = scope.resolve_call(n, scope_id)
                    if ref.canonical is not None:
                        caught_all.append(normalize_exc_name(ref.canonical))
                    elif isinstance(n, ast.Name):
                        caught_all.append(normalize_exc_name(n.id))
                break
        else:
            # `with_exc_exit` or `finally_exc` re-raises after cleanup; inspect its own exception_succs!
            if hbb.exception_succs and _is_exception_caught_in_block(hbb, exc_names, cfg, scope, scope_id):
                return True
    if not caught_all or exc_names is None:
        return False
    return all(
        exception_is_covered(en, tuple(caught_all), class_bases=scope.class_bases)
        for en in exc_names
    )


def _raised_exc_tuple(
    exc_expr: ast.expr | None, scope: ModuleScope, scope_id: int
) -> tuple[str, ...] | None:
    if exc_expr is None:
        return None
    target = exc_expr.func if isinstance(exc_expr, ast.Call) else exc_expr
    ref = scope.resolve_call(target, scope_id)
    if ref.canonical is not None:
        return (normalize_exc_name(ref.canonical),)
    if isinstance(target, ast.Name):
        return (normalize_exc_name(target.id),)
    return None


def _all_param_names(fn: ParsedFunction) -> list[str]:
    names = list(fn.param_names())
    if fn.node.args.vararg is not None:
        names.append(fn.node.args.vararg.arg)
    if fn.node.args.kwarg is not None:
        names.append(fn.node.args.kwarg.arg)
    return names


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def analyze_no_leak_taint(
    fn: ParsedFunction,
    mod: ParsedModule,
    secret_args: tuple[str, ...],
    callgraph: CallGraph,
    stubs: StubRegistry,
    *,
    cfg: SSACFG | None = None,
    cfgs: Mapping[str, SSACFG] | None = None,
) -> tuple[list[TaintFinding], list[str]]:
    """Collect explicit and implicit taint flows from ``secret_args`` to observable outputs."""
    findings, missing, _, _ = _run_taint_entrypoint(
        fn, mod, secret_args, callgraph, stubs, mode="no_leak", cfg=cfg, cfgs=cfgs
    )
    return (findings, missing)


def analyze_constant_time_taint(
    fn: ParsedFunction,
    mod: ParsedModule,
    secret_args: tuple[str, ...],
    callgraph: CallGraph,
    stubs: StubRegistry,
    *,
    cfg: SSACFG | None = None,
    cfgs: Mapping[str, SSACFG] | None = None,
) -> tuple[list[TaintFinding], list[str]]:
    """Collect secret-dependent branches, loop bounds, indices, divisors, and variable-time ops."""
    findings, missing, _, _ = _run_taint_entrypoint(
        fn, mod, secret_args, callgraph, stubs, mode="constant_time", cfg=cfg, cfgs=cfgs
    )
    return (findings, missing)


def check_no_leak(
    fn: ParsedFunction,
    mod: ParsedModule,
    spec: ParsedGuarantee,
    callgraph: CallGraph,
    stubs: StubRegistry,
    *,
    timeout_ms: int = 5_000,
    bmc_depth: int = 16,
    cfg: SSACFG | None = None,
    cfgs: Mapping[str, SSACFG] | None = None,
) -> CheckResult:
    """Verify ``@no_leak`` via SSACFG taint analysis with Z3 2-way self-composition refinement."""
    if mod.scope is None:
        return _missing_scope_result(fn, "no_leak", spec.location)

    findings, missing, inconclusives, has_side_effects = _run_taint_entrypoint(
        fn, mod, spec.secret_args, callgraph, stubs, mode="no_leak", cfg=cfg, cfgs=cfgs
    )
    if missing:
        return _unknown_param_result(fn, "no_leak", missing[0], spec.location)

    if not findings and not inconclusives:
        return CheckResult(
            function=fn.name,
            qualname=fn.qualname,
            guarantee="no_leak",
            outcome=Outcome.VERIFIED,
            proof_basis=ProofBasis.DEDUCTIVE_EFFECT,
            message=f"Verified @no_leak({list(spec.secret_args)!r}) for `{fn.qualname}`.",
            location=spec.location,
        )

    # For pure return or SMT-refinable fault-channel candidate leaks with no side effects
    # or inconclusive stops, try semantic non-interference via Z3 2-way self-composition.
    # MissingBackendError propagates.
    if (
        findings
        and not has_side_effects
        and not inconclusives
        and all(f.kind == "return" or f.smt_refinable for f in findings)
    ):
        from guarantees.analyzer.backends.smt_relational import refine_no_leak_smt

        refined = refine_no_leak_smt(
            fn,
            mod,
            spec,
            stubs,
            timeout_ms=timeout_ms,
            bmc_depth=bmc_depth,
            cfg=cfg,
            cfgs=cfgs,
            workspace_funcs=callgraph.functions,
        )
        if refined is not None:
            return refined

    if findings:
        first = findings[0]
        return CheckResult(
            function=fn.name,
            qualname=fn.qualname,
            guarantee="no_leak",
            outcome=Outcome.REFUTED,
            proof_basis=ProofBasis.COUNTEREXAMPLE_STATIC,
            reason_code=first.code,
            message=f"Refuted @no_leak: {first.message} (line {first.location.line}).",
            location=first.location,
            counterexample=Counterexample(
                branch_path=(fn.qualname, f"secrets={sorted(first.secret_sources)}")
            ),
        )

    first_h = inconclusives[0]
    return CheckResult(
        function=fn.name,
        qualname=fn.qualname,
        guarantee="no_leak",
        outcome=Outcome.INCONCLUSIVE,
        proof_basis=ProofBasis.UNPROVEN_SUBSET,
        reason_code=first_h.code,
        message=f"Cannot verify @no_leak: {first_h.message}",
        location=first_h.location,
        hints=tuple(inconclusives),
    )


def check_constant_time(
    fn: ParsedFunction,
    mod: ParsedModule,
    spec: ParsedGuarantee,
    callgraph: CallGraph,
    stubs: StubRegistry,
    *,
    timeout_ms: int = 5_000,
    bmc_depth: int = 16,
    cfg: SSACFG | None = None,
    cfgs: Mapping[str, SSACFG] | None = None,
) -> CheckResult:
    """Verify ``@constant_time`` via SSACFG taint analysis with Z3 2-way witness refinement."""
    if mod.scope is None:
        return _missing_scope_result(fn, "constant_time", spec.location)

    findings, missing, inconclusives, _ = _run_taint_entrypoint(
        fn, mod, spec.secret_args, callgraph, stubs, mode="constant_time", cfg=cfg, cfgs=cfgs
    )
    if missing:
        return _unknown_param_result(fn, "constant_time", missing[0], spec.location)

    if not findings and not inconclusives:
        return CheckResult(
            function=fn.name,
            qualname=fn.qualname,
            guarantee="constant_time",
            outcome=Outcome.VERIFIED,
            proof_basis=ProofBasis.DEDUCTIVE_EFFECT,
            message=f"Verified @constant_time({list(spec.secret_args)!r}) for `{fn.qualname}`.",
            location=spec.location,
        )

    if (
        findings
        and not inconclusives
        and all(f.expr is not None or (f.kind == "exception" and f.smt_refinable) for f in findings)
    ):
        from guarantees.analyzer.backends.smt_relational import refine_constant_time_smt

        refined = refine_constant_time_smt(
            fn,
            mod,
            spec,
            findings,
            stubs,
            timeout_ms=timeout_ms,
            bmc_depth=bmc_depth,
            cfg=cfg,
            cfgs=cfgs,
            workspace_funcs=callgraph.functions,
        )
        if refined is not None:
            return refined

    if findings:
        first = findings[0]
        return CheckResult(
            function=fn.name,
            qualname=fn.qualname,
            guarantee="constant_time",
            outcome=Outcome.REFUTED,
            proof_basis=ProofBasis.COUNTEREXAMPLE_STATIC,
            reason_code=first.code,
            message=f"Refuted @constant_time: {first.message} (line {first.location.line}).",
            location=first.location,
            counterexample=Counterexample(
                branch_path=(fn.qualname, f"secrets={sorted(first.secret_sources)}")
            ),
        )

    first_h = inconclusives[0]
    return CheckResult(
        function=fn.name,
        qualname=fn.qualname,
        guarantee="constant_time",
        outcome=Outcome.INCONCLUSIVE,
        proof_basis=ProofBasis.UNPROVEN_SUBSET,
        reason_code=first_h.code,
        message=f"Cannot verify @constant_time: {first_h.message}",
        location=first_h.location,
        hints=tuple(inconclusives),
    )


def _missing_scope_result(fn: ParsedFunction, gname: str, loc: SourceLocation) -> CheckResult:
    return CheckResult(
        function=fn.name,
        qualname=fn.qualname,
        guarantee=gname,
        outcome=Outcome.INCONCLUSIVE,
        proof_basis=ProofBasis.UNPROVEN_SUBSET,
        reason_code=ReasonCode.UNSUPPORTED_CONSTRUCT,
        message=f"Cannot verify @{gname}: missing lexical scope for `{fn.qualname}`.",
        location=loc,
        hints=(
            Hint(
                code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                message="Module scope is unavailable.",
                location=loc,
                suggestion="Fix syntax/parse errors before running security analysis.",
            ),
        ),
    )


def _unknown_param_result(
    fn: ParsedFunction, gname: str, missing: str, loc: SourceLocation
) -> CheckResult:
    return CheckResult(
        function=fn.name,
        qualname=fn.qualname,
        guarantee=gname,
        outcome=Outcome.INCONCLUSIVE,
        proof_basis=ProofBasis.UNPROVEN_SUBSET,
        reason_code=ReasonCode.UNKNOWN_PARAM,
        message=f"Cannot verify @{gname}: parameter `{missing}` not found in `{fn.qualname}`.",
        location=loc,
        hints=(
            Hint(
                code=ReasonCode.UNKNOWN_PARAM,
                message=f"Unknown secret parameter `{missing}`.",
                location=loc,
                suggestion=f"Use valid parameter names from {_all_param_names(fn)}.",
            ),
        ),
    )


def _run_taint_entrypoint(
    fn: ParsedFunction,
    mod: ParsedModule,
    secret_args: tuple[str, ...],
    callgraph: CallGraph,
    stubs: StubRegistry,
    *,
    mode: str,
    cfg: SSACFG | None,
    cfgs: Mapping[str, SSACFG] | None,
) -> tuple[list[TaintFinding], list[str], list[Hint], bool]:
    if mod.scope is None:
        return (
            [],
            [],
            [
                Hint(
                    code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                    message=f"missing lexical scope for `{fn.qualname}`",
                    location=fn.location,
                    suggestion="Fix syntax/parse errors before running security analysis.",
                )
            ],
            False,
        )
    all_params = _all_param_names(fn)
    missing = [s for s in secret_args if s not in all_params]
    if missing:
        return ([], missing, [], False)

    fn_key = callgraph.key_for_function(fn)
    cfg_cache: dict[str, SSACFG] = dict(cfgs) if cfgs is not None else {}
    if cfg is not None:
        cfg_cache[fn_key] = cfg

    ctx = _TaintRunContext(
        mode=mode,
        callgraph=callgraph,
        stubs=stubs,
        cfg_cache=cfg_cache,
    )
    arg_taints = {p: (frozenset({p}) if p in secret_args else frozenset()) for p in all_params}
    # At the top-level entrypoint, every parameter aliases an external caller-owned cell.
    arg_owners = {p: frozenset({f"caller_param:{p}"}) for p in all_params}
    _analyze_taint_function(
        fn_key=fn_key,
        fn=fn,
        mod=mod,
        arg_taints=arg_taints,
        arg_owners=arg_owners,
        entry_pc=frozenset(),
        init_globals={},
        is_top_level=True,
        ctx=ctx,
    )
    return (ctx.findings, [], ctx.inconclusives, ctx.has_side_effects)


# ---------------------------------------------------------------------------
# Memoized inter-procedural & SSACFG intra-procedural taint engine
# ---------------------------------------------------------------------------


def _analyze_taint_function(
    *,
    fn_key: str,
    fn: ParsedFunction,
    mod: ParsedModule,
    arg_taints: Mapping[str, frozenset[str]],
    arg_owners: Mapping[str, frozenset[str]],
    entry_pc: frozenset[str],
    init_globals: Mapping[str, frozenset[str]],
    is_top_level: bool,
    ctx: _TaintRunContext,
) -> _TaintCallSummary:
    if mod.scope is None:
        ctx.add_inconclusive(
            Hint(
                code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                message=f"callee `{fn.qualname}` lacks scope information",
                location=fn.location,
                suggestion="Fix parse errors in the callee module.",
            )
        )
        return _TaintCallSummary(has_side_effects=True)

    sig = (
        fn_key,
        is_top_level,
        tuple(sorted((k, tuple(sorted(v))) for k, v in arg_taints.items() if v)),
        tuple(sorted((k, tuple(sorted(v))) for k, v in arg_owners.items() if v)),
        tuple(sorted(entry_pc)),
        tuple(sorted((k, tuple(sorted(v))) for k, v in init_globals.items() if v)),
    )
    if sig in ctx.active_sigs:
        ctx.revisited_sigs.add(sig)
        return ctx.memo.get(sig, _TaintCallSummary())
    if sig in ctx.memo:
        return ctx.memo[sig]
    if len(ctx.memo) >= _MAX_MEMO_ENTRIES:
        ctx.add_inconclusive(
            Hint(
                code=ReasonCode.SOLVER_UNKNOWN,
                message=f"inter-procedural taint context limit ({_MAX_MEMO_ENTRIES}) exceeded at `{fn.qualname}`",
                location=fn.location,
                suggestion="Reduce recursive call branching or simplify helper signatures.",
            )
        )
        ctx.has_side_effects = True
        return _TaintCallSummary(has_side_effects=True)

    ctx.memo[sig] = _TaintCallSummary()
    ctx.active_sigs.add(sig)
    try:
        prev_key = ctx.memo[sig].key_tuple()
        converged_rec = False
        for _ in range(_MAX_REC_ROUNDS):
            ctx.revisited_sigs.discard(sig)
            summary = _run_taint_cfg(
                fn_key=fn_key,
                fn=fn,
                mod=mod,
                arg_taints=arg_taints,
                arg_owners=arg_owners,
                entry_pc=entry_pc,
                init_globals=init_globals,
                is_top_level=is_top_level,
                ctx=ctx,
            )
            ctx.memo[sig] = summary
            new_key = summary.key_tuple()
            if sig not in ctx.revisited_sigs or new_key == prev_key:
                converged_rec = True
                break
            prev_key = new_key
        if not converged_rec:
            ctx.add_inconclusive(
                Hint(
                    code=ReasonCode.SOLVER_UNKNOWN,
                    message=f"recursive taint summary for `{fn.qualname}` did not converge",
                    location=fn.location,
                    suggestion="Break large mutual recursion cycles or add explicit contracts.",
                )
            )
        return ctx.memo[sig]
    finally:
        ctx.active_sigs.discard(sig)


def _run_taint_cfg(
    *,
    fn_key: str,
    fn: ParsedFunction,
    mod: ParsedModule,
    arg_taints: Mapping[str, frozenset[str]],
    arg_owners: Mapping[str, frozenset[str]],
    entry_pc: frozenset[str],
    init_globals: Mapping[str, frozenset[str]],
    is_top_level: bool,
    ctx: _TaintRunContext,
) -> _TaintCallSummary:
    assert mod.scope is not None
    scope = mod.scope
    fn_sid = id(fn.node)
    fn_scope: ScopeInfo = scope.get_scope(fn.node)
    cfg = ctx.get_cfg(fn_key, fn, mod)
    rpo = cfg.rpo_blocks(include_exceptions=True)
    if not rpo:
        return _TaintCallSummary()

    cdep = _compute_control_dependence(cfg)
    rev_branch_deps: dict[int, list[int]] = {}
    for dst, srcs in cdep.branch_deps.items():
        for s in srcs:
            rev_branch_deps.setdefault(s, []).append(dst)
    rev_exc_deps: dict[int, list[int]] = {}
    for dst, srcs in cdep.exc_deps.items():
        for s in srcs:
            rev_exc_deps.setdefault(s, []).append(dst)

    rpo_rank = {bb.id: i for i, bb in enumerate(rpo)}
    param_names = fn.param_names()
    param_idx = {p: i for i, p in enumerate(param_names)}

    init_vt: dict[str, frozenset[str]] = {}
    init_vc: dict[str, frozenset[str]] = {}
    init_vty: dict[str, str] = {}
    init_vst: dict[str, StaticType] = {}
    init_ct: dict[str, frozenset[str]] = {}
    for pname, tset in arg_taints.items():
        owners = arg_owners.get(pname, frozenset())
        p_cell = f"arg:{pname}"
        all_c = owners | {p_cell}
        init_vc[pname] = frozenset(all_c)
        if tset:
            init_vt[pname] = tset
            init_ct[p_cell] = tset
        p_st = _known_static_type(cfg.param_types.get(pname))
        if p_st is not None:
            init_vst[pname] = p_st
        tlabel = _static_type_label(p_st)
        if tlabel is None:
            raw_t = fn_scope.param_types.get(pname)
            if raw_t:
                tlabel = raw_t
        if tlabel is not None:
            init_vty[pname] = tlabel

    init_state = _TaintBlockState(
        var_taint=_pack_taint(init_vt),
        var_cells=_pack_taint(init_vc),
        var_types=_pack_types(init_vty),
        cell_taint=_pack_taint(init_ct),
        global_taint=_pack_taint(init_globals),
        var_stypes=_pack_stypes(init_vst),
    )

    in_states: dict[int, _TaintBlockState] = {cfg.entry_id: init_state}
    branch_taint: dict[int, frozenset[str]] = {}
    exc_taint: dict[int, frozenset[str]] = {}

    worklist: list[int] = [cfg.entry_id]
    queued: set[int] = {cfg.entry_id}
    max_steps = max(_MIN_WORKLIST_STEPS, len(rpo) * _MAX_WORKLIST_FACTOR)
    steps = 0
    converged = True

    ret_taint: set[str] = set()
    out_mut_args: dict[int, frozenset[str]] = {}
    out_globals: dict[str, frozenset[str]] = {k: v for k, v in init_globals.items() if v}
    may_raise_out: set[str] = set()
    fn_has_side_effects = False

    def _effective_pc(bid: int) -> frozenset[str]:
        acc = set(entry_pc)
        for u in cdep.branch_deps.get(bid, ()):
            acc.update(branch_taint.get(u, ()))
        for u in cdep.exc_deps.get(bid, ()):
            acc.update(exc_taint.get(u, ()))
        return frozenset(acc)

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

    def _read_cells(
        cells: frozenset[str],
        ct: Mapping[str, frozenset[str]],
        gt: Mapping[str, frozenset[str]],
    ) -> frozenset[str]:
        acc: set[str] = set()
        for cid in cells:
            acc.update(ct.get(cid, ()))
            if cid.startswith("global:"):
                acc.update(gt.get(cid[len("global:") :], ()))
        return frozenset(acc)

    def _mutate_cells(
        cells: frozenset[str],
        taint_written: frozenset[str],
        pc: frozenset[str],
        ct: dict[str, frozenset[str]],
        gt: dict[str, frozenset[str]],
        loc: SourceLocation,
        desc: str,
    ) -> None:
        nonlocal fn_has_side_effects
        eff = taint_written | pc
        caller_param_owners: list[str] = []
        global_owners: list[str] = []
        for cid in sorted(cells):
            if eff:
                ct[cid] = ct.get(cid, frozenset()) | eff
            if cid.startswith("caller_param:"):
                fn_has_side_effects = True
                ctx.has_side_effects = True
                caller_param_owners.append(cid[len("caller_param:") :])
            elif cid.startswith("global:"):
                fn_has_side_effects = True
                ctx.has_side_effects = True
                gk = cid[len("global:") :]
                if eff:
                    gt[gk] = gt.get(gk, frozenset()) | eff
                    out_globals[gk] = out_globals.get(gk, frozenset()) | eff
                global_owners.append(gk)
            elif cid.startswith("arg:"):
                pname = cid[len("arg:") :]
                pi = param_idx.get(pname)
                if pi is not None and eff:
                    out_mut_args[pi] = out_mut_args.get(pi, frozenset()) | eff

        if ctx.mode == "no_leak" and eff:
            is_impl = not taint_written and bool(pc)
            code = ReasonCode.IMPLICIT_SECRET_LEAK if is_impl else ReasonCode.SECRET_LEAK
            if caller_param_owners:
                ctx.add_finding(
                    TaintFinding(
                        code=code,
                        message=(
                            f"secret {sorted(eff)} mutated into caller parameter "
                            f"{sorted(set(caller_param_owners))} via {desc}"
                        ),
                        location=loc,
                        kind="param",
                        secret_sources=eff,
                    )
                )
            if global_owners:
                ctx.add_finding(
                    TaintFinding(
                        code=code,
                        message=(
                            f"secret {sorted(eff)} written into global state "
                            f"{sorted(set(global_owners))} via {desc}"
                        ),
                        location=loc,
                        kind="global",
                        secret_sources=eff,
                    )
                )

    def _record_fault_channel(
        bb: BasicBlock,
        fault_taint: frozenset[str],
        pc: frozenset[str],
        exc_names: tuple[str, ...] | None,
        loc: SourceLocation,
        desc: str,
        cur_exc_acc: set[str],
        scope_id: int,
        *,
        smt_refinable: bool = False,
        expr: ast.expr | None = None,
    ) -> None:
        eff = fault_taint | pc
        if not eff:
            return
        if bb.exception_succs:
            cur_exc_acc.update(eff)
        caught = _is_exception_caught_in_block(bb, exc_names, cfg, scope, scope_id)
        if not caught:
            may_raise_out.update(eff)
            if ctx.mode == "no_leak" and is_top_level:
                ctx.add_finding(
                    TaintFinding(
                        code=ReasonCode.IMPLICIT_SECRET_LEAK,
                        message=f"secret {sorted(eff)} may leak via uncaught exception from {desc}",
                        location=loc,
                        kind="exception",
                        secret_sources=eff,
                        smt_refinable=smt_refinable,
                    )
                )
        if ctx.mode == "constant_time":
            ctx.add_finding(
                TaintFinding(
                    code=ReasonCode.SECRET_BRANCH,
                    message=(
                        f"secret {sorted(eff)} may cause timing-observable "
                        f"{'caught ' if caught else ''}exception from {desc}"
                    ),
                    location=loc,
                    kind="exception",
                    secret_sources=eff,
                    expr=expr if (is_top_level and smt_refinable) else None,
                    smt_refinable=smt_refinable and is_top_level,
                )
            )

    def _record_mixed_float_overflow(
        op: ast.operator,
        lhs: _TaintVal,
        rhs: _TaintVal,
        pc: frozenset[str],
        bb: BasicBlock,
        loc: SourceLocation,
        desc: str,
        cur_exc_acc: set[str],
        scope_id: int,
    ) -> None:
        if not isinstance(op, (ast.Add, ast.Sub, ast.Mult, ast.FloorDiv, ast.Mod)):
            return
        if lhs.type_name == "float" and (rhs.taint or pc) and rhs.type_name in ("int", "bool", None):
            _record_fault_channel(
                bb, rhs.taint, pc, ("OverflowError",), loc, desc, cur_exc_acc, scope_id, smt_refinable=True
            )
        elif rhs.type_name == "float" and (lhs.taint or pc) and lhs.type_name in ("int", "bool", None):
            _record_fault_channel(
                bb, lhs.taint, pc, ("OverflowError",), loc, desc, cur_exc_acc, scope_id, smt_refinable=True
            )

    def _bind_name(
        name: str,
        val: _TaintVal,
        pc: frozenset[str],
        vt: dict[str, frozenset[str]],
        vc: dict[str, frozenset[str]],
        vty: dict[str, str],
        vst: dict[str, StaticType],
        ct: dict[str, frozenset[str]],
        gt: dict[str, frozenset[str]],
        loc: SourceLocation,
        *,
        is_synthetic: bool = False,
    ) -> None:
        nonlocal fn_has_side_effects
        eff = val.taint | pc
        if not is_synthetic:
            if name in fn_scope.globals_declared:
                gk = f"{mod.module_name}.{name}"
                fn_has_side_effects = True
                ctx.has_side_effects = True
                gt[gk] = (gt.get(gk, frozenset()) | eff) if pc else eff
                if eff:
                    out_globals[gk] = out_globals.get(gk, frozenset()) | eff
                    ct[f"global:{gk}"] = ct.get(f"global:{gk}", frozenset()) | eff
                    if ctx.mode == "no_leak":
                        is_impl = not val.taint and bool(pc)
                        ctx.add_finding(
                            TaintFinding(
                                code=ReasonCode.IMPLICIT_SECRET_LEAK if is_impl else ReasonCode.SECRET_LEAK,
                                message=f"secret {sorted(eff)} written to global variable `{name}`",
                                location=loc,
                                kind="global",
                                secret_sources=eff,
                            )
                        )
                return
            if name in fn_scope.nonlocals_declared:
                gk = f"{mod.module_name}.<nonlocal>.{name}"
                fn_has_side_effects = True
                ctx.has_side_effects = True
                gt[gk] = (gt.get(gk, frozenset()) | eff) if pc else eff
                if eff:
                    out_globals[gk] = out_globals.get(gk, frozenset()) | eff
                    ct[f"global:{gk}"] = ct.get(f"global:{gk}", frozenset()) | eff
                    if ctx.mode == "no_leak":
                        is_impl = not val.taint and bool(pc)
                        ctx.add_finding(
                            TaintFinding(
                                code=ReasonCode.IMPLICIT_SECRET_LEAK if is_impl else ReasonCode.SECRET_LEAK,
                                message=f"secret {sorted(eff)} written to nonlocal variable `{name}`",
                                location=loc,
                                kind="global",
                                secret_sources=eff,
                            )
                        )
                return

        if pc:
            new_t = vt.get(name, frozenset()) | eff
            new_c = vc.get(name, frozenset()) | val.cells
        else:
            new_t = eff
            new_c = val.cells
        if new_t:
            vt[name] = new_t
        else:
            vt.pop(name, None)
        if new_c:
            vc[name] = new_c
        else:
            vc.pop(name, None)
        if val.type_name is not None:
            vty[name] = val.type_name
        elif not pc:
            vty.pop(name, None)
        if val.static_type is not None:
            vst[name] = val.static_type
        elif not pc:
            vst.pop(name, None)

    def _lookup_name(
        name: str,
        vt: Mapping[str, frozenset[str]],
        vc: Mapping[str, frozenset[str]],
        vty: Mapping[str, str],
        vst: Mapping[str, StaticType],
        ct: Mapping[str, frozenset[str]],
        gt: Mapping[str, frozenset[str]],
        scope_id: int,
    ) -> _TaintVal:
        if name not in fn_scope.globals_declared and name not in fn_scope.nonlocals_declared:
            if name in vt or name in vc or name in vty or name in vst:
                cells = vc.get(name, frozenset())
                t = vt.get(name, frozenset()) | _read_cells(cells, ct, gt)
                return _TaintVal(t, cells, vty.get(name), vst.get(name))
        gk = _global_key(name, scope_id)
        if gk is not None:
            cid = f"global:{gk}"
            t = gt.get(gk, frozenset()) | ct.get(cid, frozenset())
            mod_t = scope.module_scope().var_types.get(name)
            return _TaintVal(t, frozenset({cid}), mod_t, _type_name_to_static_type(mod_t))
        return _TaintVal(frozenset(), frozenset(), None, None)

    def _check_ct_aug_op(
        aug_op: ast.operator,
        lhs_taint: frozenset[str],
        lhs_type: str | None,
        rhs_taint: frozenset[str],
        rhs_type: str | None,
        loc: SourceLocation,
    ) -> None:
        if ctx.mode != "constant_time":
            return
        sec = lhs_taint | rhs_taint
        if not sec:
            return
        both_scalar = (
            lhs_type in _SCALAR_TYPE_NAMES
            and rhs_type in _SCALAR_TYPE_NAMES
            and not isinstance(aug_op, ast.MatMult)
        )
        if isinstance(aug_op, (ast.Div, ast.FloorDiv, ast.Mod, ast.LShift, ast.RShift)):
            if rhs_taint:
                ctx.add_finding(
                    TaintFinding(
                        code=ReasonCode.SECRET_DIVISOR,
                        message=(
                            f"augmented `{type(aug_op).__name__}` operand depends on "
                            f"secret {sorted(rhs_taint)}"
                        ),
                        location=loc,
                        kind="divisor",
                        secret_sources=rhs_taint,
                        expr=None,
                    )
                )
            elif not both_scalar:
                ctx.add_finding(
                    TaintFinding(
                        code=ReasonCode.SECRET_BRANCH,
                        message=(
                            f"non-scalar augmented `{type(aug_op).__name__}` depends on "
                            f"secret {sorted(sec)}"
                        ),
                        location=loc,
                        kind="branch",
                        secret_sources=sec,
                        expr=None,
                    )
                )
        elif isinstance(aug_op, ast.Pow):
            ctx.add_finding(
                TaintFinding(
                    code=ReasonCode.SECRET_DIVISOR,
                    message=(
                        f"augmented `{type(aug_op).__name__}` operand depends on "
                        f"secret {sorted(sec)}"
                    ),
                    location=loc,
                    kind="divisor",
                    secret_sources=sec,
                    expr=None,
                )
            )
        elif isinstance(aug_op, (ast.Mult, ast.Add, ast.Sub, ast.BitAnd, ast.BitOr, ast.BitXor, ast.MatMult)):
            if not both_scalar:
                ctx.add_finding(
                    TaintFinding(
                        code=ReasonCode.SECRET_BRANCH,
                        message=(
                            f"variable-time non-scalar augmented `{type(aug_op).__name__}` "
                            f"depends on secret {sorted(sec)}"
                        ),
                        location=loc,
                        kind="branch",
                        secret_sources=sec,
                        expr=None,
                    )
                )

    def _assign_target_ast(
        tgt: ast.AST,
        rhs: _TaintVal,
        pc: frozenset[str],
        bb: BasicBlock,
        vt: dict[str, frozenset[str]],
        vc: dict[str, frozenset[str]],
        vty: dict[str, str],
        vst: dict[str, StaticType],
        ct: dict[str, frozenset[str]],
        gt: dict[str, frozenset[str]],
        cur_exc_acc: set[str],
        scope_id: int,
        *,
        aug_op: ast.operator | None = None,
    ) -> None:
        loc = SourceLocation.from_node(fn.filename, tgt)
        if isinstance(tgt, ast.Name):
            if aug_op is not None:
                prev = _lookup_name(tgt.id, vt, vc, vty, vst, ct, gt, scope_id)
                _check_ct_aug_op(aug_op, prev.taint, prev.type_name, rhs.taint, rhs.type_name, loc)
                if isinstance(aug_op, (ast.Div, ast.FloorDiv, ast.Mod)) and (rhs.taint or pc):
                    _record_fault_channel(
                        bb, rhs.taint, pc, ("ZeroDivisionError",), loc, f"`{ast.unparse(tgt)} ...=`", cur_exc_acc, scope_id, smt_refinable=True
                    )
                if isinstance(aug_op, ast.Div) and (prev.taint or pc) and prev.type_name in ("int", "bool", None):
                    _record_fault_channel(
                        bb, prev.taint, pc, ("OverflowError",), loc, f"`{ast.unparse(tgt)} ...=`", cur_exc_acc, scope_id, smt_refinable=True
                    )
                _record_mixed_float_overflow(
                    aug_op, prev, rhs, pc, bb, loc, f"`{ast.unparse(tgt)} ...=`", cur_exc_acc, scope_id
                )
                combined_t = prev.taint | rhs.taint
                if prev.type_name not in _SCALAR_TYPE_NAMES and prev.type_name not in ("str", "bytes", "tuple", "frozenset", "None"):
                    _mutate_cells(prev.cells, combined_t, pc, ct, gt, loc, f"`{ast.unparse(tgt)} ...=`")
                res_t: str | None = None
                res_st: StaticType | None = None
                if prev.type_name in _SCALAR_TYPE_NAMES and rhs.type_name in _SCALAR_TYPE_NAMES:
                    res_t = "float" if ("float" in (prev.type_name, rhs.type_name) or isinstance(aug_op, ast.Div)) else "int"
                    res_st = _type_name_to_static_type(res_t)
                elif prev.type_name in _SEQUENCE_TYPE_NAMES:
                    res_t = prev.type_name
                    if (
                        (isinstance(aug_op, ast.Mult) and rhs.type_name in ("int", "bool"))
                        or (isinstance(aug_op, ast.Add) and prev.static_type is not None and prev.static_type == rhs.static_type)
                    ):
                        res_st = prev.static_type
                elif rhs.type_name in _SEQUENCE_TYPE_NAMES:
                    res_t = rhs.type_name
                    if isinstance(aug_op, ast.Mult) and prev.type_name in ("int", "bool"):
                        res_st = rhs.static_type
                _bind_name(
                    tgt.id,
                    _TaintVal(combined_t, prev.cells | rhs.cells, res_t, res_st),
                    pc, vt, vc, vty, vst, ct, gt, loc,
                )
            else:
                _bind_name(tgt.id, rhs, pc, vt, vc, vty, vst, ct, gt, loc)
            return

        if isinstance(tgt, ast.Subscript):
            sl_val = _eval_expr(tgt.slice, pc, bb, vt, vc, vty, vst, ct, gt, cur_exc_acc, scope_id)
            base_val = _eval_expr(tgt.value, pc, bb, vt, vc, vty, vst, ct, gt, cur_exc_acc, scope_id)
            if ctx.mode == "constant_time" and sl_val.taint:
                ctx.add_finding(
                    TaintFinding(
                        code=ReasonCode.SECRET_INDEX,
                        message=f"store index `{ast.unparse(tgt.slice)}` depends on secret {sorted(sl_val.taint)}",
                        location=SourceLocation.from_node(fn.filename, tgt.slice),
                        kind="index",
                        secret_sources=sl_val.taint,
                        expr=tgt.slice if (is_top_level and isinstance(tgt.slice, ast.expr) and not isinstance(tgt.slice, ast.Slice)) else None,
                    )
                )
            if ctx.mode == "constant_time" and base_val.taint and _is_dict_taint_val(base_val):
                ctx.add_finding(
                    TaintFinding(
                        code=ReasonCode.SECRET_INDEX,
                        message=f"dict store `{ast.unparse(tgt)}` accesses secret dict {sorted(base_val.taint)}",
                        location=loc,
                        kind="index",
                        secret_sources=base_val.taint,
                        expr=None,
                    )
                )
            if (sl_val.taint or base_val.taint or pc) and not isinstance(tgt.slice, ast.Slice):
                _record_fault_channel(
                    bb,
                    sl_val.taint | base_val.taint,
                    pc,
                    ("IndexError", "KeyError", "TypeError"),
                    loc,
                    f"`{ast.unparse(tgt)}`",
                    cur_exc_acc,
                    scope_id,
                    smt_refinable=True,
                    expr=tgt,
                )
            if aug_op is not None:
                _check_ct_aug_op(aug_op, base_val.taint | sl_val.taint, None, rhs.taint, rhs.type_name, loc)
            if aug_op is not None and isinstance(aug_op, (ast.Div, ast.FloorDiv, ast.Mod)) and (rhs.taint or pc):
                _record_fault_channel(
                    bb, rhs.taint, pc, ("ZeroDivisionError",), loc, f"`{ast.unparse(tgt)}`", cur_exc_acc, scope_id, smt_refinable=True
                )
            if aug_op is not None and isinstance(aug_op, ast.Div) and (base_val.taint or sl_val.taint or pc):
                _record_fault_channel(
                    bb, base_val.taint | sl_val.taint, pc, ("OverflowError",), loc, f"`{ast.unparse(tgt)}`", cur_exc_acc, scope_id, smt_refinable=True
                )
            if aug_op is not None:
                _record_mixed_float_overflow(
                    aug_op,
                    _TaintVal(base_val.taint | sl_val.taint, base_val.cells, None),
                    rhs,
                    pc,
                    bb,
                    loc,
                    f"`{ast.unparse(tgt)}`",
                    cur_exc_acc,
                    scope_id,
                )
            # Include slice taint in stored container taint (`arr[secret] = 1; return arr[2]`).
            stored_t = rhs.taint | sl_val.taint
            _mutate_cells(base_val.cells, stored_t, pc, ct, gt, loc, f"`{ast.unparse(tgt)}`")
            if isinstance(tgt.value, ast.Name):
                eff = stored_t | pc
                if eff:
                    vt[tgt.value.id] = vt.get(tgt.value.id, frozenset()) | eff
                if rhs.cells:
                    vc[tgt.value.id] = vc.get(tgt.value.id, frozenset()) | rhs.cells
            return

        if isinstance(tgt, ast.Attribute):
            base_val = _eval_expr(tgt.value, pc, bb, vt, vc, vty, vst, ct, gt, cur_exc_acc, scope_id)
            if aug_op is not None:
                _check_ct_aug_op(aug_op, base_val.taint, None, rhs.taint, rhs.type_name, loc)
            _mutate_cells(base_val.cells, rhs.taint, pc, ct, gt, loc, f"`{ast.unparse(tgt)}`")
            if isinstance(tgt.value, ast.Name):
                eff = rhs.taint | pc
                if eff:
                    vt[tgt.value.id] = vt.get(tgt.value.id, frozenset()) | eff
                if rhs.cells:
                    vc[tgt.value.id] = vc.get(tgt.value.id, frozenset()) | rhs.cells
            return

        if isinstance(tgt, (ast.Tuple, ast.List)):
            for e in tgt.elts:
                _assign_target_ast(e, rhs, pc, bb, vt, vc, vty, vst, ct, gt, cur_exc_acc, scope_id)
            return

        if isinstance(tgt, ast.Starred):
            _assign_target_ast(tgt.value, rhs, pc, bb, vt, vc, vty, vst, ct, gt, cur_exc_acc, scope_id)

    def _assign_unpack(
        utgt: UnpackTarget,
        rhs_expr: ast.expr | None,
        rhs_val: _TaintVal,
        pc: frozenset[str],
        bb: BasicBlock,
        vt: dict[str, frozenset[str]],
        vc: dict[str, frozenset[str]],
        vty: dict[str, str],
        vst: dict[str, StaticType],
        ct: dict[str, frozenset[str]],
        gt: dict[str, frozenset[str]],
        cur_exc_acc: set[str],
        scope_id: int,
        loc: SourceLocation,
    ) -> None:
        if utgt.kind == "name" and utgt.var is not None:
            _bind_name(utgt.var.name, rhs_val, pc, vt, vc, vty, vst, ct, gt, loc)
            return
        if utgt.kind in ("subscript", "attr") and utgt.target_ast is not None:
            _assign_target_ast(utgt.target_ast, rhs_val, pc, bb, vt, vc, vty, vst, ct, gt, cur_exc_acc, scope_id)
            return
        if utgt.kind == "starred" and utgt.children:
            _assign_unpack(utgt.children[0], None, rhs_val, pc, bb, vt, vc, vty, vst, ct, gt, cur_exc_acc, scope_id, loc)
            return
        if utgt.kind == "sequence":
            if (
                isinstance(rhs_expr, (ast.Tuple, ast.List))
                and len(rhs_expr.elts) == len(utgt.children)
                and not any(isinstance(e, ast.Starred) for e in rhs_expr.elts)
                and not any(c.kind == "starred" for c in utgt.children)
            ):
                for c_tgt, c_expr in zip(utgt.children, rhs_expr.elts):
                    c_val = _peek_expr(c_expr, pc, bb, vt, vc, vty, vst, ct, gt, cur_exc_acc, scope_id)
                    _assign_unpack(c_tgt, c_expr, c_val, pc, bb, vt, vc, vty, vst, ct, gt, cur_exc_acc, scope_id, loc)
                return
            if (
                isinstance(rhs_val.static_type, TupleType)
                and not rhs_val.static_type.homogeneous
                and len(utgt.children) == len(rhs_val.static_type.elems)
                and not any(c.kind == "starred" for c in utgt.children)
            ):
                for c_tgt, elem_st in zip(utgt.children, rhs_val.static_type.elems):
                    known_st = _known_static_type(elem_st)
                    c_val = _TaintVal(rhs_val.taint, rhs_val.cells, _static_type_label(known_st), known_st)
                    _assign_unpack(c_tgt, None, c_val, pc, bb, vt, vc, vty, vst, ct, gt, cur_exc_acc, scope_id, loc)
                return
            elem_tn, elem_st = _iter_elem_type(rhs_val)
            elem_val = _TaintVal(rhs_val.taint, rhs_val.cells, elem_tn, elem_st)
            for c_tgt in utgt.children:
                if c_tgt.kind == "starred":
                    star_val = _TaintVal(
                        rhs_val.taint,
                        rhs_val.cells,
                        "list",
                        ListType(elem_st) if elem_st is not None else None,
                    )
                    _assign_unpack(c_tgt, None, star_val, pc, bb, vt, vc, vty, vst, ct, gt, cur_exc_acc, scope_id, loc)
                else:
                    _assign_unpack(c_tgt, None, elem_val, pc, bb, vt, vc, vty, vst, ct, gt, cur_exc_acc, scope_id, loc)

    def _peek_expr(
        expr: ast.expr,
        pc: frozenset[str],
        bb: BasicBlock,
        vt: dict[str, frozenset[str]],
        vc: dict[str, frozenset[str]],
        vty: dict[str, str],
        vst: dict[str, StaticType],
        ct: dict[str, frozenset[str]],
        gt: dict[str, frozenset[str]],
        cur_exc_acc: set[str],
        scope_id: int,
    ) -> _TaintVal:
        if isinstance(expr, ast.Constant):
            tn = _const_type_label(expr.value)
            return _TaintVal(frozenset(), frozenset(), tn, _type_name_to_static_type(tn))
        if isinstance(expr, ast.Name):
            return _lookup_name(expr.id, vt, vc, vty, vst, ct, gt, scope_id)
        return _eval_expr(expr, pc, bb, vt, vc, vty, vst, ct, gt, cur_exc_acc, scope_id)

    def _eval_lambda_cb(
        lam: ast.Lambda,
        elem_val: _TaintVal,
        pc: frozenset[str],
        bb: BasicBlock,
        vt: dict[str, frozenset[str]],
        vc: dict[str, frozenset[str]],
        vty: dict[str, str],
        vst: dict[str, StaticType],
        ct: dict[str, frozenset[str]],
        gt: dict[str, frozenset[str]],
        cur_exc_acc: set[str],
        scope_id: int,
    ) -> _TaintVal:
        lam_sid = id(lam) if id(lam) in scope.scopes else scope_id
        l_vt = dict(vt)
        l_vc = dict(vc)
        l_vty = dict(vty)
        l_vst = dict(vst)
        for p in (*lam.args.posonlyargs, *lam.args.args, *lam.args.kwonlyargs):
            if elem_val.taint:
                l_vt[p.arg] = elem_val.taint
            else:
                l_vt.pop(p.arg, None)
            if elem_val.cells:
                l_vc[p.arg] = elem_val.cells
            else:
                l_vc.pop(p.arg, None)
            if elem_val.type_name is not None:
                l_vty[p.arg] = elem_val.type_name
            else:
                l_vty.pop(p.arg, None)
            if elem_val.static_type is not None:
                l_vst[p.arg] = elem_val.static_type
            else:
                l_vst.pop(p.arg, None)
        if lam.args.vararg is not None:
            if elem_val.taint:
                l_vt[lam.args.vararg.arg] = elem_val.taint
            l_vty.pop(lam.args.vararg.arg, None)
            l_vst.pop(lam.args.vararg.arg, None)
        if lam.args.kwarg is not None:
            if elem_val.taint:
                l_vt[lam.args.kwarg.arg] = elem_val.taint
            l_vty.pop(lam.args.kwarg.arg, None)
            l_vst.pop(lam.args.kwarg.arg, None)
        return _eval_expr(lam.body, pc, bb, l_vt, l_vc, l_vty, l_vst, ct, gt, cur_exc_acc, lam_sid)

    def _invoke_named_cb(
        cb_expr: ast.expr,
        elem_val: _TaintVal,
        pc: frozenset[str],
        bb: BasicBlock,
        vt: dict[str, frozenset[str]],
        vc: dict[str, frozenset[str]],
        vty: dict[str, str],
        vst: dict[str, StaticType],
        ct: dict[str, frozenset[str]],
        gt: dict[str, frozenset[str]],
        cur_exc_acc: set[str],
        scope_id: int,
        loc: SourceLocation,
    ) -> None:
        nonlocal fn_has_side_effects
        if isinstance(cb_expr, ast.Constant) and cb_expr.value is None:
            return
        if isinstance(cb_expr, ast.Lambda):
            _eval_lambda_cb(cb_expr, elem_val, pc, bb, vt, vc, vty, vst, ct, gt, cur_exc_acc, scope_id)
            return
        cb_ref = scope.resolve_call(cb_expr, scope_id)
        cb_stub = ctx.stubs.lookup(cb_ref.canonical)
        if cb_stub is not None:
            is_recv_only = (
                isinstance(cb_expr, ast.Attribute)
                and cb_stub.canonical_name in _RECEIVER_ONLY_MUTATORS
            )
            if (
                cb_stub.has(GuaranteeKind.IO)
                or cb_stub.sink_kinds()
                or (cb_stub.has(GuaranteeKind.IMPURE) and not is_recv_only)
            ):
                fn_has_side_effects = True
                ctx.has_side_effects = True
                leaked = elem_val.taint | pc
                if ctx.mode == "no_leak" and leaked:
                    is_impure_only = (
                        cb_stub.has(GuaranteeKind.IMPURE)
                        and not cb_stub.has(GuaranteeKind.IO)
                        and not cb_stub.sink_kinds()
                    )
                    ctx.add_finding(
                        TaintFinding(
                            code=ReasonCode.IMPLICIT_SECRET_LEAK if not elem_val.taint else ReasonCode.SECRET_LEAK,
                            message=(
                                f"secret {sorted(leaked)} flows to callback "
                                f"{'impure call' if is_impure_only else 'sink'} "
                                f"`{cb_stub.canonical_name}`"
                            ),
                            location=loc,
                            kind="sink",
                            secret_sources=leaked,
                        )
                    )
                return
            if not any(cb_stub.has(k) for k in _STUB_EFFECT_KINDS):
                fn_has_side_effects = True
                ctx.has_side_effects = True
                if ctx.mode == "no_leak":
                    ctx.add_inconclusive(
                        Hint(
                            code=ReasonCode.MISSING_CALLEE_SPEC,
                            message=(
                                f"stub `{cb_stub.canonical_name}` has no effect declaration "
                                "(`@pure`/`@read_only`/`@io`/`@impure`/`@sink`); "
                                "`@no_io` alone does not rule out mutable-state leaks"
                            ),
                            location=loc,
                            suggestion=f"Annotate `{cb_stub.canonical_name}` with an explicit effect guarantee.",
                        )
                    )
                return
        target = _resolve_workspace_target(cb_ref, mod, ctx.callgraph)
        if target is not None:
            ckey, cfn, cmod = target
            c_params = cfn.param_names()
            synth_call = ast.Call(func=cb_expr, args=[], keywords=[])
            is_bound = (
                isinstance(cb_expr, ast.Attribute)
                and cfn.has_implicit_receiver()
                and (cfn.is_classmethod or not _is_unbound_method_call(synth_call, scope, scope_id))
            )
            if is_bound:
                recv_v = _eval_expr(cb_expr.value, pc, bb, vt, vc, vty, vst, ct, gt, cur_exc_acc, scope_id)
                c_taints = {
                    p: (recv_v.taint if i == 0 else (elem_val.taint if i == 1 else frozenset()))
                    for i, p in enumerate(c_params)
                }
                c_owners = {
                    p: (recv_v.cells if i == 0 else (elem_val.cells if i == 1 else frozenset()))
                    for i, p in enumerate(c_params)
                }
            else:
                c_taints = {p: (elem_val.taint if i == 0 else frozenset()) for i, p in enumerate(c_params)}
                c_owners = {p: (elem_val.cells if i == 0 else frozenset()) for i, p in enumerate(c_params)}
            sub = _analyze_taint_function(
                fn_key=ckey,
                fn=cfn,
                mod=cmod,
                arg_taints=c_taints,
                arg_owners=c_owners,
                entry_pc=pc,
                init_globals=gt,
                is_top_level=False,
                ctx=ctx,
            )
            if sub.has_side_effects:
                fn_has_side_effects = True
                ctx.has_side_effects = True
            for gk, gtv in sub.out_globals.items():
                gt[gk] = gt.get(gk, frozenset()) | gtv
                out_globals[gk] = out_globals.get(gk, frozenset()) | gtv

    def _eval_expr(
        expr: ast.AST,
        pc: frozenset[str],
        bb: BasicBlock,
        vt: dict[str, frozenset[str]],
        vc: dict[str, frozenset[str]],
        vty: dict[str, str],
        vst: dict[str, StaticType],
        ct: dict[str, frozenset[str]],
        gt: dict[str, frozenset[str]],
        cur_exc_acc: set[str],
        scope_id: int,
    ) -> _TaintVal:
        loc = SourceLocation.from_node(fn.filename, expr)

        if isinstance(expr, ast.Constant):
            tn = _const_type_label(expr.value)
            return _TaintVal(frozenset(), frozenset(), tn, _type_name_to_static_type(tn))

        if isinstance(expr, ast.Name):
            return _lookup_name(expr.id, vt, vc, vty, vst, ct, gt, scope_id)

        if isinstance(expr, ast.BoolOp):
            acc: set[str] = set()
            cells: set[str] = set()
            inner_pc = pc
            for i, val in enumerate(expr.values):
                vv = _eval_expr(val, inner_pc, bb, vt, vc, vty, vst, ct, gt, cur_exc_acc, scope_id)
                if ctx.mode == "constant_time" and vv.taint and i < len(expr.values) - 1:
                    ctx.add_finding(
                        TaintFinding(
                            code=ReasonCode.SECRET_BRANCH,
                            message=f"short-circuit boolean operator branches on secret {sorted(vv.taint)}",
                            location=SourceLocation.from_node(fn.filename, val),
                            kind="branch",
                            secret_sources=vv.taint,
                            expr=val if is_top_level else None,
                        )
                    )
                acc.update(vv.taint)
                cells.update(vv.cells)
                # Later operands only execute conditionally based on earlier operand truthiness.
                inner_pc = inner_pc | vv.taint
            return _TaintVal(frozenset(acc), frozenset(cells))

        if isinstance(expr, ast.IfExp):
            tv = _eval_expr(expr.test, pc, bb, vt, vc, vty, vst, ct, gt, cur_exc_acc, scope_id)
            if ctx.mode == "constant_time" and tv.taint:
                ctx.add_finding(
                    TaintFinding(
                        code=ReasonCode.SECRET_BRANCH,
                        message=f"ternary condition `{ast.unparse(expr.test)}` depends on secret {sorted(tv.taint)}",
                        location=SourceLocation.from_node(fn.filename, expr.test),
                        kind="branch",
                        secret_sources=tv.taint,
                        expr=expr.test if is_top_level else None,
                    )
                )
            bv = _eval_expr(expr.body, pc | tv.taint, bb, vt, vc, vty, vst, ct, gt, cur_exc_acc, scope_id)
            ev = _eval_expr(expr.orelse, pc | tv.taint, bb, vt, vc, vty, vst, ct, gt, cur_exc_acc, scope_id)
            tn = bv.type_name if bv.type_name == ev.type_name else None
            st = bv.static_type if bv.static_type == ev.static_type else None
            return _TaintVal(tv.taint | bv.taint | ev.taint, bv.cells | ev.cells, tn, st)

        if isinstance(expr, ast.NamedExpr):
            vv = _eval_expr(expr.value, pc, bb, vt, vc, vty, vst, ct, gt, cur_exc_acc, scope_id)
            _bind_name(expr.target.id, vv, pc, vt, vc, vty, vst, ct, gt, SourceLocation.from_node(fn.filename, expr.target))
            return vv

        if isinstance(expr, ast.Subscript):
            bv = _eval_expr(expr.value, pc, bb, vt, vc, vty, vst, ct, gt, cur_exc_acc, scope_id)
            sv = _eval_expr(expr.slice, pc, bb, vt, vc, vty, vst, ct, gt, cur_exc_acc, scope_id)
            if ctx.mode == "constant_time" and sv.taint:
                ctx.add_finding(
                    TaintFinding(
                        code=ReasonCode.SECRET_INDEX,
                        message=f"array/dict index `{ast.unparse(expr.slice)}` depends on secret {sorted(sv.taint)}",
                        location=SourceLocation.from_node(fn.filename, expr.slice),
                        kind="index",
                        secret_sources=sv.taint,
                        expr=expr.slice if (is_top_level and isinstance(expr.slice, ast.expr) and not isinstance(expr.slice, ast.Slice)) else None,
                    )
                )
            if ctx.mode == "constant_time" and bv.taint and _is_dict_taint_val(bv):
                ctx.add_finding(
                    TaintFinding(
                        code=ReasonCode.SECRET_INDEX,
                        message=f"dict lookup `{ast.unparse(expr)}` accesses secret dict {sorted(bv.taint)}",
                        location=loc,
                        kind="index",
                        secret_sources=bv.taint,
                        expr=None,
                    )
                )
            if (
                (sv.taint or bv.taint or pc)
                and not isinstance(expr.slice, ast.Slice)
                and (sv.taint or pc or not _is_fixed_tuple_inbounds_index(bv, expr.slice))
            ):
                _record_fault_channel(
                    bb,
                    sv.taint | bv.taint,
                    pc,
                    ("IndexError", "KeyError", "TypeError"),
                    loc,
                    f"`{ast.unparse(expr)}`",
                    cur_exc_acc,
                    scope_id,
                    smt_refinable=True,
                    expr=expr,
                )
            if isinstance(expr.slice, ast.Slice):
                res_t = bv.type_name
                res_st = bv.static_type
                if isinstance(res_st, TupleType) and not res_st.homogeneous:
                    if res_st.elems and all(e == res_st.elems[0] for e in res_st.elems):
                        el = _known_static_type(res_st.elems[0])
                        res_st = TupleType((el,), homogeneous=True) if el is not None else None
                    else:
                        res_st = None
            else:
                res_t, res_st = _subscript_elem_type(bv, expr.slice)
            return _TaintVal(bv.taint | sv.taint, bv.cells, res_t, res_st)

        if isinstance(expr, ast.Slice):
            acc_s: set[str] = set()
            for part in (expr.lower, expr.upper, expr.step):
                if part is not None:
                    acc_s.update(_eval_expr(part, pc, bb, vt, vc, vty, vst, ct, gt, cur_exc_acc, scope_id).taint)
            return _TaintVal(frozenset(acc_s))

        if isinstance(expr, ast.Attribute):
            bv = _eval_expr(expr.value, pc, bb, vt, vc, vty, vst, ct, gt, cur_exc_acc, scope_id)
            return _TaintVal(bv.taint, bv.cells)

        if isinstance(expr, ast.BinOp):
            lv = _eval_expr(expr.left, pc, bb, vt, vc, vty, vst, ct, gt, cur_exc_acc, scope_id)
            rv = _eval_expr(expr.right, pc, bb, vt, vc, vty, vst, ct, gt, cur_exc_acc, scope_id)
            both_scalar = (
                lv.type_name in _SCALAR_TYPE_NAMES
                and rv.type_name in _SCALAR_TYPE_NAMES
                and not isinstance(expr.op, ast.MatMult)
            )
            if isinstance(expr.op, (ast.Div, ast.FloorDiv, ast.Mod)):
                if ctx.mode == "constant_time":
                    if rv.taint:
                        ctx.add_finding(
                            TaintFinding(
                                code=ReasonCode.SECRET_DIVISOR,
                                message=f"division/modulo divisor `{ast.unparse(expr.right)}` depends on secret {sorted(rv.taint)}",
                                location=SourceLocation.from_node(fn.filename, expr.right),
                                kind="divisor",
                                secret_sources=rv.taint,
                                expr=expr.right if is_top_level else None,
                            )
                        )
                    elif lv.taint and not both_scalar:
                        ctx.add_finding(
                            TaintFinding(
                                code=ReasonCode.SECRET_BRANCH,
                                message=f"non-scalar `{type(expr.op).__name__}` `{ast.unparse(expr)}` depends on secret {sorted(lv.taint)}",
                                location=loc,
                                kind="branch",
                                secret_sources=lv.taint,
                                expr=None,
                            )
                        )
                if (rv.taint or pc) and not (isinstance(expr.right, ast.Constant) and expr.right.value not in (0, 0.0, False)):
                    _record_fault_channel(
                        bb, rv.taint, pc, ("ZeroDivisionError", "OverflowError"), loc, f"`{ast.unparse(expr)}`", cur_exc_acc, scope_id, smt_refinable=True
                    )
                if isinstance(expr.op, ast.Div) and (lv.taint or pc) and lv.type_name in ("int", "bool", None):
                    _record_fault_channel(
                        bb, lv.taint, pc, ("OverflowError",), loc, f"`{ast.unparse(expr)}`", cur_exc_acc, scope_id, smt_refinable=True
                    )
            elif isinstance(expr.op, ast.Pow):
                if ctx.mode == "constant_time" and (rv.taint or lv.taint):
                    sec = rv.taint | lv.taint
                    ctx.add_finding(
                        TaintFinding(
                            code=ReasonCode.SECRET_DIVISOR,
                            message=f"variable-time exponentiation `{ast.unparse(expr)}` depends on secret {sorted(sec)}",
                            location=loc,
                            kind="divisor",
                            secret_sources=sec,
                            expr=None,
                        )
                    )
                safe_int_pow = (
                    isinstance(expr.right, ast.Constant)
                    and type(expr.right.value) is int
                    and expr.right.value in (0, 1)
                )
                if (rv.taint or lv.taint or pc) and not safe_int_pow:
                    _record_fault_channel(
                        bb, rv.taint | lv.taint, pc, ("ZeroDivisionError", "OverflowError", "ValueError"), loc, f"`{ast.unparse(expr)}`", cur_exc_acc, scope_id, smt_refinable=True
                    )
            elif isinstance(expr.op, (ast.LShift, ast.RShift)):
                if ctx.mode == "constant_time":
                    if rv.taint:
                        ctx.add_finding(
                            TaintFinding(
                                code=ReasonCode.SECRET_DIVISOR,
                                message=f"bit-shift count `{ast.unparse(expr.right)}` depends on secret {sorted(rv.taint)}",
                                location=SourceLocation.from_node(fn.filename, expr.right),
                                kind="divisor",
                                secret_sources=rv.taint,
                                expr=None,
                            )
                        )
                    elif lv.taint and not both_scalar:
                        ctx.add_finding(
                            TaintFinding(
                                code=ReasonCode.SECRET_BRANCH,
                                message=f"non-scalar `{type(expr.op).__name__}` `{ast.unparse(expr)}` depends on secret {sorted(lv.taint)}",
                                location=loc,
                                kind="branch",
                                secret_sources=lv.taint,
                                expr=None,
                            )
                        )
                safe_rshift = (
                    isinstance(expr.op, ast.RShift)
                    and isinstance(expr.right, ast.Constant)
                    and type(expr.right.value) is int
                    and expr.right.value >= 0
                )
                if (rv.taint or pc) and not safe_rshift:
                    _record_fault_channel(
                        bb, rv.taint, pc, ("ValueError", "OverflowError"), loc, f"`{ast.unparse(expr)}`", cur_exc_acc, scope_id, smt_refinable=True
                    )
            elif isinstance(expr.op, (ast.Mult, ast.Add, ast.Sub, ast.BitAnd, ast.BitOr, ast.BitXor, ast.MatMult)):
                sec = lv.taint | rv.taint
                if ctx.mode == "constant_time" and sec and not both_scalar:
                    ctx.add_finding(
                        TaintFinding(
                            code=ReasonCode.SECRET_BRANCH,
                            message=(
                                f"variable-time non-scalar `{type(expr.op).__name__}` "
                                f"`{ast.unparse(expr)}` depends on secret {sorted(sec)}"
                            ),
                            location=loc,
                            kind="branch",
                            secret_sources=sec,
                            expr=None,
                        )
                    )
            _record_mixed_float_overflow(
                expr.op, lv, rv, pc, bb, loc, f"`{ast.unparse(expr)}`", cur_exc_acc, scope_id
            )
            res_t: str | None = None
            res_st: StaticType | None = None
            if lv.type_name in _SCALAR_TYPE_NAMES and rv.type_name in _SCALAR_TYPE_NAMES:
                res_t = "float" if ("float" in (lv.type_name, rv.type_name) or isinstance(expr.op, ast.Div)) else "int"
                res_st = _type_name_to_static_type(res_t)
            elif lv.type_name in _SEQUENCE_TYPE_NAMES:
                res_t = lv.type_name
                if (
                    (isinstance(expr.op, ast.Mult) and rv.type_name in ("int", "bool"))
                    or (isinstance(expr.op, ast.Add) and lv.static_type is not None and lv.static_type == rv.static_type)
                ):
                    res_st = lv.static_type
                elif (
                    isinstance(expr.op, ast.Add)
                    and isinstance(lv.static_type, TupleType)
                    and isinstance(rv.static_type, TupleType)
                ):
                    if not lv.static_type.homogeneous and not rv.static_type.homogeneous:
                        res_st = TupleType(lv.static_type.elems + rv.static_type.elems, homogeneous=False)
                    else:
                        _, l_el = _iter_elem_type(lv)
                        _, r_el = _iter_elem_type(rv)
                        if l_el is not None and l_el == r_el:
                            res_st = TupleType((l_el,), homogeneous=True)
            elif rv.type_name in _SEQUENCE_TYPE_NAMES:
                res_t = rv.type_name
                if isinstance(expr.op, ast.Mult) and lv.type_name in ("int", "bool"):
                    res_st = rv.static_type
            return _TaintVal(lv.taint | rv.taint, lv.cells | rv.cells, res_t, res_st)

        if isinstance(expr, ast.Compare):
            left_v = _eval_expr(expr.left, pc, bb, vt, vc, vty, vst, ct, gt, cur_exc_acc, scope_id)
            acc_cmp = set(left_v.taint)
            prev_v = left_v
            is_chained = len(expr.ops) >= 2
            inner_pc = pc
            for idx, (op, comp) in enumerate(zip(expr.ops, expr.comparators)):
                cv = _eval_expr(comp, inner_pc, bb, vt, vc, vty, vst, ct, gt, cur_exc_acc, scope_id)
                pair_taint = prev_v.taint | cv.taint
                if ctx.mode == "constant_time":
                    if isinstance(op, (ast.In, ast.NotIn)) and pair_taint:
                        ctx.add_finding(
                            TaintFinding(
                                code=ReasonCode.SECRET_INDEX,
                                message=f"membership lookup `{ast.unparse(expr)}` depends on secret {sorted(pair_taint)}",
                                location=loc,
                                kind="index",
                                secret_sources=pair_taint,
                                expr=None,
                            )
                        )
                    elif isinstance(op, (ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE)) and pair_taint:
                        both_scalar = (
                            prev_v.type_name in _SCALAR_TYPE_NAMES
                            and cv.type_name in _SCALAR_TYPE_NAMES
                        )
                        if not both_scalar:
                            ctx.add_finding(
                                TaintFinding(
                                    code=ReasonCode.SECRET_BRANCH,
                                    message=(
                                        f"non-fixed-width comparison `{ast.unparse(expr)}` depends on "
                                        f"secret {sorted(pair_taint)} (use `hmac.compare_digest`)"
                                    ),
                                    location=loc,
                                    kind="branch",
                                    secret_sources=pair_taint,
                                    expr=None,
                                )
                            )
                    if is_chained and idx < len(expr.ops) - 1 and pair_taint:
                        ctx.add_finding(
                            TaintFinding(
                                code=ReasonCode.SECRET_BRANCH,
                                message=(
                                    f"chained comparison `{ast.unparse(expr)}` short-circuits on "
                                    f"secret {sorted(pair_taint)}"
                                ),
                                location=loc,
                                kind="branch",
                                secret_sources=pair_taint,
                                expr=None,
                            )
                        )
                acc_cmp.update(cv.taint)
                inner_pc = inner_pc | pair_taint
                prev_v = cv
            return _TaintVal(frozenset(acc_cmp), frozenset(), "bool", BoolType())

        if isinstance(expr, ast.JoinedStr):
            acc_j: set[str] = set()
            for v in expr.values:
                acc_j.update(_eval_expr(v, pc, bb, vt, vc, vty, vst, ct, gt, cur_exc_acc, scope_id).taint)
            return _TaintVal(frozenset(acc_j), frozenset(), "str", StrType())

        if isinstance(expr, ast.FormattedValue):
            fv = _eval_expr(expr.value, pc, bb, vt, vc, vty, vst, ct, gt, cur_exc_acc, scope_id)
            acc_f = set(fv.taint)
            if expr.format_spec is not None:
                acc_f.update(
                    _eval_expr(expr.format_spec, pc, bb, vt, vc, vty, vst, ct, gt, cur_exc_acc, scope_id).taint
                )
            if ctx.mode == "constant_time" and acc_f:
                ctx.add_finding(
                    TaintFinding(
                        code=ReasonCode.SECRET_BRANCH,
                        message=f"string formatting `{ast.unparse(expr)}` depends on secret {sorted(acc_f)}",
                        location=loc,
                        kind="branch",
                        secret_sources=frozenset(acc_f),
                        expr=None,
                    )
                )
            return _TaintVal(frozenset(acc_f), frozenset(), "str", StrType())

        if isinstance(expr, (ast.List, ast.Tuple, ast.Set)):
            cid = f"local:{id(expr)}"
            acc_l: set[str] = set()
            cells_l: set[str] = {cid}
            elem_sts: list[StaticType | None] = []
            has_starred = False
            for e in expr.elts:
                if isinstance(e, ast.Starred):
                    has_starred = True
                    ev = _eval_expr(e.value, pc, bb, vt, vc, vty, vst, ct, gt, cur_exc_acc, scope_id)
                    _, el_st = _iter_elem_type(ev)
                    elem_sts.append(el_st)
                else:
                    ev = _eval_expr(e, pc, bb, vt, vc, vty, vst, ct, gt, cur_exc_acc, scope_id)
                    el_st = _known_static_type(ev.static_type) or _type_name_to_static_type(ev.type_name)
                    elem_sts.append(el_st)
                acc_l.update(ev.taint)
                cells_l.update(ev.cells)
            if acc_l:
                ct[cid] = ct.get(cid, frozenset()) | frozenset(acc_l)
            tn = "list" if isinstance(expr, ast.List) else ("set" if isinstance(expr, ast.Set) else "tuple")
            col_st: StaticType | None = None
            if elem_sts and all(s is not None for s in elem_sts):
                first_st = elem_sts[0]
                assert first_st is not None
                if isinstance(expr, ast.Tuple):
                    if has_starred:
                        if all(s == first_st for s in elem_sts):
                            col_st = TupleType((first_st,), homogeneous=True)
                    else:
                        col_st = TupleType(tuple(s for s in elem_sts if s is not None), homogeneous=False)
                elif all(s == first_st for s in elem_sts):
                    col_st = ListType(first_st) if isinstance(expr, ast.List) else SetType(first_st)
            return _TaintVal(frozenset(acc_l), frozenset(cells_l), tn, col_st)

        if isinstance(expr, ast.Dict):
            cid = f"local:{id(expr)}"
            acc_d: set[str] = set()
            cells_d: set[str] = {cid}
            key_sts: list[StaticType | None] = []
            val_sts: list[StaticType | None] = []
            for k, v in zip(expr.keys, expr.values):
                if k is not None:
                    kv = _eval_expr(k, pc, bb, vt, vc, vty, vst, ct, gt, cur_exc_acc, scope_id)
                    acc_d.update(kv.taint)
                    cells_d.update(kv.cells)
                    key_sts.append(_known_static_type(kv.static_type) or _type_name_to_static_type(kv.type_name))
                vv = _eval_expr(v, pc, bb, vt, vc, vty, vst, ct, gt, cur_exc_acc, scope_id)
                acc_d.update(vv.taint)
                cells_d.update(vv.cells)
                if k is None:
                    if isinstance(vv.static_type, DictType):
                        key_sts.append(_known_static_type(vv.static_type.key))
                        val_sts.append(_known_static_type(vv.static_type.val))
                    else:
                        key_sts.append(None)
                        val_sts.append(None)
                else:
                    val_sts.append(_known_static_type(vv.static_type) or _type_name_to_static_type(vv.type_name))
            if acc_d:
                ct[cid] = ct.get(cid, frozenset()) | frozenset(acc_d)
            dict_st: StaticType | None = None
            if (
                key_sts
                and val_sts
                and all(s is not None for s in key_sts)
                and all(s is not None for s in val_sts)
                and all(s == key_sts[0] for s in key_sts)
                and all(s == val_sts[0] for s in val_sts)
            ):
                assert key_sts[0] is not None and val_sts[0] is not None
                dict_st = DictType(key_sts[0], val_sts[0])
            return _TaintVal(frozenset(acc_d), frozenset(cells_d), "dict", dict_st)

        if isinstance(expr, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            child_sid = id(expr) if id(expr) in scope.scopes else scope_id
            c_vt, c_vc, c_vty, c_vst = dict(vt), dict(vc), dict(vty), dict(vst)
            comp_pc = pc
            bound_targets: set[str] = set()
            for gi, gen in enumerate(expr.generators):
                iter_sid = scope_id if gi == 0 else child_sid
                iv = _eval_expr(
                    gen.iter,
                    comp_pc,
                    bb,
                    vt if gi == 0 else c_vt,
                    vc if gi == 0 else c_vc,
                    vty if gi == 0 else c_vty,
                    vst if gi == 0 else c_vst,
                    ct,
                    gt,
                    cur_exc_acc,
                    iter_sid,
                )
                if ctx.mode == "constant_time" and iv.taint:
                    ctx.add_finding(
                        TaintFinding(
                            code=ReasonCode.SECRET_BRANCH,
                            message=f"comprehension iterable `{ast.unparse(gen.iter)}` depends on secret {sorted(iv.taint)}",
                            location=SourceLocation.from_node(fn.filename, gen.iter),
                            kind="branch",
                            secret_sources=iv.taint,
                            expr=None,
                        )
                    )
                comp_pc = comp_pc | iv.taint
                elem_tn, elem_st = _iter_elem_type(iv)
                for tname, _ in collect_target_names(gen.target):
                    bound_targets.add(tname)
                    if iv.taint | comp_pc:
                        c_vt[tname] = iv.taint | comp_pc
                    if iv.cells:
                        c_vc[tname] = iv.cells
                    if isinstance(gen.target, ast.Name):
                        if elem_tn is not None:
                            c_vty[tname] = elem_tn
                        else:
                            c_vty.pop(tname, None)
                        if elem_st is not None:
                            c_vst[tname] = elem_st
                        else:
                            c_vst.pop(tname, None)
                    else:
                        c_vty.pop(tname, None)
                        c_vst.pop(tname, None)
                for cond in gen.ifs:
                    cv = _eval_expr(cond, comp_pc, bb, c_vt, c_vc, c_vty, c_vst, ct, gt, cur_exc_acc, child_sid)
                    if ctx.mode == "constant_time" and cv.taint:
                        ctx.add_finding(
                            TaintFinding(
                                code=ReasonCode.SECRET_BRANCH,
                                message=f"comprehension filter `{ast.unparse(cond)}` depends on secret {sorted(cv.taint)}",
                                location=SourceLocation.from_node(fn.filename, cond),
                                kind="branch",
                                secret_sources=cv.taint,
                                expr=None,
                            )
                        )
                    comp_pc = comp_pc | cv.taint
            cid = f"local:{id(expr)}"
            comp_st: StaticType | None = None
            if isinstance(expr, ast.DictComp):
                kv = _eval_expr(expr.key, comp_pc, bb, c_vt, c_vc, c_vty, c_vst, ct, gt, cur_exc_acc, child_sid)
                vv = _eval_expr(expr.value, comp_pc, bb, c_vt, c_vc, c_vty, c_vst, ct, gt, cur_exc_acc, child_sid)
                res_taint = kv.taint | vv.taint | comp_pc
                res_cells = kv.cells | vv.cells | {cid}
                tn = "dict"
                k_st = _known_static_type(kv.static_type) or _type_name_to_static_type(kv.type_name)
                v_st = _known_static_type(vv.static_type) or _type_name_to_static_type(vv.type_name)
                if k_st is not None and v_st is not None:
                    comp_st = DictType(k_st, v_st)
            else:
                ev = _eval_expr(expr.elt, comp_pc, bb, c_vt, c_vc, c_vty, c_vst, ct, gt, cur_exc_acc, child_sid)
                res_taint = ev.taint | comp_pc
                res_cells = ev.cells | {cid}
                tn = "list" if isinstance(expr, ast.ListComp) else ("set" if isinstance(expr, ast.SetComp) else "generator")
                e_st = _known_static_type(ev.static_type) or _type_name_to_static_type(ev.type_name)
                if e_st is not None:
                    if isinstance(expr, ast.ListComp):
                        comp_st = ListType(e_st)
                    elif isinstance(expr, ast.SetComp):
                        comp_st = SetType(e_st)
            # Propagate PEP 572 walrus writes back to enclosing function scope.
            for k, tv_w in c_vt.items():
                if k not in bound_targets:
                    vt[k] = vt.get(k, frozenset()) | tv_w
            for k, vc_w in c_vc.items():
                if k not in bound_targets:
                    vc[k] = vc.get(k, frozenset()) | vc_w
            if res_taint:
                ct[cid] = ct.get(cid, frozenset()) | res_taint
            return _TaintVal(res_taint, frozenset(res_cells), tn, comp_st)

        if isinstance(expr, ast.Lambda):
            for d in expr.args.defaults:
                _eval_expr(d, pc, bb, vt, vc, vty, vst, ct, gt, cur_exc_acc, scope_id)
            for d in expr.args.kw_defaults:
                if d is not None:
                    _eval_expr(d, pc, bb, vt, vc, vty, vst, ct, gt, cur_exc_acc, scope_id)
            return _TaintVal(frozenset())

        if isinstance(expr, ast.UnaryOp):
            ov = _eval_expr(expr.operand, pc, bb, vt, vc, vty, vst, ct, gt, cur_exc_acc, scope_id)
            if isinstance(expr.op, ast.Not):
                return _TaintVal(ov.taint, frozenset(), "bool", BoolType())
            return _TaintVal(ov.taint, frozenset(), ov.type_name, ov.static_type)

        if isinstance(expr, ast.Call):
            return _eval_call(expr, pc, bb, vt, vc, vty, vst, ct, gt, cur_exc_acc, scope_id)

        acc_o: set[str] = set()
        cells_o: set[str] = set()
        for child in ast.iter_child_nodes(expr):
            if isinstance(child, ast.expr):
                sub = _eval_expr(child, pc, bb, vt, vc, vty, vst, ct, gt, cur_exc_acc, scope_id)
                acc_o.update(sub.taint)
                cells_o.update(sub.cells)
        return _TaintVal(frozenset(acc_o), frozenset(cells_o))

    def _eval_call(
        call: ast.Call,
        pc: frozenset[str],
        bb: BasicBlock,
        vt: dict[str, frozenset[str]],
        vc: dict[str, frozenset[str]],
        vty: dict[str, str],
        vst: dict[str, StaticType],
        ct: dict[str, frozenset[str]],
        gt: dict[str, frozenset[str]],
        cur_exc_acc: set[str],
        scope_id: int,
    ) -> _TaintVal:
        nonlocal fn_has_side_effects
        loc = SourceLocation.from_node(fn.filename, call)

        if isinstance(call.func, ast.Lambda):
            for d in call.func.args.defaults:
                _eval_expr(d, pc, bb, vt, vc, vty, vst, ct, gt, cur_exc_acc, scope_id)
            for d in call.func.args.kw_defaults:
                if d is not None:
                    _eval_expr(d, pc, bb, vt, vc, vty, vst, ct, gt, cur_exc_acc, scope_id)
            comb_t: set[str] = set()
            comb_c: set[str] = set()
            for a in call.args:
                av = _eval_expr(
                    a.value if isinstance(a, ast.Starred) else a,
                    pc, bb, vt, vc, vty, vst, ct, gt, cur_exc_acc, scope_id,
                )
                comb_t.update(av.taint)
                comb_c.update(av.cells)
            for kw in call.keywords:
                kv = _eval_expr(kw.value, pc, bb, vt, vc, vty, vst, ct, gt, cur_exc_acc, scope_id)
                comb_t.update(kv.taint)
                comb_c.update(kv.cells)
            return _eval_lambda_cb(
                call.func, _TaintVal(frozenset(comb_t), frozenset(comb_c)),
                pc, bb, vt, vc, vty, vst, ct, gt, cur_exc_acc, scope_id,
            )

        recv_val = _TaintVal(frozenset())
        if isinstance(call.func, ast.Attribute):
            recv_val = _eval_expr(call.func.value, pc, bb, vt, vc, vty, vst, ct, gt, cur_exc_acc, scope_id)
        elif not isinstance(call.func, ast.Name):
            _eval_expr(call.func, pc, bb, vt, vc, vty, vst, ct, gt, cur_exc_acc, scope_id)

        arg_vals = [
            _eval_expr(
                a.value if isinstance(a, ast.Starred) else a,
                pc, bb, vt, vc, vty, vst, ct, gt, cur_exc_acc, scope_id,
            )
            for a in call.args
        ]
        kw_vals: dict[str, _TaintVal] = {}
        extra_kw_taint: set[str] = set()
        extra_kw_cells: set[str] = set()
        for kw in call.keywords:
            kv = _eval_expr(kw.value, pc, bb, vt, vc, vty, vst, ct, gt, cur_exc_acc, scope_id)
            if kw.arg is None:
                extra_kw_taint.update(kv.taint)
                extra_kw_cells.update(kv.cells)
            else:
                kw_vals[kw.arg] = kv

        all_t = set(recv_val.taint) | extra_kw_taint
        all_c = set(recv_val.cells) | extra_kw_cells
        for av in arg_vals:
            all_t.update(av.taint)
            all_c.update(av.cells)
        for kv in kw_vals.values():
            all_t.update(kv.taint)
            all_c.update(kv.cells)
        combined = frozenset(all_t)

        ref = scope.resolve_call(call.func, scope_id)
        canonical = ref.canonical
        if canonical is None and isinstance(call.func, ast.Attribute) and recv_val.type_name:
            canonical = f"{recv_val.type_name}.{call.func.attr}"

        # Container mutators (both bound `buf.append(secret)` and unbound `list.append(buf, secret)`).
        if isinstance(call.func, ast.Attribute) and call.func.attr in MUTATING_CONTAINER_METHODS:
            is_unb = _is_unbound_method_call(call, scope, scope_id)
            if is_unb and arg_vals:
                target_val = arg_vals[0]
                payload_t = frozenset().union(
                    *(v.taint for v in arg_vals[1:]), *(v.taint for v in kw_vals.values()), extra_kw_taint
                )
                target_node = call.args[0]
            else:
                target_val = recv_val
                payload_t = frozenset().union(
                    *(v.taint for v in arg_vals), *(v.taint for v in kw_vals.values()), extra_kw_taint
                )
                target_node = call.func.value

            # Under @no_leak, even `pop()`/`remove()`/`clear()`/`sort()`/`reverse()` under secret `pc`
            # or with secret payload mutates observable state.
            mut_taint = payload_t | (target_val.taint if call.func.attr in ("sort", "reverse", "pop", "popitem") else frozenset())
            _mutate_cells(
                target_val.cells,
                mut_taint,
                pc,
                ct,
                gt,
                loc,
                f"`{ast.unparse(call)}`",
            )
            if isinstance(target_node, ast.Name):
                eff = mut_taint | pc
                if eff:
                    vt[target_node.id] = vt.get(target_node.id, frozenset()) | eff
            if ctx.mode == "constant_time" and (payload_t or (target_val.taint and call.func.attr in ("sort", "remove", "discard", "pop"))):
                sec = payload_t | target_val.taint
                is_idx = call.func.attr in ("remove", "discard", "pop", "setdefault", "add")
                ctx.add_finding(
                    TaintFinding(
                        code=ReasonCode.SECRET_INDEX if is_idx else ReasonCode.SECRET_BRANCH,
                        message=f"variable-time container operation `{ast.unparse(call)}` depends on secret {sorted(sec)}",
                        location=loc,
                        kind="index" if is_idx else "branch",
                        secret_sources=sec,
                        expr=None,
                    )
                )
            if call.func.attr in ("pop", "popitem", "remove") and (payload_t or target_val.taint or pc):
                _record_fault_channel(
                    bb, payload_t | target_val.taint, pc, ("IndexError", "KeyError", "ValueError"), loc, f"`{ast.unparse(call)}`", cur_exc_acc, scope_id
                )

        # Evaluate higher-order callbacks (e.g. `sorted([secret], key=lambda s: print(s) or 0)`).
        cb_names = _CALLBACK_KWARGS.get(canonical or "")
        elem_cb = arg_vals[0] if arg_vals else recv_val
        if cb_names is not None:
            for kw in call.keywords:
                if kw.arg in cb_names:
                    _invoke_named_cb(kw.value, elem_cb, pc, bb, vt, vc, vty, vst, ct, gt, cur_exc_acc, scope_id, loc)
        if canonical in ("builtins.map", "builtins.filter", "functools.reduce") and len(call.args) >= 2:
            _invoke_named_cb(call.args[0], arg_vals[1], pc, bb, vt, vc, vty, vst, ct, gt, cur_exc_acc, scope_id, loc)
        for a in call.args:
            if isinstance(a, ast.Lambda) and canonical not in ("builtins.map", "builtins.filter", "functools.reduce"):
                _eval_lambda_cb(a, _TaintVal(combined, frozenset(all_c)), pc, bb, vt, vc, vty, vst, ct, gt, cur_exc_acc, scope_id)

        # 1. Stub I/O, @impure, @sink, and missing-effect checks.
        stub = ctx.stubs.lookup(canonical)
        if stub is not None:
            is_recv_only = (
                isinstance(call.func, ast.Attribute)
                and stub.canonical_name in _RECEIVER_ONLY_MUTATORS
            )
            if (
                stub.has(GuaranteeKind.IO)
                or stub.sink_kinds()
                or (stub.has(GuaranteeKind.IMPURE) and not is_recv_only)
            ):
                fn_has_side_effects = True
                ctx.has_side_effects = True
                if ctx.mode == "no_leak":
                    leaked = combined | pc
                    if leaked:
                        is_implicit = not combined and bool(pc)
                        is_impure_only = (
                            stub.has(GuaranteeKind.IMPURE)
                            and not stub.has(GuaranteeKind.IO)
                            and not stub.sink_kinds()
                        )
                        ctx.add_finding(
                            TaintFinding(
                                code=ReasonCode.IMPLICIT_SECRET_LEAK if is_implicit else ReasonCode.SECRET_LEAK,
                                message=(
                                    f"secret {sorted(leaked)} flows to "
                                    f"{'impure call' if is_impure_only else 'external sink'} "
                                    f"`{stub.canonical_name}`"
                                ),
                                location=loc,
                                kind="sink",
                                secret_sources=leaked,
                            )
                        )
            elif not any(stub.has(k) for k in _STUB_EFFECT_KINDS):
                fn_has_side_effects = True
                ctx.has_side_effects = True
                if ctx.mode == "no_leak":
                    ctx.add_inconclusive(
                        Hint(
                            code=ReasonCode.MISSING_CALLEE_SPEC,
                            message=(
                                f"stub `{stub.canonical_name}` has no effect declaration "
                                "(`@pure`/`@read_only`/`@io`/`@impure`/`@sink`); "
                                "`@no_io` alone does not rule out mutable-state leaks"
                            ),
                            location=loc,
                            suggestion=f"Annotate `{stub.canonical_name}` with an explicit effect guarantee.",
                        )
                    )

        # 2. Workspace callee (intra- and cross-module, with @sink/@io decorator checks & memoized recursion!).
        target = _resolve_workspace_target(ref, mod, ctx.callgraph)
        if target is not None:
            callee_key, callee_fn, callee_mod = target
            if callee_fn.get_guarantees(GuaranteeKind.IO) or callee_fn.get_guarantees(GuaranteeKind.SINK):
                fn_has_side_effects = True
                ctx.has_side_effects = True
                if ctx.mode == "no_leak":
                    leaked = combined | pc
                    if leaked:
                        is_implicit = not combined and bool(pc)
                        ctx.add_finding(
                            TaintFinding(
                                code=ReasonCode.IMPLICIT_SECRET_LEAK if is_implicit else ReasonCode.SECRET_LEAK,
                                message=f"secret {sorted(leaked)} flows to workspace sink `{callee_fn.qualname}`",
                                location=loc,
                                kind="sink",
                                secret_sources=leaked,
                            )
                        )

            c_params = callee_fn.param_names()
            is_bound = (
                isinstance(call.func, ast.Attribute)
                and callee_fn.has_implicit_receiver()
                and (callee_fn.is_classmethod or not _is_unbound_method_call(call, scope, scope_id))
            )
            offset = 1 if is_bound else 0
            c_taints: dict[str, frozenset[str]] = {p: frozenset() for p in c_params}
            c_owners: dict[str, frozenset[str]] = {p: frozenset() for p in c_params}

            def _ext_owners(cells: frozenset[str]) -> frozenset[str]:
                return frozenset(c for c in cells if c.startswith(("caller_param:", "global:")))

            if is_bound and c_params:
                c_taints[c_params[0]] = recv_val.taint
                c_owners[c_params[0]] = _ext_owners(recv_val.cells)

            first_star = next(
                (i for i, a in enumerate(call.args) if isinstance(a, ast.Starred)), len(call.args)
            )
            for i, av in enumerate(arg_vals):
                pidx = i + offset
                if i < first_star and pidx < len(c_params):
                    pn = c_params[pidx]
                    c_taints[pn] = c_taints[pn] | av.taint
                    c_owners[pn] = c_owners[pn] | _ext_owners(av.cells)
            if first_star < len(arg_vals):
                st_t = frozenset().union(*(v.taint for v in arg_vals[first_star:]))
                st_o = frozenset().union(*(_ext_owners(v.cells) for v in arg_vals[first_star:]))
                for pi in range(first_star + offset, len(c_params)):
                    pn = c_params[pi]
                    c_taints[pn] = c_taints[pn] | st_t
                    c_owners[pn] = c_owners[pn] | st_o
                if callee_fn.node.args.vararg is not None:
                    c_taints[callee_fn.node.args.vararg.arg] = st_t
                    c_owners[callee_fn.node.args.vararg.arg] = st_o
            elif callee_fn.node.args.vararg is not None:
                n_pos = len(callee_fn.node.args.posonlyargs) + len(callee_fn.node.args.args) - offset
                extras = arg_vals[max(0, n_pos) :]
                c_taints[callee_fn.node.args.vararg.arg] = frozenset().union(*(v.taint for v in extras))
                c_owners[callee_fn.node.args.vararg.arg] = frozenset().union(
                    *(_ext_owners(v.cells) for v in extras)
                )
            for kname, kv in kw_vals.items():
                if kname in c_taints:
                    c_taints[kname] = c_taints[kname] | kv.taint
                    c_owners[kname] = c_owners[kname] | _ext_owners(kv.cells)
            if extra_kw_taint or extra_kw_cells:
                ek_t = frozenset(extra_kw_taint)
                ek_o = _ext_owners(frozenset(extra_kw_cells))
                for pn in c_params:
                    c_taints[pn] = c_taints[pn] | ek_t
                    c_owners[pn] = c_owners[pn] | ek_o
            if callee_fn.node.args.kwarg is not None:
                c_taints[callee_fn.node.args.kwarg.arg] = frozenset().union(
                    *(kv.taint for k, kv in kw_vals.items() if k not in c_taints), extra_kw_taint
                )
                c_owners[callee_fn.node.args.kwarg.arg] = frozenset().union(
                    *(_ext_owners(kv.cells) for k, kv in kw_vals.items() if k not in c_taints),
                    _ext_owners(frozenset(extra_kw_cells)),
                )

            sub = _analyze_taint_function(
                fn_key=callee_key,
                fn=callee_fn,
                mod=callee_mod,
                arg_taints=c_taints,
                arg_owners=c_owners,
                entry_pc=pc,
                init_globals=gt,
                is_top_level=False,
                ctx=ctx,
            )
            if sub.has_side_effects:
                fn_has_side_effects = True
                ctx.has_side_effects = True
            for gk, gtv in sub.out_globals.items():
                gt[gk] = gt.get(gk, frozenset()) | gtv
                out_globals[gk] = out_globals.get(gk, frozenset()) | gtv
            # Propagate callee mutations on local caller buffers WITHOUT spuriously flagging
            # fresh locals as caller-parameter leaks!
            for pidx, mt in sub.mutated_arg_taints.items():
                if not mt:
                    continue
                if is_bound and pidx == 0:
                    for cid in recv_val.cells:
                        ct[cid] = ct.get(cid, frozenset()) | mt
                    if isinstance(call.func, ast.Attribute) and isinstance(call.func.value, ast.Name):
                        vt[call.func.value.id] = vt.get(call.func.value.id, frozenset()) | mt
                else:
                    pos = pidx - offset
                    if 0 <= pos < first_star:
                        for cid in arg_vals[pos].cells:
                            ct[cid] = ct.get(cid, frozenset()) | mt
                        if isinstance(call.args[pos], ast.Name):
                            nm = call.args[pos].id
                            vt[nm] = vt.get(nm, frozenset()) | mt
                    elif pidx < len(c_params) and c_params[pidx] in kw_vals:
                        for cid in kw_vals[c_params[pidx]].cells:
                            ct[cid] = ct.get(cid, frozenset()) | mt
            if sub.may_raise_taint:
                _record_fault_channel(
                    bb, sub.may_raise_taint, pc, None, loc, f"call `{callee_fn.qualname}()`", cur_exc_acc, scope_id
                )
            ret_st = (
                _known_static_type(ctx.get_cfg(callee_key, callee_fn, callee_mod).return_type)
                if callee_mod.scope is not None
                else None
            )
            ret_type = _static_type_label(ret_st)
            return _TaintVal(sub.ret_taint, frozenset(), ret_type, ret_st)

        # 3. Variable-time builtin / stdlib calls under @constant_time.
        if ctx.mode == "constant_time" and combined:
            if canonical not in _CONSTANT_TIME_SAFE_CALLS and not (
                isinstance(call.func, ast.Attribute) and call.func.attr in MUTATING_CONTAINER_METHODS
            ):
                if canonical in _INDEX_LOOKUP_CALLS or (
                    isinstance(call.func, ast.Attribute)
                    and call.func.attr in ("get", "find", "index", "count")
                ):
                    code = ReasonCode.SECRET_INDEX
                    kind = "index"
                elif canonical in _DIV_LIKE_CALLS:
                    code = ReasonCode.SECRET_DIVISOR
                    kind = "divisor"
                else:
                    code = ReasonCode.SECRET_BRANCH
                    kind = "branch"
                label = canonical or ast.unparse(call.func)
                ctx.add_finding(
                    TaintFinding(
                        code=code,
                        message=f"variable-time call `{label}()` depends on secret {sorted(combined)}",
                        location=loc,
                        kind=kind,
                        secret_sources=combined,
                        expr=None,
                    )
                )

        if canonical in _FAULTY_CONVERSION_CALLS and (combined or pc):
            _record_fault_channel(
                bb, combined, pc, ("ValueError", "TypeError", "OverflowError"), loc, f"`{ast.unparse(call)}`", cur_exc_acc, scope_id
            )
        if stub is None:
            fn_has_side_effects = True
            ctx.has_side_effects = True

        ret_tn: str | None = None
        ret_st: StaticType | None = None
        if canonical in ("builtins.len", "builtins.int", "builtins.ord", "builtins.hash", "builtins.id"):
            ret_tn = "int"
        elif canonical in ("builtins.bool", "hmac.compare_digest", "secrets.compare_digest"):
            ret_tn = "bool"
        elif canonical in ("builtins.float", "math.sqrt", "math.log", "math.log2"):
            ret_tn = "float"
        elif canonical in ("builtins.str", "builtins.chr", "builtins.repr", "html.escape", "shlex.quote"):
            ret_tn = "str"
        elif canonical == "builtins.range":
            ret_tn = "range"
        elif canonical == "builtins.bytes":
            ret_tn = "bytes"
            ret_st = BytesType()
        elif canonical == "builtins.bytearray":
            ret_tn = "bytearray"
            ret_st = BytesType()
        elif canonical in ("builtins.list", "builtins.sorted"):
            ret_tn = "list"
            if len(arg_vals) == 1 and not isinstance(call.args[0], ast.Starred):
                _, el = _iter_elem_type(arg_vals[0])
                if el is not None:
                    ret_st = ListType(el)
        elif canonical == "builtins.reversed":
            if len(arg_vals) == 1 and not isinstance(call.args[0], ast.Starred):
                _, el = _iter_elem_type(arg_vals[0])
                if el is not None:
                    ret_st = ListType(el)
        elif canonical == "builtins.tuple":
            ret_tn = "tuple"
            if len(arg_vals) == 1 and not isinstance(call.args[0], ast.Starred):
                _, el = _iter_elem_type(arg_vals[0])
                if el is not None:
                    ret_st = TupleType((el,), homogeneous=True)
        elif canonical == "builtins.dict":
            ret_tn = "dict"
        elif canonical == "builtins.set":
            ret_tn = "set"
            if len(arg_vals) == 1 and not isinstance(call.args[0], ast.Starred):
                _, el = _iter_elem_type(arg_vals[0])
                if el is not None:
                    ret_st = SetType(el)
        elif canonical == "builtins.frozenset":
            ret_tn = "frozenset"
            if len(arg_vals) == 1 and not isinstance(call.args[0], ast.Starred):
                _, el = _iter_elem_type(arg_vals[0])
                if el is not None:
                    ret_st = FrozenSetType(el)
        elif (
            canonical == "builtins.enumerate"
            and len(arg_vals) >= 1
            and not isinstance(call.args[0], ast.Starred)
        ):
            _, el = _iter_elem_type(arg_vals[0])
            if el is not None:
                ret_st = ListType(TupleType((IntType(), el), homogeneous=False))
        if ret_st is None:
            ret_st = _type_name_to_static_type(ret_tn)
        return _TaintVal(combined, frozenset(all_c), ret_tn, ret_st)

    def _eval_pattern_taint(
        pattern: ast.pattern,
        pc: frozenset[str],
        bb: BasicBlock,
        vt: dict[str, frozenset[str]],
        vc: dict[str, frozenset[str]],
        vty: dict[str, str],
        vst: dict[str, StaticType],
        ct: dict[str, frozenset[str]],
        gt: dict[str, frozenset[str]],
        cur_exc_acc: set[str],
        scope_id: int,
    ) -> frozenset[str]:
        acc: set[str] = set()
        if isinstance(pattern, ast.MatchValue):
            acc.update(
                _eval_expr(
                    pattern.value, pc, bb, vt, vc, vty, vst, ct, gt, cur_exc_acc, scope_id
                ).taint
            )
        elif isinstance(pattern, ast.MatchAs) and pattern.pattern is not None:
            acc.update(
                _eval_pattern_taint(
                    pattern.pattern, pc, bb, vt, vc, vty, vst, ct, gt, cur_exc_acc, scope_id
                )
            )
        elif isinstance(pattern, ast.MatchSequence):
            for p in pattern.patterns:
                acc.update(
                    _eval_pattern_taint(
                        p, pc, bb, vt, vc, vty, vst, ct, gt, cur_exc_acc, scope_id
                    )
                )
        elif isinstance(pattern, ast.MatchMapping):
            for k in pattern.keys:
                acc.update(
                    _eval_expr(
                        k, pc, bb, vt, vc, vty, vst, ct, gt, cur_exc_acc, scope_id
                    ).taint
                )
            for p in pattern.patterns:
                acc.update(
                    _eval_pattern_taint(
                        p, pc, bb, vt, vc, vty, vst, ct, gt, cur_exc_acc, scope_id
                    )
                )
        elif isinstance(pattern, ast.MatchClass):
            acc.update(
                _eval_expr(
                    pattern.cls, pc, bb, vt, vc, vty, vst, ct, gt, cur_exc_acc, scope_id
                ).taint
            )
            for p in (*pattern.patterns, *pattern.kwd_patterns):
                acc.update(
                    _eval_pattern_taint(
                        p, pc, bb, vt, vc, vty, vst, ct, gt, cur_exc_acc, scope_id
                    )
                )
        elif isinstance(pattern, ast.MatchOr):
            for p in pattern.patterns:
                acc.update(
                    _eval_pattern_taint(
                        p, pc, bb, vt, vc, vty, vst, ct, gt, cur_exc_acc, scope_id
                    )
                )
        return frozenset(acc)

    while worklist:
        if steps >= max_steps:
            converged = False
            break
        steps += 1
        worklist.sort(key=lambda bid: rpo_rank.get(bid, len(rpo)))
        bid = worklist.pop(0)
        queued.discard(bid)
        bb = cfg.blocks[bid]

        pc = _effective_pc(bid)
        st_in = in_states[bid]
        vt: dict[str, frozenset[str]] = dict(st_in.var_taint)
        vc: dict[str, frozenset[str]] = dict(st_in.var_cells)
        vty: dict[str, str] = dict(st_in.var_types)
        vst: dict[str, StaticType] = dict(st_in.var_stypes)
        ct: dict[str, frozenset[str]] = dict(st_in.cell_taint)
        gt: dict[str, frozenset[str]] = dict(st_in.global_taint)

        def _snap() -> _TaintBlockState:
            return _TaintBlockState(
                var_taint=_pack_taint(vt),
                var_cells=_pack_taint(vc),
                var_types=_pack_types(vty),
                cell_taint=_pack_taint(ct),
                global_taint=_pack_taint(gt),
                var_stypes=_pack_stypes(vst),
            )

        exc_snap: _TaintBlockState | None = None
        edge_out: dict[int, _TaintBlockState] = {}
        cur_branch_taint: set[str] = set()
        cur_exc_taint: set[str] = set()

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
                ctx.add_inconclusive(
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
                    if ins.is_ann_only and ins.annotation is not None:
                        st_ann = _known_static_type(ins.annotation)
                        tl = _static_type_label(ins.annotation)
                        if tl is not None:
                            vty[ins.target.name] = tl
                        if st_ann is not None:
                            vst[ins.target.name] = st_ann
                    continue
                rv = _eval_expr(ins.expr, pc, bb, vt, vc, vty, vst, ct, gt, cur_exc_taint, sid)
                if ins.annotation is not None:
                    st_ann = _known_static_type(ins.annotation)
                    tl = _static_type_label(ins.annotation)
                    new_t = rv.type_name if rv.type_name is not None else tl
                    new_st = rv.static_type if rv.static_type is not None else st_ann
                    if new_t != rv.type_name or new_st != rv.static_type:
                        rv = _TaintVal(rv.taint, rv.cells, new_t, new_st)
                _bind_name(
                    ins.target.name, rv, pc, vt, vc, vty, vst, ct, gt, ins.location, is_synthetic=ins.is_synthetic
                )
                continue
            if isinstance(ins, UnpackAssignInstr):
                rv = _eval_expr(ins.expr, pc, bb, vt, vc, vty, vst, ct, gt, cur_exc_taint, sid)
                _assign_unpack(ins.target, ins.expr, rv, pc, bb, vt, vc, vty, vst, ct, gt, cur_exc_taint, sid, ins.location)
                continue
            if isinstance(ins, AugAssignInstr):
                rv = _eval_expr(ins.value, pc, bb, vt, vc, vty, vst, ct, gt, cur_exc_taint, sid)
                _assign_target_ast(
                    ins.target_ast, rv, pc, bb, vt, vc, vty, vst, ct, gt, cur_exc_taint, sid, aug_op=ins.op
                )
                continue
            if isinstance(ins, IndexSetInstr):
                rv = _eval_expr(ins.value, pc, bb, vt, vc, vty, vst, ct, gt, cur_exc_taint, sid)
                _assign_target_ast(ins.target_ast, rv, pc, bb, vt, vc, vty, vst, ct, gt, cur_exc_taint, sid)
                continue
            if isinstance(ins, AttrSetInstr):
                rv = _eval_expr(ins.value, pc, bb, vt, vc, vty, vst, ct, gt, cur_exc_taint, sid)
                _assign_target_ast(ins.target_ast, rv, pc, bb, vt, vc, vty, vst, ct, gt, cur_exc_taint, sid)
                continue
            if isinstance(ins, DeleteInstr):
                for tgt in ins.targets:
                    if isinstance(tgt, ast.Name):
                        if tgt.id in fn_scope.globals_declared or tgt.id in fn_scope.nonlocals_declared:
                            fn_has_side_effects = True
                            ctx.has_side_effects = True
                            if ctx.mode == "no_leak" and pc:
                                ctx.add_finding(
                                    TaintFinding(
                                        code=ReasonCode.IMPLICIT_SECRET_LEAK,
                                        message=f"secret {sorted(pc)} controls deletion of external variable `{tgt.id}`",
                                        location=ins.location,
                                        kind="global",
                                        secret_sources=pc,
                                    )
                                )
                        else:
                            vt.pop(tgt.id, None)
                            vc.pop(tgt.id, None)
                            vty.pop(tgt.id, None)
                            vst.pop(tgt.id, None)
                    elif isinstance(tgt, ast.Subscript):
                        sv = _eval_expr(tgt.slice, pc, bb, vt, vc, vty, vst, ct, gt, cur_exc_taint, sid)
                        bv = _eval_expr(tgt.value, pc, bb, vt, vc, vty, vst, ct, gt, cur_exc_taint, sid)
                        if ctx.mode == "constant_time" and sv.taint:
                            ctx.add_finding(
                                TaintFinding(
                                    code=ReasonCode.SECRET_INDEX,
                                    message=f"delete index `{ast.unparse(tgt.slice)}` depends on secret {sorted(sv.taint)}",
                                    location=SourceLocation.from_node(fn.filename, tgt.slice),
                                    kind="index",
                                    secret_sources=sv.taint,
                                    expr=None,
                                )
                            )
                        if ctx.mode == "constant_time" and bv.taint and _is_dict_taint_val(bv):
                            ctx.add_finding(
                                TaintFinding(
                                    code=ReasonCode.SECRET_INDEX,
                                    message=f"dict delete `{ast.unparse(tgt)}` accesses secret dict {sorted(bv.taint)}",
                                    location=ins.location,
                                    kind="index",
                                    secret_sources=bv.taint,
                                    expr=None,
                                )
                            )
                        _mutate_cells(bv.cells, sv.taint, pc, ct, gt, ins.location, f"`del {ast.unparse(tgt)}`")
                        if (sv.taint or bv.taint or pc) and not isinstance(tgt.slice, ast.Slice):
                            _record_fault_channel(
                                bb,
                                sv.taint | bv.taint,
                                pc,
                                ("IndexError", "KeyError"),
                                ins.location,
                                f"`del {ast.unparse(tgt)}`",
                                cur_exc_taint,
                                sid,
                                smt_refinable=True,
                                expr=tgt,
                            )
                    elif isinstance(tgt, ast.Attribute):
                        bv = _eval_expr(tgt.value, pc, bb, vt, vc, vty, vst, ct, gt, cur_exc_taint, sid)
                        _mutate_cells(bv.cells, frozenset(), pc, ct, gt, ins.location, f"`del {ast.unparse(tgt)}`")
                continue
            if isinstance(ins, ForIterStepInstr):
                iv = _eval_expr(ins.iter_expr, pc, bb, vt, vc, vty, vst, ct, gt, cur_exc_taint, sid)
                elem_tn, elem_st = _iter_elem_type(iv)
                elem_val = _TaintVal(iv.taint, iv.cells, elem_tn, elem_st)
                _assign_unpack(ins.target, None, elem_val, pc, bb, vt, vc, vty, vst, ct, gt, cur_exc_taint, sid, ins.location)
                continue
            if isinstance(ins, ExprInstr):
                _eval_expr(ins.expr, pc, bb, vt, vc, vty, vst, ct, gt, cur_exc_taint, sid)
                continue
            if isinstance(ins, AssertInstr):
                tv = _eval_expr(ins.test, pc, bb, vt, vc, vty, vst, ct, gt, cur_exc_taint, sid)
                if ctx.mode == "constant_time" and tv.taint:
                    ctx.add_finding(
                        TaintFinding(
                            code=ReasonCode.SECRET_BRANCH,
                            message=f"`assert` condition `{ast.unparse(ins.test)}` depends on secret {sorted(tv.taint)}",
                            location=SourceLocation.from_node(fn.filename, ins.test),
                            kind="branch",
                            secret_sources=tv.taint,
                            expr=None,
                        )
                    )
                msg_t = frozenset[str]()
                if ins.msg is not None:
                    msg_t = _eval_expr(ins.msg, pc | tv.taint, bb, vt, vc, vty, vst, ct, gt, cur_exc_taint, sid).taint
                if tv.taint or msg_t or pc:
                    _record_fault_channel(
                        bb, tv.taint | msg_t, pc, ("AssertionError",), ins.location, f"`assert {ast.unparse(ins.test)}`", cur_exc_taint, sid
                    )
                continue
            if isinstance(ins, WithEnterInstr):
                cv = _eval_expr(ins.context_expr, pc, bb, vt, vc, vty, vst, ct, gt, cur_exc_taint, sid)
                if ins.optional_var is not None:
                    _assign_unpack(ins.optional_var, None, cv, pc, bb, vt, vc, vty, vst, ct, gt, cur_exc_taint, sid, ins.location)
                continue
            if isinstance(ins, ExceptMatchInstr):
                if ins.exc_type is not None:
                    _eval_expr(ins.exc_type, pc, bb, vt, vc, vty, vst, ct, gt, cur_exc_taint, sid)
                if ins.alias_var is not None:
                    _bind_name(ins.alias_var.name, _TaintVal(pc), pc, vt, vc, vty, vst, ct, gt, ins.location)
                continue
            if isinstance(ins, BranchInstr):
                cv = _eval_expr(ins.cond, pc, bb, vt, vc, vty, vst, ct, gt, cur_exc_taint, sid)
                is_loop_hdr = cfg.loop_by_header(bid) is not None
                if ctx.mode == "constant_time" and cv.taint:
                    label = "loop header" if is_loop_hdr else "`if` condition"
                    ctx.add_finding(
                        TaintFinding(
                            code=ReasonCode.SECRET_BRANCH,
                            message=f"{label} `{ast.unparse(ins.cond)}` depends on secret {sorted(cv.taint)}",
                            location=SourceLocation.from_node(fn.filename, ins.cond),
                            kind="branch",
                            secret_sources=cv.taint,
                            expr=ins.cond if is_top_level else None,
                        )
                    )
                cur_branch_taint.update(pc | cv.taint)
                continue
            if isinstance(ins, MatchCaseInstr):
                sv = _eval_expr(ins.subject, pc, bb, vt, vc, vty, vst, ct, gt, cur_exc_taint, sid)
                if ctx.mode == "constant_time" and sv.taint:
                    ctx.add_finding(
                        TaintFinding(
                            code=ReasonCode.SECRET_BRANCH,
                            message=f"`match` subject `{ast.unparse(ins.subject)}` depends on secret {sorted(sv.taint)}",
                            location=SourceLocation.from_node(fn.filename, ins.subject),
                            kind="branch",
                            secret_sources=sv.taint,
                            expr=ins.subject if is_top_level else None,
                        )
                    )
                pat_taint = _eval_pattern_taint(
                    ins.pattern, pc, bb, vt, vc, vty, vst, ct, gt, cur_exc_taint, sid
                )
                if ctx.mode == "constant_time" and pat_taint:
                    ctx.add_finding(
                        TaintFinding(
                            code=ReasonCode.SECRET_BRANCH,
                            message=f"`match` pattern `{ast.unparse(ins.pattern)}` depends on secret {sorted(pat_taint)}",
                            location=SourceLocation.from_node(fn.filename, ins.pattern),
                            kind="branch",
                            secret_sources=pat_taint,
                            expr=None,
                        )
                    )
                c_vt, c_vc, c_vty, c_vst, c_ct, c_gt = dict(vt), dict(vc), dict(vty), dict(vst), dict(ct), dict(gt)
                case_pc = pc | sv.taint | pat_taint
                for bv in ins.bound_vars:
                    _bind_name(bv.name, sv, case_pc, c_vt, c_vc, c_vty, c_vst, c_ct, c_gt, ins.location)
                guard_t = frozenset[str]()
                if ins.guard is not None:
                    guard_t = _eval_expr(
                        ins.guard, case_pc, bb, c_vt, c_vc, c_vty, c_vst, c_ct, c_gt, cur_exc_taint, sid
                    ).taint
                    if ctx.mode == "constant_time" and guard_t:
                        ctx.add_finding(
                            TaintFinding(
                                code=ReasonCode.SECRET_BRANCH,
                                message=f"`match` guard `{ast.unparse(ins.guard)}` depends on secret {sorted(guard_t)}",
                                location=SourceLocation.from_node(fn.filename, ins.guard),
                                kind="branch",
                                secret_sources=guard_t,
                                expr=None,
                            )
                        )
                cur_branch_taint.update(case_pc | guard_t)
                edge_out[ins.true_bb] = _TaintBlockState(
                    var_taint=_pack_taint(c_vt),
                    var_cells=_pack_taint(c_vc),
                    var_types=_pack_types(c_vty),
                    cell_taint=_pack_taint(c_ct),
                    global_taint=_pack_taint(c_gt),
                    var_stypes=_pack_stypes(c_vst),
                )
                if ins.false_bb != ins.true_bb:
                    edge_out[ins.false_bb] = _snap()
                continue
            if isinstance(ins, ReturnInstr):
                val_t = (
                    _eval_expr(ins.value, pc, bb, vt, vc, vty, vst, ct, gt, cur_exc_taint, sid).taint
                    if ins.value is not None
                    else frozenset()
                )
                eff = val_t | pc
                ret_taint.update(eff)
                if ctx.mode == "no_leak" and eff and is_top_level:
                    is_impl = not val_t and bool(pc)
                    ctx.add_finding(
                        TaintFinding(
                            code=ReasonCode.IMPLICIT_SECRET_LEAK if is_impl else ReasonCode.SECRET_LEAK,
                            message=(
                                f"secret {sorted(eff)} leaks into return value"
                                + (" via secret-dependent control flow" if is_impl else "")
                            ),
                            location=ins.location,
                            kind="return",
                            secret_sources=eff,
                            expr=ins.value,
                        )
                    )
                continue
            if isinstance(ins, RaiseInstr):
                exc_t = (
                    _eval_expr(ins.exc, pc, bb, vt, vc, vty, vst, ct, gt, cur_exc_taint, sid).taint
                    if ins.exc is not None
                    else frozenset()
                )
                cause_t = (
                    _eval_expr(ins.cause, pc, bb, vt, vc, vty, vst, ct, gt, cur_exc_taint, sid).taint
                    if ins.cause is not None
                    else frozenset()
                )
                eff = exc_t | cause_t | pc
                _acc_exc()
                if eff and not ins.is_finally_reraise:
                    if bb.exception_succs:
                        cur_exc_taint.update(eff)
                    exc_names = _raised_exc_tuple(ins.exc, scope, sid)
                    if not _is_exception_caught_in_block(bb, exc_names, cfg, scope, sid):
                        may_raise_out.update(eff)
                        if ctx.mode == "no_leak" and is_top_level:
                            is_impl = not (exc_t | cause_t) and bool(pc)
                            ctx.add_finding(
                                TaintFinding(
                                    code=ReasonCode.IMPLICIT_SECRET_LEAK if is_impl else ReasonCode.SECRET_LEAK,
                                    message=(
                                        f"secret {sorted(eff)} leaks via raised exception"
                                        + (" (control-flow dependent raise)" if is_impl else "")
                                    ),
                                    location=ins.location,
                                    kind="exception",
                                    secret_sources=eff,
                                )
                            )
                continue
            if isinstance(ins, ImportInstr):
                for bv in ins.bound_vars:
                    vt.pop(bv.name, None)
                    vc.pop(bv.name, None)
                    vty.pop(bv.name, None)
                    vst.pop(bv.name, None)
                continue
            if isinstance(ins, FuncOrClassDefInstr):
                stmt = ins.stmt
                for dec in stmt.decorator_list:
                    _eval_expr(dec, pc, bb, vt, vc, vty, vst, ct, gt, cur_exc_taint, sid)
                if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    for d in stmt.args.defaults:
                        _eval_expr(d, pc, bb, vt, vc, vty, vst, ct, gt, cur_exc_taint, sid)
                    for d in stmt.args.kw_defaults:
                        if d is not None:
                            _eval_expr(d, pc, bb, vt, vc, vty, vst, ct, gt, cur_exc_taint, sid)
                vt.pop(ins.target.name, None)
                vc.pop(ins.target.name, None)
                vty.pop(ins.target.name, None)
                vst.pop(ins.target.name, None)

        end_snap = _snap()
        if bb.exception_succs:
            _acc_exc()

        def _enqueue(dst: int) -> None:
            if dst in in_states and dst not in queued:
                queued.add(dst)
                worklist.append(dst)

        # Propagate newly grown branch / exception control-dependence taints!
        new_bt = branch_taint.get(bid, frozenset()) | frozenset(cur_branch_taint)
        if new_bt != branch_taint.get(bid, frozenset()):
            branch_taint[bid] = new_bt
            for dep_bb in rev_branch_deps.get(bid, ()):
                _enqueue(dep_bb)

        new_et = exc_taint.get(bid, frozenset()) | frozenset(cur_exc_taint)
        if new_et != exc_taint.get(bid, frozenset()):
            exc_taint[bid] = new_et
            for dep_bb in rev_exc_deps.get(bid, ()):
                _enqueue(dep_bb)

        def _prop(dst: int, st: _TaintBlockState) -> None:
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
        ctx.add_inconclusive(
            Hint(
                code=ReasonCode.SOLVER_UNKNOWN,
                message=(
                    f"taint dataflow for `{fn.qualname}` did not converge within "
                    f"{max_steps} block iterations"
                ),
                location=fn.location,
                suggestion="Simplify deeply nested loops or split helper functions.",
            )
        )

    return _TaintCallSummary(
        ret_taint=frozenset(ret_taint),
        mutated_arg_taints=out_mut_args,
        out_globals=out_globals,
        may_raise_taint=frozenset(may_raise_out),
        has_side_effects=fn_has_side_effects,
    )


__all__ = [
    "TaintFinding",
    "analyze_constant_time_taint",
    "analyze_no_leak_taint",
    "check_constant_time",
    "check_no_leak",
]
