"""Peak ghost memory allocation verification backend over Stage 3 SSA CFGs."""

from __future__ import annotations

import ast
import math
from collections.abc import Callable, Mapping, Sequence, Set as AbstractSet
from dataclasses import dataclass, field
from typing import Any, NamedTuple

from guarantees.analyzer.backends._smt_try_loop import safe_solver_check
from guarantees.analyzer.backends.complexity import (
    _MUTABLE_CONTAINER_KINDS,
    _NUMERIC_KINDS,
    _SEQ_KINDS,
    _alias_peers,
    _bind_target_static_types,
    _callee_mutated_arg_roots,
    _collect_walrus_targets,
    _infer_expr_kind,
    _infer_expr_static_type,
    _initial_var_static_types,
    _intersect_mappings,
    _is_concrete_static_type,
    _is_known_container_mut_call,
    _iterable_elem_static_type,
    _kind_from_raw_str,
    _kind_from_type,
    _max_same_path_rec_calls,
    _preserved_region_types,
)
from guarantees.analyzer.backends.smt_expr import (
    EncodeContext,
    SymVal,
    conjoin,
    const_int,
    encode_expr,
    extract_inputs,
    extract_symval,
    flatten_optional_type,
    make_solver,
    merge_symvals,
    require_z3,
    truthy_bool,
)
from guarantees.analyzer.backends.termination import (
    bind_call_args_smt,
    build_alias_map,
    build_param_pre,
    check_single_decreases,
    collect_guarded_calls,
    encode_expr_checked,
    explicit_param_nodes,
    fmt_inputs,
    has_loop_exit,
    havoc_symval,
    infer_loop_entry_states,
    is_unbound_container_call,
    iter_body_nodes,
    load_names,
    lookup_cfg,
    make_callee_mutates_fn,
    make_encode_context,
    root_name,
    unsupported_cfg_hints,
    verify_callee_requires_at_site,
    verify_recursion_termination,
    verify_while_termination,
)
from guarantees.analyzer.callgraph import CallGraph
from guarantees.analyzer.cost_model import (
    DEFAULT_MEMORY_MODEL,
    Arg0ResolutionStatus,
    MemoryModel,
    ResourceOpKind,
    classify_resource_augassign,
    classify_resource_binop,
    lookup_primitive_cost_spec,
    resolve_primitive_arg0,
)
from guarantees.analyzer.exceptions_hierarchy import BUILTIN_EXCEPTION_NAMES, normalize_exc_name
from guarantees.analyzer.ir import (
    FLOAT_T,
    INT_T,
    AssignInstr,
    AugAssignInstr,
    BoolType,
    BytesType,
    DictType,
    EmptyDictType,
    EmptyListType,
    FloatType,
    FrozenSetType,
    IntType,
    ListType,
    MappingType,
    NoneType,
    OptionalType,
    SSACFG,
    SequenceType,
    SetType,
    StaticType,
    StrType,
    TupleType,
    parse_type_annotation,
)
from guarantees.analyzer.lowering import (
    MUTATING_CONTAINER_METHODS,
    collect_modified_vars,
)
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
from guarantees.analyzer.scope import collect_pattern_names, collect_target_names
from guarantees.analyzer.stubs import StubRegistry
from guarantees.specs import GuaranteeKind

_MAX_EXACT_CONST_VAL = 1 << 60
_MAX_SAFE_MODULUS = 1 << 58
_BYTEARRAY_HEADER_BYTES = 56
_TYPE_ALIAS_NODE: type[ast.AST] | None = getattr(ast, "TypeAlias", None)


def _dict_table_z3_bounds(count: Any, mem: MemoryModel, z3: Any) -> tuple[Any, Any]:
    """Return conservative ``(upper, lower)`` Z3 byte bounds for a ``dict`` of size ``count``.

    For :data:`DEFAULT_MEMORY_MODEL`, models 64-bit CPython power-of-2 capacity doubling
    at 2/3 load factor across all ``dk_indices`` widths (1, 2, 4, and 8 bytes).
    """
    struct_overhead = mem.dict_header_bytes - (8 * 1 + 5 * 24)
    simp_count = z3.simplify(count)
    eff_count = simp_count if z3.is_int_value(simp_count) else count
    if z3.is_int_value(simp_count) and simp_count.as_long() >= 0 and mem == DEFAULT_MEMORY_MODEL:
        n_val = simp_count.as_long()
        up = z3.IntVal(mem.dict_table_bytes(n_val))
    elif mem == DEFAULT_MEMORY_MODEL:
        up = z3.If(
            count <= 0,
            z3.IntVal(mem.dict_empty_bytes),
            z3.If(
                count <= 5,
                z3.IntVal(mem.dict_header_bytes),
                z3.If(
                    count <= 85,
                    z3.IntVal(struct_overhead) + 51 * count,
                    z3.If(
                        count <= 21_845,
                        z3.IntVal(struct_overhead) + 54 * count,
                        z3.If(
                            count <= 1_431_655_765,
                            z3.IntVal(struct_overhead) + 60 * count,
                            z3.IntVal(struct_overhead) + 72 * count,
                        ),
                    ),
                ),
            ),
        )
    else:
        up = mem.dict_header_bytes + count * mem.dict_entry_bytes

    if mem == DEFAULT_MEMORY_MODEL:
        # Compact unicode tables hold 16 B/entry plus >= 1 B index per ~1.5 slots (>= 17 B/entry).
        lo = z3.If(
            eff_count <= 0,
            z3.IntVal(mem.dict_empty_bytes),
            z3.If(
                eff_count <= 5,
                z3.IntVal(mem.dict_header_bytes),
                z3.IntVal(struct_overhead) + 17 * eff_count,
            ),
        )
    else:
        lo = z3.If(eff_count <= 0, z3.IntVal(mem.dict_empty_bytes), z3.IntVal(mem.dict_header_bytes))
    return (up, lo)
_ZERO_ALLOC_CALLS: frozenset[str] = frozenset(
    {
        "builtins.len",
        "builtins.abs",
        "builtins.bool",
        "builtins.isinstance",
        "builtins.issubclass",
        "builtins.ord",
        "builtins.id",
        "builtins.hash",
        "builtins.callable",
        "builtins.range",
        "builtins.enumerate",
        "builtins.zip",
        "builtins.reversed",
        "builtins.all",
        "builtins.any",
        "builtins.min",
        "builtins.max",
        "list.pop",
        "list.clear",
        "list.reverse",
        "list.count",
        "list.index",
        "dict.get",
        "dict.keys",
        "dict.values",
        "dict.items",
        "dict.pop",
        "dict.popitem",
        "dict.clear",
        "set.discard",
        "set.remove",
        "set.pop",
        "set.clear",
        "str.startswith",
        "str.endswith",
        "str.find",
        "str.isdigit",
        "str.isalpha",
        "math.sqrt",
        "math.floor",
        "math.ceil",
        "math.fabs",
        "math.log",
        "math.log2",
        "math.isnan",
        "math.isinf",
        "math.isfinite",
        "math.sin",
        "math.cos",
        "math.exp",
        "math.gcd",
        "random.random",
        "random.randint",
        "random.choice",
        "random.shuffle",
        "time.time",
        "time.monotonic",
        "time.perf_counter",
    }
)
class _SeqAllocUnit(NamedTuple):
    """Per-sequence header and element byte weights (upper and lower)."""

    up_hdr: int
    up_item: int
    lo_hdr: int
    lo_item: int


@dataclass(frozen=True, slots=True)
class _AllocBound:
    """Symbolic upper and lower allocation byte counts (Z3 Int expressions)."""

    upper: Any
    lower: Any


_SAFE_COMPACT_DICT_METHODS: frozenset[str] = frozenset(
    {"copy", "get", "keys", "values", "items", "setdefault", "update"}
)
_DICT_RETAINED_CAP_NAME = "dict_retained_cap"


def _is_fresh_compact_dict_expr(
    expr: ast.expr, st: _MemState, mod: ParsedModule, sid: int
) -> bool:
    """Return True when ``expr`` allocates a fresh compact ``dict`` with no deletion history."""
    if isinstance(expr, (ast.Dict, ast.DictComp)):
        return True
    if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.BitOr):
        lk = _infer_kind(expr.left, st, mod, sid)
        if lk == "dict":
            if isinstance(expr.left, ast.Dict) and not expr.left.keys:
                return True
            return _is_compact_dict_expr(expr.left, st, mod, sid)
        return False
    if isinstance(expr, ast.Call) and mod.scope is not None:
        ref = mod.scope.resolve_call(expr.func, sid)
        if ref.is_shadowed_builtin:
            return False
        if ref.canonical in ("builtins.dict", "dict.fromkeys", "builtins.dict.fromkeys"):
            return True
        if isinstance(expr.func, ast.Attribute) and expr.func.attr == "copy" and not expr.keywords:
            unbound = is_unbound_container_call(expr, mod, sid)
            if unbound and len(expr.args) == 1:
                return _is_compact_dict_expr(expr.args[0], st, mod, sid)
            if not unbound and not expr.args:
                return _is_compact_dict_expr(expr.func.value, st, mod, sid)
    return False


def _is_compact_dict_expr(
    expr: ast.expr, st: _MemState, mod: ParsedModule, sid: int
) -> bool:
    if isinstance(expr, ast.Name) and expr.id in st.compact_dicts:
        return True
    return _is_fresh_compact_dict_expr(expr, st, mod, sid)


def _name_load_preserves_compact_dict(
    node: ast.Name,
    parents: Mapping[int, ast.AST],
    mod: ParsedModule,
    sid: int,
) -> bool:
    parent = parents.get(id(node))
    if parent is None:
        return False
    if isinstance(parent, ast.Attribute) and parent.value is node:
        gp = parents.get(id(parent))
        return (
            isinstance(gp, ast.Call)
            and gp.func is parent
            and parent.attr in _SAFE_COMPACT_DICT_METHODS
        )
    if isinstance(parent, ast.Call) and mod.scope is not None:
        if any(a is node for a in parent.args) and len(parent.args) == 1 and not parent.keywords:
            ref = mod.scope.resolve_call(parent.func, sid)
            if not ref.is_shadowed_builtin and ref.canonical in (
                "builtins.len",
                "builtins.dict",
                "builtins.bool",
                "dict.copy",
                "builtins.dict.copy",
            ):
                return True
        return False
    if isinstance(parent, ast.Subscript) and parent.value is node:
        return True
    if isinstance(parent, ast.Compare) and any(
        isinstance(op, (ast.In, ast.NotIn)) and cmp is node
        for op, cmp in zip(parent.ops, parent.comparators)
    ):
        return True
    if isinstance(parent, ast.BinOp) and isinstance(parent.op, ast.BitOr):
        return parent.left is node or parent.right is node
    if isinstance(parent, ast.Dict):
        return any(k is None and v is node for k, v in zip(parent.keys, parent.values))
    if isinstance(parent, ast.UnaryOp) and isinstance(parent.op, ast.Not):
        return True
    return False


def _invalidate_compact_dicts_in_expr(
    expr: ast.AST, st: _MemState, mod: ParsedModule, sid: int
) -> None:
    """Drop any dict from ``st.compact_dicts`` that may be deleted from, aliased, or escaped."""
    if not st.compact_dicts:
        return
    parents: dict[int, ast.AST] = {}
    loads: list[ast.Name] = []
    stack: list[ast.AST] = [expr]
    while stack:
        cur = stack.pop()
        if isinstance(cur, ast.Name) and isinstance(cur.ctx, ast.Load) and cur.id in st.compact_dicts:
            loads.append(cur)
        for ch in ast.iter_child_nodes(cur):
            parents[id(ch)] = cur
            stack.append(ch)
    for ln in loads:
        if ln.id in st.compact_dicts and not _name_load_preserves_compact_dict(ln, parents, mod, sid):
            st.compact_dicts.discard(ln.id)


def _is_fresh_container_expr(
    expr: ast.expr, st: _MemState, mod: ParsedModule, sid: int
) -> bool:
    """Return True when ``expr`` allocates a fresh list with no prior spare capacity."""
    if isinstance(expr, (ast.List, ast.ListComp)):
        return True
    if isinstance(expr, ast.BinOp) and isinstance(expr.op, (ast.Add, ast.Mult)):
        return _infer_kind(expr, st, mod, sid) == "list"
    if isinstance(expr, ast.Subscript) and isinstance(expr.slice, ast.Slice):
        return _infer_kind(expr.value, st, mod, sid) == "list"
    if isinstance(expr, ast.Call) and mod.scope is not None:
        ref = mod.scope.resolve_call(expr.func, sid)
        if ref.is_shadowed_builtin:
            return False
        if ref.canonical in ("builtins.list", "builtins.sorted"):
            return True
        if isinstance(expr.func, ast.Attribute) and expr.func.attr == "copy" and not expr.keywords:
            unbound = is_unbound_container_call(expr, mod, sid)
            recv = (
                (expr.args[0] if len(expr.args) == 1 else None)
                if unbound
                else (expr.func.value if not expr.args else None)
            )
            if recv is not None:
                return _infer_kind(recv, st, mod, sid) == "list"
    return False


@dataclass
class _MemState:
    """Flow-sensitive symbolic environment, container lengths, and inferred kinds."""

    env: dict[str, SymVal]
    lengths: dict[str, Any]  # var_name -> Z3 Int length (even when array value isn't encoded)
    types: dict[str, str]  # var_name -> kind string ("int"|"float"|"bool"|"str"|"bytes"|"bytearray"|"list"|"dict"|"set"|"tuple"|...)
    compact_dicts: set[str] = field(default_factory=set)
    fresh_containers: set[str] = field(default_factory=set)
    static_types: dict[str, StaticType] = field(default_factory=dict)

    def copy(self) -> _MemState:
        return _MemState(
            dict(self.env),
            dict(self.lengths),
            dict(self.types),
            set(self.compact_dicts),
            set(self.fresh_containers),
            dict(self.static_types),
        )


# ---------------------------------------------------------------------------
# Public entrypoint
# ---------------------------------------------------------------------------


def check_max_memory(
    fn: ParsedFunction,
    mod: ParsedModule,
    spec: ParsedGuarantee,
    callgraph: CallGraph,
    stubs: StubRegistry,
    *,
    timeout_ms: int = 5_000,
    bmc_depth: int = 16,
    memory_model: MemoryModel = DEFAULT_MEMORY_MODEL,
    cfg: SSACFG | None = None,
    cfgs: Mapping[str, SSACFG] | None = None,
) -> CheckResult:
    """Verify peak ghost ``__bytes_allocated`` never exceeds static or parametric limit."""
    z3 = require_z3()
    if mod.scope is None:
        return _mem_inconclusive(
            fn,
            spec.location,
            [
                Hint(
                    code=ReasonCode.SYNTAX_ERROR,
                    message=f"Module scope is unavailable for `{fn.qualname}`.",
                    location=fn.location,
                    suggestion="Fix syntax errors before verifying `@max_memory`.",
                )
            ],
        )

    active_cfg = cfg if cfg is not None else lookup_cfg(fn, mod, cfgs, memory_model=memory_model)
    unsup = unsupported_cfg_hints(active_cfg)
    if unsup:
        return _mem_inconclusive(fn, spec.location, unsup)

    ctx = make_encode_context(fn, mod, stubs, callgraph)
    param_syms, pre, sh = build_param_pre(fn, ctx)
    if sh:
        return _mem_inconclusive(fn, spec.location, sh)

    limit_expr, lim_hint = _encode_memory_limit(fn, spec, param_syms, ctx, pre)
    if limit_expr is None:
        assert lim_hint is not None
        return _mem_inconclusive(fn, lim_hint.location, [lim_hint])

    hints: list[Hint] = []
    fn_key = callgraph.key_for_function(fn)
    frame_bytes = _compute_frame_bytes(fn, mod, active_cfg, memory_model)
    peak_bound = _compute_function_total_alloc(
        fn=fn,
        mod=mod,
        cfg=active_cfg,
        cfgs=cfgs,
        fn_key=fn_key,
        param_syms=param_syms,
        pre=pre,
        ctx=ctx,
        callgraph=callgraph,
        stubs=stubs,
        timeout_ms=timeout_ms,
        bmc_depth=bmc_depth,
        mem=memory_model,
        hints=hints,
        active=frozenset(),
        frame_bytes_override=frame_bytes,
    )
    if peak_bound is None:
        return _mem_inconclusive(fn, spec.location, hints)

    # Check upper bound against limit: UNSAT => VERIFIED.
    s_up = make_solver(timeout_ms)
    for ax in ctx.axioms:
        s_up.add(ax)
    s_up.add(pre, peak_bound.upper > limit_expr)
    v_up, unk_rc, unk_msg = safe_solver_check(s_up, z3)
    if v_up == z3.unsat:
        return CheckResult(
            function=fn.name,
            qualname=fn.qualname,
            guarantee="max_memory",
            outcome=Outcome.VERIFIED,
            proof_basis=ProofBasis.DEDUCTIVE_SMT,
            message=f"Verified @max_memory for `{fn.qualname}` (frame={frame_bytes}B).",
            location=spec.location,
            details={"frame_bytes": frame_bytes, "peak_expr": str(z3.simplify(peak_bound.upper))},
        )
    if v_up == z3.unknown:
        rc = unk_rc or ReasonCode.SOLVER_UNKNOWN
        return CheckResult(
            function=fn.name,
            qualname=fn.qualname,
            guarantee="max_memory",
            outcome=Outcome.INCONCLUSIVE,
            proof_basis=ProofBasis.SOLVER_TIMEOUT if rc is ReasonCode.SOLVER_TIMEOUT else ProofBasis.SOLVER_UNKNOWN,
            reason_code=rc,
            message=f"Cannot verify @max_memory for `{fn.qualname}`: {unk_msg}",
            location=spec.location,
        )

    # Upper bound can exceed limit: refute ONLY when the exact/lower bound also exceeds limit!
    s_lo = make_solver(timeout_ms)
    for ax in ctx.axioms:
        s_lo.add(ax)
    s_lo.add(pre, peak_bound.lower > limit_expr)
    v_lo, _, _ = safe_solver_check(s_lo, z3)
    if v_lo == z3.sat:
        model = s_lo.model()
        inputs = extract_inputs(model, param_syms)
        peak_val = extract_symval(model, SymVal(INT_T, peak_bound.lower))
        lim_val = extract_symval(model, SymVal(INT_T, limit_expr))
        return CheckResult(
            function=fn.name,
            qualname=fn.qualname,
            guarantee="max_memory",
            outcome=Outcome.REFUTED,
            proof_basis=ProofBasis.COUNTEREXAMPLE_SMT,
            reason_code=ReasonCode.MEMORY_EXCEEDED,
            message=(
                f"Refuted @max_memory: peak allocation {peak_val}B exceeds limit {lim_val}B "
                f"when {fmt_inputs(inputs)}."
            ),
            location=spec.location,
            counterexample=Counterexample(
                inputs=inputs, violating_value={"peak_bytes": peak_val, "limit_bytes": lim_val}
            ),
        )

    model_u = s_up.model()
    est_val = extract_symval(model_u, SymVal(INT_T, peak_bound.upper))
    lim_val = extract_symval(model_u, SymVal(INT_T, limit_expr))
    has_retained_dict = any(
        z3.is_ge(ax)
        and z3.is_const(ax.arg(0))
        and ax.arg(0).decl().name().startswith(f"__{_DICT_RETAINED_CAP_NAME}_")
        for ax in ctx.axioms
    )
    suggestion = (
        "CPython `dict.copy()` and `dict | other` may retain historical table capacity after "
        "deletions or `popitem()` on external or mutated dicts; use `dict(d)` or `{**d}` for a "
        "compact copy bounded by `len(d)`, or strengthen `@requires`/raise the `@max_memory` budget."
        if has_retained_dict
        else "Strengthen `@requires`/loop bounds or raise the `@max_memory` budget."
    )
    return _mem_inconclusive(
        fn,
        spec.location,
        [
            Hint(
                code=ReasonCode.MEMORY_UNPROVEN,
                message=(
                    f"Conservative peak memory upper bound ({est_val}B) exceeds limit ({lim_val}B), "
                    "but no guaranteed over-budget execution path was established."
                ),
                location=spec.location,
                suggestion=suggestion,
            )
        ],
    )


def _mem_inconclusive(
    fn: ParsedFunction, loc: SourceLocation, hints: Sequence[Hint]
) -> CheckResult:
    if not hints:
        hints = [
            Hint(
                code=ReasonCode.MEMORY_UNPROVEN,
                message="Allocation inside function cannot be bounded statically.",
                location=loc,
                suggestion="Add `# decreases: <expr>` or pre-allocate a bounded container.",
            )
        ]
    first = hints[0]
    basis = (
        ProofBasis.SOLVER_TIMEOUT
        if first.code is ReasonCode.SOLVER_TIMEOUT
        else ProofBasis.SOLVER_UNKNOWN
        if first.code is ReasonCode.SOLVER_UNKNOWN
        else ProofBasis.UNPROVEN_SUBSET
    )
    return CheckResult(
        function=fn.name,
        qualname=fn.qualname,
        guarantee="max_memory",
        outcome=Outcome.INCONCLUSIVE,
        proof_basis=basis,
        reason_code=first.code,
        message=f"Cannot verify @max_memory: {first.message}",
        location=first.location,
        hints=tuple(hints),
    )


def _encode_memory_limit(
    fn: ParsedFunction,
    spec: ParsedGuarantee,
    param_syms: Mapping[str, SymVal],
    ctx: EncodeContext,
    pre: Any,
) -> tuple[Any | None, Hint | None]:
    """Encode static or callable ``@max_memory(bytes=...)`` with positional lambda remapping."""
    z3 = require_z3()
    if spec.memory_bytes is not None:
        return (z3.IntVal(spec.memory_bytes), None)
    if spec.memory_callable_ast is None:
        return (
            None,
            Hint(
                code=ReasonCode.INVALID_SPEC,
                message="Missing `bytes=` specification in `@max_memory`.",
                location=spec.location,
                suggestion="Pass an integer byte cap or lambda, e.g. `@max_memory(bytes=1024)`.",
            ),
        )
    lam = spec.memory_callable_ast
    if lam.args.vararg is not None or lam.args.kwarg is not None:
        return (
            None,
            Hint(
                code=ReasonCode.INVALID_SPEC,
                message="Variadic `*args`/`**kwargs` in `@max_memory` lambda is unsupported.",
                location=spec.location,
                suggestion="List explicit parameter names in the `@max_memory` lambda.",
            ),
        )
    lam_params = [a.arg for a in (*lam.args.posonlyargs, *lam.args.args, *lam.args.kwonlyargs)]
    ordered_fn_params = [a.arg for a in explicit_param_nodes(fn)]

    if all(lp in param_syms for lp in lam_params):
        lam_env = dict(param_syms)
    elif len(lam_params) == len(ordered_fn_params):
        lam_env = {}
        for lp, fp in zip(lam_params, ordered_fn_params):
            if fp not in param_syms:
                return (
                    None,
                    Hint(
                        code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                        message=f"Parameter `{fp}` mapped to `@max_memory` lambda parameter `{lp}` cannot be encoded in Z3.",
                        location=spec.location,
                        suggestion="Use SMT-encodable parameter types in parametric `@max_memory` bounds.",
                    ),
                )
            lam_env[lp] = param_syms[fp]
    else:
        return (
            None,
            Hint(
                code=ReasonCode.UNKNOWN_PARAM,
                message=(
                    f"`@max_memory` lambda parameters `{lam_params}` do not match "
                    f"`{fn.qualname}` parameters `{ordered_fn_params}` by name or arity."
                ),
                location=spec.location,
                suggestion=f"Use parameter names from `{ordered_fn_params}` or match the full parameter count.",
            ),
        )

    lsv, l_hints = encode_expr_checked(lam.body, lam_env, ctx, pre)
    if lsv is None or l_hints or not isinstance(lsv.typ, IntType):
        return (
            None,
            l_hints[0]
            if l_hints
            else Hint(
                code=ReasonCode.INVALID_SPEC,
                message="Parametric `@max_memory` lambda limit could not be encoded as `int`.",
                location=spec.location,
                suggestion="Return an integer arithmetic expression from the `@max_memory` lambda.",
            ),
        )
    return (lsv.val, None)


def _scalar_slot_weight(typ: StaticType, mem: MemoryModel) -> int:
    """Return conservative per-local frame slot + scalar value bytes for ``typ``."""
    flat = flatten_optional_type(typ)
    if isinstance(flat, OptionalType):
        return max(
            _scalar_slot_weight(flat.inner, mem),
            mem.none_bytes + mem.ref_slot_bytes,
        )
    if isinstance(flat, BoolType):
        return mem.bool_bytes + mem.ref_slot_bytes
    if isinstance(flat, NoneType):
        return mem.none_bytes + mem.ref_slot_bytes
    if isinstance(flat, FloatType):
        return mem.float_bytes + mem.ref_slot_bytes
    if isinstance(flat, IntType):
        return mem.int_bytes + mem.ref_slot_bytes
    if isinstance(
        flat,
        (
            ListType,
            EmptyListType,
            DictType,
            EmptyDictType,
            SetType,
            FrozenSetType,
            TupleType,
            StrType,
            BytesType,
            SequenceType,
            MappingType,
        ),
    ):
        # Container/string heap storage is accounted separately at allocation sites.
        return mem.ref_slot_bytes
    return mem.int_bytes + mem.ref_slot_bytes


def _compute_frame_bytes(
    fn: ParsedFunction, mod: ParsedModule, cfg: SSACFG, mem: MemoryModel
) -> int:
    """Compute type-weighted call frame overhead for ``fn`` using ``cfg`` and ``mem``."""
    assert mod.scope is not None
    fn_sc = mod.scope.get_scope(fn.node)
    param_names = {a.arg for a in fn.iter_arg_nodes()}
    total = mem.base_frame_bytes + len(param_names) * mem.ref_slot_bytes

    ssa_types: dict[str, StaticType] = {}
    for _, ins in cfg.iter_instructions(reachable_only=False):
        if isinstance(ins, AssignInstr) and not ins.is_synthetic:
            nm = ins.target.name
            if ins.annotation is not None:
                ssa_types[nm] = ins.annotation
            elif nm not in ssa_types:
                ssa_types[nm] = ins.target.typ
        elif isinstance(ins, AugAssignInstr) and ins.target_var is not None:
            ssa_types.setdefault(ins.target_var.name, ins.target_var.typ)

    for name in sorted(fn_sc.bindings):
        if name in param_names:
            continue
        typ = ssa_types.get(name)
        if typ is None or _kind_from_static_type(typ) is None:
            raw = fn_sc.var_types.get(name)
            if raw and raw != "<ambiguous>":
                try:
                    typ = parse_type_annotation(ast.parse(raw, mode="eval").body)
                except SyntaxError:
                    typ = None
        if typ is not None:
            total += _scalar_slot_weight(typ, mem)
        else:
            total += mem.int_bytes + mem.ref_slot_bytes
    return total


def _init_mem_state(
    fn: ParsedFunction,
    mod: ParsedModule,
    cfg: SSACFG,
    param_syms: Mapping[str, SymVal],
) -> _MemState:
    lengths: dict[str, Any] = {}
    types: dict[str, str] = {}
    static_types = _initial_var_static_types(fn, mod, cfg)
    for pname, sv in param_syms.items():
        if sv.length is not None:
            lengths[pname] = sv.length
        k = _kind_from_static_type(sv.typ)
        if k is not None:
            types[pname] = k
        if pname not in static_types and _is_concrete_static_type(sv.typ):
            static_types[pname] = flatten_optional_type(sv.typ)
    for pname, pt in cfg.param_types.items():
        if pname not in types and (k := _kind_from_static_type(pt)) is not None:
            types[pname] = k
    if mod.scope is not None:
        fn_sc = mod.scope.get_scope(fn.node)
        for nm, raw in fn_sc.param_types.items():
            if nm not in types and (k := _kind_from_raw(raw)) is not None:
                types[nm] = k
        for nm, raw in fn_sc.var_types.items():
            if nm not in types and (k := _kind_from_raw(raw)) is not None:
                types[nm] = k
    return _MemState(dict(param_syms), lengths, types, static_types=static_types)


def _kind_from_static_type(typ: StaticType) -> str | None:
    return _kind_from_type(typ)


def _kind_from_raw(raw: str | None) -> str | None:
    return _kind_from_raw_str(raw)


def _compute_function_total_alloc(
    *,
    fn: ParsedFunction,
    mod: ParsedModule,
    cfg: SSACFG,
    cfgs: Mapping[str, SSACFG] | None,
    fn_key: str,
    param_syms: Mapping[str, SymVal],
    pre: Any,
    ctx: EncodeContext,
    callgraph: CallGraph,
    stubs: StubRegistry,
    timeout_ms: int,
    bmc_depth: int,
    mem: MemoryModel,
    hints: list[Hint],
    active: frozenset[str],
    frame_bytes_override: int | None = None,
) -> _AllocBound | None:
    """Compute total peak allocation (frame + heap + verified recursion depth) for ``fn``."""
    z3 = require_z3()
    if mod.scope is None:
        return None
    frame_bytes = (
        frame_bytes_override
        if frame_bytes_override is not None
        else _compute_frame_bytes(fn, mod, cfg, mem)
    )
    init_state = _init_mem_state(fn, mod, cfg, param_syms)

    # 1. Check unbounded bigint / sequence-doubling growth across loops and non-loop shifts/powers.
    bg_hint = _find_unbounded_bigint_growth(
        fn=fn,
        mod=mod,
        stmts=fn.node.body,
        state=init_state,
        path_cond=pre,
        ctx=ctx,
        timeout_ms=timeout_ms,
        mem=mem,
    )
    if bg_hint is not None:
        hints.append(bg_hint)
        return None

    is_rec = callgraph.is_recursive(fn_key)
    scc = callgraph.scc_of(fn_key)
    scc_set = set(scc)
    next_active = active | {fn_key}

    if is_rec:
        # Verify recursive termination FIRST before trusting any `# decreases:` expression!
        term_hints: list[Hint] = []
        term_ref = verify_recursion_termination(
            fn=fn,
            mod=mod,
            scc=scc,
            callgraph=callgraph,
            stubs=stubs,
            timeout_ms=timeout_ms,
            hints=term_hints,
            allow_refute=False,
        )
        if term_ref is not None:
            hints.append(
                Hint(
                    code=term_ref.reason_code or ReasonCode.NON_TERMINATING,
                    message=term_ref.message,
                    location=term_ref.location,
                    suggestion="Ensure recursive function terminates with a valid `# decreases:` rank.",
                )
            )
            return None
        if term_hints:
            hints.extend(term_hints)
            return None

        dup_err = check_single_decreases(fn.fn_decreases, f"recursive function `{fn.qualname}`")
        if dup_err is not None:
            hints.append(dup_err)
            return None
        r0, r0_hints = encode_expr_checked(fn.fn_decreases[0].expr, param_syms, ctx, pre)
        if r0 is None or r0_hints or not isinstance(r0.typ, IntType):
            hints.extend(
                r0_hints
                or [
                    Hint(
                        code=ReasonCode.MEMORY_UNPROVEN,
                        message="Could not encode recursive `# decreases:` expression as `int`.",
                        location=fn.fn_decreases[0].location,
                        suggestion="Express `# decreases:` as an integer expression over parameters.",
                    )
                ]
            )
            return None

        # Compute per-frame local heap alloc (skipping recursive SCC calls themselves).
        scc_call_ids = frozenset(
            id(s.call_node) for s in callgraph.call_sites(fn_key) if s.callee_key in scc_set
        )
        heap_b = _stmts_alloc_bytes(
            fn.node.body,
            init_state.copy(),
            pre,
            ctx,
            fn,
            mod,
            cfg,
            cfgs,
            callgraph,
            stubs,
            timeout_ms,
            bmc_depth,
            mem,
            hints,
            next_active,
            skip_call_ids=scc_call_ids,
        )
        if heap_b is None:
            return None

        max_frame_val = frame_bytes
        max_heap_up = heap_b.upper
        # Verify depth bound tightness (`r0 == 0` base case vs `r0 < 0` base case) & non-growing args.
        rec_sites = {
            id(s.call_node): s
            for s in callgraph.call_sites(fn_key)
            if s.callee_key in scc_set
        }
        guarded_recs, g_hints = collect_guarded_calls(
            fn=fn,
            mod=mod,
            target_sites=rec_sites,
            param_syms=param_syms,
            pre=pre,
            ctx=ctx,
            callgraph=callgraph,
            stubs=stubs,
        )
        if g_hints:
            hints.extend(g_hints)
            return None

        # Check recursive bigint growth (`return n * f(n - 1)`, `f(n - 1, acc * 2)`, etc.).
        depth_const = _const_upper_bound_z3(r0.val, pre, ctx.axioms, timeout_ms)
        rec_bg = _find_recursive_bigint_growth(
            fn=fn,
            mod=mod,
            rec_call_ids=scc_call_ids,
            guarded_recs=guarded_recs,
            depth_const=depth_const,
            mem=mem,
        )
        if rec_bg is not None:
            hints.append(rec_bg)
            return None

        # Check all SCC peers' unsupported stmts, bigint growth, frames, and non-growing args.
        can_recurse_at_zero = False
        for m_key in scc:
            m_fn, m_mod = callgraph.functions[m_key]
            m_cfg = cfg if m_key == fn_key else lookup_cfg(m_fn, m_mod, cfgs, memory_model=mem)
            if m_mod.scope is None:
                return None
            m_unsup = unsupported_cfg_hints(m_cfg)
            if m_unsup:
                hints.extend(m_unsup)
                return None
            m_frame = frame_bytes if m_key == fn_key else _compute_frame_bytes(m_fn, m_mod, m_cfg, mem)
            max_frame_val = max(max_frame_val, m_frame)

            m_ctx = ctx if m_key == fn_key else make_encode_context(m_fn, m_mod, stubs, callgraph)
            if m_key == fn_key:
                m_ps, m_pre = param_syms, pre
                m_guarded = guarded_recs
            else:
                m_ps, m_pre, m_sh = build_param_pre(m_fn, m_ctx)
                if m_sh:
                    hints.extend(m_sh)
                    return None
                m_st = _init_mem_state(m_fn, m_mod, m_cfg, m_ps)
                m_bg = _find_unbounded_bigint_growth(
                    fn=m_fn,
                    mod=m_mod,
                    stmts=m_fn.node.body,
                    state=m_st,
                    path_cond=m_pre,
                    ctx=m_ctx,
                    timeout_ms=timeout_ms,
                    mem=mem,
                )
                if m_bg is not None:
                    hints.append(m_bg)
                    return None
                m_scc_ids = frozenset(
                    id(s.call_node) for s in callgraph.call_sites(m_key) if s.callee_key in scc_set
                )
                m_heap = _stmts_alloc_bytes(
                    m_fn.node.body,
                    m_st,
                    m_pre,
                    m_ctx,
                    m_fn,
                    m_mod,
                    m_cfg,
                    cfgs,
                    callgraph,
                    stubs,
                    timeout_ms,
                    bmc_depth,
                    mem,
                    hints,
                    next_active | {m_key},
                    skip_call_ids=m_scc_ids,
                )
                if m_heap is None:
                    return None
                simp_m = z3.simplify(m_heap.upper)
                if not z3.is_int_value(simp_m):
                    hints.append(
                        Hint(
                            code=ReasonCode.MEMORY_UNPROVEN,
                            message=(
                                f"Mutually recursive peer `{m_fn.qualname}` has parametric heap "
                                "allocation that cannot be composed across SCC frames."
                            ),
                            location=m_fn.location,
                            suggestion=f"Annotate `{m_fn.qualname}` with a constant `@max_memory` cap or remove per-frame allocations.",
                        )
                    )
                    return None
                max_heap_up = z3.If(simp_m > max_heap_up, simp_m, max_heap_up)
                m_sites = {
                    id(s.call_node): s
                    for s in callgraph.call_sites(m_key)
                    if s.callee_key in scc_set
                }
                m_guarded, mg_hints = collect_guarded_calls(
                    fn=m_fn,
                    mod=m_mod,
                    target_sites=m_sites,
                    param_syms=m_ps,
                    pre=m_pre,
                    ctx=m_ctx,
                    callgraph=callgraph,
                    stubs=stubs,
                )
                if mg_hints:
                    hints.extend(mg_hints)
                    return None

            m_sid = id(m_fn.node)
            for gc in m_guarded:
                callee_fn, callee_mod = callgraph.functions[gc.callee_key]
                bound, b_err = bind_call_args_smt(
                    gc.call_node, callee_fn, callee_mod, m_mod, m_sid, gc.env, m_ctx, gc.path_cond
                )
                if bound is None:
                    hints.append(
                        Hint(
                            code=ReasonCode.MEMORY_UNPROVEN,
                            message=f"Could not bind recursive call `{ast.unparse(gc.call_node)}` on line {gc.call_node.lineno}: {b_err}.",
                            location=SourceLocation.from_node(m_fn.filename, gc.call_node),
                            suggestion="Pass SMT-encodable arguments in recursive calls.",
                        )
                    )
                    return None
                # Reject recursive calls that grow sequence/container arguments (e.g. `f(n - 1, s + s)`).
                for pname, asv in bound.items():
                    if asv.length is not None:
                        caller_sv = m_ps.get(pname)
                        if caller_sv is None or caller_sv.length is None:
                            hints.append(
                                Hint(
                                    code=ReasonCode.MEMORY_UNPROVEN,
                                    message=(
                                        f"Container/string argument `{pname}` passed to `{callee_fn.qualname}` "
                                        f"on line {gc.call_node.lineno} could grow across recursion."
                                    ),
                                    location=SourceLocation.from_node(m_fn.filename, gc.call_node),
                                    suggestion="Avoid growing strings or containers across recursive calls.",
                                )
                            )
                            return None
                        sg = make_solver(timeout_ms)
                        for ax in m_ctx.axioms:
                            sg.add(ax)
                        sg.add(gc.path_cond, asv.length > caller_sv.length)
                        vg, _, _ = safe_solver_check(sg, z3)
                        if vg != z3.unsat:
                            hints.append(
                                Hint(
                                    code=ReasonCode.MEMORY_UNPROVEN,
                                    message=(
                                        f"Argument `{pname}` may grow across recursive call "
                                        f"`{ast.unparse(gc.call_node)}` on line {gc.call_node.lineno}."
                                    ),
                                    location=SourceLocation.from_node(m_fn.filename, gc.call_node),
                                    suggestion="Keep sequence/container argument lengths non-increasing across recursive calls.",
                                )
                            )
                            return None
                    elif isinstance(asv.typ, IntType) and not _is_z3_zero(max_heap_up):
                        # If per-frame heap allocation is parametric, ensure int params don't grow either.
                        caller_sv = m_ps.get(pname)
                        if caller_sv is not None and isinstance(caller_sv.typ, IntType):
                            ca = z3.If(caller_sv.val >= 0, caller_sv.val, -caller_sv.val)
                            aa = z3.If(asv.val >= 0, asv.val, -asv.val)
                            sg = make_solver(timeout_ms)
                            for ax in m_ctx.axioms:
                                sg.add(ax)
                            sg.add(gc.path_cond, aa > ca)
                            vg, _, _ = safe_solver_check(sg, z3)
                            if vg != z3.unsat:
                                hints.append(
                                    Hint(
                                        code=ReasonCode.MEMORY_UNPROVEN,
                                        message=(
                                            f"Integer argument `{pname}` may grow across allocating recursive call "
                                            f"`{ast.unparse(gc.call_node)}` on line {gc.call_node.lineno}."
                                        ),
                                        location=SourceLocation.from_node(m_fn.filename, gc.call_node),
                                        suggestion="Prevent unbounded growth of allocation-driving parameters in recursion.",
                                    )
                                )
                                return None

                if m_key == fn_key and not can_recurse_at_zero:
                    sz0 = make_solver(timeout_ms)
                    for ax in ctx.axioms:
                        sz0.add(ax)
                    sz0.add(gc.path_cond, r0.val == 0)
                    vz0, _, _ = safe_solver_check(sz0, z3)
                    if vz0 != z3.unsat:
                        can_recurse_at_zero = True

        # Branching recursion with non-zero per-frame heap allocation has exponential cumulative alloc.
        if not _is_z3_zero(max_heap_up):
            for m_key in scc:
                m_fn, _ = callgraph.functions[m_key]
                m_ids = frozenset(
                    id(s.call_node) for s in callgraph.call_sites(m_key) if s.callee_key in scc_set
                )
                mb = _max_same_path_rec_calls(m_fn.node.body, m_ids)
                if mb is None or mb >= 2:
                    hints.append(
                        Hint(
                            code=ReasonCode.MEMORY_UNPROVEN,
                            message=(
                                f"Branching recursive function `{m_fn.qualname}` allocates heap memory "
                                "per call; cumulative allocation is not linear in stack depth."
                            ),
                            location=m_fn.location,
                            suggestion="Eliminate heap allocations inside branching recursive functions.",
                        )
                    )
                    return None

        extra_frame = 2 if (can_recurse_at_zero or len(scc) > 1) else 1
        depth = z3.If(r0.val >= 0, r0.val + extra_frame, z3.IntVal(1))
        total_up = depth * (z3.IntVal(max_frame_val) + max_heap_up)
        # Conservative lower bound: at least the root frame + its guaranteed local allocation.
        total_lo = z3.IntVal(frame_bytes) + heap_b.lower
        return _AllocBound(total_up, total_lo)

    heap_b = _stmts_alloc_bytes(
        fn.node.body,
        init_state,
        pre,
        ctx,
        fn,
        mod,
        cfg,
        cfgs,
        callgraph,
        stubs,
        timeout_ms,
        bmc_depth,
        mem,
        hints,
        next_active,
        skip_call_ids=frozenset(),
    )
    if heap_b is None:
        return None
    return _AllocBound(
        upper=z3.IntVal(frame_bytes) + heap_b.upper,
        lower=z3.IntVal(frame_bytes) + heap_b.lower,
    )


def _const_upper_bound_z3(
    val: Any, pre: Any, axioms: Sequence[Any], timeout_ms: int
) -> int | None:
    z3 = require_z3()
    for cap in (3, 8, 16, 50):
        s = make_solver(min(timeout_ms, 1_000))
        for ax in axioms:
            s.add(ax)
        s.add(pre, val > cap)
        v, _, _ = safe_solver_check(s, z3)
        if v == z3.unsat:
            return cap
    return None


def _is_sat_under(axioms: Sequence[Any], pc: Any, timeout_ms: int) -> bool:
    """Return False ONLY when ``axioms AND pc`` is provably UNSAT."""
    z3 = require_z3()
    if z3.is_false(pc):
        return False
    s = make_solver(min(timeout_ms, 1_500))
    for ax in axioms:
        s.add(ax)
    s.add(pc)
    v, _, _ = safe_solver_check(s, z3)
    return v != z3.unsat


def _z3_max(a: Any, b: Any) -> Any:
    z3 = require_z3()
    if _is_z3_zero(a):
        return b
    if _is_z3_zero(b):
        return a
    return z3.If(a >= b, a, b)


def _z3_min(a: Any, b: Any) -> Any:
    z3 = require_z3()
    if _is_z3_zero(a) or _is_z3_zero(b):
        return z3.IntVal(0)
    return z3.If(a <= b, a, b)


def _nonneg(v: Any) -> Any:
    z3 = require_z3()
    return z3.If(v > 0, v, z3.IntVal(0))


def _is_z3_zero(expr: Any) -> bool:
    z3 = require_z3()
    simp = z3.simplify(expr)
    return z3.is_int_value(simp) and simp.as_long() == 0


# ---------------------------------------------------------------------------
# Statement-level allocation accounting (full Python AST coverage)
# ---------------------------------------------------------------------------


def _stmts_alloc_bytes(
    stmts: Sequence[ast.stmt],
    state: _MemState,
    path_cond: Any,
    ctx: EncodeContext,
    fn: ParsedFunction,
    mod: ParsedModule,
    cfg: SSACFG,
    cfgs: Mapping[str, SSACFG] | None,
    callgraph: CallGraph,
    stubs: StubRegistry,
    timeout_ms: int,
    bmc_depth: int,
    mem: MemoryModel,
    hints: list[Hint],
    active: frozenset[str],
    *,
    skip_call_ids: frozenset[int],
) -> _AllocBound | None:
    res = _stmts_alloc_impl(
        stmts=stmts,
        state=state,
        path_cond=path_cond,
        root_param_syms=state.env,
        root_pre=path_cond,
        ctx=ctx,
        fn=fn,
        mod=mod,
        cfg=cfg,
        cfgs=cfgs,
        callgraph=callgraph,
        stubs=stubs,
        timeout_ms=timeout_ms,
        bmc_depth=bmc_depth,
        mem=mem,
        hints=hints,
        active=active,
        skip_call_ids=skip_call_ids,
    )
    return res.bound if res is not None else None


class _StmtAllocResult(NamedTuple):
    """Allocation bound and post-state produced by analyzing a statement sequence."""

    bound: _AllocBound
    state: _MemState
    pc: Any
    must_term: bool
    alive_cond: Any
    exact_alive: bool


def _stmts_alloc_impl(
    *,
    stmts: Sequence[ast.stmt],
    state: _MemState,
    path_cond: Any,
    root_param_syms: Mapping[str, SymVal],
    root_pre: Any,
    ctx: EncodeContext,
    fn: ParsedFunction,
    mod: ParsedModule,
    cfg: SSACFG,
    cfgs: Mapping[str, SSACFG] | None,
    callgraph: CallGraph,
    stubs: StubRegistry,
    timeout_ms: int,
    bmc_depth: int,
    mem: MemoryModel,
    hints: list[Hint],
    active: frozenset[str],
    skip_call_ids: frozenset[int],
) -> _StmtAllocResult | None:
    z3 = require_z3()
    zero = z3.IntVal(0)
    up: Any = zero
    lo: Any = zero
    cur = state.copy()
    cur_pc = path_cond
    cur_alive: Any = z3.BoolVal(True)
    cur_exact_alive: bool = True
    fn_sid = id(fn.node)
    callee_mut = make_callee_mutates_fn(fn, mod, callgraph, stubs)

    def _eff_pc() -> Any:
        return cur_pc if z3.is_true(cur_alive) else conjoin(cur_pc, cur_alive)

    def _add_alloc(du: Any, dl: Any) -> None:
        nonlocal up, lo
        if z3.is_true(cur_alive):
            up = up + du
            if cur_exact_alive:
                lo = lo + dl
        else:
            if not _is_z3_zero(du):
                up = up + z3.If(cur_alive, du, zero)
            if cur_exact_alive and not _is_z3_zero(dl):
                lo = lo + z3.If(cur_alive, dl, zero)

    def _combine_alive(
        cond_b: Any, t_res: _StmtAllocResult, e_res: _StmtAllocResult
    ) -> tuple[Any, bool]:
        t_a = z3.BoolVal(False) if t_res.must_term else t_res.alive_cond
        e_a = z3.BoolVal(False) if e_res.must_term else e_res.alive_cond
        if z3.is_true(t_a) and z3.is_true(e_a):
            branch_alive: Any = z3.BoolVal(True)
        elif t_res.must_term and e_res.must_term:
            branch_alive = z3.BoolVal(False)
        elif t_res.must_term and z3.is_true(e_a):
            branch_alive = z3.Not(cond_b)
        elif e_res.must_term and z3.is_true(t_a):
            branch_alive = cond_b
        else:
            branch_alive = z3.If(cond_b, t_a, e_a)
        return (branch_alive, t_res.exact_alive and e_res.exact_alive)

    def _ea(expr: ast.expr, st_override: _MemState | None = None, pc_override: Any = None) -> _AllocBound | None:
        target_st = cur if st_override is None else st_override
        _invalidate_compact_dicts_in_expr(expr, target_st, mod, fn_sid)
        return _expr_alloc_bytes(
            expr,
            target_st,
            _eff_pc() if pc_override is None else pc_override,
            ctx,
            fn,
            mod,
            cfgs,
            callgraph,
            stubs,
            timeout_ms,
            bmc_depth,
            mem,
            hints,
            active,
            skip_call_ids=skip_call_ids,
            scope_id=fn_sid,
        )

    def _target_alloc(tgt: ast.AST, rhs: ast.expr | None = None) -> _AllocBound | None:
        if isinstance(tgt, (ast.Tuple, ast.List)):
            tu, tl = zero, zero
            for elt in tgt.elts:
                eb = _target_alloc(elt)
                if eb is None:
                    return None
                tu, tl = tu + eb.upper, tl + eb.lower
            return _AllocBound(tu, tl)
        if isinstance(tgt, ast.Starred):
            return _target_alloc(tgt.value)
        if isinstance(tgt, ast.Attribute):
            return _ea(tgt.value)
        if isinstance(tgt, ast.Subscript):
            vb = _ea(tgt.value)
            sb = _ea(tgt.slice) if not isinstance(tgt.slice, ast.Slice) else _slice_parts_alloc(tgt.slice)
            if vb is None or sb is None:
                return None
            tu, tl = vb.upper + sb.upper, vb.lower + sb.lower
            vk = _infer_kind(tgt.value, cur, mod, fn_sid)
            if isinstance(tgt.slice, ast.Slice):
                if rhs is None:
                    return None
                rcnt = _iter_len_z3(rhs, cur, _eff_pc(), ctx, mod, fn_sid)
                if rcnt is None:
                    hints.append(
                        Hint(
                            code=ReasonCode.MEMORY_UNPROVEN,
                            message=f"Cannot bound slice assignment `{ast.unparse(tgt)} = ...` on line {tgt.lineno}.",
                            location=SourceLocation.from_node(fn.filename, tgt),
                            suggestion="Assign a sequence with a statically known length.",
                        )
                    )
                    return None
                extra = rcnt * mem.list_append_slot_bytes + mem.list_append_overhead_bytes
                tu = tu + extra
            elif vk == "dict":
                # Inserting a new key may allocate a hash table entry (upper only; overwriting existing key is 0).
                tu = tu + mem.dict_entry_bytes + mem.int_bytes
            elif vk not in ("list", "bytearray"):
                # Unknown subscript container could be a dict.
                tu = tu + mem.dict_entry_bytes + mem.int_bytes
            return _AllocBound(tu, tl)
        return _AllocBound(zero, zero)

    def _slice_parts_alloc(sl: ast.Slice) -> _AllocBound | None:
        tu, tl = zero, zero
        for p in (sl.lower, sl.upper, sl.step):
            if p is not None:
                pb = _ea(p)
                if pb is None:
                    return None
                tu, tl = tu + pb.upper, tl + pb.lower
        return _AllocBound(tu, tl)

    def _alias_map(st: _MemState | None = None) -> dict[str, set[str]]:
        env = cur.env if st is None else st.env
        return build_alias_map(env, fn.node.body, include_syntactic=True)

    def _apply_mutations(e: ast.expr) -> None:
        _apply_expr_length_mutation(
            e,
            cur,
            _eff_pc(),
            ctx,
            mod,
            fn_sid,
            alias_map=_alias_map(cur),
            callee_mut=callee_mut,
        )

    def _havoc_mem_state(
        st: _MemState,
        names: set[str] | frozenset[str],
        *,
        preserved_types: Mapping[str, str] | None = None,
        preserved_static_types: Mapping[str, StaticType] | None = None,
    ) -> None:
        for nm in sorted(names):
            if preserved_types is not None and nm in preserved_types:
                st.types[nm] = preserved_types[nm]
            else:
                st.types.pop(nm, None)
            if preserved_static_types is not None and nm in preserved_static_types:
                st.static_types[nm] = preserved_static_types[nm]
                if nm in st.env:
                    fr = havoc_symval(ctx, f"mem_{nm}", st.env[nm])
                    if fr is not None:
                        st.env[nm] = fr
                    else:
                        st.env.pop(nm, None)
            else:
                st.static_types.pop(nm, None)
                st.env.pop(nm, None)
            st.lengths.pop(nm, None)
            st.compact_dicts.discard(nm)
            st.fresh_containers.discard(nm)

    def _preserved_for(
        st: _MemState, region: Sequence[ast.stmt]
    ) -> tuple[dict[str, str], dict[str, StaticType]]:
        return _preserved_region_types(
            region,
            _effective_types(st),
            _effective_static_types(st),
            mod,
            fn_sid,
            alias_map=_alias_map(st),
            callee_mut=callee_mut,
            callgraph=callgraph,
            stubs=stubs,
        )

    def _update_binding_in(st: _MemState, tgt: ast.AST, rhs: ast.expr) -> None:
        if isinstance(tgt, ast.Name):
            val_expr = rhs
            while isinstance(val_expr, ast.NamedExpr):
                val_expr = val_expr.value
            is_fresh_compact = _is_fresh_compact_dict_expr(val_expr, st, mod, fn_sid)
            is_fresh_cont = _is_fresh_container_expr(val_expr, st, mod, fn_sid)
            _invalidate_compact_dicts_in_expr(val_expr, st, mod, fn_sid)
            if is_fresh_compact:
                st.compact_dicts.add(tgt.id)
            else:
                st.compact_dicts.discard(tgt.id)
            if is_fresh_cont:
                st.fresh_containers.add(tgt.id)
            else:
                st.fresh_containers.discard(tgt.id)
            rk = _infer_kind(val_expr, st, mod, fn_sid, callgraph=callgraph, stubs=stubs)
            rst = _infer_static_type(val_expr, st, mod, fn_sid, callgraph=callgraph, stubs=stubs)
            if rk is not None:
                st.types[tgt.id] = rk
            else:
                st.types.pop(tgt.id, None)
            if rst is not None:
                st.static_types[tgt.id] = rst
            else:
                st.static_types.pop(tgt.id, None)
            eff_pc = _eff_pc()
            rlen = _expr_result_len_z3(val_expr, st, eff_pc, ctx, mod, fn_sid)
            unsup_b = len(ctx.unsupported)
            sv = encode_expr(val_expr, st.env, ctx, eff_pc, record_checks=False)
            ok = sv is not None and len(ctx.unsupported) == unsup_b
            del ctx.unsupported[unsup_b:]
            if ok and sv is not None:
                st.env[tgt.id] = sv
                if sv.length is not None:
                    st.lengths[tgt.id] = sv.length
                elif rlen is not None:
                    st.lengths[tgt.id] = rlen
                else:
                    st.lengths.pop(tgt.id, None)
            else:
                st.env.pop(tgt.id, None)
                if rlen is not None:
                    st.lengths[tgt.id] = rlen
                else:
                    st.lengths.pop(tgt.id, None)
            return
        if (
            isinstance(tgt, (ast.Tuple, ast.List))
            and isinstance(rhs, (ast.Tuple, ast.List))
            and len(tgt.elts) == len(rhs.elts)
            and not any(isinstance(e, ast.Starred) for e in (*tgt.elts, *rhs.elts))
        ):
            snap = st.copy()
            for te, re in zip(tgt.elts, rhs.elts):
                if isinstance(te, ast.Name):
                    is_fc = _is_fresh_compact_dict_expr(re, snap, mod, fn_sid)
                    is_fcont = _is_fresh_container_expr(re, snap, mod, fn_sid)
                    _invalidate_compact_dicts_in_expr(re, st, mod, fn_sid)
                    if is_fc:
                        st.compact_dicts.add(te.id)
                    else:
                        st.compact_dicts.discard(te.id)
                    if is_fcont:
                        st.fresh_containers.add(te.id)
                    else:
                        st.fresh_containers.discard(te.id)
                    rk = _infer_kind(re, snap, mod, fn_sid, callgraph=callgraph, stubs=stubs)
                    rst = _infer_static_type(re, snap, mod, fn_sid, callgraph=callgraph, stubs=stubs)
                    if rk is not None:
                        st.types[te.id] = rk
                    else:
                        st.types.pop(te.id, None)
                    if rst is not None:
                        st.static_types[te.id] = rst
                    else:
                        st.static_types.pop(te.id, None)
                    eff_pc = _eff_pc()
                    rlen = _expr_result_len_z3(re, snap, eff_pc, ctx, mod, fn_sid)
                    unsup_b = len(ctx.unsupported)
                    sv = encode_expr(re, snap.env, ctx, eff_pc, record_checks=False)
                    ok = sv is not None and len(ctx.unsupported) == unsup_b
                    del ctx.unsupported[unsup_b:]
                    if ok and sv is not None:
                        st.env[te.id] = sv
                    else:
                        st.env.pop(te.id, None)
                    if rlen is not None:
                        st.lengths[te.id] = rlen
                    elif ok and sv is not None and sv.length is not None:
                        st.lengths[te.id] = sv.length
                    else:
                        st.lengths.pop(te.id, None)
                else:
                    _havoc_mem_state(st, {nm for nm, _ in collect_target_names(te)})
            return
        assign_stmts = [ast.Assign(targets=[tgt], value=rhs)] if isinstance(tgt, ast.expr) else []
        mv = collect_modified_vars(
            assign_stmts,
            alias_map=build_alias_map(st.env, fn.node.body, include_syntactic=True),
            callee_mutates_arg=callee_mut,
        )
        p_types, p_st = _preserved_for(st, assign_stmts)
        _havoc_mem_state(st, mv, preserved_types=p_types, preserved_static_types=p_st)

    def _update_binding(tgt: ast.AST, rhs: ast.expr) -> None:
        _update_binding_in(cur, tgt, rhs)

    def _apply_named_exprs(
        node: ast.AST,
        st_override: _MemState | None = None,
        *,
        conditional: bool = False,
    ) -> None:
        target_st = cur if st_override is None else st_override

        def _walk(n: ast.AST, is_cond: bool) -> None:
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                return
            if isinstance(n, ast.Lambda):
                for d in n.args.defaults:
                    _walk(d, is_cond)
                for d in n.args.kw_defaults:
                    if d is not None:
                        _walk(d, is_cond)
                return
            if isinstance(n, ast.NamedExpr):
                _walk(n.value, is_cond)
                if isinstance(n.target, ast.Name):
                    if not is_cond:
                        _update_binding_in(target_st, n.target, n.value)
                    else:
                        nm = n.target.id
                        rk = _infer_kind(n.value, target_st, mod, fn_sid, callgraph=callgraph, stubs=stubs)
                        rst = _infer_static_type(n.value, target_st, mod, fn_sid, callgraph=callgraph, stubs=stubs)
                        target_st.env.pop(nm, None)
                        target_st.lengths.pop(nm, None)
                        target_st.fresh_containers.discard(nm)
                        target_st.compact_dicts.discard(nm)
                        if rk is None or target_st.types.get(nm) != rk:
                            target_st.types.pop(nm, None)
                        if rst is None or target_st.static_types.get(nm) != rst:
                            target_st.static_types.pop(nm, None)
                return
            if isinstance(n, ast.BoolOp):
                for idx, val in enumerate(n.values):
                    _walk(val, is_cond or idx > 0)
                return
            if isinstance(n, ast.IfExp):
                _walk(n.test, is_cond)
                _walk(n.body, True)
                _walk(n.orelse, True)
                return
            if isinstance(n, ast.Compare):
                _walk(n.left, is_cond)
                for idx, comp in enumerate(n.comparators):
                    _walk(comp, is_cond or idx > 0)
                return
            if isinstance(n, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
                for gi, gen in enumerate(n.generators):
                    _walk(gen.iter, is_cond or gi > 0)
                    for cond in gen.ifs:
                        _walk(cond, True)
                if isinstance(n, ast.DictComp):
                    _walk(n.key, True)
                    _walk(n.value, True)
                else:
                    _walk(n.elt, True)
                return
            if isinstance(n, ast.Dict):
                for k, v in zip(n.keys, n.values):
                    if k is not None:
                        _walk(k, is_cond)
                    _walk(v, is_cond)
                return
            if isinstance(n, ast.Call):
                _walk(n.func, is_cond)
                for a in n.args:
                    _walk(a, is_cond)
                for kw in n.keywords:
                    _walk(kw.value, is_cond)
                return
            for ch in ast.iter_child_nodes(n):
                _walk(ch, is_cond)

        _walk(node, conditional)

    def _sub(sub_stmts: Sequence[ast.stmt], st_in: _MemState, pc_in: Any) -> _StmtAllocResult | None:
        return _stmts_alloc_impl(
            stmts=sub_stmts,
            state=st_in,
            path_cond=pc_in,
            root_param_syms=root_param_syms,
            root_pre=root_pre,
            ctx=ctx,
            fn=fn,
            mod=mod,
            cfg=cfg,
            cfgs=cfgs,
            callgraph=callgraph,
            stubs=stubs,
            timeout_ms=timeout_ms,
            bmc_depth=bmc_depth,
            mem=mem,
            hints=hints,
            active=active,
            skip_call_ids=skip_call_ids,
        )

    for stmt_idx, stmt in enumerate(stmts):
        if isinstance(stmt, (ast.Pass, ast.Global, ast.Nonlocal)):
            continue
        if isinstance(stmt, (ast.Break, ast.Continue)):
            return _StmtAllocResult(
                _AllocBound(up, lo), cur, cur_pc, True, z3.BoolVal(False), cur_exact_alive
            )
        if isinstance(stmt, (ast.Import, ast.ImportFrom)):
            for al in stmt.names:
                if al.name != "*":
                    nm = al.asname or al.name.split(".", 1)[0]
                    cur.env.pop(nm, None)
                    cur.lengths.pop(nm, None)
            continue
        if _TYPE_ALIAS_NODE is not None and isinstance(stmt, _TYPE_ALIAS_NODE):
            if isinstance(stmt.name, ast.Name):
                cur.env.pop(stmt.name.id, None)
                cur.lengths.pop(stmt.name.id, None)
            continue
        if isinstance(stmt, ast.Expr):
            if isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str):
                continue
            eb = _ea(stmt.value)
            if eb is None:
                return None
            _add_alloc(eb.upper, eb.lower)
            _apply_named_exprs(stmt.value)
            _apply_mutations(stmt.value)
        elif isinstance(stmt, ast.Assign):
            eb = _ea(stmt.value)
            if eb is None:
                return None
            _add_alloc(eb.upper, eb.lower)
            for tgt in stmt.targets:
                tb = _target_alloc(tgt, stmt.value)
                if tb is None:
                    return None
                _add_alloc(tb.upper, tb.lower)
            _apply_named_exprs(stmt.value)
            _apply_mutations(stmt.value)
            for tgt in stmt.targets:
                if not isinstance(tgt, ast.Name):
                    _apply_named_exprs(tgt)
                if isinstance(tgt, ast.Subscript):
                    _apply_mutations(tgt.value)
                    _apply_mutations(tgt.slice)
                    rn = root_name(tgt.value)
                    if rn is not None:
                        _invalidate_mem_aliases(cur, rn, _alias_map(cur), include_self=False)
                        if isinstance(tgt.slice, ast.Slice):
                            cur.fresh_containers.discard(rn)
                _update_binding(tgt, stmt.value)
        elif isinstance(stmt, ast.AnnAssign):
            tb = _target_alloc(stmt.target, stmt.value)
            if tb is None:
                return None
            _add_alloc(tb.upper, tb.lower)
            if stmt.value is not None:
                eb = _ea(stmt.value)
                if eb is None:
                    return None
                _add_alloc(eb.upper, eb.lower)
                _apply_named_exprs(stmt.value)
                _apply_mutations(stmt.value)
                if not isinstance(stmt.target, ast.Name):
                    _apply_named_exprs(stmt.target)
                if isinstance(stmt.target, ast.Subscript):
                    _apply_mutations(stmt.target.value)
                    _apply_mutations(stmt.target.slice)
                    rn = root_name(stmt.target.value)
                    if rn is not None:
                        _invalidate_mem_aliases(cur, rn, _alias_map(cur), include_self=False)
                        if isinstance(stmt.target.slice, ast.Slice):
                            cur.fresh_containers.discard(rn)
                _update_binding(stmt.target, stmt.value)
            if isinstance(stmt.target, ast.Name):
                ann_st = parse_type_annotation(stmt.annotation, scope=mod.scope, scope_id=fn_sid)
                ak = _kind_from_static_type(ann_st)
                if ak is not None:
                    cur.types[stmt.target.id] = ak
                if _is_concrete_static_type(ann_st):
                    cur.static_types[stmt.target.id] = flatten_optional_type(ann_st)
        elif isinstance(stmt, ast.AugAssign):
            tb = _target_alloc(stmt.target)
            eb = _ea(stmt.value)
            if tb is None or eb is None:
                return None
            _add_alloc(tb.upper + eb.upper, tb.lower + eb.lower)
            _apply_named_exprs(stmt.value)
            _apply_mutations(stmt.value)
            if not isinstance(stmt.target, ast.Name):
                _apply_named_exprs(stmt.target)
            if isinstance(stmt.target, ast.Subscript):
                _apply_mutations(stmt.target.value)
                _apply_mutations(stmt.target.slice)
            if isinstance(stmt.target, ast.Name):
                nm = stmt.target.id
                lk = cur.types.get(nm) or (
                    _kind_from_static_type(cur.env[nm].typ) if nm in cur.env else None
                )
                rk = _infer_kind(stmt.value, cur, mod, fn_sid, callgraph=callgraph, stubs=stubs)
                op_cls = classify_resource_augassign(stmt.op, lk, rk, is_name_target=True)
                if op_cls.kind is ResourceOpKind.SCALAR_NUMERIC:
                    synth = ast.BinOp(
                        left=ast.Name(id=nm, ctx=ast.Load()), op=stmt.op, right=stmt.value
                    )
                    _update_binding(stmt.target, synth)
                    if isinstance(stmt.op, ast.Div) or lk == "float" or rk == "float":
                        cur.types[nm] = "float"
                        cur.static_types[nm] = FLOAT_T
                    elif not isinstance(stmt.op, ast.Pow):
                        cur.types[nm] = "int"
                        cur.static_types[nm] = INT_T
                elif op_cls.kind is ResourceOpKind.SCALAR_INT_BITWISE:
                    synth = ast.BinOp(
                        left=ast.Name(id=nm, ctx=ast.Load()), op=stmt.op, right=stmt.value
                    )
                    _update_binding(stmt.target, synth)
                    cur.types[nm] = "int"
                    cur.static_types[nm] = INT_T
                elif op_cls.kind is ResourceOpKind.SEQ_CONCAT:
                    assert lk is not None
                    ll = _var_len_z3(nm, cur)
                    rl = _expr_result_len_z3(stmt.value, cur, _eff_pc(), ctx, mod, fn_sid)
                    if ll is None or rl is None:
                        hints.append(
                            Hint(
                                code=ReasonCode.MEMORY_UNPROVEN,
                                message=f"Cannot bound `{nm} += ...` allocation on line {stmt.lineno}.",
                                location=SourceLocation.from_node(fn.filename, stmt),
                                suggestion="Ensure both concatenated sequences have statically known lengths.",
                            )
                        )
                        return None
                    unit = _seq_alloc_unit(lk, mem)
                    new_len = ll + rl
                    alloc_u = z3.IntVal(unit.up_hdr) + new_len * unit.up_item
                    alloc_l = (
                        rl * unit.lo_item
                        if lk == "sequence"
                        else z3.IntVal(unit.lo_hdr) + new_len * unit.lo_item
                    )
                    _add_alloc(alloc_u, alloc_l)
                    cur.lengths[nm] = new_len
                    cur.env.pop(nm, None)
                    if lk == "list":
                        cur.fresh_containers.discard(nm)
                elif op_cls.kind is ResourceOpKind.SEQ_INPLACE_EXTEND:
                    rl = _iter_len_z3(stmt.value, cur, _eff_pc(), ctx, mod, fn_sid)
                    if rl is None:
                        hints.append(
                            Hint(
                                code=ReasonCode.MEMORY_UNPROVEN,
                                message=f"Cannot bound `{nm} += ...` extension on line {stmt.lineno}.",
                                location=SourceLocation.from_node(fn.filename, stmt),
                                suggestion="Extend lists only with statically sized iterables.",
                            )
                        )
                        return None
                    item_b = 1 if lk == "bytearray" else mem.list_append_slot_bytes
                    is_fresh = nm in cur.fresh_containers
                    lo_item = 1 if lk == "bytearray" else (mem.list_slot_bytes if is_fresh else 0)
                    _add_alloc(rl * item_b + mem.list_append_overhead_bytes, rl * lo_item)
                    ll = _var_len_z3(nm, cur)
                    if ll is not None:
                        cur.lengths[nm] = ll + rl
                    else:
                        cur.lengths.pop(nm, None)
                    cur.env.pop(nm, None)
                    _invalidate_mem_aliases(cur, nm, _alias_map(cur), include_self=False)
                elif op_cls.kind is ResourceOpKind.SEQ_REPEAT:
                    assert lk is not None
                    ll = _var_len_z3(nm, cur)
                    rsv, r_err = encode_expr_checked(stmt.value, cur.env, ctx, _eff_pc())
                    if ll is None or rsv is None or r_err or not isinstance(rsv.typ, IntType):
                        hints.append(
                            Hint(
                                code=ReasonCode.MEMORY_UNPROVEN,
                                message=f"Cannot bound `{nm} *= ...` sequence repetition on line {stmt.lineno}.",
                                location=SourceLocation.from_node(fn.filename, stmt),
                                suggestion="Ensure both the sequence and repeat count have statically known sizes.",
                            )
                        )
                        return None
                    unit = _seq_alloc_unit(lk, mem)
                    new_len = _nonneg(rsv.val) * ll
                    alloc_u = z3.IntVal(unit.up_hdr) + new_len * unit.up_item
                    alloc_l = z3.IntVal(unit.lo_hdr) + new_len * unit.lo_item
                    _add_alloc(alloc_u, alloc_l)
                    cur.lengths[nm] = new_len
                    cur.env.pop(nm, None)
                    if lk == "list":
                        cur.fresh_containers.discard(nm)
                elif op_cls.kind in (ResourceOpKind.DICT_MERGE, ResourceOpKind.SET_OP):
                    if op_cls.kind is ResourceOpKind.DICT_MERGE or isinstance(
                        stmt.op, (ast.BitOr, ast.BitXor)
                    ):
                        rl = _iter_len_z3(stmt.value, cur, _eff_pc(), ctx, mod, fn_sid)
                        if rl is None:
                            hints.append(
                                Hint(
                                    code=ReasonCode.MEMORY_UNPROVEN,
                                    message=f"Cannot bound `{nm} {op_cls.op_symbol} ...` allocation on line {stmt.lineno}.",
                                    location=SourceLocation.from_node(fn.filename, stmt),
                                    suggestion=(
                                        "Ensure both `dict`/`set` operands have statically known lengths."
                                        if op_cls.kind is ResourceOpKind.DICT_MERGE
                                        or isinstance(stmt.op, ast.BitOr)
                                        else "Ensure both set operands have statically known lengths."
                                    ),
                                )
                            )
                            return None
                        eb_u = mem.set_entry_bytes if lk == "set" else mem.dict_entry_bytes
                        _add_alloc(rl * eb_u, zero)
                        ll = _var_len_z3(nm, cur)
                        if ll is not None:
                            cur.lengths[nm] = ll + rl
                        else:
                            cur.lengths.pop(nm, None)
                    cur.env.pop(nm, None)
                    if not isinstance(stmt.op, ast.BitOr):
                        cur.fresh_containers.discard(nm)
                    _invalidate_mem_aliases(cur, nm, _alias_map(cur), include_self=False)
                else:
                    if op_cls.op_symbol == type(stmt.op).__name__:
                        msg = (
                            f"Cannot bound augmented operator `{op_cls.op_symbol}` "
                            f"allocation in `{ast.unparse(stmt)}` on line {stmt.lineno}."
                        )
                    else:
                        msg = (
                            f"Cannot bound `{nm} {op_cls.op_symbol} ...` allocation on line {stmt.lineno} "
                            f"with operand types `{lk or 'unknown'}` and `{rk or 'unknown'}`."
                        )
                    hints.append(
                        Hint(
                            code=ReasonCode.MEMORY_UNPROVEN,
                            message=msg,
                            location=SourceLocation.from_node(fn.filename, stmt),
                            suggestion=op_cls.suggestion,
                        )
                    )
                    return None
            else:
                lk = _infer_kind(stmt.target, cur, mod, fn_sid, callgraph=callgraph, stubs=stubs)
                rk = _infer_kind(stmt.value, cur, mod, fn_sid, callgraph=callgraph, stubs=stubs)
                op_cls = classify_resource_augassign(stmt.op, lk, rk, is_name_target=False)
                if op_cls.kind not in (
                    ResourceOpKind.SCALAR_NUMERIC,
                    ResourceOpKind.SCALAR_INT_BITWISE,
                ):
                    if op_cls.op_symbol == type(stmt.op).__name__:
                        msg = (
                            f"Cannot bound augmented operator `{op_cls.op_symbol}` "
                            f"allocation in `{ast.unparse(stmt)}` on line {stmt.lineno}."
                        )
                    else:
                        msg = (
                            f"Cannot bound `{ast.unparse(stmt.target)} {op_cls.op_symbol} ...` allocation on line {stmt.lineno} "
                            f"with operand types `{lk or 'unknown'}` and `{rk or 'unknown'}`."
                        )
                    hints.append(
                        Hint(
                            code=ReasonCode.MEMORY_UNPROVEN,
                            message=msg,
                            location=SourceLocation.from_node(fn.filename, stmt),
                            suggestion=op_cls.suggestion,
                        )
                    )
                    return None
                rn = root_name(stmt.target)
                if rn is not None:
                    rk_c = _effective_types(cur).get(rn)
                    p_t = {rn: rk_c} if rk_c in _MUTABLE_CONTAINER_KINDS else None
                    _havoc_mem_state(cur, {rn}, preserved_types=p_t)
                    _invalidate_mem_aliases(cur, rn, _alias_map(cur), include_self=False)
        elif isinstance(stmt, ast.Return):
            if stmt.value is not None:
                eb = _ea(stmt.value)
                if eb is None:
                    return None
                _add_alloc(eb.upper, eb.lower)
                _apply_named_exprs(stmt.value)
                _apply_mutations(stmt.value)
            return _StmtAllocResult(
                _AllocBound(up, lo), cur, cur_pc, True, z3.BoolVal(False), cur_exact_alive
            )
        elif isinstance(stmt, ast.Raise):
            if stmt.exc is not None:
                eb = _ea(stmt.exc)
                if eb is None:
                    return None
                _add_alloc(eb.upper, eb.lower)
            if stmt.cause is not None:
                cb = _ea(stmt.cause)
                if cb is None:
                    return None
                _add_alloc(cb.upper, cb.lower)
            return _StmtAllocResult(
                _AllocBound(up, lo), cur, cur_pc, True, z3.BoolVal(False), cur_exact_alive
            )
        elif isinstance(stmt, ast.Assert):
            tb = _ea(stmt.test)
            if tb is None:
                return None
            _add_alloc(tb.upper, tb.lower)
            _apply_named_exprs(stmt.test)
            eff_pc = _eff_pc()
            unsup_b = len(ctx.unsupported)
            tsv = encode_expr(stmt.test, cur.env, ctx, eff_pc, record_checks=False)
            ok = tsv is not None and len(ctx.unsupported) == unsup_b
            del ctx.unsupported[unsup_b:]
            cond_b = truthy_bool(tsv) if (ok and tsv is not None) else None
            if stmt.msg is not None:
                if cond_b is not None:
                    fail_pc = conjoin(eff_pc, z3.Not(cond_b))
                    if _is_sat_under(ctx.axioms, fail_pc, timeout_ms):
                        mb = _ea(stmt.msg, pc_override=fail_pc)
                        if mb is None:
                            return None
                        _add_alloc(
                            z3.If(z3.Not(cond_b), mb.upper, zero),
                            z3.If(z3.Not(cond_b), mb.lower, zero),
                        )
                else:
                    mb = _ea(stmt.msg)
                    if mb is None:
                        return None
                    _add_alloc(mb.upper, zero)
            if cond_b is not None:
                cur_pc = conjoin(
                    cur_pc,
                    cond_b if z3.is_true(cur_alive) else z3.Implies(cur_alive, cond_b),
                )
                cur_alive = conjoin(cur_alive, cond_b)
            else:
                cur_exact_alive = False
        elif isinstance(stmt, ast.Delete):
            for tgt in stmt.targets:
                if isinstance(tgt, ast.Subscript):
                    vb = _ea(tgt.value)
                    sb = _ea(tgt.slice) if not isinstance(tgt.slice, ast.Slice) else _slice_parts_alloc(tgt.slice)
                    if vb is None or sb is None:
                        return None
                    _add_alloc(vb.upper + sb.upper, vb.lower + sb.lower)
                    rn = root_name(tgt.value)
                    if rn is not None:
                        rk_c = _effective_types(cur).get(rn)
                        p_t = {rn: rk_c} if rk_c in _MUTABLE_CONTAINER_KINDS else None
                        _havoc_mem_state(cur, {rn}, preserved_types=p_t)
                        _invalidate_mem_aliases(cur, rn, _alias_map(cur), include_self=False)
                elif isinstance(tgt, ast.Attribute):
                    vb = _ea(tgt.value)
                    if vb is None:
                        return None
                    _add_alloc(vb.upper, vb.lower)
                elif isinstance(tgt, ast.Name):
                    cur.env.pop(tgt.id, None)
                    cur.lengths.pop(tgt.id, None)
                    cur.types.pop(tgt.id, None)
                    cur.static_types.pop(tgt.id, None)
                    cur.compact_dicts.discard(tgt.id)
                    cur.fresh_containers.discard(tgt.id)
        elif isinstance(stmt, ast.If):
            tb_alloc = _ea(stmt.test)
            if tb_alloc is None:
                return None
            _add_alloc(tb_alloc.upper, tb_alloc.lower)
            _apply_named_exprs(stmt.test)

            eff_pc = _eff_pc()
            unsup_b = len(ctx.unsupported)
            tsv = encode_expr(stmt.test, cur.env, ctx, eff_pc, record_checks=False)
            ok = tsv is not None and len(ctx.unsupported) == unsup_b
            del ctx.unsupported[unsup_b:]
            cond_b = truthy_bool(tsv) if (ok and tsv is not None) else None

            if cond_b is not None:
                t_pc = conjoin(eff_pc, cond_b)
                f_pc = conjoin(eff_pc, z3.Not(cond_b))
                t_reach = _is_sat_under(ctx.axioms, t_pc, timeout_ms)
                f_reach = _is_sat_under(ctx.axioms, f_pc, timeout_ms)
                if not t_reach and not f_reach:
                    return _StmtAllocResult(
                        _AllocBound(up, lo), cur, cur_pc, True, z3.BoolVal(False), cur_exact_alive
                    )
                if t_reach and not f_reach:
                    t_res = _sub(stmt.body, cur.copy(), t_pc)
                    if t_res is None:
                        return None
                    _add_alloc(t_res.bound.upper, t_res.bound.lower)
                    if t_res.must_term:
                        return _StmtAllocResult(
                            _AllocBound(up, lo),
                            t_res.state,
                            t_res.pc,
                            True,
                            z3.BoolVal(False),
                            cur_exact_alive and t_res.exact_alive,
                        )
                    cur, cur_pc = t_res.state, t_res.pc
                    cur_alive = (
                        t_res.alive_cond
                        if z3.is_true(cur_alive)
                        else conjoin(cur_alive, t_res.alive_cond)
                    )
                    cur_exact_alive = cur_exact_alive and t_res.exact_alive
                    continue
                if f_reach and not t_reach:
                    e_res = _sub(stmt.orelse, cur.copy(), f_pc)
                    if e_res is None:
                        return None
                    _add_alloc(e_res.bound.upper, e_res.bound.lower)
                    if e_res.must_term:
                        return _StmtAllocResult(
                            _AllocBound(up, lo),
                            e_res.state,
                            e_res.pc,
                            True,
                            z3.BoolVal(False),
                            cur_exact_alive and e_res.exact_alive,
                        )
                    cur, cur_pc = e_res.state, e_res.pc
                    cur_alive = (
                        e_res.alive_cond
                        if z3.is_true(cur_alive)
                        else conjoin(cur_alive, e_res.alive_cond)
                    )
                    cur_exact_alive = cur_exact_alive and e_res.exact_alive
                    continue

                t_res = _sub(stmt.body, cur.copy(), t_pc)
                e_res = _sub(stmt.orelse, cur.copy(), f_pc)
                if t_res is None or e_res is None:
                    return None
                _add_alloc(
                    z3.If(cond_b, t_res.bound.upper, e_res.bound.upper),
                    z3.If(cond_b, t_res.bound.lower, e_res.bound.lower),
                )
                if t_res.must_term and e_res.must_term:
                    return _StmtAllocResult(
                        _AllocBound(up, lo),
                        cur,
                        cur_pc,
                        True,
                        z3.BoolVal(False),
                        cur_exact_alive and t_res.exact_alive and e_res.exact_alive,
                    )
                branch_alive, branch_exact = _combine_alive(cond_b, t_res, e_res)
                cur_alive = (
                    branch_alive
                    if z3.is_true(cur_alive)
                    else conjoin(cur_alive, branch_alive)
                )
                cur_exact_alive = cur_exact_alive and branch_exact
                if t_res.must_term:
                    cur, cur_pc = e_res.state, e_res.pc
                elif e_res.must_term:
                    cur, cur_pc = t_res.state, t_res.pc
                else:
                    cur = _merge_mem_states(cur, cond_b, t_res.state, e_res.state, ctx)
                    cur_pc = conjoin(cur_pc, cur_alive)
            else:
                t_res = _sub(stmt.body, cur.copy(), eff_pc)
                e_res = _sub(stmt.orelse, cur.copy(), eff_pc)
                if t_res is None or e_res is None:
                    return None
                rem = stmts[stmt_idx + 1 :]
                if t_res.must_term != e_res.must_term and rem:
                    surv_st = e_res.state if t_res.must_term else t_res.state
                    rem_res = _sub(rem, surv_st.copy(), eff_pc)
                    if rem_res is None:
                        return None
                    if t_res.must_term:
                        surv_alive = e_res.alive_cond
                        surv_exact = e_res.exact_alive
                        rem_u = (
                            rem_res.bound.upper
                            if z3.is_true(surv_alive)
                            else z3.If(surv_alive, rem_res.bound.upper, zero)
                        )
                        rem_l = (
                            rem_res.bound.lower
                            if z3.is_true(surv_alive)
                            else z3.If(surv_alive, rem_res.bound.lower, zero)
                        )
                        du = _z3_max(t_res.bound.upper, e_res.bound.upper + rem_u)
                        dl = _z3_min(
                            t_res.bound.lower,
                            e_res.bound.lower + (rem_l if surv_exact else zero),
                        )
                    else:
                        surv_alive = t_res.alive_cond
                        surv_exact = t_res.exact_alive
                        rem_u = (
                            rem_res.bound.upper
                            if z3.is_true(surv_alive)
                            else z3.If(surv_alive, rem_res.bound.upper, zero)
                        )
                        rem_l = (
                            rem_res.bound.lower
                            if z3.is_true(surv_alive)
                            else z3.If(surv_alive, rem_res.bound.lower, zero)
                        )
                        du = _z3_max(t_res.bound.upper + rem_u, e_res.bound.upper)
                        dl = _z3_min(
                            t_res.bound.lower + (rem_l if surv_exact else zero),
                            e_res.bound.lower,
                        )
                    _add_alloc(du, dl)
                    all_exact = (
                        cur_exact_alive
                        and t_res.exact_alive
                        and e_res.exact_alive
                        and rem_res.exact_alive
                    )
                    if rem_res.must_term:
                        return _StmtAllocResult(
                            _AllocBound(up, lo),
                            rem_res.state,
                            rem_res.pc,
                            True,
                            z3.BoolVal(False),
                            all_exact,
                        )
                    return _StmtAllocResult(
                        _AllocBound(up, lo),
                        rem_res.state,
                        rem_res.pc,
                        False,
                        cur_alive,
                        False,
                    )
                du = _z3_max(t_res.bound.upper, e_res.bound.upper)
                dl = _z3_min(t_res.bound.lower, e_res.bound.lower) if stmt.orelse else zero
                _add_alloc(du, dl)
                if t_res.must_term and e_res.must_term:
                    return _StmtAllocResult(
                        _AllocBound(up, lo),
                        cur,
                        cur_pc,
                        True,
                        z3.BoolVal(False),
                        cur_exact_alive and t_res.exact_alive and e_res.exact_alive,
                    )
                if (
                    t_res.must_term
                    or e_res.must_term
                    or not z3.is_true(t_res.alive_cond)
                    or not z3.is_true(e_res.alive_cond)
                    or not t_res.exact_alive
                    or not e_res.exact_alive
                ):
                    cur_exact_alive = False
                mv = collect_modified_vars(
                    [stmt],
                    alias_map=build_alias_map(cur.env, fn.node.body, include_syntactic=True),
                    callee_mutates_arg=callee_mut,
                )
                surv_states = [r.state for r in (t_res, e_res) if not r.must_term]
                p_types = _intersect_mappings([_effective_types(s) for s in surv_states])
                p_st = _intersect_mappings([_effective_static_types(s) for s in surv_states])
                _havoc_mem_state(cur, mv, preserved_types=p_types, preserved_static_types=p_st)
        elif isinstance(stmt, ast.For):
            ib = _ea(stmt.iter)
            if ib is None:
                return None
            _add_alloc(ib.upper, ib.lower)
            eff_pc = _eff_pc()
            iters = _iter_len_z3(stmt.iter, cur, eff_pc, ctx, mod, fn_sid)
            _apply_named_exprs(stmt.iter)
            if iters is not None and _is_z3_zero(iters):
                # 0-iteration loop: execute only `orelse`!
                if stmt.orelse:
                    orr = _sub(stmt.orelse, cur.copy(), eff_pc)
                    if orr is None:
                        return None
                    _add_alloc(orr.bound.upper, orr.bound.lower)
                    if orr.must_term:
                        return _StmtAllocResult(
                            _AllocBound(up, lo),
                            orr.state,
                            orr.pc,
                            True,
                            z3.BoolVal(False),
                            cur_exact_alive and orr.exact_alive,
                        )
                    cur, cur_pc = orr.state, orr.pc
                    cur_alive = (
                        orr.alive_cond
                        if z3.is_true(cur_alive)
                        else conjoin(cur_alive, orr.alive_cond)
                    )
                    cur_exact_alive = cur_exact_alive and orr.exact_alive
                continue

            is_rng = _is_range_node(stmt.iter, mod, fn_sid)
            elem_st = (
                INT_T
                if is_rng
                else _iterable_elem_static_type(
                    stmt.iter,
                    _effective_types(cur),
                    _effective_static_types(cur),
                    mod,
                    fn_sid,
                    callgraph=callgraph,
                    stubs=stubs,
                )
            )
            tgt_types: dict[str, str] = {}
            tgt_st: dict[str, StaticType] = {}
            _bind_target_static_types(stmt.target, elem_st, tgt_types, tgt_st)
            target_names = [tname for tname, _ in collect_target_names(stmt.target)]
            pre_loop_types = dict(cur.types)
            pre_loop_st = dict(cur.static_types)

            loop_st, concat_extra_up = _prepare_loop_mem_state(
                stmt.body,
                cur,
                iters,
                eff_pc,
                ctx,
                fn,
                mod,
                callgraph,
                stubs,
                mem,
                loop_target_types=tgt_types,
                loop_target_static_types=tgt_st,
            )
            if loop_st is None:
                hints.append(
                    Hint(
                        code=ReasonCode.MEMORY_UNPROVEN,
                        message=f"Unbounded container/string growth inside `for` loop on line {stmt.lineno}.",
                        location=SourceLocation.from_node(fn.filename, stmt),
                        suggestion="Pre-allocate or avoid repeated self-concatenation inside loops.",
                    )
                )
                return None
            # Constrain simple `for i in range(...)` target and bind element types inside body.
            body_pc = eff_pc
            body_mod = collect_modified_vars(
                stmt.body,
                alias_map=_alias_map(cur),
                callee_mutates_arg=callee_mut,
                mod=mod,
                scope_id=fn_sid,
            )
            for tname in target_names:
                loop_st.env.pop(tname, None)
                loop_st.lengths.pop(tname, None)
                if tname not in body_mod:
                    if tname in tgt_types:
                        loop_st.types[tname] = tgt_types[tname]
                    else:
                        loop_st.types.pop(tname, None)
                    if tname in tgt_st:
                        loop_st.static_types[tname] = tgt_st[tname]
                    else:
                        loop_st.static_types.pop(tname, None)
            if (
                isinstance(stmt.target, ast.Name)
                and is_rng
                and stmt.target.id not in body_mod
            ):
                loop_st.types[stmt.target.id] = "int"
                loop_st.static_types[stmt.target.id] = INT_T
                idx_v = z3.Int(ctx.fresh_name(f"fi_{stmt.target.id}"))
                loop_st.env[stmt.target.id] = SymVal(INT_T, idx_v)
                if len(stmt.iter.args) == 1:  # type: ignore[attr-defined]
                    hv = _encode_int_z3(stmt.iter.args[0], cur.env, ctx, eff_pc)  # type: ignore[attr-defined]
                    if hv is not None:
                        body_pc = conjoin(body_pc, z3.And(idx_v >= 0, idx_v < hv))

            tgt_b = _target_alloc(stmt.target)
            br = _sub(stmt.body, loop_st.copy(), body_pc)
            if tgt_b is None or br is None:
                return None
            per_iter_up = tgt_b.upper + br.bound.upper
            if not _is_z3_zero(per_iter_up) or not _is_z3_zero(concat_extra_up):
                if iters is None:
                    hints.append(
                        Hint(
                            code=ReasonCode.MEMORY_UNPROVEN,
                            message=f"Cannot bound allocation count in `for` loop on line {stmt.lineno}.",
                            location=SourceLocation.from_node(fn.filename, stmt),
                            suggestion="Avoid heap allocations inside loops with unmodeled iterables.",
                        )
                    )
                    return None
                _add_alloc(
                    iters * per_iter_up + concat_extra_up,
                    iters * (tgt_b.lower + br.bound.lower)
                    if not has_loop_exit(stmt.body) and br.exact_alive and z3.is_true(br.alive_cond)
                    else zero,
                )

            cur = loop_st
            for tname in target_names:
                cur.env.pop(tname, None)
                if tname not in pre_loop_types or cur.types.get(tname) != pre_loop_types[tname]:
                    cur.types.pop(tname, None)
                if tname not in pre_loop_st or cur.static_types.get(tname) != pre_loop_st[tname]:
                    cur.static_types.pop(tname, None)
            if stmt.orelse:
                orr = _sub(stmt.orelse, cur.copy(), eff_pc)
                if orr is None:
                    return None
                _add_alloc(
                    orr.bound.upper,
                    orr.bound.lower
                    if not has_loop_exit(stmt.body) and br.exact_alive and z3.is_true(br.alive_cond)
                    else zero,
                )
                if (
                    orr.must_term
                    or not z3.is_true(orr.alive_cond)
                    or not orr.exact_alive
                ):
                    cur_exact_alive = False
                mv = collect_modified_vars(
                    stmt.orelse,
                    alias_map=build_alias_map(cur.env, fn.node.body, include_syntactic=True),
                    callee_mutates_arg=callee_mut,
                )
                or_types, or_st = _preserved_for(cur, stmt.orelse)
                _havoc_mem_state(cur, mv, preserved_types=or_types, preserved_static_types=or_st)
            if br.must_term or not z3.is_true(br.alive_cond) or not br.exact_alive:
                cur_exact_alive = False
        elif isinstance(stmt, ast.AsyncFor):
            hints.append(
                Hint(
                    code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                    message=f"`async for` loop on line {stmt.lineno} cannot be bounded for `@max_memory`.",
                    location=SourceLocation.from_node(fn.filename, stmt),
                    suggestion="Bound iteration count explicitly.",
                )
            )
            return None
        elif isinstance(stmt, ast.While):
            loop_ir = cfg.loop_by_node_id(id(stmt))
            if loop_ir is None:
                hints.append(
                    Hint(
                        code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                        message=f"Could not locate lowered header for `while` loop on line {stmt.lineno}.",
                        location=SourceLocation.from_node(fn.filename, stmt),
                        suggestion="Rewrite the loop in structured form.",
                    )
                )
                return None

            # Check whether loop entry condition is provably false (0-iter loop).
            eff_pc = _eff_pc()
            unsup_b = len(ctx.unsupported)
            tsv = encode_expr(stmt.test, cur.env, ctx, eff_pc, record_checks=False)
            ok = tsv is not None and len(ctx.unsupported) == unsup_b
            del ctx.unsupported[unsup_b:]
            entry_cond = truthy_bool(tsv) if (ok and tsv is not None) else None
            entry_test_b = _ea(stmt.test)
            if entry_test_b is None:
                return None
            _apply_named_exprs(stmt.test)
            if entry_cond is not None and not _is_sat_under(ctx.axioms, conjoin(eff_pc, entry_cond), timeout_ms):
                _add_alloc(entry_test_b.upper, entry_test_b.lower)
                if stmt.orelse:
                    orr = _sub(stmt.orelse, cur.copy(), eff_pc)
                    if orr is None:
                        return None
                    _add_alloc(orr.bound.upper, orr.bound.lower)
                    if orr.must_term:
                        return _StmtAllocResult(
                            _AllocBound(up, lo),
                            orr.state,
                            orr.pc,
                            True,
                            z3.BoolVal(False),
                            cur_exact_alive and orr.exact_alive,
                        )
                    cur, cur_pc = orr.state, orr.pc
                    cur_alive = (
                        orr.alive_cond
                        if z3.is_true(cur_alive)
                        else conjoin(cur_alive, orr.alive_cond)
                    )
                    cur_exact_alive = cur_exact_alive and orr.exact_alive
                continue

            # Preliminary havoced state to check if body/test performs any allocation at all.
            havoc_st = cur.copy()
            while_nodes: list[ast.stmt] = [*stmt.body, ast.Expr(value=stmt.test)]
            mv_w = collect_modified_vars(
                while_nodes,
                alias_map=build_alias_map(cur.env, fn.node.body, include_syntactic=True),
                callee_mutates_arg=callee_mut,
            )
            w_types, w_st = _preserved_for(cur, while_nodes)
            _havoc_mem_state(havoc_st, mv_w, preserved_types=w_types, preserved_static_types=w_st)
            hints_probe_mark = len(hints)
            unsup_probe_mark = len(ctx.unsupported)
            test_iter_b = _ea(stmt.test, st_override=havoc_st)
            _apply_named_exprs(stmt.test, st_override=havoc_st)
            br_probe = _sub(stmt.body, havoc_st.copy(), eff_pc)
            if test_iter_b is None or br_probe is None:
                # Could be because a container length grew inside the loop; proceed if `# decreases:` proves iters.
                probe_zero = False
            else:
                probe_zero = _is_z3_zero(test_iter_b.upper) and _is_z3_zero(br_probe.bound.upper)

            body_may_term = br_probe is not None and (
                br_probe.must_term
                or not z3.is_true(br_probe.alive_cond)
                or not br_probe.exact_alive
            )
            if probe_zero:
                _add_alloc(entry_test_b.upper, entry_test_b.lower)
                cur = havoc_st
            else:
                del hints[hints_probe_mark:]
                del ctx.unsupported[unsup_probe_mark:]
                anns = fn.loop_annotations.get(id(stmt))
                if anns is None or not anns.decreases:
                    hints.append(
                        Hint(
                            code=ReasonCode.MISSING_DECREASES,
                            message=f"`while` loop allocating heap memory on line {stmt.lineno} lacks `# decreases:`.",
                            location=SourceLocation.from_node(fn.filename, stmt),
                            suggestion="Add `# decreases: <int_expr>` or move allocations outside the loop.",
                        )
                    )
                    return None
                dup_err = check_single_decreases(anns.decreases, f"`while` loop on line {stmt.lineno}")
                if dup_err is not None:
                    hints.append(dup_err)
                    return None
                term_hints: list[Hint] = []
                term_ref = verify_while_termination(
                    fn=fn,
                    mod=mod,
                    cfg=cfg,
                    cfgs=cfgs,
                    loop_ir=loop_ir,
                    callgraph=callgraph,
                    stubs=stubs,
                    timeout_ms=timeout_ms,
                    bmc_depth=min(bmc_depth, 8),
                    hints=term_hints,
                    allow_refute=False,
                )
                if term_ref is not None:
                    hints.append(
                        Hint(
                            code=term_ref.reason_code or ReasonCode.NON_DECREASING_RANK,
                            message=term_ref.message,
                            location=term_ref.location,
                            suggestion="Ensure the allocating `while` loop strictly decreases its `# decreases:` rank.",
                        )
                    )
                    return None
                if term_hints:
                    hints.extend(term_hints)
                    return None

                entry_states = infer_loop_entry_states(
                    fn=fn,
                    mod=mod,
                    cfg=cfg,
                    target_loop=loop_ir,
                    param_syms=root_param_syms,
                    pre=root_pre,
                    ctx=ctx,
                    callgraph=callgraph,
                    stubs=stubs,
                    timeout_ms=timeout_ms,
                    bmc_depth=min(bmc_depth, 8),
                    cfgs=cfgs,
                )
                if not entry_states:
                    _add_alloc(entry_test_b.upper, entry_test_b.lower)
                    continue
                r0_max: Any = None
                for es in entry_states:
                    r0_sv, r0_err = encode_expr_checked(anns.decreases[0].expr, es.env, ctx, es.path_cond)
                    if r0_sv is None or r0_err or not isinstance(r0_sv.typ, IntType):
                        hints.append(
                            Hint(
                                code=ReasonCode.MEMORY_UNPROVEN,
                                message=f"Could not bound heap allocation iterations for `while` loop on line {stmt.lineno}.",
                                location=SourceLocation.from_node(fn.filename, stmt),
                                suggestion="Express `# decreases:` in terms of function parameters.",
                            )
                        )
                        return None
                    cand = z3.If(r0_sv.val >= 0, r0_sv.val + 1, zero)
                    r0_max = cand if r0_max is None else _z3_max(r0_max, cand)
                assert r0_max is not None
                iters_w = z3.If(entry_cond, r0_max, zero) if entry_cond is not None else r0_max

                loop_st, concat_extra_up = _prepare_loop_mem_state(
                    stmt.body, cur, iters_w, eff_pc, ctx, fn, mod, callgraph, stubs, mem
                )
                if loop_st is None:
                    hints.append(
                        Hint(
                            code=ReasonCode.MEMORY_UNPROVEN,
                            message=f"Unbounded container/string growth inside `while` loop on line {stmt.lineno}.",
                            location=SourceLocation.from_node(fn.filename, stmt),
                            suggestion="Avoid self-doubling container growth inside `while` loops.",
                        )
                    )
                    return None
                test_b2 = _ea(stmt.test, st_override=loop_st)
                _apply_named_exprs(stmt.test, st_override=loop_st)
                br2 = _sub(stmt.body, loop_st.copy(), eff_pc)
                if test_b2 is None or br2 is None:
                    return None
                _add_alloc(
                    entry_test_b.upper + iters_w * (test_b2.upper + br2.bound.upper) + concat_extra_up,
                    entry_test_b.lower,
                )
                body_may_term = (
                    br2.must_term
                    or not z3.is_true(br2.alive_cond)
                    or not br2.exact_alive
                )
                cur = loop_st

            if stmt.orelse:
                orr = _sub(stmt.orelse, cur.copy(), eff_pc)
                if orr is None:
                    return None
                _add_alloc(orr.bound.upper, zero)
                if (
                    orr.must_term
                    or not z3.is_true(orr.alive_cond)
                    or not orr.exact_alive
                ):
                    cur_exact_alive = False
                mv_o = collect_modified_vars(
                    stmt.orelse,
                    alias_map=build_alias_map(cur.env, fn.node.body, include_syntactic=True),
                    callee_mutates_arg=callee_mut,
                )
                or_types, or_st = _preserved_for(cur, stmt.orelse)
                _havoc_mem_state(cur, mv_o, preserved_types=or_types, preserved_static_types=or_st)
            if body_may_term:
                cur_exact_alive = False
        elif isinstance(stmt, (ast.With, ast.AsyncWith)):
            for item in stmt.items:
                cb = _ea(item.context_expr)
                if cb is None:
                    return None
                _add_alloc(cb.upper, cb.lower)
                _apply_named_exprs(item.context_expr)
                if item.optional_vars is not None:
                    tb = _target_alloc(item.optional_vars)
                    if tb is None:
                        return None
                    _add_alloc(tb.upper, tb.lower)
                    _havoc_mem_state(cur, {nm for nm, _ in collect_target_names(item.optional_vars)})
            wr = _sub(stmt.body, cur, _eff_pc())
            if wr is None:
                return None
            _add_alloc(wr.bound.upper, wr.bound.lower)
            if wr.must_term:
                return _StmtAllocResult(
                    _AllocBound(up, lo),
                    wr.state,
                    wr.pc,
                    True,
                    z3.BoolVal(False),
                    cur_exact_alive and wr.exact_alive,
                )
            cur, cur_pc = wr.state, wr.pc
            cur_alive = (
                wr.alive_cond
                if z3.is_true(cur_alive)
                else conjoin(cur_alive, wr.alive_cond)
            )
            cur_exact_alive = cur_exact_alive and wr.exact_alive
        elif isinstance(stmt, (ast.Try, ast.TryStar)):
            eff_pc = _eff_pc()
            br = _sub(stmt.body, cur.copy(), eff_pc)
            if br is None:
                return None
            exc_st = cur.copy()
            exc_types, exc_st_map = _preserved_for(cur, stmt.body)
            _havoc_mem_state(
                exc_st,
                collect_modified_vars(
                    stmt.body,
                    alias_map=build_alias_map(cur.env, fn.node.body, include_syntactic=True),
                    callee_mutates_arg=callee_mut,
                ),
                preserved_types=exc_types,
                preserved_static_types=exc_st_map,
            )
            h_max_up: Any = zero
            any_handler_may_term = False
            for h in stmt.handlers:
                if h.type is not None:
                    htb = _ea(h.type, st_override=exc_st)
                    if htb is None:
                        return None
                    h_max_up = _z3_max(h_max_up, htb.upper)
                h_st = exc_st.copy()
                if h.name is not None:
                    h_st.env.pop(h.name, None)
                    h_st.lengths.pop(h.name, None)
                    h_st.types.pop(h.name, None)
                    h_st.static_types.pop(h.name, None)
                hr = _sub(h.body, h_st, eff_pc)
                if hr is None:
                    return None
                if hr.must_term or not z3.is_true(hr.alive_cond) or not hr.exact_alive:
                    any_handler_may_term = True
                h_max_up = _z3_max(h_max_up, hr.bound.upper)
            o_up: Any = zero
            orelse_may_term = False
            if stmt.orelse and not br.must_term:
                orr = _sub(stmt.orelse, br.state.copy(), br.pc)
                if orr is None:
                    return None
                o_up = orr.bound.upper
                orelse_may_term = (
                    orr.must_term or not z3.is_true(orr.alive_cond) or not orr.exact_alive
                )
            # Body may allocate before raising into a handler, OR complete and enter `orelse`.
            _add_alloc(br.bound.upper + _z3_max(h_max_up, o_up), zero)
            body_may_term = (
                br.must_term or not z3.is_true(br.alive_cond) or not br.exact_alive
            )
            try_may_term = body_may_term or any_handler_may_term or orelse_may_term
            fin_st = cur.copy()
            try_no_fin = ast.Try(
                body=stmt.body,
                handlers=stmt.handlers,
                orelse=stmt.orelse,
                finalbody=[],
            )
            fin_types, fin_st_map = _preserved_for(cur, [try_no_fin])
            _havoc_mem_state(
                fin_st,
                collect_modified_vars(
                    [stmt],
                    alias_map=build_alias_map(cur.env, fn.node.body, include_syntactic=True),
                    callee_mutates_arg=callee_mut,
                ),
                preserved_types=fin_types,
                preserved_static_types=fin_st_map,
            )
            if stmt.finalbody:
                fr = _sub(stmt.finalbody, fin_st, eff_pc)
                if fr is None:
                    return None
                _add_alloc(fr.bound.upper, fr.bound.lower)
                if fr.must_term:
                    return _StmtAllocResult(
                        _AllocBound(up, lo),
                        fr.state,
                        eff_pc,
                        True,
                        z3.BoolVal(False),
                        cur_exact_alive and fr.exact_alive,
                    )
                fin_st = fr.state
                cur_alive = (
                    fr.alive_cond
                    if z3.is_true(cur_alive)
                    else conjoin(cur_alive, fr.alive_cond)
                )
                cur_exact_alive = cur_exact_alive and fr.exact_alive
            if try_may_term:
                cur_exact_alive = False
            cur = fin_st
        elif isinstance(stmt, ast.Match):
            sb = _ea(stmt.subject)
            if sb is None:
                return None
            _add_alloc(sb.upper, sb.lower)
            _apply_named_exprs(stmt.subject)
            eff_pc = _eff_pc()
            c_max_up: Any = zero
            case_may_term = False
            for case in stmt.cases:
                c_st = cur.copy()
                for pname, _ in collect_pattern_names(case.pattern):
                    c_st.env.pop(pname, None)
                    c_st.lengths.pop(pname, None)
                    c_st.types.pop(pname, None)
                    c_st.static_types.pop(pname, None)
                g_up: Any = zero
                if case.guard is not None:
                    gb = _ea(case.guard, st_override=c_st)
                    if gb is None:
                        return None
                    g_up = gb.upper
                    _apply_named_exprs(case.guard, st_override=c_st)
                    _apply_named_exprs(case.guard, conditional=True)
                cr = _sub(case.body, c_st, eff_pc)
                if cr is None:
                    return None
                if cr.must_term or not z3.is_true(cr.alive_cond) or not cr.exact_alive:
                    case_may_term = True
                c_max_up = _z3_max(c_max_up, g_up + cr.bound.upper)
            _add_alloc(c_max_up, zero)
            if case_may_term:
                cur_exact_alive = False
            m_types, m_st = _preserved_for(cur, [stmt])
            _havoc_mem_state(
                cur,
                collect_modified_vars(
                    [stmt],
                    alias_map=build_alias_map(cur.env, fn.node.body, include_syntactic=True),
                    callee_mutates_arg=callee_mut,
                ),
                preserved_types=m_types,
                preserved_static_types=m_st,
            )
        elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for dec in stmt.decorator_list:
                db = _ea(dec)
                if db is None:
                    return None
                _add_alloc(db.upper, db.lower)
            for d in stmt.args.defaults:
                db = _ea(d)
                if db is None:
                    return None
                _add_alloc(db.upper, db.lower)
            for d in stmt.args.kw_defaults:
                if d is not None:
                    db = _ea(d)
                    if db is None:
                        return None
                    _add_alloc(db.upper, db.lower)
            _add_alloc(mem.base_frame_bytes, zero)
            cur.env.pop(stmt.name, None)
            cur.lengths.pop(stmt.name, None)
        elif isinstance(stmt, ast.ClassDef):
            for dec in stmt.decorator_list:
                db = _ea(dec)
                if db is None:
                    return None
                _add_alloc(db.upper, db.lower)
            for base in stmt.bases:
                bb_e = _ea(base)
                if bb_e is None:
                    return None
                _add_alloc(bb_e.upper, bb_e.lower)
            for kw in stmt.keywords:
                kb = _ea(kw.value)
                if kb is None:
                    return None
                _add_alloc(kb.upper, kb.lower)
            _add_alloc(mem.dict_header_bytes, zero)
            cur.env.pop(stmt.name, None)
            cur.lengths.pop(stmt.name, None)
        else:
            hints.append(
                Hint(
                    code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                    message=f"Unsupported statement `{type(stmt).__name__}` on line {stmt.lineno} in `@max_memory` analysis.",
                    location=SourceLocation.from_node(fn.filename, stmt),
                    suggestion="Rewrite using supported structured statements.",
                )
            )
            return None

    return _StmtAllocResult(_AllocBound(up, lo), cur, cur_pc, False, cur_alive, cur_exact_alive)


def _merge_mem_states(
    base: _MemState, cond: Any, t_st: _MemState, e_st: _MemState, ctx: EncodeContext
) -> _MemState:
    z3 = require_z3()
    env: dict[str, SymVal] = {}
    for k in sorted(set(base.env) | set(t_st.env) | set(e_st.env)):
        tv = t_st.env.get(k)
        ev = e_st.env.get(k)
        if tv is ev and tv is not None:
            env[k] = tv
        elif tv is not None and ev is not None:
            mg = merge_symvals(cond, tv, ev)
            if mg is not None:
                env[k] = mg
            elif flatten_optional_type(tv.typ) == flatten_optional_type(ev.typ):
                fr = havoc_symval(ctx, f"mm_{k}", tv)
                if fr is not None:
                    env[k] = fr
    lengths: dict[str, Any] = {}
    for k in sorted(set(t_st.lengths) & set(e_st.lengths)):
        tl = t_st.lengths[k]
        el = e_st.lengths[k]
        lengths[k] = tl if tl is el else z3.If(cond, tl, el)
    types = {k: v for k, v in t_st.types.items() if e_st.types.get(k) == v}
    compact_dicts = t_st.compact_dicts & e_st.compact_dicts
    fresh_containers = t_st.fresh_containers & e_st.fresh_containers
    static_types = {k: v for k, v in t_st.static_types.items() if e_st.static_types.get(k) == v}
    return _MemState(env, lengths, types, compact_dicts, fresh_containers, static_types)


def _prepare_loop_mem_state(
    body: Sequence[ast.stmt],
    base: _MemState,
    iters: Any | None,
    path_cond: Any,
    ctx: EncodeContext,
    fn: ParsedFunction,
    mod: ParsedModule,
    callgraph: CallGraph,
    stubs: StubRegistry,
    mem: MemoryModel,
    *,
    loop_target_types: Mapping[str, str] | None = None,
    loop_target_static_types: Mapping[str, StaticType] | None = None,
) -> tuple[_MemState | None, Any]:
    """Build worst-case container lengths and preserved types across a loop.

    Walks ``body`` structurally so mutations inside nested ``for`` loops are multiplied by
    every enclosing inner loop's iteration bound, failing closed (clearing length) whenever
    an inner loop bound is unknown (e.g. nested ``while`` or unsized ``for``), a chunk
    depends on loop-modified state, or a container is reassigned arbitrarily; rejects
    multiplicative/self-doubling growth at any nesting depth.
    """
    z3 = require_z3()
    fn_sid = id(fn.node)
    out = base.copy()
    callee_mut = make_callee_mutates_fn(fn, mod, callgraph, stubs)
    alias_map = build_alias_map(base.env, fn.node.body, include_syntactic=True)
    mv = collect_modified_vars(
        body,
        alias_map=alias_map,
        callee_mutates_arg=callee_mut,
        mod=mod,
        scope_id=fn_sid,
    )
    entry_types = _effective_types(base)
    entry_st = _effective_static_types(base)
    if loop_target_types:
        entry_types.update(loop_target_types)
    if loop_target_static_types:
        entry_st.update(loop_target_static_types)
    preserved_types, preserved_st = _preserved_region_types(
        body,
        entry_types,
        entry_st,
        mod,
        fn_sid,
        alias_map=alias_map,
        callee_mut=callee_mut,
        callgraph=callgraph,
        stubs=stubs,
    )
    invariant_st = base.copy()
    for nm in mv:
        invariant_st.env.pop(nm, None)
        invariant_st.lengths.pop(nm, None)

    chunk_lens: dict[str, Any | None] = {}
    bad_vars: set[str] = set()
    reassigned_vars: set[str] = set()
    shrunk_or_reassigned: set[str] = set()

    def _add_chunk(nm: str, c: Any | None, mult: Any | None) -> None:
        if nm in bad_vars:
            return
        if c is None or mult is None:
            chunk_lens[nm] = None
            return
        scaled = mult * c
        prev = chunk_lens.get(nm)
        if nm in chunk_lens and prev is None:
            return
        chunk_lens[nm] = scaled if prev is None else prev + scaled

    def _walk_expr(expr: ast.AST | None, mult: Any | None, cur_inv: _MemState) -> None:
        if expr is None or isinstance(
            expr, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)
        ):
            return
        if isinstance(expr, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            comp_cnt = (
                _comp_count_z3(expr, cur_inv, path_cond, ctx, mod, fn_sid)
                if not isinstance(expr, ast.GeneratorExp)
                else None
            )
            comp_mult = (mult * comp_cnt) if (mult is not None and comp_cnt is not None) else None
            inner_inv = cur_inv.copy()
            for gi, gen in enumerate(expr.generators):
                _walk_expr(gen.iter, mult if gi == 0 else comp_mult, cur_inv if gi == 0 else inner_inv)
                for tnm, _ in collect_target_names(gen.target):
                    inner_inv.env.pop(tnm, None)
                    inner_inv.lengths.pop(tnm, None)
                for cond in gen.ifs:
                    _walk_expr(cond, comp_mult, inner_inv)
            if isinstance(expr, ast.DictComp):
                _walk_expr(expr.key, comp_mult, inner_inv)
                _walk_expr(expr.value, comp_mult, inner_inv)
            else:
                _walk_expr(expr.elt, comp_mult, inner_inv)
            return
        if isinstance(expr, ast.Call):
            if isinstance(expr.func, ast.Attribute):
                attr = expr.func.attr
                unbound = is_unbound_container_call(expr, mod, fn_sid)
                recv = (expr.args[0] if expr.args else None) if unbound else expr.func.value
                args = expr.args[1:] if unbound else expr.args
                rn = root_name(recv) if recv is not None else None
                if rn is not None:
                    aliases = _alias_peers(rn, alias_map, include_self=True)
                    if attr in ("append", "insert", "add", "setdefault"):
                        for al in aliases:
                            _add_chunk(al, z3.IntVal(1), mult)
                    elif attr in ("extend", "update", "symmetric_difference_update"):
                        if any(load_names(a) & aliases for a in args):
                            bad_vars.update(aliases)
                        elif args:
                            total_al: Any = z3.IntVal(0)
                            for a in args:
                                al = _iter_len_z3(a, cur_inv, path_cond, ctx, mod, fn_sid)
                                if al is None:
                                    total_al = None
                                    break
                                total_al = total_al + al
                            for al_name in aliases:
                                _add_chunk(al_name, total_al, mult)
                    else:
                        shrunk_or_reassigned.update(aliases)
            if not _is_known_container_mut_call(expr, mod, fn_sid, base.types):
                for an in _callee_mutated_arg_roots(expr, callee_mut):
                    peers = _alias_peers(an, alias_map, include_self=True)
                    bad_vars.update(peers)
                    shrunk_or_reassigned.update(peers)
        for ch in ast.iter_child_nodes(expr):
            _walk_expr(ch, mult, cur_inv)

    def _walk_stmts(stmts: Sequence[ast.stmt], mult: Any | None, cur_inv: _MemState) -> None:
        for stmt in stmts:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            if isinstance(stmt, ast.For):
                _walk_expr(stmt.iter, mult, cur_inv)
                inner_iters = _iter_len_z3(stmt.iter, cur_inv, path_cond, ctx, mod, fn_sid)
                nested_mult = (
                    (mult * inner_iters) if (mult is not None and inner_iters is not None) else None
                )
                inner_inv = cur_inv.copy()
                for tnm, _ in collect_target_names(stmt.target):
                    inner_inv.env.pop(tnm, None)
                    inner_inv.lengths.pop(tnm, None)
                _walk_stmts(stmt.body, nested_mult, inner_inv)
                _walk_stmts(stmt.orelse, mult, cur_inv)
                continue
            if isinstance(stmt, ast.While):
                _walk_expr(stmt.test, None, cur_inv)
                _walk_stmts(stmt.body, None, cur_inv)
                _walk_stmts(stmt.orelse, mult, cur_inv)
                continue
            if isinstance(stmt, ast.AsyncFor):
                _walk_expr(stmt.iter, mult, cur_inv)
                _walk_stmts(stmt.body, None, cur_inv)
                _walk_stmts(stmt.orelse, mult, cur_inv)
                continue
            if isinstance(stmt, ast.If):
                _walk_expr(stmt.test, mult, cur_inv)
                _walk_stmts(stmt.body, mult, cur_inv)
                _walk_stmts(stmt.orelse, mult, cur_inv)
                continue
            if isinstance(stmt, (ast.With, ast.AsyncWith)):
                for item in stmt.items:
                    _walk_expr(item.context_expr, mult, cur_inv)
                _walk_stmts(stmt.body, mult, cur_inv)
                continue
            if isinstance(stmt, (ast.Try, ast.TryStar)):
                _walk_stmts(stmt.body, mult, cur_inv)
                for h in stmt.handlers:
                    _walk_expr(h.type, mult, cur_inv)
                    _walk_stmts(h.body, mult, cur_inv)
                _walk_stmts(stmt.orelse, mult, cur_inv)
                _walk_stmts(stmt.finalbody, mult, cur_inv)
                continue
            if isinstance(stmt, ast.Match):
                _walk_expr(stmt.subject, mult, cur_inv)
                for case in stmt.cases:
                    _walk_expr(case.guard, mult, cur_inv)
                    _walk_stmts(case.body, mult, cur_inv)
                continue

            if isinstance(stmt, ast.AugAssign):
                _walk_expr(stmt.target, mult, cur_inv)
                _walk_expr(stmt.value, mult, cur_inv)
                if isinstance(stmt.target, ast.Name):
                    nm = stmt.target.id
                    if not isinstance(stmt.op, (ast.Add, ast.BitOr)):
                        shrunk_or_reassigned.update(_alias_peers(nm, alias_map, include_self=True))
                    kind = base.types.get(nm)
                    if kind is None and isinstance(stmt.op, (ast.Add, ast.BitOr)):
                        vk = _infer_kind(stmt.value, base, mod, fn_sid, callgraph=callgraph, stubs=stubs)
                        if vk in _SEQ_KINDS or vk in ("set", "dict"):
                            kind = vk
                    if kind in _SEQ_KINDS or kind in ("set", "dict"):
                        if isinstance(stmt.op, ast.Mult) or nm in load_names(stmt.value):
                            bad_vars.add(nm)
                        elif isinstance(stmt.op, (ast.Add, ast.BitOr)):
                            cl = (
                                _iter_len_z3(stmt.value, cur_inv, path_cond, ctx, mod, fn_sid)
                                if (isinstance(stmt.op, ast.Add) and kind in ("list", "bytearray"))
                                else _expr_result_len_z3(stmt.value, cur_inv, path_cond, ctx, mod, fn_sid)
                            )
                            _add_chunk(nm, cl, mult)
                            if kind:
                                out.types[nm] = kind
            elif isinstance(stmt, ast.Assign):
                _walk_expr(stmt.value, mult, cur_inv)
                for tgt in stmt.targets:
                    _walk_expr(tgt, mult, cur_inv)
                if len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
                    nm = stmt.targets[0].id
                    v = stmt.value
                    kind = base.types.get(nm) or _infer_kind(v, base, mod, fn_sid, callgraph=callgraph, stubs=stubs)
                    is_self_add = False
                    if kind in _SEQ_KINDS and isinstance(v, ast.BinOp) and isinstance(v.op, ast.Add):
                        in_l = nm in load_names(v.left)
                        in_r = nm in load_names(v.right)
                        if in_l and in_r:
                            bad_vars.add(nm)
                            is_self_add = True
                        elif isinstance(v.left, ast.Name) and v.left.id == nm and not in_r:
                            _add_chunk(
                                nm,
                                _expr_result_len_z3(v.right, cur_inv, path_cond, ctx, mod, fn_sid),
                                mult,
                            )
                            out.types[nm] = kind
                            is_self_add = True
                        elif isinstance(v.right, ast.Name) and v.right.id == nm and not in_l:
                            _add_chunk(
                                nm,
                                _expr_result_len_z3(v.left, cur_inv, path_cond, ctx, mod, fn_sid),
                                mult,
                            )
                            out.types[nm] = kind
                            is_self_add = True
                        elif in_l or in_r:
                            bad_vars.add(nm)
                            is_self_add = True
                    elif kind in _SEQ_KINDS and isinstance(v, ast.BinOp) and isinstance(v.op, ast.Mult):
                        if nm in load_names(v):
                            bad_vars.add(nm)
                    if not is_self_add:
                        reassigned_vars.add(nm)
                else:
                    for tgt in stmt.targets:
                        if isinstance(tgt, ast.Subscript) and (rn := root_name(tgt.value)) is not None:
                            shrunk_or_reassigned.update(_alias_peers(rn, alias_map, include_self=True))
                            if isinstance(tgt.slice, ast.Slice):
                                _add_chunk(
                                    rn,
                                    _iter_len_z3(stmt.value, cur_inv, path_cond, ctx, mod, fn_sid),
                                    mult,
                                )
                            else:
                                reassigned_vars.add(rn)
                        else:
                            for nm, _ in collect_target_names(tgt):
                                reassigned_vars.add(nm)
            elif isinstance(stmt, ast.AnnAssign):
                _walk_expr(stmt.target, mult, cur_inv)
                _walk_expr(stmt.value, mult, cur_inv)
                if isinstance(stmt.target, ast.Name) and stmt.value is not None:
                    reassigned_vars.add(stmt.target.id)
            elif isinstance(stmt, ast.Delete):
                for tgt in stmt.targets:
                    _walk_expr(tgt, mult, cur_inv)
                    rn = root_name(tgt)
                    if rn is not None:
                        shrunk_or_reassigned.update(_alias_peers(rn, alias_map, include_self=True))
                    for nm, _ in collect_target_names(tgt):
                        shrunk_or_reassigned.update(_alias_peers(nm, alias_map, include_self=True))
            else:
                for ch in ast.iter_child_nodes(stmt):
                    _walk_expr(ch, mult, cur_inv)

    _walk_stmts(body, z3.IntVal(1), invariant_st)

    if bad_vars:
        return (None, z3.IntVal(0))

    for nm in reassigned_vars:
        shrunk_or_reassigned.update(_alias_peers(nm, alias_map, include_self=True))
        if nm in chunk_lens:
            chunk_lens[nm] = None

    for nm in sorted(mv):
        out.compact_dicts.discard(nm)
        if not (
            nm in base.fresh_containers
            and nm in chunk_lens
            and nm not in shrunk_or_reassigned
            and len(_alias_peers(nm, alias_map, include_self=True)) == 1
        ):
            out.fresh_containers.discard(nm)
        if nm in preserved_types:
            out.types[nm] = preserved_types[nm]
        else:
            out.types.pop(nm, None)
        if nm in preserved_st:
            out.static_types[nm] = preserved_st[nm]
            if nm in out.env:
                fr = havoc_symval(ctx, f"lp_{nm}", out.env[nm])
                if fr is not None:
                    out.env[nm] = fr
                else:
                    out.env.pop(nm, None)
        else:
            out.static_types.pop(nm, None)
            out.env.pop(nm, None)
        if nm in chunk_lens and iters is not None:
            init_l = _var_len_z3(nm, base)
            ch_l = chunk_lens[nm]
            if init_l is not None and ch_l is not None:
                # Set worst-case end-of-loop length so each iteration's copy/concat pays full size.
                out.lengths[nm] = init_l + iters * ch_l
                out.env.pop(nm, None)
            else:
                out.lengths.pop(nm, None)
        else:
            out.lengths.pop(nm, None)
    del mem
    return (out, z3.IntVal(0))


def _invalidate_mem_aliases(
    state: _MemState,
    rn: str,
    alias_map: Mapping[str, AbstractSet[str]],
    *,
    include_self: bool = False,
) -> None:
    for nm in _alias_peers(rn, alias_map, include_self=include_self):
        state.lengths.pop(nm, None)
        state.env.pop(nm, None)
        state.compact_dicts.discard(nm)
        state.fresh_containers.discard(nm)


def _apply_expr_length_mutation(
    expr: ast.AST | None,
    state: _MemState,
    path_cond: Any,
    ctx: EncodeContext,
    mod: ParsedModule,
    scope_id: int,
    *,
    alias_map: Mapping[str, AbstractSet[str]] | None = None,
    callee_mut: Callable[[ast.Call], frozenset[int] | None] | None = None,
) -> None:
    if expr is None or isinstance(
        expr, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)
    ):
        return
    for ch in ast.iter_child_nodes(expr):
        _apply_expr_length_mutation(
            ch,
            state,
            path_cond,
            ctx,
            mod,
            scope_id,
            alias_map=alias_map,
            callee_mut=callee_mut,
        )
    if not isinstance(expr, ast.Call):
        return
    amap = alias_map or {}
    z3 = require_z3()
    if isinstance(expr.func, ast.Attribute) and expr.func.attr in MUTATING_CONTAINER_METHODS:
        attr = expr.func.attr
        unbound = is_unbound_container_call(expr, mod, scope_id)
        recv = (expr.args[0] if expr.args else None) if unbound else expr.func.value
        args = expr.args[1:] if unbound else expr.args
        rn = root_name(recv) if recv is not None else None
        if rn is not None:
            _invalidate_mem_aliases(state, rn, amap, include_self=False)
            aliases = _alias_peers(rn, amap, include_self=True)
            if attr in ("append", "insert", "add", "setdefault"):
                cur_l = _var_len_z3(rn, state)
                if cur_l is not None:
                    state.lengths[rn] = cur_l + 1
                state.env.pop(rn, None)
            elif attr in ("extend", "update", "symmetric_difference_update"):
                if any(load_names(a) & aliases for a in args):
                    state.lengths.pop(rn, None)
                    state.env.pop(rn, None)
                else:
                    cur_l = _var_len_z3(rn, state)
                    total_al: Any = z3.IntVal(len(expr.keywords)) if attr == "update" else z3.IntVal(0)
                    for a in args:
                        al = _iter_len_z3(a, state, path_cond, ctx, mod, scope_id)
                        if al is None:
                            total_al = None
                            break
                        total_al = total_al + al
                    if cur_l is not None and total_al is not None:
                        state.lengths[rn] = cur_l + total_al
                    else:
                        state.lengths.pop(rn, None)
                    state.env.pop(rn, None)
            elif attr == "clear":
                state.fresh_containers.discard(rn)
                state.lengths[rn] = z3.IntVal(0)
                state.env.pop(rn, None)
            elif attr in ("pop", "popitem", "remove", "discard"):
                state.compact_dicts.discard(rn)
                state.fresh_containers.discard(rn)
                cur_l = _var_len_z3(rn, state)
                if cur_l is not None:
                    state.lengths[rn] = _nonneg(cur_l - 1)
                state.env.pop(rn, None)
    if callee_mut is not None and not _is_known_container_mut_call(expr, mod, scope_id, state.types):
        for an in _callee_mutated_arg_roots(expr, callee_mut):
            _invalidate_mem_aliases(state, an, amap, include_self=True)


# ---------------------------------------------------------------------------
# Recursive expression allocation model & callee heap/stack accounting
# ---------------------------------------------------------------------------


def _seq_alloc_unit(kind: str, mem: MemoryModel) -> _SeqAllocUnit:
    lo_str_hdr = min(41, mem.str_header_bytes)
    lo_str_char = min(1, mem.str_char_bytes)
    if kind == "str":
        return _SeqAllocUnit(mem.str_header_bytes, mem.str_char_bytes, lo_str_hdr, lo_str_char)
    if kind == "bytes":
        return _SeqAllocUnit(mem.bytes_header_bytes, 1, mem.bytes_header_bytes, 1)
    if kind == "bytearray":
        return _SeqAllocUnit(_BYTEARRAY_HEADER_BYTES, 1, _BYTEARRAY_HEADER_BYTES, 1)
    if kind == "tuple":
        return _SeqAllocUnit(
            mem.tuple_header_bytes, mem.tuple_slot_bytes, mem.tuple_header_bytes, mem.tuple_slot_bytes
        )
    if kind == "sequence":
        hdrs = (
            mem.list_header_bytes,
            mem.tuple_header_bytes,
            mem.str_header_bytes,
            mem.bytes_header_bytes,
            _BYTEARRAY_HEADER_BYTES,
        )
        lo_hdrs = (
            mem.list_header_bytes,
            mem.tuple_header_bytes,
            lo_str_hdr,
            mem.bytes_header_bytes,
            _BYTEARRAY_HEADER_BYTES,
        )
        items = (mem.list_slot_bytes, mem.tuple_slot_bytes, mem.str_char_bytes, 1)
        lo_items = (mem.list_slot_bytes, mem.tuple_slot_bytes, lo_str_char, 1)
        return _SeqAllocUnit(max(hdrs), max(items), min(lo_hdrs), min(lo_items))
    return _SeqAllocUnit(
        mem.list_header_bytes, mem.list_slot_bytes, mem.list_header_bytes, mem.list_slot_bytes
    )


def _var_len_z3(name: str, state: _MemState) -> Any | None:
    if name in state.lengths:
        return state.lengths[name]
    sv = state.env.get(name)
    if sv is not None and sv.length is not None:
        return sv.length
    return None


def _encode_int_z3(
    expr: ast.expr, env: Mapping[str, SymVal], ctx: EncodeContext, path_cond: Any
) -> Any | None:
    while isinstance(expr, ast.NamedExpr):
        expr = expr.value
    c = const_int(expr)
    if c is not None:
        return require_z3().IntVal(c)
    unsup_b = len(ctx.unsupported)
    sv = encode_expr(expr, dict(env), ctx, path_cond, record_checks=False)
    ok = sv is not None and len(ctx.unsupported) == unsup_b
    del ctx.unsupported[unsup_b:]
    if ok and sv is not None and isinstance(sv.typ, IntType):
        return sv.val
    return None


def _is_range_node(expr: ast.expr, mod: ParsedModule, scope_id: int) -> bool:
    if not isinstance(expr, ast.Call) or mod.scope is None or scope_id not in mod.scope.scopes:
        return False
    ref = mod.scope.resolve_call(expr.func, scope_id)
    return (not ref.is_shadowed_builtin) and ref.canonical == "builtins.range"


def _effective_types(state: _MemState) -> dict[str, str]:
    eff = dict(state.types)
    for nm, sv in state.env.items():
        if nm not in eff and (k := _kind_from_static_type(sv.typ)) is not None:
            eff[nm] = k
    return eff


def _effective_static_types(state: _MemState) -> dict[str, StaticType]:
    eff = dict(state.static_types)
    for nm, sv in state.env.items():
        if nm not in eff and _is_concrete_static_type(sv.typ):
            eff[nm] = flatten_optional_type(sv.typ)
    return eff


def _infer_static_type(
    expr: ast.expr,
    state: _MemState,
    mod: ParsedModule,
    scope_id: int,
    *,
    callgraph: CallGraph | None = None,
    stubs: StubRegistry | None = None,
) -> StaticType | None:
    return _infer_expr_static_type(
        expr,
        _effective_types(state),
        _effective_static_types(state),
        mod,
        scope_id,
        callgraph=callgraph,
        stubs=stubs,
    )


def _infer_kind(
    expr: ast.expr,
    state: _MemState,
    mod: ParsedModule,
    scope_id: int,
    *,
    callgraph: CallGraph | None = None,
    stubs: StubRegistry | None = None,
) -> str | None:
    return _infer_expr_kind(
        expr,
        _effective_types(state),
        mod,
        scope_id,
        var_static_types=_effective_static_types(state),
        callgraph=callgraph,
        stubs=stubs,
    )


def _expr_result_len_z3(
    expr: ast.expr,
    state: _MemState,
    path_cond: Any,
    ctx: EncodeContext,
    mod: ParsedModule,
    scope_id: int,
) -> Any | None:
    """Return a sound Z3 Int upper bound on ``len(expr)``, or ``None`` if unknown."""
    while isinstance(expr, ast.NamedExpr):
        expr = expr.value
    z3 = require_z3()
    if isinstance(expr, ast.Constant) and isinstance(expr.value, (str, bytes)):
        return z3.IntVal(len(expr.value))
    if isinstance(expr, ast.Name):
        return _var_len_z3(expr.id, state)
    if isinstance(expr, (ast.List, ast.Tuple, ast.Set)):
        total: Any = z3.IntVal(0)
        for e in expr.elts:
            if isinstance(e, ast.Starred):
                sl = _iter_len_z3(e.value, state, path_cond, ctx, mod, scope_id)
                if sl is None:
                    return None
                total = total + sl
            else:
                total = total + 1
        return total
    if isinstance(expr, ast.Dict):
        total = z3.IntVal(0)
        for k, v in zip(expr.keys, expr.values):
            if k is None:
                vl = _expr_result_len_z3(v, state, path_cond, ctx, mod, scope_id)
                if vl is None:
                    return None
                total = total + vl
            else:
                total = total + 1
        return total
    if isinstance(expr, ast.BinOp):
        lk = _infer_kind(expr.left, state, mod, scope_id)
        rk = _infer_kind(expr.right, state, mod, scope_id)
        if isinstance(expr.op, ast.Add) and (lk in _SEQ_KINDS or rk in _SEQ_KINDS):
            ll = _expr_result_len_z3(expr.left, state, path_cond, ctx, mod, scope_id)
            rl = _expr_result_len_z3(expr.right, state, path_cond, ctx, mod, scope_id)
            return (ll + rl) if (ll is not None and rl is not None) else None
        if isinstance(expr.op, ast.Mult):
            if lk in _SEQ_KINDS:
                ll = _expr_result_len_z3(expr.left, state, path_cond, ctx, mod, scope_id)
                rv = _encode_int_z3(expr.right, state.env, ctx, path_cond)
                return (_nonneg(rv) * ll) if (ll is not None and rv is not None) else None
            if rk in _SEQ_KINDS:
                rl = _expr_result_len_z3(expr.right, state, path_cond, ctx, mod, scope_id)
                lv = _encode_int_z3(expr.left, state.env, ctx, path_cond)
                return (_nonneg(lv) * rl) if (rl is not None and lv is not None) else None
    if isinstance(expr, ast.Subscript) and isinstance(expr.slice, ast.Slice):
        return _expr_result_len_z3(expr.value, state, path_cond, ctx, mod, scope_id)
    if isinstance(expr, (ast.ListComp, ast.SetComp, ast.DictComp)):
        return _comp_count_z3(expr, state, path_cond, ctx, mod, scope_id)
    if isinstance(expr, ast.JoinedStr):
        total = z3.IntVal(0)
        for p in expr.values:
            if isinstance(p, ast.Constant) and isinstance(p.value, str):
                total = total + len(p.value)
            elif isinstance(p, ast.FormattedValue):
                pk = _infer_kind(p.value, state, mod, scope_id)
                if pk == "str":
                    pl = _expr_result_len_z3(p.value, state, path_cond, ctx, mod, scope_id)
                    if pl is None:
                        return None
                    total = total + pl
                elif isinstance(p.value, ast.Constant):
                    total = total + len(str(p.value.value))
                else:
                    return None
        return total
    if isinstance(expr, ast.Call) and mod.scope is not None and scope_id in mod.scope.scopes:
        ref = mod.scope.resolve_call(expr.func, scope_id)
        if ref.is_shadowed_builtin:
            return None
        c = ref.canonical
        if c in ("builtins.list", "builtins.tuple", "builtins.sorted", "builtins.set", "builtins.frozenset", "builtins.dict"):
            if not expr.args:
                return z3.IntVal(len(expr.keywords)) if c == "builtins.dict" else z3.IntVal(0)
            if len(expr.args) == 1 and not isinstance(expr.args[0], ast.Starred):
                return _iter_len_z3(expr.args[0], state, path_cond, ctx, mod, scope_id)
        if c in ("builtins.bytes", "builtins.bytearray"):
            if not expr.args:
                return z3.IntVal(0)
            if len(expr.args) == 1:
                ak = _infer_kind(expr.args[0], state, mod, scope_id)
                if ak == "int":
                    nv = _encode_int_z3(expr.args[0], state.env, ctx, path_cond)
                    return _nonneg(nv) if nv is not None else None
                al = _iter_len_z3(expr.args[0], state, path_cond, ctx, mod, scope_id)
                if al is not None:
                    return al * 4 if ak == "str" else al
        if isinstance(expr.func, ast.Attribute) and not expr.keywords:
            unbound = is_unbound_container_call(expr, mod, scope_id)
            recv = (
                expr.args[0]
                if (unbound and len(expr.args) == 1 and not isinstance(expr.args[0], ast.Starred))
                else (expr.func.value if (not unbound and not expr.args) else None)
            )
            if recv is not None:
                if expr.func.attr in ("copy", "keys", "values", "items", "strip", "lstrip", "rstrip"):
                    return _expr_result_len_z3(recv, state, path_cond, ctx, mod, scope_id)
                if expr.func.attr == "lower":
                    rl = _expr_result_len_z3(recv, state, path_cond, ctx, mod, scope_id)
                    return rl * 2 if rl is not None else None
                if expr.func.attr == "upper":
                    rl = _expr_result_len_z3(recv, state, path_cond, ctx, mod, scope_id)
                    return rl * 3 if rl is not None else None
    unsup_b = len(ctx.unsupported)
    sv = encode_expr(expr, state.env, ctx, path_cond, record_checks=False)
    ok = sv is not None and len(ctx.unsupported) == unsup_b
    del ctx.unsupported[unsup_b:]
    if ok and sv is not None and sv.length is not None:
        return sv.length
    return None


def _iter_len_z3(
    iter_node: ast.expr,
    state: _MemState,
    path_cond: Any,
    ctx: EncodeContext,
    mod: ParsedModule,
    scope_id: int,
) -> Any | None:
    """Return a sound Z3 Int count for ``iter_node`` (including 1/2/3-arg ``range``)."""
    z3 = require_z3()
    if isinstance(iter_node, ast.Call) and mod.scope is not None and scope_id in mod.scope.scopes:
        ref = mod.scope.resolve_call(iter_node.func, scope_id)
        if ref.is_shadowed_builtin:
            return None
        c = ref.canonical
        if c == "builtins.range" and not iter_node.keywords and not any(
            isinstance(a, ast.Starred) for a in iter_node.args
        ):
            rargs = iter_node.args
            if len(rargs) == 1:
                hv = _encode_int_z3(rargs[0], state.env, ctx, path_cond)
                return _nonneg(hv) if hv is not None else None
            if len(rargs) == 2:
                lv = _encode_int_z3(rargs[0], state.env, ctx, path_cond)
                hv = _encode_int_z3(rargs[1], state.env, ctx, path_cond)
                return _nonneg(hv - lv) if (lv is not None and hv is not None) else None
            if len(rargs) == 3:
                lv = _encode_int_z3(rargs[0], state.env, ctx, path_cond)
                hv = _encode_int_z3(rargs[1], state.env, ctx, path_cond)
                step_c = const_int(rargs[2])
                if lv is not None and hv is not None and step_c is not None and step_c != 0:
                    if step_c > 0:
                        return z3.If(hv > lv, (hv - lv + step_c - 1) / step_c, z3.IntVal(0))
                    neg_s = -step_c
                    return z3.If(lv > hv, (lv - hv + neg_s - 1) / neg_s, z3.IntVal(0))
            return None
        if c in ("builtins.enumerate", "builtins.reversed", "builtins.sorted", "builtins.list", "builtins.tuple", "builtins.set", "builtins.frozenset"):
            if iter_node.args and not isinstance(iter_node.args[0], ast.Starred):
                return _iter_len_z3(iter_node.args[0], state, path_cond, ctx, mod, scope_id)
            if not iter_node.args and c != "builtins.enumerate" and c != "builtins.reversed" and c != "builtins.sorted":
                return z3.IntVal(0)
            return None
        if c == "builtins.zip":
            if any(isinstance(a, ast.Starred) for a in iter_node.args):
                return None
            if not iter_node.args:
                return z3.IntVal(0)
            lens = [_iter_len_z3(a, state, path_cond, ctx, mod, scope_id) for a in iter_node.args]
            known = [l for l in lens if l is not None]
            if not known:
                return None
            acc = known[0]
            for l in known[1:]:
                acc = _z3_min(acc, l)
            return acc
    if isinstance(iter_node, ast.GeneratorExp):
        return _comp_count_z3(iter_node, state, path_cond, ctx, mod, scope_id)
    return _expr_result_len_z3(iter_node, state, path_cond, ctx, mod, scope_id)


def _comp_count_z3(
    comp: ast.ListComp | ast.SetComp | ast.DictComp | ast.GeneratorExp,
    state: _MemState,
    path_cond: Any,
    ctx: EncodeContext,
    mod: ParsedModule,
    scope_id: int,
) -> Any | None:
    """Compute exact or upper-bound iteration product across all comprehension generators."""
    z3 = require_z3()
    inner = state.copy()
    inner_pc = path_cond
    total: Any = z3.IntVal(1)
    for gi, gen in enumerate(comp.generators):
        st_use = state if gi == 0 else inner
        cnt = _iter_len_z3(gen.iter, st_use, inner_pc, ctx, mod, scope_id)
        if cnt is None:
            # Handle triangular `for i in range(n) for j in range(i)` where `i < upper_n`.
            if (
                gi > 0
                and _is_range_node(gen.iter, mod, scope_id)
                and len(gen.iter.args) == 1  # type: ignore[attr-defined]
                and isinstance(gen.iter.args[0], ast.Name)  # type: ignore[attr-defined]
                and gen.iter.args[0].id in inner.lengths  # type: ignore[attr-defined]
            ):
                cnt = inner.lengths[gen.iter.args[0].id]
            else:
                return None
        total = total * cnt
        for tname, _ in collect_target_names(gen.target):
            inner.env.pop(tname, None)
            inner.lengths.pop(tname, None)
            if _is_range_node(gen.iter, mod, scope_id) and isinstance(gen.target, ast.Name):
                inner.types[tname] = "int"
                # Store upper bound of loop var in `lengths` for nested triangular ranges.
                inner.lengths[tname] = cnt
    return total


def _expr_alloc_bytes(
    expr: ast.AST,
    state: _MemState,
    path_cond: Any,
    ctx: EncodeContext,
    fn: ParsedFunction,
    mod: ParsedModule,
    cfgs: Mapping[str, SSACFG] | None,
    callgraph: CallGraph,
    stubs: StubRegistry,
    timeout_ms: int,
    bmc_depth: int,
    mem: MemoryModel,
    hints: list[Hint],
    active: frozenset[str],
    *,
    skip_call_ids: frozenset[int],
    scope_id: int,
) -> _AllocBound | None:
    """Recursively compute symbolic upper/lower heap allocation bytes for ``expr``."""
    z3 = require_z3()
    zero = z3.IntVal(0)
    assert mod.scope is not None
    scope = mod.scope

    def _note(code: ReasonCode, msg: str, node: ast.AST, sugg: str) -> None:
        hints.append(Hint(code, msg, SourceLocation.from_node(fn.filename, node), sugg))

    work_state = state.copy()

    def _invalidate_mem_walrus(st: _MemState, names: AbstractSet[str]) -> None:
        for nm in names:
            st.env.pop(nm, None)
            st.lengths.pop(nm, None)
            st.fresh_containers.discard(nm)
            st.compact_dicts.discard(nm)

    def _bind_expr_named_expr(ne: ast.NamedExpr, st: _MemState, pc: Any, sid: int) -> None:
        if not isinstance(ne.target, ast.Name):
            return
        nm = ne.target.id
        val_expr = ne.value
        while isinstance(val_expr, ast.NamedExpr):
            val_expr = val_expr.value
        is_fc = _is_fresh_compact_dict_expr(val_expr, st, mod, sid)
        is_fcont = _is_fresh_container_expr(val_expr, st, mod, sid)
        _invalidate_compact_dicts_in_expr(val_expr, st, mod, sid)
        if is_fc:
            st.compact_dicts.add(nm)
        else:
            st.compact_dicts.discard(nm)
        if is_fcont:
            st.fresh_containers.add(nm)
        else:
            st.fresh_containers.discard(nm)
        rk = _infer_kind(val_expr, st, mod, sid, callgraph=callgraph, stubs=stubs)
        rst = _infer_static_type(val_expr, st, mod, sid, callgraph=callgraph, stubs=stubs)
        if rk is not None:
            st.types[nm] = rk
        else:
            st.types.pop(nm, None)
        if rst is not None:
            st.static_types[nm] = rst
        else:
            st.static_types.pop(nm, None)
        rlen = _expr_result_len_z3(val_expr, st, pc, ctx, mod, sid)
        unsup_b = len(ctx.unsupported)
        sv = encode_expr(val_expr, st.env, ctx, pc, record_checks=False)
        ok = sv is not None and len(ctx.unsupported) == unsup_b
        del ctx.unsupported[unsup_b:]
        if ok and sv is not None:
            st.env[nm] = sv
            if sv.length is not None:
                st.lengths[nm] = sv.length
            elif rlen is not None:
                st.lengths[nm] = rlen
            else:
                st.lengths.pop(nm, None)
        else:
            st.env.pop(nm, None)
            if rlen is not None:
                st.lengths[nm] = rlen
            else:
                st.lengths.pop(nm, None)

    def _rec(node: ast.AST, st: _MemState = work_state, pc: Any = path_cond, sid: int = scope_id) -> _AllocBound | None:
        if isinstance(node, (ast.Constant, ast.Name)):
            return _AllocBound(zero, zero)

        if isinstance(node, ast.NamedExpr):
            vb = _rec(node.value, st, pc, sid)
            if vb is None:
                return None
            _bind_expr_named_expr(node, st, pc, sid)
            return vb

        if isinstance(node, ast.Lambda):
            tu, tl = z3.IntVal(mem.base_frame_bytes), zero
            for d in node.args.defaults:
                db = _rec(d, st, pc, sid)
                if db is None:
                    return None
                tu, tl = tu + db.upper, tl + db.lower
            for d in node.args.kw_defaults:
                if d is not None:
                    db = _rec(d, st, pc, sid)
                    if db is None:
                        return None
                    tu, tl = tu + db.upper, tl + db.lower
            return _AllocBound(tu, tl)

        if isinstance(node, ast.GeneratorExp):
            # Lazy generator allocates only its first iterable + frame object eagerly.
            tu, tl = z3.IntVal(mem.base_frame_bytes), zero
            if node.generators:
                ib = _rec(node.generators[0].iter, st, pc, sid)
                if ib is None:
                    return None
                tu, tl = tu + ib.upper, tl + ib.lower
            return _AllocBound(tu, tl)

        if isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp)):
            return _eval_comp_alloc(node, st, pc, sid)

        if isinstance(node, ast.IfExp):
            tb = _rec(node.test, st, pc, sid)
            if tb is None:
                return None
            unsup_b = len(ctx.unsupported)
            tsv = encode_expr(node.test, st.env, ctx, pc, record_checks=False)
            ok = tsv is not None and len(ctx.unsupported) == unsup_b
            del ctx.unsupported[unsup_b:]
            cond_b = truthy_bool(tsv) if (ok and tsv is not None) else None
            arm_walrus = _collect_walrus_targets(node.body) | _collect_walrus_targets(node.orelse)
            if cond_b is not None:
                t_pc = conjoin(pc, cond_b)
                f_pc = conjoin(pc, z3.Not(cond_b))
                t_r = _is_sat_under(ctx.axioms, t_pc, timeout_ms)
                f_r = _is_sat_under(ctx.axioms, f_pc, timeout_ms)
                if t_r and not f_r:
                    bb = _rec(node.body, st, t_pc, sid)
                    return _AllocBound(tb.upper + bb.upper, tb.lower + bb.lower) if bb is not None else None
                if f_r and not t_r:
                    ob = _rec(node.orelse, st, f_pc, sid)
                    return _AllocBound(tb.upper + ob.upper, tb.lower + ob.lower) if ob is not None else None
                bb = _rec(node.body, st.copy(), t_pc, sid)
                ob = _rec(node.orelse, st.copy(), f_pc, sid)
                _invalidate_mem_walrus(st, arm_walrus)
                if bb is None or ob is None:
                    return None
                return _AllocBound(
                    tb.upper + z3.If(cond_b, bb.upper, ob.upper),
                    tb.lower + z3.If(cond_b, bb.lower, ob.lower),
                )
            bb = _rec(node.body, st.copy(), pc, sid)
            ob = _rec(node.orelse, st.copy(), pc, sid)
            _invalidate_mem_walrus(st, arm_walrus)
            if bb is None or ob is None:
                return None
            return _AllocBound(
                tb.upper + _z3_max(bb.upper, ob.upper),
                tb.lower + _z3_min(bb.lower, ob.lower),
            )

        if isinstance(node, ast.BoolOp):
            tu, tl = zero, zero
            is_and = isinstance(node.op, ast.And)
            cur_g: Any = z3.BoolVal(True)
            cur_p = pc
            exact_g = True
            cond_st: _MemState | None = None
            cond_walrus: set[str] = set()
            for idx, val in enumerate(node.values):
                if idx == 0:
                    use_st = st
                else:
                    if cond_st is None:
                        cond_st = st.copy()
                    use_st = cond_st
                    cond_walrus |= _collect_walrus_targets(val)
                vb = _rec(val, use_st, cur_p, sid)
                if vb is None:
                    return None
                if idx == 0:
                    tu, tl = tu + vb.upper, tl + vb.lower
                elif exact_g:
                    tu = tu + z3.If(cur_g, vb.upper, zero)
                    tl = tl + z3.If(cur_g, vb.lower, zero)
                else:
                    tu = tu + vb.upper
                unsup_b = len(ctx.unsupported)
                vsv = encode_expr(val, use_st.env, ctx, cur_p, record_checks=False)
                ok = vsv is not None and len(ctx.unsupported) == unsup_b
                del ctx.unsupported[unsup_b:]
                v_b = truthy_bool(vsv) if (ok and vsv is not None) else None
                if v_b is not None:
                    step = v_b if is_and else z3.Not(v_b)
                    cur_g = conjoin(cur_g, step)
                    cur_p = conjoin(cur_p, step)
                else:
                    exact_g = False
            _invalidate_mem_walrus(st, cond_walrus)
            return _AllocBound(tu, tl)

        if isinstance(node, ast.Compare):
            lb = _rec(node.left, st, pc, sid)
            if lb is None:
                return None
            tu, tl = lb.upper, lb.lower
            cond_st_c: _MemState | None = None
            cond_walrus_c: set[str] = set()
            for idx, comp in enumerate(node.comparators):
                if idx == 0:
                    use_st = st
                else:
                    if cond_st_c is None:
                        cond_st_c = st.copy()
                    use_st = cond_st_c
                    cond_walrus_c |= _collect_walrus_targets(comp)
                cb = _rec(comp, use_st, pc, sid)
                if cb is None:
                    return None
                tu, tl = tu + cb.upper, tl + cb.lower
            _invalidate_mem_walrus(st, cond_walrus_c)
            return _AllocBound(tu, tl)

        if isinstance(node, ast.BinOp):
            lk = _infer_kind(node.left, st, mod, sid, callgraph=callgraph, stubs=stubs)
            rk = _infer_kind(node.right, st, mod, sid, callgraph=callgraph, stubs=stubs)
            op_cls = classify_resource_binop(node.op, lk, rk)
            if op_cls.kind is ResourceOpKind.SEQ_REPEAT:
                seq_node, rep_node, sk = (
                    (node.left, node.right, lk) if lk in _SEQ_KINDS else (node.right, node.left, rk)
                )
                assert sk is not None
                rb = _rec(rep_node, st, pc, sid)
                if rb is None:
                    return None
                # Avoid double-counting the small outer literal header of `[0] * n` while still billing its elements.
                if isinstance(seq_node, (ast.List, ast.Tuple)) and not any(
                    isinstance(e, ast.Starred) for e in seq_node.elts
                ):
                    su, sl = zero, zero
                    for elt in seq_node.elts:
                        eb = _rec(elt, st, pc, sid)
                        if eb is None:
                            return None
                        su, sl = su + eb.upper, sl + eb.lower
                    seq_len: Any = z3.IntVal(len(seq_node.elts))
                else:
                    sb = _rec(seq_node, st, pc, sid)
                    if sb is None:
                        return None
                    su, sl = sb.upper, sb.lower
                    seq_len = _expr_result_len_z3(seq_node, st, pc, ctx, mod, sid)
                rep_v = _encode_int_z3(rep_node, st.env, ctx, pc)
                if seq_len is None or rep_v is None:
                    _note(
                        ReasonCode.MEMORY_UNPROVEN,
                        f"Cannot bound sequence repetition `{ast.unparse(node)}` on line {node.lineno}.",
                        node,
                        "Use statically bounded lengths and integer repeat counts.",
                    )
                    return None
                unit = _seq_alloc_unit(sk, mem)
                rep_cnt = _nonneg(rep_v) * seq_len
                rep_u = z3.IntVal(unit.up_hdr) + rep_cnt * unit.up_item
                rep_l = z3.IntVal(unit.lo_hdr) + rep_cnt * unit.lo_item
                return _AllocBound(su + rb.upper + rep_u, sl + rb.lower + rep_l)

            lb = _rec(node.left, st, pc, sid)
            rb = _rec(node.right, st, pc, sid)
            if lb is None or rb is None:
                return None
            tu, tl = lb.upper + rb.upper, lb.lower + rb.lower
            if op_cls.kind in (ResourceOpKind.SCALAR_NUMERIC, ResourceOpKind.SCALAR_INT_BITWISE):
                return _AllocBound(tu, tl)
            if op_cls.kind is ResourceOpKind.SEQ_CONCAT:
                assert lk is not None
                sk = "sequence" if "sequence" in (lk, rk) else lk
                ll = _expr_result_len_z3(node.left, st, pc, ctx, mod, sid)
                rl = _expr_result_len_z3(node.right, st, pc, ctx, mod, sid)
                if ll is None or rl is None:
                    _note(
                        ReasonCode.MEMORY_UNPROVEN,
                        f"Cannot bound sequence concatenation `{ast.unparse(node)}` on line {node.lineno}.",
                        node,
                        "Concatenate only sequences with statically known lengths.",
                    )
                    return None
                unit = _seq_alloc_unit(sk, mem)
                cat_u = z3.IntVal(unit.up_hdr) + (ll + rl) * unit.up_item
                cat_l = z3.IntVal(unit.lo_hdr) + (ll + rl) * unit.lo_item
                return _AllocBound(tu + cat_u, tl + cat_l)
            if op_cls.kind in (ResourceOpKind.DICT_MERGE, ResourceOpKind.SET_OP):
                ll = _expr_result_len_z3(node.left, st, pc, ctx, mod, sid)
                rl = _expr_result_len_z3(node.right, st, pc, ctx, mod, sid)
                if ll is None or rl is None:
                    _note(
                        ReasonCode.MEMORY_UNPROVEN,
                        f"Cannot bound container operation `{ast.unparse(node)}` on line {node.lineno}.",
                        node,
                        "Apply container binary operations only to containers with statically known lengths.",
                    )
                    return None
                if op_cls.kind is ResourceOpKind.DICT_MERGE:
                    base_up, _ = _dict_table_z3_bounds(ll + rl, mem, z3)
                    if _is_compact_dict_expr(node.left, st, mod, sid):
                        tu = tu + base_up
                    else:
                        retained = z3.Int(ctx.fresh_name(_DICT_RETAINED_CAP_NAME))
                        ctx.axioms.append(retained >= 0)
                        tu = tu + z3.If(ll <= 0, base_up, base_up + retained)
                else:
                    tu = tu + mem.set_header_bytes + (ll + rl) * mem.set_entry_bytes
                return _AllocBound(tu, tl)
            if op_cls.op_symbol == type(node.op).__name__:
                msg = f"Cannot bound binary operator `{op_cls.op_symbol}` allocation in `{ast.unparse(node)}` on line {node.lineno}."
            else:
                msg = (
                    f"Cannot bound `{op_cls.op_symbol}` allocation `{ast.unparse(node)}` on line {node.lineno} "
                    f"with operand types `{lk or 'unknown'}` and `{rk or 'unknown'}`."
                )
            _note(ReasonCode.MEMORY_UNPROVEN, msg, node, op_cls.suggestion)
            return None

        if isinstance(node, ast.List):
            tu, tl = z3.IntVal(mem.list_header_bytes), z3.IntVal(mem.list_header_bytes)
            for e in node.elts:
                if isinstance(e, ast.Starred):
                    eb = _rec(e.value, st, pc, sid)
                    el = _iter_len_z3(e.value, st, pc, ctx, mod, sid)
                    if eb is None or el is None:
                        _note(
                            ReasonCode.MEMORY_UNPROVEN,
                            f"Cannot bound starred list unpacking `{ast.unparse(node)}` on line {node.lineno}.",
                            node,
                            "Unpack only containers with statically known lengths.",
                        )
                        return None
                    tu = tu + eb.upper + el * mem.list_slot_bytes
                    tl = tl + eb.lower + el * mem.list_slot_bytes
                else:
                    eb = _rec(e, st, pc, sid)
                    if eb is None:
                        return None
                    tu = tu + eb.upper + mem.list_slot_bytes
                    tl = tl + eb.lower + mem.list_slot_bytes
            return _AllocBound(tu, tl)

        if isinstance(node, ast.Tuple):
            if not node.elts:
                return _AllocBound(zero, zero)
            tu, tl = z3.IntVal(mem.tuple_header_bytes), z3.IntVal(mem.tuple_header_bytes)
            for e in node.elts:
                if isinstance(e, ast.Starred):
                    eb = _rec(e.value, st, pc, sid)
                    el = _iter_len_z3(e.value, st, pc, ctx, mod, sid)
                    if eb is None or el is None:
                        return None
                    tu = tu + eb.upper + el * mem.tuple_slot_bytes
                    tl = tl + eb.lower + el * mem.tuple_slot_bytes
                else:
                    eb = _rec(e, st, pc, sid)
                    if eb is None:
                        return None
                    tu = tu + eb.upper + mem.tuple_slot_bytes
                    tl = tl + eb.lower + mem.tuple_slot_bytes
            return _AllocBound(tu, tl)

        if isinstance(node, ast.Dict):
            if not node.keys:
                empty_b = z3.IntVal(mem.dict_empty_bytes)
                return _AllocBound(empty_b, empty_b)
            explicit_count = 0
            unpack_len_sum = z3.IntVal(0)
            kv_up = z3.IntVal(0)
            kv_lo = z3.IntVal(0)
            for k, v in zip(node.keys, node.values):
                if k is None:
                    vb = _rec(v, st, pc, sid)
                    vl = _expr_result_len_z3(v, st, pc, ctx, mod, sid)
                    if vb is None or vl is None:
                        _note(
                            ReasonCode.MEMORY_UNPROVEN,
                            f"Cannot bound dict unpacking `{ast.unparse(node)}` on line {node.lineno}.",
                            node,
                            "Unpack only dicts with statically known lengths.",
                        )
                        return None
                    unpack_len_sum = unpack_len_sum + vl
                    kv_up = kv_up + vb.upper
                    kv_lo = kv_lo + vb.lower
                else:
                    explicit_count += 1
                    kb = _rec(k, st, pc, sid)
                    vb = _rec(v, st, pc, sid)
                    if kb is None or vb is None:
                        return None
                    kv_up = kv_up + kb.upper + vb.upper
                    kv_lo = kv_lo + kb.lower + vb.lower
            total_count = unpack_len_sum + explicit_count
            tbl_up, _ = _dict_table_z3_bounds(total_count, mem, z3)
            hdr_lo = z3.IntVal(mem.dict_header_bytes if explicit_count > 0 else mem.dict_empty_bytes)
            return _AllocBound(tbl_up + kv_up, hdr_lo + kv_lo)

        if isinstance(node, ast.Set):
            tu, tl = z3.IntVal(mem.set_header_bytes), z3.IntVal(mem.set_header_bytes)
            for e in node.elts:
                if isinstance(e, ast.Starred):
                    eb = _rec(e.value, st, pc, sid)
                    el = _iter_len_z3(e.value, st, pc, ctx, mod, sid)
                    if eb is None or el is None:
                        return None
                    tu = tu + eb.upper + el * mem.set_entry_bytes
                    tl = tl + eb.lower
                else:
                    eb = _rec(e, st, pc, sid)
                    if eb is None:
                        return None
                    tu = tu + eb.upper + mem.set_entry_bytes
                    tl = tl + eb.lower
            return _AllocBound(tu, tl)

        if isinstance(node, ast.JoinedStr):
            str_u = _seq_alloc_unit("str", mem)
            tu, tl = z3.IntVal(str_u.up_hdr), z3.IntVal(str_u.lo_hdr)
            for part in node.values:
                if isinstance(part, ast.Constant) and isinstance(part.value, str):
                    nch = len(part.value)
                    tu, tl = tu + nch * str_u.up_item, tl + nch * str_u.lo_item
                elif isinstance(part, ast.FormattedValue):
                    vb = _rec(part.value, st, pc, sid)
                    if vb is None:
                        return None
                    tu, tl = tu + vb.upper, tl + vb.lower
                    pk = _infer_kind(part.value, st, mod, sid)
                    if pk == "str":
                        pl = _expr_result_len_z3(part.value, st, pc, ctx, mod, sid)
                        if pl is None:
                            _note(
                                ReasonCode.MEMORY_UNPROVEN,
                                f"Cannot bound interpolated string `{ast.unparse(part.value)}` in f-string on line {node.lineno}.",
                                node,
                                "Use strings with statically known lengths inside f-strings.",
                            )
                            return None
                        tu = tu + pl * str_u.up_item
                        tl = tl + pl * str_u.lo_item
                    elif isinstance(part.value, ast.Constant):
                        nch = len(str(part.value.value))
                        tu, tl = tu + nch * str_u.up_item, tl + nch * str_u.lo_item
                    else:
                        _note(
                            ReasonCode.MEMORY_UNPROVEN,
                            f"Cannot bound formatted value `{ast.unparse(part.value)}` in f-string on line {node.lineno}.",
                            node,
                            "Format only bounded strings or literal constants under `@max_memory`.",
                        )
                        return None
            return _AllocBound(tu, tl)

        if isinstance(node, ast.Subscript):
            vb = _rec(node.value, st, pc, sid)
            if vb is None:
                return None
            if isinstance(node.slice, ast.Slice):
                su, sl = zero, zero
                for p in (node.slice.lower, node.slice.upper, node.slice.step):
                    if p is not None:
                        pb = _rec(p, st, pc, sid)
                        if pb is None:
                            return None
                        su, sl = su + pb.upper, sl + pb.lower
                vlen = _expr_result_len_z3(node.value, st, pc, ctx, mod, sid)
                vk = _infer_kind(node.value, st, mod, sid, callgraph=callgraph, stubs=stubs)
                if vlen is None or vk not in _SEQ_KINDS:
                    _note(
                        ReasonCode.MEMORY_UNPROVEN,
                        f"Cannot bound slice copy `{ast.unparse(node)}` on line {node.lineno}.",
                        node,
                        "Slice only typed sequences with statically known lengths.",
                    )
                    return None
                unit = _seq_alloc_unit(vk, mem)
                return _AllocBound(
                    vb.upper + su + unit.up_hdr + vlen * unit.up_item,
                    vb.lower + sl,
                )
            sb = _rec(node.slice, st, pc, sid)
            if sb is None:
                return None
            return _AllocBound(vb.upper + sb.upper, vb.lower + sb.lower)

        if isinstance(node, ast.Call):
            return _eval_call_alloc(node, st, pc, sid)

        tu, tl = zero, zero
        for ch in ast.iter_child_nodes(node):
            cb = _rec(ch, st, pc, sid)
            if cb is None:
                return None
            tu, tl = tu + cb.upper, tl + cb.lower
        return _AllocBound(tu, tl)

    def _eval_comp_alloc(
        node: ast.ListComp | ast.SetComp | ast.DictComp,
        st: _MemState,
        pc: Any,
        sid: int,
    ) -> _AllocBound | None:
        child_sid = id(node) if id(node) in scope.scopes else sid
        inner = st.copy()
        iter_alloc_up: Any = zero
        iter_alloc_lo: Any = zero
        mult: Any = z3.IntVal(1)
        all_unfiltered = True
        leaked_walrus: set[str] = set()

        for gi, gen in enumerate(node.generators):
            if gi == 0:
                use_st = st
                use_sid = sid
                ib = _rec(gen.iter, use_st, pc, use_sid)
                cnt = _iter_len_z3(gen.iter, use_st, pc, ctx, mod, use_sid)
                inner = st.copy()
            else:
                use_st = inner
                use_sid = child_sid
                ib = _rec(gen.iter, use_st, pc, use_sid)
                cnt = _iter_len_z3(gen.iter, use_st, pc, ctx, mod, use_sid)
                leaked_walrus |= _collect_walrus_targets(gen.iter)
            if ib is None:
                return None
            if cnt is None:
                if (
                    gi > 0
                    and _is_range_node(gen.iter, mod, use_sid)
                    and len(gen.iter.args) == 1  # type: ignore[attr-defined]
                    and isinstance(gen.iter.args[0], ast.Name)  # type: ignore[attr-defined]
                    and gen.iter.args[0].id in inner.lengths  # type: ignore[attr-defined]
                ):
                    cnt = inner.lengths[gen.iter.args[0].id]
                else:
                    _note(
                        ReasonCode.MEMORY_UNPROVEN,
                        f"Cannot bound comprehension iterable `{ast.unparse(gen.iter)}` on line {node.lineno}.",
                        node,
                        "Iterate over `range(...)` or statically sized containers.",
                    )
                    return None
            iter_alloc_up = iter_alloc_up + mult * ib.upper
            if gi == 0:
                iter_alloc_lo = iter_alloc_lo + ib.lower
            mult = mult * cnt
            is_rng = _is_range_node(gen.iter, mod, use_sid)
            elem_st = (
                INT_T
                if is_rng
                else _iterable_elem_static_type(
                    gen.iter,
                    _effective_types(use_st),
                    _effective_static_types(use_st),
                    mod,
                    use_sid,
                    callgraph=callgraph,
                    stubs=stubs,
                )
            )
            _bind_target_static_types(gen.target, elem_st, inner.types, inner.static_types)
            for tname, _ in collect_target_names(gen.target):
                inner.env.pop(tname, None)
                inner.lengths.pop(tname, None)
                if is_rng and isinstance(gen.target, ast.Name):
                    inner.types[tname] = "int"
                    inner.static_types[tname] = INT_T
                    inner.lengths[tname] = cnt
            for cond in gen.ifs:
                all_unfiltered = False
                fb = _rec(cond, inner, pc, child_sid)
                leaked_walrus |= _collect_walrus_targets(cond)
                if fb is None:
                    return None
                iter_alloc_up = iter_alloc_up + mult * fb.upper

        if isinstance(node, ast.DictComp):
            kb = _rec(node.key, inner, pc, child_sid)
            vb = _rec(node.value, inner, pc, child_sid)
            leaked_walrus |= _collect_walrus_targets(node.key) | _collect_walrus_targets(node.value)
            if kb is None or vb is None:
                return None
            body_up = kb.upper + vb.upper
            body_lo = kb.lower + vb.lower
            hdr = mem.dict_header_bytes
            hdr_lo = (
                z3.If(mult <= 0, z3.IntVal(mem.dict_empty_bytes), z3.IntVal(mem.dict_header_bytes))
                if all_unfiltered
                else z3.IntVal(mem.dict_empty_bytes)
            )
            item_up = mem.dict_entry_bytes + mem.int_bytes
            item_lo = 0  # duplicate keys can collapse dict size
        elif isinstance(node, ast.SetComp):
            eb = _rec(node.elt, inner, pc, child_sid)
            leaked_walrus |= _collect_walrus_targets(node.elt)
            if eb is None:
                return None
            body_up, body_lo = eb.upper, eb.lower
            hdr = mem.set_header_bytes
            hdr_lo = z3.IntVal(hdr)
            item_up = mem.set_entry_bytes + mem.int_bytes
            item_lo = 0  # duplicates can collapse set size
        else:
            eb = _rec(node.elt, inner, pc, child_sid)
            leaked_walrus |= _collect_walrus_targets(node.elt)
            if eb is None:
                return None
            body_up, body_lo = eb.upper, eb.lower
            hdr = mem.list_header_bytes
            hdr_lo = z3.IntVal(hdr)
            item_up = mem.list_append_slot_bytes + mem.int_bytes
            item_lo = mem.list_slot_bytes

        _invalidate_mem_walrus(st, leaked_walrus)
        tu = iter_alloc_up + hdr + mult * (item_up + body_up)
        tl = iter_alloc_lo + hdr_lo + (mult * (item_lo + body_lo) if all_unfiltered else zero)
        return _AllocBound(tu, tl)

    def _eval_call_alloc(
        node: ast.Call, st: _MemState, pc: Any, sid: int
    ) -> _AllocBound | None:
        fb = _rec(node.func, st, pc, sid)
        if fb is None:
            return None
        tu, tl = fb.upper, fb.lower
        for a in node.args:
            ab = _rec(a.value if isinstance(a, ast.Starred) else a, st, pc, sid)
            if ab is None:
                return None
            tu, tl = tu + ab.upper, tl + ab.lower
        for kw in node.keywords:
            kb = _rec(kw.value, st, pc, sid)
            if kb is None:
                return None
            tu, tl = tu + kb.upper, tl + kb.lower

        if id(node) in skip_call_ids:
            return _AllocBound(tu, tl)

        ref = scope.resolve_call(node.func, sid)
        if ref.is_shadowed_builtin:
            _note(
                ReasonCode.SHADOWED_BUILTIN,
                f"Call `{ast.unparse(node)}` shadows a builtin on line {node.lineno}.",
                node,
                "Avoid shadowing builtins inside `@max_memory` functions.",
            )
            return None
        canon = ref.canonical
        short_canon = canon.removeprefix("builtins.") if canon else None

        if canon in _ZERO_ALLOC_CALLS or short_canon in _ZERO_ALLOC_CALLS:
            if any(kw.arg == "key" for kw in node.keywords):
                _note(
                    ReasonCode.MEMORY_UNPROVEN,
                    f"Callback `key=` argument in `{ast.unparse(node)}` on line {node.lineno} cannot be memory-bounded.",
                    node,
                    "Remove the callback or replace with an explicit loop.",
                )
                return None
            return _AllocBound(tu, tl)

        # Scalar-returning builtins with size caveats.
        if canon == "builtins.int":
            if any(isinstance(a, ast.Starred) for a in node.args) or any(kw.arg is None for kw in node.keywords):
                return None
            if not node.args:
                return _AllocBound(tu + mem.int_bytes, tl) if not node.keywords else None
            ak = _infer_kind(node.args[0], st, mod, sid)
            if ak in ("int", "bool", "float"):
                return _AllocBound(tu + mem.int_bytes, tl)
            _note(
                ReasonCode.MEMORY_UNPROVEN,
                f"`int(...)` conversion from `{ak or 'unknown'}` on line {node.lineno} may allocate a large arbitrary-precision integer.",
                node,
                "Restrict `int(...)` inputs to bounded scalars.",
            )
            return None
        if canon in ("builtins.float", "builtins.round"):
            return _AllocBound(tu + mem.float_bytes, tl)
        if canon == "builtins.chr":
            return _AllocBound(tu + mem.str_header_bytes + mem.str_char_bytes, tl)
        if canon == "builtins.divmod":
            return _AllocBound(tu + mem.tuple_header_bytes + 2 * (mem.tuple_slot_bytes + mem.int_bytes), tl)
        if canon in ("builtins.str", "builtins.repr"):
            pspec = lookup_primitive_cost_spec(canon)
            if pspec is None or len(node.args) > 1:
                return None
            arg0_res = resolve_primitive_arg0(pspec, node.args, node.keywords, allow_extra_kwargs=False)
            if arg0_res.status is Arg0ResolutionStatus.OMITTED_DEFAULT:
                return _AllocBound(tu + mem.str_header_bytes, tl)
            if arg0_res.status is Arg0ResolutionStatus.UNRESOLVED or arg0_res.expr is None:
                _note(
                    ReasonCode.MEMORY_UNPROVEN,
                    f"`{canon}` allocation on line {node.lineno} has unmodeled or variadic arguments.",
                    node,
                    "Pass an explicit single argument to `str()`/`repr()` under `@max_memory`.",
                )
                return None
            arg0 = arg0_res.expr
            if canon == "builtins.str" and _infer_kind(arg0, st, mod, sid) == "str":
                return _AllocBound(tu, tl)
            if isinstance(arg0, ast.Constant):
                nch = len(str(arg0.value) if canon == "builtins.str" else repr(arg0.value))
                str_u = _seq_alloc_unit("str", mem)
                add_u = str_u.up_hdr + nch * str_u.up_item
                add_l = str_u.lo_hdr + nch * str_u.lo_item
                return _AllocBound(tu + add_u, tl + add_l)
            _note(
                ReasonCode.MEMORY_UNPROVEN,
                f"`{canon}` allocation on line {node.lineno} depends on dynamic value formatting.",
                node,
                "Avoid dynamic `str()`/`repr()` formatting under `@max_memory`.",
            )
            return None
        if canon == "builtins.sum":
            if len(node.args) == 1 and not node.keywords:
                if _is_range_node(node.args[0], mod, sid) or _infer_kind(node.args[0], st, mod, sid) in ("list", "tuple", "set", "frozenset"):
                    # Only safe for scalar numeric sums; reject `sum(lists, [])`.
                    return _AllocBound(tu + mem.int_bytes, tl)
            return None

        # Builtin container constructors.
        if canon in ("builtins.list", "builtins.sorted", "builtins.tuple", "builtins.set", "builtins.frozenset", "builtins.dict"):
            if any(isinstance(a, ast.Starred) for a in node.args) or any(kw.arg is None for kw in node.keywords):
                return None
            if canon == "builtins.sorted" and any(kw.arg == "key" for kw in node.keywords):
                _note(
                    ReasonCode.MEMORY_UNPROVEN,
                    f"`sorted(..., key=...)` on line {node.lineno} has unmodeled callback allocations.",
                    node,
                    "Avoid `key=` callbacks under `@max_memory`.",
                )
                return None
            if not node.args:
                if canon == "builtins.dict":
                    hdr = mem.dict_empty_bytes if not node.keywords else mem.dict_header_bytes
                    add = hdr + len(node.keywords) * mem.dict_entry_bytes
                    return _AllocBound(tu + add, tl + add)
                if canon == "builtins.tuple":
                    return _AllocBound(tu, tl)
                if canon in ("builtins.set", "builtins.frozenset"):
                    return _AllocBound(tu + mem.set_header_bytes, tl + mem.set_header_bytes)
                return _AllocBound(tu + mem.list_header_bytes, tl + mem.list_header_bytes)
            if len(node.args) == 1:
                if isinstance(node.args[0], ast.GeneratorExp):
                    _note(
                        ReasonCode.MEMORY_UNPROVEN,
                        f"Materializing generator expression via `{canon}` on line {node.lineno} has unmodeled per-element allocations.",
                        node,
                        "Use a list/set/dict comprehension directly so element allocations are tracked.",
                    )
                    return None
                cnt = _iter_len_z3(node.args[0], st, pc, ctx, mod, sid)
                if cnt is None:
                    _note(
                        ReasonCode.MEMORY_UNPROVEN,
                        f"Cannot bound `{canon}({ast.unparse(node.args[0])})` allocation on line {node.lineno}.",
                        node,
                        "Pass a statically sized iterable.",
                    )
                    return None
                extra_elem = mem.int_bytes if _is_range_node(node.args[0], mod, sid) else 0
                if canon == "builtins.list":
                    add_u = mem.list_header_bytes + cnt * (mem.list_slot_bytes + extra_elem)
                    return _AllocBound(tu + add_u, tl + add_u)
                if canon == "builtins.sorted":
                    # Output list plus Timsort temporary run-merge buffer (<= n/2 pointers).
                    out_b = mem.list_header_bytes + cnt * (mem.list_slot_bytes + extra_elem)
                    tmp_b = ((cnt + 1) / 2) * mem.list_slot_bytes
                    return _AllocBound(tu + out_b + tmp_b, tl + out_b)
                if canon == "builtins.tuple":
                    add_u = mem.tuple_header_bytes + cnt * (mem.tuple_slot_bytes + extra_elem)
                    return _AllocBound(tu + add_u, tl + add_u)
                if canon in ("builtins.set", "builtins.frozenset"):
                    add_u = mem.set_header_bytes + cnt * (mem.set_entry_bytes + extra_elem)
                    return _AllocBound(tu + add_u, tl + mem.set_header_bytes)
                add_u, _ = _dict_table_z3_bounds(cnt + len(node.keywords), mem, z3)
                if node.keywords:
                    _, add_l = _dict_table_z3_bounds(z3.IntVal(len(node.keywords)), mem, z3)
                else:
                    add_l = mem.dict_empty_bytes
                return _AllocBound(tu + add_u, tl + add_l)
            return None

        if canon in ("builtins.bytes", "builtins.bytearray"):
            hdr = mem.bytes_header_bytes if canon == "builtins.bytes" else _BYTEARRAY_HEADER_BYTES
            if not node.args and not node.keywords:
                return _AllocBound(tu + hdr, tl + hdr)
            if len(node.args) == 1 and not isinstance(node.args[0], ast.Starred):
                ak = _infer_kind(node.args[0], st, mod, sid)
                if ak == "int":
                    nv = _encode_int_z3(node.args[0], st.env, ctx, pc)
                    if nv is None:
                        return None
                    add = z3.IntVal(hdr) + _nonneg(nv)
                    return _AllocBound(tu + add, tl + add)
                cnt = _iter_len_z3(node.args[0], st, pc, ctx, mod, sid)
                if cnt is not None:
                    mult = 4 if ak == "str" else 1
                    return _AllocBound(tu + hdr + cnt * mult, tl + hdr + cnt)
            _note(
                ReasonCode.MEMORY_UNPROVEN,
                f"Cannot bound `{ast.unparse(node)}` allocation on line {node.lineno}.",
                node,
                "Pass a statically bounded integer length or sequence.",
            )
            return None

        # Container & string methods (both bound `x.m(...)` and unbound `list.m(x, ...)`).
        if isinstance(node.func, ast.Attribute):
            attr = node.func.attr
            unbound = is_unbound_container_call(node, mod, sid)
            recv = (node.args[0] if node.args else None) if unbound else node.func.value
            margs = node.args[1:] if unbound else node.args
            rkind = _infer_kind(recv, st, mod, sid, callgraph=callgraph, stubs=stubs) if recv is not None else None
            if rkind is None and unbound:
                if isinstance(node.func.value, ast.Name):
                    rkind = node.func.value.id
                elif isinstance(node.func.value, ast.Attribute):
                    rkind = node.func.value.attr

            if attr in ("append", "insert") and (rkind in ("list", "bytearray") or short_canon in ("list.append", "list.insert")):
                slot = 1 if rkind == "bytearray" else mem.list_append_slot_bytes
                elem = 0 if rkind == "bytearray" else mem.int_bytes
                rn = recv.id if isinstance(recv, ast.Name) else None
                is_fresh = rn is not None and rn in st.fresh_containers
                lo_add = 1 if rkind == "bytearray" else (mem.list_slot_bytes if is_fresh else 0)
                return _AllocBound(tu + slot + elem + mem.list_append_overhead_bytes, tl + lo_add)
            if attr == "extend" and (rkind in ("list", "bytearray") or short_canon == "list.extend"):
                if len(margs) == 1:
                    cnt = _iter_len_z3(margs[0], st, pc, ctx, mod, sid)
                    if cnt is not None:
                        slot = 1 if rkind == "bytearray" else mem.list_append_slot_bytes
                        rn = recv.id if isinstance(recv, ast.Name) else None
                        is_fresh = rn is not None and rn in st.fresh_containers
                        lo_item = 1 if rkind == "bytearray" else (mem.list_slot_bytes if is_fresh else 0)
                        return _AllocBound(tu + cnt * slot + mem.list_append_overhead_bytes, tl + cnt * lo_item)
                return None
            if attr == "sort" and (rkind == "list" or short_canon == "list.sort"):
                if any(kw.arg == "key" for kw in node.keywords) or recv is None:
                    return None
                rlen = _expr_result_len_z3(recv, st, pc, ctx, mod, sid)
                if rlen is None:
                    return None
                return _AllocBound(tu + ((rlen + 1) / 2) * mem.list_slot_bytes, tl)
            if attr == "add" and (rkind == "set" or short_canon == "set.add"):
                return _AllocBound(tu + mem.set_entry_bytes + mem.int_bytes, tl)
            if attr == "setdefault" and (rkind == "dict" or short_canon == "dict.setdefault"):
                return _AllocBound(tu + mem.dict_entry_bytes + mem.int_bytes, tl)
            if attr == "update" and (rkind in ("dict", "set") or short_canon in ("dict.update", "set.update")):
                if any(isinstance(a, ast.Starred) for a in margs) or any(kw.arg is None for kw in node.keywords):
                    return None
                is_dict_u = rkind == "dict" or short_canon == "dict.update"
                if (is_dict_u and len(margs) > 1) or (not is_dict_u and node.keywords):
                    return None
                entry_b = mem.dict_entry_bytes if is_dict_u else mem.set_entry_bytes
                cnt = z3.IntVal(len(node.keywords))
                for arg in margs:
                    al = _iter_len_z3(arg, st, pc, ctx, mod, sid)
                    if al is None:
                        return None
                    cnt = cnt + al
                return _AllocBound(tu + cnt * entry_b, tl)
            if attr == "symmetric_difference_update" and (rkind == "set" or short_canon == "set.symmetric_difference_update"):
                if len(margs) == 1:
                    al = _iter_len_z3(margs[0], st, pc, ctx, mod, sid)
                    if al is not None:
                        return _AllocBound(tu + al * mem.set_entry_bytes, tl)
                return None
            if attr == "copy" and recv is not None and not margs and not node.keywords:
                rlen = _expr_result_len_z3(recv, st, pc, ctx, mod, sid)
                if rlen is None:
                    _note(
                        ReasonCode.MEMORY_UNPROVEN,
                        f"Cannot bound `{ast.unparse(node)}` copy length on line {node.lineno}.",
                        node,
                        "Copy only containers with statically known lengths.",
                    )
                    return None
                if rkind == "dict" or short_canon == "dict.copy":
                    base_up, base_lo = _dict_table_z3_bounds(rlen, mem, z3)
                    if _is_compact_dict_expr(recv, st, mod, sid):
                        return _AllocBound(tu + base_up, tl + base_lo)
                    retained = z3.Int(ctx.fresh_name(_DICT_RETAINED_CAP_NAME))
                    ctx.axioms.append(retained >= 0)
                    up_add = z3.If(rlen <= 0, z3.IntVal(mem.dict_empty_bytes), base_up + retained)
                    return _AllocBound(tu + up_add, tl + base_lo)
                if rkind == "set" or short_canon == "set.copy":
                    add_u = mem.set_header_bytes + rlen * mem.set_entry_bytes
                    return _AllocBound(tu + add_u, tl + mem.set_header_bytes)
                if rkind == "list" or short_canon == "list.copy":
                    add = mem.list_header_bytes + rlen * mem.list_slot_bytes
                    return _AllocBound(tu + add, tl + add)
                if rkind == "bytearray":
                    add = _BYTEARRAY_HEADER_BYTES + rlen
                    return _AllocBound(tu + add, tl + add)
                return None
            if short_canon in ("str.strip", "str.lstrip", "str.rstrip") and recv is not None:
                rlen = _expr_result_len_z3(recv, st, pc, ctx, mod, sid)
                if rlen is None:
                    return None
                return _AllocBound(tu + mem.str_header_bytes + rlen * mem.str_char_bytes, tl)
            if short_canon == "str.lower" and recv is not None:
                rlen = _expr_result_len_z3(recv, st, pc, ctx, mod, sid)
                if rlen is None:
                    return None
                return _AllocBound(tu + mem.str_header_bytes + 2 * rlen * mem.str_char_bytes, tl)
            if short_canon == "str.upper" and recv is not None:
                rlen = _expr_result_len_z3(recv, st, pc, ctx, mod, sid)
                if rlen is None:
                    return None
                return _AllocBound(tu + mem.str_header_bytes + 3 * rlen * mem.str_char_bytes, tl)
            if short_canon == "str.encode" and recv is not None:
                rlen = _expr_result_len_z3(recv, st, pc, ctx, mod, sid)
                if rlen is None:
                    return None
                return _AllocBound(tu + mem.bytes_header_bytes + 4 * rlen, tl + mem.bytes_header_bytes + rlen)
            if short_canon == "str.split" and recv is not None:
                rlen = _expr_result_len_z3(recv, st, pc, ctx, mod, sid)
                if rlen is None:
                    return None
                max_parts = rlen + 1
                add_u = (
                    mem.list_header_bytes
                    + max_parts * (mem.list_slot_bytes + mem.str_header_bytes)
                    + rlen * mem.str_char_bytes
                )
                return _AllocBound(tu + add_u, tl + mem.list_header_bytes)
            if short_canon == "str.replace" and recv is not None and len(margs) >= 2:
                rlen = _expr_result_len_z3(recv, st, pc, ctx, mod, sid)
                new_len = _expr_result_len_z3(margs[1], st, pc, ctx, mod, sid)
                if rlen is None or new_len is None:
                    return None
                # Worst case: replacing empty string inserts `new` at every gap (rlen + 1 times).
                worst_chars = rlen + (rlen + 1) * new_len
                return _AllocBound(tu + mem.str_header_bytes + worst_chars * mem.str_char_bytes, tl)
            if short_canon in ("str.join", "str.format"):
                _note(
                    ReasonCode.MEMORY_UNPROVEN,
                    f"`{canon}` on line {node.lineno} has data-dependent output size across nested elements.",
                    node,
                    "Replace with an explicit bounded allocation or annotate a helper.",
                )
                return None

        # Workspace callee (heap + stack allocation accounting).
        callee_key: str | None = None
        if ref.local_func_node_id is not None:
            lfn = mod.functions_by_id.get(ref.local_func_node_id)
            if lfn is not None:
                callee_key = callgraph.key_for_function(lfn)
        elif canon is not None:
            ck = callgraph.canonical_to_key.get(canon, canon)
            if ck in callgraph.functions:
                callee_key = ck

        if callee_key is not None and callee_key in callgraph.functions:
            callee_fn, callee_mod = callgraph.functions[callee_key]
            mspecs = callee_fn.get_guarantees(GuaranteeKind.MAX_MEMORY)
            if mspecs:
                bound, b_err = bind_call_args_smt(
                    node, callee_fn, callee_mod, mod, sid, st.env, ctx, pc
                )
                if bound is None:
                    _note(
                        ReasonCode.MEMORY_UNPROVEN,
                        f"Could not bind arguments to `{callee_fn.qualname}` on line {node.lineno}: {b_err}.",
                        node,
                        "Pass SMT-encodable non-variadic arguments.",
                    )
                    return None
                req_err = verify_callee_requires_at_site(
                    callee_fn=callee_fn,
                    callee_mod=callee_mod,
                    bound=bound,
                    call_node=node,
                    call_pc=pc,
                    ctx=ctx,
                    caller_fn=fn,
                    timeout_ms=timeout_ms,
                )
                if req_err is not None:
                    hints.append(req_err)
                    return None
                lim_vals: list[Any] = []
                prev_c, prev_m, prev_f = ctx.caller, ctx.module, ctx.filename
                ctx.caller, ctx.module, ctx.filename = callee_fn, callee_mod, callee_fn.filename
                try:
                    for ms in mspecs:
                        lv, _ = _encode_memory_limit(callee_fn, ms, bound, ctx, pc)
                        if lv is not None:
                            lim_vals.append(_nonneg(lv))
                finally:
                    ctx.caller, ctx.module, ctx.filename = prev_c, prev_m, prev_f
                if not lim_vals:
                    return None
                best_lim = lim_vals[0]
                for lv in lim_vals[1:]:
                    best_lim = _z3_min(best_lim, lv)
                return _AllocBound(tu + best_lim, tl)

            if callee_fn.is_private and callee_mod.filename == mod.filename and callee_mod.scope is not None:
                if callee_key in active:
                    _note(
                        ReasonCode.MEMORY_UNPROVEN,
                        f"Recursive helper call `{callee_fn.qualname}` on line {node.lineno} lacks `@max_memory`.",
                        node,
                        f"Annotate `{callee_fn.qualname}` with `@max_memory(...)`.",
                    )
                    return None
                bound, b_err = bind_call_args_smt(
                    node, callee_fn, callee_mod, mod, sid, st.env, ctx, pc
                )
                if bound is None:
                    _note(
                        ReasonCode.MEMORY_UNPROVEN,
                        f"Could not bind arguments to helper `{callee_fn.qualname}` on line {node.lineno}: {b_err}.",
                        node,
                        f"Annotate `{callee_fn.qualname}` with `@max_memory(...)` or pass SMT-encodable arguments.",
                    )
                    return None
                req_err = verify_callee_requires_at_site(
                    callee_fn=callee_fn,
                    callee_mod=callee_mod,
                    bound=bound,
                    call_node=node,
                    call_pc=pc,
                    ctx=ctx,
                    caller_fn=fn,
                    timeout_ms=timeout_ms,
                )
                if req_err is not None:
                    hints.append(req_err)
                    return None
                callee_cfg = lookup_cfg(callee_fn, callee_mod, cfgs, memory_model=mem)
                if unsupported_cfg_hints(callee_cfg):
                    hints.extend(unsupported_cfg_hints(callee_cfg))
                    return None
                prev_c, prev_m, prev_f = ctx.caller, ctx.module, ctx.filename
                ctx.caller, ctx.module, ctx.filename = callee_fn, callee_mod, callee_fn.filename
                try:
                    sub_b = _compute_function_total_alloc(
                        fn=callee_fn,
                        mod=callee_mod,
                        cfg=callee_cfg,
                        cfgs=cfgs,
                        fn_key=callee_key,
                        param_syms=bound,
                        pre=pc,
                        ctx=ctx,
                        callgraph=callgraph,
                        stubs=stubs,
                        timeout_ms=timeout_ms,
                        bmc_depth=min(bmc_depth, 8),
                        mem=mem,
                        hints=hints,
                        active=active | {callee_key},
                    )
                finally:
                    ctx.caller, ctx.module, ctx.filename = prev_c, prev_m, prev_f
                if sub_b is None:
                    return None
                return _AllocBound(tu + sub_b.upper, tl + sub_b.lower)

            _note(
                ReasonCode.MISSING_CALLEE_SPEC,
                f"Callee `{callee_fn.qualname}` called on line {node.lineno} lacks `@max_memory`.",
                node,
                f"Annotate `{callee_fn.qualname}` with `@max_memory(bytes=...)`.",
            )
            return None

        # External stub lookup.
        stub = stubs.lookup(canon) if canon is not None else None
        if stub is not None:
            mspecs = stub.get(GuaranteeKind.MAX_MEMORY)
            if mspecs:
                bound, _ = bind_call_args_smt(
                    node, stub.function, mod, mod, sid, st.env, ctx, pc
                )
                if bound is not None:
                    vals = []
                    for ms in mspecs:
                        lv, _ = _encode_memory_limit(stub.function, ms, bound, ctx, pc)
                        if lv is not None:
                            vals.append(_nonneg(lv))
                    if vals:
                        best = vals[0]
                        for lv in vals[1:]:
                            best = _z3_min(best, lv)
                        return _AllocBound(tu + best, tl)
            _note(
                ReasonCode.MISSING_CALLEE_SPEC,
                f"Stub `{stub.canonical_name}` called on line {node.lineno} lacks `@max_memory`.",
                node,
                f"Add `@max_memory(bytes=...)` to `{stub.canonical_name}` in its `.guarantees.pyi` stub.",
            )
            return None

        if ref.kind == "builtin" and canon and normalize_exc_name(canon) in BUILTIN_EXCEPTION_NAMES:
            return _AllocBound(tu + mem.base_frame_bytes, tl)

        _note(
            ReasonCode.DYNAMIC_CALL if canon is None else ReasonCode.MISSING_CALLEE_SPEC,
            f"Unresolved or unstubbed call `{ast.unparse(node)}` on line {node.lineno} has unbounded memory usage.",
            node,
            "Annotate the callee or provide a `.guarantees.pyi` stub with `@max_memory`.",
        )
        return None

    return _rec(expr)


# ---------------------------------------------------------------------------
# Arbitrary-precision integer and exponential doubling growth detector
# ---------------------------------------------------------------------------


def _is_small_mod_wrapped(expr: ast.expr) -> bool:
    if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Mod):
        mc = const_int(expr.right)
        return mc is not None and 0 < abs(mc) <= _MAX_SAFE_MODULUS
    return False


def _is_shrinking_div(expr: ast.expr) -> bool:
    if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.FloorDiv):
        dc = const_int(expr.right)
        return dc is not None and abs(dc) >= 2
    if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.RShift):
        sc = const_int(expr.right)
        return sc is not None and sc >= 1
    return False


def _const_range_count(loop: ast.stmt, mod: ParsedModule, scope_id: int) -> int | None:
    if not isinstance(loop, ast.For) or not _is_range_node(loop.iter, mod, scope_id):
        return None
    assert isinstance(loop.iter, ast.Call)
    rargs = loop.iter.args
    if len(rargs) == 1:
        hi = const_int(rargs[0])
        return max(0, hi) if hi is not None else None
    if len(rargs) == 2:
        lo = const_int(rargs[0])
        hi = const_int(rargs[1])
        return max(0, hi - lo) if (lo is not None and hi is not None) else None
    if len(rargs) == 3:
        lo = const_int(rargs[0])
        hi = const_int(rargs[1])
        st = const_int(rargs[2])
        if lo is not None and hi is not None and st is not None and st != 0:
            return len(range(lo, hi, st))
    return None


class _LoopEdge(NamedTuple):
    """Directed data-flow edge inside a loop body with enclosing inner-loop multiplicity."""

    src: str
    kind: str
    step_bits: int | None
    node: ast.AST
    mult: int | None


def _bigint_hint(fn: ParsedFunction, node: ast.AST, detail: str, mem: MemoryModel) -> Hint:
    loc = SourceLocation.from_node(fn.filename, node)
    return Hint(
        code=ReasonCode.BIGINT_GROWTH_UNBOUNDED,
        message=f"{detail} at line {loc.line} may grow arbitrary-precision `int` beyond {mem.int_bytes}B.",
        location=loc,
        suggestion="Apply a small constant modular bound (e.g. `% M`) or tightly cap exponents/iterations.",
    )


def _find_unbounded_bigint_growth(
    *,
    fn: ParsedFunction,
    mod: ParsedModule,
    stmts: Sequence[ast.stmt],
    state: _MemState,
    path_cond: Any,
    ctx: EncodeContext,
    timeout_ms: int,
    mem: MemoryModel,
) -> Hint | None:
    """Detect unbounded arbitrary-precision ``int`` growth in loops and standalone expressions."""
    z3 = require_z3()
    fn_sid = id(fn.node)

    param_names = {a.arg for a in fn.iter_arg_nodes()}
    init_types = _effective_types(state)

    def _mem_state_for_types(
        cur_types: Mapping[str, str], assigned_vars: AbstractSet[str]
    ) -> _MemState:
        return _MemState(
            env={k: v for k, v in state.env.items() if k not in assigned_vars},
            lengths=state.lengths,
            types=dict(cur_types),
            compact_dicts=state.compact_dicts,
            fresh_containers=state.fresh_containers,
            static_types={k: v for k, v in state.static_types.items() if k not in assigned_vars},
        )

    def _is_float_expr(
        e: ast.expr, cur_types: Mapping[str, str], assigned_vars: AbstractSet[str]
    ) -> bool:
        return _infer_kind(e, _mem_state_for_types(cur_types, assigned_vars), mod, fn_sid) == "float"

    def _is_non_int_param(base: ast.expr, assigned_vars: AbstractSet[str]) -> bool:
        return (
            isinstance(base, ast.Name)
            and base.id in param_names
            and base.id not in assigned_vars
            and state.types.get(base.id) not in ("int", "bool")
        )

    def _z3_int_le(
        expr: ast.expr, max_val: int, pc: Any, mutated_names: AbstractSet[str]
    ) -> bool:
        if load_names(expr) & mutated_names:
            return False
        ev = _encode_int_z3(expr, state.env, ctx, pc)
        if ev is None:
            return False
        s = make_solver(min(timeout_ms, 1_000))
        for ax in ctx.axioms:
            s.add(ax)
        s.add(pc, ev > max_val)
        v, _, _ = safe_solver_check(s, z3)
        return v == z3.unsat

    def _z3_abs_lt(
        expr: ast.expr, limit: int, pc: Any, mutated_names: AbstractSet[str]
    ) -> bool:
        if load_names(expr) & mutated_names:
            return False
        bv = _encode_int_z3(expr, state.env, ctx, pc)
        if bv is None:
            return False
        s = make_solver(min(timeout_ms, 1_000))
        for ax in ctx.axioms:
            s.add(ax)
        s.add(pc, z3.Or(bv >= limit, bv <= -limit))
        v, _, _ = safe_solver_check(s, z3)
        return v == z3.unsat

    def _pow_is_bounded(
        base: ast.expr,
        exp: ast.expr,
        pc: Any,
        const_init_bits: Mapping[str, int | None],
        const_init_vals: Mapping[str, int | None],
        assigned_vars: AbstractSet[str],
    ) -> bool:
        bv = _const_expr_val(base, const_init_vals)
        if bv in (-1, 0, 1):
            return True
        ec = _const_expr_val(exp, const_init_vals)
        if ec is not None and ec <= 1:
            return True
        if bv is not None:
            abs_bv = abs(bv)
            max_exp = int(60 / math.log2(abs_bv))
            while max_exp > 1 and (abs_bv ** max_exp) >= _MAX_EXACT_CONST_VAL:
                max_exp -= 1
            return (ec is not None and ec <= max_exp) or _z3_int_le(exp, max_exp, pc, assigned_vars)
        bb = _const_expr_bits(base, const_init_bits, const_init_vals=const_init_vals)
        if bb is not None:
            max_exp = 60 // max(bb, 1)
            return (ec is not None and ec <= max_exp) or _z3_int_le(exp, max_exp, pc, assigned_vars)
        if ec is not None and ec >= 2:
            max_base_bits = 60 // ec
            return max_base_bits >= 1 and _z3_abs_lt(base, 1 << max_base_bits, pc, assigned_vars)
        return False

    def _lshift_is_bounded(
        base: ast.expr,
        shift: ast.expr,
        pc: Any,
        const_init_bits: Mapping[str, int | None],
        const_init_vals: Mapping[str, int | None],
        assigned_vars: AbstractSet[str],
    ) -> bool:
        if _const_expr_val(base, const_init_vals) == 0:
            return True
        sc = _const_expr_val(shift, const_init_vals)
        if sc is not None and sc <= 0:
            return True
        bb = _const_expr_bits(base, const_init_bits, const_init_vals=const_init_vals)
        if bb is not None:
            max_shift = 60 - bb
            if max_shift < 0:
                return False
            return (sc is not None and sc <= max_shift) or _z3_int_le(shift, max_shift, pc, assigned_vars)
        if sc is not None and 0 < sc < 60:
            return _z3_abs_lt(base, 1 << (60 - sc), pc, assigned_vars)
        return False

    def _check_non_loop_expr(
        expr: ast.AST,
        pc: Any,
        const_init_bits: Mapping[str, int | None],
        const_init_vals: Mapping[str, int | None],
        cur_types: Mapping[str, str],
        assigned_vars: AbstractSet[str],
    ) -> Hint | None:
        if isinstance(expr, ast.Lambda):
            return None
        if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Pow):
            if (
                not _is_float_expr(expr.left, cur_types, assigned_vars)
                and not _is_float_expr(expr.right, cur_types, assigned_vars)
                and not _is_non_int_param(expr.left, assigned_vars)
            ):
                if not _pow_is_bounded(
                    expr.left, expr.right, pc, const_init_bits, const_init_vals, assigned_vars
                ):
                    return _bigint_hint(fn, expr, f"Exponentiation `{ast.unparse(expr)}`", mem)
        elif isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.LShift):
            if not _is_non_int_param(expr.left, assigned_vars):
                if not _lshift_is_bounded(
                    expr.left, expr.right, pc, const_init_bits, const_init_vals, assigned_vars
                ):
                    return _bigint_hint(fn, expr, f"Left shift `{ast.unparse(expr)}`", mem)
        elif isinstance(expr, ast.Call) and mod.scope is not None and fn_sid in mod.scope.scopes:
            ref = mod.scope.resolve_call(expr.func, fn_sid)
            if not ref.is_shadowed_builtin and ref.canonical == "builtins.pow":
                if len(expr.args) == 3:
                    mc = _const_expr_val(expr.args[2], const_init_vals)
                    if mc is not None and 0 < abs(mc) <= _MAX_SAFE_MODULUS:
                        return None
                    return _bigint_hint(fn, expr, f"Modular `pow` with unbounded modulus `{ast.unparse(expr)}`", mem)
                if (
                    len(expr.args) >= 2
                    and not _is_float_expr(expr.args[0], cur_types, assigned_vars)
                    and not _is_float_expr(expr.args[1], cur_types, assigned_vars)
                    and not _is_non_int_param(expr.args[0], assigned_vars)
                ):
                    if not _pow_is_bounded(
                        expr.args[0], expr.args[1], pc, const_init_bits, const_init_vals, assigned_vars
                    ):
                        return _bigint_hint(fn, expr, f"Call `{ast.unparse(expr)}`", mem)
        for ch in ast.iter_child_nodes(expr):
            hit = _check_non_loop_expr(
                ch, pc, const_init_bits, const_init_vals, cur_types, assigned_vars
            )
            if hit is not None:
                return hit
        return None

    def _collected_assigned_names(seq: Sequence[ast.stmt]) -> set[str]:
        out: set[str] = set()
        for sub in iter_body_nodes(seq):
            if isinstance(sub, ast.Assign):
                for tgt in sub.targets:
                    out.update(nm for nm, _ in collect_target_names(tgt))
            elif isinstance(sub, ast.AnnAssign) and sub.value is not None:
                out.update(nm for nm, _ in collect_target_names(sub.target))
            elif isinstance(sub, ast.AugAssign):
                out.update(nm for nm, _ in collect_target_names(sub.target))
            elif isinstance(sub, (ast.For, ast.AsyncFor)):
                out.update(nm for nm, _ in collect_target_names(sub.target))
            elif isinstance(sub, (ast.With, ast.AsyncWith)):
                for item in sub.items:
                    if item.optional_vars is not None:
                        out.update(nm for nm, _ in collect_target_names(item.optional_vars))
            elif isinstance(sub, ast.Match):
                for case in sub.cases:
                    out.update(nm for nm, _ in collect_pattern_names(case.pattern))
            elif isinstance(sub, ast.NamedExpr):
                out.add(sub.target.id)
            elif isinstance(sub, ast.Delete):
                for tgt in sub.targets:
                    out.update(nm for nm, _ in collect_target_names(tgt))
        return out

    def _compute_loop_types(
        loop: ast.While | ast.For | ast.AsyncFor,
        entry_types: Mapping[str, str],
        entry_assigned: AbstractSet[str],
    ) -> tuple[dict[str, str], set[str]]:
        assign_pairs: list[tuple[str, ast.expr]] = []
        invalidated: set[str] = set()
        if isinstance(loop, (ast.For, ast.AsyncFor)):
            invalidated.update(nm for nm, _ in collect_target_names(loop.target))
        hdr = loop.test if isinstance(loop, ast.While) else loop.iter
        invalidated.update(sub.target.id for sub in ast.walk(hdr) if isinstance(sub, ast.NamedExpr))
        for sub in iter_body_nodes(loop.body):
            if isinstance(sub, ast.AugAssign):
                if isinstance(sub.target, ast.Name):
                    synth = ast.BinOp(
                        left=ast.Name(id=sub.target.id, ctx=ast.Load()), op=sub.op, right=sub.value
                    )
                    assign_pairs.append((sub.target.id, synth))
                else:
                    invalidated.update(nm for nm, _ in collect_target_names(sub.target))
            elif isinstance(sub, ast.Assign):
                for tgt in sub.targets:
                    if isinstance(tgt, ast.Name):
                        assign_pairs.append((tgt.id, sub.value))
                    elif (
                        isinstance(tgt, (ast.Tuple, ast.List))
                        and isinstance(sub.value, (ast.Tuple, ast.List))
                        and len(tgt.elts) == len(sub.value.elts)
                    ):
                        for te, ve in zip(tgt.elts, sub.value.elts):
                            if isinstance(te, ast.Name):
                                assign_pairs.append((te.id, ve))
                            else:
                                invalidated.update(nm for nm, _ in collect_target_names(te))
                    else:
                        invalidated.update(nm for nm, _ in collect_target_names(tgt))
            elif isinstance(sub, ast.AnnAssign) and sub.value is not None:
                if isinstance(sub.target, ast.Name):
                    assign_pairs.append((sub.target.id, sub.value))
                else:
                    invalidated.update(nm for nm, _ in collect_target_names(sub.target))
            elif isinstance(sub, (ast.For, ast.AsyncFor)):
                invalidated.update(nm for nm, _ in collect_target_names(sub.target))
            elif isinstance(sub, (ast.With, ast.AsyncWith)):
                for item in sub.items:
                    if item.optional_vars is not None:
                        invalidated.update(nm for nm, _ in collect_target_names(item.optional_vars))
            elif isinstance(sub, ast.Match):
                for case in sub.cases:
                    invalidated.update(nm for nm, _ in collect_pattern_names(case.pattern))
            elif isinstance(sub, ast.ExceptHandler) and sub.name:
                invalidated.add(sub.name)
            elif isinstance(sub, ast.NamedExpr):
                assign_pairs.append((sub.target.id, sub.value))
            elif isinstance(sub, ast.Delete):
                for tgt in sub.targets:
                    invalidated.update(nm for nm, _ in collect_target_names(tgt))
        loop_types = dict(entry_types)
        loop_asgn = set(entry_assigned)
        for nm in invalidated:
            loop_types.pop(nm, None)
            loop_asgn.add(nm)
        changed = True
        while changed:
            changed = False
            loop_state = _mem_state_for_types(loop_types, loop_asgn)
            for tname, val in assign_pairs:
                if tname not in loop_types:
                    continue
                vk = _infer_kind(val, loop_state, mod, fn_sid)
                if vk != loop_types[tname]:
                    loop_types.pop(tname, None)
                    loop_asgn.add(tname)
                    changed = True
        return (loop_types, loop_asgn)

    def _check_loop_cycle(
        loop: ast.While | ast.For | ast.AsyncFor,
        const_init_bits: Mapping[str, int | None],
        loop_types: Mapping[str, str],
        loop_asgn: AbstractSet[str],
    ) -> tuple[Hint | None, dict[str, int], dict[str, int]]:
        const_iters = _const_range_count(loop, mod, fn_sid)
        if const_iters == 0:
            return (None, {}, {})

        # Directed edges: dst -> list of _LoopEdge(src, kind, step_bits, node, mult),
        # where kind in {"add", "mul", "square"}.
        edges: dict[str, list[_LoopEdge]] = {}
        assign_exprs: dict[str, list[ast.expr]] = {}
        loop_assigned_names = _collected_assigned_names([loop])
        loop_state = _mem_state_for_types(loop_types, loop_asgn)
        loop_var_bits: dict[str, int] = {}
        if (
            isinstance(loop, ast.For)
            and const_iters is not None
            and isinstance(loop.target, ast.Name)
            and _is_range_node(loop.iter, mod, fn_sid)
        ):
            assert isinstance(loop.iter, ast.Call)
            rargs = loop.iter.args
            range_bounds: list[int] = []
            if len(rargs) == 1:
                hi = const_int(rargs[0])
                if hi is not None and hi > 0:
                    range_bounds = [0, hi - 1]
            elif len(rargs) == 2:
                lo = const_int(rargs[0])
                hi = const_int(rargs[1])
                if lo is not None and hi is not None and hi > lo:
                    range_bounds = [lo, hi - 1]
            elif len(rargs) == 3:
                lo = const_int(rargs[0])
                hi = const_int(rargs[1])
                st = const_int(rargs[2])
                if lo is not None and hi is not None and st is not None and st != 0:
                    rng = range(lo, hi, st)
                    if len(rng) > 0:
                        range_bounds = [rng[0], rng[-1]]
            if range_bounds:
                loop_var_bits[loop.target.id] = max(abs(v).bit_length() for v in range_bounds)

        def _combine_bits(a: int | None, b: int | None) -> int | None:
            if a is None or b is None:
                return None
            return max(a, b)

        def _combine_additive(
            a: tuple[bool, int | None], b: tuple[bool, int | None]
        ) -> tuple[bool, int | None]:
            return (a[0] or b[0], _combine_bits(a[1], b[1]))

        def _expr_additive_bits(
            expr: ast.expr, cyclic_nodes: AbstractSet[str]
        ) -> tuple[bool, int | None]:
            if _is_small_mod_wrapped(expr) or _is_shrinking_div(expr):
                return (False, 0)
            names = load_names(expr)
            if not (names & cyclic_nodes):
                cb = _const_expr_bits(expr)
                if cb == 0:
                    return (False, 0)
                if cb is not None:
                    return (True, cb)
                if isinstance(expr, ast.Name):
                    if expr.id in loop_var_bits:
                        b = loop_var_bits[expr.id]
                        return (b > 0, b)
                    if expr.id in const_init_bits and expr.id not in loop_assigned_names:
                        b = const_init_bits[expr.id]
                        return (b is None or b > 0, b)
                return (True, None)
            if isinstance(expr, ast.Name):
                return (False, 0)
            if isinstance(expr, ast.UnaryOp):
                if isinstance(expr.op, ast.Invert):
                    _, b = _expr_additive_bits(expr.operand, cyclic_nodes)
                    return (True, None if b is None else max(1, b))
                if isinstance(expr.op, (ast.UAdd, ast.USub)):
                    return _expr_additive_bits(expr.operand, cyclic_nodes)
                return (True, None)
            if isinstance(expr, ast.BinOp):
                if isinstance(expr.op, (ast.Add, ast.Sub)):
                    return _combine_additive(
                        _expr_additive_bits(expr.left, cyclic_nodes),
                        _expr_additive_bits(expr.right, cyclic_nodes),
                    )
                if isinstance(expr.op, ast.Mult):
                    lc = const_int(expr.left)
                    rc = const_int(expr.right)
                    if lc == 0 or rc == 0:
                        return (False, 0)
                    l_cyc = bool(load_names(expr.left) & cyclic_nodes)
                    r_cyc = bool(load_names(expr.right) & cyclic_nodes)
                    if lc is not None and r_cyc:
                        has_a, b = _expr_additive_bits(expr.right, cyclic_nodes)
                        if has_a:
                            return (True, None if b is None else b + abs(lc).bit_length())
                        return (False, 0)
                    if rc is not None and l_cyc:
                        has_a, b = _expr_additive_bits(expr.left, cyclic_nodes)
                        if has_a:
                            return (True, None if b is None else b + abs(rc).bit_length())
                        return (False, 0)
                    if l_cyc and r_cyc:
                        return _combine_additive(
                            _expr_additive_bits(expr.left, cyclic_nodes),
                            _expr_additive_bits(expr.right, cyclic_nodes),
                        )
                    return (True, None)
                if isinstance(expr.op, ast.LShift):
                    sc = const_int(expr.right)
                    if sc is not None and sc >= 0 and (load_names(expr.left) & cyclic_nodes):
                        has_a, b = _expr_additive_bits(expr.left, cyclic_nodes)
                        if has_a:
                            return (True, None if b is None else b + sc)
                        return (False, 0)
                    return (True, None)
                if isinstance(expr.op, ast.Pow):
                    if (load_names(expr.left) & cyclic_nodes) and not (
                        load_names(expr.right) & cyclic_nodes
                    ):
                        ec = const_int(expr.right)
                        if ec == 0:
                            return (True, 1)
                        if ec is not None and ec >= 1:
                            return _expr_additive_bits(expr.left, cyclic_nodes)
                    return (True, None)
                return (True, None)
            if isinstance(expr, ast.Call) and mod.scope is not None and fn_sid in mod.scope.scopes:
                ref = mod.scope.resolve_call(expr.func, fn_sid)
                if not ref.is_shadowed_builtin and ref.canonical == "builtins.pow":
                    if len(expr.args) == 3:
                        mc = const_int(expr.args[2])
                        if mc is not None and 0 < abs(mc) <= _MAX_SAFE_MODULUS:
                            return (False, 0)
                        return (True, None)
                    if (
                        len(expr.args) >= 2
                        and (load_names(expr.args[0]) & cyclic_nodes)
                        and not (load_names(expr.args[1]) & cyclic_nodes)
                    ):
                        ec = const_int(expr.args[1])
                        if ec == 0:
                            return (True, 1)
                        if ec is not None and ec >= 1:
                            return _expr_additive_bits(expr.args[0], cyclic_nodes)
                return (True, None)
            if isinstance(expr, ast.IfExp):
                return _combine_additive(
                    _expr_additive_bits(expr.body, cyclic_nodes),
                    _expr_additive_bits(expr.orelse, cyclic_nodes),
                )
            if isinstance(expr, ast.NamedExpr):
                return _expr_additive_bits(expr.value, cyclic_nodes)
            return (True, None)

        def _collect_deps(
            expr: ast.expr, mult_ctx: bool = False, mult_bits: int | None = 0
        ) -> list[tuple[str, str, int | None]]:
            if _is_small_mod_wrapped(expr) or _is_shrinking_div(expr):
                return []
            if isinstance(expr, ast.Name):
                return [(expr.id, "mul" if mult_ctx else "add", mult_bits if mult_ctx else None)]
            if isinstance(expr, ast.UnaryOp) and isinstance(expr.op, (ast.UAdd, ast.USub, ast.Invert)):
                return _collect_deps(expr.operand, mult_ctx, mult_bits)
            if isinstance(expr, ast.BinOp):
                if isinstance(expr.op, (ast.Add, ast.Sub)):
                    return _collect_deps(expr.left, mult_ctx, mult_bits) + _collect_deps(
                        expr.right, mult_ctx, mult_bits
                    )
                if isinstance(expr.op, ast.Mult):
                    lc = const_int(expr.left)
                    rc = const_int(expr.right)
                    if lc in (-1, 0, 1):
                        return [] if lc == 0 else _collect_deps(expr.right, mult_ctx, mult_bits)
                    if rc in (-1, 0, 1):
                        return [] if rc == 0 else _collect_deps(expr.left, mult_ctx, mult_bits)
                    if lc is not None:
                        step = abs(lc).bit_length()
                        next_bits = (mult_bits + step) if mult_bits is not None else None
                        return _collect_deps(expr.right, True, next_bits)
                    if rc is not None:
                        step = abs(rc).bit_length()
                        next_bits = (mult_bits + step) if mult_bits is not None else None
                        return _collect_deps(expr.left, True, next_bits)
                    # Multiplying two variable expressions (e.g. `x * x`, `x * y`) -> super-exponential if cyclic!
                    ln = load_names(expr.left)
                    rn = load_names(expr.right)
                    res: list[tuple[str, str, int | None]] = []
                    for nm in ln:
                        if nm in rn:
                            res.append((nm, "square", 2))
                        else:
                            res.append((nm, "mul", None))
                    for nm in rn - ln:
                        res.append((nm, "mul", None))
                    return res
                if isinstance(expr.op, ast.LShift):
                    sc = const_int(expr.right)
                    if sc == 0:
                        return _collect_deps(expr.left, mult_ctx, mult_bits)
                    if sc is not None and sc > 0:
                        next_bits = (mult_bits + sc) if mult_bits is not None else None
                        return _collect_deps(expr.left, True, next_bits)
                    return [(nm, "square", None) for nm in load_names(expr)]
                if isinstance(expr.op, ast.Pow):
                    ec = const_int(expr.right)
                    if ec in (0, 1):
                        return [] if ec == 0 else _collect_deps(expr.left, mult_ctx, mult_bits)
                    if ec is not None and ec >= 2:
                        return [(nm, "square", ec) for nm in load_names(expr.left)]
                    return [(nm, "square", None) for nm in load_names(expr)]
            if isinstance(expr, ast.Call) and mod.scope is not None and fn_sid in mod.scope.scopes:
                ref = mod.scope.resolve_call(expr.func, fn_sid)
                if not ref.is_shadowed_builtin and ref.canonical == "builtins.pow":
                    if len(expr.args) == 3:
                        mc = const_int(expr.args[2])
                        if mc is not None and 0 < abs(mc) <= _MAX_SAFE_MODULUS:
                            return []
                    if len(expr.args) >= 2:
                        ec = const_int(expr.args[1])
                        if ec in (0, 1):
                            return [] if ec == 0 else _collect_deps(expr.args[0], mult_ctx, mult_bits)
                        if ec is not None and ec >= 2:
                            return [(nm, "square", ec) for nm in load_names(expr.args[0])]
                        return [
                            (nm, "square", None)
                            for nm in load_names(expr.args[0]) | load_names(expr.args[1])
                        ]
            if isinstance(expr, ast.IfExp):
                return _collect_deps(expr.body, mult_ctx, mult_bits) + _collect_deps(
                    expr.orelse, mult_ctx, mult_bits
                )
            if isinstance(expr, ast.NamedExpr):
                return _collect_deps(expr.value, mult_ctx, mult_bits)
            return []

        def _record_assign(tname: str, val: ast.expr, node: ast.AST, mult: int | None) -> None:
            tk = loop_types.get(tname) or _infer_kind(val, loop_state, mod, fn_sid)
            if tk == "float":
                return
            if tk in _SEQ_KINDS:
                # Sequence doubling (`s += s`, `s = s + s`, `s *= 2`) handled by `_prepare_loop_mem_state` too,
                # and checking here ensures no silent pass on dead-alloc paths.
                return
            assign_exprs.setdefault(tname, []).append(val)
            deps = _collect_deps(val)
            if not deps:
                return
            counts: dict[str, int] = {}
            max_kind: dict[str, str] = {}
            max_bits: dict[str, int | None] = {}
            rank = {"add": 0, "mul": 1, "square": 2}
            for src, dk, sb in deps:
                counts[src] = counts.get(src, 0) + 1
                if src not in max_kind or rank[dk] > rank[max_kind[src]]:
                    max_kind[src] = dk
                    max_bits[src] = sb
                elif rank[dk] == rank[max_kind[src]]:
                    max_bits[src] = _combine_bits(max_bits[src], sb)
            for src, cnt in counts.items():
                dk = max_kind[src]
                sb = max_bits[src]
                if cnt >= 2 and dk == "add":
                    dk = "mul"  # e.g. `x = y + y` or `x += x` doubles!
                    sb = (cnt - 1).bit_length()
                edges.setdefault(tname, []).append(_LoopEdge(src, dk, sb, node, mult))

        def _scan_expr_walrus(expr: ast.AST, mult: int | None) -> None:
            if isinstance(expr, ast.Lambda):
                for default in expr.args.defaults:
                    _scan_expr_walrus(default, mult)
                for default in expr.args.kw_defaults:
                    if default is not None:
                        _scan_expr_walrus(default, mult)
                return
            if isinstance(expr, ast.NamedExpr):
                _record_assign(expr.target.id, expr.value, expr, mult)
            for child in ast.iter_child_nodes(expr):
                _scan_expr_walrus(child, mult)

        def _scan_body(stmts_seq: Sequence[ast.stmt], mult: int | None) -> None:
            for st in stmts_seq:
                if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    continue
                if isinstance(st, (ast.While, ast.For, ast.AsyncFor)):
                    hdr = st.test if isinstance(st, ast.While) else st.iter
                    _scan_expr_walrus(hdr, mult)
                    inner_c = _const_range_count(st, mod, fn_sid)
                    if inner_c != 0:
                        next_mult = (
                            mult * inner_c
                            if (mult is not None and inner_c is not None)
                            else None
                        )
                        _scan_body(st.body, next_mult)
                    _scan_body(st.orelse, mult)
                elif isinstance(st, ast.If):
                    _scan_expr_walrus(st.test, mult)
                    _scan_body(st.body, mult)
                    _scan_body(st.orelse, mult)
                elif isinstance(st, (ast.With, ast.AsyncWith)):
                    for item in st.items:
                        _scan_expr_walrus(item.context_expr, mult)
                        if item.optional_vars is not None:
                            _scan_expr_walrus(item.optional_vars, mult)
                    _scan_body(st.body, mult)
                elif isinstance(st, (ast.Try, ast.TryStar)):
                    _scan_body(st.body, mult)
                    for handler in st.handlers:
                        if handler.type is not None:
                            _scan_expr_walrus(handler.type, mult)
                        _scan_body(handler.body, mult)
                    _scan_body(st.orelse, mult)
                    _scan_body(st.finalbody, mult)
                elif isinstance(st, ast.Match):
                    _scan_expr_walrus(st.subject, mult)
                    for case in st.cases:
                        if case.guard is not None:
                            _scan_expr_walrus(case.guard, mult)
                        _scan_body(case.body, mult)
                elif isinstance(st, ast.AugAssign):
                    _scan_expr_walrus(st.value, mult)
                    if isinstance(st.target, ast.Name):
                        synth = ast.BinOp(
                            left=ast.Name(id=st.target.id, ctx=ast.Load()),
                            op=st.op,
                            right=st.value,
                        )
                        _record_assign(st.target.id, synth, st, mult)
                    else:
                        _scan_expr_walrus(st.target, mult)
                elif isinstance(st, ast.Assign):
                    _scan_expr_walrus(st.value, mult)
                    for tgt in st.targets:
                        _scan_expr_walrus(tgt, mult)
                        if isinstance(tgt, ast.Name):
                            _record_assign(tgt.id, st.value, st, mult)
                        elif (
                            isinstance(tgt, (ast.Tuple, ast.List))
                            and isinstance(st.value, (ast.Tuple, ast.List))
                            and len(tgt.elts) == len(st.value.elts)
                        ):
                            for te, ve in zip(tgt.elts, st.value.elts):
                                if isinstance(te, ast.Name):
                                    _record_assign(te.id, ve, st, mult)
                elif isinstance(st, ast.AnnAssign):
                    if st.value is not None:
                        _scan_expr_walrus(st.value, mult)
                        if isinstance(st.target, ast.Name):
                            _record_assign(st.target.id, st.value, st, mult)
                        else:
                            _scan_expr_walrus(st.target, mult)
                elif isinstance(
                    st, (ast.Expr, ast.Return, ast.Assert, ast.Raise, ast.Delete)
                ):
                    for child in ast.iter_child_nodes(st):
                        _scan_expr_walrus(child, mult)

        _scan_body(loop.body, 1)

        # Find every node participating in a directed cycle (`dst <- src`).
        def _can_reach(start: str, goal: str) -> bool:
            seen: set[str] = set()
            stack = [e.src for e in edges.get(start, ())]
            while stack:
                cur_n = stack.pop()
                if cur_n == goal:
                    return True
                if cur_n in seen:
                    continue
                seen.add(cur_n)
                stack.extend(e.src for e in edges.get(cur_n, ()))
            return False

        def _square_bounded(
            init_b: int | None,
            step_b: int | None,
            *,
            iters: int | None,
            has_additive: bool = False,
        ) -> bool:
            if iters is None or init_b is None or step_b is None:
                return False
            if init_b == 0 and not has_additive:
                return True
            if iters > 6 or step_b > 60:
                return False
            return init_b * (step_b ** iters) <= 60

        def _mul_bounded(init_b: int | None, step_b: int | None) -> bool:
            if const_iters is None or init_b is None or step_b is None:
                return False
            return init_b + const_iters * step_b <= 60

        pre_last_bits: dict[str, int] = {}
        post_loop_bits: dict[str, int] = {}
        cyclic_nodes = {v for v in edges if _can_reach(v, v)}
        for dst in sorted(cyclic_nodes):
            init_bits = const_init_bits.get(dst)
            add_res: tuple[bool, int | None] = (False, 0)
            for aexpr in assign_exprs.get(dst, ()):
                add_res = _combine_additive(add_res, _expr_additive_bits(aexpr, cyclic_nodes))
            has_add, add_bits = add_res
            if init_bits is None or add_bits is None:
                eff_init: int | None = None
            else:
                eff_init = max(init_bits, add_bits)
                if has_add and eff_init == 0:
                    eff_init = 1
            cyc_preds: list[_LoopEdge] = [
                e for e in edges.get(dst, ()) if e.src in cyclic_nodes and _can_reach(e.src, dst)
            ]
            square_preds: list[_LoopEdge] = [e for e in cyc_preds if e.kind == "square"]
            mul_preds: list[_LoopEdge] = [e for e in cyc_preds if e.kind == "mul"]
            for edge in square_preds:
                sq_iters = (
                    const_iters * edge.mult
                    if (const_iters is not None and edge.mult is not None)
                    else None
                )
                if not _square_bounded(
                    eff_init, edge.step_bits, iters=sq_iters, has_additive=has_add
                ):
                    return (
                        _bigint_hint(
                            fn,
                            edge.node,
                            f"Super-exponential integer squaring/power inside loop (`{ast.unparse(edge.node)}`)",
                            mem,
                        ),
                        {},
                        {},
                    )
            if square_preds and (len(square_preds) > 1 or mul_preds) and (eff_init != 0 or has_add):
                first_sq_nd = square_preds[0].node
                return (
                    _bigint_hint(
                        fn,
                        first_sq_nd,
                        f"Compounded integer squaring/growth inside loop (`{ast.unparse(first_sq_nd)}`)",
                        mem,
                    ),
                    {},
                    {},
                )
            if (
                square_preds
                and not mul_preds
                and len(square_preds) == 1
                and len(cyc_preds) == 1
                and len(assign_exprs.get(dst, ())) == 1
                and const_iters is not None
                and const_iters >= 1
                and init_bits is not None
                and add_bits is not None
            ):
                sq_edge = square_preds[0]
                sq_sb = sq_edge.step_bits
                sq_mult = sq_edge.mult
                sq_expr = assign_exprs[dst][0]
                is_simple_pow = (
                    sq_sb is not None
                    and sq_mult is not None
                    and isinstance(sq_expr, ast.BinOp)
                    and isinstance(sq_expr.op, ast.Pow)
                    and const_int(sq_expr.right) == sq_sb
                    and (
                        (isinstance(sq_expr.left, ast.Name) and sq_expr.left.id == dst)
                        or (
                            isinstance(sq_expr.left, ast.BinOp)
                            and isinstance(sq_expr.left.op, (ast.Add, ast.Sub))
                            and (
                                (isinstance(sq_expr.left.left, ast.Name) and sq_expr.left.left.id == dst)
                                != (isinstance(sq_expr.left.right, ast.Name) and sq_expr.left.right.id == dst)
                            )
                        )
                    )
                )
                if is_simple_pow and sq_sb is not None and sq_mult is not None:
                    sq_iters = const_iters * sq_mult
                    if not has_add and init_bits == 0:
                        pre_last_bits[dst] = 0
                        post_loop_bits[dst] = 0
                    elif sq_iters <= 6:
                        pre_iters = (const_iters - 1) * sq_mult
                        cur_b = init_bits
                        for _ in range(pre_iters):
                            if has_add and add_bits > 0:
                                cur_b = add_bits if cur_b == 0 else max(cur_b, add_bits) + 1
                            cur_b = 0 if cur_b == 0 else cur_b * sq_sb
                        pre_b = cur_b
                        for _ in range(sq_mult):
                            if has_add and add_bits > 0:
                                cur_b = add_bits if cur_b == 0 else max(cur_b, add_bits) + 1
                            cur_b = 0 if cur_b == 0 else cur_b * sq_sb
                        post_b = cur_b
                        if pre_b <= 60 and post_b <= 60:
                            pre_last_bits[dst] = pre_b
                            post_loop_bits[dst] = post_b
            if mul_preds:
                unknown_mul = next(
                    (e.node for e in mul_preds if e.step_bits is None or e.mult is None),
                    None,
                )
                if unknown_mul is not None:
                    return (
                        _bigint_hint(
                            fn,
                            unknown_mul,
                            f"Multiplicative/doubling integer growth inside loop (`{ast.unparse(unknown_mul)}`)",
                            mem,
                        ),
                        {},
                        {},
                    )
                total_mul_bits = sum(
                    e.step_bits * e.mult
                    for e in mul_preds
                    if e.step_bits is not None and e.mult is not None
                )
                if not _mul_bounded(eff_init, total_mul_bits):
                    first_mul_nd = mul_preds[0].node
                    return (
                        _bigint_hint(
                            fn,
                            first_mul_nd,
                            f"Multiplicative/doubling integer growth inside loop (`{ast.unparse(first_mul_nd)}`)",
                            mem,
                        ),
                        {},
                        {},
                    )
                if const_iters is not None and const_iters >= 1 and eff_init is not None:
                    pre_last_bits[dst] = eff_init + (const_iters - 1) * total_mul_bits
                    post_loop_bits[dst] = eff_init + const_iters * total_mul_bits
            # Multiple distinct cyclic additive predecessors (e.g. Fibonacci `a, b = b, a + b`) grow exponentially!
            distinct_add_srcs = {e.src for e in cyc_preds}
            if len(distinct_add_srcs) >= 2:
                known_inits = [const_init_bits.get(v) for v in cyclic_nodes]
                all_known = all(b is not None for b in known_inits)
                if const_iters is None or any(e.mult is None for e in cyc_preds):
                    eff_add_iters: int | None = None
                else:
                    stmt_mults: dict[int, int] = {}
                    for e in cyc_preds:
                        assert e.mult is not None
                        nid = id(e.node)
                        prev = stmt_mults.get(nid)
                        if prev is None or e.mult > prev:
                            stmt_mults[nid] = e.mult
                    eff_add_iters = const_iters * sum(stmt_mults.values())
                if not (
                    eff_add_iters is not None
                    and all_known
                    and max((b for b in known_inits if b is not None), default=0) + eff_add_iters <= 60
                ):
                    first_nd = cyc_preds[0].node
                    return (
                        _bigint_hint(
                            fn,
                            first_nd,
                            f"Exponential multi-variable recurrence inside loop (`{ast.unparse(first_nd)}`)",
                            mem,
                        ),
                        {},
                        {},
                    )
        return (None, pre_last_bits, post_loop_bits)

    def _merge_bits(
        dst: dict[str, int | None], a: Mapping[str, int | None], b: Mapping[str, int | None]
    ) -> None:
        keys = set(a) | set(b)
        dst.clear()
        for k in keys:
            av = a.get(k)
            bv = b.get(k)
            if av is not None and av == bv:
                dst[k] = av
            else:
                dst[k] = None

    def _merge_types(
        dst: dict[str, str], a: Mapping[str, str], b: Mapping[str, str]
    ) -> None:
        common = {k: av for k, av in a.items() if b.get(k) == av}
        dst.clear()
        dst.update(common)

    def _invalidate_walrus(
        expr: ast.AST,
        const_init_bits: dict[str, int | None],
        const_init_vals: dict[str, int | None],
        cur_types: dict[str, str],
        assigned_vars: set[str],
    ) -> None:
        for sub in ast.walk(expr):
            if isinstance(sub, ast.NamedExpr):
                nm = sub.target.id
                const_init_bits[nm] = None
                const_init_vals[nm] = None
                cur_types.pop(nm, None)
                assigned_vars.add(nm)

    def _walk_stmts(
        seq: Sequence[ast.stmt],
        pc: Any,
        const_init_bits: dict[str, int | None],
        const_init_vals: dict[str, int | None],
        cur_types: dict[str, str],
        assigned_vars: set[str],
    ) -> Hint | None:
        for stmt in seq:
            if isinstance(stmt, ast.If):
                hit = _check_non_loop_expr(
                    stmt.test, pc, const_init_bits, const_init_vals, cur_types, assigned_vars
                )
                if hit is not None:
                    return hit
                _invalidate_walrus(
                    stmt.test, const_init_bits, const_init_vals, cur_types, assigned_vars
                )
                cur_env = _mem_state_for_types(cur_types, assigned_vars).env
                unsup_b = len(ctx.unsupported)
                tsv = encode_expr(stmt.test, cur_env, ctx, pc, record_checks=False)
                ok = tsv is not None and len(ctx.unsupported) == unsup_b
                del ctx.unsupported[unsup_b:]
                cb = truthy_bool(tsv) if (ok and tsv is not None) else None
                if cb is not None:
                    t_pc = conjoin(pc, cb)
                    f_pc = conjoin(pc, z3.Not(cb))
                    t_sat = _is_sat_under(ctx.axioms, t_pc, timeout_ms)
                    f_sat = _is_sat_under(ctx.axioms, f_pc, timeout_ms)
                    t_bits = dict(const_init_bits)
                    f_bits = dict(const_init_bits)
                    t_vals = dict(const_init_vals)
                    f_vals = dict(const_init_vals)
                    t_types = dict(cur_types)
                    f_types = dict(cur_types)
                    t_asgn = set(assigned_vars)
                    f_asgn = set(assigned_vars)
                    if t_sat:
                        hit = _walk_stmts(stmt.body, t_pc, t_bits, t_vals, t_types, t_asgn)
                        if hit is not None:
                            return hit
                    if f_sat:
                        hit = _walk_stmts(stmt.orelse, f_pc, f_bits, f_vals, f_types, f_asgn)
                        if hit is not None:
                            return hit
                    if t_sat and f_sat:
                        _merge_bits(const_init_bits, t_bits, f_bits)
                        _merge_bits(const_init_vals, t_vals, f_vals)
                        _merge_types(cur_types, t_types, f_types)
                        assigned_vars |= t_asgn | f_asgn
                    elif t_sat:
                        const_init_bits.clear()
                        const_init_bits.update(t_bits)
                        const_init_vals.clear()
                        const_init_vals.update(t_vals)
                        cur_types.clear()
                        cur_types.update(t_types)
                        assigned_vars |= t_asgn
                    elif f_sat:
                        const_init_bits.clear()
                        const_init_bits.update(f_bits)
                        const_init_vals.clear()
                        const_init_vals.update(f_vals)
                        cur_types.clear()
                        cur_types.update(f_types)
                        assigned_vars |= f_asgn
                else:
                    t_bits = dict(const_init_bits)
                    f_bits = dict(const_init_bits)
                    t_vals = dict(const_init_vals)
                    f_vals = dict(const_init_vals)
                    t_types = dict(cur_types)
                    f_types = dict(cur_types)
                    t_asgn = set(assigned_vars)
                    f_asgn = set(assigned_vars)
                    hit = _walk_stmts(stmt.body, pc, t_bits, t_vals, t_types, t_asgn) or _walk_stmts(
                        stmt.orelse, pc, f_bits, f_vals, f_types, f_asgn
                    )
                    if hit is not None:
                        return hit
                    _merge_bits(const_init_bits, t_bits, f_bits)
                    _merge_bits(const_init_vals, t_vals, f_vals)
                    _merge_types(cur_types, t_types, f_types)
                    assigned_vars |= t_asgn | f_asgn
            elif isinstance(stmt, (ast.While, ast.For, ast.AsyncFor)):
                hdr_expr = stmt.test if isinstance(stmt, ast.While) else stmt.iter
                hit = _check_non_loop_expr(
                    hdr_expr, pc, const_init_bits, const_init_vals, cur_types, assigned_vars
                )
                if hit is not None:
                    return hit
                loop_types, loop_asgn = _compute_loop_types(stmt, cur_types, assigned_vars)
                hit, pre_last_bits, post_loop_bits = _check_loop_cycle(
                    stmt, const_init_bits, loop_types, loop_asgn
                )
                if hit is not None:
                    return hit
                assigned = _collected_assigned_names([stmt])
                for nm in assigned:
                    const_init_bits[nm] = None
                    const_init_vals[nm] = None
                inner_asgn = assigned_vars | assigned
                body_bits = dict(const_init_bits)
                for nm, bmax in pre_last_bits.items():
                    body_bits[nm] = bmax
                else_bits = dict(const_init_bits)
                body_vals = dict(const_init_vals)
                else_vals = dict(const_init_vals)
                hit = _walk_stmts(
                    stmt.body, pc, body_bits, body_vals, dict(loop_types), set(inner_asgn)
                ) or _walk_stmts(
                    stmt.orelse, pc, else_bits, else_vals, dict(loop_types), set(inner_asgn)
                )
                if hit is not None:
                    return hit
                for nm in assigned:
                    const_init_bits[nm] = post_loop_bits.get(nm)
                    const_init_vals[nm] = None
                    cur_types.pop(nm, None)
                assigned_vars |= assigned
            elif isinstance(stmt, (ast.With, ast.AsyncWith)):
                for item in stmt.items:
                    hit = _check_non_loop_expr(
                        item.context_expr,
                        pc,
                        const_init_bits,
                        const_init_vals,
                        cur_types,
                        assigned_vars,
                    )
                    if hit is not None:
                        return hit
                    _invalidate_walrus(
                        item.context_expr, const_init_bits, const_init_vals, cur_types, assigned_vars
                    )
                    if item.optional_vars is not None:
                        for nm, _ in collect_target_names(item.optional_vars):
                            const_init_bits[nm] = None
                            const_init_vals[nm] = None
                            cur_types.pop(nm, None)
                            assigned_vars.add(nm)
                hit = _walk_stmts(
                    stmt.body, pc, const_init_bits, const_init_vals, cur_types, assigned_vars
                )
                if hit is not None:
                    return hit
            elif isinstance(stmt, (ast.Try, ast.TryStar)):
                assigned = _collected_assigned_names([stmt])
                body_bits = dict(const_init_bits)
                body_vals = dict(const_init_vals)
                body_types = dict(cur_types)
                body_asgn = set(assigned_vars)
                hit = _walk_stmts(stmt.body, pc, body_bits, body_vals, body_types, body_asgn)
                if hit is not None:
                    return hit
                for h in stmt.handlers:
                    h_bits = dict(const_init_bits)
                    h_vals = dict(const_init_vals)
                    h_types = {k: v for k, v in cur_types.items() if k not in assigned}
                    h_asgn = set(assigned_vars) | assigned
                    if h.name:
                        h_bits[h.name] = None
                        h_vals[h.name] = None
                        h_types.pop(h.name, None)
                        h_asgn.add(h.name)
                    hit = _walk_stmts(h.body, pc, h_bits, h_vals, h_types, h_asgn)
                    if hit is not None:
                        return hit
                fin_bits = {**const_init_bits, **dict.fromkeys(assigned, None)}
                fin_vals = {**const_init_vals, **dict.fromkeys(assigned, None)}
                fin_types = {k: v for k, v in cur_types.items() if k not in assigned}
                hit = _walk_stmts(
                    stmt.orelse,
                    pc,
                    dict(body_bits),
                    dict(body_vals),
                    dict(body_types),
                    set(body_asgn),
                ) or _walk_stmts(
                    stmt.finalbody, pc, fin_bits, fin_vals, fin_types, assigned_vars | assigned
                )
                if hit is not None:
                    return hit
                for nm in assigned:
                    const_init_bits[nm] = None
                    const_init_vals[nm] = None
                    cur_types.pop(nm, None)
                assigned_vars |= assigned
            elif isinstance(stmt, ast.Match):
                hit = _check_non_loop_expr(
                    stmt.subject, pc, const_init_bits, const_init_vals, cur_types, assigned_vars
                )
                if hit is not None:
                    return hit
                _invalidate_walrus(
                    stmt.subject, const_init_bits, const_init_vals, cur_types, assigned_vars
                )
                assigned = _collected_assigned_names([stmt])
                for case in stmt.cases:
                    c_bits = dict(const_init_bits)
                    c_vals = dict(const_init_vals)
                    c_types = dict(cur_types)
                    c_asgn = set(assigned_vars)
                    for nm, _ in collect_pattern_names(case.pattern):
                        c_bits[nm] = None
                        c_vals[nm] = None
                        c_types.pop(nm, None)
                        c_asgn.add(nm)
                    if case.guard is not None:
                        hit = _check_non_loop_expr(
                            case.guard, pc, c_bits, c_vals, c_types, c_asgn
                        )
                        if hit is not None:
                            return hit
                        _invalidate_walrus(case.guard, c_bits, c_vals, c_types, c_asgn)
                    hit = _walk_stmts(case.body, pc, c_bits, c_vals, c_types, c_asgn)
                    if hit is not None:
                        return hit
                for nm in assigned:
                    const_init_bits[nm] = None
                    const_init_vals[nm] = None
                    cur_types.pop(nm, None)
                assigned_vars |= assigned
            elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            elif isinstance(stmt, (ast.Return, ast.Raise)):
                for ch in ast.iter_child_nodes(stmt):
                    hit = _check_non_loop_expr(
                        ch, pc, const_init_bits, const_init_vals, cur_types, assigned_vars
                    )
                    if hit is not None:
                        return hit
                return None
            elif isinstance(stmt, ast.Assign):
                hit = _check_non_loop_expr(
                    stmt.value, pc, const_init_bits, const_init_vals, cur_types, assigned_vars
                )
                if hit is not None:
                    return hit
                _invalidate_walrus(
                    stmt.value, const_init_bits, const_init_vals, cur_types, assigned_vars
                )
                snap_bits = dict(const_init_bits)
                snap_vals = dict(const_init_vals)
                snap_state = _mem_state_for_types(cur_types, assigned_vars)
                for tgt in stmt.targets:
                    if isinstance(tgt, ast.Name):
                        const_init_bits[tgt.id] = _const_expr_bits(
                            stmt.value, snap_bits, const_init_vals=snap_vals
                        )
                        const_init_vals[tgt.id] = _const_expr_val(stmt.value, snap_vals)
                        vk = _infer_kind(stmt.value, snap_state, mod, fn_sid)
                        if vk is not None:
                            cur_types[tgt.id] = vk
                        else:
                            cur_types.pop(tgt.id, None)
                        assigned_vars.add(tgt.id)
                    elif (
                        isinstance(tgt, (ast.Tuple, ast.List))
                        and isinstance(stmt.value, (ast.Tuple, ast.List))
                        and len(tgt.elts) == len(stmt.value.elts)
                    ):
                        for te, ve in zip(tgt.elts, stmt.value.elts):
                            if isinstance(te, ast.Name):
                                const_init_bits[te.id] = _const_expr_bits(
                                    ve, snap_bits, const_init_vals=snap_vals
                                )
                                const_init_vals[te.id] = _const_expr_val(ve, snap_vals)
                                vk = _infer_kind(ve, snap_state, mod, fn_sid)
                                if vk is not None:
                                    cur_types[te.id] = vk
                                else:
                                    cur_types.pop(te.id, None)
                                assigned_vars.add(te.id)
                            else:
                                for nm, _ in collect_target_names(te):
                                    const_init_bits[nm] = None
                                    const_init_vals[nm] = None
                                    cur_types.pop(nm, None)
                                    assigned_vars.add(nm)
                    else:
                        for nm, _ in collect_target_names(tgt):
                            const_init_bits[nm] = None
                            const_init_vals[nm] = None
                            cur_types.pop(nm, None)
                            assigned_vars.add(nm)
            elif isinstance(stmt, ast.AnnAssign):
                if stmt.value is not None:
                    hit = _check_non_loop_expr(
                        stmt.value, pc, const_init_bits, const_init_vals, cur_types, assigned_vars
                    )
                    if hit is not None:
                        return hit
                    _invalidate_walrus(
                        stmt.value, const_init_bits, const_init_vals, cur_types, assigned_vars
                    )
                    if isinstance(stmt.target, ast.Name):
                        const_init_bits[stmt.target.id] = _const_expr_bits(
                            stmt.value, const_init_bits, const_init_vals=const_init_vals
                        )
                        const_init_vals[stmt.target.id] = _const_expr_val(stmt.value, const_init_vals)
                        vk = _infer_kind(
                            stmt.value,
                            _mem_state_for_types(cur_types, assigned_vars),
                            mod,
                            fn_sid,
                        )
                        if vk is not None:
                            cur_types[stmt.target.id] = vk
                        else:
                            cur_types.pop(stmt.target.id, None)
                        assigned_vars.add(stmt.target.id)
                    else:
                        for nm, _ in collect_target_names(stmt.target):
                            const_init_bits[nm] = None
                            const_init_vals[nm] = None
                            cur_types.pop(nm, None)
                            assigned_vars.add(nm)
            elif isinstance(stmt, ast.AugAssign):
                synth = ast.BinOp(left=stmt.target, op=stmt.op, right=stmt.value)
                ast.copy_location(synth, stmt)
                hit = _check_non_loop_expr(
                    synth, pc, const_init_bits, const_init_vals, cur_types, assigned_vars
                )
                if hit is not None:
                    return hit
                _invalidate_walrus(
                    stmt.value, const_init_bits, const_init_vals, cur_types, assigned_vars
                )
                if isinstance(stmt.target, ast.Name):
                    new_k = _infer_kind(
                        synth, _mem_state_for_types(cur_types, assigned_vars), mod, fn_sid
                    )
                    if isinstance(stmt.op, ast.LShift):
                        prev_b = const_init_bits.get(stmt.target.id)
                        sc = _const_expr_val(stmt.value, const_init_vals)
                        if prev_b is not None and sc is not None and sc >= 0 and prev_b + sc <= 60:
                            const_init_bits[stmt.target.id] = prev_b + sc
                            const_init_vals[stmt.target.id] = None
                            if new_k is not None:
                                cur_types[stmt.target.id] = new_k
                            else:
                                cur_types.pop(stmt.target.id, None)
                            assigned_vars.add(stmt.target.id)
                            continue
                    const_init_bits[stmt.target.id] = None
                    const_init_vals[stmt.target.id] = None
                    if new_k is not None:
                        cur_types[stmt.target.id] = new_k
                    else:
                        cur_types.pop(stmt.target.id, None)
                    assigned_vars.add(stmt.target.id)
                else:
                    for nm, _ in collect_target_names(stmt.target):
                        const_init_bits[nm] = None
                        const_init_vals[nm] = None
                        cur_types.pop(nm, None)
                        assigned_vars.add(nm)
            elif isinstance(stmt, ast.Delete):
                for tgt in stmt.targets:
                    for nm, _ in collect_target_names(tgt):
                        const_init_bits[nm] = None
                        const_init_vals[nm] = None
                        cur_types.pop(nm, None)
                        assigned_vars.add(nm)
            else:
                for ch in ast.iter_child_nodes(stmt):
                    hit = _check_non_loop_expr(
                        ch, pc, const_init_bits, const_init_vals, cur_types, assigned_vars
                    )
                    if hit is not None:
                        return hit
                _invalidate_walrus(
                    stmt, const_init_bits, const_init_vals, cur_types, assigned_vars
                )
        return None

    return _walk_stmts(stmts, path_cond, {}, {}, dict(init_types), set())


def _const_expr_val(
    expr: ast.expr, const_init_vals: Mapping[str, int | None] | None = None
) -> int | None:
    """Return exact integer value when ``|val| < (1 << 60)``, else ``None``."""
    if isinstance(expr, ast.Name):
        return const_init_vals.get(expr.id) if const_init_vals is not None else None
    c = const_int(expr)
    if c is not None:
        return c if abs(c) < _MAX_EXACT_CONST_VAL else None
    if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.LShift):
        lv = _const_expr_val(expr.left, const_init_vals)
        rv = _const_expr_val(expr.right, const_init_vals)
        if lv is not None and rv is not None and rv >= 0:
            if lv == 0:
                return 0
            if abs(lv).bit_length() + rv <= 60:
                val = lv << rv
                return val if abs(val) < _MAX_EXACT_CONST_VAL else None
    elif isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Pow):
        lv = _const_expr_val(expr.left, const_init_vals)
        rv = _const_expr_val(expr.right, const_init_vals)
        if lv is not None and rv is not None and rv >= 0:
            if lv in (-1, 0, 1):
                return lv ** rv
            if rv == 0:
                return 1
            if rv <= 60 and (abs(lv).bit_length() - 1) * rv < 60:
                val = lv ** rv
                return val if abs(val) < _MAX_EXACT_CONST_VAL else None
    return None


def _const_expr_bits(
    expr: ast.expr,
    const_init_bits: Mapping[str, int | None] | None = None,
    *,
    const_init_vals: Mapping[str, int | None] | None = None,
) -> int | None:
    """Return bit-length upper bound of a constant integer, arithmetic, shift, or power expression."""
    if isinstance(expr, ast.Name):
        return const_init_bits.get(expr.id) if const_init_bits is not None else None
    c = const_int(expr)
    if c is not None:
        return abs(c).bit_length()
    if isinstance(expr, ast.UnaryOp):
        inner = _const_expr_bits(expr.operand, const_init_bits, const_init_vals=const_init_vals)
        if inner is None:
            return None
        if isinstance(expr.op, (ast.UAdd, ast.USub)):
            return inner
        if isinstance(expr.op, ast.Invert):
            return inner + 1
        return None
    if isinstance(expr, ast.BinOp):
        if isinstance(expr.op, (ast.Add, ast.Sub)):
            lb = _const_expr_bits(expr.left, const_init_bits, const_init_vals=const_init_vals)
            rb = _const_expr_bits(expr.right, const_init_bits, const_init_vals=const_init_vals)
            if lb is not None and rb is not None:
                if lb == 0 and rb == 0:
                    return 0
                if lb == 0 or rb == 0:
                    return max(lb, rb)
                return max(lb, rb) + 1
            return None
        if isinstance(expr.op, ast.Mult):
            lb = _const_expr_bits(expr.left, const_init_bits, const_init_vals=const_init_vals)
            rb = _const_expr_bits(expr.right, const_init_bits, const_init_vals=const_init_vals)
            if lb is not None and rb is not None:
                return 0 if (lb == 0 or rb == 0) else lb + rb
            return None
        if isinstance(expr.op, ast.LShift):
            lb = _const_expr_bits(expr.left, const_init_bits, const_init_vals=const_init_vals)
            rc = _const_expr_val(expr.right, const_init_vals)
            if lb is not None and rc is not None and rc >= 0:
                return 0 if lb == 0 else lb + rc
            return None
        if isinstance(expr.op, ast.Pow):
            lb = _const_expr_bits(expr.left, const_init_bits, const_init_vals=const_init_vals)
            rc = _const_expr_val(expr.right, const_init_vals)
            if lb is not None and rc is not None and rc >= 0:
                if rc == 0 or lb == 1:
                    return 1
                if lb == 0:
                    return 0
                if rc == 1:
                    return lb
                ev = _const_expr_val(expr, const_init_vals)
                if ev is not None:
                    return abs(ev).bit_length()
                return lb * rc
            return None
    return None


def _is_rec_mul_bounded(
    depth_const: int | None, base_bits: int | None, step_bits: int | None
) -> bool:
    if depth_const is None or base_bits is None or step_bits is None:
        return False
    return base_bits + depth_const * step_bits <= 60


def _is_rec_square_bounded(depth_const: int | None, base_bits: int | None) -> bool:
    if depth_const is None or base_bits is None:
        return False
    if base_bits == 0:
        return True
    if depth_const > 6:
        return False
    return base_bits * (2 ** depth_const) <= 60


def _find_recursive_bigint_growth(
    *,
    fn: ParsedFunction,
    mod: ParsedModule,
    rec_call_ids: frozenset[int],
    guarded_recs: Sequence[Any],
    depth_const: int | None,
    mem: MemoryModel,
) -> Hint | None:
    """Detect multiplicative/doubling integer growth across recursive returns or arguments."""
    del mod
    if depth_const == 0:
        return None
    ret_t = flatten_optional_type(parse_type_annotation(fn.node.returns))
    is_float_ret = isinstance(ret_t, FloatType)

    def _rec_count(e: ast.AST) -> int:
        return sum(1 for n in ast.walk(e) if isinstance(n, ast.Call) and id(n) in rec_call_ids)

    base_bits: int | None = 0
    has_base_return = False
    for node in iter_body_nodes(fn.node.body):
        if isinstance(node, ast.Return) and node.value is not None and _rec_count(node.value) == 0:
            has_base_return = True
            rb = _const_expr_bits(node.value)
            if rb is None:
                base_bits = None
                break
            base_bits = max(base_bits, rb)
    if not has_base_return:
        base_bits = None

    # 1. Check recursive return expressions (`return n * f(n - 1)`, `return 2 * f(n - 1)`, `return f(n-1) + f(n-2)`).
    if not is_float_ret:
        for node in iter_body_nodes(fn.node.body):
            if isinstance(node, ast.Return) and node.value is not None and not _is_small_mod_wrapped(node.value):
                for sub in ast.walk(node.value):
                    if isinstance(sub, ast.BinOp) and _is_small_mod_wrapped(sub):
                        continue
                    if isinstance(sub, ast.BinOp) and isinstance(sub.op, (ast.Mult, ast.LShift, ast.Pow)):
                        if _rec_count(sub) >= 1:
                            if isinstance(sub.op, ast.Pow):
                                ec = const_int(sub.right)
                                if ec in (0, 1):
                                    continue
                                return _bigint_hint(
                                    fn,
                                    node,
                                    f"Exponential integer power in recursive return `{ast.unparse(node.value)}`",
                                    mem,
                                )
                            lc = const_int(sub.left)
                            rc = const_int(sub.right)
                            if isinstance(sub.op, ast.Mult) and (lc in (-1, 0, 1) or rc in (-1, 0, 1)):
                                continue
                            is_sq = _rec_count(sub.left) >= 1 and _rec_count(sub.right) >= 1
                            if is_sq:
                                if not _is_rec_square_bounded(depth_const, base_bits):
                                    return _bigint_hint(
                                        fn,
                                        node,
                                        f"Multiplicative integer growth in recursive return `{ast.unparse(node.value)}`",
                                        mem,
                                    )
                                continue
                            if isinstance(sub.op, ast.Mult):
                                non_rec = sub.left if _rec_count(sub.left) == 0 else sub.right
                                step_bits = _const_expr_bits(non_rec)
                            else:
                                sc = const_int(sub.right)
                                if sc == 0:
                                    continue
                                step_bits = sc if (sc is not None and sc > 0) else None
                            if not _is_rec_mul_bounded(depth_const, base_bits, step_bits):
                                return _bigint_hint(
                                    fn,
                                    node,
                                    f"Multiplicative integer growth in recursive return `{ast.unparse(node.value)}`",
                                    mem,
                                )
                    elif isinstance(sub, ast.BinOp) and isinstance(sub.op, ast.Add):
                        if _rec_count(sub.left) >= 1 and _rec_count(sub.right) >= 1:
                            if (
                                depth_const is None
                                or base_bits is None
                                or base_bits + depth_const > 60
                            ):
                                return _bigint_hint(
                                    fn,
                                    node,
                                    f"Exponential additive growth across recursive calls `{ast.unparse(node.value)}`",
                                    mem,
                                )

    # 2. Check recursive accumulator arguments (`f(n - 1, acc * 2)`, `f(n - 1, acc + acc)`).
    # Caller input bit-width for accumulator parameters is unknown, so fail closed on growth.
    int_params = {
        a.arg
        for a in explicit_param_nodes(fn)
        if isinstance(flatten_optional_type(parse_type_annotation(a.annotation)), IntType)
    }
    param_order = [a.arg for a in explicit_param_nodes(fn)]
    for gc in guarded_recs:
        cnode: ast.Call = gc.call_node
        pairs: list[tuple[str, ast.expr]] = [
            (param_order[i], a) for i, a in enumerate(cnode.args) if i < len(param_order)
        ]
        pairs.extend((kw.arg, kw.value) for kw in cnode.keywords if kw.arg is not None)
        for pname, aexpr in pairs:
            if pname not in int_params or _is_small_mod_wrapped(aexpr):
                continue
            if isinstance(aexpr, ast.BinOp) and isinstance(aexpr.op, (ast.Mult, ast.LShift, ast.Pow)):
                if pname in load_names(aexpr):
                    if isinstance(aexpr.op, ast.Pow):
                        ec = const_int(aexpr.right)
                        if ec in (0, 1):
                            continue
                        return _bigint_hint(
                            fn,
                            cnode,
                            f"Exponential growth of parameter `{pname}` in recursive call `{ast.unparse(cnode)}`",
                            mem,
                        )
                    lc = const_int(aexpr.left)
                    rc = const_int(aexpr.right)
                    if isinstance(aexpr.op, ast.Mult) and (lc in (-1, 0, 1) or rc in (-1, 0, 1)):
                        continue
                    if isinstance(aexpr.op, ast.LShift) and rc == 0:
                        continue
                    return _bigint_hint(
                        fn,
                        cnode,
                        f"Multiplicative growth of parameter `{pname}` in recursive call `{ast.unparse(cnode)}`",
                        mem,
                    )
            elif isinstance(aexpr, ast.BinOp) and isinstance(aexpr.op, ast.Add):
                if pname in load_names(aexpr.left) and pname in load_names(aexpr.right):
                    return _bigint_hint(
                        fn,
                        cnode,
                        f"Doubling of parameter `{pname}` in recursive call `{ast.unparse(cnode)}`",
                        mem,
                    )
    return None
