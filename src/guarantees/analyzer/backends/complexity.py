"""Asymptotic worst-case time complexity verification backend over Stage 3 SSA CFGs."""

from __future__ import annotations

import ast
from collections.abc import Callable, Mapping, Sequence, Set as AbstractSet
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

from guarantees.analyzer.backends._smt_try_loop import safe_solver_check
from guarantees.analyzer.backends.smt_expr import (
    EncodeContext,
    SymVal,
    conjoin,
    const_int,
    encode_expr,
    flatten_optional_type,
    make_solver,
    require_z3,
    truthy_bool,
)
from guarantees.analyzer.backends.smt_single import _PathState
from guarantees.analyzer.backends.termination import (
    bind_call_arg_exprs,
    bind_call_args_smt,
    build_alias_map,
    build_param_pre,
    check_loop_type_stability,
    check_single_decreases,
    collect_guarded_calls,
    encode_expr_checked,
    explicit_param_nodes,
    has_loop_exit,
    havoc_loop_env,
    infer_loop_entry_states,
    is_unbound_container_call,
    load_names,
    lookup_cfg,
    make_callee_mutates_fn,
    make_encode_context,
    root_name,
    run_loop_body_checked,
    unsupported_cfg_hints,
    verify_callee_requires_at_site,
    verify_while_invariants_sound,
)
from guarantees.analyzer.callgraph import CallGraph, CallSite
from guarantees.analyzer.cost_model import (
    RESOURCE_NUMERIC_KINDS as _NUMERIC_KINDS,
    RESOURCE_SEQ_KINDS as _SEQ_KINDS,
    Arg0ResolutionStatus,
    ElemEqCostKind,
    PrimitiveCostSpec,
    ResourceOpKind,
    classify_elem_eq_cost,
    classify_resource_augassign,
    classify_resource_binop,
    is_scalar_eq_type,
    list_search_max_pos_args,
    lookup_primitive_cost_spec,
    resolve_primitive_arg0,
)
from guarantees.analyzer.exceptions_hierarchy import BUILTIN_EXCEPTION_NAMES, normalize_exc_name
from guarantees.analyzer.ir import (
    BOOL_T,
    BYTES_T,
    FLOAT_T,
    INT_T,
    NONE_T,
    STR_T,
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
    TopType,
    TupleType,
    UnknownType,
    annotation_scope_id,
    parse_type_annotation,
)
from guarantees.analyzer.lowering import MUTATING_CONTAINER_METHODS, collect_modified_vars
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
from guarantees.analyzer.scope import ResolvedRef, collect_pattern_names, collect_target_names
from guarantees.analyzer.stubs import StubEntry, StubRegistry
from guarantees.complexity import BigO, Term
from guarantees.exceptions import InvalidSpecError
from guarantees.specs import GuaranteeKind

_ASYMPTOTIC_PROBE_THRESHOLD = 10**18
_TYPE_ALIAS_NODE: type[ast.AST] | None = getattr(ast, "TypeAlias", None)
_TYPE_ALIAS_NODES: tuple[type[ast.AST], ...] = (
    (_TYPE_ALIAS_NODE,) if _TYPE_ALIAS_NODE is not None else ()
)
_HASH_KINDS: frozenset[str] = frozenset({"set", "frozenset", "dict", "mapping"})
_CONTAINER_KINDS: frozenset[str] = frozenset(
    {"list", "tuple", "str", "bytes", "bytearray", "dict", "set", "frozenset", "sequence", "mapping"}
)
_ITERABLE_ARG0_BUILTINS: frozenset[str] = frozenset(
    {
        "builtins.list",
        "builtins.tuple",
        "builtins.dict",
        "builtins.set",
        "builtins.frozenset",
        "builtins.sorted",
        "builtins.sum",
        "builtins.all",
        "builtins.any",
        "builtins.min",
        "builtins.max",
        "list.extend",
        "dict.update",
        "set.update",
        "set.intersection_update",
        "set.difference_update",
        "set.symmetric_difference_update",
        "random.shuffle",
    }
)
_GENEXPR_CONSUMERS: frozenset[str] = frozenset(
    {
        "builtins.list",
        "builtins.tuple",
        "builtins.set",
        "builtins.frozenset",
        "builtins.sorted",
        "builtins.sum",
        "builtins.all",
        "builtins.any",
        "builtins.min",
        "builtins.max",
        "list.extend",
        "set.update",
    }
)
# Conservative rational lower bounds on 2**(1/k) for k-step additive branching recurrences.
_EXP_LOWER_BASE_BY_MAX_STEP: dict[int, Fraction] = {
    1: Fraction(2),
    2: Fraction(7, 5),  # (7/5)^2 = 1.96 < 2; strictly below phi ~= 1.618
    3: Fraction(6, 5),  # (6/5)^3 = 1.728 < 2
    4: Fraction(11, 10),  # (11/10)^4 = 1.4641 < 2
}


@dataclass(frozen=True, slots=True)
class CostBound:
    """Pair of sound asymptotic upper and lower time complexity bounds."""

    upper: BigO
    lower: BigO


@dataclass(frozen=True, slots=True)
class _RankBoundInfo:
    """Symbolic upper bound characterization for an initial loop or recursion rank."""

    size_var: str | None
    param_name: str | None
    bigo: BigO
    degree: int  # 0 (const), 1 (linear), 2 (quadratic), -1 (multivariate)
    coeff: int  # linear factor when degree == 1


# ---------------------------------------------------------------------------
# Public entrypoint and stacked-spec selection
# ---------------------------------------------------------------------------


def select_strictest_complexity(
    specs: Sequence[ParsedGuarantee],
    *,
    target_vars: AbstractSet[str] | None = None,
) -> BigO | None:
    """Return the tightest valid upper bound across stacked ``@complexity`` specs.

    Because a callee satisfying multiple ``@complexity`` decorators satisfies all
    of them simultaneously, any minimal (non-dominated) bound is a sound upper
    bound. When multiple bounds are incomparable, prefers one whose variables are
    contained in ``target_vars``, breaking remaining ties deterministically.
    """
    bounds = [g.complexity_bound for g in specs if g.complexity_bound is not None]
    if not bounds:
        return None
    unique = list(dict.fromkeys(bounds))
    minimal = [b for i, b in enumerate(unique) if not any(i != j and other < b for j, other in enumerate(unique))]
    if len(minimal) == 1:
        return minimal[0]
    if target_vars is not None:
        matching = [b for b in minimal if b.variables() <= target_vars]
        if matching:
            matching.sort(key=lambda b: (len(b.terms), str(b)))
            return matching[0]
    minimal.sort(key=lambda b: (len(b.terms), str(b)))
    return minimal[0]


def build_size_var_map(
    fn: ParsedFunction,
    *,
    target_vars: AbstractSet[str] | None = None,
) -> dict[str, str]:
    """Map each explicit non-receiver parameter name of ``fn`` to a Big-O size symbol.

    Return shape: ``dict[str, str]`` containing an entry for every explicit
    non-variadic, non-receiver parameter of ``fn`` (excluding implicit ``self``
    and ``cls`` on instance/class methods).

    The conventional alias ``"n"`` is bound ONLY when ``target_vars == {"n"}``,
    no parameter is literally named ``"n"``, and the target parameter is unique:
    either exactly one collection parameter exists, or zero collection parameters
    and exactly one ``int`` parameter exist. When multiple candidate parameters
    exist, every parameter keeps its own explicit name instead of guessing.
    """
    p_info = [
        (a.arg, flatten_optional_type(parse_type_annotation(a.annotation)))
        for a in explicit_param_nodes(fn)
    ]
    if target_vars is None:
        return {pname: pname for pname, _ in p_info}

    tv = frozenset(target_vars)
    mapping: dict[str, str] = {}
    for pname, _ in p_info:
        if pname in tv:
            mapping[pname] = pname

    if tv == frozenset({"n"}) and "n" not in mapping:
        collections = [
            pname
            for pname, pt in p_info
            if isinstance(
                pt,
                (
                    ListType,
                    EmptyListType,
                    DictType,
                    EmptyDictType,
                    SetType,
                    FrozenSetType,
                    StrType,
                    BytesType,
                    TupleType,
                    SequenceType,
                    MappingType,
                ),
            )
        ]
        ints = [pname for pname, pt in p_info if isinstance(pt, IntType)]
        if len(collections) == 1:
            mapping[collections[0]] = "n"
        elif len(collections) == 0 and len(ints) == 1:
            mapping[ints[0]] = "n"

    for pname, _ in p_info:
        mapping.setdefault(pname, pname)
    return mapping


def _ambiguous_n_hint(fn: ParsedFunction, target: BigO, size_map: Mapping[str, str], loc: SourceLocation) -> Hint | None:
    if target.variables() != frozenset({"n"}) or "n" in size_map.values():
        return None
    p_info = [
        (a.arg, flatten_optional_type(parse_type_annotation(a.annotation)))
        for a in explicit_param_nodes(fn)
    ]
    sized = [
        p
        for p, pt in p_info
        if isinstance(
            pt,
            (
                ListType,
                DictType,
                SetType,
                FrozenSetType,
                StrType,
                BytesType,
                TupleType,
                SequenceType,
                MappingType,
                IntType,
            ),
        )
    ]
    if len(sized) >= 2:
        joined = ", ".join(f"`{p}`" for p in sized)
        return Hint(
            code=ReasonCode.COMPLEXITY_UNPROVEN,
            message=(
                f"Ambiguous complexity variable `n` for `{fn.qualname}` with multiple sized "
                f"parameters ({joined})."
            ),
            location=loc,
            suggestion=f"Name explicit parameter variables in `@complexity(...)`, e.g. `O(\"{' + '.join(sized[:2])}\")`.",
        )
    return None


def check_complexity(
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
    """Verify worst-case asymptotic time complexity against ``spec.complexity_bound``."""
    require_z3()
    if spec.complexity_bound is None:
        return _complexity_inconclusive(
            fn,
            spec.location,
            [
                Hint(
                    code=ReasonCode.INVALID_SPEC,
                    message="Missing complexity bound in `@complexity` decorator.",
                    location=spec.location,
                    suggestion='Pass a `BigO` bound such as `@complexity(O("n"))`.',
                )
            ],
            BigO.constant(),
        )
    target = spec.complexity_bound
    if mod.scope is None:
        return _complexity_inconclusive(
            fn,
            spec.location,
            [
                Hint(
                    code=ReasonCode.SYNTAX_ERROR,
                    message=f"Module scope is unavailable for `{fn.qualname}`.",
                    location=fn.location,
                    suggestion="Fix syntax errors before verifying `@complexity`.",
                )
            ],
            target,
        )

    active_cfg = cfg if cfg is not None else lookup_cfg(fn, mod, cfgs)
    unsup = unsupported_cfg_hints(active_cfg)
    if unsup:
        return _complexity_inconclusive(fn, spec.location, unsup, target)

    # Check non-lambda / unencodable `@requires` and determine which params are asymptotically unbounded.
    pre_ctx = make_encode_context(fn, mod, stubs, callgraph)
    param_syms, pre, req_hints = build_param_pre(fn, pre_ctx)
    if req_hints:
        return _complexity_inconclusive(fn, spec.location, req_hints, target)

    unbounded_params = _compute_unbounded_params(param_syms, pre, pre_ctx.axioms, timeout_ms)
    size_map = build_size_var_map(fn, target_vars=target.variables())
    hints: list[Hint] = []
    fn_key = callgraph.key_for_function(fn)

    amb_hint = _ambiguous_n_hint(fn, target, size_map, spec.location)

    # Check Stage 3 GhostTick unknown markers (excluding multi-generator comprehensions handled below).
    _check_cfg_unknown_ticks(active_cfg, fn, mod, hints)
    if hints:
        return _complexity_inconclusive(fn, spec.location, hints, target)

    if callgraph.is_recursive(fn_key):
        rec_bound = _infer_recursive_complexity(
            fn=fn,
            mod=mod,
            cfg=active_cfg,
            cfgs=cfgs,
            size_map=size_map,
            callgraph=callgraph,
            stubs=stubs,
            timeout_ms=timeout_ms,
            bmc_depth=bmc_depth,
            hints=hints,
            active=frozenset({fn_key}),
            target_vars=target.variables(),
            unbounded_params=unbounded_params,
        )
        if rec_bound is None:
            if amb_hint is not None and not hints:
                hints.append(amb_hint)
            return _complexity_inconclusive(fn, spec.location, hints, target)
        return _compare_complexity(fn, spec.location, rec_bound, target, amb_hint=amb_hint)

    init_sizes = _initial_var_sizes(fn, size_map, param_syms, pre, pre_ctx.axioms, timeout_ms)
    init_types = _initial_var_types(fn, mod, active_cfg)
    init_static_types = _initial_var_static_types(fn, mod, active_cfg)
    bound = infer_stmts_complexity(
        fn.node.body,
        fn=fn,
        mod=mod,
        size_map=size_map,
        callgraph=callgraph,
        stubs=stubs,
        timeout_ms=timeout_ms,
        bmc_depth=bmc_depth,
        hints=hints,
        cfg=active_cfg,
        cfgs=cfgs,
        var_sizes=init_sizes,
        var_types=init_types,
        var_static_types=init_static_types,
        active=frozenset({fn_key}),
        target_vars=target.variables(),
        unbounded_vars=unbounded_params,
        pre_ctx=pre_ctx,
        param_syms=param_syms,
        pre=pre,
    )
    if bound is None:
        if amb_hint is not None and not hints:
            hints.append(amb_hint)
        return _complexity_inconclusive(fn, spec.location, hints, target)
    return _compare_complexity(fn, spec.location, bound, target, amb_hint=amb_hint)


def _check_cfg_unknown_ticks(
    cfg: SSACFG, fn: ParsedFunction, mod: ParsedModule, hints: list[Hint]
) -> None:
    """Flag unreachable-free unknown ``GhostTick`` primitives emitted by Stage 3 lowering."""
    del fn, mod
    for tick in cfg.all_ghost_ticks():
        if not tick.is_unknown:
            continue
        # Multi-generator comprehensions and unsized wrappers have `canonical_callee is None`
        # and are checked precisely (or rejected) during AST/CFG traversal below.
        if tick.canonical_callee is not None:
            hints.append(
                Hint(
                    code=ReasonCode.COMPLEXITY_UNPROVEN,
                    message=(
                        f"Call to `{tick.canonical_callee}` on line {tick.location.line} has no "
                        "statically bounded time complexity (or passes a dynamic callback)."
                    ),
                    location=tick.location,
                    suggestion="Replace with a bounded operation or remove the dynamic callback argument.",
                )
            )


def _compare_complexity(
    fn: ParsedFunction,
    loc: SourceLocation,
    inferred: CostBound,
    target: BigO,
    *,
    amb_hint: Hint | None = None,
) -> CheckResult:
    if inferred.upper <= target:
        return CheckResult(
            function=fn.name,
            qualname=fn.qualname,
            guarantee="complexity",
            outcome=Outcome.VERIFIED,
            proof_basis=ProofBasis.DEDUCTIVE_SMT,
            message=f"Verified @complexity({target}): proved upper bound {inferred.upper} for `{fn.qualname}`.",
            location=loc,
            details={"inferred_upper": str(inferred.upper), "target": str(target)},
        )
    if inferred.lower > target:
        return CheckResult(
            function=fn.name,
            qualname=fn.qualname,
            guarantee="complexity",
            outcome=Outcome.REFUTED,
            proof_basis=ProofBasis.COUNTEREXAMPLE_STATIC,
            reason_code=ReasonCode.COMPLEXITY_EXCEEDED,
            message=(
                f"Refuted @complexity({target}): `{fn.qualname}` has lower bound "
                f"Omega({inferred.lower.format_inner()}) exceeding {target}."
            ),
            location=loc,
            counterexample=Counterexample(
                violating_value={"lower_bound": str(inferred.lower), "target": str(target)}
            ),
            details={"inferred_upper": str(inferred.upper), "inferred_lower": str(inferred.lower)},
        )
    if amb_hint is not None:
        return _complexity_inconclusive(fn, loc, [amb_hint], target)
    return CheckResult(
        function=fn.name,
        qualname=fn.qualname,
        guarantee="complexity",
        outcome=Outcome.INCONCLUSIVE,
        proof_basis=ProofBasis.UNPROVEN_SUBSET,
        reason_code=ReasonCode.COMPLEXITY_UNPROVEN,
        message=(
            f"Cannot verify @complexity({target}): derived upper bound {inferred.upper} "
            f"is not dominated by {target}."
        ),
        location=loc,
        hints=(
            Hint(
                code=ReasonCode.COMPLEXITY_UNPROVEN,
                message=f"Inferred {inferred.upper} vs declared {target}.",
                location=loc,
                suggestion=f"Tighten the algorithm or loop ranking annotations, or relax the bound to {inferred.upper}.",
            ),
        ),
        details={"inferred_upper": str(inferred.upper), "target": str(target)},
    )


def _complexity_inconclusive(
    fn: ParsedFunction, loc: SourceLocation, hints: Sequence[Hint], target: BigO
) -> CheckResult:
    if not hints:
        hints = [
            Hint(
                code=ReasonCode.COMPLEXITY_UNPROVEN,
                message=f"Could not derive a symbolic bound for `@complexity({target})`.",
                location=loc,
                suggestion="Annotate `while` loops and recursive functions with `# decreases: <expr>`.",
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
        guarantee="complexity",
        outcome=Outcome.INCONCLUSIVE,
        proof_basis=basis,
        reason_code=first.code,
        message=f"Cannot verify @complexity({target}): {first.message}",
        location=first.location,
        hints=tuple(hints),
    )


def _compute_unbounded_params(
    param_syms: Mapping[str, SymVal],
    pre: Any,
    axioms: Sequence[Any],
    timeout_ms: int,
) -> frozenset[str]:
    """Return parameter names provably able to grow arbitrarily large under ``pre``."""
    z3 = require_z3()
    unbounded: set[str] = set()
    for pname, sv in param_syms.items():
        if isinstance(sv.typ, IntType):
            sexpr = sv.val
        elif sv.length is not None:
            sexpr = sv.length
        else:
            continue
        s = make_solver(min(timeout_ms, 1_500))
        for ax in axioms:
            s.add(ax)
        s.add(pre, sexpr > _ASYMPTOTIC_PROBE_THRESHOLD)
        verdict, _, _ = safe_solver_check(s, z3)
        if verdict == z3.sat:
            unbounded.add(pname)
    return frozenset(unbounded)


def _is_param_const_bounded(
    sv: SymVal,
    pre: Any,
    axioms: Sequence[Any],
    timeout_ms: int,
    *,
    nonneg_only: bool = False,
) -> bool:
    """Return True if ``sv``'s magnitude (or length) is provably ``<= 10_000`` under ``pre``."""
    z3 = require_z3()
    s = make_solver(min(timeout_ms, 1_500))
    for ax in axioms:
        s.add(ax)
    if isinstance(sv.typ, IntType):
        if nonneg_only:
            s.add(pre, sv.val > 10_000)
        else:
            s.add(pre, z3.Or(sv.val > 10_000, sv.val < -10_000))
    elif sv.length is not None:
        s.add(pre, sv.length > 10_000)
    else:
        return False
    verdict, _, _ = safe_solver_check(s, z3)
    return verdict == z3.unsat


def _initial_var_sizes(
    fn: ParsedFunction,
    size_map: Mapping[str, str],
    param_syms: Mapping[str, SymVal],
    pre: Any,
    axioms: Sequence[Any],
    timeout_ms: int,
) -> dict[str, BigO | None]:
    sizes: dict[str, BigO | None] = {}
    for arg in explicit_param_nodes(fn):
        pt = flatten_optional_type(parse_type_annotation(arg.annotation))
        sym = size_map.get(arg.arg, arg.arg)
        sv = param_syms.get(arg.arg)
        if isinstance(pt, BoolType):
            sizes[arg.arg] = BigO.constant()
        elif isinstance(pt, FloatType):
            sizes[arg.arg] = None
        elif sv is not None and _is_param_const_bounded(sv, pre, axioms, timeout_ms):
            sizes[arg.arg] = BigO.constant()
        elif isinstance(
            pt,
            (
                IntType,
                ListType,
                EmptyListType,
                DictType,
                EmptyDictType,
                SetType,
                FrozenSetType,
                StrType,
                BytesType,
                TupleType,
                SequenceType,
                MappingType,
            ),
        ):
            sizes[arg.arg] = _var_bigo(sym)
        else:
            sizes[arg.arg] = None
    return sizes


def _kind_from_type(typ: StaticType) -> str | None:
    flat = flatten_optional_type(typ)
    if isinstance(flat, (ListType, EmptyListType)):
        return "list"
    if isinstance(flat, (DictType, EmptyDictType)):
        return "dict"
    if isinstance(flat, SetType):
        return "set"
    if isinstance(flat, FrozenSetType):
        return "frozenset"
    if isinstance(flat, StrType):
        return "str"
    if isinstance(flat, BytesType):
        return "bytes"
    if isinstance(flat, TupleType):
        return "tuple"
    if isinstance(flat, IntType):
        return "int"
    if isinstance(flat, FloatType):
        return "float"
    if isinstance(flat, BoolType):
        return "bool"
    if isinstance(flat, NoneType):
        return "none"
    if isinstance(flat, SequenceType):
        return "sequence"
    if isinstance(flat, MappingType):
        return "mapping"
    return None


def _kind_from_raw_str(raw: str | None) -> str | None:
    if not raw or raw == "<ambiguous>":
        return None
    base = raw.split("[", 1)[0].strip().split(".")[-1]
    return {
        "list": "list",
        "List": "list",
        "bytearray": "bytearray",
        "dict": "dict",
        "Dict": "dict",
        "set": "set",
        "Set": "set",
        "frozenset": "frozenset",
        "FrozenSet": "frozenset",
        "str": "str",
        "bytes": "bytes",
        "tuple": "tuple",
        "Tuple": "tuple",
        "int": "int",
        "float": "float",
        "bool": "bool",
        "None": "none",
        "Sequence": "sequence",
        "Mapping": "mapping",
    }.get(base)


def _is_concrete_static_type(typ: StaticType | None) -> bool:
    if typ is None:
        return False
    flat = flatten_optional_type(typ)
    return not isinstance(flat, (UnknownType, TopType))


def _initial_var_types(fn: ParsedFunction, mod: ParsedModule, cfg: SSACFG) -> dict[str, str]:
    out: dict[str, str] = {}
    for pname, pt in cfg.param_types.items():
        k = _kind_from_type(pt)
        if k is not None:
            out[pname] = k
    if mod.scope is not None:
        fn_sc = mod.scope.get_scope(fn.node)
        for nm, raw in fn_sc.param_types.items():
            if nm not in out and (k := _kind_from_raw_str(raw)) is not None:
                out[nm] = k
        for nm, raw in fn_sc.var_types.items():
            if nm not in out and (k := _kind_from_raw_str(raw)) is not None:
                out[nm] = k
    return out


def _initial_var_static_types(
    fn: ParsedFunction, mod: ParsedModule, cfg: SSACFG
) -> dict[str, StaticType]:
    out: dict[str, StaticType] = {}
    ann_sid = annotation_scope_id(fn.node, mod.scope) if mod.scope is not None else None
    for pname, pt in cfg.param_types.items():
        if _is_concrete_static_type(pt):
            out[pname] = flatten_optional_type(pt)
    for arg in explicit_param_nodes(fn):
        if arg.arg not in out and arg.annotation is not None:
            pt = parse_type_annotation(arg.annotation, scope=mod.scope, scope_id=ann_sid)
            if _is_concrete_static_type(pt):
                out[arg.arg] = flatten_optional_type(pt)
    if mod.scope is not None:
        fn_sc = mod.scope.get_scope(fn.node)
        for src_map in (fn_sc.param_types, fn_sc.var_types):
            for nm, raw in src_map.items():
                if nm in out or not raw or raw == "<ambiguous>":
                    continue
                try:
                    parsed = parse_type_annotation(
                        ast.parse(raw, mode="eval").body, scope=mod.scope, scope_id=ann_sid
                    )
                except SyntaxError:
                    continue
                if _is_concrete_static_type(parsed):
                    out[nm] = flatten_optional_type(parsed)
    return out


def _static_type_from_kind(kind: str | None) -> StaticType | None:
    if kind == "int":
        return INT_T
    if kind == "float":
        return FLOAT_T
    if kind == "bool":
        return BOOL_T
    if kind == "str":
        return STR_T
    if kind == "bytes":
        return BYTES_T
    if kind == "none":
        return NONE_T
    return None


def _subscript_elem_static_type(
    container_type: StaticType, slice_expr: ast.expr
) -> StaticType | None:
    """Return the unambiguous element ``StaticType`` for non-slice ``container[slice]``."""
    flat = flatten_optional_type(container_type)
    if isinstance(flat, (ListType, SequenceType)):
        return flatten_optional_type(flat.elem) if _is_concrete_static_type(flat.elem) else None
    if isinstance(flat, (DictType, MappingType)):
        return flatten_optional_type(flat.val) if _is_concrete_static_type(flat.val) else None
    if isinstance(flat, TupleType):
        if not flat.elems:
            return None
        if flat.homogeneous:
            return (
                flatten_optional_type(flat.elems[0])
                if _is_concrete_static_type(flat.elems[0])
                else None
            )
        idx = const_int(slice_expr)
        if idx is not None and -len(flat.elems) <= idx < len(flat.elems):
            et = flat.elems[idx]
            return flatten_optional_type(et) if _is_concrete_static_type(et) else None
        first = flatten_optional_type(flat.elems[0])
        if _is_concrete_static_type(first) and all(
            flatten_optional_type(e) == first for e in flat.elems[1:]
        ):
            return first
        return None
    if isinstance(flat, StrType):
        return STR_T
    if isinstance(flat, BytesType):
        return INT_T
    return None


def _resolve_call_return_static_type(
    call: ast.Call,
    mod: ParsedModule,
    scope_id: int,
    *,
    callgraph: CallGraph | None = None,
    stubs: StubRegistry | None = None,
) -> StaticType | None:
    if mod.scope is None or scope_id not in mod.scope.scopes:
        return None
    ref = mod.scope.resolve_call(call.func, scope_id)
    if ref.is_shadowed_builtin:
        return None
    if ref.local_func_node_id is not None:
        lfn = mod.functions_by_id.get(ref.local_func_node_id)
        if lfn is not None and lfn.node.returns is not None:
            rt = parse_type_annotation(
                lfn.node.returns,
                scope=mod.scope,
                scope_id=annotation_scope_id(lfn.node, mod.scope),
            )
            if _is_concrete_static_type(rt):
                return flatten_optional_type(rt)
    canon = ref.canonical
    if canon is not None and callgraph is not None:
        ck = callgraph.canonical_to_key.get(canon, canon)
        entry = callgraph.functions.get(ck)
        if entry is not None:
            cfn, cmod = entry
            if cfn.node.returns is not None:
                rt = parse_type_annotation(
                    cfn.node.returns,
                    scope=cmod.scope,
                    scope_id=annotation_scope_id(cfn.node, cmod.scope) if cmod.scope else None,
                )
                if _is_concrete_static_type(rt):
                    return flatten_optional_type(rt)
    if canon is not None and stubs is not None:
        stub = stubs.lookup(canon)
        if stub is not None and stub.function.node.returns is not None:
            rt = parse_type_annotation(stub.function.node.returns)
            if _is_concrete_static_type(rt):
                return flatten_optional_type(rt)
    return None


def _iterable_elem_static_type(
    iter_expr: ast.expr,
    var_types: Mapping[str, str],
    var_static_types: Mapping[str, StaticType] | None,
    mod: ParsedModule | None,
    scope_id: int | None,
    *,
    callgraph: CallGraph | None = None,
    stubs: StubRegistry | None = None,
    depth: int = 0,
) -> StaticType | None:
    """Return the unambiguous element ``StaticType`` yielded by iterating ``iter_expr``."""
    if depth > 6:
        return None
    if (
        isinstance(iter_expr, ast.Call)
        and mod is not None
        and mod.scope is not None
        and scope_id is not None
        and scope_id in mod.scope.scopes
    ):
        ref = mod.scope.resolve_call(iter_expr.func, scope_id)
        if not ref.is_shadowed_builtin:
            canon = ref.canonical
            if canon == "builtins.range":
                return INT_T
            if (
                canon == "builtins.enumerate"
                and iter_expr.args
                and not isinstance(iter_expr.args[0], ast.Starred)
            ):
                inner = _iterable_elem_static_type(
                    iter_expr.args[0],
                    var_types,
                    var_static_types,
                    mod,
                    scope_id,
                    callgraph=callgraph,
                    stubs=stubs,
                    depth=depth + 1,
                )
                return TupleType((INT_T, inner if inner is not None else UnknownType()), homogeneous=False)
            if (
                canon
                in (
                    "builtins.reversed",
                    "builtins.sorted",
                    "builtins.iter",
                    "builtins.list",
                    "builtins.tuple",
                    "builtins.set",
                    "builtins.frozenset",
                )
                and len(iter_expr.args) == 1
                and not isinstance(iter_expr.args[0], ast.Starred)
            ):
                return _iterable_elem_static_type(
                    iter_expr.args[0],
                    var_types,
                    var_static_types,
                    mod,
                    scope_id,
                    callgraph=callgraph,
                    stubs=stubs,
                    depth=depth + 1,
                )
            if (
                canon == "builtins.zip"
                and iter_expr.args
                and not any(isinstance(a, ast.Starred) for a in iter_expr.args)
            ):
                parts = tuple(
                    _iterable_elem_static_type(
                        a,
                        var_types,
                        var_static_types,
                        mod,
                        scope_id,
                        callgraph=callgraph,
                        stubs=stubs,
                        depth=depth + 1,
                    )
                    or UnknownType()
                    for a in iter_expr.args
                )
                return TupleType(parts, homogeneous=False)
            if isinstance(iter_expr.func, ast.Attribute):
                unbound = is_unbound_container_call(iter_expr, mod, scope_id)
                recv = (iter_expr.args[0] if iter_expr.args else None) if unbound else iter_expr.func.value
                attr = iter_expr.func.attr
                if recv is not None and not isinstance(recv, ast.Starred):
                    rt = _infer_expr_static_type(
                        recv,
                        var_types,
                        var_static_types,
                        mod,
                        scope_id,
                        callgraph=callgraph,
                        stubs=stubs,
                        depth=depth + 1,
                    )
                    flat_rt = flatten_optional_type(rt) if rt is not None else None
                    if attr == "keys" and isinstance(flat_rt, (DictType, MappingType)):
                        return flatten_optional_type(flat_rt.key) if _is_concrete_static_type(flat_rt.key) else None
                    if attr == "values" and isinstance(flat_rt, (DictType, MappingType)):
                        return flatten_optional_type(flat_rt.val) if _is_concrete_static_type(flat_rt.val) else None
                    if attr == "items" and isinstance(flat_rt, (DictType, MappingType)):
                        kt = flatten_optional_type(flat_rt.key) if _is_concrete_static_type(flat_rt.key) else UnknownType()
                        vt = flatten_optional_type(flat_rt.val) if _is_concrete_static_type(flat_rt.val) else UnknownType()
                        return TupleType((kt, vt), homogeneous=False)
                    if attr == "copy":
                        return _iterable_elem_static_type(
                            recv,
                            var_types,
                            var_static_types,
                            mod,
                            scope_id,
                            callgraph=callgraph,
                            stubs=stubs,
                            depth=depth + 1,
                        )

    it = _infer_expr_static_type(
        iter_expr,
        var_types,
        var_static_types,
        mod,
        scope_id,
        callgraph=callgraph,
        stubs=stubs,
        depth=depth + 1,
    )
    if it is not None:
        flat = flatten_optional_type(it)
        if isinstance(flat, (ListType, SequenceType, SetType, FrozenSetType)):
            return flatten_optional_type(flat.elem) if _is_concrete_static_type(flat.elem) else None
        if isinstance(flat, (DictType, MappingType)):
            return flatten_optional_type(flat.key) if _is_concrete_static_type(flat.key) else None
        if isinstance(flat, TupleType) and flat.elems:
            if flat.homogeneous:
                return (
                    flatten_optional_type(flat.elems[0])
                    if _is_concrete_static_type(flat.elems[0])
                    else None
                )
            first = flatten_optional_type(flat.elems[0])
            if _is_concrete_static_type(first) and all(
                flatten_optional_type(e) == first for e in flat.elems[1:]
            ):
                return first
            return None
        if isinstance(flat, StrType):
            return STR_T
        if isinstance(flat, BytesType):
            return INT_T
    kind = _infer_expr_kind(
        iter_expr,
        var_types,
        mod,
        scope_id,
        var_static_types=var_static_types,
        callgraph=callgraph,
        stubs=stubs,
    )
    if kind == "str":
        return STR_T
    if kind in ("bytes", "bytearray"):
        return INT_T
    return None


def _bind_target_static_types(
    target: ast.AST,
    rhs_type: StaticType | None,
    types_out: dict[str, str],
    static_types_out: dict[str, StaticType],
) -> None:
    """Bind unambiguous element kinds and ``StaticType``s to an assignment/loop target."""
    for tname, _ in collect_target_names(target):
        types_out.pop(tname, None)
        static_types_out.pop(tname, None)
    if rhs_type is None:
        return
    flat = flatten_optional_type(rhs_type)
    if isinstance(target, ast.Name):
        if _is_concrete_static_type(flat):
            static_types_out[target.id] = flat
            k = _kind_from_type(flat)
            if k is not None:
                types_out[target.id] = k
        return
    if isinstance(target, (ast.Tuple, ast.List)) and not any(
        isinstance(e, ast.Starred) for e in target.elts
    ):
        if isinstance(flat, TupleType):
            if flat.homogeneous and flat.elems:
                for elt in target.elts:
                    _bind_target_static_types(elt, flat.elems[0], types_out, static_types_out)
            elif len(flat.elems) == len(target.elts):
                for elt, et in zip(target.elts, flat.elems):
                    _bind_target_static_types(elt, et, types_out, static_types_out)
        elif isinstance(flat, (ListType, SequenceType)):
            for elt in target.elts:
                _bind_target_static_types(elt, flat.elem, types_out, static_types_out)


_CALL_RETURN_KINDS: dict[str, str] = {
    "builtins.list": "list",
    "builtins.sorted": "list",
    "list.copy": "list",
    "str.split": "list",
    "builtins.dict": "dict",
    "dict.copy": "dict",
    "builtins.set": "set",
    "set.copy": "set",
    "builtins.frozenset": "frozenset",
    "builtins.tuple": "tuple",
    "builtins.divmod": "tuple",
    "builtins.str": "str",
    "builtins.repr": "str",
    "builtins.chr": "str",
    "builtins.hex": "str",
    "builtins.bin": "str",
    "builtins.oct": "str",
    "builtins.ascii": "str",
    "builtins.format": "str",
    "str.lower": "str",
    "str.upper": "str",
    "str.strip": "str",
    "str.lstrip": "str",
    "str.rstrip": "str",
    "str.replace": "str",
    "str.join": "str",
    "str.format": "str",
    "builtins.bytes": "bytes",
    "str.encode": "bytes",
    "builtins.bytearray": "bytearray",
    "builtins.int": "int",
    "builtins.len": "int",
    "builtins.ord": "int",
    "builtins.hash": "int",
    "builtins.id": "int",
    "math.floor": "int",
    "math.ceil": "int",
    "math.gcd": "int",
    "math.isqrt": "int",
    "random.randint": "int",
    "random.randrange": "int",
    "time.time_ns": "int",
    "time.monotonic_ns": "int",
    "time.perf_counter_ns": "int",
    "list.count": "int",
    "list.index": "int",
    "str.find": "int",
    "str.rfind": "int",
    "str.count": "int",
    "str.index": "int",
    "builtins.bool": "bool",
    "builtins.isinstance": "bool",
    "builtins.issubclass": "bool",
    "builtins.callable": "bool",
    "builtins.all": "bool",
    "builtins.any": "bool",
    "math.isnan": "bool",
    "math.isinf": "bool",
    "math.isfinite": "bool",
    "str.startswith": "bool",
    "str.endswith": "bool",
    "str.isdigit": "bool",
    "str.isalpha": "bool",
    "str.isalnum": "bool",
    "str.isspace": "bool",
    "builtins.float": "float",
    "math.sqrt": "float",
    "math.fabs": "float",
    "math.log": "float",
    "math.log2": "float",
    "math.log10": "float",
    "math.sin": "float",
    "math.cos": "float",
    "math.tan": "float",
    "math.exp": "float",
    "math.pow": "float",
    "math.hypot": "float",
    "math.fsum": "float",
    "random.random": "float",
    "random.uniform": "float",
    "time.time": "float",
    "time.monotonic": "float",
    "time.perf_counter": "float",
}


def _infer_expr_static_type(
    expr: ast.expr,
    var_types: Mapping[str, str],
    var_static_types: Mapping[str, StaticType] | None,
    mod: ParsedModule | None,
    scope_id: int | None,
    *,
    callgraph: CallGraph | None = None,
    stubs: StubRegistry | None = None,
    depth: int = 0,
) -> StaticType | None:
    """Return an unambiguous ``StaticType`` for ``expr``, or ``None`` if unknown."""
    if depth > 8:
        return None

    def _st(e: ast.expr) -> StaticType | None:
        return _infer_expr_static_type(
            e, var_types, var_static_types, mod, scope_id, callgraph=callgraph, stubs=stubs, depth=depth + 1
        )

    def _elem(e: ast.expr) -> StaticType | None:
        return _iterable_elem_static_type(
            e, var_types, var_static_types, mod, scope_id, callgraph=callgraph, stubs=stubs, depth=depth + 1
        )

    def _k(e: ast.expr) -> str | None:
        return _infer_expr_kind(
            e, var_types, mod, scope_id, var_static_types=var_static_types, callgraph=callgraph, stubs=stubs
        )

    if isinstance(expr, ast.Name):
        if var_static_types is not None and expr.id in var_static_types:
            st = var_static_types[expr.id]
            return flatten_optional_type(st) if _is_concrete_static_type(st) else None
        return _static_type_from_kind(var_types.get(expr.id))
    if isinstance(expr, ast.Constant):
        if type(expr.value) is bool:
            return BOOL_T
        if type(expr.value) is int:
            return INT_T
        if type(expr.value) is float:
            return FLOAT_T
        if isinstance(expr.value, str):
            return STR_T
        if isinstance(expr.value, bytes):
            return BYTES_T
        if expr.value is None:
            return NONE_T
        return None
    if isinstance(expr, ast.Subscript):
        if isinstance(expr.slice, ast.Slice):
            return _st(expr.value)
        vt = _st(expr.value)
        if vt is not None:
            return _subscript_elem_static_type(vt, expr.slice)
        vk = _k(expr.value)
        if vk == "str":
            return STR_T
        if vk in ("bytes", "bytearray"):
            return INT_T
        return None
    if isinstance(expr, (ast.List, ast.Set)):
        if not expr.elts or any(isinstance(e, ast.Starred) for e in expr.elts):
            return None
        ets = [_st(e) for e in expr.elts]
        if ets[0] is not None and all(et == ets[0] for et in ets[1:]):
            return ListType(ets[0]) if isinstance(expr, ast.List) else SetType(ets[0])
        return None
    if isinstance(expr, ast.Tuple):
        if any(isinstance(e, ast.Starred) for e in expr.elts):
            return None
        ets = [_st(e) for e in expr.elts]
        if all(et is not None for et in ets):
            return TupleType(tuple(et for et in ets if et is not None), homogeneous=False)
        return None
    if isinstance(expr, ast.Dict):
        if not expr.keys or any(k is None for k in expr.keys):
            return None
        kts = [_st(k) for k in expr.keys if k is not None]
        vts = [_st(v) for v in expr.values]
        if (
            kts
            and vts
            and kts[0] is not None
            and vts[0] is not None
            and all(kt == kts[0] for kt in kts[1:])
            and all(vt == vts[0] for vt in vts[1:])
        ):
            return DictType(kts[0], vts[0])
        return None
    if isinstance(expr, (ast.ListComp, ast.SetComp, ast.DictComp)):
        inner_types = dict(var_types)
        inner_st = dict(var_static_types) if var_static_types is not None else {}
        child_sid = (
            id(expr)
            if (mod is not None and mod.scope is not None and id(expr) in mod.scope.scopes)
            else scope_id
        )
        for gi, gen in enumerate(expr.generators):
            eval_sid = scope_id if gi == 0 else child_sid
            et = _iterable_elem_static_type(
                gen.iter,
                var_types if gi == 0 else inner_types,
                var_static_types if gi == 0 else inner_st,
                mod,
                eval_sid,
                callgraph=callgraph,
                stubs=stubs,
                depth=depth + 1,
            )
            _bind_target_static_types(gen.target, et, inner_types, inner_st)
        if isinstance(expr, ast.DictComp):
            kt = _infer_expr_static_type(
                expr.key, inner_types, inner_st, mod, child_sid, callgraph=callgraph, stubs=stubs, depth=depth + 1
            )
            vt = _infer_expr_static_type(
                expr.value, inner_types, inner_st, mod, child_sid, callgraph=callgraph, stubs=stubs, depth=depth + 1
            )
            return DictType(kt, vt) if (kt is not None and vt is not None) else None
        et = _infer_expr_static_type(
            expr.elt, inner_types, inner_st, mod, child_sid, callgraph=callgraph, stubs=stubs, depth=depth + 1
        )
        if et is not None:
            return ListType(et) if isinstance(expr, ast.ListComp) else SetType(et)
        return None
    if isinstance(expr, ast.JoinedStr):
        return STR_T
    if isinstance(expr, ast.Compare):
        return BOOL_T
    if isinstance(expr, ast.UnaryOp):
        if isinstance(expr.op, ast.Not):
            return BOOL_T
        if isinstance(expr.op, (ast.UAdd, ast.USub, ast.Invert)):
            ok = _k(expr.operand)
            if ok in _NUMERIC_KINDS:
                return FLOAT_T if ok == "float" else INT_T
        return None
    if isinstance(expr, ast.NamedExpr):
        return _st(expr.value)
    if isinstance(expr, ast.IfExp):
        bt, ot = _st(expr.body), _st(expr.orelse)
        if bt is not None and bt == ot:
            return bt
        bk = _kind_from_type(bt) if bt is not None else None
        ok = _kind_from_type(ot) if ot is not None else None
        if bk in _NUMERIC_KINDS and ok in _NUMERIC_KINDS:
            return FLOAT_T if "float" in (bk, ok) else INT_T
        return None
    if isinstance(expr, ast.BinOp):
        lt, rt = _st(expr.left), _st(expr.right)
        if isinstance(expr.op, ast.Add) and lt is not None and lt == rt and _kind_from_type(lt) in _SEQ_KINDS:
            return lt
        if isinstance(expr.op, ast.Mult):
            lk = _kind_from_type(lt) if lt is not None else None
            rk = _kind_from_type(rt) if rt is not None else None
            if lk in _SEQ_KINDS and rk in ("int", "bool") and lt is not None:
                return lt
            if rk in _SEQ_KINDS and lk in ("int", "bool") and rt is not None:
                return rt
        return _static_type_from_kind(_k(expr))
    if (
        isinstance(expr, ast.Call)
        and mod is not None
        and mod.scope is not None
        and scope_id is not None
        and scope_id in mod.scope.scopes
    ):
        ref = mod.scope.resolve_call(expr.func, scope_id)
        if not ref.is_shadowed_builtin and ref.canonical:
            c = ref.canonical
            short_c = c.removeprefix("builtins.")
            if len(expr.args) == 1 and not isinstance(expr.args[0], ast.Starred):
                if c in ("builtins.list", "builtins.sorted") and (et := _elem(expr.args[0])) is not None:
                    return ListType(et)
                if c == "builtins.tuple" and (et := _elem(expr.args[0])) is not None:
                    return TupleType((et,), homogeneous=True)
                if c in ("builtins.set", "builtins.frozenset") and (et := _elem(expr.args[0])) is not None:
                    return SetType(et) if c == "builtins.set" else FrozenSetType(et)
            if short_c in ("list.copy", "dict.copy", "set.copy") and isinstance(expr.func, ast.Attribute):
                unbound = is_unbound_container_call(expr, mod, scope_id)
                recv = (expr.args[0] if expr.args else None) if unbound else expr.func.value
                if recv is not None:
                    return _st(recv)
            if short_c == "dict.get" and isinstance(expr.func, ast.Attribute):
                unbound = is_unbound_container_call(expr, mod, scope_id)
                recv = (expr.args[0] if expr.args else None) if unbound else expr.func.value
                margs = expr.args[1:] if unbound else expr.args
                if recv is not None and len(margs) == 2 and not expr.keywords:
                    rt = _st(recv)
                    flat_rt = flatten_optional_type(rt) if rt is not None else None
                    if isinstance(flat_rt, (DictType, MappingType)) and _is_concrete_static_type(flat_rt.val):
                        dt = _st(margs[1])
                        if dt is not None and flatten_optional_type(dt) == flatten_optional_type(flat_rt.val):
                            return flatten_optional_type(flat_rt.val)
        return _resolve_call_return_static_type(expr, mod, scope_id, callgraph=callgraph, stubs=stubs)
    return None


def _infer_expr_kind(
    expr: ast.expr,
    var_types: Mapping[str, str],
    mod: ParsedModule | None,
    scope_id: int | None,
    *,
    var_static_types: Mapping[str, StaticType] | None = None,
    callgraph: CallGraph | None = None,
    stubs: StubRegistry | None = None,
) -> str | None:
    def _k(e: ast.expr) -> str | None:
        return _infer_expr_kind(
            e, var_types, mod, scope_id, var_static_types=var_static_types, callgraph=callgraph, stubs=stubs
        )

    def _elem(e: ast.expr) -> StaticType | None:
        return _iterable_elem_static_type(
            e, var_types, var_static_types, mod, scope_id, callgraph=callgraph, stubs=stubs
        )

    if isinstance(expr, ast.Name):
        k = var_types.get(expr.id)
        if k is not None:
            return k
        if var_static_types is not None and expr.id in var_static_types:
            return _kind_from_type(var_static_types[expr.id])
        return None
    if isinstance(expr, ast.Constant):
        if type(expr.value) is bool:
            return "bool"
        if type(expr.value) is int:
            return "int"
        if type(expr.value) is float:
            return "float"
        if isinstance(expr.value, str):
            return "str"
        if isinstance(expr.value, bytes):
            return "bytes"
        return "none" if expr.value is None else None
    if isinstance(expr, (ast.List, ast.ListComp)):
        return "list"
    if isinstance(expr, ast.Tuple):
        return "tuple"
    if isinstance(expr, (ast.Set, ast.SetComp)):
        return "set"
    if isinstance(expr, (ast.Dict, ast.DictComp)):
        return "dict"
    if isinstance(expr, ast.JoinedStr):
        return "str"
    if isinstance(expr, ast.Compare):
        return "bool"
    if isinstance(expr, ast.UnaryOp):
        if isinstance(expr.op, ast.Not):
            return "bool"
        if isinstance(expr.op, (ast.UAdd, ast.USub, ast.Invert)):
            ok = _k(expr.operand)
            if ok in _NUMERIC_KINDS:
                return "int" if ok == "bool" else ok
        return None
    if isinstance(expr, ast.NamedExpr):
        return _k(expr.value)
    if isinstance(expr, ast.IfExp):
        bk, ok = _k(expr.body), _k(expr.orelse)
        if bk == ok and bk is not None:
            return bk
        if bk in _NUMERIC_KINDS and ok in _NUMERIC_KINDS:
            return "float" if "float" in (bk, ok) else "int"
        return None
    if isinstance(expr, ast.BoolOp):
        ks = [_k(v) for v in expr.values]
        if ks and all(k is not None for k in ks):
            if len(set(ks)) == 1:
                return ks[0]
            if all(k in _NUMERIC_KINDS for k in ks):
                return "float" if "float" in ks else "int"
        return None
    if isinstance(expr, ast.Subscript):
        if isinstance(expr.slice, ast.Slice):
            return _k(expr.value)
        st = _infer_expr_static_type(
            expr, var_types, var_static_types, mod, scope_id, callgraph=callgraph, stubs=stubs
        )
        if st is not None:
            return _kind_from_type(st)
        vk = _k(expr.value)
        if vk == "str":
            return "str"
        if vk in ("bytes", "bytearray"):
            return "int"
        return None
    if isinstance(expr, ast.BinOp):
        lk, rk = _k(expr.left), _k(expr.right)
        if isinstance(expr.op, ast.Add):
            if lk in _SEQ_KINDS and rk in _SEQ_KINDS:
                return "sequence" if "sequence" in (lk, rk) else lk
            if lk in _NUMERIC_KINDS and rk in _NUMERIC_KINDS:
                return "float" if "float" in (lk, rk) else "int"
        elif isinstance(expr.op, ast.Mult):
            if lk in _SEQ_KINDS and rk in ("int", "bool"):
                return lk
            if rk in _SEQ_KINDS and lk in ("int", "bool"):
                return rk
            if lk in _NUMERIC_KINDS and rk in _NUMERIC_KINDS:
                return "float" if "float" in (lk, rk) else "int"
        elif isinstance(expr.op, ast.Div):
            if lk in _NUMERIC_KINDS and rk in _NUMERIC_KINDS:
                return "float"
        elif isinstance(expr.op, (ast.Sub, ast.FloorDiv, ast.Mod, ast.Pow)):
            if lk in _NUMERIC_KINDS and rk in _NUMERIC_KINDS:
                return "float" if "float" in (lk, rk) else "int"
            if isinstance(expr.op, ast.Sub) and lk in ("set", "frozenset"):
                return lk
        elif isinstance(expr.op, (ast.LShift, ast.RShift, ast.BitAnd, ast.BitOr, ast.BitXor)):
            if lk in ("int", "bool") and rk in ("int", "bool"):
                return "int"
            if isinstance(expr.op, (ast.BitAnd, ast.BitOr, ast.BitXor)) and lk in ("set", "frozenset", "dict"):
                return lk
        return None
    if (
        isinstance(expr, ast.Call)
        and mod is not None
        and mod.scope is not None
        and scope_id is not None
        and scope_id in mod.scope.scopes
    ):
        ref = mod.scope.resolve_call(expr.func, scope_id)
        if not ref.is_shadowed_builtin and ref.canonical:
            c = ref.canonical
            sc = c.removeprefix("builtins.")
            if (fixed := _CALL_RETURN_KINDS.get(c) or _CALL_RETURN_KINDS.get(sc)) is not None:
                return fixed
            if c == "builtins.abs" and len(expr.args) == 1 and not expr.keywords:
                ak = _k(expr.args[0])
                if ak in _NUMERIC_KINDS:
                    return "float" if ak == "float" else "int"
            if c == "builtins.round" and expr.args:
                ak = _k(expr.args[0])
                if ak in _NUMERIC_KINDS:
                    return "int" if (len(expr.args) == 1 and not expr.keywords) else "float"
            if c == "builtins.pow" and len(expr.args) >= 2:
                ks = [_k(a) for a in expr.args[:2]]
                if all(k in _NUMERIC_KINDS for k in ks):
                    return "float" if "float" in ks else "int"
            if c in ("builtins.min", "builtins.max") and not any(isinstance(a, ast.Starred) for a in expr.args):
                if len(expr.args) >= 2:
                    ks = [_k(a) for a in expr.args]
                    if all(k is not None for k in ks):
                        if len(set(ks)) == 1:
                            return ks[0]
                        if all(k in _NUMERIC_KINDS for k in ks):
                            return "float" if "float" in ks else "int"
                elif len(expr.args) == 1 and (et := _elem(expr.args[0])) is not None:
                    return _kind_from_type(et)
            if c == "builtins.sum" and expr.args and not isinstance(expr.args[0], ast.Starred):
                et = _elem(expr.args[0])
                ek = _kind_from_type(et) if et is not None else None
                start_k: str | None = "int"
                if len(expr.args) >= 2:
                    start_k = _k(expr.args[1])
                else:
                    for kw in expr.keywords:
                        if kw.arg == "start":
                            start_k = _k(kw.value)
                if ek in _NUMERIC_KINDS and start_k in _NUMERIC_KINDS:
                    return "float" if "float" in (ek, start_k) else "int"
            if sc == "list.pop" and isinstance(expr.func, ast.Attribute):
                unbound = is_unbound_container_call(expr, mod, scope_id)
                recv = (expr.args[0] if expr.args else None) if unbound else expr.func.value
                if recv is not None and (et := _elem(recv)) is not None:
                    return _kind_from_type(et)
        st = _infer_expr_static_type(
            expr, var_types, var_static_types, mod, scope_id, callgraph=callgraph, stubs=stubs
        )
        if st is not None:
            return _kind_from_type(st)
    return None


def _var_bigo(var: str) -> BigO:
    return BigO.from_terms([Term.from_maps(poly_exps={var: Fraction(1)})])


def _bigo_pow_int(base: BigO, exp: int) -> BigO | None:
    if exp < 0:
        return None
    if exp == 0 or base == BigO.constant():
        return BigO.constant()
    try:
        acc = BigO.constant()
        cur = base
        k = exp
        while k > 0:
            if k & 1:
                acc = acc.mul(cur)
            k >>= 1
            if k > 0:
                cur = cur.mul(cur)
        return acc
    except InvalidSpecError:
        return None


def _single_linear_var(b: BigO) -> str | None:
    if len(b.terms) != 1:
        return None
    t = b.terms[0]
    if t.exp_bases or t.log_exps or len(t.poly_exps) != 1:
        return None
    v, p = t.poly_exps[0]
    return v if p == 1 else None


def _is_unit_coeff_linear_expr(
    expr: ast.expr,
    size_map: Mapping[str, str],
    var_sizes: Mapping[str, BigO | None] | None,
    *,
    modified_vars: AbstractSet[str] | None = None,
) -> str | None:
    """Return size symbol ``w`` only if ``expr <= 1 * w + const`` (unit coefficient for ``exp_bases``)."""
    if isinstance(expr, ast.Name):
        if modified_vars is not None and expr.id in modified_vars:
            return None
        if var_sizes is not None:
            sv = var_sizes.get(expr.id)
            if sv is None or expr.id not in size_map:
                return None
            # Only trust parameter identity when variable wasn't widened past its unit param size.
            return _single_linear_var(sv) if sv == _var_bigo(size_map[expr.id]) else None
        return size_map.get(expr.id)
    if (
        isinstance(expr, ast.Call)
        and isinstance(expr.func, ast.Name)
        and expr.func.id == "len"
        and len(expr.args) == 1
        and not expr.keywords
    ):
        return _is_unit_coeff_linear_expr(
            expr.args[0], size_map, var_sizes, modified_vars=modified_vars
        )
    if isinstance(expr, ast.BinOp) and isinstance(expr.op, (ast.Add, ast.Sub)):
        if const_int(expr.right) is not None:
            return _is_unit_coeff_linear_expr(
                expr.left, size_map, var_sizes, modified_vars=modified_vars
            )
        if isinstance(expr.op, ast.Add) and const_int(expr.left) is not None:
            return _is_unit_coeff_linear_expr(
                expr.right, size_map, var_sizes, modified_vars=modified_vars
            )
    if isinstance(expr, ast.Subscript) and isinstance(expr.slice, ast.Slice):
        return _is_unit_coeff_linear_expr(
            expr.value, size_map, var_sizes, modified_vars=modified_vars
        )
    return None


def _log_of_bigo(sv: BigO) -> BigO | None:
    """Sound upper bound for ``log(sv)``."""
    if sv == BigO.constant():
        return BigO.constant()
    terms: list[Term] = []
    try:
        for t in sv.terms:
            for w, _ in t.exp_bases:
                terms.append(Term.from_maps(poly_exps={w: Fraction(1)}))
            for w, _ in t.poly_exps:
                terms.append(Term.from_maps(log_exps={w: Fraction(1)}))
            for w, _ in t.log_exps:
                terms.append(Term.from_maps(log_exps={w: Fraction(1)}))
        return BigO.from_terms(terms) if terms else BigO.constant()
    except InvalidSpecError:
        return None


def _substitute_bigo(
    bound: BigO,
    subst: Mapping[str, BigO],
    *,
    unit_linear_vars: Mapping[str, str] | None = None,
) -> BigO | None:
    """Substitute Big-O size expressions for variables in ``bound``, failing closed if unsafe."""
    if bound == BigO.constant():
        return BigO.constant()
    out_terms: list[Term] = []
    try:
        for t in bound.terms:
            # Special tightening for single-var `n log n` on a sum `a + b`: (a+b)log(a+b) = O(a log a + b log b).
            if (
                not t.exp_bases
                and len(t.poly_exps) == 1
                and len(t.log_exps) == 1
                and t.poly_exps[0][0] == t.log_exps[0][0]
            ):
                v, p = t.poly_exps[0]
                _, q = t.log_exps[0]
                sv = subst.get(v)
                if sv is None:
                    return None
                if sv == BigO.constant():
                    out_terms.append(Term.constant())
                    continue
                for st in sv.terms:
                    st_b = BigO.from_terms([st])
                    lg = _log_of_bigo(st_b)
                    if lg is None:
                        return None
                    lg_pow = _bigo_pow_frac(lg, q)
                    if lg_pow is None:
                        return None
                    part = BigO.from_terms([st.power(p)]).mul(lg_pow)
                    out_terms.extend(part.terms)
                continue

            cur = BigO.constant()
            for v, base in t.exp_bases:
                sv = subst.get(v)
                if sv is None:
                    return None
                if sv == BigO.constant():
                    continue
                # Exponential bases are sensitive to constant multipliers (2^(2n) = 4^n != O(2^n)).
                ul = unit_linear_vars.get(v) if unit_linear_vars is not None else None
                if ul is None:
                    return None
                cur = cur.mul(BigO.from_terms([Term.from_maps(exp_bases={ul: base})]))
            for v, p in t.poly_exps:
                sv = subst.get(v)
                if sv is None:
                    return None
                if sv == BigO.constant():
                    continue
                sp = _bigo_pow_frac(sv, p)
                if sp is None:
                    return None
                cur = cur.mul(sp)
            for v, q in t.log_exps:
                sv = subst.get(v)
                if sv is None:
                    return None
                if sv == BigO.constant():
                    continue
                lg = _log_of_bigo(sv)
                if lg is None:
                    return None
                lq = _bigo_pow_frac(lg, q)
                if lq is None:
                    return None
                cur = cur.mul(lq)
            out_terms.extend(cur.terms)
        return BigO.from_terms(out_terms)
    except InvalidSpecError:
        return None


def _bigo_pow_frac(base: BigO, exp: Fraction) -> BigO | None:
    if exp == 0 or base == BigO.constant():
        return BigO.constant()
    if exp < 0:
        return None
    try:
        if len(base.terms) == 1:
            return BigO.from_terms([base.terms[0].power(exp)])
        if exp.denominator == 1:
            return _bigo_pow_int(base, int(exp))
        # For positive sums, (t1 + ... + tk)^p <= k^p * (t1^p + ... + tk^p).
        return BigO.from_terms([t.power(exp) for t in base.terms])
    except InvalidSpecError:
        return None


def _min_comparable(a: BigO, b: BigO) -> BigO:
    if a <= b:
        return a
    if b <= a:
        return b
    return BigO.constant()


# ---------------------------------------------------------------------------
# Fail-closed size extractors
# ---------------------------------------------------------------------------


def _resolve_canon(
    func: ast.expr, mod: ParsedModule | None, scope_id: int | None
) -> tuple[str | None, bool]:
    """Return ``(canonical_name, is_shadowed_builtin)`` for a call target."""
    if mod is not None and mod.scope is not None and scope_id is not None and scope_id in mod.scope.scopes:
        ref = mod.scope.resolve_call(func, scope_id)
        return (ref.canonical, ref.is_shadowed_builtin)
    if isinstance(func, ast.Name):
        return (f"builtins.{func.id}", False)
    return (None, False)


def _is_provably_numeric_expr(
    node: ast.expr,
    mod: ParsedModule | None,
    scope_id: int | None,
) -> bool:
    """Return True only if ``node`` is provably a numeric scalar expression."""
    if isinstance(node, ast.Constant):
        return type(node.value) in (int, float, bool)
    if isinstance(node, (ast.Tuple, ast.Dict, ast.List, ast.Set, ast.JoinedStr)):
        return False
    if isinstance(node, ast.UnaryOp):
        if isinstance(node.op, ast.Not):
            return True
        if isinstance(node.op, (ast.UAdd, ast.USub, ast.Invert)):
            return _is_provably_numeric_expr(node.operand, mod, scope_id)
        return False
    if isinstance(node, ast.BinOp):
        if isinstance(
            node.op,
            (
                ast.Add,
                ast.Sub,
                ast.Mult,
                ast.Div,
                ast.FloorDiv,
                ast.Mod,
                ast.Pow,
                ast.BitAnd,
                ast.BitOr,
                ast.BitXor,
                ast.LShift,
                ast.RShift,
            ),
        ):
            return _is_provably_numeric_expr(node.left, mod, scope_id) and _is_provably_numeric_expr(
                node.right, mod, scope_id
            )
        return False
    if isinstance(node, ast.Name):
        if mod is not None and mod.scope is not None and scope_id is not None and scope_id in mod.scope.scopes:
            for idx, sc in enumerate(mod.scope.scope_chain(scope_id)):
                if idx > 0 and sc.scope_type == "class":
                    continue
                if node.id in sc.var_types:
                    return sc.var_types[node.id] in _NUMERIC_KINDS
                if node.id in sc.param_types:
                    return sc.param_types[node.id] in _NUMERIC_KINDS
                if node.id in sc.bindings:
                    return False
        return False
    return False


_INT_KINDS: frozenset[str] = frozenset({"int", "bool"})


def _const_real(node: ast.expr) -> int | float | None:
    """Return the numeric value of an int/float/bool literal, optionally with unary ``+``/``-``."""
    if isinstance(node, ast.Constant) and type(node.value) in (int, float, bool):
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        inner = _const_real(node.operand)
        if inner is None:
            return None
        return -inner if isinstance(node.op, ast.USub) else +inner
    return None


def _is_provably_int_expr(
    node: ast.expr,
    mod: ParsedModule | None,
    scope_id: int | None,
) -> bool:
    """Return True only if ``node`` is provably an integer (or bool) scalar expression."""
    if isinstance(node, ast.Constant):
        return type(node.value) in (int, bool)
    if isinstance(node, (ast.Tuple, ast.Dict, ast.List, ast.Set, ast.JoinedStr)):
        return False
    if isinstance(node, ast.UnaryOp):
        if isinstance(node.op, ast.Not):
            return True
        if isinstance(node.op, (ast.UAdd, ast.USub, ast.Invert)):
            return _is_provably_int_expr(node.operand, mod, scope_id)
        return False
    if isinstance(node, ast.BinOp):
        if isinstance(
            node.op,
            (
                ast.Add,
                ast.Sub,
                ast.Mult,
                ast.FloorDiv,
                ast.Mod,
                ast.BitAnd,
                ast.BitOr,
                ast.BitXor,
                ast.LShift,
                ast.RShift,
            ),
        ):
            return _is_provably_int_expr(node.left, mod, scope_id) and _is_provably_int_expr(
                node.right, mod, scope_id
            )
        if isinstance(node.op, ast.Pow):
            exp_c = const_int(node.right)
            return exp_c is not None and exp_c >= 0 and _is_provably_int_expr(node.left, mod, scope_id)
        return False
    if isinstance(node, ast.Call):
        canon, shadowed = _resolve_canon(node.func, mod, scope_id)
        return (not shadowed) and canon == "builtins.len" and len(node.args) == 1 and not node.keywords
    if isinstance(node, ast.Name):
        if mod is not None and mod.scope is not None and scope_id is not None and scope_id in mod.scope.scopes:
            for idx, sc in enumerate(mod.scope.scope_chain(scope_id)):
                if idx > 0 and sc.scope_type == "class":
                    continue
                if node.id in sc.var_types:
                    return sc.var_types[node.id] in _INT_KINDS
                if node.id in sc.param_types:
                    return sc.param_types[node.id] in _INT_KINDS
                if node.id in sc.bindings:
                    return False
        return False
    return False


def expr_size_bigo(
    expr: ast.AST,
    size_map: Mapping[str, str],
    *,
    var_sizes: Mapping[str, BigO | None] | None = None,
    mod: ParsedModule | None = None,
    scope_id: int | None = None,
    modified_vars: AbstractSet[str] | None = None,
) -> BigO | None:
    """Return a sound asymptotic upper bound on magnitude/length of ``expr``, or ``None`` if unknown."""
    if isinstance(expr, ast.Constant):
        if isinstance(expr.value, (int, float, bool, str, bytes)) or expr.value is None:
            return BigO.constant()
        return None

    if isinstance(expr, (ast.List, ast.Tuple, ast.Set)):
        acc = BigO.constant()
        for e in expr.elts:
            if isinstance(e, ast.Starred):
                sub = iter_size_bigo(
                    e.value,
                    size_map,
                    var_sizes=var_sizes,
                    mod=mod,
                    scope_id=scope_id,
                    modified_vars=modified_vars,
                )
                if sub is None:
                    return None
                acc = acc.add(sub)
        return acc

    if isinstance(expr, ast.Dict):
        acc = BigO.constant()
        for k, v in zip(expr.keys, expr.values):
            if k is None:
                sub = expr_size_bigo(
                    v,
                    size_map,
                    var_sizes=var_sizes,
                    mod=mod,
                    scope_id=scope_id,
                    modified_vars=modified_vars,
                )
                if sub is None:
                    return None
                acc = acc.add(sub)
        return acc

    if isinstance(expr, ast.Name):
        if var_sizes is not None:
            if expr.id in var_sizes:
                return var_sizes[expr.id]
        elif expr.id in size_map:
            return _var_bigo(size_map[expr.id])
        if mod is not None and mod.scope is not None and expr.id in mod.scope.immutable_constants:
            return BigO.constant()
        return None

    if isinstance(expr, ast.UnaryOp):
        if isinstance(expr.op, ast.Not):
            return BigO.constant()
        if isinstance(expr.op, (ast.UAdd, ast.USub, ast.Invert)):
            return expr_size_bigo(
                expr.operand,
                size_map,
                var_sizes=var_sizes,
                mod=mod,
                scope_id=scope_id,
                modified_vars=modified_vars,
            )
        return None

    if isinstance(expr, ast.BinOp):
        left = expr_size_bigo(
            expr.left,
            size_map,
            var_sizes=var_sizes,
            mod=mod,
            scope_id=scope_id,
            modified_vars=modified_vars,
        )
        right = expr_size_bigo(
            expr.right,
            size_map,
            var_sizes=var_sizes,
            mod=mod,
            scope_id=scope_id,
            modified_vars=modified_vars,
        )
        if isinstance(expr.op, (ast.Add, ast.Sub, ast.BitAnd, ast.BitOr, ast.BitXor)):
            if left is None or right is None:
                return None
            return left.add(right)
        if isinstance(expr.op, ast.Mult):
            if left is None or right is None:
                return None
            try:
                return left.mul(right)
            except InvalidSpecError:
                return None
        if isinstance(expr.op, ast.FloorDiv):
            if left is None:
                return None
            if _is_provably_int_expr(expr.right, mod, scope_id):
                return left
            rval = _const_real(expr.right)
            if rval is not None and abs(rval) >= 1:
                return left
            return None
        if isinstance(expr.op, ast.Div):
            if isinstance(expr.right, ast.Constant) and isinstance(expr.right.value, (int, float)) and expr.right.value != 0:
                return left
            return None
        if isinstance(expr.op, ast.Mod):
            if (
                right is not None
                and _is_provably_numeric_expr(expr.left, mod, scope_id)
                and _is_provably_numeric_expr(expr.right, mod, scope_id)
            ):
                return right
            return None
        if isinstance(expr.op, ast.Pow):
            exp_c = const_int(expr.right)
            if exp_c is not None and exp_c >= 0:
                if left is None:
                    return None
                return _bigo_pow_int(left, exp_c)
            base_c = const_int(expr.left)
            if base_c is not None:
                if base_c in (0, 1):
                    return BigO.constant()
                if base_c >= 2:
                    ul = _is_unit_coeff_linear_expr(
                        expr.right, size_map, var_sizes, modified_vars=modified_vars
                    )
                    if ul is not None:
                        try:
                            return BigO.from_terms([Term.from_maps(exp_bases={ul: Fraction(base_c)})])
                        except InvalidSpecError:
                            return None
            return None
        if isinstance(expr.op, ast.LShift):
            if left is None:
                return None
            sh_c = const_int(expr.right)
            if sh_c is not None and 0 <= sh_c <= 1024:
                return left
            ul = _is_unit_coeff_linear_expr(
                expr.right, size_map, var_sizes, modified_vars=modified_vars
            )
            if ul is not None:
                try:
                    return left.mul(BigO.from_terms([Term.from_maps(exp_bases={ul: Fraction(2)})]))
                except InvalidSpecError:
                    return None
            return None
        if isinstance(expr.op, ast.RShift):
            if left is not None and _is_provably_int_expr(expr.right, mod, scope_id):
                return left
            return None
        return None

    if isinstance(expr, ast.NamedExpr):
        return expr_size_bigo(
            expr.value,
            size_map,
            var_sizes=var_sizes,
            mod=mod,
            scope_id=scope_id,
            modified_vars=modified_vars,
        )

    if isinstance(expr, ast.IfExp):
        b = expr_size_bigo(
            expr.body,
            size_map,
            var_sizes=var_sizes,
            mod=mod,
            scope_id=scope_id,
            modified_vars=modified_vars,
        )
        o = expr_size_bigo(
            expr.orelse,
            size_map,
            var_sizes=var_sizes,
            mod=mod,
            scope_id=scope_id,
            modified_vars=modified_vars,
        )
        if b is None or o is None:
            return None
        return b.add(o)

    if isinstance(expr, ast.Subscript):
        if isinstance(expr.slice, ast.Slice):
            return expr_size_bigo(
                expr.value,
                size_map,
                var_sizes=var_sizes,
                mod=mod,
                scope_id=scope_id,
                modified_vars=modified_vars,
            )
        # Single-element indexing (`arr[i]`) is NOT bounded by `len(arr)`.
        return None

    if isinstance(expr, (ast.ListComp, ast.SetComp, ast.DictComp)):
        return _comp_size_bigo(
            expr,
            size_map,
            var_sizes=var_sizes,
            mod=mod,
            scope_id=scope_id,
            modified_vars=modified_vars,
        )

    if isinstance(expr, ast.Call):
        canon, shadowed = _resolve_canon(expr.func, mod, scope_id)
        if shadowed:
            return None
        if canon in ("builtins.len", "builtins.abs") and len(expr.args) == 1 and not expr.keywords:
            return expr_size_bigo(
                expr.args[0],
                size_map,
                var_sizes=var_sizes,
                mod=mod,
                scope_id=scope_id,
                modified_vars=modified_vars,
            )
        if canon in ("builtins.min", "builtins.max") and len(expr.args) >= 2 and not expr.keywords:
            if any(isinstance(a, ast.Starred) for a in expr.args):
                return None
            parts = [
                expr_size_bigo(
                    a,
                    size_map,
                    var_sizes=var_sizes,
                    mod=mod,
                    scope_id=scope_id,
                    modified_vars=modified_vars,
                )
                for a in expr.args
            ]
            if any(p is None for p in parts):
                return None
            non_none = [p for p in parts if p is not None]
            if canon == "builtins.min":
                best = non_none[0]
                for p in non_none[1:]:
                    if p <= best:
                        best = p
                return best
            acc = non_none[0]
            for p in non_none[1:]:
                acc = acc.add(p)
            return acc
        if canon in (
            "builtins.list",
            "builtins.tuple",
            "builtins.sorted",
            "builtins.set",
            "builtins.frozenset",
            "builtins.dict",
        ):
            if any(isinstance(a, ast.Starred) for a in expr.args) or any(kw.arg is None for kw in expr.keywords):
                return None
            if not expr.args:
                if canon == "builtins.dict":
                    return BigO.constant()
                return None if (expr.keywords or canon == "builtins.sorted") else BigO.constant()
            if len(expr.args) == 1:
                return iter_size_bigo(
                    expr.args[0],
                    size_map,
                    var_sizes=var_sizes,
                    mod=mod,
                    scope_id=scope_id,
                    modified_vars=modified_vars,
                )
            return None
        if isinstance(expr.func, ast.Attribute) and not expr.keywords:
            unbound = is_unbound_container_call(expr, mod, scope_id)
            recv = (
                expr.args[0]
                if (unbound and len(expr.args) == 1 and not isinstance(expr.args[0], ast.Starred))
                else (expr.func.value if (not unbound and not expr.args) else None)
            )
            if recv is not None and expr.func.attr in (
                "copy",
                "keys",
                "values",
                "items",
                "lower",
                "upper",
                "strip",
                "encode",
            ):
                return expr_size_bigo(
                    recv,
                    size_map,
                    var_sizes=var_sizes,
                    mod=mod,
                    scope_id=scope_id,
                    modified_vars=modified_vars,
                )
        return None

    return None


def _comp_size_bigo(
    comp: ast.ListComp | ast.SetComp | ast.DictComp | ast.GeneratorExp,
    size_map: Mapping[str, str],
    *,
    var_sizes: Mapping[str, BigO | None] | None,
    mod: ParsedModule | None,
    scope_id: int | None,
    modified_vars: AbstractSet[str] | None = None,
) -> BigO | None:
    local_sizes: dict[str, BigO | None] = (
        dict(var_sizes) if var_sizes is not None else {k: _var_bigo(v) for k, v in size_map.items()}
    )
    total = BigO.constant()
    for gi, gen in enumerate(comp.generators):
        cur_env = var_sizes if (gi == 0 and var_sizes is not None) else local_sizes
        gsz = iter_size_bigo(
            gen.iter,
            size_map,
            var_sizes=cur_env,
            mod=mod,
            scope_id=scope_id,
            modified_vars=modified_vars,
        )
        if gsz is None:
            return None
        try:
            total = total.mul(gsz)
        except InvalidSpecError:
            return None
        is_range = _is_range_call(gen.iter, mod, scope_id)
        for tname, _ in collect_target_names(gen.target):
            local_sizes[tname] = gsz if (is_range and isinstance(gen.target, ast.Name)) else None
    return total


def _is_range_call(expr: ast.expr, mod: ParsedModule | None, scope_id: int | None) -> bool:
    if not isinstance(expr, ast.Call):
        return False
    canon, shadowed = _resolve_canon(expr.func, mod, scope_id)
    return (not shadowed) and canon == "builtins.range"


def iter_size_bigo(
    iter_node: ast.expr,
    size_map: Mapping[str, str],
    *,
    var_sizes: Mapping[str, BigO | None] | None = None,
    mod: ParsedModule | None = None,
    scope_id: int | None = None,
    modified_vars: AbstractSet[str] | None = None,
) -> BigO | None:
    """Return a sound asymptotic upper bound on the iteration count of ``iter_node``, or ``None``."""
    if isinstance(iter_node, ast.GeneratorExp):
        return _comp_size_bigo(
            iter_node,
            size_map,
            var_sizes=var_sizes,
            mod=mod,
            scope_id=scope_id,
            modified_vars=modified_vars,
        )

    if isinstance(iter_node, ast.Call):
        canon, shadowed = _resolve_canon(iter_node.func, mod, scope_id)
        if shadowed:
            return None
        if canon == "builtins.range":
            if iter_node.keywords or any(isinstance(a, ast.Starred) for a in iter_node.args):
                return None
            rargs = iter_node.args
            if len(rargs) == 1:
                return expr_size_bigo(
                    rargs[0],
                    size_map,
                    var_sizes=var_sizes,
                    mod=mod,
                    scope_id=scope_id,
                    modified_vars=modified_vars,
                )
            if len(rargs) in (2, 3):
                lo = expr_size_bigo(
                    rargs[0],
                    size_map,
                    var_sizes=var_sizes,
                    mod=mod,
                    scope_id=scope_id,
                    modified_vars=modified_vars,
                )
                hi = expr_size_bigo(
                    rargs[1],
                    size_map,
                    var_sizes=var_sizes,
                    mod=mod,
                    scope_id=scope_id,
                    modified_vars=modified_vars,
                )
                if lo is None or hi is None:
                    return None
                return lo.add(hi)
            return None
        if canon in (
            "builtins.enumerate",
            "builtins.reversed",
            "builtins.sorted",
            "builtins.list",
            "builtins.tuple",
            "builtins.set",
            "builtins.frozenset",
        ):
            if any(isinstance(a, ast.Starred) for a in iter_node.args):
                return None
            if not iter_node.args:
                if canon == "builtins.enumerate":
                    for kw in iter_node.keywords:
                        if kw.arg == "iterable":
                            return iter_size_bigo(
                                kw.value,
                                size_map,
                                var_sizes=var_sizes,
                                mod=mod,
                                scope_id=scope_id,
                                modified_vars=modified_vars,
                            )
                    return None
                return BigO.constant() if canon not in ("builtins.reversed", "builtins.sorted") else None
            return iter_size_bigo(
                iter_node.args[0],
                size_map,
                var_sizes=var_sizes,
                mod=mod,
                scope_id=scope_id,
                modified_vars=modified_vars,
            )
        if canon == "builtins.zip":
            if any(isinstance(a, ast.Starred) for a in iter_node.args):
                return None
            if not iter_node.args:
                return BigO.constant()
            known = [
                s
                for a in iter_node.args
                if (
                    s := iter_size_bigo(
                        a,
                        size_map,
                        var_sizes=var_sizes,
                        mod=mod,
                        scope_id=scope_id,
                        modified_vars=modified_vars,
                    )
                )
                is not None
            ]
            if not known:
                return None
            best = known[0]
            for s in known[1:]:
                if s <= best:
                    best = s
            return best
    return expr_size_bigo(
        iter_node,
        size_map,
        var_sizes=var_sizes,
        mod=mod,
        scope_id=scope_id,
        modified_vars=modified_vars,
    )


def _iter_lower_bigo(
    iter_node: ast.expr,
    size_map: Mapping[str, str],
    var_sizes: Mapping[str, BigO | None],
    unbounded_vars: AbstractSet[str] | None,
    mod: ParsedModule,
    scope_id: int,
    *,
    param_syms: Mapping[str, SymVal] | None = None,
    pre: Any = None,
    pre_ctx: EncodeContext | None = None,
    timeout_ms: int = 1_500,
) -> BigO:
    """Compute a provably sound asymptotic lower bound on ``iter_node`` (never over-claims)."""
    if not unbounded_vars:
        return BigO.constant()

    def _param_unbounded_bigo(expr: ast.expr) -> BigO | None:
        if isinstance(expr, ast.Name) and expr.id in unbounded_vars and expr.id in size_map:
            sv = var_sizes.get(expr.id)
            expected = _var_bigo(size_map[expr.id])
            if sv == expected:
                return expected
        if (
            isinstance(expr, ast.Call)
            and len(expr.args) == 1
            and not expr.keywords
            and _resolve_canon(expr.func, mod, scope_id) == ("builtins.len", False)
        ):
            return _param_unbounded_bigo(expr.args[0])
        return None

    if isinstance(iter_node, ast.Name):
        pb = _param_unbounded_bigo(iter_node)
        return pb if pb is not None else BigO.constant()

    if isinstance(iter_node, ast.Call):
        canon, shadowed = _resolve_canon(iter_node.func, mod, scope_id)
        if shadowed:
            return BigO.constant()
        if canon == "builtins.range" and not iter_node.keywords:
            rargs = iter_node.args
            if len(rargs) == 1:
                pb = _param_unbounded_bigo(rargs[0])
                if pb is not None:
                    return pb
            elif len(rargs) == 2:
                lo_c = const_int(rargs[0])
                if lo_c is not None:
                    pb = _param_unbounded_bigo(rargs[1])
                    if pb is not None:
                        return pb
            elif len(rargs) == 3:
                lo_c = const_int(rargs[0])
                hi_c = const_int(rargs[1])
                step_c = const_int(rargs[2])
                if step_c is not None and step_c > 0 and lo_c is not None:
                    pb = _param_unbounded_bigo(rargs[1])
                    if pb is not None:
                        return pb
                if step_c is not None and step_c < 0 and hi_c is not None:
                    pb = _param_unbounded_bigo(rargs[0])
                    if pb is not None:
                        return pb
            # Suppress unused parameter warning cleanly when Z3 check isn't needed.
            del param_syms, pre, pre_ctx, timeout_ms
            return BigO.constant()
        if canon in ("builtins.enumerate", "builtins.reversed", "builtins.sorted", "builtins.list", "builtins.tuple"):
            if iter_node.args and not isinstance(iter_node.args[0], ast.Starred):
                return _iter_lower_bigo(
                    iter_node.args[0], size_map, var_sizes, unbounded_vars, mod, scope_id
                )
    return BigO.constant()


# ---------------------------------------------------------------------------
# Receiver-aware recursive expression complexity
# ---------------------------------------------------------------------------


def infer_expr_complexity(
    expr: ast.AST,
    fn: ParsedFunction,
    mod: ParsedModule,
    size_map: Mapping[str, str],
    callgraph: CallGraph,
    stubs: StubRegistry,
    *,
    var_sizes: Mapping[str, BigO | None] | None = None,
    var_types: Mapping[str, str] | None = None,
    var_static_types: Mapping[str, StaticType] | None = None,
    hints: list[Hint] | None = None,
    active: frozenset[str] = frozenset(),
    skip_call_ids: AbstractSet[int] = frozenset(),
    scope_id: int | None = None,
    target_vars: AbstractSet[str] | None = None,
    unbounded_vars: AbstractSet[str] | None = None,
    timeout_ms: int = 2_000,
    bmc_depth: int = 8,
    cfgs: Mapping[str, SSACFG] | None = None,
    callee_req_sites: dict[int, tuple[ast.Call, ParsedFunction, ParsedModule]] | None = None,
    modified_vars: AbstractSet[str] | None = None,
) -> CostBound | None:
    """Recursively compute sound asymptotic upper and lower costs of evaluating ``expr``.

    Returns ``None`` whenever any sub-expression, primitive operand, callback, or
    callee cannot be bounded statically (fail closed).
    """
    if mod.scope is None:
        return None
    scope = mod.scope
    fn_sid = id(fn.node) if scope_id is None else scope_id
    expr_mod: set[str] = set(modified_vars) if modified_vars is not None else set()
    alias_map_cache: Mapping[str, AbstractSet[str]] | None = None
    callee_mut_cache: Callable[[ast.Call], frozenset[int] | None] | None = None

    def _record_call_mutations(
        call_node: ast.Call,
        cur_types: Mapping[str, str],
        cur_sid: int,
    ) -> None:
        nonlocal alias_map_cache, callee_mut_cache
        has_mut_attr = (
            isinstance(call_node.func, ast.Attribute)
            and call_node.func.attr in MUTATING_CONTAINER_METHODS
        )
        known_mut = _is_known_container_mut_call(call_node, mod, cur_sid, cur_types)
        if not has_mut_attr and known_mut:
            return
        if alias_map_cache is None:
            alias_map_cache = build_alias_map({}, fn.node.body, include_syntactic=True)
        if has_mut_attr:
            unbound = is_unbound_container_call(call_node, mod, cur_sid)
            recv = (
                (call_node.args[0] if call_node.args else None)
                if unbound
                else call_node.func.value
            )
            rn = root_name(recv) if recv is not None else None
            if rn is not None:
                expr_mod.update(_alias_peers(rn, alias_map_cache, include_self=True))
        if not known_mut:
            if callee_mut_cache is None:
                callee_mut_cache = make_callee_mutates_fn(fn, mod, callgraph, stubs)
            for an in _callee_mutated_arg_roots(call_node, callee_mut_cache):
                expr_mod.update(_alias_peers(an, alias_map_cache, include_self=True))
    eff_sizes: Mapping[str, BigO | None] = (
        var_sizes if var_sizes is not None else {k: _var_bigo(v) for k, v in size_map.items()}
    )
    eff_cfg = lookup_cfg(fn, mod, cfgs) if (var_types is None or var_static_types is None) else None
    eff_types: Mapping[str, str] = (
        var_types if var_types is not None else _initial_var_types(fn, mod, eff_cfg)  # type: ignore[arg-type]
    )
    eff_static_types: Mapping[str, StaticType] = (
        var_static_types
        if var_static_types is not None
        else _initial_var_static_types(fn, mod, eff_cfg)  # type: ignore[arg-type]
    )
    caller_key = callgraph.key_for_function(fn)

    def _note(code: ReasonCode, msg: str, node: ast.AST, sugg: str) -> None:
        if hints is not None:
            hints.append(Hint(code, msg, SourceLocation.from_node(fn.filename, node), sugg))

    def _kind_of(
        e: ast.expr,
        cur_types: Mapping[str, str],
        cur_st: Mapping[str, StaticType],
        cur_sid: int,
    ) -> str | None:
        return _infer_expr_kind(
            e,
            cur_types,
            mod,
            cur_sid,
            var_static_types=cur_st,
            callgraph=callgraph,
            stubs=stubs,
        )

    def _eval(
        node: ast.AST,
        cur_sizes: dict[str, BigO | None],
        cur_types: dict[str, str],
        cur_st: dict[str, StaticType],
        cur_sid: int,
    ) -> CostBound | None:
        if isinstance(node, (ast.Constant, ast.Name)):
            return CostBound(BigO.constant(), BigO.constant())

        if isinstance(node, ast.NamedExpr):
            vc = _eval(node.value, cur_sizes, cur_types, cur_st, cur_sid)
            if vc is None:
                return None
            if isinstance(node.target, ast.Name):
                expr_mod.add(node.target.id)
            _update_named_expr_state(
                node,
                cur_sizes,
                cur_types,
                cur_st,
                size_map,
                mod,
                cur_sid,
                callgraph=callgraph,
                stubs=stubs,
                conditional=False,
            )
            return vc

        if isinstance(node, ast.Lambda):
            up = BigO.constant()
            lo = BigO.constant()
            for d in node.args.defaults:
                dc = _eval(d, cur_sizes, cur_types, cur_st, cur_sid)
                if dc is None:
                    return None
                up, lo = up.add(dc.upper), lo.add(dc.lower)
            for d in node.args.kw_defaults:
                if d is not None:
                    dc = _eval(d, cur_sizes, cur_types, cur_st, cur_sid)
                    if dc is None:
                        return None
                    up, lo = up.add(dc.upper), lo.add(dc.lower)
            return CostBound(up, lo)

        if isinstance(node, ast.GeneratorExp):
            # Creating a generator expression evaluates only its first iterable eagerly.
            if node.generators:
                return _eval(node.generators[0].iter, cur_sizes, cur_types, cur_st, cur_sid)
            return CostBound(BigO.constant(), BigO.constant())

        if isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp)):
            return _eval_comp(node, cur_sizes, cur_types, cur_st, cur_sid, materialize=True)

        if isinstance(node, ast.IfExp):
            tc = _eval(node.test, cur_sizes, cur_types, cur_st, cur_sid)
            b_sz, b_tp, b_st = dict(cur_sizes), dict(cur_types), dict(cur_st)
            o_sz, o_tp, o_st = dict(cur_sizes), dict(cur_types), dict(cur_st)
            bc = _eval(node.body, b_sz, b_tp, b_st, cur_sid)
            oc = _eval(node.orelse, o_sz, o_tp, o_st, cur_sid)
            if tc is None or bc is None or oc is None:
                return None
            arm_walrus = _collect_walrus_targets(node.body) | _collect_walrus_targets(node.orelse)
            if arm_walrus:
                merged_sz = _merge_var_sizes(b_sz, o_sz)
                for nm in arm_walrus:
                    cur_sizes[nm] = merged_sz.get(nm)
                    if nm in b_tp and b_tp.get(nm) == o_tp.get(nm):
                        cur_types[nm] = b_tp[nm]
                    else:
                        cur_types.pop(nm, None)
                    if nm in b_st and b_st.get(nm) == o_st.get(nm):
                        cur_st[nm] = b_st[nm]
                    else:
                        cur_st.pop(nm, None)
            return CostBound(
                upper=tc.upper.add(bc.upper).add(oc.upper),
                lower=tc.lower.add(_min_comparable(bc.lower, oc.lower)),
            )

        if isinstance(node, ast.BoolOp):
            up = BigO.constant()
            lo = BigO.constant()
            cond_sz: dict[str, BigO | None] | None = None
            cond_tp: dict[str, str] | None = None
            cond_st: dict[str, StaticType] | None = None
            joined_sz: dict[str, BigO | None] = {}
            joined_tp: dict[str, str | None] = {}
            joined_st: dict[str, StaticType | None] = {}
            cond_walrus: set[str] = set()
            for idx, val in enumerate(node.values):
                if idx == 0:
                    vc = _eval(val, cur_sizes, cur_types, cur_st, cur_sid)
                else:
                    if cond_sz is None or cond_tp is None or cond_st is None:
                        cond_sz = dict(cur_sizes)
                        cond_tp = dict(cur_types)
                        cond_st = dict(cur_st)
                    vc = _eval(val, cond_sz, cond_tp, cond_st, cur_sid)
                    for nm in _collect_walrus_targets(val):
                        if nm not in cond_walrus:
                            cond_walrus.add(nm)
                            joined_sz[nm] = cur_sizes.get(nm)
                            joined_tp[nm] = cur_types.get(nm)
                            joined_st[nm] = cur_st.get(nm)
                        old_s = joined_sz.get(nm)
                        new_s = cond_sz.get(nm)
                        joined_sz[nm] = (
                            old_s.add(new_s)
                            if (old_s is not None and new_s is not None and nm in cond_sz)
                            else None
                        )
                        if joined_tp.get(nm) != cond_tp.get(nm):
                            joined_tp[nm] = None
                        if joined_st.get(nm) != cond_st.get(nm):
                            joined_st[nm] = None
                if vc is None:
                    return None
                up = up.add(vc.upper)
                if idx == 0:
                    lo = lo.add(vc.lower)
            for nm in cond_walrus:
                cur_sizes[nm] = joined_sz[nm]
                jt = joined_tp[nm]
                if jt is not None:
                    cur_types[nm] = jt
                else:
                    cur_types.pop(nm, None)
                jst = joined_st[nm]
                if jst is not None:
                    cur_st[nm] = jst
                else:
                    cur_st.pop(nm, None)
            return CostBound(up, lo)

        if isinstance(node, ast.Compare):
            lc = _eval(node.left, cur_sizes, cur_types, cur_st, cur_sid)
            if lc is None:
                return None
            up, lo = lc.upper, lc.lower
            cond_sz_c: dict[str, BigO | None] | None = None
            cond_tp_c: dict[str, str] | None = None
            cond_st_c: dict[str, StaticType] | None = None
            joined_sz_c: dict[str, BigO | None] = {}
            joined_tp_c: dict[str, str | None] = {}
            joined_st_c: dict[str, StaticType | None] = {}
            cond_walrus_c: set[str] = set()
            for idx, (op, comp) in enumerate(zip(node.ops, node.comparators)):
                if idx == 0:
                    use_sz, use_tp, use_st = cur_sizes, cur_types, cur_st
                else:
                    if cond_sz_c is None or cond_tp_c is None or cond_st_c is None:
                        cond_sz_c = dict(cur_sizes)
                        cond_tp_c = dict(cur_types)
                        cond_st_c = dict(cur_st)
                    use_sz, use_tp, use_st = cond_sz_c, cond_tp_c, cond_st_c
                pre_comp_sz = dict(use_sz)
                pre_comp_tp = dict(use_tp)
                pre_comp_st = dict(use_st)
                cc = _eval(comp, use_sz, use_tp, use_st, cur_sid)
                if cc is None:
                    return None
                if idx > 0:
                    for nm in _collect_walrus_targets(comp):
                        if nm not in cond_walrus_c:
                            cond_walrus_c.add(nm)
                            joined_sz_c[nm] = cur_sizes.get(nm)
                            joined_tp_c[nm] = cur_types.get(nm)
                            joined_st_c[nm] = cur_st.get(nm)
                        old_s = joined_sz_c.get(nm)
                        new_s = use_sz.get(nm)
                        joined_sz_c[nm] = (
                            old_s.add(new_s)
                            if (old_s is not None and new_s is not None and nm in use_sz)
                            else None
                        )
                        if joined_tp_c.get(nm) != use_tp.get(nm):
                            joined_tp_c[nm] = None
                        if joined_st_c.get(nm) != use_st.get(nm):
                            joined_st_c[nm] = None
                up = up.add(cc.upper)
                if idx == 0:
                    lo = lo.add(cc.lower)
                if isinstance(op, (ast.In, ast.NotIn)):
                    left_expr = node.left if idx == 0 else node.comparators[idx - 1]
                    ck = _kind_of(comp, use_tp, use_st, cur_sid)
                    if ck not in _HASH_KINDS:
                        if ck in ("str", "bytes", "bytearray") and isinstance(comp, ast.Constant):
                            continue
                        msz = _elem_eq_search_bigo(
                            recv_expr=comp,
                            item_expr=left_expr,
                            is_substring=(ck in ("str", "bytes", "bytearray")),
                            fn=fn,
                            size_map=size_map,
                            cur_sizes=use_sz,
                            cur_types=use_tp,
                            cur_static_types=use_st,
                            mod=mod,
                            cur_sid=cur_sid,
                        )
                        if msz is None:
                            _note(
                                ReasonCode.COMPLEXITY_UNPROVEN,
                                f"Cannot bound membership scan `{ast.unparse(left_expr)} in {ast.unparse(comp)}` on line {node.lineno}.",
                                node,
                                "Use constant-comparable elements, flat scalar sequences with statically sized targets, or a `set`/`dict`.",
                            )
                            return None
                        up = up.add(msz)
                elif isinstance(op, (ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE)):
                    left_expr = node.left if idx == 0 else node.comparators[idx - 1]
                    lk = _kind_of(left_expr, pre_comp_tp, pre_comp_st, cur_sid)
                    rk = _kind_of(comp, use_tp, use_st, cur_sid)
                    if lk in _SCALAR_EQ_KINDS and rk in _SCALAR_EQ_KINDS:
                        continue
                    if lk == "none" or rk == "none":
                        continue
                    if lk is None or rk is None:
                        if lk in _SCALAR_EQ_KINDS or rk in _SCALAR_EQ_KINDS:
                            continue
                        _note(
                            ReasonCode.COMPLEXITY_UNPROVEN,
                            f"Cannot bound comparison `{ast.unparse(left_expr)} ... {ast.unparse(comp)}` on line {node.lineno} "
                            f"with operand types `{lk or 'unknown'}` and `{rk or 'unknown'}`.",
                            node,
                            "Annotate operands as scalar types or flat statically sized containers.",
                        )
                        return None
                    if lk in _SCALAR_EQ_KINDS or rk in _SCALAR_EQ_KINDS:
                        continue
                    if lk in _CONTAINER_KINDS and rk in _CONTAINER_KINDS:
                        if _is_empty_container_literal(left_expr) or _is_empty_container_literal(comp):
                            continue
                        l_flat = (
                            lk in ("str", "bytes", "bytearray")
                            or _is_flat_compare_expr(
                                left_expr, pre_comp_tp, pre_comp_st, mod, cur_sid, callgraph=callgraph, stubs=stubs
                            )
                        )
                        r_flat = (
                            rk in ("str", "bytes", "bytearray")
                            or _is_flat_compare_expr(
                                comp, use_tp, use_st, mod, cur_sid, callgraph=callgraph, stubs=stubs
                            )
                        )
                        if not (l_flat and r_flat):
                            _note(
                                ReasonCode.COMPLEXITY_UNPROVEN,
                                f"Cannot bound structural comparison `{ast.unparse(left_expr)} ... {ast.unparse(comp)}` "
                                f"on line {node.lineno} with potentially non-O(1) elements.",
                                node,
                                "Compare only flat scalar-element containers or strings/bytes.",
                            )
                            return None
                        lsz = expr_size_bigo(
                            left_expr,
                            size_map,
                            var_sizes=pre_comp_sz,
                            mod=mod,
                            scope_id=cur_sid,
                            modified_vars=expr_mod,
                        )
                        rsz = expr_size_bigo(
                            comp,
                            size_map,
                            var_sizes=use_sz,
                            mod=mod,
                            scope_id=cur_sid,
                            modified_vars=expr_mod,
                        )
                        if (lsz is not None and lsz == BigO.constant()) or (
                            rsz is not None and rsz == BigO.constant()
                        ):
                            continue
                        if lsz is None or rsz is None:
                            _note(
                                ReasonCode.COMPLEXITY_UNPROVEN,
                                f"Cannot bound structural comparison `{ast.unparse(left_expr)} ... {ast.unparse(comp)}` "
                                f"on line {node.lineno} without static container sizes.",
                                node,
                                "Ensure compared containers have statically bounded sizes.",
                            )
                            return None
                        if lsz <= rsz:
                            up = up.add(lsz)
                        elif rsz <= lsz:
                            up = up.add(rsz)
                        else:
                            up = up.add(lsz.add(rsz))
            for nm in cond_walrus_c:
                cur_sizes[nm] = joined_sz_c[nm]
                jt = joined_tp_c[nm]
                if jt is not None:
                    cur_types[nm] = jt
                else:
                    cur_types.pop(nm, None)
                jst = joined_st_c[nm]
                if jst is not None:
                    cur_st[nm] = jst
                else:
                    cur_st.pop(nm, None)
            return CostBound(up, lo)

        if isinstance(node, ast.Subscript):
            vc = _eval(node.value, cur_sizes, cur_types, cur_st, cur_sid)
            sc = _eval(node.slice, cur_sizes, cur_types, cur_st, cur_sid)
            if vc is None or sc is None:
                return None
            up, lo = vc.upper.add(sc.upper), vc.lower.add(sc.lower)
            if isinstance(node.slice, ast.Slice):
                vsz = expr_size_bigo(
                    node.value,
                    size_map,
                    var_sizes=cur_sizes,
                    mod=mod,
                    scope_id=cur_sid,
                    modified_vars=expr_mod,
                )
                if vsz is None:
                    _note(
                        ReasonCode.COMPLEXITY_UNPROVEN,
                        f"Cannot bound slice copy `{ast.unparse(node)}` on line {node.lineno}.",
                        node,
                        "Slice only containers with statically known sizes.",
                    )
                    return None
                up = up.add(vsz)
            return CostBound(up, lo)

        if isinstance(node, ast.Slice):
            up = BigO.constant()
            lo = BigO.constant()
            for part in (node.lower, node.upper, node.step):
                if part is not None:
                    pc = _eval(part, cur_sizes, cur_types, cur_st, cur_sid)
                    if pc is None:
                        return None
                    up, lo = up.add(pc.upper), lo.add(pc.lower)
            return CostBound(up, lo)

        if isinstance(node, ast.BinOp):
            lc = _eval(node.left, cur_sizes, cur_types, cur_st, cur_sid)
            pre_r_sizes = dict(cur_sizes)
            pre_r_types = dict(cur_types)
            pre_r_st = dict(cur_st)
            rc = _eval(node.right, cur_sizes, cur_types, cur_st, cur_sid)
            if lc is None or rc is None:
                return None
            up, lo = lc.upper.add(rc.upper), lc.lower.add(rc.lower)
            lk = _kind_of(node.left, pre_r_types, pre_r_st, cur_sid)
            rk = _kind_of(node.right, cur_types, cur_st, cur_sid)
            op_cls = classify_resource_binop(node.op, lk, rk)
            if op_cls.kind is ResourceOpKind.SCALAR_NUMERIC:
                if (
                    isinstance(node.op, ast.Pow)
                    and const_int(node.right) is None
                    and lk != "float"
                    and rk != "float"
                ):
                    _note(
                        ReasonCode.COMPLEXITY_UNPROVEN,
                        f"Variable-exponent integer power `{ast.unparse(node)}` on line {node.lineno} has unbounded bit-width cost.",
                        node,
                        "Use a constant exponent or floating-point arithmetic.",
                    )
                    return None
            elif op_cls.kind is ResourceOpKind.SCALAR_INT_BITWISE:
                if isinstance(node.op, ast.LShift) and const_int(node.right) is None:
                    _note(
                        ReasonCode.COMPLEXITY_UNPROVEN,
                        f"Variable left-shift `{ast.unparse(node)}` on line {node.lineno} has unbounded bit-width cost.",
                        node,
                        "Use a constant shift amount.",
                    )
                    return None
            elif op_cls.kind is ResourceOpKind.SEQ_CONCAT:
                lsz = expr_size_bigo(
                    node.left,
                    size_map,
                    var_sizes=pre_r_sizes,
                    mod=mod,
                    scope_id=cur_sid,
                    modified_vars=expr_mod,
                )
                rsz = expr_size_bigo(
                    node.right,
                    size_map,
                    var_sizes=cur_sizes,
                    mod=mod,
                    scope_id=cur_sid,
                    modified_vars=expr_mod,
                )
                if lsz is None or rsz is None:
                    _note(
                        ReasonCode.COMPLEXITY_UNPROVEN,
                        f"Cannot bound sequence concatenation `{ast.unparse(node)}` on line {node.lineno}.",
                        node,
                        "Concatenate sequences with statically bounded sizes.",
                    )
                    return None
                up = up.add(lsz).add(rsz)
            elif op_cls.kind is ResourceOpKind.SEQ_REPEAT:
                lsz = expr_size_bigo(
                    node.left,
                    size_map,
                    var_sizes=pre_r_sizes,
                    mod=mod,
                    scope_id=cur_sid,
                    modified_vars=expr_mod,
                )
                rsz = expr_size_bigo(
                    node.right,
                    size_map,
                    var_sizes=cur_sizes,
                    mod=mod,
                    scope_id=cur_sid,
                    modified_vars=expr_mod,
                )
                if lsz is None or rsz is None:
                    _note(
                        ReasonCode.COMPLEXITY_UNPROVEN,
                        f"Cannot bound sequence repetition `{ast.unparse(node)}` on line {node.lineno}.",
                        node,
                        "Repeat sequences by statically bounded integer sizes.",
                    )
                    return None
                try:
                    up = up.add(lsz.mul(rsz))
                except InvalidSpecError:
                    return None
            elif op_cls.kind in (ResourceOpKind.DICT_MERGE, ResourceOpKind.SET_OP):
                lsz = expr_size_bigo(
                    node.left,
                    size_map,
                    var_sizes=pre_r_sizes,
                    mod=mod,
                    scope_id=cur_sid,
                    modified_vars=expr_mod,
                )
                rsz = expr_size_bigo(
                    node.right,
                    size_map,
                    var_sizes=cur_sizes,
                    mod=mod,
                    scope_id=cur_sid,
                    modified_vars=expr_mod,
                )
                if lsz is None or rsz is None:
                    _note(
                        ReasonCode.COMPLEXITY_UNPROVEN,
                        f"Cannot bound `{op_cls.op_symbol}` expression `{ast.unparse(node)}` on line {node.lineno}.",
                        node,
                        (
                            "Apply `|` only to dicts/sets with statically bounded sizes."
                            if op_cls.kind is ResourceOpKind.DICT_MERGE or isinstance(node.op, ast.BitOr)
                            else f"Apply `{op_cls.op_symbol}` only to sets with statically bounded sizes."
                        ),
                    )
                    return None
                up = up.add(lsz.add(rsz))
            else:
                if op_cls.op_symbol == type(node.op).__name__:
                    msg = f"Cannot bound binary operator `{op_cls.op_symbol}` in `{ast.unparse(node)}` on line {node.lineno}."
                else:
                    msg = (
                        f"Cannot bound `{op_cls.op_symbol}` expression `{ast.unparse(node)}` on line {node.lineno} "
                        f"with operand types `{lk or 'unknown'}` and `{rk or 'unknown'}`."
                    )
                _note(ReasonCode.COMPLEXITY_UNPROVEN, msg, node, op_cls.suggestion)
                return None
            return CostBound(up, lo)

        if isinstance(node, ast.JoinedStr):
            up = BigO.constant()
            lo = BigO.constant()
            for part in node.values:
                if isinstance(part, ast.FormattedValue):
                    vc = _eval(part.value, cur_sizes, cur_types, cur_st, cur_sid)
                    if vc is None:
                        return None
                    up, lo = up.add(vc.upper), lo.add(vc.lower)
                    pk = _kind_of(part.value, cur_types, cur_st, cur_sid)
                    if pk == "str":
                        psz = expr_size_bigo(
                            part.value,
                            size_map,
                            var_sizes=cur_sizes,
                            mod=mod,
                            scope_id=cur_sid,
                            modified_vars=expr_mod,
                        )
                        if psz is None:
                            return None
                        up = up.add(psz)
                    elif pk not in ("bool", "float"):
                        psz = expr_size_bigo(
                            part.value,
                            size_map,
                            var_sizes=cur_sizes,
                            mod=mod,
                            scope_id=cur_sid,
                            modified_vars=expr_mod,
                        )
                        if psz is None:
                            return None
                        sq = _bigo_pow_int(psz, 2)
                        if sq is None:
                            return None
                        up = up.add(sq)
            return CostBound(up, lo)

        if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
            up = BigO.constant()
            lo = BigO.constant()
            for elt in node.elts:
                if isinstance(elt, ast.Starred):
                    ec = _eval(elt.value, cur_sizes, cur_types, cur_st, cur_sid)
                    esz = iter_size_bigo(
                        elt.value,
                        size_map,
                        var_sizes=cur_sizes,
                        mod=mod,
                        scope_id=cur_sid,
                        modified_vars=expr_mod,
                    )
                    if ec is None or esz is None:
                        return None
                    up, lo = up.add(ec.upper).add(esz), lo.add(ec.lower)
                else:
                    ec = _eval(elt, cur_sizes, cur_types, cur_st, cur_sid)
                    if ec is None:
                        return None
                    up, lo = up.add(ec.upper), lo.add(ec.lower)
            return CostBound(up, lo)

        if isinstance(node, ast.Dict):
            up = BigO.constant()
            lo = BigO.constant()
            for k, v in zip(node.keys, node.values):
                if k is None:
                    vc = _eval(v, cur_sizes, cur_types, cur_st, cur_sid)
                    vsz = expr_size_bigo(
                        v,
                        size_map,
                        var_sizes=cur_sizes,
                        mod=mod,
                        scope_id=cur_sid,
                        modified_vars=expr_mod,
                    )
                    if vc is None or vsz is None:
                        return None
                    up, lo = up.add(vc.upper).add(vsz), lo.add(vc.lower)
                else:
                    kc = _eval(k, cur_sizes, cur_types, cur_st, cur_sid)
                    vc = _eval(v, cur_sizes, cur_types, cur_st, cur_sid)
                    if kc is None or vc is None:
                        return None
                    up = up.add(kc.upper).add(vc.upper)
                    lo = lo.add(kc.lower).add(vc.lower)
            return CostBound(up, lo)

        if isinstance(node, ast.Call):
            res = _eval_call(node, cur_sizes, cur_types, cur_st, cur_sid)
            if res is not None:
                _record_call_mutations(node, cur_types, cur_sid)
            return res

        up = BigO.constant()
        lo = BigO.constant()
        for ch in ast.iter_child_nodes(node):
            cc = _eval(ch, cur_sizes, cur_types, cur_st, cur_sid)
            if cc is None:
                return None
            up, lo = up.add(cc.upper), lo.add(cc.lower)
        return CostBound(up, lo)

    def _eval_comp(
        node: ast.ListComp | ast.SetComp | ast.DictComp | ast.GeneratorExp,
        cur_sizes: dict[str, BigO | None],
        cur_types: dict[str, str],
        cur_st: dict[str, StaticType],
        cur_sid: int,
        *,
        materialize: bool,
    ) -> CostBound | None:
        del materialize
        child_sid = id(node) if id(node) in scope.scopes else cur_sid
        inner_sizes: dict[str, BigO | None] = {}
        inner_types: dict[str, str] = {}
        inner_st: dict[str, StaticType] = {}
        up = BigO.constant()
        lo = BigO.constant()
        mult_up = BigO.constant()
        mult_lo = BigO.constant()
        all_unfiltered = True
        leaked_walrus: set[str] = set()

        for gi, gen in enumerate(node.generators):
            eval_sid = cur_sid if gi == 0 else child_sid
            if gi == 0:
                ic = _eval(gen.iter, cur_sizes, cur_types, cur_st, eval_sid)
                gsz = iter_size_bigo(
                    gen.iter,
                    size_map,
                    var_sizes=cur_sizes,
                    mod=mod,
                    scope_id=eval_sid,
                    modified_vars=expr_mod,
                )
                inner_sizes = dict(cur_sizes)
                inner_types = dict(cur_types)
                inner_st = dict(cur_st)
                eval_types: Mapping[str, str] = cur_types
                eval_st: Mapping[str, StaticType] = cur_st
                eval_sizes: Mapping[str, BigO | None] = cur_sizes
            else:
                ic = _eval(gen.iter, inner_sizes, inner_types, inner_st, eval_sid)
                gsz = iter_size_bigo(
                    gen.iter,
                    size_map,
                    var_sizes=inner_sizes,
                    mod=mod,
                    scope_id=eval_sid,
                    modified_vars=expr_mod,
                )
                leaked_walrus |= _collect_walrus_targets(gen.iter)
                eval_types = inner_types
                eval_st = inner_st
                eval_sizes = inner_sizes
            if ic is None:
                return None
            if gsz is None:
                _note(
                    ReasonCode.COMPLEXITY_UNPROVEN,
                    f"Cannot bound comprehension iterable `{ast.unparse(gen.iter)}` on line {node.lineno}.",
                    node,
                    "Iterate over `range(...)` or a statically sized collection.",
                )
                return None
            try:
                up = up.add(mult_up.mul(ic.upper))
                if gi == 0:
                    lo = lo.add(ic.lower)
                mult_up = mult_up.mul(gsz)
            except InvalidSpecError:
                return None
            glo = _iter_lower_bigo(gen.iter, size_map, eval_sizes, unbounded_vars, mod, eval_sid)
            mult_lo = mult_lo.mul(glo)

            is_range = _is_range_call(gen.iter, mod, eval_sid)
            elem_st = (
                INT_T
                if is_range
                else _iterable_elem_static_type(
                    gen.iter,
                    eval_types,
                    eval_st,
                    mod,
                    eval_sid,
                    callgraph=callgraph,
                    stubs=stubs,
                )
            )
            _bind_target_static_types(gen.target, elem_st, inner_types, inner_st)
            for tname, _ in collect_target_names(gen.target):
                inner_sizes[tname] = gsz if (is_range and isinstance(gen.target, ast.Name)) else None

            for cond in gen.ifs:
                all_unfiltered = False
                fc = _eval(cond, inner_sizes, inner_types, inner_st, child_sid)
                leaked_walrus |= _collect_walrus_targets(cond)
                if fc is None:
                    return None
                try:
                    up = up.add(mult_up.mul(fc.upper))
                except InvalidSpecError:
                    return None

        if isinstance(node, ast.DictComp):
            kc = _eval(node.key, inner_sizes, inner_types, inner_st, child_sid)
            vc = _eval(node.value, inner_sizes, inner_types, inner_st, child_sid)
            leaked_walrus |= _collect_walrus_targets(node.key) | _collect_walrus_targets(node.value)
            if kc is None or vc is None:
                return None
            body_up = kc.upper.add(vc.upper)
            body_lo = kc.lower.add(vc.lower)
        else:
            ec = _eval(node.elt, inner_sizes, inner_types, inner_st, child_sid)
            leaked_walrus |= _collect_walrus_targets(node.elt)
            if ec is None:
                return None
            body_up = ec.upper
            body_lo = ec.lower

        for nm in leaked_walrus:
            cur_sizes[nm] = None
            cur_types.pop(nm, None)
            cur_st.pop(nm, None)

        try:
            up = up.add(mult_up.mul(body_up))
            if all_unfiltered:
                lo = lo.add(mult_lo.mul(body_lo))
        except InvalidSpecError:
            return None
        return CostBound(up, lo)

    def _eval_call(
        node: ast.Call,
        cur_sizes: dict[str, BigO | None],
        cur_types: dict[str, str],
        cur_st: dict[str, StaticType],
        cur_sid: int,
    ) -> CostBound | None:
        fc = _eval(node.func, cur_sizes, cur_types, cur_st, cur_sid)
        if fc is None:
            return None
        up, lo = fc.upper, fc.lower

        ref = scope.resolve_call(node.func, cur_sid)
        canon = ref.canonical
        short_canon = canon.removeprefix("builtins.") if canon else None
        unbound = is_unbound_container_call(node, mod, cur_sid)
        genexpr_idx = 1 if unbound else 0

        for idx, arg in enumerate(node.args):
            # When a consumer eagerly drives a GeneratorExp argument, evaluate its full iteration cost.
            if (
                idx == genexpr_idx
                and isinstance(arg, ast.GeneratorExp)
                and not ref.is_shadowed_builtin
                and (canon in _GENEXPR_CONSUMERS or short_canon in _GENEXPR_CONSUMERS)
            ):
                gc = _eval_comp(arg, cur_sizes, cur_types, cur_st, cur_sid, materialize=True)
                if gc is None:
                    return None
                up = up.add(gc.upper)
                if canon not in ("builtins.any", "builtins.all"):
                    lo = lo.add(gc.lower)
                continue
            inner_arg = arg.value if isinstance(arg, ast.Starred) else arg
            ac = _eval(inner_arg, cur_sizes, cur_types, cur_st, cur_sid)
            if ac is None:
                return None
            up, lo = up.add(ac.upper), lo.add(ac.lower)

        for kw in node.keywords:
            kc = _eval(kw.value, cur_sizes, cur_types, cur_st, cur_sid)
            if kc is None:
                return None
            up, lo = up.add(kc.upper), lo.add(kc.lower)

        if id(node) in skip_call_ids:
            return CostBound(up, lo)

        if ref.is_shadowed_builtin:
            _note(
                ReasonCode.SHADOWED_BUILTIN,
                f"Call `{ast.unparse(node)}` shadows a builtin on line {node.lineno}.",
                node,
                "Avoid shadowing builtin names inside verified functions.",
            )
            return None

        def _apply_stub_complexity(stub_entry: StubEntry, sbound: BigO) -> CostBound | None:
            if sbound == BigO.constant():
                if callee_req_sites is not None and stub_entry.function.get_guarantees(GuaranteeKind.REQUIRES):
                    callee_req_sites[id(node)] = (node, stub_entry.function, mod)
                return CostBound(up, lo)
            mapped = _substitute_stub_bound(
                node,
                stub_entry.function,
                sbound,
                mod,
                cur_sid,
                size_map,
                cur_sizes,
                modified_vars=expr_mod,
            )
            if mapped is None:
                _note(
                    ReasonCode.COMPLEXITY_UNPROVEN,
                    f"Could not map argument sizes for stubbed call `{stub_entry.canonical_name}` on line {node.lineno}.",
                    node,
                    "Ensure call arguments are statically sized.",
                )
                return None
            if callee_req_sites is not None and stub_entry.function.get_guarantees(GuaranteeKind.REQUIRES):
                callee_req_sites[id(node)] = (node, stub_entry.function, mod)
            return CostBound(up.add(mapped), lo)

        # 0. Non-builtin user stubs declaring `@complexity` override primitive specs.
        user_stub = stubs.lookup(canon) if (stubs is not None and canon is not None) else None
        if user_stub is not None and user_stub.precedence_tier != "builtin":
            user_sbound = select_strictest_complexity(
                user_stub.get(GuaranteeKind.COMPLEXITY), target_vars=target_vars
            )
            if user_sbound is not None:
                return _apply_stub_complexity(user_stub, user_sbound)

        # 1. Built-in / stdlib primitive table from `cost_model.py` (receiver-aware).
        pspec = lookup_primitive_cost_spec(canon)
        if pspec is not None and canon is not None:
            if any(
                kw.arg in pspec.callback_kwargs
                and not (isinstance(kw.value, ast.Constant) and kw.value.value is None)
                for kw in node.keywords
                if kw.arg
            ):
                _note(
                    ReasonCode.COMPLEXITY_UNPROVEN,
                    f"Callback keyword argument in `{ast.unparse(node)}` on line {node.lineno} cannot be bounded statically.",
                    node,
                    "Remove the callback keyword or replace with an explicit loop.",
                )
                return None
            if pspec.bound is None or pspec.size_source == "unknown":
                _note(
                    ReasonCode.COMPLEXITY_UNPROVEN,
                    f"Call `{canon}` on line {node.lineno} has data-dependent complexity.",
                    node,
                    "Use an operation with a statically bounded cost model.",
                )
                return None
            if any(isinstance(a, ast.Starred) for a in node.args) or any(
                kw.arg is None for kw in node.keywords
            ):
                _note(
                    ReasonCode.STAR_ARGS,
                    f"Variadic arguments to `{canon}` on line {node.lineno} cannot be bounded statically.",
                    node,
                    "Pass explicit positional arguments.",
                )
                return None

            recv_expr: ast.expr | None = (
                (node.args[0] if node.args else None)
                if unbound
                else (node.func.value if isinstance(node.func, ast.Attribute) else None)
            )
            pos_args = node.args[1:] if unbound else node.args

            if pspec.size_source == "numeric_sum":
                if not _is_numeric_sum_call(
                    pos_args=pos_args,
                    keywords=node.keywords,
                    fn=fn,
                    cur_types=cur_types,
                    cur_static_types=cur_st,
                    mod=mod,
                    cur_sid=cur_sid,
                ):
                    _note(
                        ReasonCode.COMPLEXITY_UNPROVEN,
                        (
                            f"Call `{ast.unparse(node)}` on line {node.lineno} cannot use the "
                            f"linear `sum()` rule without provably numeric summands and start value."
                        ),
                        node,
                        "Sequence concatenation via `sum(..., [])` is quadratic; use a numeric iterable/start or an explicit loop.",
                    )
                    return None

            if pspec.size_source == "all_args":
                if node.keywords and not pspec.accepts_entry_kwargs:
                    _note(
                        ReasonCode.COMPLEXITY_UNPROVEN,
                        f"Could not determine operand size for `{ast.unparse(node)}` on line {node.lineno}.",
                        node,
                        "Ensure the receiver or input argument derives from statically sized parameters.",
                    )
                    return None
                short_canon = canon.removeprefix("builtins.")
                is_iter_builtin = canon in _ITERABLE_ARG0_BUILTINS or short_canon in _ITERABLE_ARG0_BUILTINS
                mapped = BigO.constant()
                for arg in pos_args:
                    s_arg = (
                        iter_size_bigo(
                            arg,
                            size_map,
                            var_sizes=cur_sizes,
                            mod=mod,
                            scope_id=cur_sid,
                            modified_vars=expr_mod,
                        )
                        if is_iter_builtin
                        else expr_size_bigo(
                            arg,
                            size_map,
                            var_sizes=cur_sizes,
                            mod=mod,
                            scope_id=cur_sid,
                            modified_vars=expr_mod,
                        )
                    )
                    if s_arg is None:
                        _note(
                            ReasonCode.COMPLEXITY_UNPROVEN,
                            f"Could not determine operand size for `{ast.unparse(node)}` on line {node.lineno}.",
                            node,
                            "Ensure the receiver or input argument derives from statically sized parameters.",
                        )
                        return None
                    inst = _substitute_bigo(pspec.bound, {"n": s_arg})
                    if inst is None:
                        return None
                    mapped = mapped.add(inst)
                up = up.add(mapped)
                return CostBound(up, lo)

            op_sz = _primitive_operand_size(
                canon=canon,
                spec=pspec,
                fn=fn,
                recv_expr=recv_expr,
                pos_args=pos_args,
                keywords=node.keywords,
                size_map=size_map,
                cur_sizes=cur_sizes,
                cur_types=cur_types,
                cur_static_types=cur_st,
                mod=mod,
                cur_sid=cur_sid,
                modified_vars=expr_mod,
            )
            if op_sz is None:
                _note(
                    ReasonCode.COMPLEXITY_UNPROVEN,
                    f"Could not determine operand size for `{ast.unparse(node)}` on line {node.lineno}.",
                    node,
                    "Ensure the receiver or input argument derives from statically sized parameters.",
                )
                return None
            mapped = _substitute_bigo(pspec.bound, {"n": op_sz})
            if mapped is None:
                return None
            up = up.add(mapped)
            if canon in ("builtins.sorted", "list.sort", "builtins.list.sort", "builtins.sum"):
                lo_target = recv_expr if pspec.size_source == "self" else (pos_args[0] if pos_args else None)
                if lo_target is not None:
                    lo_sz = _iter_lower_bigo(lo_target, size_map, cur_sizes, unbounded_vars, mod, cur_sid)
                    if lo_sz != BigO.constant():
                        lo_mapped = _substitute_bigo(pspec.bound, {"n": lo_sz})
                        if lo_mapped is not None:
                            lo = lo.add(lo_mapped)
            return CostBound(up, lo)

        # 2. Workspace function call (same module or cross-module via callgraph).
        callee_key: str | None = None
        if ref.local_func_node_id is not None:
            loc_fn = mod.functions_by_id.get(ref.local_func_node_id)
            if loc_fn is not None:
                callee_key = callgraph.key_for_function(loc_fn)
        elif canon is not None:
            ck = callgraph.canonical_to_key.get(canon, canon)
            if ck in callgraph.functions:
                callee_key = ck

        if callee_key is not None and callee_key in callgraph.functions:
            callee_fn, callee_mod = callgraph.functions[callee_key]
            if callee_key == caller_key or callee_key in active:
                _note(
                    ReasonCode.COMPLEXITY_UNPROVEN,
                    f"Recursive/mutually recursive call to `{callee_fn.qualname}` on line {node.lineno} cannot be expanded.",
                    node,
                    f"Annotate `{callee_fn.qualname}` with an explicit `@complexity(...)` specification.",
                )
                return None

            cspecs = callee_fn.get_guarantees(GuaranteeKind.COMPLEXITY)
            cbound = select_strictest_complexity(cspecs, target_vars=target_vars)
            if cbound is not None:
                mapped = _substitute_callee_bound(
                    node,
                    callee_fn,
                    cbound,
                    mod,
                    cur_sid,
                    size_map,
                    cur_sizes,
                    modified_vars=expr_mod,
                )
                if mapped is None:
                    _note(
                        ReasonCode.COMPLEXITY_UNPROVEN,
                        f"Could not substitute argument sizes into `@complexity({cbound})` of `{callee_fn.qualname}` on line {node.lineno}.",
                        node,
                        "Pass statically sized non-variadic arguments matching the callee's complexity variables.",
                    )
                    return None
                if callee_req_sites is not None and callee_fn.get_guarantees(GuaranteeKind.REQUIRES):
                    callee_req_sites[id(node)] = (node, callee_fn, callee_mod)
                return CostBound(up.add(mapped), lo)

            if callee_fn.is_private and callee_mod.filename == mod.filename and callee_mod.scope is not None:
                sub_active = active | {callee_key}
                callee_smap = build_size_var_map(callee_fn, target_vars=None)
                callee_cfg = lookup_cfg(callee_fn, callee_mod, cfgs)
                if unsupported_cfg_hints(callee_cfg):
                    return None
                if callgraph.is_recursive(callee_key):
                    sub = _infer_recursive_complexity(
                        fn=callee_fn,
                        mod=callee_mod,
                        cfg=callee_cfg,
                        cfgs=cfgs,
                        size_map=callee_smap,
                        callgraph=callgraph,
                        stubs=stubs,
                        timeout_ms=timeout_ms,
                        bmc_depth=bmc_depth,
                        hints=[],
                        active=sub_active,
                        target_vars=None,
                        unbounded_params=None,
                    )
                else:
                    sub = infer_stmts_complexity(
                        callee_fn.node.body,
                        fn=callee_fn,
                        mod=callee_mod,
                        size_map=callee_smap,
                        callgraph=callgraph,
                        stubs=stubs,
                        timeout_ms=timeout_ms,
                        bmc_depth=bmc_depth,
                        hints=[],
                        cfg=callee_cfg,
                        cfgs=cfgs,
                        active=sub_active,
                        target_vars=None,
                        unbounded_vars=None,
                    )
                if sub is None:
                    _note(
                        ReasonCode.COMPLEXITY_UNPROVEN,
                        f"Could not infer time complexity of private helper `{callee_fn.qualname}` called on line {node.lineno}.",
                        node,
                        f"Annotate `{callee_fn.qualname}` with `@complexity(...)`.",
                    )
                    return None
                mapped_up = _substitute_callee_bound(
                    node,
                    callee_fn,
                    sub.upper,
                    mod,
                    cur_sid,
                    size_map,
                    cur_sizes,
                    modified_vars=expr_mod,
                )
                if mapped_up is None:
                    return None
                if callee_req_sites is not None and callee_fn.get_guarantees(GuaranteeKind.REQUIRES):
                    callee_req_sites[id(node)] = (node, callee_fn, callee_mod)
                return CostBound(up.add(mapped_up), lo)

            _note(
                ReasonCode.MISSING_CALLEE_SPEC,
                f"Callee `{callee_fn.qualname}` called on line {node.lineno} lacks `@complexity`.",
                node,
                f"Annotate `{callee_fn.qualname}` with `@complexity(...)`.",
            )
            return None

        # 3. External stub lookup (supporting stacked `@complexity` specs + arg substitution).
        if user_stub is not None:
            sbound = select_strictest_complexity(
                user_stub.get(GuaranteeKind.COMPLEXITY), target_vars=target_vars
            )
            if sbound is not None:
                return _apply_stub_complexity(user_stub, sbound)
            _note(
                ReasonCode.MISSING_CALLEE_SPEC,
                f"Stub `{user_stub.canonical_name}` lacks a `@complexity` annotation.",
                node,
                f"Add `@complexity(...)` to `{user_stub.canonical_name}` in its `.guarantees.pyi` stub.",
            )
            return None

        if ref.kind == "builtin" and canon and normalize_exc_name(canon) in BUILTIN_EXCEPTION_NAMES:
            return CostBound(up, lo)

        _note(
            ReasonCode.DYNAMIC_CALL if canon is None else ReasonCode.MISSING_CALLEE_SPEC,
            f"Unresolved or unstubbed call `{ast.unparse(node)}` on line {node.lineno} has unknown complexity.",
            node,
            "Annotate the callee or provide a `.guarantees.pyi` stub with `@complexity`.",
        )
        return None

    return _eval(expr, dict(eff_sizes), dict(eff_types), dict(eff_static_types), fn_sid)


_NUMERIC_SUM_KINDS: frozenset[str] = _NUMERIC_KINDS
_SCALAR_EQ_KINDS: frozenset[str] = frozenset({"int", "float", "bool", "None", "none"})
_NUMERIC_SUM_PASSTHROUGH_CALLS: frozenset[str] = frozenset(
    {
        "builtins.reversed",
        "builtins.sorted",
        "builtins.iter",
        "builtins.list",
        "builtins.tuple",
        "builtins.set",
        "builtins.frozenset",
    }
)


def _numeric_elem_kind_from_static_type(t: StaticType) -> str | None:
    inner = flatten_optional_type(t)
    if isinstance(inner, BytesType):
        return "int"
    if isinstance(inner, (EmptyListType, EmptyDictType)):
        return "int"
    if isinstance(inner, (ListType, SequenceType, SetType, FrozenSetType)):
        return _kind_from_type(inner.elem) if isinstance(inner.elem, (IntType, FloatType, BoolType)) else None
    if isinstance(inner, (DictType, MappingType)):
        return _kind_from_type(inner.key) if isinstance(inner.key, (IntType, FloatType, BoolType)) else None
    if isinstance(inner, TupleType):
        if not inner.elems:
            return "int"
        if all(isinstance(e, (IntType, FloatType, BoolType)) for e in inner.elems):
            return "float" if any(isinstance(e, FloatType) for e in inner.elems) else "int"
    return None


def _iterable_numeric_elem_kind(
    expr: ast.expr,
    *,
    param_elem_kinds: Mapping[str, str],
    modified_vars: AbstractSet[str],
    cur_types: Mapping[str, str],
    mod: ParsedModule,
    cur_sid: int,
    depth: int = 0,
) -> str | None:
    if depth > 6:
        return None
    if isinstance(expr, ast.Constant) and isinstance(expr.value, bytes):
        return "int"
    if isinstance(expr, ast.Name):
        if cur_types.get(expr.id) == "bytes":
            return "int"
        if expr.id not in modified_vars:
            return param_elem_kinds.get(expr.id)
        return None
    if isinstance(expr, ast.Subscript) and isinstance(expr.slice, ast.Slice):
        return _iterable_numeric_elem_kind(
            expr.value,
            param_elem_kinds=param_elem_kinds,
            modified_vars=modified_vars,
            cur_types=cur_types,
            mod=mod,
            cur_sid=cur_sid,
            depth=depth + 1,
        )
    if isinstance(expr, (ast.List, ast.Tuple, ast.Set)):
        if not expr.elts:
            return "int"
        if any(isinstance(e, ast.Starred) for e in expr.elts):
            return None
        kinds = [_infer_expr_kind(e, cur_types, mod, cur_sid) for e in expr.elts]
        if all(k in _NUMERIC_SUM_KINDS for k in kinds):
            return "float" if "float" in kinds else "int"
        return None
    if isinstance(expr, (ast.ListComp, ast.SetComp, ast.GeneratorExp)):
        comp_types = dict(cur_types)
        comp_sid = id(expr) if (mod.scope is not None and id(expr) in mod.scope.scopes) else cur_sid
        comp_modified = set(modified_vars)
        for gi, gen in enumerate(expr.generators):
            iter_sid = cur_sid if gi == 0 else comp_sid
            ek = _iterable_numeric_elem_kind(
                gen.iter,
                param_elem_kinds=param_elem_kinds,
                modified_vars=comp_modified,
                cur_types=comp_types,
                mod=mod,
                cur_sid=iter_sid,
                depth=depth + 1,
            )
            for tname, _ in collect_target_names(gen.target):
                comp_modified.add(tname)
                comp_types.pop(tname, None)
            if isinstance(gen.target, ast.Name) and ek is not None:
                comp_types[gen.target.id] = ek
        elt_kind = _infer_expr_kind(expr.elt, comp_types, mod, comp_sid)
        return elt_kind if elt_kind in _NUMERIC_SUM_KINDS else None
    if isinstance(expr, ast.Call) and mod.scope is not None:
        cref = mod.scope.resolve_call(expr.func, cur_sid)
        if cref.is_shadowed_builtin:
            return None
        if cref.canonical == "builtins.range":
            return "int"
        if (
            cref.canonical in _NUMERIC_SUM_PASSTHROUGH_CALLS
            and len(expr.args) == 1
            and not isinstance(expr.args[0], ast.Starred)
            and not any(kw.arg is None or kw.arg == "key" for kw in expr.keywords)
        ):
            return _iterable_numeric_elem_kind(
                expr.args[0],
                param_elem_kinds=param_elem_kinds,
                modified_vars=modified_vars,
                cur_types=cur_types,
                mod=mod,
                cur_sid=cur_sid,
                depth=depth + 1,
            )
        if cref.canonical in ("list.copy", "builtins.list.copy", "set.copy", "builtins.set.copy"):
            unbound = is_unbound_container_call(expr, mod, cur_sid)
            recv = (
                expr.args[0]
                if (unbound and expr.args)
                else (expr.func.value if isinstance(expr.func, ast.Attribute) else None)
            )
            if recv is not None and not isinstance(recv, ast.Starred):
                return _iterable_numeric_elem_kind(
                    recv,
                    param_elem_kinds=param_elem_kinds,
                    modified_vars=modified_vars,
                    cur_types=cur_types,
                    mod=mod,
                    cur_sid=cur_sid,
                    depth=depth + 1,
                )
    return None


def _is_numeric_sum_call(
    *,
    pos_args: Sequence[ast.expr],
    keywords: Sequence[ast.keyword],
    fn: ParsedFunction,
    cur_types: Mapping[str, str],
    cur_static_types: Mapping[str, StaticType] | None = None,
    mod: ParsedModule,
    cur_sid: int,
) -> bool:
    """Return True only when ``sum(iterable, start=0)`` has numeric start and element types."""
    if not pos_args or len(pos_args) > 2:
        return False
    start_kws = [kw.value for kw in keywords if kw.arg == "start"]
    if len(start_kws) > 1 or any(kw.arg != "start" for kw in keywords):
        return False
    if len(pos_args) == 2 and start_kws:
        return False
    start_expr = pos_args[1] if len(pos_args) == 2 else (start_kws[0] if start_kws else None)
    if start_expr is not None:
        if (
            _infer_expr_kind(
                start_expr, cur_types, mod, cur_sid, var_static_types=cur_static_types
            )
            not in _NUMERIC_SUM_KINDS
        ):
            return False
    ann_sid = annotation_scope_id(fn.node, mod.scope)
    param_elem_kinds: dict[str, str] = {}
    for arg in explicit_param_nodes(fn):
        if arg.annotation is None:
            continue
        pt = parse_type_annotation(arg.annotation, scope=mod.scope, scope_id=ann_sid)
        ek = _numeric_elem_kind_from_static_type(pt)
        if ek is not None:
            param_elem_kinds[arg.arg] = ek
    modified_vars = collect_modified_vars(fn.node.body)
    return (
        _iterable_numeric_elem_kind(
            pos_args[0],
            param_elem_kinds=param_elem_kinds,
            modified_vars=modified_vars,
            cur_types=cur_types,
            mod=mod,
            cur_sid=cur_sid,
        )
        is not None
    )


def _fn_param_static_types(fn: ParsedFunction, mod: ParsedModule) -> dict[str, StaticType]:
    ann_sid = annotation_scope_id(fn.node, mod.scope)
    out: dict[str, StaticType] = {}
    for arg in explicit_param_nodes(fn):
        if arg.annotation is not None:
            out[arg.arg] = parse_type_annotation(arg.annotation, scope=mod.scope, scope_id=ann_sid)
    return out


def _is_empty_container_literal(expr: ast.expr) -> bool:
    if isinstance(expr, (ast.List, ast.Tuple, ast.Set)):
        return not expr.elts
    if isinstance(expr, ast.Dict):
        return not expr.keys
    return False


def _is_flat_compare_static_type(st: StaticType) -> bool:
    if isinstance(st, OptionalType):
        return _is_flat_compare_static_type(st.inner)
    if isinstance(st, (EmptyListType, EmptyDictType, StrType, BytesType)):
        return True
    if isinstance(st, (ListType, SequenceType, SetType, FrozenSetType)):
        return is_scalar_eq_type(st.elem)
    if isinstance(st, (DictType, MappingType)):
        return is_scalar_eq_type(st.key) and is_scalar_eq_type(st.val)
    if isinstance(st, TupleType):
        return all(is_scalar_eq_type(e) for e in st.elems)
    return False


def _is_flat_compare_expr(
    expr: ast.expr,
    cur_types: Mapping[str, str],
    cur_st: Mapping[str, StaticType],
    mod: ParsedModule,
    cur_sid: int,
    *,
    callgraph: CallGraph | None = None,
    stubs: StubRegistry | None = None,
) -> bool:
    st = _infer_expr_static_type(
        expr, cur_types, cur_st, mod, cur_sid, callgraph=callgraph, stubs=stubs
    )
    return st is not None and _is_flat_compare_static_type(st)


def _elem_eq_search_bigo(
    *,
    recv_expr: ast.expr,
    item_expr: ast.expr,
    is_substring: bool,
    fn: ParsedFunction,
    size_map: Mapping[str, str],
    cur_sizes: Mapping[str, BigO | None],
    cur_types: Mapping[str, str],
    cur_static_types: Mapping[str, StaticType] | None = None,
    mod: ParsedModule,
    cur_sid: int,
    modified_vars: AbstractSet[str] | None = None,
) -> BigO | None:
    s_self = expr_size_bigo(
        recv_expr,
        size_map,
        var_sizes=cur_sizes,
        mod=mod,
        scope_id=cur_sid,
        modified_vars=modified_vars,
    )
    if s_self is None:
        return None
    eq_kind = classify_elem_eq_cost(
        recv_expr,
        item_expr,
        is_substring=is_substring,
        fn_scope_id=id(fn.node),
        cur_scope_id=cur_sid,
        mod_scope=mod.scope,
        param_types=_fn_param_static_types(fn, mod),
        modified_vars=collect_modified_vars(fn.node.body),
        expr_is_scalar=lambda e, sid: _infer_expr_kind(
            e, cur_types, mod, sid, var_static_types=cur_static_types
        )
        in _SCALAR_EQ_KINDS,
        expr_is_int=lambda e, sid: _infer_expr_kind(
            e, cur_types, mod, sid, var_static_types=cur_static_types
        )
        == "int",
        expr_is_char_seq=lambda e, sid: _infer_expr_kind(
            e, cur_types, mod, sid, var_static_types=cur_static_types
        )
        in ("str", "bytes", "bytearray"),
    )
    if eq_kind is ElemEqCostKind.CONST:
        return s_self
    if eq_kind is ElemEqCostKind.LINEAR_ARG0:
        s_item = expr_size_bigo(
            item_expr,
            size_map,
            var_sizes=cur_sizes,
            mod=mod,
            scope_id=cur_sid,
            modified_vars=modified_vars,
        )
        if s_item is None:
            return None
        try:
            return s_self.add(s_self.mul(s_item))
        except InvalidSpecError:
            return None
    return None


def _primitive_operand_size(
    *,
    canon: str,
    spec: PrimitiveCostSpec,
    fn: ParsedFunction,
    recv_expr: ast.expr | None,
    pos_args: Sequence[ast.expr],
    keywords: Sequence[ast.keyword],
    size_map: Mapping[str, str],
    cur_sizes: Mapping[str, BigO | None],
    cur_types: Mapping[str, str],
    cur_static_types: Mapping[str, StaticType] | None = None,
    mod: ParsedModule,
    cur_sid: int,
    modified_vars: AbstractSet[str] | None = None,
) -> BigO | None:
    def _sz(e: ast.expr, *, iterable: bool = False) -> BigO | None:
        if iterable:
            return iter_size_bigo(
                e,
                size_map,
                var_sizes=cur_sizes,
                mod=mod,
                scope_id=cur_sid,
                modified_vars=modified_vars,
            )
        return expr_size_bigo(
            e,
            size_map,
            var_sizes=cur_sizes,
            mod=mod,
            scope_id=cur_sid,
            modified_vars=modified_vars,
        )

    short_canon = canon.removeprefix("builtins.")
    is_iter_builtin = canon in _ITERABLE_ARG0_BUILTINS or short_canon in _ITERABLE_ARG0_BUILTINS
    size_source = spec.size_source
    if size_source == "const":
        return BigO.constant()
    if size_source == "self":
        return _sz(recv_expr) if recv_expr is not None else None
    if size_source == "arg0":
        arg0_res = resolve_primitive_arg0(spec, pos_args, keywords)
        if arg0_res.status is Arg0ResolutionStatus.OMITTED_DEFAULT:
            return BigO.constant()
        if arg0_res.status is Arg0ResolutionStatus.UNRESOLVED or arg0_res.expr is None:
            return None
        return _sz(arg0_res.expr, iterable=is_iter_builtin)
    if size_source == "numeric_sum":
        if not pos_args:
            return None
        return _sz(pos_args[0], iterable=is_iter_builtin)
    if size_source == "all_args":
        if keywords and not spec.accepts_entry_kwargs:
            return None
        acc = BigO.constant()
        for arg in pos_args:
            s_arg = _sz(arg, iterable=is_iter_builtin)
            if s_arg is None:
                return None
            acc = acc.add(s_arg)
        return acc
    if size_source == "self_plus_all_args":
        if recv_expr is None:
            return None
        if keywords and not spec.accepts_entry_kwargs:
            return None
        if short_canon == "dict.update" and len(pos_args) > 1:
            return None
        acc = _sz(recv_expr)
        if acc is None:
            return None
        for arg in pos_args:
            s_arg = _sz(arg, iterable=is_iter_builtin)
            if s_arg is None:
                return None
            acc = acc.add(s_arg)
        return acc
    if size_source == "self_strip_arg0":
        if recv_expr is None or len(pos_args) > 1 or keywords:
            return None
        s_self = _sz(recv_expr)
        if s_self is None:
            return None
        if not pos_args or (isinstance(pos_args[0], ast.Constant) and pos_args[0].value is None):
            return s_self
        s_chars = _sz(pos_args[0])
        if s_chars is None:
            return None
        try:
            return s_self.add(s_chars).add(s_self.mul(s_chars))
        except InvalidSpecError:
            return None
    if size_source == "self_prefix_arg0":
        if recv_expr is None or not pos_args or keywords:
            return None
        s_self = _sz(recv_expr)
        if s_self is None:
            return None
        p_kind = _infer_expr_kind(
            pos_args[0], cur_types, mod, cur_sid, var_static_types=cur_static_types
        )
        if p_kind == "str":
            return s_self
        s_pref = _sz(pos_args[0])
        if s_pref is None:
            return None
        try:
            return s_self.add(s_pref).add(s_self.mul(s_pref))
        except InvalidSpecError:
            return None
    if size_source == "arg0_or_const":
        if len(pos_args) >= 2:
            # Comparing two scalar numbers is O(1); comparing sequences takes up to their length.
            kinds = [
                _infer_expr_kind(a, cur_types, mod, cur_sid, var_static_types=cur_static_types)
                for a in pos_args
            ]
            if all(k in _NUMERIC_KINDS for k in kinds):
                return BigO.constant()
            scalar_cmp_types = (IntType, FloatType, BoolType, NoneType)
            for a in pos_args:
                st = _infer_expr_static_type(a, cur_types, cur_static_types, mod, cur_sid)
                if st is None or isinstance(st, (UnknownType, TopType)):
                    return None
                if isinstance(st, (StrType, BytesType) + scalar_cmp_types):
                    continue
                if isinstance(st, EmptyListType):
                    continue
                if isinstance(st, (ListType, SequenceType, SetType, FrozenSetType)):
                    if not isinstance(st.elem, scalar_cmp_types):
                        return None
                elif isinstance(st, TupleType):
                    if any(not isinstance(e, scalar_cmp_types) for e in st.elems):
                        return None
                else:
                    return None
            sizes = [_sz(a) for a in pos_args]
            if any(s is None for s in sizes):
                return None
            acc = BigO.constant()
            for s in sizes:
                assert s is not None
                acc = acc.add(s)
            return acc
        if len(pos_args) == 1:
            return _sz(pos_args[0], iterable=True)
        return None
    if size_source == "pop_method":
        if keywords or len(pos_args) > 1:
            return None
        if not pos_args or const_int(pos_args[0]) == -1:
            return BigO.constant()
        return _sz(recv_expr) if recv_expr is not None else None
    if size_source == "self_plus_arg0":
        if recv_expr is None or len(pos_args) != 1 or keywords:
            return None
        s_self = _sz(recv_expr)
        s_arg = _sz(pos_args[0], iterable=is_iter_builtin)
        return s_self.add(s_arg) if (s_self is not None and s_arg is not None) else None
    if size_source == "self_times_arg0":
        if recv_expr is None or not pos_args or keywords:
            return None
        s_self = _sz(recv_expr)
        s_arg = _sz(pos_args[0])
        if s_self is None or s_arg is None:
            return None
        try:
            return s_self.mul(s_arg)
        except InvalidSpecError:
            return None
    if size_source == "self_times_arg0_plus_arg1":
        if (
            recv_expr is None
            or len(pos_args) < 2
            or len(pos_args) > 3
            or any(kw.arg != "count" for kw in keywords)
            or (len(pos_args) == 3 and keywords)
        ):
            return None
        s_self = _sz(recv_expr)
        s_arg0 = _sz(pos_args[0])
        s_arg1 = _sz(pos_args[1])
        if s_self is None or s_arg0 is None or s_arg1 is None:
            return None
        try:
            return s_self.mul(s_arg0.add(s_arg1)).add(s_arg0)
        except InvalidSpecError:
            return None
    if size_source == "self_elem_eq_arg0":
        max_pos = list_search_max_pos_args(canon)
        if recv_expr is None or keywords or not (1 <= len(pos_args) <= max_pos):
            return None
        return _elem_eq_search_bigo(
            recv_expr=recv_expr,
            item_expr=pos_args[0],
            is_substring=False,
            fn=fn,
            size_map=size_map,
            cur_sizes=cur_sizes,
            cur_types=cur_types,
            cur_static_types=cur_static_types,
            mod=mod,
            cur_sid=cur_sid,
            modified_vars=modified_vars,
        )
    return None


def _substitute_callee_bound(
    call_node: ast.Call,
    callee_fn: ParsedFunction,
    cbound: BigO,
    caller_mod: ParsedModule,
    caller_sid: int,
    size_map: Mapping[str, str],
    cur_sizes: Mapping[str, BigO | None],
    *,
    modified_vars: AbstractSet[str] | None = None,
) -> BigO | None:
    if cbound == BigO.constant():
        return BigO.constant()
    expr_map, err = bind_call_arg_exprs(
        call_node, callee_fn, caller_mod=caller_mod, caller_scope_id=caller_sid
    )
    if expr_map is None or err is not None:
        return None
    callee_smap = build_size_var_map(callee_fn, target_vars=cbound.variables())
    subst: dict[str, BigO] = {}
    unit_vars: dict[str, str] = {}
    for pname, (arg_expr, is_default) in expr_map.items():
        cvar = callee_smap.get(pname, pname)
        if cvar not in cbound.variables():
            continue
        if is_default:
            asz = expr_size_bigo(arg_expr, {}, var_sizes={})
        else:
            asz = expr_size_bigo(
                arg_expr,
                size_map,
                var_sizes=cur_sizes,
                mod=caller_mod,
                scope_id=caller_sid,
                modified_vars=modified_vars,
            )
            ul = _is_unit_coeff_linear_expr(
                arg_expr, size_map, cur_sizes, modified_vars=modified_vars
            )
            if ul is not None:
                unit_vars[cvar] = ul
        if asz is None:
            return None
        subst[cvar] = subst[cvar].add(asz) if cvar in subst else asz
    return _substitute_bigo(cbound, subst, unit_linear_vars=unit_vars)


def _substitute_stub_bound(
    call_node: ast.Call,
    stub_fn: ParsedFunction,
    sbound: BigO,
    caller_mod: ParsedModule,
    caller_sid: int,
    size_map: Mapping[str, str],
    cur_sizes: Mapping[str, BigO | None],
    *,
    modified_vars: AbstractSet[str] | None = None,
) -> BigO | None:
    # First try exact parameter mapping on the stub signature.
    mapped = _substitute_callee_bound(
        call_node,
        stub_fn,
        sbound,
        caller_mod,
        caller_sid,
        size_map,
        cur_sizes,
        modified_vars=modified_vars,
    )
    if mapped is not None:
        return mapped
    # Single-variable `n` stub fallback: require exact single-operand size (receiver for method, else arg0).
    if sbound.variables() == frozenset({"n"}):
        unbound = is_unbound_container_call(call_node, caller_mod, caller_sid)
        if stub_fn.has_implicit_receiver():
            recv = (
                (call_node.args[0] if call_node.args else None)
                if unbound
                else (call_node.func.value if isinstance(call_node.func, ast.Attribute) else None)
            )
            if recv is not None:
                rsz = expr_size_bigo(
                    recv,
                    size_map,
                    var_sizes=cur_sizes,
                    mod=caller_mod,
                    scope_id=caller_sid,
                    modified_vars=modified_vars,
                )
                if rsz is not None:
                    ul = _is_unit_coeff_linear_expr(
                        recv, size_map, cur_sizes, modified_vars=modified_vars
                    )
                    return _substitute_bigo(sbound, {"n": rsz}, unit_linear_vars={"n": ul} if ul else None)
        elif len(call_node.args) == 1 and not isinstance(call_node.args[0], ast.Starred):
            asz = iter_size_bigo(
                call_node.args[0],
                size_map,
                var_sizes=cur_sizes,
                mod=caller_mod,
                scope_id=caller_sid,
                modified_vars=modified_vars,
            )
            if asz is not None:
                ul = _is_unit_coeff_linear_expr(
                    call_node.args[0], size_map, cur_sizes, modified_vars=modified_vars
                )
                return _substitute_bigo(sbound, {"n": asz}, unit_linear_vars={"n": ul} if ul else None)
    return None


# ---------------------------------------------------------------------------
# Statement-level complexity with loop-growth and full clause coverage
# ---------------------------------------------------------------------------


def _alias_peers(
    name: str,
    alias_map: Mapping[str, AbstractSet[str]],
    *,
    include_self: bool = True,
) -> set[str]:
    """Return variables transitively sharing an alias origin with ``name``."""
    origins = alias_map.get(name)
    if not origins:
        return {name} if include_self else set()
    peers: set[str] = {name} if include_self else set()
    dirty: set[str] = set(origins) | {name}
    changed = True
    while changed:
        changed = False
        for var, var_origins in alias_map.items():
            if var != name and var not in peers and (var_origins & dirty):
                peers.add(var)
                dirty.update(var_origins)
                dirty.add(var)
                changed = True
    return peers


def _is_known_container_mut_call(
    expr: ast.Call,
    mod: ParsedModule,
    scope_id: int,
    var_types: Mapping[str, str],
) -> bool:
    """Return True when ``expr`` is a builtin mutating method on a known mutable container."""
    if not isinstance(expr.func, ast.Attribute) or expr.func.attr not in MUTATING_CONTAINER_METHODS:
        return False
    if is_unbound_container_call(expr, mod, scope_id):
        return True
    return (
        isinstance(expr.func.value, ast.Name)
        and var_types.get(expr.func.value.id) in ("list", "dict", "set", "bytearray")
    )


def _callee_mutated_arg_roots(
    call: ast.Call,
    callee_mut: Callable[[ast.Call], frozenset[int] | None],
) -> list[str]:
    """Return root variable names of arguments that ``call`` may mutate per ``callee_mut``."""
    mut_idxs = callee_mut(call)
    roots: list[str] = []
    if mut_idxs is None:
        for arg in call.args:
            r = root_name(arg.value if isinstance(arg, ast.Starred) else arg)
            if r is not None:
                roots.append(r)
        for kw in call.keywords:
            r = root_name(kw.value)
            if r is not None:
                roots.append(r)
    else:
        for idx in mut_idxs:
            if 0 <= idx < len(call.args):
                arg = call.args[idx]
                r = root_name(arg.value if isinstance(arg, ast.Starred) else arg)
                if r is not None:
                    roots.append(r)
    return roots


def _is_irrefutable_pattern(pattern: ast.pattern) -> bool:
    """Return True if ``pattern`` matches every possible runtime value."""
    if isinstance(pattern, ast.MatchAs):
        return pattern.pattern is None or _is_irrefutable_pattern(pattern.pattern)
    if isinstance(pattern, ast.MatchOr):
        return any(_is_irrefutable_pattern(p) for p in pattern.patterns)
    return False


def _is_match_exhaustive(cases: Sequence[ast.match_case]) -> bool:
    """Return True if ``cases`` contains an unguarded irrefutable pattern."""
    return any(c.guard is None and _is_irrefutable_pattern(c.pattern) for c in cases)


def _intersect_mappings(maps: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Return the exact key-value intersection across ``maps``."""
    if not maps:
        return {}
    first = maps[0]
    if len(maps) == 1:
        return dict(first)
    return {k: v for k, v in first.items() if all(k in m and m[k] == v for m in maps[1:])}


_NON_GROWING_MUT_METHODS: frozenset[str] = frozenset(
    {"clear", "pop", "popitem", "remove", "discard", "reverse", "sort"}
)
_MUTABLE_CONTAINER_KINDS: frozenset[str] = frozenset({"list", "dict", "set", "bytearray"})


def _is_elem_preserving_container_call(
    call: ast.Call,
    recv_st: StaticType | None,
    env_types: Mapping[str, str],
    env_st: Mapping[str, StaticType],
    mod: ParsedModule | None,
    scope_id: int | None,
    *,
    callgraph: CallGraph | None,
    stubs: StubRegistry | None,
) -> bool:
    """Return True when a mutating method call preserves ``recv_st`` element types."""
    if not isinstance(call.func, ast.Attribute) or recv_st is None:
        return False
    attr = call.func.attr
    if attr in _NON_GROWING_MUT_METHODS:
        return True
    unbound = (
        mod is not None
        and scope_id is not None
        and is_unbound_container_call(call, mod, scope_id)
    )
    args = call.args[1:] if unbound else call.args
    if call.keywords:
        return False
    flat = flatten_optional_type(recv_st)
    if isinstance(flat, ListType):
        elem = flatten_optional_type(flat.elem)
        if not _is_concrete_static_type(elem):
            return False
        if attr == "append" and len(args) == 1:
            at = _infer_expr_static_type(
                args[0], env_types, env_st, mod, scope_id, callgraph=callgraph, stubs=stubs
            )
            return at is not None and flatten_optional_type(at) == elem
        if attr == "insert" and len(args) == 2:
            at = _infer_expr_static_type(
                args[1], env_types, env_st, mod, scope_id, callgraph=callgraph, stubs=stubs
            )
            return at is not None and flatten_optional_type(at) == elem
        if attr == "extend" and len(args) == 1:
            et = _iterable_elem_static_type(
                args[0], env_types, env_st, mod, scope_id, callgraph=callgraph, stubs=stubs
            )
            return et is not None and flatten_optional_type(et) == elem
    elif isinstance(flat, SetType):
        elem = flatten_optional_type(flat.elem)
        if not _is_concrete_static_type(elem):
            return False
        if attr == "add" and len(args) == 1:
            at = _infer_expr_static_type(
                args[0], env_types, env_st, mod, scope_id, callgraph=callgraph, stubs=stubs
            )
            return at is not None and flatten_optional_type(at) == elem
        if attr == "update" and args:
            for a in args:
                et = _iterable_elem_static_type(
                    a, env_types, env_st, mod, scope_id, callgraph=callgraph, stubs=stubs
                )
                if et is None or flatten_optional_type(et) != elem:
                    return False
            return True
    return False


def _is_elem_preserving_subscript_store(
    recv_st: StaticType | None,
    slice_expr: ast.expr,
    rhs: ast.expr,
    env_types: Mapping[str, str],
    env_st: Mapping[str, StaticType],
    mod: ParsedModule | None,
    scope_id: int | None,
    *,
    callgraph: CallGraph | None,
    stubs: StubRegistry | None,
) -> bool:
    if recv_st is None:
        return False
    flat = flatten_optional_type(recv_st)
    if isinstance(flat, ListType):
        elem = flatten_optional_type(flat.elem)
        if not _is_concrete_static_type(elem):
            return False
        if isinstance(slice_expr, ast.Slice):
            et = _iterable_elem_static_type(
                rhs, env_types, env_st, mod, scope_id, callgraph=callgraph, stubs=stubs
            )
            return et is not None and flatten_optional_type(et) == elem
        vt = _infer_expr_static_type(
            rhs, env_types, env_st, mod, scope_id, callgraph=callgraph, stubs=stubs
        )
        return vt is not None and flatten_optional_type(vt) == elem
    if isinstance(flat, DictType) and not isinstance(slice_expr, ast.Slice):
        kt_exp = flatten_optional_type(flat.key)
        vt_exp = flatten_optional_type(flat.val)
        if not _is_concrete_static_type(kt_exp) or not _is_concrete_static_type(vt_exp):
            return False
        kt = _infer_expr_static_type(
            slice_expr, env_types, env_st, mod, scope_id, callgraph=callgraph, stubs=stubs
        )
        vt = _infer_expr_static_type(
            rhs, env_types, env_st, mod, scope_id, callgraph=callgraph, stubs=stubs
        )
        return (
            kt is not None
            and vt is not None
            and flatten_optional_type(kt) == kt_exp
            and flatten_optional_type(vt) == vt_exp
        )
    return False


def _augassign_result_type(
    lk: str | None,
    lst: StaticType | None,
    op: ast.operator,
    rk: str | None,
    rst: StaticType | None,
    rhs_expr: ast.expr,
    env_types: Mapping[str, str],
    env_st: Mapping[str, StaticType],
    mod: ParsedModule | None,
    scope_id: int | None,
    *,
    callgraph: CallGraph | None,
    stubs: StubRegistry | None,
) -> tuple[str | None, StaticType | None]:
    """Compute the preserved ``(kind, StaticType)`` of ``lhs <op>= rhs``."""
    if lk is None:
        return (None, None)
    if isinstance(op, ast.Add):
        if lk in ("int", "bool") and rk in ("int", "bool"):
            return ("int", INT_T)
        if (lk == "float" and rk in _NUMERIC_KINDS) or (lk in ("int", "bool") and rk == "float"):
            return ("float", FLOAT_T)
        if lk == "list":
            if isinstance(lst, ListType):
                et = _iterable_elem_static_type(
                    rhs_expr, env_types, env_st, mod, scope_id, callgraph=callgraph, stubs=stubs
                )
                if et is not None and flatten_optional_type(et) == flatten_optional_type(lst.elem):
                    return ("list", lst)
                if rk == "list" and rst is not None and rst == lst:
                    return ("list", lst)
            return ("list", None)
        if lk == "bytearray":
            return ("bytearray", lst if (lst is not None and rst == lst) else None)
        if lk in ("str", "bytes") and rk == lk:
            return (lk, lst if (lst is not None and rst == lst) else None)
        if lk == "tuple" and rk == "tuple":
            if isinstance(lst, TupleType) and lst.homogeneous and rst == lst:
                return ("tuple", lst)
            return ("tuple", None)
        return (None, None)
    if isinstance(op, ast.Sub):
        if lk in ("int", "bool") and rk in ("int", "bool"):
            return ("int", INT_T)
        if (lk == "float" and rk in _NUMERIC_KINDS) or (lk in ("int", "bool") and rk == "float"):
            return ("float", FLOAT_T)
        if lk == "set" and rk in ("set", "frozenset"):
            return ("set", lst if (lst is not None and rst == lst) else None)
        return (None, None)
    if isinstance(op, ast.Mult):
        if lk in ("int", "bool") and rk in ("int", "bool"):
            return ("int", INT_T)
        if (lk == "float" and rk in _NUMERIC_KINDS) or (lk in ("int", "bool") and rk == "float"):
            return ("float", FLOAT_T)
        if lk in _SEQ_KINDS and rk in ("int", "bool"):
            if lk == "tuple" and not (isinstance(lst, TupleType) and lst.homogeneous):
                return ("tuple", None)
            return (lk, lst)
        return (None, None)
    if isinstance(op, (ast.FloorDiv, ast.Mod)):
        if lk in ("int", "bool") and rk in ("int", "bool"):
            return ("int", INT_T)
        if (lk == "float" and rk in _NUMERIC_KINDS) or (lk in ("int", "bool") and rk == "float"):
            return ("float", FLOAT_T)
        return (None, None)
    if isinstance(op, ast.Div):
        if lk in _NUMERIC_KINDS and rk in _NUMERIC_KINDS:
            return ("float", FLOAT_T)
        return (None, None)
    if isinstance(op, ast.Pow):
        if (lk == "float" and rk in _NUMERIC_KINDS) or (lk in ("int", "bool") and rk == "float"):
            return ("float", FLOAT_T)
        if lk in ("int", "bool") and rk in ("int", "bool"):
            ec = const_int(rhs_expr)
            if ec is not None and ec >= 0:
                return ("int", INT_T)
            return (None, None)
        return (None, None)
    if isinstance(op, (ast.BitOr, ast.BitAnd, ast.BitXor)):
        if lk in ("int", "bool") and rk in ("int", "bool"):
            return ("int", INT_T)
        if isinstance(op, ast.BitOr) and lk == "dict" and rk == "dict":
            return ("dict", lst if (lst is not None and rst == lst) else None)
        if lk == "set" and rk in ("set", "frozenset"):
            return ("set", lst if (lst is not None and rst == lst) else None)
        return (None, None)
    if isinstance(op, (ast.LShift, ast.RShift)):
        if lk in ("int", "bool") and rk in ("int", "bool"):
            return ("int", INT_T)
        return (None, None)
    return (None, None)


def _preserved_region_types(
    stmts: Sequence[ast.stmt],
    base_types: Mapping[str, str],
    base_static_types: Mapping[str, StaticType],
    mod: ParsedModule | None,
    scope_id: int | None,
    *,
    alias_map: Mapping[str, AbstractSet[str]] | None = None,
    callee_mut: Callable[[ast.Call], frozenset[int] | None] | None = None,
    callgraph: CallGraph | None = None,
    stubs: StubRegistry | None = None,
) -> tuple[dict[str, str], dict[str, StaticType]]:
    """Compute the greatest-fixpoint ``(types, static_types)`` preserved across ``stmts``."""
    kept_types = dict(base_types)
    kept_st = dict(base_static_types)
    base_keys = frozenset(base_types) | frozenset(base_static_types)
    eff_alias = alias_map if alias_map is not None else {}
    changed = True
    infer_locals = False
    local_types: dict[str, str] = {}
    local_st: dict[str, StaticType] = {}
    local_bad_types: set[str] = set()
    local_bad_st: set[str] = set()
    local_changed = False

    def _poison_local_both(nm: str, env_t: dict[str, str], env_s: dict[str, StaticType]) -> None:
        nonlocal local_changed
        if nm not in local_bad_types:
            local_bad_types.add(nm)
            local_changed = True
        if nm not in local_bad_st:
            local_bad_st.add(nm)
            local_changed = True
        if local_types.pop(nm, None) is not None:
            local_changed = True
        if local_st.pop(nm, None) is not None:
            local_changed = True
        env_t.pop(nm, None)
        env_s.pop(nm, None)

    def _poison_local_st(nm: str, env_s: dict[str, StaticType]) -> None:
        nonlocal local_changed
        if nm not in local_bad_st:
            local_bad_st.add(nm)
            local_changed = True
        if local_st.pop(nm, None) is not None:
            local_changed = True
        env_s.pop(nm, None)

    def _drop_both(nm: str, env_t: dict[str, str], env_s: dict[str, StaticType]) -> None:
        nonlocal changed
        if nm in base_keys:
            if nm in kept_types:
                kept_types.pop(nm, None)
                changed = True
            if nm in kept_st:
                kept_st.pop(nm, None)
                changed = True
            env_t.pop(nm, None)
            env_s.pop(nm, None)
        elif infer_locals:
            _poison_local_both(nm, env_t, env_s)

    def _drop_st(nm: str, env_s: dict[str, StaticType]) -> None:
        nonlocal changed
        if nm in base_keys:
            if nm in kept_st:
                kept_st.pop(nm, None)
                changed = True
            env_s.pop(nm, None)
        elif infer_locals:
            _poison_local_st(nm, env_s)

    def _drop_st_with_aliases(rn: str, env_s: dict[str, StaticType]) -> None:
        for peer in _alias_peers(rn, eff_alias, include_self=True):
            _drop_st(peer, env_s)

    def _check_single_bind(
        nm: str,
        rk: str | None,
        rst: StaticType | None,
        env_t: dict[str, str],
        env_s: dict[str, StaticType],
    ) -> None:
        nonlocal local_changed
        if nm not in base_keys:
            if not infer_locals:
                return
            flat_r = (
                flatten_optional_type(rst)
                if (rst is not None and _is_concrete_static_type(rst))
                else None
            )
            if nm not in local_bad_types:
                if rk is None:
                    _poison_local_both(nm, env_t, env_s)
                    return
                if nm in local_types:
                    if local_types[nm] != rk:
                        _poison_local_both(nm, env_t, env_s)
                        return
                else:
                    local_types[nm] = rk
                    env_t[nm] = rk
                    local_changed = True
            if nm not in local_bad_st:
                if flat_r is None:
                    _poison_local_st(nm, env_s)
                elif nm in local_st:
                    if local_st[nm] != flat_r:
                        _poison_local_st(nm, env_s)
                else:
                    local_st[nm] = flat_r
                    env_s[nm] = flat_r
                    local_changed = True
            return
        if nm in kept_types:
            if rk is None or rk != kept_types[nm]:
                _drop_both(nm, env_t, env_s)
                return
        elif nm in kept_st:
            _drop_st(nm, env_s)
            return
        if nm in kept_st:
            flat_r = flatten_optional_type(rst) if (rst is not None and _is_concrete_static_type(rst)) else None
            if flat_r is None or flat_r != kept_st[nm]:
                _drop_st(nm, env_s)

    def _infer_pair(
        expr: ast.expr, env_t: Mapping[str, str], env_s: Mapping[str, StaticType]
    ) -> tuple[str | None, StaticType | None]:
        rk = _infer_expr_kind(
            expr, env_t, mod, scope_id, var_static_types=env_s, callgraph=callgraph, stubs=stubs
        )
        rst = _infer_expr_static_type(
            expr, env_t, env_s, mod, scope_id, callgraph=callgraph, stubs=stubs
        )
        return (rk, rst)

    def _walk_expr(expr: ast.AST | None, env_t: dict[str, str], env_s: dict[str, StaticType]) -> None:
        if expr is None:
            return
        if isinstance(expr, ast.Lambda):
            for d in expr.args.defaults:
                _walk_expr(d, env_t, env_s)
            for d in expr.args.kw_defaults:
                _walk_expr(d, env_t, env_s)
            return
        if isinstance(expr, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            return
        if isinstance(expr, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            inner_t = dict(env_t)
            inner_s = dict(env_s)
            for gi, gen in enumerate(expr.generators):
                src_t = env_t if gi == 0 else inner_t
                src_s = env_s if gi == 0 else inner_s
                _walk_expr(gen.iter, src_t, src_s)
                elem_st = (
                    INT_T
                    if _is_range_call(gen.iter, mod, scope_id)
                    else _iterable_elem_static_type(
                        gen.iter, src_t, src_s, mod, scope_id, callgraph=callgraph, stubs=stubs
                    )
                )
                _bind_target_static_types(gen.target, elem_st, inner_t, inner_s)
                for cond in gen.ifs:
                    _walk_expr(cond, inner_t, inner_s)
            if isinstance(expr, ast.DictComp):
                _walk_expr(expr.key, inner_t, inner_s)
                _walk_expr(expr.value, inner_t, inner_s)
            else:
                _walk_expr(expr.elt, inner_t, inner_s)
            return
        if isinstance(expr, ast.NamedExpr):
            _walk_expr(expr.value, env_t, env_s)
            rk, rst = _infer_pair(expr.value, env_t, env_s)
            _check_single_bind(expr.target.id, rk, rst, env_t, env_s)
            return
        if isinstance(expr, ast.Call):
            if isinstance(expr.func, ast.Attribute) and expr.func.attr in MUTATING_CONTAINER_METHODS:
                unbound = (
                    mod is not None
                    and scope_id is not None
                    and is_unbound_container_call(expr, mod, scope_id)
                )
                recv = (expr.args[0] if expr.args else None) if unbound else expr.func.value
                rn = root_name(recv) if recv is not None else None
                if rn is not None:
                    recv_st = env_s.get(rn)
                    rk = env_t.get(rn)
                    if rk not in _MUTABLE_CONTAINER_KINDS and not unbound:
                        _drop_st_with_aliases(rn, env_s)
                    elif not _is_elem_preserving_container_call(
                        expr, recv_st, env_t, env_s, mod, scope_id, callgraph=callgraph, stubs=stubs
                    ):
                        _drop_st_with_aliases(rn, env_s)
            if callee_mut is not None and not (
                mod is not None
                and scope_id is not None
                and _is_known_container_mut_call(expr, mod, scope_id, env_t)
            ):
                for an in _callee_mutated_arg_roots(expr, callee_mut):
                    _drop_st_with_aliases(an, env_s)
        for ch in ast.iter_child_nodes(expr):
            _walk_expr(ch, env_t, env_s)

    def _handle_non_name_target(
        tgt: ast.expr, rhs: ast.expr | None, env_t: dict[str, str], env_s: dict[str, StaticType]
    ) -> None:
        if isinstance(tgt, ast.Subscript):
            _walk_expr(tgt.value, env_t, env_s)
            _walk_expr(tgt.slice, env_t, env_s)
            rn = root_name(tgt.value)
            if rn is not None:
                rk = env_t.get(rn)
                if rk is not None and rk not in _MUTABLE_CONTAINER_KINDS:
                    _drop_both(rn, env_t, env_s)
                elif rhs is None or not _is_elem_preserving_subscript_store(
                    env_s.get(rn),
                    tgt.slice,
                    rhs,
                    env_t,
                    env_s,
                    mod,
                    scope_id,
                    callgraph=callgraph,
                    stubs=stubs,
                ):
                    _drop_st_with_aliases(rn, env_s)
            return
        _walk_expr(tgt, env_t, env_s)
        for nm, _ in collect_target_names(tgt):
            _drop_both(nm, env_t, env_s)

    def _walk_stmts(body: Sequence[ast.stmt], env_t: dict[str, str], env_s: dict[str, StaticType]) -> None:
        for stmt in body:
            if isinstance(stmt, ast.Assign):
                _walk_expr(stmt.value, env_t, env_s)
                if len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
                    rk, rst = _infer_pair(stmt.value, env_t, env_s)
                    _check_single_bind(stmt.targets[0].id, rk, rst, env_t, env_s)
                else:
                    for tgt in stmt.targets:
                        _handle_non_name_target(tgt, stmt.value, env_t, env_s)
            elif isinstance(stmt, ast.AnnAssign):
                if stmt.value is not None:
                    _walk_expr(stmt.value, env_t, env_s)
                    if isinstance(stmt.target, ast.Name):
                        rk, rst = _infer_pair(stmt.value, env_t, env_s)
                        _check_single_bind(stmt.target.id, rk, rst, env_t, env_s)
                    else:
                        _handle_non_name_target(stmt.target, stmt.value, env_t, env_s)
                elif isinstance(stmt.target, ast.Name):
                    if mod is not None and mod.scope is not None:
                        ann_st = parse_type_annotation(stmt.annotation, scope=mod.scope, scope_id=scope_id)
                        ak = _kind_from_type(ann_st)
                        ast_flat = (
                            flatten_optional_type(ann_st) if _is_concrete_static_type(ann_st) else None
                        )
                    else:
                        ak, ast_flat = None, None
                    _check_single_bind(stmt.target.id, ak, ast_flat, env_t, env_s)
                else:
                    _handle_non_name_target(stmt.target, None, env_t, env_s)
            elif isinstance(stmt, ast.AugAssign):
                _walk_expr(stmt.value, env_t, env_s)
                if isinstance(stmt.target, ast.Name):
                    nm = stmt.target.id
                    lk = env_t.get(nm)
                    lst = env_s.get(nm)
                    rk, rst = _infer_pair(stmt.value, env_t, env_s)
                    res_k, res_st = _augassign_result_type(
                        lk,
                        lst,
                        stmt.op,
                        rk,
                        rst,
                        stmt.value,
                        env_t,
                        env_s,
                        mod,
                        scope_id,
                        callgraph=callgraph,
                        stubs=stubs,
                    )
                    _check_single_bind(nm, res_k, res_st, env_t, env_s)
                else:
                    _handle_non_name_target(stmt.target, None, env_t, env_s)
            elif isinstance(stmt, (ast.For, ast.AsyncFor)):
                _walk_expr(stmt.iter, env_t, env_s)
                is_rng = isinstance(stmt, ast.For) and _is_range_call(stmt.iter, mod, scope_id)
                elem_st = (
                    INT_T
                    if is_rng
                    else _iterable_elem_static_type(
                        stmt.iter, env_t, env_s, mod, scope_id, callgraph=callgraph, stubs=stubs
                    )
                )
                elem_k = _kind_from_type(elem_st) if elem_st is not None else None
                if isinstance(stmt.target, ast.Name):
                    _check_single_bind(stmt.target.id, elem_k, elem_st, env_t, env_s)
                else:
                    for nm, _ in collect_target_names(stmt.target):
                        _drop_both(nm, env_t, env_s)
                body_t = dict(env_t)
                body_s = dict(env_s)
                inner_mod = collect_modified_vars(
                    stmt.body,
                    alias_map=eff_alias,
                    callee_mutates_arg=callee_mut,
                    mod=mod,
                    scope_id=scope_id,
                )
                bound_t: dict[str, str] = {}
                bound_s: dict[str, StaticType] = {}
                _bind_target_static_types(stmt.target, elem_st, bound_t, bound_s)
                for nm, _ in collect_target_names(stmt.target):
                    if nm not in inner_mod:
                        if nm in bound_t:
                            body_t[nm] = bound_t[nm]
                        else:
                            body_t.pop(nm, None)
                        if nm in bound_s:
                            body_s[nm] = bound_s[nm]
                        else:
                            body_s.pop(nm, None)
                _walk_stmts(stmt.body, body_t, body_s)
                for nm in list(env_t):
                    if nm not in kept_types:
                        env_t.pop(nm, None)
                for nm in list(env_s):
                    if nm not in kept_st:
                        env_s.pop(nm, None)
                _walk_stmts(stmt.orelse, env_t, env_s)
            elif isinstance(stmt, ast.While):
                _walk_expr(stmt.test, env_t, env_s)
                _walk_stmts(stmt.body, env_t, env_s)
                _walk_stmts(stmt.orelse, env_t, env_s)
            elif isinstance(stmt, ast.If):
                _walk_expr(stmt.test, env_t, env_s)
                _walk_stmts(stmt.body, env_t, env_s)
                _walk_stmts(stmt.orelse, env_t, env_s)
            elif isinstance(stmt, (ast.With, ast.AsyncWith)):
                for item in stmt.items:
                    _walk_expr(item.context_expr, env_t, env_s)
                    if item.optional_vars is not None:
                        for nm, _ in collect_target_names(item.optional_vars):
                            _drop_both(nm, env_t, env_s)
                _walk_stmts(stmt.body, env_t, env_s)
            elif isinstance(stmt, (ast.Try, ast.TryStar)):
                _walk_stmts(stmt.body, env_t, env_s)
                for h in stmt.handlers:
                    _walk_expr(h.type, env_t, env_s)
                    if h.name is not None:
                        _drop_both(h.name, env_t, env_s)
                    _walk_stmts(h.body, env_t, env_s)
                _walk_stmts(stmt.orelse, env_t, env_s)
                _walk_stmts(stmt.finalbody, env_t, env_s)
            elif isinstance(stmt, ast.Match):
                _walk_expr(stmt.subject, env_t, env_s)
                for case in stmt.cases:
                    for pname, _ in collect_pattern_names(case.pattern):
                        _drop_both(pname, env_t, env_s)
                    _walk_expr(case.guard, env_t, env_s)
                    _walk_stmts(case.body, env_t, env_s)
            elif isinstance(stmt, ast.Delete):
                for tgt in stmt.targets:
                    if isinstance(tgt, ast.Name):
                        _drop_both(tgt.id, env_t, env_s)
                    elif isinstance(tgt, ast.Subscript):
                        _walk_expr(tgt.value, env_t, env_s)
                        _walk_expr(tgt.slice, env_t, env_s)
                        rn = root_name(tgt.value)
                        if rn is not None:
                            _drop_st_with_aliases(rn, env_s)
                    else:
                        _walk_expr(tgt, env_t, env_s)
            elif isinstance(stmt, (ast.Import, ast.ImportFrom)):
                for alias in stmt.names:
                    if alias.name == "*":
                        continue
                    bound = alias.asname if alias.asname else alias.name.split(".", 1)[0]
                    _drop_both(bound, env_t, env_s)
            elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for dec in stmt.decorator_list:
                    _walk_expr(dec, env_t, env_s)
                for d in stmt.args.defaults:
                    _walk_expr(d, env_t, env_s)
                for d in stmt.args.kw_defaults:
                    _walk_expr(d, env_t, env_s)
                _drop_both(stmt.name, env_t, env_s)
            elif isinstance(stmt, ast.ClassDef):
                for dec in stmt.decorator_list:
                    _walk_expr(dec, env_t, env_s)
                for b in stmt.bases:
                    _walk_expr(b, env_t, env_s)
                for kw in stmt.keywords:
                    _walk_expr(kw.value, env_t, env_s)
                _drop_both(stmt.name, env_t, env_s)
            elif _TYPE_ALIAS_NODES and isinstance(stmt, _TYPE_ALIAS_NODES):
                alias_name = getattr(stmt, "name", None)
                if isinstance(alias_name, ast.Name):
                    _drop_both(alias_name.id, env_t, env_s)
            else:
                for ch in ast.iter_child_nodes(stmt):
                    _walk_expr(ch, env_t, env_s)

    while changed:
        changed = False
        local_types = {}
        local_st = {}
        local_bad_types = set()
        local_bad_st = set()
        infer_locals = True
        local_changed = True
        while local_changed:
            local_changed = False
            _walk_stmts(stmts, {**local_types, **kept_types}, {**local_st, **kept_st})
        infer_locals = False
        _walk_stmts(stmts, {**local_types, **kept_types}, {**local_st, **kept_st})
    return (kept_types, kept_st)


def _apply_loop_growth(
    body: Sequence[ast.stmt],
    iter_upper: BigO,
    base_sizes: Mapping[str, BigO | None],
    base_types: Mapping[str, str],
    size_map: Mapping[str, str],
    mod: ParsedModule,
    scope_id: int,
    *,
    fn: ParsedFunction | None = None,
    base_static_types: Mapping[str, StaticType] | None = None,
    outer_target_sizes: Mapping[str, BigO | None] | None = None,
    callgraph: CallGraph | None = None,
    stubs: StubRegistry | None = None,
) -> tuple[dict[str, BigO | None], dict[str, str], dict[str, StaticType]]:
    """Compute sound worst-case sizes and preserved types across a loop executing up to ``iter_upper`` times.

    Walks ``body`` structurally so mutations inside nested ``for`` loops are multiplied by
    every enclosing inner loop's iteration bound, failing closed (clearing size to ``None``)
    whenever an inner loop bound is unknown (e.g. nested ``while`` or unsized ``for``), a
    chunk depends on loop-modified state, or growth is multiplicative/nonlinear.
    """
    grown_sizes = dict(base_sizes)
    alias_map: dict[str, set[str]] = (
        build_alias_map({}, fn.node.body, include_syntactic=True) if fn is not None else {}
    )
    callee_mut = (
        make_callee_mutates_fn(fn, mod, callgraph, stubs)
        if (fn is not None and callgraph is not None and stubs is not None)
        else None
    )
    grown_types, grown_static_types = _preserved_region_types(
        body,
        base_types,
        base_static_types if base_static_types is not None else {},
        mod,
        scope_id,
        alias_map=alias_map,
        callee_mut=callee_mut,
        callgraph=callgraph,
        stubs=stubs,
    )
    mod_vars = collect_modified_vars(
        body,
        alias_map=alias_map,
        callee_mutates_arg=callee_mut,
        mod=mod,
        scope_id=scope_id,
    )
    handled_seq: set[str] = set()
    exponential_vars: set[str] = set()
    reassigned_vars: set[str] = set()
    chunk_add: dict[str, BigO | None] = {}

    invariant_sizes: dict[str, BigO | None] = dict(base_sizes)
    if outer_target_sizes is not None:
        for tnm, tsz in outer_target_sizes.items():
            invariant_sizes[tnm] = tsz
    for nm in mod_vars:
        invariant_sizes[nm] = None

    def _mul_bigo(a: BigO | None, b: BigO | None) -> BigO | None:
        if a is None or b is None:
            return None
        try:
            return a.mul(b)
        except InvalidSpecError:
            return None

    def _record_growth(name: str, chunk: BigO | None, mult: BigO | None) -> None:
        if name in exponential_vars:
            return
        scaled = _mul_bigo(chunk, mult)
        if scaled is None:
            chunk_add[name] = None
            return
        prev = chunk_add.get(name)
        if name in chunk_add and prev is None:
            return
        chunk_add[name] = scaled if prev is None else prev.add(scaled)

    def _walk_expr(
        expr: ast.AST | None,
        mult: BigO | None,
        cur_inv: Mapping[str, BigO | None],
    ) -> None:
        if expr is None or isinstance(expr, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            return
        if isinstance(expr, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            comp_mult = _mul_bigo(
                mult,
                _comp_size_bigo(expr, size_map, var_sizes=cur_inv, mod=mod, scope_id=scope_id),
            )
            inner_inv = dict(cur_inv)
            for gi, gen in enumerate(expr.generators):
                _walk_expr(gen.iter, mult if gi == 0 else comp_mult, cur_inv if gi == 0 else inner_inv)
                for tnm, _ in collect_target_names(gen.target):
                    inner_inv[tnm] = None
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
                unbound = is_unbound_container_call(expr, mod, scope_id)
                recv = (expr.args[0] if expr.args else None) if unbound else expr.func.value
                args = expr.args[1:] if unbound else expr.args
                rn = root_name(recv) if recv is not None else None
                if rn is not None:
                    aliases = _alias_peers(rn, alias_map, include_self=True)
                    if attr in ("append", "insert", "add", "setdefault"):
                        for al in aliases:
                            _record_growth(al, BigO.constant(), mult)
                            handled_seq.add(al)
                    elif attr in ("extend", "update", "symmetric_difference_update"):
                        if any(load_names(a) & aliases for a in args):
                            exponential_vars.update(aliases)
                        elif args:
                            total_csz: BigO | None = BigO.constant()
                            for a in args:
                                csz = iter_size_bigo(
                                    a, size_map, var_sizes=cur_inv, mod=mod, scope_id=scope_id
                                )
                                if csz is None:
                                    total_csz = None
                                    break
                                total_csz = total_csz.add(csz)
                            for al in aliases:
                                _record_growth(al, total_csz, mult)
                        handled_seq.update(aliases)
            if callee_mut is not None and not _is_known_container_mut_call(
                expr, mod, scope_id, grown_types
            ):
                for an in _callee_mutated_arg_roots(expr, callee_mut):
                    exponential_vars.update(_alias_peers(an, alias_map, include_self=True))
        for ch in ast.iter_child_nodes(expr):
            _walk_expr(ch, mult, cur_inv)

    def _walk_stmts(
        stmts: Sequence[ast.stmt],
        mult: BigO | None,
        cur_inv: Mapping[str, BigO | None],
    ) -> None:
        for stmt in stmts:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            if isinstance(stmt, ast.For):
                _walk_expr(stmt.iter, mult, cur_inv)
                inner_iters = iter_size_bigo(
                    stmt.iter, size_map, var_sizes=cur_inv, mod=mod, scope_id=scope_id
                )
                nested_mult = _mul_bigo(mult, inner_iters)
                inner_inv = dict(cur_inv)
                inner_mod = collect_modified_vars(
                    stmt.body,
                    alias_map=alias_map,
                    callee_mutates_arg=callee_mut,
                    mod=mod,
                    scope_id=scope_id,
                )
                is_rng = _is_range_call(stmt.iter, mod, scope_id)
                for tnm, _ in collect_target_names(stmt.target):
                    if is_rng and isinstance(stmt.target, ast.Name) and tnm not in inner_mod:
                        inner_inv[tnm] = inner_iters
                    else:
                        inner_inv[tnm] = None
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
                    kind = grown_types.get(nm)
                    if kind is None and isinstance(stmt.op, (ast.Add, ast.BitOr)):
                        vk = _infer_expr_kind(
                            stmt.value,
                            grown_types,
                            mod,
                            scope_id,
                            var_static_types=base_static_types,
                            callgraph=callgraph,
                            stubs=stubs,
                        )
                        if vk in _SEQ_KINDS or vk in ("set", "dict"):
                            kind = vk
                    if kind in _SEQ_KINDS or kind in ("set", "dict"):
                        if isinstance(stmt.op, ast.Mult) or nm in load_names(stmt.value):
                            exponential_vars.add(nm)
                            handled_seq.add(nm)
                        elif isinstance(stmt.op, (ast.Add, ast.BitOr)):
                            csz = (
                                iter_size_bigo(stmt.value, size_map, var_sizes=cur_inv, mod=mod, scope_id=scope_id)
                                if (isinstance(stmt.op, ast.Add) and kind in ("list", "bytearray"))
                                else expr_size_bigo(stmt.value, size_map, var_sizes=cur_inv, mod=mod, scope_id=scope_id)
                            )
                            _record_growth(nm, csz, mult)
                            handled_seq.add(nm)
                            if kind:
                                grown_types[nm] = kind
            elif isinstance(stmt, ast.Assign):
                _walk_expr(stmt.value, mult, cur_inv)
                for tgt in stmt.targets:
                    _walk_expr(tgt, mult, cur_inv)
                if len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
                    nm = stmt.targets[0].id
                    val = stmt.value
                    kind = grown_types.get(nm) or _infer_expr_kind(
                        val,
                        grown_types,
                        mod,
                        scope_id,
                        var_static_types=base_static_types,
                        callgraph=callgraph,
                        stubs=stubs,
                    )
                    is_self_add = False
                    if kind in _SEQ_KINDS and isinstance(val, ast.BinOp) and isinstance(val.op, ast.Add):
                        in_l = nm in load_names(val.left)
                        in_r = nm in load_names(val.right)
                        if in_l and in_r:
                            exponential_vars.add(nm)
                            handled_seq.add(nm)
                            is_self_add = True
                        elif isinstance(val.left, ast.Name) and val.left.id == nm and not in_r:
                            csz = expr_size_bigo(val.right, size_map, var_sizes=cur_inv, mod=mod, scope_id=scope_id)
                            _record_growth(nm, csz, mult)
                            handled_seq.add(nm)
                            grown_types[nm] = kind
                            is_self_add = True
                        elif isinstance(val.right, ast.Name) and val.right.id == nm and not in_l:
                            csz = expr_size_bigo(val.left, size_map, var_sizes=cur_inv, mod=mod, scope_id=scope_id)
                            _record_growth(nm, csz, mult)
                            handled_seq.add(nm)
                            grown_types[nm] = kind
                            is_self_add = True
                        elif in_l or in_r:
                            exponential_vars.add(nm)
                            handled_seq.add(nm)
                            is_self_add = True
                    elif kind in _SEQ_KINDS and isinstance(val, ast.BinOp) and isinstance(val.op, ast.Mult):
                        if nm in load_names(val):
                            exponential_vars.add(nm)
                            handled_seq.add(nm)
                    if not is_self_add:
                        reassigned_vars.add(nm)
                else:
                    for tgt in stmt.targets:
                        if isinstance(tgt, ast.Subscript) and (rn := root_name(tgt.value)) is not None:
                            if isinstance(tgt.slice, ast.Slice):
                                csz = iter_size_bigo(
                                    stmt.value, size_map, var_sizes=cur_inv, mod=mod, scope_id=scope_id
                                )
                                _record_growth(rn, csz, mult)
                            else:
                                _record_growth(rn, BigO.constant(), mult)
                            handled_seq.add(rn)
                        else:
                            for nm, _ in collect_target_names(tgt):
                                reassigned_vars.add(nm)
            elif isinstance(stmt, ast.AnnAssign):
                _walk_expr(stmt.target, mult, cur_inv)
                _walk_expr(stmt.value, mult, cur_inv)
                if isinstance(stmt.target, ast.Name) and stmt.value is not None:
                    reassigned_vars.add(stmt.target.id)
            else:
                for ch in ast.iter_child_nodes(stmt):
                    _walk_expr(ch, mult, cur_inv)

    _walk_stmts(body, BigO.constant(), invariant_sizes)

    for nm in reassigned_vars:
        if nm in handled_seq:
            exponential_vars.update(_alias_peers(nm, alias_map, include_self=True))

    for nm in mod_vars | exponential_vars:
        if nm in exponential_vars:
            grown_sizes[nm] = None
        elif nm in chunk_add:
            init = base_sizes.get(nm)
            chunk = chunk_add[nm]
            if init is None or chunk is None:
                grown_sizes[nm] = None
            else:
                try:
                    grown_sizes[nm] = init.add(iter_upper.mul(chunk))
                except InvalidSpecError:
                    grown_sizes[nm] = None
        else:
            grown_sizes[nm] = None
    return (grown_sizes, grown_types, grown_static_types)


def _merge_var_sizes(
    a: Mapping[str, BigO | None], b: Mapping[str, BigO | None]
) -> dict[str, BigO | None]:
    out: dict[str, BigO | None] = {}
    for k in set(a) | set(b):
        va = a.get(k)
        vb = b.get(k)
        if va is not None and vb is not None:
            out[k] = va.add(vb)
        else:
            out[k] = None
    return out


@dataclass(frozen=True, slots=True)
class _StmtFlowResult:
    """Flow-sensitive result of analyzing a statement block in the complexity backend."""

    bound: CostBound
    sizes: dict[str, BigO | None]
    types: dict[str, str]
    static_types: dict[str, StaticType]
    terminated: bool
    exit_pre: Any = None
    exit_unbounded: AbstractSet[str] | None = None


def _verify_complexity_callee_requires(
    *,
    fn: ParsedFunction,
    mod: ParsedModule,
    sites: Mapping[int, tuple[ast.Call, ParsedFunction, ParsedModule]],
    callgraph: CallGraph,
    stubs: StubRegistry,
    timeout_ms: int,
    hints: list[Hint],
) -> bool:
    """Verify callee ``@requires`` predicates at recorded non-recursive ``@complexity`` call sites."""
    if not sites:
        return True
    ctx_pre = make_encode_context(fn, mod, stubs, callgraph)
    ps_p, pr_p, sh_p = build_param_pre(fn, ctx_pre)
    if sh_p:
        hints.extend(sh_p)
        return False

    fn_key = callgraph.key_for_function(fn)
    cg_sites_by_id = {id(s.call_node): s for s in callgraph.call_sites(fn_key)}
    target_sites: dict[int, CallSite] = {}
    for cid, (call_node, c_fn, _c_mod) in sites.items():
        cg_site = cg_sites_by_id.get(cid)
        if cg_site is not None and cg_site.callee_key is not None:
            target_sites[cid] = cg_site
        else:
            fallback_key = c_fn.canonical_name or c_fn.qualname
            target_sites[cid] = CallSite(
                caller_key=fn_key,
                callee_key=fallback_key,
                call_node=call_node,
                location=SourceLocation.from_node(fn.filename, call_node),
                is_awaited=False,
                resolved=ResolvedRef(kind="unknown", canonical=fallback_key),
            )

    guarded, g_hints = collect_guarded_calls(
        fn=fn,
        mod=mod,
        target_sites=target_sites,
        param_syms=ps_p,
        pre=pr_p,
        ctx=ctx_pre,
        callgraph=callgraph,
        stubs=stubs,
    )
    if g_hints:
        hints.extend(g_hints)
        return False

    fn_sid = id(fn.node)
    for gc in guarded:
        _, c_fn, c_mod = sites[id(gc.call_node)]
        bound, b_err = bind_call_args_smt(
            gc.call_node, c_fn, c_mod, mod, fn_sid, gc.env, ctx_pre, gc.path_cond
        )
        if bound is None:
            hints.append(
                Hint(
                    code=ReasonCode.COMPLEXITY_UNPROVEN,
                    message=(
                        f"Could not bind arguments to check `@requires` of `{c_fn.qualname}` "
                        f"on line {gc.call_node.lineno}: {b_err}."
                    ),
                    location=SourceLocation.from_node(fn.filename, gc.call_node),
                    suggestion="Pass SMT-encodable non-variadic arguments at this call site.",
                )
            )
            return False
        req_err = verify_callee_requires_at_site(
            callee_fn=c_fn,
            callee_mod=c_mod,
            bound=bound,
            call_node=gc.call_node,
            call_pc=gc.path_cond,
            ctx=ctx_pre,
            caller_fn=fn,
            timeout_ms=timeout_ms,
        )
        if req_err is not None:
            hints.append(req_err)
            return False
    return True


def infer_stmts_complexity(
    stmts: Sequence[ast.stmt],
    *,
    fn: ParsedFunction,
    mod: ParsedModule,
    size_map: Mapping[str, str],
    callgraph: CallGraph,
    stubs: StubRegistry,
    timeout_ms: int = 5_000,
    bmc_depth: int = 16,
    hints: list[Hint] | None = None,
    cfg: SSACFG | None = None,
    cfgs: Mapping[str, SSACFG] | None = None,
    var_sizes: Mapping[str, BigO | None] | None = None,
    var_types: Mapping[str, str] | None = None,
    var_static_types: Mapping[str, StaticType] | None = None,
    active: frozenset[str] = frozenset(),
    skip_call_ids: AbstractSet[int] = frozenset(),
    target_vars: AbstractSet[str] | None = None,
    unbounded_vars: AbstractSet[str] | None = None,
    pre_ctx: EncodeContext | None = None,
    param_syms: Mapping[str, SymVal] | None = None,
    pre: Any = None,
    callee_req_sites: dict[int, tuple[ast.Call, ParsedFunction, ParsedModule]] | None = None,
) -> CostBound | None:
    """Compute sound worst-case upper and lower asymptotic complexity for ``stmts``."""
    if mod.scope is None:
        return None
    active_cfg = cfg if cfg is not None else lookup_cfg(fn, mod, cfgs)
    cur_sizes: dict[str, BigO | None] = (
        dict(var_sizes) if var_sizes is not None else {k: _var_bigo(v) for k, v in size_map.items()}
    )
    cur_types: dict[str, str] = (
        dict(var_types) if var_types is not None else _initial_var_types(fn, mod, active_cfg)
    )
    cur_static_types: dict[str, StaticType] = (
        dict(var_static_types)
        if var_static_types is not None
        else _initial_var_static_types(fn, mod, active_cfg)
    )
    out_hints = hints if hints is not None else []
    local_req_sites: dict[int, tuple[ast.Call, ParsedFunction, ParsedModule]] | None = None
    eff_req_sites = callee_req_sites
    if eff_req_sites is None:
        local_req_sites = {}
        eff_req_sites = local_req_sites
    res = _infer_stmts_impl(
        stmts=stmts,
        fn=fn,
        mod=mod,
        cfg=active_cfg,
        cfgs=cfgs,
        size_map=size_map,
        callgraph=callgraph,
        stubs=stubs,
        timeout_ms=timeout_ms,
        bmc_depth=bmc_depth,
        hints=out_hints,
        cur_sizes=cur_sizes,
        cur_types=cur_types,
        cur_static_types=cur_static_types,
        active=active,
        skip_call_ids=skip_call_ids,
        target_vars=target_vars,
        unbounded_vars=unbounded_vars,
        pre_ctx=pre_ctx,
        param_syms=param_syms,
        pre=pre,
        callee_req_sites=eff_req_sites,
    )
    if res is None:
        return None
    if local_req_sites and not _verify_complexity_callee_requires(
        fn=fn,
        mod=mod,
        sites=local_req_sites,
        callgraph=callgraph,
        stubs=stubs,
        timeout_ms=timeout_ms,
        hints=out_hints,
    ):
        return None
    return res.bound


def _collect_walrus_targets(node: ast.AST) -> set[str]:
    """Return all ``ast.NamedExpr`` target names reachable without entering nested scopes."""
    out: set[str] = set()
    stack: list[ast.AST] = [node]
    while stack:
        cur = stack.pop()
        if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        if isinstance(cur, ast.Lambda):
            stack.extend(cur.args.defaults)
            stack.extend(d for d in cur.args.kw_defaults if d is not None)
            continue
        if isinstance(cur, ast.NamedExpr) and isinstance(cur.target, ast.Name):
            out.add(cur.target.id)
        stack.extend(ast.iter_child_nodes(cur))
    return out


def _update_named_expr_state(
    ne: ast.NamedExpr,
    sizes: dict[str, BigO | None],
    types: dict[str, str],
    static_types: dict[str, StaticType],
    size_map: Mapping[str, str],
    mod: ParsedModule,
    scope_id: int,
    *,
    callgraph: CallGraph | None,
    stubs: StubRegistry | None,
    conditional: bool,
    alias_map: Mapping[str, AbstractSet[str]] | None = None,
) -> None:
    if not isinstance(ne.target, ast.Name):
        return
    nm = ne.target.id
    val_sz = expr_size_bigo(ne.value, size_map, var_sizes=sizes, mod=mod, scope_id=scope_id)
    vk = _infer_expr_kind(
        ne.value, types, mod, scope_id, var_static_types=static_types, callgraph=callgraph, stubs=stubs
    )
    vst = _infer_expr_static_type(
        ne.value, types, static_types, mod, scope_id, callgraph=callgraph, stubs=stubs
    )
    if not conditional:
        sizes[nm] = val_sz
        if vk is not None:
            types[nm] = vk
        else:
            types.pop(nm, None)
        if vst is not None:
            static_types[nm] = vst
        else:
            static_types.pop(nm, None)
    else:
        old_sz = sizes.get(nm)
        if nm in sizes and old_sz is not None and val_sz is not None:
            sizes[nm] = old_sz.add(val_sz)
        else:
            sizes[nm] = None
        if vk is None or types.get(nm) != vk:
            types.pop(nm, None)
        if vst is None or static_types.get(nm) != vst:
            static_types.pop(nm, None)
    if alias_map is not None:
        for al in _alias_peers(nm, alias_map, include_self=False):
            sizes[al] = None


def _apply_named_exprs_in_expr(
    node: ast.AST,
    sizes: dict[str, BigO | None],
    types: dict[str, str],
    static_types: dict[str, StaticType],
    size_map: Mapping[str, str],
    mod: ParsedModule,
    scope_id: int,
    *,
    callgraph: CallGraph | None,
    stubs: StubRegistry | None,
    alias_map: Mapping[str, AbstractSet[str]] | None = None,
    conditional: bool = False,
) -> None:
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return
    if isinstance(node, ast.Lambda):
        for d in node.args.defaults:
            _apply_named_exprs_in_expr(
                d, sizes, types, static_types, size_map, mod, scope_id,
                callgraph=callgraph, stubs=stubs, alias_map=alias_map, conditional=conditional,
            )
        for d in node.args.kw_defaults:
            if d is not None:
                _apply_named_exprs_in_expr(
                    d, sizes, types, static_types, size_map, mod, scope_id,
                    callgraph=callgraph, stubs=stubs, alias_map=alias_map, conditional=conditional,
                )
        return
    if isinstance(node, ast.NamedExpr):
        _apply_named_exprs_in_expr(
            node.value, sizes, types, static_types, size_map, mod, scope_id,
            callgraph=callgraph, stubs=stubs, alias_map=alias_map, conditional=conditional,
        )
        _update_named_expr_state(
            node, sizes, types, static_types, size_map, mod, scope_id,
            callgraph=callgraph, stubs=stubs, conditional=conditional, alias_map=alias_map,
        )
        return
    if isinstance(node, ast.BoolOp):
        for idx, val in enumerate(node.values):
            _apply_named_exprs_in_expr(
                val, sizes, types, static_types, size_map, mod, scope_id,
                callgraph=callgraph, stubs=stubs, alias_map=alias_map,
                conditional=(conditional or idx > 0),
            )
        return
    if isinstance(node, ast.IfExp):
        _apply_named_exprs_in_expr(
            node.test, sizes, types, static_types, size_map, mod, scope_id,
            callgraph=callgraph, stubs=stubs, alias_map=alias_map, conditional=conditional,
        )
        _apply_named_exprs_in_expr(
            node.body, sizes, types, static_types, size_map, mod, scope_id,
            callgraph=callgraph, stubs=stubs, alias_map=alias_map, conditional=True,
        )
        _apply_named_exprs_in_expr(
            node.orelse, sizes, types, static_types, size_map, mod, scope_id,
            callgraph=callgraph, stubs=stubs, alias_map=alias_map, conditional=True,
        )
        return
    if isinstance(node, ast.Compare):
        _apply_named_exprs_in_expr(
            node.left, sizes, types, static_types, size_map, mod, scope_id,
            callgraph=callgraph, stubs=stubs, alias_map=alias_map, conditional=conditional,
        )
        for idx, comp in enumerate(node.comparators):
            _apply_named_exprs_in_expr(
                comp, sizes, types, static_types, size_map, mod, scope_id,
                callgraph=callgraph, stubs=stubs, alias_map=alias_map,
                conditional=(conditional or idx > 0),
            )
        return
    if isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
        for gi, gen in enumerate(node.generators):
            _apply_named_exprs_in_expr(
                gen.iter, sizes, types, static_types, size_map, mod, scope_id,
                callgraph=callgraph, stubs=stubs, alias_map=alias_map,
                conditional=(conditional or gi > 0),
            )
            for cond in gen.ifs:
                _apply_named_exprs_in_expr(
                    cond, sizes, types, static_types, size_map, mod, scope_id,
                    callgraph=callgraph, stubs=stubs, alias_map=alias_map, conditional=True,
                )
        if isinstance(node, ast.DictComp):
            _apply_named_exprs_in_expr(
                node.key, sizes, types, static_types, size_map, mod, scope_id,
                callgraph=callgraph, stubs=stubs, alias_map=alias_map, conditional=True,
            )
            _apply_named_exprs_in_expr(
                node.value, sizes, types, static_types, size_map, mod, scope_id,
                callgraph=callgraph, stubs=stubs, alias_map=alias_map, conditional=True,
            )
        else:
            _apply_named_exprs_in_expr(
                node.elt, sizes, types, static_types, size_map, mod, scope_id,
                callgraph=callgraph, stubs=stubs, alias_map=alias_map, conditional=True,
            )
        return
    if isinstance(node, ast.Dict):
        for k, v in zip(node.keys, node.values):
            if k is not None:
                _apply_named_exprs_in_expr(
                    k, sizes, types, static_types, size_map, mod, scope_id,
                    callgraph=callgraph, stubs=stubs, alias_map=alias_map, conditional=conditional,
                )
            _apply_named_exprs_in_expr(
                v, sizes, types, static_types, size_map, mod, scope_id,
                callgraph=callgraph, stubs=stubs, alias_map=alias_map, conditional=conditional,
            )
        return
    if isinstance(node, ast.Call):
        _apply_named_exprs_in_expr(
            node.func, sizes, types, static_types, size_map, mod, scope_id,
            callgraph=callgraph, stubs=stubs, alias_map=alias_map, conditional=conditional,
        )
        for a in node.args:
            _apply_named_exprs_in_expr(
                a, sizes, types, static_types, size_map, mod, scope_id,
                callgraph=callgraph, stubs=stubs, alias_map=alias_map, conditional=conditional,
            )
        for kw in node.keywords:
            _apply_named_exprs_in_expr(
                kw.value, sizes, types, static_types, size_map, mod, scope_id,
                callgraph=callgraph, stubs=stubs, alias_map=alias_map, conditional=conditional,
            )
        return
    for ch in ast.iter_child_nodes(node):
        _apply_named_exprs_in_expr(
            ch, sizes, types, static_types, size_map, mod, scope_id,
            callgraph=callgraph, stubs=stubs, alias_map=alias_map, conditional=conditional,
        )


def _stmts_may_return_or_raise(stmts: Sequence[ast.stmt]) -> bool:
    """Return True if any statement may exit the current function via return, raise, or assert."""
    stack: list[ast.AST] = list(stmts)
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            continue
        if isinstance(node, (ast.Return, ast.Raise, ast.Assert)):
            return True
        stack.extend(ast.iter_child_nodes(node))
    return False


def _infer_stmts_impl(
    *,
    stmts: Sequence[ast.stmt],
    fn: ParsedFunction,
    mod: ParsedModule,
    cfg: SSACFG,
    cfgs: Mapping[str, SSACFG] | None,
    size_map: Mapping[str, str],
    callgraph: CallGraph,
    stubs: StubRegistry,
    timeout_ms: int,
    bmc_depth: int,
    hints: list[Hint],
    cur_sizes: dict[str, BigO | None],
    cur_types: dict[str, str],
    cur_static_types: dict[str, StaticType],
    active: frozenset[str],
    skip_call_ids: AbstractSet[int],
    target_vars: AbstractSet[str] | None,
    unbounded_vars: AbstractSet[str] | None,
    pre_ctx: EncodeContext | None,
    param_syms: Mapping[str, SymVal] | None,
    pre: Any,
    modified_vars: AbstractSet[str] = frozenset(),
    callee_req_sites: dict[int, tuple[ast.Call, ParsedFunction, ParsedModule]] | None = None,
) -> _StmtFlowResult | None:
    fn_sid = id(fn.node)
    alias_map = build_alias_map({}, fn.node.body, include_syntactic=True)
    callee_mut = make_callee_mutates_fn(fn, mod, callgraph, stubs)
    upper = BigO.constant()
    lower = BigO.constant()
    sizes = dict(cur_sizes)
    types = dict(cur_types)
    static_types = dict(cur_static_types)
    cur_pre = pre
    cur_unbounded = unbounded_vars
    modified_names: set[str] = set(modified_vars)

    def _invalidate_aliases(rn: str) -> None:
        for al in _alias_peers(rn, alias_map, include_self=False):
            sizes[al] = None

    def _apply_mutations(e: ast.expr) -> None:
        _update_expr_mutation_sizes(
            e,
            sizes,
            size_map,
            mod,
            fn_sid,
            alias_map=alias_map,
            callee_mut=callee_mut,
            var_types=types,
        )

    def _apply_named_exprs(
        e: ast.AST,
        *,
        target_sizes: dict[str, BigO | None] | None = None,
        target_types: dict[str, str] | None = None,
        target_st: dict[str, StaticType] | None = None,
        conditional: bool = False,
    ) -> None:
        _apply_named_exprs_in_expr(
            e,
            sizes if target_sizes is None else target_sizes,
            types if target_types is None else target_types,
            static_types if target_st is None else target_st,
            size_map,
            mod,
            fn_sid,
            callgraph=callgraph,
            stubs=stubs,
            alias_map=alias_map,
            conditional=conditional,
        )

    def _ec(e: ast.AST) -> CostBound | None:
        return infer_expr_complexity(
            e,
            fn,
            mod,
            size_map,
            callgraph,
            stubs,
            var_sizes=sizes,
            var_types=types,
            var_static_types=static_types,
            hints=hints,
            active=active,
            skip_call_ids=skip_call_ids,
            scope_id=fn_sid,
            target_vars=target_vars,
            unbounded_vars=cur_unbounded,
            timeout_ms=min(timeout_ms, 2_000),
            bmc_depth=min(bmc_depth, 8),
            cfgs=cfgs,
            callee_req_sites=callee_req_sites,
            modified_vars=modified_names,
        )

    def _target_cost(tgt: ast.AST, rhs: ast.expr | None = None) -> CostBound | None:
        if isinstance(tgt, ast.Subscript):
            vc = _ec(tgt.value)
            sc = _ec(tgt.slice)
            if vc is None or sc is None:
                return None
            tu, tl = vc.upper.add(sc.upper), vc.lower.add(sc.lower)
            if isinstance(tgt.slice, ast.Slice):
                vsz = expr_size_bigo(
                    tgt.value,
                    size_map,
                    var_sizes=sizes,
                    mod=mod,
                    scope_id=fn_sid,
                    modified_vars=modified_names,
                )
                if vsz is None:
                    return None
                tu = tu.add(vsz)
                if rhs is not None:
                    rsz = iter_size_bigo(
                        rhs,
                        size_map,
                        var_sizes=sizes,
                        mod=mod,
                        scope_id=fn_sid,
                        modified_vars=modified_names,
                    )
                    if rsz is None:
                        return None
                    tu = tu.add(rsz)
            return CostBound(tu, tl)
        if isinstance(tgt, ast.Attribute):
            return _ec(tgt.value)
        if isinstance(tgt, (ast.Tuple, ast.List)):
            tu, tl = BigO.constant(), BigO.constant()
            for elt in tgt.elts:
                ec = _target_cost(elt)
                if ec is None:
                    return None
                tu, tl = tu.add(ec.upper), tl.add(ec.lower)
            return CostBound(tu, tl)
        if isinstance(tgt, ast.Starred):
            return _target_cost(tgt.value)
        return CostBound(BigO.constant(), BigO.constant())

    def _update_assign_target(tgt: ast.AST, val: ast.expr) -> None:
        if isinstance(tgt, ast.Name):
            sizes[tgt.id] = expr_size_bigo(
                val,
                size_map,
                var_sizes=sizes,
                mod=mod,
                scope_id=fn_sid,
                modified_vars=modified_names,
            )
            vk = _infer_expr_kind(
                val, types, mod, fn_sid, var_static_types=static_types, callgraph=callgraph, stubs=stubs
            )
            vst = _infer_expr_static_type(
                val, types, static_types, mod, fn_sid, callgraph=callgraph, stubs=stubs
            )
            if vk is not None:
                types[tgt.id] = vk
            else:
                types.pop(tgt.id, None)
            if vst is not None:
                static_types[tgt.id] = vst
            else:
                static_types.pop(tgt.id, None)
            return
        if (
            isinstance(tgt, (ast.Tuple, ast.List))
            and isinstance(val, (ast.Tuple, ast.List))
            and len(tgt.elts) == len(val.elts)
            and not any(isinstance(e, ast.Starred) for e in (*tgt.elts, *val.elts))
        ):
            new_sz = [
                expr_size_bigo(
                    ve,
                    size_map,
                    var_sizes=sizes,
                    mod=mod,
                    scope_id=fn_sid,
                    modified_vars=modified_names,
                )
                for ve in val.elts
            ]
            new_tp = [
                _infer_expr_kind(
                    ve, types, mod, fn_sid, var_static_types=static_types, callgraph=callgraph, stubs=stubs
                )
                for ve in val.elts
            ]
            new_st = [
                _infer_expr_static_type(
                    ve, types, static_types, mod, fn_sid, callgraph=callgraph, stubs=stubs
                )
                for ve in val.elts
            ]
            for te, sz, tp, vst in zip(tgt.elts, new_sz, new_tp, new_st):
                if isinstance(te, ast.Name):
                    sizes[te.id] = sz
                    if tp is not None:
                        types[te.id] = tp
                    else:
                        types.pop(te.id, None)
                    if vst is not None:
                        static_types[te.id] = vst
                    else:
                        static_types.pop(te.id, None)
                else:
                    for nm, _ in collect_target_names(te):
                        sizes[nm] = None
                        types.pop(nm, None)
                        static_types.pop(nm, None)
            return
        if isinstance(tgt, (ast.Tuple, ast.List)):
            val_st = _infer_expr_static_type(
                val, types, static_types, mod, fn_sid, callgraph=callgraph, stubs=stubs
            )
            _bind_target_static_types(tgt, val_st, types, static_types)
            for nm, _ in collect_target_names(tgt):
                sizes[nm] = None
            return
        if isinstance(tgt, ast.Subscript):
            rn = root_name(tgt.value)
            if rn is not None:
                cur_s = sizes.get(rn)
                if isinstance(tgt.slice, ast.Slice):
                    rsz = iter_size_bigo(
                        val,
                        size_map,
                        var_sizes=sizes,
                        mod=mod,
                        scope_id=fn_sid,
                        modified_vars=modified_names,
                    )
                    sizes[rn] = cur_s.add(rsz) if (cur_s is not None and rsz is not None) else None
                elif cur_s is not None:
                    sizes[rn] = cur_s.add(BigO.constant())
                _invalidate_aliases(rn)
            return
        for nm, _ in collect_target_names(tgt):
            sizes[nm] = None
            types.pop(nm, None)
            static_types.pop(nm, None)

    def _sub(
        sub_stmts: Sequence[ast.stmt],
        s_in: dict[str, BigO | None],
        t_in: dict[str, str],
        st_in: dict[str, StaticType],
        extra_modified: AbstractSet[str] = frozenset(),
    ) -> _StmtFlowResult | None:
        return _infer_stmts_impl(
            stmts=sub_stmts,
            fn=fn,
            mod=mod,
            cfg=cfg,
            cfgs=cfgs,
            size_map=size_map,
            callgraph=callgraph,
            stubs=stubs,
            timeout_ms=timeout_ms,
            bmc_depth=bmc_depth,
            hints=hints,
            cur_sizes=s_in,
            cur_types=t_in,
            cur_static_types=st_in,
            active=active,
            skip_call_ids=skip_call_ids,
            target_vars=target_vars,
            unbounded_vars=cur_unbounded,
            pre_ctx=pre_ctx,
            param_syms=param_syms,
            pre=cur_pre,
            modified_vars=modified_names | extra_modified if extra_modified else modified_names,
            callee_req_sites=callee_req_sites,
        )

    for stmt in stmts:
        if isinstance(stmt, (ast.Pass, ast.Global, ast.Nonlocal)):
            continue
        if isinstance(stmt, (ast.Break, ast.Continue)):
            return _StmtFlowResult(
                CostBound(upper, lower), sizes, types, static_types, True, None, frozenset()
            )
        if isinstance(stmt, (ast.Import, ast.ImportFrom)):
            for al in stmt.names:
                if al.name != "*":
                    nm = al.asname or al.name.split(".", 1)[0]
                    sizes[nm] = None
                    types.pop(nm, None)
                    static_types.pop(nm, None)
                    modified_names.add(nm)
            continue
        if _TYPE_ALIAS_NODE is not None and isinstance(stmt, _TYPE_ALIAS_NODE):
            if isinstance(stmt.name, ast.Name):
                sizes[stmt.name.id] = None
                types.pop(stmt.name.id, None)
                static_types.pop(stmt.name.id, None)
                modified_names.add(stmt.name.id)
            continue
        if isinstance(stmt, ast.Expr):
            if isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str):
                continue
            cb = _ec(stmt.value)
            if cb is None:
                return None
            upper, lower = upper.add(cb.upper), lower.add(cb.lower)
            _apply_named_exprs(stmt.value)
            _apply_mutations(stmt.value)
        elif isinstance(stmt, ast.Assign):
            cb = _ec(stmt.value)
            if cb is None:
                return None
            upper, lower = upper.add(cb.upper), lower.add(cb.lower)
            for tgt in stmt.targets:
                tc = _target_cost(tgt, stmt.value)
                if tc is None:
                    return None
                upper, lower = upper.add(tc.upper), lower.add(tc.lower)
            _apply_named_exprs(stmt.value)
            _apply_mutations(stmt.value)
            for tgt in stmt.targets:
                if not isinstance(tgt, ast.Name):
                    _apply_named_exprs(tgt)
                if isinstance(tgt, ast.Subscript):
                    _apply_mutations(tgt.value)
                    _apply_mutations(tgt.slice)
                _update_assign_target(tgt, stmt.value)
        elif isinstance(stmt, ast.AnnAssign):
            tc = _target_cost(stmt.target, stmt.value)
            if tc is None:
                return None
            upper, lower = upper.add(tc.upper), lower.add(tc.lower)
            if stmt.value is not None:
                cb = _ec(stmt.value)
                if cb is None:
                    return None
                upper, lower = upper.add(cb.upper), lower.add(cb.lower)
                _apply_named_exprs(stmt.value)
                _apply_mutations(stmt.value)
                if not isinstance(stmt.target, ast.Name):
                    _apply_named_exprs(stmt.target)
                if isinstance(stmt.target, ast.Subscript):
                    _apply_mutations(stmt.target.value)
                    _apply_mutations(stmt.target.slice)
                _update_assign_target(stmt.target, stmt.value)
            if isinstance(stmt.target, ast.Name):
                ann_st = parse_type_annotation(stmt.annotation, scope=mod.scope, scope_id=fn_sid)
                ak = _kind_from_type(ann_st)
                if ak is not None:
                    types[stmt.target.id] = ak
                if _is_concrete_static_type(ann_st):
                    static_types[stmt.target.id] = flatten_optional_type(ann_st)
        elif isinstance(stmt, ast.AugAssign):
            tc = _target_cost(stmt.target)
            cb = _ec(stmt.value)
            if tc is None or cb is None:
                return None
            upper = upper.add(tc.upper).add(cb.upper)
            lower = lower.add(tc.lower).add(cb.lower)
            _apply_named_exprs(stmt.value)
            _apply_mutations(stmt.value)
            if not isinstance(stmt.target, ast.Name):
                _apply_named_exprs(stmt.target)
            if isinstance(stmt.target, ast.Subscript):
                _apply_mutations(stmt.target.value)
                _apply_mutations(stmt.target.slice)
            if isinstance(stmt.target, ast.Name):
                nm = stmt.target.id
                lk = types.get(nm)
                rk = _infer_expr_kind(
                    stmt.value,
                    types,
                    mod,
                    fn_sid,
                    var_static_types=static_types,
                    callgraph=callgraph,
                    stubs=stubs,
                )
                old_sz = sizes.get(nm)
                rhs_sz = expr_size_bigo(
                    stmt.value,
                    size_map,
                    var_sizes=sizes,
                    mod=mod,
                    scope_id=fn_sid,
                    modified_vars=modified_names,
                )
                op_cls = classify_resource_augassign(stmt.op, lk, rk, is_name_target=True)
                if op_cls.kind is ResourceOpKind.SCALAR_NUMERIC:
                    if (
                        isinstance(stmt.op, ast.Pow)
                        and const_int(stmt.value) is None
                        and lk != "float"
                        and rk != "float"
                    ):
                        hints.append(
                            Hint(
                                code=ReasonCode.COMPLEXITY_UNPROVEN,
                                message=(
                                    f"Variable-exponent integer power `{nm} **= {ast.unparse(stmt.value)}` "
                                    f"on line {stmt.lineno} has unbounded bit-width cost."
                                ),
                                location=SourceLocation.from_node(fn.filename, stmt),
                                suggestion="Use a constant exponent or floating-point arithmetic.",
                            )
                        )
                        return None
                    synth = ast.BinOp(
                        left=ast.Name(id=nm, ctx=ast.Load()), op=stmt.op, right=stmt.value
                    )
                    sizes[nm] = expr_size_bigo(
                        synth,
                        size_map,
                        var_sizes=sizes,
                        mod=mod,
                        scope_id=fn_sid,
                        modified_vars=modified_names,
                    )
                    if isinstance(stmt.op, ast.Div) or lk == "float" or rk == "float":
                        types[nm] = "float"
                        static_types[nm] = FLOAT_T
                    elif not isinstance(stmt.op, ast.Pow):
                        types[nm] = "int"
                        static_types[nm] = INT_T
                elif op_cls.kind is ResourceOpKind.SCALAR_INT_BITWISE:
                    if isinstance(stmt.op, ast.LShift) and const_int(stmt.value) is None:
                        hints.append(
                            Hint(
                                code=ReasonCode.COMPLEXITY_UNPROVEN,
                                message=(
                                    f"Variable left-shift `{nm} <<= {ast.unparse(stmt.value)}` "
                                    f"on line {stmt.lineno} has unbounded bit-width cost."
                                ),
                                location=SourceLocation.from_node(fn.filename, stmt),
                                suggestion="Use a constant shift amount.",
                            )
                        )
                        return None
                    synth = ast.BinOp(
                        left=ast.Name(id=nm, ctx=ast.Load()), op=stmt.op, right=stmt.value
                    )
                    sizes[nm] = expr_size_bigo(
                        synth,
                        size_map,
                        var_sizes=sizes,
                        mod=mod,
                        scope_id=fn_sid,
                        modified_vars=modified_names,
                    )
                    types[nm] = "int"
                    static_types[nm] = INT_T
                elif op_cls.kind is ResourceOpKind.SEQ_CONCAT:
                    if old_sz is None or rhs_sz is None:
                        hints.append(
                            Hint(
                                code=ReasonCode.COMPLEXITY_UNPROVEN,
                                message=f"Cannot bound `{nm} += ...` concatenation on line {stmt.lineno}.",
                                location=SourceLocation.from_node(fn.filename, stmt),
                                suggestion="Ensure both concatenated sequences have statically bounded sizes.",
                            )
                        )
                        return None
                    new_sz = old_sz.add(rhs_sz)
                    upper = upper.add(new_sz)
                    sizes[nm] = new_sz
                elif op_cls.kind is ResourceOpKind.SEQ_INPLACE_EXTEND:
                    rhs_iter_sz = iter_size_bigo(
                        stmt.value,
                        size_map,
                        var_sizes=sizes,
                        mod=mod,
                        scope_id=fn_sid,
                        modified_vars=modified_names,
                    )
                    if rhs_iter_sz is None:
                        hints.append(
                            Hint(
                                code=ReasonCode.COMPLEXITY_UNPROVEN,
                                message=f"Cannot bound `{nm} += ...` extension on line {stmt.lineno}.",
                                location=SourceLocation.from_node(fn.filename, stmt),
                                suggestion="Extend lists only with statically sized iterables.",
                            )
                        )
                        return None
                    upper = upper.add(rhs_iter_sz)
                    sizes[nm] = old_sz.add(rhs_iter_sz) if old_sz is not None else None
                    _invalidate_aliases(nm)
                elif op_cls.kind is ResourceOpKind.SEQ_REPEAT:
                    if old_sz is None or rhs_sz is None:
                        hints.append(
                            Hint(
                                code=ReasonCode.COMPLEXITY_UNPROVEN,
                                message=f"Cannot bound `{nm} *= ...` sequence repetition on line {stmt.lineno}.",
                                location=SourceLocation.from_node(fn.filename, stmt),
                                suggestion="Ensure both the sequence and repeat count have statically bounded sizes.",
                            )
                        )
                        return None
                    try:
                        new_sz = old_sz.mul(rhs_sz)
                    except InvalidSpecError:
                        return None
                    upper = upper.add(new_sz)
                    sizes[nm] = new_sz
                elif op_cls.kind in (ResourceOpKind.DICT_MERGE, ResourceOpKind.SET_OP):
                    if old_sz is None or rhs_sz is None:
                        hints.append(
                            Hint(
                                code=ReasonCode.COMPLEXITY_UNPROVEN,
                                message=f"Cannot bound `{nm} {op_cls.op_symbol} ...` on line {stmt.lineno}.",
                                location=SourceLocation.from_node(fn.filename, stmt),
                                suggestion=(
                                    "Ensure both `dict`/`set` operands have statically bounded sizes."
                                    if op_cls.kind is ResourceOpKind.DICT_MERGE
                                    or isinstance(stmt.op, ast.BitOr)
                                    else "Ensure both set operands have statically bounded sizes."
                                ),
                            )
                        )
                        return None
                    if op_cls.kind is ResourceOpKind.DICT_MERGE or isinstance(
                        stmt.op, (ast.BitOr, ast.BitXor)
                    ):
                        new_sz = old_sz.add(rhs_sz)
                        upper = upper.add(new_sz)
                        sizes[nm] = new_sz
                    else:
                        upper = upper.add(old_sz.add(rhs_sz))
                        sizes[nm] = old_sz
                    _invalidate_aliases(nm)
                else:
                    if op_cls.op_symbol == type(stmt.op).__name__:
                        msg = (
                            f"Cannot bound augmented operator `{op_cls.op_symbol}` "
                            f"in `{ast.unparse(stmt)}` on line {stmt.lineno}."
                        )
                    else:
                        msg = (
                            f"Cannot bound `{nm} {op_cls.op_symbol} ...` on line {stmt.lineno} "
                            f"with operand types `{lk or 'unknown'}` and `{rk or 'unknown'}`."
                        )
                    hints.append(
                        Hint(
                            code=ReasonCode.COMPLEXITY_UNPROVEN,
                            message=msg,
                            location=SourceLocation.from_node(fn.filename, stmt),
                            suggestion=op_cls.suggestion,
                        )
                    )
                    return None
            else:
                lk = _infer_expr_kind(
                    stmt.target,
                    types,
                    mod,
                    fn_sid,
                    var_static_types=static_types,
                    callgraph=callgraph,
                    stubs=stubs,
                )
                rk = _infer_expr_kind(
                    stmt.value,
                    types,
                    mod,
                    fn_sid,
                    var_static_types=static_types,
                    callgraph=callgraph,
                    stubs=stubs,
                )
                op_cls = classify_resource_augassign(stmt.op, lk, rk, is_name_target=False)
                if op_cls.kind is ResourceOpKind.SCALAR_NUMERIC:
                    if (
                        isinstance(stmt.op, ast.Pow)
                        and const_int(stmt.value) is None
                        and lk != "float"
                        and rk != "float"
                    ):
                        hints.append(
                            Hint(
                                code=ReasonCode.COMPLEXITY_UNPROVEN,
                                message=(
                                    f"Variable-exponent integer power `{ast.unparse(stmt.target)} **= {ast.unparse(stmt.value)}` "
                                    f"on line {stmt.lineno} has unbounded bit-width cost."
                                ),
                                location=SourceLocation.from_node(fn.filename, stmt),
                                suggestion="Use a constant exponent or floating-point arithmetic.",
                            )
                        )
                        return None
                elif op_cls.kind is ResourceOpKind.SCALAR_INT_BITWISE:
                    if isinstance(stmt.op, ast.LShift) and const_int(stmt.value) is None:
                        hints.append(
                            Hint(
                                code=ReasonCode.COMPLEXITY_UNPROVEN,
                                message=(
                                    f"Variable left-shift `{ast.unparse(stmt.target)} <<= {ast.unparse(stmt.value)}` "
                                    f"on line {stmt.lineno} has unbounded bit-width cost."
                                ),
                                location=SourceLocation.from_node(fn.filename, stmt),
                                suggestion="Use a constant shift amount.",
                            )
                        )
                        return None
                else:
                    if op_cls.op_symbol == type(stmt.op).__name__:
                        msg = (
                            f"Cannot bound augmented operator `{op_cls.op_symbol}` "
                            f"in `{ast.unparse(stmt)}` on line {stmt.lineno}."
                        )
                    else:
                        msg = (
                            f"Cannot bound `{ast.unparse(stmt.target)} {op_cls.op_symbol} ...` on line {stmt.lineno} "
                            f"with operand types `{lk or 'unknown'}` and `{rk or 'unknown'}`."
                        )
                    hints.append(
                        Hint(
                            code=ReasonCode.COMPLEXITY_UNPROVEN,
                            message=msg,
                            location=SourceLocation.from_node(fn.filename, stmt),
                            suggestion=op_cls.suggestion,
                        )
                    )
                    return None
                rn = root_name(stmt.target)
                if rn is not None:
                    sizes[rn] = None
                    _invalidate_aliases(rn)
        elif isinstance(stmt, ast.Return):
            if stmt.value is not None:
                cb = _ec(stmt.value)
                if cb is None:
                    return None
                upper, lower = upper.add(cb.upper), lower.add(cb.lower)
                _apply_named_exprs(stmt.value)
                _apply_mutations(stmt.value)
            return _StmtFlowResult(
                CostBound(upper, lower), sizes, types, static_types, True, None, frozenset()
            )
        elif isinstance(stmt, ast.Raise):
            if stmt.exc is not None:
                ec = _ec(stmt.exc)
                if ec is None:
                    return None
                upper, lower = upper.add(ec.upper), lower.add(ec.lower)
            if stmt.cause is not None:
                cc = _ec(stmt.cause)
                if cc is None:
                    return None
                upper, lower = upper.add(cc.upper), lower.add(cc.lower)
            return _StmtFlowResult(
                CostBound(upper, lower), sizes, types, static_types, True, None, frozenset()
            )
        elif isinstance(stmt, ast.Assert):
            tc = _ec(stmt.test)
            if tc is None:
                return None
            upper, lower = upper.add(tc.upper), lower.add(tc.lower)
            _apply_named_exprs(stmt.test)
            if stmt.msg is not None:
                mc = _ec(stmt.msg)
                if mc is None:
                    return None
                upper = upper.add(mc.upper)
            test_has_walrus = any(isinstance(n, ast.NamedExpr) for n in ast.walk(stmt.test))
            if (
                not test_has_walrus
                and cur_pre is not None
                and pre_ctx is not None
                and param_syms is not None
            ):
                test_mod = collect_modified_vars(
                    [ast.Expr(value=stmt.test)],
                    alias_map=alias_map,
                    callee_mutates_arg=callee_mut,
                )
                clean_param_syms = {
                    k: v for k, v in param_syms.items() if k not in modified_names and k not in test_mod
                }
                unsup_b = len(pre_ctx.unsupported)
                axioms_b = len(pre_ctx.axioms)
                tsv = encode_expr(stmt.test, clean_param_syms, pre_ctx, cur_pre, record_checks=False)
                ok = tsv is not None and len(pre_ctx.unsupported) == unsup_b
                del pre_ctx.unsupported[unsup_b:]
                cond_b = truthy_bool(tsv) if (ok and tsv is not None) else None
                if cond_b is not None:
                    cur_pre = conjoin(cur_pre, cond_b)
                    cur_unbounded = _compute_unbounded_params(param_syms, cur_pre, pre_ctx.axioms, timeout_ms)
                else:
                    del pre_ctx.axioms[axioms_b:]
                    cur_pre = None
                    cur_unbounded = frozenset()
            else:
                cur_pre = None
                cur_unbounded = frozenset()
        elif isinstance(stmt, ast.Delete):
            for tgt in stmt.targets:
                if isinstance(tgt, ast.Subscript):
                    vc = _ec(tgt.value)
                    sc = _ec(tgt.slice)
                    if vc is None or sc is None:
                        return None
                    upper = upper.add(vc.upper).add(sc.upper)
                    lower = lower.add(vc.lower).add(sc.lower)
                    vk = _infer_expr_kind(
                        tgt.value,
                        types,
                        mod,
                        fn_sid,
                        var_static_types=static_types,
                        callgraph=callgraph,
                        stubs=stubs,
                    )
                    if vk not in _HASH_KINDS:
                        if not (not isinstance(tgt.slice, ast.Slice) and const_int(tgt.slice) == -1):
                            vsz = expr_size_bigo(
                                tgt.value,
                                size_map,
                                var_sizes=sizes,
                                mod=mod,
                                scope_id=fn_sid,
                                modified_vars=modified_names,
                            )
                            if vsz is None:
                                hints.append(
                                    Hint(
                                        code=ReasonCode.COMPLEXITY_UNPROVEN,
                                        message=f"Cannot bound deletion `{ast.unparse(tgt)}` on line {stmt.lineno}.",
                                        location=SourceLocation.from_node(fn.filename, stmt),
                                        suggestion="Delete from a `dict` or a statically sized `list`.",
                                    )
                                )
                                return None
                            upper = upper.add(vsz)
                    rn = root_name(tgt.value)
                    if rn is not None:
                        _invalidate_aliases(rn)
                elif isinstance(tgt, ast.Name):
                    sizes.pop(tgt.id, None)
                    types.pop(tgt.id, None)
                    static_types.pop(tgt.id, None)
                elif isinstance(tgt, ast.Attribute):
                    vc = _ec(tgt.value)
                    if vc is None:
                        return None
                    upper, lower = upper.add(vc.upper), lower.add(vc.lower)
        elif isinstance(stmt, ast.If):
            tc = _ec(stmt.test)
            if tc is None:
                return None
            _apply_named_exprs(stmt.test)
            _apply_mutations(stmt.test)
            br = _sub(stmt.body, dict(sizes), dict(types), dict(static_types))
            er = _sub(stmt.orelse, dict(sizes), dict(types), dict(static_types))
            if br is None or er is None:
                return None
            upper = upper.add(tc.upper).add(br.bound.upper).add(er.bound.upper)
            lower = lower.add(tc.lower)
            if stmt.orelse:
                lower = lower.add(_min_comparable(br.bound.lower, er.bound.lower))
            if br.terminated and er.terminated:
                return _StmtFlowResult(
                    CostBound(upper, lower), sizes, types, static_types, True, None, frozenset()
                )
            if br.terminated:
                sizes, types, static_types = er.sizes, er.types, er.static_types
            elif er.terminated:
                sizes, types, static_types = br.sizes, br.types, br.static_types
            else:
                sizes = _merge_var_sizes(br.sizes, er.sizes)
                types = {k: v for k, v in br.types.items() if er.types.get(k) == v}
                static_types = {
                    k: v for k, v in br.static_types.items() if er.static_types.get(k) == v
                }
            need_cond = (
                (br.terminated != er.terminated)
                or (br.exit_pre is not cur_pre)
                or (er.exit_pre is not cur_pre)
                or (br.exit_unbounded != cur_unbounded)
                or (er.exit_unbounded != cur_unbounded)
            )
            cond_b = None
            if need_cond:
                test_has_walrus = any(isinstance(n, ast.NamedExpr) for n in ast.walk(stmt.test))
                if (
                    not test_has_walrus
                    and cur_pre is not None
                    and pre_ctx is not None
                    and param_syms is not None
                ):
                    test_mod = collect_modified_vars(
                        [ast.Expr(value=stmt.test)],
                        alias_map=alias_map,
                        callee_mutates_arg=callee_mut,
                    )
                    clean_param_syms = {
                        k: v for k, v in param_syms.items() if k not in modified_names and k not in test_mod
                    }
                    unsup_b = len(pre_ctx.unsupported)
                    axioms_b = len(pre_ctx.axioms)
                    tsv = encode_expr(stmt.test, clean_param_syms, pre_ctx, cur_pre, record_checks=False)
                    ok = tsv is not None and len(pre_ctx.unsupported) == unsup_b
                    del pre_ctx.unsupported[unsup_b:]
                    if ok and tsv is not None:
                        cond_b = truthy_bool(tsv)
                    if cond_b is None:
                        del pre_ctx.axioms[axioms_b:]
            if br.terminated and not er.terminated:
                if (
                    cond_b is not None
                    and er.exit_pre is not None
                    and pre_ctx is not None
                    and param_syms is not None
                ):
                    z3 = require_z3()
                    cur_pre = conjoin(er.exit_pre, z3.Not(cond_b))
                    cur_unbounded = _compute_unbounded_params(param_syms, cur_pre, pre_ctx.axioms, timeout_ms)
                else:
                    cur_pre = None
                    cur_unbounded = frozenset()
            elif er.terminated and not br.terminated:
                if (
                    cond_b is not None
                    and br.exit_pre is not None
                    and pre_ctx is not None
                    and param_syms is not None
                ):
                    z3 = require_z3()
                    cur_pre = conjoin(br.exit_pre, cond_b)
                    cur_unbounded = _compute_unbounded_params(param_syms, cur_pre, pre_ctx.axioms, timeout_ms)
                else:
                    cur_pre = None
                    cur_unbounded = frozenset()
            elif need_cond:
                if (
                    br.exit_pre is not None
                    and er.exit_pre is not None
                    and pre_ctx is not None
                    and param_syms is not None
                ):
                    z3 = require_z3()
                    if cond_b is not None:
                        cur_pre = z3.Or(conjoin(cond_b, br.exit_pre), conjoin(z3.Not(cond_b), er.exit_pre))
                    else:
                        cur_pre = z3.Or(br.exit_pre, er.exit_pre)
                    cur_unbounded = _compute_unbounded_params(param_syms, cur_pre, pre_ctx.axioms, timeout_ms)
                else:
                    cur_pre = None
                    cur_unbounded = frozenset()
        elif isinstance(stmt, ast.For):
            ic = _ec(stmt.iter)
            if ic is None:
                return None
            iter_up = iter_size_bigo(
                stmt.iter,
                size_map,
                var_sizes=sizes,
                mod=mod,
                scope_id=fn_sid,
                modified_vars=modified_names,
            )
            if iter_up is None:
                hints.append(
                    Hint(
                        code=ReasonCode.COMPLEXITY_UNPROVEN,
                        message=f"Cannot bound `for` loop iterable `{ast.unparse(stmt.iter)}` on line {stmt.lineno}.",
                        location=SourceLocation.from_node(fn.filename, stmt),
                        suggestion="Iterate over `range(...)` or a statically sized container.",
                    )
                )
                return None
            iter_lo = _iter_lower_bigo(
                stmt.iter,
                size_map,
                sizes,
                cur_unbounded,
                mod,
                fn_sid,
                param_syms=param_syms,
                pre=cur_pre,
                pre_ctx=pre_ctx,
                timeout_ms=timeout_ms,
            )
            _apply_named_exprs(stmt.iter)
            is_rng = _is_range_call(stmt.iter, mod, fn_sid)
            outer_tgt_sizes = (
                {stmt.target.id: iter_up}
                if (is_rng and isinstance(stmt.target, ast.Name))
                else None
            )
            entry_types = dict(types)
            entry_st = dict(static_types)
            elem_st = (
                INT_T
                if is_rng
                else _iterable_elem_static_type(
                    stmt.iter,
                    types,
                    static_types,
                    mod,
                    fn_sid,
                    callgraph=callgraph,
                    stubs=stubs,
                )
            )
            _bind_target_static_types(stmt.target, elem_st, entry_types, entry_st)
            loop_sizes, loop_types, loop_st = _apply_loop_growth(
                stmt.body,
                iter_up,
                sizes,
                entry_types,
                size_map,
                mod,
                fn_sid,
                fn=fn,
                base_static_types=entry_st,
                outer_target_sizes=outer_tgt_sizes,
                callgraph=callgraph,
                stubs=stubs,
            )
            target_names = [tname for tname, _ in collect_target_names(stmt.target)]
            for tname in target_names:
                loop_sizes[tname] = iter_up if (is_rng and isinstance(stmt.target, ast.Name)) else None

            loop_mod = collect_modified_vars([stmt], alias_map=alias_map, callee_mutates_arg=callee_mut)
            tgt_c = infer_expr_complexity(
                stmt.target,
                fn,
                mod,
                size_map,
                callgraph,
                stubs,
                var_sizes=loop_sizes,
                var_types=loop_types,
                var_static_types=loop_st,
                hints=hints,
                active=active,
                skip_call_ids=skip_call_ids,
                scope_id=fn_sid,
                target_vars=target_vars,
                unbounded_vars=cur_unbounded,
                cfgs=cfgs,
                callee_req_sites=callee_req_sites,
                modified_vars=modified_names | loop_mod,
            )
            br = _sub(stmt.body, dict(loop_sizes), dict(loop_types), dict(loop_st), extra_modified=loop_mod)
            if tgt_c is None or br is None:
                return None
            try:
                upper = upper.add(ic.upper).add(iter_up.mul(tgt_c.upper.add(br.bound.upper)))
            except InvalidSpecError:
                return None
            lower = lower.add(ic.lower)
            if not has_loop_exit(stmt.body):
                try:
                    lower = lower.add(iter_lo.mul(br.bound.lower))
                except InvalidSpecError:
                    pass
            # If the loop may execute 0 iterations, reconcile loop target types with pre-loop types.
            exit_types = dict(loop_types)
            exit_st = dict(loop_st)
            for tname in target_names:
                if tname not in types or exit_types.get(tname) != types[tname]:
                    exit_types.pop(tname, None)
                if tname not in static_types or exit_st.get(tname) != static_types[tname]:
                    exit_st.pop(tname, None)
            for_orelse_terminated = False
            if stmt.orelse:
                orr = _sub(stmt.orelse, dict(loop_sizes), dict(exit_types), dict(exit_st))
                if orr is None:
                    return None
                for_orelse_terminated = orr.terminated
                upper = upper.add(orr.bound.upper)
                if not has_loop_exit(stmt.body):
                    lower = lower.add(orr.bound.lower)
                sizes = _merge_var_sizes(loop_sizes, orr.sizes)
                types = {k: v for k, v in exit_types.items() if orr.types.get(k) == v}
                static_types = {k: v for k, v in exit_st.items() if orr.static_types.get(k) == v}
            else:
                sizes, types, static_types = loop_sizes, exit_types, exit_st
            if (
                br.terminated
                or for_orelse_terminated
                or _stmts_may_return_or_raise(stmt.body)
                or _stmts_may_return_or_raise(stmt.orelse)
            ):
                cur_pre = None
                cur_unbounded = frozenset()
        elif isinstance(stmt, ast.AsyncFor):
            hints.append(
                Hint(
                    code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                    message=f"`async for` loop on line {stmt.lineno} has unbounded asynchronous stream length.",
                    location=SourceLocation.from_node(fn.filename, stmt),
                    suggestion="Bound iteration count explicitly.",
                )
            )
            return None
        elif isinstance(stmt, ast.While):
            w_iters = infer_while_iters(
                fn,
                mod,
                stmt,
                size_map,
                callgraph,
                stubs,
                timeout_ms=timeout_ms,
                bmc_depth=bmc_depth,
                hints=hints,
                cfg=cfg,
                cfgs=cfgs,
                unbounded_vars=cur_unbounded,
            )
            if w_iters is None:
                return None
            loop_sizes, loop_types, loop_st = _apply_loop_growth(
                stmt.body,
                w_iters.upper,
                sizes,
                types,
                size_map,
                mod,
                fn_sid,
                fn=fn,
                base_static_types=static_types,
                callgraph=callgraph,
                stubs=stubs,
            )
            w_mod = collect_modified_vars([stmt], alias_map=alias_map, callee_mutates_arg=callee_mut)
            test_c = infer_expr_complexity(
                stmt.test,
                fn,
                mod,
                size_map,
                callgraph,
                stubs,
                var_sizes=loop_sizes,
                var_types=loop_types,
                var_static_types=loop_st,
                hints=hints,
                active=active,
                skip_call_ids=skip_call_ids,
                scope_id=fn_sid,
                target_vars=target_vars,
                unbounded_vars=cur_unbounded,
                cfgs=cfgs,
                callee_req_sites=callee_req_sites,
                modified_vars=modified_names | w_mod,
            )
            _apply_named_exprs(
                stmt.test,
                target_sizes=loop_sizes,
                target_types=loop_types,
                target_st=loop_st,
            )
            br = _sub(stmt.body, dict(loop_sizes), dict(loop_types), dict(loop_st), extra_modified=w_mod)
            if test_c is None or br is None:
                return None
            try:
                upper = upper.add(test_c.upper).add(w_iters.upper.mul(test_c.upper.add(br.bound.upper)))
            except InvalidSpecError:
                return None
            lower = lower.add(test_c.lower)
            if not has_loop_exit(stmt.body):
                try:
                    lower = lower.add(w_iters.lower.mul(test_c.lower.add(br.bound.lower)))
                except InvalidSpecError:
                    pass
            while_orelse_terminated = False
            if stmt.orelse:
                orr = _sub(stmt.orelse, dict(loop_sizes), dict(loop_types), dict(loop_st))
                if orr is None:
                    return None
                while_orelse_terminated = orr.terminated
                upper = upper.add(orr.bound.upper)
                sizes = _merge_var_sizes(loop_sizes, orr.sizes)
                types = {k: v for k, v in loop_types.items() if orr.types.get(k) == v}
                static_types = {k: v for k, v in loop_st.items() if orr.static_types.get(k) == v}
            else:
                sizes, types, static_types = loop_sizes, loop_types, loop_st
            if (
                br.terminated
                or while_orelse_terminated
                or _stmts_may_return_or_raise(stmt.body)
                or _stmts_may_return_or_raise(stmt.orelse)
            ):
                cur_pre = None
                cur_unbounded = frozenset()
        elif isinstance(stmt, (ast.With, ast.AsyncWith)):
            with_mod: set[str] = set()
            for item in stmt.items:
                cc = _ec(item.context_expr)
                if cc is None:
                    return None
                upper, lower = upper.add(cc.upper), lower.add(cc.lower)
                with_mod |= _collect_walrus_targets(item.context_expr)
                with_mod |= collect_modified_vars(
                    [ast.Expr(item.context_expr)],
                    alias_map=alias_map,
                    callee_mutates_arg=callee_mut,
                )
                _apply_named_exprs(item.context_expr)
                if item.optional_vars is not None:
                    tc = _target_cost(item.optional_vars)
                    if tc is None:
                        return None
                    upper, lower = upper.add(tc.upper), lower.add(tc.lower)
                    for nm, _ in collect_target_names(item.optional_vars):
                        with_mod.add(nm)
                        sizes[nm] = None
                        types.pop(nm, None)
                        static_types.pop(nm, None)
            wr = _sub(stmt.body, sizes, types, static_types, extra_modified=with_mod)
            if wr is None:
                return None
            sizes, types, static_types = wr.sizes, wr.types, wr.static_types
            upper, lower = upper.add(wr.bound.upper), lower.add(wr.bound.lower)
            if wr.terminated:
                return _StmtFlowResult(
                    CostBound(upper, lower), sizes, types, static_types, True, None, frozenset()
                )
            if wr.exit_pre is not cur_pre or wr.exit_unbounded != cur_unbounded:
                cur_pre = wr.exit_pre
                cur_unbounded = wr.exit_unbounded if wr.exit_unbounded is not None else frozenset()
        elif isinstance(stmt, (ast.Try, ast.TryStar)):
            pre_try_types = dict(types)
            pre_try_st = dict(static_types)
            br = _sub(stmt.body, dict(sizes), dict(types), dict(static_types))
            if br is None:
                return None
            upper = upper.add(br.bound.upper)
            try_body_mod = set(
                collect_modified_vars(
                    stmt.body,
                    alias_map=alias_map,
                    callee_mutates_arg=callee_mut,
                )
            )
            exc_sizes = dict(sizes)
            for nm in collect_modified_vars(stmt.body):
                exc_sizes[nm] = None
            exc_types, exc_st = _preserved_region_types(
                stmt.body,
                pre_try_types,
                pre_try_st,
                mod,
                fn_sid,
                alias_map=alias_map,
                callee_mut=callee_mut,
                callgraph=callgraph,
                stubs=stubs,
            )
            merged_sizes = br.sizes if not br.terminated else dict(exc_sizes)
            exit_types_list: list[dict[str, str]] = []
            exit_st_list: list[dict[str, StaticType]] = []
            if not br.terminated and not stmt.orelse:
                exit_types_list.append(br.types)
                exit_st_list.append(br.static_types)
            for h in stmt.handlers:
                h_mod = set(try_body_mod)
                if h.type is not None:
                    htc = _ec(h.type)
                    if htc is None:
                        return None
                    upper = upper.add(htc.upper)
                    h_mod |= _collect_walrus_targets(h.type)
                h_sz = dict(exc_sizes)
                h_tp = dict(exc_types)
                h_st = dict(exc_st)
                if h.name is not None:
                    h_mod.add(h.name)
                    h_sz[h.name] = None
                    h_tp.pop(h.name, None)
                    h_st.pop(h.name, None)
                hr = _sub(h.body, h_sz, h_tp, h_st, extra_modified=h_mod)
                if hr is None:
                    return None
                upper = upper.add(hr.bound.upper)
                if not hr.terminated:
                    merged_sizes = _merge_var_sizes(merged_sizes, hr.sizes)
                    exit_types_list.append(hr.types)
                    exit_st_list.append(hr.static_types)
            if stmt.orelse and not br.terminated:
                orr = _sub(
                    stmt.orelse,
                    dict(br.sizes),
                    dict(br.types),
                    dict(br.static_types),
                    extra_modified=try_body_mod,
                )
                if orr is None:
                    return None
                upper = upper.add(orr.bound.upper)
                if not orr.terminated:
                    merged_sizes = _merge_var_sizes(merged_sizes, orr.sizes)
                    exit_types_list.append(orr.types)
                    exit_st_list.append(orr.static_types)
            sizes = merged_sizes
            if exit_types_list:
                types = _intersect_mappings(exit_types_list)
                static_types = _intersect_mappings(exit_st_list)
            else:
                try_no_fin = ast.Try(
                    body=stmt.body,
                    handlers=stmt.handlers,
                    orelse=stmt.orelse,
                    finalbody=[],
                )
                types, static_types = _preserved_region_types(
                    [try_no_fin],
                    pre_try_types,
                    pre_try_st,
                    mod,
                    fn_sid,
                    alias_map=alias_map,
                    callee_mut=callee_mut,
                    callgraph=callgraph,
                    stubs=stubs,
                )
            if stmt.finalbody:
                pre_fin_mod = set(
                    collect_modified_vars(
                        [*stmt.body, *stmt.orelse, *(s for h in stmt.handlers for s in h.body)],
                        alias_map=alias_map,
                        callee_mutates_arg=callee_mut,
                    )
                ) | {h.name for h in stmt.handlers if h.name is not None}
                for h in stmt.handlers:
                    if h.type is not None:
                        pre_fin_mod |= _collect_walrus_targets(h.type)
                fin_in = dict(sizes)
                for nm in collect_modified_vars([stmt]):
                    fin_in[nm] = None
                try_no_fin = ast.Try(
                    body=stmt.body,
                    handlers=stmt.handlers,
                    orelse=stmt.orelse,
                    finalbody=[],
                )
                fin_types, fin_st = _preserved_region_types(
                    [try_no_fin],
                    pre_try_types,
                    pre_try_st,
                    mod,
                    fn_sid,
                    alias_map=alias_map,
                    callee_mut=callee_mut,
                    callgraph=callgraph,
                    stubs=stubs,
                )
                fr = _sub(stmt.finalbody, fin_in, fin_types, fin_st, extra_modified=pre_fin_mod)
                if fr is None:
                    return None
                sizes, types, static_types = fr.sizes, fr.types, fr.static_types
                upper = upper.add(fr.bound.upper)
                lower = lower.add(fr.bound.lower)
                if fr.terminated:
                    return _StmtFlowResult(
                        CostBound(upper, lower), sizes, types, static_types, True, None, frozenset()
                    )
            if (
                br.terminated
                or any(
                    _stmts_may_return_or_raise(s_seq)
                    for s_seq in (stmt.body, stmt.orelse, stmt.finalbody)
                )
                or any(_stmts_may_return_or_raise(h.body) for h in stmt.handlers)
            ):
                cur_pre = None
                cur_unbounded = frozenset()
        elif isinstance(stmt, ast.Match):
            sc = _ec(stmt.subject)
            if sc is None:
                return None
            upper, lower = upper.add(sc.upper), lower.add(sc.lower)
            subj_mod = _collect_walrus_targets(stmt.subject) | set(
                collect_modified_vars(
                    [ast.Expr(stmt.subject)],
                    alias_map=alias_map,
                    callee_mutates_arg=callee_mut,
                )
            )
            _apply_named_exprs(stmt.subject)
            case_sizes: list[dict[str, BigO | None]] = []
            case_types: list[dict[str, str]] = []
            case_st: list[dict[str, StaticType]] = []
            guard_walrus_mod: set[str] = set()
            for case in stmt.cases:
                c_mod = set(subj_mod)
                c_sz = dict(sizes)
                c_tp = dict(types)
                c_st = dict(static_types)
                for pname, _ in collect_pattern_names(case.pattern):
                    c_mod.add(pname)
                    c_sz[pname] = None
                    c_tp.pop(pname, None)
                    c_st.pop(pname, None)
                if case.guard is not None:
                    gc = infer_expr_complexity(
                        case.guard,
                        fn,
                        mod,
                        size_map,
                        callgraph,
                        stubs,
                        var_sizes=c_sz,
                        var_types=c_tp,
                        var_static_types=c_st,
                        hints=hints,
                        active=active,
                        skip_call_ids=skip_call_ids,
                        scope_id=fn_sid,
                        target_vars=target_vars,
                        unbounded_vars=cur_unbounded,
                        cfgs=cfgs,
                        callee_req_sites=callee_req_sites,
                        modified_vars=modified_names | c_mod,
                    )
                    if gc is None:
                        return None
                    upper = upper.add(gc.upper)
                    g_walrus = _collect_walrus_targets(case.guard)
                    guard_walrus_mod |= g_walrus
                    c_mod |= g_walrus
                    c_mod |= collect_modified_vars(
                        [ast.Expr(case.guard)],
                        alias_map=alias_map,
                        callee_mutates_arg=callee_mut,
                    )
                    _apply_named_exprs(
                        case.guard,
                        target_sizes=c_sz,
                        target_types=c_tp,
                        target_st=c_st,
                    )
                    _apply_named_exprs(case.guard, conditional=True)
                cr = _sub(case.body, c_sz, c_tp, c_st, extra_modified=c_mod)
                if cr is None:
                    return None
                upper = upper.add(cr.bound.upper)
                if not cr.terminated:
                    case_sizes.append(cr.sizes)
                    case_types.append(cr.types)
                    case_st.append(cr.static_types)
            exhaustive = _is_match_exhaustive(stmt.cases)
            if not exhaustive:
                case_types.append({k: v for k, v in types.items() if k not in guard_walrus_mod})
                case_st.append({k: v for k, v in static_types.items() if k not in guard_walrus_mod})
            if case_sizes:
                acc = case_sizes[0]
                for cs in case_sizes[1:]:
                    acc = _merge_var_sizes(acc, cs)
                sizes = _merge_var_sizes(sizes, acc)
            else:
                for nm in collect_modified_vars([stmt]):
                    sizes[nm] = None
            if case_types:
                types = _intersect_mappings(case_types)
                static_types = _intersect_mappings(case_st)
            elif exhaustive:
                return _StmtFlowResult(
                    CostBound(upper, lower), sizes, types, static_types, True, None, frozenset()
                )
            else:
                types, static_types = _preserved_region_types(
                    [stmt],
                    types,
                    static_types,
                    mod,
                    fn_sid,
                    alias_map=alias_map,
                    callee_mut=callee_mut,
                    callgraph=callgraph,
                    stubs=stubs,
                )
            if any(_stmts_may_return_or_raise(case.body) for case in stmt.cases):
                cur_pre = None
                cur_unbounded = frozenset()
        elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for dec in stmt.decorator_list:
                dc = _ec(dec)
                if dc is None:
                    return None
                upper, lower = upper.add(dc.upper), lower.add(dc.lower)
            for d in stmt.args.defaults:
                dc = _ec(d)
                if dc is None:
                    return None
                upper, lower = upper.add(dc.upper), lower.add(dc.lower)
            for d in stmt.args.kw_defaults:
                if d is not None:
                    dc = _ec(d)
                    if dc is None:
                        return None
                    upper, lower = upper.add(dc.upper), lower.add(dc.lower)
            sizes[stmt.name] = None
            types.pop(stmt.name, None)
            static_types.pop(stmt.name, None)
        elif isinstance(stmt, ast.ClassDef):
            for dec in stmt.decorator_list:
                dc = _ec(dec)
                if dc is None:
                    return None
                upper, lower = upper.add(dc.upper), lower.add(dc.lower)
            for base in stmt.bases:
                bc_e = _ec(base)
                if bc_e is None:
                    return None
                upper, lower = upper.add(bc_e.upper), lower.add(bc_e.lower)
            for kw in stmt.keywords:
                kc = _ec(kw.value)
                if kc is None:
                    return None
                upper, lower = upper.add(kc.upper), lower.add(kc.lower)
            sizes[stmt.name] = None
            types.pop(stmt.name, None)
            static_types.pop(stmt.name, None)
        else:
            hints.append(
                Hint(
                    code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                    message=f"Unsupported statement `{type(stmt).__name__}` on line {stmt.lineno} in complexity analysis.",
                    location=SourceLocation.from_node(fn.filename, stmt),
                    suggestion="Rewrite using supported structured control-flow statements.",
                )
            )
            return None

        modified_names.update(
            collect_modified_vars([stmt], alias_map=alias_map, callee_mutates_arg=callee_mut)
        )

    return _StmtFlowResult(
        CostBound(upper, lower), sizes, types, static_types, False, cur_pre, cur_unbounded
    )


def _update_expr_mutation_sizes(
    expr: ast.AST | None,
    sizes: dict[str, BigO | None],
    size_map: Mapping[str, str],
    mod: ParsedModule,
    scope_id: int,
    *,
    alias_map: Mapping[str, AbstractSet[str]] | None = None,
    callee_mut: Callable[[ast.Call], frozenset[int] | None] | None = None,
    var_types: Mapping[str, str] | None = None,
) -> None:
    if expr is None or isinstance(
        expr, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)
    ):
        return
    for ch in ast.iter_child_nodes(expr):
        _update_expr_mutation_sizes(
            ch,
            sizes,
            size_map,
            mod,
            scope_id,
            alias_map=alias_map,
            callee_mut=callee_mut,
            var_types=var_types,
        )
    if not isinstance(expr, ast.Call):
        return
    amap = alias_map or {}
    vtypes = var_types or {}
    if isinstance(expr.func, ast.Attribute) and expr.func.attr in MUTATING_CONTAINER_METHODS:
        attr = expr.func.attr
        unbound = is_unbound_container_call(expr, mod, scope_id)
        recv = (expr.args[0] if expr.args else None) if unbound else expr.func.value
        args = expr.args[1:] if unbound else expr.args
        rn = root_name(recv) if recv is not None else None
        if rn is not None:
            for al in _alias_peers(rn, amap, include_self=False):
                sizes[al] = None
            aliases = _alias_peers(rn, amap, include_self=True)
            if attr in ("append", "insert", "add", "setdefault"):
                cur = sizes.get(rn)
                if cur is not None:
                    sizes[rn] = cur.add(BigO.constant())
            elif attr in ("extend", "update", "symmetric_difference_update"):
                if any(load_names(a) & aliases for a in args):
                    sizes[rn] = None
                else:
                    cur = sizes.get(rn)
                    total_asz: BigO | None = BigO.constant()
                    for a in args:
                        asz = iter_size_bigo(a, size_map, var_sizes=sizes, mod=mod, scope_id=scope_id)
                        if asz is None:
                            total_asz = None
                            break
                        total_asz = total_asz.add(asz)
                    sizes[rn] = cur.add(total_asz) if (cur is not None and total_asz is not None) else None
            elif attr == "clear":
                sizes[rn] = BigO.constant()
    if callee_mut is not None and not _is_known_container_mut_call(expr, mod, scope_id, vtypes):
        for an in _callee_mutated_arg_roots(expr, callee_mut):
            for al in _alias_peers(an, amap, include_self=True):
                sizes[al] = None


# ---------------------------------------------------------------------------
# Z3-backed `while` iteration counter over Stage 3 `LoopIR`
# ---------------------------------------------------------------------------


def infer_while_iters(
    fn: ParsedFunction,
    mod: ParsedModule,
    loop: ast.While,
    size_map: Mapping[str, str],
    callgraph: CallGraph,
    stubs: StubRegistry,
    *,
    timeout_ms: int = 5_000,
    bmc_depth: int = 16,
    hints: list[Hint] | None = None,
    cfg: SSACFG | None = None,
    cfgs: Mapping[str, SSACFG] | None = None,
    unbounded_vars: AbstractSet[str] | None = None,
) -> CostBound | None:
    """Use Z3 and ``SSACFG`` ``LoopIR`` to classify a ``while`` loop's iteration count."""
    z3 = require_z3()
    out_hints = hints if hints is not None else []
    loc = SourceLocation.from_node(fn.filename, loop)
    anns = fn.loop_annotations.get(id(loop))
    if anns is None or not anns.decreases:
        out_hints.append(
            Hint(
                code=ReasonCode.MISSING_DECREASES,
                message=f"`while` loop on line {loc.line} lacks `# decreases: <expr>` for complexity proof.",
                location=loc,
                suggestion="Add `# decreases: <int_expr>` so Z3 can bound loop iterations.",
            )
        )
        return None
    dup_err = check_single_decreases(anns.decreases, f"`while` loop on line {loc.line}")
    if dup_err is not None:
        out_hints.append(dup_err)
        return None
    rank_c = anns.decreases[0]

    active_cfg = cfg if cfg is not None else lookup_cfg(fn, mod, cfgs)
    loop_ir = active_cfg.loop_by_node_id(id(loop))
    if loop_ir is None:
        out_hints.append(
            Hint(
                code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                message=f"Could not locate lowered loop header for `while` on line {loc.line}.",
                location=loc,
                suggestion="Rewrite the loop in structured form.",
            )
        )
        return None

    ctx = make_encode_context(fn, mod, stubs, callgraph)
    ps, pr, sh = build_param_pre(fn, ctx)
    if sh:
        out_hints.extend(sh)
        return None

    entry_states = infer_loop_entry_states(
        fn=fn,
        mod=mod,
        cfg=active_cfg,
        target_loop=loop_ir,
        param_syms=ps,
        pre=pr,
        ctx=ctx,
        callgraph=callgraph,
        stubs=stubs,
        timeout_ms=timeout_ms,
        bmc_depth=bmc_depth,
        cfgs=cfgs,
    )
    if not entry_states:
        return CostBound(upper=BigO.constant(), lower=BigO.constant())

    total_upper = BigO.constant()
    lowers: list[BigO] = []

    for es in entry_states:
        r0_sv, r0_hints = encode_expr_checked(rank_c.expr, es.env, ctx, es.path_cond)
        if r0_sv is None or r0_hints or not isinstance(r0_sv.typ, IntType):
            if r0_hints:
                out_hints.extend(r0_hints)
            return None

        rinfo = _bound_initial_rank(r0_sv.val, ps, size_map, ctx.axioms, es.path_cond, timeout_ms)
        if rinfo is None:
            out_hints.append(
                Hint(
                    code=ReasonCode.COMPLEXITY_UNPROVEN,
                    message=f"Could not bound initial value of `# decreases: {rank_c.raw_expr}` in terms of input sizes.",
                    location=rank_c.location,
                    suggestion="Express the ranking function polynomially in `len(arr)` or integer size parameters.",
                )
            )
            return None

        havoc_env, _ = havoc_loop_env(
            stmts=loop.body,
            entry_env=es.env,
            ctx=ctx,
            fn=fn,
            mod=mod,
            callgraph=callgraph,
            stubs=stubs,
            prefix="cx",
            include_syntactic_aliases=es.overapprox,
        )

        inv_parts: list[Any] = []
        if anns.invariants:
            inv_err = verify_while_invariants_sound(
                fn=fn,
                mod=mod,
                cfg=active_cfg,
                cfgs=cfgs,
                loop_ir=loop_ir,
                invariants=anns.invariants,
                entry_states=[es],
                havoc_env=havoc_env,
                base_pre=es.path_cond,
                ctx=ctx,
                stubs=stubs,
                timeout_ms=timeout_ms,
                bmc_depth=bmc_depth,
            )
            if inv_err is not None:
                out_hints.append(inv_err)
                return None
            for ic in anns.invariants:
                isv, i_hints = encode_expr_checked(ic.expr, havoc_env, ctx, es.path_cond)
                if isv is None or i_hints or (ib := truthy_bool(isv)) is None:
                    if i_hints:
                        out_hints.extend(i_hints)
                    return None
                inv_parts.append(ib)
        inv_k = z3.And(*inv_parts) if inv_parts else z3.BoolVal(True)
        iter_base = conjoin(es.path_cond, inv_k)

        tsv, t_hints = encode_expr_checked(loop.test, havoc_env, ctx, iter_base)
        if tsv is None or t_hints or (cond_k := truthy_bool(tsv)) is None:
            if t_hints:
                out_hints.extend(t_hints)
            return None
        iter_pc = conjoin(iter_base, cond_k)

        rk_sv, rk_hints = encode_expr_checked(rank_c.expr, havoc_env, ctx, iter_pc)
        if rk_sv is None or rk_hints or not isinstance(rk_sv.typ, IntType):
            if rk_hints:
                out_hints.extend(rk_hints)
            return None

        s_nn = make_solver(timeout_ms)
        for ax in ctx.axioms:
            s_nn.add(ax)
        s_nn.add(iter_pc, rk_sv.val < 0)
        vnn, unk_rc, unk_msg = safe_solver_check(s_nn, z3)
        if vnn == z3.unknown:
            out_hints.append(
                Hint(
                    code=unk_rc or ReasonCode.SOLVER_UNKNOWN,
                    message=f"Could not verify `{rank_c.raw_expr} >= 0`: {unk_msg}",
                    location=rank_c.location,
                    suggestion="Simplify the ranking expression or increase `--timeout-ms`.",
                )
            )
            return None
        if vnn != z3.unsat:
            out_hints.append(
                Hint(
                    code=ReasonCode.NEGATIVE_RANK,
                    message=f"Rank `{rank_c.raw_expr}` could not be proved >= 0 during loop execution.",
                    location=rank_c.location,
                    suggestion="Add an `# invariant:` guaranteeing the ranking expression stays non-negative.",
                )
            )
            return None

        b_out, body_diags = run_loop_body_checked(
            fn=fn,
            mod=mod,
            cfg=active_cfg,
            cfgs=cfgs,
            loop_ir=loop_ir,
            in_state=_PathState(iter_pc, dict(havoc_env), (fn.qualname, f"while@L{loc.line}")),
            global_pre=es.path_cond,
            ctx=ctx,
            stubs=stubs,
            timeout_ms=timeout_ms,
            bmc_depth=bmc_depth,
        )
        if body_diags:
            out_hints.extend(body_diags)
            return None

        back_edges = [bs for bs in b_out if bs.status in ("normal", "continue")]
        if not back_edges:
            lowers.append(BigO.constant())
            continue

        all_halve_shifted = True
        all_halve_direct = True
        all_strict_dec = True
        all_unit_step = True

        for bs in back_edges:
            rn_sv, rn_hints = encode_expr_checked(rank_c.expr, bs.env, ctx, bs.path_cond)
            if rn_sv is None or rn_hints or not isinstance(rn_sv.typ, IntType):
                if rn_hints:
                    out_hints.extend(rn_hints)
                return None
            if all_strict_dec:
                vd, unk_rc, unk_msg = _check_unsat(
                    ctx.axioms, [bs.path_cond, rn_sv.val >= rk_sv.val], timeout_ms
                )
                if vd == z3.unknown:
                    out_hints.append(
                        Hint(
                            code=unk_rc or ReasonCode.SOLVER_UNKNOWN,
                            message=f"Could not verify decrease of `{rank_c.raw_expr}`: {unk_msg}",
                            location=rank_c.location,
                            suggestion="Simplify loop updates or increase `--timeout-ms`.",
                        )
                    )
                    return None
                if vd != z3.unsat:
                    all_strict_dec = False
            if all_halve_shifted:
                vh, _, _ = _check_unsat(
                    ctx.axioms, [bs.path_cond, 2 * (rn_sv.val + 1) > rk_sv.val + 1], timeout_ms
                )
                if vh != z3.unsat:
                    all_halve_shifted = False
            if all_halve_direct:
                vhd, _, _ = _check_unsat(
                    ctx.axioms,
                    [bs.path_cond, z3.Or(rk_sv.val < 1, 2 * rn_sv.val > rk_sv.val)],
                    timeout_ms,
                )
                if vhd != z3.unsat:
                    all_halve_direct = False
            if all_unit_step:
                vu, _, _ = _check_unsat(
                    ctx.axioms, [bs.path_cond, rn_sv.val < rk_sv.val - 1], timeout_ms
                )
                if vu != z3.unsat:
                    all_unit_step = False

        if not all_strict_dec:
            out_hints.append(
                Hint(
                    code=ReasonCode.NON_DECREASING_RANK,
                    message=f"Could not prove `{rank_c.raw_expr}` decreases on every iteration of line {loc.line}.",
                    location=rank_c.location,
                    suggestion="Strengthen `# invariant:` or verify loop progress.",
                )
            )
            return None

        stab_err = check_loop_type_stability(
            havoc_env,
            back_edges,
            [loop.test, rank_c.expr, *(ic.expr for ic in anns.invariants)],
            ctx.axioms,
            loc,
            timeout_ms,
        )
        if stab_err is not None:
            out_hints.append(stab_err)
            return None

        if rinfo.bigo == BigO.constant():
            lowers.append(BigO.constant())
            continue

        if all_halve_shifted or all_halve_direct:
            log_b = _log_of_bigo(rinfo.bigo)
            if log_b is not None:
                total_upper = total_upper.add(log_b)
                lowers.append(BigO.constant())
                continue

        total_upper = total_upper.add(rinfo.bigo)

        # Only assert a non-constant lower bound when the loop MUST run down through all ranks > 0.
        lo_es = BigO.constant()
        if (
            all_unit_step
            and not es.overapprox
            and rinfo.degree == 1
            and rinfo.param_name is not None
            and unbounded_vars
            and rinfo.param_name in unbounded_vars
            and not has_loop_exit(loop.body)
        ):
            p_sv = ps.get(rinfo.param_name)
            p_expr = (
                p_sv.val
                if (p_sv is not None and isinstance(p_sv.typ, IntType))
                else (p_sv.length if p_sv is not None else None)
            )
            if p_expr is not None:
                vc_stay, _, _ = _check_unsat(
                    ctx.axioms, [iter_base, rk_sv.val > 0, z3.Not(cond_k)], timeout_ms
                )
                vr_lo, _, _ = _check_unsat(
                    ctx.axioms, [es.path_cond, p_expr > 16, r0_sv.val < p_expr - 16], timeout_ms
                )
                if vc_stay == z3.unsat and vr_lo == z3.unsat:
                    lo_es = rinfo.bigo
        lowers.append(lo_es)

    if not lowers:
        return CostBound(total_upper, BigO.constant())
    combined_lo = lowers[0]
    for lb in lowers[1:]:
        combined_lo = _min_comparable(combined_lo, lb)
    return CostBound(upper=total_upper, lower=combined_lo)


def _check_unsat(
    axioms: Sequence[Any], constraints: Sequence[Any], timeout_ms: int
) -> tuple[Any, ReasonCode | None, str]:
    z3 = require_z3()
    s = make_solver(timeout_ms)
    for ax in axioms:
        s.add(ax)
    for c in constraints:
        s.add(c)
    return safe_solver_check(s, z3)


def _bound_initial_rank(
    r0: Any,
    param_syms: Mapping[str, SymVal],
    size_map: Mapping[str, str],
    axioms: Sequence[Any],
    pre: Any,
    timeout_ms: int,
) -> _RankBoundInfo | None:
    """Verify via Z3 the tightest polynomial symbolic upper bound for initial rank ``r0``."""
    z3 = require_z3()

    def _proves_le(bound_expr: Any) -> bool:
        v, _, _ = _check_unsat(axioms, [pre, r0 > bound_expr], timeout_ms)
        return v == z3.unsat

    if _proves_le(z3.IntVal(10_000)):
        return _RankBoundInfo(None, None, BigO.constant(), degree=0, coeff=0)

    sized_exprs: list[tuple[str, str, Any]] = []
    for pname, sv in param_syms.items():
        vname = size_map.get(pname, pname)
        if isinstance(sv.typ, (ListType, EmptyListType, DictType, EmptyDictType, StrType)) and sv.length is not None:
            sized_exprs.append((pname, vname, sv.length))
        elif isinstance(sv.typ, IntType):
            sized_exprs.append((pname, vname, z3.If(sv.val >= 0, sv.val, -sv.val)))

    for coeff in (1, 2, 3, 4, 8, 16):
        for pname, vname, sexpr in sized_exprs:
            if _proves_le(coeff * sexpr + 16):
                return _RankBoundInfo(vname, pname, _var_bigo(vname), degree=1, coeff=coeff)

    for i, (pa, va, sa) in enumerate(sized_exprs):
        for coeff in (1, 2, 4):
            if _proves_le(coeff * sa * sa + coeff * sa + 16):
                return _RankBoundInfo(
                    va,
                    pa,
                    BigO.from_terms([Term.from_maps(poly_exps={va: Fraction(2)})]),
                    degree=2,
                    coeff=coeff,
                )
        for _, vb, sb in sized_exprs[i + 1 :]:
            if _proves_le(sa + sb + 16):
                return _RankBoundInfo(
                    None,
                    None,
                    BigO.from_terms(
                        [
                            Term.from_maps(poly_exps={va: Fraction(1)}),
                            Term.from_maps(poly_exps={vb: Fraction(1)}),
                        ]
                    ),
                    degree=-1,
                    coeff=1,
                )
            if _proves_le(sa * sb + 16):
                return _RankBoundInfo(
                    None,
                    None,
                    BigO.from_terms([Term.from_maps(poly_exps={va: Fraction(1), vb: Fraction(1)})]),
                    degree=-1,
                    coeff=1,
                )
    return None


# ---------------------------------------------------------------------------
# Recursive recurrence complexity & exact same-path branching count
# ---------------------------------------------------------------------------


def _max_same_path_rec_calls(
    stmts: Sequence[ast.stmt], rec_call_ids: AbstractSet[int]
) -> int | None:
    """Return the maximum number of calls in ``rec_call_ids`` executed along a single path.

    Returns ``None`` if any recursive call occurs inside a loop, comprehension,
    generator expression, or lambda (non-constant branching factor). Properly
    distinguishes mutually exclusive early-return arms instead of summing them.
    """

    def _has_rec(node: ast.AST) -> bool:
        return any(isinstance(n, ast.Call) and id(n) in rec_call_ids for n in ast.walk(node))

    def _count_expr(e: ast.AST) -> int | None:
        if isinstance(e, ast.Lambda):
            total = 0
            for d in e.args.defaults:
                c = _count_expr(d)
                if c is None:
                    return None
                total += c
            for d in e.args.kw_defaults:
                if d is not None:
                    c = _count_expr(d)
                    if c is None:
                        return None
                    total += c
            return None if _has_rec(e.body) else total
        if isinstance(e, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            first = _count_expr(e.generators[0].iter) if e.generators else 0
            if first is None:
                return None
            for gi, gen in enumerate(e.generators):
                if gi > 0 and _has_rec(gen.iter):
                    return None
                if any(_has_rec(cond) for cond in gen.ifs):
                    return None
            if isinstance(e, ast.DictComp):
                if _has_rec(e.key) or _has_rec(e.value):
                    return None
            elif _has_rec(e.elt):
                return None
            return first
        if isinstance(e, ast.IfExp):
            tc = _count_expr(e.test)
            bc = _count_expr(e.body)
            oc = _count_expr(e.orelse)
            if tc is None or bc is None or oc is None:
                return None
            return tc + max(bc, oc)
        if isinstance(e, ast.Call):
            fc = _count_expr(e.func)
            if fc is None:
                return None
            total = fc + (1 if id(e) in rec_call_ids else 0)
            for a in e.args:
                ac = _count_expr(a)
                if ac is None:
                    return None
                total += ac
            for kw in e.keywords:
                kc = _count_expr(kw.value)
                if kc is None:
                    return None
                total += kc
            return total
        total = 0
        for ch in ast.iter_child_nodes(e):
            cc = _count_expr(ch)
            if cc is None:
                return None
            total += cc
        return total

    def _walk(seq: Sequence[ast.stmt]) -> tuple[int, int, bool] | None:
        """Return ``(max_on_exit_path, max_on_fallthrough_path, always_exits)``."""
        best_exit = 0
        cur_fall = 0
        for stmt in seq:
            if isinstance(stmt, ast.If):
                tc = _count_expr(stmt.test)
                tr = _walk(stmt.body)
                er = _walk(stmt.orelse)
                if tc is None or tr is None or er is None:
                    return None
                t_exit, t_fall, t_always = tr
                e_exit, e_fall, e_always = er
                base = cur_fall + tc
                best_exit = max(best_exit, base + t_exit, base + e_exit)
                if t_always and e_always:
                    return (best_exit, 0, True)
                if t_always:
                    cur_fall = base + e_fall
                elif e_always:
                    cur_fall = base + t_fall
                else:
                    cur_fall = base + max(t_fall, e_fall)
            elif isinstance(stmt, ast.Return):
                vc = _count_expr(stmt.value) if stmt.value is not None else 0
                if vc is None:
                    return None
                best_exit = max(best_exit, cur_fall + vc)
                return (best_exit, 0, True)
            elif isinstance(stmt, ast.Raise):
                ec = _count_expr(stmt.exc) if stmt.exc is not None else 0
                cc = _count_expr(stmt.cause) if stmt.cause is not None else 0
                if ec is None or cc is None:
                    return None
                best_exit = max(best_exit, cur_fall + ec + cc)
                return (best_exit, 0, True)
            elif isinstance(stmt, (ast.Break, ast.Continue)):
                best_exit = max(best_exit, cur_fall)
                return (best_exit, 0, True)
            elif isinstance(stmt, ast.Assign):
                vc = _count_expr(stmt.value)
                if vc is None:
                    return None
                cur_fall += vc
                for tgt in stmt.targets:
                    tc = _count_expr(tgt)
                    if tc is None:
                        return None
                    cur_fall += tc
            elif isinstance(stmt, ast.AnnAssign):
                tc = _count_expr(stmt.target)
                vc = _count_expr(stmt.value) if stmt.value is not None else 0
                if tc is None or vc is None:
                    return None
                cur_fall += tc + vc
            elif isinstance(stmt, ast.AugAssign):
                tc = _count_expr(stmt.target)
                vc = _count_expr(stmt.value)
                if tc is None or vc is None:
                    return None
                cur_fall += tc + vc
            elif isinstance(stmt, ast.Expr):
                vc = _count_expr(stmt.value)
                if vc is None:
                    return None
                cur_fall += vc
            elif isinstance(stmt, ast.Assert):
                tc = _count_expr(stmt.test)
                mc = _count_expr(stmt.msg) if stmt.msg is not None else 0
                if tc is None or mc is None:
                    return None
                best_exit = max(best_exit, cur_fall + tc + mc)
                cur_fall += tc
            elif isinstance(stmt, ast.Delete):
                for tgt in stmt.targets:
                    tc = _count_expr(tgt)
                    if tc is None:
                        return None
                    cur_fall += tc
            elif isinstance(stmt, (ast.For, ast.AsyncFor)):
                ic = _count_expr(stmt.iter)
                if ic is None or any(_has_rec(s) for s in stmt.body) or _has_rec(stmt.target):
                    return None
                cur_fall += ic
                orr = _walk(stmt.orelse)
                if orr is None:
                    return None
                o_exit, o_fall, _ = orr
                best_exit = max(best_exit, cur_fall + o_exit)
                cur_fall += o_fall
            elif isinstance(stmt, ast.While):
                if _has_rec(stmt.test) or any(_has_rec(s) for s in stmt.body):
                    return None
                orr = _walk(stmt.orelse)
                if orr is None:
                    return None
                o_exit, o_fall, _ = orr
                best_exit = max(best_exit, cur_fall + o_exit)
                cur_fall += o_fall
            elif isinstance(stmt, (ast.With, ast.AsyncWith)):
                for item in stmt.items:
                    cc = _count_expr(item.context_expr)
                    if cc is None:
                        return None
                    cur_fall += cc
                wr = _walk(stmt.body)
                if wr is None:
                    return None
                w_exit, w_fall, w_always = wr
                best_exit = max(best_exit, cur_fall + w_exit)
                if w_always:
                    return (best_exit, 0, True)
                cur_fall += w_fall
            elif isinstance(stmt, (ast.Try, ast.TryStar)):
                br = _walk(stmt.body)
                if br is None:
                    return None
                b_exit, b_fall, b_always = br
                h_max_exit = 0
                h_max_fall = 0
                for h in stmt.handlers:
                    hr = _walk(h.body)
                    if hr is None:
                        return None
                    h_max_exit = max(h_max_exit, hr[0])
                    h_max_fall = max(h_max_fall, hr[1])
                o_exit, o_fall = 0, 0
                if stmt.orelse and not b_always:
                    orr = _walk(stmt.orelse)
                    if orr is None:
                        return None
                    o_exit, o_fall, _ = orr
                f_exit, f_fall, f_always = 0, 0, False
                if stmt.finalbody:
                    fr = _walk(stmt.finalbody)
                    if fr is None:
                        return None
                    f_exit, f_fall, f_always = fr
                body_peak = max(b_exit, b_fall)
                best_exit = max(
                    best_exit,
                    cur_fall + max(b_exit, body_peak + h_max_exit, b_fall + o_exit) + max(f_exit, f_fall),
                )
                if f_always:
                    return (best_exit, 0, True)
                cur_fall += max(b_fall + o_fall, body_peak + h_max_fall) + f_fall
            elif isinstance(stmt, ast.Match):
                sc = _count_expr(stmt.subject)
                if sc is None:
                    return None
                base = cur_fall + sc
                c_max_fall = 0
                for case in stmt.cases:
                    gc = _count_expr(case.guard) if case.guard is not None else 0
                    cr = _walk(case.body)
                    if gc is None or cr is None:
                        return None
                    best_exit = max(best_exit, base + gc + cr[0])
                    if not cr[2]:
                        c_max_fall = max(c_max_fall, gc + cr[1])
                cur_fall = base + c_max_fall
            elif isinstance(stmt, (ast.Pass, ast.Global, ast.Nonlocal, ast.Import, ast.ImportFrom, *_TYPE_ALIAS_NODES)):
                continue
            elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                if any(_has_rec(d) for d in stmt.decorator_list):
                    return None
            else:
                return None
        return (best_exit, cur_fall, False)

    res = _walk(stmts)
    if res is None:
        return None
    return max(res[0], res[1])


def _min_eager_rec_calls_above_base(
    stmts: Sequence[ast.stmt],
    rec_call_ids: AbstractSet[int],
    param_syms: Mapping[str, SymVal],
    large_pc: Any,
    ctx: EncodeContext,
    timeout_ms: int,
) -> int:
    """Return a sound lower bound on recursive calls executed on every path under ``large_pc``."""
    z3 = require_z3()

    def _eager_expr(e: ast.AST) -> int:
        if isinstance(e, ast.Lambda):
            return 0
        if isinstance(e, ast.IfExp):
            return _eager_expr(e.test) + min(_eager_expr(e.body), _eager_expr(e.orelse))
        if isinstance(e, ast.BoolOp):
            return _eager_expr(e.values[0]) if e.values else 0
        if isinstance(e, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            return _eager_expr(e.generators[0].iter) if e.generators else 0
        if isinstance(e, ast.Call):
            return (
                _eager_expr(e.func)
                + (1 if id(e) in rec_call_ids else 0)
                + sum(_eager_expr(a) for a in e.args)
                + sum(_eager_expr(kw.value) for kw in e.keywords)
            )
        return sum(_eager_expr(c) for c in ast.iter_child_nodes(e))

    def _walk(seq: Sequence[ast.stmt], pc: Any) -> tuple[int, bool]:
        count = 0
        for stmt in seq:
            if isinstance(stmt, ast.If):
                count += _eager_expr(stmt.test)
                tsv, err = encode_expr_checked(stmt.test, param_syms, ctx, pc)
                tb = truthy_bool(tsv) if (tsv is not None and not err) else None
                if tb is not None:
                    vt, _, _ = _check_unsat(ctx.axioms, [pc, tb], timeout_ms)
                    vf, _, _ = _check_unsat(ctx.axioms, [pc, z3.Not(tb)], timeout_ms)
                    if vt == z3.unsat:
                        ec, e_ret = _walk(stmt.orelse, conjoin(pc, z3.Not(tb)))
                        count += ec
                        if e_ret:
                            return (count, True)
                        pc = conjoin(pc, z3.Not(tb))
                        continue
                    if vf == z3.unsat:
                        tc, t_ret = _walk(stmt.body, conjoin(pc, tb))
                        count += tc
                        if t_ret:
                            return (count, True)
                        pc = conjoin(pc, tb)
                        continue
                # Both branches might run; return conservative minimum.
                return (count, True)
            if isinstance(stmt, ast.Return):
                if stmt.value is not None:
                    count += _eager_expr(stmt.value)
                return (count, True)
            if isinstance(stmt, ast.Raise):
                return (count, True)
            if isinstance(stmt, ast.Expr):
                count += _eager_expr(stmt.value)
            elif isinstance(stmt, (ast.Assign, ast.AugAssign)):
                count += _eager_expr(stmt.value)
                # Abort tracking env changes conservatively once locals are mutated.
                return (count, False)
            else:
                return (count, False)
        return (count, False)

    cnt, _ = _walk(stmts, large_pc)
    return cnt


def _infer_recursive_complexity(
    *,
    fn: ParsedFunction,
    mod: ParsedModule,
    cfg: SSACFG,
    cfgs: Mapping[str, SSACFG] | None,
    size_map: Mapping[str, str],
    callgraph: CallGraph,
    stubs: StubRegistry,
    timeout_ms: int,
    bmc_depth: int,
    hints: list[Hint],
    active: frozenset[str],
    target_vars: AbstractSet[str] | None,
    unbounded_params: AbstractSet[str] | None,
) -> CostBound | None:
    """Master-theorem and linear/exponential recurrence analyzer backed by Z3."""
    z3 = require_z3()
    fn_key = callgraph.key_for_function(fn)
    scc = callgraph.scc_of(fn_key)
    if len(scc) > 1:
        hints.append(
            Hint(
                code=ReasonCode.COMPLEXITY_UNPROVEN,
                message=f"Mutually recursive function `{fn.qualname}` is outside single-function recurrence solving.",
                location=fn.location,
                suggestion="Factor out a single-function recurrence or annotate callees separately.",
            )
        )
        return None
    if not fn.fn_decreases:
        hints.append(
            Hint(
                code=ReasonCode.MISSING_DECREASES,
                message=f"Recursive function `{fn.qualname}` needs `# decreases: <expr>` for recurrence complexity proof.",
                location=fn.location,
                suggestion="Add `# decreases: n` at the top of the function body.",
            )
        )
        return None
    dup_err = check_single_decreases(fn.fn_decreases, f"recursive function `{fn.qualname}`")
    if dup_err is not None:
        hints.append(dup_err)
        return None
    rank_c = fn.fn_decreases[0]

    ctx = make_encode_context(fn, mod, stubs, callgraph)
    ps, pr, sh = build_param_pre(fn, ctx)
    if sh:
        hints.extend(sh)
        return None

    r0, r0_hints = encode_expr_checked(rank_c.expr, ps, ctx, pr)
    if r0 is None or r0_hints or not isinstance(r0.typ, IntType):
        hints.extend(r0_hints)
        return None
    rinfo = _bound_initial_rank(r0.val, ps, size_map, ctx.axioms, pr, timeout_ms)
    if rinfo is None:
        hints.append(
            Hint(
                code=ReasonCode.COMPLEXITY_UNPROVEN,
                message=f"Could not bound initial value of `# decreases: {rank_c.raw_expr}` in terms of input sizes.",
                location=rank_c.location,
                suggestion="Use a polynomial `# decreases:` expression over parameters.",
            )
        )
        return None

    rec_sites = {
        id(s.call_node): s
        for s in callgraph.call_sites(fn_key)
        if s.callee_key == fn_key
    }
    rec_call_ids = frozenset(rec_sites)
    rec_calls, g_hints = collect_guarded_calls(
        fn=fn,
        mod=mod,
        target_sites=rec_sites,
        param_syms=ps,
        pre=pr,
        ctx=ctx,
        callgraph=callgraph,
        stubs=stubs,
    )
    if g_hints:
        hints.extend(g_hints)
        return None
    if not rec_calls:
        # All self-calls occurred in unreachable code after return/raise.
        return infer_stmts_complexity(
            fn.node.body,
            fn=fn,
            mod=mod,
            size_map=size_map,
            callgraph=callgraph,
            stubs=stubs,
            timeout_ms=timeout_ms,
            bmc_depth=bmc_depth,
            hints=hints,
            cfg=cfg,
            cfgs=cfgs,
            active=active,
            skip_call_ids=rec_call_ids,
            target_vars=target_vars,
            unbounded_vars=unbounded_params,
        )

    max_branching = _max_same_path_rec_calls(fn.node.body, rec_call_ids)
    if max_branching is None or max_branching == 0:
        hints.append(
            Hint(
                code=ReasonCode.COMPLEXITY_UNPROVEN,
                message=f"Recursive branching factor of `{fn.qualname}` is not statically constant.",
                location=fn.location,
                suggestion="Avoid placing recursive calls inside loops or comprehensions.",
            )
        )
        return None

    # Compute full non-recursive local work via `infer_stmts_complexity` (handles nested loops, helpers, etc.).
    init_sizes = _initial_var_sizes(fn, size_map, ps, pr, ctx.axioms, timeout_ms)
    init_types = _initial_var_types(fn, mod, cfg)
    rec_callee_req_sites: dict[int, tuple[ast.Call, ParsedFunction, ParsedModule]] = {}
    work_cb = infer_stmts_complexity(
        fn.node.body,
        fn=fn,
        mod=mod,
        size_map=size_map,
        callgraph=callgraph,
        stubs=stubs,
        timeout_ms=timeout_ms,
        bmc_depth=bmc_depth,
        hints=hints,
        cfg=cfg,
        cfgs=cfgs,
        var_sizes=init_sizes,
        var_types=init_types,
        active=active,
        skip_call_ids=rec_call_ids,
        target_vars=target_vars,
        unbounded_vars=unbounded_params,
        pre_ctx=ctx,
        param_syms=ps,
        pre=pr,
        callee_req_sites=rec_callee_req_sites,
    )
    if work_cb is None:
        return None
    if rec_callee_req_sites and not _verify_complexity_callee_requires(
        fn=fn,
        mod=mod,
        sites=rec_callee_req_sites,
        callgraph=callgraph,
        stubs=stubs,
        timeout_ms=timeout_ms,
        hints=hints,
    ):
        return None
    work = work_cb.upper

    # Verify non-negativity, strict decrease, `@requires`, halving, and non-increasing work parameters.
    fn_sid = id(fn.node)
    all_halve = True
    all_dec = True
    param_halves = rinfo.param_name is not None and rinfo.degree == 1
    max_step_down = 0

    def _param_size_z3(sv: SymVal) -> Any | None:
        if isinstance(sv.typ, IntType):
            return z3.If(sv.val >= 0, sv.val, -sv.val)
        if sv.length is not None:
            return sv.length
        return None

    work_vars = work.variables()
    work_params = [
        pname for pname in ps if size_map.get(pname, pname) in work_vars
    ]

    for gc in rec_calls:
        bound, b_err = bind_call_args_smt(
            gc.call_node, fn, mod, mod, fn_sid, gc.env, ctx, gc.path_cond
        )
        if bound is None:
            hints.append(
                Hint(
                    code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                    message=f"Could not bind recursive call `{ast.unparse(gc.call_node)}` on line {gc.call_node.lineno}: {b_err}.",
                    location=SourceLocation.from_node(fn.filename, gc.call_node),
                    suggestion="Pass SMT-encodable non-variadic arguments in recursive calls.",
                )
            )
            return None

        req_err = verify_callee_requires_at_site(
            callee_fn=fn,
            callee_mod=mod,
            bound=bound,
            call_node=gc.call_node,
            call_pc=gc.path_cond,
            ctx=ctx,
            caller_fn=fn,
            timeout_ms=timeout_ms,
        )
        if req_err is not None:
            hints.append(req_err)
            return None

        rc, rc_hints = encode_expr_checked(rank_c.expr, bound, ctx, gc.path_cond)
        if rc is None or rc_hints or not isinstance(rc.typ, IntType):
            hints.extend(rc_hints)
            return None

        vd, unk_rc, unk_msg = _check_unsat(
            ctx.axioms, [gc.path_cond, z3.Or(r0.val < 0, rc.val >= r0.val)], timeout_ms
        )
        if vd == z3.unknown:
            hints.append(
                Hint(
                    code=unk_rc or ReasonCode.SOLVER_UNKNOWN,
                    message=f"Could not verify recursive rank decrease at line {gc.call_node.lineno}: {unk_msg}",
                    location=SourceLocation.from_node(fn.filename, gc.call_node),
                    suggestion="Simplify the recursive rank or increase `--timeout-ms`.",
                )
            )
            return None
        if vd != z3.unsat:
            all_dec = False

        vh, _, _ = _check_unsat(
            ctx.axioms,
            [gc.path_cond, z3.Or(r0.val < 1, 2 * rc.val > r0.val)],
            timeout_ms,
        )
        if vh != z3.unsat:
            all_halve = False

        if param_halves and rinfo.param_name is not None:
            c_sv = ps.get(rinfo.param_name)
            a_sv = bound.get(rinfo.param_name)
            cs = _param_size_z3(c_sv) if c_sv is not None else None
            as_ = _param_size_z3(a_sv) if a_sv is not None else None
            if cs is None or as_ is None:
                param_halves = False
            else:
                vph, _, _ = _check_unsat(ctx.axioms, [gc.path_cond, 2 * as_ > cs], timeout_ms)
                if vph != z3.unsat:
                    param_halves = False

        # Ensure every parameter referenced in non-recursive `work` is non-increasing across calls.
        for wp in work_params:
            c_sv = ps.get(wp)
            a_sv = bound.get(wp)
            cs = _param_size_z3(c_sv) if c_sv is not None else None
            as_ = _param_size_z3(a_sv) if a_sv is not None else None
            if cs is None or as_ is None:
                return None
            vni, _, _ = _check_unsat(ctx.axioms, [gc.path_cond, as_ > cs], timeout_ms)
            if vni != z3.unsat:
                hints.append(
                    Hint(
                        code=ReasonCode.COMPLEXITY_UNPROVEN,
                        message=(
                            f"Parameter `{wp}` affecting local work may grow at recursive call "
                            f"on line {gc.call_node.lineno}."
                        ),
                        location=SourceLocation.from_node(fn.filename, gc.call_node),
                        suggestion="Ensure parameters contributing to per-call work do not increase across recursion.",
                    )
                )
                return None

        # Compute minimal integer step-down bound `r_callee >= r_caller - k` (for sound lower bounds).
        if max_step_down >= 0:
            found_k = -1
            for k in (1, 2, 3, 4):
                vk, _, _ = _check_unsat(ctx.axioms, [gc.path_cond, rc.val < r0.val - k], timeout_ms)
                if vk == z3.unsat:
                    found_k = k
                    break
            max_step_down = -1 if found_k < 0 else max(max_step_down, found_k)

    if not all_dec:
        hints.append(
            Hint(
                code=ReasonCode.NON_DECREASING_RANK,
                message=f"Could not prove `{rank_c.raw_expr}` is non-negative and strictly decreasing across recursive calls.",
                location=rank_c.location,
                suggestion="Check base cases and `# decreases:` expression.",
            )
        )
        return None

    if rinfo.bigo == BigO.constant():
        return CostBound(upper=work, lower=work_cb.lower)

    vname = rinfo.size_var
    is_unbounded = (
        rinfo.param_name is not None
        and unbounded_params is not None
        and rinfo.param_name in unbounded_params
    )

    if all_halve:
        log_r = _log_of_bigo(rinfo.bigo)
        if log_r is None:
            return None
        if max_branching == 1:
            if work == BigO.constant():
                return CostBound(upper=log_r, lower=BigO.constant())
            # Geometric series T(n) = T(n/2) + O(n^p) = O(n^p) ONLY when p > 0 and n itself halves!
            if (
                param_halves
                and vname is not None
                and work.variables() == frozenset({vname})
                and len(work.terms) == 1
                and not work.terms[0].exp_bases
                and work.terms[0].poly_exps
                and work.terms[0].poly_exps[0][1] > 0
                and not work.terms[0].log_exps
            ):
                return CostBound(upper=work, lower=work_cb.lower)
            # General sound bound: e.g. T(n/2, m) + O(m) = O(m log n), T(n/2) + O(log n) = O(log^2 n).
            return CostBound(upper=work.mul(log_r), lower=work_cb.lower)
        if max_branching == 2:
            # Recursion tree has O(2^(log_2 R0)) = O(R0) = O(rinfo.bigo) leaves!
            if work == BigO.constant():
                return CostBound(upper=rinfo.bigo, lower=work_cb.lower)
            if (
                param_halves
                and rinfo.degree == 1
                and vname is not None
                and work.variables() == frozenset({vname})
                and len(work.terms) == 1
                and not work.terms[0].exp_bases
                and not work.terms[0].log_exps
                and len(work.terms[0].poly_exps) == 1
            ):
                p = work.terms[0].poly_exps[0][1]
                if p < 1:
                    return CostBound(upper=rinfo.bigo, lower=work_cb.lower)
                if p == 1:
                    return CostBound(upper=rinfo.bigo.mul(log_r), lower=work_cb.lower)
                return CostBound(upper=work, lower=work_cb.lower)
            # General fallback: O(R0 * work) (sound because at most O(R0) internal + leaf nodes).
            return CostBound(upper=rinfo.bigo.mul(work), lower=work_cb.lower)
        return None

    # Additive decrease: recursion depth is at most R0 + 1.
    if max_branching == 1:
        upper = rinfo.bigo.mul(work)
        lower = work_cb.lower
        if is_unbounded and rinfo.degree == 1 and max_step_down > 0 and rinfo.param_name is not None:
            p_sv = ps.get(rinfo.param_name)
            p_expr = _param_size_z3(p_sv) if p_sv is not None else None
            if p_expr is not None:
                large_pc = conjoin(pr, z3.And(p_expr > 16, r0.val > 16))
                vr_lo, _, _ = _check_unsat(
                    ctx.axioms, [pr, p_expr > 16, r0.val < p_expr - 16], timeout_ms
                )
                if vr_lo == z3.unsat:
                    min_br = _min_eager_rec_calls_above_base(
                        fn.node.body, rec_call_ids, ps, large_pc, ctx, timeout_ms
                    )
                    if min_br >= 1:
                        lower = lower.add(rinfo.bigo)
        return CostBound(upper=upper, lower=lower)

    # Branching additive recursion: depth R0 <= coeff * vname + const => a^(R0) = O((a^coeff)^vname).
    if rinfo.degree != 1 or vname is None or rinfo.coeff < 1:
        hints.append(
            Hint(
                code=ReasonCode.COMPLEXITY_UNPROVEN,
                message=(
                    f"Branching recursion with non-linear or multivariate rank `{rank_c.raw_expr}` "
                    "cannot be represented as a single-variable exponential Big-O bound."
                ),
                location=rank_c.location,
                suggestion="Use a single-variable linear `# decreases:` expression.",
            )
        )
        return None

    try:
        eff_base = Fraction(max_branching) ** rinfo.coeff
        exp_up = BigO.from_terms([Term.from_maps(exp_bases={vname: eff_base})]).mul(work)
    except InvalidSpecError:
        return None

    exp_lo = work_cb.lower
    if is_unbounded and max_step_down in _EXP_LOWER_BASE_BY_MAX_STEP and rinfo.param_name is not None:
        p_sv = ps.get(rinfo.param_name)
        p_expr = _param_size_z3(p_sv) if p_sv is not None else None
        if p_expr is not None:
            large_pc = conjoin(pr, z3.And(p_expr > 16, r0.val > 16))
            vr_lo, _, _ = _check_unsat(
                ctx.axioms, [pr, p_expr > 16, r0.val < p_expr - 16], timeout_ms
            )
            if vr_lo == z3.unsat:
                min_br = _min_eager_rec_calls_above_base(
                    fn.node.body, rec_call_ids, ps, large_pc, ctx, timeout_ms
                )
                if min_br >= 2:
                    base_lo = _EXP_LOWER_BASE_BY_MAX_STEP[max_step_down]
                    exp_lo = BigO.from_terms([Term.from_maps(exp_bases={vname: base_lo})])
    return CostBound(upper=exp_up, lower=exp_lo)
