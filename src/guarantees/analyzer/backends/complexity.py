"""Asymptotic worst-case time complexity verification backend over Stage 3 SSA CFGs."""

from __future__ import annotations

import ast
from collections.abc import Mapping, Sequence, Set as AbstractSet
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

from guarantees.analyzer.backends._smt_try_loop import safe_solver_check
from guarantees.analyzer.backends.smt_expr import (
    EncodeContext,
    SymVal,
    conjoin,
    const_int,
    flatten_optional_type,
    make_solver,
    require_z3,
    truthy_bool,
)
from guarantees.analyzer.backends.smt_single import _PathState
from guarantees.analyzer.backends.termination import (
    bind_call_arg_exprs,
    bind_call_args_smt,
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
    iter_body_nodes,
    load_names,
    lookup_cfg,
    make_encode_context,
    root_name,
    run_loop_body_checked,
    unsupported_cfg_hints,
    verify_callee_requires_at_site,
    verify_while_invariants_sound,
)
from guarantees.analyzer.callgraph import CallGraph
from guarantees.analyzer.cost_model import (
    Arg0ResolutionStatus,
    ElemEqCostKind,
    PrimitiveCostSpec,
    classify_elem_eq_cost,
    list_search_max_pos_args,
    lookup_primitive_cost_spec,
    resolve_primitive_arg0,
)
from guarantees.analyzer.exceptions_hierarchy import BUILTIN_EXCEPTION_NAMES, normalize_exc_name
from guarantees.analyzer.ir import (
    BoolType,
    BytesType,
    DictType,
    EmptyDictType,
    EmptyListType,
    FloatType,
    FrozenSetType,
    IntType,
    ListType,
    LoopIR,
    MappingType,
    SSACFG,
    SequenceType,
    SetType,
    StaticType,
    StrType,
    TupleType,
    annotation_scope_id,
    parse_type_annotation,
)
from guarantees.analyzer.lowering import collect_modified_vars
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
from guarantees.complexity import BigO, Term
from guarantees.exceptions import InvalidSpecError
from guarantees.specs import GuaranteeKind

_ASYMPTOTIC_PROBE_THRESHOLD = 10**18
_TYPE_ALIAS_NODE: type[ast.AST] | None = getattr(ast, "TypeAlias", None)
_TYPE_ALIAS_NODES: tuple[type[ast.AST], ...] = (
    (_TYPE_ALIAS_NODE,) if _TYPE_ALIAS_NODE is not None else ()
)
_IMMUTABLE_SEQ_KINDS: frozenset[str] = frozenset({"str", "bytes", "tuple"})
_SEQ_KINDS: frozenset[str] = _IMMUTABLE_SEQ_KINDS | frozenset({"list", "bytearray"})
_HASH_KINDS: frozenset[str] = frozenset({"set", "frozenset", "dict", "mapping"})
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
        "Sequence": "sequence",
        "Mapping": "mapping",
    }.get(base)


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


def _infer_expr_kind(
    expr: ast.expr,
    var_types: Mapping[str, str],
    mod: ParsedModule | None,
    scope_id: int | None,
) -> str | None:
    if isinstance(expr, ast.Name):
        return var_types.get(expr.id)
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
        return None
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
    if isinstance(expr, ast.Subscript) and isinstance(expr.slice, ast.Slice):
        return _infer_expr_kind(expr.value, var_types, mod, scope_id)
    if isinstance(expr, ast.BinOp):
        lk = _infer_expr_kind(expr.left, var_types, mod, scope_id)
        rk = _infer_expr_kind(expr.right, var_types, mod, scope_id)
        if isinstance(expr.op, ast.Add):
            if lk in _SEQ_KINDS:
                return lk
            if rk in _SEQ_KINDS:
                return rk
            if lk == "int" and rk == "int":
                return "int"
            if lk == "float" or rk == "float":
                return "float"
        elif isinstance(expr.op, ast.Mult):
            if lk in _SEQ_KINDS:
                return lk
            if rk in _SEQ_KINDS:
                return rk
            if lk == "int" and rk == "int":
                return "int"
        elif isinstance(expr.op, (ast.Sub, ast.FloorDiv, ast.Mod, ast.LShift, ast.RShift, ast.BitAnd, ast.BitOr, ast.BitXor)):
            if lk == "int" and rk == "int":
                return "int"
            if lk in ("set", "frozenset", "dict"):
                return lk
    if isinstance(expr, ast.Call) and mod is not None and mod.scope is not None and scope_id is not None:
        if scope_id in mod.scope.scopes:
            ref = mod.scope.resolve_call(expr.func, scope_id)
            if not ref.is_shadowed_builtin and ref.canonical:
                c = ref.canonical
                if c in ("builtins.list", "builtins.sorted", "list.copy", "str.split"):
                    return "list"
                if c in ("builtins.dict", "dict.copy"):
                    return "dict"
                if c in ("builtins.set", "set.copy"):
                    return "set"
                if c == "builtins.frozenset":
                    return "frozenset"
                if c == "builtins.tuple":
                    return "tuple"
                if c in ("builtins.str", "builtins.repr", "builtins.chr", "str.lower", "str.upper", "str.strip", "str.lstrip", "str.rstrip", "str.replace", "str.join", "str.format"):
                    return "str"
                if c in ("builtins.bytes", "str.encode"):
                    return "bytes"
                if c == "builtins.bytearray":
                    return "bytearray"
                if c in ("builtins.int", "builtins.len", "builtins.ord", "builtins.hash", "builtins.id"):
                    return "int"
                if c == "builtins.bool":
                    return "bool"
                if c == "builtins.float":
                    return "float"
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
    expr: ast.expr, size_map: Mapping[str, str], var_sizes: Mapping[str, BigO | None] | None
) -> str | None:
    """Return size symbol ``w`` only if ``expr <= 1 * w + const`` (unit coefficient for ``exp_bases``)."""
    if isinstance(expr, ast.Name):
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
        return _is_unit_coeff_linear_expr(expr.args[0], size_map, var_sizes)
    if isinstance(expr, ast.BinOp) and isinstance(expr.op, (ast.Add, ast.Sub)):
        if const_int(expr.right) is not None:
            return _is_unit_coeff_linear_expr(expr.left, size_map, var_sizes)
        if isinstance(expr.op, ast.Add) and const_int(expr.left) is not None:
            return _is_unit_coeff_linear_expr(expr.right, size_map, var_sizes)
    if isinstance(expr, ast.Subscript) and isinstance(expr.slice, ast.Slice):
        return _is_unit_coeff_linear_expr(expr.value, size_map, var_sizes)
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


def expr_size_bigo(
    expr: ast.AST,
    size_map: Mapping[str, str],
    *,
    var_sizes: Mapping[str, BigO | None] | None = None,
    mod: ParsedModule | None = None,
    scope_id: int | None = None,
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
                sub = iter_size_bigo(e.value, size_map, var_sizes=var_sizes, mod=mod, scope_id=scope_id)
                if sub is None:
                    return None
                acc = acc.add(sub)
        return acc

    if isinstance(expr, ast.Dict):
        acc = BigO.constant()
        for k, v in zip(expr.keys, expr.values):
            if k is None:
                sub = expr_size_bigo(v, size_map, var_sizes=var_sizes, mod=mod, scope_id=scope_id)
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
            return expr_size_bigo(expr.operand, size_map, var_sizes=var_sizes, mod=mod, scope_id=scope_id)
        return None

    if isinstance(expr, ast.BinOp):
        left = expr_size_bigo(expr.left, size_map, var_sizes=var_sizes, mod=mod, scope_id=scope_id)
        right = expr_size_bigo(expr.right, size_map, var_sizes=var_sizes, mod=mod, scope_id=scope_id)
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
            return left
        if isinstance(expr.op, ast.Div):
            if isinstance(expr.right, ast.Constant) and isinstance(expr.right.value, (int, float)) and expr.right.value != 0:
                return left
            return None
        if isinstance(expr.op, ast.Mod):
            return right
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
                    ul = _is_unit_coeff_linear_expr(expr.right, size_map, var_sizes)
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
            ul = _is_unit_coeff_linear_expr(expr.right, size_map, var_sizes)
            if ul is not None:
                try:
                    return left.mul(BigO.from_terms([Term.from_maps(exp_bases={ul: Fraction(2)})]))
                except InvalidSpecError:
                    return None
            return None
        if isinstance(expr.op, ast.RShift):
            return left
        return None

    if isinstance(expr, ast.IfExp):
        b = expr_size_bigo(expr.body, size_map, var_sizes=var_sizes, mod=mod, scope_id=scope_id)
        o = expr_size_bigo(expr.orelse, size_map, var_sizes=var_sizes, mod=mod, scope_id=scope_id)
        if b is None or o is None:
            return None
        return b.add(o)

    if isinstance(expr, ast.Subscript):
        if isinstance(expr.slice, ast.Slice):
            return expr_size_bigo(expr.value, size_map, var_sizes=var_sizes, mod=mod, scope_id=scope_id)
        # Single-element indexing (`arr[i]`) is NOT bounded by `len(arr)`.
        return None

    if isinstance(expr, (ast.ListComp, ast.SetComp, ast.DictComp)):
        return _comp_size_bigo(expr, size_map, var_sizes=var_sizes, mod=mod, scope_id=scope_id)

    if isinstance(expr, ast.Call):
        canon, shadowed = _resolve_canon(expr.func, mod, scope_id)
        if shadowed:
            return None
        if canon in ("builtins.len", "builtins.abs") and len(expr.args) == 1 and not expr.keywords:
            return expr_size_bigo(expr.args[0], size_map, var_sizes=var_sizes, mod=mod, scope_id=scope_id)
        if canon in ("builtins.min", "builtins.max") and len(expr.args) >= 2 and not expr.keywords:
            if any(isinstance(a, ast.Starred) for a in expr.args):
                return None
            parts = [
                expr_size_bigo(a, size_map, var_sizes=var_sizes, mod=mod, scope_id=scope_id)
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
                return iter_size_bigo(expr.args[0], size_map, var_sizes=var_sizes, mod=mod, scope_id=scope_id)
            return None
        if isinstance(expr.func, ast.Attribute) and not expr.args and not expr.keywords:
            if expr.func.attr in ("copy", "keys", "values", "items", "lower", "upper", "strip", "encode"):
                return expr_size_bigo(expr.func.value, size_map, var_sizes=var_sizes, mod=mod, scope_id=scope_id)
        return None

    return None


def _comp_size_bigo(
    comp: ast.ListComp | ast.SetComp | ast.DictComp | ast.GeneratorExp,
    size_map: Mapping[str, str],
    *,
    var_sizes: Mapping[str, BigO | None] | None,
    mod: ParsedModule | None,
    scope_id: int | None,
) -> BigO | None:
    local_sizes: dict[str, BigO | None] = (
        dict(var_sizes) if var_sizes is not None else {k: _var_bigo(v) for k, v in size_map.items()}
    )
    total = BigO.constant()
    for gi, gen in enumerate(comp.generators):
        cur_env = var_sizes if (gi == 0 and var_sizes is not None) else local_sizes
        gsz = iter_size_bigo(gen.iter, size_map, var_sizes=cur_env, mod=mod, scope_id=scope_id)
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
) -> BigO | None:
    """Return a sound asymptotic upper bound on the iteration count of ``iter_node``, or ``None``."""
    if isinstance(iter_node, ast.GeneratorExp):
        return _comp_size_bigo(iter_node, size_map, var_sizes=var_sizes, mod=mod, scope_id=scope_id)

    if isinstance(iter_node, ast.Call):
        canon, shadowed = _resolve_canon(iter_node.func, mod, scope_id)
        if shadowed:
            return None
        if canon == "builtins.range":
            if iter_node.keywords or any(isinstance(a, ast.Starred) for a in iter_node.args):
                return None
            rargs = iter_node.args
            if len(rargs) == 1:
                return expr_size_bigo(rargs[0], size_map, var_sizes=var_sizes, mod=mod, scope_id=scope_id)
            if len(rargs) in (2, 3):
                lo = expr_size_bigo(rargs[0], size_map, var_sizes=var_sizes, mod=mod, scope_id=scope_id)
                hi = expr_size_bigo(rargs[1], size_map, var_sizes=var_sizes, mod=mod, scope_id=scope_id)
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
                            return iter_size_bigo(kw.value, size_map, var_sizes=var_sizes, mod=mod, scope_id=scope_id)
                    return None
                return BigO.constant() if canon not in ("builtins.reversed", "builtins.sorted") else None
            return iter_size_bigo(iter_node.args[0], size_map, var_sizes=var_sizes, mod=mod, scope_id=scope_id)
        if canon == "builtins.zip":
            if any(isinstance(a, ast.Starred) for a in iter_node.args):
                return None
            if not iter_node.args:
                return BigO.constant()
            known = [
                s
                for a in iter_node.args
                if (s := iter_size_bigo(a, size_map, var_sizes=var_sizes, mod=mod, scope_id=scope_id)) is not None
            ]
            if not known:
                return None
            best = known[0]
            for s in known[1:]:
                if s <= best:
                    best = s
            return best
    return expr_size_bigo(iter_node, size_map, var_sizes=var_sizes, mod=mod, scope_id=scope_id)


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
    hints: list[Hint] | None = None,
    active: frozenset[str] = frozenset(),
    skip_call_ids: AbstractSet[int] = frozenset(),
    scope_id: int | None = None,
    target_vars: AbstractSet[str] | None = None,
    unbounded_vars: AbstractSet[str] | None = None,
    timeout_ms: int = 2_000,
    bmc_depth: int = 8,
    cfgs: Mapping[str, SSACFG] | None = None,
) -> CostBound | None:
    """Recursively compute sound asymptotic upper and lower costs of evaluating ``expr``.

    Returns ``None`` whenever any sub-expression, primitive operand, callback, or
    callee cannot be bounded statically (fail closed).
    """
    if mod.scope is None:
        return None
    scope = mod.scope
    fn_sid = id(fn.node) if scope_id is None else scope_id
    eff_sizes: Mapping[str, BigO | None] = (
        var_sizes if var_sizes is not None else {k: _var_bigo(v) for k, v in size_map.items()}
    )
    eff_types: Mapping[str, str] = (
        var_types if var_types is not None else _initial_var_types(fn, mod, lookup_cfg(fn, mod, cfgs))
    )
    caller_key = callgraph.key_for_function(fn)

    def _note(code: ReasonCode, msg: str, node: ast.AST, sugg: str) -> None:
        if hints is not None:
            hints.append(Hint(code, msg, SourceLocation.from_node(fn.filename, node), sugg))

    def _eval(
        node: ast.AST,
        cur_sizes: Mapping[str, BigO | None],
        cur_types: Mapping[str, str],
        cur_sid: int,
    ) -> CostBound | None:
        if isinstance(node, (ast.Constant, ast.Name)):
            return CostBound(BigO.constant(), BigO.constant())

        if isinstance(node, ast.Lambda):
            up = BigO.constant()
            lo = BigO.constant()
            for d in node.args.defaults:
                dc = _eval(d, cur_sizes, cur_types, cur_sid)
                if dc is None:
                    return None
                up, lo = up.add(dc.upper), lo.add(dc.lower)
            for d in node.args.kw_defaults:
                if d is not None:
                    dc = _eval(d, cur_sizes, cur_types, cur_sid)
                    if dc is None:
                        return None
                    up, lo = up.add(dc.upper), lo.add(dc.lower)
            return CostBound(up, lo)

        if isinstance(node, ast.GeneratorExp):
            # Creating a generator expression evaluates only its first iterable eagerly.
            if node.generators:
                return _eval(node.generators[0].iter, cur_sizes, cur_types, cur_sid)
            return CostBound(BigO.constant(), BigO.constant())

        if isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp)):
            return _eval_comp(node, cur_sizes, cur_types, cur_sid, materialize=True)

        if isinstance(node, ast.IfExp):
            tc = _eval(node.test, cur_sizes, cur_types, cur_sid)
            bc = _eval(node.body, cur_sizes, cur_types, cur_sid)
            oc = _eval(node.orelse, cur_sizes, cur_types, cur_sid)
            if tc is None or bc is None or oc is None:
                return None
            return CostBound(
                upper=tc.upper.add(bc.upper).add(oc.upper),
                lower=tc.lower.add(_min_comparable(bc.lower, oc.lower)),
            )

        if isinstance(node, ast.BoolOp):
            up = BigO.constant()
            lo = BigO.constant()
            for idx, val in enumerate(node.values):
                vc = _eval(val, cur_sizes, cur_types, cur_sid)
                if vc is None:
                    return None
                up = up.add(vc.upper)
                if idx == 0:
                    lo = lo.add(vc.lower)
            return CostBound(up, lo)

        if isinstance(node, ast.Compare):
            lc = _eval(node.left, cur_sizes, cur_types, cur_sid)
            if lc is None:
                return None
            up, lo = lc.upper, lc.lower
            for idx, (op, comp) in enumerate(zip(node.ops, node.comparators)):
                cc = _eval(comp, cur_sizes, cur_types, cur_sid)
                if cc is None:
                    return None
                up = up.add(cc.upper)
                if idx == 0:
                    lo = lo.add(cc.lower)
                if isinstance(op, (ast.In, ast.NotIn)):
                    left_expr = node.left if idx == 0 else node.comparators[idx - 1]
                    ck = _infer_expr_kind(comp, cur_types, mod, cur_sid)
                    if ck not in _HASH_KINDS:
                        if ck in ("str", "bytes", "bytearray") and isinstance(comp, ast.Constant):
                            continue
                        msz = _elem_eq_search_bigo(
                            recv_expr=comp,
                            item_expr=left_expr,
                            is_substring=(ck in ("str", "bytes", "bytearray")),
                            fn=fn,
                            size_map=size_map,
                            cur_sizes=cur_sizes,
                            cur_types=cur_types,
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
            return CostBound(up, lo)

        if isinstance(node, ast.Subscript):
            vc = _eval(node.value, cur_sizes, cur_types, cur_sid)
            sc = _eval(node.slice, cur_sizes, cur_types, cur_sid)
            if vc is None or sc is None:
                return None
            up, lo = vc.upper.add(sc.upper), vc.lower.add(sc.lower)
            if isinstance(node.slice, ast.Slice):
                vsz = expr_size_bigo(node.value, size_map, var_sizes=cur_sizes, mod=mod, scope_id=cur_sid)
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
                    pc = _eval(part, cur_sizes, cur_types, cur_sid)
                    if pc is None:
                        return None
                    up, lo = up.add(pc.upper), lo.add(pc.lower)
            return CostBound(up, lo)

        if isinstance(node, ast.BinOp):
            lc = _eval(node.left, cur_sizes, cur_types, cur_sid)
            rc = _eval(node.right, cur_sizes, cur_types, cur_sid)
            if lc is None or rc is None:
                return None
            up, lo = lc.upper.add(rc.upper), lc.lower.add(rc.lower)
            lk = _infer_expr_kind(node.left, cur_types, mod, cur_sid)
            rk = _infer_expr_kind(node.right, cur_types, mod, cur_sid)
            if isinstance(node.op, ast.Add) and (lk in _SEQ_KINDS or rk in _SEQ_KINDS):
                lsz = expr_size_bigo(node.left, size_map, var_sizes=cur_sizes, mod=mod, scope_id=cur_sid)
                rsz = expr_size_bigo(node.right, size_map, var_sizes=cur_sizes, mod=mod, scope_id=cur_sid)
                if lsz is None or rsz is None:
                    _note(
                        ReasonCode.COMPLEXITY_UNPROVEN,
                        f"Cannot bound sequence concatenation `{ast.unparse(node)}` on line {node.lineno}.",
                        node,
                        "Concatenate sequences with statically bounded sizes.",
                    )
                    return None
                up = up.add(lsz).add(rsz)
            elif isinstance(node.op, ast.Mult) and (lk in _SEQ_KINDS or rk in _SEQ_KINDS):
                lsz = expr_size_bigo(node.left, size_map, var_sizes=cur_sizes, mod=mod, scope_id=cur_sid)
                rsz = expr_size_bigo(node.right, size_map, var_sizes=cur_sizes, mod=mod, scope_id=cur_sid)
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
            elif isinstance(node.op, ast.Add) and lk is None and rk is None:
                # Unknown operand types may be strings or lists.
                pass
            elif isinstance(node.op, ast.Pow):
                exp_c = const_int(node.right)
                if exp_c is None and lk != "float" and rk != "float":
                    _note(
                        ReasonCode.COMPLEXITY_UNPROVEN,
                        f"Variable-exponent integer power `{ast.unparse(node)}` on line {node.lineno} has unbounded bit-width cost.",
                        node,
                        "Use a constant exponent or floating-point arithmetic.",
                    )
                    return None
            elif isinstance(node.op, ast.LShift):
                sh_c = const_int(node.right)
                if sh_c is None:
                    _note(
                        ReasonCode.COMPLEXITY_UNPROVEN,
                        f"Variable left-shift `{ast.unparse(node)}` on line {node.lineno} has unbounded bit-width cost.",
                        node,
                        "Use a constant shift amount.",
                    )
                    return None
            return CostBound(up, lo)

        if isinstance(node, ast.JoinedStr):
            up = BigO.constant()
            lo = BigO.constant()
            for part in node.values:
                if isinstance(part, ast.FormattedValue):
                    vc = _eval(part.value, cur_sizes, cur_types, cur_sid)
                    if vc is None:
                        return None
                    up, lo = up.add(vc.upper), lo.add(vc.lower)
                    pk = _infer_expr_kind(part.value, cur_types, mod, cur_sid)
                    if pk == "str":
                        psz = expr_size_bigo(part.value, size_map, var_sizes=cur_sizes, mod=mod, scope_id=cur_sid)
                        if psz is None:
                            return None
                        up = up.add(psz)
                    elif pk not in ("bool", "float"):
                        psz = expr_size_bigo(part.value, size_map, var_sizes=cur_sizes, mod=mod, scope_id=cur_sid)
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
                    ec = _eval(elt.value, cur_sizes, cur_types, cur_sid)
                    esz = iter_size_bigo(elt.value, size_map, var_sizes=cur_sizes, mod=mod, scope_id=cur_sid)
                    if ec is None or esz is None:
                        return None
                    up, lo = up.add(ec.upper).add(esz), lo.add(ec.lower)
                else:
                    ec = _eval(elt, cur_sizes, cur_types, cur_sid)
                    if ec is None:
                        return None
                    up, lo = up.add(ec.upper), lo.add(ec.lower)
            return CostBound(up, lo)

        if isinstance(node, ast.Dict):
            up = BigO.constant()
            lo = BigO.constant()
            for k, v in zip(node.keys, node.values):
                if k is None:
                    vc = _eval(v, cur_sizes, cur_types, cur_sid)
                    vsz = expr_size_bigo(v, size_map, var_sizes=cur_sizes, mod=mod, scope_id=cur_sid)
                    if vc is None or vsz is None:
                        return None
                    up, lo = up.add(vc.upper).add(vsz), lo.add(vc.lower)
                else:
                    kc = _eval(k, cur_sizes, cur_types, cur_sid)
                    vc = _eval(v, cur_sizes, cur_types, cur_sid)
                    if kc is None or vc is None:
                        return None
                    up = up.add(kc.upper).add(vc.upper)
                    lo = lo.add(kc.lower).add(vc.lower)
            return CostBound(up, lo)

        if isinstance(node, ast.Call):
            return _eval_call(node, cur_sizes, cur_types, cur_sid)

        up = BigO.constant()
        lo = BigO.constant()
        for ch in ast.iter_child_nodes(node):
            cc = _eval(ch, cur_sizes, cur_types, cur_sid)
            if cc is None:
                return None
            up, lo = up.add(cc.upper), lo.add(cc.lower)
        return CostBound(up, lo)

    def _eval_comp(
        node: ast.ListComp | ast.SetComp | ast.DictComp | ast.GeneratorExp,
        cur_sizes: Mapping[str, BigO | None],
        cur_types: Mapping[str, str],
        cur_sid: int,
        *,
        materialize: bool,
    ) -> CostBound | None:
        del materialize
        child_sid = id(node) if id(node) in scope.scopes else cur_sid
        inner_sizes = dict(cur_sizes)
        inner_types = dict(cur_types)
        up = BigO.constant()
        lo = BigO.constant()
        mult_up = BigO.constant()
        mult_lo = BigO.constant()
        all_unfiltered = True

        for gi, gen in enumerate(node.generators):
            eval_sid = cur_sid if gi == 0 else child_sid
            eval_sizes = cur_sizes if gi == 0 else inner_sizes
            eval_types = cur_types if gi == 0 else inner_types
            ic = _eval(gen.iter, eval_sizes, eval_types, eval_sid)
            if ic is None:
                return None
            gsz = iter_size_bigo(gen.iter, size_map, var_sizes=eval_sizes, mod=mod, scope_id=eval_sid)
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
            for tname, _ in collect_target_names(gen.target):
                inner_sizes[tname] = gsz if (is_range and isinstance(gen.target, ast.Name)) else None
                if is_range and isinstance(gen.target, ast.Name):
                    inner_types[tname] = "int"
                else:
                    inner_types.pop(tname, None)

            for cond in gen.ifs:
                all_unfiltered = False
                fc = _eval(cond, inner_sizes, inner_types, child_sid)
                if fc is None:
                    return None
                try:
                    up = up.add(mult_up.mul(fc.upper))
                except InvalidSpecError:
                    return None

        if isinstance(node, ast.DictComp):
            kc = _eval(node.key, inner_sizes, inner_types, child_sid)
            vc = _eval(node.value, inner_sizes, inner_types, child_sid)
            if kc is None or vc is None:
                return None
            body_up = kc.upper.add(vc.upper)
            body_lo = kc.lower.add(vc.lower)
        else:
            ec = _eval(node.elt, inner_sizes, inner_types, child_sid)
            if ec is None:
                return None
            body_up = ec.upper
            body_lo = ec.lower

        try:
            up = up.add(mult_up.mul(body_up))
            if all_unfiltered:
                lo = lo.add(mult_lo.mul(body_lo))
        except InvalidSpecError:
            return None
        return CostBound(up, lo)

    def _eval_call(
        node: ast.Call,
        cur_sizes: Mapping[str, BigO | None],
        cur_types: Mapping[str, str],
        cur_sid: int,
    ) -> CostBound | None:
        fc = _eval(node.func, cur_sizes, cur_types, cur_sid)
        if fc is None:
            return None
        up, lo = fc.upper, fc.lower

        ref = scope.resolve_call(node.func, cur_sid)
        canon = ref.canonical

        for idx, arg in enumerate(node.args):
            # When a consumer eagerly drives a GeneratorExp argument, evaluate its full iteration cost.
            if (
                idx == 0
                and isinstance(arg, ast.GeneratorExp)
                and not ref.is_shadowed_builtin
                and canon in _GENEXPR_CONSUMERS
            ):
                gc = _eval_comp(arg, cur_sizes, cur_types, cur_sid, materialize=True)
                if gc is None:
                    return None
                up = up.add(gc.upper)
                if canon not in ("builtins.any", "builtins.all"):
                    lo = lo.add(gc.lower)
                continue
            inner_arg = arg.value if isinstance(arg, ast.Starred) else arg
            ac = _eval(inner_arg, cur_sizes, cur_types, cur_sid)
            if ac is None:
                return None
            up, lo = up.add(ac.upper), lo.add(ac.lower)

        for kw in node.keywords:
            kc = _eval(kw.value, cur_sizes, cur_types, cur_sid)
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

            unbound = is_unbound_container_call(node, mod, cur_sid)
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
                mod=mod,
                cur_sid=cur_sid,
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
                    node, callee_fn, cbound, mod, cur_sid, size_map, cur_sizes
                )
                if mapped is None:
                    _note(
                        ReasonCode.COMPLEXITY_UNPROVEN,
                        f"Could not substitute argument sizes into `@complexity({cbound})` of `{callee_fn.qualname}` on line {node.lineno}.",
                        node,
                        "Pass statically sized non-variadic arguments matching the callee's complexity variables.",
                    )
                    return None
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
                    node, callee_fn, sub.upper, mod, cur_sid, size_map, cur_sizes
                )
                if mapped_up is None:
                    return None
                return CostBound(up.add(mapped_up), lo)

            _note(
                ReasonCode.MISSING_CALLEE_SPEC,
                f"Callee `{callee_fn.qualname}` called on line {node.lineno} lacks `@complexity`.",
                node,
                f"Annotate `{callee_fn.qualname}` with `@complexity(...)`.",
            )
            return None

        # 3. External stub lookup (supporting stacked `@complexity` specs + arg substitution).
        stub = stubs.lookup(canon) if canon is not None else None
        if stub is not None:
            sbound = select_strictest_complexity(
                stub.get(GuaranteeKind.COMPLEXITY), target_vars=target_vars
            )
            if sbound is not None:
                if sbound == BigO.constant():
                    return CostBound(up, lo)
                mapped = _substitute_stub_bound(
                    node, stub.function, sbound, mod, cur_sid, size_map, cur_sizes
                )
                if mapped is None:
                    _note(
                        ReasonCode.COMPLEXITY_UNPROVEN,
                        f"Could not map argument sizes for stubbed call `{stub.canonical_name}` on line {node.lineno}.",
                        node,
                        "Ensure call arguments are statically sized.",
                    )
                    return None
                return CostBound(up.add(mapped), lo)
            _note(
                ReasonCode.MISSING_CALLEE_SPEC,
                f"Stub `{stub.canonical_name}` lacks a `@complexity` annotation.",
                node,
                f"Add `@complexity(...)` to `{stub.canonical_name}` in its `.guarantees.pyi` stub.",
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

    return _eval(expr, eff_sizes, eff_types, fn_sid)


_NUMERIC_SUM_KINDS: frozenset[str] = frozenset({"int", "float", "bool"})
_SCALAR_EQ_KINDS: frozenset[str] = frozenset({"int", "float", "bool", "None"})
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
        if _infer_expr_kind(start_expr, cur_types, mod, cur_sid) not in _NUMERIC_SUM_KINDS:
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


def _elem_eq_search_bigo(
    *,
    recv_expr: ast.expr,
    item_expr: ast.expr,
    is_substring: bool,
    fn: ParsedFunction,
    size_map: Mapping[str, str],
    cur_sizes: Mapping[str, BigO | None],
    cur_types: Mapping[str, str],
    mod: ParsedModule,
    cur_sid: int,
) -> BigO | None:
    s_self = expr_size_bigo(recv_expr, size_map, var_sizes=cur_sizes, mod=mod, scope_id=cur_sid)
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
        expr_is_scalar=lambda e, sid: _infer_expr_kind(e, cur_types, mod, sid) in _SCALAR_EQ_KINDS,
        expr_is_int=lambda e, sid: _infer_expr_kind(e, cur_types, mod, sid) == "int",
        expr_is_char_seq=lambda e, sid: _infer_expr_kind(e, cur_types, mod, sid) in ("str", "bytes", "bytearray"),
    )
    if eq_kind is ElemEqCostKind.CONST:
        return s_self
    if eq_kind is ElemEqCostKind.LINEAR_ARG0:
        s_item = expr_size_bigo(item_expr, size_map, var_sizes=cur_sizes, mod=mod, scope_id=cur_sid)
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
    mod: ParsedModule,
    cur_sid: int,
) -> BigO | None:
    def _sz(e: ast.expr, *, iterable: bool = False) -> BigO | None:
        if iterable:
            return iter_size_bigo(e, size_map, var_sizes=cur_sizes, mod=mod, scope_id=cur_sid)
        return expr_size_bigo(e, size_map, var_sizes=cur_sizes, mod=mod, scope_id=cur_sid)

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
        return _sz(arg0_res.expr, iterable=(canon in _ITERABLE_ARG0_BUILTINS))
    if size_source == "numeric_sum":
        if not pos_args:
            return None
        return _sz(pos_args[0], iterable=(canon in _ITERABLE_ARG0_BUILTINS))
    if size_source == "all_args":
        if keywords and not spec.accepts_entry_kwargs:
            return None
        acc = BigO.constant()
        is_iter = canon in _ITERABLE_ARG0_BUILTINS
        for arg in pos_args:
            s_arg = _sz(arg, iterable=is_iter)
            if s_arg is None:
                return None
            acc = acc.add(s_arg)
        return acc
    if size_source == "self_plus_all_args":
        if recv_expr is None:
            return None
        if keywords and not spec.accepts_entry_kwargs:
            return None
        if canon in ("dict.update", "builtins.dict.update") and len(pos_args) > 1:
            return None
        acc = _sz(recv_expr)
        if acc is None:
            return None
        is_iter = canon in _ITERABLE_ARG0_BUILTINS
        for arg in pos_args:
            s_arg = _sz(arg, iterable=is_iter)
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
        p_kind = _infer_expr_kind(pos_args[0], cur_types, mod, cur_sid)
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
            kinds = [_infer_expr_kind(a, cur_types, mod, cur_sid) for a in pos_args]
            if all(k in ("int", "float", "bool") for k in kinds):
                return BigO.constant()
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
        s_arg = _sz(pos_args[0], iterable=(canon in _ITERABLE_ARG0_BUILTINS))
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
    if size_source == "self_times_arg1":
        if (
            recv_expr is None
            or len(pos_args) < 2
            or len(pos_args) > 3
            or any(kw.arg != "count" for kw in keywords)
            or (len(pos_args) == 3 and keywords)
        ):
            return None
        s_self = _sz(recv_expr)
        s_arg = _sz(pos_args[1])
        if s_self is None or s_arg is None:
            return None
        try:
            return s_self.mul(s_arg)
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
            mod=mod,
            cur_sid=cur_sid,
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
                arg_expr, size_map, var_sizes=cur_sizes, mod=caller_mod, scope_id=caller_sid
            )
            ul = _is_unit_coeff_linear_expr(arg_expr, size_map, cur_sizes)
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
) -> BigO | None:
    # First try exact parameter mapping on the stub signature.
    mapped = _substitute_callee_bound(
        call_node, stub_fn, sbound, caller_mod, caller_sid, size_map, cur_sizes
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
                rsz = expr_size_bigo(recv, size_map, var_sizes=cur_sizes, mod=caller_mod, scope_id=caller_sid)
                if rsz is not None:
                    ul = _is_unit_coeff_linear_expr(recv, size_map, cur_sizes)
                    return _substitute_bigo(sbound, {"n": rsz}, unit_linear_vars={"n": ul} if ul else None)
        elif len(call_node.args) == 1 and not isinstance(call_node.args[0], ast.Starred):
            asz = iter_size_bigo(
                call_node.args[0], size_map, var_sizes=cur_sizes, mod=caller_mod, scope_id=caller_sid
            )
            if asz is not None:
                ul = _is_unit_coeff_linear_expr(call_node.args[0], size_map, cur_sizes)
                return _substitute_bigo(sbound, {"n": asz}, unit_linear_vars={"n": ul} if ul else None)
    return None


# ---------------------------------------------------------------------------
# Statement-level complexity with loop-growth and full clause coverage
# ---------------------------------------------------------------------------


def _apply_loop_growth(
    body: Sequence[ast.stmt],
    iter_upper: BigO,
    base_sizes: Mapping[str, BigO | None],
    base_types: Mapping[str, str],
    size_map: Mapping[str, str],
    mod: ParsedModule,
    scope_id: int,
) -> tuple[dict[str, BigO | None], dict[str, str]]:
    """Compute sound worst-case sizes inside and after a loop executing up to ``iter_upper`` times.

    Tracks incremental string/list/bytes/tuple concatenation (`s += chunk`, `out = out + [x]`),
    container insertions (`append`, `insert`, `add`, `extend`, `dict[k] = v`), rejects
    self-doubling (`s += s`, `s *= 2`), and clears unmodeled integer mutations.
    """
    grown_sizes = dict(base_sizes)
    grown_types = dict(base_types)
    mod_vars = collect_modified_vars(body)
    handled_seq: set[str] = set()
    exponential_vars: set[str] = set()
    chunk_add: dict[str, BigO | None] = {}

    def _record_growth(name: str, chunk: BigO | None) -> None:
        if name in exponential_vars:
            return
        if chunk is None:
            chunk_add[name] = None
            return
        prev = chunk_add.get(name)
        if name in chunk_add and prev is None:
            return
        chunk_add[name] = chunk if prev is None else prev.add(chunk)

    for node in iter_body_nodes(body):
        if isinstance(node, ast.AugAssign) and isinstance(node.target, ast.Name):
            nm = node.target.id
            kind = grown_types.get(nm) or _infer_expr_kind(node.value, grown_types, mod, scope_id)
            if kind in _SEQ_KINDS or kind in ("set", "dict"):
                if isinstance(node.op, ast.Mult) or nm in load_names(node.value):
                    exponential_vars.add(nm)
                    handled_seq.add(nm)
                elif isinstance(node.op, (ast.Add, ast.BitOr)):
                    csz = expr_size_bigo(node.value, size_map, var_sizes=base_sizes, mod=mod, scope_id=scope_id)
                    _record_growth(nm, csz)
                    handled_seq.add(nm)
                    if kind:
                        grown_types[nm] = kind
        elif isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            nm = node.targets[0].id
            val = node.value
            kind = grown_types.get(nm) or _infer_expr_kind(val, grown_types, mod, scope_id)
            if kind in _SEQ_KINDS and isinstance(val, ast.BinOp) and isinstance(val.op, ast.Add):
                in_l = nm in load_names(val.left)
                in_r = nm in load_names(val.right)
                if in_l and in_r:
                    exponential_vars.add(nm)
                    handled_seq.add(nm)
                elif isinstance(val.left, ast.Name) and val.left.id == nm and not in_r:
                    csz = expr_size_bigo(val.right, size_map, var_sizes=base_sizes, mod=mod, scope_id=scope_id)
                    _record_growth(nm, csz)
                    handled_seq.add(nm)
                    grown_types[nm] = kind
                elif isinstance(val.right, ast.Name) and val.right.id == nm and not in_l:
                    csz = expr_size_bigo(val.left, size_map, var_sizes=base_sizes, mod=mod, scope_id=scope_id)
                    _record_growth(nm, csz)
                    handled_seq.add(nm)
                    grown_types[nm] = kind
                elif in_l or in_r:
                    exponential_vars.add(nm)
                    handled_seq.add(nm)
            elif kind in _SEQ_KINDS and isinstance(val, ast.BinOp) and isinstance(val.op, ast.Mult):
                if nm in load_names(val):
                    exponential_vars.add(nm)
                    handled_seq.add(nm)
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            attr = node.func.attr
            unbound = is_unbound_container_call(node, mod, scope_id)
            recv = (node.args[0] if node.args else None) if unbound else node.func.value
            args = node.args[1:] if unbound else node.args
            rn = root_name(recv) if recv is not None else None
            if rn is None:
                continue
            if attr in ("append", "insert", "add", "setdefault"):
                _record_growth(rn, BigO.constant())
                handled_seq.add(rn)
            elif attr in ("extend", "update", "symmetric_difference_update"):
                if any(rn in load_names(a) for a in args):
                    exponential_vars.add(rn)
                elif args:
                    total_csz: BigO | None = BigO.constant()
                    for a in args:
                        csz = iter_size_bigo(a, size_map, var_sizes=base_sizes, mod=mod, scope_id=scope_id)
                        if csz is None:
                            total_csz = None
                            break
                        total_csz = total_csz.add(csz)
                    _record_growth(rn, total_csz)
                handled_seq.add(rn)
        elif isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Subscript) and (rn := root_name(tgt.value)) is not None:
                    if isinstance(tgt.slice, ast.Slice):
                        csz = iter_size_bigo(node.value, size_map, var_sizes=base_sizes, mod=mod, scope_id=scope_id)
                        _record_growth(rn, csz)
                    else:
                        _record_growth(rn, BigO.constant())
                    handled_seq.add(rn)

    # Any variable reassigned to an arbitrary unrelated expression inside the loop becomes unknown.
    for node in iter_body_nodes(body):
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name) and tgt.id in handled_seq:
                    v = node.value
                    is_self_add = (
                        isinstance(v, ast.BinOp)
                        and isinstance(v.op, ast.Add)
                        and (
                            (isinstance(v.left, ast.Name) and v.left.id == tgt.id)
                            or (isinstance(v.right, ast.Name) and v.right.id == tgt.id)
                        )
                    )
                    if not is_self_add:
                        exponential_vars.add(tgt.id)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.value is not None:
            if node.target.id in handled_seq:
                exponential_vars.add(node.target.id)

    for nm in mod_vars:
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
    return (grown_sizes, grown_types)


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
    active: frozenset[str] = frozenset(),
    skip_call_ids: AbstractSet[int] = frozenset(),
    target_vars: AbstractSet[str] | None = None,
    unbounded_vars: AbstractSet[str] | None = None,
    pre_ctx: EncodeContext | None = None,
    param_syms: Mapping[str, SymVal] | None = None,
    pre: Any = None,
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
    out_hints = hints if hints is not None else []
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
        active=active,
        skip_call_ids=skip_call_ids,
        target_vars=target_vars,
        unbounded_vars=unbounded_vars,
        pre_ctx=pre_ctx,
        param_syms=param_syms,
        pre=pre,
    )
    return res[0] if res is not None else None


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
    active: frozenset[str],
    skip_call_ids: AbstractSet[int],
    target_vars: AbstractSet[str] | None,
    unbounded_vars: AbstractSet[str] | None,
    pre_ctx: EncodeContext | None,
    param_syms: Mapping[str, SymVal] | None,
    pre: Any,
) -> tuple[CostBound, dict[str, BigO | None], dict[str, str], bool] | None:
    fn_sid = id(fn.node)
    upper = BigO.constant()
    lower = BigO.constant()
    sizes = dict(cur_sizes)
    types = dict(cur_types)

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
            hints=hints,
            active=active,
            skip_call_ids=skip_call_ids,
            scope_id=fn_sid,
            target_vars=target_vars,
            unbounded_vars=unbounded_vars,
            timeout_ms=min(timeout_ms, 2_000),
            bmc_depth=min(bmc_depth, 8),
            cfgs=cfgs,
        )

    def _target_cost(tgt: ast.AST, rhs: ast.expr | None = None) -> CostBound | None:
        if isinstance(tgt, ast.Subscript):
            vc = _ec(tgt.value)
            sc = _ec(tgt.slice)
            if vc is None or sc is None:
                return None
            tu, tl = vc.upper.add(sc.upper), vc.lower.add(sc.lower)
            if isinstance(tgt.slice, ast.Slice):
                vsz = expr_size_bigo(tgt.value, size_map, var_sizes=sizes, mod=mod, scope_id=fn_sid)
                if vsz is None:
                    return None
                tu = tu.add(vsz)
                if rhs is not None:
                    rsz = iter_size_bigo(rhs, size_map, var_sizes=sizes, mod=mod, scope_id=fn_sid)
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
            sizes[tgt.id] = expr_size_bigo(val, size_map, var_sizes=sizes, mod=mod, scope_id=fn_sid)
            vk = _infer_expr_kind(val, types, mod, fn_sid)
            if vk is not None:
                types[tgt.id] = vk
            else:
                types.pop(tgt.id, None)
            return
        if (
            isinstance(tgt, (ast.Tuple, ast.List))
            and isinstance(val, (ast.Tuple, ast.List))
            and len(tgt.elts) == len(val.elts)
            and not any(isinstance(e, ast.Starred) for e in (*tgt.elts, *val.elts))
        ):
            new_sz = [
                expr_size_bigo(ve, size_map, var_sizes=sizes, mod=mod, scope_id=fn_sid)
                for ve in val.elts
            ]
            new_tp = [_infer_expr_kind(ve, types, mod, fn_sid) for ve in val.elts]
            for te, sz, tp in zip(tgt.elts, new_sz, new_tp):
                if isinstance(te, ast.Name):
                    sizes[te.id] = sz
                    if tp is not None:
                        types[te.id] = tp
                    else:
                        types.pop(te.id, None)
                else:
                    for nm, _ in collect_target_names(te):
                        sizes[nm] = None
            return
        if isinstance(tgt, ast.Subscript):
            rn = root_name(tgt.value)
            if rn is not None:
                cur_s = sizes.get(rn)
                if isinstance(tgt.slice, ast.Slice):
                    rsz = iter_size_bigo(val, size_map, var_sizes=sizes, mod=mod, scope_id=fn_sid)
                    sizes[rn] = cur_s.add(rsz) if (cur_s is not None and rsz is not None) else None
                elif cur_s is not None:
                    sizes[rn] = cur_s.add(BigO.constant())
            return
        for nm, _ in collect_target_names(tgt):
            sizes[nm] = None

    def _sub(
        sub_stmts: Sequence[ast.stmt],
        s_in: dict[str, BigO | None],
        t_in: dict[str, str],
    ) -> tuple[CostBound, dict[str, BigO | None], dict[str, str], bool] | None:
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
            active=active,
            skip_call_ids=skip_call_ids,
            target_vars=target_vars,
            unbounded_vars=unbounded_vars,
            pre_ctx=pre_ctx,
            param_syms=param_syms,
            pre=pre,
        )

    for stmt in stmts:
        if isinstance(stmt, (ast.Pass, ast.Global, ast.Nonlocal)):
            continue
        if isinstance(stmt, (ast.Break, ast.Continue)):
            return (CostBound(upper, lower), sizes, types, True)
        if isinstance(stmt, (ast.Import, ast.ImportFrom)):
            for al in stmt.names:
                if al.name != "*":
                    nm = al.asname or al.name.split(".", 1)[0]
                    sizes[nm] = None
                    types.pop(nm, None)
            continue
        if _TYPE_ALIAS_NODE is not None and isinstance(stmt, _TYPE_ALIAS_NODE):
            if isinstance(stmt.name, ast.Name):
                sizes[stmt.name.id] = None
            continue
        if isinstance(stmt, ast.Expr):
            if isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str):
                continue
            cb = _ec(stmt.value)
            if cb is None:
                return None
            upper, lower = upper.add(cb.upper), lower.add(cb.lower)
            _update_expr_mutation_sizes(stmt.value, sizes, size_map, mod, fn_sid)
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
            for tgt in stmt.targets:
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
                _update_assign_target(stmt.target, stmt.value)
            if isinstance(stmt.target, ast.Name):
                ak = _kind_from_type(
                    parse_type_annotation(stmt.annotation, scope=mod.scope, scope_id=fn_sid)
                )
                if ak is not None:
                    types[stmt.target.id] = ak
        elif isinstance(stmt, ast.AugAssign):
            tc = _target_cost(stmt.target)
            cb = _ec(stmt.value)
            if tc is None or cb is None:
                return None
            upper = upper.add(tc.upper).add(cb.upper)
            lower = lower.add(tc.lower).add(cb.lower)
            if isinstance(stmt.target, ast.Name):
                nm = stmt.target.id
                tk = types.get(nm) or _infer_expr_kind(stmt.value, types, mod, fn_sid)
                old_sz = sizes.get(nm)
                rhs_sz = expr_size_bigo(stmt.value, size_map, var_sizes=sizes, mod=mod, scope_id=fn_sid)
                if isinstance(stmt.op, ast.Add) and tk in _IMMUTABLE_SEQ_KINDS:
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
                elif isinstance(stmt.op, ast.Add) and tk == "list":
                    if rhs_sz is None:
                        return None
                    upper = upper.add(rhs_sz)
                    sizes[nm] = old_sz.add(rhs_sz) if old_sz is not None else None
                elif isinstance(stmt.op, ast.Mult) and tk in _SEQ_KINDS:
                    if old_sz is None or rhs_sz is None:
                        return None
                    try:
                        new_sz = old_sz.mul(rhs_sz)
                    except InvalidSpecError:
                        return None
                    upper = upper.add(new_sz)
                    sizes[nm] = new_sz
                elif isinstance(stmt.op, ast.BitOr) and tk in ("set", "dict"):
                    if rhs_sz is None:
                        return None
                    upper = upper.add(rhs_sz)
                    sizes[nm] = old_sz.add(rhs_sz) if old_sz is not None else None
                else:
                    synth = ast.BinOp(
                        left=ast.Name(id=nm, ctx=ast.Load()), op=stmt.op, right=stmt.value
                    )
                    sizes[nm] = expr_size_bigo(synth, size_map, var_sizes=sizes, mod=mod, scope_id=fn_sid)
            else:
                rn = root_name(stmt.target)
                if rn is not None:
                    sizes[rn] = None
        elif isinstance(stmt, ast.Return):
            if stmt.value is not None:
                cb = _ec(stmt.value)
                if cb is None:
                    return None
                upper, lower = upper.add(cb.upper), lower.add(cb.lower)
            return (CostBound(upper, lower), sizes, types, True)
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
            return (CostBound(upper, lower), sizes, types, True)
        elif isinstance(stmt, ast.Assert):
            tc = _ec(stmt.test)
            if tc is None:
                return None
            upper, lower = upper.add(tc.upper), lower.add(tc.lower)
            if stmt.msg is not None:
                mc = _ec(stmt.msg)
                if mc is None:
                    return None
                upper = upper.add(mc.upper)
        elif isinstance(stmt, ast.Delete):
            for tgt in stmt.targets:
                if isinstance(tgt, ast.Subscript):
                    vc = _ec(tgt.value)
                    sc = _ec(tgt.slice)
                    if vc is None or sc is None:
                        return None
                    upper = upper.add(vc.upper).add(sc.upper)
                    lower = lower.add(vc.lower).add(sc.lower)
                    vk = _infer_expr_kind(tgt.value, types, mod, fn_sid)
                    if vk not in _HASH_KINDS:
                        if not (not isinstance(tgt.slice, ast.Slice) and const_int(tgt.slice) == -1):
                            vsz = expr_size_bigo(tgt.value, size_map, var_sizes=sizes, mod=mod, scope_id=fn_sid)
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
                elif isinstance(tgt, ast.Name):
                    sizes.pop(tgt.id, None)
                    types.pop(tgt.id, None)
                elif isinstance(tgt, ast.Attribute):
                    vc = _ec(tgt.value)
                    if vc is None:
                        return None
                    upper, lower = upper.add(vc.upper), lower.add(vc.lower)
        elif isinstance(stmt, ast.If):
            tc = _ec(stmt.test)
            if tc is None:
                return None
            br = _sub(stmt.body, dict(sizes), dict(types))
            er = _sub(stmt.orelse, dict(sizes), dict(types))
            if br is None or er is None:
                return None
            bc, b_sz, b_tp, b_term = br
            ec, e_sz, e_tp, e_term = er
            upper = upper.add(tc.upper).add(bc.upper).add(ec.upper)
            lower = lower.add(tc.lower)
            if stmt.orelse:
                lower = lower.add(_min_comparable(bc.lower, ec.lower))
            if b_term and e_term:
                return (CostBound(upper, lower), sizes, types, True)
            if b_term:
                sizes, types = e_sz, e_tp
            elif e_term:
                sizes, types = b_sz, b_tp
            else:
                sizes = _merge_var_sizes(b_sz, e_sz)
                types = {k: v for k, v in b_tp.items() if e_tp.get(k) == v}
        elif isinstance(stmt, ast.For):
            ic = _ec(stmt.iter)
            if ic is None:
                return None
            iter_up = iter_size_bigo(stmt.iter, size_map, var_sizes=sizes, mod=mod, scope_id=fn_sid)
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
                unbounded_vars,
                mod,
                fn_sid,
                param_syms=param_syms,
                pre=pre,
                pre_ctx=pre_ctx,
                timeout_ms=timeout_ms,
            )
            loop_sizes, loop_types = _apply_loop_growth(
                stmt.body, iter_up, sizes, types, size_map, mod, fn_sid
            )
            is_rng = _is_range_call(stmt.iter, mod, fn_sid)
            for tname, _ in collect_target_names(stmt.target):
                loop_sizes[tname] = iter_up if (is_rng and isinstance(stmt.target, ast.Name)) else None
                if is_rng and isinstance(stmt.target, ast.Name):
                    loop_types[tname] = "int"
                else:
                    loop_types.pop(tname, None)

            tgt_c = infer_expr_complexity(
                stmt.target,
                fn,
                mod,
                size_map,
                callgraph,
                stubs,
                var_sizes=loop_sizes,
                var_types=loop_types,
                hints=hints,
                active=active,
                skip_call_ids=skip_call_ids,
                scope_id=fn_sid,
                target_vars=target_vars,
                unbounded_vars=unbounded_vars,
                cfgs=cfgs,
            )
            br = _sub(stmt.body, dict(loop_sizes), dict(loop_types))
            if tgt_c is None or br is None:
                return None
            bc, _, _, _ = br
            try:
                upper = upper.add(ic.upper).add(iter_up.mul(tgt_c.upper.add(bc.upper)))
            except InvalidSpecError:
                return None
            lower = lower.add(ic.lower)
            if not has_loop_exit(stmt.body):
                try:
                    lower = lower.add(iter_lo.mul(bc.lower))
                except InvalidSpecError:
                    pass
            if stmt.orelse:
                orr = _sub(stmt.orelse, dict(loop_sizes), dict(loop_types))
                if orr is None:
                    return None
                oc, o_sz, o_tp, _ = orr
                upper = upper.add(oc.upper)
                if not has_loop_exit(stmt.body):
                    lower = lower.add(oc.lower)
                sizes = _merge_var_sizes(loop_sizes, o_sz)
                types = {k: v for k, v in loop_types.items() if o_tp.get(k) == v}
            else:
                sizes, types = loop_sizes, loop_types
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
                unbounded_vars=unbounded_vars,
            )
            if w_iters is None:
                return None
            loop_sizes, loop_types = _apply_loop_growth(
                stmt.body, w_iters.upper, sizes, types, size_map, mod, fn_sid
            )
            test_c = infer_expr_complexity(
                stmt.test,
                fn,
                mod,
                size_map,
                callgraph,
                stubs,
                var_sizes=loop_sizes,
                var_types=loop_types,
                hints=hints,
                active=active,
                skip_call_ids=skip_call_ids,
                scope_id=fn_sid,
                target_vars=target_vars,
                unbounded_vars=unbounded_vars,
                cfgs=cfgs,
            )
            br = _sub(stmt.body, dict(loop_sizes), dict(loop_types))
            if test_c is None or br is None:
                return None
            bc, _, _, _ = br
            try:
                upper = upper.add(test_c.upper).add(w_iters.upper.mul(test_c.upper.add(bc.upper)))
            except InvalidSpecError:
                return None
            lower = lower.add(test_c.lower)
            if not has_loop_exit(stmt.body):
                try:
                    lower = lower.add(w_iters.lower.mul(test_c.lower.add(bc.lower)))
                except InvalidSpecError:
                    pass
            if stmt.orelse:
                orr = _sub(stmt.orelse, dict(loop_sizes), dict(loop_types))
                if orr is None:
                    return None
                oc, o_sz, o_tp, _ = orr
                upper = upper.add(oc.upper)
                sizes = _merge_var_sizes(loop_sizes, o_sz)
                types = {k: v for k, v in loop_types.items() if o_tp.get(k) == v}
            else:
                sizes, types = loop_sizes, loop_types
        elif isinstance(stmt, (ast.With, ast.AsyncWith)):
            for item in stmt.items:
                cc = _ec(item.context_expr)
                if cc is None:
                    return None
                upper, lower = upper.add(cc.upper), lower.add(cc.lower)
                if item.optional_vars is not None:
                    tc = _target_cost(item.optional_vars)
                    if tc is None:
                        return None
                    upper, lower = upper.add(tc.upper), lower.add(tc.lower)
                    for nm, _ in collect_target_names(item.optional_vars):
                        sizes[nm] = None
                        types.pop(nm, None)
            wr = _sub(stmt.body, sizes, types)
            if wr is None:
                return None
            wc, sizes, types, w_term = wr
            upper, lower = upper.add(wc.upper), lower.add(wc.lower)
            if w_term:
                return (CostBound(upper, lower), sizes, types, True)
        elif isinstance(stmt, (ast.Try, ast.TryStar)):
            br = _sub(stmt.body, dict(sizes), dict(types))
            if br is None:
                return None
            bc, b_sz, b_tp, b_term = br
            upper = upper.add(bc.upper)
            exc_sizes = dict(sizes)
            for nm in collect_modified_vars(stmt.body):
                exc_sizes[nm] = None
            merged_sizes = b_sz if not b_term else dict(exc_sizes)
            for h in stmt.handlers:
                if h.type is not None:
                    htc = _ec(h.type)
                    if htc is None:
                        return None
                    upper = upper.add(htc.upper)
                h_sz = dict(exc_sizes)
                if h.name is not None:
                    h_sz[h.name] = None
                hr = _sub(h.body, h_sz, dict(types))
                if hr is None:
                    return None
                hc, ho_sz, _, h_term = hr
                upper = upper.add(hc.upper)
                if not h_term:
                    merged_sizes = _merge_var_sizes(merged_sizes, ho_sz)
            if stmt.orelse and not b_term:
                orr = _sub(stmt.orelse, dict(b_sz), dict(b_tp))
                if orr is None:
                    return None
                oc, o_sz, _, o_term = orr
                upper = upper.add(oc.upper)
                if not o_term:
                    merged_sizes = _merge_var_sizes(merged_sizes, o_sz)
            sizes = merged_sizes
            if stmt.finalbody:
                fin_in = dict(sizes)
                for nm in collect_modified_vars([stmt]):
                    fin_in[nm] = None
                fr = _sub(stmt.finalbody, fin_in, dict(types))
                if fr is None:
                    return None
                fc, sizes, types, f_term = fr
                upper = upper.add(fc.upper)
                lower = lower.add(fc.lower)
                if f_term:
                    return (CostBound(upper, lower), sizes, types, True)
        elif isinstance(stmt, ast.Match):
            sc = _ec(stmt.subject)
            if sc is None:
                return None
            upper, lower = upper.add(sc.upper), lower.add(sc.lower)
            case_sizes: list[dict[str, BigO | None]] = []
            for case in stmt.cases:
                c_sz = dict(sizes)
                c_tp = dict(types)
                for pname, _ in collect_pattern_names(case.pattern):
                    c_sz[pname] = None
                    c_tp.pop(pname, None)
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
                        hints=hints,
                        active=active,
                        skip_call_ids=skip_call_ids,
                        scope_id=fn_sid,
                        target_vars=target_vars,
                        unbounded_vars=unbounded_vars,
                        cfgs=cfgs,
                    )
                    if gc is None:
                        return None
                    upper = upper.add(gc.upper)
                cr = _sub(case.body, c_sz, c_tp)
                if cr is None:
                    return None
                cc, co_sz, _, c_term = cr
                upper = upper.add(cc.upper)
                if not c_term:
                    case_sizes.append(co_sz)
            if case_sizes:
                acc = case_sizes[0]
                for cs in case_sizes[1:]:
                    acc = _merge_var_sizes(acc, cs)
                sizes = _merge_var_sizes(sizes, acc)
            else:
                for nm in collect_modified_vars([stmt]):
                    sizes[nm] = None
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

    return (CostBound(upper, lower), sizes, types, False)


def _update_expr_mutation_sizes(
    expr: ast.expr,
    sizes: dict[str, BigO | None],
    size_map: Mapping[str, str],
    mod: ParsedModule,
    scope_id: int,
) -> None:
    if not isinstance(expr, ast.Call) or not isinstance(expr.func, ast.Attribute):
        return
    attr = expr.func.attr
    unbound = is_unbound_container_call(expr, mod, scope_id)
    recv = (expr.args[0] if expr.args else None) if unbound else expr.func.value
    args = expr.args[1:] if unbound else expr.args
    rn = root_name(recv) if recv is not None else None
    if rn is None:
        return
    if attr in ("append", "insert", "add", "setdefault"):
        cur = sizes.get(rn)
        if cur is not None:
            sizes[rn] = cur.add(BigO.constant())
    elif attr in ("extend", "update", "symmetric_difference_update"):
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
    )
    if work_cb is None:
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
