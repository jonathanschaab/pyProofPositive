"""Shared Z3 sort, expression, and exact Python-semantics encoder.

Handles lazy ``z3-solver`` imports (raising :class:`MissingBackendError`),
exact Python floor division/modulo, exact ``int``/``float`` cross-type comparisons
and single-rounded true division in ``RealSort``, negative sequence indexing,
flattened ``Optional[T]``, polymorphic ``EmptyListType`` / ``EmptyDictType``,
IEEE-754 binary64 floats (``FPSort(11, 53)``) with observational equality,
type-preserving short-circuit boolean ops, chained comparisons, alias-origin
tracking, sequential exception gating, and exact IEEE-754 model extraction.
"""

from __future__ import annotations

import ast
import math
import struct
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from types import MappingProxyType
from typing import Any

from guarantees.analyzer.ir import (
    BOOL_T,
    EMPTY_DICT_T,
    EMPTY_LIST_T,
    FLOAT_T,
    INT_T,
    NONE_T,
    STR_T,
    BoolType,
    DictType,
    EmptyDictType,
    EmptyListType,
    FloatType,
    IntType,
    ListType,
    NoneType,
    OptionalType,
    StaticType,
    StrType,
    TupleType,
    make_optional,
)
from guarantees.analyzer.parser import ParsedFunction, ParsedModule
from guarantees.analyzer.results import Hint, MissingBackendError, ReasonCode, SourceLocation
from guarantees.analyzer.static_types import strict_types_compatible
from guarantees.analyzer.stubs import StubRegistry

# Exact IEEE-754 binary64 RNE overflow threshold: halfway between float_info.max
# ((1 << 1024) - (1 << 971)) and 2**1024; because float_info.max has an odd
# significand LSB, ties-to-even rounds this exact integer to infinity.
FLOAT_OVERFLOW_INT = (1 << 1024) - (1 << 970)


def require_z3() -> Any:
    """Import and return the ``z3`` module, or raise :class:`MissingBackendError`."""
    try:
        import z3  # type: ignore[import-not-found]
    except ImportError as exc:
        raise MissingBackendError(
            "z3-solver is required for SMT verification. "
            "Install it with `pip install pyProofPositive[analyzer]`."
        ) from exc
    return z3


def make_solver(timeout_ms: int) -> Any:
    """Create a fresh, deterministic Z3 solver instance with bounded timeout."""
    z3 = require_z3()
    solver = z3.Solver()
    solver.set("timeout", max(1, int(timeout_ms)))
    solver.set("random_seed", 0)
    return solver


def solver_unknown_reason(solver: Any) -> ReasonCode:
    """Classify a ``z3.unknown`` verdict into ``SOLVER_TIMEOUT`` or ``SOLVER_UNKNOWN``."""
    raw = ""
    try:
        raw = str(solver.reason_unknown()).lower()
    except Exception:
        return ReasonCode.SOLVER_UNKNOWN
    if "timeout" in raw or "cancel" in raw:
        return ReasonCode.SOLVER_TIMEOUT
    return ReasonCode.SOLVER_UNKNOWN


def canonical_uf(key: str, arg_sorts: Sequence[Any], ret_sort: Any) -> Any:
    """Return a canonical Z3 uninterpreted function (or 0-ary constant) for ``key``.

    Because Z3 identifies declarations by name and signature within its context,
    calling ``canonical_uf`` with the same ``key`` and sorts across function
    bodies, postconditions, and self-composed runs produces the exact same
    declaration so congruence ``x == y => uf(x) == uf(y)`` holds automatically.
    """
    z3 = require_z3()
    safe = "".join(ch if (ch.isalnum() or ch == "_") else f"_x{ord(ch):02x}_" for ch in key)
    if not arg_sorts:
        return z3.Const(safe, ret_sort)
    return z3.Function(safe, *arg_sorts, ret_sort)


def apply_canonical_uf(
    key: str, arg_sorts: Sequence[Any], ret_sort: Any, args: Sequence[Any]
) -> Any:
    """Apply a canonical Z3 uninterpreted function (or return the 0-ary constant)."""
    decl = canonical_uf(key, arg_sorts, ret_sort)
    if not arg_sorts:
        return decl
    return decl(*args)


def fp64_sort() -> Any:
    z3 = require_z3()
    return z3.FPSort(11, 53)


def fp_observational_eq(a: Any, b: Any) -> Any:
    """Exact IEEE-754 observational equivalence for relational checks.

    Treats any two ``NaN`` values as equivalent while distinguishing ``-0.0``
    from ``+0.0`` (unlike Python ``==``, which uses ``z3.fpEQ``).
    """
    z3 = require_z3()
    return z3.Or(
        z3.And(z3.fpIsNaN(a), z3.fpIsNaN(b)),
        z3.And(z3.fpEQ(a, b), z3.fpIsNegative(a) == z3.fpIsNegative(b)),
    )


def fp_val_from_python(v: float) -> Any:
    """Encode a concrete Python ``float`` preserving ``NaN``, ``±inf``, and ``-0.0``."""
    z3 = require_z3()
    sort = fp64_sort()
    if math.isnan(v):
        return z3.fpNaN(sort)
    if math.isinf(v):
        return z3.fpPlusInfinity(sort) if v > 0 else z3.fpMinusInfinity(sort)
    if v == 0.0 and math.copysign(1.0, v) < 0:
        return z3.fpMinusZero(sort)
    return z3.FPVal(v, sort)


def const_int(node: ast.expr) -> int | None:
    """Extract an exact Python ``int`` constant (excluding ``bool``), including unary ``+``/``-``."""
    if isinstance(node, ast.Constant) and type(node.value) is int:
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        inner = const_int(node.operand)
        if inner is not None:
            return inner if isinstance(node.op, ast.UAdd) else -inner
    return None


def is_known_non_nan_fp(node: ast.expr) -> bool:
    """Return True when ``node`` is syntactically a non-NaN numeric literal."""
    if isinstance(node, ast.Constant):
        if type(node.value) is float:
            return not math.isnan(node.value)
        if type(node.value) is int:
            return True
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        return is_known_non_nan_fp(node.operand)
    return False


def canon_dict_key(key_typ: StaticType, key_val: Any) -> Any:
    """Canonicalize ``-0.0`` to ``+0.0`` for ``dict[float, V]`` key operations."""
    if isinstance(key_typ, FloatType):
        z3 = require_z3()
        return z3.If(z3.fpIsZero(key_val), z3.FPVal(0.0, fp64_sort()), key_val)
    return key_val


def elem_eq(elem_typ: StaticType, a: Any, b: Any) -> Any:
    """Compare scalar container elements using IEEE-754 ``fpEQ`` for floats."""
    if isinstance(elem_typ, FloatType):
        z3 = require_z3()
        return z3.fpEQ(a, b)
    return a == b


def nan_identity_conflict(a: SymVal, b: SymVal, ctx: EncodeContext) -> Any | None:
    """Return a Z3 Bool holding when CPython identity-first comparison may see two NaNs.

    CPython's ``PyObject_RichCompareBool`` checks pointer identity (``a is b``)
    before ``==`` in container equality, membership, and ``list.remove``. For
    non-NaN floats, identity implies ``fpEQ``, so value semantics agree with
    CPython. Only when two compared float values (or corresponding float
    elements inside compared lists/tuples) can both be IEEE-754 ``NaN`` can
    object identity diverge from ``z3.fpEQ``.
    """
    z3 = require_z3()
    at = flatten_optional_type(a.typ)
    bt = flatten_optional_type(b.typ)

    if isinstance(at, OptionalType) and isinstance(bt, OptionalType):
        inner = nan_identity_conflict(unwrap_opt(a), unwrap_opt(b), ctx)
        if inner is None:
            return None
        return z3.And(z3.Not(a.is_none), z3.Not(b.is_none), inner)
    if isinstance(at, OptionalType):
        inner = nan_identity_conflict(unwrap_opt(a), b, ctx)
        if inner is None:
            return None
        return z3.And(z3.Not(a.is_none), inner)
    if isinstance(bt, OptionalType):
        inner = nan_identity_conflict(a, unwrap_opt(b), ctx)
        if inner is None:
            return None
        return z3.And(z3.Not(b.is_none), inner)

    if isinstance(at, FloatType) and isinstance(bt, FloatType):
        return z3.And(z3.fpIsNaN(a.val), z3.fpIsNaN(b.val))

    if (
        isinstance(at, ListType)
        and isinstance(bt, ListType)
        and at == bt
        and isinstance(at.elem, FloatType)
    ):
        if a.val is b.val and a.length is b.length:
            return None
        if (z3.is_int_value(a.length) and a.length.as_long() == 0) or (
            z3.is_int_value(b.length) and b.length.as_long() == 0
        ):
            return None
        idx = z3.Int(ctx.fresh_name("nan_eq_i"))
        return z3.And(
            a.length == b.length,
            idx >= 0,
            idx < a.length,
            z3.fpIsNaN(z3.Select(a.val, idx)),
            z3.fpIsNaN(z3.Select(b.val, idx)),
        )

    if (
        isinstance(at, TupleType)
        and isinstance(bt, TupleType)
        and not at.homogeneous
        and not bt.homogeneous
    ):
        if a is b:
            return None
        if len(a.tuple_elems) != len(b.tuple_elems):
            return None
        sub = [
            c
            for ea, eb in zip(a.tuple_elems, b.tuple_elems)
            if (c := nan_identity_conflict(ea, eb, ctx)) is not None
        ]
        if not sub:
            return None
        return sub[0] if len(sub) == 1 else z3.Or(*sub)

    if (
        isinstance(at, DictType)
        and isinstance(bt, DictType)
        and at == bt
        and a.has_key is not None
        and b.has_key is not None
    ):
        if a.val is b.val and a.has_key is b.has_key and a.length is b.length:
            return None
        if (z3.is_int_value(a.length) and a.length.as_long() == 0) or (
            z3.is_int_value(b.length) and b.length.as_long() == 0
        ):
            return None
        if isinstance(at.val, FloatType) and (ksort := z3_sort_for_scalar(at.key)) is not None:
            dk = z3.Const(ctx.fresh_name("nan_eq_dk"), ksort)
            return z3.And(
                a.length == b.length,
                z3.Select(a.has_key, dk),
                z3.Select(b.has_key, dk),
                z3.fpIsNaN(z3.Select(a.val, dk)),
                z3.fpIsNaN(z3.Select(b.val, dk)),
            )

    return None


def list_probe_nan_conflict(
    lst: SymVal,
    probe: SymVal,
    ctx: EncodeContext,
    *,
    probe_node: ast.expr | None = None,
) -> Any | None:
    """Return a Z3 Bool holding when ``probe`` and an element of ``lst`` can both be NaN."""
    lt = flatten_optional_type(lst.typ)
    pt = flatten_optional_type(probe.typ)
    if not (isinstance(lt, ListType) and isinstance(lt.elem, FloatType)):
        return None
    if probe_node is not None and is_known_non_nan_fp(probe_node):
        return None
    z3 = require_z3()
    if z3.is_int_value(lst.length) and lst.length.as_long() == 0:
        return None
    if isinstance(pt, FloatType):
        probe_is_nan = z3.fpIsNaN(probe.val)
    elif isinstance(pt, OptionalType) and isinstance(pt.inner, FloatType):
        probe_is_nan = z3.And(z3.Not(probe.is_none), z3.fpIsNaN(probe.val))
    else:
        return None
    idx = z3.Int(ctx.fresh_name("nan_in_i"))
    return z3.And(
        probe_is_nan,
        idx >= 0,
        idx < lst.length,
        z3.fpIsNaN(z3.Select(lst.val, idx)),
    )


def may_trigger_nan_identity(
    conflict_expr: Any | None,
    path_cond: Any,
    ctx: EncodeContext,
    *,
    timeout_ms: int = 1_000,
) -> bool:
    """Return True if ``conflict_expr`` cannot be proven UNSAT under ``ctx.axioms`` and ``path_cond``.

    Fails closed (returns True) on ``z3.sat``, ``z3.unknown``, timeouts, or solver errors.
    """
    if conflict_expr is None:
        return False
    z3 = require_z3()
    if z3.is_false(conflict_expr):
        return False
    solver = make_solver(timeout_ms)
    for ax in ctx.axioms:
        solver.add(ax)
    solver.add(path_cond)
    solver.add(conflict_expr)
    try:
        verdict = solver.check()
    except Exception:
        return True
    return verdict != z3.unsat


def make_elem_symval(typ: StaticType, val: Any) -> SymVal:
    """Construct a ``SymVal`` for a scalar container element, preserving string ``length``."""
    z3 = require_z3()
    if isinstance(typ, StrType):
        return SymVal(typ=STR_T, val=val, length=z3.Length(val))
    return SymVal(typ=typ, val=val)


def flatten_optional_type(typ: StaticType) -> StaticType:
    """Collapse any nested ``OptionalType(OptionalType(T))`` or ``OptionalType(NoneType)``."""
    if isinstance(typ, OptionalType):
        return make_optional(flatten_optional_type(typ.inner))
    return typ


@dataclass(frozen=True)
class SymVal:
    """Tagged symbolic Python value encoded in Z3."""

    typ: StaticType
    val: Any
    length: Any = None
    has_key: Any = None
    is_none: Any = None
    tuple_elems: tuple[SymVal, ...] = ()
    alias_origins: frozenset[str] = frozenset()


@dataclass(frozen=True)
class SafetyObligation:
    """Potential runtime exception generated during symbolic expression evaluation."""

    exc_type: str
    reason_code: ReasonCode
    path_cond: Any
    trigger_cond: Any  # Z3 Bool: True when exception IS raised
    location: SourceLocation
    message: str
    branch_path: tuple[str, ...] = ()
    from_inductive_loop: bool = False
    env_snapshot: Mapping[str, SymVal] | None = None
    is_may_raise: bool = False
    aborts_normal_flow: bool = True


@dataclass(frozen=True)
class FloatObligation:
    """IEEE-754 finiteness check (neither NaN nor ±inf) for a float expression."""

    path_cond: Any
    fp_val: Any
    location: SourceLocation
    expr_text: str
    branch_path: tuple[str, ...] = ()
    from_inductive_loop: bool = False
    trigger_cond: Any = None


@dataclass(frozen=True, slots=True)
class AbstractSource:
    """Over-approximated call, uninterpreted function, or havoced mutation."""

    label: str
    location: SourceLocation
    reason: str


def is_fatal_obligation(ob: SafetyObligation) -> bool:
    """Return True when ``ob`` deterministically raises whenever ``ob.path_cond`` holds."""
    z3 = require_z3()
    return (not ob.is_may_raise) and bool(z3.is_true(ob.trigger_cond))


def conjoin(a: Any, b: Any) -> Any:
    """Conjoin two Z3 booleans while eliding trivial ``True`` constants."""
    z3 = require_z3()
    if z3.is_true(a):
        return b
    if z3.is_true(b):
        return a
    return z3.And(a, b)


def gate_path_after_obligations(
    path_cond: Any, new_obligations: Sequence[SafetyObligation]
) -> Any:
    """Refine ``path_cond`` to paths where none of ``new_obligations`` fired."""
    if not new_obligations:
        return path_cond
    z3 = require_z3()
    cur = path_cond
    for ob in new_obligations:
        if not ob.aborts_normal_flow or z3.is_false(ob.trigger_cond):
            continue
        if ob.path_cond is cur or ob.path_cond is path_cond:
            cur = conjoin(cur, z3.Not(ob.trigger_cond))
        else:
            cur = conjoin(cur, z3.Implies(ob.path_cond, z3.Not(ob.trigger_cond)))
    return cur


@dataclass
class EncodeContext:
    """Explicit encoding state passed across expressions (never stored on AST nodes)."""

    filename: str
    module: ParsedModule
    stubs: StubRegistry
    caller: ParsedFunction
    counter: int = 0
    axioms: list[Any] = field(default_factory=list)
    obligations: list[SafetyObligation] = field(default_factory=list)
    float_obligations: list[FloatObligation] = field(default_factory=list)
    may_raise_flags: list[Any] = field(default_factory=list)
    abstract_sources: list[AbstractSource] = field(default_factory=list)
    emitted_uf_axioms: set[str] = field(default_factory=set)
    unsupported: list[tuple[ReasonCode, str, SourceLocation, str]] = field(default_factory=list)
    inline_depth: int = 0
    inline_limit: int = 6
    from_inductive_loop: bool = False
    in_quantifier: int = 0
    allow_side_effects: bool = False
    rename_suffix: str = ""
    workspace_funcs: Mapping[str, tuple[ParsedFunction, ParsedModule]] | None = None
    param_container_kinds: Mapping[str, frozenset[str]] = field(
        default_factory=lambda: MappingProxyType({})
    )
    active_const_names: frozenset[str] = frozenset()
    require_callee_no_raise: bool = True
    try_depth: int = 0

    def fresh_name(self, prefix: str) -> str:
        self.counter += 1
        return f"__{prefix}_{self.counter}"

    def fresh_alloc_origin(self, prefix: str) -> frozenset[str]:
        return frozenset({f"alloc:{self.fresh_name(prefix)}"})

    def add_unsupported(
        self, code: ReasonCode, msg: str, node: ast.AST, suggestion: str
    ) -> None:
        self.unsupported.append(
            (code, msg, SourceLocation.from_node(self.filename, node), suggestion)
        )

    def add_unsupported_loc(
        self, code: ReasonCode, msg: str, loc: SourceLocation, suggestion: str
    ) -> None:
        self.unsupported.append((code, msg, loc, suggestion))

    def record_abstract_source(
        self, label: str, location: SourceLocation, reason: str
    ) -> None:
        self.abstract_sources.append(
            AbstractSource(label=label, location=location, reason=reason)
        )

    def record_obligation(
        self,
        *,
        exc_type: str,
        reason_code: ReasonCode,
        path_cond: Any,
        trigger_cond: Any,
        location: SourceLocation,
        message: str,
        branch_path: tuple[str, ...] = (),
        env: Mapping[str, SymVal] | None = None,
        is_may_raise: bool = False,
        aborts_normal_flow: bool = True,
    ) -> None:
        snap = MappingProxyType(dict(env)) if env is not None else None
        self.obligations.append(
            SafetyObligation(
                exc_type=exc_type,
                reason_code=reason_code,
                path_cond=path_cond,
                trigger_cond=trigger_cond,
                location=location,
                message=message,
                branch_path=branch_path,
                from_inductive_loop=self.from_inductive_loop,
                env_snapshot=snap,
                is_may_raise=is_may_raise,
                aborts_normal_flow=aborts_normal_flow,
            )
        )

    def fresh_sym(
        self,
        name: str,
        typ: StaticType,
        *,
        alias_origins: frozenset[str] | None = None,
        origin_prefix: str | None = None,
    ) -> SymVal | None:
        z3 = require_z3()
        flat = flatten_optional_type(typ)
        origins = alias_origins if alias_origins is not None else frozenset()

        if isinstance(flat, IntType):
            return SymVal(typ=INT_T, val=z3.Int(name))
        if isinstance(flat, BoolType):
            return SymVal(typ=BOOL_T, val=z3.Bool(name))
        if isinstance(flat, FloatType):
            return SymVal(typ=FLOAT_T, val=z3.FP(name, fp64_sort()))
        if isinstance(flat, StrType):
            s = z3.String(name)
            return SymVal(typ=STR_T, val=s, length=z3.Length(s))
        if isinstance(flat, NoneType):
            return SymVal(typ=NONE_T, val=None, is_none=z3.BoolVal(True))
        if isinstance(flat, EmptyListType):
            eff_origins = origins or (
                frozenset({origin_prefix}) if origin_prefix else self.fresh_alloc_origin("list")
            )
            return SymVal(
                typ=EMPTY_LIST_T, val=None, length=z3.IntVal(0), alias_origins=eff_origins
            )
        if isinstance(flat, EmptyDictType):
            eff_origins = origins or (
                frozenset({origin_prefix}) if origin_prefix else self.fresh_alloc_origin("dict")
            )
            return SymVal(
                typ=EMPTY_DICT_T,
                val=None,
                has_key=None,
                length=z3.IntVal(0),
                alias_origins=eff_origins,
            )
        if isinstance(flat, OptionalType):
            inner = self.fresh_sym(
                f"{name}__val",
                flat.inner,
                alias_origins=alias_origins,
                origin_prefix=origin_prefix,
            )
            if inner is None:
                return None
            return SymVal(
                typ=flat,
                val=inner.val,
                length=inner.length,
                has_key=inner.has_key,
                is_none=z3.Bool(f"{name}__is_none"),
                tuple_elems=inner.tuple_elems,
                alias_origins=inner.alias_origins,
            )
        if isinstance(flat, ListType):
            esort = z3_sort_for_scalar(flat.elem)
            if esort is None:
                return None
            arr = z3.Array(f"{name}__arr", z3.IntSort(), esort)
            length = z3.Int(f"{name}__len")
            self.axioms.append(length >= 0)
            eff_origins = origins or (
                frozenset({origin_prefix}) if origin_prefix else frozenset()
            )
            return SymVal(
                typ=flat,
                val=arr,
                length=length,
                alias_origins=eff_origins,
            )
        if isinstance(flat, DictType):
            ksort = z3_sort_for_scalar(flat.key)
            vsort = z3_sort_for_scalar(flat.val)
            if ksort is None or vsort is None:
                return None
            has_key = z3.Array(f"{name}__has", ksort, z3.BoolSort())
            vals = z3.Array(f"{name}__val", ksort, vsort)
            length = z3.Int(f"{name}__len")
            self.axioms.append(length >= 0)
            k_ax = z3.Const(self.fresh_name("dk"), ksort)
            self.axioms.append(
                z3.ForAll([k_ax], z3.Implies(z3.Select(has_key, k_ax), length >= 1))
            )
            self.record_abstract_source(
                f"dict({name})",
                self.caller.location,
                "symbolic dict cardinality is over-approximated",
            )
            eff_origins = origins or (
                frozenset({origin_prefix}) if origin_prefix else frozenset()
            )
            return SymVal(
                typ=flat,
                val=vals,
                has_key=has_key,
                length=length,
                alias_origins=eff_origins,
            )
        if isinstance(flat, TupleType) and not flat.homogeneous:
            elems: list[SymVal] = []
            for i, et in enumerate(flat.elems):
                sub_prefix = f"{origin_prefix}[{i}]" if origin_prefix else None
                esv = self.fresh_sym(
                    f"{name}__t{i}",
                    et,
                    alias_origins=alias_origins if sub_prefix is None else None,
                    origin_prefix=sub_prefix,
                )
                if esv is None:
                    return None
                elems.append(esv)
            combined_origins: frozenset[str] = frozenset().union(
                *(e.alias_origins for e in elems)
            )
            return SymVal(
                typ=flat,
                val=None,
                length=z3.IntVal(len(elems)),
                tuple_elems=tuple(elems),
                alias_origins=combined_origins,
            )
        return None


def z3_sort_for_scalar(typ: StaticType) -> Any | None:
    z3 = require_z3()
    if isinstance(typ, IntType):
        return z3.IntSort()
    if isinstance(typ, BoolType):
        return z3.BoolSort()
    if isinstance(typ, FloatType):
        return fp64_sort()
    if isinstance(typ, StrType):
        return z3.StringSort()
    return None


def default_z3_scalar(typ: StaticType) -> Any | None:
    z3 = require_z3()
    if isinstance(typ, IntType):
        return z3.IntVal(0)
    if isinstance(typ, BoolType):
        return z3.BoolVal(False)
    if isinstance(typ, FloatType):
        return z3.FPVal(0.0, fp64_sort())
    if isinstance(typ, StrType):
        return z3.StringVal("")
    return None


def materialize_empty_list(sv: SymVal, elem_typ: StaticType) -> SymVal | None:
    """Promote an ``EmptyListType`` ``SymVal`` to a concrete ``ListType(elem_typ)``."""
    dval = default_z3_scalar(elem_typ)
    if dval is None:
        return None
    z3 = require_z3()
    return SymVal(
        typ=ListType(elem_typ),
        val=z3.K(z3.IntSort(), dval),
        length=z3.IntVal(0),
        alias_origins=sv.alias_origins,
    )


def materialize_empty_dict(
    sv: SymVal, key_typ: StaticType, val_typ: StaticType
) -> SymVal | None:
    """Promote an ``EmptyDictType`` ``SymVal`` to a concrete ``DictType(key_typ, val_typ)``."""
    ksort = z3_sort_for_scalar(key_typ)
    dval = default_z3_scalar(val_typ)
    if ksort is None or dval is None:
        return None
    z3 = require_z3()
    return SymVal(
        typ=DictType(key_typ, val_typ),
        val=z3.K(ksort, dval),
        has_key=z3.K(ksort, z3.BoolVal(False)),
        length=z3.IntVal(0),
        alias_origins=sv.alias_origins,
    )


def collect_symval_origins(sv: SymVal) -> frozenset[str]:
    """Return every heap/parameter alias origin reachable from ``sv``."""
    out = set(sv.alias_origins)
    for elem in sv.tuple_elems:
        out.update(collect_symval_origins(elem))
    return frozenset(out)


def is_mutable_container_type(typ: StaticType) -> bool:
    """Return True if ``typ`` is or contains a mutable container."""
    flat = flatten_optional_type(typ)
    if isinstance(flat, OptionalType):
        return is_mutable_container_type(flat.inner)
    if isinstance(flat, (ListType, DictType, EmptyListType, EmptyDictType)):
        return True
    if isinstance(flat, TupleType):
        return any(is_mutable_container_type(e) for e in flat.elems)
    return False


def container_kinds_in_type(typ: StaticType) -> frozenset[str]:
    """Return mutable runtime container classes (``"list"`` / ``"dict"``) inside ``typ``."""
    flat = flatten_optional_type(typ)
    if isinstance(flat, OptionalType):
        return container_kinds_in_type(flat.inner)
    if isinstance(flat, (ListType, EmptyListType)):
        return frozenset({"list"})
    if isinstance(flat, (DictType, EmptyDictType)):
        return frozenset({"dict"})
    if isinstance(flat, TupleType):
        out: set[str] = set()
        for e in flat.elems:
            out.update(container_kinds_in_type(e))
        return frozenset(out)
    return frozenset()


def _param_container_kinds_of_symval(sv: SymVal) -> frozenset[str]:
    out: set[str] = set()
    if any(o.startswith("param:") for o in sv.alias_origins):
        flat = flatten_optional_type(sv.typ)
        if isinstance(flat, OptionalType):
            flat = flat.inner
        if isinstance(flat, (ListType, EmptyListType)):
            out.add("list")
        elif isinstance(flat, (DictType, EmptyDictType)):
            out.add("dict")
    for elem in sv.tuple_elems:
        out.update(_param_container_kinds_of_symval(elem))
    return frozenset(out)


def check_mutation_aliasing(
    cname: str,
    cur: SymVal,
    env: Mapping[str, SymVal],
    loc: SourceLocation,
    ctx: EncodeContext,
) -> Hint | None:
    """Return an ``ALIASING_UNSUPPORTED`` hint if mutating ``cname`` may alias another container."""
    cur_origins = collect_symval_origins(cur)
    cur_param_kinds = _param_container_kinds_of_symval(cur)
    cur_param_origins = {o for o in cur_origins if o.startswith("param:")}

    for other_name, other_sv in sorted(env.items()):
        if other_name == cname:
            continue
        other_origins = collect_symval_origins(other_sv)
        if cur_origins and other_origins and (cur_origins & other_origins):
            return Hint(
                code=ReasonCode.ALIASING_UNSUPPORTED,
                message=(
                    f"Mutating `{cname}` may alias `{other_name}`; "
                    "shared container references are not tracked across mutations."
                ),
                location=loc,
                suggestion=f"Copy the container (`local = list({cname})`) before mutating.",
            )
        if cur_param_kinds:
            other_param_kinds = _param_container_kinds_of_symval(other_sv)
            if cur_param_kinds & other_param_kinds:
                return Hint(
                    code=ReasonCode.ALIASING_UNSUPPORTED,
                    message=(
                        f"Mutating `{cname}` may alias `{other_name}`; "
                        "disjointness is not guaranteed statically."
                    ),
                    location=loc,
                    suggestion=f"Copy the input container (`local = list({cname})`) before mutating.",
                )

    if cur_param_kinds and ctx.param_container_kinds:
        for pname, pkinds in sorted(ctx.param_container_kinds.items()):
            p_origin = f"param:{pname}"
            if p_origin in cur_param_origins and len(cur_param_origins) == 1:
                continue
            if pname == cname and p_origin in cur_param_origins:
                continue
            if cur_param_kinds & pkinds:
                return Hint(
                    code=ReasonCode.ALIASING_UNSUPPORTED,
                    message=(
                        f"Mutating `{cname}` may alias parameter `{pname}`; "
                        "disjointness is not guaranteed statically."
                    ),
                    location=loc,
                    suggestion=f"Copy the input container (`local = list({cname})`) before mutating.",
                )
    return None


def py_floordiv(a: Any, b: Any) -> Any:
    """Exact Python floor division ``a // b`` (rounding toward ``-inf``) for Z3 Ints."""
    z3 = require_z3()
    q = a / b
    r = a % b
    return z3.If(b > 0, q, z3.If(r == 0, q, q - 1))


def py_mod(a: Any, b: Any) -> Any:
    """Exact Python modulo ``a % b`` (sign of divisor ``b``) for Z3 Ints."""
    z3 = require_z3()
    r = a % b
    return z3.If(b > 0, r, z3.If(r == 0, z3.IntVal(0), r + b))


def int_to_fp64(x: Any) -> Any:
    """Convert a Z3 ``Int`` to IEEE-754 binary64 ``FP`` via exact real rounding (RNE)."""
    z3 = require_z3()
    return z3.fpToFP(z3.RNE(), z3.ToReal(x), fp64_sort())


def int_div_to_fp64(a: Any, b: Any) -> Any:
    """Single-rounded IEEE-754 binary64 true division ``a / b`` for Python ints (``b != 0``)."""
    z3 = require_z3()
    sort = fp64_sort()
    raw = z3.fpToFP(z3.RNE(), z3.ToReal(a) / z3.ToReal(b), sort)
    neg_sign = z3.Or(
        z3.And(a == 0, b < 0),
        z3.And(a > 0, b < 0),
        z3.And(a < 0, b > 0),
    )
    return z3.If(z3.And(z3.fpIsZero(raw), neg_sign), z3.fpMinusZero(sort), raw)


def truthy_bool(sv: SymVal) -> Any | None:
    """Convert a symbolic value to its Python truthiness Z3 ``Bool``."""
    z3 = require_z3()
    typ = flatten_optional_type(sv.typ)
    if isinstance(typ, BoolType):
        return sv.val
    if isinstance(typ, IntType):
        return sv.val != 0
    if isinstance(typ, FloatType):
        return z3.Not(z3.fpIsZero(sv.val))
    if isinstance(typ, NoneType):
        return z3.BoolVal(False)
    if isinstance(typ, (EmptyListType, EmptyDictType)):
        return z3.BoolVal(False)
    if isinstance(typ, OptionalType):
        inner = SymVal(
            typ=typ.inner,
            val=sv.val,
            length=sv.length,
            has_key=sv.has_key,
            tuple_elems=sv.tuple_elems,
            alias_origins=sv.alias_origins,
        )
        ib = truthy_bool(inner)
        if ib is None:
            return None
        return z3.And(z3.Not(sv.is_none), ib)
    if isinstance(typ, (ListType, DictType, StrType, TupleType)) and sv.length is not None:
        return sv.length > 0
    return None


def _bool_to_int_sym(sv: SymVal) -> SymVal:
    """Coerce a ``BoolType`` ``SymVal`` to its Python integer equivalent (0 or 1)."""
    z3 = require_z3()
    return SymVal(typ=INT_T, val=z3.If(sv.val, z3.IntVal(1), z3.IntVal(0)))


def as_fp(
    sv: SymVal,
    ctx: EncodeContext,
    path_cond: Any,
    node: ast.AST,
    branch_path: tuple[str, ...],
    record_checks: bool,
    env: Mapping[str, SymVal] | None = None,
) -> Any | None:
    """Convert ``IntType``, ``BoolType``, or ``FloatType`` ``SymVal`` to IEEE-754 binary64, recording overflow."""
    z3 = require_z3()
    if isinstance(sv.typ, FloatType):
        return sv.val
    if isinstance(sv.typ, BoolType):
        return z3.If(sv.val, z3.FPVal(1.0, fp64_sort()), z3.FPVal(0.0, fp64_sort()))
    if isinstance(sv.typ, IntType):
        if record_checks:
            overflow_cond = z3.Or(
                sv.val >= FLOAT_OVERFLOW_INT, sv.val <= -FLOAT_OVERFLOW_INT
            )
            ctx.record_obligation(
                exc_type="OverflowError",
                reason_code=ReasonCode.OVERFLOW_ERROR,
                path_cond=path_cond,
                trigger_cond=overflow_cond,
                location=SourceLocation.from_node(ctx.filename, node),
                message=f"int-to-float conversion overflows IEEE-754 double in `{ast.unparse(node)}`",
                branch_path=branch_path,
                env=env,
            )
        return int_to_fp64(sv.val)
    return None


def compare_int_fp(op: ast.cmpop, int_val: Any, fp_val: Any, *, int_on_left: bool) -> Any | None:
    """Exact comparison between an unbounded Python ``int`` and an IEEE-754 binary64 ``float``.

    Never raises ``OverflowError`` and avoids lossy ``int -> float`` rounding.
    """
    z3 = require_z3()
    eff_op = op
    if not int_on_left:
        if isinstance(op, ast.Lt):
            eff_op = ast.Gt()
        elif isinstance(op, ast.LtE):
            eff_op = ast.GtE()
        elif isinstance(op, ast.Gt):
            eff_op = ast.Lt()
        elif isinstance(op, ast.GtE):
            eff_op = ast.LtE()

    is_nan = z3.fpIsNaN(fp_val)
    is_inf = z3.fpIsInf(fp_val)
    is_neg = z3.fpIsNegative(fp_val)
    is_pos_inf = z3.And(is_inf, z3.Not(is_neg))
    is_neg_inf = z3.And(is_inf, is_neg)
    is_fin = z3.And(z3.Not(is_nan), z3.Not(is_inf))
    ir = z3.ToReal(int_val)
    fr = z3.fpToReal(fp_val)

    if isinstance(eff_op, ast.Eq):
        return z3.And(is_fin, ir == fr)
    if isinstance(eff_op, ast.NotEq):
        return z3.Or(z3.Not(is_fin), ir != fr)
    if isinstance(eff_op, ast.Lt):
        return z3.Or(is_pos_inf, z3.And(is_fin, ir < fr))
    if isinstance(eff_op, ast.LtE):
        return z3.Or(is_pos_inf, z3.And(is_fin, ir <= fr))
    if isinstance(eff_op, ast.Gt):
        return z3.Or(is_neg_inf, z3.And(is_fin, ir > fr))
    if isinstance(eff_op, ast.GtE):
        return z3.Or(is_neg_inf, z3.And(is_fin, ir >= fr))
    return None


def encode_expr(
    node: ast.expr,
    env: dict[str, SymVal],
    ctx: EncodeContext,
    path_cond: Any,
    *,
    branch_path: tuple[str, ...] = (),
    record_checks: bool = True,
    inline_fn_cb: Any = None,
) -> SymVal | None:
    """Symbolically encode Python AST expression ``node`` under ``path_cond``.

    Invariant: whenever ``None`` is returned, either ``ctx.unsupported`` received
    a diagnostic entry or (when ``record_checks`` is True) a deterministic fatal
    ``SafetyObligation`` was appended to ``ctx.obligations``.
    """
    before_unsup = len(ctx.unsupported)
    before_obs = len(ctx.obligations)
    res = _encode_expr_impl(
        node,
        env,
        ctx,
        path_cond,
        branch_path=branch_path,
        record_checks=record_checks,
        inline_fn_cb=inline_fn_cb,
    )
    if res is None:
        has_new_unsup = len(ctx.unsupported) > before_unsup
        has_fatal_exc = record_checks and any(
            is_fatal_obligation(ob) for ob in ctx.obligations[before_obs:]
        )
        if not has_new_unsup and not has_fatal_exc:
            ctx.add_unsupported(
                ReasonCode.UNSUPPORTED_CONSTRUCT,
                f"Expression `{ast.unparse(node)}` could not be encoded into SMT.",
                node,
                "Restrict expressions to typed primitives, lists, dicts, fixed tuples, and annotated helpers.",
            )
    return res


def _encode_expr_impl(
    node: ast.expr,
    env: dict[str, SymVal],
    ctx: EncodeContext,
    path_cond: Any,
    *,
    branch_path: tuple[str, ...],
    record_checks: bool,
    inline_fn_cb: Any,
) -> SymVal | None:
    z3 = require_z3()
    loc = SourceLocation.from_node(ctx.filename, node)

    if isinstance(node, ast.Constant):
        v = node.value
        if v is None:
            return SymVal(typ=NONE_T, val=None, is_none=z3.BoolVal(True))
        if isinstance(v, bool):
            return SymVal(typ=BOOL_T, val=z3.BoolVal(v))
        if isinstance(v, int):
            return SymVal(typ=INT_T, val=z3.IntVal(v))
        if isinstance(v, float):
            fp = fp_val_from_python(v)
            if record_checks:
                ctx.float_obligations.append(
                    FloatObligation(
                        path_cond=path_cond,
                        fp_val=fp,
                        location=loc,
                        expr_text=ast.unparse(node),
                        branch_path=branch_path,
                        from_inductive_loop=ctx.from_inductive_loop,
                    )
                )
            return SymVal(typ=FLOAT_T, val=fp)
        if isinstance(v, str):
            s = z3.StringVal(v)
            return SymVal(typ=STR_T, val=s, length=z3.IntVal(len(v)))
        ctx.add_unsupported(
            ReasonCode.UNSUPPORTED_CONSTRUCT,
            f"Unsupported literal `{v!r}` in SMT encoding.",
            node,
            "Restrict SMT-verified expressions to int, float, bool, str, None, list, tuple, or dict.",
        )
        return None

    if isinstance(node, ast.Name):
        if node.id in env:
            sv = env[node.id]
            flat_t = flatten_optional_type(sv.typ)
            inner_t = flat_t.inner if isinstance(flat_t, OptionalType) else flat_t
            if sv.val is None and not isinstance(
                inner_t,
                (NoneType, TupleType, EmptyListType, EmptyDictType),
            ):
                ctx.add_unsupported(
                    ReasonCode.UNSUPPORTED_CONSTRUCT,
                    f"Variable `{node.id}` holds an opaque non-symbolic value.",
                    node,
                    f"Avoid reading opaque value `{node.id}` inside SMT-verified expressions.",
                )
                return None
            return sv
        if node.id not in ctx.active_const_names:
            const_val = _lookup_module_constant(node.id, ctx.module)
            if const_val is not None:
                prev_consts = ctx.active_const_names
                prev_se = ctx.allow_side_effects
                ctx.active_const_names = prev_consts | {node.id}
                ctx.allow_side_effects = False
                try:
                    return encode_expr(
                        const_val,
                        {},
                        ctx,
                        path_cond,
                        branch_path=branch_path,
                        record_checks=record_checks,
                    )
                finally:
                    ctx.active_const_names = prev_consts
                    ctx.allow_side_effects = prev_se
        ctx.add_unsupported(
            ReasonCode.UNSUPPORTED_CONSTRUCT,
            f"Unbound or non-symbolic variable `{node.id}` in SMT expression.",
            node,
            f"Ensure `{node.id}` is a typed parameter or local variable.",
        )
        return None

    if isinstance(node, ast.UnaryOp):
        op_sv = encode_expr(
            node.operand,
            env,
            ctx,
            path_cond,
            branch_path=branch_path,
            record_checks=record_checks,
            inline_fn_cb=inline_fn_cb,
        )
        if op_sv is None:
            return None
        if isinstance(node.op, ast.Not):
            b = truthy_bool(op_sv)
            if b is None:
                ctx.add_unsupported(
                    ReasonCode.UNSUPPORTED_CONSTRUCT,
                    f"Cannot encode truthiness of `{ast.unparse(node.operand)}`.",
                    node,
                    "Use an explicit boolean comparison.",
                )
                return None
            return SymVal(typ=BOOL_T, val=z3.Not(b))
        op_path = path_cond
        if isinstance(op_sv.typ, NoneType):
            if record_checks:
                ctx.record_obligation(
                    exc_type="TypeError",
                    reason_code=ReasonCode.NONE_DEREFERENCE,
                    path_cond=op_path,
                    trigger_cond=z3.BoolVal(True),
                    location=loc,
                    message=f"TypeError: bad operand type for unary `{ast.unparse(node)}` (None)",
                    branch_path=branch_path,
                    env=env,
                )
            return None
        if isinstance(op_sv.typ, OptionalType):
            if record_checks:
                ctx.record_obligation(
                    exc_type="TypeError",
                    reason_code=ReasonCode.NONE_DEREFERENCE,
                    path_cond=op_path,
                    trigger_cond=op_sv.is_none,
                    location=loc,
                    message=f"operand `{ast.unparse(node.operand)}` may be None in `{ast.unparse(node)}`",
                    branch_path=branch_path,
                    env=env,
                )
            op_path = conjoin(op_path, z3.Not(op_sv.is_none))
            op_sv = unwrap_opt(op_sv)
        if isinstance(node.op, ast.UAdd):
            if isinstance(op_sv.typ, IntType):
                return op_sv
            if isinstance(op_sv.typ, BoolType):
                return _bool_to_int_sym(op_sv)
            if isinstance(op_sv.typ, FloatType):
                if record_checks:
                    ctx.float_obligations.append(
                        FloatObligation(
                            op_path,
                            op_sv.val,
                            loc,
                            ast.unparse(node),
                            branch_path,
                            ctx.from_inductive_loop,
                        )
                    )
                return op_sv
        if isinstance(node.op, ast.USub):
            if isinstance(op_sv.typ, IntType):
                return SymVal(typ=INT_T, val=-op_sv.val)
            if isinstance(op_sv.typ, BoolType):
                return SymVal(typ=INT_T, val=-_bool_to_int_sym(op_sv).val)
            if isinstance(op_sv.typ, FloatType):
                res = z3.fpNeg(op_sv.val)
                if record_checks:
                    ctx.float_obligations.append(
                        FloatObligation(
                            op_path,
                            res,
                            loc,
                            ast.unparse(node),
                            branch_path,
                            ctx.from_inductive_loop,
                        )
                    )
                return SymVal(typ=FLOAT_T, val=res)
        if isinstance(node.op, ast.Invert):
            if isinstance(op_sv.typ, IntType):
                return SymVal(typ=INT_T, val=-(op_sv.val + 1))
            if isinstance(op_sv.typ, BoolType):
                return SymVal(typ=INT_T, val=-_bool_to_int_sym(op_sv).val - 1)
        if isinstance(op_sv.typ, (StrType, ListType, DictType, TupleType, EmptyListType, EmptyDictType)):
            if record_checks:
                ctx.record_obligation(
                    exc_type="TypeError",
                    reason_code=ReasonCode.UNHANDLED_RAISE,
                    path_cond=op_path,
                    trigger_cond=z3.BoolVal(True),
                    location=loc,
                    message=f"TypeError: bad operand type for `{ast.unparse(node)}`",
                    branch_path=branch_path,
                    env=env,
                )
            return None
        ctx.add_unsupported(
            ReasonCode.UNSUPPORTED_CONSTRUCT,
            f"Unsupported unary operator `{ast.unparse(node)}`.",
            node,
            "Simplify the unary operation.",
        )
        return None

    if isinstance(node, ast.BoolOp):
        return _encode_boolop(
            node, env, ctx, path_cond, branch_path, record_checks, inline_fn_cb
        )

    if isinstance(node, ast.IfExp):
        return _encode_ifexp(
            node, env, ctx, path_cond, branch_path, record_checks, inline_fn_cb
        )

    if isinstance(node, ast.BinOp):
        return _encode_binop(
            node, env, ctx, path_cond, branch_path, record_checks, inline_fn_cb
        )

    if isinstance(node, ast.Compare):
        return _encode_compare(
            node, env, ctx, path_cond, branch_path, record_checks, inline_fn_cb
        )

    if isinstance(node, ast.Subscript):
        return _encode_subscript(
            node, env, ctx, path_cond, branch_path, record_checks, inline_fn_cb
        )

    if isinstance(node, ast.Attribute):
        recv = encode_expr(
            node.value,
            env,
            ctx,
            path_cond,
            branch_path=branch_path,
            record_checks=record_checks,
            inline_fn_cb=inline_fn_cb,
        )
        if recv is None:
            return None
        if isinstance(recv.typ, NoneType):
            if record_checks:
                ctx.record_obligation(
                    exc_type="AttributeError",
                    reason_code=ReasonCode.NONE_DEREFERENCE,
                    path_cond=path_cond,
                    trigger_cond=z3.BoolVal(True),
                    location=loc,
                    message=f"AttributeError: NoneType has no attribute `{node.attr}`",
                    branch_path=branch_path,
                    env=env,
                )
            return None
        if isinstance(recv.typ, OptionalType):
            if record_checks:
                ctx.record_obligation(
                    exc_type="AttributeError",
                    reason_code=ReasonCode.NONE_DEREFERENCE,
                    path_cond=path_cond,
                    trigger_cond=recv.is_none,
                    location=loc,
                    message=f"possible None dereference on `{ast.unparse(node)}`",
                    branch_path=branch_path,
                    env=env,
                )
            ctx.add_unsupported(
                ReasonCode.UNSUPPORTED_CONSTRUCT,
                f"Attribute access `{ast.unparse(node)}` on non-None value is not symbolically modeled.",
                node,
                "Pass primitive fields as typed arguments for SMT proofs.",
            )
            return None
        ctx.add_unsupported(
            ReasonCode.UNSUPPORTED_CONSTRUCT,
            f"Attribute access `{ast.unparse(node)}` is not symbolically modeled.",
            node,
            "Pass primitive fields as typed arguments for SMT proofs.",
        )
        return None

    if isinstance(node, ast.List):
        cur_path = path_cond
        elems_sv: list[SymVal] = []
        for e in node.elts:
            if isinstance(e, ast.Starred):
                ctx.add_unsupported(
                    ReasonCode.UNSUPPORTED_CONSTRUCT,
                    f"Starred element unpacking in `{ast.unparse(node)}` is unsupported.",
                    e,
                    "Construct lists without `*` unpacking.",
                )
                return None
            before = len(ctx.obligations)
            esv = encode_expr(
                e,
                env,
                ctx,
                cur_path,
                branch_path=branch_path,
                record_checks=record_checks,
                inline_fn_cb=inline_fn_cb,
            )
            if esv is None:
                return None
            cur_path = gate_path_after_obligations(cur_path, ctx.obligations[before:])
            elems_sv.append(esv)
        origin = ctx.fresh_alloc_origin("list")
        if not elems_sv:
            return SymVal(typ=EMPTY_LIST_T, val=None, length=z3.IntVal(0), alias_origins=origin)
        etyp = elems_sv[0].typ
        esort = z3_sort_for_scalar(etyp)
        if esort is None or any(e.typ != etyp for e in elems_sv):
            ctx.add_unsupported(
                ReasonCode.UNSUPPORTED_CONSTRUCT,
                f"Heterogeneous or nested list literal `{ast.unparse(node)}`.",
                node,
                "Use homogeneous scalar lists for SMT encoding.",
            )
            return None
        arr = z3.Array(ctx.fresh_name("list"), z3.IntSort(), esort)
        for i, esv in enumerate(elems_sv):
            arr = z3.Store(arr, z3.IntVal(i), esv.val)
        return SymVal(
            typ=ListType(etyp),
            val=arr,
            length=z3.IntVal(len(elems_sv)),
            alias_origins=origin,
        )

    if isinstance(node, ast.Tuple):
        cur_path = path_cond
        t_elems: list[SymVal] = []
        for e in node.elts:
            if isinstance(e, ast.Starred):
                ctx.add_unsupported(
                    ReasonCode.UNSUPPORTED_CONSTRUCT,
                    f"Starred element unpacking in `{ast.unparse(node)}` is unsupported.",
                    e,
                    "Construct tuples without `*` unpacking.",
                )
                return None
            before = len(ctx.obligations)
            esv = encode_expr(
                e,
                env,
                ctx,
                cur_path,
                branch_path=branch_path,
                record_checks=record_checks,
                inline_fn_cb=inline_fn_cb,
            )
            if esv is None:
                return None
            cur_path = gate_path_after_obligations(cur_path, ctx.obligations[before:])
            t_elems.append(esv)
        origins: frozenset[str] = frozenset().union(*(e.alias_origins for e in t_elems))
        return SymVal(
            typ=TupleType(elems=tuple(e.typ for e in t_elems)),
            val=None,
            length=z3.IntVal(len(t_elems)),
            tuple_elems=tuple(t_elems),
            alias_origins=origins,
        )

    if isinstance(node, ast.Dict):
        origin = ctx.fresh_alloc_origin("dict")
        if not node.keys:
            return SymVal(
                typ=EMPTY_DICT_T,
                val=None,
                has_key=None,
                length=z3.IntVal(0),
                alias_origins=origin,
            )
        cur_path = path_cond
        k_svs: list[SymVal] = []
        v_svs: list[SymVal] = []
        k_nodes: list[ast.expr] = []
        for k, v in zip(node.keys, node.values):
            if k is None:
                ctx.add_unsupported(
                    ReasonCode.UNSUPPORTED_CONSTRUCT,
                    "Dict unpacking `{**d}` is unsupported.",
                    node,
                    "Build the dictionary explicitly without `**`.",
                )
                return None
            before_k = len(ctx.obligations)
            ksv = encode_expr(
                k,
                env,
                ctx,
                cur_path,
                branch_path=branch_path,
                record_checks=record_checks,
                inline_fn_cb=inline_fn_cb,
            )
            if ksv is None:
                return None
            cur_path = gate_path_after_obligations(cur_path, ctx.obligations[before_k:])
            before_v = len(ctx.obligations)
            vsv = encode_expr(
                v,
                env,
                ctx,
                cur_path,
                branch_path=branch_path,
                record_checks=record_checks,
                inline_fn_cb=inline_fn_cb,
            )
            if vsv is None:
                return None
            cur_path = gate_path_after_obligations(cur_path, ctx.obligations[before_v:])
            k_svs.append(ksv)
            v_svs.append(vsv)
            k_nodes.append(k)
        ktyp = k_svs[0].typ
        vtyp = v_svs[0].typ
        ksort = z3_sort_for_scalar(ktyp)
        vsort = z3_sort_for_scalar(vtyp)
        if (
            ksort is None
            or vsort is None
            or any(k.typ != ktyp for k in k_svs)
            or any(v.typ != vtyp for v in v_svs)
        ):
            ctx.add_unsupported(
                ReasonCode.UNSUPPORTED_CONSTRUCT,
                f"Heterogeneous or nested dict literal `{ast.unparse(node)}`.",
                node,
                "Use homogeneous scalar keys and values for SMT encoding.",
            )
            return None
        if isinstance(ktyp, FloatType):
            for kn in k_nodes:
                if not is_known_non_nan_fp(kn):
                    ctx.add_unsupported(
                        ReasonCode.UNSUPPORTED_CONSTRUCT,
                        f"Float dict key `{ast.unparse(kn)}` may be NaN; identity-based NaN hashing is unsupported.",
                        kn,
                        "Use int, str, bool, or constant non-NaN float dict keys.",
                    )
                    return None
        has_k = z3.K(ksort, z3.BoolVal(False))
        vals = z3.Array(ctx.fresh_name("dict"), ksort, vsort)
        length = z3.IntVal(0)
        for ksv, vsv in zip(k_svs, v_svs):
            ck = canon_dict_key(ktyp, ksv.val)
            length = z3.If(z3.Select(has_k, ck), length, length + 1)
            has_k = z3.Store(has_k, ck, z3.BoolVal(True))
            vals = z3.Store(vals, ck, vsv.val)
        return SymVal(
            typ=DictType(ktyp, vtyp),
            val=vals,
            has_key=has_k,
            length=length,
            alias_origins=origin,
        )

    if isinstance(node, ast.Call):
        from guarantees.analyzer.backends._smt_calls import encode_call

        return encode_call(
            node, env, ctx, path_cond, branch_path, record_checks, inline_fn_cb
        )

    ctx.add_unsupported(
        ReasonCode.UNSUPPORTED_CONSTRUCT,
        f"Expression `{ast.unparse(node)}` is outside the SMT-verifiable fragment.",
        node,
        "Rewrite using arithmetic, comparisons, conditionals, or annotated helper calls.",
    )
    return None


def _encode_boolop(
    node: ast.BoolOp,
    env: dict[str, SymVal],
    ctx: EncodeContext,
    path_cond: Any,
    branch_path: tuple[str, ...],
    record_checks: bool,
    inline_fn_cb: Any,
) -> SymVal | None:
    """Encode short-circuit ``and``/``or`` preserving Python operand return values and types."""
    z3 = require_z3()
    is_and = isinstance(node.op, ast.And)
    sub_path = path_cond
    svs: list[SymVal] = []
    bvs: list[Any] = []
    prev_se = ctx.allow_side_effects
    try:
        for idx, sub in enumerate(node.values):
            if idx > 0:
                ctx.allow_side_effects = False
            before = len(ctx.obligations)
            sv = encode_expr(
                sub,
                env,
                ctx,
                sub_path,
                branch_path=branch_path,
                record_checks=record_checks,
                inline_fn_cb=inline_fn_cb,
            )
            if sv is None:
                return None
            sub_path = gate_path_after_obligations(sub_path, ctx.obligations[before:])
            bv = truthy_bool(sv)
            if bv is None:
                ctx.add_unsupported(
                    ReasonCode.UNSUPPORTED_CONSTRUCT,
                    f"Cannot encode truthiness of `{ast.unparse(sub)}`.",
                    sub,
                    "Use an explicit boolean comparison.",
                )
                return None
            svs.append(sv)
            bvs.append(bv)
            if idx < len(node.values) - 1:
                sub_path = conjoin(sub_path, bv if is_and else z3.Not(bv))
    finally:
        ctx.allow_side_effects = prev_se

    if all(isinstance(s.typ, BoolType) for s in svs):
        combined = z3.And(*bvs) if is_and else z3.Or(*bvs)
        return SymVal(typ=BOOL_T, val=combined)

    acc = svs[-1]
    for idx in range(len(svs) - 2, -1, -1):
        cur_sv = svs[idx]
        cur_bv = bvs[idx]
        if not is_and and isinstance(cur_sv.typ, NoneType):
            # `None or acc` always evaluates to `acc`.
            continue
        if is_and and isinstance(cur_sv.typ, NoneType):
            # `None and acc` always short-circuits to `None`.
            acc = cur_sv
            continue
        if not is_and and isinstance(cur_sv.typ, OptionalType):
            # A truthy `Optional[T]` arm of `or` is strictly non-None.
            cur_branch_sv = unwrap_opt(cur_sv)
        else:
            cur_branch_sv = cur_sv
        take_cur = z3.Not(cur_bv) if is_and else cur_bv
        merged = merge_symvals(take_cur, cur_branch_sv, acc)
        if merged is None:
            ctx.add_unsupported(
                ReasonCode.UNSUPPORTED_CONSTRUCT,
                f"Operands of `{ast.unparse(node)}` have incompatible static types.",
                node,
                "Use matching operand types or an explicit boolean comparison.",
            )
            return None
        acc = merged
    return acc


def _encode_ifexp(
    node: ast.IfExp,
    env: dict[str, SymVal],
    ctx: EncodeContext,
    path_cond: Any,
    branch_path: tuple[str, ...],
    record_checks: bool,
    inline_fn_cb: Any,
) -> SymVal | None:
    z3 = require_z3()
    before_t = len(ctx.obligations)
    test_sv = encode_expr(
        node.test,
        env,
        ctx,
        path_cond,
        branch_path=branch_path,
        record_checks=record_checks,
        inline_fn_cb=inline_fn_cb,
    )
    if test_sv is None:
        return None
    post_test = gate_path_after_obligations(path_cond, ctx.obligations[before_t:])
    tb = truthy_bool(test_sv)
    if tb is None:
        ctx.add_unsupported(
            ReasonCode.UNSUPPORTED_CONSTRUCT,
            f"Cannot encode truthiness of `{ast.unparse(node.test)}`.",
            node.test,
            "Use an explicit boolean comparison in the conditional test.",
        )
        return None

    prev_se = ctx.allow_side_effects
    ctx.allow_side_effects = False
    try:
        before_b_unsup = len(ctx.unsupported)
        before_b_obs = len(ctx.obligations)
        body_sv = encode_expr(
            node.body,
            dict(env),
            ctx,
            conjoin(post_test, tb),
            branch_path=(*branch_path, f"({ast.unparse(node.test)})[T]"),
            record_checks=record_checks,
            inline_fn_cb=inline_fn_cb,
        )
        body_fatal = (
            body_sv is None
            and record_checks
            and len(ctx.unsupported) == before_b_unsup
            and any(is_fatal_obligation(o) for o in ctx.obligations[before_b_obs:])
        )

        before_e_unsup = len(ctx.unsupported)
        before_e_obs = len(ctx.obligations)
        else_sv = encode_expr(
            node.orelse,
            dict(env),
            ctx,
            conjoin(post_test, z3.Not(tb)),
            branch_path=(*branch_path, f"({ast.unparse(node.test)})[F]"),
            record_checks=record_checks,
            inline_fn_cb=inline_fn_cb,
        )
        else_fatal = (
            else_sv is None
            and record_checks
            and len(ctx.unsupported) == before_e_unsup
            and any(is_fatal_obligation(o) for o in ctx.obligations[before_e_obs:])
        )
    finally:
        ctx.allow_side_effects = prev_se

    if body_sv is None and else_sv is not None and body_fatal:
        return else_sv
    if else_sv is None and body_sv is not None and else_fatal:
        return body_sv
    if body_sv is None or else_sv is None:
        return None
    merged = merge_symvals(tb, body_sv, else_sv)
    if merged is None:
        ctx.add_unsupported(
            ReasonCode.UNSUPPORTED_CONSTRUCT,
            f"Ternary branches have incompatible types in `{ast.unparse(node)}`.",
            node,
            "Ensure both branches of `a if cond else b` share a static type.",
        )
    return merged


def _encode_binop(
    node: ast.BinOp,
    env: dict[str, SymVal],
    ctx: EncodeContext,
    path_cond: Any,
    branch_path: tuple[str, ...],
    record_checks: bool,
    inline_fn_cb: Any,
) -> SymVal | None:
    before_l = len(ctx.obligations)
    lsv = encode_expr(
        node.left,
        env,
        ctx,
        path_cond,
        branch_path=branch_path,
        record_checks=record_checks,
        inline_fn_cb=inline_fn_cb,
    )
    if lsv is None:
        return None
    after_l_path = gate_path_after_obligations(path_cond, ctx.obligations[before_l:])
    before_r = len(ctx.obligations)
    rsv = encode_expr(
        node.right,
        env,
        ctx,
        after_l_path,
        branch_path=branch_path,
        record_checks=record_checks,
        inline_fn_cb=inline_fn_cb,
    )
    if rsv is None:
        return None
    op_path = gate_path_after_obligations(after_l_path, ctx.obligations[before_r:])
    return encode_binop_vals(
        node.op,
        lsv,
        rsv,
        node,
        node.left,
        node.right,
        env,
        ctx,
        op_path,
        branch_path,
        record_checks,
    )


def encode_binop_vals(
    op: ast.operator,
    lsv: SymVal,
    rsv: SymVal,
    node: ast.AST,
    left_node: ast.expr,
    right_node: ast.expr,
    env: Mapping[str, SymVal],
    ctx: EncodeContext,
    path_cond: Any,
    branch_path: tuple[str, ...],
    record_checks: bool,
) -> SymVal | None:
    """Encode a binary operator given already-evaluated ``lsv`` and ``rsv``."""
    z3 = require_z3()
    loc = SourceLocation.from_node(ctx.filename, node)
    op_path = path_cond

    for side, side_node in ((lsv, left_node), (rsv, right_node)):
        styp = flatten_optional_type(side.typ)
        if isinstance(styp, NoneType):
            if record_checks:
                ctx.record_obligation(
                    exc_type="TypeError",
                    reason_code=ReasonCode.NONE_DEREFERENCE,
                    path_cond=op_path,
                    trigger_cond=z3.BoolVal(True),
                    location=loc,
                    message=f"operand `{ast.unparse(side_node)}` is None in `{ast.unparse(node)}`",
                    branch_path=branch_path,
                    env=env,
                )
            return None
        if isinstance(styp, OptionalType):
            if record_checks:
                ctx.record_obligation(
                    exc_type="TypeError",
                    reason_code=ReasonCode.NONE_DEREFERENCE,
                    path_cond=op_path,
                    trigger_cond=side.is_none,
                    location=loc,
                    message=f"operand `{ast.unparse(side_node)}` may be None in `{ast.unparse(node)}`",
                    branch_path=branch_path,
                    env=env,
                )
            op_path = conjoin(op_path, z3.Not(side.is_none))

    l_unw = unwrap_opt(lsv)
    r_unw = unwrap_opt(rsv)

    # String concatenation
    if isinstance(op, ast.Add) and isinstance(l_unw.typ, StrType) and isinstance(r_unw.typ, StrType):
        cat = z3.Concat(l_unw.val, r_unw.val)
        return SymVal(typ=STR_T, val=cat, length=z3.Length(cat))

    # Python `bool` is a subclass of `int` in arithmetic operations (False == 0, True == 1).
    if (
        isinstance(
            op,
            (
                ast.Add,
                ast.Sub,
                ast.Mult,
                ast.FloorDiv,
                ast.Mod,
                ast.Pow,
                ast.Div,
                ast.LShift,
                ast.RShift,
            ),
        )
        and isinstance(l_unw.typ, (IntType, BoolType))
        and isinstance(r_unw.typ, (IntType, BoolType))
        and (isinstance(l_unw.typ, BoolType) or isinstance(r_unw.typ, BoolType))
    ):
        r_bool_val = r_unw.val if isinstance(r_unw.typ, BoolType) else None
        if isinstance(l_unw.typ, BoolType):
            l_unw = _bool_to_int_sym(l_unw)
        if isinstance(r_unw.typ, BoolType):
            r_unw = _bool_to_int_sym(r_unw)
        if isinstance(op, ast.Pow) and r_bool_val is not None:
            return SymVal(typ=INT_T, val=z3.If(r_bool_val, l_unw.val, z3.IntVal(1)))
        if isinstance(op, ast.LShift) and r_bool_val is not None:
            return SymVal(typ=INT_T, val=z3.If(r_bool_val, l_unw.val * 2, l_unw.val))
        if isinstance(op, ast.RShift) and r_bool_val is not None:
            return SymVal(
                typ=INT_T,
                val=z3.If(r_bool_val, py_floordiv(l_unw.val, z3.IntVal(2)), l_unw.val),
            )

    # Exact single-rounded Python `int / int` in RealSort (avoids double rounding and
    # avoids spurious overflow on `10**400 / 10**400`).
    if isinstance(op, ast.Div) and isinstance(l_unw.typ, IntType) and isinstance(r_unw.typ, IntType):
        a, b = l_unw.val, r_unw.val
        nz = b != 0
        abs_a = z3.If(a < 0, -a, a)
        abs_b = z3.If(b < 0, -b, b)
        ovf = abs_a >= FLOAT_OVERFLOW_INT * abs_b
        if record_checks:
            ctx.record_obligation(
                exc_type="ZeroDivisionError",
                reason_code=ReasonCode.DIVISION_BY_ZERO,
                path_cond=op_path,
                trigger_cond=(b == 0),
                location=loc,
                message=f"ZeroDivisionError on line {loc.line}",
                branch_path=branch_path,
                env=env,
            )
            nz_path = conjoin(op_path, nz)
            ctx.record_obligation(
                exc_type="OverflowError",
                reason_code=ReasonCode.OVERFLOW_ERROR,
                path_cond=nz_path,
                trigger_cond=ovf,
                location=loc,
                message=f"integer division result too large for float on line {loc.line}",
                branch_path=branch_path,
                env=env,
            )
        res = int_div_to_fp64(a, b)
        if record_checks:
            ctx.float_obligations.append(
                FloatObligation(
                    conjoin(conjoin(op_path, nz), z3.Not(ovf)),
                    res,
                    loc,
                    ast.unparse(node),
                    branch_path,
                    ctx.from_inductive_loop,
                )
            )
        return SymVal(typ=FLOAT_T, val=res)

    # Float arithmetic (IEEE-754 binary64)
    if (
        isinstance(l_unw.typ, FloatType)
        or isinstance(r_unw.typ, FloatType)
        or isinstance(op, ast.Div)
    ):
        before_lf = len(ctx.obligations)
        lf = as_fp(l_unw, ctx, op_path, left_node, branch_path, record_checks, env=env)
        fp_path = gate_path_after_obligations(op_path, ctx.obligations[before_lf:])
        before_rf = len(ctx.obligations)
        rf = as_fp(r_unw, ctx, fp_path, right_node, branch_path, record_checks, env=env)
        fp_path = gate_path_after_obligations(fp_path, ctx.obligations[before_rf:])
        if lf is None or rf is None:
            if _are_known_incompatible_binop_types(op, l_unw.typ, r_unw.typ) and record_checks:
                ctx.record_obligation(
                    exc_type="TypeError",
                    reason_code=ReasonCode.UNHANDLED_RAISE,
                    path_cond=op_path,
                    trigger_cond=z3.BoolVal(True),
                    location=loc,
                    message=f"TypeError: unsupported operand types for `{ast.unparse(node)}`",
                    branch_path=branch_path,
                    env=env,
                )
                return None
            ctx.add_unsupported(
                ReasonCode.UNSUPPORTED_CONSTRUCT,
                f"Unsupported float op `{ast.unparse(node)}`.",
                node,
                "Use numeric operands.",
            )
            return None
        rm = z3.RNE()
        if isinstance(op, ast.Add):
            res = z3.fpAdd(rm, lf, rf)
        elif isinstance(op, ast.Sub):
            res = z3.fpSub(rm, lf, rf)
        elif isinstance(op, ast.Mult):
            res = z3.fpMul(rm, lf, rf)
        elif isinstance(op, ast.Div):
            div_zero = (r_unw.val == 0) if isinstance(r_unw.typ, IntType) else z3.fpIsZero(rf)
            if record_checks:
                ctx.record_obligation(
                    exc_type="ZeroDivisionError",
                    reason_code=ReasonCode.DIVISION_BY_ZERO,
                    path_cond=fp_path,
                    trigger_cond=div_zero,
                    location=loc,
                    message=f"ZeroDivisionError on line {loc.line}",
                    branch_path=branch_path,
                    env=env,
                )
            res = z3.fpDiv(rm, lf, rf)
            if record_checks:
                nz = (
                    (r_unw.val != 0)
                    if isinstance(r_unw.typ, IntType)
                    else z3.Not(z3.fpIsZero(rf))
                )
                ctx.float_obligations.append(
                    FloatObligation(
                        conjoin(fp_path, nz),
                        res,
                        loc,
                        ast.unparse(node),
                        branch_path,
                        ctx.from_inductive_loop,
                    )
                )
            return SymVal(typ=FLOAT_T, val=res)
        else:
            ctx.add_unsupported(
                ReasonCode.UNSUPPORTED_CONSTRUCT,
                f"Float operator `{type(op).__name__}` in `{ast.unparse(node)}` is outside IEEE-754 SMT encoding.",
                node,
                "Use +, -, *, / or math.sqrt for float SMT proofs.",
            )
            return None
        if record_checks:
            ctx.float_obligations.append(
                FloatObligation(
                    fp_path,
                    res,
                    loc,
                    ast.unparse(node),
                    branch_path,
                    ctx.from_inductive_loop,
                )
            )
        return SymVal(typ=FLOAT_T, val=res)

    # Exact arbitrary-precision Python integer arithmetic
    if isinstance(l_unw.typ, IntType) and isinstance(r_unw.typ, IntType):
        a, b = l_unw.val, r_unw.val
        if isinstance(op, ast.Add):
            return SymVal(typ=INT_T, val=a + b)
        if isinstance(op, ast.Sub):
            return SymVal(typ=INT_T, val=a - b)
        if isinstance(op, ast.Mult):
            return SymVal(typ=INT_T, val=a * b)
        if isinstance(op, ast.FloorDiv):
            if record_checks:
                ctx.record_obligation(
                    exc_type="ZeroDivisionError",
                    reason_code=ReasonCode.DIVISION_BY_ZERO,
                    path_cond=op_path,
                    trigger_cond=(b == 0),
                    location=loc,
                    message=f"ZeroDivisionError on line {loc.line}",
                    branch_path=branch_path,
                    env=env,
                )
            return SymVal(typ=INT_T, val=py_floordiv(a, b))
        if isinstance(op, ast.Mod):
            if record_checks:
                ctx.record_obligation(
                    exc_type="ZeroDivisionError",
                    reason_code=ReasonCode.DIVISION_BY_ZERO,
                    path_cond=op_path,
                    trigger_cond=(b == 0),
                    location=loc,
                    message=f"ZeroDivisionError on line {loc.line}",
                    branch_path=branch_path,
                    env=env,
                )
            return SymVal(typ=INT_T, val=py_mod(a, b))
        if isinstance(op, ast.Pow):
            exp = const_int(right_node)
            if exp is not None:
                if exp == 0:
                    return SymVal(typ=INT_T, val=z3.IntVal(1))
                if 1 <= exp <= 8:
                    acc = a
                    for _ in range(exp - 1):
                        acc = acc * a
                    return SymVal(typ=INT_T, val=acc)
                if -8 <= exp <= -1:
                    ovf = z3.And(
                        a != 0,
                        z3.Or(a >= FLOAT_OVERFLOW_INT, a <= -FLOAT_OVERFLOW_INT),
                    )
                    if record_checks:
                        ctx.record_obligation(
                            exc_type="ZeroDivisionError",
                            reason_code=ReasonCode.DIVISION_BY_ZERO,
                            path_cond=op_path,
                            trigger_cond=(a == 0),
                            location=loc,
                            message=f"ZeroDivisionError: 0 raised to negative power {exp} on line {loc.line}",
                            branch_path=branch_path,
                            env=env,
                        )
                        ctx.record_obligation(
                            exc_type="OverflowError",
                            reason_code=ReasonCode.OVERFLOW_ERROR,
                            path_cond=op_path,
                            trigger_cond=ovf,
                            location=loc,
                            message=f"OverflowError: base too large to convert to float in power {exp} on line {loc.line}",
                            branch_path=branch_path,
                            env=env,
                        )
                    fp_a = z3.fpToFP(z3.RNE(), z3.ToReal(a), fp64_sort())
                    fp_denom = fp_a
                    for _ in range((-exp) - 1):
                        fp_denom = z3.fpMul(z3.RNE(), fp_denom, fp_a)
                    res = z3.fpDiv(z3.RNE(), z3.FPVal(1.0, fp64_sort()), fp_denom)
                    if record_checks:
                        ctx.float_obligations.append(
                            FloatObligation(
                                conjoin(
                                    conjoin(op_path, a != 0),
                                    z3.And(a > -FLOAT_OVERFLOW_INT, a < FLOAT_OVERFLOW_INT),
                                ),
                                res,
                                loc,
                                ast.unparse(node),
                                branch_path,
                                ctx.from_inductive_loop,
                            )
                        )
                    return SymVal(typ=FLOAT_T, val=res)
            ctx.add_unsupported(
                ReasonCode.UNSUPPORTED_CONSTRUCT,
                f"Non-constant or large exponent in `{ast.unparse(node)}`.",
                node,
                "Use small constant integer exponents (-8..8) for exact SMT reasoning.",
            )
            return None
        if isinstance(op, (ast.LShift, ast.RShift)):
            shift = const_int(right_node)
            if shift is not None and shift < 0:
                if record_checks:
                    ctx.record_obligation(
                        exc_type="ValueError",
                        reason_code=ReasonCode.DOMAIN_ERROR,
                        path_cond=op_path,
                        trigger_cond=z3.BoolVal(True),
                        location=loc,
                        message=f"ValueError: negative shift count on line {loc.line}",
                        branch_path=branch_path,
                        env=env,
                    )
                return None
            if record_checks:
                ctx.record_obligation(
                    exc_type="ValueError",
                    reason_code=ReasonCode.DOMAIN_ERROR,
                    path_cond=op_path,
                    trigger_cond=(b < 0),
                    location=loc,
                    message=f"ValueError: negative shift count on line {loc.line}",
                    branch_path=branch_path,
                    env=env,
                )
            if shift is not None and 0 <= shift <= 62:
                factor = 1 << shift
                if isinstance(op, ast.LShift):
                    return SymVal(typ=INT_T, val=a * factor)
                return SymVal(typ=INT_T, val=py_floordiv(a, z3.IntVal(factor)))
            ctx.add_unsupported(
                ReasonCode.UNSUPPORTED_CONSTRUCT,
                f"Variable or large bit shift `{ast.unparse(node)}` is outside linear integer SMT encoding.",
                node,
                "Use constant shift counts (0..62) or floor division/multiplication.",
            )
            return None
        if isinstance(op, (ast.BitAnd, ast.BitOr, ast.BitXor)):
            mask = const_int(right_node)
            if isinstance(op, ast.BitAnd) and mask is not None and mask >= 0:
                if mask == 0:
                    return SymVal(typ=INT_T, val=z3.IntVal(0))
                if (mask & (mask + 1)) == 0:
                    return SymVal(typ=INT_T, val=py_mod(a, z3.IntVal(mask + 1)))
            if (
                isinstance(op, ast.BitXor)
                and isinstance(left_node, ast.Name)
                and isinstance(right_node, ast.Name)
                and left_node.id == right_node.id
            ):
                return SymVal(typ=INT_T, val=z3.IntVal(0))
            ctx.add_unsupported(
                ReasonCode.UNSUPPORTED_CONSTRUCT,
                f"Bitwise operator `{ast.unparse(node)}` on unbounded Python ints is outside exact IntSort encoding.",
                node,
                "Use integer arithmetic/modulo or power-of-two bitmasks `(2^k - 1)`.",
            )
            return None

    # Exact bool bitwise operations
    if isinstance(l_unw.typ, BoolType) and isinstance(r_unw.typ, BoolType):
        if isinstance(op, ast.BitAnd):
            return SymVal(typ=BOOL_T, val=z3.And(l_unw.val, r_unw.val))
        if isinstance(op, ast.BitOr):
            return SymVal(typ=BOOL_T, val=z3.Or(l_unw.val, r_unw.val))
        if isinstance(op, ast.BitXor):
            return SymVal(typ=BOOL_T, val=z3.Xor(l_unw.val, r_unw.val))

    # Exact mixed int/bool bitwise operations (bool only affects bit 0).
    if isinstance(op, (ast.BitAnd, ast.BitOr, ast.BitXor)) and (
        (isinstance(l_unw.typ, IntType) and isinstance(r_unw.typ, BoolType))
        or (isinstance(l_unw.typ, BoolType) and isinstance(r_unw.typ, IntType))
    ):
        int_sv, bool_sv = (l_unw, r_unw) if isinstance(l_unw.typ, IntType) else (r_unw, l_unw)
        i_val, b_val = int_sv.val, bool_sv.val
        is_even = py_mod(i_val, z3.IntVal(2)) == 0
        if isinstance(op, ast.BitAnd):
            return SymVal(typ=INT_T, val=z3.If(b_val, py_mod(i_val, z3.IntVal(2)), z3.IntVal(0)))
        if isinstance(op, ast.BitOr):
            return SymVal(typ=INT_T, val=z3.If(z3.And(b_val, is_even), i_val + 1, i_val))
        return SymVal(
            typ=INT_T,
            val=z3.If(b_val, z3.If(is_even, i_val + 1, i_val - 1), i_val),
        )

    if _are_known_incompatible_binop_types(op, l_unw.typ, r_unw.typ) and record_checks:
        ctx.record_obligation(
            exc_type="TypeError",
            reason_code=ReasonCode.UNHANDLED_RAISE,
            path_cond=op_path,
            trigger_cond=z3.BoolVal(True),
            location=loc,
            message=f"TypeError: unsupported operand types for `{ast.unparse(node)}`",
            branch_path=branch_path,
            env=env,
        )
        return None

    ctx.add_unsupported(
        ReasonCode.UNSUPPORTED_CONSTRUCT,
        f"Binary operation `{ast.unparse(node)}` is unsupported for SMT.",
        node,
        "Restrict operators to typed int, float, bool, or str.",
    )
    return None


def _are_known_incompatible_binop_types(
    op: ast.operator, lt: StaticType, rt: StaticType
) -> bool:
    """Return True only when Python strictly raises ``TypeError`` for ``lt <op> rt``."""
    num = (IntType, FloatType, BoolType)
    if isinstance(op, (ast.Sub, ast.Div, ast.FloorDiv, ast.Pow)):
        if isinstance(lt, StrType) or isinstance(rt, StrType):
            return True
    if isinstance(op, ast.Add):
        if (isinstance(lt, StrType) and isinstance(rt, num)) or (
            isinstance(rt, StrType) and isinstance(lt, num)
        ):
            return True
    if isinstance(op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod)):
        if isinstance(lt, (DictType, EmptyDictType)) or isinstance(
            rt, (DictType, EmptyDictType)
        ):
            return True
    return False


def _encode_compare(
    node: ast.Compare,
    env: dict[str, SymVal],
    ctx: EncodeContext,
    path_cond: Any,
    branch_path: tuple[str, ...],
    record_checks: bool,
    inline_fn_cb: Any,
) -> SymVal | None:
    """Encode chained comparisons evaluating each operand once and short-circuiting."""
    z3 = require_z3()
    before_l = len(ctx.obligations)
    left_sv = encode_expr(
        node.left,
        env,
        ctx,
        path_cond,
        branch_path=branch_path,
        record_checks=record_checks,
        inline_fn_cb=inline_fn_cb,
    )
    if left_sv is None:
        return None
    sub_path = gate_path_after_obligations(path_cond, ctx.obligations[before_l:])
    left_node: ast.expr = node.left
    clauses: list[Any] = []
    prev_se = ctx.allow_side_effects
    try:
        for idx, (op, comp_node) in enumerate(zip(node.ops, node.comparators)):
            if idx > 0:
                ctx.allow_side_effects = False
            before_r = len(ctx.obligations)
            right_sv = encode_expr(
                comp_node,
                env,
                ctx,
                sub_path,
                branch_path=branch_path,
                record_checks=record_checks,
                inline_fn_cb=inline_fn_cb,
            )
            if right_sv is None:
                return None
            sub_path = gate_path_after_obligations(sub_path, ctx.obligations[before_r:])
            clause = single_compare(
                op,
                left_sv,
                right_sv,
                node,
                ctx,
                sub_path,
                branch_path,
                record_checks,
                left_node=left_node,
                env=env,
            )
            if clause is None:
                return None
            clauses.append(clause)
            if idx < len(node.ops) - 1:
                sub_path = conjoin(sub_path, clause)
            left_sv = right_sv
            left_node = comp_node
    finally:
        ctx.allow_side_effects = prev_se
    return SymVal(typ=BOOL_T, val=clauses[0] if len(clauses) == 1 else z3.And(*clauses))


def single_compare(
    op: ast.cmpop,
    lsv: SymVal,
    rsv: SymVal,
    node: ast.AST,
    ctx: EncodeContext,
    path_cond: Any,
    branch_path: tuple[str, ...],
    record_checks: bool,
    *,
    left_node: ast.expr | None = None,
    env: Mapping[str, SymVal] | None = None,
) -> Any | None:
    """Encode a single binary comparison ``lsv <op> rsv`` with exact Python semantics."""
    z3 = require_z3()
    loc = SourceLocation.from_node(ctx.filename, node)
    lt = flatten_optional_type(lsv.typ)
    rt = flatten_optional_type(rsv.typ)

    # Identity (`is` / `is not`): sound ONLY for Python singletons (`None` and `bool`).
    if isinstance(op, (ast.Is, ast.IsNot)):
        is_eq_op = isinstance(op, ast.Is)
        if isinstance(rt, NoneType):
            is_n = is_none_expr(lsv)
            return is_n if is_eq_op else z3.Not(is_n)
        if isinstance(lt, NoneType):
            is_n = is_none_expr(rsv)
            return is_n if is_eq_op else z3.Not(is_n)
        l_inner = lt.inner if isinstance(lt, OptionalType) else lt
        r_inner = rt.inner if isinstance(rt, OptionalType) else rt
        if isinstance(l_inner, BoolType) and isinstance(r_inner, BoolType):
            if isinstance(lt, OptionalType) and isinstance(rt, OptionalType):
                same = z3.Or(
                    z3.And(lsv.is_none, rsv.is_none),
                    z3.And(z3.Not(lsv.is_none), z3.Not(rsv.is_none), lsv.val == rsv.val),
                )
            elif isinstance(lt, OptionalType):
                same = z3.And(z3.Not(lsv.is_none), lsv.val == rsv.val)
            elif isinstance(rt, OptionalType):
                same = z3.And(z3.Not(rsv.is_none), lsv.val == rsv.val)
            else:
                same = lsv.val == rsv.val
            return same if is_eq_op else z3.Not(same)
        ctx.add_unsupported(
            ReasonCode.UNSUPPORTED_CONSTRUCT,
            f"Object identity `{ast.unparse(node)}` is only exact for `None` and `bool` singletons.",
            node,
            "Use `==` / `!=` for value equality on non-singleton types.",
        )
        return None

    # Value equality with `None` or `Optional[T]`
    if isinstance(op, (ast.Eq, ast.NotEq)):
        is_eq_op = isinstance(op, ast.Eq)
        if isinstance(rt, NoneType):
            is_n = is_none_expr(lsv)
            return is_n if is_eq_op else z3.Not(is_n)
        if isinstance(lt, NoneType):
            is_n = is_none_expr(rsv)
            return is_n if is_eq_op else z3.Not(is_n)
        if isinstance(lt, OptionalType) and isinstance(rt, OptionalType):
            both_none = z3.And(lsv.is_none, rsv.is_none)
            inner_path = conjoin(path_cond, z3.And(z3.Not(lsv.is_none), z3.Not(rsv.is_none)))
            inner_eq = single_compare(
                ast.Eq(),
                unwrap_opt(lsv),
                unwrap_opt(rsv),
                node,
                ctx,
                inner_path,
                branch_path,
                record_checks,
                left_node=left_node,
                env=env,
            )
            if inner_eq is None:
                return None
            eq = z3.Or(
                both_none, z3.And(z3.Not(lsv.is_none), z3.Not(rsv.is_none), inner_eq)
            )
            return eq if is_eq_op else z3.Not(eq)
        if isinstance(lt, OptionalType):
            inner_eq = single_compare(
                ast.Eq(),
                unwrap_opt(lsv),
                rsv,
                node,
                ctx,
                conjoin(path_cond, z3.Not(lsv.is_none)),
                branch_path,
                record_checks,
                left_node=left_node,
                env=env,
            )
            if inner_eq is None:
                return None
            eq = z3.And(z3.Not(lsv.is_none), inner_eq)
            return eq if is_eq_op else z3.Not(eq)
        if isinstance(rt, OptionalType):
            inner_eq = single_compare(
                ast.Eq(),
                lsv,
                unwrap_opt(rsv),
                node,
                ctx,
                conjoin(path_cond, z3.Not(rsv.is_none)),
                branch_path,
                record_checks,
                left_node=left_node,
                env=env,
            )
            if inner_eq is None:
                return None
            eq = z3.And(z3.Not(rsv.is_none), inner_eq)
            return eq if is_eq_op else z3.Not(eq)

    # Ordering comparisons against `None` / `Optional[T]` raise `TypeError`
    if isinstance(op, (ast.Lt, ast.LtE, ast.Gt, ast.GtE)):
        cmp_path = path_cond
        if isinstance(lt, NoneType) or isinstance(rt, NoneType):
            if record_checks:
                ctx.record_obligation(
                    exc_type="TypeError",
                    reason_code=ReasonCode.NONE_DEREFERENCE,
                    path_cond=cmp_path,
                    trigger_cond=z3.BoolVal(True),
                    location=loc,
                    message=f"TypeError: ordering comparison with None in `{ast.unparse(node)}`",
                    branch_path=branch_path,
                    env=env,
                )
            return None
        if isinstance(lt, OptionalType):
            if record_checks:
                ctx.record_obligation(
                    exc_type="TypeError",
                    reason_code=ReasonCode.NONE_DEREFERENCE,
                    path_cond=cmp_path,
                    trigger_cond=lsv.is_none,
                    location=loc,
                    message=f"TypeError: left operand may be None in `{ast.unparse(node)}`",
                    branch_path=branch_path,
                    env=env,
                )
            cmp_path = conjoin(cmp_path, z3.Not(lsv.is_none))
            lsv = unwrap_opt(lsv)
            lt = lsv.typ
        if isinstance(rt, OptionalType):
            if record_checks:
                ctx.record_obligation(
                    exc_type="TypeError",
                    reason_code=ReasonCode.NONE_DEREFERENCE,
                    path_cond=cmp_path,
                    trigger_cond=rsv.is_none,
                    location=loc,
                    message=f"TypeError: right operand may be None in `{ast.unparse(node)}`",
                    branch_path=branch_path,
                    env=env,
                )
            cmp_path = conjoin(cmp_path, z3.Not(rsv.is_none))
            rsv = unwrap_opt(rsv)
            rt = rsv.typ
        path_cond = cmp_path

    # Membership `k in dict` / `x in list` / `s in str` / `x in tuple`
    if isinstance(op, (ast.In, ast.NotIn)):
        is_in = isinstance(op, ast.In)
        if isinstance(rt, (NoneType, IntType, FloatType, BoolType)):
            if record_checks:
                ctx.record_obligation(
                    exc_type="TypeError",
                    reason_code=(
                        ReasonCode.NONE_DEREFERENCE
                        if isinstance(rt, NoneType)
                        else ReasonCode.UNHANDLED_RAISE
                    ),
                    path_cond=path_cond,
                    trigger_cond=z3.BoolVal(True),
                    location=loc,
                    message=f"TypeError: non-iterable right operand in `{ast.unparse(node)}`",
                    branch_path=branch_path,
                    env=env,
                )
            return None
        if isinstance(rt, OptionalType):
            if record_checks:
                ctx.record_obligation(
                    exc_type="TypeError",
                    reason_code=ReasonCode.NONE_DEREFERENCE,
                    path_cond=path_cond,
                    trigger_cond=rsv.is_none,
                    location=loc,
                    message=f"TypeError: container may be None in `{ast.unparse(node)}`",
                    branch_path=branch_path,
                    env=env,
                )
            path_cond = conjoin(path_cond, z3.Not(rsv.is_none))
            rsv = unwrap_opt(rsv)
            rt = rsv.typ
        if isinstance(rt, EmptyListType):
            return z3.BoolVal(False) if is_in else z3.BoolVal(True)
        if isinstance(rt, EmptyDictType):
            if isinstance(lt, (ListType, DictType, EmptyListType, EmptyDictType)):
                if record_checks:
                    ctx.record_obligation(
                        exc_type="TypeError",
                        reason_code=ReasonCode.UNHANDLED_RAISE,
                        path_cond=path_cond,
                        trigger_cond=z3.BoolVal(True),
                        location=loc,
                        message=f"TypeError: unhashable key in `{ast.unparse(node)}`",
                        branch_path=branch_path,
                        env=env,
                    )
                return None
            return z3.BoolVal(False) if is_in else z3.BoolVal(True)
        if isinstance(rt, DictType) and rsv.has_key is not None:
            if lt == rt.key:
                if isinstance(rt.key, FloatType) and (
                    left_node is None or not is_known_non_nan_fp(left_node)
                ):
                    ctx.add_unsupported(
                        ReasonCode.UNSUPPORTED_CONSTRUCT,
                        f"Float dict key membership `{ast.unparse(node)}` may involve NaN identity hashing.",
                        node,
                        "Use int, str, bool, or constant non-NaN float dict keys.",
                    )
                    return None
                ck = canon_dict_key(rt.key, lsv.val)
                member = z3.Select(rsv.has_key, ck)
                return member if is_in else z3.Not(member)
            if _are_strictly_disjoint_hashable(lt, rt.key):
                return z3.BoolVal(False) if is_in else z3.BoolVal(True)
        if isinstance(rt, StrType):
            if isinstance(lt, StrType):
                member = z3.Contains(rsv.val, lsv.val)
                return member if is_in else z3.Not(member)
            if record_checks:
                ctx.record_obligation(
                    exc_type="TypeError",
                    reason_code=ReasonCode.UNHANDLED_RAISE,
                    path_cond=path_cond,
                    trigger_cond=z3.BoolVal(True),
                    location=loc,
                    message=f"TypeError: 'in <string>' requires string as left operand in `{ast.unparse(node)}`",
                    branch_path=branch_path,
                    env=env,
                )
            return None
        if isinstance(rt, ListType):
            if lt == rt.elem:
                if isinstance(rt.elem, FloatType) and may_trigger_nan_identity(
                    list_probe_nan_conflict(rsv, lsv, ctx, probe_node=left_node),
                    path_cond,
                    ctx,
                ):
                    ctx.add_unsupported(
                        ReasonCode.UNSUPPORTED_CONSTRUCT,
                        f"Float list membership `{ast.unparse(node)}` may compare NaN values "
                        "where Python identity short-circuiting differs from IEEE-754 `==`.",
                        node,
                        "Prove the probe or list elements are non-NaN (e.g. `@requires(lambda x: not math.isnan(x))`).",
                    )
                    return None
                idx = z3.Int(ctx.fresh_name("in_idx"))
                member = z3.Exists(
                    [idx],
                    z3.And(
                        idx >= 0,
                        idx < rsv.length,
                        elem_eq(rt.elem, z3.Select(rsv.val, idx), lsv.val),
                    ),
                )
                return member if is_in else z3.Not(member)
            if _are_always_unequal_types(lt, rt.elem):
                return z3.BoolVal(False) if is_in else z3.BoolVal(True)
        if isinstance(rt, TupleType) and not rt.homogeneous:
            if not (
                isinstance(lt, FloatType)
                and left_node is not None
                and is_known_non_nan_fp(left_node)
            ):
                conflicts = [
                    c
                    for el in rsv.tuple_elems
                    if (c := nan_identity_conflict(lsv, el, ctx)) is not None
                ]
                if conflicts:
                    combined = conflicts[0] if len(conflicts) == 1 else z3.Or(*conflicts)
                    if may_trigger_nan_identity(combined, path_cond, ctx):
                        ctx.add_unsupported(
                            ReasonCode.UNSUPPORTED_CONSTRUCT,
                            f"Tuple membership `{ast.unparse(node)}` may compare NaN values "
                            "where Python identity short-circuiting differs from IEEE-754 `==`.",
                            node,
                            "Prove float operands/elements are non-NaN (e.g. `@requires(lambda x: not math.isnan(x))`).",
                        )
                        return None
            checks = []
            for el in rsv.tuple_elems:
                c = single_compare(
                    ast.Eq(),
                    lsv,
                    el,
                    node,
                    ctx,
                    path_cond,
                    branch_path,
                    record_checks,
                    left_node=left_node,
                    env=env,
                )
                if c is None:
                    return None
                checks.append(c)
            member = z3.Or(*checks) if checks else z3.BoolVal(False)
            return member if is_in else z3.Not(member)
        ctx.add_unsupported(
            ReasonCode.UNSUPPORTED_CONSTRUCT,
            f"Membership `{ast.unparse(node)}` unsupported.",
            node,
            "Check typed dict/list/str/tuple membership.",
        )
        return None

    # Exact cross-type `int` vs `float` comparisons in RealSort (no OverflowError, no rounding!)
    if isinstance(lt, IntType) and isinstance(rt, FloatType):
        res = compare_int_fp(op, lsv.val, rsv.val, int_on_left=True)
        if res is not None:
            return res
    if isinstance(lt, FloatType) and isinstance(rt, IntType):
        res = compare_int_fp(op, rsv.val, lsv.val, int_on_left=False)
        if res is not None:
            return res

    # Float vs float comparisons (IEEE-754: NaN != NaN, -0.0 == +0.0)
    if isinstance(lt, FloatType) and isinstance(rt, FloatType):
        lf, rf = lsv.val, rsv.val
        if isinstance(op, ast.Eq):
            return z3.fpEQ(lf, rf)
        if isinstance(op, ast.NotEq):
            return z3.Not(z3.fpEQ(lf, rf))
        if isinstance(op, ast.Lt):
            return z3.fpLT(lf, rf)
        if isinstance(op, ast.LtE):
            return z3.fpLEQ(lf, rf)
        if isinstance(op, ast.Gt):
            return z3.fpGT(lf, rf)
        if isinstance(op, ast.GtE):
            return z3.fpGEQ(lf, rf)

    # Int vs int comparisons
    if isinstance(lt, IntType) and isinstance(rt, IntType):
        if isinstance(op, ast.Eq):
            return lsv.val == rsv.val
        if isinstance(op, ast.NotEq):
            return lsv.val != rsv.val
        if isinstance(op, ast.Lt):
            return lsv.val < rsv.val
        if isinstance(op, ast.LtE):
            return lsv.val <= rsv.val
        if isinstance(op, ast.Gt):
            return lsv.val > rsv.val
        if isinstance(op, ast.GtE):
            return lsv.val >= rsv.val

    # Bool vs bool equality & ordering
    if isinstance(lt, BoolType) and isinstance(rt, BoolType):
        if isinstance(op, ast.Eq):
            return lsv.val == rsv.val
        if isinstance(op, ast.NotEq):
            return lsv.val != rsv.val
        li = z3.If(lsv.val, z3.IntVal(1), z3.IntVal(0))
        ri = z3.If(rsv.val, z3.IntVal(1), z3.IntVal(0))
        return single_compare(
            op, SymVal(INT_T, li), SymVal(INT_T, ri), node, ctx, path_cond, branch_path, record_checks
        )

    # Bool vs Int / Float Python numeric equality & ordering
    if isinstance(lt, BoolType) and isinstance(rt, (IntType, FloatType)):
        li = z3.If(lsv.val, z3.IntVal(1), z3.IntVal(0))
        return single_compare(
            op, SymVal(INT_T, li), rsv, node, ctx, path_cond, branch_path, record_checks
        )
    if isinstance(lt, (IntType, FloatType)) and isinstance(rt, BoolType):
        ri = z3.If(rsv.val, z3.IntVal(1), z3.IntVal(0))
        return single_compare(
            op, lsv, SymVal(INT_T, ri), node, ctx, path_cond, branch_path, record_checks
        )

    # Str vs str equality
    if isinstance(lt, StrType) and isinstance(rt, StrType):
        if isinstance(op, ast.Eq):
            return lsv.val == rsv.val
        if isinstance(op, ast.NotEq):
            return lsv.val != rsv.val

    # Fixed tuple equality
    if isinstance(lt, TupleType) and isinstance(rt, TupleType):
        if not lt.homogeneous and not rt.homogeneous and isinstance(op, (ast.Eq, ast.NotEq)):
            if lsv is rsv:
                return z3.BoolVal(True) if isinstance(op, ast.Eq) else z3.BoolVal(False)
            if len(lsv.tuple_elems) != len(rsv.tuple_elems):
                return z3.BoolVal(False) if isinstance(op, ast.Eq) else z3.BoolVal(True)
            if may_trigger_nan_identity(nan_identity_conflict(lsv, rsv, ctx), path_cond, ctx):
                ctx.add_unsupported(
                    ReasonCode.UNSUPPORTED_CONSTRUCT,
                    f"Tuple comparison `{ast.unparse(node)}` may compare NaN elements "
                    "where Python identity short-circuiting differs from IEEE-754 `==`.",
                    node,
                    "Prove float elements are non-NaN (e.g. `@requires(lambda x: not math.isnan(x))`).",
                )
                return None
            eqs = [
                single_compare(
                    ast.Eq(), a, b, node, ctx, path_cond, branch_path, record_checks
                )
                for a, b in zip(lsv.tuple_elems, rsv.tuple_elems)
            ]
            if any(e is None for e in eqs):
                return None
            all_eq = z3.And(*eqs) if eqs else z3.BoolVal(True)
            return all_eq if isinstance(op, ast.Eq) else z3.Not(all_eq)

    # Empty list / list equality (guarded against NaN identity short-circuiting for `list[float]`)
    if isinstance(op, (ast.Eq, ast.NotEq)):
        is_eq_op = isinstance(op, ast.Eq)
        if isinstance(lt, EmptyListType) and isinstance(rt, EmptyListType):
            return z3.BoolVal(True) if is_eq_op else z3.BoolVal(False)
        if isinstance(lt, EmptyListType) and isinstance(rt, ListType):
            eq = rsv.length == 0
            return eq if is_eq_op else z3.Not(eq)
        if isinstance(lt, ListType) and isinstance(rt, EmptyListType):
            eq = lsv.length == 0
            return eq if is_eq_op else z3.Not(eq)
        if isinstance(lt, ListType) and isinstance(rt, ListType) and lt == rt:
            if lsv.val is rsv.val and lsv.length is rsv.length:
                return z3.BoolVal(True) if is_eq_op else z3.BoolVal(False)
            if isinstance(lt.elem, FloatType) and may_trigger_nan_identity(
                nan_identity_conflict(lsv, rsv, ctx), path_cond, ctx
            ):
                ctx.add_unsupported(
                    ReasonCode.UNSUPPORTED_CONSTRUCT,
                    f"Float list comparison `{ast.unparse(node)}` may compare NaN elements "
                    "where Python identity short-circuiting differs from IEEE-754 `==`.",
                    node,
                    "Prove float elements are non-NaN (e.g. `@requires(lambda x: not math.isnan(x))`).",
                )
                return None
            i = z3.Int(ctx.fresh_name("eq_i"))
            all_eq = z3.And(
                lsv.length == rsv.length,
                z3.ForAll(
                    [i],
                    z3.Implies(
                        z3.And(i >= 0, i < lsv.length),
                        elem_eq(lt.elem, z3.Select(lsv.val, i), z3.Select(rsv.val, i)),
                    ),
                ),
            )
            return all_eq if is_eq_op else z3.Not(all_eq)
        if isinstance(lt, EmptyDictType) and isinstance(rt, EmptyDictType):
            return z3.BoolVal(True) if is_eq_op else z3.BoolVal(False)
        if isinstance(lt, EmptyDictType) and isinstance(rt, DictType):
            eq = rsv.length == 0
            return eq if is_eq_op else z3.Not(eq)
        if isinstance(lt, DictType) and isinstance(rt, EmptyDictType):
            eq = lsv.length == 0
            return eq if is_eq_op else z3.Not(eq)
        if _are_always_unequal_types(lt, rt):
            return z3.BoolVal(False) if is_eq_op else z3.BoolVal(True)

    # Disjoint-type ordering raises `TypeError` in Python (e.g. `1.0 < "a"`).
    if isinstance(op, (ast.Lt, ast.LtE, ast.Gt, ast.GtE)) and _are_always_unequal_types(lt, rt):
        if record_checks:
            ctx.record_obligation(
                exc_type="TypeError",
                reason_code=ReasonCode.UNHANDLED_RAISE,
                path_cond=path_cond,
                trigger_cond=z3.BoolVal(True),
                location=loc,
                message=f"TypeError: invalid ordering comparison `{ast.unparse(node)}`",
                branch_path=branch_path,
                env=env,
            )
            return None

    ctx.add_unsupported(
        ReasonCode.UNSUPPORTED_CONSTRUCT,
        f"Comparison `{ast.unparse(node)}` is outside the SMT-verifiable fragment.",
        node,
        "Compare matching typed scalar values.",
    )
    return None


def _type_family(t: StaticType) -> str | None:
    if isinstance(t, (IntType, FloatType, BoolType)):
        return "number"
    if isinstance(t, StrType):
        return "str"
    if isinstance(t, NoneType):
        return "none"
    if isinstance(t, (ListType, EmptyListType)):
        return "list"
    if isinstance(t, (DictType, EmptyDictType)):
        return "dict"
    if isinstance(t, TupleType):
        return "tuple"
    return None


def _are_always_unequal_types(lt: StaticType, rt: StaticType) -> bool:
    lf = _type_family(lt)
    rf = _type_family(rt)
    return lf is not None and rf is not None and lf != rf


def _are_strictly_disjoint_hashable(lt: StaticType, rt: StaticType) -> bool:
    if isinstance(lt, (ListType, DictType, EmptyListType, EmptyDictType)):
        return False
    return _are_always_unequal_types(lt, rt)


def _encode_subscript(
    node: ast.Subscript,
    env: dict[str, SymVal],
    ctx: EncodeContext,
    path_cond: Any,
    branch_path: tuple[str, ...],
    record_checks: bool,
    inline_fn_cb: Any,
) -> SymVal | None:
    z3 = require_z3()
    loc = SourceLocation.from_node(ctx.filename, node)
    before_b = len(ctx.obligations)
    base_sv = encode_expr(
        node.value,
        env,
        ctx,
        path_cond,
        branch_path=branch_path,
        record_checks=record_checks,
        inline_fn_cb=inline_fn_cb,
    )
    if base_sv is None:
        return None
    cur_path = gate_path_after_obligations(path_cond, ctx.obligations[before_b:])

    if isinstance(node.slice, ast.Slice):
        ctx.add_unsupported(
            ReasonCode.UNSUPPORTED_CONSTRUCT,
            f"Slice `{ast.unparse(node)}` is not bit-precisely modeled in SMT.",
            node,
            "Index elements directly inside a bounded loop when proving element properties.",
        )
        return None

    # Python evaluates the slice expression before checking container subscriptability.
    before_i = len(ctx.obligations)
    idx_sv = encode_expr(
        node.slice,
        env,
        ctx,
        cur_path,
        branch_path=branch_path,
        record_checks=record_checks,
        inline_fn_cb=inline_fn_cb,
    )
    if idx_sv is None:
        return None
    cur_path = gate_path_after_obligations(cur_path, ctx.obligations[before_i:])

    btyp = flatten_optional_type(base_sv.typ)
    if isinstance(btyp, NoneType):
        if record_checks:
            ctx.record_obligation(
                exc_type="TypeError",
                reason_code=ReasonCode.NONE_DEREFERENCE,
                path_cond=cur_path,
                trigger_cond=z3.BoolVal(True),
                location=loc,
                message=f"TypeError: None is not subscriptable in `{ast.unparse(node)}`",
                branch_path=branch_path,
                env=env,
            )
        return None
    if isinstance(btyp, OptionalType):
        if record_checks:
            ctx.record_obligation(
                exc_type="TypeError",
                reason_code=ReasonCode.NONE_DEREFERENCE,
                path_cond=cur_path,
                trigger_cond=base_sv.is_none,
                location=loc,
                message=f"possible None subscript `{ast.unparse(node)}` on line {loc.line}",
                branch_path=branch_path,
                env=env,
            )
        cur_path = conjoin(cur_path, z3.Not(base_sv.is_none))
        base_sv = unwrap_opt(base_sv)
        btyp = base_sv.typ

    return read_subscript_vals(
        base_sv, idx_sv, node, node.slice, env, ctx, cur_path, branch_path, record_checks
    )


def read_subscript_vals(
    base_sv: SymVal,
    idx_sv: SymVal,
    node: ast.AST,
    slice_node: ast.expr,
    env: Mapping[str, SymVal],
    ctx: EncodeContext,
    path_cond: Any,
    branch_path: tuple[str, ...],
    record_checks: bool,
) -> SymVal | None:
    """Read an element from already-evaluated non-None ``base_sv`` at ``idx_sv``."""
    z3 = require_z3()
    loc = SourceLocation.from_node(ctx.filename, node)
    btyp = base_sv.typ
    cur_path = path_cond

    if isinstance(btyp, (EmptyListType, ListType, StrType, TupleType)) and isinstance(
        idx_sv.typ, BoolType
    ):
        idx_sv = SymVal(typ=INT_T, val=z3.If(idx_sv.val, z3.IntVal(1), z3.IntVal(0)))

    if isinstance(btyp, (IntType, FloatType, BoolType)):
        if record_checks:
            ctx.record_obligation(
                exc_type="TypeError",
                reason_code=ReasonCode.UNHANDLED_RAISE,
                path_cond=cur_path,
                trigger_cond=z3.BoolVal(True),
                location=loc,
                message=f"TypeError: object is not subscriptable in `{ast.unparse(node)}`",
                branch_path=branch_path,
                env=env,
            )
        return None

    if isinstance(btyp, EmptyListType):
        if isinstance(idx_sv.typ, IntType):
            if record_checks:
                ctx.record_obligation(
                    exc_type="IndexError",
                    reason_code=ReasonCode.INDEX_OUT_OF_BOUNDS,
                    path_cond=cur_path,
                    trigger_cond=z3.BoolVal(True),
                    location=loc,
                    message=f"IndexError on empty list `{ast.unparse(node)}` at line {loc.line}",
                    branch_path=branch_path,
                    env=env,
                )
            return None
        if isinstance(idx_sv.typ, (FloatType, StrType, NoneType, ListType, DictType)):
            if record_checks:
                ctx.record_obligation(
                    exc_type="TypeError",
                    reason_code=ReasonCode.UNHANDLED_RAISE,
                    path_cond=cur_path,
                    trigger_cond=z3.BoolVal(True),
                    location=loc,
                    message=f"TypeError: list indices must be integers in `{ast.unparse(node)}`",
                    branch_path=branch_path,
                    env=env,
                )
            return None

    if isinstance(btyp, EmptyDictType):
        if isinstance(idx_sv.typ, (ListType, DictType, EmptyListType, EmptyDictType)):
            if record_checks:
                ctx.record_obligation(
                    exc_type="TypeError",
                    reason_code=ReasonCode.UNHANDLED_RAISE,
                    path_cond=cur_path,
                    trigger_cond=z3.BoolVal(True),
                    location=loc,
                    message=f"TypeError: unhashable dict key in `{ast.unparse(node)}`",
                    branch_path=branch_path,
                    env=env,
                )
            return None
        if record_checks:
            ctx.record_obligation(
                exc_type="KeyError",
                reason_code=ReasonCode.KEY_ERROR,
                path_cond=cur_path,
                trigger_cond=z3.BoolVal(True),
                location=loc,
                message=f"KeyError on empty dict `{ast.unparse(node)}` at line {loc.line}",
                branch_path=branch_path,
                env=env,
            )
        return None

    if isinstance(btyp, ListType):
        if isinstance(idx_sv.typ, OptionalType) and isinstance(idx_sv.typ.inner, IntType):
            if record_checks:
                ctx.record_obligation(
                    exc_type="TypeError",
                    reason_code=ReasonCode.NONE_DEREFERENCE,
                    path_cond=cur_path,
                    trigger_cond=idx_sv.is_none,
                    location=loc,
                    message=f"TypeError: list index may be None in `{ast.unparse(node)}`",
                    branch_path=branch_path,
                    env=env,
                )
            cur_path = conjoin(cur_path, z3.Not(idx_sv.is_none))
            idx_sv = unwrap_opt(idx_sv)
        if isinstance(idx_sv.typ, IntType):
            if record_checks:
                oob = z3.Or(idx_sv.val < -base_sv.length, idx_sv.val >= base_sv.length)
                ctx.record_obligation(
                    exc_type="IndexError",
                    reason_code=ReasonCode.INDEX_OUT_OF_BOUNDS,
                    path_cond=cur_path,
                    trigger_cond=oob,
                    location=loc,
                    message=f"IndexError on `{ast.unparse(node)}` at line {loc.line}",
                    branch_path=branch_path,
                    env=env,
                )
            eff = z3.If(idx_sv.val < 0, base_sv.length + idx_sv.val, idx_sv.val)
            return make_elem_symval(btyp.elem, z3.Select(base_sv.val, eff))
        if isinstance(idx_sv.typ, (FloatType, StrType, NoneType, ListType, DictType)):
            if record_checks:
                ctx.record_obligation(
                    exc_type="TypeError",
                    reason_code=ReasonCode.UNHANDLED_RAISE,
                    path_cond=cur_path,
                    trigger_cond=z3.BoolVal(True),
                    location=loc,
                    message=f"TypeError: list indices must be integers in `{ast.unparse(node)}`",
                    branch_path=branch_path,
                    env=env,
                )
            return None

    if isinstance(btyp, StrType):
        if isinstance(idx_sv.typ, IntType):
            str_len = base_sv.length if base_sv.length is not None else z3.Length(base_sv.val)
            if record_checks:
                oob = z3.Or(idx_sv.val < -str_len, idx_sv.val >= str_len)
                ctx.record_obligation(
                    exc_type="IndexError",
                    reason_code=ReasonCode.INDEX_OUT_OF_BOUNDS,
                    path_cond=cur_path,
                    trigger_cond=oob,
                    location=loc,
                    message=f"IndexError on string `{ast.unparse(node)}` at line {loc.line}",
                    branch_path=branch_path,
                    env=env,
                )
            eff = z3.If(idx_sv.val < 0, str_len + idx_sv.val, idx_sv.val)
            ch = z3.SubString(base_sv.val, eff, z3.IntVal(1))
            return SymVal(typ=STR_T, val=ch, length=z3.IntVal(1))
        if isinstance(idx_sv.typ, (FloatType, StrType, NoneType, ListType, DictType)):
            if record_checks:
                ctx.record_obligation(
                    exc_type="TypeError",
                    reason_code=ReasonCode.UNHANDLED_RAISE,
                    path_cond=cur_path,
                    trigger_cond=z3.BoolVal(True),
                    location=loc,
                    message=f"TypeError: string indices must be integers in `{ast.unparse(node)}`",
                    branch_path=branch_path,
                    env=env,
                )
            return None

    if isinstance(btyp, DictType) and base_sv.has_key is not None:
        if idx_sv.typ == btyp.key:
            if isinstance(btyp.key, FloatType) and not is_known_non_nan_fp(slice_node):
                ctx.add_unsupported(
                    ReasonCode.UNSUPPORTED_CONSTRUCT,
                    f"Float dict lookup `{ast.unparse(node)}` may involve NaN identity hashing.",
                    node,
                    "Use int, str, bool, or constant non-NaN float dict keys.",
                )
                return None
            ck = canon_dict_key(btyp.key, idx_sv.val)
            if record_checks:
                missing = z3.Not(z3.Select(base_sv.has_key, ck))
                ctx.record_obligation(
                    exc_type="KeyError",
                    reason_code=ReasonCode.KEY_ERROR,
                    path_cond=cur_path,
                    trigger_cond=missing,
                    location=loc,
                    message=f"KeyError on `{ast.unparse(node)}` at line {loc.line}",
                    branch_path=branch_path,
                    env=env,
                )
            return make_elem_symval(btyp.val, z3.Select(base_sv.val, ck))
        if isinstance(idx_sv.typ, (ListType, DictType, EmptyListType, EmptyDictType)):
            if record_checks:
                ctx.record_obligation(
                    exc_type="TypeError",
                    reason_code=ReasonCode.UNHANDLED_RAISE,
                    path_cond=cur_path,
                    trigger_cond=z3.BoolVal(True),
                    location=loc,
                    message=f"TypeError: unhashable dict key in `{ast.unparse(node)}`",
                    branch_path=branch_path,
                    env=env,
                )
            return None
        if _are_strictly_disjoint_hashable(idx_sv.typ, btyp.key):
            if record_checks:
                ctx.record_obligation(
                    exc_type="KeyError",
                    reason_code=ReasonCode.KEY_ERROR,
                    path_cond=cur_path,
                    trigger_cond=z3.BoolVal(True),
                    location=loc,
                    message=f"KeyError on `{ast.unparse(node)}` (disjoint key type) at line {loc.line}",
                    branch_path=branch_path,
                    env=env,
                )
            return None

    if isinstance(btyp, TupleType) and not btyp.homogeneous:
        cidx = const_int(slice_node)
        if cidx is not None:
            n = len(base_sv.tuple_elems)
            if cidx < -n or cidx >= n:
                if record_checks:
                    ctx.record_obligation(
                        exc_type="IndexError",
                        reason_code=ReasonCode.INDEX_OUT_OF_BOUNDS,
                        path_cond=cur_path,
                        trigger_cond=z3.BoolVal(True),
                        location=loc,
                        message=f"IndexError: tuple index {cidx} out of range (len={n}) at line {loc.line}",
                        branch_path=branch_path,
                        env=env,
                    )
                return None
            return base_sv.tuple_elems[cidx]

    ctx.add_unsupported(
        ReasonCode.UNSUPPORTED_CONSTRUCT,
        f"Subscript `{ast.unparse(node)}` is outside SMT encoding.",
        node,
        "Annotate container element/key types explicitly.",
    )
    return None


def encode_lambda_predicate(
    lam: ast.Lambda,
    env: dict[str, SymVal],
    ctx: EncodeContext,
    path_cond: Any,
) -> Any | None:
    """Encode a ``@requires`` or ``@ensures`` lambda AST node as a Z3 ``Bool``."""
    sub_env = dict(env)
    for arg in (*lam.args.posonlyargs, *lam.args.args, *lam.args.kwonlyargs):
        if arg.arg not in sub_env:
            ctx.add_unsupported(
                ReasonCode.UNKNOWN_PARAM,
                f"Predicate parameter `{arg.arg}` does not match any function parameter.",
                arg,
                f"Use parameter names from `{sorted(env)}`.",
            )
            return None
    prev_se = ctx.allow_side_effects
    ctx.allow_side_effects = False
    try:
        sv = encode_expr(lam.body, sub_env, ctx, path_cond, record_checks=False)
    finally:
        ctx.allow_side_effects = prev_se
    if sv is None:
        return None
    tb = truthy_bool(sv)
    if tb is None:
        ctx.add_unsupported(
            ReasonCode.UNSUPPORTED_CONSTRUCT,
            f"Cannot encode truthiness of predicate `{ast.unparse(lam.body)}`.",
            lam.body,
            "Return an explicit boolean comparison from the predicate lambda.",
        )
    return tb


def encode_returns_bounds(
    ret_sv: SymVal,
    bounds: Mapping[str, int | float],
    in_set: tuple[ast.expr, ...] | None,
    ctx: EncodeContext,
) -> list[Any]:
    """Return Z3 ``Bool`` assertions corresponding to ``@returns`` bounds and ``in_set``.

    Uses exact integer bounds (via ``Fraction`` floor/ceil) when comparing
    ``IntType`` values against finite ``float`` bounds, exact ``RealSort`` when
    comparing ``FloatType`` against ``int`` bounds, returns ``[BoolVal(False)]``
    for empty ``in_set=()``, and records diagnostics in ``ctx.unsupported`` for
    any unencodable ``in_set`` element instead of silently dropping the check.
    """
    z3 = require_z3()
    checks: list[Any] = []
    ret_typ = flatten_optional_type(ret_sv.typ)
    if bounds:
        if isinstance(ret_typ, OptionalType) and isinstance(
            ret_typ.inner, (IntType, FloatType)
        ):
            inner_checks = encode_returns_bounds(unwrap_opt(ret_sv), bounds, None, ctx)
            checks.append(
                z3.And(z3.Not(ret_sv.is_none), *inner_checks)
                if inner_checks
                else z3.Not(ret_sv.is_none)
            )
        elif isinstance(ret_typ, IntType):
            for key, bval in bounds.items():
                if type(bval) is int:
                    checks.append(_int_bound(key, ret_sv.val, z3.IntVal(bval)))
                elif isinstance(bval, float):
                    checks.append(_int_vs_float_bound(key, ret_sv.val, bval))
                else:
                    ctx.add_unsupported_loc(
                        ReasonCode.INVALID_SPEC,
                        f"Unsupported @returns numeric bound `{key}={bval!r}`.",
                        ctx.caller.location,
                        "Provide finite int or float bounds to @returns.",
                    )
        elif isinstance(ret_typ, FloatType):
            for key, bval in bounds.items():
                if type(bval) is int:
                    op = _bound_key_to_cmpop(key)
                    cmp_expr = compare_int_fp(
                        op, z3.IntVal(bval), ret_sv.val, int_on_left=False
                    )
                    assert cmp_expr is not None
                    checks.append(cmp_expr)
                elif isinstance(bval, float):
                    bv_fp = fp_val_from_python(bval)
                    checks.append(_fp_bound(key, ret_sv.val, bv_fp))
                else:
                    ctx.add_unsupported_loc(
                        ReasonCode.INVALID_SPEC,
                        f"Unsupported @returns numeric bound `{key}={bval!r}`.",
                        ctx.caller.location,
                        "Provide int or float bounds to @returns.",
                    )
    if in_set is not None:
        if len(in_set) == 0:
            checks.append(z3.BoolVal(False))
        else:
            arms: list[Any] = []
            had_unencodable = False
            prev_se = ctx.allow_side_effects
            ctx.allow_side_effects = False
            try:
                for elt in in_set:
                    esv = encode_expr(elt, {}, ctx, z3.BoolVal(True), record_checks=False)
                    if esv is None:
                        had_unencodable = True
                        continue
                    elt_typ = flatten_optional_type(esv.typ)
                    if isinstance(ret_typ, OptionalType) and not isinstance(
                        elt_typ, OptionalType
                    ):
                        if isinstance(elt_typ, NoneType):
                            arms.append(ret_sv.is_none)
                            continue
                        if not _types_strictly_equal(ret_typ.inner, elt_typ):
                            arms.append(z3.BoolVal(False))
                            continue
                        inner_eq = single_compare(
                            ast.Eq(),
                            unwrap_opt(ret_sv),
                            esv,
                            elt,
                            ctx,
                            z3.BoolVal(True),
                            (),
                            False,
                        )
                        if inner_eq is None:
                            had_unencodable = True
                            continue
                        arms.append(z3.And(z3.Not(ret_sv.is_none), inner_eq))
                        continue
                    if not _types_strictly_equal(ret_typ, elt_typ):
                        arms.append(z3.BoolVal(False))
                        continue
                    eq = single_compare(
                        ast.Eq(), ret_sv, esv, elt, ctx, z3.BoolVal(True), (), False
                    )
                    if eq is None:
                        had_unencodable = True
                        continue
                    arms.append(eq)
            finally:
                ctx.allow_side_effects = prev_se
            if not had_unencodable:
                checks.append(arms[0] if len(arms) == 1 else z3.Or(*arms))
    return checks


def _types_strictly_equal(ret_t: StaticType, elt_t: StaticType) -> bool:
    """Return False when Python's strict equality treats ``ret_t`` and ``elt_t`` as disjoint."""
    if isinstance(ret_t, BoolType) != isinstance(elt_t, BoolType):
        return False
    if (isinstance(ret_t, IntType) and isinstance(elt_t, FloatType)) or (
        isinstance(ret_t, FloatType) and isinstance(elt_t, IntType)
    ):
        return False
    return strict_types_compatible(ret_t, elt_t) is not False


def _bound_key_to_cmpop(key: str) -> ast.cmpop:
    if key == "lt":
        return ast.Lt()
    if key == "le":
        return ast.LtE()
    if key == "gt":
        return ast.Gt()
    return ast.GtE()


def _int_bound(key: str, val: Any, bound: Any) -> Any:
    if key == "lt":
        return val < bound
    if key == "le":
        return val <= bound
    if key == "gt":
        return val > bound
    return val >= bound


def _int_vs_float_bound(key: str, val: Any, bval: float) -> Any:
    z3 = require_z3()
    if math.isnan(bval):
        return z3.BoolVal(False)
    if math.isinf(bval):
        if bval > 0:
            return z3.BoolVal(key in ("lt", "le"))
        return z3.BoolVal(key in ("gt", "ge"))
    q = Fraction(bval)
    if key == "lt":
        return val <= z3.IntVal(math.ceil(q) - 1)
    if key == "le":
        return val <= z3.IntVal(math.floor(q))
    if key == "gt":
        return val >= z3.IntVal(math.floor(q) + 1)
    return val >= z3.IntVal(math.ceil(q))


def _fp_bound(key: str, val: Any, bound: Any) -> Any:
    z3 = require_z3()
    if key == "lt":
        return z3.fpLT(val, bound)
    if key == "le":
        return z3.fpLEQ(val, bound)
    if key == "gt":
        return z3.fpGT(val, bound)
    return z3.fpGEQ(val, bound)


def _merge_non_optional(cond: Any, t: SymVal, f: SymVal) -> SymVal | None:
    """Merge two non-``OptionalType`` values, preserving alias origins, tuples, and dict keys."""
    z3 = require_z3()
    origins = t.alias_origins | f.alias_origins

    if isinstance(t.typ, NoneType) and isinstance(f.typ, NoneType):
        return t
    if isinstance(t.typ, EmptyListType) and isinstance(f.typ, EmptyListType):
        return SymVal(typ=EMPTY_LIST_T, val=None, length=z3.IntVal(0), alias_origins=origins)
    if isinstance(t.typ, EmptyListType) and isinstance(f.typ, ListType):
        mt = materialize_empty_list(t, f.typ.elem)
        return _merge_non_optional(cond, mt, f) if mt is not None else None
    if isinstance(t.typ, ListType) and isinstance(f.typ, EmptyListType):
        mf = materialize_empty_list(f, t.typ.elem)
        return _merge_non_optional(cond, t, mf) if mf is not None else None
    if isinstance(t.typ, EmptyDictType) and isinstance(f.typ, EmptyDictType):
        return SymVal(
            typ=EMPTY_DICT_T, val=None, has_key=None, length=z3.IntVal(0), alias_origins=origins
        )
    if isinstance(t.typ, EmptyDictType) and isinstance(f.typ, DictType):
        mt = materialize_empty_dict(t, f.typ.key, f.typ.val)
        return _merge_non_optional(cond, mt, f) if mt is not None else None
    if isinstance(t.typ, DictType) and isinstance(f.typ, EmptyDictType):
        mf = materialize_empty_dict(f, t.typ.key, t.typ.val)
        return _merge_non_optional(cond, t, mf) if mf is not None else None
    if t.typ != f.typ:
        return None
    if (
        isinstance(t.typ, TupleType)
        and not t.typ.homogeneous
        and len(t.tuple_elems) == len(f.tuple_elems)
    ):
        merged_elems: list[SymVal] = []
        for a, b in zip(t.tuple_elems, f.tuple_elems):
            m = merge_symvals(cond, a, b)
            if m is None:
                return None
            merged_elems.append(m)
        tup_origins = origins.union(*(e.alias_origins for e in merged_elems))
        return SymVal(
            typ=t.typ,
            val=None,
            length=t.length,
            tuple_elems=tuple(merged_elems),
            alias_origins=tup_origins,
        )
    if t.val is None or f.val is None:
        return None
    return SymVal(
        typ=t.typ,
        val=z3.If(cond, t.val, f.val),
        length=(
            z3.If(cond, t.length, f.length)
            if t.length is not None and f.length is not None
            else None
        ),
        has_key=(
            z3.If(cond, t.has_key, f.has_key)
            if t.has_key is not None and f.has_key is not None
            else None
        ),
        alias_origins=origins,
    )


def merge_symvals(cond: Any, t: SymVal, f: SymVal) -> SymVal | None:
    """Merge two symbolic values from conditional branches via ``z3.If``."""
    z3 = require_z3()
    lt = flatten_optional_type(t.typ)
    rt = flatten_optional_type(f.typ)

    if isinstance(lt, NoneType) and isinstance(rt, NoneType):
        return t
    if isinstance(lt, NoneType):
        base_f = unwrap_opt(f)
        return SymVal(
            typ=make_optional(base_f.typ),
            val=base_f.val,
            length=base_f.length,
            has_key=base_f.has_key,
            is_none=z3.If(cond, z3.BoolVal(True), is_none_expr(f)),
            tuple_elems=base_f.tuple_elems,
            alias_origins=base_f.alias_origins,
        )
    if isinstance(rt, NoneType):
        base_t = unwrap_opt(t)
        return SymVal(
            typ=make_optional(base_t.typ),
            val=base_t.val,
            length=base_t.length,
            has_key=base_t.has_key,
            is_none=z3.If(cond, is_none_expr(t), z3.BoolVal(True)),
            tuple_elems=base_t.tuple_elems,
            alias_origins=base_t.alias_origins,
        )
    if isinstance(lt, OptionalType) or isinstance(rt, OptionalType):
        inner_merged = _merge_non_optional(cond, unwrap_opt(t), unwrap_opt(f))
        if inner_merged is None:
            return None
        return SymVal(
            typ=make_optional(inner_merged.typ),
            val=inner_merged.val,
            length=inner_merged.length,
            has_key=inner_merged.has_key,
            is_none=z3.If(cond, is_none_expr(t), is_none_expr(f)),
            tuple_elems=inner_merged.tuple_elems,
            alias_origins=inner_merged.alias_origins,
        )
    return _merge_non_optional(cond, t, f)


def unwrap_opt(sv: SymVal) -> SymVal:
    """Strip any outer ``OptionalType`` layer(s) while preserving all metadata fields."""
    cur_typ = flatten_optional_type(sv.typ)
    if isinstance(cur_typ, OptionalType):
        return SymVal(
            typ=cur_typ.inner,
            val=sv.val,
            length=sv.length,
            has_key=sv.has_key,
            tuple_elems=sv.tuple_elems,
            alias_origins=sv.alias_origins,
        )
    if cur_typ != sv.typ:
        return SymVal(
            typ=cur_typ,
            val=sv.val,
            length=sv.length,
            has_key=sv.has_key,
            is_none=sv.is_none,
            tuple_elems=sv.tuple_elems,
            alias_origins=sv.alias_origins,
        )
    return sv


def is_none_expr(sv: SymVal) -> Any:
    z3 = require_z3()
    typ = flatten_optional_type(sv.typ)
    if isinstance(typ, NoneType):
        return z3.BoolVal(True)
    if isinstance(typ, OptionalType):
        return sv.is_none
    return z3.BoolVal(False)


def _lookup_module_constant(name: str, mod: ParsedModule) -> ast.expr | None:
    if mod.tree is None or mod.scope is None or name not in mod.scope.immutable_constants:
        return None
    for stmt in mod.tree.body:
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
            t = stmt.targets[0]
            if isinstance(t, ast.Name) and t.id == name:
                return stmt.value
        if (
            isinstance(stmt, ast.AnnAssign)
            and isinstance(stmt.target, ast.Name)
            and stmt.target.id == name
        ):
            return stmt.value
    return None


# ---------------------------------------------------------------------------
# Concrete counterexample extraction from Z3 models
# ---------------------------------------------------------------------------


def extract_symval(model: Any, sv: SymVal, *, max_list_len: int = 12) -> Any:
    """Materialize a concrete Python value from a Z3 ``ModelRef``."""
    z3 = require_z3()
    typ = flatten_optional_type(sv.typ)
    if isinstance(typ, NoneType):
        return None
    if isinstance(typ, EmptyListType):
        return []
    if isinstance(typ, EmptyDictType):
        return {}
    if isinstance(typ, OptionalType):
        ev = model.eval(sv.is_none, model_completion=True)
        if z3.is_true(ev):
            return None
        return extract_symval(model, unwrap_opt(sv), max_list_len=max_list_len)
    if isinstance(typ, IntType):
        ev = model.eval(sv.val, model_completion=True)
        return ev.as_long() if z3.is_int_value(ev) else str(ev)
    if isinstance(typ, BoolType):
        ev = model.eval(sv.val, model_completion=True)
        return z3.is_true(ev)
    if isinstance(typ, FloatType):
        return _extract_fp64(model.eval(sv.val, model_completion=True))
    if isinstance(typ, StrType):
        ev = model.eval(sv.val, model_completion=True)
        try:
            return ev.as_string()
        except Exception:
            return str(ev)
    if isinstance(typ, ListType):
        len_ev = model.eval(sv.length, model_completion=True)
        n = len_ev.as_long() if z3.is_int_value(len_ev) else 0
        shown = max(0, min(n, max_list_len))
        items = [
            extract_symval(model, make_elem_symval(typ.elem, z3.Select(sv.val, z3.IntVal(i))))
            for i in range(shown)
        ]
        if n > max_list_len:
            return f"list(len={n}, prefix={items!r})"
        return items
    if isinstance(typ, DictType):
        len_ev = model.eval(sv.length, model_completion=True)
        n = len_ev.as_long() if z3.is_int_value(len_ev) else 0
        return {} if n == 0 else f"dict(len={n})"
    if isinstance(typ, TupleType) and not typ.homogeneous:
        return tuple(
            extract_symval(model, e, max_list_len=max_list_len) for e in sv.tuple_elems
        )
    return str(sv.val)


def _extract_fp64(ev: Any) -> float:
    """Reconstruct an exact IEEE-754 binary64 float from a Z3 ``FPNumRef``."""
    z3 = require_z3()
    if z3.is_fp_value(ev):
        if ev.isNaN():
            return float("nan")
        if ev.isInf():
            return float("-inf") if ev.isNegative() else float("inf")
        if ev.isZero():
            return -0.0 if ev.isNegative() else 0.0
        sign_bit = 1 if ev.isNegative() else 0
        # Z3 returns the biased 11-bit exponent (0 for subnormals, 1..2046 for normals)
        # and the trailing 52-bit fraction without the implicit leading 1 bit.
        exp_bits = ev.exponent_as_long(biased=True) & 0x7FF
        sig_bits = ev.significand_as_long() & ((1 << 52) - 1)
        bits = (sign_bit << 63) | (exp_bits << 52) | sig_bits
        return struct.unpack(">d", struct.pack(">Q", bits))[0]
    try:
        return float(str(ev))
    except ValueError:
        return 0.0


def extract_inputs(model: Any, param_syms: dict[str, SymVal]) -> dict[str, Any]:
    return {name: extract_symval(model, sv) for name, sv in param_syms.items()}


def _pin_symval_from_model(
    model: Any,
    sv: SymVal,
    out: list[Any],
    *,
    max_list_len: int = 12,
) -> bool:
    """Append exact Z3 equality constraints pinning ``sv`` to its value in ``model``.

    Returns False when ``sv`` cannot be pinned exactly (fail closed).
    """
    z3 = require_z3()
    typ = flatten_optional_type(sv.typ)
    if isinstance(typ, (NoneType, EmptyListType, EmptyDictType)):
        return True
    if isinstance(typ, OptionalType):
        is_none_ev = model.eval(sv.is_none, model_completion=True)
        if z3.is_true(is_none_ev):
            out.append(sv.is_none)
            return True
        if z3.is_false(is_none_ev):
            out.append(z3.Not(sv.is_none))
            return _pin_symval_from_model(
                model, unwrap_opt(sv), out, max_list_len=max_list_len
            )
        return False
    if isinstance(typ, IntType):
        ev = model.eval(sv.val, model_completion=True)
        if not z3.is_int_value(ev):
            return False
        out.append(sv.val == ev)
        return True
    if isinstance(typ, BoolType):
        ev = model.eval(sv.val, model_completion=True)
        if z3.is_true(ev):
            out.append(sv.val)
            return True
        if z3.is_false(ev):
            out.append(z3.Not(sv.val))
            return True
        return False
    if isinstance(typ, FloatType):
        ev = model.eval(sv.val, model_completion=True)
        if not z3.is_fp_value(ev):
            return False
        out.append(sv.val == fp_val_from_python(_extract_fp64(ev)))
        return True
    if isinstance(typ, StrType):
        ev = model.eval(sv.val, model_completion=True)
        if not z3.is_string_value(ev):
            return False
        out.append(sv.val == ev)
        return True
    if isinstance(typ, TupleType) and not typ.homogeneous:
        for elem in sv.tuple_elems:
            if not _pin_symval_from_model(model, elem, out, max_list_len=max_list_len):
                return False
        return True
    if isinstance(typ, ListType):
        len_ev = model.eval(sv.length, model_completion=True)
        if not z3.is_int_value(len_ev):
            return False
        n = len_ev.as_long()
        if n < 0 or n > max_list_len:
            return False
        out.append(sv.length == z3.IntVal(n))
        for i in range(n):
            elem_sv = make_elem_symval(typ.elem, z3.Select(sv.val, z3.IntVal(i)))
            if not _pin_symval_from_model(model, elem_sv, out, max_list_len=max_list_len):
                return False
        return True
    if isinstance(typ, DictType):
        len_ev = model.eval(sv.length, model_completion=True)
        if not z3.is_int_value(len_ev):
            return False
        n = len_ev.as_long()
        if n != 0:
            return False
        out.append(sv.length == z3.IntVal(0))
        if sv.has_key is not None:
            ksort = z3_sort_for_scalar(typ.key)
            if ksort is None:
                return False
            out.append(sv.has_key == z3.K(ksort, z3.BoolVal(False)))
        return True
    return False


def pin_inputs_from_model(
    model: Any,
    param_syms: Mapping[str, SymVal],
    *,
    max_list_len: int = 12,
) -> list[Any] | None:
    """Return exact Z3 constraints pinning all parameters in ``param_syms`` to ``model``.

    Returns ``None`` if any parameter cannot be pinned exactly.
    """
    clauses: list[Any] = []
    for sv in param_syms.values():
        if not _pin_symval_from_model(model, sv, clauses, max_list_len=max_list_len):
            return None
    return clauses
