"""Shared Z3 sort, expression, and exact Python-semantics encoder.

Handles lazy ``z3-solver`` imports (raising :class:`MissingBackendError`),
exact Python floor division/modulo (even for negative divisors), negative
sequence indexing, ``Optional[T]``, IEEE-754 binary64 floats (``FPSort(11, 53)``),
short-circuit boolean path conditions, chained comparisons, and model extraction.
"""

from __future__ import annotations

import ast
import math
import sys
from dataclasses import dataclass, field
from typing import Any

from guarantees.analyzer.ir import (
    BOOL_T,
    FLOAT_T,
    INT_T,
    NONE_T,
    STR_T,
    BoolType,
    DictType,
    FloatType,
    IntType,
    ListType,
    NoneType,
    OptionalType,
    StaticType,
    StrType,
    TupleType,
    parse_type_annotation,
)
from guarantees.analyzer.parser import ParsedFunction, ParsedModule
from guarantees.analyzer.results import MissingBackendError, ReasonCode, SourceLocation
from guarantees.analyzer.stubs import StubRegistry
from guarantees.specs import GuaranteeKind

MAX_FLOAT_INT = int(sys.float_info.max)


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


def fp64_sort() -> Any:
    z3 = require_z3()
    return z3.FPSort(11, 53)


@dataclass(frozen=True)
class SymVal:
    """Tagged symbolic Python value encoded in Z3."""

    typ: StaticType
    val: Any
    length: Any = None
    has_key: Any = None
    is_none: Any = None
    tuple_elems: tuple[SymVal, ...] = ()
    alias_origin: str | None = None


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


@dataclass(frozen=True)
class FloatObligation:
    """IEEE-754 finiteness check (neither NaN nor ±inf) for a float expression."""

    path_cond: Any
    fp_val: Any
    location: SourceLocation
    expr_text: str
    branch_path: tuple[str, ...] = ()
    from_inductive_loop: bool = False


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
    unsupported: list[tuple[ReasonCode, str, SourceLocation, str]] = field(default_factory=list)
    inline_depth: int = 0
    inline_limit: int = 6
    from_inductive_loop: bool = False

    def fresh_name(self, prefix: str) -> str:
        self.counter += 1
        return f"__{prefix}_{self.counter}"

    def add_unsupported(
        self, code: ReasonCode, msg: str, node: ast.AST, suggestion: str
    ) -> None:
        self.unsupported.append((code, msg, SourceLocation.from_node(self.filename, node), suggestion))

    def fresh_sym(
        self,
        name: str,
        typ: StaticType,
        *,
        alias_origin: str | None = None,
    ) -> SymVal | None:
        z3 = require_z3()
        if isinstance(typ, IntType):
            return SymVal(typ=INT_T, val=z3.Int(name))
        if isinstance(typ, BoolType):
            return SymVal(typ=BOOL_T, val=z3.Bool(name))
        if isinstance(typ, FloatType):
            return SymVal(typ=FLOAT_T, val=z3.FP(name, fp64_sort()))
        if isinstance(typ, StrType):
            s = z3.String(name)
            return SymVal(typ=STR_T, val=s, length=z3.Length(s))
        if isinstance(typ, NoneType):
            return SymVal(typ=NONE_T, val=None, is_none=z3.BoolVal(True))
        if isinstance(typ, OptionalType):
            inner = self.fresh_sym(f"{name}__val", typ.inner, alias_origin=alias_origin)
            if inner is None:
                return None
            return SymVal(
                typ=typ,
                val=inner.val,
                length=inner.length,
                has_key=inner.has_key,
                is_none=z3.Bool(f"{name}__is_none"),
                tuple_elems=inner.tuple_elems,
                alias_origin=alias_origin,
            )
        if isinstance(typ, ListType):
            esort = _z3_sort_for_scalar(typ.elem)
            if esort is None:
                return None
            arr = z3.Array(f"{name}__arr", z3.IntSort(), esort)
            length = z3.Int(f"{name}__len")
            self.axioms.append(length >= 0)
            return SymVal(
                typ=typ,
                val=arr,
                length=length,
                alias_origin=alias_origin,
            )
        if isinstance(typ, DictType):
            ksort = _z3_sort_for_scalar(typ.key)
            vsort = _z3_sort_for_scalar(typ.val)
            if ksort is None or vsort is None:
                return None
            has_key = z3.Array(f"{name}__has", ksort, z3.BoolSort())
            vals = z3.Array(f"{name}__val", ksort, vsort)
            length = z3.Int(f"{name}__len")
            self.axioms.append(length >= 0)
            return SymVal(
                typ=typ,
                val=vals,
                has_key=has_key,
                length=length,
                alias_origin=alias_origin,
            )
        if isinstance(typ, TupleType) and not typ.homogeneous:
            elems: list[SymVal] = []
            for i, et in enumerate(typ.elems):
                esv = self.fresh_sym(f"{name}__t{i}", et)
                if esv is None:
                    return None
                elems.append(esv)
            return SymVal(
                typ=typ,
                val=None,
                length=z3.IntVal(len(elems)),
                tuple_elems=tuple(elems),
            )
        return None


def _z3_sort_for_scalar(typ: StaticType) -> Any | None:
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


def truthy_bool(sv: SymVal) -> Any | None:
    """Convert a symbolic value to its Python truthiness Z3 ``Bool``."""
    z3 = require_z3()
    if isinstance(sv.typ, BoolType):
        return sv.val
    if isinstance(sv.typ, IntType):
        return sv.val != 0
    if isinstance(sv.typ, FloatType):
        return z3.Not(z3.fpIsZero(sv.val))
    if isinstance(sv.typ, NoneType):
        return z3.BoolVal(False)
    if isinstance(sv.typ, OptionalType):
        inner = SymVal(typ=sv.typ.inner, val=sv.val, length=sv.length, tuple_elems=sv.tuple_elems)
        ib = truthy_bool(inner)
        if ib is None:
            return None
        return z3.And(z3.Not(sv.is_none), ib)
    if isinstance(sv.typ, (ListType, DictType, StrType, TupleType)) and sv.length is not None:
        return sv.length > 0
    return None


def _as_fp(
    sv: SymVal,
    ctx: EncodeContext,
    path_cond: Any,
    node: ast.AST,
    branch_path: tuple[str, ...],
    record_checks: bool,
) -> Any | None:
    z3 = require_z3()
    if isinstance(sv.typ, FloatType):
        return sv.val
    if isinstance(sv.typ, IntType):
        if record_checks:
            overflow_cond = z3.Or(sv.val > MAX_FLOAT_INT, sv.val < -MAX_FLOAT_INT)
            ctx.obligations.append(
                SafetyObligation(
                    exc_type="OverflowError",
                    reason_code=ReasonCode.OVERFLOW_ERROR,
                    path_cond=path_cond,
                    trigger_cond=overflow_cond,
                    location=SourceLocation.from_node(ctx.filename, node),
                    message=f"int-to-float conversion overflows IEEE-754 double in `{ast.unparse(node)}`",
                    branch_path=branch_path,
                    from_inductive_loop=ctx.from_inductive_loop,
                )
            )
        return int_to_fp64(sv.val)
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
    """Symbolically encode Python AST expression ``node`` under ``path_cond``."""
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
            if math.isnan(v):
                fp = z3.fpNaN(fp64_sort())
            elif math.isinf(v):
                fp = z3.fpPlusInfinity(fp64_sort()) if v > 0 else z3.fpMinusInfinity(fp64_sort())
            elif v == 0.0 and math.copysign(1.0, v) < 0:
                fp = z3.fpMinusZero(fp64_sort())
            else:
                fp = z3.FPVal(v, fp64_sort())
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
            return env[node.id]
        # Immutable module-level constant lookup
        const_val = _lookup_module_constant(node.id, ctx.module)
        if const_val is not None:
            return encode_expr(
                const_val, env, ctx, path_cond, branch_path=branch_path, record_checks=record_checks
            )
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
            return SymVal(typ=BOOL_T, val=z3.Not(b)) if b is not None else None
        if isinstance(node.op, ast.UAdd):
            if isinstance(op_sv.typ, (IntType, FloatType)):
                return op_sv
        if isinstance(node.op, ast.USub):
            if isinstance(op_sv.typ, IntType):
                return SymVal(typ=INT_T, val=-op_sv.val)
            if isinstance(op_sv.typ, FloatType):
                res = z3.fpNeg(op_sv.val)
                if record_checks:
                    ctx.float_obligations.append(
                        FloatObligation(path_cond, res, loc, ast.unparse(node), branch_path, ctx.from_inductive_loop)
                    )
                return SymVal(typ=FLOAT_T, val=res)
        if isinstance(node.op, ast.Invert) and isinstance(op_sv.typ, IntType):
            # In Python two's complement infinite-width ints, ~x == -(x + 1).
            return SymVal(typ=INT_T, val=-(op_sv.val + 1))
        ctx.add_unsupported(
            ReasonCode.UNSUPPORTED_CONSTRUCT,
            f"Unsupported unary operator `{ast.unparse(node)}`.",
            node,
            "Simplify the unary operation.",
        )
        return None

    if isinstance(node, ast.BoolOp):
        is_and = isinstance(node.op, ast.And)
        sub_path = path_cond
        bool_parts: list[Any] = []
        for idx, sub in enumerate(node.values):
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
            bv = truthy_bool(sv)
            if bv is None:
                ctx.add_unsupported(
                    ReasonCode.UNSUPPORTED_CONSTRUCT,
                    f"Cannot encode truthiness of `{ast.unparse(sub)}`.",
                    sub,
                    "Use an explicit boolean comparison.",
                )
                return None
            bool_parts.append(bv)
            if idx < len(node.values) - 1:
                sub_path = z3.And(sub_path, bv if is_and else z3.Not(bv))
        combined = z3.And(*bool_parts) if is_and else z3.Or(*bool_parts)
        return SymVal(typ=BOOL_T, val=combined)

    if isinstance(node, ast.IfExp):
        test_sv = encode_expr(
            node.test, env, ctx, path_cond, branch_path=branch_path, record_checks=record_checks, inline_fn_cb=inline_fn_cb
        )
        if test_sv is None:
            return None
        tb = truthy_bool(test_sv)
        if tb is None:
            return None
        body_sv = encode_expr(
            node.body,
            env,
            ctx,
            z3.And(path_cond, tb),
            branch_path=(*branch_path, f"({ast.unparse(node.test)})[T]"),
            record_checks=record_checks,
            inline_fn_cb=inline_fn_cb,
        )
        else_sv = encode_expr(
            node.orelse,
            env,
            ctx,
            z3.And(path_cond, z3.Not(tb)),
            branch_path=(*branch_path, f"({ast.unparse(node.test)})[F]"),
            record_checks=record_checks,
            inline_fn_cb=inline_fn_cb,
        )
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

    if isinstance(node, ast.BinOp):
        return _encode_binop(node, env, ctx, path_cond, branch_path, record_checks, inline_fn_cb)

    if isinstance(node, ast.Compare):
        return _encode_compare(node, env, ctx, path_cond, branch_path, record_checks, inline_fn_cb)

    if isinstance(node, ast.Subscript):
        return _encode_subscript(node, env, ctx, path_cond, branch_path, record_checks, inline_fn_cb)

    if isinstance(node, ast.Attribute):
        recv = encode_expr(
            node.value, env, ctx, path_cond, branch_path=branch_path, record_checks=record_checks, inline_fn_cb=inline_fn_cb
        )
        if recv is None:
            return None
        if isinstance(recv.typ, NoneType) or isinstance(recv.typ, OptionalType):
            if record_checks:
                trig = z3.BoolVal(True) if isinstance(recv.typ, NoneType) else recv.is_none
                ctx.obligations.append(
                    SafetyObligation(
                        exc_type="AttributeError",
                        reason_code=ReasonCode.NONE_DEREFERENCE,
                        path_cond=path_cond,
                        trigger_cond=trig,
                        location=loc,
                        message=f"possible None dereference on `{ast.unparse(node)}`",
                        branch_path=branch_path,
                        from_inductive_loop=ctx.from_inductive_loop,
                    )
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
        elems_sv: list[SymVal] = []
        for e in node.elts:
            esv = encode_expr(
                e, env, ctx, path_cond, branch_path=branch_path, record_checks=record_checks, inline_fn_cb=inline_fn_cb
            )
            if esv is None:
                return None
            elems_sv.append(esv)
        if not elems_sv:
            arr = z3.K(z3.IntSort(), z3.IntVal(0))
            return SymVal(typ=ListType(INT_T), val=arr, length=z3.IntVal(0))
        etyp = elems_sv[0].typ
        esort = _z3_sort_for_scalar(etyp)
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
        return SymVal(typ=ListType(etyp), val=arr, length=z3.IntVal(len(elems_sv)))

    if isinstance(node, ast.Tuple):
        t_elems: list[SymVal] = []
        for e in node.elts:
            esv = encode_expr(
                e, env, ctx, path_cond, branch_path=branch_path, record_checks=record_checks, inline_fn_cb=inline_fn_cb
            )
            if esv is None:
                return None
            t_elems.append(esv)
        return SymVal(
            typ=TupleType(elems=tuple(e.typ for e in t_elems)),
            val=None,
            length=z3.IntVal(len(t_elems)),
            tuple_elems=tuple(t_elems),
        )

    if isinstance(node, ast.Dict):
        if not node.keys:
            return SymVal(
                typ=DictType(STR_T, INT_T),
                val=z3.K(z3.StringSort(), z3.IntVal(0)),
                has_key=z3.K(z3.StringSort(), z3.BoolVal(False)),
                length=z3.IntVal(0),
            )
        k_svs: list[SymVal] = []
        v_svs: list[SymVal] = []
        for k, v in zip(node.keys, node.values):
            if k is None:
                ctx.add_unsupported(
                    ReasonCode.UNSUPPORTED_CONSTRUCT, "Dict unpacking `{**d}` is unsupported.", node, "Build dict explicitly."
                )
                return None
            ksv = encode_expr(k, env, ctx, path_cond, branch_path=branch_path, record_checks=record_checks, inline_fn_cb=inline_fn_cb)
            vsv = encode_expr(v, env, ctx, path_cond, branch_path=branch_path, record_checks=record_checks, inline_fn_cb=inline_fn_cb)
            if ksv is None or vsv is None:
                return None
            k_svs.append(ksv)
            v_svs.append(vsv)
        ksort = _z3_sort_for_scalar(k_svs[0].typ)
        vsort = _z3_sort_for_scalar(v_svs[0].typ)
        if ksort is None or vsort is None:
            return None
        has_k = z3.K(ksort, z3.BoolVal(False))
        vals = z3.Array(ctx.fresh_name("dict"), ksort, vsort)
        length = z3.IntVal(0)
        for ksv, vsv in zip(k_svs, v_svs):
            length = z3.If(z3.Select(has_k, ksv.val), length, length + 1)
            has_k = z3.Store(has_k, ksv.val, z3.BoolVal(True))
            vals = z3.Store(vals, ksv.val, vsv.val)
        return SymVal(
            typ=DictType(k_svs[0].typ, v_svs[0].typ),
            val=vals,
            has_key=has_k,
            length=length,
        )

    if isinstance(node, ast.Call):
        return _encode_call(node, env, ctx, path_cond, branch_path, record_checks, inline_fn_cb)

    ctx.add_unsupported(
        ReasonCode.UNSUPPORTED_CONSTRUCT,
        f"Expression `{ast.unparse(node)}` is outside the SMT-verifiable fragment.",
        node,
        "Rewrite using arithmetic, comparisons, conditionals, or annotated helper calls.",
    )
    return None


def _encode_binop(
    node: ast.BinOp,
    env: dict[str, SymVal],
    ctx: EncodeContext,
    path_cond: Any,
    branch_path: tuple[str, ...],
    record_checks: bool,
    inline_fn_cb: Any,
) -> SymVal | None:
    z3 = require_z3()
    loc = SourceLocation.from_node(ctx.filename, node)
    lsv = encode_expr(node.left, env, ctx, path_cond, branch_path=branch_path, record_checks=record_checks, inline_fn_cb=inline_fn_cb)
    rsv = encode_expr(node.right, env, ctx, path_cond, branch_path=branch_path, record_checks=record_checks, inline_fn_cb=inline_fn_cb)
    if lsv is None or rsv is None:
        return None

    # Optional None operand triggers TypeError!
    for side, side_node in ((lsv, node.left), (rsv, node.right)):
        if isinstance(side.typ, (NoneType, OptionalType)):
            if record_checks:
                trig = z3.BoolVal(True) if isinstance(side.typ, NoneType) else side.is_none
                ctx.obligations.append(
                    SafetyObligation(
                        exc_type="TypeError",
                        reason_code=ReasonCode.NONE_DEREFERENCE,
                        path_cond=path_cond,
                        trigger_cond=trig,
                        location=loc,
                        message=f"operand `{ast.unparse(side_node)}` may be None in `{ast.unparse(node)}`",
                        branch_path=branch_path,
                        from_inductive_loop=ctx.from_inductive_loop,
                    )
                )
            if isinstance(side.typ, NoneType):
                return None

    l_unw = _unwrap_opt(lsv)
    r_unw = _unwrap_opt(rsv)

    # String concatenation
    if isinstance(node.op, ast.Add) and isinstance(l_unw.typ, StrType) and isinstance(r_unw.typ, StrType):
        cat = z3.Concat(l_unw.val, r_unw.val)
        return SymVal(typ=STR_T, val=cat, length=z3.Length(cat))

    # Float arithmetic (IEEE-754 binary64)
    if isinstance(l_unw.typ, FloatType) or isinstance(r_unw.typ, FloatType) or isinstance(node.op, ast.Div):
        lf = _as_fp(l_unw, ctx, path_cond, node.left, branch_path, record_checks)
        rf = _as_fp(r_unw, ctx, path_cond, node.right, branch_path, record_checks)
        if lf is None or rf is None:
            ctx.add_unsupported(ReasonCode.UNSUPPORTED_CONSTRUCT, f"Unsupported float op `{ast.unparse(node)}`.", node, "Use numeric operands.")
            return None
        rm = z3.RNE()
        if isinstance(node.op, ast.Add):
            res = z3.fpAdd(rm, lf, rf)
        elif isinstance(node.op, ast.Sub):
            res = z3.fpSub(rm, lf, rf)
        elif isinstance(node.op, ast.Mult):
            res = z3.fpMul(rm, lf, rf)
        elif isinstance(node.op, ast.Div):
            if record_checks:
                div_zero = (r_unw.val == 0) if isinstance(r_unw.typ, IntType) else z3.fpIsZero(rf)
                ctx.obligations.append(
                    SafetyObligation(
                        exc_type="ZeroDivisionError",
                        reason_code=ReasonCode.DIVISION_BY_ZERO,
                        path_cond=path_cond,
                        trigger_cond=div_zero,
                        location=loc,
                        message=f"ZeroDivisionError on line {loc.line}",
                        branch_path=branch_path,
                        from_inductive_loop=ctx.from_inductive_loop,
                    )
                )
            res = z3.fpDiv(rm, lf, rf)
            if record_checks:
                # Only check NaN/Inf along paths that did NOT already raise ZeroDivisionError!
                nz = (r_unw.val != 0) if isinstance(r_unw.typ, IntType) else z3.Not(z3.fpIsZero(rf))
                ctx.float_obligations.append(
                    FloatObligation(z3.And(path_cond, nz), res, loc, ast.unparse(node), branch_path, ctx.from_inductive_loop)
                )
            return SymVal(typ=FLOAT_T, val=res)
        else:
            ctx.add_unsupported(
                ReasonCode.UNSUPPORTED_CONSTRUCT,
                f"Float operator `{type(node.op).__name__}` in `{ast.unparse(node)}` is outside IEEE-754 SMT encoding.",
                node,
                "Use +, -, *, / or math.sqrt for float SMT proofs.",
            )
            return None
        if record_checks:
            ctx.float_obligations.append(
                FloatObligation(path_cond, res, loc, ast.unparse(node), branch_path, ctx.from_inductive_loop)
            )
        return SymVal(typ=FLOAT_T, val=res)

    # Exact arbitrary-precision Python integer arithmetic
    if isinstance(l_unw.typ, IntType) and isinstance(r_unw.typ, IntType):
        a, b = l_unw.val, r_unw.val
        if isinstance(node.op, ast.Add):
            return SymVal(typ=INT_T, val=a + b)
        if isinstance(node.op, ast.Sub):
            return SymVal(typ=INT_T, val=a - b)
        if isinstance(node.op, ast.Mult):
            return SymVal(typ=INT_T, val=a * b)
        if isinstance(node.op, ast.FloorDiv):
            if record_checks:
                ctx.obligations.append(
                    SafetyObligation(
                        exc_type="ZeroDivisionError",
                        reason_code=ReasonCode.DIVISION_BY_ZERO,
                        path_cond=path_cond,
                        trigger_cond=(b == 0),
                        location=loc,
                        message=f"ZeroDivisionError on line {loc.line}",
                        branch_path=branch_path,
                        from_inductive_loop=ctx.from_inductive_loop,
                    )
                )
            return SymVal(typ=INT_T, val=py_floordiv(a, b))
        if isinstance(node.op, ast.Mod):
            if record_checks:
                ctx.obligations.append(
                    SafetyObligation(
                        exc_type="ZeroDivisionError",
                        reason_code=ReasonCode.DIVISION_BY_ZERO,
                        path_cond=path_cond,
                        trigger_cond=(b == 0),
                        location=loc,
                        message=f"ZeroDivisionError on line {loc.line}",
                        branch_path=branch_path,
                        from_inductive_loop=ctx.from_inductive_loop,
                    )
                )
            return SymVal(typ=INT_T, val=py_mod(a, b))
        if isinstance(node.op, ast.Pow):
            if isinstance(node.right, ast.Constant) and isinstance(node.right.value, int) and not isinstance(node.right.value, bool):
                exp = node.right.value
                if exp == 0:
                    return SymVal(typ=INT_T, val=z3.IntVal(1))
                if 1 <= exp <= 8:
                    acc = a
                    for _ in range(exp - 1):
                        acc = acc * a
                    return SymVal(typ=INT_T, val=acc)
                if exp < 0:
                    if record_checks:
                        ctx.obligations.append(
                            SafetyObligation(
                                exc_type="ZeroDivisionError",
                                reason_code=ReasonCode.DIVISION_BY_ZERO,
                                path_cond=path_cond,
                                trigger_cond=(a == 0),
                                location=loc,
                                message=f"ZeroDivisionError: 0 raised to negative power {exp} on line {loc.line}",
                                branch_path=branch_path,
                                from_inductive_loop=ctx.from_inductive_loop,
                            )
                        )
                    return SymVal(typ=FLOAT_T, val=z3.FP(ctx.fresh_name("powf"), fp64_sort()))
            ctx.add_unsupported(
                ReasonCode.UNSUPPORTED_CONSTRUCT,
                f"Non-constant or large exponent in `{ast.unparse(node)}`.",
                node,
                "Use small constant integer exponents (0..8) for exact SMT reasoning.",
            )
            return None
        if isinstance(node.op, (ast.LShift, ast.RShift)):
            if record_checks:
                ctx.obligations.append(
                    SafetyObligation(
                        exc_type="ValueError",
                        reason_code=ReasonCode.DOMAIN_ERROR,
                        path_cond=path_cond,
                        trigger_cond=(b < 0),
                        location=loc,
                        message=f"ValueError: negative shift count on line {loc.line}",
                        branch_path=branch_path,
                        from_inductive_loop=ctx.from_inductive_loop,
                    )
                )
            if isinstance(node.right, ast.Constant) and isinstance(node.right.value, int) and 0 <= node.right.value <= 62:
                factor = 1 << node.right.value
                if isinstance(node.op, ast.LShift):
                    return SymVal(typ=INT_T, val=a * factor)
                return SymVal(typ=INT_T, val=py_floordiv(a, z3.IntVal(factor)))
            ctx.add_unsupported(
                ReasonCode.UNSUPPORTED_CONSTRUCT,
                f"Variable bit shift `{ast.unparse(node)}` is outside linear integer SMT encoding.",
                node,
                "Use constant shift counts or floor division/multiplication.",
            )
            return None
        if isinstance(node.op, (ast.BitAnd, ast.BitOr, ast.BitXor)):
            # Exact constant masks for common constant-time bitwise ops (e.g. x & 1, x ^ y via 64-bit?).
            if isinstance(node.op, ast.BitAnd) and isinstance(node.right, ast.Constant) and isinstance(node.right.value, int) and node.right.value >= 0:
                mask = node.right.value
                if mask == 0:
                    return SymVal(typ=INT_T, val=z3.IntVal(0))
                if (mask & (mask + 1)) == 0:
                    return SymVal(typ=INT_T, val=py_mod(a, z3.IntVal(mask + 1)))
            if isinstance(node.op, ast.BitXor) and isinstance(node.left, ast.Name) and isinstance(node.right, ast.Name) and node.left.id == node.right.id:
                return SymVal(typ=INT_T, val=z3.IntVal(0))
            ctx.add_unsupported(
                ReasonCode.UNSUPPORTED_CONSTRUCT,
                f"Bitwise operator `{ast.unparse(node)}` on unbounded Python ints is outside exact IntSort encoding.",
                node,
                "Use integer arithmetic/modulo or power-of-two bitmasks `(2^k - 1)`.",
            )
            return None

    # Bool bitwise ops (exact!)
    if isinstance(l_unw.typ, BoolType) and isinstance(r_unw.typ, BoolType):
        if isinstance(node.op, ast.BitAnd):
            return SymVal(typ=BOOL_T, val=z3.And(l_unw.val, r_unw.val))
        if isinstance(node.op, ast.BitOr):
            return SymVal(typ=BOOL_T, val=z3.Or(l_unw.val, r_unw.val))
        if isinstance(node.op, ast.BitXor):
            return SymVal(typ=BOOL_T, val=z3.Xor(l_unw.val, r_unw.val))

    ctx.add_unsupported(
        ReasonCode.UNSUPPORTED_CONSTRUCT,
        f"Binary operation `{ast.unparse(node)}` is unsupported for SMT.",
        node,
        "Restrict operators to typed int, float, bool, or str.",
    )
    return None


def _encode_compare(
    node: ast.Compare,
    env: dict[str, SymVal],
    ctx: EncodeContext,
    path_cond: Any,
    branch_path: tuple[str, ...],
    record_checks: bool,
    inline_fn_cb: Any,
) -> SymVal | None:
    """Encode chained comparisons evaluating each operand ONCE and short-circuiting."""
    z3 = require_z3()
    left_sv = encode_expr(
        node.left, env, ctx, path_cond, branch_path=branch_path, record_checks=record_checks, inline_fn_cb=inline_fn_cb
    )
    if left_sv is None:
        return None
    sub_path = path_cond
    clauses: list[Any] = []
    for idx, (op, comp_node) in enumerate(zip(node.ops, node.comparators)):
        right_sv = encode_expr(
            comp_node, env, ctx, sub_path, branch_path=branch_path, record_checks=record_checks, inline_fn_cb=inline_fn_cb
        )
        if right_sv is None:
            return None
        clause = _single_compare(op, left_sv, right_sv, node, ctx, sub_path, branch_path, record_checks)
        if clause is None:
            return None
        clauses.append(clause)
        if idx < len(node.ops) - 1:
            sub_path = z3.And(sub_path, clause)
        left_sv = right_sv
    return SymVal(typ=BOOL_T, val=clauses[0] if len(clauses) == 1 else z3.And(*clauses))


def _single_compare(
    op: ast.cmpop,
    lsv: SymVal,
    rsv: SymVal,
    node: ast.AST,
    ctx: EncodeContext,
    path_cond: Any,
    branch_path: tuple[str, ...],
    record_checks: bool,
) -> Any | None:
    z3 = require_z3()
    # `is None` / `is not None` / `== None` / `!= None`
    if isinstance(op, (ast.Is, ast.IsNot, ast.Eq, ast.NotEq)):
        if isinstance(rsv.typ, NoneType):
            is_n = _is_none_expr(lsv)
            return is_n if isinstance(op, (ast.Is, ast.Eq)) else z3.Not(is_n)
        if isinstance(lsv.typ, NoneType):
            is_n = _is_none_expr(rsv)
            return is_n if isinstance(op, (ast.Is, ast.Eq)) else z3.Not(is_n)
        if isinstance(lsv.typ, OptionalType) and isinstance(rsv.typ, OptionalType):
            both_none = z3.And(lsv.is_none, rsv.is_none)
            inner_eq = _single_compare(
                ast.Eq(), _unwrap_opt(lsv), _unwrap_opt(rsv), node, ctx, path_cond, branch_path, record_checks
            )
            if inner_eq is None:
                return None
            eq = z3.Or(both_none, z3.And(z3.Not(lsv.is_none), z3.Not(rsv.is_none), inner_eq))
            return eq if isinstance(op, (ast.Is, ast.Eq)) else z3.Not(eq)
        if isinstance(lsv.typ, OptionalType):
            inner_eq = _single_compare(ast.Eq(), _unwrap_opt(lsv), rsv, node, ctx, path_cond, branch_path, record_checks)
            if inner_eq is None:
                return None
            eq = z3.And(z3.Not(lsv.is_none), inner_eq)
            return eq if isinstance(op, (ast.Is, ast.Eq)) else z3.Not(eq)
        if isinstance(rsv.typ, OptionalType):
            inner_eq = _single_compare(ast.Eq(), lsv, _unwrap_opt(rsv), node, ctx, path_cond, branch_path, record_checks)
            if inner_eq is None:
                return None
            eq = z3.And(z3.Not(rsv.is_none), inner_eq)
            return eq if isinstance(op, (ast.Is, ast.Eq)) else z3.Not(eq)

    # Membership `k in dict` / `x in list` / `s in str`
    if isinstance(op, (ast.In, ast.NotIn)):
        if isinstance(rsv.typ, DictType) and rsv.has_key is not None and lsv.typ == rsv.typ.key:
            member = z3.Select(rsv.has_key, lsv.val)
            return member if isinstance(op, ast.In) else z3.Not(member)
        if isinstance(rsv.typ, StrType) and isinstance(lsv.typ, StrType):
            member = z3.Contains(rsv.val, lsv.val)
            return member if isinstance(op, ast.In) else z3.Not(member)
        if isinstance(rsv.typ, ListType) and lsv.typ == rsv.typ.elem:
            idx = z3.Int(ctx.fresh_name("in_idx"))
            member = z3.Exists(
                [idx], z3.And(idx >= 0, idx < rsv.length, z3.Select(rsv.val, idx) == lsv.val)
            )
            return member if isinstance(op, ast.In) else z3.Not(member)
        if isinstance(rsv.typ, TupleType) and not rsv.typ.homogeneous:
            checks = []
            for el in rsv.tuple_elems:
                c = _single_compare(ast.Eq(), lsv, el, node, ctx, path_cond, branch_path, record_checks)
                if c is None:
                    return None
                checks.append(c)
            member = z3.Or(*checks) if checks else z3.BoolVal(False)
            return member if isinstance(op, ast.In) else z3.Not(member)
        ctx.add_unsupported(ReasonCode.UNSUPPORTED_CONSTRUCT, f"Membership `{ast.unparse(node)}` unsupported.", node, "Check typed dict/list/str/tuple membership.")
        return None

    # Float comparisons (IEEE-754: NaN compares False for ==, <, <=, >, >= and True for !=)
    if isinstance(lsv.typ, FloatType) or isinstance(rsv.typ, FloatType):
        lf = _as_fp(lsv, ctx, path_cond, node, branch_path, record_checks)
        rf = _as_fp(rsv, ctx, path_cond, node, branch_path, record_checks)
        if lf is None or rf is None:
            return None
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

    # Int comparisons
    if isinstance(lsv.typ, IntType) and isinstance(rsv.typ, IntType):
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

    # Bool / Str equality & ordering
    if isinstance(lsv.typ, BoolType) and isinstance(rsv.typ, BoolType):
        if isinstance(op, (ast.Eq, ast.Is)):
            return lsv.val == rsv.val
        if isinstance(op, (ast.NotEq, ast.IsNot)):
            return lsv.val != rsv.val
        li = z3.If(lsv.val, z3.IntVal(1), z3.IntVal(0))
        ri = z3.If(rsv.val, z3.IntVal(1), z3.IntVal(0))
        return _single_compare(op, SymVal(INT_T, li), SymVal(INT_T, ri), node, ctx, path_cond, branch_path, record_checks)

    if isinstance(lsv.typ, StrType) and isinstance(rsv.typ, StrType):
        if isinstance(op, ast.Eq):
            return lsv.val == rsv.val
        if isinstance(op, ast.NotEq):
            return lsv.val != rsv.val

    if isinstance(lsv.typ, TupleType) and isinstance(rsv.typ, TupleType):
        if not lsv.typ.homogeneous and not rsv.typ.homogeneous and len(lsv.tuple_elems) == len(rsv.tuple_elems):
            if isinstance(op, (ast.Eq, ast.NotEq)):
                eqs = [
                    _single_compare(ast.Eq(), a, b, node, ctx, path_cond, branch_path, record_checks)
                    for a, b in zip(lsv.tuple_elems, rsv.tuple_elems)
                ]
                if any(e is None for e in eqs):
                    return None
                all_eq = z3.And(*eqs) if eqs else z3.BoolVal(True)
                return all_eq if isinstance(op, ast.Eq) else z3.Not(all_eq)

    if isinstance(lsv.typ, ListType) and isinstance(rsv.typ, ListType) and lsv.typ == rsv.typ:
        if isinstance(op, (ast.Eq, ast.NotEq)):
            i = z3.Int(ctx.fresh_name("eq_i"))
            all_eq = z3.And(
                lsv.length == rsv.length,
                z3.ForAll([i], z3.Implies(z3.And(i >= 0, i < lsv.length), z3.Select(lsv.val, i) == z3.Select(rsv.val, i))),
            )
            return all_eq if isinstance(op, ast.Eq) else z3.Not(all_eq)

    ctx.add_unsupported(
        ReasonCode.UNSUPPORTED_CONSTRUCT,
        f"Comparison `{ast.unparse(node)}` is outside the SMT-verifiable fragment.",
        node,
        "Compare matching typed scalar values.",
    )
    return None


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
    base_sv = encode_expr(
        node.value, env, ctx, path_cond, branch_path=branch_path, record_checks=record_checks, inline_fn_cb=inline_fn_cb
    )
    if base_sv is None:
        return None
    if isinstance(base_sv.typ, (NoneType, OptionalType)):
        if record_checks:
            trig = z3.BoolVal(True) if isinstance(base_sv.typ, NoneType) else base_sv.is_none
            ctx.obligations.append(
                SafetyObligation(
                    exc_type="TypeError",
                    reason_code=ReasonCode.NONE_DEREFERENCE,
                    path_cond=path_cond,
                    trigger_cond=trig,
                    location=loc,
                    message=f"possible None subscript `{ast.unparse(node)}` on line {loc.line}",
                    branch_path=branch_path,
                    from_inductive_loop=ctx.from_inductive_loop,
                )
            )
        if isinstance(base_sv.typ, NoneType):
            return None
        base_sv = _unwrap_opt(base_sv)

    if isinstance(node.slice, ast.Slice):
        ctx.add_unsupported(
            ReasonCode.UNSUPPORTED_CONSTRUCT,
            f"Slice `{ast.unparse(node)}` is not bit-precisely modeled in SMT.",
            node,
            "Index elements directly inside a bounded loop when proving element properties.",
        )
        return None

    idx_sv = encode_expr(
        node.slice, env, ctx, path_cond, branch_path=branch_path, record_checks=record_checks, inline_fn_cb=inline_fn_cb
    )
    if idx_sv is None:
        return None

    if isinstance(base_sv.typ, ListType) and isinstance(idx_sv.typ, IntType):
        if record_checks:
            oob = z3.Or(idx_sv.val < -base_sv.length, idx_sv.val >= base_sv.length)
            ctx.obligations.append(
                SafetyObligation(
                    exc_type="IndexError",
                    reason_code=ReasonCode.INDEX_OUT_OF_BOUNDS,
                    path_cond=path_cond,
                    trigger_cond=oob,
                    location=loc,
                    message=f"IndexError on `{ast.unparse(node)}` at line {loc.line}",
                    branch_path=branch_path,
                    from_inductive_loop=ctx.from_inductive_loop,
                )
            )
        eff = z3.If(idx_sv.val < 0, base_sv.length + idx_sv.val, idx_sv.val)
        return SymVal(typ=base_sv.typ.elem, val=z3.Select(base_sv.val, eff))

    if isinstance(base_sv.typ, StrType) and isinstance(idx_sv.typ, IntType):
        if record_checks:
            oob = z3.Or(idx_sv.val < -base_sv.length, idx_sv.val >= base_sv.length)
            ctx.obligations.append(
                SafetyObligation(
                    exc_type="IndexError",
                    reason_code=ReasonCode.INDEX_OUT_OF_BOUNDS,
                    path_cond=path_cond,
                    trigger_cond=oob,
                    location=loc,
                    message=f"IndexError on string `{ast.unparse(node)}` at line {loc.line}",
                    branch_path=branch_path,
                    from_inductive_loop=ctx.from_inductive_loop,
                )
            )
        eff = z3.If(idx_sv.val < 0, base_sv.length + idx_sv.val, idx_sv.val)
        ch = z3.SubString(base_sv.val, eff, z3.IntVal(1))
        return SymVal(typ=STR_T, val=ch, length=z3.IntVal(1))

    if isinstance(base_sv.typ, DictType) and base_sv.has_key is not None and idx_sv.typ == base_sv.typ.key:
        if record_checks:
            missing = z3.Not(z3.Select(base_sv.has_key, idx_sv.val))
            ctx.obligations.append(
                SafetyObligation(
                    exc_type="KeyError",
                    reason_code=ReasonCode.KEY_ERROR,
                    path_cond=path_cond,
                    trigger_cond=missing,
                    location=loc,
                    message=f"KeyError on `{ast.unparse(node)}` at line {loc.line}",
                    branch_path=branch_path,
                    from_inductive_loop=ctx.from_inductive_loop,
                )
            )
        return SymVal(typ=base_sv.typ.val, val=z3.Select(base_sv.val, idx_sv.val))

    if isinstance(base_sv.typ, TupleType) and not base_sv.typ.homogeneous and isinstance(node.slice, ast.Constant) and isinstance(node.slice.value, int):
        n = len(base_sv.tuple_elems)
        i = node.slice.value
        if i < -n or i >= n:
            if record_checks:
                ctx.obligations.append(
                    SafetyObligation(
                        exc_type="IndexError",
                        reason_code=ReasonCode.INDEX_OUT_OF_BOUNDS,
                        path_cond=path_cond,
                        trigger_cond=z3.BoolVal(True),
                        location=loc,
                        message=f"IndexError: tuple index {i} out of range (len={n}) at line {loc.line}",
                        branch_path=branch_path,
                        from_inductive_loop=ctx.from_inductive_loop,
                    )
                )
            return None
        return base_sv.tuple_elems[i]

    ctx.add_unsupported(
        ReasonCode.UNSUPPORTED_CONSTRUCT,
        f"Subscript `{ast.unparse(node)}` is outside SMT encoding.",
        node,
        "Annotate container element/key types explicitly.",
    )
    return None


def _encode_call(
    node: ast.Call,
    env: dict[str, SymVal],
    ctx: EncodeContext,
    path_cond: Any,
    branch_path: tuple[str, ...],
    record_checks: bool,
    inline_fn_cb: Any,
) -> SymVal | None:
    z3 = require_z3()
    loc = SourceLocation.from_node(ctx.filename, node)
    scope = ctx.module.scope
    assert scope is not None
    ref = scope.resolve_call(node.func, id(ctx.caller.node))
    canon = ref.canonical

    # Builtin quantifiers `all(P(i) for i in range(...))` / `any(...)`
    if canon in ("builtins.all", "builtins.any") and len(node.args) == 1 and isinstance(node.args[0], ast.GeneratorExp):
        return _encode_quantifier(canon == "builtins.all", node.args[0], env, ctx, path_cond)

    if canon == "builtins.len" and len(node.args) == 1:
        arg_sv = encode_expr(node.args[0], env, ctx, path_cond, branch_path=branch_path, record_checks=record_checks, inline_fn_cb=inline_fn_cb)
        if arg_sv is not None and arg_sv.length is not None:
            if isinstance(arg_sv.typ, OptionalType) and record_checks:
                ctx.obligations.append(
                    SafetyObligation(
                        exc_type="TypeError",
                        reason_code=ReasonCode.NONE_DEREFERENCE,
                        path_cond=path_cond,
                        trigger_cond=arg_sv.is_none,
                        location=loc,
                        message=f"TypeError: object of type None has no len() at line {loc.line}",
                        branch_path=branch_path,
                        from_inductive_loop=ctx.from_inductive_loop,
                    )
                )
            return SymVal(typ=INT_T, val=arg_sv.length)
        return None

    if canon == "builtins.abs" and len(node.args) == 1:
        arg_sv = encode_expr(node.args[0], env, ctx, path_cond, branch_path=branch_path, record_checks=record_checks, inline_fn_cb=inline_fn_cb)
        if arg_sv is None:
            return None
        if isinstance(arg_sv.typ, IntType):
            return SymVal(typ=INT_T, val=z3.If(arg_sv.val < 0, -arg_sv.val, arg_sv.val))
        if isinstance(arg_sv.typ, FloatType):
            res = z3.fpAbs(arg_sv.val)
            if record_checks:
                ctx.float_obligations.append(FloatObligation(path_cond, res, loc, ast.unparse(node), branch_path, ctx.from_inductive_loop))
            return SymVal(typ=FLOAT_T, val=res)

    if canon in ("builtins.min", "builtins.max") and len(node.args) >= 2:
        args_sv = [encode_expr(a, env, ctx, path_cond, branch_path=branch_path, record_checks=record_checks, inline_fn_cb=inline_fn_cb) for a in node.args]
        if any(a is None for a in args_sv):
            return None
        non_none = [a for a in args_sv if a is not None]
        is_min = canon == "builtins.min"
        if all(isinstance(a.typ, IntType) for a in non_none):
            acc = non_none[0].val
            for item in non_none[1:]:
                acc = z3.If(item.val < acc, item.val, acc) if is_min else z3.If(item.val > acc, item.val, acc)
            return SymVal(typ=INT_T, val=acc)
        if all(isinstance(a.typ, (IntType, FloatType)) for a in non_none):
            fps = [_as_fp(a, ctx, path_cond, node, branch_path, record_checks) for a in non_none]
            if any(f is None for f in fps):
                return None
            acc = fps[0]
            for item in fps[1:]:
                acc = z3.fpMin(acc, item) if is_min else z3.fpMax(acc, item)
            return SymVal(typ=FLOAT_T, val=acc)

    if canon == "builtins.int" and len(node.args) == 1:
        a = encode_expr(node.args[0], env, ctx, path_cond, branch_path=branch_path, record_checks=record_checks, inline_fn_cb=inline_fn_cb)
        if a is not None and isinstance(a.typ, IntType):
            return a
        if a is not None and isinstance(a.typ, BoolType):
            return SymVal(typ=INT_T, val=z3.If(a.val, z3.IntVal(1), z3.IntVal(0)))

    if canon == "builtins.bool" and len(node.args) == 1:
        a = encode_expr(node.args[0], env, ctx, path_cond, branch_path=branch_path, record_checks=record_checks, inline_fn_cb=inline_fn_cb)
        if a is not None:
            tb = truthy_bool(a)
            if tb is not None:
                return SymVal(typ=BOOL_T, val=tb)

    if canon == "builtins.float" and len(node.args) == 1:
        a = encode_expr(node.args[0], env, ctx, path_cond, branch_path=branch_path, record_checks=record_checks, inline_fn_cb=inline_fn_cb)
        if a is not None:
            fp = _as_fp(a, ctx, path_cond, node, branch_path, record_checks)
            if fp is not None:
                return SymVal(typ=FLOAT_T, val=fp)

    if canon == "builtins.isinstance" and len(node.args) == 2:
        a = encode_expr(node.args[0], env, ctx, path_cond, branch_path=branch_path, record_checks=record_checks, inline_fn_cb=inline_fn_cb)
        if a is not None and isinstance(node.args[1], ast.Name):
            tgt_name = node.args[1].id
            if isinstance(a.typ, OptionalType):
                inner_match = _static_isinstance(a.typ.inner, tgt_name)
                if inner_match is not None:
                    return SymVal(typ=BOOL_T, val=z3.Not(a.is_none) if inner_match else z3.BoolVal(False))
            m = _static_isinstance(a.typ, tgt_name)
            if m is not None:
                return SymVal(typ=BOOL_T, val=z3.BoolVal(m))

    if canon == "math.sqrt" and len(node.args) == 1:
        a = encode_expr(node.args[0], env, ctx, path_cond, branch_path=branch_path, record_checks=record_checks, inline_fn_cb=inline_fn_cb)
        if a is None:
            return None
        fp = _as_fp(a, ctx, path_cond, node.args[0], branch_path, record_checks)
        if fp is None:
            return None
        zero = z3.FPVal(0.0, fp64_sort())
        if record_checks:
            ctx.obligations.append(
                SafetyObligation(
                    exc_type="ValueError",
                    reason_code=ReasonCode.DOMAIN_ERROR,
                    path_cond=path_cond,
                    trigger_cond=z3.fpLT(fp, zero),
                    location=loc,
                    message=f"ValueError: math.sqrt domain error (x < 0) on line {loc.line}",
                    branch_path=branch_path,
                    from_inductive_loop=ctx.from_inductive_loop,
                )
            )
        res = z3.fpSqrt(z3.RNE(), fp)
        if record_checks:
            ctx.float_obligations.append(
                FloatObligation(
                    z3.And(path_cond, z3.Not(z3.fpLT(fp, zero))),
                    res,
                    loc,
                    ast.unparse(node),
                    branch_path,
                    ctx.from_inductive_loop,
                )
            )
        return SymVal(typ=FLOAT_T, val=res)

    if canon == "math.fabs" and len(node.args) == 1:
        a = encode_expr(node.args[0], env, ctx, path_cond, branch_path=branch_path, record_checks=record_checks, inline_fn_cb=inline_fn_cb)
        if a is not None:
            fp = _as_fp(a, ctx, path_cond, node.args[0], branch_path, record_checks)
            if fp is not None:
                res = z3.fpAbs(fp)
                if record_checks:
                    ctx.float_obligations.append(FloatObligation(path_cond, res, loc, ast.unparse(node), branch_path, ctx.from_inductive_loop))
                return SymVal(typ=FLOAT_T, val=res)

    if canon in ("math.isnan", "math.isinf", "math.isfinite") and len(node.args) == 1:
        a = encode_expr(node.args[0], env, ctx, path_cond, branch_path=branch_path, record_checks=record_checks, inline_fn_cb=inline_fn_cb)
        if a is not None:
            fp = _as_fp(a, ctx, path_cond, node.args[0], branch_path, record_checks)
            if fp is not None:
                if canon == "math.isnan":
                    return SymVal(typ=BOOL_T, val=z3.fpIsNaN(fp))
                if canon == "math.isinf":
                    return SymVal(typ=BOOL_T, val=z3.fpIsInf(fp))
                return SymVal(typ=BOOL_T, val=z3.And(z3.Not(z3.fpIsNaN(fp)), z3.Not(z3.fpIsInf(fp))))

    if canon in ("dict.get", "builtins.dict.get") and isinstance(node.func, ast.Attribute):
        dsv = encode_expr(node.func.value, env, ctx, path_cond, branch_path=branch_path, record_checks=record_checks, inline_fn_cb=inline_fn_cb)
        if dsv is not None and isinstance(dsv.typ, DictType) and dsv.has_key is not None and len(node.args) >= 1:
            ksv = encode_expr(node.args[0], env, ctx, path_cond, branch_path=branch_path, record_checks=record_checks, inline_fn_cb=inline_fn_cb)
            if ksv is not None and ksv.typ == dsv.typ.key:
                has = z3.Select(dsv.has_key, ksv.val)
                val = z3.Select(dsv.val, ksv.val)
                if len(node.args) == 2:
                    def_sv = encode_expr(node.args[1], env, ctx, path_cond, branch_path=branch_path, record_checks=record_checks, inline_fn_cb=inline_fn_cb)
                    if def_sv is not None and def_sv.typ == dsv.typ.val:
                        return SymVal(typ=dsv.typ.val, val=z3.If(has, val, def_sv.val))
                    if def_sv is not None and isinstance(def_sv.typ, NoneType):
                        return SymVal(typ=OptionalType(dsv.typ.val), val=val, is_none=z3.Not(has))
                else:
                    return SymVal(typ=OptionalType(dsv.typ.val), val=val, is_none=z3.Not(has))

    if canon in ("list.copy", "builtins.list.copy") and isinstance(node.func, ast.Attribute) and not node.args:
        lsv = encode_expr(node.func.value, env, ctx, path_cond, branch_path=branch_path, record_checks=record_checks, inline_fn_cb=inline_fn_cb)
        if lsv is not None and isinstance(lsv.typ, ListType):
            return SymVal(typ=lsv.typ, val=lsv.val, length=lsv.length, alias_origin=None)

    if canon == "builtins.list" and len(node.args) == 1:
        lsv = encode_expr(node.args[0], env, ctx, path_cond, branch_path=branch_path, record_checks=record_checks, inline_fn_cb=inline_fn_cb)
        if lsv is not None and isinstance(lsv.typ, ListType):
            return SymVal(typ=lsv.typ, val=lsv.val, length=lsv.length, alias_origin=None)

    # Same-module function call: inline private helpers or summarize decorated functions
    if ref.local_func_node_id is not None:
        callee = ctx.module.functions_by_id.get(ref.local_func_node_id)
        if callee is not None:
            arg_svs = [
                encode_expr(a, env, ctx, path_cond, branch_path=branch_path, record_checks=record_checks, inline_fn_cb=inline_fn_cb)
                for a in node.args
            ]
            kw_svs = {
                kw.arg: encode_expr(kw.value, env, ctx, path_cond, branch_path=branch_path, record_checks=record_checks, inline_fn_cb=inline_fn_cb)
                for kw in node.keywords
                if kw.arg is not None
            }
            if any(a is None for a in arg_svs) or any(v is None for v in kw_svs.values()):
                return None
            bound = _bind_sym_args(callee, [a for a in arg_svs if a is not None], {k: v for k, v in kw_svs.items() if v is not None})
            if bound is not None:
                if inline_fn_cb is not None and callee.is_private and not callee.has_guarantees and ctx.inline_depth < ctx.inline_limit:
                    return inline_fn_cb(callee, bound, path_cond, branch_path, record_checks)
                if callee.has_guarantees:
                    return _summarize_contract_call(callee, bound, node, ctx, path_cond, branch_path, record_checks)

    # Stub contract summarization (e.g. math.log, math.isqrt, user .guarantees.pyi)
    stub = ctx.stubs.lookup(canon)
    if stub is not None:
        arg_svs = [
            encode_expr(a, env, ctx, path_cond, branch_path=branch_path, record_checks=record_checks, inline_fn_cb=inline_fn_cb)
            for a in node.args
        ]
        kw_svs = {
            kw.arg: encode_expr(kw.value, env, ctx, path_cond, branch_path=branch_path, record_checks=record_checks, inline_fn_cb=inline_fn_cb)
            for kw in node.keywords
            if kw.arg is not None
        }
        if any(a is None for a in arg_svs) or any(v is None for v in kw_svs.values()):
            return None
        bound = _bind_sym_args(
            stub.function,
            [a for a in arg_svs if a is not None],
            {k: v for k, v in kw_svs.items() if v is not None},
        )
        if bound is not None:
            return _summarize_contract_call(
                stub.function, bound, node, ctx, path_cond, branch_path, record_checks, stub_name=stub.canonical_name
            )

    ctx.add_unsupported(
        ReasonCode.UNSUPPORTED_CONSTRUCT,
        f"Call `{ast.unparse(node)}` lacks an SMT model or summary contract.",
        node,
        "Add @requires/@ensures/@returns annotations or a `.guarantees.pyi` stub.",
    )
    return None


def _summarize_contract_call(
    callee: ParsedFunction,
    bound: dict[str, SymVal],
    call_node: ast.Call,
    ctx: EncodeContext,
    path_cond: Any,
    branch_path: tuple[str, ...],
    record_checks: bool,
    stub_name: str | None = None,
) -> SymVal | None:
    z3 = require_z3()
    loc = SourceLocation.from_node(ctx.filename, call_node)
    label = stub_name or callee.qualname

    # Check callee @requires preconditions as call-site obligations
    if record_checks:
        for req in callee.get_guarantees(GuaranteeKind.REQUIRES):
            if req.predicate_ast is not None:
                pred_bool = encode_lambda_predicate(req.predicate_ast, bound, ctx, path_cond)
                if pred_bool is not None:
                    allowed = ()
                    for nr in callee.get_guarantees(GuaranteeKind.NO_RAISE):
                        allowed = nr.allowed_exceptions
                    exc = allowed[0] if allowed else "ValueError"
                    ctx.obligations.append(
                        SafetyObligation(
                            exc_type=exc,
                            reason_code=ReasonCode.CALLEE_PRECONDITION_FAILED,
                            path_cond=path_cond,
                            trigger_cond=z3.Not(pred_bool),
                            location=loc,
                            message=f"call to `{label}` may violate its @requires precondition on line {loc.line}",
                            branch_path=branch_path,
                            from_inductive_loop=ctx.from_inductive_loop,
                        )
                    )
        # Check transitive declared exceptions from callee @no_raise(allowed=...)
        nr_specs = callee.get_guarantees(GuaranteeKind.NO_RAISE)
        if not nr_specs:
            ctx.add_unsupported(
                ReasonCode.MISSING_CALLEE_SPEC,
                f"Callee `{label}` does not declare `@no_raise`, so uncaught exceptions cannot be ruled out.",
                call_node,
                f"Annotate `{label}` with `@no_raise` or `@no_raise(allowed=(...))`.",
            )
        else:
            # For math domain stubs whose sole exception is fully guarded by @requires above,
            # the precondition obligation already covers ValueError.
            req_guarded_stubs = frozenset({"math.sqrt", "math.log", "math.log2", "math.isqrt"})
            for exc_name in nr_specs[0].allowed_exceptions:
                if stub_name in req_guarded_stubs and exc_name == "ValueError":
                    continue
                ctx.obligations.append(
                    SafetyObligation(
                        exc_type=exc_name,
                        reason_code=ReasonCode.UNHANDLED_RAISE,
                        path_cond=path_cond,
                        trigger_cond=z3.BoolVal(True),
                        location=loc,
                        message=f"callee `{label}` may raise `{exc_name}` on line {loc.line}",
                        branch_path=branch_path,
                        from_inductive_loop=ctx.from_inductive_loop,
                    )
                )

    ret_t = parse_type_annotation(callee.node.returns)
    if isinstance(ret_t, NoneType):
        return SymVal(typ=NONE_T, val=None, is_none=z3.BoolVal(True))
    ret_sv = ctx.fresh_sym(ctx.fresh_name(f"ret_{callee.name}"), ret_t)
    if ret_sv is None:
        return None

    # Assume callee @returns bounds and @ensures postconditions on fresh return symbol
    for rspec in callee.get_guarantees(GuaranteeKind.RETURNS):
        for bcond in encode_returns_bounds(ret_sv, rspec.returns_bounds, rspec.returns_in_set, ctx):
            ctx.axioms.append(z3.Implies(path_cond, bcond))
    for ens in callee.get_guarantees(GuaranteeKind.ENSURES):
        if ens.predicate_ast is not None:
            env_with_res = {**bound, "result": ret_sv}
            pb = encode_lambda_predicate(ens.predicate_ast, env_with_res, ctx, path_cond)
            if pb is not None:
                ctx.axioms.append(z3.Implies(path_cond, pb))
    return ret_sv


def _encode_quantifier(
    is_all: bool,
    gen: ast.GeneratorExp,
    env: dict[str, SymVal],
    ctx: EncodeContext,
    path_cond: Any,
) -> SymVal | None:
    z3 = require_z3()
    if len(gen.generators) != 1:
        return None
    comp = gen.generators[0]
    if not isinstance(comp.target, ast.Name):
        return None
    if not (isinstance(comp.iter, ast.Call) and isinstance(comp.iter.func, ast.Name) and comp.iter.func.id == "range"):
        return None
    rargs = comp.iter.args
    if len(rargs) == 1:
        lo = z3.IntVal(0)
        hi_sv = encode_expr(rargs[0], env, ctx, path_cond, record_checks=False)
        if hi_sv is None or not isinstance(hi_sv.typ, IntType):
            return None
        hi = hi_sv.val
    elif len(rargs) == 2:
        lo_sv = encode_expr(rargs[0], env, ctx, path_cond, record_checks=False)
        hi_sv = encode_expr(rargs[1], env, ctx, path_cond, record_checks=False)
        if lo_sv is None or hi_sv is None or not isinstance(lo_sv.typ, IntType) or not isinstance(hi_sv.typ, IntType):
            return None
        lo, hi = lo_sv.val, hi_sv.val
    else:
        return None

    qvar = z3.Int(ctx.fresh_name(f"q_{comp.target.id}"))
    qenv = {**env, comp.target.id: SymVal(typ=INT_T, val=qvar)}
    range_guard = z3.And(qvar >= lo, qvar < hi)
    for filt in comp.ifs:
        fsv = encode_expr(filt, qenv, ctx, z3.And(path_cond, range_guard), record_checks=False)
        if fsv is None:
            return None
        fb = truthy_bool(fsv)
        if fb is None:
            return None
        range_guard = z3.And(range_guard, fb)

    body_sv = encode_expr(gen.elt, qenv, ctx, z3.And(path_cond, range_guard), record_checks=False)
    if body_sv is None:
        return None
    bb = truthy_bool(body_sv)
    if bb is None:
        return None
    if is_all:
        return SymVal(typ=BOOL_T, val=z3.ForAll([qvar], z3.Implies(range_guard, bb)))
    return SymVal(typ=BOOL_T, val=z3.Exists([qvar], z3.And(range_guard, bb)))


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
    sv = encode_expr(lam.body, sub_env, ctx, path_cond, record_checks=False)
    if sv is None:
        return None
    return truthy_bool(sv)


def encode_returns_bounds(
    ret_sv: SymVal,
    bounds: dict[str, int | float],
    in_set: tuple[ast.expr, ...] | None,
    ctx: EncodeContext,
) -> list[Any]:
    """Return Z3 ``Bool`` assertions corresponding to ``@returns`` bounds and ``in_set``."""
    z3 = require_z3()
    checks: list[Any] = []
    if bounds:
        if isinstance(ret_sv.typ, IntType):
            for key, bval in bounds.items():
                if isinstance(bval, int):
                    bv = z3.IntVal(bval)
                    checks.append(_int_bound(key, ret_sv.val, bv))
                else:
                    bv_fp = z3.FPVal(float(bval), fp64_sort())
                    checks.append(_fp_bound(key, int_to_fp64(ret_sv.val), bv_fp))
        elif isinstance(ret_sv.typ, FloatType):
            for key, bval in bounds.items():
                bv_fp = z3.FPVal(float(bval), fp64_sort())
                checks.append(_fp_bound(key, ret_sv.val, bv_fp))
    if in_set is not None:
        arms: list[Any] = []
        for elt in in_set:
            esv = encode_expr(elt, {}, ctx, z3.BoolVal(True), record_checks=False)
            if esv is not None:
                eq = _single_compare(ast.Eq(), ret_sv, esv, elt, ctx, z3.BoolVal(True), (), False)
                if eq is not None:
                    arms.append(eq)
        if arms:
            checks.append(z3.Or(*arms))
    return checks


def _int_bound(key: str, val: Any, bound: Any) -> Any:
    if key == "lt":
        return val < bound
    if key == "le":
        return val <= bound
    if key == "gt":
        return val > bound
    return val >= bound


def _fp_bound(key: str, val: Any, bound: Any) -> Any:
    z3 = require_z3()
    if key == "lt":
        return z3.fpLT(val, bound)
    if key == "le":
        return z3.fpLEQ(val, bound)
    if key == "gt":
        return z3.fpGT(val, bound)
    return z3.fpGEQ(val, bound)


def merge_symvals(cond: Any, t: SymVal, f: SymVal) -> SymVal | None:
    """Merge two symbolic values from conditional branches via ``z3.If``."""
    z3 = require_z3()
    if t.typ == f.typ:
        if isinstance(t.typ, NoneType):
            return t
        if isinstance(t.typ, OptionalType):
            return SymVal(
                typ=t.typ,
                val=z3.If(cond, t.val, f.val),
                length=z3.If(cond, t.length, f.length) if t.length is not None and f.length is not None else None,
                has_key=z3.If(cond, t.has_key, f.has_key) if t.has_key is not None and f.has_key is not None else None,
                is_none=z3.If(cond, t.is_none, f.is_none),
            )
        if isinstance(t.typ, TupleType) and not t.typ.homogeneous and len(t.tuple_elems) == len(f.tuple_elems):
            merged_elems = []
            for a, b in zip(t.tuple_elems, f.tuple_elems):
                m = merge_symvals(cond, a, b)
                if m is None:
                    return None
                merged_elems.append(m)
            return SymVal(typ=t.typ, val=None, length=t.length, tuple_elems=tuple(merged_elems))
        return SymVal(
            typ=t.typ,
            val=z3.If(cond, t.val, f.val),
            length=z3.If(cond, t.length, f.length) if t.length is not None and f.length is not None else None,
            has_key=z3.If(cond, t.has_key, f.has_key) if t.has_key is not None and f.has_key is not None else None,
            alias_origin=t.alias_origin if t.alias_origin == f.alias_origin else None,
        )
    if isinstance(t.typ, NoneType) and not isinstance(f.typ, NoneType):
        base_f = _unwrap_opt(f)
        return SymVal(
            typ=OptionalType(base_f.typ),
            val=base_f.val,
            length=base_f.length,
            has_key=base_f.has_key,
            is_none=z3.If(cond, z3.BoolVal(True), _is_none_expr(f)),
        )
    if isinstance(f.typ, NoneType) and not isinstance(t.typ, NoneType):
        base_t = _unwrap_opt(t)
        return SymVal(
            typ=OptionalType(base_t.typ),
            val=base_t.val,
            length=base_t.length,
            has_key=base_t.has_key,
            is_none=z3.If(cond, _is_none_expr(t), z3.BoolVal(True)),
        )
    if isinstance(t.typ, OptionalType) and t.typ.inner == f.typ:
        return SymVal(
            typ=t.typ,
            val=z3.If(cond, t.val, f.val),
            length=z3.If(cond, t.length, f.length) if t.length is not None and f.length is not None else None,
            is_none=z3.If(cond, t.is_none, z3.BoolVal(False)),
        )
    if isinstance(f.typ, OptionalType) and f.typ.inner == t.typ:
        return SymVal(
            typ=f.typ,
            val=z3.If(cond, t.val, f.val),
            length=z3.If(cond, t.length, f.length) if t.length is not None and f.length is not None else None,
            is_none=z3.If(cond, z3.BoolVal(False), f.is_none),
        )
    return None


def _unwrap_opt(sv: SymVal) -> SymVal:
    if isinstance(sv.typ, OptionalType):
        return SymVal(
            typ=sv.typ.inner,
            val=sv.val,
            length=sv.length,
            has_key=sv.has_key,
            tuple_elems=sv.tuple_elems,
            alias_origin=sv.alias_origin,
        )
    return sv


def _is_none_expr(sv: SymVal) -> Any:
    z3 = require_z3()
    if isinstance(sv.typ, NoneType):
        return z3.BoolVal(True)
    if isinstance(sv.typ, OptionalType):
        return sv.is_none
    return z3.BoolVal(False)


def _static_isinstance(t: StaticType, cls_name: str) -> bool | None:
    if cls_name == "bool":
        return isinstance(t, BoolType)
    if cls_name == "int":
        return isinstance(t, (IntType, BoolType))
    if cls_name == "float":
        return isinstance(t, FloatType)
    if cls_name == "str":
        return isinstance(t, StrType)
    if cls_name == "list":
        return isinstance(t, ListType)
    if cls_name == "dict":
        return isinstance(t, DictType)
    if cls_name == "tuple":
        return isinstance(t, TupleType)
    return None


def _bind_sym_args(
    fn: ParsedFunction, pos_args: list[SymVal], kw_args: dict[str, SymVal]
) -> dict[str, SymVal] | None:
    pnames = fn.param_names()
    if fn.is_method and pnames and pnames[0] in ("self", "cls"):
        pnames = pnames[1:]
    bound: dict[str, SymVal] = {}
    for i, sv in enumerate(pos_args):
        if i >= len(pnames):
            return None
        bound[pnames[i]] = sv
    for k, sv in kw_args.items():
        bound[k] = sv
    return bound


def _lookup_module_constant(name: str, mod: ParsedModule) -> ast.expr | None:
    if mod.tree is None or mod.scope is None or name not in mod.scope.immutable_constants:
        return None
    for stmt in mod.tree.body:
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
            t = stmt.targets[0]
            if isinstance(t, ast.Name) and t.id == name:
                return stmt.value
        if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name) and stmt.target.id == name:
            return stmt.value
    return None


# ---------------------------------------------------------------------------
# Concrete counterexample extraction from Z3 models
# ---------------------------------------------------------------------------


def extract_symval(model: Any, sv: SymVal, *, max_list_len: int = 12) -> Any:
    """Materialize a concrete Python value from a Z3 ``ModelRef``."""
    z3 = require_z3()
    if isinstance(sv.typ, NoneType):
        return None
    if isinstance(sv.typ, OptionalType):
        ev = model.eval(sv.is_none, model_completion=True)
        if z3.is_true(ev):
            return None
        return extract_symval(model, _unwrap_opt(sv), max_list_len=max_list_len)
    if isinstance(sv.typ, IntType):
        ev = model.eval(sv.val, model_completion=True)
        return ev.as_long() if z3.is_int_value(ev) else str(ev)
    if isinstance(sv.typ, BoolType):
        ev = model.eval(sv.val, model_completion=True)
        return z3.is_true(ev)
    if isinstance(sv.typ, FloatType):
        return _extract_fp64(model.eval(sv.val, model_completion=True))
    if isinstance(sv.typ, StrType):
        ev = model.eval(sv.val, model_completion=True)
        try:
            return ev.as_string()
        except Exception:
            return str(ev)
    if isinstance(sv.typ, ListType):
        len_ev = model.eval(sv.length, model_completion=True)
        n = len_ev.as_long() if z3.is_int_value(len_ev) else 0
        shown = max(0, min(n, max_list_len))
        items = [
            extract_symval(model, SymVal(typ=sv.typ.elem, val=z3.Select(sv.val, z3.IntVal(i))))
            for i in range(shown)
        ]
        if n > max_list_len:
            return f"list(len={n}, prefix={items!r})"
        return items
    if isinstance(sv.typ, DictType):
        len_ev = model.eval(sv.length, model_completion=True)
        n = len_ev.as_long() if z3.is_int_value(len_ev) else 0
        return {} if n == 0 else f"dict(len={n})"
    if isinstance(sv.typ, TupleType) and not sv.typ.homogeneous:
        return tuple(extract_symval(model, e, max_list_len=max_list_len) for e in sv.tuple_elems)
    return str(sv.val)


def _extract_fp64(ev: Any) -> float:
    z3 = require_z3()
    if z3.is_fp_value(ev):
        if ev.isNaN():
            return float("nan")
        if ev.isInf():
            return float("-inf") if ev.isNegative() else float("inf")
        if ev.isZero():
            return -0.0 if ev.isNegative() else 0.0
        try:
            sig = ev.significand_as_long()
            exp = ev.exponent_as_long(biased=False)
            sign = -1.0 if ev.isNegative() else 1.0
            # significand includes implicit bit (53 bits total, scaled by 2^-52)
            return math.ldexp(sign * sig, exp - 52)
        except Exception:
            try:
                return float(str(ev))
            except ValueError:
                return 0.0
    try:
        return float(str(ev))
    except ValueError:
        return 0.0


def extract_inputs(model: Any, param_syms: dict[str, SymVal]) -> dict[str, Any]:
    return {name: extract_symval(model, sv) for name, sv in param_syms.items()}
