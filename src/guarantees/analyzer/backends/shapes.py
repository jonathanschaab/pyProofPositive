"""Symbolic tensor/array shape and broadcasting verifier via Z3."""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
from typing import Any

from guarantees.analyzer.backends.smt_expr import make_solver, py_floordiv, require_z3
from guarantees.analyzer.parser import (
    ParsedFunction,
    ParsedGuarantee,
    ParsedModule,
    extract_shape_from_annotation,
)
from guarantees.analyzer.results import (
    CheckResult,
    Counterexample,
    Hint,
    Outcome,
    ProofBasis,
    ReasonCode,
    SourceLocation,
)
from guarantees.specs import GuaranteeKind

_UNARY_PRESERVING_FUNCS = frozenset(
    {
        "abs",
        "relu",
        "sigmoid",
        "tanh",
        "exp",
        "log",
        "sqrt",
        "sin",
        "cos",
        "neg",
        "clip",
        "clamp",
        "softmax",
        "copy",
        "clone",
        "detach",
    }
)


@dataclass(frozen=True)
class BroadcastFailure:
    cond: Any  # Z3 Bool: True when INCOMPATIBLE
    message: str
    location: SourceLocation


@dataclass
class _ShapeContext:
    filename: str
    sym_dims: dict[str, Any] = field(default_factory=dict)
    axioms: list[Any] = field(default_factory=list)
    failures: list[BroadcastFailure] = field(default_factory=list)
    hints: list[Hint] = field(default_factory=list)
    returns: list[tuple[tuple[Any, ...], SourceLocation]] = field(default_factory=list)

    def get_dim(self, name: str) -> Any:
        z3 = require_z3()
        if name not in self.sym_dims:
            d = z3.Int(name)
            self.sym_dims[name] = d
            self.axioms.append(d >= 0)
        return self.sym_dims[name]

    def parse_dim(self, raw: int | str) -> Any:
        z3 = require_z3()
        if isinstance(raw, int):
            return z3.IntVal(raw)
        tree = ast.parse(raw, mode="eval").body
        return self._eval_dim_ast(tree)

    def _eval_dim_ast(self, node: ast.AST) -> Any:
        z3 = require_z3()
        if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
            return z3.IntVal(node.value)
        if isinstance(node, ast.Name):
            return self.get_dim(node.id)
        if isinstance(node, ast.UnaryOp):
            inner = self._eval_dim_ast(node.operand)
            return inner if isinstance(node.op, ast.UAdd) else -inner
        if isinstance(node, ast.BinOp):
            l = self._eval_dim_ast(node.left)
            r = self._eval_dim_ast(node.right)
            if isinstance(node.op, ast.Add):
                return l + r
            if isinstance(node.op, ast.Sub):
                return l - r
            if isinstance(node.op, ast.Mult):
                return l * r
            if isinstance(node.op, ast.FloorDiv):
                return py_floordiv(l, r)
        raise ValueError(f"Unsupported dim expr {ast.unparse(node)!r}")


def check_broadcast_safe(
    fn: ParsedFunction,
    mod: ParsedModule,
    spec: ParsedGuarantee,
    *,
    timeout_ms: int = 5_000,
) -> CheckResult:
    """Verify every elementwise/broadcast and matmul op has compatible symbolic dims."""
    del mod
    z3 = require_z3()
    ctx, _ = _analyze_shapes(fn)

    for fail in ctx.failures:
        solver = make_solver(timeout_ms)
        for ax in ctx.axioms:
            solver.add(ax)
        solver.add(fail.cond)
        verdict = solver.check()
        if verdict == z3.sat:
            model = solver.model()
            dims = {
                name: model.eval(dv, model_completion=True).as_long()
                for name, dv in sorted(ctx.sym_dims.items())
            }
            return CheckResult(
                function=fn.name,
                qualname=fn.qualname,
                guarantee="broadcast_safe",
                outcome=Outcome.REFUTED,
                proof_basis=ProofBasis.COUNTEREXAMPLE_SMT,
                reason_code=ReasonCode.BROADCAST_INCOMPATIBLE,
                message=f"Refuted @broadcast_safe: {fail.message} on line {fail.location.line} (dims={dims}).",
                location=fail.location,
                counterexample=Counterexample(inputs=dims),
            )
        if verdict == z3.unknown:
            return CheckResult(
                function=fn.name,
                qualname=fn.qualname,
                guarantee="broadcast_safe",
                outcome=Outcome.INCONCLUSIVE,
                proof_basis=ProofBasis.SOLVER_UNKNOWN,
                reason_code=ReasonCode.SOLVER_UNKNOWN,
                message=f"Cannot verify @broadcast_safe: solver returned unknown on line {fail.location.line}.",
                location=fail.location,
            )

    if ctx.hints:
        first = ctx.hints[0]
        return CheckResult(
            function=fn.name,
            qualname=fn.qualname,
            guarantee="broadcast_safe",
            outcome=Outcome.INCONCLUSIVE,
            proof_basis=ProofBasis.UNPROVEN_SUBSET,
            reason_code=first.code,
            message=f"Cannot verify @broadcast_safe: {first.message}",
            location=first.location,
            hints=tuple(ctx.hints),
        )

    return CheckResult(
        function=fn.name,
        qualname=fn.qualname,
        guarantee="broadcast_safe",
        outcome=Outcome.VERIFIED,
        proof_basis=ProofBasis.DEDUCTIVE_SMT,
        message=f"Verified @broadcast_safe for `{fn.qualname}`.",
        location=spec.location,
    )


def check_preserves_shape(
    fn: ParsedFunction,
    mod: ParsedModule,
    spec: ParsedGuarantee,
    *,
    timeout_ms: int = 5_000,
) -> CheckResult:
    """Verify output symbolic shape equals primary input ``arg`` shape on all return paths."""
    del mod
    z3 = require_z3()
    ctx, param_shapes = _analyze_shapes(fn)

    target_arg = spec.shape_arg
    if target_arg is None:
        pnames = [p for p in fn.param_names() if not (fn.is_method and p in ("self", "cls"))]
        target_arg = pnames[0] if pnames else None

    if target_arg is None or target_arg not in param_shapes:
        return CheckResult(
            function=fn.name,
            qualname=fn.qualname,
            guarantee="preserves_shape",
            outcome=Outcome.INCONCLUSIVE,
            proof_basis=ProofBasis.UNPROVEN_SUBSET,
            reason_code=ReasonCode.MISSING_SHAPE_ANNOTATION,
            message=f"Cannot verify @preserves_shape: parameter `{target_arg}` lacks a `Shape(...)` annotation.",
            location=spec.location,
            hints=(
                Hint(
                    code=ReasonCode.MISSING_SHAPE_ANNOTATION,
                    message=f"Missing `Shape(...)` annotation on `{target_arg}`.",
                    location=spec.location,
                    suggestion=f'Annotate using `Annotated[Any, Shape("B", "N")]` on `{target_arg}`.',
                ),
            ),
        )

    in_shape = param_shapes[target_arg]
    for out_shape, rloc in ctx.returns:
        if len(out_shape) != len(in_shape):
            return CheckResult(
                function=fn.name,
                qualname=fn.qualname,
                guarantee="preserves_shape",
                outcome=Outcome.REFUTED,
                proof_basis=ProofBasis.COUNTEREXAMPLE_SMT,
                reason_code=ReasonCode.SHAPE_MISMATCH,
                message=(
                    f"Refuted @preserves_shape: return rank {len(out_shape)} differs from "
                    f"input `{target_arg}` rank {len(in_shape)} on line {rloc.line}."
                ),
                location=rloc,
                counterexample=Counterexample(
                    violating_value={"input_rank": len(in_shape), "output_rank": len(out_shape)}
                ),
            )
        mismatch = z3.Or(*(a != b for a, b in zip(in_shape, out_shape))) if in_shape else z3.BoolVal(False)
        solver = make_solver(timeout_ms)
        for ax in ctx.axioms:
            solver.add(ax)
        solver.add(mismatch)
        verdict = solver.check()
        if verdict == z3.sat:
            model = solver.model()
            dims = {
                name: model.eval(dv, model_completion=True).as_long()
                for name, dv in sorted(ctx.sym_dims.items())
            }
            in_concrete = tuple(model.eval(d, model_completion=True).as_long() for d in in_shape)
            out_concrete = tuple(model.eval(d, model_completion=True).as_long() for d in out_shape)
            return CheckResult(
                function=fn.name,
                qualname=fn.qualname,
                guarantee="preserves_shape",
                outcome=Outcome.REFUTED,
                proof_basis=ProofBasis.COUNTEREXAMPLE_SMT,
                reason_code=ReasonCode.SHAPE_MISMATCH,
                message=(
                    f"Refuted @preserves_shape: return shape {out_concrete} differs from "
                    f"input `{target_arg}` shape {in_concrete} on line {rloc.line}."
                ),
                location=rloc,
                counterexample=Counterexample(
                    inputs=dims,
                    violating_value={"input": list(in_concrete), "output": list(out_concrete)},
                ),
            )
        if verdict == z3.unknown:
            return CheckResult(
                function=fn.name,
                qualname=fn.qualname,
                guarantee="preserves_shape",
                outcome=Outcome.INCONCLUSIVE,
                proof_basis=ProofBasis.SOLVER_UNKNOWN,
                reason_code=ReasonCode.SOLVER_UNKNOWN,
                message=f"Cannot verify @preserves_shape: solver returned unknown on line {rloc.line}.",
                location=rloc,
            )

    if ctx.hints:
        first = ctx.hints[0]
        return CheckResult(
            function=fn.name,
            qualname=fn.qualname,
            guarantee="preserves_shape",
            outcome=Outcome.INCONCLUSIVE,
            proof_basis=ProofBasis.UNPROVEN_SUBSET,
            reason_code=first.code,
            message=f"Cannot verify @preserves_shape: {first.message}",
            location=first.location,
            hints=tuple(ctx.hints),
        )

    if not ctx.returns:
        return CheckResult(
            function=fn.name,
            qualname=fn.qualname,
            guarantee="preserves_shape",
            outcome=Outcome.INCONCLUSIVE,
            proof_basis=ProofBasis.UNPROVEN_SUBSET,
            reason_code=ReasonCode.MISSING_SHAPE_ANNOTATION,
            message=f"Cannot verify @preserves_shape: no shaped return path traced in `{fn.qualname}`.",
            location=spec.location,
        )

    return CheckResult(
        function=fn.name,
        qualname=fn.qualname,
        guarantee="preserves_shape",
        outcome=Outcome.VERIFIED,
        proof_basis=ProofBasis.DEDUCTIVE_SMT,
        message=f"Verified @preserves_shape for `{fn.qualname}`.",
        location=spec.location,
    )


def _analyze_shapes(
    fn: ParsedFunction,
) -> tuple[_ShapeContext, dict[str, tuple[Any, ...]]]:
    z3 = require_z3()
    ctx = _ShapeContext(filename=fn.filename)
    env: dict[str, tuple[Any, ...]] = {}
    param_shapes: dict[str, tuple[Any, ...]] = {}

    for arg in (*fn.node.args.posonlyargs, *fn.node.args.args, *fn.node.args.kwonlyargs):
        dims = extract_shape_from_annotation(arg.annotation)
        if dims is not None:
            parsed = tuple(ctx.parse_dim(d) for d in dims)
            env[arg.arg] = parsed
            param_shapes[arg.arg] = parsed
        elif arg.annotation is not None and ast.unparse(arg.annotation) in ("int", "float", "bool"):
            env[arg.arg] = ()  # Scalar broadcasts with any shape

    # Encode any @requires constraints referencing symbolic dim names (e.g. lambda N, M: N == M)
    for req in fn.get_guarantees(GuaranteeKind.REQUIRES):
        if req.predicate_ast is not None:
            cond = _eval_dim_bool(req.predicate_ast.body, ctx)
            if cond is not None:
                ctx.axioms.append(cond)

    if not param_shapes:
        ctx.hints.append(
            Hint(
                code=ReasonCode.MISSING_SHAPE_ANNOTATION,
                message=f"No parameter in `{fn.qualname}` carries a `Shape(...)` annotation.",
                location=fn.location,
                suggestion='Annotate array/tensor parameters with `Annotated[Any, Shape("B", "N")]`.',
            )
        )
        return (ctx, param_shapes)

    _walk_shape_stmts(fn.node.body, env, ctx)
    del z3
    return (ctx, param_shapes)


def _walk_shape_stmts(
    stmts: list[ast.stmt], env: dict[str, tuple[Any, ...]], ctx: _ShapeContext
) -> dict[str, tuple[Any, ...]]:
    cur = dict(env)
    for stmt in stmts:
        if isinstance(stmt, ast.Assign):
            shp = _eval_shape(stmt.value, cur, ctx)
            if shp is not None:
                for tgt in stmt.targets:
                    if isinstance(tgt, ast.Name):
                        cur[tgt.id] = shp
        elif isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
            shp = _eval_shape(stmt.value, cur, ctx)
            if shp is not None and isinstance(stmt.target, ast.Name):
                cur[stmt.target.id] = shp
        elif isinstance(stmt, ast.AugAssign) and isinstance(stmt.target, ast.Name):
            l_shp = cur.get(stmt.target.id)
            r_shp = _eval_shape(stmt.value, cur, ctx)
            if l_shp is not None and r_shp is not None:
                cur[stmt.target.id] = _broadcast_shapes(
                    l_shp, r_shp, SourceLocation.from_node(ctx.filename, stmt), ctx
                )
        elif isinstance(stmt, ast.Return) and stmt.value is not None:
            shp = _eval_shape(stmt.value, cur, ctx)
            if shp is not None:
                ctx.returns.append((shp, SourceLocation.from_node(ctx.filename, stmt)))
        elif isinstance(stmt, ast.If):
            _walk_shape_stmts(stmt.body, dict(cur), ctx)
            _walk_shape_stmts(stmt.orelse, dict(cur), ctx)
        elif isinstance(stmt, ast.Expr):
            if not (isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str)):
                _eval_shape(stmt.value, cur, ctx)
    return cur


def _eval_shape(
    expr: ast.expr, env: dict[str, tuple[Any, ...]], ctx: _ShapeContext
) -> tuple[Any, ...] | None:
    z3 = require_z3()
    loc = SourceLocation.from_node(ctx.filename, expr)

    if isinstance(expr, ast.Constant) and isinstance(expr.value, (int, float, bool)):
        return ()
    if isinstance(expr, ast.Name):
        if expr.id in env:
            return env[expr.id]
        ctx.hints.append(
            Hint(
                code=ReasonCode.MISSING_SHAPE_ANNOTATION,
                message=f"Variable `{expr.id}` has unknown symbolic shape on line {loc.line}.",
                location=loc,
                suggestion=f'Annotate `{expr.id}` with `Annotated[Any, Shape(...)]`.',
            )
        )
        return None
    if isinstance(expr, ast.UnaryOp):
        return _eval_shape(expr.operand, env, ctx)
    if isinstance(expr, ast.Attribute) and expr.attr == "T":
        inner = _eval_shape(expr.value, env, ctx)
        return tuple(reversed(inner)) if inner is not None else None
    if isinstance(expr, ast.BinOp):
        ls = _eval_shape(expr.left, env, ctx)
        rs = _eval_shape(expr.right, env, ctx)
        if ls is None or rs is None:
            return None
        if isinstance(expr.op, ast.MatMult):
            return _matmul_shapes(ls, rs, loc, ctx)
        return _broadcast_shapes(ls, rs, loc, ctx)
    if isinstance(expr, ast.IfExp):
        ts = _eval_shape(expr.body, env, ctx)
        fs = _eval_shape(expr.orelse, env, ctx)
        if ts is not None and fs is not None and len(ts) == len(fs):
            return ts
        ctx.hints.append(
            Hint(
                code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                message=f"Conditional tensor shape differs across branches on line {loc.line}.",
                location=loc,
                suggestion="Return matching tensor ranks from both branches.",
            )
        )
        return None
    if isinstance(expr, ast.Call):
        fname = expr.func.attr if isinstance(expr.func, ast.Attribute) else (
            expr.func.id if isinstance(expr.func, ast.Name) else ""
        )
        recv = _eval_shape(expr.func.value, env, ctx) if isinstance(expr.func, ast.Attribute) and isinstance(expr.func.value, ast.Name) and expr.func.value.id in env else None
        if fname in _UNARY_PRESERVING_FUNCS:
            if recv is not None:
                return recv
            if expr.args:
                return _eval_shape(expr.args[0], env, ctx)
        if fname in ("transpose", "swapaxes"):
            base = recv if recv is not None else (_eval_shape(expr.args[0], env, ctx) if expr.args else None)
            if base is not None:
                return tuple(reversed(base))
        if fname in ("matmul", "dot") and len(expr.args) == 2:
            ls = _eval_shape(expr.args[0], env, ctx)
            rs = _eval_shape(expr.args[1], env, ctx)
            if ls is not None and rs is not None:
                return _matmul_shapes(ls, rs, loc, ctx)
        if fname == "reshape":
            base = recv if recv is not None else (_eval_shape(expr.args[0], env, ctx) if expr.args else None)
            shape_arg = expr.args[0] if recv is not None and expr.args else (expr.args[1] if len(expr.args) >= 2 else None)
            if base is not None and shape_arg is not None and isinstance(shape_arg, ast.Tuple):
                new_dims: list[Any] = []
                for elt in shape_arg.elts:
                    try:
                        new_dims.append(ctx._eval_dim_ast(elt))
                    except ValueError:
                        return None
                old_prod = _dim_product(base)
                new_prod = _dim_product(tuple(new_dims))
                ctx.failures.append(
                    BroadcastFailure(
                        cond=(old_prod != new_prod),
                        message=f"reshape element count mismatch in `{ast.unparse(expr)}`",
                        location=loc,
                    )
                )
                return tuple(new_dims)
        if fname in ("sum", "mean", "max", "min"):
            base = recv if recv is not None else (_eval_shape(expr.args[0], env, ctx) if expr.args else None)
            if base is not None:
                kw = {k.arg: k.value for k in expr.keywords if k.arg}
                keepdims = isinstance(kw.get("keepdims"), ast.Constant) and bool(kw["keepdims"].value)
                axis_node = kw.get("axis")
                if axis_node is None:
                    return tuple(z3.IntVal(1) for _ in base) if keepdims else ()
                if isinstance(axis_node, ast.Constant) and isinstance(axis_node.value, int):
                    ax = axis_node.value % len(base) if base else 0
                    if keepdims:
                        return tuple(z3.IntVal(1) if i == ax else d for i, d in enumerate(base))
                    return tuple(d for i, d in enumerate(base) if i != ax)
        ctx.hints.append(
            Hint(
                code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                message=f"Tensor operation `{ast.unparse(expr)}` has no shape transfer rule.",
                location=loc,
                suggestion="Use standard elementwise ops, `@` matmul, `.T`, `reshape`, or reduction ops.",
            )
        )
        return None
    ctx.hints.append(
        Hint(
            code=ReasonCode.UNSUPPORTED_CONSTRUCT,
            message=f"Expression `{ast.unparse(expr)}` on line {loc.line} has unknown shape semantics.",
            location=loc,
            suggestion="Simplify tensor expression or add explicit Shape annotations.",
        )
    )
    return None


def _broadcast_shapes(
    a: tuple[Any, ...], b: tuple[Any, ...], loc: SourceLocation, ctx: _ShapeContext
) -> tuple[Any, ...]:
    z3 = require_z3()
    rank = max(len(a), len(b))
    pa = (z3.IntVal(1),) * (rank - len(a)) + a
    pb = (z3.IntVal(1),) * (rank - len(b)) + b
    out: list[Any] = []
    for axis, (da, db) in enumerate(zip(pa, pb)):
        compat = z3.Or(da == db, da == 1, db == 1)
        ctx.failures.append(
            BroadcastFailure(
                cond=z3.Not(compat),
                message=f"incompatible broadcast dimensions at aligned axis {axis}",
                location=loc,
            )
        )
        out.append(z3.If(da == 1, db, da))
    return tuple(out)


def _matmul_shapes(
    a: tuple[Any, ...], b: tuple[Any, ...], loc: SourceLocation, ctx: _ShapeContext
) -> tuple[Any, ...]:
    z3 = require_z3()
    if len(a) == 0 or len(b) == 0:
        ctx.failures.append(
            BroadcastFailure(
                cond=z3.BoolVal(True),
                message="matrix multiplication does not accept 0-D scalar operands",
                location=loc,
            )
        )
        return ()
    if len(a) == 1 and len(b) == 1:
        ctx.failures.append(
            BroadcastFailure(
                cond=(a[0] != b[0]),
                message="1-D dot product inner dimension mismatch",
                location=loc,
            )
        )
        return ()
    if len(a) == 1:
        ctx.failures.append(
            BroadcastFailure(
                cond=(a[0] != b[-2]),
                message="matmul inner dimension mismatch (1-D @ N-D)",
                location=loc,
            )
        )
        return (*b[:-2], b[-1])
    if len(b) == 1:
        ctx.failures.append(
            BroadcastFailure(
                cond=(a[-1] != b[0]),
                message="matmul inner dimension mismatch (N-D @ 1-D)",
                location=loc,
            )
        )
        return a[:-1]
    ctx.failures.append(
        BroadcastFailure(
            cond=(a[-1] != b[-2]),
            message="matmul inner contracting dimensions do not match",
            location=loc,
        )
    )
    batch = _broadcast_shapes(a[:-2], b[:-2], loc, ctx)
    return (*batch, a[-2], b[-1])


def _dim_product(dims: tuple[Any, ...]) -> Any:
    z3 = require_z3()
    acc: Any = z3.IntVal(1)
    for d in dims:
        acc = acc * d
    return acc


def _eval_dim_bool(node: ast.AST, ctx: _ShapeContext) -> Any | None:
    z3 = require_z3()
    if isinstance(node, ast.BoolOp):
        parts = [_eval_dim_bool(v, ctx) for v in node.values]
        if any(p is None for p in parts):
            return None
        return z3.And(*parts) if isinstance(node.op, ast.And) else z3.Or(*parts)
    if isinstance(node, ast.Compare) and len(node.ops) == 1:
        try:
            l = ctx._eval_dim_ast(node.left)
            r = ctx._eval_dim_ast(node.comparators[0])
        except ValueError:
            return None
        op = node.ops[0]
        if isinstance(op, ast.Eq):
            return l == r
        if isinstance(op, ast.NotEq):
            return l != r
        if isinstance(op, ast.Lt):
            return l < r
        if isinstance(op, ast.LtE):
            return l <= r
        if isinstance(op, ast.Gt):
            return l > r
        if isinstance(op, ast.GtE):
            return l >= r
    return None
