"""Symbolic tensor/array shape and broadcasting verifier over Stage 3 SSA CFGs."""

from __future__ import annotations

import ast
from collections.abc import Mapping, Sequence, Set as AbstractSet
from dataclasses import dataclass, field
from typing import Any

from guarantees.analyzer.backends.smt_expr import (
    const_int,
    make_solver,
    py_floordiv,
    py_mod,
    require_z3,
    solver_unknown_reason,
)
from guarantees.analyzer.ir import (
    AssertInstr,
    AssignInstr,
    AttrSetInstr,
    AugAssignInstr,
    BoolType,
    BranchInstr,
    DeleteInstr,
    ExceptMatchInstr,
    ExprInstr,
    FloatType,
    ForIterStepInstr,
    FuncOrClassDefInstr,
    GhostAlloc,
    GhostTaint,
    GhostTick,
    ImportInstr,
    IndexSetInstr,
    IntType,
    JumpInstr,
    MatchCaseInstr,
    PhiInstr,
    RaiseInstr,
    ReturnInstr,
    SSACFG,
    ScopeDeclInstr,
    TensorType,
    TryPopInstr,
    TryPushInstr,
    UnpackAssignInstr,
    UnsupportedStmtInstr,
    WithEnterInstr,
    WithExitInstr,
    collect_free_reads,
    parse_type_annotation,
)
from guarantees.analyzer.lowering import lower_to_ssa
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
from guarantees.specs import GuaranteeKind

DEFAULT_MAX_SHAPE_PATHS = 256

_ARRAY_MODULE_PREFIXES = (
    "numpy.",
    "torch.",
    "torch.nn.functional.",
    "jax.numpy.",
    "jax.nn.",
    "cupy.",
)

_ARRAY_MODULES = frozenset(
    {"numpy", "torch", "torch.nn.functional", "jax.numpy", "jax.nn", "cupy"}
)

_UNARY_PRESERVING_OPS = frozenset(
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
        "copy",
        "clone",
        "detach",
    }
)

_REDUCTION_OPS = frozenset({"sum", "mean", "max", "min"})


@dataclass(frozen=True)
class BroadcastFailure:
    cond: Any  # Z3 Bool: True when INCOMPATIBLE
    message: str
    location: SourceLocation


@dataclass
class _ShapePathState:
    env: dict[str, tuple[Any, ...]]
    bound_locals: frozenset[str]
    const_ints: dict[str, int]
    int_like_vars: frozenset[str] = frozenset()
    const_bools: dict[str, bool] = field(default_factory=dict)


@dataclass
class _ShapeContext:
    filename: str = ""
    fn: ParsedFunction | None = None
    mod: ParsedModule | None = None
    timeout_ms: int = 5_000
    param_names: frozenset[str] = frozenset()
    sym_dims: dict[str, Any] = field(default_factory=dict)
    axioms: list[Any] = field(default_factory=list)
    failures: list[BroadcastFailure] = field(default_factory=list)
    hints: list[Hint] = field(default_factory=list)
    returns: list[tuple[tuple[Any, ...], SourceLocation]] = field(default_factory=list)

    def get_dim(self, name: str, *, allow_create: bool = True) -> Any:
        z3 = require_z3()
        if name not in self.sym_dims:
            if not allow_create:
                raise ValueError(f"Unknown symbolic dimension `{name}`")
            d = z3.Int(name)
            self.sym_dims[name] = d
            self.axioms.append(d >= 0)
        return self.sym_dims[name]

    def parse_annotation_dim(self, raw: int | str, loc: SourceLocation) -> Any | None:
        """Parse a single ``Shape(...)`` dimension expression and enforce ``>= 0``."""
        z3 = require_z3()
        if type(raw) is int:
            if raw < 0:
                self.hints.append(
                    Hint(
                        code=ReasonCode.INVALID_SPEC,
                        message=f"Negative literal tensor dimension `{raw}` in Shape annotation.",
                        location=loc,
                        suggestion="Use non-negative integer dimensions or symbolic dimension names.",
                    )
                )
                return None
            return z3.IntVal(raw)
        if not isinstance(raw, str):
            self.hints.append(
                Hint(
                    code=ReasonCode.INVALID_SPEC,
                    message=f"Unsupported tensor dimension `{raw!r}` in Shape annotation.",
                    location=loc,
                    suggestion="Use non-negative ints or affine integer strings in `Shape(...)`.",
                )
            )
            return None
        try:
            tree = ast.parse(raw, mode="eval").body
            div_checks: list[Any] = []
            expr = self._eval_dim_ast(tree, allow_create=True, div_checks=div_checks)
        except (SyntaxError, ValueError) as exc:
            self.hints.append(
                Hint(
                    code=ReasonCode.INVALID_SPEC,
                    message=f"Invalid dimension expression `{raw!r}` in Shape annotation: {exc}",
                    location=loc,
                    suggestion="Use non-negative integers, dimension names, `+`, `-`, `*`, and `//`.",
                )
            )
            return None
        for denom in div_checks:
            self.axioms.append(denom != 0)
        # Every valid runtime tensor dimension (including compound expressions like `N - 1`) is >= 0.
        self.axioms.append(expr >= 0)
        return expr

    def _eval_dim_ast(
        self,
        node: ast.AST,
        *,
        allow_create: bool,
        forbidden_names: frozenset[str] = frozenset(),
        const_ints: dict[str, int] | None = None,
        div_checks: list[Any] | None = None,
    ) -> Any:
        z3 = require_z3()
        if isinstance(node, ast.Constant) and type(node.value) is int:
            return z3.IntVal(node.value)
        if isinstance(node, ast.Name):
            if const_ints is not None and node.id in const_ints:
                return z3.IntVal(const_ints[node.id])
            if node.id in forbidden_names:
                raise ValueError(
                    f"identifier `{node.id}` refers to a local variable or parameter, not a symbolic shape dimension"
                )
            return self.get_dim(node.id, allow_create=allow_create)
        if isinstance(node, ast.UnaryOp):
            if isinstance(node.op, ast.UAdd):
                return self._eval_dim_ast(
                    node.operand,
                    allow_create=allow_create,
                    forbidden_names=forbidden_names,
                    const_ints=const_ints,
                    div_checks=div_checks,
                )
            if isinstance(node.op, ast.USub):
                return -self._eval_dim_ast(
                    node.operand,
                    allow_create=allow_create,
                    forbidden_names=forbidden_names,
                    const_ints=const_ints,
                    div_checks=div_checks,
                )
            raise ValueError(f"Unsupported unary dim operator in `{ast.unparse(node)}`")
        if isinstance(node, ast.BinOp):
            left = self._eval_dim_ast(
                node.left,
                allow_create=allow_create,
                forbidden_names=forbidden_names,
                const_ints=const_ints,
                div_checks=div_checks,
            )
            right = self._eval_dim_ast(
                node.right,
                allow_create=allow_create,
                forbidden_names=forbidden_names,
                const_ints=const_ints,
                div_checks=div_checks,
            )
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Mult):
                return left * right
            if isinstance(node.op, ast.FloorDiv):
                c_rhs = const_int(node.right)
                if c_rhs == 0:
                    raise ValueError("division by zero in dimension expression")
                if div_checks is not None and c_rhs is None:
                    div_checks.append(right)
                return py_floordiv(left, right)
        raise ValueError(f"Unsupported dim expr {ast.unparse(node)!r}")


def _safe_check(solver: Any, z3: Any) -> tuple[Any, ReasonCode | None]:
    try:
        v = solver.check()
    except z3.Z3Exception:
        return (z3.unknown, ReasonCode.SOLVER_UNKNOWN)
    if v == z3.unknown:
        return (z3.unknown, solver_unknown_reason(solver))
    return (v, None)


def _unknown_result(
    fn: ParsedFunction, gname: str, loc: SourceLocation, rc: ReasonCode | None
) -> CheckResult:
    code = rc or ReasonCode.SOLVER_UNKNOWN
    basis = (
        ProofBasis.SOLVER_TIMEOUT
        if code is ReasonCode.SOLVER_TIMEOUT
        else ProofBasis.SOLVER_UNKNOWN
    )
    label = "timed out" if code is ReasonCode.SOLVER_TIMEOUT else "returned unknown"
    return CheckResult(
        function=fn.name,
        qualname=fn.qualname,
        guarantee=gname,
        outcome=Outcome.INCONCLUSIVE,
        proof_basis=basis,
        reason_code=code,
        message=f"Cannot verify @{gname}: solver {label} on line {loc.line}.",
        location=loc,
    )


def _check_axioms_consistent(
    fn: ParsedFunction, gname: str, loc: SourceLocation, ctx: _ShapeContext, timeout_ms: int
) -> CheckResult | None:
    """Reject unsatisfiable shape axioms so proofs can never pass vacuously."""
    z3 = require_z3()
    if not ctx.axioms:
        return None
    solver = make_solver(timeout_ms)
    for ax in ctx.axioms:
        solver.add(ax)
    verdict, rc = _safe_check(solver, z3)
    if verdict == z3.unsat:
        msg = (
            f"Shape constraints (@requires and Shape annotations) on `{fn.qualname}` "
            "are unsatisfiable; shape verification cannot succeed non-vacuously."
        )
        return CheckResult(
            function=fn.name,
            qualname=fn.qualname,
            guarantee=gname,
            outcome=Outcome.INCONCLUSIVE,
            proof_basis=ProofBasis.UNPROVEN_SUBSET,
            reason_code=ReasonCode.INVALID_SPEC,
            message=f"Cannot verify @{gname}: {msg}",
            location=loc,
            hints=(
                Hint(
                    code=ReasonCode.INVALID_SPEC,
                    message=msg,
                    location=loc,
                    suggestion="Ensure `@requires` and `Shape(...)` dimension constraints admit non-negative integer dimensions.",
                ),
            ),
        )
    if verdict == z3.unknown:
        return _unknown_result(fn, gname, loc, rc)
    return None


def _check_shape_failures(
    fn: ParsedFunction, gname: str, ctx: _ShapeContext, timeout_ms: int
) -> CheckResult | None:
    z3 = require_z3()
    for fail in ctx.failures:
        solver = make_solver(timeout_ms)
        for ax in ctx.axioms:
            solver.add(ax)
        solver.add(fail.cond)
        verdict, rc = _safe_check(solver, z3)
        if verdict == z3.sat:
            model = solver.model()
            dims = {
                name: model.eval(dv, model_completion=True).as_long()
                for name, dv in sorted(ctx.sym_dims.items())
            }
            return CheckResult(
                function=fn.name,
                qualname=fn.qualname,
                guarantee=gname,
                outcome=Outcome.REFUTED,
                proof_basis=ProofBasis.COUNTEREXAMPLE_SMT,
                reason_code=ReasonCode.BROADCAST_INCOMPATIBLE,
                message=f"Refuted @{gname}: {fail.message} on line {fail.location.line} (dims={dims}).",
                location=fail.location,
                counterexample=Counterexample(inputs=dims),
            )
        if verdict == z3.unknown:
            return _unknown_result(fn, gname, fail.location, rc)
    return None


def check_broadcast_safe(
    fn: ParsedFunction,
    mod: ParsedModule,
    spec: ParsedGuarantee,
    *,
    timeout_ms: int = 5_000,
    cfg: SSACFG | None = None,
) -> CheckResult:
    """Verify every elementwise/broadcast, reshape, reduction, and matmul op has compatible dims."""
    require_z3()
    ctx, _ = _analyze_shapes(fn, mod, timeout_ms=timeout_ms, cfg=cfg)

    unsat_res = _check_axioms_consistent(fn, "broadcast_safe", spec.location, ctx, timeout_ms)
    if unsat_res is not None:
        return unsat_res

    fail_res = _check_shape_failures(fn, "broadcast_safe", ctx, timeout_ms)
    if fail_res is not None:
        return fail_res

    if ctx.hints:
        hints = _dedupe_hints(ctx.hints)
        first = hints[0]
        return CheckResult(
            function=fn.name,
            qualname=fn.qualname,
            guarantee="broadcast_safe",
            outcome=Outcome.INCONCLUSIVE,
            proof_basis=ProofBasis.UNPROVEN_SUBSET,
            reason_code=first.code,
            message=f"Cannot verify @broadcast_safe: {first.message}",
            location=first.location,
            hints=tuple(hints),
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
    cfg: SSACFG | None = None,
) -> CheckResult:
    """Verify all intermediate ops are shape-valid and output shape equals primary input shape."""
    z3 = require_z3()
    active_cfg = cfg if cfg is not None else lower_to_ssa(fn, mod)
    ctx, param_shapes = _analyze_shapes(fn, mod, timeout_ms=timeout_ms, cfg=active_cfg)

    unsat_res = _check_axioms_consistent(fn, "preserves_shape", spec.location, ctx, timeout_ms)
    if unsat_res is not None:
        return unsat_res

    suffix = active_cfg.rename_suffix
    target_arg = spec.shape_arg
    if target_arg is None:
        raw_args = list(fn.iter_arg_nodes())
        if fn.has_implicit_receiver() and raw_args:
            raw_args = raw_args[1:]
        target_arg = raw_args[0].arg if raw_args else None

    target_key = f"{target_arg}{suffix}" if target_arg is not None else None
    if target_key is None or target_key not in param_shapes:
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

    # Reject invalid intermediate broadcasts/matmuls/reshapes before inspecting output shape!
    fail_res = _check_shape_failures(fn, "preserves_shape", ctx, timeout_ms)
    if fail_res is not None:
        return fail_res

    in_shape = param_shapes[target_key]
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
        mismatch = (
            z3.Or(*(a != b for a, b in zip(in_shape, out_shape)))
            if in_shape
            else z3.BoolVal(False)
        )
        solver = make_solver(timeout_ms)
        for ax in ctx.axioms:
            solver.add(ax)
        solver.add(mismatch)
        verdict, rc = _safe_check(solver, z3)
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
            return _unknown_result(fn, "preserves_shape", rloc, rc)

    if ctx.hints:
        hints = _dedupe_hints(ctx.hints)
        first = hints[0]
        return CheckResult(
            function=fn.name,
            qualname=fn.qualname,
            guarantee="preserves_shape",
            outcome=Outcome.INCONCLUSIVE,
            proof_basis=ProofBasis.UNPROVEN_SUBSET,
            reason_code=first.code,
            message=f"Cannot verify @preserves_shape: {first.message}",
            location=first.location,
            hints=tuple(hints),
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


def _collect_dim_expr_names(node: ast.AST) -> set[str] | None:
    """Return symbolic identifiers referenced by a valid dimension AST, or None if invalid."""
    if isinstance(node, ast.Constant) and type(node.value) is int:
        return set()
    if isinstance(node, ast.Name):
        return {node.id}
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        return _collect_dim_expr_names(node.operand)
    if isinstance(node, ast.BinOp) and isinstance(
        node.op, (ast.Add, ast.Sub, ast.Mult, ast.FloorDiv)
    ):
        if isinstance(node.op, ast.FloorDiv) and const_int(node.right) == 0:
            return None
        left_names = _collect_dim_expr_names(node.left)
        right_names = _collect_dim_expr_names(node.right)
        if left_names is None or right_names is None:
            return None
        return left_names | right_names
    return None


def extract_shape_dim_names(
    fn: ParsedFunction,
    mod: ParsedModule,
    *,
    cfg: SSACFG | None = None,
) -> frozenset[str]:
    """Collect symbolic string dimension names from ``Shape(...)`` annotations on ``fn``'s parameters."""
    raw_args = list(fn.iter_arg_nodes())
    recv_name = raw_args[0].arg if (fn.has_implicit_receiver() and raw_args) else None
    if cfg is not None:
        suffix = cfg.rename_suffix
        recv_key = f"{recv_name}{suffix}" if recv_name is not None else None
        param_types: list[Any] = [
            pt for pkey, pt in cfg.param_types.items() if pkey != recv_key
        ]
    else:
        from guarantees.analyzer.static_types import annotation_scope_id

        ann_sid = annotation_scope_id(fn.node, mod.scope)
        param_types = [
            parse_type_annotation(arg.annotation, scope=mod.scope, scope_id=ann_sid)
            for arg in raw_args
            if arg.arg != recv_name
        ]
    dims: set[str] = set()
    for pt in param_types:
        if not isinstance(pt, TensorType):
            continue
        for raw in pt.dims:
            if not isinstance(raw, str):
                continue
            try:
                tree = ast.parse(raw, mode="eval").body
            except (SyntaxError, ValueError):
                continue
            names = _collect_dim_expr_names(tree)
            if names:
                dims.update(names)
    return frozenset(dims)


def is_shape_dim_requires(
    req: ParsedGuarantee,
    all_param_names: frozenset[str],
    sym_dims: frozenset[str],
) -> bool:
    """Return True iff ``req`` is a lambda referencing only symbolic shape dimension names."""
    if req.predicate_ast is None or not sym_dims:
        return False
    lam = req.predicate_ast
    lam_params = {
        a.arg for a in (*lam.args.posonlyargs, *lam.args.args, *lam.args.kwonlyargs)
    }
    body_reads = set(collect_free_reads(lam.body))
    ref_names = lam_params | body_reads
    if not ref_names:
        return False
    if ref_names & all_param_names:
        return False
    return ref_names.issubset(sym_dims)


def _encode_dim_requires_in_ctx(
    dim_reqs: Sequence[ParsedGuarantee],
    ctx: _ShapeContext,
) -> tuple[list[Any], list[Hint]]:
    clauses: list[Any] = []
    hints: list[Hint] = []
    for req in dim_reqs:
        if req.predicate_ast is None:
            hints.append(
                Hint(
                    code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                    message="Non-lambda shape-dimension @requires predicate cannot be encoded into Z3.",
                    location=req.location,
                    suggestion="Write shape-dimension @requires using an inline lambda over symbolic dimensions.",
                )
            )
            continue
        cond = _eval_dim_bool(req.predicate_ast.body, ctx)
        if cond is None:
            hints.append(
                Hint(
                    code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                    message="Shape-dimension @requires predicate cannot be encoded into Z3.",
                    location=req.location,
                    suggestion="Use integer comparisons and boolean operators (`and`, `or`, `not`) over symbolic dimension names.",
                )
            )
            continue
        clauses.append(cond)
    return (clauses, hints)


def encode_shape_dim_requires_z3(
    dim_reqs: Sequence[ParsedGuarantee],
    sym_dims: frozenset[str],
) -> tuple[list[Any], list[Hint]]:
    """Build Z3 boolean assertions for shape-dimension ``@requires`` predicates with ``dim >= 0``."""
    require_z3()
    ctx = _ShapeContext()
    for name in sorted(sym_dims):
        ctx.get_dim(name, allow_create=True)
    pred_clauses, hints = _encode_dim_requires_in_ctx(dim_reqs, ctx)
    return ([*ctx.axioms, *pred_clauses], hints)


def _analyze_shapes(
    fn: ParsedFunction,
    mod: ParsedModule,
    *,
    timeout_ms: int,
    cfg: SSACFG | None = None,
) -> tuple[_ShapeContext, dict[str, tuple[Any, ...]]]:
    active_cfg = cfg if cfg is not None else lower_to_ssa(fn, mod)
    suffix = active_cfg.rename_suffix
    raw_args = list(fn.iter_arg_nodes())
    recv_name = raw_args[0].arg if (fn.has_implicit_receiver() and raw_args) else None
    all_param_names = frozenset(
        name for a in raw_args for name in (a.arg, f"{a.arg}{suffix}")
    )

    ctx = _ShapeContext(
        filename=fn.filename,
        fn=fn,
        mod=mod,
        timeout_ms=timeout_ms,
        param_names=all_param_names,
    )
    env: dict[str, tuple[Any, ...]] = {}
    param_shapes: dict[str, tuple[Any, ...]] = {}
    init_int_like: set[str] = set()

    from guarantees.analyzer.static_types import annotation_scope_id

    ann_sid = annotation_scope_id(fn.node, mod.scope)
    for arg in raw_args:
        if arg.arg == recv_name:
            continue
        pkey = f"{arg.arg}{suffix}"
        pt = parse_type_annotation(arg.annotation, scope=mod.scope, scope_id=ann_sid)
        aloc = SourceLocation.from_node(fn.filename, arg)
        if isinstance(pt, TensorType):
            parsed_dims: list[Any] = []
            valid = True
            for d in pt.dims:
                pd = ctx.parse_annotation_dim(d, aloc)
                if pd is None:
                    valid = False
                    break
                parsed_dims.append(pd)
            if valid:
                tup = tuple(parsed_dims)
                env[pkey] = tup
                param_shapes[pkey] = tup
        elif isinstance(pt, (IntType, FloatType, BoolType)):
            env[pkey] = ()  # Scalar broadcasts with any shape
            if isinstance(pt, IntType):
                init_int_like.add(pkey)

    # Encode @requires predicates ONLY when every referenced identifier is a known
    # symbolic dimension name and NOT a function parameter name.
    sym_dim_names = frozenset(ctx.sym_dims.keys())
    dim_reqs = [
        req
        for req in fn.get_guarantees(GuaranteeKind.REQUIRES)
        if is_shape_dim_requires(req, all_param_names, sym_dim_names)
    ]
    if dim_reqs:
        dim_clauses, dim_hints = _encode_dim_requires_in_ctx(dim_reqs, ctx)
        ctx.axioms.extend(dim_clauses)
        ctx.hints.extend(dim_hints)

    if not param_shapes:
        if not ctx.hints:
            ctx.hints.append(
                Hint(
                    code=ReasonCode.MISSING_SHAPE_ANNOTATION,
                    message=f"No parameter in `{fn.qualname}` carries a `Shape(...)` annotation.",
                    location=fn.location,
                    suggestion='Annotate array/tensor parameters with `Annotated[Any, Shape("B", "N")]`.',
                )
            )
        return (ctx, param_shapes)

    init_state = _ShapePathState(
        env=env,
        bound_locals=all_param_names,
        const_ints={},
        int_like_vars=frozenset(init_int_like),
    )
    _walk_shape_cfg(active_cfg, init_state, ctx)
    return (ctx, param_shapes)


def _state_signature(
    bb_id: int, st: _ShapePathState
) -> tuple[
    int,
    tuple[tuple[str, tuple[str, ...]], ...],
    tuple[tuple[str, int], ...],
    tuple[str, ...],
    tuple[tuple[str, bool], ...],
]:
    env_sig = tuple(
        (k, tuple(str(d) for d in v)) for k, v in sorted(st.env.items())
    )
    ci_sig = tuple(sorted(st.const_ints.items()))
    il_sig = tuple(sorted(st.int_like_vars))
    cb_sig = tuple(sorted(st.const_bools.items()))
    return (bb_id, env_sig, ci_sig, il_sig, cb_sig)


def _is_builtin_range_call(expr: ast.expr, ctx: _ShapeContext) -> bool:
    if not (isinstance(expr, ast.Call) and isinstance(expr.func, ast.Name)):
        return False
    if ctx.mod is None or ctx.mod.scope is None or ctx.fn is None:
        return False
    sid = id(ctx.fn.node)
    if sid not in ctx.mod.scope.scopes:
        return False
    ref = ctx.mod.scope.resolve_name(expr.func.id, sid)
    return not ref.is_shadowed_builtin and ref.canonical == "builtins.range"


def _walk_shape_cfg(
    cfg: SSACFG, init_state: _ShapePathState, ctx: _ShapeContext
) -> None:
    """Walk Stage 3 ``SSACFG`` blocks with per-path branch environments and fail-closed stops."""
    work: list[tuple[int, _ShapePathState]] = [(cfg.entry_id, init_state)]
    seen: set[Any] = set()
    visited_steps = 0

    while work:
        bb_id, st = work.pop(0)
        if bb_id not in cfg.blocks:
            continue
        sig = _state_signature(bb_id, st)
        if sig in seen:
            continue
        seen.add(sig)
        visited_steps += 1
        if visited_steps > DEFAULT_MAX_SHAPE_PATHS:
            ctx.hints.append(
                Hint(
                    code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                    message=(
                        f"Symbolic shape analysis exceeded the maximum path limit "
                        f"({DEFAULT_MAX_SHAPE_PATHS})."
                    ),
                    location=ctx.fn.location,
                    suggestion="Factor deeply nested conditional branches into smaller helper functions.",
                )
            )
            return

        lp = cfg.loop_by_header(bb_id)
        if lp is not None:
            ctx.hints.append(
                Hint(
                    code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                    message=f"Loop (`{lp.kind}`) on line {lp.location.line} is outside symbolic shape verification.",
                    location=lp.location,
                    suggestion="Verify tensor shapes on straight-line or conditional expressions outside loops.",
                )
            )
            continue

        bb = cfg.blocks[bb_id]
        cur_env = dict(st.env)
        bound = set(st.bound_locals)
        consts = dict(st.const_ints)
        const_bools = dict(st.const_bools)
        int_like = set(st.int_like_vars)
        cur_st = _ShapePathState(cur_env, frozenset(bound), consts, frozenset(int_like), const_bools)

        for ins in bb.instrs:
            if isinstance(ins, PhiInstr):
                tname = ins.target.name
                if len(cur_env.get(tname, ())) > 0 or not isinstance(
                    ins.target.typ, IntType
                ):
                    int_like.discard(tname)
                cur_st = _ShapePathState(cur_env, frozenset(bound), consts, frozenset(int_like), const_bools)
                continue

            if isinstance(ins, (GhostTick, GhostAlloc, GhostTaint, TryPopInstr, ExceptMatchInstr)):
                continue

            if isinstance(ins, TryPushInstr):
                ctx.hints.append(
                    Hint(
                        code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                        message=f"`try`/`except` block on line {ins.location.line} is outside symbolic shape verification.",
                        location=ins.location,
                        suggestion="Extract tensor shape computations outside `try` blocks.",
                    )
                )
                break

            if isinstance(ins, (WithEnterInstr, WithExitInstr)):
                if isinstance(ins, WithEnterInstr):
                    _check_expr_for_side_shapes(ins.context_expr, cur_st, ctx)
                    for dv in (*ins.defined_vars, *ins.walrus_defs):
                        int_like.discard(dv.name)
                        const_bools.pop(dv.name, None)
                    cur_st = _ShapePathState(cur_env, frozenset(bound), consts, frozenset(int_like), const_bools)
                ctx.hints.append(
                    Hint(
                        code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                        message=f"Context manager (`with`) on line {ins.location.line} is outside symbolic shape verification.",
                        location=ins.location,
                        suggestion="Extract tensor shape computations outside `with` blocks.",
                    )
                )
                break

            if isinstance(ins, MatchCaseInstr):
                _check_expr_for_side_shapes(ins.subject, cur_st, ctx)
                ctx.hints.append(
                    Hint(
                        code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                        message=f"`match`/`case` statement on line {ins.location.line} is outside symbolic shape verification.",
                        location=ins.location,
                        suggestion="Replace `match` with explicit `if`/`elif`/`else` branches.",
                    )
                )
                break

            if isinstance(ins, AssertInstr):
                _check_cond_expr(ins.test, cur_st, ctx)
                if ins.msg is not None:
                    _check_expr_for_side_shapes(ins.msg, cur_st, ctx)
                ctx.hints.append(
                    Hint(
                        code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                        message=f"`assert` statement on line {ins.location.line} is outside symbolic shape verification.",
                        location=ins.location,
                        suggestion="Express dimension preconditions using `@requires` on symbolic dimension names.",
                    )
                )
                break

            if isinstance(ins, RaiseInstr):
                if ins.exc is not None:
                    _check_expr_for_side_shapes(ins.exc, cur_st, ctx)
                if ins.cause is not None:
                    _check_expr_for_side_shapes(ins.cause, cur_st, ctx)
                ctx.hints.append(
                    Hint(
                        code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                        message=f"`raise` statement on line {ins.location.line} is outside symbolic shape verification.",
                        location=ins.location,
                        suggestion="Express input preconditions via `@requires` instead of raising.",
                    )
                )
                break

            if isinstance(ins, DeleteInstr):
                ctx.hints.append(
                    Hint(
                        code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                        message=f"`del` statement on line {ins.location.line} is outside symbolic shape verification.",
                        location=ins.location,
                        suggestion="Avoid `del` inside shape-verified functions.",
                    )
                )
                break

            if isinstance(
                ins,
                (
                    UnpackAssignInstr,
                    IndexSetInstr,
                    AttrSetInstr,
                    ForIterStepInstr,
                    ImportInstr,
                    FuncOrClassDefInstr,
                    ScopeDeclInstr,
                ),
            ):
                if isinstance(ins, UnpackAssignInstr):
                    _check_expr_for_side_shapes(ins.expr, cur_st, ctx)
                    for dv in (*ins.defined_vars, *ins.walrus_defs):
                        int_like.discard(dv.name)
                        const_bools.pop(dv.name, None)
                    cur_st = _ShapePathState(cur_env, frozenset(bound), consts, frozenset(int_like), const_bools)
                elif isinstance(ins, ForIterStepInstr):
                    range_target = (
                        ins.target.var.name
                        if (
                            ins.target.kind == "name"
                            and ins.target.var is not None
                            and _is_builtin_range_call(ins.iter_expr, ctx)
                        )
                        else None
                    )
                    for dv in ins.defined_vars:
                        const_bools.pop(dv.name, None)
                        if range_target is not None and dv.name == range_target:
                            int_like.add(dv.name)
                        else:
                            int_like.discard(dv.name)
                    for dv in ins.walrus_defs:
                        int_like.discard(dv.name)
                        const_bools.pop(dv.name, None)
                    cur_st = _ShapePathState(cur_env, frozenset(bound), consts, frozenset(int_like), const_bools)
                elif isinstance(ins, (IndexSetInstr, AttrSetInstr)):
                    _check_expr_for_side_shapes(ins.value, cur_st, ctx)
                ctx.hints.append(
                    Hint(
                        code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                        message=f"Statement `{type(ins).__name__}` on line {ins.location.line} is outside symbolic shape verification.",
                        location=ins.location,
                        suggestion="Use simple variable assignments and return expressions for shape verification.",
                    )
                )
                break

            if isinstance(ins, UnsupportedStmtInstr):
                ctx.hints.append(
                    Hint(
                        code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                        message=ins.reason,
                        location=ins.location,
                        suggestion="Simplify the function to typed assignments, conditionals, and tensor operations.",
                    )
                )
                break

            if isinstance(ins, AssignInstr):
                if ins.is_ann_only or ins.expr is None:
                    continue
                tname = ins.target.name
                bound.add(tname)
                cval = _eval_const_int(ins.expr, consts)
                if cval is not None:
                    consts[tname] = cval
                    const_bools.pop(tname, None)
                    int_like.add(tname)
                    cur_env[tname] = ()
                else:
                    consts.pop(tname, None)
                    bval: bool | None = None
                    if _is_bool_valued_expr(ins.expr, const_bools):
                        bval = _eval_const_bool(ins.expr, consts, const_bools)
                    if bval is not None:
                        const_bools[tname] = bval
                        int_like.discard(tname)
                        cur_env[tname] = ()
                    else:
                        const_bools.pop(tname, None)
                        shp = _eval_shape(ins.expr, cur_st, ctx)
                        if shp is not None:
                            cur_env[tname] = shp
                        else:
                            cur_env.pop(tname, None)
                        if (
                            (shp is not None and len(shp) > 0)
                            or isinstance(ins.target.typ, (TensorType, FloatType))
                        ):
                            int_like.discard(tname)
                            consts.pop(tname, None)
                        elif isinstance(ins.expr, ast.Name):
                            if ins.expr.id in int_like:
                                int_like.add(tname)
                            else:
                                int_like.discard(tname)
                        elif isinstance(ins.target.typ, IntType) and (
                            tname not in cur_env or cur_env[tname] == ()
                        ):
                            int_like.add(tname)
                        else:
                            int_like.discard(tname)
                cur_st = _ShapePathState(cur_env, frozenset(bound), consts, frozenset(int_like), const_bools)
                continue

            if isinstance(ins, AugAssignInstr):
                loc = ins.location
                if not isinstance(ins.target_ast, ast.Name):
                    _eval_shape(ins.value, cur_st, ctx)
                    ctx.hints.append(
                        Hint(
                            code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                            message=f"Augmented assignment to `{ast.unparse(ins.target_ast)}` on line {loc.line} is unsupported.",
                            location=loc,
                            suggestion="Use simple variable augmented assignment (`x += y`).",
                        )
                    )
                    continue
                tname = ins.target_ast.id
                rhs_is_int_like = (
                    _eval_const_int(ins.value, consts) is not None
                    or (isinstance(ins.value, ast.Name) and ins.value.id in int_like)
                )
                if not (
                    tname in int_like
                    and not isinstance(ins.op, ast.Div)
                    and rhs_is_int_like
                ):
                    int_like.discard(tname)
                consts.pop(tname, None)
                const_bools.pop(tname, None)
                bound.add(tname)
                cur_st = _ShapePathState(cur_env, frozenset(bound), consts, frozenset(int_like), const_bools)
                l_shp = cur_env.get(tname)
                r_shp = _eval_shape(ins.value, cur_st, ctx)
                if l_shp is None:
                    ctx.hints.append(
                        Hint(
                            code=ReasonCode.MISSING_SHAPE_ANNOTATION,
                            message=f"Variable `{tname}` has unknown symbolic shape in augmented assignment on line {loc.line}.",
                            location=loc,
                            suggestion=f'Annotate `{tname}` with `Annotated[Any, Shape(...)]`.',
                        )
                    )
                    continue
                if r_shp is None:
                    cur_env.pop(tname, None)
                    continue
                if isinstance(ins.op, ast.MatMult):
                    m_shp = _matmul_shapes(l_shp, r_shp, loc, ctx)
                    if m_shp is not None:
                        cur_env[tname] = m_shp
                    else:
                        cur_env.pop(tname, None)
                else:
                    _inplace_broadcast_check(l_shp, r_shp, loc, ctx)
                    cur_env[tname] = l_shp
                continue

            if isinstance(ins, ExprInstr):
                if not (isinstance(ins.expr, ast.Constant) and isinstance(ins.expr.value, str)):
                    _eval_shape(ins.expr, cur_st, ctx)
                continue

            if isinstance(ins, ReturnInstr):
                if ins.value is None:
                    msg = (
                        f"Implicit fall-through (`return None`) on line {ins.location.line} lacks a tensor shape."
                        if ins.is_implicit
                        else f"Bare `return` (`None`) on line {ins.location.line} lacks a tensor shape."
                    )
                    ctx.hints.append(
                        Hint(
                            code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                            message=msg,
                            location=ins.location,
                            suggestion="Return an explicitly shaped tensor on every control-flow path.",
                        )
                    )
                    break
                shp = _eval_shape(ins.value, cur_st, ctx)
                if shp is not None:
                    ctx.returns.append((shp, ins.location))
                break

            if isinstance(ins, BranchInstr):
                _check_cond_expr(ins.cond, cur_st, ctx)
                cb = _eval_const_bool(ins.cond, consts, const_bools)
                true_consts, false_consts = _refine_branch_consts(
                    ins.cond, consts, int_like_vars=int_like, tensor_env=cur_env
                )
                if cb is not False:
                    work.append(
                        (
                            ins.true_bb,
                            _ShapePathState(
                                dict(cur_env),
                                frozenset(bound),
                                true_consts,
                                frozenset(int_like),
                                dict(const_bools),
                            ),
                        )
                    )
                if cb is not True:
                    work.append(
                        (
                            ins.false_bb,
                            _ShapePathState(
                                dict(cur_env),
                                frozenset(bound),
                                false_consts,
                                frozenset(int_like),
                                dict(const_bools),
                            ),
                        )
                    )
                break

            if isinstance(ins, JumpInstr):
                work.append(
                    (
                        ins.target_bb,
                        _ShapePathState(
                            dict(cur_env),
                            frozenset(bound),
                            dict(consts),
                            frozenset(int_like),
                            dict(const_bools),
                        ),
                    )
                )
                break


def _check_expr_for_side_shapes(
    expr: ast.expr, st: _ShapePathState, ctx: _ShapeContext
) -> None:
    """Inspect arbitrary subexpressions for broadcast/matmul errors without failing on literals."""
    if isinstance(expr, ast.Constant):
        return
    if isinstance(expr, ast.Name) and expr.id not in st.env:
        return
    _eval_shape(expr, st, ctx)


def _eval_const_int(expr: ast.expr, const_ints: Mapping[str, int]) -> int | None:
    if isinstance(expr, ast.Constant) and type(expr.value) is int:
        return expr.value
    if isinstance(expr, ast.Name):
        return const_ints.get(expr.id)
    if isinstance(expr, ast.UnaryOp):
        v = _eval_const_int(expr.operand, const_ints)
        if v is None:
            return None
        if isinstance(expr.op, ast.UAdd):
            return +v
        if isinstance(expr.op, ast.USub):
            return -v
        if isinstance(expr.op, ast.Invert):
            return ~v
        return None
    if isinstance(expr, ast.BinOp):
        lv = _eval_const_int(expr.left, const_ints)
        rv = _eval_const_int(expr.right, const_ints)
        if lv is None or rv is None:
            return None
        if isinstance(expr.op, ast.Add):
            return lv + rv
        if isinstance(expr.op, ast.Sub):
            return lv - rv
        if isinstance(expr.op, ast.Mult):
            return lv * rv
        if isinstance(expr.op, ast.FloorDiv):
            return lv // rv if rv != 0 else None
        if isinstance(expr.op, ast.Mod):
            return lv % rv if rv != 0 else None
    return None


def _refine_branch_consts(
    cond: ast.expr,
    consts: Mapping[str, int],
    int_like_vars: AbstractSet[str] = frozenset(),
    tensor_env: Mapping[str, tuple[Any, ...]] | None = None,
) -> tuple[dict[str, int], dict[str, int]]:
    """Derive constant-integer bindings implied by simple equality/inequality guards."""
    true_consts = dict(consts)
    false_consts = dict(consts)
    if isinstance(cond, ast.UnaryOp) and isinstance(cond.op, ast.Not):
        inner_true, inner_false = _refine_branch_consts(
            cond.operand, consts, int_like_vars=int_like_vars, tensor_env=tensor_env
        )
        return (inner_false, inner_true)
    if isinstance(cond, ast.BoolOp):
        if isinstance(cond.op, ast.And):
            for v in cond.values:
                vt, _ = _refine_branch_consts(
                    v, true_consts, int_like_vars=int_like_vars, tensor_env=tensor_env
                )
                for k, val in vt.items():
                    if k not in true_consts:
                        true_consts[k] = val
            return (true_consts, false_consts)
        if isinstance(cond.op, ast.Or):
            for v in cond.values:
                _, vf = _refine_branch_consts(
                    v, false_consts, int_like_vars=int_like_vars, tensor_env=tensor_env
                )
                for k, val in vf.items():
                    if k not in false_consts:
                        false_consts[k] = val
            return (true_consts, false_consts)
        return (true_consts, false_consts)
    if isinstance(cond, ast.Compare) and len(cond.ops) == 1 and len(cond.comparators) == 1:
        op = cond.ops[0]
        left = cond.left
        right = cond.comparators[0]
        name: str | None = None
        cval: int | None = None
        if isinstance(left, ast.Name):
            c = _eval_const_int(right, consts)
            if c is not None:
                name, cval = left.id, c
        if name is None and isinstance(right, ast.Name):
            c = _eval_const_int(left, consts)
            if c is not None:
                name, cval = right.id, c
        if name is not None and cval is not None:
            is_refinable = (name in consts or name in int_like_vars) and (
                tensor_env is None or len(tensor_env.get(name, ())) == 0
            )
            if is_refinable:
                if isinstance(op, ast.Eq):
                    if name not in true_consts:
                        true_consts[name] = cval
                elif isinstance(op, ast.NotEq):
                    if name not in false_consts:
                        false_consts[name] = cval
    return (true_consts, false_consts)


def _is_bool_valued_expr(expr: ast.expr, const_bools: Mapping[str, bool]) -> bool:
    """Return True when ``expr`` is syntactically guaranteed to evaluate to a ``bool``."""
    return (
        (isinstance(expr, ast.Constant) and type(expr.value) is bool)
        or (isinstance(expr, ast.Name) and expr.id in const_bools)
        or isinstance(expr, ast.Compare)
        or (isinstance(expr, ast.UnaryOp) and isinstance(expr.op, ast.Not))
        or (
            isinstance(expr, ast.BoolOp)
            and all(_is_bool_valued_expr(v, const_bools) for v in expr.values)
        )
    )


def _eval_const_bool(
    expr: ast.expr,
    const_ints: Mapping[str, int],
    const_bools: Mapping[str, bool] | None = None,
) -> bool | None:
    if isinstance(expr, ast.Constant):
        return bool(expr.value)
    if isinstance(expr, ast.Name):
        if const_bools and expr.id in const_bools:
            return const_bools[expr.id]
        if expr.id in const_ints:
            return bool(const_ints[expr.id])
        return None
    if isinstance(expr, ast.UnaryOp) and isinstance(expr.op, ast.Not):
        inner = _eval_const_bool(expr.operand, const_ints, const_bools)
        return None if inner is None else (not inner)
    if isinstance(expr, ast.BoolOp):
        if isinstance(expr.op, ast.And):
            saw_unknown = False
            for v in expr.values:
                bv = _eval_const_bool(v, const_ints, const_bools)
                if bv is False:
                    return None if saw_unknown else False
                if bv is None:
                    saw_unknown = True
            return None if saw_unknown else True
        if isinstance(expr.op, ast.Or):
            saw_unknown = False
            for v in expr.values:
                bv = _eval_const_bool(v, const_ints, const_bools)
                if bv is True:
                    return None if saw_unknown else True
                if bv is None:
                    saw_unknown = True
            return None if saw_unknown else False
        return None
    if isinstance(expr, ast.Compare):
        lv = _eval_const_int(expr.left, const_ints)
        if lv is None:
            return None
        cur = lv
        for op, comp in zip(expr.ops, expr.comparators):
            rv = _eval_const_int(comp, const_ints)
            if rv is None:
                return None
            if isinstance(op, ast.Eq):
                ok = cur == rv
            elif isinstance(op, ast.NotEq):
                ok = cur != rv
            elif isinstance(op, ast.Lt):
                ok = cur < rv
            elif isinstance(op, ast.LtE):
                ok = cur <= rv
            elif isinstance(op, ast.Gt):
                ok = cur > rv
            elif isinstance(op, ast.GtE):
                ok = cur >= rv
            else:
                return None
            if not ok:
                return False
            cur = rv
        return True
    return None


def _check_cond_expr(
    expr: ast.expr, st: _ShapePathState, ctx: _ShapeContext
) -> None:
    """Validate any tensor operations embedded inside a branch or ternary condition."""
    if isinstance(expr, ast.Constant):
        return
    if isinstance(expr, ast.Name):
        if expr.id in st.env:
            return
        return
    if isinstance(expr, ast.UnaryOp):
        _check_cond_expr(expr.operand, st, ctx)
        return
    if isinstance(expr, ast.BoolOp):
        for v in expr.values:
            _check_cond_expr(v, st, ctx)
        return
    if isinstance(expr, ast.Compare):
        left = _eval_shape_if_tensor_expr(expr.left, st, ctx)
        for op, comp in zip(expr.ops, expr.comparators):
            right = _eval_shape_if_tensor_expr(comp, st, ctx)
            if (
                left is not None
                and right is not None
                and not isinstance(op, (ast.Is, ast.IsNot, ast.In, ast.NotIn))
            ):
                _broadcast_shapes(left, right, SourceLocation.from_node(ctx.filename, expr), ctx)
            left = right
        return
    _eval_shape_if_tensor_expr(expr, st, ctx)


def _eval_shape_if_tensor_expr(
    expr: ast.expr, st: _ShapePathState, ctx: _ShapeContext
) -> tuple[Any, ...] | None:
    if isinstance(expr, ast.Constant):
        return () if isinstance(expr.value, (int, float, bool)) else None
    if isinstance(expr, ast.Name) and expr.id not in st.env:
        return None
    return _eval_shape(expr, st, ctx)


def _shapes_provably_equal(
    a: tuple[Any, ...], b: tuple[Any, ...], ctx: _ShapeContext
) -> bool:
    if len(a) != len(b):
        return False
    if not a:
        return True
    z3 = require_z3()
    solver = make_solver(ctx.timeout_ms)
    for ax in ctx.axioms:
        solver.add(ax)
    solver.add(z3.Or(*(da != db for da, db in zip(a, b))))
    verdict, _ = _safe_check(solver, z3)
    return verdict == z3.unsat


def _resolve_array_call(
    func_expr: ast.expr, st: _ShapePathState, ctx: _ShapeContext
) -> tuple[str | None, bool]:
    """Return ``(canonical_op_name, is_module_call)`` for recognized array-library calls."""
    scope = ctx.mod.scope
    if scope is None:
        return (None, False)
    sid = id(ctx.fn.node)
    if sid not in scope.scopes:
        return (None, False)

    if isinstance(func_expr, ast.Name):
        if func_expr.id in st.env:
            return (None, False)
        ref = scope.resolve_name(func_expr.id, sid)
        if ref.is_shadowed_builtin or ref.canonical is None:
            return (None, False)
        if ref.canonical == "builtins.abs":
            return ("builtins.abs", True)
        if any(ref.canonical.startswith(pref) for pref in _ARRAY_MODULE_PREFIXES):
            return (ref.canonical, True)
        return (None, False)

    if isinstance(func_expr, ast.Attribute):
        # Check whether the attribute base is an imported array library module (e.g. `np`, `torch`, `F`).
        ref = scope.resolve_call(func_expr, sid)
        if ref.kind == "import" and ref.canonical is not None:
            if any(ref.canonical.startswith(pref) for pref in _ARRAY_MODULE_PREFIXES):
                return (ref.canonical, True)
            if ref.canonical == "builtins.abs":
                return ("builtins.abs", True)
            return (ref.canonical, True)
        # Also detect `mod.sub.func` if root is an imported module.
        root: ast.AST = func_expr.value
        while isinstance(root, ast.Attribute):
            root = root.value
        if isinstance(root, ast.Name) and root.id not in st.env:
            rref = scope.resolve_name(root.id, sid)
            if rref.kind == "import" and rref.canonical in _ARRAY_MODULES:
                return (ref.canonical, True)
            if rref.kind == "import":
                return (ref.canonical, True)
    return (None, False)


def _eval_shape(
    expr: ast.expr, st: _ShapePathState, ctx: _ShapeContext
) -> tuple[Any, ...] | None:
    loc = SourceLocation.from_node(ctx.filename, expr)

    if isinstance(expr, ast.Constant) and isinstance(expr.value, (int, float, bool)):
        return ()
    if isinstance(expr, ast.Name):
        if expr.id in st.env:
            return st.env[expr.id]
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
        if isinstance(expr.op, (ast.UAdd, ast.USub, ast.Invert)):
            return _eval_shape(expr.operand, st, ctx)
        if isinstance(expr.op, ast.Not):
            ctx.hints.append(
                Hint(
                    code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                    message=f"Boolean negation `not` on line {loc.line} does not preserve tensor shape.",
                    location=loc,
                    suggestion="Use elementwise logical negation (e.g., `~x` or a library helper) instead of `not`.",
                )
            )
            return None
        ctx.hints.append(
            Hint(
                code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                message=f"Unsupported unary operator `{type(expr.op).__name__}` on line {loc.line}.",
                location=loc,
                suggestion="Use `+`, `-`, or `~` for shape-preserving unary operations.",
            )
        )
        return None
    if isinstance(expr, ast.Attribute) and expr.attr == "T":
        inner = _eval_shape(expr.value, st, ctx)
        return tuple(reversed(inner)) if inner is not None else None
    if isinstance(expr, ast.BinOp):
        ls = _eval_shape(expr.left, st, ctx)
        rs = _eval_shape(expr.right, st, ctx)
        if ls is None or rs is None:
            return None
        if isinstance(expr.op, ast.MatMult):
            return _matmul_shapes(ls, rs, loc, ctx)
        return _broadcast_shapes(ls, rs, loc, ctx)
    if isinstance(expr, ast.Compare):
        ls = _eval_shape(expr.left, st, ctx)
        if ls is None:
            return None
        if len(expr.ops) > 1:
            shapes = [ls]
            for comp in expr.comparators:
                rs = _eval_shape(comp, st, ctx)
                if rs is None:
                    return None
                shapes.append(rs)
            if any(len(shp) > 0 for shp in shapes):
                ctx.hints.append(
                    Hint(
                        code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                        message=(
                            f"Chained comparison `{ast.unparse(expr)}` on non-scalar tensors "
                            "raises ValueError on multi-element arrays."
                        ),
                        location=loc,
                        suggestion=(
                            "Split chained tensor comparisons using elementwise `&` "
                            "(e.g., `(a < b) & (b < c)`)."
                        ),
                    )
                )
                return None
            return ()
        op = expr.ops[0]
        rs = _eval_shape(expr.comparators[0], st, ctx)
        if rs is None:
            return None
        if isinstance(op, (ast.Is, ast.IsNot, ast.In, ast.NotIn)):
            return ()
        return _broadcast_shapes(ls, rs, loc, ctx)
    if isinstance(expr, ast.IfExp):
        _check_cond_expr(expr.test, st, ctx)
        ts = _eval_shape(expr.body, st, ctx)
        fs = _eval_shape(expr.orelse, st, ctx)
        if ts is None or fs is None:
            return None
        if _shapes_provably_equal(ts, fs, ctx):
            return ts
        ctx.hints.append(
            Hint(
                code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                message=f"Conditional tensor shape in `{ast.unparse(expr)}` may differ across branches on line {loc.line}.",
                location=loc,
                suggestion="Ensure both branches of `a if cond else b` provably have identical shapes.",
            )
        )
        return None
    if isinstance(expr, ast.Call):
        return _eval_call_shape(expr, st, ctx)

    ctx.hints.append(
        Hint(
            code=ReasonCode.UNSUPPORTED_CONSTRUCT,
            message=f"Expression `{ast.unparse(expr)}` on line {loc.line} has unknown shape semantics.",
            location=loc,
            suggestion="Simplify tensor expression or add explicit Shape annotations.",
        )
    )
    return None


def _eval_call_shape(
    expr: ast.Call, st: _ShapePathState, ctx: _ShapeContext
) -> tuple[Any, ...] | None:
    loc = SourceLocation.from_node(ctx.filename, expr)
    if any(isinstance(a, ast.Starred) for a in expr.args) or any(
        k.arg is None for k in expr.keywords
    ):
        ctx.hints.append(
            Hint(
                code=ReasonCode.STAR_ARGS,
                message=f"Unpacked `*args`/`**kwargs` in `{ast.unparse(expr)}` on line {loc.line} is unsupported.",
                location=loc,
                suggestion="Pass explicit positional and keyword arguments.",
            )
        )
        return None

    canon, is_mod_call = _resolve_array_call(expr.func, st, ctx)
    is_method = isinstance(expr.func, ast.Attribute) and not is_mod_call

    if is_method:
        assert isinstance(expr.func, ast.Attribute)
        # Always evaluate the receiver expression (even chained `(x + y).clip(...)`!).
        recv = _eval_shape(expr.func.value, st, ctx)
        if recv is None:
            # Still inspect call arguments for broadcast errors before failing closed.
            for a in expr.args:
                _check_expr_for_side_shapes(a, st, ctx)
            for kw in expr.keywords:
                _check_expr_for_side_shapes(kw.value, st, ctx)
            return None
        op_name = expr.func.attr
        op_args = list(expr.args)
        lib_prefix = ""
        base: tuple[Any, ...] | None = recv
    else:
        if canon is None or (
            canon != "builtins.abs"
            and not any(canon.startswith(p) for p in _ARRAY_MODULE_PREFIXES)
        ):
            for a in expr.args:
                _check_expr_for_side_shapes(a, st, ctx)
            for kw in expr.keywords:
                _check_expr_for_side_shapes(kw.value, st, ctx)
            ctx.hints.append(
                Hint(
                    code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                    message=f"Tensor operation `{ast.unparse(expr)}` is not a recognized array library op.",
                    location=loc,
                    suggestion="Import operations from numpy/torch/jax.numpy/cupy or use tensor methods.",
                )
            )
            return None
        lib_prefix, op_name = canon.rsplit(".", 1)
        if not expr.args:
            ctx.hints.append(
                Hint(
                    code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                    message=f"Missing tensor argument in `{ast.unparse(expr)}` on line {loc.line}.",
                    location=loc,
                    suggestion="Pass a shaped tensor as the first argument.",
                )
            )
            return None
        base = _eval_shape(expr.args[0], st, ctx)
        op_args = list(expr.args[1:])
        if base is None:
            for a in op_args:
                _check_expr_for_side_shapes(a, st, ctx)
            return None

    assert base is not None
    kw = {k.arg: k.value for k in expr.keywords if k.arg is not None}

    if op_name in _UNARY_PRESERVING_OPS:
        if op_args or kw:
            for a in op_args:
                _check_expr_for_side_shapes(a, st, ctx)
            for v in kw.values():
                _check_expr_for_side_shapes(v, st, ctx)
            ctx.hints.append(
                Hint(
                    code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                    message=f"Unexpected extra arguments to unary op `{ast.unparse(expr)}` on line {loc.line}.",
                    location=loc,
                    suggestion=f"Call `{op_name}` with a single tensor operand.",
                )
            )
            return None
        return base

    if op_name == "softmax":
        return _eval_softmax(base, op_args, kw, expr, loc, ctx)

    if op_name in ("clip", "clamp"):
        return _eval_clip(base, op_args, kw, expr, st, loc, ctx)

    if op_name == "transpose":
        return _eval_transpose(base, op_args, kw, expr, loc, ctx, is_method=is_method, lib_prefix=lib_prefix)

    if op_name == "swapaxes":
        return _eval_swapaxes(base, op_args, kw, expr, loc, ctx)

    if op_name == "matmul":
        if len(op_args) != 1 or kw:
            ctx.hints.append(
                Hint(
                    code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                    message=f"`matmul` expects 2 operands without keywords in `{ast.unparse(expr)}`.",
                    location=loc,
                    suggestion="Use `a @ b` or `matmul(a, b)`.",
                )
            )
            return None
        rs = _eval_shape(op_args[0], st, ctx)
        return _matmul_shapes(base, rs, loc, ctx) if rs is not None else None

    if op_name == "dot":
        return _eval_dot(base, op_args, kw, expr, st, loc, ctx, lib_prefix=lib_prefix)

    if op_name == "reshape":
        return _eval_reshape(base, op_args, kw, expr, st, loc, ctx)

    if op_name in _REDUCTION_OPS:
        return _eval_reduction(base, op_args, kw, expr, loc, ctx)

    for a in op_args:
        _check_expr_for_side_shapes(a, st, ctx)
    for v in kw.values():
        _check_expr_for_side_shapes(v, st, ctx)
    ctx.hints.append(
        Hint(
            code=ReasonCode.UNSUPPORTED_CONSTRUCT,
            message=f"Tensor operation `{ast.unparse(expr)}` has no shape transfer rule.",
            location=loc,
            suggestion="Use standard elementwise ops, `@` matmul, `.T`, `transpose`, `swapaxes`, `clip`, `reshape`, or reduction ops.",
        )
    )
    return None


def _eval_softmax(
    base: tuple[Any, ...],
    op_args: list[ast.expr],
    kw: dict[str, ast.expr],
    expr: ast.Call,
    loc: SourceLocation,
    ctx: _ShapeContext,
) -> tuple[Any, ...] | None:
    z3 = require_z3()
    allowed_kw = {"axis", "dim"}
    if not set(kw).issubset(allowed_kw) or len(op_args) > 1 or (op_args and kw) or len(kw) > 1:
        ctx.hints.append(
            Hint(
                code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                message=f"Unsupported arguments to `softmax` in `{ast.unparse(expr)}`.",
                location=loc,
                suggestion="Pass at most one constant integer `axis=` or `dim=` argument.",
            )
        )
        return None
    ax_node = op_args[0] if op_args else kw.get("axis", kw.get("dim"))
    if ax_node is not None and not (isinstance(ax_node, ast.Constant) and ax_node.value is None):
        raw_ax = const_int(ax_node)
        if raw_ax is None:
            ctx.hints.append(
                Hint(
                    code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                    message=f"Non-constant axis in `{ast.unparse(expr)}` on line {loc.line}.",
                    location=loc,
                    suggestion="Use a constant integer axis.",
                )
            )
            return None
        if raw_ax < -len(base) or raw_ax >= len(base):
            ctx.failures.append(
                BroadcastFailure(
                    cond=z3.BoolVal(True),
                    message=f"softmax axis {raw_ax} out of bounds for rank-{len(base)} tensor",
                    location=loc,
                )
            )
            return None
    return base


def _eval_clip(
    base: tuple[Any, ...],
    op_args: list[ast.expr],
    kw: dict[str, ast.expr],
    expr: ast.Call,
    st: _ShapePathState,
    loc: SourceLocation,
    ctx: _ShapeContext,
) -> tuple[Any, ...] | None:
    allowed_kw = {"min", "max", "a_min", "a_max"}
    if not set(kw).issubset(allowed_kw) or len(op_args) > 2:
        ctx.hints.append(
            Hint(
                code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                message=f"Unsupported arguments to `clip`/`clamp` in `{ast.unparse(expr)}`.",
                location=loc,
                suggestion="Pass optional min/max scalar or tensor bounds.",
            )
        )
        return None
    cur = base
    for bnode in (*op_args, *kw.values()):
        if isinstance(bnode, ast.Constant) and bnode.value is None:
            continue
        bshp = _eval_shape(bnode, st, ctx)
        if bshp is None:
            return None
        cur = _broadcast_shapes(cur, bshp, loc, ctx)
    return cur


def _validate_permutation(
    axes: list[int], rank: int, loc: SourceLocation, ctx: _ShapeContext, expr: ast.Call
) -> list[int] | None:
    z3 = require_z3()
    if len(axes) != rank:
        ctx.failures.append(
            BroadcastFailure(
                cond=z3.BoolVal(True),
                message=f"transpose permutation length {len(axes)} does not match tensor rank {rank} in `{ast.unparse(expr)}`",
                location=loc,
            )
        )
        return None
    norm: list[int] = []
    seen: set[int] = set()
    for raw in axes:
        if raw < -rank or raw >= rank:
            ctx.failures.append(
                BroadcastFailure(
                    cond=z3.BoolVal(True),
                    message=f"transpose axis {raw} out of bounds for rank-{rank} tensor",
                    location=loc,
                )
            )
            return None
        ax = raw if raw >= 0 else raw + rank
        if ax in seen:
            ctx.failures.append(
                BroadcastFailure(
                    cond=z3.BoolVal(True),
                    message=f"repeated axis {ax} in transpose `{ast.unparse(expr)}`",
                    location=loc,
                )
            )
            return None
        seen.add(ax)
        norm.append(ax)
    return norm


def _eval_swapaxes(
    base: tuple[Any, ...],
    op_args: list[ast.expr],
    kw: dict[str, ast.expr],
    expr: ast.Call,
    loc: SourceLocation,
    ctx: _ShapeContext,
) -> tuple[Any, ...] | None:
    z3 = require_z3()
    if kw or len(op_args) != 2:
        ctx.hints.append(
            Hint(
                code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                message=f"`swapaxes` requires 2 constant integer axes in `{ast.unparse(expr)}`.",
                location=loc,
                suggestion="Pass two constant integer axes (e.g. `swapaxes(0, 1)`).",
            )
        )
        return None
    a0 = const_int(op_args[0])
    a1 = const_int(op_args[1])
    if a0 is None or a1 is None:
        ctx.hints.append(
            Hint(
                code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                message=f"Non-constant axis in `{ast.unparse(expr)}` on line {loc.line}.",
                location=loc,
                suggestion="Use constant integer axes in `swapaxes`.",
            )
        )
        return None
    rank = len(base)
    if a0 < -rank or a0 >= rank or a1 < -rank or a1 >= rank:
        ctx.failures.append(
            BroadcastFailure(
                cond=z3.BoolVal(True),
                message=f"swapaxes({a0}, {a1}) out of bounds for rank-{rank} tensor",
                location=loc,
            )
        )
        return None
    n0 = a0 if a0 >= 0 else a0 + rank
    n1 = a1 if a1 >= 0 else a1 + rank
    out = list(base)
    out[n0], out[n1] = out[n1], out[n0]
    return tuple(out)


def _eval_transpose(
    base: tuple[Any, ...],
    op_args: list[ast.expr],
    kw: dict[str, ast.expr],
    expr: ast.Call,
    loc: SourceLocation,
    ctx: _ShapeContext,
    *,
    is_method: bool,
    lib_prefix: str,
) -> tuple[Any, ...] | None:
    if lib_prefix == "torch":
        if kw or len(op_args) != 2:
            ctx.hints.append(
                Hint(
                    code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                    message=f"`torch.transpose` requires `(tensor, dim0, dim1)` in `{ast.unparse(expr)}`.",
                    location=loc,
                    suggestion="Pass two constant integer dimensions to `torch.transpose`.",
                )
            )
            return None
        return _eval_swapaxes(base, op_args, {}, expr, loc, ctx)

    if not op_args and not kw:
        return tuple(reversed(base))

    if kw:
        if set(kw) != {"axes"} or op_args:
            ctx.hints.append(
                Hint(
                    code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                    message=f"Unsupported keywords in `{ast.unparse(expr)}`.",
                    location=loc,
                    suggestion="Pass a constant tuple of axes via `axes=(...)`.",
                )
            )
            return None
        axes_node = kw["axes"]
        if isinstance(axes_node, ast.Constant) and axes_node.value is None:
            return tuple(reversed(base))
        if not isinstance(axes_node, (ast.Tuple, ast.List)):
            ctx.hints.append(
                Hint(
                    code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                    message=f"Non-constant `axes` in `{ast.unparse(expr)}`.",
                    location=loc,
                    suggestion="Pass a literal tuple of constant integer axes.",
                )
            )
            return None
        elts = axes_node.elts
    elif len(op_args) == 1 and isinstance(op_args[0], (ast.Tuple, ast.List)):
        elts = op_args[0].elts
    elif len(op_args) == 1 and isinstance(op_args[0], ast.Constant) and op_args[0].value is None:
        return tuple(reversed(base))
    elif is_method and len(op_args) == 2:
        ctx.hints.append(
            Hint(
                code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                message=(
                    f"Ambiguous 2-argument `.transpose(a, b)` in `{ast.unparse(expr)}` "
                    "(NumPy axis permutation vs PyTorch two-axis swap)."
                ),
                location=loc,
                suggestion="Use `.transpose((a, b))` for a full permutation or `.swapaxes(a, b)` to swap two axes.",
            )
        )
        return None
    elif is_method:
        elts = op_args
    else:
        ctx.hints.append(
            Hint(
                code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                message=f"Unsupported `transpose` arguments in `{ast.unparse(expr)}`.",
                location=loc,
                suggestion="Pass a tuple of constant integer axes.",
            )
        )
        return None

    axes: list[int] = []
    for e in elts:
        cv = const_int(e)
        if cv is None:
            ctx.hints.append(
                Hint(
                    code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                    message=f"Non-constant axis `{ast.unparse(e)}` in `{ast.unparse(expr)}`.",
                    location=loc,
                    suggestion="Specify transpose axes as constant integers.",
                )
            )
            return None
        axes.append(cv)
    perm = _validate_permutation(axes, len(base), loc, ctx, expr)
    if perm is None:
        return None
    return tuple(base[ax] for ax in perm)


def _eval_dot(
    base: tuple[Any, ...],
    op_args: list[ast.expr],
    kw: dict[str, ast.expr],
    expr: ast.Call,
    st: _ShapePathState,
    loc: SourceLocation,
    ctx: _ShapeContext,
    *,
    lib_prefix: str,
) -> tuple[Any, ...] | None:
    z3 = require_z3()
    if len(op_args) != 1 or kw:
        ctx.hints.append(
            Hint(
                code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                message=f"`dot` expects 2 tensor operands without keywords in `{ast.unparse(expr)}`.",
                location=loc,
                suggestion="Use `a @ b` for matrix multiplication or 2-argument `np.dot(a, b)`.",
            )
        )
        return None
    rs = _eval_shape(op_args[0], st, ctx)
    if rs is None:
        return None
    if lib_prefix == "torch":
        if len(base) != 1 or len(rs) != 1:
            ctx.failures.append(
                BroadcastFailure(
                    cond=z3.BoolVal(True),
                    message=f"torch.dot requires 1-D tensors (got ranks {len(base)} and {len(rs)})",
                    location=loc,
                )
            )
            return ()
        ctx.failures.append(
            BroadcastFailure(
                cond=(base[0] != rs[0]),
                message="torch.dot 1-D inner dimension mismatch",
                location=loc,
            )
        )
        return ()
    if lib_prefix == "" and (len(base) != 1 or len(rs) != 1):
        ctx.hints.append(
            Hint(
                code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                message=(
                    f"Ambiguous method `.dot()` on ranks ({len(base)}, {len(rs)}) in "
                    f"`{ast.unparse(expr)}` (NumPy N-D contraction vs PyTorch 1-D-only `Tensor.dot`)."
                ),
                location=loc,
                suggestion=(
                    "Use `np.dot(a, b)` for NumPy N-D contraction, `torch.dot(a, b)` for "
                    "1-D PyTorch inner products, or `a @ b` for matrix multiplication."
                ),
            )
        )
        return None
    # Exact NumPy `dot` semantics (distinct from batched broadcast `matmul` for rank >= 3!).
    if len(base) == 0 or len(rs) == 0:
        return _broadcast_shapes(base, rs, loc, ctx)
    if len(base) == 1 and len(rs) == 1:
        ctx.failures.append(
            BroadcastFailure(
                cond=(base[0] != rs[0]),
                message="1-D dot product dimension mismatch",
                location=loc,
            )
        )
        return ()
    if len(rs) == 1:
        ctx.failures.append(
            BroadcastFailure(
                cond=(base[-1] != rs[0]),
                message="dot product contracting dimension mismatch (N-D, 1-D)",
                location=loc,
            )
        )
        return base[:-1]
    ctx.failures.append(
        BroadcastFailure(
            cond=(base[-1] != rs[-2]),
            message="dot product contracting dimension mismatch",
            location=loc,
        )
    )
    return (*base[:-1], *rs[:-2], rs[-1])


def _eval_reshape(
    base: tuple[Any, ...],
    op_args: list[ast.expr],
    kw: dict[str, ast.expr],
    expr: ast.Call,
    st: _ShapePathState,
    loc: SourceLocation,
    ctx: _ShapeContext,
) -> tuple[Any, ...] | None:
    z3 = require_z3()
    if kw:
        ctx.hints.append(
            Hint(
                code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                message=f"Keyword arguments to `reshape` in `{ast.unparse(expr)}` are unsupported.",
                location=loc,
                suggestion="Pass the target shape tuple positionally.",
            )
        )
        return None
    if len(op_args) == 1 and isinstance(op_args[0], (ast.Tuple, ast.List)):
        elts = list(op_args[0].elts)
    elif len(op_args) >= 1 and not isinstance(op_args[0], (ast.Tuple, ast.List)):
        elts = list(op_args)
    else:
        ctx.hints.append(
            Hint(
                code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                message=f"Missing or unsupported target shape in `{ast.unparse(expr)}`.",
                location=loc,
                suggestion="Pass an explicit tuple of non-negative dimensions (with at most one `-1`).",
            )
        )
        return None

    inferred_idx: int | None = None
    parsed_dims: list[Any] = []
    known_dims: list[Any] = []

    for i, elt in enumerate(elts):
        cval = const_int(elt)
        if cval is None and isinstance(elt, ast.Name) and elt.id in st.const_ints:
            cval = st.const_ints[elt.id]
        if cval is not None:
            if cval == -1:
                if inferred_idx is not None:
                    ctx.failures.append(
                        BroadcastFailure(
                            cond=z3.BoolVal(True),
                            message=f"reshape allows at most one `-1` inferred dimension in `{ast.unparse(expr)}`",
                            location=loc,
                        )
                    )
                    return None
                inferred_idx = i
                parsed_dims.append(None)
            elif cval < -1:
                ctx.failures.append(
                    BroadcastFailure(
                        cond=z3.BoolVal(True),
                        message=f"invalid negative reshape dimension `{cval}` in `{ast.unparse(expr)}`",
                        location=loc,
                    )
                )
                return None
            else:
                dv = z3.IntVal(cval)
                parsed_dims.append(dv)
                known_dims.append(dv)
            continue

        div_checks: list[Any] = []
        try:
            dv = ctx._eval_dim_ast(
                elt,
                allow_create=False,
                forbidden_names=st.bound_locals,
                const_ints=st.const_ints,
                div_checks=div_checks,
            )
        except ValueError as exc:
            ctx.hints.append(
                Hint(
                    code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                    message=f"Cannot resolve reshape dimension `{ast.unparse(elt)}` on line {loc.line}: {exc}",
                    location=loc,
                    suggestion="Use constant integers or unshadowed `Shape(...)` dimension symbols in `reshape`.",
                )
            )
            return None
        for denom in div_checks:
            ctx.failures.append(
                BroadcastFailure(
                    cond=(denom == 0),
                    message=f"division by zero in reshape dimension `{ast.unparse(elt)}`",
                    location=loc,
                )
            )
        ctx.failures.append(
            BroadcastFailure(
                cond=(dv < 0),
                message=f"reshape dimension `{ast.unparse(elt)}` may be negative",
                location=loc,
            )
        )
        parsed_dims.append(dv)
        known_dims.append(dv)

    old_prod = _dim_product(base)
    if inferred_idx is not None:
        known_prod = _dim_product(tuple(known_dims))
        ctx.failures.append(
            BroadcastFailure(
                cond=z3.Or(known_prod == 0, py_mod(old_prod, known_prod) != 0),
                message=(
                    f"cannot infer `-1` reshape dimension in `{ast.unparse(expr)}` "
                    "(zero known-dimension product or non-divisible element count)"
                ),
                location=loc,
            )
        )
        parsed_dims[inferred_idx] = py_floordiv(old_prod, known_prod)
        return tuple(parsed_dims)

    new_prod = _dim_product(tuple(parsed_dims))
    ctx.failures.append(
        BroadcastFailure(
            cond=(old_prod != new_prod),
            message=f"reshape element count mismatch in `{ast.unparse(expr)}`",
            location=loc,
        )
    )
    return tuple(parsed_dims)


def _eval_reduction(
    base: tuple[Any, ...],
    op_args: list[ast.expr],
    kw: dict[str, ast.expr],
    expr: ast.Call,
    loc: SourceLocation,
    ctx: _ShapeContext,
) -> tuple[Any, ...] | None:
    z3 = require_z3()
    allowed_kw = {"axis", "dim", "keepdims", "keepdim"}
    if not set(kw).issubset(allowed_kw) or len(op_args) > 1:
        ctx.hints.append(
            Hint(
                code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                message=f"Unsupported arguments to reduction `{ast.unparse(expr)}` on line {loc.line}.",
                location=loc,
                suggestion="Use optional constant `axis=`/`dim=` and constant boolean `keepdims=`/`keepdim=`.",
            )
        )
        return None
    if ("axis" in kw and "dim" in kw) or (op_args and ("axis" in kw or "dim" in kw)):
        ctx.hints.append(
            Hint(
                code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                message=f"Duplicate axis specification in `{ast.unparse(expr)}`.",
                location=loc,
                suggestion="Specify reduction axis once.",
            )
        )
        return None
    if "keepdims" in kw and "keepdim" in kw:
        ctx.hints.append(
            Hint(
                code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                message=f"Duplicate keepdims specification in `{ast.unparse(expr)}`.",
                location=loc,
                suggestion="Specify either `keepdims` (NumPy) or `keepdim` (PyTorch).",
            )
        )
        return None

    kd_node = kw.get("keepdims", kw.get("keepdim"))
    if kd_node is None:
        keepdims = False
    elif isinstance(kd_node, ast.Constant) and type(kd_node.value) is bool:
        keepdims = kd_node.value
    else:
        ctx.hints.append(
            Hint(
                code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                message=f"Non-constant `keepdims`/`keepdim` in `{ast.unparse(expr)}` on line {loc.line}.",
                location=loc,
                suggestion="Pass literal `True` or `False` for `keepdims`/`keepdim`.",
            )
        )
        return None

    axis_node = op_args[0] if op_args else kw.get("axis", kw.get("dim"))
    if axis_node is None or (isinstance(axis_node, ast.Constant) and axis_node.value is None):
        return tuple(z3.IntVal(1) for _ in base) if keepdims else ()

    raw_axes: list[int] = []
    single_ax = const_int(axis_node)
    if single_ax is not None:
        raw_axes = [single_ax]
    elif isinstance(axis_node, (ast.Tuple, ast.List)):
        for e in axis_node.elts:
            ca = const_int(e)
            if ca is None:
                ctx.hints.append(
                    Hint(
                        code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                        message=f"Non-constant reduction axis `{ast.unparse(e)}` on line {loc.line}.",
                        location=loc,
                        suggestion="Specify reduction axes as constant integers.",
                    )
                )
                return None
            raw_axes.append(ca)
    else:
        ctx.hints.append(
            Hint(
                code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                message=f"Non-constant reduction axis `{ast.unparse(axis_node)}` on line {loc.line}.",
                location=loc,
                suggestion="Specify reduction axis as a constant integer or tuple of constant integers.",
            )
        )
        return None

    rank = len(base)
    reduced: set[int] = set()
    for rax in raw_axes:
        if rax < -rank or rax >= rank:
            ctx.failures.append(
                BroadcastFailure(
                    cond=z3.BoolVal(True),
                    message=f"reduction axis {rax} out of bounds for rank-{rank} tensor in `{ast.unparse(expr)}`",
                    location=loc,
                )
            )
            return None
        nax = rax if rax >= 0 else rax + rank
        if nax in reduced:
            ctx.failures.append(
                BroadcastFailure(
                    cond=z3.BoolVal(True),
                    message=f"duplicate reduction axis {nax} in `{ast.unparse(expr)}`",
                    location=loc,
                )
            )
            return None
        reduced.add(nax)

    if keepdims:
        return tuple(z3.IntVal(1) if i in reduced else d for i, d in enumerate(base))
    return tuple(d for i, d in enumerate(base) if i not in reduced)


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


def _inplace_broadcast_check(
    lhs: tuple[Any, ...], rhs: tuple[Any, ...], loc: SourceLocation, ctx: _ShapeContext
) -> None:
    """Enforce NumPy/PyTorch in-place broadcast non-expansion (``rhs`` must fit into ``lhs``)."""
    z3 = require_z3()
    if len(rhs) > len(lhs):
        ctx.failures.append(
            BroadcastFailure(
                cond=z3.BoolVal(True),
                message=(
                    f"in-place operation cannot expand target rank {len(lhs)} "
                    f"to operand rank {len(rhs)}"
                ),
                location=loc,
            )
        )
        return
    pr = (z3.IntVal(1),) * (len(lhs) - len(rhs)) + rhs
    for axis, (dl, dr) in enumerate(zip(lhs, pr)):
        fits = z3.Or(dr == dl, dr == 1)
        ctx.failures.append(
            BroadcastFailure(
                cond=z3.Not(fits),
                message=f"in-place operation cannot broadcast RHS dimension into LHS at axis {axis}",
                location=loc,
            )
        )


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


def _eval_dim_bool_with_divs(node: ast.AST, ctx: _ShapeContext) -> tuple[Any, list[Any]] | None:
    z3 = require_z3()
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        inner = _eval_dim_bool_with_divs(node.operand, ctx)
        if inner is None:
            return None
        inner_c, inner_divs = inner
        return (z3.Not(inner_c), inner_divs)
    if isinstance(node, ast.BoolOp) and node.values:
        is_and = isinstance(node.op, ast.And)
        prev_conds: list[Any] = []
        divs: list[Any] = []
        for value in node.values:
            part = _eval_dim_bool_with_divs(value, ctx)
            if part is None:
                return None
            part_c, part_divs = part
            if part_divs:
                if prev_conds:
                    if is_and:
                        guard = prev_conds[0] if len(prev_conds) == 1 else z3.And(*prev_conds)
                    else:
                        neg_prev = [z3.Not(p) for p in prev_conds]
                        guard = neg_prev[0] if len(neg_prev) == 1 else z3.And(*neg_prev)
                    divs.extend(z3.Implies(guard, d_clause) for d_clause in part_divs)
                else:
                    divs.extend(part_divs)
            prev_conds.append(part_c)
        if len(prev_conds) == 1:
            cond = prev_conds[0]
        else:
            cond = z3.And(*prev_conds) if is_and else z3.Or(*prev_conds)
        return (cond, divs)
    if isinstance(node, ast.Compare) and node.ops:
        try:
            local_divs: list[Any] = []
            left = ctx._eval_dim_ast(
                node.left,
                allow_create=False,
                forbidden_names=ctx.param_names,
                div_checks=local_divs,
            )
            clauses: list[Any] = []
            for op, comp in zip(node.ops, node.comparators):
                right = ctx._eval_dim_ast(
                    comp,
                    allow_create=False,
                    forbidden_names=ctx.param_names,
                    div_checks=local_divs,
                )
                if isinstance(op, ast.Eq):
                    clauses.append(left == right)
                elif isinstance(op, ast.NotEq):
                    clauses.append(left != right)
                elif isinstance(op, ast.Lt):
                    clauses.append(left < right)
                elif isinstance(op, ast.LtE):
                    clauses.append(left <= right)
                elif isinstance(op, ast.Gt):
                    clauses.append(left > right)
                elif isinstance(op, ast.GtE):
                    clauses.append(left >= right)
                else:
                    return None
                left = right
            cmp_cond = clauses[0] if len(clauses) == 1 else z3.And(*clauses)
            div_clauses = [d != 0 for d in local_divs]
            return (cmp_cond, div_clauses)
        except ValueError:
            return None
    return None


def _eval_dim_bool(node: ast.AST, ctx: _ShapeContext) -> Any | None:
    z3 = require_z3()
    res = _eval_dim_bool_with_divs(node, ctx)
    if res is None:
        return None
    cond, divs = res
    return z3.And(cond, *divs) if divs else cond


def _dedupe_hints(hints: list[Hint]) -> list[Hint]:
    out: list[Hint] = []
    seen: set[tuple[ReasonCode, int, str]] = set()
    for h in hints:
        k = (h.code, h.location.line, h.message)
        if k not in seen:
            seen.add(k)
            out.append(h)
    return out
