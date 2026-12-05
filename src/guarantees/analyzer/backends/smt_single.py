"""Single-run Z3 SMT backend with inductive loop VCs and BMC-guarded refutation.

Verifies ``@requires`` (consistency), ``@ensures``, ``@returns``, ``@no_raise``,
and ``@no_nan_or_inf``.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
from typing import Any

from guarantees.analyzer.backends.smt_expr import (
    EncodeContext,
    FloatObligation,
    SafetyObligation,
    SymVal,
    encode_expr,
    encode_lambda_predicate,
    encode_returns_bounds,
    extract_inputs,
    extract_symval,
    make_solver,
    merge_symvals,
    require_z3,
    truthy_bool,
)
from guarantees.analyzer.exceptions_hierarchy import exception_is_covered, is_exception_subclass
from guarantees.analyzer.ir import (
    INT_T,
    NONE_T,
    DictType,
    FloatType,
    IntType,
    ListType,
    TupleType,
    format_static_type,
    parse_type_annotation,
    strict_types_compatible,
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
from guarantees.analyzer.stubs import StubRegistry
from guarantees.specs import GuaranteeKind


@dataclass(frozen=True)
class ReturnOutcome:
    path_cond: Any
    val: SymVal
    location: SourceLocation
    branch_path: tuple[str, ...]
    from_inductive_loop: bool = False


@dataclass
class _PathState:
    path_cond: Any
    env: dict[str, SymVal]
    branch_path: tuple[str, ...] = ()
    status: str = "normal"  # "normal" | "break" | "continue" | "returned" | "raised"


@dataclass
class ExecutionSummary:
    """Symbolic execution summary for one function run (inductive or BMC)."""

    param_syms: dict[str, SymVal]
    precondition: Any
    axioms: list[Any]
    returns: list[ReturnOutcome]
    obligations: list[SafetyObligation]
    float_obligations: list[FloatObligation]
    hints: list[Hint]
    loop_used_induction: bool = False
    bmc_truncated: bool = False


def execute_function_symbolic(
    fn: ParsedFunction,
    mod: ParsedModule,
    stubs: StubRegistry,
    *,
    mode: str = "inductive",  # "inductive" | "bmc"
    bmc_depth: int = 16,
    timeout_ms: int = 5_000,
    var_suffix: str = "",
    initial_params: dict[str, SymVal] | None = None,
    shared_ctx: EncodeContext | None = None,
) -> ExecutionSummary:
    """Symbolically execute ``fn`` in either ``inductive`` or ``bmc`` mode."""
    z3 = require_z3()
    ctx = shared_ctx or EncodeContext(
        filename=fn.filename,
        module=mod,
        stubs=stubs,
        caller=fn,
    )
    hints: list[Hint] = []

    param_syms: dict[str, SymVal] = {}
    if initial_params is not None:
        param_syms = dict(initial_params)
    else:
        args = fn.node.args
        all_args = [*args.posonlyargs, *args.args, *args.kwonlyargs]
        for idx, arg in enumerate(all_args):
            if fn.is_method and idx == 0 and arg.arg in ("self", "cls"):
                continue
            pt = parse_type_annotation(arg.annotation)
            alias = arg.arg if isinstance(pt, (ListType, DictType)) else None
            sv = ctx.fresh_sym(f"{arg.arg}{var_suffix}", pt, alias_origin=alias)
            if sv is None:
                hints.append(
                    Hint(
                        code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                        message=f"Parameter `{arg.arg}: {format_static_type(pt)}` has no Z3 sort encoding.",
                        location=SourceLocation.from_node(fn.filename, arg),
                        suggestion="Use int, float, bool, str, Optional[T], list[T], dict[K, V], or fixed tuple types.",
                    )
                )
                return ExecutionSummary(
                    param_syms={},
                    precondition=z3.BoolVal(True),
                    axioms=list(ctx.axioms),
                    returns=[],
                    obligations=[],
                    float_obligations=[],
                    hints=hints,
                )
            param_syms[arg.arg] = sv

    # Encode all @requires preconditions
    req_clauses: list[Any] = []
    for req in fn.get_guarantees(GuaranteeKind.REQUIRES):
        if req.predicate_ast is None:
            hints.append(
                Hint(
                    code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                    message="Non-lambda @requires predicate cannot be encoded into Z3.",
                    location=req.location,
                    suggestion="Write @requires using an inline lambda, e.g. `@requires(lambda x: x >= 0)`.",
                )
            )
            continue
        pb = encode_lambda_predicate(req.predicate_ast, param_syms, ctx, z3.BoolVal(True))
        if pb is not None:
            req_clauses.append(pb)

    pre = z3.And(*req_clauses) if req_clauses else z3.BoolVal(True)
    runner = _SymRunner(
        fn=fn,
        mod=mod,
        stubs=stubs,
        ctx=ctx,
        global_pre=pre,
        mode=mode,
        bmc_depth=bmc_depth,
        timeout_ms=timeout_ms,
        hints=hints,
    )
    init_state = _PathState(path_cond=pre, env=dict(param_syms), branch_path=(fn.qualname,))
    out_states = runner.exec_stmts(fn.node.body, [init_state])

    # Implicit `return None` on any normal fall-through path
    for st in out_states:
        if st.status == "normal":
            runner.returns.append(
                ReturnOutcome(
                    path_cond=st.path_cond,
                    val=SymVal(typ=NONE_T, val=None, is_none=z3.BoolVal(True)),
                    location=fn.location,
                    branch_path=st.branch_path,
                    from_inductive_loop=runner.used_induction,
                )
            )

    for code, msg, loc, sugg in ctx.unsupported:
        hints.append(Hint(code=code, message=msg, location=loc, suggestion=sugg))

    return ExecutionSummary(
        param_syms=param_syms,
        precondition=pre,
        axioms=list(ctx.axioms),
        returns=runner.returns,
        obligations=list(ctx.obligations),
        float_obligations=list(ctx.float_obligations),
        hints=_dedupe_hints(hints),
        loop_used_induction=runner.used_induction,
        bmc_truncated=runner.bmc_truncated,
    )


def check_requires_consistency(
    fn: ParsedFunction, mod: ParsedModule, stubs: StubRegistry, *, timeout_ms: int = 5_000
) -> str | None:
    """Return a warning message if ``@requires`` preconditions are mutually contradictory."""
    if not fn.get_guarantees(GuaranteeKind.REQUIRES):
        return None
    z3 = require_z3()
    ctx = EncodeContext(filename=fn.filename, module=mod, stubs=stubs, caller=fn)
    params: dict[str, SymVal] = {}
    for arg in (*fn.node.args.posonlyargs, *fn.node.args.args, *fn.node.args.kwonlyargs):
        sv = ctx.fresh_sym(arg.arg, parse_type_annotation(arg.annotation))
        if sv is None:
            return None
        params[arg.arg] = sv
    clauses = []
    for req in fn.get_guarantees(GuaranteeKind.REQUIRES):
        if req.predicate_ast is None:
            return None
        pb = encode_lambda_predicate(req.predicate_ast, params, ctx, z3.BoolVal(True))
        if pb is None:
            return None
        clauses.append(pb)
    solver = make_solver(timeout_ms)
    for ax in ctx.axioms:
        solver.add(ax)
    for c in clauses:
        solver.add(c)
    if solver.check() == z3.unsat:
        return (
            f"Preconditions (@requires) on `{fn.qualname}` are unsatisfiable; "
            "postcondition proofs hold vacuously."
        )
    return None


def check_ensures(
    fn: ParsedFunction,
    mod: ParsedModule,
    spec: ParsedGuarantee,
    stubs: StubRegistry,
    *,
    timeout_ms: int = 5_000,
    bmc_depth: int = 16,
) -> CheckResult:
    z3 = require_z3()
    if spec.predicate_ast is None:
        return _inconclusive(
            fn,
            "ensures",
            spec.location,
            ReasonCode.UNSUPPORTED_CONSTRUCT,
            "Non-lambda @ensures predicate cannot be encoded into Z3.",
            "Write `@ensures(lambda x, result: ...)` using an inline lambda.",
        )

    summary = execute_function_symbolic(
        fn, mod, stubs, mode="inductive", bmc_depth=bmc_depth, timeout_ms=timeout_ms
    )
    return _check_ensures_with_bmc_fallback(fn, mod, spec, stubs, summary, timeout_ms, bmc_depth)


def _check_ensures_with_bmc_fallback(
    fn: ParsedFunction,
    mod: ParsedModule,
    spec: ParsedGuarantee,
    stubs: StubRegistry,
    summary: ExecutionSummary,
    timeout_ms: int,
    bmc_depth: int,
) -> CheckResult:
    z3 = require_z3()
    assert spec.predicate_ast is not None

    need_bmc = False
    unknown_reason: tuple[ReasonCode, str] | None = None

    for ret in summary.returns:
        ctx = EncodeContext(filename=fn.filename, module=mod, stubs=stubs, caller=fn)
        env = {**summary.param_syms, "result": ret.val}
        pred = encode_lambda_predicate(spec.predicate_ast, env, ctx, ret.path_cond)
        if pred is None:
            h = tuple(
                Hint(c, m, l, s) for c, m, l, s in ctx.unsupported
            ) or summary.hints
            return CheckResult(
                function=fn.name,
                qualname=fn.qualname,
                guarantee="ensures",
                outcome=Outcome.INCONCLUSIVE,
                proof_basis=ProofBasis.UNPROVEN_SUBSET,
                reason_code=h[0].code if h else ReasonCode.UNSUPPORTED_CONSTRUCT,
                message=f"Cannot verify @ensures: failed to encode postcondition for `{fn.qualname}`.",
                location=spec.location,
                hints=tuple(h),
            )
        solver = make_solver(timeout_ms)
        for ax in (*summary.axioms, *ctx.axioms):
            solver.add(ax)
        solver.add(ret.path_cond)
        solver.add(z3.Not(pred))
        verdict = solver.check()
        if verdict == z3.sat:
            if ret.from_inductive_loop or summary.loop_used_induction:
                need_bmc = True
            else:
                model = solver.model()
                inputs = extract_inputs(model, summary.param_syms)
                rval = extract_symval(model, ret.val)
                return CheckResult(
                    function=fn.name,
                    qualname=fn.qualname,
                    guarantee="ensures",
                    outcome=Outcome.REFUTED,
                    proof_basis=ProofBasis.COUNTEREXAMPLE_SMT,
                    reason_code=ReasonCode.POSTCONDITION_FAILED,
                    message=(
                        f"Refuted @ensures: postcondition violated at line {ret.location.line} "
                        f"when {_fmt_inputs(inputs)} (returned {rval!r})."
                    ),
                    location=ret.location,
                    counterexample=Counterexample(
                        inputs=inputs, violating_value=rval, branch_path=ret.branch_path
                    ),
                )
        elif verdict == z3.unknown:
            unknown_reason = _solver_unknown_reason(solver)

    if need_bmc or (summary.hints and _has_loop_hint(summary.hints)):
        bmc = execute_function_symbolic(
            fn, mod, stubs, mode="bmc", bmc_depth=bmc_depth, timeout_ms=timeout_ms
        )
        for ret in bmc.returns:
            ctx = EncodeContext(filename=fn.filename, module=mod, stubs=stubs, caller=fn)
            pred = encode_lambda_predicate(
                spec.predicate_ast, {**bmc.param_syms, "result": ret.val}, ctx, ret.path_cond
            )
            if pred is None:
                continue
            solver = make_solver(timeout_ms)
            for ax in (*bmc.axioms, *ctx.axioms):
                solver.add(ax)
            solver.add(ret.path_cond)
            solver.add(z3.Not(pred))
            if solver.check() == z3.sat:
                model = solver.model()
                inputs = extract_inputs(model, bmc.param_syms)
                rval = extract_symval(model, ret.val)
                return CheckResult(
                    function=fn.name,
                    qualname=fn.qualname,
                    guarantee="ensures",
                    outcome=Outcome.REFUTED,
                    proof_basis=ProofBasis.COUNTEREXAMPLE_SMT,
                    reason_code=ReasonCode.POSTCONDITION_FAILED,
                    message=(
                        f"Refuted @ensures: postcondition violated at line {ret.location.line} "
                        f"when {_fmt_inputs(inputs)} (returned {rval!r})."
                    ),
                    location=ret.location,
                    counterexample=Counterexample(
                        inputs=inputs, violating_value=rval, branch_path=ret.branch_path
                    ),
                )
        if need_bmc:
            return _inconclusive_from_hints(
                fn,
                "ensures",
                spec.location,
                summary.hints
                or [
                    Hint(
                        code=ReasonCode.WEAK_INVARIANT,
                        message="Loop invariant is too weak to prove @ensures (no reachable violation found up to BMC depth).",
                        location=spec.location,
                        suggestion="Strengthen `# invariant: <bool_expr>` to relate modified variables to the postcondition.",
                    )
                ],
            )

    if summary.hints:
        return _inconclusive_from_hints(fn, "ensures", spec.location, summary.hints)
    if unknown_reason is not None:
        return _solver_unknown_result(fn, "ensures", spec.location, unknown_reason)

    return CheckResult(
        function=fn.name,
        qualname=fn.qualname,
        guarantee="ensures",
        outcome=Outcome.VERIFIED,
        proof_basis=ProofBasis.DEDUCTIVE_SMT,
        message=f"Verified @ensures for `{fn.qualname}`.",
        location=spec.location,
    )


def check_returns(
    fn: ParsedFunction,
    mod: ParsedModule,
    spec: ParsedGuarantee,
    stubs: StubRegistry,
    *,
    timeout_ms: int = 5_000,
    bmc_depth: int = 16,
) -> CheckResult:
    z3 = require_z3()
    expected_t = (
        parse_type_annotation(spec.returns_type_ast)
        if spec.returns_type_ast is not None
        else None
    )
    summary = execute_function_symbolic(
        fn, mod, stubs, mode="inductive", bmc_depth=bmc_depth, timeout_ms=timeout_ms
    )

    need_bmc = False
    unknown_reason: tuple[ReasonCode, str] | None = None

    for ret in summary.returns:
        # 1. Strict return type check (only on satisfiable return paths!)
        if expected_t is not None:
            compat = strict_types_compatible(ret.val.typ, expected_t)
            if compat is False:
                solver = make_solver(timeout_ms)
                for ax in summary.axioms:
                    solver.add(ax)
                solver.add(ret.path_cond)
                v = solver.check()
                if v == z3.sat:
                    if ret.from_inductive_loop:
                        need_bmc = True
                    else:
                        inputs = extract_inputs(solver.model(), summary.param_syms)
                        rval = extract_symval(solver.model(), ret.val)
                        return CheckResult(
                            function=fn.name,
                            qualname=fn.qualname,
                            guarantee="returns",
                            outcome=Outcome.REFUTED,
                            proof_basis=ProofBasis.COUNTEREXAMPLE_SMT,
                            reason_code=ReasonCode.RETURN_TYPE_MISMATCH,
                            message=(
                                f"Refuted @returns: expected `{format_static_type(expected_t)}` "
                                f"but returned `{format_static_type(ret.val.typ)}` on line "
                                f"{ret.location.line} when {_fmt_inputs(inputs)}."
                            ),
                            location=ret.location,
                            counterexample=Counterexample(
                                inputs=inputs, violating_value=rval, branch_path=ret.branch_path
                            ),
                        )
            elif compat is None:
                summary.hints.append(
                    Hint(
                        code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                        message=f"Cannot prove return type `{format_static_type(ret.val.typ)}` matches `{format_static_type(expected_t)}`.",
                        location=ret.location,
                        suggestion="Add explicit type annotations to expressions and callees.",
                    )
                )

        # 2. Numeric bounds & in_set checks
        if spec.returns_bounds or spec.returns_in_set is not None:
            if spec.returns_bounds and not isinstance(ret.val.typ, (IntType, FloatType)):
                # Only fail if path reachable
                solver = make_solver(timeout_ms)
                for ax in summary.axioms:
                    solver.add(ax)
                solver.add(ret.path_cond)
                if solver.check() == z3.sat and not ret.from_inductive_loop:
                    inputs = extract_inputs(solver.model(), summary.param_syms)
                    return CheckResult(
                        function=fn.name,
                        qualname=fn.qualname,
                        guarantee="returns",
                        outcome=Outcome.REFUTED,
                        proof_basis=ProofBasis.COUNTEREXAMPLE_SMT,
                        reason_code=ReasonCode.RETURN_TYPE_MISMATCH,
                        message=(
                            f"Refuted @returns: non-numeric return `{format_static_type(ret.val.typ)}` "
                            f"cannot satisfy numeric bounds on line {ret.location.line}."
                        ),
                        location=ret.location,
                        counterexample=Counterexample(inputs=inputs, branch_path=ret.branch_path),
                    )
                continue

            bctx = EncodeContext(filename=fn.filename, module=mod, stubs=stubs, caller=fn)
            bconds = encode_returns_bounds(ret.val, spec.returns_bounds, spec.returns_in_set, bctx)
            for idx_b, bcond in enumerate(bconds):
                is_set_check = spec.returns_in_set is not None and idx_b == len(bconds) - 1
                solver = make_solver(timeout_ms)
                for ax in (*summary.axioms, *bctx.axioms):
                    solver.add(ax)
                solver.add(ret.path_cond)
                solver.add(z3.Not(bcond))
                verdict = solver.check()
                if verdict == z3.sat:
                    if ret.from_inductive_loop or summary.loop_used_induction:
                        need_bmc = True
                    else:
                        model = solver.model()
                        inputs = extract_inputs(model, summary.param_syms)
                        rval = extract_symval(model, ret.val)
                        rc = (
                            ReasonCode.RETURN_SET_VIOLATED
                            if is_set_check
                            else ReasonCode.RETURN_BOUND_VIOLATED
                        )
                        return CheckResult(
                            function=fn.name,
                            qualname=fn.qualname,
                            guarantee="returns",
                            outcome=Outcome.REFUTED,
                            proof_basis=ProofBasis.COUNTEREXAMPLE_SMT,
                            reason_code=rc,
                            message=(
                                f"Refuted @returns: returned {rval!r} on line {ret.location.line} "
                                f"violating constraint when {_fmt_inputs(inputs)}."
                            ),
                            location=ret.location,
                            counterexample=Counterexample(
                                inputs=inputs, violating_value=rval, branch_path=ret.branch_path
                            ),
                        )
                elif verdict == z3.unknown:
                    unknown_reason = _solver_unknown_reason(solver)

    if need_bmc or (summary.hints and _has_loop_hint(summary.hints)):
        bmc = execute_function_symbolic(
            fn, mod, stubs, mode="bmc", bmc_depth=bmc_depth, timeout_ms=timeout_ms
        )
        for ret in bmc.returns:
            if expected_t is not None and strict_types_compatible(ret.val.typ, expected_t) is False:
                solver = make_solver(timeout_ms)
                for ax in bmc.axioms:
                    solver.add(ax)
                solver.add(ret.path_cond)
                if solver.check() == z3.sat:
                    inputs = extract_inputs(solver.model(), bmc.param_syms)
                    rval = extract_symval(solver.model(), ret.val)
                    return CheckResult(
                        function=fn.name,
                        qualname=fn.qualname,
                        guarantee="returns",
                        outcome=Outcome.REFUTED,
                        proof_basis=ProofBasis.COUNTEREXAMPLE_SMT,
                        reason_code=ReasonCode.RETURN_TYPE_MISMATCH,
                        message=(
                            f"Refuted @returns: expected `{format_static_type(expected_t)}` "
                            f"but got `{format_static_type(ret.val.typ)}` on line {ret.location.line} "
                            f"when {_fmt_inputs(inputs)}."
                        ),
                        location=ret.location,
                        counterexample=Counterexample(
                            inputs=inputs, violating_value=rval, branch_path=ret.branch_path
                        ),
                    )
            bctx = EncodeContext(filename=fn.filename, module=mod, stubs=stubs, caller=fn)
            for idx_b, bcond in enumerate(
                encode_returns_bounds(ret.val, spec.returns_bounds, spec.returns_in_set, bctx)
            ):
                solver = make_solver(timeout_ms)
                for ax in (*bmc.axioms, *bctx.axioms):
                    solver.add(ax)
                solver.add(ret.path_cond)
                solver.add(z3.Not(bcond))
                if solver.check() == z3.sat:
                    model = solver.model()
                    inputs = extract_inputs(model, bmc.param_syms)
                    rval = extract_symval(model, ret.val)
                    return CheckResult(
                        function=fn.name,
                        qualname=fn.qualname,
                        guarantee="returns",
                        outcome=Outcome.REFUTED,
                        proof_basis=ProofBasis.COUNTEREXAMPLE_SMT,
                        reason_code=ReasonCode.RETURN_BOUND_VIOLATED,
                        message=(
                            f"Refuted @returns: returned {rval!r} on line {ret.location.line} "
                            f"violating constraint when {_fmt_inputs(inputs)}."
                        ),
                        location=ret.location,
                        counterexample=Counterexample(
                            inputs=inputs, violating_value=rval, branch_path=ret.branch_path
                        ),
                    )
        if need_bmc:
            return _inconclusive_from_hints(
                fn,
                "returns",
                spec.location,
                summary.hints
                or [
                    Hint(
                        code=ReasonCode.WEAK_INVARIANT,
                        message="Loop invariant is too weak to prove @returns bounds.",
                        location=spec.location,
                        suggestion="Strengthen `# invariant: <bool_expr>` to bound loop variables.",
                    )
                ],
            )

    if summary.hints:
        return _inconclusive_from_hints(fn, "returns", spec.location, summary.hints)
    if unknown_reason is not None:
        return _solver_unknown_result(fn, "returns", spec.location, unknown_reason)

    return CheckResult(
        function=fn.name,
        qualname=fn.qualname,
        guarantee="returns",
        outcome=Outcome.VERIFIED,
        proof_basis=ProofBasis.DEDUCTIVE_SMT,
        message=f"Verified @returns for `{fn.qualname}`.",
        location=spec.location,
    )


def check_no_raise(
    fn: ParsedFunction,
    mod: ParsedModule,
    spec: ParsedGuarantee,
    stubs: StubRegistry,
    *,
    timeout_ms: int = 5_000,
    bmc_depth: int = 16,
) -> CheckResult:
    z3 = require_z3()
    allowed = spec.allowed_exceptions
    summary = execute_function_symbolic(
        fn, mod, stubs, mode="inductive", bmc_depth=bmc_depth, timeout_ms=timeout_ms
    )

    need_bmc = False
    unknown_reason: tuple[ReasonCode, str] | None = None

    for ob in summary.obligations:
        if exception_is_covered(ob.exc_type, allowed):
            continue
        solver = make_solver(timeout_ms)
        for ax in summary.axioms:
            solver.add(ax)
        solver.add(ob.path_cond)
        solver.add(ob.trigger_cond)
        verdict = solver.check()
        if verdict == z3.sat:
            if ob.from_inductive_loop:
                need_bmc = True
            else:
                inputs = extract_inputs(solver.model(), summary.param_syms)
                return CheckResult(
                    function=fn.name,
                    qualname=fn.qualname,
                    guarantee="no_raise",
                    outcome=Outcome.REFUTED,
                    proof_basis=ProofBasis.COUNTEREXAMPLE_SMT,
                    reason_code=ob.reason_code,
                    message=(
                        f"Refuted @no_raise: {ob.exc_type} on line {ob.location.line} "
                        f"when {_fmt_inputs(inputs)}."
                    ),
                    location=ob.location,
                    counterexample=Counterexample(
                        inputs=inputs,
                        exception_type=ob.exc_type,
                        branch_path=ob.branch_path,
                    ),
                )
        elif verdict == z3.unknown:
            unknown_reason = _solver_unknown_reason(solver)

    if need_bmc or (summary.hints and _has_loop_hint(summary.hints)):
        bmc = execute_function_symbolic(
            fn, mod, stubs, mode="bmc", bmc_depth=bmc_depth, timeout_ms=timeout_ms
        )
        for ob in bmc.obligations:
            if exception_is_covered(ob.exc_type, allowed):
                continue
            solver = make_solver(timeout_ms)
            for ax in bmc.axioms:
                solver.add(ax)
            solver.add(ob.path_cond)
            solver.add(ob.trigger_cond)
            if solver.check() == z3.sat:
                inputs = extract_inputs(solver.model(), bmc.param_syms)
                return CheckResult(
                    function=fn.name,
                    qualname=fn.qualname,
                    guarantee="no_raise",
                    outcome=Outcome.REFUTED,
                    proof_basis=ProofBasis.COUNTEREXAMPLE_SMT,
                    reason_code=ob.reason_code,
                    message=(
                        f"Refuted @no_raise: {ob.exc_type} on line {ob.location.line} "
                        f"when {_fmt_inputs(inputs)}."
                    ),
                    location=ob.location,
                    counterexample=Counterexample(
                        inputs=inputs,
                        exception_type=ob.exc_type,
                        branch_path=ob.branch_path,
                    ),
                )
        if need_bmc:
            return _inconclusive_from_hints(
                fn,
                "no_raise",
                spec.location,
                summary.hints
                or [
                    Hint(
                        code=ReasonCode.WEAK_INVARIANT,
                        message="Loop invariant is too weak to prove absence of exceptions (no reachable crash found up to BMC depth).",
                        location=spec.location,
                        suggestion="Strengthen `# invariant: <bool_expr>` with bounds covering indexing/division.",
                    )
                ],
            )

    if summary.hints:
        return _inconclusive_from_hints(fn, "no_raise", spec.location, summary.hints)
    if unknown_reason is not None:
        return _solver_unknown_result(fn, "no_raise", spec.location, unknown_reason)

    return CheckResult(
        function=fn.name,
        qualname=fn.qualname,
        guarantee="no_raise",
        outcome=Outcome.VERIFIED,
        proof_basis=ProofBasis.DEDUCTIVE_SMT,
        message=f"Verified @no_raise for `{fn.qualname}`.",
        location=spec.location,
    )


def check_no_nan_or_inf(
    fn: ParsedFunction,
    mod: ParsedModule,
    spec: ParsedGuarantee,
    stubs: StubRegistry,
    *,
    timeout_ms: int = 5_000,
    bmc_depth: int = 16,
) -> CheckResult:
    z3 = require_z3()
    summary = execute_function_symbolic(
        fn, mod, stubs, mode="inductive", bmc_depth=bmc_depth, timeout_ms=timeout_ms
    )

    all_checks = list(summary.float_obligations)
    for ret in summary.returns:
        if isinstance(ret.val.typ, FloatType):
            all_checks.append(
                FloatObligation(
                    path_cond=ret.path_cond,
                    fp_val=ret.val.val,
                    location=ret.location,
                    expr_text="return value",
                    branch_path=ret.branch_path,
                    from_inductive_loop=ret.from_inductive_loop,
                )
            )

    need_bmc = False
    unknown_reason: tuple[ReasonCode, str] | None = None

    for fcheck in all_checks:
        solver = make_solver(timeout_ms)
        for ax in summary.axioms:
            solver.add(ax)
        solver.add(fcheck.path_cond)
        solver.add(z3.Or(z3.fpIsNaN(fcheck.fp_val), z3.fpIsInf(fcheck.fp_val)))
        verdict = solver.check()
        if verdict == z3.sat:
            if fcheck.from_inductive_loop:
                need_bmc = True
            else:
                model = solver.model()
                inputs = extract_inputs(model, summary.param_syms)
                bad = extract_symval(model, SymVal(typ=FloatType(), val=fcheck.fp_val))
                return CheckResult(
                    function=fn.name,
                    qualname=fn.qualname,
                    guarantee="no_nan_or_inf",
                    outcome=Outcome.REFUTED,
                    proof_basis=ProofBasis.COUNTEREXAMPLE_SMT,
                    reason_code=ReasonCode.NAN_OR_INF,
                    message=(
                        f"Refuted @no_nan_or_inf: `{fcheck.expr_text}` evaluates to {bad!r} "
                        f"on line {fcheck.location.line} when {_fmt_inputs(inputs)}."
                    ),
                    location=fcheck.location,
                    counterexample=Counterexample(
                        inputs=inputs, violating_value=bad, branch_path=fcheck.branch_path
                    ),
                )
        elif verdict == z3.unknown:
            unknown_reason = _solver_unknown_reason(solver)

    if need_bmc:
        bmc = execute_function_symbolic(
            fn, mod, stubs, mode="bmc", bmc_depth=bmc_depth, timeout_ms=timeout_ms
        )
        for fcheck in bmc.float_obligations:
            solver = make_solver(timeout_ms)
            for ax in bmc.axioms:
                solver.add(ax)
            solver.add(fcheck.path_cond)
            solver.add(z3.Or(z3.fpIsNaN(fcheck.fp_val), z3.fpIsInf(fcheck.fp_val)))
            if solver.check() == z3.sat:
                model = solver.model()
                inputs = extract_inputs(model, bmc.param_syms)
                bad = extract_symval(model, SymVal(typ=FloatType(), val=fcheck.fp_val))
                return CheckResult(
                    function=fn.name,
                    qualname=fn.qualname,
                    guarantee="no_nan_or_inf",
                    outcome=Outcome.REFUTED,
                    proof_basis=ProofBasis.COUNTEREXAMPLE_SMT,
                    reason_code=ReasonCode.NAN_OR_INF,
                    message=(
                        f"Refuted @no_nan_or_inf: `{fcheck.expr_text}` evaluates to {bad!r} "
                        f"on line {fcheck.location.line} when {_fmt_inputs(inputs)}."
                    ),
                    location=fcheck.location,
                    counterexample=Counterexample(
                        inputs=inputs, violating_value=bad, branch_path=fcheck.branch_path
                    ),
                )
        return _inconclusive_from_hints(
            fn,
            "no_nan_or_inf",
            spec.location,
            summary.hints
            or [
                Hint(
                    code=ReasonCode.WEAK_INVARIANT,
                    message="Loop invariant is too weak to prove float finiteness.",
                    location=spec.location,
                    suggestion="Strengthen `# invariant:` with finite range bounds on float loop variables.",
                )
            ],
        )

    if summary.hints:
        return _inconclusive_from_hints(fn, "no_nan_or_inf", spec.location, summary.hints)
    if unknown_reason is not None:
        return _solver_unknown_result(fn, "no_nan_or_inf", spec.location, unknown_reason)

    return CheckResult(
        function=fn.name,
        qualname=fn.qualname,
        guarantee="no_nan_or_inf",
        outcome=Outcome.VERIFIED,
        proof_basis=ProofBasis.DEDUCTIVE_SMT,
        message=f"Verified @no_nan_or_inf for `{fn.qualname}`.",
        location=spec.location,
    )


# ---------------------------------------------------------------------------
# Internal symbolic path runner (inductive loops + BMC + try/except/finally)
# ---------------------------------------------------------------------------


class _SymRunner:
    def __init__(
        self,
        *,
        fn: ParsedFunction,
        mod: ParsedModule,
        stubs: StubRegistry,
        ctx: EncodeContext,
        global_pre: Any,
        mode: str,
        bmc_depth: int,
        timeout_ms: int,
        hints: list[Hint],
    ) -> None:
        self.fn = fn
        self.mod = mod
        self.stubs = stubs
        self.ctx = ctx
        self.global_pre = global_pre
        self.mode = mode
        self.bmc_depth = bmc_depth
        self.timeout_ms = timeout_ms
        self.hints = hints
        self.returns: list[ReturnOutcome] = []
        self.used_induction = False
        self.bmc_truncated = False

    def _loc(self, node: ast.AST) -> SourceLocation:
        return SourceLocation.from_node(self.fn.filename, node)

    def _inline_private(
        self,
        callee: ParsedFunction,
        bound: dict[str, SymVal],
        path_cond: Any,
        branch_path: tuple[str, ...],
        record_checks: bool,
    ) -> SymVal | None:
        z3 = require_z3()
        prev_caller = self.ctx.caller
        prev_depth = self.ctx.inline_depth
        self.ctx.caller = callee
        self.ctx.inline_depth += 1
        saved_obs = len(self.ctx.obligations)
        saved_fps = len(self.ctx.float_obligations)
        sub_runner = _SymRunner(
            fn=callee,
            mod=self.mod,
            stubs=self.stubs,
            ctx=self.ctx,
            global_pre=path_cond,
            mode=self.mode,
            bmc_depth=self.bmc_depth,
            timeout_ms=self.timeout_ms,
            hints=self.hints,
        )
        init = _PathState(
            path_cond=path_cond, env=dict(bound), branch_path=(*branch_path, callee.qualname)
        )
        end_states = sub_runner.exec_stmts(callee.node.body, [init])
        for st in end_states:
            if st.status == "normal":
                sub_runner.returns.append(
                    ReturnOutcome(
                        path_cond=st.path_cond,
                        val=SymVal(typ=NONE_T, val=None, is_none=z3.BoolVal(True)),
                        location=callee.location,
                        branch_path=st.branch_path,
                        from_inductive_loop=sub_runner.used_induction,
                    )
                )
        if not record_checks:
            del self.ctx.obligations[saved_obs:]
            del self.ctx.float_obligations[saved_fps:]
        self.ctx.caller = prev_caller
        self.ctx.inline_depth = prev_depth
        self.used_induction = self.used_induction or sub_runner.used_induction

        if not sub_runner.returns:
            return None
        acc = sub_runner.returns[-1].val
        for ro in reversed(sub_runner.returns[:-1]):
            merged = merge_symvals(ro.path_cond, ro.val, acc)
            if merged is None:
                return None
            acc = merged
        return acc

    def exec_stmts(self, stmts: list[ast.stmt], states: list[_PathState]) -> list[_PathState]:
        cur = list(states)
        for stmt in stmts:
            active = [s for s in cur if s.status == "normal"]
            inactive = [s for s in cur if s.status != "normal"]
            if not active:
                break
            next_active: list[_PathState] = []
            for st in active:
                next_active.extend(self._exec_one(stmt, st))
            cur = inactive + next_active
        return cur

    def _exec_one(self, stmt: ast.stmt, st: _PathState) -> list[_PathState]:
        z3 = require_z3()
        loc = self._loc(stmt)

        if isinstance(stmt, ast.Pass):
            return [st]

        if isinstance(stmt, ast.Expr):
            # Ignore standalone docstring literal
            if isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str):
                return [st]
            # Handle mutating container calls (`arr.append(v)`)
            if isinstance(stmt.value, ast.Call) and isinstance(stmt.value.func, ast.Attribute):
                mutated = self._try_mutating_method(stmt.value, st)
                if mutated is not None:
                    return [mutated]
            encode_expr(
                stmt.value,
                st.env,
                self.ctx,
                st.path_cond,
                branch_path=st.branch_path,
                inline_fn_cb=self._inline_private,
            )
            return [st]

        if isinstance(stmt, ast.Assign):
            rhs = encode_expr(
                stmt.value,
                st.env,
                self.ctx,
                st.path_cond,
                branch_path=st.branch_path,
                inline_fn_cb=self._inline_private,
            )
            if rhs is None:
                return [st]
            new_env = dict(st.env)
            for tgt in stmt.targets:
                self._assign_target(tgt, rhs, new_env, st.path_cond, st.branch_path)
            return [_PathState(st.path_cond, new_env, st.branch_path)]

        if isinstance(stmt, ast.AnnAssign):
            if stmt.value is None:
                return [st]
            rhs = encode_expr(
                stmt.value,
                st.env,
                self.ctx,
                st.path_cond,
                branch_path=st.branch_path,
                inline_fn_cb=self._inline_private,
            )
            if rhs is None:
                return [st]
            new_env = dict(st.env)
            self._assign_target(stmt.target, rhs, new_env, st.path_cond, st.branch_path)
            return [_PathState(st.path_cond, new_env, st.branch_path)]

        if isinstance(stmt, ast.AugAssign):
            if isinstance(stmt.target, ast.Name):
                synth = ast.BinOp(
                    left=ast.Name(id=stmt.target.id, ctx=ast.Load()),
                    op=stmt.op,
                    right=stmt.value,
                )
                ast.copy_location(synth, stmt)
                rhs = encode_expr(
                    synth,
                    st.env,
                    self.ctx,
                    st.path_cond,
                    branch_path=st.branch_path,
                    inline_fn_cb=self._inline_private,
                )
                if rhs is not None:
                    new_env = {**st.env, stmt.target.id: rhs}
                    return [_PathState(st.path_cond, new_env, st.branch_path)]
            elif isinstance(stmt.target, ast.Subscript):
                read_node = ast.Subscript(
                    value=stmt.target.value, slice=stmt.target.slice, ctx=ast.Load()
                )
                synth = ast.BinOp(left=read_node, op=stmt.op, right=stmt.value)
                ast.copy_location(synth, stmt)
                rhs = encode_expr(
                    synth,
                    st.env,
                    self.ctx,
                    st.path_cond,
                    branch_path=st.branch_path,
                    inline_fn_cb=self._inline_private,
                )
                if rhs is not None:
                    new_env = dict(st.env)
                    self._assign_target(stmt.target, rhs, new_env, st.path_cond, st.branch_path)
                    return [_PathState(st.path_cond, new_env, st.branch_path)]
            return [st]

        if isinstance(stmt, ast.Return):
            if stmt.value is None:
                val = SymVal(typ=NONE_T, val=None, is_none=z3.BoolVal(True))
            else:
                val = encode_expr(
                    stmt.value,
                    st.env,
                    self.ctx,
                    st.path_cond,
                    branch_path=st.branch_path,
                    inline_fn_cb=self._inline_private,
                )
                if val is None:
                    return [_PathState(st.path_cond, st.env, st.branch_path, status="returned")]
            self.returns.append(
                ReturnOutcome(
                    path_cond=st.path_cond,
                    val=val,
                    location=loc,
                    branch_path=st.branch_path,
                    from_inductive_loop=self.ctx.from_inductive_loop,
                )
            )
            return [_PathState(st.path_cond, st.env, st.branch_path, status="returned")]

        if isinstance(stmt, ast.Raise):
            exc_name = _extract_raised_exc_name(stmt.exc)
            if stmt.exc is not None and isinstance(stmt.exc, ast.Call):
                for a in stmt.exc.args:
                    encode_expr(a, st.env, self.ctx, st.path_cond, branch_path=st.branch_path, inline_fn_cb=self._inline_private)
            self.ctx.obligations.append(
                SafetyObligation(
                    exc_type=exc_name,
                    reason_code=ReasonCode.UNHANDLED_RAISE,
                    path_cond=st.path_cond,
                    trigger_cond=z3.BoolVal(True),
                    location=loc,
                    message=f"raises {exc_name} on line {loc.line}",
                    branch_path=st.branch_path,
                    from_inductive_loop=self.ctx.from_inductive_loop,
                )
            )
            return [_PathState(st.path_cond, st.env, st.branch_path, status="raised")]

        if isinstance(stmt, ast.Assert):
            tsv = encode_expr(
                stmt.test,
                st.env,
                self.ctx,
                st.path_cond,
                branch_path=st.branch_path,
                inline_fn_cb=self._inline_private,
            )
            if tsv is None:
                return [st]
            tb = truthy_bool(tsv)
            if tb is None:
                return [st]
            self.ctx.obligations.append(
                SafetyObligation(
                    exc_type="AssertionError",
                    reason_code=ReasonCode.UNHANDLED_RAISE,
                    path_cond=st.path_cond,
                    trigger_cond=z3.Not(tb),
                    location=loc,
                    message=f"AssertionError on line {loc.line}",
                    branch_path=st.branch_path,
                    from_inductive_loop=self.ctx.from_inductive_loop,
                )
            )
            return [_PathState(z3.And(st.path_cond, tb), st.env, st.branch_path)]

        if isinstance(stmt, ast.Break):
            return [_PathState(st.path_cond, st.env, st.branch_path, status="break")]

        if isinstance(stmt, ast.Continue):
            return [_PathState(st.path_cond, st.env, st.branch_path, status="continue")]

        if isinstance(stmt, ast.If):
            tsv = encode_expr(
                stmt.test,
                st.env,
                self.ctx,
                st.path_cond,
                branch_path=st.branch_path,
                inline_fn_cb=self._inline_private,
            )
            if tsv is None:
                return [st]
            tb = truthy_bool(tsv)
            if tb is None:
                return [st]
            cond_txt = ast.unparse(stmt.test)
            t_in = _PathState(
                z3.And(st.path_cond, tb),
                dict(st.env),
                (*st.branch_path, f"if {cond_txt} [T]"),
            )
            f_in = _PathState(
                z3.And(st.path_cond, z3.Not(tb)),
                dict(st.env),
                (*st.branch_path, f"if {cond_txt} [F]"),
            )
            out: list[_PathState] = []
            out.extend(self.exec_stmts(stmt.body, [t_in]))
            if stmt.orelse:
                out.extend(self.exec_stmts(stmt.orelse, [f_in]))
            else:
                out.append(f_in)
            return out

        if isinstance(stmt, ast.While):
            return self._exec_while(stmt, st)

        if isinstance(stmt, ast.For):
            return self._exec_for(stmt, st)

        if isinstance(stmt, ast.Try):
            return self._exec_try(stmt, st)

        if isinstance(stmt, (ast.With, ast.AsyncWith)):
            return self.exec_stmts(stmt.body, [st])

        self.hints.append(
            Hint(
                code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                message=f"Statement `{type(stmt).__name__}` on line {loc.line} is outside SMT encoding.",
                location=loc,
                suggestion="Simplify control flow to if/else, while/for, try/except, and assignments.",
            )
        )
        return [st]

    def _exec_try(self, stmt: ast.Try, st: _PathState) -> list[_PathState]:
        z3 = require_z3()
        # Remember obligations before `try` body
        before_obs = len(self.ctx.obligations)
        before_rets = len(self.returns)
        body_out = self.exec_stmts(stmt.body, [st])
        try_obs = self.ctx.obligations[before_obs:]
        del self.ctx.obligations[before_obs:]

        # Partition try_obs by matching except handlers
        uncaught: list[SafetyObligation] = []
        handler_entries: dict[int, list[Any]] = {i: [] for i in range(len(stmt.handlers))}
        for ob in try_obs:
            matched_idx: int | None = None
            ambiguous = False
            for idx, h in enumerate(stmt.handlers):
                h_names = _handler_exc_names(h)
                if h_names is None:
                    matched_idx = idx
                    break
                for hn in h_names:
                    sub = is_exception_subclass(ob.exc_type, hn)
                    if sub is True:
                        matched_idx = idx
                        break
                    if sub is None:
                        ambiguous = True
                if matched_idx is not None:
                    break
            if matched_idx is not None:
                handler_entries[matched_idx].append(z3.And(ob.path_cond, ob.trigger_cond))
            else:
                if ambiguous:
                    self.hints.append(
                        Hint(
                            code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                            message=f"Cannot determine exception subclass relation for `{ob.exc_type}`.",
                            location=ob.location,
                            suggestion="Use standard builtin exception classes in `except` clauses.",
                        )
                    )
                uncaught.append(ob)

        # Check whether `finally:` unconditionally executes `return` (suppresses active exceptions in Python!)
        finally_suppresses = _stmts_always_return_or_raise(stmt.finalbody)
        if not finally_suppresses:
            self.ctx.obligations.extend(uncaught)
        elif stmt.finalbody and uncaught:
            # `finally: return` suppresses uncaught exceptions; run finalbody for return value!
            self.hints.append(
                Hint(
                    code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                    message="`finally` block contains an unconditional `return`/`break`, silently suppressing active exceptions.",
                    location=self._loc(stmt.finalbody[0]),
                    suggestion="Avoid `return` inside `finally`; handle exceptions explicitly in `except`.",
                )
            )

        # Compute condition under which try body succeeded without raising any exception
        no_exc_guards = [z3.Not(ob.trigger_cond) for ob in try_obs if ob.path_cond is not None]
        normal_after_try = [s for s in body_out if s.status == "normal"]
        if no_exc_guards and normal_after_try:
            guard = z3.And(*no_exc_guards)
            normal_after_try = [
                _PathState(z3.And(s.path_cond, guard), s.env, s.branch_path)
                for s in normal_after_try
            ]

        if stmt.orelse and normal_after_try:
            normal_after_try = self.exec_stmts(stmt.orelse, normal_after_try)

        handler_out: list[_PathState] = []
        for idx, h in enumerate(stmt.handlers):
            trig_list = handler_entries[idx]
            if not trig_list:
                continue
            h_cond = trig_list[0] if len(trig_list) == 1 else z3.Or(*trig_list)
            h_in = _PathState(
                path_cond=h_cond,
                env=dict(st.env),
                branch_path=(*st.branch_path, f"except@L{h.lineno}"),
            )
            handler_out.extend(self.exec_stmts(h.body, [h_in]))

        combined = [s for s in normal_after_try + handler_out if s.status == "normal"]
        if stmt.finalbody:
            # Also execute finalbody for any early returns inside try if it emits side obligations
            if combined:
                combined = self.exec_stmts(stmt.finalbody, combined)
            elif len(self.returns) > before_rets and finally_suppresses:
                del self.returns[before_rets:]
                self.exec_stmts(stmt.finalbody, [st])
        return combined

    def _exec_while(self, stmt: ast.While, st: _PathState) -> list[_PathState]:
        z3 = require_z3()
        loc = self._loc(stmt)

        if self.mode == "bmc":
            cur_states = [st]
            exits: list[_PathState] = []
            for _step in range(self.bmc_depth):
                next_iter: list[_PathState] = []
                for cs in cur_states:
                    tsv = encode_expr(
                        stmt.test, cs.env, self.ctx, cs.path_cond, branch_path=cs.branch_path, inline_fn_cb=self._inline_private
                    )
                    if tsv is None:
                        continue
                    tb = truthy_bool(tsv)
                    if tb is None:
                        continue
                    exits.append(_PathState(z3.And(cs.path_cond, z3.Not(tb)), dict(cs.env), cs.branch_path))
                    body_in = _PathState(
                        z3.And(cs.path_cond, tb),
                        dict(cs.env),
                        (*cs.branch_path, f"while@L{stmt.lineno}[{_step}]"),
                    )
                    for bs in self.exec_stmts(stmt.body, [body_in]):
                        if bs.status in ("normal", "continue"):
                            next_iter.append(_PathState(bs.path_cond, bs.env, bs.branch_path))
                        elif bs.status == "break":
                            exits.append(_PathState(bs.path_cond, bs.env, bs.branch_path))
                cur_states = next_iter
                if not cur_states:
                    break
            if cur_states:
                self.bmc_truncated = True
            return exits

        # Inductive verification mode
        anns = self.fn.loop_annotations.get(id(stmt))
        if anns is None or not anns.invariants:
            self.hints.append(
                Hint(
                    code=ReasonCode.MISSING_INVARIANT,
                    message=f"`while` loop on line {loc.line} lacks a `# invariant: <bool_expr>` annotation.",
                    location=loc,
                    suggestion="Add `# invariant: <bool_expr>` inside or directly above the loop header.",
                )
            )
            return []

        self.used_induction = True
        inv_exprs = [c.expr for c in anns.invariants]

        # 1. Initiation: path_cond => invariant(env_before)
        for inv_c in anns.invariants:
            inv_sv = encode_expr(inv_c.expr, st.env, self.ctx, st.path_cond, record_checks=False)
            if inv_sv is None or (ib := truthy_bool(inv_sv)) is None:
                return []
            solver = make_solver(self.timeout_ms)
            for ax in self.ctx.axioms:
                solver.add(ax)
            solver.add(st.path_cond)
            solver.add(z3.Not(ib))
            verdict = solver.check()
            if verdict == z3.sat:
                self.hints.append(
                    Hint(
                        code=ReasonCode.INVALID_INVARIANT,
                        message=(
                            f"Loop invariant `# invariant: {inv_c.raw_expr}` on line "
                            f"{inv_c.location.line} does not hold on loop entry."
                        ),
                        location=inv_c.location,
                        suggestion="Adjust the invariant so it holds immediately before the first iteration (including empty inputs).",
                    )
                )
            elif verdict == z3.unknown:
                self.hints.append(
                    Hint(
                        code=ReasonCode.SOLVER_UNKNOWN,
                        message=f"Solver could not verify initiation of `# invariant: {inv_c.raw_expr}`.",
                        location=inv_c.location,
                        suggestion="Simplify the invariant expression.",
                    )
                )

        # 2. Havoc loop-modified variables (keeping unmodified variables exact!)
        mod_vars = collect_modified_vars(stmt.body)
        havoc_env = dict(st.env)
        for vname in sorted(mod_vars):
            if vname in st.env:
                fresh = self.ctx.fresh_sym(
                    self.ctx.fresh_name(f"loop_{vname}"),
                    st.env[vname].typ,
                    alias_origin=st.env[vname].alias_origin,
                )
                if fresh is not None:
                    havoc_env[vname] = fresh

        inv_k_clauses = []
        for ie in inv_exprs:
            sv = encode_expr(ie, havoc_env, self.ctx, self.global_pre, record_checks=False)
            if sv is None or (ib := truthy_bool(sv)) is None:
                return []
            inv_k_clauses.append(ib)
        inv_k = z3.And(*inv_k_clauses) if inv_k_clauses else z3.BoolVal(True)

        # Preserve entry guards that mention only unmodified variables.
        base_cond = z3.And(self.global_pre, inv_k)
        tsv = encode_expr(stmt.test, havoc_env, self.ctx, base_cond, record_checks=True)
        if tsv is None or (cond_k := truthy_bool(tsv)) is None:
            return []

        # 3. Consecution: execute body once under global_pre AND I(vars_k) AND cond(vars_k)
        prev_ind = self.ctx.from_inductive_loop
        self.ctx.from_inductive_loop = True
        body_in = _PathState(
            path_cond=z3.And(base_cond, cond_k),
            env=dict(havoc_env),
            branch_path=(*st.branch_path, f"while@L{stmt.lineno}[ind]"),
        )
        body_out = self.exec_stmts(stmt.body, [body_in])
        self.ctx.from_inductive_loop = prev_ind

        exit_states: list[_PathState] = [
            _PathState(
                path_cond=z3.And(base_cond, z3.Not(cond_k)),
                env=dict(havoc_env),
                branch_path=(*st.branch_path, f"while@L{stmt.lineno}[exit]"),
            )
        ]

        for bs in body_out:
            if bs.status == "break":
                exit_states.append(_PathState(bs.path_cond, bs.env, bs.branch_path))
                continue
            if bs.status in ("normal", "continue"):
                for inv_c in anns.invariants:
                    inv_next = encode_expr(inv_c.expr, bs.env, self.ctx, bs.path_cond, record_checks=False)
                    if inv_next is None or (inb := truthy_bool(inv_next)) is None:
                        continue
                    solver = make_solver(self.timeout_ms)
                    for ax in self.ctx.axioms:
                        solver.add(ax)
                    solver.add(bs.path_cond)
                    solver.add(z3.Not(inb))
                    v = solver.check()
                    if v == z3.sat:
                        self.hints.append(
                            Hint(
                                code=ReasonCode.WEAK_INVARIANT,
                                message=(
                                    f"Loop invariant `# invariant: {inv_c.raw_expr}` on line "
                                    f"{inv_c.location.line} is not preserved across all loop iterations."
                                ),
                                location=inv_c.location,
                                suggestion="Strengthen `# invariant:` so it is self-inductive across every branch.",
                            )
                        )
                    elif v == z3.unknown:
                        self.hints.append(
                            Hint(
                                code=ReasonCode.SOLVER_UNKNOWN,
                                message=f"Solver could not verify preservation of `# invariant: {inv_c.raw_expr}`.",
                                location=inv_c.location,
                                suggestion="Simplify the loop invariant.",
                            )
                        )
        return exit_states

    def _exec_for(self, stmt: ast.For, st: _PathState) -> list[_PathState]:
        z3 = require_z3()
        loc = self._loc(stmt)
        if not isinstance(stmt.target, ast.Name):
            self.hints.append(
                Hint(
                    code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                    message=f"Tuple unpacking `for` target on line {loc.line} is unsupported in SMT.",
                    location=loc,
                    suggestion="Iterate with an integer index `for i in range(len(seq)):`.",
                )
            )
            return []

        tname = stmt.target.id
        # `for i in range(...)`
        if (
            isinstance(stmt.iter, ast.Call)
            and isinstance(stmt.iter.func, ast.Name)
            and stmt.iter.func.id == "range"
        ):
            rargs = stmt.iter.args
            lo, hi, step = z3.IntVal(0), None, z3.IntVal(1)
            const_range: range | None = None
            if len(rargs) == 1:
                hsv = encode_expr(rargs[0], st.env, self.ctx, st.path_cond, branch_path=st.branch_path)
                if hsv is None or not isinstance(hsv.typ, IntType):
                    return []
                hi = hsv.val
                if isinstance(rargs[0], ast.Constant) and isinstance(rargs[0].value, int):
                    const_range = range(rargs[0].value)
            elif len(rargs) == 2:
                lsv = encode_expr(rargs[0], st.env, self.ctx, st.path_cond, branch_path=st.branch_path)
                hsv = encode_expr(rargs[1], st.env, self.ctx, st.path_cond, branch_path=st.branch_path)
                if lsv is None or hsv is None or not isinstance(lsv.typ, IntType) or not isinstance(hsv.typ, IntType):
                    return []
                lo, hi = lsv.val, hsv.val
                if (
                    isinstance(rargs[0], ast.Constant)
                    and isinstance(rargs[1], ast.Constant)
                    and isinstance(rargs[0].value, int)
                    and isinstance(rargs[1].value, int)
                ):
                    const_range = range(rargs[0].value, rargs[1].value)
            elif len(rargs) == 3:
                lsv = encode_expr(rargs[0], st.env, self.ctx, st.path_cond, branch_path=st.branch_path)
                hsv = encode_expr(rargs[1], st.env, self.ctx, st.path_cond, branch_path=st.branch_path)
                ssv = encode_expr(rargs[2], st.env, self.ctx, st.path_cond, branch_path=st.branch_path)
                if lsv is None or hsv is None or ssv is None:
                    return []
                self.ctx.obligations.append(
                    SafetyObligation(
                        exc_type="ValueError",
                        reason_code=ReasonCode.DOMAIN_ERROR,
                        path_cond=st.path_cond,
                        trigger_cond=(ssv.val == 0),
                        location=loc,
                        message=f"ValueError: range() arg 3 must not be zero on line {loc.line}",
                        branch_path=st.branch_path,
                        from_inductive_loop=self.ctx.from_inductive_loop,
                    )
                )
                lo, hi, step = lsv.val, hsv.val, ssv.val
            else:
                return []

            # Exact unrolling for tiny constant ranges (sound AND complete!)
            if const_range is not None and len(const_range) <= min(self.bmc_depth, 16):
                cur = [st]
                exits: list[_PathState] = []
                for idx_val in const_range:
                    nxt: list[_PathState] = []
                    for cs in cur:
                        b_env = {**cs.env, tname: SymVal(INT_T, z3.IntVal(idx_val))}
                        for bs in self.exec_stmts(stmt.body, [_PathState(cs.path_cond, b_env, cs.branch_path)]):
                            if bs.status in ("normal", "continue"):
                                nxt.append(_PathState(bs.path_cond, bs.env, bs.branch_path))
                            elif bs.status == "break":
                                exits.append(_PathState(bs.path_cond, bs.env, bs.branch_path))
                    cur = nxt
                return exits + cur

            if self.mode == "bmc":
                cur = [st]
                exits = []
                for k in range(self.bmc_depth):
                    iv = lo + step * k
                    in_bounds = z3.If(step > 0, iv < hi, z3.And(step < 0, iv > hi))
                    nxt = []
                    for cs in cur:
                        exits.append(_PathState(z3.And(cs.path_cond, z3.Not(in_bounds)), dict(cs.env), cs.branch_path))
                        b_env = {**cs.env, tname: SymVal(INT_T, iv)}
                        for bs in self.exec_stmts(
                            stmt.body,
                            [_PathState(z3.And(cs.path_cond, in_bounds), b_env, (*cs.branch_path, f"for@L{stmt.lineno}[{k}]"))],
                        ):
                            if bs.status in ("normal", "continue"):
                                nxt.append(_PathState(bs.path_cond, bs.env, bs.branch_path))
                            elif bs.status == "break":
                                exits.append(_PathState(bs.path_cond, bs.env, bs.branch_path))
                    cur = nxt
                if cur:
                    self.bmc_truncated = True
                return exits

            # Inductive mode with grammar-guaranteed range bounds + optional user `# invariant:`
            self.used_induction = True
            mod_vars = collect_modified_vars(stmt.body)
            anns = self.fn.loop_annotations.get(id(stmt))
            havoc_env = dict(st.env)
            for vname in sorted(mod_vars):
                if vname in st.env:
                    fresh = self.ctx.fresh_sym(self.ctx.fresh_name(f"for_{vname}"), st.env[vname].typ)
                    if fresh is not None:
                        havoc_env[vname] = fresh
            ivar = z3.Int(self.ctx.fresh_name(f"iter_{tname}"))
            havoc_env[tname] = SymVal(INT_T, ivar)
            in_bounds = z3.If(step > 0, z3.And(ivar >= lo, ivar < hi), z3.And(step < 0, ivar <= lo, ivar > hi))

            inv_k = z3.BoolVal(True)
            if anns and anns.invariants:
                # Verify initiation
                init_env = {**st.env, tname: SymVal(INT_T, lo)}
                for ic in anns.invariants:
                    sv_init = encode_expr(ic.expr, init_env, self.ctx, st.path_cond, record_checks=False)
                    if sv_init is not None and (bi := truthy_bool(sv_init)) is not None:
                        s0 = make_solver(self.timeout_ms)
                        for ax in self.ctx.axioms:
                            s0.add(ax)
                        s0.add(st.path_cond)
                        s0.add(z3.Not(bi))
                        if s0.check() == z3.sat:
                            self.hints.append(
                                Hint(
                                    code=ReasonCode.INVALID_INVARIANT,
                                    message=f"For-loop invariant `{ic.raw_expr}` fails on entry.",
                                    location=ic.location,
                                    suggestion="Adjust `# invariant:` so it holds before the first iteration.",
                                )
                            )
                k_parts = []
                for ic in anns.invariants:
                    sv_k = encode_expr(ic.expr, havoc_env, self.ctx, self.global_pre, record_checks=False)
                    if sv_k is not None and (bk := truthy_bool(sv_k)) is not None:
                        k_parts.append(bk)
                if k_parts:
                    inv_k = z3.And(*k_parts)

            prev_ind = self.ctx.from_inductive_loop
            self.ctx.from_inductive_loop = True
            b_in = _PathState(
                path_cond=z3.And(self.global_pre, in_bounds, inv_k),
                env=dict(havoc_env),
                branch_path=(*st.branch_path, f"for@L{stmt.lineno}[ind]"),
            )
            b_out = self.exec_stmts(stmt.body, [b_in])
            self.ctx.from_inductive_loop = prev_ind

            if anns and anns.invariants:
                for bs in b_out:
                    if bs.status in ("normal", "continue"):
                        nxt_env = {**bs.env, tname: SymVal(INT_T, ivar + step)}
                        for ic in anns.invariants:
                            svn = encode_expr(ic.expr, nxt_env, self.ctx, bs.path_cond, record_checks=False)
                            if svn is not None and (bn := truthy_bool(svn)) is not None:
                                s1 = make_solver(self.timeout_ms)
                                for ax in self.ctx.axioms:
                                    s1.add(ax)
                                s1.add(bs.path_cond)
                                s1.add(z3.Not(bn))
                                if s1.check() == z3.sat:
                                    self.hints.append(
                                        Hint(
                                            code=ReasonCode.WEAK_INVARIANT,
                                            message=f"For-loop invariant `{ic.raw_expr}` is not preserved.",
                                            location=ic.location,
                                            suggestion="Strengthen `# invariant:` across loop iterations.",
                                        )
                                    )

            exit_env = dict(havoc_env)
            exit_env.pop(tname, None)
            exits = [_PathState(z3.And(self.global_pre, inv_k), exit_env, st.branch_path)]
            for bs in b_out:
                if bs.status == "break":
                    exits.append(_PathState(bs.path_cond, bs.env, bs.branch_path))
            return exits

        # `for x in seq:` over list[T]
        seq_sv = encode_expr(stmt.iter, st.env, self.ctx, st.path_cond, branch_path=st.branch_path)
        if seq_sv is not None and isinstance(seq_sv.typ, ListType):
            self.used_induction = True
            mod_vars = collect_modified_vars(stmt.body)
            havoc_env = dict(st.env)
            for vname in sorted(mod_vars):
                if vname in st.env:
                    fresh = self.ctx.fresh_sym(self.ctx.fresh_name(f"for_{vname}"), st.env[vname].typ)
                    if fresh is not None:
                        havoc_env[vname] = fresh
            idx = z3.Int(self.ctx.fresh_name("seq_idx"))
            havoc_env[tname] = SymVal(seq_sv.typ.elem, z3.Select(seq_sv.val, idx))
            prev_ind = self.ctx.from_inductive_loop
            self.ctx.from_inductive_loop = True
            self.exec_stmts(
                stmt.body,
                [_PathState(z3.And(self.global_pre, idx >= 0, idx < seq_sv.length), havoc_env, st.branch_path)],
            )
            self.ctx.from_inductive_loop = prev_ind
            exit_env = dict(havoc_env)
            exit_env.pop(tname, None)
            return [_PathState(self.global_pre, exit_env, st.branch_path)]

        self.hints.append(
            Hint(
                code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                message=f"Iterable `{ast.unparse(stmt.iter)}` on line {loc.line} is unsupported in SMT.",
                location=loc,
                suggestion="Iterate over `range(...)` or a typed `list[T]`.",
            )
        )
        return []

    def _assign_target(
        self,
        tgt: ast.AST,
        rhs: SymVal,
        env: dict[str, SymVal],
        path_cond: Any,
        branch_path: tuple[str, ...],
    ) -> None:
        z3 = require_z3()
        if isinstance(tgt, ast.Name):
            env[tgt.id] = rhs
            return
        if isinstance(tgt, (ast.Tuple, ast.List)) and isinstance(rhs.typ, TupleType) and len(tgt.elts) == len(rhs.tuple_elems):
            for sub_t, sub_v in zip(tgt.elts, rhs.tuple_elems):
                self._assign_target(sub_t, sub_v, env, path_cond, branch_path)
            return
        if isinstance(tgt, ast.Subscript) and isinstance(tgt.value, ast.Name):
            cname = tgt.value.id
            cur = env.get(cname)
            if cur is None:
                return
            # Check potential mutable parameter aliasing!
            if cur.alias_origin is not None:
                other_mutable_params = [
                    k
                    for k, v in env.items()
                    if k != cname
                    and v.alias_origin is not None
                    and v.typ == cur.typ
                ]
                if other_mutable_params:
                    self.hints.append(
                        Hint(
                            code=ReasonCode.ALIASING_UNSUPPORTED,
                            message=(
                                f"Mutating `{cname}` may alias `{other_mutable_params[0]}`; "
                                "disjointness is not guaranteed statically."
                            ),
                            location=self._loc(tgt),
                            suggestion="Copy the input container (`local = list(param)`) before mutating.",
                        )
                    )
                    return
            idx_sv = encode_expr(tgt.slice, env, self.ctx, path_cond, branch_path=branch_path)
            if idx_sv is None:
                return
            if isinstance(cur.typ, ListType) and isinstance(idx_sv.typ, IntType) and rhs.typ == cur.typ.elem:
                oob = z3.Or(idx_sv.val < -cur.length, idx_sv.val >= cur.length)
                self.ctx.obligations.append(
                    SafetyObligation(
                        exc_type="IndexError",
                        reason_code=ReasonCode.INDEX_OUT_OF_BOUNDS,
                        path_cond=path_cond,
                        trigger_cond=oob,
                        location=self._loc(tgt),
                        message=f"IndexError assigning `{ast.unparse(tgt)}` at line {tgt.lineno}",
                        branch_path=branch_path,
                        from_inductive_loop=self.ctx.from_inductive_loop,
                    )
                )
                eff = z3.If(idx_sv.val < 0, cur.length + idx_sv.val, idx_sv.val)
                env[cname] = SymVal(
                    typ=cur.typ,
                    val=z3.Store(cur.val, eff, rhs.val),
                    length=cur.length,
                    alias_origin=cur.alias_origin,
                )
                return
            if isinstance(cur.typ, DictType) and cur.has_key is not None and idx_sv.typ == cur.typ.key and rhs.typ == cur.typ.val:
                new_len = z3.If(z3.Select(cur.has_key, idx_sv.val), cur.length, cur.length + 1)
                env[cname] = SymVal(
                    typ=cur.typ,
                    val=z3.Store(cur.val, idx_sv.val, rhs.val),
                    has_key=z3.Store(cur.has_key, idx_sv.val, z3.BoolVal(True)),
                    length=new_len,
                    alias_origin=cur.alias_origin,
                )
                return

    def _try_mutating_method(self, call: ast.Call, st: _PathState) -> _PathState | None:
        z3 = require_z3()
        assert isinstance(call.func, ast.Attribute)
        if not isinstance(call.func.value, ast.Name):
            return None
        cname = call.func.value.id
        cur = st.env.get(cname)
        if cur is None or not isinstance(cur.typ, ListType):
            return None
        if call.func.attr == "append" and len(call.args) == 1:
            item = encode_expr(call.args[0], st.env, self.ctx, st.path_cond, branch_path=st.branch_path)
            if item is not None and item.typ == cur.typ.elem:
                updated = SymVal(
                    typ=cur.typ,
                    val=z3.Store(cur.val, cur.length, item.val),
                    length=cur.length + 1,
                    alias_origin=cur.alias_origin,
                )
                return _PathState(st.path_cond, {**st.env, cname: updated}, st.branch_path)
        return None


def _handler_exc_names(handler: ast.ExceptHandler) -> tuple[str, ...] | None:
    if handler.type is None:
        return None
    if isinstance(handler.type, ast.Tuple):
        return tuple(ast.unparse(e).split(".")[-1] for e in handler.type.elts)
    return (ast.unparse(handler.type).split(".")[-1],)


def _extract_raised_exc_name(exc: ast.expr | None) -> str:
    if exc is None:
        return "Exception"
    if isinstance(exc, ast.Call):
        return ast.unparse(exc.func).split(".")[-1]
    if isinstance(exc, ast.Name):
        return exc.id
    return ast.unparse(exc).split(".")[-1]


def _stmts_always_return_or_raise(stmts: list[ast.stmt]) -> bool:
    for s in stmts:
        if isinstance(s, (ast.Return, ast.Break)):
            return True
        if isinstance(s, ast.If) and s.orelse:
            if _stmts_always_return_or_raise(s.body) and _stmts_always_return_or_raise(s.orelse):
                return True
    return False


def _has_loop_hint(hints: list[Hint]) -> bool:
    return any(
        h.code in (ReasonCode.MISSING_INVARIANT, ReasonCode.WEAK_INVARIANT, ReasonCode.INVALID_INVARIANT)
        for h in hints
    )


def _solver_unknown_reason(solver: Any) -> tuple[ReasonCode, str]:
    raw = ""
    try:
        raw = str(solver.reason_unknown())
    except Exception:
        raw = "unknown"
    if "timeout" in raw.lower() or "canceled" in raw.lower():
        return (ReasonCode.SOLVER_TIMEOUT, f"Z3 solver timed out ({raw}).")
    return (ReasonCode.SOLVER_UNKNOWN, f"Z3 returned unknown ({raw}).")


def _solver_unknown_result(
    fn: ParsedFunction, gname: str, loc: SourceLocation, reason: tuple[ReasonCode, str]
) -> CheckResult:
    code, msg = reason
    basis = ProofBasis.SOLVER_TIMEOUT if code is ReasonCode.SOLVER_TIMEOUT else ProofBasis.SOLVER_UNKNOWN
    return CheckResult(
        function=fn.name,
        qualname=fn.qualname,
        guarantee=gname,
        outcome=Outcome.INCONCLUSIVE,
        proof_basis=basis,
        reason_code=code,
        message=f"Cannot verify @{gname}: {msg}",
        location=loc,
        hints=(
            Hint(
                code=code,
                message=msg,
                location=loc,
                suggestion="Increase `--timeout-ms`, simplify non-linear arithmetic, or add stronger preconditions/invariants.",
            ),
        ),
    )


def _inconclusive(
    fn: ParsedFunction,
    gname: str,
    loc: SourceLocation,
    code: ReasonCode,
    msg: str,
    suggestion: str,
) -> CheckResult:
    return CheckResult(
        function=fn.name,
        qualname=fn.qualname,
        guarantee=gname,
        outcome=Outcome.INCONCLUSIVE,
        proof_basis=ProofBasis.UNPROVEN_SUBSET,
        reason_code=code,
        message=f"Cannot verify @{gname}: {msg}",
        location=loc,
        hints=(Hint(code=code, message=msg, location=loc, suggestion=suggestion),),
    )


def _inconclusive_from_hints(
    fn: ParsedFunction, gname: str, loc: SourceLocation, hints: list[Hint]
) -> CheckResult:
    first = hints[0]
    return CheckResult(
        function=fn.name,
        qualname=fn.qualname,
        guarantee=gname,
        outcome=Outcome.INCONCLUSIVE,
        proof_basis=ProofBasis.UNPROVEN_SUBSET,
        reason_code=first.code,
        message=f"Cannot verify @{gname}: {first.message}",
        location=first.location if first.location.line else loc,
        hints=tuple(hints),
    )


def _dedupe_hints(hints: list[Hint]) -> list[Hint]:
    out: list[Hint] = []
    seen: set[tuple[ReasonCode, int, str]] = set()
    for h in hints:
        k = (h.code, h.location.line, h.message)
        if k not in seen:
            seen.add(k)
            out.append(h)
    return out


def _fmt_inputs(inputs: dict[str, Any]) -> str:
    if not inputs:
        return "<no inputs>"
    return ", ".join(f"{k} = {v!r}" for k, v in inputs.items())
