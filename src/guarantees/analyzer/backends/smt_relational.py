"""2-way self-composition Z3 backend for relational & algebraic hyperproperties.

Verifies ``@idempotent``, ``@monotonic``, ``@anti_monotonic``, and ``@roundtrip``,
and provides semantic non-interference refinement for ``@no_leak`` and
``@constant_time``.
"""

from __future__ import annotations

import ast
from typing import Any

from guarantees.analyzer.backends.effects import EffectSummary
from guarantees.analyzer.backends.smt_expr import (
    EncodeContext,
    SymVal,
    encode_expr,
    extract_symval,
    make_solver,
    require_z3,
    truthy_bool,
)
from guarantees.analyzer.backends.smt_single import execute_function_symbolic
from guarantees.analyzer.callgraph import CallGraph
from guarantees.analyzer.ir import (
    BoolType,
    FloatType,
    IntType,
    ListType,
    NoneType,
    OptionalType,
    StrType,
    TupleType,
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
from guarantees.analyzer.stubs import StubRegistry
from guarantees.specs import GuaranteeKind


def _require_deterministic(
    fn: ParsedFunction, gname: str, loc: SourceLocation, effect_sum: EffectSummary | None
) -> CheckResult | None:
    if effect_sum is None:
        return None
    if effect_sum.is_nondeterministic:
        w = effect_sum.is_nondeterministic[0]
        return CheckResult(
            function=fn.name,
            qualname=fn.qualname,
            guarantee=gname,
            outcome=Outcome.REFUTED,
            proof_basis=ProofBasis.COUNTEREXAMPLE_STATIC,
            reason_code=ReasonCode.REQUIRES_DETERMINISM,
            message=(
                f"Refuted @{gname}: `{fn.qualname}` is nondeterministic "
                f"({w.message} on line {w.location.line})."
            ),
            location=w.location,
        )
    if effect_sum.writes_global or effect_sum.reads_global:
        w = (effect_sum.writes_global or effect_sum.reads_global)[0]
        return CheckResult(
            function=fn.name,
            qualname=fn.qualname,
            guarantee=gname,
            outcome=Outcome.INCONCLUSIVE,
            proof_basis=ProofBasis.UNPROVEN_SUBSET,
            reason_code=ReasonCode.REQUIRES_DETERMINISM,
            message=f"Cannot verify @{gname}: `{fn.qualname}` depends on mutable global state ({w.message}).",
            location=w.location,
            hints=(
                Hint(
                    code=ReasonCode.REQUIRES_DETERMINISM,
                    message="Relational properties require pure/deterministic functions.",
                    location=w.location,
                    suggestion="Pass state explicitly as parameters instead of accessing globals.",
                ),
            ),
        )
    return None


def _sym_eq(a: SymVal, b: SymVal, ctx: EncodeContext) -> Any | None:
    z3 = require_z3()
    if a.typ != b.typ:
        return None
    if isinstance(a.typ, NoneType):
        return z3.BoolVal(True)
    if isinstance(a.typ, OptionalType):
        both_n = z3.And(a.is_none, b.is_none)
        ie = _sym_eq(
            SymVal(a.typ.inner, a.val, a.length, a.has_key, None, a.tuple_elems),
            SymVal(b.typ.inner, b.val, b.length, b.has_key, None, b.tuple_elems),
            ctx,
        )
        if ie is None:
            return None
        return z3.Or(both_n, z3.And(z3.Not(a.is_none), z3.Not(b.is_none), ie))
    if isinstance(a.typ, (IntType, BoolType, StrType)):
        return a.val == b.val
    if isinstance(a.typ, FloatType):
        return z3.fpEQ(a.val, b.val)
    if isinstance(a.typ, TupleType) and not a.typ.homogeneous and len(a.tuple_elems) == len(b.tuple_elems):
        parts = [_sym_eq(x, y, ctx) for x, y in zip(a.tuple_elems, b.tuple_elems)]
        if any(p is None for p in parts):
            return None
        return z3.And(*parts) if parts else z3.BoolVal(True)
    if isinstance(a.typ, ListType):
        i = z3.Int(ctx.fresh_name("rel_i"))
        return z3.And(
            a.length == b.length,
            z3.ForAll(
                [i],
                z3.Implies(z3.And(i >= 0, i < a.length), z3.Select(a.val, i) == z3.Select(b.val, i)),
            ),
        )
    return None


def _sym_le(a: SymVal, b: SymVal) -> Any | None:
    z3 = require_z3()
    if a.typ != b.typ:
        return None
    if isinstance(a.typ, IntType):
        return a.val <= b.val
    if isinstance(a.typ, FloatType):
        return z3.fpLEQ(a.val, b.val)
    if isinstance(a.typ, BoolType):
        return z3.Implies(a.val, b.val)
    if isinstance(a.typ, TupleType) and not a.typ.homogeneous and len(a.tuple_elems) == len(b.tuple_elems):
        parts = [_sym_le(x, y) for x, y in zip(a.tuple_elems, b.tuple_elems)]
        if any(p is None for p in parts):
            return None
        return z3.And(*parts) if parts else z3.BoolVal(True)
    return None


def check_idempotent(
    fn: ParsedFunction,
    mod: ParsedModule,
    spec: ParsedGuarantee,
    stubs: StubRegistry,
    effect_sum: EffectSummary | None = None,
    *,
    timeout_ms: int = 5_000,
    bmc_depth: int = 16,
) -> CheckResult:
    """Prove ``f(f(x)) == f(x)`` via 2-way self-composition in Z3."""
    z3 = require_z3()
    det_err = _require_deterministic(fn, "idempotent", spec.location, effect_sum)
    if det_err is not None:
        return det_err

    # Build renamed SSA CFG copies (stage 3-4 self-composition artifact)
    base_cfg = lower_to_ssa(fn, mod)
    _ = (base_cfg.clone_renamed("_1"), base_cfg.clone_renamed("_2"))

    shared_ctx = EncodeContext(filename=fn.filename, module=mod, stubs=stubs, caller=fn)
    run1 = execute_function_symbolic(
        fn,
        mod,
        stubs,
        mode="inductive",
        bmc_depth=bmc_depth,
        timeout_ms=timeout_ms,
        var_suffix="_1",
        shared_ctx=shared_ctx,
    )
    if run1.hints:
        return _rel_inconclusive(fn, "idempotent", spec.location, run1.hints)
    if len(run1.param_syms) != 1:
        return _rel_inconclusive(
            fn,
            "idempotent",
            spec.location,
            [
                Hint(
                    code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                    message=f"@idempotent expects a unary function f(x) -> T, got {len(run1.param_syms)} parameters.",
                    location=spec.location,
                    suggestion="Group multiple inputs into a single parameter or tuple.",
                )
            ],
        )

    pname = next(iter(run1.param_syms))
    for r1 in run1.returns:
        if r1.val.typ != run1.param_syms[pname].typ:
            return _rel_inconclusive(
                fn,
                "idempotent",
                r1.location,
                [
                    Hint(
                        code=ReasonCode.RETURN_TYPE_MISMATCH,
                        message="@idempotent requires return type to match parameter type.",
                        location=r1.location,
                        suggestion="Ensure `f` has signature `T -> T`.",
                    )
                ],
            )
        run2 = execute_function_symbolic(
            fn,
            mod,
            stubs,
            mode="inductive",
            bmc_depth=bmc_depth,
            timeout_ms=timeout_ms,
            var_suffix="_2",
            initial_params={pname: r1.val},
            shared_ctx=shared_ctx,
        )
        if run2.hints:
            return _rel_inconclusive(fn, "idempotent", spec.location, run2.hints)

        # Ensure f(x) satisfies f's own @requires precondition!
        if fn.get_guarantees(GuaranteeKind.REQUIRES):
            s_pre = make_solver(timeout_ms)
            for ax in shared_ctx.axioms:
                s_pre.add(ax)
            s_pre.add(r1.path_cond, z3.Not(run2.precondition))
            if s_pre.check() == z3.sat:
                m = s_pre.model()
                x_val = extract_symval(m, run1.param_syms[pname])
                fx_val = extract_symval(m, r1.val)
                return CheckResult(
                    function=fn.name,
                    qualname=fn.qualname,
                    guarantee="idempotent",
                    outcome=Outcome.REFUTED,
                    proof_basis=ProofBasis.COUNTEREXAMPLE_SMT,
                    reason_code=ReasonCode.NOT_IDEMPOTENT,
                    message=(
                        f"Refuted @idempotent: f({x_val!r}) = {fx_val!r} violates @requires "
                        "for the second call f(f(x))."
                    ),
                    location=r1.location,
                    counterexample=Counterexample(
                        inputs={pname: x_val},
                        witness_pair={pname: x_val, "f(x)": fx_val},
                    ),
                )

        for r2 in run2.returns:
            eq = _sym_eq(r2.val, r1.val, shared_ctx)
            if eq is None:
                return _rel_inconclusive(
                    fn,
                    "idempotent",
                    spec.location,
                    [
                        Hint(
                            code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                            message="Cannot encode equality for return type in @idempotent.",
                            location=spec.location,
                            suggestion="Use int, float, bool, str, Optional, list, or tuple.",
                        )
                    ],
                )
            solver = make_solver(timeout_ms)
            for ax in shared_ctx.axioms:
                solver.add(ax)
            solver.add(r1.path_cond, r2.path_cond, z3.Not(eq))
            verdict = solver.check()
            if verdict == z3.sat:
                m = solver.model()
                x_val = extract_symval(m, run1.param_syms[pname])
                fx_val = extract_symval(m, r1.val)
                ffx_val = extract_symval(m, r2.val)
                return CheckResult(
                    function=fn.name,
                    qualname=fn.qualname,
                    guarantee="idempotent",
                    outcome=Outcome.REFUTED,
                    proof_basis=ProofBasis.COUNTEREXAMPLE_SMT,
                    reason_code=ReasonCode.NOT_IDEMPOTENT,
                    message=(
                        f"Refuted @idempotent: f(f({x_val!r})) = {ffx_val!r} != "
                        f"f({x_val!r}) = {fx_val!r}."
                    ),
                    location=r1.location,
                    counterexample=Counterexample(
                        inputs={pname: x_val},
                        witness_pair={pname: x_val, "f(x)": fx_val, "f(f(x))": ffx_val},
                    ),
                )
            if verdict == z3.unknown:
                return _rel_timeout(fn, "idempotent", spec.location, solver)

    return CheckResult(
        function=fn.name,
        qualname=fn.qualname,
        guarantee="idempotent",
        outcome=Outcome.VERIFIED,
        proof_basis=ProofBasis.DEDUCTIVE_SMT,
        message=f"Verified @idempotent for `{fn.qualname}` (f(f(x)) == f(x)).",
        location=spec.location,
    )


def check_monotonic(
    fn: ParsedFunction,
    mod: ParsedModule,
    spec: ParsedGuarantee,
    stubs: StubRegistry,
    effect_sum: EffectSummary | None = None,
    *,
    anti: bool = False,
    timeout_ms: int = 5_000,
    bmc_depth: int = 16,
) -> CheckResult:
    """Prove ``x <= y => f(x) <= f(y)`` (or ``>=`` when ``anti=True``)."""
    z3 = require_z3()
    gname = "anti_monotonic" if anti else "monotonic"
    rc = ReasonCode.NOT_ANTI_MONOTONIC if anti else ReasonCode.NOT_MONOTONIC
    det_err = _require_deterministic(fn, gname, spec.location, effect_sum)
    if det_err is not None:
        return det_err

    shared_ctx = EncodeContext(filename=fn.filename, module=mod, stubs=stubs, caller=fn)
    run1 = execute_function_symbolic(
        fn, mod, stubs, mode="inductive", bmc_depth=bmc_depth, timeout_ms=timeout_ms, var_suffix="_1", shared_ctx=shared_ctx
    )
    run2 = execute_function_symbolic(
        fn, mod, stubs, mode="inductive", bmc_depth=bmc_depth, timeout_ms=timeout_ms, var_suffix="_2", shared_ctx=shared_ctx
    )
    if run1.hints or run2.hints:
        return _rel_inconclusive(fn, gname, spec.location, run1.hints or run2.hints)
    if not run1.param_syms:
        return CheckResult(
            function=fn.name,
            qualname=fn.qualname,
            guarantee=gname,
            outcome=Outcome.VERIFIED,
            proof_basis=ProofBasis.DEDUCTIVE_SMT,
            message=f"Verified @{gname} for constant 0-ary `{fn.qualname}`.",
            location=spec.location,
        )

    order_clauses = []
    for pname in run1.param_syms:
        le = _sym_le(run1.param_syms[pname], run2.param_syms[pname])
        if le is None:
            return _rel_inconclusive(
                fn,
                gname,
                spec.location,
                [
                    Hint(
                        code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                        message=f"Parameter `{pname}` type does not have a supported SMT ordering.",
                        location=spec.location,
                        suggestion=f"Use `int`, `float`, `bool`, or fixed tuples for `@{gname}`.",
                    )
                ],
            )
        order_clauses.append(le)
    in_le = z3.And(*order_clauses)

    for r1 in run1.returns:
        for r2 in run2.returns:
            out_cmp = _sym_le(r2.val, r1.val) if anti else _sym_le(r1.val, r2.val)
            if out_cmp is None:
                return _rel_inconclusive(
                    fn,
                    gname,
                    spec.location,
                    [
                        Hint(
                            code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                            message=f"Return type is not ordered for `@{gname}`.",
                            location=r1.location,
                            suggestion="Return `int`, `float`, `bool`, or fixed numeric tuples.",
                        )
                    ],
                )
            solver = make_solver(timeout_ms)
            for ax in shared_ctx.axioms:
                solver.add(ax)
            solver.add(r1.path_cond, r2.path_cond, in_le, z3.Not(out_cmp))
            verdict = solver.check()
            if verdict == z3.sat:
                m = solver.model()
                in1 = {f"{k}_1": extract_symval(m, v) for k, v in run1.param_syms.items()}
                in2 = {f"{k}_2": extract_symval(m, v) for k, v in run2.param_syms.items()}
                y1 = extract_symval(m, r1.val)
                y2 = extract_symval(m, r2.val)
                witness = {**in1, **in2, "f_1": y1, "f_2": y2}
                sym = ">=" if anti else "<="
                return CheckResult(
                    function=fn.name,
                    qualname=fn.qualname,
                    guarantee=gname,
                    outcome=Outcome.REFUTED,
                    proof_basis=ProofBasis.COUNTEREXAMPLE_SMT,
                    reason_code=rc,
                    message=(
                        f"Refuted @{gname}: {in1} <= {in2} but f_1={y1!r} does not satisfy "
                        f"f_1 {sym} f_2 ({y2!r})."
                    ),
                    location=r1.location,
                    counterexample=Counterexample(witness_pair=witness),
                )
            if verdict == z3.unknown:
                return _rel_timeout(fn, gname, spec.location, solver)

    return CheckResult(
        function=fn.name,
        qualname=fn.qualname,
        guarantee=gname,
        outcome=Outcome.VERIFIED,
        proof_basis=ProofBasis.DEDUCTIVE_SMT,
        message=f"Verified @{gname} for `{fn.qualname}`.",
        location=spec.location,
    )


def check_roundtrip(
    fn: ParsedFunction,
    mod: ParsedModule,
    spec: ParsedGuarantee,
    callgraph: CallGraph,
    stubs: StubRegistry,
    effect_sum: EffectSummary | None = None,
    *,
    timeout_ms: int = 5_000,
    bmc_depth: int = 16,
) -> CheckResult:
    """Prove ``inverse_fn(f(x)) == x`` across all valid inputs."""
    z3 = require_z3()
    det_err = _require_deterministic(fn, "roundtrip", spec.location, effect_sum)
    if det_err is not None:
        return det_err
    assert mod.scope is not None

    if spec.inverse_fn_ast is None:
        return _rel_inconclusive(
            fn,
            "roundtrip",
            spec.location,
            [
                Hint(
                    code=ReasonCode.INVERSE_UNRESOLVED,
                    message="Missing inverse function in @roundtrip.",
                    location=spec.location,
                    suggestion="Pass an inverse function name, e.g. `@roundtrip(decode)`.",
                )
            ],
        )

    parent_id = mod.scope.get_scope(fn.node).parent_id or mod.scope.module_scope_id
    inv_ref = mod.scope.resolve_call(spec.inverse_fn_ast, parent_id)
    inv_pair: tuple[ParsedFunction, ParsedModule] | None = None
    if inv_ref.local_func_node_id is not None:
        lf = mod.functions_by_id.get(inv_ref.local_func_node_id)
        if lf is not None:
            inv_pair = (lf, mod)
    elif inv_ref.canonical is not None and inv_ref.canonical in callgraph.functions:
        inv_pair = callgraph.functions[inv_ref.canonical]

    if inv_pair is None:
        label = ast.unparse(spec.inverse_fn_ast)
        return _rel_inconclusive(
            fn,
            "roundtrip",
            spec.location,
            [
                Hint(
                    code=ReasonCode.INVERSE_UNRESOLVED,
                    message=f"Could not resolve inverse function `{label}` in analyzed modules.",
                    location=spec.location,
                    suggestion=f"Include the file defining `{label}` in the analysis command.",
                )
            ],
        )

    inv_fn, inv_mod = inv_pair
    shared_ctx = EncodeContext(filename=fn.filename, module=mod, stubs=stubs, caller=fn)
    run_f = execute_function_symbolic(
        fn, mod, stubs, mode="inductive", bmc_depth=bmc_depth, timeout_ms=timeout_ms, var_suffix="_1", shared_ctx=shared_ctx
    )
    if run_f.hints:
        return _rel_inconclusive(fn, "roundtrip", spec.location, run_f.hints)

    inv_params = [
        p for p in inv_fn.param_names() if not (inv_fn.is_method and p in ("self", "cls"))
    ]
    if len(run_f.param_syms) != 1 or len(inv_params) != 1:
        return _rel_inconclusive(
            fn,
            "roundtrip",
            spec.location,
            [
                Hint(
                    code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                    message="@roundtrip currently supports unary `f(x)` and unary `inverse_fn(y)`.",
                    location=spec.location,
                    suggestion="Pack multiple fields into a fixed-length tuple.",
                )
            ],
        )

    in_name = next(iter(run_f.param_syms))
    inv_pname = inv_params[0]
    in_sv = run_f.param_syms[in_name]

    for rf in run_f.returns:
        inv_ctx = EncodeContext(
            filename=inv_fn.filename,
            module=inv_mod,
            stubs=stubs,
            caller=inv_fn,
            counter=shared_ctx.counter + 100,
        )
        run_inv = execute_function_symbolic(
            inv_fn,
            inv_mod,
            stubs,
            mode="inductive",
            bmc_depth=bmc_depth,
            timeout_ms=timeout_ms,
            var_suffix="_inv",
            initial_params={inv_pname: rf.val},
            shared_ctx=inv_ctx,
        )
        shared_ctx.counter = inv_ctx.counter
        if run_inv.hints:
            return _rel_inconclusive(fn, "roundtrip", spec.location, run_inv.hints)

        all_axioms = [*shared_ctx.axioms, *inv_ctx.axioms]
        if inv_fn.get_guarantees(GuaranteeKind.REQUIRES):
            sp = make_solver(timeout_ms)
            for ax in all_axioms:
                sp.add(ax)
            sp.add(rf.path_cond, z3.Not(run_inv.precondition))
            if sp.check() == z3.sat:
                m = sp.model()
                xv = extract_symval(m, in_sv)
                yv = extract_symval(m, rf.val)
                return CheckResult(
                    function=fn.name,
                    qualname=fn.qualname,
                    guarantee="roundtrip",
                    outcome=Outcome.REFUTED,
                    proof_basis=ProofBasis.COUNTEREXAMPLE_SMT,
                    reason_code=ReasonCode.ROUNDTRIP_FAILED,
                    message=(
                        f"Refuted @roundtrip({inv_fn.name}): `{fn.name}({xv!r}) = {yv!r}` "
                        f"violates `{inv_fn.name}`'s @requires precondition."
                    ),
                    location=rf.location,
                    counterexample=Counterexample(inputs={in_name: xv}, witness_pair={in_name: xv, "f(x)": yv}),
                )

        for ri in run_inv.returns:
            eq = _sym_eq(ri.val, in_sv, inv_ctx)
            if eq is None:
                return _rel_inconclusive(
                    fn,
                    "roundtrip",
                    spec.location,
                    [
                        Hint(
                            code=ReasonCode.RETURN_TYPE_MISMATCH,
                            message=f"`{inv_fn.name}({fn.name}(x))` return type does not match input `{in_name}`.",
                            location=ri.location,
                            suggestion="Ensure inverse output type equals forward input type.",
                        )
                    ],
                )
            solver = make_solver(timeout_ms)
            for ax in all_axioms:
                solver.add(ax)
            solver.add(rf.path_cond, ri.path_cond, z3.Not(eq))
            verdict = solver.check()
            if verdict == z3.sat:
                m = solver.model()
                xv = extract_symval(m, in_sv)
                yv = extract_symval(m, rf.val)
                zv = extract_symval(m, ri.val)
                return CheckResult(
                    function=fn.name,
                    qualname=fn.qualname,
                    guarantee="roundtrip",
                    outcome=Outcome.REFUTED,
                    proof_basis=ProofBasis.COUNTEREXAMPLE_SMT,
                    reason_code=ReasonCode.ROUNDTRIP_FAILED,
                    message=(
                        f"Refuted @roundtrip({inv_fn.name}): "
                        f"{inv_fn.name}({fn.name}({xv!r})) = {zv!r} != {xv!r} (via {yv!r})."
                    ),
                    location=rf.location,
                    counterexample=Counterexample(
                        inputs={in_name: xv},
                        witness_pair={in_name: xv, "f(x)": yv, f"{inv_fn.name}(f(x))": zv},
                    ),
                )
            if verdict == z3.unknown:
                return _rel_timeout(fn, "roundtrip", spec.location, solver)

    return CheckResult(
        function=fn.name,
        qualname=fn.qualname,
        guarantee="roundtrip",
        outcome=Outcome.VERIFIED,
        proof_basis=ProofBasis.DEDUCTIVE_SMT,
        message=f"Verified @roundtrip({inv_fn.name}) for `{fn.qualname}`.",
        location=spec.location,
    )


def refine_no_leak_smt(
    fn: ParsedFunction,
    mod: ParsedModule,
    spec: ParsedGuarantee,
    stubs: StubRegistry,
    *,
    timeout_ms: int = 5_000,
) -> CheckResult | None:
    """Try Z3 2-way non-interference refinement for return-only candidate leaks."""
    try:
        z3 = require_z3()
    except Exception:
        return None

    shared_ctx = EncodeContext(filename=fn.filename, module=mod, stubs=stubs, caller=fn)
    run1 = execute_function_symbolic(
        fn, mod, stubs, mode="inductive", timeout_ms=timeout_ms, var_suffix="_1", shared_ctx=shared_ctx
    )
    run2 = execute_function_symbolic(
        fn, mod, stubs, mode="inductive", timeout_ms=timeout_ms, var_suffix="_2", shared_ctx=shared_ctx
    )
    if run1.hints or run2.hints or not run1.returns or not run2.returns:
        return None

    secrets = set(spec.secret_args)
    pub_eqs = []
    for pname in run1.param_syms:
        if pname not in secrets:
            eq = _sym_eq(run1.param_syms[pname], run2.param_syms[pname], shared_ctx)
            if eq is None:
                return None
            pub_eqs.append(eq)
    same_pub = z3.And(*pub_eqs) if pub_eqs else z3.BoolVal(True)

    for r1 in run1.returns:
        for r2 in run2.returns:
            out_eq = _sym_eq(r1.val, r2.val, shared_ctx)
            if out_eq is None:
                return None
            solver = make_solver(timeout_ms)
            for ax in shared_ctx.axioms:
                solver.add(ax)
            solver.add(r1.path_cond, r2.path_cond, same_pub, z3.Not(out_eq))
            v = solver.check()
            if v == z3.sat:
                m = solver.model()
                witness: dict[str, Any] = {}
                for pname in run1.param_syms:
                    if pname in secrets:
                        witness[f"{pname}_1"] = extract_symval(m, run1.param_syms[pname])
                        witness[f"{pname}_2"] = extract_symval(m, run2.param_syms[pname])
                    else:
                        witness[pname] = extract_symval(m, run1.param_syms[pname])
                witness["ret_1"] = extract_symval(m, r1.val)
                witness["ret_2"] = extract_symval(m, r2.val)
                return CheckResult(
                    function=fn.name,
                    qualname=fn.qualname,
                    guarantee="no_leak",
                    outcome=Outcome.REFUTED,
                    proof_basis=ProofBasis.COUNTEREXAMPLE_SMT,
                    reason_code=ReasonCode.SECRET_LEAK,
                    message=(
                        f"Refuted @no_leak: distinct secrets yield distinguishable returns "
                        f"({witness['ret_1']!r} vs {witness['ret_2']!r}) on line {r1.location.line}."
                    ),
                    location=r1.location,
                    counterexample=Counterexample(witness_pair=witness),
                )
            if v == z3.unknown:
                return None

    return CheckResult(
        function=fn.name,
        qualname=fn.qualname,
        guarantee="no_leak",
        outcome=Outcome.VERIFIED,
        proof_basis=ProofBasis.DEDUCTIVE_SMT,
        message=(
            f"Verified @no_leak({list(spec.secret_args)!r}) for `{fn.qualname}` "
            "via 2-way semantic non-interference."
        ),
        location=spec.location,
    )


def refine_constant_time_smt(
    fn: ParsedFunction,
    mod: ParsedModule,
    spec: ParsedGuarantee,
    findings: list[Any],
    stubs: StubRegistry,
    *,
    timeout_ms: int = 5_000,
) -> CheckResult | None:
    """Use Z3 2-way self-composition to confirm concrete secret pairs or prove cancellation."""
    try:
        z3 = require_z3()
    except Exception:
        return None
    if not findings or any(f.expr is None for f in findings):
        return None
    # Only safe to refine direct parameter expressions (avoid shadowed reassigned local confusion)
    modified = {
        n.id for n in ast.walk(fn.node) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)
    }
    ctx = EncodeContext(filename=fn.filename, module=mod, stubs=stubs, caller=fn)
    p1: dict[str, SymVal] = {}
    p2: dict[str, SymVal] = {}
    from guarantees.analyzer.ir import parse_type_annotation

    for arg in (*fn.node.args.posonlyargs, *fn.node.args.args, *fn.node.args.kwonlyargs):
        pt = parse_type_annotation(arg.annotation)
        s1 = ctx.fresh_sym(f"{arg.arg}_1", pt)
        s2 = ctx.fresh_sym(f"{arg.arg}_2", pt)
        if s1 is None or s2 is None:
            return None
        p1[arg.arg] = s1
        p2[arg.arg] = s2

    secrets = set(spec.secret_args)
    pub_eqs = []
    for k in p1:
        if k not in secrets:
            eq = _sym_eq(p1[k], p2[k], ctx)
            if eq is None:
                return None
            pub_eqs.append(eq)
    same_pub = z3.And(*pub_eqs) if pub_eqs else z3.BoolVal(True)

    for req in fn.get_guarantees(GuaranteeKind.REQUIRES):
        if req.predicate_ast is None:
            return None
        from guarantees.analyzer.backends.smt_expr import encode_lambda_predicate

        b1 = encode_lambda_predicate(req.predicate_ast, p1, ctx, z3.BoolVal(True))
        b2 = encode_lambda_predicate(req.predicate_ast, p2, ctx, z3.BoolVal(True))
        if b1 is None or b2 is None:
            return None
        ctx.axioms.extend([b1, b2])

    for finding in findings:
        names = {n.id for n in ast.walk(finding.expr) if isinstance(n, ast.Name)}
        if names & modified:
            return None
        e1 = encode_expr(finding.expr, p1, ctx, z3.BoolVal(True), record_checks=False)
        e2 = encode_expr(finding.expr, p2, ctx, z3.BoolVal(True), record_checks=False)
        if e1 is None or e2 is None:
            return None
        if finding.kind == "branch":
            tb1 = truthy_bool(e1)
            tb2 = truthy_bool(e2)
            if tb1 is None or tb2 is None:
                return None
            diff = tb1 != tb2
        else:
            eq = _sym_eq(e1, e2, ctx)
            if eq is None:
                return None
            diff = z3.Not(eq)
        s = make_solver(timeout_ms)
        for ax in ctx.axioms:
            s.add(ax)
        s.add(same_pub, diff)
        v = s.check()
        if v == z3.sat:
            m = s.model()
            witness: dict[str, Any] = {}
            for k in p1:
                if k in secrets:
                    witness[f"{k}_1"] = extract_symval(m, p1[k])
                    witness[f"{k}_2"] = extract_symval(m, p2[k])
                else:
                    witness[k] = extract_symval(m, p1[k])
            return CheckResult(
                function=fn.name,
                qualname=fn.qualname,
                guarantee="constant_time",
                outcome=Outcome.REFUTED,
                proof_basis=ProofBasis.COUNTEREXAMPLE_SMT,
                reason_code=finding.code,
                message=f"Refuted @constant_time: {finding.message} (line {finding.location.line}).",
                location=finding.location,
                counterexample=Counterexample(witness_pair=witness),
            )
        if v == z3.unknown:
            return None

    return CheckResult(
        function=fn.name,
        qualname=fn.qualname,
        guarantee="constant_time",
        outcome=Outcome.VERIFIED,
        proof_basis=ProofBasis.DEDUCTIVE_SMT,
        message=(
            f"Verified @constant_time({list(spec.secret_args)!r}) for `{fn.qualname}` "
            "via 2-way branch/index equivalence."
        ),
        location=spec.location,
    )


def _rel_inconclusive(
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


def _rel_timeout(fn: ParsedFunction, gname: str, loc: SourceLocation, solver: Any) -> CheckResult:
    raw = str(solver.reason_unknown())
    is_to = "timeout" in raw.lower()
    code = ReasonCode.SOLVER_TIMEOUT if is_to else ReasonCode.SOLVER_UNKNOWN
    return CheckResult(
        function=fn.name,
        qualname=fn.qualname,
        guarantee=gname,
        outcome=Outcome.INCONCLUSIVE,
        proof_basis=ProofBasis.SOLVER_TIMEOUT if is_to else ProofBasis.SOLVER_UNKNOWN,
        reason_code=code,
        message=f"Cannot verify @{gname}: Z3 returned {raw}.",
        location=loc,
        hints=(
            Hint(
                code=code,
                message=f"Z3 returned {raw}.",
                location=loc,
                suggestion="Increase `--timeout-ms` or simplify non-linear operations.",
            ),
        ),
    )
