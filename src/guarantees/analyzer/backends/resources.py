"""Termination, asymptotic time complexity, and peak memory verifiers."""

from __future__ import annotations

import ast
from dataclasses import dataclass
from typing import Any

from guarantees.analyzer.backends.smt_expr import (
    EncodeContext,
    SymVal,
    encode_expr,
    encode_lambda_predicate,
    extract_inputs,
    extract_symval,
    make_solver,
    require_z3,
    truthy_bool,
)
from guarantees.analyzer.backends.smt_single import _PathState, _SymRunner
from guarantees.analyzer.callgraph import CallGraph
from guarantees.analyzer.cost_model import (
    DEFAULT_MEMORY_MODEL,
    MemoryModel,
    lookup_primitive_cost,
)
from guarantees.analyzer.ir import (
    INT_T,
    DictType,
    IntType,
    ListType,
    SetType,
    StrType,
    TupleType,
    parse_type_annotation,
)
from guarantees.analyzer.lowering import collect_modified_vars
from guarantees.analyzer.parser import AnnotationComment, ParsedFunction, ParsedGuarantee, ParsedModule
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
from guarantees.complexity import BigO, O, Term
from guarantees.specs import GuaranteeKind
from fractions import Fraction

_GROWTH_METHODS = frozenset({"append", "extend", "insert", "add", "update", "setdefault"})
_ANY_MUT_METHODS = _GROWTH_METHODS | frozenset({"pop", "remove", "clear"})


# ---------------------------------------------------------------------------
# @terminates
# ---------------------------------------------------------------------------


def check_terminates(
    fn: ParsedFunction,
    mod: ParsedModule,
    spec: ParsedGuarantee,
    callgraph: CallGraph,
    stubs: StubRegistry,
    *,
    timeout_ms: int = 5_000,
    bmc_depth: int = 16,
) -> CheckResult:
    """Prove all loops and recursive call cycles in ``fn`` halt."""
    z3 = require_z3()
    assert mod.scope is not None
    hints: list[Hint] = []

    # 1. Setup base symbolic parameters & @requires precondition
    ctx = EncodeContext(filename=fn.filename, module=mod, stubs=stubs, caller=fn)
    param_syms, pre, setup_hints = _build_param_pre(fn, ctx)
    hints.extend(setup_hints)

    # 2. Check every `while` loop
    for node in _iter_body_nodes(fn.node.body):
        if isinstance(node, ast.While):
            res = _verify_while_termination(
                fn=fn,
                mod=mod,
                loop=node,
                param_syms=param_syms,
                pre=pre,
                stubs=stubs,
                timeout_ms=timeout_ms,
                bmc_depth=bmc_depth,
                hints=hints,
            )
            if res is not None:
                return res

        elif isinstance(node, (ast.For, ast.AsyncFor)):
            res = _verify_for_termination(fn, mod, node, hints)
            if res is not None:
                return res

    # 3. Check direct & mutual recursion via callgraph SCC
    key = fn.canonical_name
    if callgraph.is_recursive(key):
        scc = callgraph.scc_of(key)
        res = _verify_recursion_termination(
            fn=fn,
            mod=mod,
            scc=scc,
            callgraph=callgraph,
            stubs=stubs,
            timeout_ms=timeout_ms,
            hints=hints,
        )
        if res is not None:
            return res

    # 4. Check non-recursive callees declare/infer termination
    for site in callgraph.call_sites(key):
        if site.callee_key is None or site.callee_key in callgraph.scc_of(key):
            continue
        if site.callee_key in callgraph.functions:
            callee_fn, callee_mod = callgraph.functions[site.callee_key]
            if callee_fn.get_guarantees(GuaranteeKind.TERMINATES):
                continue
            if callee_fn.is_private and callee_mod.filename == fn.filename:
                sub = check_terminates(
                    callee_fn,
                    callee_mod,
                    ParsedGuarantee(kind=GuaranteeKind.TERMINATES, location=site.location, node=site.call_node),
                    callgraph,
                    stubs,
                    timeout_ms=timeout_ms,
                    bmc_depth=bmc_depth,
                )
                if sub.outcome is Outcome.REFUTED:
                    return CheckResult(
                        function=fn.name,
                        qualname=fn.qualname,
                        guarantee="terminates",
                        outcome=Outcome.REFUTED,
                        proof_basis=sub.proof_basis,
                        reason_code=sub.reason_code,
                        message=f"Refuted @terminates: calls non-terminating helper `{callee_fn.qualname}` at line {site.location.line}.",
                        location=site.location,
                        counterexample=sub.counterexample,
                    )
                if sub.outcome is Outcome.INCONCLUSIVE:
                    hints.extend(sub.hints)
                continue
            hints.append(
                Hint(
                    code=ReasonCode.MISSING_CALLEE_SPEC,
                    message=f"Callee `{callee_fn.qualname}` lacks `@terminates` annotation.",
                    location=site.location,
                    suggestion=f"Annotate `{callee_fn.qualname}` with `@terminates`.",
                )
            )
            continue
        stub = stubs.lookup(site.callee_key)
        if stub is not None and stub.has(GuaranteeKind.TERMINATES):
            continue
        if site.resolved.kind == "builtin":
            from guarantees.analyzer.exceptions_hierarchy import BUILTIN_EXCEPTION_NAMES, normalize_exc_name

            if site.callee_key and normalize_exc_name(site.callee_key) in BUILTIN_EXCEPTION_NAMES:
                continue
        if stub is not None:
            hints.append(
                Hint(
                    code=ReasonCode.MISSING_CALLEE_SPEC,
                    message=f"Stub `{stub.canonical_name}` does not assert `@terminates`.",
                    location=site.location,
                    suggestion=f"Add `@terminates` to `{stub.canonical_name}` in its `.guarantees.pyi` stub if guaranteed to halt.",
                )
            )

    if hints:
        first = hints[0]
        return CheckResult(
            function=fn.name,
            qualname=fn.qualname,
            guarantee="terminates",
            outcome=Outcome.INCONCLUSIVE,
            proof_basis=ProofBasis.UNPROVEN_SUBSET,
            reason_code=first.code,
            message=f"Cannot verify @terminates: {first.message}",
            location=first.location,
            hints=tuple(hints),
        )

    del z3
    return CheckResult(
        function=fn.name,
        qualname=fn.qualname,
        guarantee="terminates",
        outcome=Outcome.VERIFIED,
        proof_basis=ProofBasis.DEDUCTIVE_SMT,
        message=f"Verified @terminates for `{fn.qualname}`.",
        location=spec.location,
    )


def _verify_while_termination(
    *,
    fn: ParsedFunction,
    mod: ParsedModule,
    loop: ast.While,
    param_syms: dict[str, SymVal],
    pre: Any,
    stubs: StubRegistry,
    timeout_ms: int,
    bmc_depth: int,
    hints: list[Hint],
) -> CheckResult | None:
    z3 = require_z3()
    loc = SourceLocation.from_node(fn.filename, loop)

    if _is_unconditional_while_true(loop):
        return CheckResult(
            function=fn.name,
            qualname=fn.qualname,
            guarantee="terminates",
            outcome=Outcome.REFUTED,
            proof_basis=ProofBasis.COUNTEREXAMPLE_STATIC,
            reason_code=ReasonCode.NON_TERMINATING,
            message=f"Refuted @terminates: unconditional infinite `while True` loop on line {loc.line}.",
            location=loc,
            counterexample=Counterexample(branch_path=(fn.qualname, f"while True@L{loc.line}")),
        )

    anns = fn.loop_annotations.get(id(loop))
    if anns is None or not anns.decreases:
        # Still detect obvious self-evident infinite loop where test vars are never modified!
        test_vars = _load_names(loop.test)
        mod_vars = collect_modified_vars(loop.body)
        if test_vars and not (test_vars & mod_vars) and not _has_loop_exit(loop.body):
            ctx_t = EncodeContext(filename=fn.filename, module=mod, stubs=stubs, caller=fn)
            ps, pr, _ = _build_param_pre(fn, ctx_t)
            if ps:
                tsv = encode_expr(loop.test, ps, ctx_t, pr, record_checks=False)
                if tsv is not None and (tb := truthy_bool(tsv)) is not None:
                    s = make_solver(timeout_ms)
                    for ax in ctx_t.axioms:
                        s.add(ax)
                    s.add(pr, tb)
                    if s.check() == z3.sat:
                        inputs = extract_inputs(s.model(), ps)
                        return CheckResult(
                            function=fn.name,
                            qualname=fn.qualname,
                            guarantee="terminates",
                            outcome=Outcome.REFUTED,
                            proof_basis=ProofBasis.COUNTEREXAMPLE_SMT,
                            reason_code=ReasonCode.NON_TERMINATING,
                            message=(
                                f"Refuted @terminates: `while` condition on line {loc.line} "
                                f"is never modified by the loop body (e.g. {_fmt(inputs)})."
                            ),
                            location=loc,
                            counterexample=Counterexample(inputs=inputs),
                        )
        hints.append(
            Hint(
                code=ReasonCode.MISSING_DECREASES,
                message=f"`while` loop at line {loc.line} lacks a `# decreases: <expr>` ranking annotation.",
                location=loc,
                suggestion="Add `# decreases: <non_negative_int_expr>` immediately inside or above the `while` header.",
            )
        )
        return None

    rank_c = anns.decreases[0]
    ctx = EncodeContext(filename=fn.filename, module=mod, stubs=stubs, caller=fn)
    ps, pr, _ = _build_param_pre(fn, ctx)
    if not ps and fn.param_names():
        return None

    # Execute statements preceding the loop (if top-level) to capture variable types & local setup!
    entry_env = _infer_loop_entry_env(fn, mod, loop, ps, pr, ctx, stubs, timeout_ms, bmc_depth)
    mod_vars = collect_modified_vars(loop.body)
    havoc_env = dict(entry_env)
    for vname in sorted(mod_vars):
        if vname in entry_env:
            fr = ctx.fresh_sym(ctx.fresh_name(f"rk_{vname}"), entry_env[vname].typ)
            if fr is not None:
                havoc_env[vname] = fr
        else:
            # Local introduced inside/before loop defaulting to int if in rank
            havoc_env[vname] = SymVal(INT_T, z3.Int(ctx.fresh_name(f"rk_{vname}")))

    inv_clauses: list[Any] = []
    if anns.invariants:
        inv_err = _verify_while_invariants_sound(
            fn=fn,
            mod=mod,
            loop=loop,
            invariants=anns.invariants,
            entry_env=entry_env,
            havoc_env=havoc_env,
            pre=pr,
            ctx=ctx,
            stubs=stubs,
            timeout_ms=timeout_ms,
            bmc_depth=bmc_depth,
        )
        if inv_err is not None:
            hints.append(inv_err)
            return None
        for ic in anns.invariants:
            isv = encode_expr(ic.expr, havoc_env, ctx, pr, record_checks=False)
            if isv is None or (ib := truthy_bool(isv)) is None:
                hints.append(
                    Hint(
                        code=ReasonCode.INVALID_INVARIANT,
                        message=f"Could not encode `# invariant: {ic.raw_expr}` on line {ic.location.line}.",
                        location=ic.location,
                        suggestion="Write a boolean expression over typed local variables.",
                    )
                )
                return None
            inv_clauses.append(ib)
    inv_k = z3.And(*inv_clauses) if inv_clauses else z3.BoolVal(True)

    tsv = encode_expr(loop.test, havoc_env, ctx, z3.And(pr, inv_k), record_checks=False)
    if tsv is None or (cond_k := truthy_bool(tsv)) is None:
        hints.append(
            Hint(
                code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                message=f"Could not encode `while` condition on line {loc.line}.",
                location=loc,
                suggestion="Use integer/comparison loop conditions.",
            )
        )
        return None

    rk_sv = encode_expr(rank_c.expr, havoc_env, ctx, z3.And(pr, inv_k, cond_k), record_checks=False)
    if rk_sv is None or not isinstance(rk_sv.typ, IntType):
        hints.append(
            Hint(
                code=ReasonCode.INVALID_ANNOTATION_COMMENT,
                message=f"Ranking expression `# decreases: {rank_c.raw_expr}` must evaluate to an `int`.",
                location=rank_c.location,
                suggestion="Supply a non-negative integer expression, e.g. `# decreases: high - low`.",
            )
        )
        return None

    # Check 1: Non-negativity (pr AND inv_k AND cond_k => rank >= 0)
    s_neg = make_solver(timeout_ms)
    for ax in ctx.axioms:
        s_neg.add(ax)
    s_neg.add(pr, inv_k, cond_k, rk_sv.val < 0)
    vn = s_neg.check()
    if vn == z3.sat:
        m = s_neg.model()
        rv = m.eval(rk_sv.val, model_completion=True)
        hints.append(
            Hint(
                code=ReasonCode.NEGATIVE_RANK,
                message=(
                    f"Ranking expression `{rank_c.raw_expr}` on line {rank_c.location.line} "
                    f"can be negative ({rv}) while loop condition holds."
                ),
                location=rank_c.location,
                suggestion="Add an `# invariant:` bounding the rank >= 0 or shift the expression upward.",
            )
        )
        return None
    if vn == z3.unknown:
        hints.append(
            Hint(
                code=ReasonCode.SOLVER_UNKNOWN,
                message=f"Z3 could not prove `{rank_c.raw_expr} >= 0`.",
                location=rank_c.location,
                suggestion="Simplify the ranking expression or increase `--timeout-ms`.",
            )
        )
        return None

    # Check 2: Strict decrease on EVERY back-edge (normal fall-through and continue)
    body_runner = _SymRunner(
        fn=fn,
        mod=mod,
        stubs=stubs,
        ctx=ctx,
        global_pre=pr,
        mode="inductive",
        bmc_depth=bmc_depth,
        timeout_ms=timeout_ms,
        hints=[],
    )
    b_in = _PathState(
        path_cond=z3.And(pr, inv_k, cond_k),
        env=dict(havoc_env),
        branch_path=(fn.qualname, f"while@L{loc.line}"),
    )
    b_out = body_runner.exec_stmts(loop.body, [b_in])
    if body_runner.hints:
        hints.extend(body_runner.hints)
        return None

    for bs in b_out:
        if bs.status not in ("normal", "continue"):
            continue
        rn_sv = encode_expr(rank_c.expr, bs.env, ctx, bs.path_cond, record_checks=False)
        if rn_sv is None or not isinstance(rn_sv.typ, IntType):
            hints.append(
                Hint(
                    code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                    message=f"Could not encode updated rank `{rank_c.raw_expr}` on back-edge.",
                    location=rank_c.location,
                    suggestion="Keep ranking variables strictly typed `int` inside the loop.",
                )
            )
            return None
        s_dec = make_solver(timeout_ms)
        for ax in ctx.axioms:
            s_dec.add(ax)
        s_dec.add(bs.path_cond, rn_sv.val >= rk_sv.val)
        vd = s_dec.check()
        if vd == z3.sat:
            # Distinguish definite concrete refutation (rank never decreases on ANY reachable step
            # from concrete entry state) vs weak invariant!
            is_concrete = _is_non_decreasing_on_entry(
                fn, mod, loop, rank_c, entry_env, ps, pr, ctx, stubs, timeout_ms
            )
            if is_concrete is not None:
                return CheckResult(
                    function=fn.name,
                    qualname=fn.qualname,
                    guarantee="terminates",
                    outcome=Outcome.REFUTED,
                    proof_basis=ProofBasis.COUNTEREXAMPLE_SMT,
                    reason_code=ReasonCode.NON_DECREASING_RANK,
                    message=(
                        f"Refuted @terminates: ranking expression `{rank_c.raw_expr}` fails to "
                        f"decrease on line {loc.line} when {_fmt(is_concrete)}."
                    ),
                    location=loc,
                    counterexample=Counterexample(inputs=is_concrete),
                )
            hints.append(
                Hint(
                    code=ReasonCode.NON_DECREASING_RANK,
                    message=(
                        f"Ranking expression `{rank_c.raw_expr}` could not be proved to strictly "
                        f"decrease on every back-edge of line {loc.line}."
                    ),
                    location=rank_c.location,
                    suggestion="Verify the loop strictly progresses on every branch, or strengthen `# invariant:`.",
                )
            )
            return None
        if vd == z3.unknown:
            hints.append(
                Hint(
                    code=ReasonCode.SOLVER_UNKNOWN,
                    message=f"Z3 could not verify strict decrease of `{rank_c.raw_expr}`.",
                    location=rank_c.location,
                    suggestion="Simplify non-linear rank updates or increase `--timeout-ms`.",
                )
            )
            return None

    return None


def _is_non_decreasing_on_entry(
    fn: ParsedFunction,
    mod: ParsedModule,
    loop: ast.While,
    rank_c: AnnotationComment,
    entry_env: dict[str, SymVal],
    param_syms: dict[str, SymVal],
    pre: Any,
    base_ctx: EncodeContext,
    stubs: StubRegistry,
    timeout_ms: int,
) -> dict[str, Any] | None:
    """Return a concrete input where the VERY FIRST iteration fails to decrease ``rank_c``."""
    z3 = require_z3()
    tsv = encode_expr(loop.test, entry_env, base_ctx, pre, record_checks=False)
    r0 = encode_expr(rank_c.expr, entry_env, base_ctx, pre, record_checks=False)
    if tsv is None or r0 is None or (tb := truthy_bool(tsv)) is None:
        return None
    runner = _SymRunner(
        fn=fn,
        mod=mod,
        stubs=stubs,
        ctx=base_ctx,
        global_pre=pre,
        mode="bmc",
        bmc_depth=2,
        timeout_ms=timeout_ms,
        hints=[],
    )
    out = runner.exec_stmts(loop.body, [_PathState(z3.And(pre, tb), dict(entry_env))])
    for bs in out:
        if bs.status not in ("normal", "continue"):
            continue
        r1 = encode_expr(rank_c.expr, bs.env, base_ctx, bs.path_cond, record_checks=False)
        if r1 is None:
            continue
        # Confirm rank actually fails to decrease AND loop condition stays True!
        t1 = encode_expr(loop.test, bs.env, base_ctx, bs.path_cond, record_checks=False)
        t1_b = truthy_bool(t1) if t1 is not None else z3.BoolVal(True)
        s = make_solver(timeout_ms)
        for ax in base_ctx.axioms:
            s.add(ax)
        s.add(bs.path_cond, r1.val >= r0.val, t1_b)
        if s.check() == z3.sat:
            return extract_inputs(s.model(), param_syms)
    return None


def _verify_for_termination(
    fn: ParsedFunction,
    mod: ParsedModule,
    loop: ast.For | ast.AsyncFor,
    hints: list[Hint],
) -> CheckResult | None:
    loc = SourceLocation.from_node(fn.filename, loop)
    if isinstance(loop, ast.AsyncFor):
        hints.append(
            Hint(
                code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                message=f"`async for` loop on line {loc.line} iterates an asynchronous stream with unknown length.",
                location=loc,
                suggestion="Bound iteration count explicitly or annotate stream finiteness.",
            )
        )
        return None

    it = loop.iter
    if isinstance(it, ast.Call) and isinstance(it.func, ast.Name) and it.func.id in (
        "range",
        "enumerate",
        "zip",
        "reversed",
        "sorted",
        "tuple",
        "list",
    ):
        # Check wrapped iterable isn't mutated in loop body
        targets = [a for a in it.args if isinstance(a, ast.Name)] if it.func.id != "range" else []
        for t in targets:
            mut = _find_iterable_mutation(t.id, fn.node.body, loop.body)
            if mut is not None:
                is_uncond_grow, mloc, desc = mut
                if is_uncond_grow:
                    return CheckResult(
                        function=fn.name,
                        qualname=fn.qualname,
                        guarantee="terminates",
                        outcome=Outcome.REFUTED,
                        proof_basis=ProofBasis.COUNTEREXAMPLE_STATIC,
                        reason_code=ReasonCode.MUTATED_ITERABLE,
                        message=f"Refuted @terminates: loop grows iterated container `{t.id}` via {desc} on line {mloc.line}.",
                        location=mloc,
                    )
                hints.append(
                    Hint(
                        code=ReasonCode.MUTATED_ITERABLE,
                        message=f"Iterated container `{t.id}` (or an alias) is mutated via {desc} on line {mloc.line}.",
                        location=mloc,
                        suggestion=f"Iterate over a snapshot `list({t.id})` instead of mutating during iteration.",
                    )
                )
        return None

    if isinstance(it, (ast.List, ast.Tuple, ast.Set, ast.Dict, ast.Constant)):
        return None

    if isinstance(it, ast.Name):
        assert mod.scope is not None
        fn_sc = mod.scope.get_scope(fn.node)
        raw_t = (fn_sc.param_types.get(it.id) or fn_sc.var_types.get(it.id) or "").split(".")[-1]
        if raw_t in ("list", "tuple", "dict", "set", "frozenset", "str", "bytes", "Sequence", "Mapping"):
            mut = _find_iterable_mutation(it.id, fn.node.body, loop.body)
            if mut is not None:
                is_uncond_grow, mloc, desc = mut
                if is_uncond_grow and raw_t == "list":
                    return CheckResult(
                        function=fn.name,
                        qualname=fn.qualname,
                        guarantee="terminates",
                        outcome=Outcome.REFUTED,
                        proof_basis=ProofBasis.COUNTEREXAMPLE_STATIC,
                        reason_code=ReasonCode.MUTATED_ITERABLE,
                        message=(
                            f"Refuted @terminates: `for` loop unconditionally appends to iterated "
                            f"list `{it.id}` via {desc} on line {mloc.line}."
                        ),
                        location=mloc,
                        counterexample=Counterexample(branch_path=(fn.qualname, f"grow {it.id}@L{mloc.line}")),
                    )
                hints.append(
                    Hint(
                        code=ReasonCode.MUTATED_ITERABLE,
                        message=f"Iterated container `{it.id}` (or an alias) is mutated via {desc} on line {mloc.line}.",
                        location=mloc,
                        suggestion=f"Iterate over a copy `list({it.id})` before mutating.",
                    )
                )
            return None

    hints.append(
        Hint(
            code=ReasonCode.UNSUPPORTED_CONSTRUCT,
            message=f"Cannot prove iterable `{ast.unparse(it)}` on line {loc.line} is finite.",
            location=loc,
            suggestion="Iterate over `range(...)` or a parameter annotated as `list[T]`/`tuple[T, ...]`/`dict`/`set`/`str`.",
        )
    )
    return None


def _find_iterable_mutation(
    iter_name: str, fn_body: list[ast.stmt], loop_body: list[ast.stmt]
) -> tuple[bool, SourceLocation, str] | None:
    aliases: set[str] = {iter_name}
    for _ in range(4):
        for node in _iter_body_nodes(fn_body):
            if isinstance(node, ast.Assign) and isinstance(node.value, ast.Name) and node.value.id in aliases:
                for tgt in node.targets:
                    if isinstance(tgt, ast.Name):
                        aliases.add(tgt.id)

    # Check unconditional top-level list growth inside loop_body first
    for stmt in loop_body:
        if (
            isinstance(stmt, ast.Expr)
            and isinstance(stmt.value, ast.Call)
            and isinstance(stmt.value.func, ast.Attribute)
            and isinstance(stmt.value.func.value, ast.Name)
            and stmt.value.func.value.id in aliases
            and stmt.value.func.attr in ("append", "insert")
        ):
            return (True, SourceLocation(file="", line=stmt.lineno, col=stmt.col_offset), f"`{ast.unparse(stmt.value)}`")

    for node in _iter_body_nodes(loop_body):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id in aliases
            and node.func.attr in _ANY_MUT_METHODS
        ):
            return (False, SourceLocation(file="", line=node.lineno, col=node.col_offset), f"`{ast.unparse(node)}`")
        if (
            isinstance(node, ast.AugAssign)
            and isinstance(node.target, ast.Name)
            and node.target.id in aliases
        ):
            return (False, SourceLocation(file="", line=node.lineno, col=node.col_offset), f"`{ast.unparse(node)}`")
    return None


def _verify_recursion_termination(
    *,
    fn: ParsedFunction,
    mod: ParsedModule,
    scc: tuple[str, ...],
    callgraph: CallGraph,
    stubs: StubRegistry,
    timeout_ms: int,
    hints: list[Hint],
) -> CheckResult | None:
    z3 = require_z3()
    scc_set = set(scc)

    if not fn.fn_decreases:
        # Detect trivial unconditional direct self-recursion `def f(x): return f(...)`
        if _has_unconditional_call_to(fn.node.body, fn.name, mod, id(fn.node)):
            return CheckResult(
                function=fn.name,
                qualname=fn.qualname,
                guarantee="terminates",
                outcome=Outcome.REFUTED,
                proof_basis=ProofBasis.COUNTEREXAMPLE_STATIC,
                reason_code=ReasonCode.NON_TERMINATING,
                message=f"Refuted @terminates: `{fn.qualname}` unconditionally recurses on itself without a base case.",
                location=fn.location,
                counterexample=Counterexample(branch_path=(fn.qualname, fn.qualname)),
            )
        hints.append(
            Hint(
                code=ReasonCode.MISSING_DECREASES,
                message=f"Recursive function `{fn.qualname}` lacks a `# decreases: <expr>` annotation.",
                location=fn.location,
                suggestion=f"Add `# decreases: <non_negative_int_expr>` at the top of `{fn.name}`'s body.",
            )
        )
        return None

    for member_key in scc:
        m_fn, m_mod = callgraph.functions[member_key]
        if not m_fn.fn_decreases:
            hints.append(
                Hint(
                    code=ReasonCode.MISSING_DECREASES,
                    message=f"Mutually recursive function `{m_fn.qualname}` lacks a `# decreases: <expr>` annotation.",
                    location=m_fn.location,
                    suggestion=f"Add `# decreases: <int_expr>` to `{m_fn.qualname}`.",
                )
            )
            return None

        ctx = EncodeContext(filename=m_fn.filename, module=m_mod, stubs=stubs, caller=m_fn)
        ps, pr, sh = _build_param_pre(m_fn, ctx)
        if sh:
            hints.extend(sh)
            return None

        rank_caller_c = m_fn.fn_decreases[0]
        r_caller_sv = encode_expr(rank_caller_c.expr, ps, ctx, pr, record_checks=False)
        if r_caller_sv is None or not isinstance(r_caller_sv.typ, IntType):
            hints.append(
                Hint(
                    code=ReasonCode.INVALID_ANNOTATION_COMMENT,
                    message=f"Recursive `# decreases: {rank_caller_c.raw_expr}` must be an `int`.",
                    location=rank_caller_c.location,
                    suggestion="Use a non-negative integer expression over the parameters.",
                )
            )
            return None

        rec_calls = _collect_guarded_recursive_calls(m_fn, m_mod, scc_set, ps, pr, ctx)
        if not rec_calls:
            hints.append(
                Hint(
                    code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                    message=f"Could not trace recursive call guards in `{m_fn.qualname}`.",
                    location=m_fn.location,
                    suggestion="Guard recursive calls with direct `if` base cases.",
                )
            )
            return None

        for callee_key, call_node, call_pc, call_env in rec_calls:
            callee_fn, _ = callgraph.functions[callee_key]
            rank_callee_c = callee_fn.fn_decreases[0]
            arg_svs = [
                encode_expr(a, call_env, ctx, call_pc, record_checks=False) for a in call_node.args
            ]
            if any(a is None for a in arg_svs):
                hints.append(
                    Hint(
                        code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                        message=f"Could not encode recursive call argument `{ast.unparse(call_node)}`.",
                        location=SourceLocation.from_node(m_fn.filename, call_node),
                        suggestion="Pass integer/scalar expressions in recursive calls.",
                    )
                )
                return None
            cparams = callee_fn.param_names()
            if callee_fn.is_method and cparams and cparams[0] in ("self", "cls"):
                cparams = cparams[1:]
            bound = {cparams[i]: arg_svs[i] for i in range(min(len(cparams), len(arg_svs))) if arg_svs[i] is not None}
            r_callee_sv = encode_expr(rank_callee_c.expr, bound, ctx, call_pc, record_checks=False)
            if r_callee_sv is None or not isinstance(r_callee_sv.typ, IntType):
                hints.append(
                    Hint(
                        code=ReasonCode.INVALID_ANNOTATION_COMMENT,
                        message=f"Could not encode callee rank `{rank_callee_c.raw_expr}`.",
                        location=SourceLocation.from_node(m_fn.filename, call_node),
                        suggestion="Ensure `# decreases:` references parameters directly.",
                    )
                )
                return None

            s_nn = make_solver(timeout_ms)
            for ax in ctx.axioms:
                s_nn.add(ax)
            s_nn.add(call_pc, r_caller_sv.val < 0)
            if s_nn.check() == z3.sat:
                inputs = extract_inputs(s_nn.model(), ps)
                return CheckResult(
                    function=fn.name,
                    qualname=fn.qualname,
                    guarantee="terminates",
                    outcome=Outcome.REFUTED,
                    proof_basis=ProofBasis.COUNTEREXAMPLE_SMT,
                    reason_code=ReasonCode.NEGATIVE_RANK,
                    message=(
                        f"Refuted @terminates: ranking `{rank_caller_c.raw_expr}` is negative "
                        f"at recursive call on line {call_node.lineno} when {_fmt(inputs)}."
                    ),
                    location=SourceLocation.from_node(m_fn.filename, call_node),
                    counterexample=Counterexample(inputs=inputs),
                )

            s_dec = make_solver(timeout_ms)
            for ax in ctx.axioms:
                s_dec.add(ax)
            s_dec.add(call_pc, r_callee_sv.val >= r_caller_sv.val)
            vd = s_dec.check()
            if vd == z3.sat:
                inputs = extract_inputs(s_dec.model(), ps)
                return CheckResult(
                    function=fn.name,
                    qualname=fn.qualname,
                    guarantee="terminates",
                    outcome=Outcome.REFUTED,
                    proof_basis=ProofBasis.COUNTEREXAMPLE_SMT,
                    reason_code=ReasonCode.NON_DECREASING_RANK,
                    message=(
                        f"Refuted @terminates: recursive call `{ast.unparse(call_node)}` on line "
                        f"{call_node.lineno} does not decrease `{rank_caller_c.raw_expr}` when {_fmt(inputs)}."
                    ),
                    location=SourceLocation.from_node(m_fn.filename, call_node),
                    counterexample=Counterexample(inputs=inputs),
                )
            if vd == z3.unknown:
                hints.append(
                    Hint(
                        code=ReasonCode.SOLVER_UNKNOWN,
                        message=f"Z3 could not prove recursive decrease at line {call_node.lineno}.",
                        location=SourceLocation.from_node(m_fn.filename, call_node),
                        suggestion="Simplify recursive rank expression or increase `--timeout-ms`.",
                    )
                )
                return None

    return None


# ---------------------------------------------------------------------------
# @complexity
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _CostBound:
    upper: BigO
    lower: BigO  # Provable asymptotic lower bound (for sound REFUTED!)


def check_complexity(
    fn: ParsedFunction,
    mod: ParsedModule,
    spec: ParsedGuarantee,
    callgraph: CallGraph,
    stubs: StubRegistry,
    *,
    timeout_ms: int = 5_000,
    bmc_depth: int = 16,
) -> CheckResult:
    """Verify worst-case asymptotic time complexity against ``spec.complexity_bound``."""
    assert spec.complexity_bound is not None
    target = spec.complexity_bound
    size_map = build_size_var_map(fn, target)
    hints: list[Hint] = []

    if callgraph.is_recursive(fn.canonical_name):
        rec_bound = _infer_recursive_complexity(fn, mod, size_map, callgraph, stubs, timeout_ms, hints)
        if rec_bound is None:
            return _complexity_inconclusive(fn, spec.location, hints, target)
        return _compare_complexity(fn, spec.location, rec_bound, target)

    bound = _infer_stmts_complexity(
        fn.node.body,
        fn=fn,
        mod=mod,
        size_map=size_map,
        callgraph=callgraph,
        stubs=stubs,
        timeout_ms=timeout_ms,
        bmc_depth=bmc_depth,
        hints=hints,
    )
    if bound is None:
        return _complexity_inconclusive(fn, spec.location, hints, target)
    return _compare_complexity(fn, spec.location, bound, target)


def _compare_complexity(
    fn: ParsedFunction, loc: SourceLocation, inferred: _CostBound, target: BigO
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
                f"Ω({inferred.lower.format_inner()}) exceeding {target}."
            ),
            location=loc,
            counterexample=Counterexample(
                violating_value={"lower_bound": str(inferred.lower), "target": str(target)}
            ),
            details={"inferred_upper": str(inferred.upper), "inferred_lower": str(inferred.lower)},
        )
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
    fn: ParsedFunction, loc: SourceLocation, hints: list[Hint], target: BigO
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
    return CheckResult(
        function=fn.name,
        qualname=fn.qualname,
        guarantee="complexity",
        outcome=Outcome.INCONCLUSIVE,
        proof_basis=ProofBasis.UNPROVEN_SUBSET,
        reason_code=hints[0].code,
        message=f"Cannot verify @complexity({target}): {hints[0].message}",
        location=hints[0].location,
        hints=tuple(hints),
    )


def build_size_var_map(fn: ParsedFunction, target: BigO) -> dict[str, str]:
    """Map parameter names to Big-O size variable symbols deterministically."""
    args = [*fn.node.args.posonlyargs, *fn.node.args.args, *fn.node.args.kwonlyargs]
    p_info: list[tuple[str, Any]] = []
    for i, a in enumerate(args):
        if fn.is_method and i == 0 and a.arg in ("self", "cls"):
            continue
        p_info.append((a.arg, parse_type_annotation(a.annotation)))

    target_vars = target.variables()
    mapping: dict[str, str] = {}
    for pname, _ in p_info:
        if pname in target_vars:
            mapping[pname] = pname

    # Standard single-variable `n` convention (e.g. binary_search(arr: list[int], target: int) -> O("log n"))
    if target_vars == frozenset({"n"}) and "n" not in mapping:
        collections = [
            pname
            for pname, pt in p_info
            if isinstance(pt, (ListType, DictType, SetType, StrType, TupleType))
        ]
        ints = [pname for pname, pt in p_info if isinstance(pt, IntType)]
        if len(collections) == 1:
            mapping[collections[0]] = "n"
        elif len(collections) == 0 and len(ints) >= 1:
            mapping[ints[0]] = "n"
        elif collections:
            mapping[collections[0]] = "n"
    elif not target_vars:
        # O("1") target: map every sized param to its own name so any non-constant loop fails!
        for pname, pt in p_info:
            if isinstance(pt, (ListType, DictType, SetType, StrType, TupleType, IntType)):
                mapping[pname] = pname
    else:
        # Fill remaining unmapped sized parameters to their own names
        for pname, _ in p_info:
            mapping.setdefault(pname, pname)
    return mapping


def infer_expr_complexity(
    expr: ast.AST,
    fn: ParsedFunction,
    mod: ParsedModule,
    size_map: dict[str, str],
    callgraph: CallGraph,
    stubs: StubRegistry,
) -> _CostBound:
    """Compute asymptotic upper and lower cost of evaluating expression ``expr``."""
    assert mod.scope is not None
    scope = mod.scope
    fn_scope_id = id(fn.node)
    fn_sc = scope.get_scope(fn.node)
    upper = BigO.constant()
    lower = BigO.constant()

    for node in ast.walk(expr):
        if isinstance(node, ast.Compare):
            for op, comp in zip(node.ops, node.comparators):
                if isinstance(op, (ast.In, ast.NotIn)):
                    is_hash = False
                    if isinstance(comp, ast.Name):
                        rt = (fn_sc.param_types.get(comp.id) or fn_sc.var_types.get(comp.id) or "").split(".")[-1]
                        is_hash = rt in ("set", "frozenset", "dict")
                    elif isinstance(comp, (ast.Set, ast.Dict)):
                        is_hash = True
                    if not is_hash:
                        sv = _expr_size_bigo(comp, size_map)
                        upper = upper.add(sv)
                        # Worst-case membership in list is linear when absent
                        lower = lower.add(sv)
        elif isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Slice):
            sv = _expr_size_bigo(node.value, size_map)
            upper = upper.add(sv)
        elif isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            comp_cost = BigO.constant()
            for gen in node.generators:
                comp_cost = comp_cost.mul(_iter_size_bigo(gen.iter, size_map))
            upper = upper.add(comp_cost)
            if all(not g.ifs for g in node.generators):
                lower = lower.add(comp_cost)
        elif isinstance(node, ast.Call):
            ref = scope.resolve_call(node.func, fn_scope_id)
            prim = lookup_primitive_cost(ref.canonical)
            if prim is not None:
                # Special-case min(a, b) / max(a, b) with >=2 scalar args -> O(1)
                if ref.canonical in ("builtins.min", "builtins.max") and len(node.args) >= 2:
                    continue
                target_arg = (
                    node.args[0]
                    if node.args
                    else (node.func.value if isinstance(node.func, ast.Attribute) else None)
                )
                sz = _expr_size_var_name(target_arg, size_map) if target_arg is not None else "n"
                mapped = prim.rename_vars({"n": sz}) if sz is not None else BigO.constant()
                upper = upper.add(mapped)
                if ref.canonical in ("builtins.sorted", "list.sort", "builtins.list.sort", "builtins.sum"):
                    lower = lower.add(mapped)
                continue
            stub = stubs.lookup(ref.canonical)
            if stub is not None:
                cspecs = stub.get(GuaranteeKind.COMPLEXITY)
                if cspecs and cspecs[0].complexity_bound is not None:
                    upper = upper.add(cspecs[0].complexity_bound)
                    continue
            if ref.local_func_node_id is not None:
                callee = mod.functions_by_id.get(ref.local_func_node_id)
                if callee is not None and callee.canonical_name != fn.canonical_name:
                    cspecs = callee.get_guarantees(GuaranteeKind.COMPLEXITY)
                    if cspecs and cspecs[0].complexity_bound is not None:
                        upper = upper.add(cspecs[0].complexity_bound)
                    elif callee.is_private:
                        sub = _infer_stmts_complexity(
                            callee.node.body,
                            fn=callee,
                            mod=mod,
                            size_map=build_size_var_map(callee, O("n")),
                            callgraph=callgraph,
                            stubs=stubs,
                            timeout_ms=2_000,
                            bmc_depth=8,
                            hints=[],
                        )
                        if sub is not None:
                            upper = upper.add(sub.upper)
                            lower = lower.add(sub.lower)
    return _CostBound(upper=upper, lower=lower)


def _infer_stmts_complexity(
    stmts: list[ast.stmt],
    *,
    fn: ParsedFunction,
    mod: ParsedModule,
    size_map: dict[str, str],
    callgraph: CallGraph,
    stubs: StubRegistry,
    timeout_ms: int,
    bmc_depth: int,
    hints: list[Hint],
) -> _CostBound | None:
    upper = BigO.constant()
    lower = BigO.constant()

    for stmt in stmts:
        if isinstance(stmt, (ast.Pass, ast.Break, ast.Continue)):
            continue
        if isinstance(stmt, ast.Expr):
            if isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str):
                continue
            cb = infer_expr_complexity(stmt.value, fn, mod, size_map, callgraph, stubs)
            upper = upper.add(cb.upper)
            lower = lower.add(cb.lower)
        elif isinstance(stmt, (ast.Assign, ast.AugAssign)):
            cb = infer_expr_complexity(stmt.value, fn, mod, size_map, callgraph, stubs)
            upper = upper.add(cb.upper)
            lower = lower.add(cb.lower)
        elif isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
            cb = infer_expr_complexity(stmt.value, fn, mod, size_map, callgraph, stubs)
            upper = upper.add(cb.upper)
            lower = lower.add(cb.lower)
        elif isinstance(stmt, ast.Return):
            if stmt.value is not None:
                cb = infer_expr_complexity(stmt.value, fn, mod, size_map, callgraph, stubs)
                upper = upper.add(cb.upper)
                lower = lower.add(cb.lower)
        elif isinstance(stmt, ast.If):
            tc = infer_expr_complexity(stmt.test, fn, mod, size_map, callgraph, stubs)
            bc = _infer_stmts_complexity(
                stmt.body,
                fn=fn,
                mod=mod,
                size_map=size_map,
                callgraph=callgraph,
                stubs=stubs,
                timeout_ms=timeout_ms,
                bmc_depth=bmc_depth,
                hints=hints,
            )
            ec = _infer_stmts_complexity(
                stmt.orelse,
                fn=fn,
                mod=mod,
                size_map=size_map,
                callgraph=callgraph,
                stubs=stubs,
                timeout_ms=timeout_ms,
                bmc_depth=bmc_depth,
                hints=hints,
            )
            if bc is None or ec is None:
                return None
            upper = upper.add(tc.upper).add(bc.upper).add(ec.upper)
            # Worst-case lower bound: if BOTH branches are at least L, or worst-case path is reachable
            lower = lower.add(tc.lower)
            if stmt.orelse:
                if bc.lower <= ec.lower:
                    lower = lower.add(bc.lower)
                elif ec.lower <= bc.lower:
                    lower = lower.add(ec.lower)
        elif isinstance(stmt, ast.For):
            iter_bigo = _iter_size_bigo(stmt.iter, size_map)
            bc = _infer_stmts_complexity(
                stmt.body,
                fn=fn,
                mod=mod,
                size_map=size_map,
                callgraph=callgraph,
                stubs=stubs,
                timeout_ms=timeout_ms,
                bmc_depth=bmc_depth,
                hints=hints,
            )
            if bc is None:
                return None
            upper = upper.add(iter_bigo.mul(bc.upper))
            if not _has_loop_exit(stmt.body):
                lower = lower.add(iter_bigo.mul(bc.lower))
        elif isinstance(stmt, ast.While):
            w_iters = _infer_while_iters(fn, mod, stmt, size_map, stubs, timeout_ms, bmc_depth, hints)
            if w_iters is None:
                return None
            bc = _infer_stmts_complexity(
                stmt.body,
                fn=fn,
                mod=mod,
                size_map=size_map,
                callgraph=callgraph,
                stubs=stubs,
                timeout_ms=timeout_ms,
                bmc_depth=bmc_depth,
                hints=hints,
            )
            if bc is None:
                return None
            upper = upper.add(w_iters.upper.mul(bc.upper))
            if not _has_loop_exit(stmt.body):
                lower = lower.add(w_iters.lower.mul(bc.lower))
        elif isinstance(stmt, (ast.With, ast.AsyncWith)):
            bc = _infer_stmts_complexity(
                stmt.body,
                fn=fn,
                mod=mod,
                size_map=size_map,
                callgraph=callgraph,
                stubs=stubs,
                timeout_ms=timeout_ms,
                bmc_depth=bmc_depth,
                hints=hints,
            )
            if bc is None:
                return None
            upper = upper.add(bc.upper)
            lower = lower.add(bc.lower)
        elif isinstance(stmt, ast.Try):
            bc = _infer_stmts_complexity(
                stmt.body,
                fn=fn,
                mod=mod,
                size_map=size_map,
                callgraph=callgraph,
                stubs=stubs,
                timeout_ms=timeout_ms,
                bmc_depth=bmc_depth,
                hints=hints,
            )
            if bc is None:
                return None
            upper = upper.add(bc.upper)
            for h in stmt.handlers:
                hc = _infer_stmts_complexity(
                    h.body,
                    fn=fn,
                    mod=mod,
                    size_map=size_map,
                    callgraph=callgraph,
                    stubs=stubs,
                    timeout_ms=timeout_ms,
                    bmc_depth=bmc_depth,
                    hints=hints,
                )
                if hc is None:
                    return None
                upper = upper.add(hc.upper)
            if stmt.finalbody:
                fc = _infer_stmts_complexity(
                    stmt.finalbody,
                    fn=fn,
                    mod=mod,
                    size_map=size_map,
                    callgraph=callgraph,
                    stubs=stubs,
                    timeout_ms=timeout_ms,
                    bmc_depth=bmc_depth,
                    hints=hints,
                )
                if fc is None:
                    return None
                upper = upper.add(fc.upper)

    return _CostBound(upper=upper, lower=lower)


def _infer_while_iters(
    fn: ParsedFunction,
    mod: ParsedModule,
    loop: ast.While,
    size_map: dict[str, str],
    stubs: StubRegistry,
    timeout_ms: int,
    bmc_depth: int,
    hints: list[Hint],
) -> _CostBound | None:
    """Use Z3 to classify a `while` loop's iteration count as O(1), O(log S), or O(S)."""
    z3 = require_z3()
    loc = SourceLocation.from_node(fn.filename, loop)
    anns = fn.loop_annotations.get(id(loop))
    if anns is None or not anns.decreases:
        hints.append(
            Hint(
                code=ReasonCode.MISSING_DECREASES,
                message=f"`while` loop on line {loc.line} lacks `# decreases: <expr>` for complexity proof.",
                location=loc,
                suggestion="Add `# decreases: <int_expr>` so Z3 can bound loop iterations.",
            )
        )
        return None

    rank_c = anns.decreases[0]
    ctx = EncodeContext(filename=fn.filename, module=mod, stubs=stubs, caller=fn)
    ps, pr, sh = _build_param_pre(fn, ctx)
    if sh:
        hints.extend(sh)
        return None

    entry_env = _infer_loop_entry_env(fn, mod, loop, ps, pr, ctx, stubs, timeout_ms, bmc_depth)
    r0_sv = encode_expr(rank_c.expr, entry_env, ctx, pr, record_checks=False)
    if r0_sv is None or not isinstance(r0_sv.typ, IntType):
        return None

    init_size_var, init_bigo = _bound_initial_rank(r0_sv.val, ps, size_map, ctx.axioms, pr, timeout_ms)
    if init_bigo is None:
        hints.append(
            Hint(
                code=ReasonCode.COMPLEXITY_UNPROVEN,
                message=f"Could not bound initial value of `# decreases: {rank_c.raw_expr}` in terms of input sizes.",
                location=rank_c.location,
                suggestion="Express the ranking function linearly in `len(arr)` or integer size parameters.",
            )
        )
        return None

    # Havoc loop-modified vars to test halving vs additive decrease via Z3
    mod_vars = collect_modified_vars(loop.body)
    havoc_env = dict(entry_env)
    for vname in sorted(mod_vars):
        if vname in entry_env:
            fr = ctx.fresh_sym(ctx.fresh_name(f"cx_{vname}"), entry_env[vname].typ)
            if fr is not None:
                havoc_env[vname] = fr
        else:
            havoc_env[vname] = SymVal(INT_T, z3.Int(ctx.fresh_name(f"cx_{vname}")))

    inv_parts = []
    if anns.invariants:
        inv_err = _verify_while_invariants_sound(
            fn=fn,
            mod=mod,
            loop=loop,
            invariants=anns.invariants,
            entry_env=entry_env,
            havoc_env=havoc_env,
            pre=pr,
            ctx=ctx,
            stubs=stubs,
            timeout_ms=timeout_ms,
            bmc_depth=bmc_depth,
        )
        if inv_err is not None:
            hints.append(inv_err)
            return None
        for ic in anns.invariants:
            isv = encode_expr(ic.expr, havoc_env, ctx, pr, record_checks=False)
            if isv is None or (ib := truthy_bool(isv)) is None:
                return None
            inv_parts.append(ib)
    inv_k = z3.And(*inv_parts) if inv_parts else z3.BoolVal(True)
    tsv = encode_expr(loop.test, havoc_env, ctx, z3.And(pr, inv_k), record_checks=False)
    if tsv is None or (cond_k := truthy_bool(tsv)) is None:
        return None
    rk_sv = encode_expr(rank_c.expr, havoc_env, ctx, z3.And(pr, inv_k, cond_k), record_checks=False)
    if rk_sv is None or not isinstance(rk_sv.typ, IntType):
        return None

    # Non-negativity required for sound iteration count
    s_nn = make_solver(timeout_ms)
    for ax in ctx.axioms:
        s_nn.add(ax)
    s_nn.add(pr, inv_k, cond_k, rk_sv.val < 0)
    if s_nn.check() != z3.unsat:
        hints.append(
            Hint(
                code=ReasonCode.NEGATIVE_RANK,
                message=f"Rank `{rank_c.raw_expr}` could not be proved >= 0 during loop execution.",
                location=rank_c.location,
                suggestion="Add an `# invariant:` guaranteeing the ranking expression stays non-negative.",
            )
        )
        return None

    runner = _SymRunner(
        fn=fn,
        mod=mod,
        stubs=stubs,
        ctx=ctx,
        global_pre=pr,
        mode="inductive",
        bmc_depth=bmc_depth,
        timeout_ms=timeout_ms,
        hints=[],
    )
    b_out = runner.exec_stmts(loop.body, [_PathState(z3.And(pr, inv_k, cond_k), dict(havoc_env))])
    back_edges = [bs for bs in b_out if bs.status in ("normal", "continue")]
    if not back_edges:
        return _CostBound(upper=BigO.constant(), lower=BigO.constant())

    # Test multiplicative halving: EITHER (2*(R'+1) <= R+1) OR (R >= 1 AND 2*R' <= R)
    all_halve_shifted = True
    all_halve_direct = True
    all_strict_dec = True
    all_unit_step = True

    for bs in back_edges:
        rn_sv = encode_expr(rank_c.expr, bs.env, ctx, bs.path_cond, record_checks=False)
        if rn_sv is None or not isinstance(rn_sv.typ, IntType):
            return None
        if all_strict_dec:
            s = make_solver(timeout_ms)
            for ax in ctx.axioms:
                s.add(ax)
            s.add(bs.path_cond, rn_sv.val >= rk_sv.val)
            if s.check() != z3.unsat:
                all_strict_dec = False
        if all_halve_shifted:
            s = make_solver(timeout_ms)
            for ax in ctx.axioms:
                s.add(ax)
            s.add(bs.path_cond, 2 * (rn_sv.val + 1) > rk_sv.val + 1)
            if s.check() != z3.unsat:
                all_halve_shifted = False
        if all_halve_direct:
            s = make_solver(timeout_ms)
            for ax in ctx.axioms:
                s.add(ax)
            s.add(bs.path_cond, z3.Or(rk_sv.val < 1, 2 * rn_sv.val > rk_sv.val))
            if s.check() != z3.unsat:
                all_halve_direct = False
        if all_unit_step:
            s = make_solver(timeout_ms)
            for ax in ctx.axioms:
                s.add(ax)
            s.add(bs.path_cond, rn_sv.val < rk_sv.val - 1)
            if s.check() != z3.unsat:
                all_unit_step = False

    if not all_strict_dec:
        hints.append(
            Hint(
                code=ReasonCode.NON_DECREASING_RANK,
                message=f"Could not prove `{rank_c.raw_expr}` decreases on every iteration of line {loc.line}.",
                location=rank_c.location,
                suggestion="Strengthen `# invariant:` or verify loop progress.",
            )
        )
        return None

    if init_bigo == BigO.constant():
        return _CostBound(upper=BigO.constant(), lower=BigO.constant())

    if (all_halve_shifted or all_halve_direct) and init_size_var is not None:
        log_b = BigO.from_terms([Term.from_maps(log_exps={init_size_var: Fraction(1)})])
        return _CostBound(upper=log_b, lower=BigO.constant())

    lower = init_bigo if all_unit_step else BigO.constant()
    return _CostBound(upper=init_bigo, lower=lower)


def _bound_initial_rank(
    r0: Any,
    param_syms: dict[str, SymVal],
    size_map: dict[str, str],
    axioms: list[Any],
    pre: Any,
    timeout_ms: int,
) -> tuple[str | None, BigO | None]:
    """Verify via Z3 the tightest candidate symbolic upper bound for initial rank ``r0``."""
    z3 = require_z3()

    def _proves_le(bound_expr: Any) -> bool:
        s = make_solver(timeout_ms)
        for ax in axioms:
            s.add(ax)
        s.add(pre, r0 > bound_expr)
        return s.check() == z3.unsat

    # Constant?
    if _proves_le(z3.IntVal(10_000)):
        return (None, BigO.constant())

    # Single-variable linear candidates (c * sz + d)
    sized_exprs: list[tuple[str, Any]] = []
    for pname, sv in param_syms.items():
        vname = size_map.get(pname, pname)
        if isinstance(sv.typ, (ListType, DictType, StrType)) and sv.length is not None:
            sized_exprs.append((vname, sv.length))
        elif isinstance(sv.typ, IntType):
            sized_exprs.append((vname, z3.If(sv.val >= 0, sv.val, -sv.val)))

    for vname, sexpr in sized_exprs:
        for coeff in (1, 2, 4, 16):
            if _proves_le(coeff * sexpr + 16):
                return (vname, BigO.from_terms([Term.from_maps(poly_exps={vname: Fraction(1)})]))

    # Pairwise sum / product / quadratic candidates
    for i, (va, sa) in enumerate(sized_exprs):
        if _proves_le(sa * sa + sa + 16):
            return (va, BigO.from_terms([Term.from_maps(poly_exps={va: Fraction(2)})]))
        for vb, sb in sized_exprs[i + 1 :]:
            if _proves_le(sa + sb + 16):
                return (
                    None,
                    BigO.from_terms(
                        [
                            Term.from_maps(poly_exps={va: Fraction(1)}),
                            Term.from_maps(poly_exps={vb: Fraction(1)}),
                        ]
                    ),
                )
            if _proves_le(sa * sb + 16):
                return (
                    None,
                    BigO.from_terms([Term.from_maps(poly_exps={va: Fraction(1), vb: Fraction(1)})]),
                )
    return (None, None)


def _infer_recursive_complexity(
    fn: ParsedFunction,
    mod: ParsedModule,
    size_map: dict[str, str],
    callgraph: CallGraph,
    stubs: StubRegistry,
    timeout_ms: int,
    hints: list[Hint],
) -> _CostBound | None:
    """Master-theorem and linear/exponential recurrence analyzer backed by Z3."""
    z3 = require_z3()
    scc = callgraph.scc_of(fn.canonical_name)
    if len(scc) > 1 or not fn.fn_decreases:
        hints.append(
            Hint(
                code=ReasonCode.COMPLEXITY_UNPROVEN,
                message=f"Recursive function `{fn.qualname}` needs `# decreases: <expr>` for recurrence complexity proof.",
                location=fn.location,
                suggestion="Add `# decreases: n` at the top of the function body.",
            )
        )
        return None

    rank_c = fn.fn_decreases[0]
    ctx = EncodeContext(filename=fn.filename, module=mod, stubs=stubs, caller=fn)
    ps, pr, sh = _build_param_pre(fn, ctx)
    if sh:
        hints.extend(sh)
        return None

    r0 = encode_expr(rank_c.expr, ps, ctx, pr, record_checks=False)
    if r0 is None or not isinstance(r0.typ, IntType):
        return None
    vname, init_b = _bound_initial_rank(r0.val, ps, size_map, ctx.axioms, pr, timeout_ms)
    if init_b is None or vname is None:
        return None

    rec_calls = _collect_guarded_recursive_calls(fn, mod, {fn.canonical_name}, ps, pr, ctx)
    if not rec_calls:
        return None

    # Count max recursive calls executed on the SAME path (group by enclosing Return/statement).
    max_branching = _max_same_path_rec_calls(fn.node.body, fn.name)

    all_halve = True
    all_dec = True
    cparams = fn.param_names()
    for _, cnode, cpc, cenv in rec_calls:
        asvs = [encode_expr(a, cenv, ctx, cpc, record_checks=False) for a in cnode.args]
        if any(a is None for a in asvs):
            return None
        bound = {cparams[i]: asvs[i] for i in range(min(len(cparams), len(asvs))) if asvs[i] is not None}
        rc = encode_expr(rank_c.expr, bound, ctx, cpc, record_checks=False)
        if rc is None or not isinstance(rc.typ, IntType):
            return None
        s1 = make_solver(timeout_ms)
        for ax in ctx.axioms:
            s1.add(ax)
        s1.add(cpc, z3.Or(r0.val < 0, rc.val >= r0.val))
        if s1.check() != z3.unsat:
            all_dec = False
        s2 = make_solver(timeout_ms)
        for ax in ctx.axioms:
            s2.add(ax)
        s2.add(cpc, z3.Or(r0.val < 1, 2 * rc.val > r0.val))
        if s2.check() != z3.unsat:
            all_halve = False

    if not all_dec:
        return None

    # Non-recursive local work (O(1) default, O(n) if slicing/linear loop present)
    work = BigO.constant()
    for node in _iter_body_nodes(fn.node.body):
        if isinstance(node, ast.For):
            work = work.add(_iter_size_bigo(node.iter, size_map))
        elif isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Slice):
            work = work.add(_expr_size_bigo(node.value, size_map))

    if all_halve:
        if max_branching == 1:
            if work == BigO.constant():
                res = BigO.from_terms([Term.from_maps(log_exps={vname: Fraction(1)})])
                return _CostBound(upper=res, lower=res)
            # T(n) = T(n/2) + O(n) = O(n)
            return _CostBound(upper=work, lower=work)
        if max_branching == 2:
            lin = BigO.from_terms([Term.from_maps(poly_exps={vname: Fraction(1)})])
            if work == BigO.constant():
                return _CostBound(upper=lin, lower=lin)
            if work == lin:
                nlogn = BigO.from_terms(
                    [Term.from_maps(poly_exps={vname: Fraction(1)}, log_exps={vname: Fraction(1)})]
                )
                return _CostBound(upper=nlogn, lower=nlogn)
        return None

    # Additive decrease T(n) = a * T(n - c) + work
    if max_branching == 1:
        res = init_b.mul(work)
        return _CostBound(upper=res, lower=res)
    if max_branching >= 2:
        exp_b = BigO.from_terms([Term.from_maps(exp_bases={vname: Fraction(max_branching)})]).mul(work)
        return _CostBound(upper=exp_b, lower=BigO.from_terms([Term.from_maps(exp_bases={vname: Fraction(2)})]))
    return None


# ---------------------------------------------------------------------------
# @max_memory
# ---------------------------------------------------------------------------


def check_max_memory(
    fn: ParsedFunction,
    mod: ParsedModule,
    spec: ParsedGuarantee,
    callgraph: CallGraph,
    stubs: StubRegistry,
    *,
    timeout_ms: int = 5_000,
    memory_model: MemoryModel = DEFAULT_MEMORY_MODEL,
) -> CheckResult:
    """Verify peak ghost ``__bytes_allocated`` never exceeds static or parametric limit."""
    z3 = require_z3()
    ctx = EncodeContext(filename=fn.filename, module=mod, stubs=stubs, caller=fn)
    param_syms, pre, sh = _build_param_pre(fn, ctx)
    if sh:
        return CheckResult(
            function=fn.name,
            qualname=fn.qualname,
            guarantee="max_memory",
            outcome=Outcome.INCONCLUSIVE,
            proof_basis=ProofBasis.UNPROVEN_SUBSET,
            reason_code=sh[0].code,
            message=f"Cannot verify @max_memory: {sh[0].message}",
            location=sh[0].location,
            hints=tuple(sh),
        )

    # Guard against unbounded arbitrary-precision integer growth inside loops!
    bigint_loc = _find_unbounded_bigint_growth(fn.node.body)
    if bigint_loc is not None:
        return CheckResult(
            function=fn.name,
            qualname=fn.qualname,
            guarantee="max_memory",
            outcome=Outcome.INCONCLUSIVE,
            proof_basis=ProofBasis.UNPROVEN_SUBSET,
            reason_code=ReasonCode.BIGINT_GROWTH_UNBOUNDED,
            message=(
                f"Cannot verify @max_memory: multiplicative/shift integer growth inside loop "
                f"at line {bigint_loc.line} may grow arbitrary-precision CPython `int` beyond {memory_model.int_bytes}B."
            ),
            location=bigint_loc,
            hints=(
                Hint(
                    code=ReasonCode.BIGINT_GROWTH_UNBOUNDED,
                    message="Arbitrary-precision integer doubling/squaring inside loop grows bit-width linearly/exponentially.",
                    location=bigint_loc,
                    suggestion="Apply a modular bound (e.g. `x = (x * 2) % M`) or cap loop iterations explicitly.",
                ),
            ),
        )

    # Encode limit expression
    if spec.memory_bytes is not None:
        limit_expr = z3.IntVal(spec.memory_bytes)
    elif spec.memory_callable_ast is not None:
        lsv = encode_expr(spec.memory_callable_ast.body, param_syms, ctx, pre, record_checks=False)
        if lsv is None or not isinstance(lsv.typ, IntType):
            return CheckResult(
                function=fn.name,
                qualname=fn.qualname,
                guarantee="max_memory",
                outcome=Outcome.INCONCLUSIVE,
                proof_basis=ProofBasis.UNPROVEN_SUBSET,
                reason_code=ReasonCode.INVALID_SPEC,
                message="Cannot verify @max_memory: parametric lambda limit could not be encoded as int.",
                location=spec.location,
            )
        limit_expr = lsv.val
    else:
        return CheckResult(
            function=fn.name,
            qualname=fn.qualname,
            guarantee="max_memory",
            outcome=Outcome.INCONCLUSIVE,
            proof_basis=ProofBasis.UNPROVEN_SUBSET,
            reason_code=ReasonCode.INVALID_SPEC,
            message="Cannot verify @max_memory: missing `bytes=` specification.",
            location=spec.location,
        )

    # Compute local scalar frame overhead (counted once per distinct local binding)
    assert mod.scope is not None
    fn_sc = mod.scope.get_scope(fn.node)
    local_scalars = [
        name
        for name in fn_sc.bindings
        if name not in param_syms
    ]
    frame_bytes = memory_model.base_frame_bytes + len(local_scalars) * memory_model.int_bytes
    hints: list[Hint] = []
    heap_alloc = _stmts_alloc_bytes(
        fn.node.body, param_syms, ctx, pre, fn, mod, stubs, timeout_ms, memory_model, hints
    )
    if heap_alloc is None:
        first = hints[0] if hints else Hint(
            code=ReasonCode.MEMORY_UNPROVEN,
            message="Unbounded allocation inside loop cannot be bounded statically.",
            location=spec.location,
            suggestion="Add `# decreases: <expr>` or pre-allocate a bounded container.",
        )
        return CheckResult(
            function=fn.name,
            qualname=fn.qualname,
            guarantee="max_memory",
            outcome=Outcome.INCONCLUSIVE,
            proof_basis=ProofBasis.UNPROVEN_SUBSET,
            reason_code=first.code,
            message=f"Cannot verify @max_memory: {first.message}",
            location=first.location,
            hints=tuple(hints or [first]),
        )

    # Account for recursive call stack depth via `# decreases:`
    if callgraph.is_recursive(fn.canonical_name):
        if not fn.fn_decreases:
            return CheckResult(
                function=fn.name,
                qualname=fn.qualname,
                guarantee="max_memory",
                outcome=Outcome.INCONCLUSIVE,
                proof_basis=ProofBasis.UNPROVEN_SUBSET,
                reason_code=ReasonCode.MISSING_DECREASES,
                message=f"Cannot verify @max_memory: recursive `{fn.qualname}` needs `# decreases:` to bound stack depth.",
                location=fn.location,
                hints=(
                    Hint(
                        code=ReasonCode.MISSING_DECREASES,
                        message="Recursion stack depth is unbounded without a ranking annotation.",
                        location=fn.location,
                        suggestion="Add `# decreases: <int_expr>` at the top of the function.",
                    ),
                ),
            )
        r0 = encode_expr(fn.fn_decreases[0].expr, param_syms, ctx, pre, record_checks=False)
        if r0 is None or not isinstance(r0.typ, IntType):
            return CheckResult(
                function=fn.name,
                qualname=fn.qualname,
                guarantee="max_memory",
                outcome=Outcome.INCONCLUSIVE,
                proof_basis=ProofBasis.UNPROVEN_SUBSET,
                reason_code=ReasonCode.MEMORY_UNPROVEN,
                message="Cannot verify @max_memory: could not encode recursive `# decreases:` expression.",
                location=fn.fn_decreases[0].location,
            )
        depth = z3.If(r0.val > 0, r0.val + 1, z3.IntVal(1))
        total_peak = depth * (z3.IntVal(frame_bytes) + heap_alloc)
    else:
        total_peak = z3.IntVal(frame_bytes) + heap_alloc

    solver = make_solver(timeout_ms)
    for ax in ctx.axioms:
        solver.add(ax)
    solver.add(pre, total_peak > limit_expr)
    verdict = solver.check()
    if verdict == z3.unsat:
        return CheckResult(
            function=fn.name,
            qualname=fn.qualname,
            guarantee="max_memory",
            outcome=Outcome.VERIFIED,
            proof_basis=ProofBasis.DEDUCTIVE_SMT,
            message=f"Verified @max_memory for `{fn.qualname}` (frame={frame_bytes}B).",
            location=spec.location,
            details={"frame_bytes": frame_bytes, "peak_expr": str(z3.simplify(total_peak))},
        )
    if verdict == z3.sat:
        model = solver.model()
        inputs = extract_inputs(model, param_syms)
        peak_val = extract_symval(model, SymVal(INT_T, total_peak))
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
                f"when {_fmt(inputs)}."
            ),
            location=spec.location,
            counterexample=Counterexample(
                inputs=inputs, violating_value={"peak_bytes": peak_val, "limit_bytes": lim_val}
            ),
        )
    return CheckResult(
        function=fn.name,
        qualname=fn.qualname,
        guarantee="max_memory",
        outcome=Outcome.INCONCLUSIVE,
        proof_basis=ProofBasis.SOLVER_UNKNOWN,
        reason_code=ReasonCode.SOLVER_UNKNOWN,
        message=f"Cannot verify @max_memory: solver returned unknown for `{fn.qualname}`.",
        location=spec.location,
    )


def _stmts_alloc_bytes(
    stmts: list[ast.stmt],
    param_syms: dict[str, SymVal],
    ctx: EncodeContext,
    pre: Any,
    fn: ParsedFunction,
    mod: ParsedModule,
    stubs: StubRegistry,
    timeout_ms: int,
    mem: MemoryModel,
    hints: list[Hint],
) -> Any | None:
    z3 = require_z3()
    total: Any = z3.IntVal(0)
    for stmt in stmts:
        if isinstance(stmt, ast.Expr):
            if isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str):
                continue
            eb = _expr_alloc_bytes(stmt.value, param_syms, ctx, pre, mem)
            if eb is None:
                return None
            total = total + eb
        elif isinstance(stmt, (ast.Assign, ast.AugAssign)):
            eb = _expr_alloc_bytes(stmt.value, param_syms, ctx, pre, mem)
            if eb is None:
                return None
            total = total + eb
        elif isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
            eb = _expr_alloc_bytes(stmt.value, param_syms, ctx, pre, mem)
            if eb is None:
                return None
            total = total + eb
        elif isinstance(stmt, ast.Return) and stmt.value is not None:
            eb = _expr_alloc_bytes(stmt.value, param_syms, ctx, pre, mem)
            if eb is None:
                return None
            total = total + eb
        elif isinstance(stmt, ast.If):
            tb = _expr_alloc_bytes(stmt.test, param_syms, ctx, pre, mem)
            bb = _stmts_alloc_bytes(stmt.body, param_syms, ctx, pre, fn, mod, stubs, timeout_ms, mem, hints)
            eb = _stmts_alloc_bytes(stmt.orelse, param_syms, ctx, pre, fn, mod, stubs, timeout_ms, mem, hints)
            if tb is None or bb is None or eb is None:
                return None
            total = total + tb + z3.If(bb >= eb, bb, eb)
        elif isinstance(stmt, ast.For):
            bb = _stmts_alloc_bytes(stmt.body, param_syms, ctx, pre, fn, mod, stubs, timeout_ms, mem, hints)
            if bb is None:
                return None
            if _is_z3_zero(bb):
                continue
            iters = _for_iter_count_z3(stmt.iter, param_syms, ctx, pre)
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
            total = total + iters * bb
        elif isinstance(stmt, ast.While):
            bb = _stmts_alloc_bytes(stmt.body, param_syms, ctx, pre, fn, mod, stubs, timeout_ms, mem, hints)
            if bb is None:
                return None
            if _is_z3_zero(bb):
                continue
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
            # Soundness: prove the ranking function ACTUALLY decreases & stays >= 0 before trusting it!
            term_hints: list[Hint] = []
            term_ref = _verify_while_termination(
                fn=fn,
                mod=mod,
                loop=stmt,
                param_syms=param_syms,
                pre=pre,
                stubs=stubs,
                timeout_ms=timeout_ms,
                bmc_depth=8,
                hints=term_hints,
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
            entry_env = _infer_loop_entry_env(fn, mod, stmt, param_syms, pre, ctx, stubs, timeout_ms, 8)
            r0 = encode_expr(anns.decreases[0].expr, entry_env, ctx, pre, record_checks=False)
            if r0 is None or not isinstance(r0.typ, IntType):
                hints.append(
                    Hint(
                        code=ReasonCode.MEMORY_UNPROVEN,
                        message=f"Could not bound heap allocation iterations for `while` loop on line {stmt.lineno}.",
                        location=SourceLocation.from_node(fn.filename, stmt),
                        suggestion="Express `# decreases:` in terms of function parameters.",
                    )
                )
                return None
            iters = z3.If(r0.val >= 0, r0.val + 1, z3.IntVal(0))
            total = total + iters * bb
        elif isinstance(stmt, (ast.With, ast.AsyncWith)):
            bb = _stmts_alloc_bytes(stmt.body, param_syms, ctx, pre, fn, mod, stubs, timeout_ms, mem, hints)
            if bb is None:
                return None
            total = total + bb
        elif isinstance(stmt, ast.Try):
            bb = _stmts_alloc_bytes(stmt.body, param_syms, ctx, pre, fn, mod, stubs, timeout_ms, mem, hints)
            if bb is None:
                return None
            total = total + bb
    return total


def _expr_alloc_bytes(
    expr: ast.AST,
    param_syms: dict[str, SymVal],
    ctx: EncodeContext,
    pre: Any,
    mem: MemoryModel,
) -> Any | None:
    z3 = require_z3()
    total: Any = z3.IntVal(0)
    # Match list/string repetition `[x] * n`, `n * [x]`, `"a" * n`, `s * n`
    if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Mult):
        if isinstance(expr.left, ast.List):
            nsv = encode_expr(expr.right, param_syms, ctx, pre, record_checks=False)
            if nsv is not None and isinstance(nsv.typ, IntType):
                cnt = z3.If(nsv.val > 0, nsv.val * len(expr.left.elts), z3.IntVal(0))
                return z3.IntVal(mem.list_header_bytes) + cnt * mem.list_slot_bytes
        if isinstance(expr.right, ast.List):
            nsv = encode_expr(expr.left, param_syms, ctx, pre, record_checks=False)
            if nsv is not None and isinstance(nsv.typ, IntType):
                cnt = z3.If(nsv.val > 0, nsv.val * len(expr.right.elts), z3.IntVal(0))
                return z3.IntVal(mem.list_header_bytes) + cnt * mem.list_slot_bytes
        if isinstance(expr.left, ast.Constant) and isinstance(expr.left.value, str):
            nsv = encode_expr(expr.right, param_syms, ctx, pre, record_checks=False)
            if nsv is not None and isinstance(nsv.typ, IntType):
                chars = z3.If(nsv.val > 0, nsv.val * len(expr.left.value), z3.IntVal(0))
                return z3.IntVal(mem.str_header_bytes) + chars * mem.str_char_bytes
        if isinstance(expr.right, ast.Constant) and isinstance(expr.right.value, str):
            nsv = encode_expr(expr.left, param_syms, ctx, pre, record_checks=False)
            if nsv is not None and isinstance(nsv.typ, IntType):
                chars = z3.If(nsv.val > 0, nsv.val * len(expr.right.value), z3.IntVal(0))
                return z3.IntVal(mem.str_header_bytes) + chars * mem.str_char_bytes
        lsv_r = encode_expr(expr.left, param_syms, ctx, pre, record_checks=False)
        rsv_r = encode_expr(expr.right, param_syms, ctx, pre, record_checks=False)
        if lsv_r is not None and rsv_r is not None:
            if isinstance(lsv_r.typ, StrType) and isinstance(rsv_r.typ, IntType):
                chars = z3.If(rsv_r.val > 0, rsv_r.val * lsv_r.length, z3.IntVal(0))
                return z3.IntVal(mem.str_header_bytes) + chars * mem.str_char_bytes
            if isinstance(rsv_r.typ, StrType) and isinstance(lsv_r.typ, IntType):
                chars = z3.If(lsv_r.val > 0, lsv_r.val * rsv_r.length, z3.IntVal(0))
                return z3.IntVal(mem.str_header_bytes) + chars * mem.str_char_bytes

    for node in ast.walk(expr):
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            ls = encode_expr(node.left, param_syms, ctx, pre, record_checks=False)
            rs = encode_expr(node.right, param_syms, ctx, pre, record_checks=False)
            if ls is not None and rs is not None and isinstance(ls.typ, StrType) and isinstance(rs.typ, StrType):
                total = total + mem.str_header_bytes + (ls.length + rs.length) * mem.str_char_bytes
        elif isinstance(node, ast.List):
            total = total + mem.list_header_bytes + len(node.elts) * mem.list_slot_bytes
        elif isinstance(node, ast.Dict):
            total = total + mem.dict_header_bytes + len(node.keys) * mem.dict_entry_bytes
        elif isinstance(node, ast.Set):
            total = total + mem.set_header_bytes + len(node.elts) * mem.set_entry_bytes
        elif isinstance(node, ast.Tuple) and len(node.elts) > 0:
            total = total + mem.tuple_header_bytes + len(node.elts) * mem.tuple_slot_bytes
        elif isinstance(node, ast.ListComp) and len(node.generators) == 1:
            cnt = _for_iter_count_z3(node.generators[0].iter, param_syms, ctx, pre)
            if cnt is None:
                return None
            total = total + mem.list_header_bytes + cnt * (mem.list_slot_bytes + mem.int_bytes)
        elif isinstance(node, ast.DictComp) and len(node.generators) == 1:
            cnt = _for_iter_count_z3(node.generators[0].iter, param_syms, ctx, pre)
            if cnt is None:
                return None
            total = total + mem.dict_header_bytes + cnt * mem.dict_entry_bytes
        elif isinstance(node, ast.SetComp) and len(node.generators) == 1:
            cnt = _for_iter_count_z3(node.generators[0].iter, param_syms, ctx, pre)
            if cnt is None:
                return None
            total = total + mem.set_header_bytes + cnt * mem.set_entry_bytes
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Attribute):
                if node.func.attr == "append":
                    total = total + mem.list_slot_bytes + mem.int_bytes
                elif node.func.attr == "add":
                    total = total + mem.set_entry_bytes + mem.int_bytes
                elif node.func.attr == "copy" and isinstance(node.func.value, ast.Name):
                    sv = param_syms.get(node.func.value.id)
                    if sv is not None and sv.length is not None:
                        total = total + mem.list_header_bytes + sv.length * mem.list_slot_bytes
                    else:
                        return None
            elif isinstance(node.func, ast.Name) and node.func.id in ("list", "sorted") and len(node.args) == 1:
                sv = encode_expr(node.args[0], param_syms, ctx, pre, record_checks=False)
                if sv is not None and sv.length is not None:
                    total = total + mem.list_header_bytes + sv.length * mem.list_slot_bytes
                elif isinstance(node.args[0], ast.Call) and isinstance(node.args[0].func, ast.Name) and node.args[0].func.id == "range":
                    cnt = _for_iter_count_z3(node.args[0], param_syms, ctx, pre)
                    if cnt is None:
                        return None
                    total = total + mem.list_header_bytes + cnt * (mem.list_slot_bytes + mem.int_bytes)
                else:
                    return None
        elif isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Slice):
            sv = encode_expr(node.value, param_syms, ctx, pre, record_checks=False)
            if sv is not None and sv.length is not None:
                total = total + mem.list_header_bytes + sv.length * mem.list_slot_bytes
            else:
                return None
    return total


def _for_iter_count_z3(
    iter_node: ast.expr, param_syms: dict[str, SymVal], ctx: EncodeContext, pre: Any
) -> Any | None:
    z3 = require_z3()
    if isinstance(iter_node, ast.Call) and isinstance(iter_node.func, ast.Name) and iter_node.func.id == "range":
        rargs = iter_node.args
        if len(rargs) == 1:
            hsv = encode_expr(rargs[0], param_syms, ctx, pre, record_checks=False)
            if hsv is not None and isinstance(hsv.typ, IntType):
                return z3.If(hsv.val > 0, hsv.val, z3.IntVal(0))
        elif len(rargs) == 2:
            lsv = encode_expr(rargs[0], param_syms, ctx, pre, record_checks=False)
            hsv = encode_expr(rargs[1], param_syms, ctx, pre, record_checks=False)
            if lsv is not None and hsv is not None and isinstance(lsv.typ, IntType) and isinstance(hsv.typ, IntType):
                d = hsv.val - lsv.val
                return z3.If(d > 0, d, z3.IntVal(0))
        return None
    sv = encode_expr(iter_node, param_syms, ctx, pre, record_checks=False)
    if sv is not None and sv.length is not None:
        return sv.length
    return None


def _is_z3_zero(expr: Any) -> bool:
    z3 = require_z3()
    simp = z3.simplify(expr)
    return z3.is_int_value(simp) and simp.as_long() == 0


def _find_unbounded_bigint_growth(stmts: list[ast.stmt]) -> SourceLocation | None:
    """Detect `x *= 2`, `x = x * x`, `x <<= k` inside non-constant loops without `%`."""
    for node in _iter_body_nodes(stmts):
        if isinstance(node, (ast.While, ast.For)):
            if (
                isinstance(node, ast.For)
                and isinstance(node.iter, ast.Call)
                and isinstance(node.iter.func, ast.Name)
                and node.iter.func.id == "range"
                and len(node.iter.args) == 1
                and isinstance(node.iter.args[0], ast.Constant)
                and isinstance(node.iter.args[0].value, int)
                and node.iter.args[0].value <= 30
            ):
                continue
            for sub in _iter_body_nodes(node.body):
                if isinstance(sub, ast.AugAssign) and isinstance(sub.target, ast.Name):
                    if isinstance(sub.op, (ast.Mult, ast.LShift, ast.Pow)):
                        return SourceLocation(file="", line=sub.lineno, col=sub.col_offset)
                if isinstance(sub, ast.Assign) and len(sub.targets) == 1 and isinstance(sub.targets[0], ast.Name):
                    tname = sub.targets[0].id
                    v = sub.value
                    if isinstance(v, ast.BinOp) and isinstance(v.op, (ast.Mult, ast.LShift, ast.Pow)):
                        if tname in _load_names(v.left) or (
                            isinstance(v.op, ast.Mult) and tname in _load_names(v.right)
                        ):
                            return SourceLocation(file="", line=sub.lineno, col=sub.col_offset)
    return None


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def _build_param_pre(
    fn: ParsedFunction, ctx: EncodeContext
) -> tuple[dict[str, SymVal], Any, list[Hint]]:
    z3 = require_z3()
    param_syms: dict[str, SymVal] = {}
    hints: list[Hint] = []
    args = [*fn.node.args.posonlyargs, *fn.node.args.args, *fn.node.args.kwonlyargs]
    for i, arg in enumerate(args):
        if fn.is_method and i == 0 and arg.arg in ("self", "cls"):
            continue
        pt = parse_type_annotation(arg.annotation)
        sv = ctx.fresh_sym(arg.arg, pt)
        if sv is None:
            hints.append(
                Hint(
                    code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                    message=f"Parameter `{arg.arg}` type cannot be encoded in Z3.",
                    location=SourceLocation.from_node(fn.filename, arg),
                    suggestion="Use int, float, bool, str, list[T], dict[K, V], or tuple types.",
                )
            )
            return ({}, z3.BoolVal(True), hints)
        param_syms[arg.arg] = sv

    clauses = []
    for req in fn.get_guarantees(GuaranteeKind.REQUIRES):
        if req.predicate_ast is not None:
            pb = encode_lambda_predicate(req.predicate_ast, param_syms, ctx, z3.BoolVal(True))
            if pb is not None:
                clauses.append(pb)
    return (param_syms, z3.And(*clauses) if clauses else z3.BoolVal(True), hints)


def _infer_loop_entry_env(
    fn: ParsedFunction,
    mod: ParsedModule,
    target_loop: ast.While,
    param_syms: dict[str, SymVal],
    pre: Any,
    ctx: EncodeContext,
    stubs: StubRegistry,
    timeout_ms: int,
    bmc_depth: int,
) -> dict[str, SymVal]:
    """Symbolically execute straight-line assignments preceding ``target_loop``."""
    prefix: list[ast.stmt] = []
    for stmt in fn.node.body:
        if stmt is target_loop:
            break
        if isinstance(stmt, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            prefix.append(stmt)
        elif isinstance(stmt, ast.If) and _contains_node(stmt, target_loop):
            break
    if not prefix:
        return dict(param_syms)
    runner = _SymRunner(
        fn=fn,
        mod=mod,
        stubs=stubs,
        ctx=ctx,
        global_pre=pre,
        mode="inductive",
        bmc_depth=bmc_depth,
        timeout_ms=timeout_ms,
        hints=[],
    )
    out = runner.exec_stmts(prefix, [_PathState(pre, dict(param_syms))])
    return out[0].env if out else dict(param_syms)


def _contains_node(root: ast.AST, target: ast.AST) -> bool:
    return any(n is target for n in ast.walk(root))


def _iter_body_nodes(stmts: list[ast.stmt]) -> list[ast.AST]:
    out: list[ast.AST] = []
    stack: list[ast.AST] = list(stmts)
    while stack:
        n = stack.pop()
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        out.append(n)
        stack.extend(ast.iter_child_nodes(n))
    return out


def _load_names(node: ast.AST) -> set[str]:
    return {
        n.id for n in ast.walk(node) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)
    }


def _has_loop_exit(stmts: list[ast.stmt]) -> bool:
    stack: list[ast.AST] = list(stmts)
    while stack:
        n = stack.pop()
        if isinstance(n, (ast.While, ast.For, ast.AsyncFor, ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        if isinstance(n, (ast.Break, ast.Return, ast.Raise)):
            return True
        stack.extend(ast.iter_child_nodes(n))
    return False


def _is_unconditional_while_true(loop: ast.While) -> bool:
    return (
        isinstance(loop.test, ast.Constant)
        and bool(loop.test.value) is True
        and not _has_loop_exit(loop.body)
    )


def _has_unconditional_call_to(
    stmts: list[ast.stmt], fn_name: str, mod: ParsedModule, scope_id: int
) -> bool:
    assert mod.scope is not None
    for stmt in stmts:
        if isinstance(stmt, ast.If):
            continue
        if isinstance(stmt, (ast.Return, ast.Expr, ast.Assign)):
            for sub in ast.walk(stmt):
                if isinstance(sub, ast.Call):
                    ref = mod.scope.resolve_call(sub.func, scope_id)
                    if ref.canonical == f"{mod.module_name}.{fn_name}":
                        return True
        if isinstance(stmt, (ast.Return, ast.Raise)):
            return False
    return False


def _collect_guarded_recursive_calls(
    fn: ParsedFunction,
    mod: ParsedModule,
    scc_set: set[str],
    param_syms: dict[str, SymVal],
    pre: Any,
    ctx: EncodeContext,
) -> list[tuple[str, ast.Call, Any, dict[str, SymVal]]]:
    z3 = require_z3()
    assert mod.scope is not None
    scope = mod.scope
    scope_id = id(fn.node)
    found: list[tuple[str, ast.Call, Any, dict[str, SymVal]]] = []

    def _scan_expr_calls(expr: ast.AST, pc: Any, env: dict[str, SymVal]) -> None:
        if isinstance(expr, ast.IfExp):
            _scan_expr_calls(expr.test, pc, env)
            tsv = encode_expr(expr.test, env, ctx, pc, record_checks=False)
            if tsv is not None and (tb := truthy_bool(tsv)) is not None:
                _scan_expr_calls(expr.body, z3.And(pc, tb), env)
                _scan_expr_calls(expr.orelse, z3.And(pc, z3.Not(tb)), env)
            return
        if isinstance(expr, ast.Call):
            ref = scope.resolve_call(expr.func, scope_id)
            if ref.local_func_node_id is not None:
                c = mod.functions_by_id.get(ref.local_func_node_id)
                if c is not None and c.canonical_name in scc_set:
                    found.append((c.canonical_name, expr, pc, dict(env)))
            for a in expr.args:
                _scan_expr_calls(a, pc, env)
            for kw in expr.keywords:
                _scan_expr_calls(kw.value, pc, env)
            return
        for ch in ast.iter_child_nodes(expr):
            _scan_expr_calls(ch, pc, env)

    def _walk(stmts: list[ast.stmt], pc: Any, env: dict[str, SymVal]) -> tuple[Any, dict[str, SymVal], bool]:
        cur_pc = pc
        cur_env = dict(env)
        for stmt in stmts:
            if isinstance(stmt, ast.If):
                _scan_expr_calls(stmt.test, cur_pc, cur_env)
                tsv = encode_expr(stmt.test, cur_env, ctx, cur_pc, record_checks=False)
                if tsv is None or (tb := truthy_bool(tsv)) is None:
                    return (cur_pc, cur_env, False)
                _, t_env, t_ret = _walk(stmt.body, z3.And(cur_pc, tb), dict(cur_env))
                _, e_env, e_ret = _walk(stmt.orelse, z3.And(cur_pc, z3.Not(tb)), dict(cur_env))
                if t_ret and e_ret:
                    return (cur_pc, cur_env, True)
                if t_ret:
                    cur_pc = z3.And(cur_pc, z3.Not(tb))
                    cur_env = e_env
                elif e_ret:
                    cur_pc = z3.And(cur_pc, tb)
                    cur_env = t_env
            elif isinstance(stmt, ast.Assign):
                _scan_expr_calls(stmt.value, cur_pc, cur_env)
                if len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
                    sv = encode_expr(stmt.value, cur_env, ctx, cur_pc, record_checks=False)
                    if sv is not None:
                        cur_env[stmt.targets[0].id] = sv
            elif isinstance(stmt, ast.Return):
                if stmt.value is not None:
                    _scan_expr_calls(stmt.value, cur_pc, cur_env)
                return (cur_pc, cur_env, True)
            elif isinstance(stmt, ast.Raise):
                return (cur_pc, cur_env, True)
            elif isinstance(stmt, ast.Expr):
                _scan_expr_calls(stmt.value, cur_pc, cur_env)
        return (cur_pc, cur_env, False)

    _walk(fn.node.body, pre, param_syms)
    return found


def _max_same_path_rec_calls(stmts: list[ast.stmt], fn_name: str) -> int:
    def _count_expr(e: ast.AST) -> int:
        if isinstance(e, ast.IfExp):
            return _count_expr(e.test) + max(_count_expr(e.body), _count_expr(e.orelse))
        if isinstance(e, ast.Call) and isinstance(e.func, ast.Name) and e.func.id == fn_name:
            return 1 + sum(_count_expr(a) for a in e.args)
        return sum(_count_expr(c) for c in ast.iter_child_nodes(e))

    total = 0
    for stmt in stmts:
        if isinstance(stmt, ast.If):
            total += _count_expr(stmt.test) + max(
                _max_same_path_rec_calls(stmt.body, fn_name),
                _max_same_path_rec_calls(stmt.orelse, fn_name),
            )
        elif isinstance(stmt, ast.Return):
            if stmt.value is not None:
                total += _count_expr(stmt.value)
            return total
        elif isinstance(stmt, (ast.Assign, ast.Expr)):
            total += _count_expr(stmt.value)
    return total


def _expr_size_var_name(expr: ast.AST | None, size_map: dict[str, str]) -> str | None:
    if expr is None or isinstance(expr, ast.Constant):
        return None
    if isinstance(expr, ast.Name):
        return size_map.get(expr.id, expr.id)
    if isinstance(expr, ast.Call) and isinstance(expr.func, ast.Name) and expr.func.id == "len" and len(expr.args) == 1:
        return _expr_size_var_name(expr.args[0], size_map)
    if isinstance(expr, ast.BinOp):
        lv = _expr_size_var_name(expr.left, size_map)
        rv = _expr_size_var_name(expr.right, size_map)
        return lv or rv
    if isinstance(expr, ast.Subscript):
        return _expr_size_var_name(expr.value, size_map)
    return None


def _expr_size_bigo(expr: ast.AST, size_map: dict[str, str]) -> BigO:
    if isinstance(expr, ast.Constant):
        return BigO.constant()
    if isinstance(expr, (ast.List, ast.Tuple, ast.Set, ast.Dict)):
        return BigO.constant()
    if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Mult):
        return _expr_size_bigo(expr.left, size_map).mul(_expr_size_bigo(expr.right, size_map))
    if isinstance(expr, ast.BinOp) and isinstance(expr.op, (ast.Add, ast.Sub)):
        return _expr_size_bigo(expr.left, size_map).add(_expr_size_bigo(expr.right, size_map))
    v = _expr_size_var_name(expr, size_map)
    if v is None:
        return BigO.constant()
    return BigO.from_terms([Term.from_maps(poly_exps={v: Fraction(1)})])


def _iter_size_bigo(iter_node: ast.expr, size_map: dict[str, str]) -> BigO:
    if isinstance(iter_node, ast.Call) and isinstance(iter_node.func, ast.Name):
        if iter_node.func.id == "range":
            rargs = iter_node.args
            if len(rargs) == 1:
                return _expr_size_bigo(rargs[0], size_map)
            if len(rargs) >= 2:
                return _expr_size_bigo(rargs[0], size_map).add(_expr_size_bigo(rargs[1], size_map))
        if iter_node.func.id in ("enumerate", "reversed", "sorted", "list", "tuple") and iter_node.args:
            return _iter_size_bigo(iter_node.args[0], size_map)
        if iter_node.func.id == "zip" and iter_node.args:
            return _iter_size_bigo(iter_node.args[0], size_map)
    return _expr_size_bigo(iter_node, size_map)


def _verify_while_invariants_sound(
    *,
    fn: ParsedFunction,
    mod: ParsedModule,
    loop: ast.While,
    invariants: tuple[AnnotationComment, ...],
    entry_env: dict[str, SymVal],
    havoc_env: dict[str, SymVal],
    pre: Any,
    ctx: EncodeContext,
    stubs: StubRegistry,
    timeout_ms: int,
    bmc_depth: int,
) -> Hint | None:
    """Verify initiation and inductive consecution of ``invariants`` before assuming them."""
    z3 = require_z3()
    for ic in invariants:
        sv_init = encode_expr(ic.expr, entry_env, ctx, pre, record_checks=False)
        if sv_init is None or (ib := truthy_bool(sv_init)) is None:
            return Hint(
                code=ReasonCode.INVALID_INVARIANT,
                message=f"Could not encode `# invariant: {ic.raw_expr}` on loop entry.",
                location=ic.location,
                suggestion="Write `# invariant:` as a boolean expression over typed variables.",
            )
        s0 = make_solver(timeout_ms)
        for ax in ctx.axioms:
            s0.add(ax)
        s0.add(pre, z3.Not(ib))
        v0 = s0.check()
        if v0 != z3.unsat:
            code = ReasonCode.INVALID_INVARIANT if v0 == z3.sat else ReasonCode.SOLVER_UNKNOWN
            return Hint(
                code=code,
                message=f"Loop invariant `# invariant: {ic.raw_expr}` on line {ic.location.line} does not hold on entry.",
                location=ic.location,
                suggestion="Fix `# invariant:` so it holds before the first iteration.",
            )

    k_parts = []
    for ic in invariants:
        sv_k = encode_expr(ic.expr, havoc_env, ctx, pre, record_checks=False)
        if sv_k is None or (ib := truthy_bool(sv_k)) is None:
            return Hint(
                code=ReasonCode.INVALID_INVARIANT,
                message=f"Could not encode `# invariant: {ic.raw_expr}` in loop step.",
                location=ic.location,
                suggestion="Keep invariant expressions inside the typed SMT subset.",
            )
        k_parts.append(ib)
    inv_k = z3.And(*k_parts)
    tsv = encode_expr(loop.test, havoc_env, ctx, z3.And(pre, inv_k), record_checks=False)
    if tsv is None or (cond_k := truthy_bool(tsv)) is None:
        return None
    runner = _SymRunner(
        fn=fn,
        mod=mod,
        stubs=stubs,
        ctx=ctx,
        global_pre=pre,
        mode="inductive",
        bmc_depth=bmc_depth,
        timeout_ms=timeout_ms,
        hints=[],
    )
    b_out = runner.exec_stmts(loop.body, [_PathState(z3.And(pre, inv_k, cond_k), dict(havoc_env))])
    for bs in b_out:
        if bs.status not in ("normal", "continue"):
            continue
        for ic in invariants:
            svn = encode_expr(ic.expr, bs.env, ctx, bs.path_cond, record_checks=False)
            if svn is None or (inb := truthy_bool(svn)) is None:
                continue
            s1 = make_solver(timeout_ms)
            for ax in ctx.axioms:
                s1.add(ax)
            s1.add(bs.path_cond, z3.Not(inb))
            v1 = s1.check()
            if v1 != z3.unsat:
                code = ReasonCode.WEAK_INVARIANT if v1 == z3.sat else ReasonCode.SOLVER_UNKNOWN
                return Hint(
                    code=code,
                    message=(
                        f"Loop invariant `# invariant: {ic.raw_expr}` on line {ic.location.line} "
                        "is not preserved across iterations and cannot be assumed."
                    ),
                    location=ic.location,
                    suggestion="Strengthen `# invariant:` so it is self-inductive on every branch.",
                )
    return None


def _fmt(inputs: dict[str, Any]) -> str:
    return ", ".join(f"{k} = {v!r}" for k, v in inputs.items()) if inputs else "<no inputs>"
