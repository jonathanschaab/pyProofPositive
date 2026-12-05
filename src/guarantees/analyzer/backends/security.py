"""Information flow control backend: @no_leak, @sanitized, and @constant_time."""

from __future__ import annotations

import ast
from dataclasses import dataclass
from enum import IntEnum

from guarantees.analyzer.callgraph import CallGraph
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
from guarantees.analyzer.scope import collect_target_names
from guarantees.analyzer.stubs import StubRegistry
from guarantees.specs import GuaranteeKind


class _SanState(IntEnum):
    """Must-sanitization lattice: CLEAN < SANITIZED < UNSANITIZED."""

    CLEAN = 0
    SANITIZED = 1
    UNSANITIZED = 2


@dataclass(frozen=True)
class TaintFinding:
    """Candidate secret leak or constant-time violation."""

    code: ReasonCode
    message: str
    location: SourceLocation
    kind: str  # "return" | "sink" | "exception" | "global" | "param" | "branch" | "index" | "divisor"
    secret_sources: frozenset[str]
    expr: ast.expr | None = None


def check_sanitized(
    fn: ParsedFunction,
    mod: ParsedModule,
    spec: ParsedGuarantee,
    callgraph: CallGraph,
    stubs: StubRegistry,
) -> CheckResult:
    """Forward CFG must-analysis verifying every path from ``arg`` to ``sink`` is sanitized."""
    assert mod.scope is not None
    arg = spec.sanitized_arg or ""
    target_sink = spec.sink or ""
    if arg not in fn.param_names():
        return CheckResult(
            function=fn.name,
            qualname=fn.qualname,
            guarantee="sanitized",
            outcome=Outcome.INCONCLUSIVE,
            proof_basis=ProofBasis.UNPROVEN_SUBSET,
            reason_code=ReasonCode.UNKNOWN_PARAM,
            message=f"Cannot verify @sanitized: parameter `{arg}` not found in `{fn.qualname}`.",
            location=spec.location,
            hints=(
                Hint(
                    code=ReasonCode.UNKNOWN_PARAM,
                    message=f"Unknown parameter `{arg}`.",
                    location=spec.location,
                    suggestion=f"Use one of the function parameters: {fn.param_names()}.",
                ),
            ),
        )

    init_env: dict[str, _SanState] = {p: _SanState.CLEAN for p in fn.param_names()}
    init_env[arg] = _SanState.UNSANITIZED
    violations: list[tuple[SourceLocation, str, tuple[str, ...]]] = []
    _walk_sanitized_stmts(
        stmts=fn.node.body,
        env=init_env,
        path=(fn.qualname,),
        fn=fn,
        mod=mod,
        target_sink=target_sink,
        callgraph=callgraph,
        stubs=stubs,
        active={fn.canonical_name},
        violations=violations,
    )

    if violations:
        loc, sink_name, branch_path = violations[0]
        return CheckResult(
            function=fn.name,
            qualname=fn.qualname,
            guarantee="sanitized",
            outcome=Outcome.REFUTED,
            proof_basis=ProofBasis.COUNTEREXAMPLE_STATIC,
            reason_code=ReasonCode.UNSANITIZED_SINK,
            message=(
                f"Refuted @sanitized(arg={arg!r}, sink={target_sink!r}): unsanitized value "
                f"reaches `{sink_name}` on line {loc.line}."
            ),
            location=loc,
            counterexample=Counterexample(branch_path=branch_path),
        )

    return CheckResult(
        function=fn.name,
        qualname=fn.qualname,
        guarantee="sanitized",
        outcome=Outcome.VERIFIED,
        proof_basis=ProofBasis.DEDUCTIVE_EFFECT,
        message=f"Verified @sanitized(arg={arg!r}, sink={target_sink!r}) for `{fn.qualname}`.",
        location=spec.location,
    )


def analyze_no_leak_taint(
    fn: ParsedFunction,
    mod: ParsedModule,
    secret_args: tuple[str, ...],
    callgraph: CallGraph,
    stubs: StubRegistry,
) -> tuple[list[TaintFinding], list[str]]:
    """Collect explicit and implicit taint flows from ``secret_args`` to observable outputs."""
    assert mod.scope is not None
    missing = [s for s in secret_args if s not in fn.param_names()]
    if missing:
        return ([], missing)

    env: dict[str, frozenset[str]] = {p: frozenset() for p in fn.param_names()}
    for s in secret_args:
        env[s] = frozenset({s})
    param_aliases: dict[str, set[str]] = {p: {p} for p in fn.param_names()}
    for _ in range(4):
        for n in ast.walk(fn.node):
            if isinstance(n, ast.Assign) and isinstance(n.value, ast.Name) and n.value.id in param_aliases:
                for tgt in n.targets:
                    if isinstance(tgt, ast.Name):
                        param_aliases.setdefault(tgt.id, set()).update(param_aliases[n.value.id])
    findings: list[TaintFinding] = []
    _walk_taint_stmts(
        stmts=fn.node.body,
        env=env,
        pc_taint=frozenset(),
        fn=fn,
        mod=mod,
        callgraph=callgraph,
        stubs=stubs,
        mode="no_leak",
        active={fn.canonical_name},
        findings=findings,
        param_aliases=param_aliases,
    )
    return (findings, [])


def analyze_constant_time_taint(
    fn: ParsedFunction,
    mod: ParsedModule,
    secret_args: tuple[str, ...],
    callgraph: CallGraph,
    stubs: StubRegistry,
) -> tuple[list[TaintFinding], list[str]]:
    """Collect secret-dependent branches, loop bounds, indices, and divisors."""
    assert mod.scope is not None
    missing = [s for s in secret_args if s not in fn.param_names()]
    if missing:
        return ([], missing)

    env: dict[str, frozenset[str]] = {p: frozenset() for p in fn.param_names()}
    for s in secret_args:
        env[s] = frozenset({s})
    findings: list[TaintFinding] = []
    _walk_taint_stmts(
        stmts=fn.node.body,
        env=env,
        pc_taint=frozenset(),
        fn=fn,
        mod=mod,
        callgraph=callgraph,
        stubs=stubs,
        mode="constant_time",
        active={fn.canonical_name},
        findings=findings,
    )
    return (findings, [])


def check_no_leak(
    fn: ParsedFunction,
    mod: ParsedModule,
    spec: ParsedGuarantee,
    callgraph: CallGraph,
    stubs: StubRegistry,
    *,
    timeout_ms: int = 5_000,
) -> CheckResult:
    """Verify ``@no_leak`` via taint analysis with optional Z3 2-way self-composition refinement."""
    findings, missing = analyze_no_leak_taint(fn, mod, spec.secret_args, callgraph, stubs)
    if missing:
        return _unknown_param_result(fn, "no_leak", missing[0], spec.location)

    if not findings:
        return CheckResult(
            function=fn.name,
            qualname=fn.qualname,
            guarantee="no_leak",
            outcome=Outcome.VERIFIED,
            proof_basis=ProofBasis.DEDUCTIVE_EFFECT,
            message=f"Verified @no_leak({list(spec.secret_args)!r}) for `{fn.qualname}`.",
            location=spec.location,
        )

    # For return-only leaks, try semantic non-interference via Z3 2-way self-composition!
    if all(f.kind == "return" for f in findings):
        from guarantees.analyzer.backends.smt_relational import refine_no_leak_smt

        refined = refine_no_leak_smt(fn, mod, spec, stubs, timeout_ms=timeout_ms)
        if refined is not None:
            return refined

    first = findings[0]
    return CheckResult(
        function=fn.name,
        qualname=fn.qualname,
        guarantee="no_leak",
        outcome=Outcome.REFUTED,
        proof_basis=ProofBasis.COUNTEREXAMPLE_STATIC,
        reason_code=first.code,
        message=f"Refuted @no_leak: {first.message} (line {first.location.line}).",
        location=first.location,
        counterexample=Counterexample(branch_path=(fn.qualname, f"secrets={sorted(first.secret_sources)}")),
    )


def check_constant_time(
    fn: ParsedFunction,
    mod: ParsedModule,
    spec: ParsedGuarantee,
    callgraph: CallGraph,
    stubs: StubRegistry,
    *,
    timeout_ms: int = 5_000,
) -> CheckResult:
    """Verify ``@constant_time`` via taint analysis with Z3 2-way witness refinement."""
    findings, missing = analyze_constant_time_taint(fn, mod, spec.secret_args, callgraph, stubs)
    if missing:
        return _unknown_param_result(fn, "constant_time", missing[0], spec.location)

    if not findings:
        return CheckResult(
            function=fn.name,
            qualname=fn.qualname,
            guarantee="constant_time",
            outcome=Outcome.VERIFIED,
            proof_basis=ProofBasis.DEDUCTIVE_EFFECT,
            message=f"Verified @constant_time({list(spec.secret_args)!r}) for `{fn.qualname}`.",
            location=spec.location,
        )

    from guarantees.analyzer.backends.smt_relational import refine_constant_time_smt

    refined = refine_constant_time_smt(fn, mod, spec, findings, stubs, timeout_ms=timeout_ms)
    if refined is not None:
        return refined

    first = findings[0]
    return CheckResult(
        function=fn.name,
        qualname=fn.qualname,
        guarantee="constant_time",
        outcome=Outcome.REFUTED,
        proof_basis=ProofBasis.COUNTEREXAMPLE_STATIC,
        reason_code=first.code,
        message=f"Refuted @constant_time: {first.message} (line {first.location.line}).",
        location=first.location,
        counterexample=Counterexample(branch_path=(fn.qualname, f"secrets={sorted(first.secret_sources)}")),
    )


def _unknown_param_result(
    fn: ParsedFunction, gname: str, missing: str, loc: SourceLocation
) -> CheckResult:
    return CheckResult(
        function=fn.name,
        qualname=fn.qualname,
        guarantee=gname,
        outcome=Outcome.INCONCLUSIVE,
        proof_basis=ProofBasis.UNPROVEN_SUBSET,
        reason_code=ReasonCode.UNKNOWN_PARAM,
        message=f"Cannot verify @{gname}: parameter `{missing}` not found in `{fn.qualname}`.",
        location=loc,
        hints=(
            Hint(
                code=ReasonCode.UNKNOWN_PARAM,
                message=f"Unknown secret parameter `{missing}`.",
                location=loc,
                suggestion=f"Use valid parameter names from {fn.param_names()}.",
            ),
        ),
    )


# ---------------------------------------------------------------------------
# Internal sanitization lattice walker (must-analysis)
# ---------------------------------------------------------------------------


def _join_san_env(a: dict[str, _SanState], b: dict[str, _SanState]) -> dict[str, _SanState]:
    keys = set(a) | set(b)
    return {k: _SanState(max(a.get(k, _SanState.CLEAN), b.get(k, _SanState.CLEAN))) for k in keys}


def _eval_san_expr(
    expr: ast.AST,
    env: dict[str, _SanState],
    path: tuple[str, ...],
    fn: ParsedFunction,
    mod: ParsedModule,
    target_sink: str,
    callgraph: CallGraph,
    stubs: StubRegistry,
    active: set[str],
    violations: list[tuple[SourceLocation, str, tuple[str, ...]]],
) -> _SanState:
    assert mod.scope is not None
    scope = mod.scope
    fn_scope_id = id(fn.node)

    if isinstance(expr, ast.Constant):
        return _SanState.CLEAN
    if isinstance(expr, ast.Name):
        return env.get(expr.id, _SanState.CLEAN)
    if isinstance(expr, ast.JoinedStr):
        state = _SanState.CLEAN
        for v in expr.values:
            sub = _eval_san_expr(v, env, path, fn, mod, target_sink, callgraph, stubs, active, violations)
            state = _SanState(max(state, sub))
        return state
    if isinstance(expr, ast.FormattedValue):
        return _eval_san_expr(
            expr.value, env, path, fn, mod, target_sink, callgraph, stubs, active, violations
        )
    if isinstance(expr, ast.IfExp):
        _eval_san_expr(expr.test, env, path, fn, mod, target_sink, callgraph, stubs, active, violations)
        s_t = _eval_san_expr(expr.body, env, path, fn, mod, target_sink, callgraph, stubs, active, violations)
        s_f = _eval_san_expr(expr.orelse, env, path, fn, mod, target_sink, callgraph, stubs, active, violations)
        return _SanState(max(s_t, s_f))
    if isinstance(expr, ast.Call):
        arg_states: list[_SanState] = [
            _eval_san_expr(a, env, path, fn, mod, target_sink, callgraph, stubs, active, violations)
            for a in expr.args
        ]
        kw_states: dict[str, _SanState] = {
            kw.arg: _eval_san_expr(
                kw.value, env, path, fn, mod, target_sink, callgraph, stubs, active, violations
            )
            for kw in expr.keywords
            if kw.arg is not None
        }
        recv_state = _SanState.CLEAN
        if isinstance(expr.func, ast.Attribute):
            recv_state = _eval_san_expr(
                expr.func.value, env, path, fn, mod, target_sink, callgraph, stubs, active, violations
            )
        combined = _SanState(
            max([recv_state, *arg_states, *kw_states.values()], default=_SanState.CLEAN)
        )

        ref = scope.resolve_call(expr.func, fn_scope_id)
        callee_fn = _resolve_workspace_fn(ref, mod, callgraph)
        if callee_fn is not None:
            san_sinks = {
                g.sink for g in callee_fn.get_guarantees(GuaranteeKind.SANITIZER) if g.sink
            }
            if target_sink in san_sinks:
                return _SanState.SANITIZED if combined is not _SanState.CLEAN else _SanState.CLEAN
            sink_kinds = {
                g.sink for g in callee_fn.get_guarantees(GuaranteeKind.SINK) if g.sink
            }
            if target_sink in sink_kinds and combined is _SanState.UNSANITIZED:
                violations.append(
                    (SourceLocation.from_node(fn.filename, expr), callee_fn.qualname, path)
                )
            if callee_fn.canonical_name not in active and callee_fn.filename == fn.filename:
                c_params = callee_fn.param_names()
                c_env = {p: _SanState.CLEAN for p in c_params}
                for i, st in enumerate(arg_states):
                    if i < len(c_params):
                        c_env[c_params[i]] = st
                for k, st in kw_states.items():
                    if k in c_env:
                        c_env[k] = st
                ret_state = _walk_sanitized_stmts(
                    stmts=callee_fn.node.body,
                    env=c_env,
                    path=(*path, callee_fn.qualname),
                    fn=callee_fn,
                    mod=mod,
                    target_sink=target_sink,
                    callgraph=callgraph,
                    stubs=stubs,
                    active=active | {callee_fn.canonical_name},
                    violations=violations,
                )[1]
                return ret_state
            return combined

        stub = stubs.lookup(ref.canonical)
        if stub is not None:
            if target_sink in stub.sanitizer_sinks():
                return _SanState.SANITIZED if combined is not _SanState.CLEAN else _SanState.CLEAN
            if target_sink in stub.sink_kinds() and combined is _SanState.UNSANITIZED:
                violations.append(
                    (SourceLocation.from_node(fn.filename, expr), stub.canonical_name, path)
                )
        return combined

    # Compound expression (+, %, subscript, tuple, list, dict): worst of children
    state = _SanState.CLEAN
    for child in ast.iter_child_nodes(expr):
        if isinstance(child, ast.expr):
            sub = _eval_san_expr(
                child, env, path, fn, mod, target_sink, callgraph, stubs, active, violations
            )
            state = _SanState(max(state, sub))
    return state


def _walk_sanitized_stmts(
    *,
    stmts: list[ast.stmt],
    env: dict[str, _SanState],
    path: tuple[str, ...],
    fn: ParsedFunction,
    mod: ParsedModule,
    target_sink: str,
    callgraph: CallGraph,
    stubs: StubRegistry,
    active: set[str],
    violations: list[tuple[SourceLocation, str, tuple[str, ...]]],
) -> tuple[dict[str, _SanState], _SanState, bool]:
    """Return ``(out_env, returned_state, definitely_exited)``."""
    cur = dict(env)
    ret_state = _SanState.CLEAN
    for stmt in stmts:
        if isinstance(stmt, ast.Assign):
            rhs = _eval_san_expr(
                stmt.value, cur, path, fn, mod, target_sink, callgraph, stubs, active, violations
            )
            for tgt in stmt.targets:
                if isinstance(tgt, ast.Name):
                    cur[tgt.id] = rhs
                else:
                    for name, _ in collect_target_names(tgt):
                        cur[name] = rhs
                    if isinstance(tgt, ast.Subscript) and isinstance(tgt.value, ast.Name):
                        cur[tgt.value.id] = _SanState(
                            max(cur.get(tgt.value.id, _SanState.CLEAN), rhs)
                        )
        elif isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
            rhs = _eval_san_expr(
                stmt.value, cur, path, fn, mod, target_sink, callgraph, stubs, active, violations
            )
            for name, _ in collect_target_names(stmt.target):
                cur[name] = rhs
        elif isinstance(stmt, ast.AugAssign):
            rhs = _eval_san_expr(
                stmt.value, cur, path, fn, mod, target_sink, callgraph, stubs, active, violations
            )
            if isinstance(stmt.target, ast.Name):
                cur[stmt.target.id] = _SanState(
                    max(cur.get(stmt.target.id, _SanState.CLEAN), rhs)
                )
        elif isinstance(stmt, ast.Return):
            if stmt.value is not None:
                rs = _eval_san_expr(
                    stmt.value, cur, path, fn, mod, target_sink, callgraph, stubs, active, violations
                )
                ret_state = _SanState(max(ret_state, rs))
            return (cur, ret_state, True)
        elif isinstance(stmt, ast.Raise):
            if stmt.exc is not None:
                _eval_san_expr(
                    stmt.exc, cur, path, fn, mod, target_sink, callgraph, stubs, active, violations
                )
            return (cur, ret_state, True)
        elif isinstance(stmt, ast.If):
            _eval_san_expr(
                stmt.test, cur, path, fn, mod, target_sink, callgraph, stubs, active, violations
            )
            cond_txt = ast.unparse(stmt.test)
            t_env, t_ret, t_exit = _walk_sanitized_stmts(
                stmts=stmt.body,
                env=dict(cur),
                path=(*path, f"if {cond_txt} [True]"),
                fn=fn,
                mod=mod,
                target_sink=target_sink,
                callgraph=callgraph,
                stubs=stubs,
                active=active,
                violations=violations,
            )
            f_env, f_ret, f_exit = _walk_sanitized_stmts(
                stmts=stmt.orelse,
                env=dict(cur),
                path=(*path, f"if {cond_txt} [False]"),
                fn=fn,
                mod=mod,
                target_sink=target_sink,
                callgraph=callgraph,
                stubs=stubs,
                active=active,
                violations=violations,
            )
            ret_state = _SanState(max(ret_state, t_ret, f_ret))
            if t_exit and f_exit:
                return (_join_san_env(t_env, f_env), ret_state, True)
            if t_exit:
                cur = f_env
            elif f_exit:
                cur = t_env
            else:
                cur = _join_san_env(t_env, f_env)
        elif isinstance(stmt, (ast.While, ast.For, ast.AsyncFor)):
            # Fixed-point over 0+ loop iterations
            loop_env = dict(cur)
            for _ in range(4):
                head = stmt.test if isinstance(stmt, ast.While) else stmt.iter
                head_st = _eval_san_expr(
                    head, loop_env, path, fn, mod, target_sink, callgraph, stubs, active, violations
                )
                body_in = dict(loop_env)
                if isinstance(stmt, (ast.For, ast.AsyncFor)):
                    for name, _ in collect_target_names(stmt.target):
                        body_in[name] = head_st
                b_env, b_ret, _ = _walk_sanitized_stmts(
                    stmts=stmt.body,
                    env=body_in,
                    path=(*path, f"loop@L{stmt.lineno}"),
                    fn=fn,
                    mod=mod,
                    target_sink=target_sink,
                    callgraph=callgraph,
                    stubs=stubs,
                    active=active,
                    violations=violations,
                )
                ret_state = _SanState(max(ret_state, b_ret))
                merged = _join_san_env(loop_env, b_env)
                if merged == loop_env:
                    break
                loop_env = merged
            cur = loop_env
        elif isinstance(stmt, ast.Expr):
            _eval_san_expr(
                stmt.value, cur, path, fn, mod, target_sink, callgraph, stubs, active, violations
            )
        elif isinstance(stmt, (ast.With, ast.AsyncWith)):
            for item in stmt.items:
                st = _eval_san_expr(
                    item.context_expr, cur, path, fn, mod, target_sink, callgraph, stubs, active, violations
                )
                if item.optional_vars is not None:
                    for name, _ in collect_target_names(item.optional_vars):
                        cur[name] = st
            cur, b_ret, exited = _walk_sanitized_stmts(
                stmts=stmt.body,
                env=cur,
                path=path,
                fn=fn,
                mod=mod,
                target_sink=target_sink,
                callgraph=callgraph,
                stubs=stubs,
                active=active,
                violations=violations,
            )
            ret_state = _SanState(max(ret_state, b_ret))
            if exited:
                return (cur, ret_state, True)
        elif isinstance(stmt, ast.Try):
            b_env, b_ret, _ = _walk_sanitized_stmts(
                stmts=stmt.body,
                env=dict(cur),
                path=path,
                fn=fn,
                mod=mod,
                target_sink=target_sink,
                callgraph=callgraph,
                stubs=stubs,
                active=active,
                violations=violations,
            )
            merged = _join_san_env(cur, b_env)
            ret_state = _SanState(max(ret_state, b_ret))
            for h in stmt.handlers:
                h_env, h_ret, _ = _walk_sanitized_stmts(
                    stmts=h.body,
                    env=dict(merged),
                    path=path,
                    fn=fn,
                    mod=mod,
                    target_sink=target_sink,
                    callgraph=callgraph,
                    stubs=stubs,
                    active=active,
                    violations=violations,
                )
                merged = _join_san_env(merged, h_env)
                ret_state = _SanState(max(ret_state, h_ret))
            if stmt.finalbody:
                merged, f_ret, f_exit = _walk_sanitized_stmts(
                    stmts=stmt.finalbody,
                    env=merged,
                    path=path,
                    fn=fn,
                    mod=mod,
                    target_sink=target_sink,
                    callgraph=callgraph,
                    stubs=stubs,
                    active=active,
                    violations=violations,
                )
                ret_state = _SanState(max(ret_state, f_ret))
                if f_exit:
                    return (merged, ret_state, True)
            cur = merged
    return (cur, ret_state, False)


# ---------------------------------------------------------------------------
# Internal secret taint walker (@no_leak and @constant_time)
# ---------------------------------------------------------------------------


def _join_taint_env(
    a: dict[str, frozenset[str]], b: dict[str, frozenset[str]]
) -> dict[str, frozenset[str]]:
    keys = set(a) | set(b)
    return {k: a.get(k, frozenset()) | b.get(k, frozenset()) for k in keys}


def _eval_taint_expr(
    expr: ast.AST,
    env: dict[str, frozenset[str]],
    pc_taint: frozenset[str],
    fn: ParsedFunction,
    mod: ParsedModule,
    callgraph: CallGraph,
    stubs: StubRegistry,
    mode: str,
    active: set[str],
    findings: list[TaintFinding],
    param_aliases: dict[str, set[str]] | None = None,
) -> frozenset[str]:
    assert mod.scope is not None
    scope = mod.scope
    fn_scope_id = id(fn.node)
    loc = SourceLocation.from_node(fn.filename, expr)

    if isinstance(expr, ast.Constant):
        return frozenset()
    if isinstance(expr, ast.Name):
        return env.get(expr.id, frozenset())
    if isinstance(expr, ast.BoolOp):
        acc: set[str] = set()
        for i, val in enumerate(expr.values):
            vt = _eval_taint_expr(val, env, pc_taint, fn, mod, callgraph, stubs, mode, active, findings)
            if mode == "constant_time" and vt and i < len(expr.values) - 1:
                findings.append(
                    TaintFinding(
                        code=ReasonCode.SECRET_BRANCH,
                        message=f"short-circuit boolean operator branches on secret `{sorted(vt)}`",
                        location=SourceLocation.from_node(fn.filename, val),
                        kind="branch",
                        secret_sources=vt,
                        expr=val,
                    )
                )
            acc.update(vt)
        return frozenset(acc)
    if isinstance(expr, ast.IfExp):
        tt = _eval_taint_expr(expr.test, env, pc_taint, fn, mod, callgraph, stubs, mode, active, findings)
        if mode == "constant_time" and tt:
            findings.append(
                TaintFinding(
                    code=ReasonCode.SECRET_BRANCH,
                    message=f"ternary condition `{ast.unparse(expr.test)}` depends on secret {sorted(tt)}",
                    location=SourceLocation.from_node(fn.filename, expr.test),
                    kind="branch",
                    secret_sources=tt,
                    expr=expr.test,
                )
            )
        bt = _eval_taint_expr(expr.body, env, pc_taint | tt, fn, mod, callgraph, stubs, mode, active, findings)
        et = _eval_taint_expr(expr.orelse, env, pc_taint | tt, fn, mod, callgraph, stubs, mode, active, findings)
        return tt | bt | et
    if isinstance(expr, ast.Subscript):
        vt = _eval_taint_expr(expr.value, env, pc_taint, fn, mod, callgraph, stubs, mode, active, findings)
        st = _eval_taint_expr(expr.slice, env, pc_taint, fn, mod, callgraph, stubs, mode, active, findings)
        if mode == "constant_time" and st:
            findings.append(
                TaintFinding(
                    code=ReasonCode.SECRET_INDEX,
                    message=f"array/dict index `{ast.unparse(expr.slice)}` depends on secret {sorted(st)}",
                    location=SourceLocation.from_node(fn.filename, expr.slice),
                    kind="index",
                    secret_sources=st,
                    expr=expr.slice if isinstance(expr.slice, ast.expr) else None,
                )
            )
        return vt | st
    if isinstance(expr, ast.BinOp):
        lt = _eval_taint_expr(expr.left, env, pc_taint, fn, mod, callgraph, stubs, mode, active, findings)
        rt = _eval_taint_expr(expr.right, env, pc_taint, fn, mod, callgraph, stubs, mode, active, findings)
        if mode == "constant_time" and rt and isinstance(expr.op, (ast.Div, ast.FloorDiv, ast.Mod)):
            findings.append(
                TaintFinding(
                    code=ReasonCode.SECRET_DIVISOR,
                    message=f"division/modulo divisor `{ast.unparse(expr.right)}` depends on secret {sorted(rt)}",
                    location=SourceLocation.from_node(fn.filename, expr.right),
                    kind="divisor",
                    secret_sources=rt,
                    expr=expr.right,
                )
            )
        return lt | rt
    if isinstance(expr, ast.Compare):
        acc_cmp = set(
            _eval_taint_expr(expr.left, env, pc_taint, fn, mod, callgraph, stubs, mode, active, findings)
        )
        for op, comp in zip(expr.ops, expr.comparators):
            ct = _eval_taint_expr(comp, env, pc_taint, fn, mod, callgraph, stubs, mode, active, findings)
            if mode == "constant_time" and isinstance(op, (ast.In, ast.NotIn)) and (acc_cmp or ct):
                secret = frozenset(acc_cmp) | ct
                findings.append(
                    TaintFinding(
                        code=ReasonCode.SECRET_INDEX,
                        message=f"membership lookup `{ast.unparse(expr)}` depends on secret {sorted(secret)}",
                        location=loc,
                        kind="index",
                        secret_sources=secret,
                        expr=expr,
                    )
                )
            acc_cmp.update(ct)
        return frozenset(acc_cmp)
    if isinstance(expr, ast.Call):
        arg_taints = [
            _eval_taint_expr(a, env, pc_taint, fn, mod, callgraph, stubs, mode, active, findings)
            for a in expr.args
        ]
        kw_taints = {
            kw.arg: _eval_taint_expr(
                kw.value, env, pc_taint, fn, mod, callgraph, stubs, mode, active, findings
            )
            for kw in expr.keywords
            if kw.arg is not None
        }
        recv_taint = frozenset[str]()
        if isinstance(expr.func, ast.Attribute):
            recv_taint = _eval_taint_expr(
                expr.func.value, env, pc_taint, fn, mod, callgraph, stubs, mode, active, findings
            )
        all_t = set(recv_taint)
        for t in arg_taints:
            all_t.update(t)
        for t in kw_taints.values():
            all_t.update(t)
        combined = frozenset(all_t)

        if mode == "no_leak" and isinstance(expr.func, ast.Attribute) and isinstance(expr.func.value, ast.Name):
            if expr.func.attr in ("append", "extend", "insert", "add", "update", "setdefault"):
                leaked_args = frozenset().union(*arg_taints, *kw_taints.values(), pc_taint)
                owners = param_aliases.get(expr.func.value.id, set()) if param_aliases else set()
                if leaked_args and owners:
                    findings.append(
                        TaintFinding(
                            code=ReasonCode.SECRET_LEAK,
                            message=(
                                f"secret {sorted(leaked_args)} mutated into caller parameter "
                                f"{sorted(owners)} via `{ast.unparse(expr)}`"
                            ),
                            location=loc,
                            kind="param",
                            secret_sources=leaked_args,
                        )
                    )
        ref = scope.resolve_call(expr.func, fn_scope_id)
        stub = stubs.lookup(ref.canonical)
        if mode == "no_leak" and stub is not None:
            if stub.has(GuaranteeKind.IO) or stub.sink_kinds():
                leaked = combined | pc_taint
                if leaked:
                    is_implicit = not combined and bool(pc_taint)
                    findings.append(
                        TaintFinding(
                            code=ReasonCode.IMPLICIT_SECRET_LEAK if is_implicit else ReasonCode.SECRET_LEAK,
                            message=(
                                f"secret {sorted(leaked)} flows to external sink `{stub.canonical_name}`"
                            ),
                            location=loc,
                            kind="sink",
                            secret_sources=leaked,
                        )
                    )
        callee_fn = _resolve_workspace_fn(ref, mod, callgraph)
        if (
            callee_fn is not None
            and callee_fn.canonical_name not in active
            and callee_fn.filename == fn.filename
        ):
            c_params = callee_fn.param_names()
            c_env = {p: frozenset[str]() for p in c_params}
            for i, t in enumerate(arg_taints):
                if i < len(c_params):
                    c_env[c_params[i]] = t
            for k, t in kw_taints.items():
                if k in c_env:
                    c_env[k] = t
            _, ret_t = _walk_taint_stmts(
                stmts=callee_fn.node.body,
                env=c_env,
                pc_taint=pc_taint,
                fn=callee_fn,
                mod=mod,
                callgraph=callgraph,
                stubs=stubs,
                mode=mode,
                active=active | {callee_fn.canonical_name},
                findings=findings,
            )
            return ret_t
        return combined

    acc_other: set[str] = set()
    for child in ast.iter_child_nodes(expr):
        if isinstance(child, ast.expr):
            acc_other.update(
                _eval_taint_expr(child, env, pc_taint, fn, mod, callgraph, stubs, mode, active, findings)
            )
    return frozenset(acc_other)


def _walk_taint_stmts(
    *,
    stmts: list[ast.stmt],
    env: dict[str, frozenset[str]],
    pc_taint: frozenset[str],
    fn: ParsedFunction,
    mod: ParsedModule,
    callgraph: CallGraph,
    stubs: StubRegistry,
    mode: str,
    active: set[str],
    findings: list[TaintFinding],
    param_aliases: dict[str, set[str]] | None = None,
) -> tuple[dict[str, frozenset[str]], frozenset[str]]:
    assert mod.scope is not None
    fn_scope = mod.scope.get_scope(fn.node)
    cur = dict(env)
    ret_taint: set[str] = set()

    for stmt in stmts:
        if isinstance(stmt, ast.Assign):
            rhs = _eval_taint_expr(stmt.value, cur, pc_taint, fn, mod, callgraph, stubs, mode, active, findings, param_aliases)
            eff = rhs | pc_taint
            for tgt in stmt.targets:
                _assign_taint_target(tgt, eff, pc_taint, cur, fn, fn_scope, mode, findings, param_aliases)
        elif isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
            rhs = _eval_taint_expr(stmt.value, cur, pc_taint, fn, mod, callgraph, stubs, mode, active, findings, param_aliases)
            _assign_taint_target(stmt.target, rhs | pc_taint, pc_taint, cur, fn, fn_scope, mode, findings, param_aliases)
        elif isinstance(stmt, ast.AugAssign):
            rhs = _eval_taint_expr(stmt.value, cur, pc_taint, fn, mod, callgraph, stubs, mode, active, findings, param_aliases)
            existing = cur.get(stmt.target.id, frozenset()) if isinstance(stmt.target, ast.Name) else frozenset()
            _assign_taint_target(
                stmt.target, existing | rhs | pc_taint, pc_taint, cur, fn, fn_scope, mode, findings, param_aliases
            )
        elif isinstance(stmt, ast.Return):
            val_t = (
                _eval_taint_expr(stmt.value, cur, pc_taint, fn, mod, callgraph, stubs, mode, active, findings)
                if stmt.value is not None
                else frozenset()
            )
            eff = val_t | pc_taint
            ret_taint.update(eff)
            if mode == "no_leak" and eff and len(active) == 1:
                is_impl = not val_t and bool(pc_taint)
                findings.append(
                    TaintFinding(
                        code=ReasonCode.IMPLICIT_SECRET_LEAK if is_impl else ReasonCode.SECRET_LEAK,
                        message=(
                            f"secret {sorted(eff)} leaks into return value"
                            + (" via secret-dependent control flow" if is_impl else "")
                        ),
                        location=SourceLocation.from_node(fn.filename, stmt),
                        kind="return",
                        secret_sources=eff,
                        expr=stmt.value,
                    )
                )
        elif isinstance(stmt, ast.Raise):
            exc_t = (
                _eval_taint_expr(stmt.exc, cur, pc_taint, fn, mod, callgraph, stubs, mode, active, findings)
                if stmt.exc is not None
                else frozenset()
            )
            eff = exc_t | pc_taint
            if mode == "no_leak" and eff:
                is_impl = not exc_t and bool(pc_taint)
                findings.append(
                    TaintFinding(
                        code=ReasonCode.IMPLICIT_SECRET_LEAK if is_impl else ReasonCode.SECRET_LEAK,
                        message=(
                            f"secret {sorted(eff)} leaks via raised exception"
                            + (" (control-flow dependent raise)" if is_impl else "")
                        ),
                        location=SourceLocation.from_node(fn.filename, stmt),
                        kind="exception",
                        secret_sources=eff,
                    )
                )
        elif isinstance(stmt, ast.If):
            ct = _eval_taint_expr(stmt.test, cur, pc_taint, fn, mod, callgraph, stubs, mode, active, findings)
            if mode == "constant_time" and ct:
                findings.append(
                    TaintFinding(
                        code=ReasonCode.SECRET_BRANCH,
                        message=f"`if` condition `{ast.unparse(stmt.test)}` depends on secret {sorted(ct)}",
                        location=SourceLocation.from_node(fn.filename, stmt.test),
                        kind="branch",
                        secret_sources=ct,
                        expr=stmt.test,
                    )
                )
            t_env, t_ret = _walk_taint_stmts(
                stmts=stmt.body,
                env=dict(cur),
                pc_taint=pc_taint | ct,
                fn=fn,
                mod=mod,
                callgraph=callgraph,
                stubs=stubs,
                mode=mode,
                active=active,
                findings=findings,
                param_aliases=param_aliases,
            )
            f_env, f_ret = _walk_taint_stmts(
                stmts=stmt.orelse,
                env=dict(cur),
                pc_taint=pc_taint | ct,
                fn=fn,
                mod=mod,
                callgraph=callgraph,
                stubs=stubs,
                mode=mode,
                active=active,
                findings=findings,
                param_aliases=param_aliases,
            )
            cur = _join_taint_env(t_env, f_env)
            ret_taint.update(t_ret | f_ret)
        elif isinstance(stmt, (ast.While, ast.For, ast.AsyncFor)):
            loop_env = dict(cur)
            for _ in range(4):
                head = stmt.test if isinstance(stmt, ast.While) else stmt.iter
                ht = _eval_taint_expr(
                    head, loop_env, pc_taint, fn, mod, callgraph, stubs, mode, active, findings
                )
                if mode == "constant_time" and ht:
                    findings.append(
                        TaintFinding(
                            code=ReasonCode.SECRET_BRANCH,
                            message=f"loop header `{ast.unparse(head)}` depends on secret {sorted(ht)}",
                            location=SourceLocation.from_node(fn.filename, head),
                            kind="branch",
                            secret_sources=ht,
                            expr=head,
                        )
                    )
                body_in = dict(loop_env)
                if isinstance(stmt, (ast.For, ast.AsyncFor)):
                    for name, _ in collect_target_names(stmt.target):
                        body_in[name] = ht | pc_taint
                b_env, b_ret = _walk_taint_stmts(
                    stmts=stmt.body,
                    env=body_in,
                    pc_taint=pc_taint | ht,
                    fn=fn,
                    mod=mod,
                    callgraph=callgraph,
                    stubs=stubs,
                    mode=mode,
                    active=active,
                    findings=findings,
                    param_aliases=param_aliases,
                )
                ret_taint.update(b_ret)
                merged = _join_taint_env(loop_env, b_env)
                if merged == loop_env:
                    break
                loop_env = merged
            cur = loop_env
        elif isinstance(stmt, ast.Match):
            st = _eval_taint_expr(stmt.subject, cur, pc_taint, fn, mod, callgraph, stubs, mode, active, findings)
            if mode == "constant_time" and st:
                findings.append(
                    TaintFinding(
                        code=ReasonCode.SECRET_BRANCH,
                        message=f"`match` subject `{ast.unparse(stmt.subject)}` depends on secret {sorted(st)}",
                        location=SourceLocation.from_node(fn.filename, stmt.subject),
                        kind="branch",
                        secret_sources=st,
                        expr=stmt.subject,
                    )
                )
            merged = dict(cur)
            for case in stmt.cases:
                c_env, c_ret = _walk_taint_stmts(
                    stmts=case.body,
                    env=dict(cur),
                    pc_taint=pc_taint | st,
                    fn=fn,
                    mod=mod,
                    callgraph=callgraph,
                    stubs=stubs,
                    mode=mode,
                    active=active,
                    findings=findings,
                    param_aliases=param_aliases,
                )
                merged = _join_taint_env(merged, c_env)
                ret_taint.update(c_ret)
            cur = merged
        elif isinstance(stmt, ast.Expr):
            _eval_taint_expr(stmt.value, cur, pc_taint, fn, mod, callgraph, stubs, mode, active, findings, param_aliases)
        elif isinstance(stmt, (ast.With, ast.AsyncWith)):
            for item in stmt.items:
                it = _eval_taint_expr(
                    item.context_expr, cur, pc_taint, fn, mod, callgraph, stubs, mode, active, findings
                )
                if item.optional_vars is not None:
                    for name, _ in collect_target_names(item.optional_vars):
                        cur[name] = it | pc_taint
            cur, b_ret = _walk_taint_stmts(
                stmts=stmt.body,
                env=cur,
                pc_taint=pc_taint,
                fn=fn,
                mod=mod,
                callgraph=callgraph,
                stubs=stubs,
                mode=mode,
                active=active,
                findings=findings,
                param_aliases=param_aliases,
            )
            ret_taint.update(b_ret)
        elif isinstance(stmt, ast.Try):
            b_env, b_ret = _walk_taint_stmts(
                stmts=stmt.body,
                env=dict(cur),
                pc_taint=pc_taint,
                fn=fn,
                mod=mod,
                callgraph=callgraph,
                stubs=stubs,
                mode=mode,
                active=active,
                findings=findings,
                param_aliases=param_aliases,
            )
            merged = _join_taint_env(cur, b_env)
            ret_taint.update(b_ret)
            for h in stmt.handlers:
                h_env, h_ret = _walk_taint_stmts(
                    stmts=h.body,
                    env=dict(merged),
                    pc_taint=pc_taint,
                    fn=fn,
                    mod=mod,
                    callgraph=callgraph,
                    stubs=stubs,
                    mode=mode,
                    active=active,
                    findings=findings,
                    param_aliases=param_aliases,
                )
                merged = _join_taint_env(merged, h_env)
                ret_taint.update(h_ret)
            if stmt.finalbody:
                merged, f_ret = _walk_taint_stmts(
                    stmts=stmt.finalbody,
                    env=merged,
                    pc_taint=pc_taint,
                    fn=fn,
                    mod=mod,
                    callgraph=callgraph,
                    stubs=stubs,
                    mode=mode,
                    active=active,
                    findings=findings,
                    param_aliases=param_aliases,
                )
                ret_taint.update(f_ret)
            cur = merged

    return (cur, frozenset(ret_taint))


def _assign_taint_target(
    tgt: ast.AST,
    eff: frozenset[str],
    pc_taint: frozenset[str],
    cur: dict[str, frozenset[str]],
    fn: ParsedFunction,
    fn_scope: object,
    mode: str,
    findings: list[TaintFinding],
    param_aliases: dict[str, set[str]] | None = None,
) -> None:
    loc = SourceLocation.from_node(fn.filename, tgt)
    if isinstance(tgt, ast.Name):
        if mode == "no_leak" and eff and (
            tgt.id in getattr(fn_scope, "globals_declared", ())
            or tgt.id in getattr(fn_scope, "nonlocals_declared", ())
        ):
            findings.append(
                TaintFinding(
                    code=ReasonCode.IMPLICIT_SECRET_LEAK if pc_taint and eff == pc_taint else ReasonCode.SECRET_LEAK,
                    message=f"secret {sorted(eff)} written to external variable `{tgt.id}`",
                    location=loc,
                    kind="global",
                    secret_sources=eff,
                )
            )
        if pc_taint:
            cur[tgt.id] = cur.get(tgt.id, frozenset()) | eff
        else:
            cur[tgt.id] = eff
    elif isinstance(tgt, ast.Subscript):
        if isinstance(tgt.value, ast.Name):
            cur[tgt.value.id] = cur.get(tgt.value.id, frozenset()) | eff
            owners = param_aliases.get(tgt.value.id, set()) if param_aliases else (
                {tgt.value.id} if tgt.value.id in fn.param_names() else set()
            )
            if mode == "no_leak" and eff and owners:
                findings.append(
                    TaintFinding(
                        code=ReasonCode.SECRET_LEAK,
                        message=f"secret {sorted(eff)} written into caller parameter {sorted(owners)}",
                        location=loc,
                        kind="param",
                        secret_sources=eff,
                    )
                )
        if mode == "constant_time":
            idx_t = _name_taints_in_node(tgt.slice, cur)
            if idx_t:
                findings.append(
                    TaintFinding(
                        code=ReasonCode.SECRET_INDEX,
                        message=f"store index `{ast.unparse(tgt.slice)}` depends on secret {sorted(idx_t)}",
                        location=SourceLocation.from_node(fn.filename, tgt.slice),
                        kind="index",
                        secret_sources=idx_t,
                    )
                )
    else:
        for name, _ in collect_target_names(tgt):
            cur[name] = (cur.get(name, frozenset()) | eff) if pc_taint else eff


def _name_taints_in_node(node: ast.AST, env: dict[str, frozenset[str]]) -> frozenset[str]:
    out: set[str] = set()
    for n in ast.walk(node):
        if isinstance(n, ast.Name):
            out.update(env.get(n.id, frozenset()))
    return frozenset(out)


def _resolve_workspace_fn(
    ref: object, mod: ParsedModule, callgraph: CallGraph
) -> ParsedFunction | None:
    node_id = getattr(ref, "local_func_node_id", None)
    if node_id is not None:
        return mod.functions_by_id.get(node_id)
    canon = getattr(ref, "canonical", None)
    if canon is not None and canon in callgraph.functions:
        return callgraph.functions[canon][0]
    return None
