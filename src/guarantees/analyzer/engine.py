"""Top-level pipeline orchestrator wiring Stages 1-4 into AnalysisReport."""

from __future__ import annotations

import ast
import logging
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from guarantees.analyzer.backends.concurrency import check_thread_safe_all
from guarantees.analyzer.backends.effects import (
    EffectSummary,
    check_effect_guarantee,
    compute_effect_summaries,
)
from guarantees.analyzer.backends.probabilistic import check_percentile_complexity
from guarantees.analyzer.backends.resources import (
    check_complexity,
    check_max_memory,
    check_terminates,
)
from guarantees.analyzer.backends.security import (
    check_constant_time,
    check_no_leak,
    check_sanitized,
)
from guarantees.analyzer.backends.shapes import (
    _ARRAY_MODULES,
    _ARRAY_MODULE_PREFIXES,
    _REDUCTION_OPS,
    _UNARY_PRESERVING_OPS,
    check_broadcast_safe,
    check_preserves_shape,
)
from guarantees.analyzer.backends.smt_relational import (
    check_idempotent,
    check_monotonic,
    check_roundtrip,
)
from guarantees.analyzer.backends.smt_single import (
    RequiresConsistencyResult,
    RequiresStatus,
    check_ensures,
    check_no_nan_or_inf,
    check_no_raise,
    check_requires_consistency,
    check_returns,
)
from guarantees.analyzer.callgraph import CallGraph
from guarantees.analyzer.config import AnalyzerConfig
from guarantees.analyzer.cost_model import callback_kwargs_for
from guarantees.analyzer.gatekeeper import GatekeeperResult, check_verifiable_subset
from guarantees.analyzer.ir import SSACFG, TensorType, parse_type_annotation
from guarantees.analyzer.lowering import lower_to_ssa
from guarantees.analyzer.parser import (
    METADATA_ONLY_KINDS,
    ParsedFunction,
    ParsedGuarantee,
    ParsedModule,
    parse_file,
    parse_source,
)
from guarantees.analyzer.results import (
    AnalysisReport,
    CheckResult,
    Hint,
    MissingBackendError,
    Outcome,
    ProofBasis,
    ReasonCode,
    SourceLocation,
)
from guarantees.analyzer.stubs import StubRegistry
from guarantees.specs import GuaranteeKind

_LOG = logging.getLogger(__name__)

_SKIP_DIRS = frozenset(
    {
        ".git",
        ".venv",
        "venv",
        "__pycache__",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        "build",
        "dist",
    }
)

_EFFECT_KINDS = frozenset(
    {
        GuaranteeKind.PURE,
        GuaranteeKind.READ_ONLY,
        GuaranteeKind.NO_IO,
        GuaranteeKind.NON_BLOCKING,
        GuaranteeKind.DETERMINISTIC,
    }
)

_SHAPE_KINDS = frozenset({GuaranteeKind.PRESERVES_SHAPE, GuaranteeKind.BROADCAST_SAFE})

_ALLOWED_SHAPE_OPS = frozenset(
    _UNARY_PRESERVING_OPS
    | _REDUCTION_OPS
    | {"clip", "clamp", "transpose", "swapaxes", "matmul", "dot", "reshape", "softmax"}
)

VALID_ONLY_GUARANTEES: frozenset[str] = frozenset(
    {g.value for g in GuaranteeKind if g not in METADATA_ONLY_KINDS} | {GuaranteeKind.REQUIRES.value}
)

_POSITIONAL_CALLBACK_CALLS: frozenset[str] = frozenset(
    {
        "builtins.map",
        "builtins.filter",
        "functools.reduce",
        "functools.partial",
        "itertools.takewhile",
        "itertools.dropwhile",
        "itertools.filterfalse",
    }
)

_SMT_CALLEE_DEPS: frozenset[GuaranteeKind] = frozenset(
    {
        GuaranteeKind.REQUIRES,
        GuaranteeKind.ENSURES,
        GuaranteeKind.RETURNS,
        GuaranteeKind.NO_RAISE,
        GuaranteeKind.NO_NAN_OR_INF,
        GuaranteeKind.PURE,
        GuaranteeKind.READ_ONLY,
        GuaranteeKind.DETERMINISTIC,
    }
)

_RELATIONAL_CALLEE_DEPS: frozenset[GuaranteeKind] = _SMT_CALLEE_DEPS | frozenset(
    {
        GuaranteeKind.NO_IO,
    }
)

_SMT_SUMMARIZING_CALLER_KINDS: frozenset[GuaranteeKind] = frozenset(
    {
        GuaranteeKind.REQUIRES,
        GuaranteeKind.ENSURES,
        GuaranteeKind.RETURNS,
        GuaranteeKind.NO_RAISE,
        GuaranteeKind.NO_NAN_OR_INF,
        GuaranteeKind.IDEMPOTENT,
        GuaranteeKind.MONOTONIC,
        GuaranteeKind.ANTI_MONOTONIC,
        GuaranteeKind.ROUNDTRIP,
    }
)

# Data-driven assume-guarantee contract dependency table:
# maps each caller GuaranteeKind to the set of callee GuaranteeKinds whose
# declared contracts Stage 4 backends may assume when verifying the caller.
_CALLEE_CONTRACT_DEPS: Mapping[GuaranteeKind, frozenset[GuaranteeKind]] = {
    GuaranteeKind.REQUIRES: _SMT_CALLEE_DEPS,
    GuaranteeKind.ENSURES: _SMT_CALLEE_DEPS,
    GuaranteeKind.RETURNS: _SMT_CALLEE_DEPS,
    GuaranteeKind.NO_RAISE: _SMT_CALLEE_DEPS,
    GuaranteeKind.NO_NAN_OR_INF: _SMT_CALLEE_DEPS,
    GuaranteeKind.TERMINATES: frozenset(
        {
            GuaranteeKind.TERMINATES,
            GuaranteeKind.REQUIRES,
            GuaranteeKind.ENSURES,
            GuaranteeKind.RETURNS,
            GuaranteeKind.NO_RAISE,
            GuaranteeKind.PURE,
            GuaranteeKind.READ_ONLY,
        }
    ),
    GuaranteeKind.COMPLEXITY: frozenset(
        {
            GuaranteeKind.COMPLEXITY,
            GuaranteeKind.TERMINATES,
            GuaranteeKind.REQUIRES,
            GuaranteeKind.ENSURES,
            GuaranteeKind.RETURNS,
            GuaranteeKind.PURE,
            GuaranteeKind.READ_ONLY,
        }
    ),
    GuaranteeKind.PERCENTILE_COMPLEXITY: frozenset(
        {
            GuaranteeKind.COMPLEXITY,
            GuaranteeKind.PERCENTILE_COMPLEXITY,
            GuaranteeKind.TERMINATES,
            GuaranteeKind.REQUIRES,
            GuaranteeKind.ENSURES,
            GuaranteeKind.RETURNS,
            GuaranteeKind.NO_RAISE,
            GuaranteeKind.PURE,
            GuaranteeKind.READ_ONLY,
        }
    ),
    GuaranteeKind.MAX_MEMORY: frozenset(
        {
            GuaranteeKind.MAX_MEMORY,
            GuaranteeKind.TERMINATES,
            GuaranteeKind.REQUIRES,
            GuaranteeKind.ENSURES,
            GuaranteeKind.RETURNS,
            GuaranteeKind.PURE,
            GuaranteeKind.READ_ONLY,
        }
    ),
    GuaranteeKind.PURE: frozenset({GuaranteeKind.PURE}),
    GuaranteeKind.READ_ONLY: frozenset({GuaranteeKind.READ_ONLY}),
    GuaranteeKind.NO_IO: frozenset({GuaranteeKind.NO_IO}),
    GuaranteeKind.NON_BLOCKING: frozenset(
        {
            GuaranteeKind.NON_BLOCKING,
            GuaranteeKind.TERMINATES,
            GuaranteeKind.REQUIRES,
        }
    ),
    GuaranteeKind.DETERMINISTIC: frozenset({GuaranteeKind.DETERMINISTIC}),
    GuaranteeKind.THREAD_SAFE: frozenset(
        {
            GuaranteeKind.THREAD_SAFE,
            GuaranteeKind.PURE,
            GuaranteeKind.READ_ONLY,
        }
    ),
    GuaranteeKind.NO_LEAK: frozenset(
        {
            GuaranteeKind.NO_LEAK,
            GuaranteeKind.PURE,
            GuaranteeKind.NO_IO,
        }
    ),
    GuaranteeKind.CONSTANT_TIME: frozenset(
        {
            GuaranteeKind.CONSTANT_TIME,
            GuaranteeKind.NO_LEAK,
            GuaranteeKind.PURE,
            GuaranteeKind.NO_IO,
            GuaranteeKind.DETERMINISTIC,
        }
    ),
    GuaranteeKind.SANITIZED: frozenset(
        {
            GuaranteeKind.SANITIZED,
        }
    ),
    GuaranteeKind.IDEMPOTENT: _RELATIONAL_CALLEE_DEPS,
    GuaranteeKind.MONOTONIC: _RELATIONAL_CALLEE_DEPS,
    GuaranteeKind.ANTI_MONOTONIC: _RELATIONAL_CALLEE_DEPS,
    GuaranteeKind.ROUNDTRIP: _RELATIONAL_CALLEE_DEPS | frozenset({GuaranteeKind.ROUNDTRIP}),
    GuaranteeKind.PRESERVES_SHAPE: frozenset(
        {
            GuaranteeKind.PRESERVES_SHAPE,
            GuaranteeKind.BROADCAST_SAFE,
            GuaranteeKind.RETURNS,
            GuaranteeKind.REQUIRES,
        }
    ),
    GuaranteeKind.BROADCAST_SAFE: frozenset(
        {
            GuaranteeKind.PRESERVES_SHAPE,
            GuaranteeKind.BROADCAST_SAFE,
            GuaranteeKind.RETURNS,
            GuaranteeKind.REQUIRES,
        }
    ),
}


@dataclass
class _TrackedResult:
    """Internal check record pairing a CheckResult with its callgraph identity and output visibility."""

    fn_key: str | None
    kind: GuaranteeKind | None
    is_requested: bool
    result: CheckResult


@dataclass(frozen=True, slots=True)
class _CalleeFailure:
    """Record of an unverified callee contract or Stage 2 failure."""

    callee_qualname: str
    guarantee_label: str
    outcome: Outcome
    reason_code: ReasonCode | None
    location: SourceLocation
    is_gatekeeper: bool = False
    is_decorator_diag: bool = False

    def dedup_key(self) -> tuple[str, str, str, str | None]:
        return (
            self.callee_qualname,
            self.guarantee_label,
            self.outcome.value,
            self.reason_code.value if self.reason_code is not None else None,
        )


@dataclass(frozen=True, slots=True)
class _AnalysisPlan:
    """Planned targets and transitive callee verification requirements for a run."""

    requested_keys: frozenset[str]
    requested_kinds: Mapping[str, frozenset[GuaranteeKind]]
    needed_kinds: Mapping[str, frozenset[GuaranteeKind]]
    gatekeeper_check_keys: frozenset[str]
    relied_callees: Mapping[str, tuple[str, ...]]
    roundtrip_callees: Mapping[str, tuple[str, ...]]
    requires_callees: Mapping[str, tuple[str, ...]]


def analyze_source(
    source: str,
    *,
    filename: str = "<string>",
    module_name: str = "__main__",
    config: AnalyzerConfig | None = None,
) -> AnalysisReport:
    """Analyze a single Python source string and return a structured :class:`AnalysisReport`."""
    cfg = config or AnalyzerConfig()
    mod = parse_source(source, filename=filename, module_name=module_name)
    sibling_dirs = (
        (Path(filename).parent,)
        if filename != "<string>" and Path(filename).parent.exists()
        else ()
    )
    return _analyze_modules([mod], cfg, sibling_dirs=sibling_dirs)


def analyze_file(path: str | Path, *, config: AnalyzerConfig | None = None) -> AnalysisReport:
    """Analyze a single Python source file."""
    return analyze_paths([Path(path)], config=config)


def analyze_paths(
    paths: Sequence[str | Path],
    *,
    config: AnalyzerConfig | None = None,
) -> AnalysisReport:
    """Discover and analyze Python files across files and directories jointly."""
    cfg = config or AnalyzerConfig()
    discovered = _discover_python_files([Path(p) for p in paths])
    initial_warnings: tuple[str, ...] = ()
    if paths and not discovered:
        initial_warnings = ("No Python (.py) files found in the specified path(s).",)
    modules = [parse_file(f, search_root=root) for f, root in discovered]
    sibling_dirs = tuple(dict.fromkeys(f.resolve().parent for f, _ in discovered))
    return _analyze_modules(
        modules, cfg, sibling_dirs=sibling_dirs, initial_warnings=initial_warnings
    )


def _discover_python_files(paths: list[Path]) -> list[tuple[Path, Path | None]]:
    """Return deduplicated ``(file_path, search_root)`` pairs for ``.py`` files.

    Directory exclusions apply strictly to components relative to each target
    directory (never ancestor path components outside the user-requested root),
    and directories or broken symlinks named ``*.py`` are skipped.
    """
    found: list[tuple[Path, Path | None]] = []
    seen: set[Path] = set()
    for p in paths:
        rp = p.resolve()
        if rp.is_file() and rp.suffix == ".py":
            if rp not in seen:
                seen.add(rp)
                found.append((rp, rp.parent))
        elif rp.is_dir():
            for child in sorted(rp.rglob("*.py")):
                try:
                    rel_parts = child.relative_to(rp).parts
                except ValueError:
                    rel_parts = child.parts
                if any(part in _SKIP_DIRS for part in rel_parts[:-1]):
                    continue
                if not child.is_file():
                    continue
                rc = child.resolve()
                if not rc.is_file():
                    continue
                if rc not in seen:
                    seen.add(rc)
                    found.append((rc, rp))
    return found


def _collect_tensor_var_names(fn: ParsedFunction, mod: ParsedModule) -> set[str]:
    """Identify local names initialized from ``Shape``-annotated parameters or ops."""
    from guarantees.analyzer.static_types import annotation_scope_id

    ann_sid = annotation_scope_id(fn.node, mod.scope)
    body_sid = id(fn.node) if mod.scope is not None else None
    tensor_vars: set[str] = set()
    for arg in fn.iter_arg_nodes():
        if isinstance(
            parse_type_annotation(arg.annotation, scope=mod.scope, scope_id=ann_sid), TensorType
        ):
            tensor_vars.add(arg.arg)
    changed = True
    while changed:
        changed = False
        for node in ast.walk(fn.node):
            if isinstance(node, ast.Assign):
                if _expr_is_tensor_like(node.value, tensor_vars):
                    for tgt in node.targets:
                        if isinstance(tgt, ast.Name) and tgt.id not in tensor_vars:
                            tensor_vars.add(tgt.id)
                            changed = True
            elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                if isinstance(
                    parse_type_annotation(node.annotation, scope=mod.scope, scope_id=body_sid),
                    TensorType,
                ) or (node.value is not None and _expr_is_tensor_like(node.value, tensor_vars)):
                    if node.target.id not in tensor_vars:
                        tensor_vars.add(node.target.id)
                        changed = True
    return tensor_vars


def _expr_is_tensor_like(expr: ast.expr, tensor_vars: set[str]) -> bool:
    if isinstance(expr, ast.Name):
        return expr.id in tensor_vars
    if isinstance(expr, ast.Attribute) and expr.attr == "T":
        return _expr_is_tensor_like(expr.value, tensor_vars)
    if isinstance(expr, ast.BinOp):
        return _expr_is_tensor_like(expr.left, tensor_vars) or _expr_is_tensor_like(
            expr.right, tensor_vars
        )
    if isinstance(expr, ast.UnaryOp):
        return _expr_is_tensor_like(expr.operand, tensor_vars)
    if isinstance(expr, ast.IfExp):
        return _expr_is_tensor_like(expr.body, tensor_vars) and _expr_is_tensor_like(
            expr.orelse, tensor_vars
        )
    if isinstance(expr, ast.Call):
        if isinstance(expr.func, ast.Attribute) and expr.func.attr in _ALLOWED_SHAPE_OPS:
            if _expr_is_tensor_like(expr.func.value, tensor_vars):
                return True
            if any(_expr_is_tensor_like(a, tensor_vars) for a in expr.args):
                return True
        elif isinstance(expr.func, ast.Name) and expr.func.id in _ALLOWED_SHAPE_OPS:
            if any(_expr_is_tensor_like(a, tensor_vars) for a in expr.args):
                return True
    return False


def _is_allowlisted_shape_call(
    call: ast.Call,
    fn: ParsedFunction,
    mod: ParsedModule,
    tensor_vars: set[str],
) -> bool:
    """Return True iff ``call`` targets an explicitly modeled array/tensor shape op."""
    scope = mod.scope
    if scope is None:
        return False
    sid = id(fn.node)
    func = call.func
    if isinstance(func, ast.Name):
        if func.id in tensor_vars:
            return False
        ref = scope.resolve_name(func.id, sid)
        if ref.is_shadowed_builtin or ref.canonical is None:
            return False
        if ref.canonical == "builtins.abs":
            return True
        if any(ref.canonical.startswith(pref) for pref in _ARRAY_MODULE_PREFIXES):
            op = ref.canonical.rsplit(".", 1)[-1]
            return op in _ALLOWED_SHAPE_OPS
        return False

    if isinstance(func, ast.Attribute):
        op = func.attr
        if op not in _ALLOWED_SHAPE_OPS:
            return False
        ref = scope.resolve_call(func, sid)
        if ref.kind == "import" and ref.canonical is not None:
            if any(ref.canonical.startswith(pref) for pref in _ARRAY_MODULE_PREFIXES):
                return True
            if ref.canonical == "builtins.abs":
                return True
            return False
        root: ast.AST = func.value
        while isinstance(root, ast.Attribute):
            root = root.value
        if isinstance(root, ast.Name) and root.id not in tensor_vars:
            rref = scope.resolve_name(root.id, sid)
            if rref.kind == "import":
                return rref.canonical in _ARRAY_MODULES
        return _expr_is_tensor_like(func.value, tensor_vars)

    return False


def _find_allowlisted_shape_gate_callees(
    fn: ParsedFunction,
    mod: ParsedModule,
    gate: GatekeeperResult,
) -> tuple[bool, set[str]]:
    """Verify every gatekeeper rejection is strictly an allowlisted shape operation.

    Returns ``(all_allowlisted, allowlisted_callee_labels)``.
    """
    if not gate.hints or mod.scope is None:
        return (False, set())

    calls_by_loc: dict[tuple[int, int], list[ast.Call]] = {}
    for node in ast.walk(fn.node):
        if isinstance(node, ast.Call):
            calls_by_loc.setdefault((node.lineno, node.col_offset), []).append(node)

    tensor_vars = _collect_tensor_var_names(fn, mod)
    sid = id(fn.node)
    allowlisted_labels: set[str] = set()

    for hint in gate.hints:
        if hint.code not in (ReasonCode.MISSING_CALLEE_SPEC, ReasonCode.DYNAMIC_CALL):
            return (False, set())
        if hint.location.file != fn.filename:
            return (False, set())
        candidates = calls_by_loc.get((hint.location.line, hint.location.col), [])
        if not candidates:
            return (False, set())
        if not all(_is_allowlisted_shape_call(c, fn, mod, tensor_vars) for c in candidates):
            return (False, set())
        for c in candidates:
            ref = mod.scope.resolve_call(c.func, sid)
            if ref.canonical:
                allowlisted_labels.add(ref.canonical)
    return (True, allowlisted_labels)


def _format_requires_result(
    fn: ParsedFunction,
    spec: ParsedGuarantee,
    req_res: RequiresConsistencyResult,
) -> CheckResult:
    if req_res.status is RequiresStatus.SAT:
        return CheckResult(
            function=fn.name,
            qualname=fn.qualname,
            guarantee="requires",
            outcome=Outcome.VERIFIED,
            proof_basis=ProofBasis.DEDUCTIVE_SMT,
            message=f"Verified @requires precondition on `{fn.qualname}` is satisfiable.",
            location=spec.location,
        )
    if req_res.status is RequiresStatus.UNSAT:
        return CheckResult(
            function=fn.name,
            qualname=fn.qualname,
            guarantee="requires",
            outcome=Outcome.REFUTED,
            proof_basis=ProofBasis.COUNTEREXAMPLE_SMT,
            reason_code=req_res.reason_code or ReasonCode.INVALID_SPEC,
            message=req_res.detail or f"Refuted @requires: precondition on `{fn.qualname}` is unsatisfiable.",
            location=spec.location,
            hints=req_res.hints,
        )
    if req_res.status is RequiresStatus.TIMEOUT:
        return CheckResult(
            function=fn.name,
            qualname=fn.qualname,
            guarantee="requires",
            outcome=Outcome.INCONCLUSIVE,
            proof_basis=ProofBasis.SOLVER_TIMEOUT,
            reason_code=ReasonCode.SOLVER_TIMEOUT,
            message=req_res.detail or f"Cannot verify @requires on `{fn.qualname}`: solver timed out.",
            location=spec.location,
            hints=req_res.hints,
        )
    if req_res.status is RequiresStatus.UNKNOWN:
        return CheckResult(
            function=fn.name,
            qualname=fn.qualname,
            guarantee="requires",
            outcome=Outcome.INCONCLUSIVE,
            proof_basis=ProofBasis.SOLVER_UNKNOWN,
            reason_code=ReasonCode.SOLVER_UNKNOWN,
            message=req_res.detail or f"Cannot verify @requires on `{fn.qualname}`: solver returned unknown.",
            location=spec.location,
            hints=req_res.hints,
        )
    return CheckResult(
        function=fn.name,
        qualname=fn.qualname,
        guarantee="requires",
        outcome=Outcome.INCONCLUSIVE,
        proof_basis=ProofBasis.UNPROVEN_SUBSET,
        reason_code=req_res.reason_code or ReasonCode.UNSUPPORTED_CONSTRUCT,
        message=req_res.detail or f"Cannot verify @requires on `{fn.qualname}`: unsupported predicate.",
        location=spec.location,
        hints=req_res.hints,
    )


def _missing_backend_result(
    fn: ParsedFunction, kind: GuaranteeKind, spec: ParsedGuarantee, exc: MissingBackendError
) -> CheckResult:
    return CheckResult(
        function=fn.name,
        qualname=fn.qualname,
        guarantee=kind.value,
        outcome=Outcome.INCONCLUSIVE,
        proof_basis=ProofBasis.MISSING_BACKEND,
        reason_code=ReasonCode.MISSING_BACKEND,
        message=f"Cannot verify @{kind.value}: {exc}",
        location=spec.location,
        hints=(
            Hint(
                code=ReasonCode.MISSING_BACKEND,
                message=str(exc),
                location=spec.location,
                suggestion="Install Z3 via `pip install pyProofPositive[analyzer]`.",
            ),
        ),
    )


def _relied_upon_callee_kinds(
    caller_kind: GuaranteeKind,
    proof_basis: ProofBasis | None = None,
    *,
    conservative_smt: bool = False,
) -> frozenset[GuaranteeKind]:
    """Return callee ``GuaranteeKind``s whose contracts may be assumed for ``caller_kind``."""
    deps = _CALLEE_CONTRACT_DEPS.get(caller_kind, frozenset())
    if caller_kind in (GuaranteeKind.NO_LEAK, GuaranteeKind.CONSTANT_TIME):
        if conservative_smt or proof_basis is ProofBasis.DEDUCTIVE_SMT:
            return deps | _SMT_CALLEE_DEPS
    return deps


def _select_verifiable_specs(
    fn: ParsedFunction,
    *,
    allowed_kinds: frozenset[GuaranteeKind] | None = None,
) -> list[ParsedGuarantee]:
    """Return deduplicated verifiable guarantee specs on ``fn``, optionally filtered by kind."""
    specs = [g for g in fn.guarantees if g.kind not in METADATA_ONLY_KINDS]
    if allowed_kinds is not None:
        specs = [g for g in specs if g.kind in allowed_kinds]
    deduped: list[ParsedGuarantee] = []
    seen_singleton_kinds: set[GuaranteeKind] = set()
    for g in specs:
        if g.kind in (GuaranteeKind.THREAD_SAFE, GuaranteeKind.REQUIRES):
            if g.kind in seen_singleton_kinds:
                continue
            seen_singleton_kinds.add(g.kind)
        deduped.append(g)
    return deduped


def _resolve_roundtrip_inverse_keys(
    fn: ParsedFunction,
    mod: ParsedModule,
    callgraph: CallGraph,
) -> tuple[str, ...]:
    """Resolve workspace ``@roundtrip(inverse_fn)`` target keys declared on ``fn``."""
    if mod.scope is None:
        return ()
    fn_sc = mod.scope.scopes.get(id(fn.node))
    parent_sid = (
        fn_sc.parent_id
        if fn_sc is not None and fn_sc.parent_id is not None
        else mod.scope.module_scope_id
    )
    out: list[str] = []
    for spec in fn.get_guarantees(GuaranteeKind.ROUNDTRIP):
        if spec.inverse_fn_ast is None:
            continue
        inv_ref = mod.scope.resolve_call(spec.inverse_fn_ast, parent_sid)
        inv_key = callgraph.resolve_workspace_key(inv_ref, mod)
        if inv_key is not None and inv_key not in out:
            out.append(inv_key)
    return tuple(out)


def _collect_direct_workspace_callees(
    fn_key: str,
    fn: ParsedFunction,
    mod: ParsedModule,
    callgraph: CallGraph,
    *,
    include_roundtrip_inverse: bool = False,
) -> tuple[str, ...]:
    """Collect direct workspace callees (calls, callbacks, predicate calls, and optional roundtrip inverse)."""
    seen: list[str] = []

    def _add(key: str | None) -> None:
        if key is not None and key in callgraph.functions and key not in seen:
            seen.append(key)

    fn_sid = id(fn.node)
    for site in callgraph.call_sites(fn_key, include_deferred=True):
        _add(site.callee_key)
        if mod.scope is None:
            continue
        callee_canon = site.callee_key or site.resolved.canonical
        cb_kwargs = callback_kwargs_for(callee_canon)
        if cb_kwargs:
            for kw in site.call_node.keywords:
                if kw.arg in cb_kwargs and not isinstance(kw.value, ast.Lambda):
                    cb_ref = mod.scope.resolve_call(kw.value, fn_sid)
                    _add(callgraph.resolve_workspace_key(cb_ref, mod))
        if callee_canon in _POSITIONAL_CALLBACK_CALLS and site.call_node.args:
            first_arg = site.call_node.args[0]
            if not isinstance(first_arg, (ast.Lambda, ast.Starred)):
                cb_ref = mod.scope.resolve_call(first_arg, fn_sid)
                _add(callgraph.resolve_workspace_key(cb_ref, mod))

    if mod.scope is not None:
        fn_sc = mod.scope.scopes.get(fn_sid)
        parent_sid = (
            fn_sc.parent_id
            if fn_sc is not None and fn_sc.parent_id is not None
            else mod.scope.module_scope_id
        )

        def _scan_expr_calls(expr: ast.AST, sid: int) -> None:
            for node in ast.walk(expr):
                if isinstance(node, ast.Call):
                    ref = mod.scope.resolve_call(node.func, sid)
                    _add(callgraph.resolve_workspace_key(ref, mod))

        for spec in fn.guarantees:
            if spec.predicate_ast is not None:
                pred_sid = (
                    id(spec.predicate_ast)
                    if id(spec.predicate_ast) in mod.scope.scopes
                    else parent_sid
                )
                _scan_expr_calls(spec.predicate_ast.body, pred_sid)
            if spec.memory_callable_ast is not None:
                mem_sid = (
                    id(spec.memory_callable_ast)
                    if id(spec.memory_callable_ast) in mod.scope.scopes
                    else parent_sid
                )
                _scan_expr_calls(spec.memory_callable_ast.body, mem_sid)
        for ann in fn.fn_decreases:
            _scan_expr_calls(ann.expr, fn_sid)
        for loop_ann in fn.loop_annotations.values():
            for ann in (*loop_ann.decreases, *loop_ann.invariants):
                _scan_expr_calls(ann.expr, fn_sid)

    if include_roundtrip_inverse:
        for inv_key in _resolve_roundtrip_inverse_keys(fn, mod, callgraph):
            _add(inv_key)

    return tuple(seen)


def _collect_requires_direct_callees(
    fn: ParsedFunction,
    mod: ParsedModule,
    callgraph: CallGraph,
) -> tuple[str, ...]:
    """Return workspace callees called directly inside ``@requires`` predicate bodies."""
    if mod.scope is None:
        return ()
    fn_sid = id(fn.node)
    fn_sc = mod.scope.scopes.get(fn_sid)
    parent_sid = (
        fn_sc.parent_id
        if fn_sc is not None and fn_sc.parent_id is not None
        else mod.scope.module_scope_id
    )
    seen: list[str] = []
    for spec in fn.get_guarantees(GuaranteeKind.REQUIRES):
        if spec.predicate_ast is None:
            continue
        pred_sid = (
            id(spec.predicate_ast)
            if id(spec.predicate_ast) in mod.scope.scopes
            else parent_sid
        )
        for node in ast.walk(spec.predicate_ast.body):
            if isinstance(node, ast.Call):
                ref = mod.scope.resolve_call(node.func, pred_sid)
                key = callgraph.resolve_workspace_key(ref, mod)
                if key is not None and key in callgraph.functions and key not in seen:
                    seen.append(key)
    return tuple(seen)


def _collect_relied_upon_callees(
    fn_key: str,
    callgraph: CallGraph,
    direct_cache: dict[tuple[str, bool], tuple[str, ...]],
    *,
    infer_private_helpers: bool,
    include_roundtrip_inverse: bool,
) -> tuple[str, ...]:
    """Return workspace callees relied upon by ``fn_key``, traversing transparently through inlined helpers."""
    root_fn, root_mod = callgraph.functions[fn_key]

    def _direct(k: str, inc_rt: bool) -> tuple[str, ...]:
        ck = (k, inc_rt)
        cached = direct_cache.get(ck)
        if cached is None:
            f, m = callgraph.functions[k]
            cached = _collect_direct_workspace_callees(
                k, f, m, callgraph, include_roundtrip_inverse=inc_rt
            )
            direct_cache[ck] = cached
        return cached

    inv_keys: frozenset[str] = (
        frozenset(_resolve_roundtrip_inverse_keys(root_fn, root_mod, callgraph))
        if include_roundtrip_inverse
        else frozenset()
    )

    ordered: list[str] = []
    seen: set[str] = set()
    queue: deque[tuple[str, str]] = deque()  # (callee_key, caller_filename)
    for dk in _direct(fn_key, include_roundtrip_inverse):
        if dk not in seen:
            seen.add(dk)
            ordered.append(dk)
            queue.append((dk, root_mod.filename))

    while queue:
        cur_key, caller_filename = queue.popleft()
        cur_fn, cur_mod = callgraph.functions[cur_key]
        is_inlined_private = (
            infer_private_helpers
            and cur_fn.is_private
            and cur_mod.filename == caller_filename
        )
        is_transparent = (
            is_inlined_private
            or not cur_fn.has_verifiable_guarantees
            or cur_key in inv_keys
        )
        if not is_transparent:
            continue
        for nxt in _direct(cur_key, False):
            if nxt not in seen:
                seen.add(nxt)
                ordered.append(nxt)
                queue.append((nxt, cur_mod.filename))

    return tuple(ordered)


def _build_scc_map(callgraph: CallGraph) -> dict[str, frozenset[str]]:
    """Map each call-graph key to its strongly connected component (including deferred edges)."""
    scc_of: dict[str, frozenset[str]] = {}
    for comp in callgraph.tarjan_scc(include_deferred=True):
        comp_set = frozenset(comp)
        for member in comp:
            scc_of[member] = comp_set
    return scc_of


def _in_same_recursive_scc(
    caller_key: str,
    callee_key: str,
    scc_of: Mapping[str, frozenset[str]],
    callgraph: CallGraph,
) -> bool:
    """Return True iff ``caller_key`` and ``callee_key`` belong to the same recursive cycle."""
    return callee_key in scc_of.get(caller_key, ()) and callgraph.is_recursive(caller_key)


def _plan_analysis_targets(
    valid_modules: list[ParsedModule],
    callgraph: CallGraph,
    cfg: AnalyzerConfig,
) -> _AnalysisPlan:
    """Compute requested checks and the transitive closure of relied-upon workspace callee checks."""
    scc_of = _build_scc_map(callgraph)
    only_kind_set: frozenset[GuaranteeKind] | None = (
        frozenset(GuaranteeKind(name) for name in cfg.only_guarantees)
        if cfg.only_guarantees
        else None
    )

    requested_keys: set[str] = set()
    requested_kinds: dict[str, frozenset[GuaranteeKind]] = {}
    needed_kinds: dict[str, set[GuaranteeKind]] = {}
    gatekeeper_check_keys: set[str] = set()
    direct_cache: dict[tuple[str, bool], tuple[str, ...]] = {}
    relied_callees: dict[str, tuple[str, ...]] = {}
    roundtrip_callees: dict[str, tuple[str, ...]] = {}
    requires_callees: dict[str, tuple[str, ...]] = {}

    def _get_relied(k: str, *, inc_rt: bool) -> tuple[str, ...]:
        store = roundtrip_callees if inc_rt else relied_callees
        existing = store.get(k)
        if existing is not None:
            return existing
        computed = _collect_relied_upon_callees(
            k,
            callgraph,
            direct_cache,
            infer_private_helpers=cfg.infer_private_helpers,
            include_roundtrip_inverse=inc_rt,
        )
        store[k] = computed
        return computed

    def _get_requires_relied(k: str) -> tuple[str, ...]:
        existing = requires_callees.get(k)
        if existing is not None:
            return existing
        fn_obj, mod_obj = callgraph.functions[k]
        direct = _collect_requires_direct_callees(fn_obj, mod_obj, callgraph)
        if not direct:
            requires_callees[k] = ()
            return ()
        ordered: list[str] = []
        seen: set[str] = set()
        for ck in direct:
            if ck not in seen:
                seen.add(ck)
                ordered.append(ck)
            for sub in _get_relied(ck, inc_rt=False):
                if sub not in seen:
                    seen.add(sub)
                    ordered.append(sub)
        computed = tuple(ordered)
        requires_callees[k] = computed
        return computed

    worklist: deque[tuple[str, GuaranteeKind]] = deque()
    expanded_pairs: set[tuple[str, GuaranteeKind]] = set()
    expanded_gk_keys: set[str] = set()

    for mod in valid_modules:
        for fn in mod.functions:
            if not fn.has_guarantees and not fn.diagnostics:
                continue
            if (
                cfg.only_functions
                and fn.name not in cfg.only_functions
                and fn.qualname not in cfg.only_functions
                and fn.canonical_name not in cfg.only_functions
            ):
                continue
            key = callgraph.key_for_function(fn)
            req_specs = _select_verifiable_specs(fn, allowed_kinds=only_kind_set)
            if not req_specs and not fn.diagnostics:
                continue
            requested_keys.add(key)
            rk = frozenset(g.kind for g in req_specs)
            requested_kinds[key] = rk
            if rk:
                nk = needed_kinds.setdefault(key, set())
                for knd in rk:
                    if knd not in nk:
                        nk.add(knd)
                        worklist.append((key, knd))

    while worklist:
        caller_key, caller_kind = worklist.popleft()
        if (caller_key, caller_kind) in expanded_pairs:
            continue
        expanded_pairs.add((caller_key, caller_kind))
        inc_rt = caller_kind is GuaranteeKind.ROUNDTRIP
        if caller_kind is GuaranteeKind.REQUIRES:
            callees = _get_requires_relied(caller_key)
        elif inc_rt:
            callees = _get_relied(caller_key, inc_rt=True)
        else:
            callees = _get_relied(caller_key, inc_rt=False)
        dep_kinds = _relied_upon_callee_kinds(caller_kind, conservative_smt=True)
        rt_inv_keys: frozenset[str] = frozenset()
        if inc_rt:
            caller_fn, caller_mod = callgraph.functions[caller_key]
            rt_inv_keys = frozenset(
                k
                for k in _resolve_roundtrip_inverse_keys(caller_fn, caller_mod, callgraph)
                if k in callgraph.functions
            )
        for callee_key in callees:
            callee_fn, _ = callgraph.functions[callee_key]
            if callee_fn.has_guarantees or callee_fn.diagnostics or callee_key in rt_inv_keys:
                gatekeeper_check_keys.add(callee_key)
                if callee_key not in expanded_gk_keys:
                    # Expand transitively across relied-upon callees, even through
                    # intermediate callees whose declared kinds are not in dep_kinds.
                    gk_queue: deque[str] = deque([callee_key])
                    expanded_gk_keys.add(callee_key)
                    while gk_queue:
                        gk_cur = gk_queue.popleft()
                        for sub_callee in _get_relied(gk_cur, inc_rt=False):
                            sub_fn, _ = callgraph.functions[sub_callee]
                            if sub_fn.has_guarantees or sub_fn.diagnostics:
                                gatekeeper_check_keys.add(sub_callee)
                                if sub_callee not in expanded_gk_keys:
                                    expanded_gk_keys.add(sub_callee)
                                    gk_queue.append(sub_callee)
            callee_declared = frozenset(
                g.kind for g in callee_fn.guarantees if g.kind not in METADATA_ONLY_KINDS
            )
            matched = callee_declared & dep_kinds
            if (
                caller_kind in _SMT_SUMMARIZING_CALLER_KINDS
                and GuaranteeKind.TERMINATES in callee_declared
                and _in_same_recursive_scc(caller_key, callee_key, scc_of, callgraph)
            ):
                matched = matched | frozenset({GuaranteeKind.TERMINATES})
            if matched:
                ck_set = needed_kinds.setdefault(callee_key, set())
                for ck in matched:
                    if ck not in ck_set:
                        ck_set.add(ck)
                        worklist.append((callee_key, ck))

    return _AnalysisPlan(
        requested_keys=frozenset(requested_keys),
        requested_kinds=requested_kinds,
        needed_kinds={k: frozenset(v) for k, v in needed_kinds.items()},
        gatekeeper_check_keys=frozenset(gatekeeper_check_keys),
        relied_callees=relied_callees,
        roundtrip_callees=roundtrip_callees,
        requires_callees=requires_callees,
    )


def _format_callee_failure_hint(
    caller_res: CheckResult,
    failure: _CalleeFailure,
) -> Hint:
    status_desc = (
        f"{failure.outcome.value} ({failure.reason_code.value})"
        if failure.reason_code is not None
        else failure.outcome.value
    )
    if failure.is_decorator_diag:
        msg = (
            f"Callee `{failure.callee_qualname}` has invalid or shadowed guarantee decorators "
            f"({status_desc})."
        )
        suggestion = (
            f"Fix the decorator diagnostics on `{failure.callee_qualname}` "
            f"so `{caller_res.qualname}`'s `@{caller_res.guarantee}` proof rests on verified contracts."
        )
    elif failure.is_gatekeeper:
        msg = (
            f"Callee `{failure.callee_qualname}` failed verifiable-subset checks "
            f"({status_desc})."
        )
        suggestion = (
            f"Bring `{failure.callee_qualname}` into the verifiable subset "
            f"so `{caller_res.qualname}`'s `@{caller_res.guarantee}` proof rests on verified contracts."
        )
    else:
        msg = (
            f"Assumed contract `@{failure.guarantee_label}` on callee `{failure.callee_qualname}` "
            f"was not verified ({status_desc})."
        )
        suggestion = (
            f"Fix or verify `@{failure.guarantee_label}` on `{failure.callee_qualname}` "
            f"so `{caller_res.qualname}`'s `@{caller_res.guarantee}` proof rests on verified contracts."
        )
    return Hint(
        code=ReasonCode.UNVERIFIED_CALLEE_CONTRACT,
        message=msg,
        location=failure.location,
        suggestion=suggestion,
    )


def _downgrade_unverified_callee_contracts(
    tracked: list[_TrackedResult],
    gatekeeper_failures: Mapping[str, _CalleeFailure],
    plan: _AnalysisPlan,
    callgraph: CallGraph,
) -> None:
    """Fixed-point assume-guarantee pass downgrading callers of unverified workspace callees."""
    scc_of = _build_scc_map(callgraph)
    gk_failures: dict[str, _CalleeFailure] = dict(gatekeeper_failures)
    gk_changed = True
    while gk_changed:
        gk_changed = False
        # Propagate Stage 2 gatekeeper failures across relied-upon callees so callers
        # are downgraded even when intermediate callees have no matching dep_kinds checks.
        for caller_key in sorted(plan.relied_callees):
            if caller_key in gk_failures:
                continue
            for callee_key in plan.relied_callees[caller_key]:
                if callee_key == caller_key:
                    continue
                callee_gk = gk_failures.get(callee_key)
                if callee_gk is not None:
                    gk_failures[caller_key] = callee_gk
                    gk_changed = True
                    break

    changed = True
    while changed:
        changed = False
        by_key_kind: dict[tuple[str, GuaranteeKind], list[CheckResult]] = {}
        for entry in tracked:
            if entry.fn_key is not None and entry.kind is not None:
                by_key_kind.setdefault((entry.fn_key, entry.kind), []).append(entry.result)

        for entry in tracked:
            res = entry.result
            if (
                res.outcome is not Outcome.VERIFIED
                or entry.fn_key is None
                or entry.kind is None
            ):
                continue
            caller_key = entry.fn_key
            caller_kind = entry.kind
            if caller_kind is GuaranteeKind.REQUIRES:
                callees = plan.requires_callees.get(caller_key, ())
            elif caller_kind is GuaranteeKind.ROUNDTRIP:
                callees = plan.roundtrip_callees.get(caller_key, ())
            else:
                callees = plan.relied_callees.get(caller_key, ())
            if not callees:
                continue

            relied_kinds = _relied_upon_callee_kinds(caller_kind, res.proof_basis)
            failures: list[_CalleeFailure] = []
            seen_fail_keys: set[tuple[str, str, str, str | None]] = set()

            def _record_failure(f: _CalleeFailure) -> None:
                dk = f.dedup_key()
                if dk not in seen_fail_keys:
                    seen_fail_keys.add(dk)
                    failures.append(f)

            for callee_key in callees:
                if callee_key not in callgraph.functions:
                    continue
                if (
                    callee_key == caller_key
                    and caller_kind not in _SMT_SUMMARIZING_CALLER_KINDS
                ):
                    continue
                callee_fn, _ = callgraph.functions[callee_key]

                gk_fail = gk_failures.get(callee_key)
                if gk_fail is not None and callee_key != caller_key:
                    _record_failure(gk_fail)
                    continue

                if caller_kind in _SMT_SUMMARIZING_CALLER_KINDS and _in_same_recursive_scc(
                    caller_key, callee_key, scc_of, callgraph
                ):
                    term_specs = callee_fn.get_guarantees(GuaranteeKind.TERMINATES)
                    if not term_specs:
                        _record_failure(
                            _CalleeFailure(
                                callee_qualname=callee_fn.qualname,
                                guarantee_label=GuaranteeKind.TERMINATES.value,
                                outcome=Outcome.INCONCLUSIVE,
                                reason_code=ReasonCode.UNVERIFIED_CALLEE_CONTRACT,
                                location=callee_fn.location,
                            )
                        )
                    else:
                        term_results = by_key_kind.get((callee_key, GuaranteeKind.TERMINATES), ())
                        if not term_results:
                            _record_failure(
                                _CalleeFailure(
                                    callee_qualname=callee_fn.qualname,
                                    guarantee_label=GuaranteeKind.TERMINATES.value,
                                    outcome=Outcome.INCONCLUSIVE,
                                    reason_code=ReasonCode.UNVERIFIED_CALLEE_CONTRACT,
                                    location=term_specs[0].location,
                                )
                            )
                        else:
                            for tr in term_results:
                                if tr.outcome is not Outcome.VERIFIED:
                                    _record_failure(
                                        _CalleeFailure(
                                            callee_qualname=tr.qualname,
                                            guarantee_label=tr.guarantee,
                                            outcome=tr.outcome,
                                            reason_code=tr.reason_code,
                                            location=tr.location,
                                        )
                                    )

                if not relied_kinds:
                    continue

                callee_specs_by_kind: dict[GuaranteeKind, ParsedGuarantee] = {}
                for g in callee_fn.guarantees:
                    if g.kind not in METADATA_ONLY_KINDS and g.kind in relied_kinds:
                        callee_specs_by_kind.setdefault(g.kind, g)

                for ckind, cspec in callee_specs_by_kind.items():
                    c_results = by_key_kind.get((callee_key, ckind), ())
                    if not c_results:
                        _record_failure(
                            _CalleeFailure(
                                callee_qualname=callee_fn.qualname,
                                guarantee_label=ckind.value,
                                outcome=Outcome.INCONCLUSIVE,
                                reason_code=ReasonCode.UNVERIFIED_CALLEE_CONTRACT,
                                location=cspec.location,
                            )
                        )
                        continue
                    for cr in c_results:
                        if cr.outcome is not Outcome.VERIFIED:
                            _record_failure(
                                _CalleeFailure(
                                    callee_qualname=cr.qualname,
                                    guarantee_label=cr.guarantee,
                                    outcome=cr.outcome,
                                    reason_code=cr.reason_code,
                                    location=cr.location,
                                )
                            )

            if failures:
                failures.sort(key=lambda f: (f.callee_qualname, f.guarantee_label))
                hints = tuple(_format_callee_failure_hint(res, f) for f in failures)
                entry.result = CheckResult(
                    function=res.function,
                    qualname=res.qualname,
                    guarantee=res.guarantee,
                    outcome=Outcome.INCONCLUSIVE,
                    proof_basis=ProofBasis.UNPROVEN_SUBSET,
                    reason_code=ReasonCode.UNVERIFIED_CALLEE_CONTRACT,
                    message=f"Cannot verify @{res.guarantee} for `{res.qualname}`: {hints[0].message}",
                    location=res.location,
                    hints=hints,
                    details=res.details,
                )
                changed = True


def _analyze_modules(
    modules: list[ParsedModule],
    cfg: AnalyzerConfig,
    *,
    sibling_dirs: tuple[Path, ...] = (),
    initial_warnings: Sequence[str] = (),
) -> AnalysisReport:
    stubs = StubRegistry.load(
        cli_dirs=cfg.stub_paths,
        project_dirs=cfg.project_stub_paths,
        sibling_dirs=sibling_dirs,
    )
    tracked: list[_TrackedResult] = []
    gatekeeper_failures: dict[str, _CalleeFailure] = {}
    warnings: list[str] = list(initial_warnings)
    missing_stub_names: set[str] = set()

    if stubs.diagnostics:
        for sdiag in stubs.diagnostics:
            _LOG.info("Stub diagnostic: %s", sdiag)
        warnings.append(
            f"Loaded stubs with {len(stubs.diagnostics)} diagnostic(s); "
            "re-run with --verbose for details."
        )

    valid_modules: list[ParsedModule] = []
    for mod in modules:
        for diag in mod.diagnostics:
            tracked.append(
                _TrackedResult(
                    fn_key=None,
                    kind=None,
                    is_requested=True,
                    result=CheckResult(
                        function=diag.function,
                        qualname=diag.function,
                        guarantee="parse",
                        outcome=Outcome.INCONCLUSIVE,
                        proof_basis=ProofBasis.GATEKEEPER_REJECTED,
                        reason_code=diag.code,
                        message=diag.message,
                        location=diag.location,
                        hints=(
                            Hint(
                                code=diag.code,
                                message=diag.message,
                                location=diag.location,
                                suggestion=diag.suggestion,
                            ),
                        ),
                    ),
                )
            )
        if mod.tree is not None and mod.scope is not None:
            valid_modules.append(mod)

    callgraph = CallGraph.build(valid_modules)

    # Collision-safe workspace map: include unique callgraph keys and unambiguous canonical names.
    workspace_funcs: dict[str, ParsedFunction] = {}
    workspace_modules: dict[str, ParsedModule] = {}
    smt_workspace_funcs: dict[str, tuple[ParsedFunction, ParsedModule]] = {}
    for mod in valid_modules:
        for fn in mod.functions:
            if (
                fn.is_rebound_def
                or fn.is_duplicate_def
                or fn.canonical_name in callgraph.canonical_collisions
            ):
                continue
            key = callgraph.key_for_function(fn)
            workspace_funcs[key] = fn
            workspace_modules[key] = mod
            smt_workspace_funcs[key] = (fn, mod)
            workspace_funcs[fn.canonical_name] = fn
            workspace_modules[fn.canonical_name] = mod
            smt_workspace_funcs[fn.canonical_name] = (fn, mod)

    # Stage 3: Build immutable SSA CFG cache once per function for all Stage 4 backends.
    cfgs: dict[str, SSACFG] = {}
    for mod in valid_modules:
        for fn in mod.functions:
            key = callgraph.key_for_function(fn)
            cfgs[key] = lower_to_ssa(fn, mod)

    want_non_blocking = (
        not cfg.only_guarantees or GuaranteeKind.NON_BLOCKING.value in cfg.only_guarantees
    ) and any(
        fn.get_guarantees(GuaranteeKind.NON_BLOCKING) for fn, _ in callgraph.functions.values()
    )
    effect_summaries = compute_effect_summaries(
        callgraph,
        stubs,
        infer_private_helpers=cfg.infer_private_helpers,
        cfgs=cfgs,
        check_non_blocking=want_non_blocking,
    )
    thread_safe_results = check_thread_safe_all(callgraph, cfgs=cfgs, stubs=stubs)
    plan = _plan_analysis_targets(valid_modules, callgraph, cfg)

    for mod in valid_modules:
        for fn in mod.functions:
            key = callgraph.key_for_function(fn)
            needs_gk_only = key in plan.gatekeeper_check_keys
            if not fn.has_guarantees and not fn.diagnostics and not needs_gk_only:
                continue
            fn_is_requested = key in plan.requested_keys
            needed = plan.needed_kinds.get(key, frozenset())
            if not fn_is_requested and not needed and not needs_gk_only:
                continue

            # Always surface shadowed decorator / invalid spec diagnostics once via the
            # synthetic `decorator` entry and short-circuit surviving guarantees so the
            # same diagnostic is not duplicated across every surviving decorator.
            if fn.diagnostics:
                first_diag = fn.diagnostics[0]
                gatekeeper_failures[key] = _CalleeFailure(
                    callee_qualname=fn.qualname,
                    guarantee_label="decorator",
                    outcome=Outcome.INCONCLUSIVE,
                    reason_code=first_diag.code,
                    location=first_diag.location,
                    is_gatekeeper=True,
                    is_decorator_diag=True,
                )
                if fn_is_requested:
                    for diag in fn.diagnostics:
                        tracked.append(
                            _TrackedResult(
                                fn_key=key,
                                kind=None,
                                is_requested=True,
                                result=CheckResult(
                                    function=fn.name,
                                    qualname=fn.qualname,
                                    guarantee="decorator",
                                    outcome=Outcome.INCONCLUSIVE,
                                    proof_basis=ProofBasis.GATEKEEPER_REJECTED,
                                    reason_code=diag.code,
                                    message=diag.message,
                                    location=diag.location,
                                    hints=(
                                        Hint(
                                            code=diag.code,
                                            message=diag.message,
                                            location=diag.location,
                                            suggestion=diag.suggestion,
                                        ),
                                    ),
                                ),
                            )
                        )
                continue

            verifiable_specs = _select_verifiable_specs(fn, allowed_kinds=needed) if needed else []
            if not verifiable_specs and not needs_gk_only:
                continue

            req_kinds_for_fn = plan.requested_kinds.get(key, frozenset())

            # Flag same-scope duplicate, rebound/mutated, or colliding cross-module canonical definitions cleanly.
            if (
                fn.is_duplicate_def
                or fn.is_rebound_def
                or fn.canonical_name in callgraph.canonical_collisions
            ):
                if fn.is_duplicate_def:
                    reason_msg = (
                        f"Duplicate definition of `{fn.qualname}` in module `{mod.module_name}`."
                    )
                    suggestion = (
                        "Ensure each decorated function has a unique qualified/module name "
                        "(add __init__.py files for distinct packages)."
                    )
                elif fn.is_rebound_def:
                    rebind_suffix = (
                        f" at line {fn.rebind_location.line}"
                        if fn.rebind_location is not None
                        else ""
                    )
                    reason_msg = (
                        f"Function `{fn.qualname}` (or its enclosing class) is rebound or mutated "
                        f"in `{mod.module_name}`{rebind_suffix}."
                    )
                    suggestion = (
                        "Do not rebind, delete, or mutate decorated function or enclosing class names."
                    )
                else:
                    reason_msg = (
                        f"Canonical module/function name collision for `{fn.canonical_name}` "
                        "across analyzed files."
                    )
                    suggestion = (
                        "Ensure each decorated function has a unique qualified/module name "
                        "(add __init__.py files for distinct packages)."
                    )
                gatekeeper_failures[key] = _CalleeFailure(
                    callee_qualname=fn.qualname,
                    guarantee_label="gatekeeper",
                    outcome=Outcome.INCONCLUSIVE,
                    reason_code=ReasonCode.INVALID_SPEC,
                    location=fn.location,
                    is_gatekeeper=True,
                )
                hint = Hint(
                    code=ReasonCode.INVALID_SPEC,
                    message=reason_msg,
                    location=fn.location,
                    suggestion=suggestion,
                )
                for g in verifiable_specs:
                    tracked.append(
                        _TrackedResult(
                            fn_key=key,
                            kind=g.kind,
                            is_requested=fn_is_requested and g.kind in req_kinds_for_fn,
                            result=CheckResult(
                                function=fn.name,
                                qualname=fn.qualname,
                                guarantee=g.kind.value,
                                outcome=Outcome.INCONCLUSIVE,
                                proof_basis=ProofBasis.GATEKEEPER_REJECTED,
                                reason_code=ReasonCode.INVALID_SPEC,
                                message=f"Cannot verify @{g.kind.value}: {reason_msg}",
                                location=g.location,
                                hints=(hint,),
                            ),
                        )
                    )
                continue

            fn_cfg = cfgs[key]

            # Stage 2: Verifiable Subset Gatekeeper
            if fn.has_guarantees:
                gate = check_verifiable_subset(
                    fn,
                    mod,
                    stubs,
                    workspace_funcs,
                    workspace_modules=workspace_modules,
                    infer_private_helpers=cfg.infer_private_helpers,
                )
            else:
                from guarantees.analyzer.gatekeeper import GatekeeperResult, _check_fn_recursive

                if mod.scope is None:
                    gate = GatekeeperResult(
                        accepted=False,
                        hints=(
                            Hint(
                                code=ReasonCode.SYNTAX_ERROR,
                                message=f"Missing scope table for module `{mod.module_name}`.",
                                location=fn.location,
                                suggestion="Fix module parse errors before analyzing.",
                            ),
                        ),
                    )
                else:
                    gk_hints: list[Hint] = []
                    gk_missing: list[str] = []
                    _check_fn_recursive(
                        fn=fn,
                        module=mod,
                        scope=mod.scope,
                        stubs=stubs,
                        workspace_funcs=workspace_funcs,
                        workspace_modules=workspace_modules,
                        infer_private_helpers=cfg.infer_private_helpers,
                        is_root=False,
                        visited=set(),
                        hints=gk_hints,
                        missing_callees=gk_missing,
                    )
                    deduped_hints: list[Hint] = []
                    seen_h: set[tuple[ReasonCode, str, int, int, str]] = set()
                    for h in gk_hints:
                        hk = (h.code, h.location.file, h.location.line, h.location.col, h.message)
                        if hk not in seen_h:
                            seen_h.add(hk)
                            deduped_hints.append(h)
                    gate = GatekeeperResult(
                        accepted=len(deduped_hints) == 0,
                        hints=tuple(deduped_hints),
                        missing_callees=tuple(dict.fromkeys(gk_missing)),
                    )

            all_shape_ok, allowlisted_shape_labels = (False, set())
            if not gate.accepted and any(g.kind in _SHAPE_KINDS for g in verifiable_specs):
                all_shape_ok, allowlisted_shape_labels = _find_allowlisted_shape_gate_callees(
                    fn, mod, gate
                )

            all_specs_are_shape = bool(verifiable_specs) and all(
                g.kind in _SHAPE_KINDS for g in verifiable_specs
            )
            if fn_is_requested and gate.missing_callees and not (all_shape_ok and all_specs_are_shape):
                for mc in gate.missing_callees:
                    if all_shape_ok and mc in allowlisted_shape_labels:
                        continue
                    _LOG.info("Missing guarantee/stub for callee %s (in %s)", mc, fn.qualname)
                    missing_stub_names.add(mc)

            if not gate.accepted and not (all_shape_ok and all_specs_are_shape):
                first = gate.hints[0]
                gatekeeper_failures.setdefault(
                    key,
                    _CalleeFailure(
                        callee_qualname=fn.qualname,
                        guarantee_label="gatekeeper",
                        outcome=Outcome.INCONCLUSIVE,
                        reason_code=first.code,
                        location=first.location,
                        is_gatekeeper=True,
                    ),
                )

            if not verifiable_specs:
                continue

            # Evaluate @requires consistency once per function when reachable by any backend.
            req_specs = fn.get_guarantees(GuaranteeKind.REQUIRES)
            req_res: RequiresConsistencyResult | None = None
            req_missing_err: MissingBackendError | None = None
            will_run_any = gate.accepted or (
                all_shape_ok and any(g.kind in _SHAPE_KINDS for g in verifiable_specs)
            )
            if will_run_any and req_specs:
                try:
                    req_res = check_requires_consistency(
                        fn, mod, stubs, timeout_ms=cfg.timeout_ms, cfg=fn_cfg
                    )
                    if fn_is_requested and req_res.status is RequiresStatus.UNSAT and req_res.detail:
                        warnings.append(req_res.detail)
                except MissingBackendError as exc:
                    req_missing_err = exc

            if not gate.accepted:
                all_missing_stub = bool(gate.hints) and all(
                    h.code is ReasonCode.MISSING_CALLEE_SPEC for h in gate.hints
                )
                first = gate.hints[0]
                basis = (
                    ProofBasis.MISSING_STUB
                    if all_missing_stub
                    else ProofBasis.GATEKEEPER_REJECTED
                )
                for g in verifiable_specs:
                    spec_req = fn_is_requested and g.kind in req_kinds_for_fn
                    if g.kind in _SHAPE_KINDS and all_shape_ok:
                        tracked.append(
                            _TrackedResult(
                                fn_key=key,
                                kind=g.kind,
                                is_requested=spec_req,
                                result=_dispatch_single(
                                    fn,
                                    mod,
                                    g,
                                    key,
                                    fn_cfg,
                                    cfgs,
                                    smt_workspace_funcs,
                                    callgraph,
                                    stubs,
                                    effect_summaries,
                                    thread_safe_results,
                                    cfg,
                                    req_res=req_res,
                                    req_missing_err=req_missing_err,
                                ),
                            )
                        )
                        continue
                    tracked.append(
                        _TrackedResult(
                            fn_key=key,
                            kind=g.kind,
                            is_requested=spec_req,
                            result=CheckResult(
                                function=fn.name,
                                qualname=fn.qualname,
                                guarantee=g.kind.value,
                                outcome=Outcome.INCONCLUSIVE,
                                proof_basis=basis,
                                reason_code=first.code,
                                message=f"Cannot verify @{g.kind.value}: {first.message}",
                                location=first.location,
                                hints=gate.hints,
                            ),
                        )
                    )
                continue

            # Stage 4: Dispatch each guarantee to its verification backend
            for g in verifiable_specs:
                spec_req = fn_is_requested and g.kind in req_kinds_for_fn
                tracked.append(
                    _TrackedResult(
                        fn_key=key,
                        kind=g.kind,
                        is_requested=spec_req,
                        result=_dispatch_single(
                            fn,
                            mod,
                            g,
                            key,
                            fn_cfg,
                            cfgs,
                            smt_workspace_funcs,
                            callgraph,
                            stubs,
                            effect_summaries,
                            thread_safe_results,
                            cfg,
                            req_res=req_res,
                            req_missing_err=req_missing_err,
                        ),
                    )
                )

    _downgrade_unverified_callee_contracts(tracked, gatekeeper_failures, plan, callgraph)

    if missing_stub_names:
        sorted_missing = sorted(missing_stub_names)
        preview = ", ".join(sorted_missing[:6])
        extra = f" (+{len(sorted_missing) - 6} more)" if len(sorted_missing) > 6 else ""
        warnings.append(
            f"{len(sorted_missing)} external/unannotated callee(s) lacked guarantees or "
            f".guarantees.pyi stubs: {preview}{extra}."
        )

    final_results = [entry.result for entry in tracked if entry.is_requested]
    return AnalysisReport.create(results=final_results, warnings=warnings)


def _dispatch_single(
    fn: ParsedFunction,
    mod: ParsedModule,
    spec: ParsedGuarantee,
    key: str,
    fn_cfg: SSACFG,
    cfgs: Mapping[str, SSACFG],
    workspace_funcs: Mapping[str, tuple[ParsedFunction, ParsedModule]],
    callgraph: CallGraph,
    stubs: StubRegistry,
    effect_summaries: Mapping[str, EffectSummary],
    thread_safe_results: Mapping[str, CheckResult],
    cfg: AnalyzerConfig,
    *,
    req_res: RequiresConsistencyResult | None = None,
    req_missing_err: MissingBackendError | None = None,
) -> CheckResult:
    kind = spec.kind
    eff = effect_summaries.get(key, EffectSummary())

    try:
        if kind in _EFFECT_KINDS:
            return check_effect_guarantee(fn, kind, spec.location, eff, cfg=fn_cfg)
        if kind is GuaranteeKind.THREAD_SAFE:
            ts_res = thread_safe_results.get(key)
            if ts_res is not None:
                return ts_res
            return CheckResult(
                function=fn.name,
                qualname=fn.qualname,
                guarantee="thread_safe",
                outcome=Outcome.INCONCLUSIVE,
                proof_basis=ProofBasis.UNPROVEN_SUBSET,
                reason_code=ReasonCode.INVALID_SPEC,
                message=f"Cannot verify @thread_safe: no concurrency summary recorded for `{fn.qualname}`.",
                location=spec.location,
            )
        if kind is GuaranteeKind.SANITIZED:
            return check_sanitized(fn, mod, spec, callgraph, stubs, cfg=fn_cfg, cfgs=cfgs)
        if kind is GuaranteeKind.NO_LEAK:
            return check_no_leak(
                fn,
                mod,
                spec,
                callgraph,
                stubs,
                timeout_ms=cfg.timeout_ms,
                bmc_depth=cfg.bmc_depth,
                cfg=fn_cfg,
                cfgs=cfgs,
            )
        if kind is GuaranteeKind.CONSTANT_TIME:
            return check_constant_time(
                fn,
                mod,
                spec,
                callgraph,
                stubs,
                timeout_ms=cfg.timeout_ms,
                bmc_depth=cfg.bmc_depth,
                cfg=fn_cfg,
                cfgs=cfgs,
            )
        if kind is GuaranteeKind.REQUIRES:
            if req_missing_err is not None:
                raise req_missing_err
            resolved_req = (
                req_res
                if req_res is not None
                else check_requires_consistency(fn, mod, stubs, timeout_ms=cfg.timeout_ms, cfg=fn_cfg)
            )
            return _format_requires_result(fn, spec, resolved_req)
        if kind is GuaranteeKind.ENSURES:
            return check_ensures(
                fn,
                mod,
                spec,
                stubs,
                timeout_ms=cfg.timeout_ms,
                bmc_depth=cfg.bmc_depth,
                cfg=fn_cfg,
                cfgs=cfgs,
                workspace_funcs=workspace_funcs,
            )
        if kind is GuaranteeKind.RETURNS:
            return check_returns(
                fn,
                mod,
                spec,
                stubs,
                timeout_ms=cfg.timeout_ms,
                bmc_depth=cfg.bmc_depth,
                cfg=fn_cfg,
                cfgs=cfgs,
                workspace_funcs=workspace_funcs,
            )
        if kind is GuaranteeKind.NO_RAISE:
            return check_no_raise(
                fn,
                mod,
                spec,
                stubs,
                timeout_ms=cfg.timeout_ms,
                bmc_depth=cfg.bmc_depth,
                cfg=fn_cfg,
                cfgs=cfgs,
                workspace_funcs=workspace_funcs,
            )
        if kind is GuaranteeKind.NO_NAN_OR_INF:
            return check_no_nan_or_inf(
                fn,
                mod,
                spec,
                stubs,
                timeout_ms=cfg.timeout_ms,
                bmc_depth=cfg.bmc_depth,
                cfg=fn_cfg,
                cfgs=cfgs,
                workspace_funcs=workspace_funcs,
            )
        if kind is GuaranteeKind.TERMINATES:
            return check_terminates(
                fn,
                mod,
                spec,
                callgraph,
                stubs,
                timeout_ms=cfg.timeout_ms,
                bmc_depth=cfg.bmc_depth,
                cfg=fn_cfg,
                cfgs=cfgs,
            )
        if kind is GuaranteeKind.COMPLEXITY:
            return check_complexity(
                fn,
                mod,
                spec,
                callgraph,
                stubs,
                timeout_ms=cfg.timeout_ms,
                bmc_depth=cfg.bmc_depth,
                cfg=fn_cfg,
                cfgs=cfgs,
            )
        if kind is GuaranteeKind.MAX_MEMORY:
            return check_max_memory(
                fn,
                mod,
                spec,
                callgraph,
                stubs,
                timeout_ms=cfg.timeout_ms,
                bmc_depth=cfg.bmc_depth,
                cfg=fn_cfg,
                cfgs=cfgs,
            )
        if kind is GuaranteeKind.PERCENTILE_COMPLEXITY:
            return check_percentile_complexity(
                fn,
                mod,
                spec,
                callgraph,
                stubs,
                allow_exec=cfg.allow_exec,
                max_steps=cfg.sprt_max_steps,
                timeout_ms=cfg.timeout_ms,
                bmc_depth=cfg.bmc_depth,
                cfg=fn_cfg,
                cfgs=cfgs,
            )
        if kind is GuaranteeKind.IDEMPOTENT:
            return check_idempotent(
                fn,
                mod,
                spec,
                stubs,
                eff,
                timeout_ms=cfg.timeout_ms,
                bmc_depth=cfg.bmc_depth,
                cfg=fn_cfg,
                cfgs=cfgs,
                workspace_funcs=workspace_funcs,
            )
        if kind is GuaranteeKind.MONOTONIC:
            return check_monotonic(
                fn,
                mod,
                spec,
                stubs,
                eff,
                anti=False,
                timeout_ms=cfg.timeout_ms,
                bmc_depth=cfg.bmc_depth,
                cfg=fn_cfg,
                cfgs=cfgs,
                workspace_funcs=workspace_funcs,
            )
        if kind is GuaranteeKind.ANTI_MONOTONIC:
            return check_monotonic(
                fn,
                mod,
                spec,
                stubs,
                eff,
                anti=True,
                timeout_ms=cfg.timeout_ms,
                bmc_depth=cfg.bmc_depth,
                cfg=fn_cfg,
                cfgs=cfgs,
                workspace_funcs=workspace_funcs,
            )
        if kind is GuaranteeKind.ROUNDTRIP:
            return check_roundtrip(
                fn,
                mod,
                spec,
                callgraph,
                stubs,
                eff,
                effect_summaries=effect_summaries,
                timeout_ms=cfg.timeout_ms,
                bmc_depth=cfg.bmc_depth,
                cfg=fn_cfg,
                cfgs=cfgs,
                workspace_funcs=workspace_funcs,
            )
        if kind is GuaranteeKind.PRESERVES_SHAPE:
            return check_preserves_shape(fn, mod, spec, timeout_ms=cfg.timeout_ms, cfg=fn_cfg)
        if kind is GuaranteeKind.BROADCAST_SAFE:
            return check_broadcast_safe(fn, mod, spec, timeout_ms=cfg.timeout_ms, cfg=fn_cfg)
    except MissingBackendError as exc:
        return _missing_backend_result(fn, kind, spec, exc)

    return CheckResult(
        function=fn.name,
        qualname=fn.qualname,
        guarantee=kind.value,
        outcome=Outcome.INCONCLUSIVE,
        proof_basis=ProofBasis.UNPROVEN_SUBSET,
        reason_code=ReasonCode.UNSUPPORTED_CONSTRUCT,
        message=f"Cannot verify @{kind.value}: no backend registered.",
        location=spec.location,
    )
