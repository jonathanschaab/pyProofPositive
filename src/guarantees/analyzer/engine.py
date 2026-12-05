"""Top-level pipeline orchestrator wiring Stages 1–4 into AnalysisReport."""

from __future__ import annotations

import logging
from collections.abc import Sequence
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
from guarantees.analyzer.backends.shapes import check_broadcast_safe, check_preserves_shape
from guarantees.analyzer.backends.smt_relational import (
    check_idempotent,
    check_monotonic,
    check_roundtrip,
)
from guarantees.analyzer.backends.smt_single import (
    check_ensures,
    check_no_nan_or_inf,
    check_no_raise,
    check_requires_consistency,
    check_returns,
)
from guarantees.analyzer.callgraph import CallGraph
from guarantees.analyzer.config import AnalyzerConfig
from guarantees.analyzer.gatekeeper import check_verifiable_subset
from guarantees.analyzer.parser import (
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
)
from guarantees.analyzer.stubs import StubRegistry
from guarantees.specs import GuaranteeKind

_LOG = logging.getLogger(__name__)

_SKIP_DIRS = frozenset({".git", ".venv", "venv", "__pycache__", ".mypy_cache", ".pytest_cache", ".ruff_cache", "build", "dist"})

_METADATA_ONLY_KINDS = frozenset(
    {
        GuaranteeKind.REQUIRES,
        GuaranteeKind.INPUT_DIST,
        GuaranteeKind.SANITIZER,
        GuaranteeKind.SINK,
        GuaranteeKind.IO,
        GuaranteeKind.IMPURE,
        GuaranteeKind.BLOCKING,
        GuaranteeKind.NONDETERMINISTIC,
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
    sibling_dirs = (Path(filename).parent,) if filename != "<string>" and Path(filename).parent.exists() else ()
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
    py_files = _discover_python_files([Path(p) for p in paths])
    modules = [parse_file(f) for f in py_files]
    sibling_dirs = tuple(dict.fromkeys(f.resolve().parent for f in py_files))
    return _analyze_modules(modules, cfg, sibling_dirs=sibling_dirs)


def _discover_python_files(paths: list[Path]) -> list[Path]:
    found: list[Path] = []
    seen: set[Path] = set()
    for p in paths:
        rp = p.resolve()
        if rp.is_file() and rp.suffix == ".py":
            if rp not in seen:
                seen.add(rp)
                found.append(rp)
        elif rp.is_dir():
            for child in sorted(rp.rglob("*.py")):
                if any(part in _SKIP_DIRS for part in child.parts):
                    continue
                rc = child.resolve()
                if rc not in seen:
                    seen.add(rc)
                    found.append(rc)
    return found


def _analyze_modules(
    modules: list[ParsedModule],
    cfg: AnalyzerConfig,
    *,
    sibling_dirs: tuple[Path, ...] = (),
) -> AnalysisReport:
    stubs = StubRegistry.load(
        cli_dirs=cfg.stub_paths,
        project_dirs=cfg.project_stub_paths,
        sibling_dirs=sibling_dirs,
    )
    results: list[CheckResult] = []
    warnings: list[str] = []
    missing_stub_names: list[str] = []

    if stubs.diagnostics:
        warnings.append(
            f"Loaded stubs with {len(stubs.diagnostics)} diagnostic(s); run with INFO logging for details."
        )

    valid_modules: list[ParsedModule] = []
    for mod in modules:
        for diag in mod.diagnostics:
            results.append(
                CheckResult(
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
                )
            )
        if mod.tree is not None and mod.scope is not None:
            valid_modules.append(mod)

    workspace_funcs: dict[str, ParsedFunction] = {
        fn.canonical_name: fn for mod in valid_modules for fn in mod.functions
    }
    callgraph = CallGraph.build(valid_modules)
    effect_summaries = compute_effect_summaries(
        callgraph, stubs, infer_private_helpers=cfg.infer_private_helpers
    )
    thread_safe_results = check_thread_safe_all(callgraph)

    for mod in valid_modules:
        for fn in mod.functions:
            if not fn.has_guarantees and not fn.diagnostics:
                continue
            if cfg.only_functions and fn.name not in cfg.only_functions and fn.qualname not in cfg.only_functions:
                continue

            # Surface shadowed decorators or invalid spec diagnostics even if no valid guarantee survived
            if not fn.has_guarantees and fn.diagnostics:
                for diag in fn.diagnostics:
                    results.append(
                        CheckResult(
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
                        )
                    )
                continue

            verifiable_specs = [
                g for g in fn.guarantees if g.kind not in _METADATA_ONLY_KINDS
            ]
            # If the user ONLY attached @requires, validate its consistency explicitly
            if not verifiable_specs and fn.get_guarantees(GuaranteeKind.REQUIRES):
                verifiable_specs = list(fn.get_guarantees(GuaranteeKind.REQUIRES))

            if cfg.only_guarantees:
                verifiable_specs = [
                    g for g in verifiable_specs if g.kind.value in cfg.only_guarantees
                ]
            if not verifiable_specs:
                continue

            # Stage 2: Verifiable Subset Gatekeeper
            gate = check_verifiable_subset(
                fn,
                mod,
                stubs,
                workspace_funcs,
                infer_private_helpers=cfg.infer_private_helpers,
            )
            if gate.missing_callees:
                for mc in gate.missing_callees:
                    _LOG.info("Missing guarantee/stub for callee %s (in %s)", mc, fn.qualname)
                    if mc not in missing_stub_names:
                        missing_stub_names.append(mc)

            if not gate.accepted:
                # Shape guarantees can run on numpy/torch-like method calls even without full stubs
                # only when every gatekeeper issue is MISSING_CALLEE_SPEC on a known shape op.
                for g in verifiable_specs:
                    if g.kind in (GuaranteeKind.PRESERVES_SHAPE, GuaranteeKind.BROADCAST_SAFE) and _gate_only_shape_calls(gate.hints):
                        results.append(
                            _dispatch_single(
                                fn, mod, g, callgraph, stubs, effect_summaries, thread_safe_results, cfg
                            )
                        )
                        continue
                    first = gate.hints[0]
                    basis = (
                        ProofBasis.MISSING_STUB
                        if first.code is ReasonCode.MISSING_CALLEE_SPEC
                        else ProofBasis.GATEKEEPER_REJECTED
                    )
                    results.append(
                        CheckResult(
                            function=fn.name,
                            qualname=fn.qualname,
                            guarantee=g.kind.value,
                            outcome=Outcome.INCONCLUSIVE,
                            proof_basis=basis,
                            reason_code=first.code,
                            message=f"Cannot verify @{g.kind.value}: {first.message}",
                            location=first.location,
                            hints=gate.hints,
                        )
                    )
                continue

            # Check @requires satisfiability once per function (aggregate vacuity warning)
            if fn.get_guarantees(GuaranteeKind.REQUIRES):
                try:
                    req_warn = check_requires_consistency(fn, mod, stubs, timeout_ms=cfg.timeout_ms)
                    if req_warn is not None:
                        warnings.append(req_warn)
                except MissingBackendError:
                    pass

            # Stage 4: Dispatch each guarantee to its verification backend
            for g in verifiable_specs:
                results.append(
                    _dispatch_single(
                        fn, mod, g, callgraph, stubs, effect_summaries, thread_safe_results, cfg
                    )
                )

    # Single aggregated summary warning for missing stubs (avoid noisy per-item WARNING spam)
    if missing_stub_names:
        preview = ", ".join(sorted(missing_stub_names)[:6])
        extra = f" (+{len(missing_stub_names) - 6} more)" if len(missing_stub_names) > 6 else ""
        warnings.append(
            f"{len(missing_stub_names)} external/unannotated callee(s) lacked guarantees or "
            f".guarantees.pyi stubs: {preview}{extra}."
        )

    return AnalysisReport.create(results=results, warnings=warnings)


def _gate_only_shape_calls(hints: tuple[Hint, ...]) -> bool:
    return bool(hints) and all(
        h.code in (ReasonCode.MISSING_CALLEE_SPEC, ReasonCode.DYNAMIC_CALL) for h in hints
    )


def _dispatch_single(
    fn: ParsedFunction,
    mod: ParsedModule,
    spec: ParsedGuarantee,
    callgraph: CallGraph,
    stubs: StubRegistry,
    effect_summaries: dict[str, EffectSummary],
    thread_safe_results: dict[str, CheckResult],
    cfg: AnalyzerConfig,
) -> CheckResult:
    kind = spec.kind
    key = fn.canonical_name
    eff = effect_summaries.get(key, EffectSummary())

    try:
        if kind in _EFFECT_KINDS:
            return check_effect_guarantee(fn, kind, spec.location, eff)
        if kind is GuaranteeKind.THREAD_SAFE:
            return thread_safe_results[key]
        if kind is GuaranteeKind.SANITIZED:
            return check_sanitized(fn, mod, spec, callgraph, stubs)
        if kind is GuaranteeKind.NO_LEAK:
            return check_no_leak(fn, mod, spec, callgraph, stubs, timeout_ms=cfg.timeout_ms)
        if kind is GuaranteeKind.CONSTANT_TIME:
            return check_constant_time(fn, mod, spec, callgraph, stubs, timeout_ms=cfg.timeout_ms)
        if kind is GuaranteeKind.REQUIRES:
            warn = check_requires_consistency(fn, mod, stubs, timeout_ms=cfg.timeout_ms)
            if warn is not None:
                return CheckResult(
                    function=fn.name,
                    qualname=fn.qualname,
                    guarantee="requires",
                    outcome=Outcome.REFUTED,
                    proof_basis=ProofBasis.COUNTEREXAMPLE_SMT,
                    reason_code=ReasonCode.INVALID_SPEC,
                    message=warn,
                    location=spec.location,
                )
            return CheckResult(
                function=fn.name,
                qualname=fn.qualname,
                guarantee="requires",
                outcome=Outcome.VERIFIED,
                proof_basis=ProofBasis.DEDUCTIVE_SMT,
                message=f"Verified @requires precondition on `{fn.qualname}` is satisfiable.",
                location=spec.location,
            )
        if kind is GuaranteeKind.ENSURES:
            return check_ensures(
                fn, mod, spec, stubs, timeout_ms=cfg.timeout_ms, bmc_depth=cfg.bmc_depth
            )
        if kind is GuaranteeKind.RETURNS:
            return check_returns(
                fn, mod, spec, stubs, timeout_ms=cfg.timeout_ms, bmc_depth=cfg.bmc_depth
            )
        if kind is GuaranteeKind.NO_RAISE:
            return check_no_raise(
                fn, mod, spec, stubs, timeout_ms=cfg.timeout_ms, bmc_depth=cfg.bmc_depth
            )
        if kind is GuaranteeKind.NO_NAN_OR_INF:
            return check_no_nan_or_inf(
                fn, mod, spec, stubs, timeout_ms=cfg.timeout_ms, bmc_depth=cfg.bmc_depth
            )
        if kind is GuaranteeKind.TERMINATES:
            return check_terminates(
                fn, mod, spec, callgraph, stubs, timeout_ms=cfg.timeout_ms, bmc_depth=cfg.bmc_depth
            )
        if kind is GuaranteeKind.COMPLEXITY:
            return check_complexity(
                fn, mod, spec, callgraph, stubs, timeout_ms=cfg.timeout_ms, bmc_depth=cfg.bmc_depth
            )
        if kind is GuaranteeKind.MAX_MEMORY:
            return check_max_memory(
                fn, mod, spec, callgraph, stubs, timeout_ms=cfg.timeout_ms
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
            )
        if kind is GuaranteeKind.IDEMPOTENT:
            return check_idempotent(
                fn, mod, spec, stubs, eff, timeout_ms=cfg.timeout_ms, bmc_depth=cfg.bmc_depth
            )
        if kind is GuaranteeKind.MONOTONIC:
            return check_monotonic(
                fn, mod, spec, stubs, eff, anti=False, timeout_ms=cfg.timeout_ms, bmc_depth=cfg.bmc_depth
            )
        if kind is GuaranteeKind.ANTI_MONOTONIC:
            return check_monotonic(
                fn, mod, spec, stubs, eff, anti=True, timeout_ms=cfg.timeout_ms, bmc_depth=cfg.bmc_depth
            )
        if kind is GuaranteeKind.ROUNDTRIP:
            return check_roundtrip(
                fn, mod, spec, callgraph, stubs, eff, timeout_ms=cfg.timeout_ms, bmc_depth=cfg.bmc_depth
            )
        if kind is GuaranteeKind.PRESERVES_SHAPE:
            return check_preserves_shape(fn, mod, spec, timeout_ms=cfg.timeout_ms)
        if kind is GuaranteeKind.BROADCAST_SAFE:
            return check_broadcast_safe(fn, mod, spec, timeout_ms=cfg.timeout_ms)
    except MissingBackendError as exc:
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
