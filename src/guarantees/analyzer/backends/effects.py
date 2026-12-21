"""Call-graph effect checker over SSA CFGs for @pure, @read_only, @no_io, @non_blocking, and @deterministic."""

from __future__ import annotations

import ast
from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass, field

from guarantees.analyzer.callgraph import CallGraph
from guarantees.analyzer.exceptions_hierarchy import BUILTIN_EXCEPTION_NAMES, normalize_exc_name
from guarantees.analyzer.ir import (
    AssertInstr,
    AssignInstr,
    AttrSetInstr,
    AugAssignInstr,
    BranchInstr,
    DeleteInstr,
    ExceptMatchInstr,
    ExprInstr,
    ForIterStepInstr,
    FuncOrClassDefInstr,
    ImportInstr,
    IndexSetInstr,
    JumpInstr,
    LoopIR,
    MatchCaseInstr,
    PhiInstr,
    RaiseInstr,
    ReturnInstr,
    ScopeDeclInstr,
    SSACFG,
    StaticType,
    TryPopInstr,
    TryPushInstr,
    UnpackAssignInstr,
    UnpackTarget,
    UnsupportedStmtInstr,
    WithEnterInstr,
    WithExitInstr,
    BoolType,
    BytesType,
    FloatType,
    FrozenSetType,
    IntType,
    NoneType,
    SetType,
    StrType,
    TupleType,
)
from guarantees.analyzer.lowering import lower_to_ssa
from guarantees.analyzer.parser import ParsedFunction, ParsedGuarantee, ParsedModule
from guarantees.analyzer.results import (
    CheckResult,
    Counterexample,
    Hint,
    MissingBackendError,
    Outcome,
    ProofBasis,
    ReasonCode,
    SourceLocation,
)
from guarantees.analyzer.scope import ModuleScope, ScopeInfo, collect_target_names, extract_attr_chain
from guarantees.analyzer.stubs import StubEntry, StubRegistry, format_stub_hint
from guarantees.specs import GuaranteeKind

_RECEIVER_ONLY_MUTATORS: frozenset[str] = frozenset(
    {
        *(f"{t}.{m}" for t in ("list", "builtins.list") for m in (
            "append", "extend", "pop", "insert", "remove", "clear", "sort", "reverse",
        )),
        *(f"{t}.{m}" for t in ("dict", "builtins.dict") for m in (
            "update", "pop", "popitem", "clear", "setdefault",
        )),
        *(f"{t}.{m}" for t in ("set", "builtins.set") for m in (
            "add", "discard", "remove", "pop", "clear", "update",
            "intersection_update", "difference_update", "symmetric_difference_update",
        )),
        *(f"{t}.{m}" for t in ("bytearray", "builtins.bytearray") for m in (
            "append", "extend", "pop", "insert", "remove", "clear", "reverse",
        )),
    }
)

_FRESH_PRIMITIVE_CALLS: Mapping[str, str] = {
    "builtins.int": "int",
    "builtins.float": "float",
    "builtins.bool": "bool",
    "builtins.complex": "complex",
    "builtins.str": "str",
    "builtins.bytes": "bytes",
    "builtins.len": "int",
    "builtins.abs": "float",
    "builtins.all": "bool",
    "builtins.any": "bool",
    "builtins.round": "float",
    "builtins.ord": "int",
    "builtins.chr": "str",
    "builtins.repr": "str",
    "builtins.ascii": "str",
    "builtins.bin": "str",
    "builtins.hex": "str",
    "builtins.oct": "str",
    "builtins.isinstance": "bool",
    "builtins.issubclass": "bool",
    "builtins.callable": "bool",
    "builtins.id": "int",
    "builtins.hash": "int",
}

_FRESH_SHALLOW_CONSTRUCTORS: Mapping[str, str] = {
    "builtins.list": "list",
    "builtins.dict": "dict",
    "builtins.set": "set",
    "builtins.frozenset": "frozenset",
    "builtins.tuple": "tuple",
    "builtins.bytearray": "bytearray",
    "builtins.sorted": "list",
    "builtins.reversed": "iterator",
    "builtins.enumerate": "iterator",
    "builtins.zip": "iterator",
    "list.copy": "list",
    "builtins.list.copy": "list",
    "dict.copy": "dict",
    "builtins.dict.copy": "dict",
    "set.copy": "set",
    "builtins.set.copy": "set",
    "frozenset.copy": "frozenset",
    "builtins.frozenset.copy": "frozenset",
    "bytearray.copy": "bytearray",
    "builtins.bytearray.copy": "bytearray",
}

_SET_RETURNING_METHODS: frozenset[str] = frozenset(
    {"copy", "union", "intersection", "difference", "symmetric_difference"}
)

_SET_ORDER_SENSITIVE_CALLS: frozenset[str] = frozenset(
    {
        "builtins.list",
        "builtins.tuple",
        "builtins.str",
        "builtins.repr",
        "builtins.ascii",
        "builtins.iter",
        "builtins.enumerate",
        "builtins.zip",
        "builtins.reversed",
        "builtins.map",
        "builtins.filter",
        "str.join",
        "builtins.str.join",
        "list.extend",
        "builtins.list.extend",
    }
)

_IMMUTABLE_TYPE_NAMES: frozenset[str] = frozenset(
    {
        "int",
        "builtins.int",
        "float",
        "builtins.float",
        "bool",
        "builtins.bool",
        "str",
        "builtins.str",
        "bytes",
        "builtins.bytes",
        "tuple",
        "builtins.tuple",
        "Tuple",
        "typing.Tuple",
        "frozenset",
        "builtins.frozenset",
        "FrozenSet",
        "typing.FrozenSet",
        "complex",
        "builtins.complex",
        "None",
        "NoneType",
        "types.NoneType",
    }
)

_SET_TYPE_NAMES: frozenset[str] = frozenset(
    {
        "set",
        "builtins.set",
        "Set",
        "typing.Set",
        "collections.abc.Set",
        "collections.abc.MutableSet",
        "frozenset",
        "builtins.frozenset",
        "FrozenSet",
        "typing.FrozenSet",
    }
)

_BLOCKING_LOCK_TYPES: frozenset[str] = frozenset(
    {
        "threading.Lock",
        "threading.RLock",
        "threading.Semaphore",
        "threading.BoundedSemaphore",
        "threading.Condition",
        "threading.Event",
        "threading.Barrier",
        "multiprocessing.Lock",
        "multiprocessing.RLock",
        "multiprocessing.Semaphore",
    }
)

_STDLIB_IMMUTABLE_CONSTANTS: frozenset[str] = frozenset(
    {
        "math.pi",
        "math.e",
        "math.tau",
        "math.inf",
        "math.nan",
        "cmath.pi",
        "cmath.e",
        "cmath.tau",
        "cmath.inf",
        "cmath.nan",
        "string.ascii_letters",
        "string.ascii_lowercase",
        "string.ascii_uppercase",
        "string.digits",
        "string.hexdigits",
        "string.octdigits",
        "string.punctuation",
        "string.whitespace",
        "string.printable",
    }
)

from guarantees.analyzer.cost_model import CALLBACK_KWARGS as _CALLBACK_KWARGS

_YIELDING_ASYNC_STUBS: frozenset[str] = frozenset(
    {
        "asyncio.sleep",
        "asyncio.gather",
        "asyncio.wait_for",
    }
)

_NON_BLOCKING_CONST_FOR_LIMIT = 1024
_MAX_SCC_ITERATIONS_CAP = 256
_MAX_WORKLIST_FACTOR = 24
_MIN_WORKLIST_STEPS = 128


@dataclass(frozen=True, slots=True)
class AliasOrigin:
    """Abstract ownership tag for alias-aware mutation tracking."""

    kind: str  # "param" | "vararg" | "kwarg" | "global" | "nonlocal" | "local" | "unknown"
    name: str


_FRESH_LOCAL = AliasOrigin("local", "<const>")


@dataclass(frozen=True, slots=True)
class ValueOrigins:
    """Separated shallow container ownership and nested element ownership."""

    shallow: frozenset[AliasOrigin] = field(default_factory=lambda: frozenset({_FRESH_LOCAL}))
    deep: frozenset[AliasOrigin] = field(default_factory=frozenset)
    is_set: bool = False
    inferred_type: str | None = None

    def all_origins(self) -> frozenset[AliasOrigin]:
        return self.shallow | self.deep

    def join(self, other: ValueOrigins) -> ValueOrigins:
        if self == other:
            return self
        merged_type = self.inferred_type if self.inferred_type == other.inferred_type else None
        return ValueOrigins(
            shallow=self.shallow | other.shallow,
            deep=self.deep | other.deep,
            is_set=self.is_set or other.is_set,
            inferred_type=merged_type,
        )


def _fresh_primitive(type_name: str | None = None) -> ValueOrigins:
    return ValueOrigins(
        shallow=frozenset({_FRESH_LOCAL}),
        deep=frozenset(),
        is_set=False,
        inferred_type=type_name,
    )


def _unknown_value(label: str) -> ValueOrigins:
    unk = frozenset({AliasOrigin("unknown", label)})
    return ValueOrigins(shallow=unk, deep=unk, is_set=False, inferred_type=None)


@dataclass(frozen=True)
class EffectWitness:
    """Concrete static witness explaining an effect or unknown stop."""

    code: ReasonCode
    message: str
    location: SourceLocation
    call_chain: tuple[str, ...] = ()
    suggestion: str = ""

    def dedup_key(self) -> tuple[str, str, int, int, str]:
        return (
            self.code.value,
            self.location.file,
            self.location.line,
            self.location.col,
            self.message,
        )


@dataclass
class EffectSummary:
    """Computed inter-procedural effect summary for one function."""

    reads_global: list[EffectWitness] = field(default_factory=list)
    writes_global: list[EffectWitness] = field(default_factory=list)
    reads_nonlocal: list[EffectWitness] = field(default_factory=list)
    writes_nonlocal: list[EffectWitness] = field(default_factory=list)
    mutates_param: dict[int, EffectWitness] = field(default_factory=dict)
    mutates_param_deep: set[int] = field(default_factory=set)
    mutates_vararg: bool = False
    mutates_kwarg: bool = False
    performs_io: list[EffectWitness] = field(default_factory=list)
    is_impure: list[EffectWitness] = field(default_factory=list)
    is_blocking: list[EffectWitness] = field(default_factory=list)
    is_nondeterministic: list[EffectWitness] = field(default_factory=list)
    infinite_cpu_loop: list[EffectWitness] = field(default_factory=list)
    unbounded_cpu_loop: list[EffectWitness] = field(default_factory=list)
    mutates_unknown_owner: list[EffectWitness] = field(default_factory=list)
    unknown_purity: list[EffectWitness] = field(default_factory=list)
    unknown_read_only: list[EffectWitness] = field(default_factory=list)
    unknown_no_io: list[EffectWitness] = field(default_factory=list)
    unknown_non_blocking: list[EffectWitness] = field(default_factory=list)
    unknown_deterministic: list[EffectWitness] = field(default_factory=list)
    always_yields: bool = False
    return_origins: ValueOrigins = field(
        default_factory=lambda: ValueOrigins(shallow=frozenset(), deep=frozenset())
    )

    @property
    def unknown_effects(self) -> list[EffectWitness]:
        """Deduplicated union of all per-guarantee unknown effect witnesses."""
        seen: set[tuple[str, str, int, int, str]] = set()
        merged: list[EffectWitness] = []
        for bucket in (
            self.unknown_purity,
            self.unknown_read_only,
            self.unknown_no_io,
            self.unknown_non_blocking,
            self.unknown_deterministic,
        ):
            for w in bucket:
                k = w.dedup_key()
                if k not in seen:
                    seen.add(k)
                    merged.append(w)
        return merged

    @property
    def mutated_param_indices(self) -> frozenset[int]:
        """Return all 0-based explicit parameter indices mutated by this function."""
        return frozenset(self.mutates_param.keys())

    def add_all_unknown(self, witness: EffectWitness) -> None:
        """Record ``witness`` in every per-guarantee unknown bucket."""
        _add_once(self.unknown_purity, witness)
        _add_once(self.unknown_read_only, witness)
        _add_once(self.unknown_no_io, witness)
        _add_once(self.unknown_non_blocking, witness)
        _add_once(self.unknown_deterministic, witness)

    def fingerprint(self) -> tuple[object, ...]:
        """Exact structural fingerprint for fixed-point convergence checks."""
        def _keys(items: list[EffectWitness]) -> tuple[tuple[str, str, int, int, str], ...]:
            return tuple(sorted({w.dedup_key() for w in items}))

        return (
            _keys(self.reads_global),
            _keys(self.writes_global),
            _keys(self.reads_nonlocal),
            _keys(self.writes_nonlocal),
            tuple(sorted((i, w.dedup_key()) for i, w in self.mutates_param.items())),
            tuple(sorted(self.mutates_param_deep)),
            self.mutates_vararg,
            self.mutates_kwarg,
            _keys(self.performs_io),
            _keys(self.is_impure),
            _keys(self.is_blocking),
            _keys(self.is_nondeterministic),
            _keys(self.infinite_cpu_loop),
            _keys(self.unbounded_cpu_loop),
            _keys(self.mutates_unknown_owner),
            _keys(self.unknown_purity),
            _keys(self.unknown_read_only),
            _keys(self.unknown_no_io),
            _keys(self.unknown_non_blocking),
            _keys(self.unknown_deterministic),
            self.always_yields,
            tuple(sorted((o.kind, o.name) for o in self.return_origins.shallow)),
            tuple(sorted((o.kind, o.name) for o in self.return_origins.deep)),
            self.return_origins.is_set,
            self.return_origins.inferred_type,
        )


def _add_once(bucket: list[EffectWitness], witness: EffectWitness) -> None:
    key = witness.dedup_key()
    if not any(w.dedup_key() == key for w in bucket):
        bucket.append(witness)


@dataclass(frozen=True, slots=True)
class _DescriptorIndex:
    """Lookup tables for workspace @property getters, setters, and deleters."""

    getters: Mapping[tuple[str, str, str], str]  # (module_name, cls, prop) -> callgraph key
    setters: Mapping[tuple[str, str, str], str]
    deleters: Mapping[tuple[str, str, str], str]
    modules_by_name: Mapping[str, ParsedModule]


def _build_descriptor_index(callgraph: CallGraph) -> _DescriptorIndex:
    getters: dict[tuple[str, str, str], str] = {}
    setters: dict[tuple[str, str, str], str] = {}
    deleters: dict[tuple[str, str, str], str] = {}
    modules_by_name: dict[str, ParsedModule] = {}

    for key, (fn, mod) in callgraph.functions.items():
        modules_by_name.setdefault(mod.module_name, mod)
        if not fn.is_method or fn.enclosing_class is None or mod.scope is None:
            continue
        cls_sid = mod.scope.class_scope_ids.get(fn.enclosing_class, mod.scope.module_scope_id)
        for dec in fn.node.decorator_list:
            chain = extract_attr_chain(dec)
            if chain is None:
                continue
            joined = ".".join(chain)
            if joined in ("property", "builtins.property"):
                if mod.scope.is_builtin_shadowed("property", cls_sid) is None:
                    getters[(mod.module_name, fn.enclosing_class, fn.name)] = key
            elif len(chain) == 2 and chain[1] == "setter":
                setters[(mod.module_name, fn.enclosing_class, chain[0])] = key
            elif len(chain) == 2 and chain[1] == "deleter":
                deleters[(mod.module_name, fn.enclosing_class, chain[0])] = key

    return _DescriptorIndex(
        getters=getters,
        setters=setters,
        deleters=deleters,
        modules_by_name=modules_by_name,
    )


def compute_effect_summaries(
    callgraph: CallGraph,
    stubs: StubRegistry,
    *,
    infer_private_helpers: bool = True,
    cfgs: Mapping[str, SSACFG] | None = None,
    check_non_blocking: bool | None = None,
) -> dict[str, EffectSummary]:
    """Compute bottom-up fixed-point effect summaries across all workspace functions."""
    if check_non_blocking is None:
        check_non_blocking = any(
            fn.get_guarantees(GuaranteeKind.NON_BLOCKING) for fn, _ in callgraph.functions.values()
        )
    summaries: dict[str, EffectSummary] = {k: EffectSummary() for k in callgraph.functions}
    cfg_cache: dict[str, SSACFG] = dict(cfgs) if cfgs is not None else {}
    term_cache: dict[str, CheckResult | None] = {}
    descriptors = _build_descriptor_index(callgraph)

    def _get_cfg(key: str, fn: ParsedFunction, mod: ParsedModule) -> SSACFG:
        existing = cfg_cache.get(key)
        if existing is not None:
            return existing
        built = lower_to_ssa(fn, mod)
        cfg_cache[key] = built
        return built

    for scc in callgraph.tarjan_scc(include_deferred=True):
        max_iters = min(_MAX_SCC_ITERATIONS_CAP, max(32, len(scc) * 2 + 8))
        changed = True
        iterations = 0
        while changed and iterations < max_iters:
            changed = False
            iterations += 1
            for key in scc:
                fn, mod = callgraph.functions[key]
                prev_fp = summaries[key].fingerprint()
                fn_cfg = _get_cfg(key, fn, mod) if mod.scope is not None else None
                new_sum = _analyze_single_function(
                    fn_key=key,
                    fn=fn,
                    mod=mod,
                    cfg=fn_cfg,
                    callgraph=callgraph,
                    summaries=summaries,
                    stubs=stubs,
                    infer_private_helpers=infer_private_helpers,
                    descriptors=descriptors,
                    term_cache=term_cache,
                    check_non_blocking=check_non_blocking,
                )
                summaries[key] = new_sum
                if new_sum.fingerprint() != prev_fp:
                    changed = True

        if changed:
            for key in scc:
                fn, _ = callgraph.functions[key]
                w = EffectWitness(
                    code=ReasonCode.SOLVER_UNKNOWN,
                    message=(
                        f"inter-procedural effect summary for recursive group containing "
                        f"`{fn.qualname}` did not converge within {max_iters} iterations"
                    ),
                    location=fn.location,
                    suggestion="Break large mutual recursion cycles or add explicit effect decorators.",
                )
                summaries[key].add_all_unknown(w)
                summaries[key].return_origins = summaries[key].return_origins.join(
                    _unknown_value(fn.qualname)
                )

    return summaries


def check_effect_guarantee(
    fn: ParsedFunction,
    kind: GuaranteeKind,
    loc: SourceLocation,
    summary: EffectSummary,
    *,
    cfg: SSACFG | None = None,
) -> CheckResult:
    """Produce a tri-state :class:`CheckResult` for an effect guarantee using ``summary``."""
    del cfg  # Accepted for uniform backend signature; summary is lowered from SSACFG.
    gname = kind.value

    if kind is GuaranteeKind.NON_BLOCKING and not fn.is_async:
        return CheckResult(
            function=fn.name,
            qualname=fn.qualname,
            guarantee=gname,
            outcome=Outcome.REFUTED,
            proof_basis=ProofBasis.COUNTEREXAMPLE_STATIC,
            reason_code=ReasonCode.NOT_ASYNC_FUNCTION,
            message=f"Refuted @non_blocking: `{fn.qualname}` is a synchronous `def`, not `async def`.",
            location=loc,
            hints=(
                Hint(
                    code=ReasonCode.NOT_ASYNC_FUNCTION,
                    message="@non_blocking applies to `async def` functions.",
                    location=loc,
                    suggestion=f"Change `def {fn.name}` to `async def {fn.name}`.",
                ),
            ),
        )

    violations: list[EffectWitness] = []
    inconclusives: list[EffectWitness] = []

    if kind is GuaranteeKind.PURE:
        violations.extend(summary.performs_io)
        violations.extend(summary.writes_global)
        violations.extend(summary.writes_nonlocal)
        violations.extend(summary.mutates_param.values())
        violations.extend(summary.reads_global)
        violations.extend(summary.reads_nonlocal)
        violations.extend(summary.is_nondeterministic)
        violations.extend(summary.is_impure)
        inconclusives.extend(summary.mutates_unknown_owner)
        inconclusives.extend(summary.unknown_purity)
    elif kind is GuaranteeKind.READ_ONLY:
        violations.extend(summary.performs_io)
        violations.extend(summary.writes_global)
        violations.extend(summary.writes_nonlocal)
        violations.extend(summary.mutates_param.values())
        violations.extend(summary.is_impure)
        inconclusives.extend(summary.mutates_unknown_owner)
        inconclusives.extend(summary.unknown_read_only)
    elif kind is GuaranteeKind.NO_IO:
        violations.extend(summary.performs_io)
        inconclusives.extend(summary.unknown_no_io)
    elif kind is GuaranteeKind.NON_BLOCKING:
        violations.extend(summary.is_blocking)
        violations.extend(summary.infinite_cpu_loop)
        inconclusives.extend(summary.unbounded_cpu_loop)
        inconclusives.extend(summary.unknown_non_blocking)
    elif kind is GuaranteeKind.DETERMINISTIC:
        violations.extend(summary.is_nondeterministic)
        violations.extend(summary.performs_io)
        violations.extend(summary.reads_global)
        violations.extend(summary.writes_global)
        violations.extend(summary.reads_nonlocal)
        violations.extend(summary.writes_nonlocal)
        violations.extend(summary.is_impure)
        inconclusives.extend(summary.mutates_unknown_owner)
        inconclusives.extend(summary.unknown_deterministic)

    if violations:
        first = violations[0]
        chain = first.call_chain or (fn.qualname,)
        return CheckResult(
            function=fn.name,
            qualname=fn.qualname,
            guarantee=gname,
            outcome=Outcome.REFUTED,
            proof_basis=ProofBasis.COUNTEREXAMPLE_STATIC,
            reason_code=first.code,
            message=f"Refuted @{gname}: {first.message} (line {first.location.line}).",
            location=first.location,
            counterexample=Counterexample(branch_path=chain),
        )

    if inconclusives:
        hints = tuple(
            Hint(
                code=w.code,
                message=w.message,
                location=w.location,
                suggestion=w.suggestion or "Annotate the callee or loop to allow static proof.",
            )
            for w in inconclusives
        )
        first = inconclusives[0]
        if first.code is ReasonCode.MISSING_BACKEND:
            basis = ProofBasis.MISSING_BACKEND
        elif first.code is ReasonCode.MISSING_CALLEE_SPEC:
            basis = ProofBasis.MISSING_STUB
        else:
            basis = ProofBasis.UNPROVEN_SUBSET
        return CheckResult(
            function=fn.name,
            qualname=fn.qualname,
            guarantee=gname,
            outcome=Outcome.INCONCLUSIVE,
            proof_basis=basis,
            reason_code=first.code,
            message=f"Cannot verify @{gname}: {first.message} (line {first.location.line}).",
            location=first.location,
            hints=hints,
        )

    return CheckResult(
        function=fn.name,
        qualname=fn.qualname,
        guarantee=gname,
        outcome=Outcome.VERIFIED,
        proof_basis=ProofBasis.DEDUCTIVE_EFFECT,
        message=f"Verified @{gname} for `{fn.qualname}`.",
        location=loc,
    )


# ---------------------------------------------------------------------------
# Flow-sensitive SSACFG state and helpers
# ---------------------------------------------------------------------------


def _static_type_name(typ: StaticType | None) -> str | None:
    if isinstance(typ, BoolType):
        return "bool"
    if isinstance(typ, IntType):
        return "int"
    if isinstance(typ, FloatType):
        return "float"
    if isinstance(typ, StrType):
        return "str"
    if isinstance(typ, BytesType):
        return "bytes"
    if isinstance(typ, NoneType):
        return "None"
    if isinstance(typ, TupleType):
        return "tuple"
    if isinstance(typ, FrozenSetType):
        return "frozenset"
    if isinstance(typ, SetType):
        return "set"
    return None


def _normalize_type_str(raw: str | None, scope: ModuleScope, scope_id: int) -> str | None:
    if not raw:
        return None
    parts = raw.split(".")
    ref = scope.resolve_name(parts[0], scope_id)
    if ref.kind == "import" and ref.canonical is not None:
        return ".".join([ref.canonical, *parts[1:]])
    if raw in ("List", "typing.List"):
        return "list"
    if raw in ("Dict", "typing.Dict"):
        return "dict"
    if raw in ("Set", "typing.Set", "collections.abc.Set", "collections.abc.MutableSet"):
        return "set"
    if raw in ("FrozenSet", "typing.FrozenSet"):
        return "frozenset"
    if raw in ("Tuple", "typing.Tuple"):
        return "tuple"
    if raw.startswith("builtins."):
        return raw[len("builtins.") :]
    return raw


def _is_set_type_name(tname: str | None) -> bool:
    return tname is not None and tname in _SET_TYPE_NAMES


def _is_immutable_type_name(tname: str | None) -> bool:
    return tname is not None and tname in _IMMUTABLE_TYPE_NAMES


def _const_type_name(value: object) -> str | None:
    if value is None:
        return "None"
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, int):
        return "int"
    if isinstance(value, float):
        return "float"
    if isinstance(value, complex):
        return "complex"
    if isinstance(value, str):
        return "str"
    if isinstance(value, bytes):
        return "bytes"
    return None


def _is_type_check_builtin(canonical: str | None) -> bool:
    return canonical in ("builtins.isinstance", "builtins.issubclass")


def _params_with_defaults(fn: ParsedFunction) -> set[int]:
    """Return 0-based explicit parameter indices (matching ``fn.param_names()``) that have defaults."""
    args = fn.node.args
    pos_all = [*args.posonlyargs, *args.args]
    out: set[int] = set()
    n_pos = len(pos_all)
    n_def = len(args.defaults)
    for i in range(n_pos - n_def, n_pos):
        if i >= 0:
            out.add(i)
    for kw_i, kw_def in enumerate(args.kw_defaults):
        if kw_def is not None:
            out.add(n_pos + kw_i)
    return out


def _is_unbound_type_call(
    call: ast.Call, scope: ModuleScope, scope_id: int
) -> bool:
    """Return True when ``call.func`` is ``Type.method`` invoking an unbound descriptor."""
    if not isinstance(call.func, ast.Attribute):
        return False
    base = call.func.value
    if isinstance(base, ast.Name):
        bref = scope.resolve_name(base.id, scope_id)
        if bref.kind == "builtin" and bref.canonical in {
            "builtins.list",
            "builtins.dict",
            "builtins.set",
            "builtins.frozenset",
            "builtins.tuple",
            "builtins.bytearray",
            "builtins.str",
            "builtins.bytes",
        }:
            return True
        if bref.kind == "global" and base.id in scope.class_scope_ids:
            return True
    chain = extract_attr_chain(base)
    if chain is not None and len(chain) == 2:
        rref = scope.resolve_name(chain[0], scope_id)
        if rref.canonical == "builtins" and chain[1] in {
            "list", "dict", "set", "frozenset", "tuple", "bytearray", "str", "bytes",
        }:
            return True
    return False


def _stub_unbound_method_call(
    call: ast.Call, stub: StubEntry, scope: ModuleScope, scope_id: int
) -> bool:
    """Return True when calling a stubbed class method unbound via its class name."""
    if not stub.function.is_method or not isinstance(call.func, ast.Attribute):
        return False
    if _is_unbound_type_call(call, scope, scope_id):
        return True
    chain = extract_attr_chain(call.func.value)
    if chain is None:
        return False
    rref = scope.resolve_name(chain[0], scope_id)
    if rref.kind == "import" and rref.canonical is not None:
        base_full = ".".join([rref.canonical, *chain[1:]])
        expected_prefix = stub.canonical_name.rsplit(".", 1)[0]
        if base_full == expected_prefix:
            return True
    return False


def _join_env(
    a: dict[str, ValueOrigins], b: Mapping[str, ValueOrigins]
) -> dict[str, ValueOrigins]:
    if not a:
        return dict(b)
    out = dict(a)
    for k, v in b.items():
        if k in out:
            out[k] = out[k].join(v)
        else:
            out[k] = v
    return out


def _join_heap(
    a: dict[str, frozenset[AliasOrigin]], b: Mapping[str, frozenset[AliasOrigin]]
) -> dict[str, frozenset[AliasOrigin]]:
    if not a:
        return dict(b)
    out = dict(a)
    for k, v in b.items():
        if k in out:
            out[k] = out[k] | v
        else:
            out[k] = v
    return out


def _eval_small_const_int(expr: ast.expr) -> int | None:
    if isinstance(expr, ast.Constant) and type(expr.value) is int:
        return expr.value
    if isinstance(expr, ast.UnaryOp) and isinstance(expr.op, ast.USub):
        inner = _eval_small_const_int(expr.operand)
        return -inner if inner is not None else None
    if isinstance(expr, ast.UnaryOp) and isinstance(expr.op, ast.UAdd):
        return _eval_small_const_int(expr.operand)
    if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Pow):
        base = _eval_small_const_int(expr.left)
        exp = _eval_small_const_int(expr.right)
        if base is not None and exp is not None and 0 <= exp <= 1000:
            if abs(base) > 1 and exp > 64:
                return _NON_BLOCKING_CONST_FOR_LIMIT + 1
            return int(base**exp)
    if isinstance(expr, ast.BinOp) and isinstance(expr.op, (ast.Add, ast.Sub, ast.Mult)):
        lval = _eval_small_const_int(expr.left)
        rval = _eval_small_const_int(expr.right)
        if lval is not None and rval is not None:
            if isinstance(expr.op, ast.Add):
                return lval + rval
            if isinstance(expr.op, ast.Sub):
                return lval - rval
            return lval * rval
    return None


def _is_small_constant_iterable(
    iter_expr: ast.expr, scope: ModuleScope, scope_id: int
) -> bool:
    if isinstance(iter_expr, (ast.Tuple, ast.List, ast.Set)):
        if any(isinstance(e, ast.Starred) for e in iter_expr.elts):
            return False
        return len(iter_expr.elts) <= _NON_BLOCKING_CONST_FOR_LIMIT
    if isinstance(iter_expr, ast.Constant) and isinstance(iter_expr.value, (str, bytes)):
        return len(iter_expr.value) <= _NON_BLOCKING_CONST_FOR_LIMIT
    if isinstance(iter_expr, ast.Call):
        ref = scope.resolve_call(iter_expr.func, scope_id)
        if ref.canonical == "builtins.range" and not iter_expr.keywords and 1 <= len(iter_expr.args) <= 3:
            vals = [_eval_small_const_int(a) for a in iter_expr.args]
            if any(v is None for v in vals):
                return False
            if len(vals) == 1:
                assert vals[0] is not None
                count = max(0, vals[0])
            elif len(vals) == 2:
                assert vals[0] is not None and vals[1] is not None
                count = max(0, vals[1] - vals[0])
            else:
                assert vals[0] is not None and vals[1] is not None and vals[2] is not None
                step = vals[2]
                if step == 0:
                    return False
                if step > 0:
                    count = max(0, (vals[1] - vals[0] + step - 1) // step)
                else:
                    count = max(0, (vals[0] - vals[1] - step - 1) // (-step))
            return count <= _NON_BLOCKING_CONST_FOR_LIMIT
    return False


def _is_yielding_stub(stub: StubEntry) -> bool:
    """Return True iff awaiting ``stub`` is trusted to yield control to the event loop."""
    if not stub.has(GuaranteeKind.NON_BLOCKING) or stub.has(GuaranteeKind.BLOCKING):
        return False
    return stub.function.is_async or stub.canonical_name in _YIELDING_ASYNC_STUBS


def _stub_is_o1_complexity(stub: StubEntry) -> bool:
    """Return True when a stub explicitly declares a constant O(1) complexity bound."""
    bounds = [
        g.complexity_bound
        for g in stub.get(GuaranteeKind.COMPLEXITY)
        if g.complexity_bound is not None
    ]
    return bool(bounds) and all(
        bound.terms and all(term.is_constant() for term in bound.terms)
        for bound in bounds
    )


def _expr_contains_any_call(node: ast.AST | None, call_ids: frozenset[int]) -> bool:
    if node is None or not call_ids:
        return False
    return any(isinstance(n, ast.Call) and id(n) in call_ids for n in ast.walk(node))


def _expr_has_unconditional_yielding_await(
    node: ast.AST | None, yield_call_ids: frozenset[int]
) -> bool:
    """Return True iff evaluating ``node`` unconditionally executes a yielding ``await``."""
    if node is None or not yield_call_ids:
        return False
    if isinstance(node, ast.Await):
        if isinstance(node.value, ast.Call) and id(node.value) in yield_call_ids:
            return True
        return _expr_has_unconditional_yielding_await(node.value, yield_call_ids)
    if isinstance(node, (ast.Lambda, ast.GeneratorExp)):
        return False
    if isinstance(node, ast.IfExp):
        return _expr_has_unconditional_yielding_await(node.test, yield_call_ids) or (
            _expr_has_unconditional_yielding_await(node.body, yield_call_ids)
            and _expr_has_unconditional_yielding_await(node.orelse, yield_call_ids)
        )
    if isinstance(node, ast.BoolOp):
        return bool(node.values) and _expr_has_unconditional_yielding_await(
            node.values[0], yield_call_ids
        )
    if isinstance(node, ast.Compare):
        return _expr_has_unconditional_yielding_await(node.left, yield_call_ids) or (
            bool(node.comparators)
            and _expr_has_unconditional_yielding_await(node.comparators[0], yield_call_ids)
        )
    if isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp)):
        return bool(node.generators) and _expr_has_unconditional_yielding_await(
            node.generators[0].iter, yield_call_ids
        )
    return any(
        _expr_has_unconditional_yielding_await(c, yield_call_ids)
        for c in ast.iter_child_nodes(node)
    )


def _instr_exprs(ins: object) -> tuple[ast.expr, ...]:
    """Return eagerly evaluated expression ASTs contained in a single IR instruction."""
    if isinstance(ins, AssignInstr) and ins.expr is not None:
        return (ins.expr,)
    if isinstance(ins, UnpackAssignInstr):
        return (ins.expr,)
    if isinstance(ins, AugAssignInstr):
        return (ins.value,)
    if isinstance(ins, IndexSetInstr):
        return (ins.target_ast, ins.value)
    if isinstance(ins, AttrSetInstr):
        return (ins.target_ast, ins.value)
    if isinstance(ins, ExprInstr):
        return (ins.expr,)
    if isinstance(ins, AssertInstr):
        return (ins.test,)
    if isinstance(ins, WithEnterInstr):
        return (ins.context_expr,)
    if isinstance(ins, ReturnInstr) and ins.value is not None:
        return (ins.value,)
    if isinstance(ins, RaiseInstr):
        parts: list[ast.expr] = []
        if ins.exc is not None:
            parts.append(ins.exc)
        if ins.cause is not None:
            parts.append(ins.cause)
        return tuple(parts)
    if isinstance(ins, BranchInstr):
        return (ins.cond,)
    if isinstance(ins, MatchCaseInstr):
        return (ins.subject,)
    return ()


def _unpack_target_exprs(target: UnpackTarget | None) -> list[ast.expr]:
    """Return subscript and attribute target ASTs inside an ``UnpackTarget`` tree."""
    if target is None:
        return []
    out: list[ast.expr] = []
    if target.kind in ("subscript", "attr") and target.target_ast is not None:
        out.append(target.target_ast)
    for child in target.children:
        out.extend(_unpack_target_exprs(child))
    return out


def _pattern_exprs(pattern: ast.pattern) -> list[ast.expr]:
    """Return expression subtrees evaluated while matching ``pattern``."""
    out: list[ast.expr] = []
    if isinstance(pattern, ast.MatchValue):
        out.append(pattern.value)
    elif isinstance(pattern, ast.MatchMapping):
        out.extend(pattern.keys)
        for sub in pattern.patterns:
            out.extend(_pattern_exprs(sub))
    elif isinstance(pattern, ast.MatchClass):
        out.append(pattern.cls)
        for sub in pattern.patterns:
            out.extend(_pattern_exprs(sub))
        for sub in pattern.kwd_patterns:
            out.extend(_pattern_exprs(sub))
    elif isinstance(pattern, (ast.MatchSequence, ast.MatchOr)):
        for sub in pattern.patterns:
            out.extend(_pattern_exprs(sub))
    elif isinstance(pattern, ast.MatchAs) and pattern.pattern is not None:
        out.extend(_pattern_exprs(pattern.pattern))
    return out


def _def_header_exprs(
    stmt: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef,
) -> list[ast.expr]:
    """Return header expressions evaluated when defining a nested function or class."""
    out: list[ast.expr] = list(stmt.decorator_list)
    if isinstance(stmt, ast.ClassDef):
        out.extend(stmt.bases)
        out.extend(kw.value for kw in stmt.keywords)
    else:
        out.extend(stmt.args.defaults)
        out.extend(d for d in stmt.args.kw_defaults if d is not None)
    return out


def _instr_all_exprs(ins: object) -> tuple[ast.expr, ...]:
    """Return all expression ASTs that may be evaluated by a single IR instruction."""
    if isinstance(ins, UnpackAssignInstr):
        return (ins.expr, *_unpack_target_exprs(ins.target))
    if isinstance(ins, AugAssignInstr):
        return (ins.target_ast, ins.value)
    if isinstance(ins, DeleteInstr):
        return ins.targets
    if isinstance(ins, ForIterStepInstr):
        return (ins.iter_expr, *_unpack_target_exprs(ins.target))
    if isinstance(ins, AssertInstr):
        return (ins.test, ins.msg) if ins.msg is not None else (ins.test,)
    if isinstance(ins, WithEnterInstr):
        return (ins.context_expr, *_unpack_target_exprs(ins.optional_var))
    if isinstance(ins, ExceptMatchInstr):
        return (ins.exc_type,) if ins.exc_type is not None else ()
    if isinstance(ins, FuncOrClassDefInstr):
        return tuple(_def_header_exprs(ins.stmt))
    if isinstance(ins, MatchCaseInstr):
        parts: list[ast.expr] = [ins.subject]
        parts.extend(_pattern_exprs(ins.pattern))
        if ins.guard is not None:
            parts.append(ins.guard)
        return tuple(parts)
    return _instr_exprs(ins)


def _all_paths_hit_yielding_await(
    cfg: SSACFG,
    *,
    start_ids: tuple[int, ...],
    yield_call_ids: frozenset[int],
    allowed_blocks: frozenset[int] | None = None,
    target_block_id: int | None = None,
    forbidden_call_ids: frozenset[int] = frozenset(),
    stop_on_exit: bool = False,
) -> bool:
    """Return True iff every unyielded CFG path from ``start_ids`` hits a yielding ``await``.

    Shared by loop-cycle, recursion, and whole-function yield checks so all three
    enforce identical rules for known yielding primitives, proven yielding workspace
    coroutines, and exception edges.
    """
    if not yield_call_ids:
        return False
    loop_headers = frozenset(lp.header_id for lp in cfg.loops) if stop_on_exit else frozenset()
    queue: deque[int] = deque()
    visited: set[int] = set()
    for sid in start_ids:
        if sid in cfg.blocks and sid not in visited:
            visited.add(sid)
            queue.append(sid)

    def _enqueue_or_reject(nxt: int) -> bool:
        if target_block_id is not None and nxt == target_block_id:
            return False
        if stop_on_exit and nxt in loop_headers and nxt in visited:
            return False
        if allowed_blocks is not None and nxt not in allowed_blocks:
            return True
        if nxt in cfg.blocks and nxt not in visited:
            visited.add(nxt)
            queue.append(nxt)
        return True

    while queue:
        bid = queue.popleft()
        bb = cfg.blocks[bid]
        yielded = False
        for ins in bb.instrs:
            all_exprs = _instr_all_exprs(ins) if forbidden_call_ids else ()
            if forbidden_call_ids and any(
                _expr_contains_any_call(e, forbidden_call_ids) for e in all_exprs
            ):
                return False
            if stop_on_exit and isinstance(
                ins, (RaiseInstr, AssertInstr, UnsupportedStmtInstr)
            ):
                return False
            # Exceptions raised before or during an instruction may transfer control
            # to an exception handler without completing a yielding await.
            if bb.exception_succs and not isinstance(
                ins, (PhiInstr, JumpInstr, ScopeDeclInstr, TryPushInstr, TryPopInstr)
            ):
                for exc_nxt in bb.exception_succs:
                    if not _enqueue_or_reject(exc_nxt):
                        return False
            exprs = _instr_exprs(ins)
            if any(_expr_has_unconditional_yielding_await(e, yield_call_ids) for e in exprs):
                yielded = True
                break
            if stop_on_exit and isinstance(ins, ReturnInstr):
                return False
        if yielded:
            continue
        if stop_on_exit and not bb.normal_succs:
            return False
        for nxt in bb.normal_succs:
            if not _enqueue_or_reject(nxt):
                return False
    return True


def _is_nonzero_num_const(expr: ast.expr) -> bool:
    if isinstance(expr, ast.UnaryOp) and isinstance(expr.op, (ast.UAdd, ast.USub)):
        return _is_nonzero_num_const(expr.operand)
    return (
        isinstance(expr, ast.Constant)
        and isinstance(expr.value, (int, float))
        and not isinstance(expr.value, bool)
        and expr.value != 0
    )


def _is_nonneg_int_const(expr: ast.expr) -> bool:
    if isinstance(expr, ast.UnaryOp) and isinstance(expr.op, ast.UAdd):
        return _is_nonneg_int_const(expr.operand)
    return isinstance(expr, ast.Constant) and type(expr.value) is int and expr.value >= 0


def _is_unconditional_infinite_while(loop: LoopIR) -> bool:
    stmt = loop.stmt
    if not isinstance(stmt, ast.While):
        return False
    if not (isinstance(stmt.test, ast.Constant) and bool(stmt.test.value) is True):
        return False
    stack: list[tuple[ast.AST, bool]] = [(n, False) for n in reversed(stmt.body)]
    while stack:
        cur, in_inner_loop = stack.pop()
        if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            continue
        if isinstance(cur, ast.Break):
            if not in_inner_loop:
                return False
            continue
        if isinstance(
            cur,
            (
                ast.Return,
                ast.Raise,
                ast.Call,
                ast.Attribute,
                ast.Subscript,
                ast.Assert,
                ast.Delete,
                ast.Await,
                ast.Yield,
                ast.YieldFrom,
            ),
        ):
            return False
        if isinstance(cur, ast.BinOp):
            if isinstance(cur.op, (ast.Div, ast.FloorDiv, ast.Mod)):
                if not _is_nonzero_num_const(cur.right):
                    return False
            elif isinstance(cur.op, (ast.Pow, ast.LShift, ast.RShift)):
                if not _is_nonneg_int_const(cur.right):
                    return False
        elif isinstance(cur, ast.AugAssign):
            if isinstance(cur.op, (ast.Div, ast.FloorDiv, ast.Mod)):
                if not _is_nonzero_num_const(cur.value):
                    return False
            elif isinstance(cur.op, (ast.Pow, ast.LShift, ast.RShift)):
                if not _is_nonneg_int_const(cur.value):
                    return False
        next_inner = in_inner_loop or isinstance(cur, (ast.While, ast.For, ast.AsyncFor))
        stack.extend((ch, next_inner) for ch in reversed(list(ast.iter_child_nodes(cur))))
    return True


def _apply_declared_negative_markers(fn: ParsedFunction, summary: EffectSummary) -> None:
    """Honor explicit negative effect markers declared on ``fn`` itself."""
    if fn.get_guarantees(GuaranteeKind.IO):
        loc = fn.get_guarantees(GuaranteeKind.IO)[0].location
        _add_once(
            summary.performs_io,
            EffectWitness(
                code=ReasonCode.IO_CALL,
                message=f"declared @io on `{fn.qualname}`",
                location=loc,
                call_chain=(fn.qualname,),
            ),
        )
    if fn.get_guarantees(GuaranteeKind.IMPURE):
        loc = fn.get_guarantees(GuaranteeKind.IMPURE)[0].location
        _add_once(
            summary.is_impure,
            EffectWitness(
                code=ReasonCode.IMPURE_CALL,
                message=f"declared @impure on `{fn.qualname}`",
                location=loc,
                call_chain=(fn.qualname,),
            ),
        )
    if fn.get_guarantees(GuaranteeKind.BLOCKING):
        loc = fn.get_guarantees(GuaranteeKind.BLOCKING)[0].location
        _add_once(
            summary.is_blocking,
            EffectWitness(
                code=ReasonCode.BLOCKING_CALL,
                message=f"declared @blocking on `{fn.qualname}`",
                location=loc,
                call_chain=(fn.qualname,),
            ),
        )
    if fn.get_guarantees(GuaranteeKind.NONDETERMINISTIC):
        loc = fn.get_guarantees(GuaranteeKind.NONDETERMINISTIC)[0].location
        _add_once(
            summary.is_nondeterministic,
            EffectWitness(
                code=ReasonCode.NONDETERMINISTIC_OP,
                message=f"declared @nondeterministic on `{fn.qualname}`",
                location=loc,
                call_chain=(fn.qualname,),
            ),
        )


# ---------------------------------------------------------------------------
# Intra-procedural SSACFG effect analyzer
# ---------------------------------------------------------------------------


def _analyze_single_function(
    *,
    fn_key: str,
    fn: ParsedFunction,
    mod: ParsedModule,
    cfg: SSACFG | None,
    callgraph: CallGraph,
    summaries: dict[str, EffectSummary],
    stubs: StubRegistry,
    infer_private_helpers: bool,
    descriptors: _DescriptorIndex,
    term_cache: dict[str, CheckResult | None],
    check_non_blocking: bool,
) -> EffectSummary:
    summary = EffectSummary()
    _apply_declared_negative_markers(fn, summary)

    if mod.scope is None or cfg is None:
        summary.add_all_unknown(
            EffectWitness(
                code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                message=f"missing lexical scope information for `{fn.qualname}`",
                location=fn.location,
                suggestion="Fix parse errors before verifying effect guarantees.",
            )
        )
        summary.return_origins = _unknown_value(fn.qualname)
        return summary

    runner = _FnEffectAnalyzer(
        fn_key=fn_key,
        fn=fn,
        mod=mod,
        cfg=cfg,
        scope=mod.scope,
        callgraph=callgraph,
        summaries=summaries,
        stubs=stubs,
        infer_private_helpers=infer_private_helpers,
        descriptors=descriptors,
        term_cache=term_cache,
        check_non_blocking=check_non_blocking,
        summary=summary,
    )
    runner.run()
    return summary


class _FnEffectAnalyzer:
    """Forward flow-sensitive worklist analyzer over one function's :class:`SSACFG`."""

    def __init__(
        self,
        *,
        fn_key: str,
        fn: ParsedFunction,
        mod: ParsedModule,
        cfg: SSACFG,
        scope: ModuleScope,
        callgraph: CallGraph,
        summaries: dict[str, EffectSummary],
        stubs: StubRegistry,
        infer_private_helpers: bool,
        descriptors: _DescriptorIndex,
        term_cache: dict[str, CheckResult | None],
        check_non_blocking: bool,
        summary: EffectSummary,
    ) -> None:
        self.fn_key = fn_key
        self.fn = fn
        self.mod = mod
        self.cfg = cfg
        self.scope = scope
        self.fn_scope_id = id(fn.node)
        self.fn_scope: ScopeInfo = scope.get_scope(fn.node)
        self.callgraph = callgraph
        self.summaries = summaries
        self.stubs = stubs
        self.infer_private_helpers = infer_private_helpers
        self.descriptors = descriptors
        self.term_cache = term_cache
        self.check_non_blocking = check_non_blocking
        self.summary = summary

        self.param_names = fn.param_names()
        self.param_index = {name: i for i, name in enumerate(self.param_names)}
        self.default_param_indices = _params_with_defaults(fn)
        self.vararg_name = fn.node.args.vararg.arg if fn.node.args.vararg is not None else None
        self.kwarg_name = fn.node.args.kwarg.arg if fn.node.args.kwarg is not None else None
        self.synthetic_names: frozenset[str] = frozenset(
            ins.target.name
            for _, ins in cfg.iter_instructions(reachable_only=False)
            if isinstance(ins, AssignInstr) and ins.is_synthetic
        )

        self.ret_origins = ValueOrigins(shallow=frozenset(), deep=frozenset())
        self.saw_return = False

    def _loc(self, node: ast.AST) -> SourceLocation:
        return SourceLocation.from_node(self.fn.filename, node)

    def _initial_env(self) -> dict[str, ValueOrigins]:
        env: dict[str, ValueOrigins] = {}
        for pname in self.param_names:
            raw_t = self.fn_scope.param_types.get(pname)
            norm_t = _normalize_type_str(raw_t, self.scope, self.fn_scope_id)
            if norm_t is None:
                norm_t = _static_type_name(self.cfg.param_types.get(pname))
            if (
                norm_t is None
                and self.fn.has_implicit_receiver()
                and self.fn.enclosing_class is not None
                and pname == self.param_names[0]
            ):
                norm_t = self.fn.enclosing_class
            orig = AliasOrigin("param", pname)
            is_imm_scalar = norm_t in (
                "int", "float", "bool", "str", "bytes", "complex", "None", "NoneType",
            )
            env[pname] = ValueOrigins(
                shallow=frozenset({orig}),
                deep=frozenset() if is_imm_scalar else frozenset({orig}),
                is_set=_is_set_type_name(norm_t),
                inferred_type=norm_t,
            )
        if self.vararg_name is not None:
            v_orig = AliasOrigin("vararg", self.vararg_name)
            env[self.vararg_name] = ValueOrigins(
                shallow=frozenset({_FRESH_LOCAL}),
                deep=frozenset({v_orig}),
                is_set=False,
                inferred_type="tuple",
            )
        if self.kwarg_name is not None:
            k_orig = AliasOrigin("kwarg", self.kwarg_name)
            env[self.kwarg_name] = ValueOrigins(
                shallow=frozenset({_FRESH_LOCAL}),
                deep=frozenset({k_orig}),
                is_set=False,
                inferred_type="dict",
            )
        return env

    def _deep_with_heap(
        self, val: ValueOrigins, heap: Mapping[str, frozenset[AliasOrigin]]
    ) -> frozenset[AliasOrigin]:
        out = set(val.deep)
        for orig in val.shallow:
            if orig.kind == "local" and orig.name in heap:
                out.update(heap[orig.name])
            elif orig.kind in ("param", "vararg", "kwarg", "global", "nonlocal", "unknown"):
                if val.inferred_type not in (
                    "int", "float", "bool", "str", "bytes", "complex", "None", "NoneType",
                ):
                    out.add(orig)
        return frozenset(out)

    def _record_heap_store(
        self,
        container_shallow: frozenset[AliasOrigin],
        stored: frozenset[AliasOrigin],
        heap: dict[str, frozenset[AliasOrigin]],
    ) -> None:
        if not stored:
            return
        for orig in container_shallow:
            if orig.kind == "local" and orig.name != "<const>":
                prev = heap.get(orig.name, frozenset())
                merged = prev | stored
                if merged != prev:
                    heap[orig.name] = merged

    def _record_owner_mutation(
        self,
        origins: frozenset[AliasOrigin],
        loc: SourceLocation,
        desc: str,
        *,
        is_deep: bool = False,
    ) -> None:
        for orig in sorted(origins, key=lambda o: (o.kind, o.name)):
            if orig.kind == "param":
                idx = self.param_index.get(orig.name)
                if idx is not None:
                    if idx not in self.summary.mutates_param:
                        self.summary.mutates_param[idx] = EffectWitness(
                            code=ReasonCode.ARG_MUTATION,
                            message=f"mutates parameter `{orig.name}` via {desc}",
                            location=loc,
                            call_chain=(self.fn.qualname,),
                        )
                    if is_deep:
                        self.summary.mutates_param_deep.add(idx)
                    if idx in self.default_param_indices:
                        _add_once(
                            self.summary.is_nondeterministic,
                            EffectWitness(
                                code=ReasonCode.NONDETERMINISTIC_OP,
                                message=(
                                    f"mutates parameter `{orig.name}` with a default value via "
                                    f"{desc}; persistent default state makes calls nondeterministic"
                                ),
                                location=loc,
                                call_chain=(self.fn.qualname,),
                            ),
                        )
            elif orig.kind == "vararg":
                self.summary.mutates_vararg = True
                _add_once(
                    self.summary.mutates_unknown_owner,
                    EffectWitness(
                        code=ReasonCode.ALIASING_UNSUPPORTED,
                        message=f"mutates variadic `*{orig.name}` element via {desc}",
                        location=loc,
                        suggestion="Copy variadic inputs before mutating them.",
                    ),
                )
            elif orig.kind == "kwarg":
                self.summary.mutates_kwarg = True
                _add_once(
                    self.summary.mutates_unknown_owner,
                    EffectWitness(
                        code=ReasonCode.ALIASING_UNSUPPORTED,
                        message=f"mutates variadic `**{orig.name}` value via {desc}",
                        location=loc,
                        suggestion="Copy variadic keyword inputs before mutating them.",
                    ),
                )
            elif orig.kind == "global":
                _add_once(
                    self.summary.writes_global,
                    EffectWitness(
                        code=ReasonCode.GLOBAL_WRITE,
                        message=f"mutates global `{orig.name}` via {desc}",
                        location=loc,
                        call_chain=(self.fn.qualname,),
                    ),
                )
            elif orig.kind == "nonlocal":
                _add_once(
                    self.summary.writes_nonlocal,
                    EffectWitness(
                        code=ReasonCode.NONLOCAL_WRITE,
                        message=f"mutates nonlocal `{orig.name}` via {desc}",
                        location=loc,
                        call_chain=(self.fn.qualname,),
                    ),
                )
            elif orig.kind == "unknown":
                _add_once(
                    self.summary.mutates_unknown_owner,
                    EffectWitness(
                        code=ReasonCode.ALIASING_UNSUPPORTED,
                        message=f"cannot determine ownership of mutated object in {desc}",
                        location=loc,
                        suggestion="Copy external inputs with `list(...)` / `.copy()` before mutating.",
                    ),
                )

    def run(self) -> None:
        rpo = self.cfg.rpo_blocks(include_exceptions=True)
        if not rpo:
            self.summary.return_origins = _fresh_primitive("None")
            return

        rpo_rank = {bb.id: i for i, bb in enumerate(rpo)}
        in_env: dict[int, dict[str, ValueOrigins]] = {self.cfg.entry_id: self._initial_env()}
        in_heap: dict[int, dict[str, frozenset[AliasOrigin]]] = {self.cfg.entry_id: {}}

        worklist: list[int] = [self.cfg.entry_id]
        queued: set[int] = {self.cfg.entry_id}
        max_steps = max(_MIN_WORKLIST_STEPS, len(rpo) * _MAX_WORKLIST_FACTOR)
        steps = 0
        converged = True

        while worklist:
            if steps >= max_steps:
                converged = False
                break
            steps += 1
            worklist.sort(key=lambda bid: rpo_rank.get(bid, len(rpo)))
            bid = worklist.pop(0)
            queued.discard(bid)
            bb = self.cfg.blocks[bid]

            cur_env = dict(in_env[bid])
            cur_heap = dict(in_heap[bid])
            exc_env: dict[str, ValueOrigins] | None = None
            exc_heap: dict[str, frozenset[AliasOrigin]] | None = None

            def _push_exc() -> None:
                nonlocal exc_env, exc_heap
                if not bb.exception_succs:
                    return
                if exc_env is None:
                    exc_env = dict(cur_env)
                    exc_heap = dict(cur_heap)
                else:
                    exc_env = _join_env(exc_env, cur_env)
                    assert exc_heap is not None
                    exc_heap = _join_heap(exc_heap, cur_heap)

            edge_envs: dict[int, tuple[dict[str, ValueOrigins], dict[str, frozenset[AliasOrigin]]]] = {}

            for ins in bb.instrs:
                if bb.exception_succs and not isinstance(
                    ins, (PhiInstr, JumpInstr, ScopeDeclInstr, TryPushInstr, TryPopInstr)
                ):
                    _push_exc()
                self._step_instr(ins, cur_env, cur_heap, edge_envs)

            if bb.exception_succs:
                _push_exc()

            def _propagate(
                dst: int,
                e_map: Mapping[str, ValueOrigins],
                h_map: Mapping[str, frozenset[AliasOrigin]],
            ) -> None:
                if dst not in self.cfg.blocks:
                    return
                if dst not in in_env:
                    in_env[dst] = dict(e_map)
                    in_heap[dst] = dict(h_map)
                    if dst not in queued:
                        queued.add(dst)
                        worklist.append(dst)
                    return
                joined_e = _join_env(in_env[dst], e_map)
                joined_h = _join_heap(in_heap[dst], h_map)
                if joined_e != in_env[dst] or joined_h != in_heap[dst]:
                    in_env[dst] = joined_e
                    in_heap[dst] = joined_h
                    if dst not in queued:
                        queued.add(dst)
                        worklist.append(dst)

            for dst in bb.normal_succs:
                if dst in edge_envs:
                    de, dh = edge_envs[dst]
                    _propagate(dst, de, dh)
                else:
                    _propagate(dst, cur_env, cur_heap)

            if bb.exception_succs and exc_env is not None and exc_heap is not None:
                for dst in bb.exception_succs:
                    _propagate(dst, exc_env, exc_heap)

        if not converged:
            self.summary.add_all_unknown(
                EffectWitness(
                    code=ReasonCode.SOLVER_UNKNOWN,
                    message=(
                        f"effect dataflow analysis for `{self.fn.qualname}` did not converge "
                        f"within {max_steps} block iterations"
                    ),
                    location=self.fn.location,
                    suggestion="Simplify complex loop aliasing or split helper functions.",
                )
            )
            self.ret_origins = self.ret_origins.join(_unknown_value(self.fn.qualname))

        # Finalize return_origins (expand any local heap references into deep origins).
        if not self.saw_return:
            self.summary.return_origins = _fresh_primitive("None")
        else:
            self.summary.return_origins = self.ret_origins

        # Check @non_blocking loop/recursion CPU starvation hazards.
        self._check_non_blocking_loops_and_recursion()

    def _step_instr(
        self,
        ins: object,
        env: dict[str, ValueOrigins],
        heap: dict[str, frozenset[AliasOrigin]],
        edge_envs: dict[int, tuple[dict[str, ValueOrigins], dict[str, frozenset[AliasOrigin]]]],
    ) -> None:
        if isinstance(ins, PhiInstr):
            # Block-entry join already merged all predecessor environments soundly.
            return
        if isinstance(ins, (JumpInstr, TryPushInstr, TryPopInstr, ScopeDeclInstr)):
            return
        if isinstance(ins, UnsupportedStmtInstr):
            self.summary.add_all_unknown(
                EffectWitness(
                    code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                    message=ins.reason,
                    location=ins.location,
                    suggestion="Rewrite the statement within the statically supported Python subset.",
                )
            )
            return
        if isinstance(ins, AssignInstr):
            if ins.is_ann_only or ins.expr is None:
                return
            rhs = self._eval_expr(ins.expr, env, heap, ins.scope_id or self.fn_scope_id)
            if ins.annotation is not None:
                ann_name = _static_type_name(ins.annotation)
                if ann_name is not None:
                    rhs = ValueOrigins(
                        shallow=rhs.shallow,
                        deep=rhs.deep,
                        is_set=rhs.is_set or _is_set_type_name(ann_name),
                        inferred_type=rhs.inferred_type or ann_name,
                    )
            self._bind_name(ins.target.name, rhs, ins.location, env, is_synthetic=ins.is_synthetic)
            return
        if isinstance(ins, UnpackAssignInstr):
            rhs_val = self._eval_expr(ins.expr, env, heap, ins.scope_id or self.fn_scope_id)
            if rhs_val.is_set:
                _add_once(
                    self.summary.is_nondeterministic,
                    EffectWitness(
                        code=ReasonCode.NONDETERMINISTIC_OP,
                        message=f"unpacks unordered set `{ast.unparse(ins.expr)}`",
                        location=ins.location,
                        call_chain=(self.fn.qualname,),
                    ),
                )
            self._assign_unpack_target(
                ins.target, ins.expr, rhs_val, ins.location, env, heap, ins.scope_id or self.fn_scope_id
            )
            return
        if isinstance(ins, AugAssignInstr):
            sid = ins.scope_id or self.fn_scope_id
            rhs = self._eval_expr(ins.value, env, heap, sid)
            tgt = ins.target_ast
            if isinstance(tgt, ast.Name):
                name = tgt.id
                if name in self.fn_scope.globals_declared:
                    self._record_global_read_witness(name, ins.location)
                    self._record_global_write_witness(name, ins.location)
                    return
                if name in self.fn_scope.nonlocals_declared:
                    self._record_nonlocal_read_witness(name, ins.location)
                    self._record_nonlocal_write_witness(name, ins.location)
                    return
                prev = self._lookup_name_origin(name, env, sid, ins.location, record_read=True)
                tname = prev.inferred_type
                if tname is None and ins.prev_var is not None:
                    tname = _static_type_name(ins.prev_var.typ)
                if tname is None:
                    raw_t = self.fn_scope.param_types.get(name) or self.fn_scope.var_types.get(name)
                    tname = _normalize_type_str(raw_t, self.scope, sid)
                rhs_deep = self._deep_with_heap(rhs, heap)
                if not _is_immutable_type_name(tname):
                    # In-place mutation (e.g. list.__iadd__, set.__ior__, dict.__ior__, custom __iadd__).
                    self._record_owner_mutation(
                        prev.shallow, ins.location, f"`{ast.unparse(tgt)} ...=`"
                    )
                    self._record_heap_store(prev.shallow, rhs.all_origins() | rhs_deep, heap)
                    env[name] = ValueOrigins(
                        shallow=prev.shallow,
                        deep=prev.deep | rhs_deep | (rhs.shallow if tname not in ("int", "float", "bool", "str", "bytes") else frozenset()),
                        is_set=prev.is_set or (
                            rhs.is_set and isinstance(ins.op, (ast.BitOr, ast.BitAnd, ast.Sub, ast.BitXor))
                        ),
                        inferred_type=tname,
                    )
                else:
                    is_tuple_or_fset = tname in ("tuple", "frozenset", "Tuple", "typing.Tuple", "FrozenSet", "typing.FrozenSet")
                    new_deep = (prev.deep | rhs_deep) if is_tuple_or_fset else frozenset()
                    env[name] = ValueOrigins(
                        shallow=frozenset({AliasOrigin("local", f"aug_{id(tgt)}")}),
                        deep=new_deep,
                        is_set=_is_set_type_name(tname),
                        inferred_type=tname,
                    )
            elif isinstance(tgt, ast.Subscript):
                base = self._eval_expr(tgt.value, env, heap, sid)
                self._eval_expr(tgt.slice, env, heap, sid)
                self._record_owner_mutation(
                    base.shallow,
                    ins.location,
                    f"`{ast.unparse(tgt)}`",
                    is_deep=self._is_nested_target(tgt.value),
                )
                self._record_heap_store(base.shallow, rhs.all_origins() | self._deep_with_heap(rhs, heap), heap)
            elif isinstance(tgt, ast.Attribute):
                base = self._eval_expr(tgt.value, env, heap, sid)
                self._check_property_descriptor(base, tgt.attr, ins.location, kind="getter")
                self._check_property_descriptor(base, tgt.attr, ins.location, kind="setter")
                self._record_owner_mutation(
                    base.shallow,
                    ins.location,
                    f"`{ast.unparse(tgt)}`",
                    is_deep=self._is_nested_target(tgt.value),
                )
                self._record_heap_store(base.shallow, rhs.all_origins() | self._deep_with_heap(rhs, heap), heap)
            return
        if isinstance(ins, IndexSetInstr):
            sid = ins.scope_id or self.fn_scope_id
            rhs = self._eval_expr(ins.value, env, heap, sid)
            base = self._eval_expr(ins.target_ast.value, env, heap, sid)
            self._eval_expr(ins.target_ast.slice, env, heap, sid)
            self._record_owner_mutation(
                base.shallow,
                ins.location,
                f"`{ast.unparse(ins.target_ast)}`",
                is_deep=self._is_nested_target(ins.target_ast.value),
            )
            stored = rhs.all_origins() | self._deep_with_heap(rhs, heap)
            self._record_heap_store(base.shallow, stored, heap)
            return
        if isinstance(ins, AttrSetInstr):
            sid = ins.scope_id or self.fn_scope_id
            rhs = self._eval_expr(ins.value, env, heap, sid)
            base = self._eval_expr(
                ins.target_ast.value, env, heap, sid, allow_module_value=True
            )
            self._check_property_descriptor(base, ins.attr, ins.location, kind="setter")
            self._record_owner_mutation(
                base.shallow,
                ins.location,
                f"`{ast.unparse(ins.target_ast)}`",
                is_deep=self._is_nested_target(ins.target_ast.value),
            )
            stored = rhs.all_origins() | self._deep_with_heap(rhs, heap)
            self._record_heap_store(base.shallow, stored, heap)
            return
        if isinstance(ins, DeleteInstr):
            sid = ins.scope_id or self.fn_scope_id
            for tgt in ins.targets:
                self._process_delete_target(tgt, ins.location, env, heap, sid)
            return
        if isinstance(ins, ForIterStepInstr):
            sid = ins.scope_id or self.fn_scope_id
            iter_val = self._eval_expr(ins.iter_expr, env, heap, sid)
            if iter_val.is_set:
                _add_once(
                    self.summary.is_nondeterministic,
                    EffectWitness(
                        code=ReasonCode.NONDETERMINISTIC_OP,
                        message=f"iterates over unordered set `{ast.unparse(ins.iter_expr)}`",
                        location=self._loc(ins.iter_expr),
                        call_chain=(self.fn.qualname,),
                    ),
                )
            elem_origins = self._deep_with_heap(iter_val, heap)
            if not elem_origins:
                elem_origins = frozenset({_FRESH_LOCAL})
            elem_val = ValueOrigins(shallow=elem_origins, deep=elem_origins)
            self._assign_unpack_target(ins.target, None, elem_val, ins.location, env, heap, sid)
            return
        if isinstance(ins, ExprInstr):
            self._eval_expr(ins.expr, env, heap, ins.scope_id or self.fn_scope_id)
            return
        if isinstance(ins, AssertInstr):
            sid = ins.scope_id or self.fn_scope_id
            self._eval_expr(ins.test, env, heap, sid)
            if ins.msg is not None:
                self._eval_expr(ins.msg, env, heap, sid)
            return
        if isinstance(ins, WithEnterInstr):
            sid = ins.scope_id or self.fn_scope_id
            ctx_val = self._eval_expr(ins.context_expr, env, heap, sid)
            self._check_context_manager(ins.context_expr, ctx_val, ins.is_async, ins.location, sid)
            if ins.optional_var is not None:
                # Entering an unstubbed context manager may return self or an external resource.
                bound_orig = ValueOrigins(
                    shallow=ctx_val.shallow | ctx_val.deep,
                    deep=self._deep_with_heap(ctx_val, heap),
                )
                self._assign_unpack_target(
                    ins.optional_var, None, bound_orig, ins.location, env, heap, sid
                )
            return
        if isinstance(ins, WithExitInstr):
            # Context manager exit effects are recorded on entry so normal/exception paths match.
            return
        if isinstance(ins, ExceptMatchInstr):
            sid = ins.scope_id or self.fn_scope_id
            if ins.exc_type is not None:
                self._eval_expr(ins.exc_type, env, heap, sid, is_type_operand=True)
            if ins.alias_var is not None:
                env[ins.alias_var.name] = _unknown_value(ins.alias_var.name)
            return
        if isinstance(ins, BranchInstr):
            self._eval_expr(ins.cond, env, heap, ins.scope_id or self.fn_scope_id)
            return
        if isinstance(ins, MatchCaseInstr):
            sid = ins.scope_id or self.fn_scope_id
            subj_val = self._eval_expr(ins.subject, env, heap, sid)
            self._scan_pattern_exprs(ins.pattern, env, heap, sid)
            case_env = dict(env)
            case_heap = dict(heap)
            is_direct_capture = (
                isinstance(ins.pattern, ast.MatchAs) and ins.pattern.pattern is None
            )
            elem_origins = self._deep_with_heap(subj_val, heap) or frozenset({_FRESH_LOCAL})
            captured_val = subj_val if is_direct_capture else ValueOrigins(
                shallow=elem_origins, deep=elem_origins
            )
            for bv in ins.bound_vars:
                self._bind_name(bv.name, captured_val, ins.location, case_env)
            if ins.guard is not None:
                self._eval_expr(ins.guard, case_env, case_heap, sid)
            edge_envs[ins.true_bb] = (case_env, case_heap)
            if ins.false_bb != ins.true_bb:
                edge_envs[ins.false_bb] = (dict(env), dict(heap))
            return
        if isinstance(ins, ReturnInstr):
            self.saw_return = True
            if ins.value is None:
                rv = _fresh_primitive("None")
            else:
                raw_rv = self._eval_expr(ins.value, env, heap, ins.scope_id or self.fn_scope_id)
                rv = ValueOrigins(
                    shallow=raw_rv.shallow,
                    deep=self._deep_with_heap(raw_rv, heap),
                    is_set=raw_rv.is_set,
                    inferred_type=raw_rv.inferred_type,
                )
            self.ret_origins = self.ret_origins.join(rv)
            return
        if isinstance(ins, RaiseInstr):
            sid = ins.scope_id or self.fn_scope_id
            if ins.exc is not None:
                self._eval_expr(ins.exc, env, heap, sid)
            if ins.cause is not None:
                self._eval_expr(ins.cause, env, heap, sid)
            return
        if isinstance(ins, ImportInstr):
            self.summary.add_all_unknown(
                EffectWitness(
                    code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                    message="function-local `import` executes module initialization code with unknown effects",
                    location=ins.location,
                    suggestion="Move `import` statements to module top level.",
                )
            )
            for bv in ins.bound_vars:
                g = frozenset({AliasOrigin("global", bv.name)})
                env[bv.name] = ValueOrigins(shallow=g, deep=g)
            return
        if isinstance(ins, FuncOrClassDefInstr):
            sid = ins.scope_id or self.fn_scope_id
            stmt = ins.stmt
            for dec in stmt.decorator_list:
                self._eval_expr(dec, env, heap, sid)
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for d in stmt.args.defaults:
                    self._eval_expr(d, env, heap, sid)
                for d in stmt.args.kw_defaults:
                    if d is not None:
                        self._eval_expr(d, env, heap, sid)
            elif isinstance(stmt, ast.ClassDef):
                for b in stmt.bases:
                    self._eval_expr(b, env, heap, sid, is_type_operand=True)
                for kw in stmt.keywords:
                    self._eval_expr(kw.value, env, heap, sid)
            g = frozenset({AliasOrigin("local", f"def_{id(stmt)}")})
            env[ins.target.name] = ValueOrigins(shallow=g, deep=frozenset())

    def _is_nested_target(self, expr: ast.expr) -> bool:
        """Return True if writing through ``expr`` reaches nested elements (not a direct param ref)."""
        return isinstance(expr, (ast.Subscript, ast.Attribute))

    def _process_delete_target(
        self,
        tgt: ast.expr,
        loc: SourceLocation,
        env: dict[str, ValueOrigins],
        heap: dict[str, frozenset[AliasOrigin]],
        scope_id: int,
    ) -> None:
        if isinstance(tgt, ast.Name):
            if tgt.id in self.fn_scope.globals_declared:
                self._record_global_write_witness(tgt.id, loc)
            elif tgt.id in self.fn_scope.nonlocals_declared:
                self._record_nonlocal_write_witness(tgt.id, loc)
            else:
                env.pop(tgt.id, None)
        elif isinstance(tgt, ast.Subscript):
            base = self._eval_expr(tgt.value, env, heap, scope_id)
            self._eval_expr(tgt.slice, env, heap, scope_id)
            self._record_owner_mutation(
                base.shallow, loc, f"`del {ast.unparse(tgt)}`", is_deep=self._is_nested_target(tgt.value)
            )
        elif isinstance(tgt, ast.Attribute):
            base = self._eval_expr(tgt.value, env, heap, scope_id, allow_module_value=True)
            self._check_property_descriptor(base, tgt.attr, loc, kind="deleter")
            self._record_owner_mutation(
                base.shallow, loc, f"`del {ast.unparse(tgt)}`", is_deep=self._is_nested_target(tgt.value)
            )
        elif isinstance(tgt, (ast.Tuple, ast.List)):
            for elt in tgt.elts:
                self._process_delete_target(elt, loc, env, heap, scope_id)

    def _bind_name(
        self,
        name: str,
        val: ValueOrigins,
        loc: SourceLocation,
        env: dict[str, ValueOrigins],
        *,
        is_synthetic: bool = False,
    ) -> None:
        if not is_synthetic:
            if name in self.fn_scope.globals_declared:
                self._record_global_write_witness(name, loc)
                return
            if name in self.fn_scope.nonlocals_declared:
                self._record_nonlocal_write_witness(name, loc)
                return
        env[name] = val

    def _assign_unpack_target(
        self,
        utgt: UnpackTarget,
        rhs_expr: ast.expr | None,
        rhs_val: ValueOrigins,
        loc: SourceLocation,
        env: dict[str, ValueOrigins],
        heap: dict[str, frozenset[AliasOrigin]],
        scope_id: int,
    ) -> None:
        if utgt.kind == "name" and utgt.var is not None:
            self._bind_name(utgt.var.name, rhs_val, loc, env)
            return
        if utgt.kind == "subscript" and isinstance(utgt.target_ast, ast.Subscript):
            base = self._eval_expr(utgt.target_ast.value, env, heap, scope_id)
            self._eval_expr(utgt.target_ast.slice, env, heap, scope_id)
            self._record_owner_mutation(
                base.shallow,
                loc,
                f"`{ast.unparse(utgt.target_ast)}`",
                is_deep=self._is_nested_target(utgt.target_ast.value),
            )
            self._record_heap_store(
                base.shallow, rhs_val.all_origins() | self._deep_with_heap(rhs_val, heap), heap
            )
            return
        if utgt.kind == "attr" and isinstance(utgt.target_ast, ast.Attribute):
            base = self._eval_expr(
                utgt.target_ast.value, env, heap, scope_id, allow_module_value=True
            )
            self._check_property_descriptor(base, utgt.target_ast.attr, loc, kind="setter")
            self._record_owner_mutation(
                base.shallow,
                loc,
                f"`{ast.unparse(utgt.target_ast)}`",
                is_deep=self._is_nested_target(utgt.target_ast.value),
            )
            self._record_heap_store(
                base.shallow, rhs_val.all_origins() | self._deep_with_heap(rhs_val, heap), heap
            )
            return
        if utgt.kind == "starred" and utgt.children:
            star_orig = ValueOrigins(
                shallow=frozenset({AliasOrigin("local", f"star_{id(utgt)}")}),
                deep=self._deep_with_heap(rhs_val, heap),
                inferred_type="list",
            )
            self._assign_unpack_target(utgt.children[0], None, star_orig, loc, env, heap, scope_id)
            return
        if utgt.kind == "sequence":
            if (
                isinstance(rhs_expr, (ast.Tuple, ast.List))
                and len(rhs_expr.elts) == len(utgt.children)
                and not any(isinstance(e, ast.Starred) for e in rhs_expr.elts)
                and not any(c.kind == "starred" for c in utgt.children)
            ):
                for child_tgt, child_expr in zip(utgt.children, rhs_expr.elts):
                    child_val = self._eval_expr_origins_only(child_expr, env, heap, scope_id)
                    self._assign_unpack_target(
                        child_tgt, child_expr, child_val, loc, env, heap, scope_id
                    )
                return
            elem_origins = self._deep_with_heap(rhs_val, heap) or frozenset({_FRESH_LOCAL})
            elem_val = ValueOrigins(shallow=elem_origins, deep=elem_origins)
            for child_tgt in utgt.children:
                if child_tgt.kind == "starred":
                    self._assign_unpack_target(child_tgt, None, rhs_val, loc, env, heap, scope_id)
                else:
                    self._assign_unpack_target(child_tgt, None, elem_val, loc, env, heap, scope_id)

    def _eval_expr_origins_only(
        self,
        expr: ast.expr,
        env: dict[str, ValueOrigins],
        heap: dict[str, frozenset[AliasOrigin]],
        scope_id: int,
    ) -> ValueOrigins:
        """Compute origins of an already-visited literal element without re-emitting side effects."""
        if isinstance(expr, ast.Constant):
            return _fresh_primitive(_const_type_name(expr.value))
        if isinstance(expr, ast.Name):
            return self._lookup_name_origin(expr.id, env, scope_id, self._loc(expr), record_read=False)
        if isinstance(expr, (ast.List, ast.Tuple, ast.Set)):
            deep: set[AliasOrigin] = set()
            for e in expr.elts:
                ev = self._eval_expr_origins_only(
                    e.value if isinstance(e, ast.Starred) else e, env, heap, scope_id
                )
                deep.update(self._deep_with_heap(ev, heap) if isinstance(e, ast.Starred) else ev.all_origins())
            tname = "list" if isinstance(expr, ast.List) else ("set" if isinstance(expr, ast.Set) else "tuple")
            return ValueOrigins(
                shallow=frozenset({AliasOrigin("local", f"lit_{id(expr)}")}),
                deep=frozenset(deep),
                is_set=isinstance(expr, ast.Set),
                inferred_type=tname,
            )
        if isinstance(expr, ast.Subscript):
            base = self._eval_expr_origins_only(expr.value, env, heap, scope_id)
            deep_b = self._deep_with_heap(base, heap)
            if isinstance(expr.slice, ast.Slice):
                return ValueOrigins(
                    shallow=frozenset({AliasOrigin("local", f"slice_{id(expr)}")}),
                    deep=deep_b,
                    inferred_type=base.inferred_type,
                )
            return ValueOrigins(shallow=deep_b or frozenset({_FRESH_LOCAL}), deep=deep_b)
        return self._eval_expr(expr, env, heap, scope_id)

    def _scan_pattern_exprs(
        self,
        pattern: ast.pattern,
        env: dict[str, ValueOrigins],
        heap: dict[str, frozenset[AliasOrigin]],
        scope_id: int,
    ) -> None:
        if isinstance(pattern, ast.MatchValue):
            self._eval_expr(pattern.value, env, heap, scope_id)
        elif isinstance(pattern, ast.MatchAs) and pattern.pattern is not None:
            self._scan_pattern_exprs(pattern.pattern, env, heap, scope_id)
        elif isinstance(pattern, ast.MatchSequence):
            for p in pattern.patterns:
                self._scan_pattern_exprs(p, env, heap, scope_id)
        elif isinstance(pattern, ast.MatchMapping):
            for k in pattern.keys:
                self._eval_expr(k, env, heap, scope_id)
            for p in pattern.patterns:
                self._scan_pattern_exprs(p, env, heap, scope_id)
        elif isinstance(pattern, ast.MatchClass):
            self._eval_expr(pattern.cls, env, heap, scope_id, is_type_operand=True)
            for p in (*pattern.patterns, *pattern.kwd_patterns):
                self._scan_pattern_exprs(p, env, heap, scope_id)
        elif isinstance(pattern, ast.MatchOr):
            for p in pattern.patterns:
                self._scan_pattern_exprs(p, env, heap, scope_id)

    def _record_global_read_witness(self, name: str, loc: SourceLocation) -> None:
        _add_once(
            self.summary.reads_global,
            EffectWitness(
                code=ReasonCode.GLOBAL_READ,
                message=f"reads mutable global variable `{name}`",
                location=loc,
                call_chain=(self.fn.qualname,),
            ),
        )

    def _record_global_write_witness(self, name: str, loc: SourceLocation) -> None:
        _add_once(
            self.summary.writes_global,
            EffectWitness(
                code=ReasonCode.GLOBAL_WRITE,
                message=f"writes global variable `{name}`",
                location=loc,
                call_chain=(self.fn.qualname,),
            ),
        )

    def _record_nonlocal_read_witness(self, name: str, loc: SourceLocation) -> None:
        _add_once(
            self.summary.reads_nonlocal,
            EffectWitness(
                code=ReasonCode.NONLOCAL_READ,
                message=f"reads nonlocal variable `{name}`",
                location=loc,
                call_chain=(self.fn.qualname,),
            ),
        )

    def _record_nonlocal_write_witness(self, name: str, loc: SourceLocation) -> None:
        _add_once(
            self.summary.writes_nonlocal,
            EffectWitness(
                code=ReasonCode.NONLOCAL_WRITE,
                message=f"writes nonlocal variable `{name}`",
                location=loc,
                call_chain=(self.fn.qualname,),
            ),
        )

    def _is_immutable_import(self, canonical: str) -> bool:
        if canonical in _STDLIB_IMMUTABLE_CONSTANTS:
            return True
        if "." in canonical:
            mod_name, sym = canonical.rsplit(".", 1)
            other_mod = self.descriptors.modules_by_name.get(mod_name)
            if other_mod is not None and other_mod.scope is not None:
                if sym in other_mod.scope.immutable_constants:
                    return True
                if sym in other_mod.scope.class_scope_ids:
                    return True
                if sym in other_mod.scope.module_scope().local_funcs:
                    return True
        if canonical in self.callgraph.functions or canonical in self.callgraph.canonical_to_key:
            return True
        if self.stubs.lookup(canonical) is not None:
            return True
        return False

    def _lookup_name_origin(
        self,
        name: str,
        env: Mapping[str, ValueOrigins],
        scope_id: int,
        loc: SourceLocation,
        *,
        record_read: bool,
        is_call_target: bool = False,
        is_type_operand: bool = False,
        allow_module_value: bool = False,
    ) -> ValueOrigins:
        if name in env and name not in self.fn_scope.globals_declared and name not in self.fn_scope.nonlocals_declared:
            return env[name]
        if name in self.synthetic_names:
            return _fresh_primitive()

        sc = self.scope.scopes.get(scope_id, self.fn_scope)
        if name in self.fn_scope.free_vars or name in self.fn_scope.nonlocals_declared:
            if name not in sc.bindings or sc.node_id == self.fn_scope_id:
                if record_read and not is_call_target:
                    self._record_nonlocal_read_witness(name, loc)
                nl = frozenset({AliasOrigin("nonlocal", name)})
                return ValueOrigins(shallow=nl, deep=nl)

        ref = self.scope.resolve_name(name, scope_id)
        if ref.kind == "global":
            if name in self.scope.immutable_constants:
                vt = self.scope.module_scope().var_types.get(name)
                return _fresh_primitive(_normalize_type_str(vt, self.scope, scope_id))
            if record_read and not is_call_target and not is_type_operand and name not in self.scope.class_bases:
                if name not in self.scope.lock_globals:
                    self._record_global_read_witness(name, loc)
            vt = self.scope.module_scope().var_types.get(name)
            norm_t = _normalize_type_str(vt, self.scope, scope_id)
            if name in self.scope.lock_globals:
                norm_t = (
                    "threading.RLock"
                    if name in self.scope.reentrant_lock_globals
                    else "threading.Lock"
                )
            g = frozenset({AliasOrigin("global", name)})
            return ValueOrigins(
                shallow=g,
                deep=g,
                is_set=_is_set_type_name(norm_t),
                inferred_type=norm_t,
            )

        if ref.kind == "param":
            if name in env:
                return env[name]
            p = frozenset({AliasOrigin("param", name)})
            return ValueOrigins(shallow=p, deep=p)

        if ref.kind == "import":
            canon = ref.canonical or name
            is_mod_import = False
            mod_recs = self.scope.module_scope().bindings.get(name, ())
            if mod_recs and all(r.kind.value == "import" for r in mod_recs):
                is_mod_import = True
            if (
                record_read
                and not is_call_target
                and not is_type_operand
                and not allow_module_value
                and not is_mod_import
                and not self._is_immutable_import(canon)
            ):
                self._record_global_read_witness(canon, loc)
            g = frozenset({AliasOrigin("global", canon)})
            return ValueOrigins(shallow=g, deep=g)

        if ref.kind in ("local_func", "builtin"):
            canon = ref.canonical or name
            g = frozenset({AliasOrigin("global", canon)})
            return ValueOrigins(shallow=g, deep=g)

        if ref.kind == "local":
            if name in env:
                return env[name]
            return _unknown_value(name)

        # Unknown / undeclared name (e.g. global created dynamically or outside module).
        if record_read and not is_call_target and not is_type_operand:
            w = EffectWitness(
                code=ReasonCode.UNSUPPORTED_CONSTRUCT,
                message=f"reads unresolved identifier `{name}` (may be mutable external state)",
                location=loc,
                suggestion="Define the binding in module or local scope or pass it as a parameter.",
            )
            _add_once(self.summary.unknown_purity, w)
            _add_once(self.summary.unknown_deterministic, w)
        return _unknown_value(name)

    def _check_property_descriptor(
        self, base: ValueOrigins, attr: str, loc: SourceLocation, *, kind: str
    ) -> None:
        cls_name = base.inferred_type
        if not cls_name:
            return
        table = (
            self.descriptors.getters
            if kind == "getter"
            else (self.descriptors.setters if kind == "setter" else self.descriptors.deleters)
        )
        prop_key = table.get((self.mod.module_name, cls_name, attr))
        if prop_key is None and "." in cls_name:
            m_part, c_part = cls_name.rsplit(".", 1)
            prop_key = table.get((m_part, c_part, attr))
        if prop_key is None or prop_key not in self.callgraph.functions:
            return
        callee_fn, callee_mod = self.callgraph.functions[prop_key]
        callee_sum = self.summaries[prop_key]
        self._merge_summary_effects_only(callee_fn, callee_sum, loc)
        if 0 in callee_sum.mutates_param:
            is_deep = 0 in callee_sum.mutates_param_deep
            self._record_owner_mutation(
                base.deep if is_deep else base.shallow,
                loc,
                f"property `{callee_fn.qualname}`",
                is_deep=is_deep,
            )
        same_mod = callee_mod.filename == self.fn.filename
        if not (
            callee_fn.has_guarantees
            or (self.infer_private_helpers and same_mod and callee_fn.is_private)
        ):
            # Still surface any concrete violations computed above; also record unknown if clean.
            w = EffectWitness(
                code=ReasonCode.MISSING_CALLEE_SPEC,
                message=f"accesses unannotated @property `{callee_fn.qualname}`",
                location=loc,
                suggestion=format_stub_hint(callee_fn.qualname),
            )
            self.summary.add_all_unknown(w)

    def _check_context_manager(
        self,
        ctx_expr: ast.expr,
        ctx_val: ValueOrigins,
        is_async: bool,
        loc: SourceLocation,
        scope_id: int,
    ) -> None:
        tname = ctx_val.inferred_type
        if tname is None and isinstance(ctx_expr, ast.Name):
            if ctx_expr.id in self.scope.lock_globals:
                tname = "threading.Lock"
            else:
                ref = self.scope.resolve_name(ctx_expr.id, scope_id)
                raw = self.scope._lookup_receiver_type(ctx_expr.id, ref, scope_id)
                tname = _normalize_type_str(raw, self.scope, scope_id)
        elif tname is None and isinstance(ctx_expr, ast.Call):
            cref = self.scope.resolve_call(ctx_expr.func, scope_id)
            tname = cref.canonical

        if not is_async and tname in _BLOCKING_LOCK_TYPES:
            _add_once(
                self.summary.is_blocking,
                EffectWitness(
                    code=ReasonCode.BLOCKING_CALL,
                    message=f"acquires synchronous `{tname}` via `with {ast.unparse(ctx_expr)}:`",
                    location=loc,
                    call_chain=(self.fn.qualname, f"{tname}.acquire"),
                ),
            )
            _add_once(
                self.summary.is_impure,
                EffectWitness(
                    code=ReasonCode.IMPURE_CALL,
                    message=f"acquires/releases lock `{ast.unparse(ctx_expr)}` via `with` statement",
                    location=loc,
                    call_chain=(self.fn.qualname, f"{tname}.acquire"),
                ),
            )
            return

        if tname == "contextlib.nullcontext":
            return

        enter_name = "__aenter__" if is_async else "__enter__"
        exit_name = "__aexit__" if is_async else "__exit__"
        enter_stub = self.stubs.lookup(f"{tname}.{enter_name}") if tname else None
        exit_stub = self.stubs.lookup(f"{tname}.{exit_name}") if tname else None
        if enter_stub is not None and exit_stub is not None:
            dummy_call = ast.Call(func=ctx_expr, args=[], keywords=[])
            self._apply_stub_effects(enter_stub, loc, dummy_call, {}, {}, scope_id)
            self._apply_stub_effects(exit_stub, loc, dummy_call, {}, {}, scope_id)
            return

        label = tname or ast.unparse(ctx_expr)
        self.summary.add_all_unknown(
            EffectWitness(
                code=ReasonCode.MISSING_CALLEE_SPEC,
                message=(
                    f"context manager `{label}` does not declare `{enter_name}`/`{exit_name}` "
                    "effect guarantees"
                ),
                location=loc,
                suggestion=f"Add `.guarantees.pyi` stubs for `{label}.{enter_name}` and `{label}.{exit_name}`.",
            )
        )

    def _eval_expr(
        self,
        expr: ast.AST,
        env: dict[str, ValueOrigins],
        heap: dict[str, frozenset[AliasOrigin]],
        scope_id: int,
        *,
        is_call_target: bool = False,
        is_type_operand: bool = False,
        allow_module_value: bool = False,
    ) -> ValueOrigins:
        if isinstance(expr, ast.Constant):
            return _fresh_primitive(_const_type_name(expr.value))

        if isinstance(expr, ast.Name):
            return self._lookup_name_origin(
                expr.id,
                env,
                scope_id,
                self._loc(expr),
                record_read=isinstance(expr.ctx, ast.Load),
                is_call_target=is_call_target,
                is_type_operand=is_type_operand,
                allow_module_value=allow_module_value,
            )

        if isinstance(expr, (ast.List, ast.Tuple, ast.Set)):
            deep: set[AliasOrigin] = set()
            is_ordered_lit = isinstance(expr, (ast.List, ast.Tuple))
            for e in expr.elts:
                if isinstance(e, ast.Starred):
                    sv = self._eval_expr(e.value, env, heap, scope_id)
                    if is_ordered_lit and sv.is_set:
                        _add_once(
                            self.summary.is_nondeterministic,
                            EffectWitness(
                                code=ReasonCode.NONDETERMINISTIC_OP,
                                message=f"unpacks unordered set `{ast.unparse(e.value)}` into ordered literal",
                                location=self._loc(e),
                                call_chain=(self.fn.qualname,),
                            ),
                        )
                    deep.update(self._deep_with_heap(sv, heap))
                else:
                    ev = self._eval_expr(e, env, heap, scope_id)
                    deep.update(ev.all_origins() | self._deep_with_heap(ev, heap))
            alloc = AliasOrigin("local", f"lit_{id(expr)}")
            if deep:
                heap[alloc.name] = heap.get(alloc.name, frozenset()) | frozenset(deep)
            tname = (
                "list"
                if isinstance(expr, ast.List)
                else ("set" if isinstance(expr, ast.Set) else "tuple")
            )
            return ValueOrigins(
                shallow=frozenset({alloc}),
                deep=frozenset(deep),
                is_set=isinstance(expr, ast.Set),
                inferred_type=tname,
            )

        if isinstance(expr, ast.Dict):
            deep_d: set[AliasOrigin] = set()
            for k, v in zip(expr.keys, expr.values):
                if k is None:
                    vv = self._eval_expr(v, env, heap, scope_id)
                    deep_d.update(self._deep_with_heap(vv, heap))
                else:
                    kv = self._eval_expr(k, env, heap, scope_id)
                    vv = self._eval_expr(v, env, heap, scope_id)
                    deep_d.update(kv.all_origins() | self._deep_with_heap(kv, heap))
                    deep_d.update(vv.all_origins() | self._deep_with_heap(vv, heap))
            alloc = AliasOrigin("local", f"dict_{id(expr)}")
            if deep_d:
                heap[alloc.name] = heap.get(alloc.name, frozenset()) | frozenset(deep_d)
            return ValueOrigins(
                shallow=frozenset({alloc}),
                deep=frozenset(deep_d),
                is_set=False,
                inferred_type="dict",
            )

        if isinstance(expr, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            return self._eval_comprehension(expr, env, heap, scope_id)

        if isinstance(expr, ast.JoinedStr):
            for v in expr.values:
                self._eval_expr(v, env, heap, scope_id)
            return _fresh_primitive("str")

        if isinstance(expr, ast.FormattedValue):
            fv = self._eval_expr(expr.value, env, heap, scope_id)
            if fv.is_set:
                _add_once(
                    self.summary.is_nondeterministic,
                    EffectWitness(
                        code=ReasonCode.NONDETERMINISTIC_OP,
                        message=f"formats unordered set `{ast.unparse(expr.value)}` inside f-string",
                        location=self._loc(expr.value),
                        call_chain=(self.fn.qualname,),
                    ),
                )
            if expr.format_spec is not None:
                self._eval_expr(expr.format_spec, env, heap, scope_id)
            return _fresh_primitive("str")

        if isinstance(expr, ast.Subscript):
            base = self._eval_expr(expr.value, env, heap, scope_id)
            self._eval_expr(expr.slice, env, heap, scope_id)
            if isinstance(expr.slice, ast.Slice):
                if base.inferred_type in ("str", "bytes"):
                    return _fresh_primitive(base.inferred_type)
                deep_s = self._deep_with_heap(base, heap)
                alloc = AliasOrigin("local", f"slice_{id(expr)}")
                if deep_s:
                    heap[alloc.name] = heap.get(alloc.name, frozenset()) | deep_s
                return ValueOrigins(
                    shallow=frozenset({alloc}),
                    deep=deep_s,
                    is_set=False,
                    inferred_type=base.inferred_type,
                )
            if base.inferred_type in ("str", "bytes"):
                return _fresh_primitive("str" if base.inferred_type == "str" else "int")
            elem = self._deep_with_heap(base, heap) or frozenset({_FRESH_LOCAL})
            return ValueOrigins(shallow=elem, deep=elem)

        if isinstance(expr, ast.Slice):
            if expr.lower is not None:
                self._eval_expr(expr.lower, env, heap, scope_id)
            if expr.upper is not None:
                self._eval_expr(expr.upper, env, heap, scope_id)
            if expr.step is not None:
                self._eval_expr(expr.step, env, heap, scope_id)
            return _fresh_primitive("slice")

        if isinstance(expr, ast.Attribute):
            loc = self._loc(expr)
            chain = extract_attr_chain(expr)
            if not is_call_target and not is_type_operand and chain is not None:
                rref = self.scope.resolve_name(chain[0], scope_id)
                if rref.kind == "global" and chain[0] in self.scope.class_scope_ids:
                    if not (len(chain) == 2 and (chain[0], chain[1]) in self.scope.class_methods):
                        self._record_global_read_witness(".".join(chain), loc)
                elif rref.kind == "import" and rref.canonical is not None:
                    full = ".".join([rref.canonical, *chain[1:]])
                    if not allow_module_value and not self._is_immutable_import(full):
                        self._record_global_read_witness(full, loc)
            base = self._eval_expr(
                expr.value,
                env,
                heap,
                scope_id,
                is_call_target=is_call_target,
                is_type_operand=is_type_operand,
                allow_module_value=True,
            )
            if not is_call_target and not is_type_operand:
                self._check_property_descriptor(base, expr.attr, loc, kind="getter")
            deep_a = self._deep_with_heap(base, heap) or base.shallow
            return ValueOrigins(shallow=deep_a, deep=deep_a)

        if isinstance(expr, ast.BoolOp):
            acc: ValueOrigins | None = None
            for val in expr.values:
                vv = self._eval_expr(val, env, heap, scope_id)
                acc = vv if acc is None else acc.join(vv)
            return acc if acc is not None else _fresh_primitive("bool")

        if isinstance(expr, ast.BinOp):
            lv = self._eval_expr(expr.left, env, heap, scope_id)
            rv = self._eval_expr(expr.right, env, heap, scope_id)
            lt, rt = lv.inferred_type, rv.inferred_type
            if (lv.is_set or rv.is_set) and isinstance(
                expr.op, (ast.BitOr, ast.BitAnd, ast.Sub, ast.BitXor)
            ):
                both_frozen = lt == "frozenset" and rt == "frozenset"
                deep_set = self._deep_with_heap(lv, heap) | self._deep_with_heap(rv, heap)
                alloc = AliasOrigin("local", f"bin_{id(expr)}")
                if deep_set:
                    heap[alloc.name] = heap.get(alloc.name, frozenset()) | deep_set
                return ValueOrigins(
                    shallow=frozenset({alloc}),
                    deep=deep_set,
                    is_set=True,
                    inferred_type="frozenset" if both_frozen else "set",
                )
            if lt in ("int", "float", "bool", "complex") and rt in ("int", "float", "bool", "complex"):
                if "complex" in (lt, rt):
                    res_t = "complex"
                elif "float" in (lt, rt) or isinstance(expr.op, ast.Div):
                    res_t = "float"
                else:
                    res_t = "int"
                return _fresh_primitive(res_t)
            if lt in ("str", "bytes") and (rt == lt or rt == "int"):
                return _fresh_primitive(lt)
            if lt in ("list", "tuple", "dict", "bytearray") or rt in ("list", "tuple", "dict", "bytearray"):
                deep_b = self._deep_with_heap(lv, heap) | self._deep_with_heap(rv, heap)
                alloc = AliasOrigin("local", f"bin_{id(expr)}")
                if deep_b:
                    heap[alloc.name] = heap.get(alloc.name, frozenset()) | deep_b
                res_t = lt if lt in ("list", "tuple", "dict", "bytearray") else rt
                return ValueOrigins(
                    shallow=frozenset({alloc}),
                    deep=deep_b,
                    is_set=False,
                    inferred_type=res_t,
                )
            return ValueOrigins(
                shallow=lv.shallow | rv.shallow,
                deep=self._deep_with_heap(lv, heap) | self._deep_with_heap(rv, heap),
            )

        if isinstance(expr, ast.UnaryOp):
            ov = self._eval_expr(expr.operand, env, heap, scope_id)
            if isinstance(expr.op, ast.Not):
                return _fresh_primitive("bool")
            if ov.inferred_type in ("int", "float", "bool", "complex"):
                return _fresh_primitive("int" if ov.inferred_type == "bool" else ov.inferred_type)
            return ov

        if isinstance(expr, ast.Compare):
            self._eval_expr(expr.left, env, heap, scope_id)
            for comp in expr.comparators:
                self._eval_expr(comp, env, heap, scope_id)
            return _fresh_primitive("bool")

        if isinstance(expr, ast.IfExp):
            self._eval_expr(expr.test, env, heap, scope_id)
            bv = self._eval_expr(expr.body, env, heap, scope_id)
            ev = self._eval_expr(expr.orelse, env, heap, scope_id)
            return bv.join(ev)

        if isinstance(expr, ast.NamedExpr):
            vv = self._eval_expr(expr.value, env, heap, scope_id)
            self._bind_name(expr.target.id, vv, self._loc(expr.target), env)
            return vv

        if isinstance(expr, ast.Await):
            return self._eval_expr(expr.value, env, heap, scope_id)

        if isinstance(expr, ast.Lambda):
            for d in expr.args.defaults:
                self._eval_expr(d, env, heap, scope_id)
            for d in expr.args.kw_defaults:
                if d is not None:
                    self._eval_expr(d, env, heap, scope_id)
            return ValueOrigins(
                shallow=frozenset({AliasOrigin("local", f"lam_{id(expr)}")}),
                deep=frozenset(),
                inferred_type="callable",
            )

        if isinstance(expr, ast.Call):
            return self._eval_call(expr, env, heap, scope_id)

        if isinstance(expr, ast.Starred):
            return self._eval_expr(expr.value, env, heap, scope_id)

        # Conservative fallback for yield, yield from, or future AST expression kinds.
        for child in ast.iter_child_nodes(expr):
            if isinstance(child, ast.expr):
                self._eval_expr(child, env, heap, scope_id)
        return _unknown_value(ast.unparse(expr))

    def _eval_comprehension(
        self,
        expr: ast.ListComp | ast.SetComp | ast.DictComp | ast.GeneratorExp,
        enclosing_env: dict[str, ValueOrigins],
        heap: dict[str, frozenset[AliasOrigin]],
        scope_id: int,
    ) -> ValueOrigins:
        child_sid = id(expr) if id(expr) in self.scope.scopes else scope_id
        comp_env = dict(enclosing_env)
        target_names_all: set[str] = set()

        for gi, gen in enumerate(expr.generators):
            iter_sid = scope_id if gi == 0 else child_sid
            iter_val = self._eval_expr(gen.iter, enclosing_env if gi == 0 else comp_env, heap, iter_sid)
            if iter_val.is_set:
                _add_once(
                    self.summary.is_nondeterministic,
                    EffectWitness(
                        code=ReasonCode.NONDETERMINISTIC_OP,
                        message=f"comprehension iterates over unordered set `{ast.unparse(gen.iter)}`",
                        location=self._loc(gen.iter),
                        call_chain=(self.fn.qualname,),
                    ),
                )
            elem_orig = self._deep_with_heap(iter_val, heap) or frozenset({_FRESH_LOCAL})
            elem_val = ValueOrigins(shallow=elem_orig, deep=elem_orig)
            for tname, _ in collect_target_names(gen.target):
                comp_env[tname] = elem_val
                target_names_all.add(tname)
            for cond in gen.ifs:
                self._eval_expr(cond, comp_env, heap, child_sid)

        deep_out: set[AliasOrigin] = set()
        if isinstance(expr, ast.DictComp):
            kv = self._eval_expr(expr.key, comp_env, heap, child_sid)
            vv = self._eval_expr(expr.value, comp_env, heap, child_sid)
            deep_out.update(kv.all_origins() | self._deep_with_heap(kv, heap))
            deep_out.update(vv.all_origins() | self._deep_with_heap(vv, heap))
            tname = "dict"
        else:
            ev = self._eval_expr(expr.elt, comp_env, heap, child_sid)
            deep_out.update(ev.all_origins() | self._deep_with_heap(ev, heap))
            tname = (
                "list"
                if isinstance(expr, ast.ListComp)
                else ("set" if isinstance(expr, ast.SetComp) else "generator")
            )

        # Propagate PEP 572 walrus writes back to enclosing function scope.
        for k, v in comp_env.items():
            if k not in target_names_all:
                if k not in enclosing_env:
                    enclosing_env[k] = v
                elif enclosing_env[k] != v:
                    enclosing_env[k] = enclosing_env[k].join(v)

        alloc = AliasOrigin("local", f"comp_{id(expr)}")
        if deep_out:
            heap[alloc.name] = heap.get(alloc.name, frozenset()) | frozenset(deep_out)
        return ValueOrigins(
            shallow=frozenset({alloc}),
            deep=frozenset(deep_out),
            is_set=isinstance(expr, ast.SetComp),
            inferred_type=tname,
        )

    def _eval_lambda_invocation(
        self,
        lam: ast.Lambda,
        arg_vals: list[ValueOrigins],
        env: dict[str, ValueOrigins],
        heap: dict[str, frozenset[AliasOrigin]],
        scope_id: int,
    ) -> ValueOrigins:
        lam_sid = id(lam) if id(lam) in self.scope.scopes else scope_id
        lam_env = dict(env)
        lam_params = [*lam.args.posonlyargs, *lam.args.args, *lam.args.kwonlyargs]
        for idx, p in enumerate(lam_params):
            if idx < len(arg_vals):
                lam_env[p.arg] = arg_vals[idx]
            else:
                lam_env[p.arg] = _unknown_value(p.arg)
        if lam.args.vararg is not None:
            extra_deep: set[AliasOrigin] = set()
            for av in arg_vals[len(lam_params) :]:
                extra_deep.update(av.all_origins())
            lam_env[lam.args.vararg.arg] = ValueOrigins(
                shallow=frozenset({_FRESH_LOCAL}),
                deep=frozenset(extra_deep) or frozenset({AliasOrigin("unknown", lam.args.vararg.arg)}),
                inferred_type="tuple",
            )
        if lam.args.kwarg is not None:
            lam_env[lam.args.kwarg.arg] = _unknown_value(lam.args.kwarg.arg)
        return self._eval_expr(lam.body, lam_env, heap, lam_sid)

    def _invoke_callback_expr(
        self,
        cb_expr: ast.expr,
        elem_val: ValueOrigins,
        loc: SourceLocation,
        env: dict[str, ValueOrigins],
        heap: dict[str, frozenset[AliasOrigin]],
        scope_id: int,
    ) -> None:
        if isinstance(cb_expr, ast.Constant) and cb_expr.value is None:
            return
        if isinstance(cb_expr, ast.Lambda):
            self._eval_lambda_invocation(cb_expr, [elem_val], env, heap, scope_id)
            return
        synth_call = ast.Call(func=cb_expr, args=[], keywords=[])
        ast.copy_location(synth_call, cb_expr)
        cb_ref = self.scope.resolve_call(cb_expr, scope_id)
        callee_key = self._resolve_workspace_key(cb_ref)
        if callee_key is not None and callee_key in self.callgraph.functions:
            callee_fn, callee_mod = self.callgraph.functions[callee_key]
            same_mod = callee_mod.filename == self.fn.filename
            if callee_fn.has_guarantees or (
                self.infer_private_helpers and same_mod and callee_fn.is_private
            ):
                callee_sum = self.summaries[callee_key]
                self._merge_summary_effects_only(callee_fn, callee_sum, loc)
                offset = 1 if (
                    callee_fn.has_implicit_receiver()
                    and isinstance(cb_expr, ast.Attribute)
                    and not _is_unbound_type_call(synth_call, self.scope, scope_id)
                ) else 0
                for pidx in callee_sum.mutates_param:
                    is_deep = pidx in callee_sum.mutates_param_deep
                    if offset == 1 and pidx == 0 and isinstance(cb_expr, ast.Attribute):
                        rv = self._eval_expr_origins_only(cb_expr.value, env, heap, scope_id)
                        self._record_owner_mutation(
                            self._deep_with_heap(rv, heap) if is_deep else rv.shallow,
                            loc,
                            f"callback `{callee_fn.qualname}`",
                            is_deep=is_deep,
                        )
                    else:
                        self._record_owner_mutation(
                            self._deep_with_heap(elem_val, heap) if is_deep else elem_val.shallow,
                            loc,
                            f"callback `{callee_fn.qualname}`",
                            is_deep=is_deep,
                        )
                return
            self.summary.add_all_unknown(
                EffectWitness(
                    code=ReasonCode.MISSING_CALLEE_SPEC,
                    message=f"passes unannotated callback `{callee_fn.qualname}`",
                    location=loc,
                    suggestion=format_stub_hint(callee_fn.qualname),
                )
            )
            return

        cb_stub = self.stubs.lookup(cb_ref.canonical)
        if cb_stub is not None:
            if cb_stub.canonical_name in _RECEIVER_ONLY_MUTATORS:
                self._record_owner_mutation(
                    elem_val.shallow, loc, f"callback `{cb_stub.canonical_name}`"
                )
            self._apply_stub_effects(cb_stub, loc, synth_call, env, heap, scope_id)
            return

        label = cb_ref.canonical or ast.unparse(cb_expr)
        self.summary.add_all_unknown(
            EffectWitness(
                code=ReasonCode.MISSING_CALLEE_SPEC,
                message=f"passes unannotated/dynamic callback `{label}`",
                location=loc,
                suggestion=format_stub_hint(label),
            )
        )

    def _resolve_workspace_key(self, ref: object) -> str | None:
        node_id = getattr(ref, "local_func_node_id", None)
        if node_id is not None:
            local_fn = self.mod.functions_by_id.get(node_id)
            if local_fn is not None:
                return self.callgraph.key_for_function(local_fn)
        canon = getattr(ref, "canonical", None)
        if canon is not None:
            if canon in self.callgraph.canonical_to_key:
                return self.callgraph.canonical_to_key[canon]
            if canon in self.callgraph.functions:
                return canon
        return None

    def _eval_call(
        self,
        call: ast.Call,
        env: dict[str, ValueOrigins],
        heap: dict[str, frozenset[AliasOrigin]],
        scope_id: int,
    ) -> ValueOrigins:
        loc = self._loc(call)
        ref = self.scope.resolve_call(call.func, scope_id)

        # Immediately invoked lambda: `(lambda x: ...)(arg)`
        if isinstance(call.func, ast.Lambda):
            for d in call.func.args.defaults:
                self._eval_expr(d, env, heap, scope_id)
            for d in call.func.args.kw_defaults:
                if d is not None:
                    self._eval_expr(d, env, heap, scope_id)
            arg_vals = [
                self._eval_expr(a.value if isinstance(a, ast.Starred) else a, env, heap, scope_id)
                for a in call.args
            ]
            for kw in call.keywords:
                self._eval_expr(kw.value, env, heap, scope_id)
            return self._eval_lambda_invocation(call.func, arg_vals, env, heap, scope_id)

        # Evaluate receiver (when Attribute) and arguments in source order.
        recv_val: ValueOrigins | None = None
        if isinstance(call.func, ast.Attribute):
            recv_val = self._eval_expr(
                call.func.value, env, heap, scope_id, is_call_target=True, allow_module_value=True
            )
        elif not isinstance(call.func, ast.Name):
            self._eval_expr(call.func, env, heap, scope_id)

        is_type_check = _is_type_check_builtin(ref.canonical)
        arg_vals: list[ValueOrigins] = []
        for idx, arg in enumerate(call.args):
            target_arg = arg.value if isinstance(arg, ast.Starred) else arg
            av = self._eval_expr(
                target_arg,
                env,
                heap,
                scope_id,
                is_type_operand=(is_type_check and idx >= 1),
            )
            if isinstance(arg, ast.Starred) and av.is_set:
                _add_once(
                    self.summary.is_nondeterministic,
                    EffectWitness(
                        code=ReasonCode.NONDETERMINISTIC_OP,
                        message=f"unpacks unordered set `{ast.unparse(target_arg)}` into positional arguments",
                        location=self._loc(arg),
                        call_chain=(self.fn.qualname,),
                    ),
                )
            arg_vals.append(av)

        kw_vals: dict[str, ValueOrigins] = {}
        extra_kw_vals: list[ValueOrigins] = []
        for kw in call.keywords:
            kv = self._eval_expr(kw.value, env, heap, scope_id)
            if kw.arg is None:
                extra_kw_vals.append(kv)
            else:
                kw_vals[kw.arg] = kv

        # Refine method canonical name using flow-sensitive receiver type if scope couldn't infer it.
        canonical = ref.canonical
        if (
            canonical is None
            and isinstance(call.func, ast.Attribute)
            and recv_val is not None
            and recv_val.inferred_type is not None
        ):
            inferred = recv_val.inferred_type
            candidate = f"{inferred}.{call.func.attr}"
            if (
                candidate not in _RECEIVER_ONLY_MUTATORS
                and candidate not in self.callgraph.canonical_to_key
                and candidate not in self.callgraph.functions
                and self.stubs.lookup(candidate) is None
            ):
                root_cls = inferred.split(".", 1)[0]
                t_ref = self.scope.resolve_name(root_cls, scope_id)
                if t_ref.kind == "import" and t_ref.canonical:
                    qualified = f"{t_ref.canonical}{inferred[len(root_cls):]}.{call.func.attr}"
                else:
                    qualified = f"{self.mod.module_name}.{inferred}.{call.func.attr}"
                if (
                    qualified in self.callgraph.canonical_to_key
                    or qualified in self.callgraph.functions
                    or self.stubs.lookup(qualified) is not None
                ):
                    canonical = qualified
                else:
                    canonical = candidate
            else:
                canonical = candidate

        # Check order-sensitive set/frozenset operations.
        self._check_set_order_call(canonical, call, recv_val, arg_vals, loc)

        # Check higher-order callback kwargs and positional callbacks.
        self._check_call_callbacks(canonical, call, recv_val, arg_vals, kw_vals, loc, env, heap, scope_id)

        # 1. Explicit receiver-only container mutator (both bound `arr.append(x)` and unbound `list.append(arr, x)`).
        if canonical in _RECEIVER_ONLY_MUTATORS and isinstance(call.func, ast.Attribute):
            is_unbound = _is_unbound_type_call(call, self.scope, scope_id)
            mut_target: ValueOrigins
            elem_args: list[ValueOrigins]
            if is_unbound:
                if arg_vals:
                    mut_target = arg_vals[0]
                    elem_args = arg_vals[1:]
                elif "self" in kw_vals:
                    mut_target = kw_vals["self"]
                    elem_args = []
                else:
                    mut_target = _unknown_value(ast.unparse(call))
                    elem_args = arg_vals
            else:
                assert recv_val is not None
                mut_target = recv_val
                elem_args = arg_vals
            is_deep_recv = (
                self._is_nested_target(call.args[0])
                if (is_unbound and call.args)
                else (not is_unbound and self._is_nested_target(call.func.value))
            )
            self._record_owner_mutation(
                mut_target.shallow, loc, f"`{ast.unparse(call)}`", is_deep=is_deep_recv
            )
            # Propagate inserted element origins into local container's deep heap slot.
            stored: set[AliasOrigin] = set()
            method_name = call.func.attr
            for ea in elem_args:
                if method_name in ("extend", "update", "intersection_update", "difference_update", "symmetric_difference_update"):
                    stored.update(self._deep_with_heap(ea, heap))
                else:
                    stored.update(ea.all_origins() | self._deep_with_heap(ea, heap))
            for kname, kv in kw_vals.items():
                if method_name == "sort" and kname in ("key", "reverse"):
                    continue
                if method_name == "update":
                    stored.update(kv.all_origins() | self._deep_with_heap(kv, heap))
                elif not (is_unbound and kname == "self"):
                    stored.update(kv.all_origins() | self._deep_with_heap(kv, heap))
            for ek in extra_kw_vals:
                stored.update(self._deep_with_heap(ek, heap))
            self._record_heap_store(mut_target.shallow, frozenset(stored), heap)

            # Still apply non-impurity stub markers (e.g. set.pop @nondeterministic, list.extend missing @non_blocking).
            stub = self.stubs.lookup(canonical)
            if stub is not None:
                self._apply_stub_effects(
                    stub, loc, call, env, heap, scope_id, skip_impure=True
                )
            elif method_name == "pop" and mut_target.is_set:
                _add_once(
                    self.summary.is_nondeterministic,
                    EffectWitness(
                        code=ReasonCode.NONDETERMINISTIC_OP,
                        message=f"`{ast.unparse(call)}` removes an arbitrary element from unordered set",
                        location=loc,
                        call_chain=(self.fn.qualname,),
                    ),
                )
            if method_name in ("pop", "popitem", "setdefault"):
                ed = self._deep_with_heap(mut_target, heap)
                if method_name == "setdefault" and len(elem_args) >= 2:
                    ed = ed | elem_args[1].all_origins()
                return ValueOrigins(shallow=ed or frozenset({_FRESH_LOCAL}), deep=ed)
            return _fresh_primitive("None")

        # 2. Local / workspace function (resolved via unique callgraph key).
        callee_key = self._resolve_workspace_key(ref)
        if callee_key is None and canonical is not None and "." in canonical:
            if canonical in self.callgraph.canonical_to_key:
                callee_key = self.callgraph.canonical_to_key[canonical]
            elif canonical in self.callgraph.functions:
                callee_key = canonical
        if callee_key is not None and callee_key in self.callgraph.functions:
            callee_fn, callee_mod = self.callgraph.functions[callee_key]
            same_module = callee_mod.filename == self.fn.filename
            if callee_fn.has_guarantees or (
                self.infer_private_helpers and same_module and callee_fn.is_private
            ):
                return self._merge_callee_call(
                    callee_fn=callee_fn,
                    callee_sum=self.summaries[callee_key],
                    call=call,
                    recv_val=recv_val,
                    arg_vals=arg_vals,
                    kw_vals=kw_vals,
                    extra_kw_vals=extra_kw_vals,
                    loc=loc,
                    heap=heap,
                    scope_id=scope_id,
                )
            stub = self.stubs.lookup(canonical)
            if stub is not None:
                self._apply_stub_effects(stub, loc, call, env, heap, scope_id)
                return self._stub_return_origins(
                    canonical or stub.canonical_name,
                    stub,
                    call,
                    recv_val,
                    arg_vals,
                    kw_vals,
                    extra_kw_vals,
                    heap,
                )
            self.summary.add_all_unknown(
                EffectWitness(
                    code=ReasonCode.MISSING_CALLEE_SPEC,
                    message=f"calls unannotated function `{callee_fn.qualname}`",
                    location=loc,
                    suggestion=format_stub_hint(callee_fn.qualname),
                )
            )
            return _unknown_value(callee_fn.qualname)

        # 3. Stub lookup (bundled stdlib or user .guarantees.pyi).
        stub = self.stubs.lookup(canonical)
        if stub is not None:
            self._apply_stub_effects(stub, loc, call, env, heap, scope_id)
            return self._stub_return_origins(
                canonical or stub.canonical_name, stub, call, recv_val, arg_vals, kw_vals, extra_kw_vals, heap
            )

        # 4. Pure set algebra methods on known set/frozenset values.
        if (
            isinstance(call.func, ast.Attribute)
            and recv_val is not None
            and recv_val.is_set
            and call.func.attr in _SET_RETURNING_METHODS
        ):
            deep_u = set(self._deep_with_heap(recv_val, heap))
            for av in arg_vals:
                deep_u.update(self._deep_with_heap(av, heap))
            alloc = AliasOrigin("local", f"setop_{id(call)}")
            if deep_u:
                heap[alloc.name] = heap.get(alloc.name, frozenset()) | frozenset(deep_u)
            return ValueOrigins(
                shallow=frozenset({alloc}),
                deep=frozenset(deep_u),
                is_set=True,
                inferred_type=recv_val.inferred_type or "set",
            )

        # 5. Builtin exception constructor call (pure allocation).
        if ref.kind == "builtin" and ref.canonical is not None:
            if normalize_exc_name(ref.canonical) in BUILTIN_EXCEPTION_NAMES:
                return _fresh_primitive(normalize_exc_name(ref.canonical))

        # 6. Unknown external / dynamic callee.
        # Inspect any lambda passed to an unannotated callee so obvious mutations/IO still surface.
        for a in call.args:
            if isinstance(a, ast.Lambda):
                self._eval_lambda_invocation(a, [], env, heap, scope_id)
        for kw in call.keywords:
            if isinstance(kw.value, ast.Lambda):
                self._eval_lambda_invocation(kw.value, [], env, heap, scope_id)

        label = canonical or ast.unparse(call.func)
        self.summary.add_all_unknown(
            EffectWitness(
                code=ReasonCode.MISSING_CALLEE_SPEC,
                message=f"calls unannotated external function `{label}`",
                location=loc,
                suggestion=format_stub_hint(label),
            )
        )
        return _unknown_value(label)

    def _check_set_order_call(
        self,
        canonical: str | None,
        call: ast.Call,
        recv_val: ValueOrigins | None,
        arg_vals: list[ValueOrigins],
        loc: SourceLocation,
    ) -> None:
        if canonical in _SET_ORDER_SENSITIVE_CALLS:
            for av in arg_vals:
                if av.is_set:
                    _add_once(
                        self.summary.is_nondeterministic,
                        EffectWitness(
                            code=ReasonCode.NONDETERMINISTIC_OP,
                            message=f"`{canonical}` consumes unordered set in order-sensitive call `{ast.unparse(call)}`",
                            location=loc,
                            call_chain=(self.fn.qualname,),
                        ),
                    )
                    return
        if (
            canonical is None
            and isinstance(call.func, ast.Attribute)
            and call.func.attr == "join"
            and any(av.is_set for av in arg_vals)
        ):
            _add_once(
                self.summary.is_nondeterministic,
                EffectWitness(
                    code=ReasonCode.NONDETERMINISTIC_OP,
                    message=f"`.join()` consumes unordered set in `{ast.unparse(call)}`",
                    location=loc,
                    call_chain=(self.fn.qualname,),
                ),
            )
        del recv_val

    def _check_call_callbacks(
        self,
        canonical: str | None,
        call: ast.Call,
        recv_val: ValueOrigins | None,
        arg_vals: list[ValueOrigins],
        kw_vals: dict[str, ValueOrigins],
        loc: SourceLocation,
        env: dict[str, ValueOrigins],
        heap: dict[str, frozenset[AliasOrigin]],
        scope_id: int,
    ) -> None:
        if canonical is None:
            return
        elem_orig: set[AliasOrigin] = set()
        if canonical in ("list.sort", "builtins.list.sort") and recv_val is not None:
            if _is_unbound_type_call(call, self.scope, scope_id) and arg_vals:
                elem_orig.update(self._deep_with_heap(arg_vals[0], heap))
            else:
                elem_orig.update(self._deep_with_heap(recv_val, heap))
        elif arg_vals:
            if canonical in ("builtins.map", "builtins.filter"):
                for av in arg_vals[1:]:
                    elem_orig.update(self._deep_with_heap(av, heap))
            else:
                elem_orig.update(self._deep_with_heap(arg_vals[0], heap))
        elem_val = ValueOrigins(
            shallow=frozenset(elem_orig) or frozenset({AliasOrigin("unknown", "callback_arg")}),
            deep=frozenset(elem_orig) or frozenset({AliasOrigin("unknown", "callback_arg")}),
        )

        cb_names = _CALLBACK_KWARGS.get(canonical)
        if cb_names is not None:
            for kw in call.keywords:
                if kw.arg in cb_names:
                    self._invoke_callback_expr(kw.value, elem_val, loc, env, heap, scope_id)

        if canonical in ("builtins.map", "builtins.filter", "functools.reduce") and call.args:
            self._invoke_callback_expr(call.args[0], elem_val, loc, env, heap, scope_id)

        if canonical == "re.sub":
            repl_expr: ast.expr | None = None
            repl_val: ValueOrigins | None = None
            if len(call.args) >= 2:
                repl_expr = call.args[1]
                repl_val = arg_vals[1]
            else:
                for kw in call.keywords:
                    if kw.arg == "repl":
                        repl_expr = kw.value
                        repl_val = kw_vals.get("repl")
                        break
            if repl_expr is not None:
                is_str_repl = (
                    (isinstance(repl_expr, ast.Constant) and isinstance(repl_expr.value, (str, bytes)))
                    or (repl_val is not None and repl_val.inferred_type in ("str", "bytes"))
                )
                if not is_str_repl:
                    self._invoke_callback_expr(
                        repl_expr, _unknown_value("re.Match"), loc, env, heap, scope_id
                    )

    def _merge_summary_effects_only(
        self, callee_fn: ParsedFunction, callee_sum: EffectSummary, loc: SourceLocation
    ) -> None:
        if callee_fn.node is self.fn.node:
            # Direct self-recursion: every witness in `callee_sum` already belongs to `self.fn`.
            return

        def _wrap(w: EffectWitness) -> EffectWitness:
            return EffectWitness(
                code=w.code,
                message=f"via `{callee_fn.qualname}`: {w.message}",
                location=loc,
                call_chain=(self.fn.qualname, *(w.call_chain or (callee_fn.qualname,))),
                suggestion=w.suggestion,
            )

        pairs: tuple[tuple[list[EffectWitness], list[EffectWitness]], ...] = (
            (self.summary.reads_global, callee_sum.reads_global),
            (self.summary.writes_global, callee_sum.writes_global),
            (self.summary.reads_nonlocal, callee_sum.reads_nonlocal),
            (self.summary.writes_nonlocal, callee_sum.writes_nonlocal),
            (self.summary.performs_io, callee_sum.performs_io),
            (self.summary.is_impure, callee_sum.is_impure),
            (self.summary.is_blocking, callee_sum.is_blocking),
            (self.summary.is_nondeterministic, callee_sum.is_nondeterministic),
            (self.summary.infinite_cpu_loop, callee_sum.infinite_cpu_loop),
            (self.summary.unbounded_cpu_loop, callee_sum.unbounded_cpu_loop),
            (self.summary.mutates_unknown_owner, callee_sum.mutates_unknown_owner),
            (self.summary.unknown_purity, callee_sum.unknown_purity),
            (self.summary.unknown_read_only, callee_sum.unknown_read_only),
            (self.summary.unknown_no_io, callee_sum.unknown_no_io),
            (self.summary.unknown_non_blocking, callee_sum.unknown_non_blocking),
            (self.summary.unknown_deterministic, callee_sum.unknown_deterministic),
        )
        for dst, src in pairs:
            for w in src:
                if self.fn.qualname in w.call_chain:
                    continue
                _add_once(dst, _wrap(w))

    def _merge_callee_call(
        self,
        *,
        callee_fn: ParsedFunction,
        callee_sum: EffectSummary,
        call: ast.Call,
        recv_val: ValueOrigins | None,
        arg_vals: list[ValueOrigins],
        kw_vals: dict[str, ValueOrigins],
        extra_kw_vals: list[ValueOrigins],
        loc: SourceLocation,
        heap: dict[str, frozenset[AliasOrigin]],
        scope_id: int,
    ) -> ValueOrigins:
        self._merge_summary_effects_only(callee_fn, callee_sum, loc)

        callee_params = callee_fn.param_names()
        callee_defaults = _params_with_defaults(callee_fn)
        is_bound = False
        if isinstance(call.func, ast.Attribute) and callee_fn.has_implicit_receiver():
            if callee_fn.is_classmethod:
                is_bound = True
            elif not _is_unbound_type_call(call, self.scope, scope_id):
                is_bound = True
        offset = 1 if is_bound else 0

        first_star = next(
            (i for i, a in enumerate(call.args) if isinstance(a, ast.Starred)),
            len(call.args),
        )

        def _caller_arg_for(pidx: int) -> tuple[ValueOrigins | None, bool, bool]:
            """Return ``(value, is_nested_expr, is_ambiguous_star)`` for callee parameter ``pidx``."""
            if offset == 1 and pidx == 0:
                if callee_fn.is_classmethod:
                    cls_orig = frozenset(
                        {AliasOrigin("global", callee_fn.enclosing_class or callee_fn.qualname)}
                    )
                    return (ValueOrigins(shallow=cls_orig, deep=cls_orig), False, False)
                is_nested = (
                    isinstance(call.func, ast.Attribute)
                    and self._is_nested_target(call.func.value)
                )
                return (recv_val, is_nested, False)
            pos = pidx - offset
            if 0 <= pos < first_star:
                return (arg_vals[pos], self._is_nested_target(call.args[pos]), False)
            if pidx < len(callee_params):
                pname = callee_params[pidx]
                if pname in kw_vals:
                    kw_node = next(kw.value for kw in call.keywords if kw.arg == pname)
                    return (kw_vals[pname], self._is_nested_target(kw_node), False)
            if first_star < len(call.args) or extra_kw_vals:
                comb_s: set[AliasOrigin] = set()
                comb_d: set[AliasOrigin] = set()
                for si in range(first_star, len(call.args)):
                    sv = arg_vals[si]
                    if isinstance(call.args[si], ast.Starred):
                        d = self._deep_with_heap(sv, heap)
                        comb_s.update(d)
                        comb_d.update(d)
                    else:
                        comb_s.update(sv.shallow)
                        comb_d.update(self._deep_with_heap(sv, heap))
                for ek in extra_kw_vals:
                    d = self._deep_with_heap(ek, heap)
                    comb_s.update(d)
                    comb_d.update(d)
                return (
                    ValueOrigins(shallow=frozenset(comb_s), deep=frozenset(comb_d)),
                    False,
                    True,
                )
            return (None, False, False)

        # Map callee mutated explicit parameters back to caller argument origins.
        for pidx in sorted(callee_sum.mutates_param):
            is_deep = pidx in callee_sum.mutates_param_deep
            aval, is_nested, is_ambig = _caller_arg_for(pidx)
            pname = callee_params[pidx] if pidx < len(callee_params) else f"arg{pidx}"
            if aval is not None:
                origins = self._deep_with_heap(aval, heap) if is_deep else aval.shallow
                self._record_owner_mutation(
                    origins,
                    loc,
                    f"call to `{callee_fn.qualname}()`",
                    is_deep=(is_deep or is_nested),
                )
                if is_ambig and pidx in callee_defaults:
                    self._record_omitted_default_mutation(callee_fn, pname, loc)
            elif pidx in callee_defaults:
                self._record_omitted_default_mutation(callee_fn, pname, loc)
            else:
                self._record_owner_mutation(
                    frozenset({AliasOrigin("unknown", f"{callee_fn.qualname}.{pname}")}),
                    loc,
                    f"call to `{callee_fn.qualname}()`",
                )

        # Map variadic *args / **kwargs mutations to extra caller args as well.
        if callee_sum.mutates_vararg:
            n_pos_formal = len(callee_fn.node.args.posonlyargs) + len(callee_fn.node.args.args) - offset
            for i in range(max(0, n_pos_formal), len(arg_vals)):
                av = arg_vals[i]
                self._record_owner_mutation(
                    av.shallow | self._deep_with_heap(av, heap),
                    loc,
                    f"variadic call to `{callee_fn.qualname}()`",
                    is_deep=True,
                )
        if callee_sum.mutates_kwarg:
            known = set(callee_params)
            for kname, kv in kw_vals.items():
                if kname not in known:
                    self._record_owner_mutation(
                        kv.shallow | self._deep_with_heap(kv, heap),
                        loc,
                        f"variadic keyword call to `{callee_fn.qualname}()`",
                        is_deep=True,
                    )
            for ek in extra_kw_vals:
                self._record_owner_mutation(
                    self._deep_with_heap(ek, heap),
                    loc,
                    f"variadic keyword call to `{callee_fn.qualname}()`",
                    is_deep=True,
                )

        # Map callee return_origins back to caller argument origins.
        callee_pidx = {name: i for i, name in enumerate(callee_params)}
        ret_s: set[AliasOrigin] = set()
        ret_d: set[AliasOrigin] = set()
        call_alloc = AliasOrigin("local", f"call_{id(call)}")

        def _map_origin(orig: AliasOrigin, *, as_deep: bool) -> frozenset[AliasOrigin]:
            if orig.kind == "local":
                return frozenset({call_alloc}) if not as_deep else frozenset()
            if orig.kind == "param":
                pi = callee_pidx.get(orig.name)
                if pi is None:
                    return frozenset({AliasOrigin("unknown", orig.name)})
                av, _, _ = _caller_arg_for(pi)
                if av is None:
                    return frozenset({AliasOrigin("global", f"{callee_fn.qualname}.__default__.{orig.name}")})
                return self._deep_with_heap(av, heap) if as_deep else av.shallow
            if orig.kind in ("vararg", "kwarg"):
                acc: set[AliasOrigin] = set()
                for av in (*arg_vals, *kw_vals.values(), *extra_kw_vals):
                    acc.update(av.all_origins() | self._deep_with_heap(av, heap))
                return frozenset(acc) or frozenset({AliasOrigin("unknown", orig.name)})
            # global, nonlocal, unknown pass straight through!
            return frozenset({orig})

        for o in callee_sum.return_origins.shallow:
            ret_s.update(_map_origin(o, as_deep=False))
        for o in callee_sum.return_origins.deep:
            ret_d.update(_map_origin(o, as_deep=True))

        if not ret_s:
            # Recursive callee not yet initialized or explicit empty return; preserve conservative origin
            # if callee accesses external state.
            if (
                callee_sum.reads_global
                or callee_sum.reads_nonlocal
                or callee_sum.unknown_effects
            ):
                ret_s.add(AliasOrigin("unknown", callee_fn.qualname))
                ret_d.add(AliasOrigin("unknown", callee_fn.qualname))
            else:
                ret_s.add(call_alloc)

        if ret_d and call_alloc in ret_s:
            heap[call_alloc.name] = heap.get(call_alloc.name, frozenset()) | frozenset(ret_d)

        return ValueOrigins(
            shallow=frozenset(ret_s),
            deep=frozenset(ret_d),
            is_set=callee_sum.return_origins.is_set,
            inferred_type=callee_sum.return_origins.inferred_type,
        )

    def _record_omitted_default_mutation(
        self, callee_fn: ParsedFunction, pname: str, loc: SourceLocation
    ) -> None:
        msg = (
            f"calling `{callee_fn.qualname}()` omits parameter `{pname}` whose mutable "
            "default object is mutated across calls"
        )
        _add_once(
            self.summary.writes_global,
            EffectWitness(
                code=ReasonCode.GLOBAL_WRITE,
                message=msg,
                location=loc,
                call_chain=(self.fn.qualname, callee_fn.qualname),
            ),
        )
        _add_once(
            self.summary.is_impure,
            EffectWitness(
                code=ReasonCode.IMPURE_CALL,
                message=msg,
                location=loc,
                call_chain=(self.fn.qualname, callee_fn.qualname),
            ),
        )
        _add_once(
            self.summary.is_nondeterministic,
            EffectWitness(
                code=ReasonCode.NONDETERMINISTIC_OP,
                message=msg,
                location=loc,
                call_chain=(self.fn.qualname, callee_fn.qualname),
            ),
        )

    def _apply_stub_effects(
        self,
        stub: StubEntry,
        loc: SourceLocation,
        call: ast.Call,
        env: Mapping[str, ValueOrigins],
        heap: Mapping[str, frozenset[AliasOrigin]],
        scope_id: int,
        *,
        skip_impure: bool = False,
    ) -> None:
        cname = stub.canonical_name
        has_io = stub.has(GuaranteeKind.IO)
        has_blocking = stub.has(GuaranteeKind.BLOCKING)
        has_nondet = stub.has(GuaranteeKind.NONDETERMINISTIC)
        has_impure = stub.has(GuaranteeKind.IMPURE)

        if has_io:
            _add_once(
                self.summary.performs_io,
                EffectWitness(
                    code=ReasonCode.IO_CALL,
                    message=f"calls I/O function `{cname}`",
                    location=loc,
                    call_chain=(self.fn.qualname, cname),
                ),
            )
        if has_blocking:
            _add_once(
                self.summary.is_blocking,
                EffectWitness(
                    code=ReasonCode.BLOCKING_CALL,
                    message=f"calls synchronous blocking function `{cname}`",
                    location=loc,
                    call_chain=(self.fn.qualname, cname),
                ),
            )
        if has_nondet:
            _add_once(
                self.summary.is_nondeterministic,
                EffectWitness(
                    code=ReasonCode.NONDETERMINISTIC_OP,
                    message=f"calls nondeterministic function `{cname}`",
                    location=loc,
                    call_chain=(self.fn.qualname, cname),
                ),
            )
        if has_impure and not skip_impure:
            # Only explicitly allowlisted container methods qualify as receiver-only mutations.
            if cname in _RECEIVER_ONLY_MUTATORS and isinstance(call.func, ast.Attribute):
                is_unbound = _stub_unbound_method_call(call, stub, self.scope, scope_id)
                if is_unbound and call.args:
                    rv = self._eval_expr_origins_only(call.args[0], dict(env), dict(heap), scope_id)
                elif not is_unbound:
                    rv = self._eval_expr_origins_only(call.func.value, dict(env), dict(heap), scope_id)
                else:
                    rv = _unknown_value(cname)
                self._record_owner_mutation(rv.shallow, loc, f"`{cname}()`")
            else:
                _add_once(
                    self.summary.is_impure,
                    EffectWitness(
                        code=ReasonCode.IMPURE_CALL,
                        message=f"calls impure function `{cname}`",
                        location=loc,
                        call_chain=(self.fn.qualname, cname),
                    ),
                )

        # Per-guarantee implication rules:
        # @pure => @read_only, @no_io, @deterministic
        # @read_only => @no_io
        # @pure + @complexity(O("1")) (without @blocking/@io) => @non_blocking
        has_pure = stub.has(GuaranteeKind.PURE)
        has_ro = has_pure or stub.has(GuaranteeKind.READ_ONLY)
        has_no_io = has_ro or stub.has(GuaranteeKind.NO_IO)
        has_det = has_pure or stub.has(GuaranteeKind.DETERMINISTIC)
        has_nb = stub.has(GuaranteeKind.NON_BLOCKING) or (
            has_pure and not has_blocking and not has_io and _stub_is_o1_complexity(stub)
        )

        is_recv_only = skip_impure and cname in _RECEIVER_ONLY_MUTATORS

        if not (has_pure or has_io or has_impure or has_nondet or is_recv_only):
            _add_once(
                self.summary.unknown_purity,
                EffectWitness(
                    code=ReasonCode.MISSING_CALLEE_SPEC,
                    message=f"stub for `{cname}` does not declare `@pure` or negative effect markers",
                    location=loc,
                    suggestion=f"Add `@pure` (or `@impure`/`@io`/`@nondeterministic`) to `{cname}`.",
                ),
            )
        if not (has_ro or has_io or has_impure or is_recv_only):
            _add_once(
                self.summary.unknown_read_only,
                EffectWitness(
                    code=ReasonCode.MISSING_CALLEE_SPEC,
                    message=f"stub for `{cname}` does not declare `@read_only`/`@pure`",
                    location=loc,
                    suggestion=f"Add `@read_only` or `@pure` to `{cname}`.",
                ),
            )
        if not (has_no_io or has_io):
            _add_once(
                self.summary.unknown_no_io,
                EffectWitness(
                    code=ReasonCode.MISSING_CALLEE_SPEC,
                    message=f"stub for `{cname}` does not declare `@no_io`/`@read_only`/`@pure`",
                    location=loc,
                    suggestion=f"Add `@no_io` or `@pure` to `{cname}`.",
                ),
            )
        if not (has_nb or has_blocking):
            _add_once(
                self.summary.unknown_non_blocking,
                EffectWitness(
                    code=ReasonCode.MISSING_CALLEE_SPEC,
                    message=f"stub for `{cname}` does not declare `@non_blocking` or `@blocking`",
                    location=loc,
                    suggestion=f"Add `@non_blocking` or `@blocking` to `{cname}`.",
                ),
            )
        if not (has_det or has_nondet or has_io or (has_impure and not is_recv_only)):
            _add_once(
                self.summary.unknown_deterministic,
                EffectWitness(
                    code=ReasonCode.MISSING_CALLEE_SPEC,
                    message=f"stub for `{cname}` does not declare `@deterministic`/`@pure`",
                    location=loc,
                    suggestion=f"Add `@deterministic` or `@pure` to `{cname}`.",
                ),
            )

    def _stub_return_origins(
        self,
        canonical: str,
        stub: StubEntry,
        call: ast.Call,
        recv_val: ValueOrigins | None,
        arg_vals: list[ValueOrigins],
        kw_vals: dict[str, ValueOrigins],
        extra_kw_vals: list[ValueOrigins],
        heap: dict[str, frozenset[AliasOrigin]],
    ) -> ValueOrigins:
        if canonical in _FRESH_PRIMITIVE_CALLS:
            return _fresh_primitive(_FRESH_PRIMITIVE_CALLS[canonical])

        if canonical in _FRESH_SHALLOW_CONSTRUCTORS:
            tname = _FRESH_SHALLOW_CONSTRUCTORS[canonical]
            deep: set[AliasOrigin] = set()
            if canonical.endswith(".copy") and recv_val is not None:
                if _is_unbound_type_call(call, self.scope, self.fn_scope_id) and arg_vals:
                    deep.update(self._deep_with_heap(arg_vals[0], heap))
                else:
                    deep.update(self._deep_with_heap(recv_val, heap))
            else:
                for av in arg_vals:
                    deep.update(self._deep_with_heap(av, heap))
                for kname, kv in kw_vals.items():
                    if canonical == "builtins.sorted" and kname in ("key", "reverse"):
                        continue
                    deep.update(kv.all_origins() | self._deep_with_heap(kv, heap))
                for ek in extra_kw_vals:
                    deep.update(self._deep_with_heap(ek, heap))
            alloc = AliasOrigin("local", f"ctor_{id(call)}")
            if deep:
                heap[alloc.name] = heap.get(alloc.name, frozenset()) | frozenset(deep)
            return ValueOrigins(
                shallow=frozenset({alloc}),
                deep=frozenset(deep),
                is_set=(tname in ("set", "frozenset")),
                inferred_type=tname,
            )

        ret_ann = stub.function.node.returns
        if isinstance(ret_ann, ast.Name) and ret_ann.id in (
            "int", "float", "bool", "str", "bytes", "complex", "None",
        ):
            return _fresh_primitive(ret_ann.id)
        if isinstance(ret_ann, ast.Constant) and ret_ann.value is None:
            return _fresh_primitive("None")

        comb: set[AliasOrigin] = set()
        if recv_val is not None:
            comb.update(self._deep_with_heap(recv_val, heap))
        for av in arg_vals:
            comb.update(av.all_origins() | self._deep_with_heap(av, heap))
        for kv in kw_vals.values():
            comb.update(kv.all_origins() | self._deep_with_heap(kv, heap))
        for ek in extra_kw_vals:
            comb.update(self._deep_with_heap(ek, heap))
        if not stub.has(GuaranteeKind.PURE):
            comb.add(AliasOrigin("unknown", stub.canonical_name))
        if not comb:
            comb.add(AliasOrigin("unknown", stub.canonical_name))
        return ValueOrigins(shallow=frozenset(comb), deep=frozenset(comb))

    def _run_termination_check(self) -> CheckResult | None:
        if self.fn_key in self.term_cache:
            return self.term_cache[self.fn_key]
        try:
            from guarantees.analyzer.backends.resources import check_terminates

            synth = ParsedGuarantee(
                kind=GuaranteeKind.TERMINATES,
                location=self.fn.location,
                node=ast.Name(id="terminates", ctx=ast.Load()),
            )
            res = check_terminates(self.fn, self.mod, synth, self.callgraph, self.stubs)
        except MissingBackendError as exc:
            res = CheckResult(
                function=self.fn.name,
                qualname=self.fn.qualname,
                guarantee="terminates",
                outcome=Outcome.INCONCLUSIVE,
                proof_basis=ProofBasis.MISSING_BACKEND,
                reason_code=ReasonCode.MISSING_BACKEND,
                message=str(exc),
                location=self.fn.location,
            )
        self.term_cache[self.fn_key] = res
        return res

    def _non_blocking_awaited_call_locs(self) -> set[tuple[str, int, int]]:
        out: set[tuple[str, int, int]] = set()
        for site in self.callgraph.call_sites(self.fn_key):
            if not site.is_awaited or site.callee_key is None:
                continue
            stub = self.stubs.lookup(site.callee_key)
            if stub is not None and stub.has(GuaranteeKind.NON_BLOCKING):
                out.add((site.location.file, site.location.line, site.location.col))
            elif site.callee_key in self.callgraph.functions:
                cfn, _ = self.callgraph.functions[site.callee_key]
                if cfn.get_guarantees(GuaranteeKind.NON_BLOCKING):
                    out.add((site.location.file, site.location.line, site.location.col))
        return out

    def _check_verified_termination(self, loc: SourceLocation, context_desc: str) -> None:
        res = self._run_termination_check()
        if res is None:
            return
        if res.outcome is Outcome.VERIFIED:
            return
        if res.outcome is Outcome.INCONCLUSIVE and res.reason_code is ReasonCode.MISSING_BACKEND:
            _add_once(
                self.summary.unbounded_cpu_loop,
                EffectWitness(
                    code=ReasonCode.MISSING_BACKEND,
                    message=f"cannot verify termination of {context_desc}: {res.message}",
                    location=loc,
                    suggestion="Install Z3 via `pip install pyProofPositive[analyzer]`.",
                ),
            )
            return
        if res.outcome is Outcome.INCONCLUSIVE and res.hints:
            nb_locs = self._non_blocking_awaited_call_locs()
            if all(
                h.code is ReasonCode.MISSING_CALLEE_SPEC
                and (h.location.file, h.location.line, h.location.col) in nb_locs
                for h in res.hints
            ):
                return
        if res.outcome is Outcome.REFUTED:
            _add_once(
                self.summary.infinite_cpu_loop,
                EffectWitness(
                    code=ReasonCode.UNBOUNDED_CPU_LOOP,
                    message=f"{context_desc} failed termination check: {res.message}",
                    location=res.location if res.location.line else loc,
                    call_chain=(self.fn.qualname,),
                ),
            )
            return
        _add_once(
            self.summary.unbounded_cpu_loop,
            EffectWitness(
                code=ReasonCode.UNBOUNDED_CPU_LOOP,
                message=f"{context_desc} termination could not be proven: {res.message}",
                location=loc,
                suggestion="Provide a valid `# decreases: <expr>` bound or yield with `await asyncio.sleep(0)`.",
            ),
        )

    def _yielding_await_call_ids(self) -> frozenset[int]:
        """Return AST node IDs of awaited calls proven to yield control to the event loop."""
        if not self.fn.is_async:
            return frozenset()
        scc = set(self.callgraph.scc_of(self.fn_key))
        out: set[int] = set()
        for site in self.callgraph.call_sites(self.fn_key):
            if not site.is_awaited or site.callee_key is None or site.callee_key in scc:
                continue
            if site.callee_key in self.callgraph.functions:
                callee_fn, callee_mod = self.callgraph.functions[site.callee_key]
                same_mod = callee_mod.filename == self.fn.filename
                if callee_fn.has_guarantees or (
                    self.infer_private_helpers and same_mod and callee_fn.is_private
                ):
                    if callee_fn.is_async and self.summaries[site.callee_key].always_yields:
                        out.add(id(site.call_node))
                    continue
            stub = self.stubs.lookup(site.callee_key)
            if stub is not None and _is_yielding_stub(stub):
                out.add(id(site.call_node))
        return frozenset(out)

    def _loop_always_yields_per_cycle(
        self, loop: LoopIR, yield_call_ids: frozenset[int]
    ) -> bool:
        """Return True iff every CFG cycle through ``loop.header_id`` hits a yielding ``await``."""
        if loop.kind in ("for", "async_for"):
            return _all_paths_hit_yielding_await(
                self.cfg,
                start_ids=(loop.body_entry_id,),
                yield_call_ids=yield_call_ids,
                allowed_blocks=frozenset(loop.body_ids),
                target_block_id=loop.header_id,
            )
        return _all_paths_hit_yielding_await(
            self.cfg,
            start_ids=(loop.header_id,),
            yield_call_ids=yield_call_ids,
            allowed_blocks=frozenset(loop.body_ids) | {loop.header_id},
            target_block_id=loop.header_id,
        )

    def _scc_has_yielding_await_on_recursion(
        self, yield_call_ids: frozenset[int]
    ) -> bool:
        """Return True iff every path from entry to an in-SCC call hits a yielding ``await``."""
        if not self.fn.is_async or not yield_call_ids:
            return False
        scc = set(self.callgraph.scc_of(self.fn_key))
        rec_call_ids = frozenset(
            id(site.call_node)
            for site in self.callgraph.call_sites(self.fn_key)
            if site.callee_key in scc
        )
        return _all_paths_hit_yielding_await(
            self.cfg,
            start_ids=(self.cfg.entry_id,),
            yield_call_ids=yield_call_ids,
            forbidden_call_ids=rec_call_ids,
        )

    def _check_non_blocking_loops_and_recursion(self) -> None:
        if not self.check_non_blocking:
            return
        yield_call_ids = self._yielding_await_call_ids()
        self.summary.always_yields = (
            self.fn.is_async
            and not self.cfg.unsupported_stmts()
            and _all_paths_hit_yielding_await(
                self.cfg,
                start_ids=(self.cfg.entry_id,),
                yield_call_ids=yield_call_ids,
                stop_on_exit=True,
            )
        )

        # Loops without an unconditional yielding `await` per cycle.
        for loop in self.cfg.loops:
            if self._loop_always_yields_per_cycle(loop, yield_call_ids):
                continue
            if loop.kind == "while":
                if _is_unconditional_infinite_while(loop):
                    _add_once(
                        self.summary.infinite_cpu_loop,
                        EffectWitness(
                            code=ReasonCode.UNBOUNDED_CPU_LOOP,
                            message=(
                                "unbounded `while True` loop without an unconditional yielding `await`, "
                                "`break`, or `return` blocks the event loop"
                            ),
                            location=loop.location,
                            call_chain=(self.fn.qualname,),
                        ),
                    )
                elif not loop.decreases:
                    _add_once(
                        self.summary.unbounded_cpu_loop,
                        EffectWitness(
                            code=ReasonCode.UNBOUNDED_CPU_LOOP,
                            message=(
                                "`while` loop lacks an unconditional yielding `await` per iteration "
                                "and has no `# decreases: <expr>` bound"
                            ),
                            location=loop.location,
                            suggestion="Add `# decreases: <int_expr>` or yield unconditionally with `await asyncio.sleep(0)`.",
                        ),
                    )
                else:
                    self._check_verified_termination(
                        loop.location, f"`while` loop at line {loop.location.line}"
                    )
            else:
                # Synchronous `for` loop without an unconditional yielding `await`.
                iter_expr = loop.iter_expr
                if iter_expr is not None and _is_small_constant_iterable(
                    iter_expr, self.scope, self.fn_scope_id
                ):
                    continue
                _add_once(
                    self.summary.unbounded_cpu_loop,
                    EffectWitness(
                        code=ReasonCode.UNBOUNDED_CPU_LOOP,
                        message=(
                            f"`for` loop over `{ast.unparse(iter_expr) if iter_expr else '...'}` "
                            "without an unconditional yielding `await` may starve the event loop"
                        ),
                        location=loop.location,
                        suggestion="Yield periodically with `await asyncio.sleep(0)` or bound the loop.",
                    ),
                )

        # Direct or mutual recursion without a yielding `await` on the cycle.
        if self.callgraph.is_recursive(self.fn_key):
            if not self._scc_has_yielding_await_on_recursion(yield_call_ids):
                if not self.fn.fn_decreases:
                    _add_once(
                        self.summary.unbounded_cpu_loop,
                        EffectWitness(
                            code=ReasonCode.UNBOUNDED_CPU_LOOP,
                            message=(
                                f"recursive function `{self.fn.qualname}` lacks a yielding `await` "
                                "and has no verified `# decreases:` bound"
                            ),
                            location=self.fn.location,
                            suggestion="Add a `# decreases: <expr>` annotation or yield control with `await asyncio.sleep(0)`.",
                        ),
                    )
                else:
                    self._check_verified_termination(
                        self.fn.location, f"recursive function `{self.fn.qualname}`"
                    )


__all__ = [
    "AliasOrigin",
    "EffectSummary",
    "EffectWitness",
    "ValueOrigins",
    "check_effect_guarantee",
    "compute_effect_summaries",
]
