"""Pure, step-capped Stage 3 SSA CFG interpreter and opt-in ``--allow-exec`` tracer."""

from __future__ import annotations

import ast
import builtins
import copy
import math
import operator
import sys
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any

from guarantees.analyzer.backends.complexity import _substitute_bigo
from guarantees.analyzer.backends.resources import (
    build_size_var_map,
    expr_size_bigo,
    infer_expr_complexity,
    infer_while_iters,
    iter_size_bigo,
    select_strictest_complexity,
)
from guarantees.analyzer.callgraph import CallGraph
from guarantees.analyzer.cost_model import lookup_primitive_cost_spec
from guarantees.analyzer.exceptions_hierarchy import BUILTIN_EXCEPTION_NAMES
from guarantees.analyzer.ir import (
    AssertInstr,
    AssignInstr,
    AttrSetInstr,
    AugAssignInstr,
    BasicBlock,
    BoolType,
    BranchInstr,
    DeleteInstr,
    EdgeKind,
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
    JumpInstr,
    LoopIR,
    MatchCaseInstr,
    PhiInstr,
    RaiseInstr,
    ReturnInstr,
    SSACFG,
    SSAVar,
    ScopeDeclInstr,
    TryPopInstr,
    TryPushInstr,
    UnpackAssignInstr,
    UnpackTarget,
    UnsupportedStmtInstr,
    WithEnterInstr,
    WithExitInstr,
    parse_type_annotation,
)
from guarantees.analyzer.lowering import is_unbound_container_call, lower_to_ssa
from guarantees.analyzer.parser import ParsedFunction, ParsedModule, eval_numeric_literal
from guarantees.analyzer.results import MissingBackendError
from guarantees.analyzer.scope import collect_target_names
from guarantees.analyzer.stubs import StubRegistry
from guarantees.complexity import BigO, Term
from guarantees.exceptions import InvalidSpecError
from guarantees.specs import GuaranteeKind

_MAX_INT_BITS = 4096
_MAX_SHIFT = 4096
_MAX_POW_EXP = 1024
_MAX_SEQ_LEN = 100_000
_MAX_STR_INT_DIGITS = 4096
_MAX_CALL_DEPTH = 48

_UNSET = object()


class InterpreterUnsupportedError(RuntimeError):
    """Raised when the safe pure interpreter encounters an unmodeled construct or unbounded cost."""


class StepLimitExceededError(BaseException):
    """Raised when evaluation exceeds the hard ``max_steps`` or safe allocation budget.

    Inherits from ``BaseException`` so user ``except Exception:`` handlers cannot suppress it.
    """


@dataclass(frozen=True, slots=True)
class SampleTrace:
    """Result of evaluating one concrete sample input."""

    result: Any
    ticks: int
    executed_complexity: BigO
    raised: str | None = None
    raised_message: str | None = None
    hit_lines: tuple[int, ...] = ()


@dataclass(slots=True)
class _ForLoopFrame:
    loop_ir: LoopIR
    iterator: Iterator[Any]
    iter_bigo: BigO | None
    iter_is_const: bool
    iters: int = 0
    body_bigo: BigO = field(default_factory=BigO.constant)
    pending_item: Any = _UNSET
    exhausted: bool = False

    def peek_has_more(self) -> bool:
        if self.exhausted:
            return False
        if self.pending_item is not _UNSET:
            return True
        try:
            self.pending_item = next(self.iterator)
            return True
        except StopIteration:
            self.exhausted = True
            return False


@dataclass(slots=True)
class _WhileLoopFrame:
    loop_ir: LoopIR
    iters: int = 0
    cond_bigo: BigO = field(default_factory=BigO.constant)
    body_bigo: BigO = field(default_factory=BigO.constant)
    is_closed_const: bool = True


_LoopFrame = _ForLoopFrame | _WhileLoopFrame


class _LazyGenExp:
    """Lazy wrapper around an ``ast.GeneratorExp`` evaluated only when consumed."""

    __slots__ = ("_runner", "_node", "_env", "_sizes", "_consts", "_scope_id", "_consumed", "recorded_bigo")

    def __init__(
        self,
        runner: _SSAInterpreter,
        node: ast.GeneratorExp,
        env: dict[str, Any],
        sizes: dict[str, BigO | None],
        consts: dict[str, bool],
        scope_id: int,
    ) -> None:
        self._runner = runner
        self._node = node
        self._env = env
        self._sizes = sizes
        self._consts = consts
        self._scope_id = scope_id
        self._consumed = False
        self.recorded_bigo = BigO.constant()

    def __iter__(self) -> Iterator[Any]:
        if self._consumed:
            return iter(())
        self._consumed = True
        return self._runner._iter_comp_lazy(
            elt=self._node.elt,
            gens=self._node.generators,
            idx=0,
            env=self._env,
            sizes=self._sizes,
            consts=self._consts,
            outer_sid=self._scope_id,
            child_sid=self._runner._child_scope_id(self._node, self._scope_id),
            mult=BigO.constant(),
        )


_PURE_MATH: dict[str, Any] = {
    "math.sqrt": math.sqrt,
    "math.isqrt": math.isqrt,
    "math.floor": math.floor,
    "math.ceil": math.ceil,
    "math.fabs": math.fabs,
    "math.log": math.log,
    "math.log2": math.log2,
    "math.isnan": math.isnan,
    "math.isinf": math.isinf,
    "math.isfinite": math.isfinite,
    "math.sin": math.sin,
    "math.cos": math.cos,
    "math.exp": math.exp,
    "math.gcd": math.gcd,
}

_SAFE_BUILTIN_TYPES: dict[str, type[Any]] = {
    "int": int,
    "float": float,
    "bool": bool,
    "str": str,
    "bytes": bytes,
    "list": list,
    "tuple": tuple,
    "dict": dict,
    "set": set,
    "frozenset": frozenset,
}

_SAFE_EXCEPTION_CLASSES: dict[str, type[BaseException]] = {
    name: obj
    for name in BUILTIN_EXCEPTION_NAMES
    if isinstance((obj := getattr(builtins, name, None)), type) and issubclass(obj, BaseException)
}

_LIST_METHODS: frozenset[str] = frozenset(
    {"append", "extend", "pop", "insert", "remove", "copy", "count", "index", "reverse", "sort", "clear"}
)
_DICT_METHODS: frozenset[str] = frozenset(
    {"get", "keys", "values", "items", "copy", "pop", "popitem", "update", "clear", "setdefault"}
)
_SET_METHODS: frozenset[str] = frozenset(
    {
        "add",
        "discard",
        "remove",
        "pop",
        "clear",
        "copy",
        "update",
        "intersection_update",
        "difference_update",
        "symmetric_difference_update",
    }
)
_STR_METHODS: frozenset[str] = frozenset(
    {
        "lower",
        "upper",
        "strip",
        "lstrip",
        "rstrip",
        "replace",
        "split",
        "join",
        "startswith",
        "endswith",
        "find",
        "index",
        "count",
        "isdigit",
        "isalpha",
        "encode",
    }
)

_SIZED_ITERABLE_BUILTINS: frozenset[str] = frozenset(
    {
        "builtins.list",
        "builtins.tuple",
        "builtins.set",
        "builtins.frozenset",
        "builtins.dict",
        "builtins.sum",
        "builtins.sorted",
        "builtins.all",
        "builtins.any",
        "builtins.min",
        "builtins.max",
    }
)

_SHORT_CIRCUIT_BUILTINS: frozenset[str] = frozenset({"builtins.all", "builtins.any"})

_INPLACE_OPS: dict[type[ast.operator], Any] = {
    ast.Add: operator.iadd,
    ast.Sub: operator.isub,
    ast.Mult: operator.imul,
    ast.Div: operator.itruediv,
    ast.FloorDiv: operator.ifloordiv,
    ast.Mod: operator.imod,
    ast.LShift: operator.ilshift,
    ast.RShift: operator.irshift,
    ast.BitAnd: operator.iand,
    ast.BitOr: operator.ior,
    ast.BitXor: operator.ixor,
}

_IMMUTABLE_SCALARS = (int, float, bool, str, bytes, type(None))
_MUTABLE_CONTAINER_TYPES = (list, dict, set, bytearray)
_UNBOUND_BUILTIN_TYPE_MAP: dict[str, type[Any]] = {
    **_SAFE_BUILTIN_TYPES,
    "bytearray": bytearray,
}


def _is_const_value(val: Any) -> bool:
    if isinstance(val, _IMMUTABLE_SCALARS):
        return True
    if isinstance(val, tuple):
        return len(val) <= 64 and all(_is_const_value(item) for item in val)
    return False


def _eval_immutable_const_literal(node: ast.expr) -> tuple[Any] | None:
    """Safely evaluate a constant literal AST node without calling ``eval()``.

    Returns a 1-tuple ``(value,)`` on success so ``None`` is distinguishable
    from an unsupported expression.
    """
    if isinstance(node, ast.Constant) and isinstance(node.value, _IMMUTABLE_SCALARS):
        return (node.value,)
    if isinstance(node, ast.UnaryOp):
        inner = _eval_immutable_const_literal(node.operand)
        if inner is None:
            return None
        val = inner[0]
        if isinstance(node.op, ast.Not):
            return (not val,)
        if isinstance(node.op, ast.USub) and isinstance(val, (int, float)):
            return (-val,)
        if isinstance(node.op, ast.UAdd) and isinstance(val, (int, float)):
            return (+val,)
        if isinstance(node.op, ast.Invert) and isinstance(val, int):
            return (~val,)
        return None
    if isinstance(node, ast.Tuple) and len(node.elts) <= 64:
        items: list[Any] = []
        for elt in node.elts:
            res = _eval_immutable_const_literal(elt)
            if res is None:
                return None
            items.append(res[0])
        return (tuple(items),)
    return None


def _var_bigo(var: str) -> BigO:
    return BigO.from_terms([Term.from_maps(poly_exps={var: Fraction(1)})])


def _runtime_kind(val: Any) -> str | None:
    if type(val) is bool:
        return "bool"
    if type(val) is int:
        return "int"
    if type(val) is float:
        return "float"
    if isinstance(val, str):
        return "str"
    if isinstance(val, bytes):
        return "bytes"
    if isinstance(val, bytearray):
        return "bytearray"
    if isinstance(val, list):
        return "list"
    if isinstance(val, tuple):
        return "tuple"
    if isinstance(val, dict):
        return "dict"
    if isinstance(val, set):
        return "set"
    if isinstance(val, frozenset):
        return "frozenset"
    return None


def _explicit_non_receiver_args(fn: ParsedFunction) -> tuple[ast.arg, ...]:
    nodes = fn.iter_arg_nodes()
    if fn.has_implicit_receiver() and nodes:
        return nodes[1:]
    return nodes


def _lookup_or_lower_cfg(
    fn: ParsedFunction,
    mod: ParsedModule,
    callgraph: CallGraph,
    cfg: SSACFG | None,
    cfgs: Mapping[str, SSACFG] | None,
) -> SSACFG:
    if cfg is not None:
        return cfg
    if cfgs is not None:
        key = callgraph.key_for_function(fn)
        cached = cfgs.get(key)
        if cached is not None:
            return cached
        by_canon = cfgs.get(fn.canonical_name)
        if by_canon is not None:
            return by_canon
    return lower_to_ssa(fn, mod)


def _bind_lambda_env(
    lam: ast.Lambda,
    inputs: Mapping[str, Any],
    fn: ParsedFunction,
) -> dict[str, Any]:
    """Bind ``@requires`` lambda parameters respecting positional-only and keyword-only rules."""
    copied = {k: copy.deepcopy(v) for k, v in inputs.items()}
    largs = lam.args
    if largs.vararg is not None or largs.kwarg is not None:
        raise InterpreterUnsupportedError("Variadic @requires lambda predicates are not supported.")

    pos_params = [*largs.posonlyargs, *largs.args]
    kw_params = list(largs.kwonlyargs)
    all_params = [*pos_params, *kw_params]
    if not all_params:
        return copied

    fn_ordered = [a.arg for a in _explicit_non_receiver_args(fn)]
    pos_defaults_start = len(pos_params) - len(largs.defaults)
    env: dict[str, Any] = {}

    if all(a.arg in copied for a in all_params):
        for a in all_params:
            env[a.arg] = copied[a.arg]
        return env

    for idx, arg in enumerate(pos_params):
        if arg.arg in copied:
            env[arg.arg] = copied[arg.arg]
        elif idx < len(fn_ordered) and fn_ordered[idx] in copied:
            env[arg.arg] = copied[fn_ordered[idx]]
        elif idx >= pos_defaults_start:
            dnode = largs.defaults[idx - pos_defaults_start]
            lit = _eval_immutable_const_literal(dnode)
            if lit is not None:
                env[arg.arg] = lit[0]
            else:
                raise InterpreterUnsupportedError(
                    f"Non-constant default for @requires parameter `{arg.arg}`."
                )
        else:
            raise InterpreterUnsupportedError(
                f"Cannot bind @requires parameter `{arg.arg}` from sampled inputs."
            )

    for arg, dnode in zip(kw_params, largs.kw_defaults):
        if arg.arg in copied:
            env[arg.arg] = copied[arg.arg]
        elif dnode is not None and (lit := _eval_immutable_const_literal(dnode)) is not None:
            env[arg.arg] = lit[0]
        else:
            raise InterpreterUnsupportedError(
                f"Cannot bind keyword-only @requires parameter `{arg.arg}` from sampled inputs."
            )
    return env


def _build_call_args_for_fn(
    fn: ParsedFunction,
    inputs: Mapping[str, Any],
) -> tuple[list[Any], dict[str, Any]]:
    """Split ``inputs`` into positional and keyword arguments matching ``fn``'s signature."""
    fargs = fn.node.args
    if fargs.vararg is not None or fargs.kwarg is not None:
        raise InterpreterUnsupportedError(f"Variadic function `{fn.qualname}` is not supported.")
    skip_first = fn.has_implicit_receiver()
    posonly = list(fargs.posonlyargs)
    regular = list(fargs.args)
    if skip_first:
        if posonly:
            posonly = posonly[1:]
        elif regular:
            regular = regular[1:]
    pos_vals: list[Any] = []
    for arg in (*posonly, *regular):
        if arg.arg not in inputs:
            raise InterpreterUnsupportedError(
                f"Missing argument `{arg.arg}` for `{fn.qualname}`."
            )
        pos_vals.append(copy.deepcopy(inputs[arg.arg]))
    kw_vals: dict[str, Any] = {}
    for arg in fargs.kwonlyargs:
        if arg.arg not in inputs:
            raise InterpreterUnsupportedError(
                f"Missing keyword-only argument `{arg.arg}` for `{fn.qualname}`."
            )
        kw_vals[arg.arg] = copy.deepcopy(inputs[arg.arg])
    return (pos_vals, kw_vals)


def _resolve_exec_callable(fn: ParsedFunction, compiled_ns: Mapping[str, Any]) -> Any:
    """Resolve a top-level function or ``@staticmethod`` inside ``compiled_ns``."""
    if "<locals>" in fn.qualname:
        raise InterpreterUnsupportedError(
            f"Nested function `{fn.qualname}` cannot be invoked directly via --allow-exec."
        )
    if fn.has_implicit_receiver():
        raise InterpreterUnsupportedError(
            f"Method `{fn.qualname}` requires an implicit receiver and cannot be invoked directly via --allow-exec."
        )
    parts = fn.qualname.split(".")
    cur: Any = compiled_ns.get(parts[0])
    for part in parts[1:]:
        if cur is None:
            break
        cur = getattr(cur, part, None)
    if not callable(cur):
        raise InterpreterUnsupportedError(f"Function `{fn.qualname}` not found in executed module.")
    return cur


def _initial_sizes_for_fn(
    fn: ParsedFunction,
    size_map: Mapping[str, str],
    explicit_var_sizes: Mapping[str, BigO | None] | None = None,
) -> dict[str, BigO | None]:
    if explicit_var_sizes is not None:
        return dict(explicit_var_sizes)
    out: dict[str, BigO | None] = {}
    for arg in _explicit_non_receiver_args(fn):
        pt = parse_type_annotation(arg.annotation)
        if isinstance(pt, BoolType):
            out[arg.arg] = BigO.constant()
        elif isinstance(pt, FloatType):
            out[arg.arg] = None
        elif arg.arg in size_map:
            out[arg.arg] = _var_bigo(size_map[arg.arg])
        else:
            out[arg.arg] = _var_bigo(arg.arg)
    return out


def run_safe_sample(
    fn: ParsedFunction,
    mod: ParsedModule,
    inputs: Mapping[str, Any],
    size_map: Mapping[str, str],
    callgraph: CallGraph,
    stubs: StubRegistry,
    *,
    max_steps: int = 50_000,
    timeout_ms: int = 2_000,
    bmc_depth: int = 16,
    cfg: SSACFG | None = None,
    cfgs: Mapping[str, SSACFG] | None = None,
    while_cache: dict[int, BigO | None] | None = None,
) -> SampleTrace:
    """Interpret ``fn``'s Stage 3 ``SSACFG`` on concrete ``inputs`` without Python ``exec``."""
    if fn.is_async:
        raise InterpreterUnsupportedError(f"Async function `{fn.qualname}` is not supported.")
    if mod.scope is None:
        raise InterpreterUnsupportedError(f"Module scope unavailable for `{fn.qualname}`.")
    active_cfg = _lookup_or_lower_cfg(fn, mod, callgraph, cfg, cfgs)
    fn_key = callgraph.key_for_function(fn)
    runner = _SSAInterpreter(
        fn=fn,
        mod=mod,
        cfg=active_cfg,
        cfgs=cfgs,
        size_map=size_map,
        callgraph=callgraph,
        stubs=stubs,
        max_steps=max_steps,
        timeout_ms=timeout_ms,
        bmc_depth=bmc_depth,
        track_bigo=True,
        active_calls=frozenset({fn_key}),
        root_scc=frozenset(callgraph.scc_of(fn_key)),
        while_cache=while_cache if while_cache is not None else {},
    )
    copied = {k: copy.deepcopy(v) for k, v in inputs.items()}
    return runner.execute_cfg(copied, var_sizes=_initial_sizes_for_fn(fn, size_map))


def eval_predicate_safe(
    lam: ast.Lambda,
    inputs: Mapping[str, Any],
    fn: ParsedFunction,
    mod: ParsedModule,
    callgraph: CallGraph,
    stubs: StubRegistry,
    *,
    max_steps: int = 5_000,
    cfgs: Mapping[str, SSACFG] | None = None,
) -> bool | None:
    """Safely evaluate a ``@requires`` lambda on concrete inputs.

    Returns ``None`` if the predicate raises a runtime Python exception (such as
    ``ZeroDivisionError``), while propagating ``InterpreterUnsupportedError``,
    ``StepLimitExceededError``, and ``MissingBackendError``.
    """
    if mod.scope is None:
        raise InterpreterUnsupportedError(f"Module scope unavailable for `{fn.qualname}`.")
    dummy_cfg = _lookup_or_lower_cfg(fn, mod, callgraph, None, cfgs)
    runner = _SSAInterpreter(
        fn=fn,
        mod=mod,
        cfg=dummy_cfg,
        cfgs=cfgs,
        size_map={},
        callgraph=callgraph,
        stubs=stubs,
        max_steps=max_steps,
        timeout_ms=1_000,
        bmc_depth=8,
        track_bigo=False,
        active_calls=frozenset(),
        root_scc=frozenset(),
        while_cache={},
    )
    env = _bind_lambda_env(lam, inputs, fn)
    runner._load_flat_env(env)
    lam_sid = id(lam) if id(lam) in mod.scope.scopes else id(fn.node)
    try:
        val, _ = runner.eval_expr(lam.body, env, {}, {}, lam_sid)
        return bool(val)
    except (InterpreterUnsupportedError, StepLimitExceededError, MissingBackendError):
        raise
    except Exception:
        return None


def eval_predicate_exec(
    lam: ast.Lambda,
    inputs: Mapping[str, Any],
    fn: ParsedFunction,
    *,
    compiled_ns: Mapping[str, Any],
    max_steps: int = 5_000,
) -> bool | None:
    """Evaluate a ``@requires`` lambda in ``compiled_ns`` under ``--allow-exec`` tracing.

    Returns ``None`` if the predicate raises a runtime Python exception.
    """
    env = _bind_lambda_env(lam, inputs, fn)
    expr_mod = ast.Expression(body=copy.deepcopy(lam.body))
    ast.fix_missing_locations(expr_mod)
    code = compile(expr_mod, fn.filename, "eval")
    steps = 0

    def _tracer(frame: Any, event: str, arg: Any) -> Any:
        nonlocal steps
        del frame, arg
        if event == "line":
            steps += 1
            if steps > max_steps:
                raise StepLimitExceededError(f"@requires predicate exceeded step limit {max_steps}.")
        return _tracer

    prev = sys.gettrace()
    try:
        sys.settrace(_tracer)
        return bool(eval(code, dict(compiled_ns), env))  # noqa: S307
    except (StepLimitExceededError, KeyboardInterrupt):
        raise
    except (Exception, SystemExit):
        return None
    finally:
        sys.settrace(prev)


def compile_module_for_exec(mod: ParsedModule) -> dict[str, Any]:
    """Compile and execute ``mod`` in an isolated namespace for opt-in ``--allow-exec`` sampling."""
    ns: dict[str, Any] = {"__name__": f"__guarantees_sprt_{mod.module_name}__"}
    try:
        code = compile(mod.source, mod.filename, "exec")
        exec(code, ns)  # noqa: S102
    except KeyboardInterrupt:
        raise
    except (Exception, SystemExit) as exc:
        raise InterpreterUnsupportedError(
            f"Module execution failed during --allow-exec setup ({type(exc).__name__}: {exc})."
        ) from exc
    return ns


def run_exec_sample(
    fn: ParsedFunction,
    mod: ParsedModule,
    inputs: Mapping[str, Any],
    *,
    compiled_ns: Mapping[str, Any],
    max_steps: int = 50_000,
    watched_lines: Mapping[int, str] | None = None,
) -> SampleTrace:
    """Directly execute ``fn`` with ``sys.settrace`` when opted in via ``--allow-exec``."""
    if fn.is_async:
        raise InterpreterUnsupportedError(
            f"Async function `{fn.qualname}` cannot be traced directly via --allow-exec."
        )
    target_fn = _resolve_exec_callable(fn, compiled_ns)
    pos_args, kw_args = _build_call_args_for_fn(fn, inputs)
    steps = 0
    hit: list[int] = []
    hit_seen: set[int] = set()
    target_filename = mod.filename

    def _tracer(frame: Any, event: str, arg: Any) -> Any:
        nonlocal steps
        del arg
        if event == "line":
            steps += 1
            if watched_lines and frame.f_code.co_filename == target_filename:
                ln = frame.f_lineno
                if ln in watched_lines and ln not in hit_seen:
                    hit_seen.add(ln)
                    hit.append(ln)
            if steps > max_steps:
                raise StepLimitExceededError(f"Exceeded step limit {max_steps}.")
        return _tracer

    prev = sys.gettrace()
    try:
        sys.settrace(_tracer)
        res = target_fn(*pos_args, **kw_args)
        return SampleTrace(
            result=res,
            ticks=steps,
            executed_complexity=BigO.constant(),
            hit_lines=tuple(hit),
        )
    except (StepLimitExceededError, KeyboardInterrupt):
        raise
    except (Exception, SystemExit) as exc:
        return SampleTrace(
            result=None,
            ticks=steps,
            executed_complexity=BigO.constant(),
            raised=type(exc).__name__,
            raised_message=str(exc),
            hit_lines=tuple(hit),
        )
    finally:
        sys.settrace(prev)


def collect_unobservable_c_lines(
    fn: ParsedFunction,
    mod: ParsedModule,
    size_map: Mapping[str, str],
    target: BigO,
    callgraph: CallGraph,
    stubs: StubRegistry,
    *,
    cfgs: Mapping[str, SSACFG] | None = None,
) -> tuple[dict[int, str], dict[int, str]]:
    """Return ``(exceeding_lines, unknown_lines)`` for C-level ops hidden from ``sys.settrace``.

    Each dict maps a source line number in ``mod`` to a short human-readable description.
    """
    exceeding: dict[int, str] = {}
    unknown: dict[int, str] = {}
    if mod.scope is None:
        return (exceeding, unknown)

    fn_sid = id(fn.node)
    scope = mod.scope
    init_sizes = _initial_sizes_for_fn(fn, size_map)

    for node in ast.walk(fn.node):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node is not fn.node:
            continue
        ln = getattr(node, "lineno", None)
        if ln is None:
            continue

        if isinstance(node, ast.Call):
            ref = scope.resolve_call(node.func, fn_sid)
            pspec = lookup_primitive_cost_spec(ref.canonical)
            if pspec is None or pspec.size_source == "const":
                continue
            if pspec.size_source == "arg0_or_const" and len(node.args) >= 2 and not node.keywords:
                continue
            cb = infer_expr_complexity(
                node, fn, mod, size_map, callgraph, stubs, var_sizes=init_sizes, cfgs=cfgs
            )
            desc = ref.canonical or ast.unparse(node.func)
            if cb is None:
                unknown.setdefault(ln, desc)
            elif not (cb.upper <= target):
                exceeding.setdefault(ln, f"{desc} ({cb.upper} > {target})")
        elif isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Slice):
            if _is_const_bounded_slice(node.slice):
                continue
            sz = expr_size_bigo(node.value, size_map, var_sizes=init_sizes, mod=mod, scope_id=fn_sid)
            if sz is not None and not (sz <= target):
                exceeding.setdefault(ln, f"slice ({sz} > {target})")
        elif isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Mult, ast.Add)):
            cb = infer_expr_complexity(
                node, fn, mod, size_map, callgraph, stubs, var_sizes=init_sizes, cfgs=cfgs
            )
            if cb is not None and not (cb.upper <= target):
                exceeding.setdefault(ln, f"operator {type(node.op).__name__} ({cb.upper} > {target})")
        elif isinstance(node, ast.Compare) and any(isinstance(op, (ast.In, ast.NotIn)) for op in node.ops):
            cb = infer_expr_complexity(
                node, fn, mod, size_map, callgraph, stubs, var_sizes=init_sizes, cfgs=cfgs
            )
            if cb is not None and not (cb.upper <= target):
                exceeding.setdefault(ln, f"membership test ({cb.upper} > {target})")
    return (exceeding, unknown)


def _is_const_bounded_slice(slc: ast.Slice) -> bool:
    if slc.lower is None or slc.upper is None:
        return False
    lo = eval_numeric_literal(slc.lower)
    hi = eval_numeric_literal(slc.upper)
    if not (isinstance(lo, int) and not isinstance(lo, bool) and isinstance(hi, int) and not isinstance(hi, bool)):
        return False
    return (lo >= 0 and hi >= 0) or (lo < 0 and hi < 0)


def _count_int_bits(val: int) -> int:
    return val.bit_length()


def _flat_eq_cost_len(val: Any) -> int | None:
    """Return ``0`` for scalar values, ``len(val)`` for flat scalar sequences, or ``None`` for nested values."""
    if isinstance(val, (int, float, bool, type(None))):
        return 0
    if isinstance(val, (str, bytes, bytearray)):
        return len(val)
    if isinstance(val, (list, tuple)) and all(isinstance(e, (int, float, bool, type(None))) for e in val):
        return len(val)
    return None


def _check_bigint_limit(val: int, label: str) -> None:
    if isinstance(val, int) and not isinstance(val, bool) and val.bit_length() > _MAX_INT_BITS:
        raise StepLimitExceededError(f"{label} exceeds safe bit-length limit ({_MAX_INT_BITS} bits).")


class _SSAInterpreter:
    """Step-capped executor over Stage 3 ``SSACFG`` basic blocks and instructions."""

    def __init__(
        self,
        *,
        fn: ParsedFunction,
        mod: ParsedModule,
        cfg: SSACFG,
        cfgs: Mapping[str, SSACFG] | None,
        size_map: Mapping[str, str],
        callgraph: CallGraph,
        stubs: StubRegistry,
        max_steps: int,
        timeout_ms: int,
        bmc_depth: int,
        track_bigo: bool,
        active_calls: frozenset[str],
        root_scc: frozenset[str],
        while_cache: dict[int, BigO | None],
        depth: int = 0,
        obj_sizes: dict[int, BigO | None] | None = None,
        tracked_objs: dict[int, Any] | None = None,
        enclosing_for_iters: BigO | None = BigO.constant(),
        in_enclosing_nonconst_loop: bool = False,
        param_bigo_subst: Mapping[str, BigO | None] | None = None,
    ) -> None:
        self.fn = fn
        self.mod = mod
        self.cfg = cfg
        self.cfgs = cfgs
        self.size_map = size_map
        self.callgraph = callgraph
        self.stubs = stubs
        self.max_steps = max_steps
        self.timeout_ms = timeout_ms
        self.bmc_depth = bmc_depth
        self.track_bigo = track_bigo
        self.active_calls = active_calls
        self.root_scc = root_scc
        self.while_cache = while_cache
        self.depth = depth
        self.param_bigo_subst = param_bigo_subst

        self.ticks = 0
        self.max_bigo = BigO.constant()

        self.ssa_env: dict[tuple[str, int], Any] = {}
        self.ssa_sizes: dict[tuple[str, int], BigO | None] = {}
        self.ssa_const: dict[tuple[str, int], bool] = {}

        self.name_env: dict[str, Any] = {}
        self.name_sizes: dict[str, BigO | None] = {}
        self.name_const: dict[str, bool] = {}

        # Track mutable container sizes by object identity (`id(obj)`) with strong
        # references retained for the duration of the run so GC cannot reuse ids.
        self._obj_sizes: dict[int, BigO | None] = obj_sizes if obj_sizes is not None else {}
        self._tracked_objs: dict[int, Any] = tracked_objs if tracked_objs is not None else {}
        self._expr_walrus_writes: dict[str, tuple[Any, BigO | None, bool]] | None = None

        self.loop_stack: list[_LoopFrame] = []
        self.for_frames_by_node: dict[int, _ForLoopFrame] = {}
        self.frames_by_header: dict[int, _LoopFrame] = {}

        self.active_exc_stack: list[tuple[int, BaseException]] = []
        self.pending_finally_exc: list[tuple[int, BaseException]] = []
        self._finally_exc_blocks: dict[int, frozenset[int]] = _compute_finally_exc_blocks(cfg)
        self._finally_exc_entry_to_try_id: dict[int, int] = {
            tr.finally_exc_entry_id: tr.try_id
            for tr in cfg.trys
            if tr.finally_exc_entry_id is not None
        }
        self._matched_exc: BaseException | None = None
        self._exc_sizes: dict[int, BigO | None] = {}
        self._match_subject_cache: dict[int, tuple[Any, bool]] = {}
        self._in_exc_region = False
        self._enclosing_for_iters: BigO | None = enclosing_for_iters
        self._in_enclosing_nonconst_loop = in_enclosing_nonconst_loop

    def _load_flat_env(self, env: Mapping[str, Any]) -> None:
        for k, v in env.items():
            self.name_env[k] = v
            self.name_sizes[k] = None
            self.name_const[k] = False
            self._track_obj_initial_size(v, None)

    def _step(self, units: int = 1) -> None:
        if units < 0:
            units = 0
        self.ticks += units
        if self.ticks > self.max_steps:
            raise StepLimitExceededError(f"Interpreter exceeded {self.max_steps} ticks.")

    def _check_seq_alloc(self, length: int, label: str) -> None:
        if length < 0:
            return
        if length > _MAX_SEQ_LEN or length > self.max_steps - self.ticks:
            raise StepLimitExceededError(f"{label} (size {length}) exceeds safe step/memory budget.")
        self._step(length)

    def _record_bigo(self, b: BigO) -> None:
        if not self.track_bigo or b == BigO.constant():
            return
        if self.loop_stack:
            top = self.loop_stack[-1]
            top.body_bigo = top.body_bigo.add(b)
        else:
            self.max_bigo = self.max_bigo.add(b)

    def _safe_mul_bigo(self, a: BigO, b: BigO, context: str) -> BigO:
        try:
            return a.mul(b)
        except InvalidSpecError as exc:
            raise InterpreterUnsupportedError(
                f"Complexity product overflow in {context}: {exc}"
            ) from exc

    def _mark_enclosing_whiles_nonconst(self) -> None:
        for frame in self.loop_stack:
            if isinstance(frame, _WhileLoopFrame):
                frame.is_closed_const = False

    def _in_nonconst_loop(self) -> bool:
        if self._in_enclosing_nonconst_loop:
            return True
        for frame in self.loop_stack:
            if isinstance(frame, _WhileLoopFrame) and not frame.is_closed_const:
                return True
            if isinstance(frame, _ForLoopFrame) and not frame.iter_is_const:
                return True
        return False

    def _enclosing_loop_iter_product(self) -> BigO | None:
        """Return the product of enclosing bounded ``for``-loop iteration bounds, or ``None`` if unbounded."""
        prod = self._enclosing_for_iters
        if prod is None:
            return None
        for frame in self.loop_stack:
            if isinstance(frame, _WhileLoopFrame):
                return None
            if isinstance(frame, _ForLoopFrame):
                if frame.iter_bigo is None:
                    return None
                try:
                    prod = prod.mul(frame.iter_bigo)
                except InvalidSpecError:
                    return None
        return prod

    def _in_unbounded_or_while_loop(self) -> bool:
        """Return True inside any ``while`` loop or non-constant ``for`` loop."""
        if self._enclosing_for_iters is None or self._enclosing_for_iters != BigO.constant():
            return True
        for frame in self.loop_stack:
            if isinstance(frame, _WhileLoopFrame):
                return True
            if isinstance(frame, _ForLoopFrame) and not frame.iter_is_const:
                return True
        return False

    def _track_obj_initial_size(self, obj: Any, sz: BigO | None) -> None:
        """Register initial size for a newly observed mutable container without clobbering existing state."""
        if isinstance(obj, _MUTABLE_CONTAINER_TYPES):
            oid = id(obj)
            if oid not in self._obj_sizes:
                self._tracked_objs[oid] = obj
                self._obj_sizes[oid] = sz

    def _set_obj_size(self, obj: Any, sz: BigO | None) -> None:
        """Update or invalidate the tracked symbolic size of mutable container ``obj``."""
        if isinstance(obj, _MUTABLE_CONTAINER_TYPES):
            oid = id(obj)
            self._tracked_objs[oid] = obj
            self._obj_sizes[oid] = sz

    def _grow_obj_size(self, obj: Any, added: BigO | None, *, self_ref: bool = False) -> None:
        """Update tracked container size after a growing mutation.

        Balances three competing soundness/precision constraints:
        - Clearing to ``None`` inside bounded ``for`` loops aborts valid accumulator
          loops (``EXEC_DISABLED``) when subsequent resizes or copies inspect the size.
        - Leaving per-iteration ``O(1)`` growth unmultiplied under-bills post-loop
          copies and nested loops because cumulative size scales with the iteration product.
        - Allowing self-referential growth (e.g. ``xs.extend(xs)``) inside non-constant
          loops under-bills exponential doubling, so those cases fail closed to ``None``.
        """
        if not isinstance(obj, _MUTABLE_CONTAINER_TYPES):
            return
        if not self.track_bigo or added is None:
            self._set_obj_size(obj, None)
            return
        mult = self._enclosing_loop_iter_product()
        if mult is None or (self_ref and mult != BigO.constant()):
            self._set_obj_size(obj, None)
            return
        if mult == BigO.constant():
            eff_added = added
        else:
            try:
                eff_added = mult.mul(added)
            except InvalidSpecError:
                self._set_obj_size(obj, None)
                return
        oid = id(obj)
        cur = self._obj_sizes.get(oid) if oid in self._obj_sizes else None
        self._set_obj_size(obj, cur.add(eff_added) if cur is not None else None)

    def _shrink_obj_size(self, obj: Any) -> None:
        """Preserve tracked upper bound on shrinking mutations, recording ``None`` if untracked."""
        if not isinstance(obj, _MUTABLE_CONTAINER_TYPES):
            return
        oid = id(obj)
        if oid not in self._obj_sizes:
            self._set_obj_size(obj, None)

    def _effective_size(self, val: Any, fallback: BigO | None) -> BigO | None:
        if isinstance(val, _MUTABLE_CONTAINER_TYPES):
            oid = id(val)
            if oid in self._obj_sizes:
                return self._obj_sizes[oid]
        return fallback

    def _sync_sizes(
        self, env: Mapping[str, Any], sizes: Mapping[str, BigO | None]
    ) -> dict[str, BigO | None]:
        """Overlay live object-identity sizes onto ``sizes`` for all mutable containers in ``env``."""
        out = dict(sizes)
        for k, v in env.items():
            if isinstance(v, _MUTABLE_CONTAINER_TYPES):
                oid = id(v)
                if oid in self._obj_sizes:
                    out[k] = self._obj_sizes[oid]
        return out

    def _child_scope_id(self, node: ast.AST, parent_sid: int) -> int:
        if self.mod.scope is not None and id(node) in self.mod.scope.scopes:
            return id(node)
        return parent_sid

    def _bind_ssa(self, var: SSAVar, val: Any, sz: BigO | None, is_const: bool) -> None:
        self._track_obj_initial_size(val, sz)
        eff_sz = self._effective_size(val, sz)
        eff_const = is_const and _is_const_value(val) and not self._in_nonconst_loop()
        key = (var.name, var.version)
        self.ssa_env[key] = val
        self.ssa_sizes[key] = eff_sz
        self.ssa_const[key] = eff_const
        self.name_env[var.name] = val
        self.name_sizes[var.name] = eff_sz
        self.name_const[var.name] = eff_const

    def _bind_name_only(self, name: str, val: Any, sz: BigO | None, is_const: bool) -> None:
        self._track_obj_initial_size(val, sz)
        eff_sz = self._effective_size(val, sz)
        eff_const = is_const and _is_const_value(val) and not self._in_nonconst_loop()
        self.name_env[name] = val
        self.name_sizes[name] = eff_sz
        self.name_const[name] = eff_const

    def _begin_walrus_scope(
        self,
    ) -> tuple[
        dict[str, tuple[Any, BigO | None, bool]],
        dict[str, tuple[Any, BigO | None, bool]] | None,
    ]:
        prev = self._expr_walrus_writes
        writes: dict[str, tuple[Any, BigO | None, bool]] = {}
        self._expr_walrus_writes = writes
        return (writes, prev)

    def _commit_walrus_defs(
        self,
        walrus_defs: tuple[SSAVar, ...],
        writes: Mapping[str, tuple[Any, BigO | None, bool]],
        pre_env: Mapping[str, Any],
        pre_sizes: Mapping[str, BigO | None],
        pre_consts: Mapping[str, bool],
        *,
        skip_name_env: frozenset[str] = frozenset(),
        skip_unwritten: frozenset[str] = frozenset(),
    ) -> None:
        """Bind every SSA target in ``walrus_defs``, propagating pre-existing values if short-circuited."""
        if not walrus_defs:
            return
        for sv in walrus_defs:
            if sv.name in writes:
                val, sz, is_c = writes[sv.name]
            elif sv.name not in skip_unwritten and sv.name in pre_env:
                val = pre_env[sv.name]
                sz = self._effective_size(val, pre_sizes.get(sv.name))
                is_c = pre_consts.get(sv.name, False)
            else:
                continue
            if sv.name in skip_name_env:
                self._track_obj_initial_size(val, sz)
                eff_sz = self._effective_size(val, sz)
                eff_c = is_c and _is_const_value(val) and not self._in_nonconst_loop()
                key = (sv.name, sv.version)
                self.ssa_env[key] = val
                self.ssa_sizes[key] = eff_sz
                self.ssa_const[key] = eff_c
            else:
                self._bind_ssa(sv, val, sz, is_c)

    def _view_for_reads(
        self, reads: tuple[SSAVar, ...]
    ) -> tuple[dict[str, Any], dict[str, BigO | None], dict[str, bool]]:
        env = dict(self.name_env)
        sizes: dict[str, BigO | None] = {
            k: self._effective_size(v, self.name_sizes.get(k))
            for k, v in env.items()
        }
        consts = dict(self.name_const)
        if not self._in_exc_region and not self.pending_finally_exc:
            for sv in reads:
                key = (sv.name, sv.version)
                if key in self.ssa_env:
                    val = self.ssa_env[key]
                    env[sv.name] = val
                    sizes[sv.name] = self._effective_size(val, self.ssa_sizes.get(key))
                    consts[sv.name] = self.ssa_const.get(key, False)
        return (env, sizes, consts)

    def _var_types_from_env(self, env: Mapping[str, Any]) -> dict[str, str]:
        out: dict[str, str] = {}
        for k, v in env.items():
            rk = _runtime_kind(v)
            if rk is not None:
                out[k] = rk
        return out

    def execute_cfg(
        self,
        inputs: Mapping[str, Any],
        *,
        var_sizes: Mapping[str, BigO | None],
    ) -> SampleTrace:
        """Step through ``self.cfg`` starting at ``entry_id`` until return or unhandled raise."""
        for pname, pvar in self.cfg.param_vars.items():
            if pname in inputs:
                val = inputs[pname]
                psz = var_sizes.get(pname)
                self._track_obj_initial_size(val, psz)
                eff_psz = self._effective_size(val, psz)
                key = (pvar.name, pvar.version)
                self.ssa_env[key] = val
                self.ssa_sizes[key] = eff_psz
                self.ssa_const[key] = False
                self.name_env[pname] = val
                self.name_sizes[pname] = eff_psz
                self.name_const[pname] = False

        try_exit_to_ids: dict[int, list[int]] = {}
        for t in self.cfg.trys:
            if t.exit_id is not None:
                try_exit_to_ids.setdefault(t.exit_id, []).append(t.try_id)

        cur_bb_id: int | None = self.cfg.entry_id
        prev_bb_id: int | None = None
        via_exception = False

        while cur_bb_id is not None:
            bb = self.cfg.blocks.get(cur_bb_id)
            if bb is None:
                raise InterpreterUnsupportedError(f"Missing CFG block {cur_bb_id}.")
            self._step()

            if via_exception:
                self._in_exc_region = True
                self._mark_enclosing_whiles_nonconst()

            # Execute leading PhiInstr nodes simultaneously (parallel copy semantics).
            idx = 0
            n_ins = len(bb.instrs)
            loop_at_hdr = self.cfg.loop_by_header(bb.id)
            phi_updates: list[tuple[SSAVar, Any, BigO | None, bool]] = []
            while idx < n_ins and isinstance(bb.instrs[idx], PhiInstr):
                phi = bb.instrs[idx]
                assert isinstance(phi, PhiInstr)
                if via_exception:
                    if phi.target.name in self.name_env:
                        pval = self.name_env[phi.target.name]
                        phi_updates.append(
                            (
                                phi.target,
                                pval,
                                self._effective_size(pval, self.name_sizes.get(phi.target.name)),
                                False,
                            )
                        )
                elif prev_bb_id is not None:
                    src_var = _select_phi_incoming(phi, prev_bb_id)
                    if src_var is not None:
                        skey = (src_var.name, src_var.version)
                        if skey in self.ssa_env:
                            src_val = self.ssa_env[skey]
                            src_const = self.ssa_const.get(skey, False)
                            if loop_at_hdr is None:
                                # Non-loop join phis merge control-dependent branches.
                                src_const = False
                            phi_updates.append(
                                (
                                    phi.target,
                                    src_val,
                                    self._effective_size(src_val, self.ssa_sizes.get(skey)),
                                    src_const,
                                )
                            )
                        elif phi.target.name in self.name_env:
                            pval = self.name_env[phi.target.name]
                            phi_updates.append(
                                (
                                    phi.target,
                                    pval,
                                    self._effective_size(pval, self.name_sizes.get(phi.target.name)),
                                    False,
                                )
                            )
                idx += 1

            for tgt, val, sz, is_c in phi_updates:
                eff_sz = self._effective_size(val, sz)
                key = (tgt.name, tgt.version)
                self.ssa_env[key] = val
                self.ssa_sizes[key] = eff_sz
                self.ssa_const[key] = is_c and _is_const_value(val)
                self.name_env[tgt.name] = val
                self.name_sizes[tgt.name] = eff_sz
                self.name_const[tgt.name] = is_c and _is_const_value(val)

            # Check closed-constant status for while-loop header phis.
            if loop_at_hdr is not None and loop_at_hdr.kind == "while":
                wframe = self.frames_by_header.get(bb.id)
                if wframe is None:
                    wframe = _WhileLoopFrame(loop_ir=loop_at_hdr, is_closed_const=True)
                    self.loop_stack.append(wframe)
                    self.frames_by_header[bb.id] = wframe
                assert isinstance(wframe, _WhileLoopFrame)
                for _, _, _, is_c in phi_updates:
                    if not is_c:
                        wframe.is_closed_const = False

            # Drop expired active_exc_stack frames once control reaches the matching try exit block.
            ended_try_ids = try_exit_to_ids.get(bb.id)
            if not via_exception and ended_try_ids is not None:
                for ended_try_id in ended_try_ids:
                    while self.active_exc_stack and self.active_exc_stack[-1][0] == ended_try_id:
                        self.active_exc_stack.pop()
                self._in_exc_region = bool(self.pending_finally_exc or self.active_exc_stack)

            via_exception = False
            next_bb_id: int | None = None
            dispatched_exc = False

            while idx < n_ins:
                ins = bb.instrs[idx]
                idx += 1
                try:
                    outcome = self._exec_instr(bb, ins, prev_bb_id)
                except (InterpreterUnsupportedError, StepLimitExceededError, MissingBackendError):
                    raise
                except Exception as exc:
                    target_exc_bb = self._dispatch_exception(bb, exc)
                    if target_exc_bb is None:
                        self._unwind_all_loops(exited_early=True)
                        return SampleTrace(
                            result=None,
                            ticks=self.ticks,
                            executed_complexity=self.max_bigo,
                            raised=type(exc).__name__,
                            raised_message=str(exc),
                        )
                    prev_bb_id = bb.id
                    cur_bb_id = target_exc_bb
                    via_exception = True
                    dispatched_exc = True
                    break

                if outcome is not None:
                    kind, payload = outcome
                    if kind == "return":
                        self._unwind_all_loops(exited_early=True)
                        if self.pending_finally_exc:
                            self.pending_finally_exc.pop()
                        self._in_exc_region = bool(self.pending_finally_exc or self.active_exc_stack)
                        return SampleTrace(
                            result=payload,
                            ticks=self.ticks,
                            executed_complexity=self.max_bigo,
                        )
                    if kind == "raise":
                        exc_obj: BaseException = payload
                        target_exc_bb = self._dispatch_exception(bb, exc_obj)
                        if target_exc_bb is None:
                            self._unwind_all_loops(exited_early=True)
                            return SampleTrace(
                                result=None,
                                ticks=self.ticks,
                                executed_complexity=self.max_bigo,
                                raised=type(exc_obj).__name__,
                                raised_message=str(exc_obj),
                            )
                        prev_bb_id = bb.id
                        cur_bb_id = target_exc_bb
                        via_exception = True
                        dispatched_exc = True
                        break
                    if kind == "jump":
                        next_bb_id = payload
                        break

            if dispatched_exc:
                continue
            prev_bb_id = bb.id
            cur_bb_id = next_bb_id

        self._unwind_all_loops(exited_early=False)
        return SampleTrace(result=None, ticks=self.ticks, executed_complexity=self.max_bigo)

    def _exec_instr(
        self,
        bb: BasicBlock,
        ins: Any,
        prev_bb_id: int | None,
    ) -> tuple[str, Any] | None:
        if isinstance(ins, (GhostTick, GhostAlloc, GhostTaint, TryPushInstr, TryPopInstr)):
            if isinstance(ins, TryPushInstr) and ins.is_star:
                raise InterpreterUnsupportedError("`try ... except*` is not supported in safe interpreter.")
            return None

        if isinstance(ins, ExceptMatchInstr):
            if ins.is_star:
                raise InterpreterUnsupportedError("`except*` is not supported in safe interpreter.")
            if ins.alias_var is not None and self._matched_exc is not None:
                esz = self._exc_sizes.get(id(self._matched_exc))
                self._bind_ssa(ins.alias_var, self._matched_exc, esz, False)
            self._matched_exc = None
            return None

        if isinstance(ins, AssignInstr):
            if ins.is_ann_only:
                return None
            if ins.expr is None:
                return None
            self._step()
            env, sizes, consts = self._view_for_reads(ins.reads)
            pre_env = dict(env) if ins.walrus_defs else env
            pre_sizes = dict(sizes) if ins.walrus_defs else sizes
            pre_consts = dict(consts) if ins.walrus_defs else consts
            sid = ins.scope_id or id(self.fn.node)
            writes, prev_w = self._begin_walrus_scope()
            try:
                val, is_c = self.eval_expr(ins.expr, env, sizes, consts, sid)
            finally:
                self._expr_walrus_writes = prev_w
            live_sizes = self._sync_sizes(env, sizes)
            sz = (
                expr_size_bigo(ins.expr, self.size_map, var_sizes=live_sizes, mod=self.mod, scope_id=sid)
                if self.track_bigo
                else None
            )
            self._commit_walrus_defs(ins.walrus_defs, writes, pre_env, pre_sizes, pre_consts)
            self._bind_ssa(ins.target, val, sz, is_c)
            return None

        if isinstance(ins, UnpackAssignInstr):
            self._step()
            env, sizes, consts = self._view_for_reads(ins.reads)
            pre_env = dict(env) if ins.walrus_defs else env
            pre_sizes = dict(sizes) if ins.walrus_defs else sizes
            pre_consts = dict(consts) if ins.walrus_defs else consts
            sid = ins.scope_id or id(self.fn.node)
            writes, prev_w = self._begin_walrus_scope()
            try:
                val, is_c = self.eval_expr(ins.expr, env, sizes, consts, sid)
                self._assign_unpack_target(ins.target, val, ins.expr, is_c, env, sizes, consts, sid)
            finally:
                self._expr_walrus_writes = prev_w
            self._commit_walrus_defs(
                ins.walrus_defs,
                writes,
                pre_env,
                pre_sizes,
                pre_consts,
                skip_name_env=frozenset(v.name for v in ins.defined_vars),
            )
            return None

        if isinstance(ins, AugAssignInstr):
            self._step()
            env, sizes, consts = self._view_for_reads(ins.reads)
            pre_env = dict(env) if ins.walrus_defs else env
            pre_sizes = dict(sizes) if ins.walrus_defs else sizes
            pre_consts = dict(consts) if ins.walrus_defs else consts
            sid = ins.scope_id or id(self.fn.node)
            writes, prev_w = self._begin_walrus_scope()
            try:
                rhs, rhs_c = self.eval_expr(ins.value, env, sizes, consts, sid)
                live_sizes = self._sync_sizes(env, sizes)
                rhs_sz = (
                    expr_size_bigo(
                        ins.value, self.size_map, var_sizes=live_sizes, mod=self.mod, scope_id=sid
                    )
                    if self.track_bigo
                    else None
                )
                if isinstance(ins.target_ast, ast.Name):
                    tname = ins.target_ast.id
                    if ins.prev_var is not None and not self._in_exc_region and not self.pending_finally_exc:
                        pkey = (ins.prev_var.name, ins.prev_var.version)
                        if pkey in self.ssa_env:
                            cur_val = self.ssa_env[pkey]
                            cur_sz = self._effective_size(cur_val, self.ssa_sizes.get(pkey))
                            cur_c = self.ssa_const.get(pkey, False)
                        elif tname in pre_env:
                            cur_val = pre_env[tname]
                            cur_sz = self._effective_size(cur_val, pre_sizes.get(tname))
                            cur_c = pre_consts.get(tname, False)
                        else:
                            raise UnboundLocalError(f"cannot access local variable {tname!r}")
                    elif tname in pre_env:
                        cur_val = pre_env[tname]
                        cur_sz = self._effective_size(cur_val, pre_sizes.get(tname))
                        cur_c = pre_consts.get(tname, False)
                    else:
                        raise UnboundLocalError(f"cannot access local variable {tname!r}")

                    res, new_sz = self._apply_inplace_binop(
                        ins.op, cur_val, rhs, cur_sz, rhs_sz, ins.target_ast, ins.value, env, live_sizes, sid
                    )
                elif isinstance(ins.target_ast, ast.Subscript):
                    obj, _ = self.eval_expr(ins.target_ast.value, env, sizes, consts, sid)
                    idx = self._eval_slice_or_index(ins.target_ast.slice, env, sizes, consts, sid)
                    cur_val = obj[idx]
                    live_sizes = self._sync_sizes(env, sizes)
                    cur_sub_sz = self._effective_size(cur_val, None)
                    res, _ = self._apply_inplace_binop(
                        ins.op, cur_val, rhs, cur_sub_sz, rhs_sz, ins.target_ast, ins.value, env, live_sizes, sid
                    )
                    obj[idx] = res
                    if isinstance(idx, slice):
                        self._set_obj_size(obj, None)
                    if ins.target_root is not None:
                        self.name_sizes[ins.target_root] = self._effective_size(obj, None)
                        self.name_const[ins.target_root] = False
                else:
                    raise InterpreterUnsupportedError(
                        f"Unsupported AugAssign target `{type(ins.target_ast).__name__}`."
                    )
            finally:
                self._expr_walrus_writes = prev_w

            self._commit_walrus_defs(ins.walrus_defs, writes, pre_env, pre_sizes, pre_consts)
            if isinstance(ins.target_ast, ast.Name):
                if ins.target_var is not None:
                    self._bind_ssa(ins.target_var, res, new_sz, cur_c and rhs_c)
                else:
                    self._bind_name_only(ins.target_ast.id, res, new_sz, cur_c and rhs_c)
            return None

        if isinstance(ins, IndexSetInstr):
            self._step()
            env, sizes, consts = self._view_for_reads(ins.reads)
            pre_env = dict(env) if ins.walrus_defs else env
            pre_sizes = dict(sizes) if ins.walrus_defs else sizes
            pre_consts = dict(consts) if ins.walrus_defs else consts
            sid = ins.scope_id or id(self.fn.node)
            writes, prev_w = self._begin_walrus_scope()
            try:
                # Python evaluates RHS before target container and subscript indices.
                val, _ = self.eval_expr(ins.value, env, sizes, consts, sid)
                self._assign_subscript_ast(ins.target_ast, val, ins.value, env, sizes, consts, sid)
            finally:
                self._expr_walrus_writes = prev_w
            self._commit_walrus_defs(ins.walrus_defs, writes, pre_env, pre_sizes, pre_consts)
            return None

        if isinstance(ins, AttrSetInstr):
            raise InterpreterUnsupportedError("Attribute assignment is not supported in safe interpreter.")

        if isinstance(ins, DeleteInstr):
            self._step()
            env, sizes, consts = self._view_for_reads(ins.reads)
            pre_env = dict(env) if ins.walrus_defs else env
            pre_sizes = dict(sizes) if ins.walrus_defs else sizes
            pre_consts = dict(consts) if ins.walrus_defs else consts
            sid = ins.scope_id or id(self.fn.node)
            writes, prev_w = self._begin_walrus_scope()
            try:
                for tgt in ins.targets:
                    self._exec_delete_target(tgt, env, sizes, consts, sid)
            finally:
                self._expr_walrus_writes = prev_w
            self._commit_walrus_defs(
                ins.walrus_defs,
                writes,
                pre_env,
                pre_sizes,
                pre_consts,
                skip_name_env=frozenset(ins.deleted_names),
            )
            return None

        if isinstance(ins, ForIterStepInstr):
            if ins.is_async:
                raise InterpreterUnsupportedError("Async `for` loops are not supported in safe interpreter.")
            frame = self.for_frames_by_node.get(ins.loop_node_id)
            if frame is None or frame.pending_item is _UNSET:
                raise InterpreterUnsupportedError("Missing active iterator state for `for` step.")
            item = frame.pending_item
            frame.pending_item = _UNSET
            env, sizes, consts = self._view_for_reads(ins.reads)
            pre_env = dict(env) if ins.walrus_defs else env
            pre_sizes = dict(sizes) if ins.walrus_defs else sizes
            pre_consts = dict(consts) if ins.walrus_defs else consts
            sid = ins.scope_id or id(self.fn.node)
            item_sz = (
                frame.iter_bigo
                if (self.track_bigo and self._is_range_expr(ins.iter_expr, sid) and ins.target.kind == "name")
                else None
            )
            writes, prev_w = self._begin_walrus_scope()
            try:
                self._assign_unpack_target(
                    ins.target, item, None, frame.iter_is_const, env, sizes, consts, sid, override_size=item_sz
                )
            finally:
                self._expr_walrus_writes = prev_w
            self._commit_walrus_defs(
                ins.walrus_defs,
                writes,
                pre_env,
                pre_sizes,
                pre_consts,
                skip_name_env=frozenset(v.name for v in ins.defined_vars),
            )
            return None

        if isinstance(ins, ExprInstr):
            if isinstance(ins.expr, ast.Constant) and isinstance(ins.expr.value, str):
                return None
            self._step()
            env, sizes, consts = self._view_for_reads(ins.reads)
            pre_env = dict(env) if ins.walrus_defs else env
            pre_sizes = dict(sizes) if ins.walrus_defs else sizes
            pre_consts = dict(consts) if ins.walrus_defs else consts
            writes, prev_w = self._begin_walrus_scope()
            try:
                self.eval_expr(ins.expr, env, sizes, consts, ins.scope_id or id(self.fn.node))
            finally:
                self._expr_walrus_writes = prev_w
            self._commit_walrus_defs(ins.walrus_defs, writes, pre_env, pre_sizes, pre_consts)
            return None

        if isinstance(ins, AssertInstr):
            self._step()
            env, sizes, consts = self._view_for_reads(ins.reads)
            pre_env = dict(env) if ins.walrus_defs else env
            pre_sizes = dict(sizes) if ins.walrus_defs else sizes
            pre_consts = dict(consts) if ins.walrus_defs else consts
            sid = ins.scope_id or id(self.fn.node)
            writes, prev_w = self._begin_walrus_scope()
            try:
                cond, cond_c = self.eval_expr(ins.test, env, sizes, consts, sid)
                if not cond_c:
                    self._mark_enclosing_whiles_nonconst()
                if not bool(cond):
                    msg = (
                        self.eval_expr(ins.msg, env, sizes, consts, sid)[0]
                        if ins.msg is not None
                        else None
                    )
                    self._commit_walrus_defs(ins.walrus_defs, writes, pre_env, pre_sizes, pre_consts)
                    return ("raise", AssertionError() if msg is None else AssertionError(msg))
            finally:
                self._expr_walrus_writes = prev_w
            self._commit_walrus_defs(ins.walrus_defs, writes, pre_env, pre_sizes, pre_consts)
            return None

        if isinstance(ins, (WithEnterInstr, WithExitInstr)):
            raise InterpreterUnsupportedError("`with` statements are not supported in safe interpreter.")

        if isinstance(ins, ImportInstr):
            raise InterpreterUnsupportedError("`import` statements inside functions are not supported.")

        if isinstance(ins, FuncOrClassDefInstr):
            raise InterpreterUnsupportedError(
                f"Nested `{type(ins.stmt).__name__}` definitions are not supported in safe interpreter."
            )

        if isinstance(ins, ScopeDeclInstr):
            raise InterpreterUnsupportedError(
                f"`{ins.kind}` declarations are not supported in safe interpreter."
            )

        if isinstance(ins, UnsupportedStmtInstr):
            raise InterpreterUnsupportedError(ins.reason)

        if isinstance(ins, ReturnInstr):
            self._step()
            if ins.value is None:
                return ("return", None)
            env, sizes, consts = self._view_for_reads(ins.reads)
            pre_env = dict(env) if ins.walrus_defs else env
            pre_sizes = dict(sizes) if ins.walrus_defs else sizes
            pre_consts = dict(consts) if ins.walrus_defs else consts
            writes, prev_w = self._begin_walrus_scope()
            try:
                val, _ = self.eval_expr(ins.value, env, sizes, consts, ins.scope_id or id(self.fn.node))
            finally:
                self._expr_walrus_writes = prev_w
            self._commit_walrus_defs(ins.walrus_defs, writes, pre_env, pre_sizes, pre_consts)
            return ("return", val)

        if isinstance(ins, RaiseInstr):
            self._step()
            if ins.is_finally_reraise:
                if not self.pending_finally_exc:
                    raise InterpreterUnsupportedError("Missing pending exception for finally reraise.")
                _, pending_exc = self.pending_finally_exc.pop()
                self._in_exc_region = bool(self.pending_finally_exc or self.active_exc_stack)
                return ("raise", pending_exc)
            if ins.exc is None:
                if not self.active_exc_stack:
                    return ("raise", RuntimeError("No active exception to reraise"))
                return ("raise", self.active_exc_stack[-1][1])
            env, sizes, consts = self._view_for_reads(ins.reads)
            pre_env = dict(env) if ins.walrus_defs else env
            pre_sizes = dict(sizes) if ins.walrus_defs else sizes
            pre_consts = dict(consts) if ins.walrus_defs else consts
            sid = ins.scope_id or id(self.fn.node)
            writes, prev_w = self._begin_walrus_scope()
            try:
                raw_exc, _ = self.eval_expr(ins.exc, env, sizes, consts, sid)
                exc_obj = _coerce_raised_exception(raw_exc)
                if ins.cause is not None:
                    raw_cause, _ = self.eval_expr(ins.cause, env, sizes, consts, sid)
                    if raw_cause is None:
                        exc_obj.__cause__ = None
                        exc_obj.__suppress_context__ = True
                    else:
                        exc_obj.__cause__ = _coerce_raised_exception(raw_cause)
            finally:
                self._expr_walrus_writes = prev_w
            self._commit_walrus_defs(ins.walrus_defs, writes, pre_env, pre_sizes, pre_consts)
            return ("raise", exc_obj)

        if isinstance(ins, BranchInstr):
            return self._exec_branch(bb, ins, prev_bb_id)

        if isinstance(ins, MatchCaseInstr):
            return self._exec_match_case(ins)

        if isinstance(ins, JumpInstr):
            if ins.edge_kind in (EdgeKind.BREAK, EdgeKind.CONTINUE):
                while (
                    self.pending_finally_exc
                    and ins.target_bb
                    not in self._finally_exc_blocks.get(self.pending_finally_exc[-1][0], ())
                ):
                    self.pending_finally_exc.pop()
                self._in_exc_region = bool(self.pending_finally_exc or self.active_exc_stack)
            if ins.edge_kind is EdgeKind.BREAK:
                self._unwind_loops_not_containing(ins.target_bb, exited_early=True)
            elif ins.edge_kind not in (EdgeKind.LOOP_BACK, EdgeKind.CONTINUE):
                self._unwind_loops_not_containing(ins.target_bb, exited_early=False)
            return ("jump", ins.target_bb)

        raise InterpreterUnsupportedError(f"Unsupported SSA instruction `{type(ins).__name__}`.")

    def _exec_branch(
        self,
        bb: BasicBlock,
        ins: BranchInstr,
        prev_bb_id: int | None,
    ) -> tuple[str, int]:
        loop_ir = self.cfg.loop_by_header(bb.id)
        sid = ins.scope_id or id(self.fn.node)

        if loop_ir is not None and loop_ir.kind == "for":
            if loop_ir.is_async:
                raise InterpreterUnsupportedError("Async `for` loops are not supported in safe interpreter.")
            frame = self.frames_by_header.get(bb.id)
            if frame is None or prev_bb_id not in loop_ir.back_edge_preds:
                if frame is not None:
                    self._pop_and_finalize_frame(frame, exited_early=False)
                env, sizes, consts = self._view_for_reads(ins.reads)
                pre_env = dict(env) if ins.walrus_defs else env
                pre_sizes = dict(sizes) if ins.walrus_defs else sizes
                pre_consts = dict(consts) if ins.walrus_defs else consts
                writes, prev_w = self._begin_walrus_scope()
                try:
                    iter_val, iter_c = self.eval_expr(ins.cond, env, sizes, consts, sid)
                finally:
                    self._expr_walrus_writes = prev_w
                self._commit_walrus_defs(ins.walrus_defs, writes, pre_env, pre_sizes, pre_consts)
                if not iter_c:
                    self._mark_enclosing_whiles_nonconst()
                if not self.track_bigo:
                    iter_bigo: BigO | None = BigO.constant()
                elif isinstance(iter_val, _MUTABLE_CONTAINER_TYPES) and id(iter_val) in self._obj_sizes:
                    iter_bigo = self._obj_sizes[id(iter_val)]
                else:
                    live_sizes = self._sync_sizes(env, sizes)
                    iter_bigo = iter_size_bigo(
                        ins.cond, self.size_map, var_sizes=live_sizes, mod=self.mod, scope_id=sid
                    )
                iterator = iter(iter_val)
                frame = _ForLoopFrame(
                    loop_ir=loop_ir,
                    iterator=iterator,
                    iter_bigo=iter_bigo,
                    iter_is_const=iter_c,
                )
                self.loop_stack.append(frame)
                self.frames_by_header[bb.id] = frame
                self.for_frames_by_node[loop_ir.node_id] = frame

            assert isinstance(frame, _ForLoopFrame)
            self._step()
            if frame.pending_item is not _UNSET:
                frame.iters += 1
                return ("jump", ins.true_bb)
            try:
                frame.pending_item = next(frame.iterator)
                frame.iters += 1
                return ("jump", ins.true_bb)
            except StopIteration:
                frame.exhausted = True
                self._pop_and_finalize_frame(frame, exited_early=False)
                return ("jump", ins.false_bb)

        if loop_ir is not None and loop_ir.kind == "while":
            wframe = self.frames_by_header.get(bb.id)
            assert isinstance(wframe, _WhileLoopFrame)
            env, sizes, consts = self._view_for_reads(ins.reads)
            pre_env = dict(env) if ins.walrus_defs else env
            pre_sizes = dict(sizes) if ins.walrus_defs else sizes
            pre_consts = dict(consts) if ins.walrus_defs else consts
            prev_body = wframe.body_bigo
            wframe.body_bigo = BigO.constant()
            writes, prev_w = self._begin_walrus_scope()
            try:
                cond_val, cond_c = self.eval_expr(ins.cond, env, sizes, consts, sid)
            finally:
                self._expr_walrus_writes = prev_w
                wframe.cond_bigo = wframe.cond_bigo.add(wframe.body_bigo)
                wframe.body_bigo = prev_body
            self._commit_walrus_defs(ins.walrus_defs, writes, pre_env, pre_sizes, pre_consts)
            if not cond_c:
                self._mark_enclosing_whiles_nonconst()
            if bool(cond_val):
                self._step()
                wframe.iters += 1
                return ("jump", ins.true_bb)
            self._pop_and_finalize_frame(wframe, exited_early=False)
            return ("jump", ins.false_bb)

        env, sizes, consts = self._view_for_reads(ins.reads)
        pre_env = dict(env) if ins.walrus_defs else env
        pre_sizes = dict(sizes) if ins.walrus_defs else sizes
        pre_consts = dict(consts) if ins.walrus_defs else consts
        writes, prev_w = self._begin_walrus_scope()
        try:
            cond_val, cond_c = self.eval_expr(ins.cond, env, sizes, consts, sid)
        finally:
            self._expr_walrus_writes = prev_w
        self._commit_walrus_defs(ins.walrus_defs, writes, pre_env, pre_sizes, pre_consts)
        if not cond_c:
            self._mark_enclosing_whiles_nonconst()
        return ("jump", ins.true_bb if bool(cond_val) else ins.false_bb)

    def _exec_match_case(self, ins: MatchCaseInstr) -> tuple[str, int]:
        self._step()
        env, sizes, consts = self._view_for_reads(ins.reads)
        pre_env = dict(env) if ins.walrus_defs else env
        pre_sizes = dict(sizes) if ins.walrus_defs else sizes
        pre_consts = dict(consts) if ins.walrus_defs else consts
        sid = ins.scope_id or id(self.fn.node)
        subj_key = id(ins.subject)
        writes, prev_w = self._begin_walrus_scope()
        try:
            if subj_key in self._match_subject_cache:
                subj, subj_c = self._match_subject_cache[subj_key]
            else:
                subj, subj_c = self.eval_expr(ins.subject, env, sizes, consts, sid)
                self._match_subject_cache[subj_key] = (subj, subj_c)

            if not subj_c:
                self._mark_enclosing_whiles_nonconst()

            captures: dict[str, Any] = {}
            matched = self._match_pattern(ins.pattern, subj, captures, env, sizes, consts, sid)
            if matched and ins.guard is not None:
                guard_env = dict(env)
                guard_env.update(captures)
                guard_sizes = self._sync_sizes(env, sizes)
                guard_consts = dict(consts)
                for cname in captures:
                    guard_sizes[cname] = self._effective_size(captures[cname], None)
                    guard_consts[cname] = subj_c and _is_const_value(captures[cname])
                gval, gc = self.eval_expr(ins.guard, guard_env, guard_sizes, guard_consts, sid)
                if not gc:
                    self._mark_enclosing_whiles_nonconst()
                matched = bool(gval)
        finally:
            self._expr_walrus_writes = prev_w

        if matched:
            self._match_subject_cache.pop(subj_key, None)
            var_by_name = {sv.name: sv for sv in ins.bound_vars}
            for cname, cval in captures.items():
                sv = var_by_name.get(cname)
                if sv is not None:
                    self._bind_ssa(sv, cval, None, subj_c)
                else:
                    self._bind_name_only(cname, cval, None, subj_c)
            self._commit_walrus_defs(
                ins.walrus_defs,
                writes,
                pre_env,
                pre_sizes,
                pre_consts,
                skip_unwritten=frozenset(captures),
            )
            return ("jump", ins.true_bb)
        self._commit_walrus_defs(ins.walrus_defs, writes, pre_env, pre_sizes, pre_consts)
        if ins.false_bb == ins.true_bb:
            self._match_subject_cache.pop(subj_key, None)
        return ("jump", ins.false_bb)

    def _match_pattern(
        self,
        pat: ast.pattern,
        subj: Any,
        captures: dict[str, Any],
        env: Mapping[str, Any],
        sizes: Mapping[str, BigO | None],
        consts: Mapping[str, bool],
        sid: int,
    ) -> bool:
        self._step()
        if isinstance(pat, ast.MatchAs):
            if pat.pattern is not None:
                sub_caps: dict[str, Any] = {}
                if not self._match_pattern(pat.pattern, subj, sub_caps, env, sizes, consts, sid):
                    return False
                captures.update(sub_caps)
            if pat.name is not None:
                captures[pat.name] = subj
            return True
        if isinstance(pat, ast.MatchSingleton):
            return subj is pat.value
        if isinstance(pat, ast.MatchValue):
            expected, _ = self.eval_expr(pat.value, env, sizes, consts, sid)
            return bool(subj == expected)
        if isinstance(pat, ast.MatchOr):
            for alt in pat.patterns:
                sub_caps = {}
                if self._match_pattern(alt, subj, sub_caps, env, sizes, consts, sid):
                    captures.update(sub_caps)
                    return True
            return False
        if isinstance(pat, ast.MatchSequence):
            if not isinstance(subj, Sequence) or isinstance(subj, (str, bytes, bytearray)):
                return False
            seq_len = len(subj)
            star_idx = next(
                (i for i, p in enumerate(pat.patterns) if isinstance(p, ast.MatchStar)),
                None,
            )
            if star_idx is None:
                if seq_len != len(pat.patterns):
                    return False
                sub_caps = {}
                for sub_p, item in zip(pat.patterns, subj):
                    if not self._match_pattern(sub_p, item, sub_caps, env, sizes, consts, sid):
                        return False
                captures.update(sub_caps)
                return True
            before = pat.patterns[:star_idx]
            star_p = pat.patterns[star_idx]
            assert isinstance(star_p, ast.MatchStar)
            after = pat.patterns[star_idx + 1 :]
            if seq_len < len(before) + len(after):
                return False
            sub_caps = {}
            for i, sub_p in enumerate(before):
                if not self._match_pattern(sub_p, subj[i], sub_caps, env, sizes, consts, sid):
                    return False
            mid_end = seq_len - len(after)
            if star_p.name is not None:
                mid_len = mid_end - star_idx
                self._check_seq_alloc(mid_len, "match star sequence capture")
                sub_caps[star_p.name] = list(subj[star_idx:mid_end])
            for j, sub_p in enumerate(after):
                if not self._match_pattern(sub_p, subj[mid_end + j], sub_caps, env, sizes, consts, sid):
                    return False
            captures.update(sub_caps)
            return True
        if isinstance(pat, ast.MatchMapping):
            if not isinstance(subj, Mapping):
                return False
            matched_keys: list[Any] = []
            sub_caps = {}
            for k_expr, v_pat in zip(pat.keys, pat.patterns):
                k_val, _ = self.eval_expr(k_expr, env, sizes, consts, sid)
                if k_val not in subj:
                    return False
                matched_keys.append(k_val)
                if not self._match_pattern(v_pat, subj[k_val], sub_caps, env, sizes, consts, sid):
                    return False
            if pat.rest is not None:
                self._check_seq_alloc(len(subj), "match mapping rest capture")
                sub_caps[pat.rest] = {k: v for k, v in subj.items() if k not in matched_keys}
            captures.update(sub_caps)
            return True
        if isinstance(pat, ast.MatchClass):
            if (
                isinstance(pat.cls, ast.Name)
                and pat.cls.id in _SAFE_BUILTIN_TYPES
                and not pat.kwd_attrs
                and len(pat.patterns) <= 1
            ):
                cls_obj = _SAFE_BUILTIN_TYPES[pat.cls.id]
                if not isinstance(subj, cls_obj):
                    return False
                if pat.patterns:
                    return self._match_pattern(pat.patterns[0], subj, captures, env, sizes, consts, sid)
                return True
            raise InterpreterUnsupportedError(
                f"Class pattern `{ast.unparse(pat)}` is not supported in safe interpreter."
            )
        raise InterpreterUnsupportedError(f"Unsupported match pattern `{type(pat).__name__}`.")

    def _pop_and_finalize_frame(self, frame: _LoopFrame, *, exited_early: bool) -> None:
        if frame in self.loop_stack:
            self.loop_stack.remove(frame)
        if self.frames_by_header.get(frame.loop_ir.header_id) is frame:
            del self.frames_by_header[frame.loop_ir.header_id]
        if isinstance(frame, _ForLoopFrame):
            if self.for_frames_by_node.get(frame.loop_ir.node_id) is frame:
                del self.for_frames_by_node[frame.loop_ir.node_id]

        if not self.track_bigo:
            return

        loop_ir = frame.loop_ir
        if isinstance(frame, _ForLoopFrame):
            if frame.iters == 0:
                return
            if not loop_ir.back_edge_preds:
                self._record_bigo(frame.body_bigo)
                return
            if exited_early and frame.iters == 1 and frame.peek_has_more():
                self._record_bigo(frame.body_bigo)
                return
            if frame.iter_bigo is None:
                raise InterpreterUnsupportedError(
                    f"Cannot prove asymptotic iteration bound for `for` loop at line {loop_ir.location.line}."
                )
            total = self._safe_mul_bigo(frame.iter_bigo, frame.body_bigo, "for loop")
            self._record_bigo(total)
            return

        # WhileLoopFrame
        if frame.iters == 0:
            self._record_bigo(frame.cond_bigo)
            return
        per_iter = frame.body_bigo.add(frame.cond_bigo)
        if not loop_ir.back_edge_preds or frame.is_closed_const:
            self._record_bigo(per_iter)
            return
        w_bigo = self._resolve_while_bound(loop_ir)
        total = self._safe_mul_bigo(w_bigo, per_iter, "while loop")
        self._record_bigo(total)

    def _resolve_while_bound(self, loop_ir: LoopIR) -> BigO:
        stmt = loop_ir.stmt
        assert isinstance(stmt, ast.While)
        key = id(stmt)
        if key not in self.while_cache:
            bound = infer_while_iters(
                self.fn,
                self.mod,
                stmt,
                self.size_map,
                self.callgraph,
                self.stubs,
                timeout_ms=self.timeout_ms,
                bmc_depth=self.bmc_depth,
                cfg=self.cfg,
                cfgs=self.cfgs,
            )
            self.while_cache[key] = bound.upper if bound is not None else None
        cached = self.while_cache[key]
        if cached is None:
            raise InterpreterUnsupportedError(
                f"Cannot prove asymptotic iteration bound for `while` loop at line {loop_ir.location.line}."
            )
        if self.param_bigo_subst is not None:
            cvars = cached.variables()
            if cvars:
                subst_map: dict[str, BigO] = {}
                for v in cvars:
                    mapped = self.param_bigo_subst.get(v)
                    if mapped is None:
                        raise InterpreterUnsupportedError(
                            f"Cannot project helper `while`-loop bound `{cached}` onto caller size variables (unmapped `{v}`)."
                        )
                    subst_map[v] = mapped
                try:
                    projected = _substitute_bigo(cached, subst_map)
                except InvalidSpecError as exc:
                    raise InterpreterUnsupportedError(
                        f"Cannot project helper `while`-loop bound `{cached}` onto caller size variables."
                    ) from exc
                if projected is None:
                    raise InterpreterUnsupportedError(
                        f"Cannot project helper `while`-loop bound `{cached}` onto caller size variables."
                    )
                return projected
        return cached

    def _unwind_loops_not_containing(self, target_bb: int, *, exited_early: bool) -> None:
        while self.loop_stack:
            top = self.loop_stack[-1]
            lir = top.loop_ir
            if target_bb == lir.header_id or target_bb in lir.body_ids:
                break
            self._pop_and_finalize_frame(top, exited_early=exited_early)

    def _unwind_all_loops(self, *, exited_early: bool) -> None:
        while self.loop_stack:
            self._pop_and_finalize_frame(self.loop_stack[-1], exited_early=exited_early)

    def _dispatch_exception(self, bb: BasicBlock, exc: BaseException) -> int | None:
        visited: set[int] = set()
        cur_targets = bb.exception_succs
        while cur_targets:
            first_bb = self.cfg.blocks.get(cur_targets[0])
            if first_bb is None or first_bb.id in visited:
                return None
            visited.add(first_bb.id)

            first_match = _find_except_match(first_bb)
            if first_match is None:
                # Exceptional finally landing block (or with-exit unwind block).
                fin_try_id = self._finally_exc_entry_to_try_id.get(first_bb.id, -1)
                self._unwind_loops_not_containing(first_bb.id, exited_early=True)
                self.pending_finally_exc.append((fin_try_id, exc))
                return first_bb.id

            # Try each handler block in declaration order.
            for hid in cur_targets:
                hbb = self.cfg.blocks.get(hid)
                if hbb is None:
                    continue
                em = _find_except_match(hbb)
                if em is None:
                    continue
                if em.is_star:
                    raise InterpreterUnsupportedError("`except*` is not supported in safe interpreter.")
                if self._exception_matches(em, exc):
                    self._unwind_loops_not_containing(hbb.id, exited_early=True)
                    self.active_exc_stack.append((em.try_id, exc))
                    self._matched_exc = exc
                    return hbb.id

            # No handler matched: run this try's exceptional finally if present, else outer handlers.
            try_ir = self.cfg.try_by_id(first_match.try_id)
            if try_ir is not None and try_ir.finally_exc_entry_id is not None:
                fin_id = try_ir.finally_exc_entry_id
                self._unwind_loops_not_containing(fin_id, exited_early=True)
                self.pending_finally_exc.append((try_ir.try_id, exc))
                return fin_id
            cur_targets = first_bb.exception_succs
        return None

    def _exception_matches(self, em: ExceptMatchInstr, exc: BaseException) -> bool:
        if em.exc_type is None:
            return True
        env, sizes, consts = self._view_for_reads(em.reads)
        pre_env = dict(env) if em.walrus_defs else env
        pre_sizes = dict(sizes) if em.walrus_defs else sizes
        pre_consts = dict(consts) if em.walrus_defs else consts
        sid = em.scope_id or id(self.fn.node)
        writes, prev_w = self._begin_walrus_scope()
        try:
            etype, _ = self.eval_expr(em.exc_type, env, sizes, consts, sid)
        finally:
            self._expr_walrus_writes = prev_w
        self._commit_walrus_defs(em.walrus_defs, writes, pre_env, pre_sizes, pre_consts)
        if isinstance(etype, type) and issubclass(etype, BaseException):
            return isinstance(exc, etype)
        if isinstance(etype, tuple) and all(
            isinstance(t, type) and issubclass(t, BaseException) for t in etype
        ):
            return isinstance(exc, etype)
        raise TypeError("catching classes that do not inherit from BaseException is not allowed")

    def _assign_unpack_target(
        self,
        tgt: UnpackTarget,
        val: Any,
        rhs_expr: ast.expr | None,
        is_const: bool,
        env: Mapping[str, Any],
        sizes: Mapping[str, BigO | None],
        consts: Mapping[str, bool],
        sid: int,
        *,
        override_size: BigO | None = None,
    ) -> None:
        if tgt.kind == "name" and tgt.var is not None:
            sz = override_size
            if sz is None and rhs_expr is not None and self.track_bigo:
                live_sizes = self._sync_sizes(env, sizes)
                sz = expr_size_bigo(
                    rhs_expr, self.size_map, var_sizes=live_sizes, mod=self.mod, scope_id=sid
                )
            self._bind_ssa(tgt.var, val, sz, is_const)
            return
        if tgt.kind == "subscript" and isinstance(tgt.target_ast, ast.Subscript):
            self._assign_subscript_ast(tgt.target_ast, val, rhs_expr, env, sizes, consts, sid)
            return
        if tgt.kind == "attr":
            raise InterpreterUnsupportedError("Attribute assignment is not supported in safe interpreter.")
        if tgt.kind == "sequence":
            seq = self._materialize_iterable(val, "unpacking assignment")
            star_idx = next((i for i, c in enumerate(tgt.children) if c.kind == "starred"), None)
            if star_idx is None:
                if len(seq) != len(tgt.children):
                    raise ValueError(
                        f"cannot unpack sequence of length {len(seq)} into {len(tgt.children)} targets"
                    )
                rhs_elts = (
                    rhs_expr.elts
                    if isinstance(rhs_expr, (ast.Tuple, ast.List)) and len(rhs_expr.elts) == len(tgt.children)
                    else None
                )
                for i, (child, item) in enumerate(zip(tgt.children, seq)):
                    sub_expr = rhs_elts[i] if rhs_elts is not None else None
                    self._assign_unpack_target(child, item, sub_expr, is_const, env, sizes, consts, sid)
                return
            before = tgt.children[:star_idx]
            star_child = tgt.children[star_idx].children[0]
            after = tgt.children[star_idx + 1 :]
            if len(seq) < len(before) + len(after):
                raise ValueError(
                    f"not enough values to unpack (expected at least {len(before) + len(after)}, got {len(seq)})"
                )
            for i, child in enumerate(before):
                self._assign_unpack_target(child, seq[i], None, is_const, env, sizes, consts, sid)
            mid_end = len(seq) - len(after)
            self._assign_unpack_target(
                star_child, list(seq[star_idx:mid_end]), None, False, env, sizes, consts, sid
            )
            for j, child in enumerate(after):
                self._assign_unpack_target(child, seq[mid_end + j], None, is_const, env, sizes, consts, sid)
            return
        raise InterpreterUnsupportedError(f"Unsupported unpack target kind `{tgt.kind}`.")

    def _assign_subscript_ast(
        self,
        tgt: ast.Subscript,
        val: Any,
        rhs_expr: ast.expr | None,
        env: Mapping[str, Any],
        sizes: Mapping[str, BigO | None],
        consts: Mapping[str, bool],
        sid: int,
    ) -> None:
        container, _ = self.eval_expr(tgt.value, env, sizes, consts, sid)
        idx = self._eval_slice_or_index(tgt.slice, env, sizes, consts, sid)
        live_sizes = self._sync_sizes(env, sizes)
        if isinstance(idx, slice):
            rep = self._materialize_iterable(val, "slice assignment")
            rsz: BigO | None = None
            if isinstance(container, (list, bytearray)):
                self._check_seq_alloc(len(container) + len(rep), "slice assignment")
                if self.track_bigo:
                    csz = self._effective_size(
                        container,
                        expr_size_bigo(
                            tgt.value, self.size_map, var_sizes=live_sizes, mod=self.mod, scope_id=sid
                        ),
                    )
                    if isinstance(val, _MUTABLE_CONTAINER_TYPES) and id(val) in self._obj_sizes:
                        rsz = self._obj_sizes[id(val)]
                    elif rhs_expr is not None:
                        rsz = iter_size_bigo(
                            rhs_expr, self.size_map, var_sizes=live_sizes, mod=self.mod, scope_id=sid
                        )
                    if len(container) > 0:
                        if csz is None:
                            raise InterpreterUnsupportedError("Cannot bound slice assignment target size.")
                        self._record_bigo(csz)
                    if len(rep) > 0:
                        if rsz is None:
                            raise InterpreterUnsupportedError("Cannot bound slice assignment RHS size.")
                        self._record_bigo(rsz)
            container[idx] = rep
            if isinstance(container, _MUTABLE_CONTAINER_TYPES):
                self._grow_obj_size(container, rsz, self_ref=(id(val) == id(container)))
        else:
            container[idx] = val
            if isinstance(container, dict):
                self._grow_obj_size(container, BigO.constant())
        root = _ast_root_name(tgt.value)
        if root is not None:
            self.name_const[root] = False
            if isinstance(container, _MUTABLE_CONTAINER_TYPES) and id(container) in self._obj_sizes:
                self.name_sizes[root] = self._obj_sizes[id(container)]
            elif isinstance(idx, slice) or isinstance(container, dict):
                self.name_sizes[root] = None

    def _exec_delete_target(
        self,
        tgt: ast.expr,
        env: Mapping[str, Any],
        sizes: Mapping[str, BigO | None],
        consts: Mapping[str, bool],
        sid: int,
    ) -> None:
        if isinstance(tgt, ast.Name):
            if tgt.id not in self.name_env:
                raise UnboundLocalError(f"cannot delete unbound local variable {tgt.id!r}")
            del self.name_env[tgt.id]
            self.name_sizes.pop(tgt.id, None)
            self.name_const.pop(tgt.id, None)
            for k in [key for key in self.ssa_env if key[0] == tgt.id]:
                del self.ssa_env[k]
            return
        if isinstance(tgt, ast.Subscript):
            container, _ = self.eval_expr(tgt.value, env, sizes, consts, sid)
            idx = self._eval_slice_or_index(tgt.slice, env, sizes, consts, sid)
            live_sizes = self._sync_sizes(env, sizes)
            if isinstance(container, (list, bytearray)):
                is_tail = isinstance(idx, int) and (idx == -1 or idx == len(container) - 1)
                if not is_tail:
                    self._step(len(container))
                    if self.track_bigo and len(container) > 0:
                        csz = self._effective_size(
                            container,
                            expr_size_bigo(
                                tgt.value, self.size_map, var_sizes=live_sizes, mod=self.mod, scope_id=sid
                            ),
                        )
                        if csz is None:
                            raise InterpreterUnsupportedError("Cannot bound linear list deletion.")
                        self._record_bigo(csz)
            del container[idx]
            self._shrink_obj_size(container)
            return
        if isinstance(tgt, (ast.Tuple, ast.List)):
            for elt in tgt.elts:
                self._exec_delete_target(elt, env, sizes, consts, sid)
            return
        raise InterpreterUnsupportedError(f"Unsupported `del` target `{type(tgt).__name__}`.")

    def _eval_slice_or_index(
        self,
        node: ast.expr,
        env: Mapping[str, Any],
        sizes: Mapping[str, BigO | None],
        consts: Mapping[str, bool],
        sid: int,
    ) -> Any:
        if isinstance(node, ast.Slice):
            lo = self.eval_expr(node.lower, env, sizes, consts, sid)[0] if node.lower is not None else None
            hi = self.eval_expr(node.upper, env, sizes, consts, sid)[0] if node.upper is not None else None
            st = self.eval_expr(node.step, env, sizes, consts, sid)[0] if node.step is not None else None
            return slice(lo, hi, st)
        return self.eval_expr(node, env, sizes, consts, sid)[0]

    def _materialize_iterable(self, val: Any, label: str) -> list[Any]:
        if isinstance(val, (list, tuple, str, bytes, bytearray, range, dict, set, frozenset)):
            self._check_seq_alloc(len(val), label)
            return list(val)
        out: list[Any] = []
        for item in val:
            self._step()
            if len(out) >= _MAX_SEQ_LEN:
                raise StepLimitExceededError(f"{label} exceeded max sequence length {_MAX_SEQ_LEN}.")
            out.append(item)
        return out

    def _is_range_expr(self, expr: ast.expr, sid: int) -> bool:
        if not isinstance(expr, ast.Call) or self.mod.scope is None:
            return False
        ref = self.mod.scope.resolve_call(expr.func, sid)
        return (not ref.is_shadowed_builtin) and ref.canonical == "builtins.range"

    def _apply_binop(
        self,
        op: ast.operator,
        a: Any,
        b: Any,
        node: ast.BinOp,
        sizes: Mapping[str, BigO | None],
        sid: int,
    ) -> Any:
        if isinstance(op, ast.LShift):
            if isinstance(a, int) and isinstance(b, int):
                if b < 0:
                    raise ValueError("negative shift count")
                if a != 0 and (b > _MAX_SHIFT or _count_int_bits(a) + b > _MAX_INT_BITS):
                    raise StepLimitExceededError("Bit shift result exceeds safe bit-length limit.")
            return a << b

        if isinstance(op, ast.RShift):
            if isinstance(a, int) and isinstance(b, int) and b < 0:
                raise ValueError("negative shift count")
            return a >> b

        if isinstance(op, ast.Pow):
            return self._safe_pow(a, b, None, node.right)

        if isinstance(op, ast.Mult):
            if isinstance(a, (str, bytes, bytearray, list, tuple)) and isinstance(b, int):
                return self._safe_seq_repeat(a, b, node.left, node.right, sizes, sid)
            if isinstance(b, (str, bytes, bytearray, list, tuple)) and isinstance(a, int):
                return self._safe_seq_repeat(b, a, node.right, node.left, sizes, sid)
            if isinstance(a, int) and isinstance(b, int) and not isinstance(a, bool) and not isinstance(b, bool):
                if a != 0 and b != 0 and _count_int_bits(a) + _count_int_bits(b) > _MAX_INT_BITS:
                    raise StepLimitExceededError("Integer multiplication exceeds safe bit-length limit.")
            return a * b

        if isinstance(op, ast.Add):
            if (isinstance(a, (str, bytes, bytearray, list, tuple)) and type(a) is type(b)) or (
                isinstance(a, (bytes, bytearray)) and isinstance(b, (bytes, bytearray))
            ):
                total_len = len(a) + len(b)
                self._check_seq_alloc(total_len, "sequence concatenation")
                if self.track_bigo and total_len > 0:
                    lsz = expr_size_bigo(node.left, self.size_map, var_sizes=sizes, mod=self.mod, scope_id=sid)
                    rsz = expr_size_bigo(node.right, self.size_map, var_sizes=sizes, mod=self.mod, scope_id=sid)
                    if lsz is None or rsz is None:
                        raise InterpreterUnsupportedError("Cannot bound sequence concatenation complexity.")
                    self._record_bigo(lsz.add(rsz))
                return a + b
            if isinstance(a, int) and isinstance(b, int):
                if max(_count_int_bits(a), _count_int_bits(b)) + 1 > _MAX_INT_BITS:
                    raise StepLimitExceededError("Integer addition exceeds safe bit-length limit.")
            return a + b

        if isinstance(op, ast.Sub):
            if isinstance(a, (set, frozenset)) and isinstance(b, (set, frozenset)):
                self._charge_set_dict_op(a, b, node.left, node.right, sizes, sid)
                return a - b
            if isinstance(a, int) and isinstance(b, int):
                if max(_count_int_bits(a), _count_int_bits(b)) + 1 > _MAX_INT_BITS:
                    raise StepLimitExceededError("Integer subtraction exceeds safe bit-length limit.")
            return a - b

        if isinstance(op, ast.Div):
            return a / b
        if isinstance(op, ast.FloorDiv):
            return a // b
        if isinstance(op, ast.Mod):
            if isinstance(a, (str, bytes)):
                raise InterpreterUnsupportedError("Printf-style string formatting is not supported.")
            return a % b
        if isinstance(op, ast.BitAnd):
            if isinstance(a, (set, frozenset)) and isinstance(b, (set, frozenset)):
                self._charge_set_dict_op(a, b, node.left, node.right, sizes, sid)
            return a & b
        if isinstance(op, ast.BitOr):
            if isinstance(a, (set, frozenset, dict)) and isinstance(b, (set, frozenset, dict)):
                self._charge_set_dict_op(a, b, node.left, node.right, sizes, sid)
            return a | b
        if isinstance(op, ast.BitXor):
            if isinstance(a, (set, frozenset)) and isinstance(b, (set, frozenset)):
                self._charge_set_dict_op(a, b, node.left, node.right, sizes, sid)
            return a ^ b
        raise InterpreterUnsupportedError(f"Unsupported binary operator `{type(op).__name__}`.")

    def _apply_inplace_binop(
        self,
        op: ast.operator,
        a: Any,
        b: Any,
        a_sz: BigO | None,
        b_sz: BigO | None,
        lhs_node: ast.expr,
        rhs_node: ast.expr,
        env: Mapping[str, Any],
        sizes: Mapping[str, BigO | None],
        sid: int,
    ) -> tuple[Any, BigO | None]:
        live_sizes = self._sync_sizes(env, sizes)
        eff_a_sz = self._effective_size(a, a_sz)
        eff_b_sz = self._effective_size(b, b_sz)
        # Mutable in-place container operations preserve aliasing semantics.
        if isinstance(op, ast.Add) and isinstance(a, (list, bytearray)):
            if isinstance(a, bytearray):
                if not isinstance(b, (bytes, bytearray)):
                    if isinstance(b, memoryview):
                        raise InterpreterUnsupportedError(
                            "In-place bytearray extension with memoryview is not supported."
                        )
                    a += b
                    return (a, self._effective_size(a, None))
                self._check_seq_alloc(len(b), "in-place sequence extension")
                items: Any = b
            else:
                items = self._materialize_iterable(b, "in-place sequence extension")
            if len(a) + len(items) > _MAX_SEQ_LEN:
                raise StepLimitExceededError("In-place sequence extension exceeds max length.")
            rsz: BigO | None = None
            if self.track_bigo:
                if isinstance(b, _MUTABLE_CONTAINER_TYPES) and id(b) in self._obj_sizes:
                    rsz = self._obj_sizes[id(b)]
                else:
                    rsz = iter_size_bigo(
                        rhs_node, self.size_map, var_sizes=live_sizes, mod=self.mod, scope_id=sid
                    )
                if items:
                    if rsz is None:
                        raise InterpreterUnsupportedError("Cannot bound in-place sequence extension.")
                    self._record_bigo(rsz)
            a += items
            self._grow_obj_size(a, rsz, self_ref=(id(b) == id(a)))
            return (a, self._effective_size(a, None))

        if isinstance(op, ast.Mult) and isinstance(a, (list, bytearray)) and isinstance(b, int):
            prod: BigO | None = None
            if b > 0 and len(a) > 0:
                est = len(a) * b
                self._check_seq_alloc(est, "in-place sequence repetition")
                if self.track_bigo:
                    if eff_a_sz is None or eff_b_sz is None:
                        raise InterpreterUnsupportedError("Cannot bound in-place sequence repetition.")
                    prod = self._safe_mul_bigo(eff_a_sz, eff_b_sz, "in-place repeat")
                    self._record_bigo(prod)
            a *= b
            if not self.track_bigo or self._in_unbounded_or_while_loop():
                self._set_obj_size(a, None)
            elif len(a) == 0:
                self._set_obj_size(a, BigO.constant())
            elif prod is not None:
                self._set_obj_size(a, prod)
            elif eff_a_sz is not None and eff_b_sz is not None:
                self._set_obj_size(a, self._safe_mul_bigo(eff_a_sz, eff_b_sz, "in-place repeat"))
            else:
                self._set_obj_size(a, None)
            return (a, self._effective_size(a, None))

        if isinstance(op, (ast.BitOr, ast.BitAnd, ast.Sub, ast.BitXor)) and isinstance(a, set):
            if isinstance(b, (set, frozenset)):
                self._check_seq_alloc(len(a) + len(b), "in-place set operation")
                if self.track_bigo and (len(a) > 0 or len(b) > 0):
                    if eff_a_sz is None or eff_b_sz is None:
                        raise InterpreterUnsupportedError("Cannot bound in-place set operation.")
                    self._record_bigo(eff_a_sz.add(eff_b_sz))
            fn_op = _INPLACE_OPS[type(op)]
            res = fn_op(a, b)
            if isinstance(op, (ast.BitOr, ast.BitXor)):
                self._grow_obj_size(res, eff_b_sz, self_ref=(id(b) == id(res)))
            else:
                self._shrink_obj_size(res)
            return (res, self._effective_size(res, None))

        if isinstance(op, ast.BitOr) and isinstance(a, dict):
            items_len = len(b) if isinstance(b, Mapping) else None
            if items_len is not None:
                if len(a) + items_len > _MAX_SEQ_LEN:
                    raise StepLimitExceededError("In-place dict merge exceeds max length.")
                self._step(items_len)
                if self.track_bigo and items_len > 0:
                    if eff_b_sz is None:
                        raise InterpreterUnsupportedError("Cannot bound in-place dict merge.")
                    self._record_bigo(eff_b_sz)
            a |= b
            self._grow_obj_size(a, eff_b_sz, self_ref=(id(b) == id(a)))
            return (a, self._effective_size(a, None))

        synth = ast.BinOp(left=lhs_node, op=op, right=rhs_node)
        res = self._apply_binop(op, a, b, synth, live_sizes, sid)
        new_sz = (
            expr_size_bigo(synth, self.size_map, var_sizes=live_sizes, mod=self.mod, scope_id=sid)
            if self.track_bigo
            else None
        )
        return (res, new_sz)

    def _safe_seq_repeat(
        self,
        seq: Any,
        count: int,
        seq_node: ast.expr,
        cnt_node: ast.expr,
        sizes: Mapping[str, BigO | None],
        sid: int,
    ) -> Any:
        if count <= 0 or len(seq) == 0:
            return seq * count
        est = len(seq) * count
        self._check_seq_alloc(est, "sequence repetition")
        if self.track_bigo:
            ssz = expr_size_bigo(seq_node, self.size_map, var_sizes=sizes, mod=self.mod, scope_id=sid)
            csz = expr_size_bigo(cnt_node, self.size_map, var_sizes=sizes, mod=self.mod, scope_id=sid)
            if ssz is None or csz is None:
                raise InterpreterUnsupportedError("Cannot bound sequence repetition complexity.")
            self._record_bigo(self._safe_mul_bigo(ssz, csz, "sequence repetition"))
        return seq * count

    def _charge_set_dict_op(
        self,
        a: Any,
        b: Any,
        left_node: ast.expr,
        right_node: ast.expr,
        sizes: Mapping[str, BigO | None],
        sid: int,
    ) -> None:
        total = len(a) + len(b)
        self._check_seq_alloc(total, "set/dict binary operation")
        if self.track_bigo and total > 0:
            lsz = expr_size_bigo(left_node, self.size_map, var_sizes=sizes, mod=self.mod, scope_id=sid)
            rsz = expr_size_bigo(right_node, self.size_map, var_sizes=sizes, mod=self.mod, scope_id=sid)
            if lsz is None or rsz is None:
                raise InterpreterUnsupportedError("Cannot bound set/dict operation complexity.")
            self._record_bigo(lsz.add(rsz))

    def _safe_pow(
        self,
        base: Any,
        exp: Any,
        mod_val: Any,
        exp_node: ast.expr | None,
    ) -> Any:
        if mod_val is not None:
            if isinstance(base, int) and isinstance(exp, int) and isinstance(mod_val, int):
                _check_bigint_limit(base, "pow base")
                _check_bigint_limit(exp, "pow exponent")
                _check_bigint_limit(mod_val, "pow modulus")
                self._step(max(1, abs(exp).bit_length()))
            if self.track_bigo and (exp_node is None or eval_numeric_literal(exp_node) is None):
                raise InterpreterUnsupportedError("Cannot bound modular `pow` with non-constant exponent.")
            return pow(base, exp, mod_val)

        if isinstance(base, int) and isinstance(exp, int):
            if exp > 0:
                if base in (-1, 0, 1):
                    _check_bigint_limit(exp, "pow exponent")
                else:
                    if exp > _MAX_POW_EXP:
                        raise StepLimitExceededError(f"Exponent {exp} exceeds safe limit {_MAX_POW_EXP}.")
                    if base.bit_length() * exp > _MAX_INT_BITS:
                        raise StepLimitExceededError("Power result exceeds safe bit-length limit.")
                    self._step(max(1, exp.bit_length()))
            elif exp < 0:
                if base not in (-1, 0, 1) and abs(exp) > 1074:
                    return 0.0
        elif isinstance(base, (int, float)) and isinstance(exp, (int, float)):
            if base != 0 and math.isfinite(base) and math.isfinite(exp):
                if abs(base) > 1.0 and exp > 0.0 and exp * math.log2(abs(base)) > 1024.0:
                    raise OverflowError("float power result too large")
        if self.track_bigo and (exp_node is None or eval_numeric_literal(exp_node) is None):
            raise InterpreterUnsupportedError("Cannot bound exponentiation with non-constant exponent.")
        return base**exp

    def _resolve_immutable_constant(self, name: str, sid: int) -> tuple[Any] | None:
        if (
            self.mod.tree is None
            or self.mod.scope is None
            or name not in self.mod.scope.immutable_constants
        ):
            return None
        if sid in self.mod.scope.scopes and self.mod.scope.resolve_name(name, sid).kind != "global":
            return None
        for stmt in self.mod.tree.body:
            if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
                tgt = stmt.targets[0]
                if isinstance(tgt, ast.Name) and tgt.id == name:
                    return _eval_immutable_const_literal(stmt.value)
            elif (
                isinstance(stmt, ast.AnnAssign)
                and isinstance(stmt.target, ast.Name)
                and stmt.target.id == name
                and stmt.value is not None
            ):
                return _eval_immutable_const_literal(stmt.value)
        return None

    def eval_expr(
        self,
        node: ast.AST,
        env: Mapping[str, Any],
        sizes: Mapping[str, BigO | None],
        consts: Mapping[str, bool],
        sid: int,
    ) -> tuple[Any, bool]:
        """Evaluate ``node`` returning ``(concrete_value, is_input_independent_const)``."""
        self._step()
        if isinstance(node, ast.Constant):
            return (node.value, _is_const_value(node.value))

        if isinstance(node, ast.Name):
            if node.id in env:
                val = env[node.id]
                return (val, consts.get(node.id, False) and _is_const_value(val))
            const_hit = self._resolve_immutable_constant(node.id, sid)
            if const_hit is not None:
                val = const_hit[0]
                return (copy.deepcopy(val), _is_const_value(val))
            if node.id in _SAFE_EXCEPTION_CLASSES:
                return (_SAFE_EXCEPTION_CLASSES[node.id], False)
            if node.id in _SAFE_BUILTIN_TYPES:
                return (_SAFE_BUILTIN_TYPES[node.id], False)
            raise InterpreterUnsupportedError(f"Unbound name `{node.id}`.")

        if isinstance(node, ast.NamedExpr):
            val, is_c = self.eval_expr(node.value, env, sizes, consts, sid)
            live_sizes = self._sync_sizes(env, sizes)
            sz = (
                expr_size_bigo(
                    node.value, self.size_map, var_sizes=live_sizes, mod=self.mod, scope_id=sid
                )
                if self.track_bigo
                else None
            )
            self._track_obj_initial_size(val, sz)
            eff_sz = self._effective_size(val, sz)
            eff_c = is_c and _is_const_value(val) and not self._in_nonconst_loop()
            self._bind_name_only(node.target.id, val, eff_sz, is_c)
            if self._expr_walrus_writes is not None:
                self._expr_walrus_writes[node.target.id] = (val, eff_sz, eff_c)
            if isinstance(env, dict):
                env[node.target.id] = val
            if isinstance(sizes, dict):
                sizes[node.target.id] = eff_sz
            if isinstance(consts, dict):
                consts[node.target.id] = eff_c
            return (val, eff_c)

        if isinstance(node, ast.UnaryOp):
            v, vc = self.eval_expr(node.operand, env, sizes, consts, sid)
            if isinstance(node.op, ast.Not):
                return (not v, vc)
            if isinstance(node.op, ast.USub):
                return (-v, vc)
            if isinstance(node.op, ast.UAdd):
                return (+v, vc)
            if isinstance(node.op, ast.Invert):
                return (~v, vc)
            raise InterpreterUnsupportedError(f"Unsupported unary operator `{type(node.op).__name__}`.")

        if isinstance(node, ast.BinOp):
            lv, lc = self.eval_expr(node.left, env, sizes, consts, sid)
            rv, rc = self.eval_expr(node.right, env, sizes, consts, sid)
            live_sizes = self._sync_sizes(env, sizes)
            res = self._apply_binop(node.op, lv, rv, node, live_sizes, sid)
            return (res, lc and rc and _is_const_value(res))

        if isinstance(node, ast.BoolOp):
            all_c = True
            if isinstance(node.op, ast.And):
                res: Any = True
                for vnode in node.values:
                    res, vc = self.eval_expr(vnode, env, sizes, consts, sid)
                    all_c = all_c and vc
                    if not res:
                        return (res, all_c and _is_const_value(res))
                return (res, all_c and _is_const_value(res))
            res = False
            for vnode in node.values:
                res, vc = self.eval_expr(vnode, env, sizes, consts, sid)
                all_c = all_c and vc
                if res:
                    return (res, all_c and _is_const_value(res))
            return (res, all_c and _is_const_value(res))

        if isinstance(node, ast.IfExp):
            tv, tc = self.eval_expr(node.test, env, sizes, consts, sid)
            if bool(tv):
                bv, bc = self.eval_expr(node.body, env, sizes, consts, sid)
                return (bv, tc and bc and _is_const_value(bv))
            ov, oc = self.eval_expr(node.orelse, env, sizes, consts, sid)
            return (ov, tc and oc and _is_const_value(ov))

        if isinstance(node, ast.Compare):
            left, all_c = self.eval_expr(node.left, env, sizes, consts, sid)
            left_node: ast.expr = node.left
            for op, comp in zip(node.ops, node.comparators):
                right, rc = self.eval_expr(comp, env, sizes, consts, sid)
                all_c = all_c and rc
                if isinstance(op, (ast.In, ast.NotIn)) and isinstance(
                    right, (list, tuple, str, bytes, bytearray)
                ):
                    if isinstance(right, (str, bytes, bytearray)) and isinstance(
                        left, (str, bytes, bytearray)
                    ):
                        self._step(len(right) * max(1, min(len(left), _MAX_SEQ_LEN)))
                    else:
                        self._step(len(right))
                    if self.track_bigo and len(right) > 0:
                        live_sizes = self._sync_sizes(env, sizes)
                        rsz = self._effective_size(
                            right,
                            expr_size_bigo(
                                comp, self.size_map, var_sizes=live_sizes, mod=self.mod, scope_id=sid
                            ),
                        )
                        if rsz is None:
                            raise InterpreterUnsupportedError("Cannot bound linear membership test.")
                        if isinstance(right, (str, bytes, bytearray)) and isinstance(
                            left, (str, bytes, bytearray)
                        ) and len(left) > 0:
                            lsz = self._effective_size(
                                left,
                                expr_size_bigo(
                                    left_node,
                                    self.size_map,
                                    var_sizes=live_sizes,
                                    mod=self.mod,
                                    scope_id=sid,
                                ),
                            )
                            if lsz is None:
                                raise InterpreterUnsupportedError("Cannot bound substring membership test.")
                            self._record_bigo(self._safe_mul_bigo(lsz, rsz, "substring membership"))
                        elif isinstance(right, (list, tuple)):
                            l_eq = _flat_eq_cost_len(left)
                            if l_eq == 0 or all(_flat_eq_cost_len(e) == 0 for e in right):
                                self._record_bigo(rsz)
                            elif l_eq is not None:
                                self._step(len(right) * max(0, l_eq - 1))
                                lsz = self._effective_size(
                                    left,
                                    expr_size_bigo(
                                        left_node,
                                        self.size_map,
                                        var_sizes=live_sizes,
                                        mod=self.mod,
                                        scope_id=sid,
                                    ),
                                )
                                if lsz is None:
                                    raise InterpreterUnsupportedError(
                                        "Cannot bound sequence membership element comparison complexity."
                                    )
                                self._record_bigo(self._safe_mul_bigo(lsz, rsz, "sequence membership"))
                            else:
                                raise InterpreterUnsupportedError(
                                    "Cannot bound nested sequence membership element comparison complexity."
                                )
                        else:
                            self._record_bigo(rsz)
                elif isinstance(op, (ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE)) and isinstance(
                    left, (list, tuple, str, bytes, bytearray, dict, set, frozenset)
                ) and isinstance(
                    right, (list, tuple, str, bytes, bytearray, dict, set, frozenset)
                ):
                    cmp_len = min(len(left), len(right))
                    self._step(cmp_len)
                    if self.track_bigo and cmp_len > 0:
                        live_sizes = self._sync_sizes(env, sizes)
                        lsz = self._effective_size(
                            left,
                            expr_size_bigo(
                                left_node, self.size_map, var_sizes=live_sizes, mod=self.mod, scope_id=sid
                            ),
                        )
                        rsz = self._effective_size(
                            right,
                            expr_size_bigo(
                                comp, self.size_map, var_sizes=live_sizes, mod=self.mod, scope_id=sid
                            ),
                        )
                        if lsz == BigO.constant() or rsz == BigO.constant():
                            pass
                        elif lsz is None or rsz is None:
                            raise InterpreterUnsupportedError("Cannot bound structural container comparison.")
                        elif lsz <= rsz:
                            self._record_bigo(lsz)
                        elif rsz <= lsz:
                            self._record_bigo(rsz)
                        else:
                            self._record_bigo(lsz.add(rsz))
                if not _apply_cmp(op, left, right):
                    return (False, all_c)
                left = right
                left_node = comp
            return (True, all_c)

        if isinstance(node, ast.List):
            return (self._eval_seq_elts(node.elts, env, sizes, consts, sid), False)

        if isinstance(node, ast.Tuple):
            items: list[Any] = []
            all_c = True
            for elt in node.elts:
                if isinstance(elt, ast.Starred):
                    all_c = False
                    items.extend(self._eval_starred_elt(elt.value, env, sizes, consts, sid))
                else:
                    ev, ec = self.eval_expr(elt, env, sizes, consts, sid)
                    all_c = all_c and ec
                    items.append(ev)
            tup = tuple(items)
            return (tup, all_c and _is_const_value(tup))

        if isinstance(node, ast.Set):
            return (set(self._eval_seq_elts(node.elts, env, sizes, consts, sid)), False)

        if isinstance(node, ast.Dict):
            out: dict[Any, Any] = {}
            for k_node, v_node in zip(node.keys, node.values):
                if k_node is None:
                    mapping_val, _ = self.eval_expr(v_node, env, sizes, consts, sid)
                    if not isinstance(mapping_val, Mapping):
                        raise TypeError(f"'{type(mapping_val).__name__}' object is not a mapping")
                    self._check_seq_alloc(len(mapping_val), "dict unpacking")
                    if len(out) + len(mapping_val) > _MAX_SEQ_LEN:
                        raise StepLimitExceededError("Dict literal exceeds safe max length.")
                    if self.track_bigo and len(mapping_val) > 0:
                        live_sizes = self._sync_sizes(env, sizes)
                        msz = self._effective_size(
                            mapping_val,
                            expr_size_bigo(
                                v_node, self.size_map, var_sizes=live_sizes, mod=self.mod, scope_id=sid
                            ),
                        )
                        if msz is None:
                            raise InterpreterUnsupportedError("Cannot bound dict unpacking complexity.")
                        self._record_bigo(msz)
                    out.update(mapping_val)
                else:
                    kv, _ = self.eval_expr(k_node, env, sizes, consts, sid)
                    vv, _ = self.eval_expr(v_node, env, sizes, consts, sid)
                    out[kv] = vv
            return (out, False)

        if isinstance(node, ast.Subscript):
            obj, oc = self.eval_expr(node.value, env, sizes, consts, sid)
            if isinstance(node.slice, ast.Slice):
                lo, lc = (
                    self.eval_expr(node.slice.lower, env, sizes, consts, sid)
                    if node.slice.lower is not None
                    else (None, True)
                )
                hi, hc = (
                    self.eval_expr(node.slice.upper, env, sizes, consts, sid)
                    if node.slice.upper is not None
                    else (None, True)
                )
                st, sc = (
                    self.eval_expr(node.slice.step, env, sizes, consts, sid)
                    if node.slice.step is not None
                    else (None, True)
                )
                slc = slice(lo, hi, st)
                if isinstance(obj, (list, tuple, str, bytes, bytearray, range)):
                    start, stop, step = slc.indices(len(obj))
                    sliced_len = len(range(start, stop, step))
                    if not isinstance(obj, range):
                        self._check_seq_alloc(sliced_len, "slice copy")
                        if self.track_bigo and sliced_len > 0 and not _is_const_bounded_slice(node.slice):
                            live_sizes = self._sync_sizes(env, sizes)
                            osz = self._effective_size(
                                obj,
                                expr_size_bigo(
                                    node.value,
                                    self.size_map,
                                    var_sizes=live_sizes,
                                    mod=self.mod,
                                    scope_id=sid,
                                ),
                            )
                            if osz is None:
                                raise InterpreterUnsupportedError(
                                    f"Cannot bound slice `{ast.unparse(node)}` complexity."
                                )
                            self._record_bigo(osz)
                sliced = obj[slc]
                return (sliced, oc and lc and hc and sc and _is_const_value(sliced))
            idx, ic = self.eval_expr(node.slice, env, sizes, consts, sid)
            item = obj[idx]
            return (item, oc and ic and _is_const_value(item))

        if isinstance(node, ast.ListComp):
            vals = self._eval_eager_comp(node, env, sizes, consts, sid)
            return (vals, False)

        if isinstance(node, ast.SetComp):
            vals = self._eval_eager_comp(node, env, sizes, consts, sid)
            return (set(vals), False)

        if isinstance(node, ast.DictComp):
            pairs = self._eval_dict_comp(node, env, sizes, consts, sid)
            return (dict(pairs), False)

        if isinstance(node, ast.GeneratorExp):
            return (
                _LazyGenExp(self, node, dict(env), dict(sizes), dict(consts), sid),
                False,
            )

        if isinstance(node, ast.JoinedStr):
            parts: list[str] = []
            total = 0
            all_c = True
            for val_node in node.values:
                if isinstance(val_node, ast.Constant) and isinstance(val_node.value, str):
                    s = val_node.value
                    sc = True
                elif isinstance(val_node, ast.FormattedValue):
                    if val_node.format_spec is not None:
                        raise InterpreterUnsupportedError(
                            "Formatted f-string specs are not supported in safe interpreter."
                        )
                    fv, sc = self.eval_expr(val_node.value, env, sizes, consts, sid)
                    if val_node.conversion == 114:
                        s = self._safe_str_or_repr(fv, is_repr=True)
                    elif val_node.conversion == 97:
                        s = self._safe_str_or_repr(fv, is_ascii=True)
                    else:
                        s = self._safe_str_or_repr(fv)
                else:
                    raise InterpreterUnsupportedError(
                        f"Unsupported f-string node `{type(val_node).__name__}`."
                    )
                total += len(s)
                if total > _MAX_SEQ_LEN or total > self.max_steps - self.ticks:
                    raise StepLimitExceededError("f-string result exceeds safe step/memory budget.")
                all_c = all_c and sc
                parts.append(s)
            self._step(total)
            return ("".join(parts), all_c)

        if isinstance(node, ast.Call):
            return self._eval_call(node, env, sizes, consts, sid)

        if isinstance(node, ast.Attribute):
            raise InterpreterUnsupportedError(
                f"Attribute access `{ast.unparse(node)}` is not supported in safe interpreter."
            )

        raise InterpreterUnsupportedError(f"Unsupported expression `{type(node).__name__}`.")

    def _eval_starred_elt(
        self,
        expr: ast.expr,
        env: Mapping[str, Any],
        sizes: Mapping[str, BigO | None],
        consts: Mapping[str, bool],
        sid: int,
    ) -> list[Any]:
        val, _ = self.eval_expr(expr, env, sizes, consts, sid)
        items = self._materialize_iterable(val, "starred unpacking")
        if self.track_bigo and items:
            if isinstance(val, _MUTABLE_CONTAINER_TYPES) and id(val) in self._obj_sizes:
                isz = self._obj_sizes[id(val)]
            else:
                live_sizes = self._sync_sizes(env, sizes)
                isz = iter_size_bigo(expr, self.size_map, var_sizes=live_sizes, mod=self.mod, scope_id=sid)
            if isz is None:
                raise InterpreterUnsupportedError("Cannot bound starred unpacking complexity.")
            self._record_bigo(isz)
        return items

    def _eval_seq_elts(
        self,
        elts: Sequence[ast.expr],
        env: Mapping[str, Any],
        sizes: Mapping[str, BigO | None],
        consts: Mapping[str, bool],
        sid: int,
    ) -> list[Any]:
        out: list[Any] = []
        for elt in elts:
            if isinstance(elt, ast.Starred):
                out.extend(self._eval_starred_elt(elt.value, env, sizes, consts, sid))
            else:
                ev, _ = self.eval_expr(elt, env, sizes, consts, sid)
                out.append(ev)
        if len(out) > _MAX_SEQ_LEN:
            raise StepLimitExceededError("Sequence literal exceeds safe max length.")
        return out

    def _eval_eager_comp(
        self,
        node: ast.ListComp | ast.SetComp,
        env: Mapping[str, Any],
        sizes: Mapping[str, BigO | None],
        consts: Mapping[str, bool],
        sid: int,
    ) -> list[Any]:
        child_sid = self._child_scope_id(node, sid)
        out: list[Any] = []
        comp_env = dict(env)
        comp_sizes = dict(sizes)
        comp_consts = dict(consts)
        for item in self._iter_comp_lazy(
            elt=node.elt,
            gens=node.generators,
            idx=0,
            env=comp_env,
            sizes=comp_sizes,
            consts=comp_consts,
            outer_sid=sid,
            child_sid=child_sid,
            mult=BigO.constant(),
        ):
            if len(out) >= _MAX_SEQ_LEN:
                raise StepLimitExceededError("Comprehension output exceeds safe max length.")
            out.append(item)
        if self._expr_walrus_writes:
            for wname, (wval, wsz, wc) in self._expr_walrus_writes.items():
                if isinstance(env, dict):
                    env[wname] = wval
                if isinstance(sizes, dict):
                    sizes[wname] = wsz
                if isinstance(consts, dict):
                    consts[wname] = wc
        return out

    def _eval_dict_comp(
        self,
        node: ast.DictComp,
        env: Mapping[str, Any],
        sizes: Mapping[str, BigO | None],
        consts: Mapping[str, bool],
        sid: int,
    ) -> list[tuple[Any, Any]]:
        child_sid = self._child_scope_id(node, sid)
        out: list[tuple[Any, Any]] = []
        comp_env = dict(env)
        comp_sizes = dict(sizes)
        comp_consts = dict(consts)
        for pair in self._iter_comp_lazy(
            elt=(node.key, node.value),
            gens=node.generators,
            idx=0,
            env=comp_env,
            sizes=comp_sizes,
            consts=comp_consts,
            outer_sid=sid,
            child_sid=child_sid,
            mult=BigO.constant(),
        ):
            if len(out) >= _MAX_SEQ_LEN:
                raise StepLimitExceededError("Dict comprehension output exceeds safe max length.")
            out.append(pair)
        if self._expr_walrus_writes:
            for wname, (wval, wsz, wc) in self._expr_walrus_writes.items():
                if isinstance(env, dict):
                    env[wname] = wval
                if isinstance(sizes, dict):
                    sizes[wname] = wsz
                if isinstance(consts, dict):
                    consts[wname] = wc
        return out

    def _iter_comp_lazy(
        self,
        *,
        elt: ast.expr | tuple[ast.expr, ast.expr],
        gens: Sequence[ast.comprehension],
        idx: int,
        env: dict[str, Any],
        sizes: dict[str, BigO | None],
        consts: dict[str, bool],
        outer_sid: int,
        child_sid: int,
        mult: BigO,
    ) -> Iterator[Any]:
        if idx >= len(gens):
            saved_top = self.loop_stack[-1].body_bigo if self.loop_stack else self.max_bigo
            if self.loop_stack:
                self.loop_stack[-1].body_bigo = BigO.constant()
            else:
                self.max_bigo = BigO.constant()
            if isinstance(elt, tuple):
                kv, _ = self.eval_expr(elt[0], env, sizes, consts, child_sid)
                vv, _ = self.eval_expr(elt[1], env, sizes, consts, child_sid)
                result: Any = (kv, vv)
            else:
                result, _ = self.eval_expr(elt, env, sizes, consts, child_sid)
            elt_cost = self.loop_stack[-1].body_bigo if self.loop_stack else self.max_bigo
            if self.loop_stack:
                self.loop_stack[-1].body_bigo = saved_top
            else:
                self.max_bigo = saved_top
            self._record_bigo(self._safe_mul_bigo(mult, elt_cost, "comprehension element"))
            yield result
            return

        gen = gens[idx]
        if gen.is_async:
            raise InterpreterUnsupportedError("Async comprehensions are not supported.")
        eval_sid = outer_sid if idx == 0 else child_sid
        it_val, it_c = self.eval_expr(gen.iter, env, sizes, consts, eval_sid)
        if not it_c:
            self._mark_enclosing_whiles_nonconst()
        if not self.track_bigo:
            gsz: BigO | None = BigO.constant()
        elif isinstance(it_val, _MUTABLE_CONTAINER_TYPES) and id(it_val) in self._obj_sizes:
            gsz = self._obj_sizes[id(it_val)]
        else:
            live_sizes = self._sync_sizes(env, sizes)
            gsz = iter_size_bigo(
                gen.iter, self.size_map, var_sizes=live_sizes, mod=self.mod, scope_id=eval_sid
            )
        is_range = self._is_range_expr(gen.iter, eval_sid)
        gen_target_names = {n for n, _ in collect_target_names(gen.target)}
        next_mult: BigO | None = None
        entered = False
        for item in it_val:
            self._step()
            if not entered:
                entered = True
                if self.track_bigo:
                    if gsz is None:
                        raise InterpreterUnsupportedError(
                            f"Cannot bound comprehension iterable `{ast.unparse(gen.iter)}`."
                        )
                    next_mult = self._safe_mul_bigo(mult, gsz, "comprehension")
                    self._record_bigo(next_mult)
                else:
                    next_mult = BigO.constant()
            assert next_mult is not None
            if self._expr_walrus_writes:
                for wname, (wval, wsz, wc) in self._expr_walrus_writes.items():
                    if wname not in gen_target_names:
                        env[wname] = wval
                        sizes[wname] = wsz
                        consts[wname] = wc
            sub_env = dict(env)
            sub_sizes = dict(sizes)
            sub_consts = dict(consts)
            self._bind_comp_target(gen.target, item, gsz if is_range else None, it_c, sub_env, sub_sizes, sub_consts)
            keep = True
            for cond in gen.ifs:
                cv, cc = self.eval_expr(cond, sub_env, sub_sizes, sub_consts, child_sid)
                if not cc:
                    self._mark_enclosing_whiles_nonconst()
                if not bool(cv):
                    keep = False
                    break
            if keep:
                yield from self._iter_comp_lazy(
                    elt=elt,
                    gens=gens,
                    idx=idx + 1,
                    env=sub_env,
                    sizes=sub_sizes,
                    consts=sub_consts,
                    outer_sid=outer_sid,
                    child_sid=child_sid,
                    mult=next_mult,
                )

    def _bind_comp_target(
        self,
        tgt: ast.expr,
        val: Any,
        range_sz: BigO | None,
        is_const: bool,
        env: dict[str, Any],
        sizes: dict[str, BigO | None],
        consts: dict[str, bool],
    ) -> None:
        if isinstance(tgt, ast.Name):
            env[tgt.id] = val
            sizes[tgt.id] = range_sz
            consts[tgt.id] = is_const and _is_const_value(val)
            return
        if isinstance(tgt, (ast.Tuple, ast.List)):
            seq = self._materialize_iterable(val, "comprehension target unpack")
            star_idx = next((i for i, e in enumerate(tgt.elts) if isinstance(e, ast.Starred)), None)
            if star_idx is None:
                if len(seq) != len(tgt.elts):
                    raise ValueError("comprehension target unpack mismatch")
                for se, sv in zip(tgt.elts, seq):
                    self._bind_comp_target(se, sv, None, is_const, env, sizes, consts)
                return
            before = tgt.elts[:star_idx]
            star_e = tgt.elts[star_idx]
            assert isinstance(star_e, ast.Starred)
            after = tgt.elts[star_idx + 1 :]
            if len(seq) < len(before) + len(after):
                raise ValueError("comprehension target unpack too few values")
            for i, se in enumerate(before):
                self._bind_comp_target(se, seq[i], None, is_const, env, sizes, consts)
            mid_end = len(seq) - len(after)
            self._bind_comp_target(star_e.value, list(seq[star_idx:mid_end]), None, False, env, sizes, consts)
            for j, se in enumerate(after):
                self._bind_comp_target(se, seq[mid_end + j], None, is_const, env, sizes, consts)
            return
        for name, _ in collect_target_names(tgt):
            sizes[name] = None
            consts[name] = False
        raise InterpreterUnsupportedError(
            f"Unsupported comprehension target `{type(tgt).__name__}`."
        )

    def _safe_str_or_repr(self, val: Any, *, is_repr: bool = False, is_ascii: bool = False) -> str:
        if isinstance(val, int) and not isinstance(val, bool):
            _check_bigint_limit(val, "int-to-str conversion")
            self._step(max(1, val.bit_length() // 3))
        elif isinstance(val, (str, bytes, bytearray)):
            self._check_seq_alloc(len(val), "str conversion")
        elif isinstance(val, (list, tuple, dict, set, frozenset)):
            self._estimate_container_nodes(val, limit=min(_MAX_SEQ_LEN, self.max_steps - self.ticks))
        if is_repr:
            res = repr(val)
        elif is_ascii:
            res = ascii(val)
        else:
            res = str(val)
        if len(res) > _MAX_SEQ_LEN:
            raise StepLimitExceededError("Stringified value exceeds safe max length.")
        return res

    def _estimate_container_nodes(self, root: Any, *, limit: int) -> None:
        stack = [root]
        seen: set[int] = set()
        count = 0
        while stack:
            cur = stack.pop()
            count += 1
            if count > limit:
                raise StepLimitExceededError("Container stringification exceeds step/memory budget.")
            if isinstance(cur, (list, tuple, set, frozenset)):
                cid = id(cur)
                if cid in seen:
                    continue
                seen.add(cid)
                stack.extend(cur)
            elif isinstance(cur, dict):
                cid = id(cur)
                if cid in seen:
                    continue
                seen.add(cid)
                for k, v in cur.items():
                    stack.append(k)
                    stack.append(v)
            elif isinstance(cur, int) and not isinstance(cur, bool):
                _check_bigint_limit(cur, "nested int-to-str conversion")
            elif isinstance(cur, (str, bytes, bytearray)):
                count += len(cur)
                if count > limit:
                    raise StepLimitExceededError("Container stringification exceeds step/memory budget.")
        self._step(count)

    def _eval_call_arguments(
        self,
        node: ast.Call,
        env: Mapping[str, Any],
        sizes: Mapping[str, BigO | None],
        consts: Mapping[str, bool],
        sid: int,
    ) -> tuple[list[Any], dict[str, Any], list[ast.expr | None], dict[str, ast.expr | None], bool]:
        args: list[Any] = []
        arg_nodes: list[ast.expr | None] = []
        kwargs: dict[str, Any] = {}
        kw_nodes: dict[str, ast.expr | None] = {}
        all_c = True
        for a in node.args:
            if isinstance(a, ast.Starred):
                all_c = False
                seq = self._eval_starred_elt(a.value, env, sizes, consts, sid)
                args.extend(seq)
                arg_nodes.extend([None] * len(seq))
            else:
                av, ac = self.eval_expr(a, env, sizes, consts, sid)
                all_c = all_c and ac
                args.append(av)
                arg_nodes.append(a)
        for kw in node.keywords:
            if kw.arg is None:
                all_c = False
                mval, _ = self.eval_expr(kw.value, env, sizes, consts, sid)
                if not isinstance(mval, Mapping):
                    raise TypeError(f"argument after ** must be a mapping, not {type(mval).__name__}")
                self._check_seq_alloc(len(mval), "**kwargs unpacking")
                if self.track_bigo and len(mval) > 0:
                    live_sizes = self._sync_sizes(env, sizes)
                    msz = self._effective_size(
                        mval,
                        expr_size_bigo(
                            kw.value, self.size_map, var_sizes=live_sizes, mod=self.mod, scope_id=sid
                        ),
                    )
                    if msz is None:
                        raise InterpreterUnsupportedError("Cannot bound **kwargs unpacking complexity.")
                    self._record_bigo(msz)
                for mk, mv in mval.items():
                    if not isinstance(mk, str):
                        raise TypeError("keywords must be strings")
                    if mk in kwargs:
                        raise TypeError(f"got multiple values for keyword argument {mk!r}")
                    kwargs[mk] = mv
                    kw_nodes[mk] = None
            else:
                kv, kc = self.eval_expr(kw.value, env, sizes, consts, sid)
                all_c = all_c and kc
                kwargs[kw.arg] = kv
                kw_nodes[kw.arg] = kw.value
        return (args, kwargs, arg_nodes, kw_nodes, all_c)

    def _eval_call(
        self,
        node: ast.Call,
        env: Mapping[str, Any],
        sizes: Mapping[str, BigO | None],
        consts: Mapping[str, bool],
        sid: int,
    ) -> tuple[Any, bool]:
        assert self.mod.scope is not None
        ref = self.mod.scope.resolve_call(node.func, sid)
        canon = None if ref.is_shadowed_builtin else ref.canonical

        # Reject callbacks like key=lambda ... on builtin ordering functions.
        if canon in ("builtins.sorted", "builtins.min", "builtins.max") and any(
            kw.arg == "key" for kw in node.keywords
        ):
            raise InterpreterUnsupportedError(f"`{canon}(..., key=...)` is not supported in safe interpreter.")

        # Evaluate receiver before arguments for method calls (matches Python evaluation order).
        recv: Any = _UNSET
        recv_c = False
        recv_node_override: ast.expr | None = None
        is_direct_builtin = canon is not None and canon.startswith("builtins.") and canon.count(".") == 1
        is_workspace_attr = (
            isinstance(node.func, ast.Attribute) and self._resolve_workspace_callee(ref) is not None
        )
        is_unbound_type_method = (
            isinstance(node.func, ast.Attribute)
            and not (isinstance(node.func.value, ast.Name) and node.func.value.id in env)
            and (
                is_unbound_container_call(node, self.mod, sid)
                or (
                    isinstance(node.func.value, ast.Name)
                    and node.func.value.id in _SAFE_BUILTIN_TYPES
                )
            )
        )
        if (
            isinstance(node.func, ast.Attribute)
            and canon not in _PURE_MATH
            and not is_direct_builtin
            and not is_workspace_attr
            and not is_unbound_type_method
        ):
            recv, recv_c = self.eval_expr(node.func.value, env, sizes, consts, sid)

        args, kwargs, arg_nodes, kw_nodes, args_c = self._eval_call_arguments(
            node, env, sizes, consts, sid
        )

        if is_unbound_type_method and isinstance(node.func, ast.Attribute):
            if not args:
                raise TypeError(f"descriptor '{node.func.attr}' requires a receiver argument")
            recv = args[0]
            expected_type: type[Any] | None = None
            fval = node.func.value
            if isinstance(fval, ast.Name):
                tname = fval.id
                if self.mod.scope is not None and sid in self.mod.scope.scopes:
                    tref = self.mod.scope.resolve_name(fval.id, sid)
                    if tref.canonical is not None:
                        tname = tref.canonical.removeprefix("builtins.")
                expected_type = _UNBOUND_BUILTIN_TYPE_MAP.get(tname)
            elif isinstance(fval, ast.Attribute):
                expected_type = _UNBOUND_BUILTIN_TYPE_MAP.get(fval.attr)
            if expected_type is not None and not isinstance(recv, expected_type):
                raise TypeError(
                    f"descriptor '{node.func.attr}' for '{expected_type.__name__}' objects "
                    f"doesn't apply to a '{type(recv).__name__}' object"
                )
            recv_c = False
            recv_node_override = arg_nodes[0]
            args = args[1:]
            arg_nodes = arg_nodes[1:]

        # Builtin exception constructor call: e.g. ValueError("bad")
        if (
            isinstance(node.func, ast.Name)
            and node.func.id in _SAFE_EXCEPTION_CLASSES
            and node.func.id not in env
        ):
            exc_inst = _SAFE_EXCEPTION_CLASSES[node.func.id](*args, **kwargs)
            if self.track_bigo:
                payload_sz: BigO | None = BigO.constant()
                for an in arg_nodes:
                    if an is None:
                        payload_sz = None
                        break
                    asz = expr_size_bigo(an, self.size_map, var_sizes=sizes, mod=self.mod, scope_id=sid)
                    if asz is None:
                        payload_sz = None
                        break
                    payload_sz = payload_sz.add(asz)
                self._exc_sizes[id(exc_inst)] = payload_sz
            return (exc_inst, False)

        # Intercept builtins.pow with strict bit-length/exponent caps.
        if canon == "builtins.pow":
            if kwargs:
                base = kwargs.get("base", args[0] if len(args) >= 1 else _UNSET)
                exp = kwargs.get("exp", args[1] if len(args) >= 2 else _UNSET)
                mod_v = kwargs.get("mod", args[2] if len(args) >= 3 else None)
                if base is _UNSET or exp is _UNSET:
                    raise TypeError("pow() missing required argument")
                exp_node = kw_nodes.get("exp") or (arg_nodes[1] if len(arg_nodes) >= 2 else None)
            elif len(args) == 2:
                base, exp, mod_v = args[0], args[1], None
                exp_node = arg_nodes[1]
            elif len(args) == 3:
                base, exp, mod_v = args[0], args[1], args[2]
                exp_node = arg_nodes[1]
            else:
                raise TypeError("pow() expects 2 or 3 arguments")
            res = self._safe_pow(base, exp, mod_v, exp_node)
            return (res, args_c and _is_const_value(res))

        # Pure builtins with pre-allocation step caps and symbolic BigO tracking.
        if canon is not None and canon.startswith("builtins."):
            handled, res, res_c = self._eval_builtin_call(
                canon, node, args, kwargs, arg_nodes, args_c, env, sizes, sid
            )
            if handled:
                return (res, res_c)

        # Pure math helpers.
        if canon in _PURE_MATH:
            if canon == "math.isqrt" and args and isinstance(args[0], int):
                _check_bigint_limit(args[0], "math.isqrt")
                if self.track_bigo and (arg_nodes[0] is None or eval_numeric_literal(arg_nodes[0]) is None):
                    raise InterpreterUnsupportedError("Cannot bound `math.isqrt` on symbolic integer.")
            if canon == "math.gcd":
                for a in args:
                    if isinstance(a, int):
                        _check_bigint_limit(a, "math.gcd")
                if self.track_bigo:
                    live_sizes = self._sync_sizes(env, sizes)
                    cb = infer_expr_complexity(
                        node,
                        self.fn,
                        self.mod,
                        self.size_map,
                        self.callgraph,
                        self.stubs,
                        var_sizes=live_sizes,
                        var_types=self._var_types_from_env(env),
                        scope_id=sid,
                        cfgs=self.cfgs,
                    )
                    if cb is None:
                        raise InterpreterUnsupportedError("Cannot bound `math.gcd` complexity.")
                    self._record_bigo(cb.upper)
            res = _PURE_MATH[canon](*args, **kwargs)
            return (res, args_c and _is_const_value(res))

        # Safe builtin container/string methods.
        if recv is not _UNSET and isinstance(node.func, ast.Attribute):
            mname = node.func.attr
            res, res_c = self._eval_method_call(
                recv,
                recv_c,
                mname,
                node,
                args,
                kwargs,
                arg_nodes,
                args_c,
                env,
                sizes,
                sid,
                recv_node_override=recv_node_override,
            )
            return (res, res_c)

        # Workspace function calls (same module or cross-module via callgraph).
        callee_pair = self._resolve_workspace_callee(ref)
        if callee_pair is not None:
            callee_key, callee_fn, callee_mod = callee_pair
            return self._eval_workspace_call(
                callee_key,
                callee_fn,
                callee_mod,
                node,
                args,
                kwargs,
                arg_nodes,
                kw_nodes,
                env,
                sizes,
                sid,
            )

        raise InterpreterUnsupportedError(f"Unsupported call `{ast.unparse(node)}` in safe interpreter.")

    def _eval_builtin_call(
        self,
        canon: str,
        node: ast.Call,
        args: list[Any],
        kwargs: dict[str, Any],
        arg_nodes: list[ast.expr | None],
        args_c: bool,
        env: Mapping[str, Any],
        sizes: Mapping[str, BigO | None],
        sid: int,
    ) -> tuple[bool, Any, bool]:
        if canon in (
            "builtins.len",
            "builtins.abs",
            "builtins.bool",
            "builtins.round",
            "builtins.divmod",
            "builtins.ord",
            "builtins.chr",
            "builtins.range",
            "builtins.enumerate",
            "builtins.zip",
            "builtins.reversed",
        ):
            bfn = getattr(builtins, canon.removeprefix("builtins."))
            if canon == "builtins.range":
                for a in args:
                    if isinstance(a, int):
                        _check_bigint_limit(a, "range bound")
            res = bfn(*args, **kwargs)
            return (True, res, args_c and _is_const_value(res))

        if canon == "builtins.isinstance":
            if len(args) != 2 or kwargs:
                raise TypeError("isinstance expects 2 positional arguments")
            res = isinstance(args[0], args[1])
            return (True, res, args_c)

        if canon == "builtins.int":
            if args and isinstance(args[0], (str, bytes, bytearray)):
                if len(args[0]) > _MAX_STR_INT_DIGITS:
                    raise StepLimitExceededError("String length for int() exceeds safe digit limit.")
                self._step(len(args[0]))
                if self.track_bigo and len(args[0]) > 0:
                    self._record_primitive_call_bigo(node, env, sizes, sid)
            res = int(*args, **kwargs)
            _check_bigint_limit(res, "int()")
            return (True, res, args_c)

        if canon == "builtins.float":
            if args and isinstance(args[0], (str, bytes, bytearray)):
                if len(args[0]) > _MAX_STR_INT_DIGITS:
                    raise StepLimitExceededError("String length for float() exceeds safe limit.")
                self._step(len(args[0]))
                if self.track_bigo and len(args[0]) > 0:
                    self._record_primitive_call_bigo(node, env, sizes, sid)
            res = float(*args, **kwargs)
            return (True, res, args_c)

        if canon in ("builtins.str", "builtins.repr"):
            if kwargs:
                raise InterpreterUnsupportedError(f"`{canon}` keyword arguments are not supported.")
            if not args:
                return (True, "", True)
            if len(args) != 1:
                raise InterpreterUnsupportedError(f"`{canon}` with encoding args is not supported.")
            res = self._safe_str_or_repr(args[0], is_repr=(canon == "builtins.repr"))
            if self.track_bigo and not isinstance(args[0], (bool, type(None), float)) and len(res) > 0:
                if arg_nodes[0] is not None:
                    live_sizes = self._sync_sizes(env, sizes)
                    asz = self._effective_size(
                        args[0],
                        expr_size_bigo(
                            arg_nodes[0], self.size_map, var_sizes=live_sizes, mod=self.mod, scope_id=sid
                        ),
                    )
                    if asz is None:
                        raise InterpreterUnsupportedError(f"Cannot bound `{canon}` complexity.")
                    if isinstance(args[0], int):
                        self._record_bigo(self._safe_mul_bigo(asz, asz, canon))
                    else:
                        self._record_bigo(asz)
            return (True, res, args_c)

        if canon in _SIZED_ITERABLE_BUILTINS:
            # Multi-arg min(a, b, ...) / max(a, b, ...) is O(len(args)).
            if canon in ("builtins.min", "builtins.max") and len(args) >= 2:
                if "key" in kwargs:
                    raise InterpreterUnsupportedError(
                        f"`{canon}(..., key=...)` is not supported in safe interpreter."
                    )
                cmp_containers = (list, tuple, str, bytes, bytearray, dict, set, frozenset)
                if any(isinstance(a, cmp_containers) for a in args):
                    if self.track_bigo:
                        for a in args:
                            if isinstance(a, (list, tuple)) and any(
                                _flat_eq_cost_len(elem) != 0 for elem in a
                            ):
                                raise InterpreterUnsupportedError(
                                    "Cannot bound nested sequence comparison in min/max."
                                )
                    total_cmp_steps = 0
                    best_len = 0
                    seen_container = False
                    for a in args:
                        if isinstance(a, cmp_containers):
                            al = len(a)
                            if seen_container:
                                total_cmp_steps += min(best_len, al)
                            else:
                                seen_container = True
                            if al > best_len:
                                best_len = al
                    if total_cmp_steps > 0:
                        self._step(total_cmp_steps)
                    if self.track_bigo:
                        live_sizes = self._sync_sizes(env, sizes)
                        best_sz: BigO | None = None
                        total_sz = BigO.constant()
                        for i, a in enumerate(args):
                            if not isinstance(a, cmp_containers):
                                continue
                            a_node = arg_nodes[i] if i < len(arg_nodes) else None
                            raw_sz = (
                                expr_size_bigo(
                                    a_node,
                                    self.size_map,
                                    var_sizes=live_sizes,
                                    mod=self.mod,
                                    scope_id=sid,
                                )
                                if a_node is not None
                                else None
                            )
                            asz = self._effective_size(a, raw_sz)
                            if asz is None:
                                raise InterpreterUnsupportedError(
                                    f"Cannot bound `{canon}` container comparison."
                                )
                            if best_sz is None:
                                best_sz = asz
                            else:
                                if best_sz == BigO.constant() or asz == BigO.constant():
                                    pair_sz = BigO.constant()
                                elif best_sz <= asz:
                                    pair_sz = best_sz
                                elif asz <= best_sz:
                                    pair_sz = asz
                                else:
                                    pair_sz = best_sz.add(asz)
                                total_sz = total_sz.add(pair_sz)
                                if asz <= best_sz:
                                    pass
                                elif best_sz <= asz:
                                    best_sz = asz
                                else:
                                    best_sz = best_sz.add(asz)
                        if total_cmp_steps > 0 and total_sz != BigO.constant():
                            self._record_bigo(total_sz)
                bfn = min if canon == "builtins.min" else max
                res = bfn(*args, **kwargs)
                return (True, res, args_c and _is_const_value(res))
            if not args:
                if canon == "builtins.dict":
                    return (True, dict(**kwargs), False)
                bfn = getattr(builtins, canon.removeprefix("builtins."))
                return (True, bfn(**kwargs), canon == "builtins.tuple")

            it_arg = args[0]
            live_sizes = self._sync_sizes(env, sizes)
            if canon in _SHORT_CIRCUIT_BUILTINS:
                if kwargs or len(args) != 1:
                    raise TypeError(f"{canon} takes exactly one argument")
                want_all = canon == "builtins.all"
                it_obj = iter(it_arg)
                count = 0
                result = want_all
                stopped_early = False
                for item in it_obj:
                    self._step()
                    count += 1
                    bval = bool(item)
                    if want_all and not bval:
                        result = False
                        stopped_early = True
                        break
                    if not want_all and bval:
                        result = True
                        stopped_early = True
                        break
                has_more = False
                if stopped_early and count == 1:
                    try:
                        next(it_obj)
                        has_more = True
                    except StopIteration:
                        has_more = False
                if self.track_bigo and count > 0 and not (stopped_early and count == 1 and has_more):
                    self._record_iter_arg_bigo(
                        canon, arg_nodes[0], live_sizes, sid, nlogn=False, iter_val=it_arg
                    )
                return (True, result, args_c and not isinstance(it_arg, _LazyGenExp))

            items = self._materialize_iterable(it_arg, canon)
            n = len(items)
            if canon == "builtins.sorted":
                self._step(int(n * math.log2(max(n, 2))))
                if self.track_bigo and n > 0:
                    self._record_iter_arg_bigo(
                        canon, arg_nodes[0], live_sizes, sid, nlogn=True, iter_val=it_arg
                    )
                return (True, sorted(items, **kwargs), False)
            if self.track_bigo and n > 0:
                self._record_iter_arg_bigo(
                    canon, arg_nodes[0], live_sizes, sid, nlogn=False, iter_val=it_arg
                )
            if canon == "builtins.dict":
                if isinstance(it_arg, Mapping):
                    return (True, dict(it_arg, **kwargs), False)
                return (True, dict(items, **kwargs), False)
            if canon == "builtins.sum":
                rest = args[1:]
                if len(rest) > 1 or any(k != "start" for k in kwargs) or (rest and "start" in kwargs):
                    res = sum(items, *rest, **kwargs)
                    return (True, res, args_c and _is_const_value(res))
                start_val = kwargs["start"] if "start" in kwargs else (rest[0] if rest else 0)
                if not isinstance(start_val, (int, float, bool)):
                    if self.track_bigo:
                        raise InterpreterUnsupportedError(
                            "`sum()` with a non-numeric start value has nonlinear concatenation cost."
                        )
                    if isinstance(start_val, (list, tuple)):
                        acc_seq: Any = list(start_val) if isinstance(start_val, list) else tuple(start_val)
                        running_len = len(acc_seq)
                        for item in items:
                            if not isinstance(item, type(acc_seq)):
                                acc_seq = acc_seq + item
                                if isinstance(acc_seq, (list, tuple, str, bytes, bytearray)):
                                    running_len = len(acc_seq)
                                self._step(max(1, running_len))
                            else:
                                running_len += len(item)
                                self._step(max(1, running_len))
                                acc_seq = acc_seq + item
                        return (True, acc_seq, args_c and _is_const_value(acc_seq))
                res = sum(items, start_val)
                if isinstance(res, int):
                    _check_bigint_limit(res, "sum()")
                return (True, res, args_c and _is_const_value(res))
            if canon == "builtins.list":
                return (True, items, False)
            if canon == "builtins.tuple":
                tup = tuple(items)
                return (True, tup, args_c and _is_const_value(tup))
            if canon == "builtins.set":
                return (True, set(items), False)
            if canon == "builtins.frozenset":
                return (True, frozenset(items), False)
            bfn = min if canon == "builtins.min" else max
            res = bfn(items, **kwargs)
            return (True, res, args_c and _is_const_value(res))

        return (False, None, False)

    def _record_iter_arg_bigo(
        self,
        label: str,
        arg_node: ast.expr | None,
        sizes: Mapping[str, BigO | None],
        sid: int,
        *,
        nlogn: bool,
        iter_val: Any = _UNSET,
    ) -> None:
        if (
            iter_val is not _UNSET
            and isinstance(iter_val, _MUTABLE_CONTAINER_TYPES)
            and id(iter_val) in self._obj_sizes
        ):
            isz = self._obj_sizes[id(iter_val)]
        elif arg_node is None:
            raise InterpreterUnsupportedError(f"Cannot bound variadic argument to `{label}`.")
        else:
            isz = iter_size_bigo(arg_node, self.size_map, var_sizes=sizes, mod=self.mod, scope_id=sid)
        if isz is None:
            raise InterpreterUnsupportedError(f"Cannot bound iterable size for `{label}`.")
        if nlogn and isz != BigO.constant():
            log_terms = [
                Term.from_maps(log_exps={v: Fraction(1)}) for v in sorted(isz.variables())
            ]
            log_factor = BigO.from_terms(log_terms) if log_terms else BigO.constant()
            self._record_bigo(self._safe_mul_bigo(isz, log_factor, label))
        else:
            self._record_bigo(isz)

    def _record_primitive_call_bigo(
        self,
        node: ast.Call,
        env: Mapping[str, Any],
        sizes: Mapping[str, BigO | None],
        sid: int,
    ) -> None:
        live_sizes = self._sync_sizes(env, sizes)
        cb = infer_expr_complexity(
            node,
            self.fn,
            self.mod,
            self.size_map,
            self.callgraph,
            self.stubs,
            var_sizes=live_sizes,
            var_types=self._var_types_from_env(env),
            scope_id=sid,
            cfgs=self.cfgs,
        )
        if cb is None:
            raise InterpreterUnsupportedError(f"Cannot bound complexity of `{ast.unparse(node)}`.")
        self._record_bigo(cb.upper)

    def _eval_method_call(
        self,
        recv: Any,
        recv_c: bool,
        mname: str,
        node: ast.Call,
        args: list[Any],
        kwargs: dict[str, Any],
        arg_nodes: list[ast.expr | None],
        args_c: bool,
        env: Mapping[str, Any],
        sizes: Mapping[str, BigO | None],
        sid: int,
        *,
        recv_node_override: ast.expr | None = None,
    ) -> tuple[Any, bool]:
        assert isinstance(node.func, ast.Attribute)
        recv_node = recv_node_override if recv_node_override is not None else node.func.value
        live_sizes = self._sync_sizes(env, sizes)
        if isinstance(recv, _MUTABLE_CONTAINER_TYPES) and id(recv) in self._obj_sizes:
            recv_sz = self._obj_sizes[id(recv)]
        elif self.track_bigo and recv_node is not None:
            recv_sz = expr_size_bigo(
                recv_node, self.size_map, var_sizes=live_sizes, mod=self.mod, scope_id=sid
            )
        else:
            recv_sz = None
        root = _ast_root_name(recv_node) if recv_node is not None else None

        def _sync_root_cache() -> None:
            if root is not None:
                self.name_const[root] = False
                if isinstance(recv, _MUTABLE_CONTAINER_TYPES) and id(recv) in self._obj_sizes:
                    self.name_sizes[root] = self._obj_sizes[id(recv)]

        if isinstance(recv, list) and mname in _LIST_METHODS:
            if mname == "append":
                if len(recv) >= _MAX_SEQ_LEN:
                    raise StepLimitExceededError("list.append exceeded max length.")
                if len(recv) > 0:
                    self._step(len(recv))
                    if self.track_bigo:
                        if recv_sz is None:
                            raise InterpreterUnsupportedError("Cannot bound `list.append` resize complexity.")
                        self._record_bigo(recv_sz)
                res = recv.append(*args, **kwargs)
                self._grow_obj_size(recv, BigO.constant())
                _sync_root_cache()
                return (res, False)
            if mname == "pop":
                is_tail = (not args and not kwargs) or (
                    len(args) == 1 and not kwargs and isinstance(args[0], int) and args[0] in (-1, len(recv) - 1)
                )
                if not is_tail:
                    self._step(len(recv))
                    if self.track_bigo and len(recv) > 0:
                        if recv_sz is None:
                            raise InterpreterUnsupportedError("Cannot bound non-tail `list.pop`.")
                        self._record_bigo(recv_sz)
                res = recv.pop(*args, **kwargs)
                self._shrink_obj_size(recv)
                _sync_root_cache()
                return (res, False)
            if mname == "extend":
                if len(args) != 1 or kwargs:
                    raise TypeError("list.extend takes exactly one argument")
                items = self._materialize_iterable(args[0], "list.extend")
                if len(recv) + len(items) > _MAX_SEQ_LEN:
                    raise StepLimitExceededError("list.extend exceeded max length.")
                if items and len(recv) > 0:
                    self._step(len(recv))
                    if self.track_bigo:
                        if recv_sz is None:
                            raise InterpreterUnsupportedError("Cannot bound `list.extend` resize complexity.")
                        self._record_bigo(recv_sz)
                ext_sz: BigO | None = None
                if self.track_bigo:
                    if isinstance(args[0], _MUTABLE_CONTAINER_TYPES) and id(args[0]) in self._obj_sizes:
                        ext_sz = self._obj_sizes[id(args[0])]
                    elif arg_nodes and arg_nodes[0] is not None:
                        ext_sz = iter_size_bigo(
                            arg_nodes[0], self.size_map, var_sizes=live_sizes, mod=self.mod, scope_id=sid
                        )
                    if items:
                        if ext_sz is None:
                            raise InterpreterUnsupportedError("Cannot bound iterable size for `list.extend`.")
                        self._record_bigo(ext_sz)
                res = recv.extend(items)
                self._grow_obj_size(recv, ext_sz, self_ref=(id(args[0]) == id(recv)))
                _sync_root_cache()
                return (res, False)
            if mname == "sort":
                if "key" in kwargs:
                    raise InterpreterUnsupportedError("`list.sort(key=...)` is not supported.")
                n = len(recv)
                self._step(int(n * math.log2(max(n, 2))))
                if self.track_bigo and n > 0:
                    self._record_iter_arg_bigo(
                        "list.sort", recv_node, live_sizes, sid, nlogn=True, iter_val=recv
                    )
                return (recv.sort(*args, **kwargs), False)
            if mname in ("count", "index", "remove"):
                if len(recv) > 0 and args:
                    a_eq = _flat_eq_cost_len(args[0])
                    if a_eq == 0 or all(_flat_eq_cost_len(e) == 0 for e in recv):
                        self._step(len(recv))
                        if self.track_bigo:
                            if recv_sz is None:
                                raise InterpreterUnsupportedError(f"Cannot bound `list.{mname}` complexity.")
                            self._record_bigo(recv_sz)
                    elif a_eq is not None:
                        self._step(len(recv) * max(1, a_eq))
                        if self.track_bigo:
                            if recv_sz is None:
                                raise InterpreterUnsupportedError(f"Cannot bound `list.{mname}` complexity.")
                            asz = self._effective_size(
                                args[0],
                                expr_size_bigo(
                                    arg_nodes[0],
                                    self.size_map,
                                    var_sizes=live_sizes,
                                    mod=self.mod,
                                    scope_id=sid,
                                )
                                if arg_nodes and arg_nodes[0] is not None
                                else None,
                            )
                            if asz is None:
                                raise InterpreterUnsupportedError(
                                    f"Cannot bound `list.{mname}` element comparison complexity."
                                )
                            self._record_bigo(self._safe_mul_bigo(recv_sz, asz, f"list.{mname}"))
                    else:
                        self._step(len(recv))
                        if self.track_bigo:
                            raise InterpreterUnsupportedError(
                                f"Cannot bound `list.{mname}` nested element comparison complexity."
                            )
                else:
                    self._step(len(recv))
                res = getattr(recv, mname)(*args, **kwargs)
                if mname == "remove":
                    self._shrink_obj_size(recv)
                    _sync_root_cache()
                return (res, False)
            # Linear list methods (pointer-only, no element equality): copy, reverse, clear, insert.
            self._check_seq_alloc(len(recv), f"list.{mname}") if mname == "copy" else self._step(len(recv))
            if self.track_bigo and len(recv) > 0:
                if recv_sz is None:
                    raise InterpreterUnsupportedError(f"Cannot bound `list.{mname}` complexity.")
                self._record_bigo(recv_sz)
            if mname == "insert" and len(recv) >= _MAX_SEQ_LEN:
                raise StepLimitExceededError("list.insert exceeded max length.")
            res = getattr(recv, mname)(*args, **kwargs)
            if mname == "insert":
                self._grow_obj_size(recv, BigO.constant())
                _sync_root_cache()
            elif mname == "clear":
                self._set_obj_size(recv, BigO.constant())
                _sync_root_cache()
            elif mname == "copy":
                self._track_obj_initial_size(res, recv_sz)
            return (res, False)

        if isinstance(recv, dict) and mname in _DICT_METHODS:
            if mname in ("copy", "clear"):
                self._check_seq_alloc(len(recv), f"dict.{mname}") if mname == "copy" else self._step(len(recv))
                if self.track_bigo and len(recv) > 0:
                    if recv_sz is None:
                        raise InterpreterUnsupportedError(f"Cannot bound `dict.{mname}` complexity.")
                    self._record_bigo(recv_sz)
                res = getattr(recv, mname)(*args, **kwargs)
                if mname == "clear":
                    self._set_obj_size(recv, BigO.constant())
                    _sync_root_cache()
                else:
                    self._track_obj_initial_size(res, recv_sz)
                return (res, False)
            if mname == "setdefault":
                if len(recv) > 0:
                    self._step(len(recv))
                    if self.track_bigo:
                        if recv_sz is None:
                            raise InterpreterUnsupportedError("Cannot bound `dict.setdefault` resize complexity.")
                        self._record_bigo(recv_sz)
                res = recv.setdefault(*args, **kwargs)
                self._grow_obj_size(recv, BigO.constant())
                _sync_root_cache()
                return (res, False)
            if mname == "update":
                has_kw_unpack = any(kw.arg is None for kw in node.keywords)
                is_self_ref = any(id(a) == id(recv) for a in args)
                upd_sz: BigO | None = BigO.constant() if self.track_bigo else None
                if args or kwargs or has_kw_unpack:
                    if len(recv) > 0 and (args or kwargs):
                        self._step(len(recv))
                        if self.track_bigo:
                            if recv_sz is None:
                                raise InterpreterUnsupportedError("Cannot bound `dict.update` resize complexity.")
                            self._record_bigo(recv_sz)
                    if args:
                        other = args[0]
                        arg0_sz: BigO | None = None
                        if self.track_bigo:
                            if isinstance(other, _MUTABLE_CONTAINER_TYPES) and id(other) in self._obj_sizes:
                                arg0_sz = self._obj_sizes[id(other)]
                            elif arg_nodes and arg_nodes[0] is not None:
                                arg0_sz = iter_size_bigo(
                                    arg_nodes[0],
                                    self.size_map,
                                    var_sizes=live_sizes,
                                    mod=self.mod,
                                    scope_id=sid,
                                )
                        if isinstance(other, Mapping):
                            self._check_seq_alloc(len(other), "dict.update")
                            if len(recv) + len(other) > _MAX_SEQ_LEN:
                                raise StepLimitExceededError("dict.update exceeded max length.")
                            if self.track_bigo and len(other) > 0:
                                if arg0_sz is None:
                                    raise InterpreterUnsupportedError("Cannot bound iterable size for `dict.update`.")
                                self._record_bigo(arg0_sz)
                        else:
                            pairs = self._materialize_iterable(other, "dict.update")
                            if len(recv) + len(pairs) > _MAX_SEQ_LEN:
                                raise StepLimitExceededError("dict.update exceeded max length.")
                            if self.track_bigo and pairs:
                                if arg0_sz is None:
                                    raise InterpreterUnsupportedError("Cannot bound iterable size for `dict.update`.")
                                self._record_bigo(arg0_sz)
                            args = [pairs, *args[1:]]
                        if self.track_bigo:
                            upd_sz = (
                                upd_sz.add(arg0_sz)
                                if (upd_sz is not None and arg0_sz is not None)
                                else None
                            )
                    if self.track_bigo and has_kw_unpack:
                        for kw in node.keywords:
                            if kw.arg is None:
                                kw_sz = expr_size_bigo(
                                    kw.value, self.size_map, var_sizes=live_sizes, mod=self.mod, scope_id=sid
                                )
                                upd_sz = (
                                    upd_sz.add(kw_sz)
                                    if (upd_sz is not None and kw_sz is not None)
                                    else None
                                )
                res = recv.update(*args, **kwargs)
                if args or kwargs or has_kw_unpack:
                    self._grow_obj_size(recv, upd_sz, self_ref=is_self_ref)
                    _sync_root_cache()
                return (res, False)
            res = getattr(recv, mname)(*args, **kwargs)
            if mname in ("pop", "popitem"):
                self._shrink_obj_size(recv)
                _sync_root_cache()
            return (res, False)

        if isinstance(recv, set) and mname in _SET_METHODS:
            if mname in ("copy", "clear"):
                self._check_seq_alloc(len(recv), f"set.{mname}") if mname == "copy" else self._step(len(recv))
                if self.track_bigo and len(recv) > 0:
                    if recv_sz is None:
                        raise InterpreterUnsupportedError(f"Cannot bound `set.{mname}` complexity.")
                    self._record_bigo(recv_sz)
                res = getattr(recv, mname)(*args, **kwargs)
                if mname == "clear":
                    self._set_obj_size(recv, BigO.constant())
                    _sync_root_cache()
                else:
                    self._track_obj_initial_size(res, recv_sz)
                return (res, False)
            if mname in ("update", "intersection_update", "difference_update", "symmetric_difference_update"):
                if mname == "intersection_update":
                    self._step(len(recv))
                    if self.track_bigo and len(recv) > 0:
                        if recv_sz is None:
                            raise InterpreterUnsupportedError("Cannot bound `set.intersection_update`.")
                        self._record_bigo(recv_sz)
                mat_args: list[Any] = []
                is_self_ref = any(id(a) == id(recv) for a in args)
                total_added = 0
                total_sz: BigO | None = BigO.constant() if self.track_bigo else None
                for idx_a, a in enumerate(args):
                    items = self._materialize_iterable(a, f"set.{mname}")
                    total_added += len(items)
                    if mname in ("update", "symmetric_difference_update") and len(recv) + total_added > _MAX_SEQ_LEN:
                        raise StepLimitExceededError(f"set.{mname} exceeded max length.")
                    arg_sz: BigO | None = None
                    if self.track_bigo:
                        if isinstance(a, _MUTABLE_CONTAINER_TYPES) and id(a) in self._obj_sizes:
                            arg_sz = self._obj_sizes[id(a)]
                        elif idx_a < len(arg_nodes) and arg_nodes[idx_a] is not None:
                            arg_sz = iter_size_bigo(
                                arg_nodes[idx_a],
                                self.size_map,
                                var_sizes=live_sizes,
                                mod=self.mod,
                                scope_id=sid,
                            )
                        total_sz = (
                            total_sz.add(arg_sz)
                            if (total_sz is not None and arg_sz is not None)
                            else None
                        )
                        if items:
                            if arg_sz is None:
                                raise InterpreterUnsupportedError(
                                    f"Cannot bound iterable size for `set.{mname}`."
                                )
                            self._record_bigo(arg_sz)
                    mat_args.append(items)
                if mname in ("update", "symmetric_difference_update") and total_added > 0 and len(recv) > 0:
                    self._step(len(recv))
                    if self.track_bigo:
                        if recv_sz is None:
                            raise InterpreterUnsupportedError(f"Cannot bound `set.{mname}` resize complexity.")
                        self._record_bigo(recv_sz)
                args = mat_args
                res = getattr(recv, mname)(*args, **kwargs)
                if mname in ("update", "symmetric_difference_update"):
                    self._grow_obj_size(recv, total_sz, self_ref=is_self_ref)
                else:
                    self._shrink_obj_size(recv)
                _sync_root_cache()
                return (res, False)
            if mname == "add":
                if len(recv) >= _MAX_SEQ_LEN:
                    raise StepLimitExceededError("set.add exceeded max length.")
                if len(recv) > 0:
                    self._step(len(recv))
                    if self.track_bigo:
                        if recv_sz is None:
                            raise InterpreterUnsupportedError("Cannot bound `set.add` resize complexity.")
                        self._record_bigo(recv_sz)
                res = recv.add(*args, **kwargs)
                self._grow_obj_size(recv, BigO.constant())
                _sync_root_cache()
                return (res, False)
            res = getattr(recv, mname)(*args, **kwargs)
            if mname in ("pop", "remove", "discard"):
                self._shrink_obj_size(recv)
                _sync_root_cache()
            return (res, False)

        if isinstance(recv, str) and mname in _STR_METHODS:
            if mname == "replace":
                if len(args) < 2 or len(args) > 3:
                    raise TypeError("str.replace expects 2 or 3 positional arguments")
                old_s, new_s = args[0], args[1]
                if not isinstance(old_s, str) or not isinstance(new_s, str):
                    raise TypeError("str.replace requires str arguments")
                cnt = args[2] if len(args) == 3 else kwargs.get("count", -1)
                if not isinstance(cnt, int):
                    raise TypeError("str.replace count must be int")
                if old_s == "":
                    max_reps = len(recv) + 1 if cnt < 0 else min(cnt, len(recv) + 1)
                    est = len(recv) + max_reps * len(new_s)
                else:
                    max_reps = len(recv) // len(old_s)
                    if cnt >= 0:
                        max_reps = min(max_reps, cnt)
                    est = len(recv) + max_reps * max(0, len(new_s) - len(old_s))
                alloc_est = max(len(recv), est)
                self._check_seq_alloc(alloc_est, "str.replace")
                scan_work = len(recv) * max(1, len(old_s))
                if scan_work > alloc_est:
                    self._step(scan_work - alloc_est)
                if self.track_bigo and len(recv) > 0:
                    if (
                        recv_sz is None
                        or len(arg_nodes) < 2
                        or arg_nodes[0] is None
                        or arg_nodes[1] is None
                    ):
                        raise InterpreterUnsupportedError("Cannot bound `str.replace` complexity.")
                    osz = expr_size_bigo(
                        arg_nodes[0], self.size_map, var_sizes=live_sizes, mod=self.mod, scope_id=sid
                    )
                    if osz is None:
                        raise InterpreterUnsupportedError("Cannot bound `str.replace` pattern size.")
                    nsz = expr_size_bigo(
                        arg_nodes[1], self.size_map, var_sizes=live_sizes, mod=self.mod, scope_id=sid
                    )
                    if nsz is None:
                        raise InterpreterUnsupportedError("Cannot bound `str.replace` replacement size.")
                    self._record_bigo(
                        self._safe_mul_bigo(recv_sz, osz.add(nsz), "str.replace").add(osz)
                    )
                res = recv.replace(*args, **kwargs)
                return (res, recv_c and args_c)

            if mname == "join":
                if len(args) != 1 or kwargs:
                    raise TypeError("str.join takes exactly one argument")
                parts = self._materialize_iterable(args[0], "str.join")
                total_len = 0
                for p in parts:
                    if not isinstance(p, str):
                        raise TypeError(f"sequence item expected str, got {type(p).__name__}")
                    total_len += len(p)
                    if total_len > _MAX_SEQ_LEN:
                        raise StepLimitExceededError("str.join result exceeds safe max length.")
                if len(parts) > 1:
                    total_len += len(recv) * (len(parts) - 1)
                self._check_seq_alloc(total_len, "str.join")
                if self.track_bigo and total_len > 0 and not (recv_c and args_c):
                    raise InterpreterUnsupportedError(
                        "Cannot statically bound `str.join` total output size."
                    )
                return (recv.join(parts), recv_c and args_c)

            if mname in ("find", "index", "count"):
                needle_len = len(args[0]) if args and isinstance(args[0], str) else 1
                work = len(recv) * max(1, needle_len)
                self._step(work)
                if self.track_bigo and len(recv) > 0:
                    if recv_sz is None or not arg_nodes or arg_nodes[0] is None:
                        raise InterpreterUnsupportedError(f"Cannot bound `str.{mname}` complexity.")
                    nsz = expr_size_bigo(
                        arg_nodes[0], self.size_map, var_sizes=live_sizes, mod=self.mod, scope_id=sid
                    )
                    if nsz is None:
                        raise InterpreterUnsupportedError(f"Cannot bound `str.{mname}` pattern size.")
                    self._record_bigo(self._safe_mul_bigo(recv_sz, nsz, f"str.{mname}"))
                return (getattr(recv, mname)(*args, **kwargs), recv_c and args_c)

            if mname in ("strip", "lstrip", "rstrip") and args and args[0] is not None:
                if not isinstance(args[0], str):
                    raise TypeError(f"{mname} arg must be None or str")
                chars_len = len(args[0])
                self._step(chars_len + len(recv) * max(1, chars_len))
                self._check_seq_alloc(len(recv), f"str.{mname}")
                if self.track_bigo and (len(recv) > 0 or chars_len > 0):
                    if recv_sz is None or not arg_nodes or arg_nodes[0] is None:
                        raise InterpreterUnsupportedError(f"Cannot bound `str.{mname}` complexity.")
                    csz = expr_size_bigo(
                        arg_nodes[0], self.size_map, var_sizes=live_sizes, mod=self.mod, scope_id=sid
                    )
                    if csz is None:
                        raise InterpreterUnsupportedError(f"Cannot bound `str.{mname}` chars size.")
                    self._record_bigo(
                        recv_sz.add(csz).add(self._safe_mul_bigo(recv_sz, csz, f"str.{mname}"))
                    )
                return (getattr(recv, mname)(*args, **kwargs), recv_c and args_c)

            if mname in ("startswith", "endswith") and args and isinstance(args[0], tuple):
                self._step(len(args[0]) * max(1, len(recv)))
                if self.track_bigo and args[0]:
                    if recv_sz is None or not arg_nodes or arg_nodes[0] is None:
                        raise InterpreterUnsupportedError(f"Cannot bound `str.{mname}` complexity.")
                    psz = expr_size_bigo(
                        arg_nodes[0], self.size_map, var_sizes=live_sizes, mod=self.mod, scope_id=sid
                    )
                    if psz is None:
                        raise InterpreterUnsupportedError(f"Cannot bound `str.{mname}` tuple size.")
                    self._record_bigo(
                        recv_sz.add(psz).add(self._safe_mul_bigo(recv_sz, psz, f"str.{mname}"))
                    )
                return (getattr(recv, mname)(*args, **kwargs), recv_c and args_c)

            # Linear string methods.
            self._check_seq_alloc(len(recv), f"str.{mname}")
            if self.track_bigo and len(recv) > 0:
                if recv_sz is None:
                    raise InterpreterUnsupportedError(f"Cannot bound `str.{mname}` complexity.")
                self._record_bigo(recv_sz)
            res = getattr(recv, mname)(*args, **kwargs)
            return (res, recv_c and args_c and _is_const_value(res))

        raise InterpreterUnsupportedError(
            f"Unsupported method call `{type(recv).__name__}.{mname}` in safe interpreter."
        )

    def _resolve_workspace_callee(
        self, ref: Any
    ) -> tuple[str, ParsedFunction, ParsedModule] | None:
        if ref.local_func_node_id is not None:
            callee_fn = self.mod.functions_by_id.get(ref.local_func_node_id)
            if callee_fn is not None:
                return (self.callgraph.key_for_function(callee_fn), callee_fn, self.mod)
        if ref.canonical is not None:
            ck = self.callgraph.canonical_to_key.get(ref.canonical, ref.canonical)
            pair = self.callgraph.functions.get(ck)
            if pair is not None:
                return (ck, pair[0], pair[1])
        return None

    def _eval_workspace_call(
        self,
        callee_key: str,
        callee_fn: ParsedFunction,
        callee_mod: ParsedModule,
        node: ast.Call,
        args: list[Any],
        kwargs: dict[str, Any],
        arg_nodes: list[ast.expr | None],
        kw_nodes: dict[str, ast.expr | None],
        caller_env: Mapping[str, Any],
        caller_sizes: Mapping[str, BigO | None],
        sid: int,
    ) -> tuple[Any, bool]:
        if callee_fn.is_async:
            raise InterpreterUnsupportedError(f"Async call to `{callee_fn.qualname}` is not supported.")
        if callee_fn.has_implicit_receiver():
            raise InterpreterUnsupportedError(f"Method call to `{callee_fn.qualname}` is not supported.")
        if callee_mod.scope is None:
            raise InterpreterUnsupportedError(f"Module scope unavailable for `{callee_fn.qualname}`.")
        if self.depth >= _MAX_CALL_DEPTH:
            raise StepLimitExceededError(f"Exceeded safe call depth {_MAX_CALL_DEPTH}.")

        is_in_root_scc = callee_key in self.root_scc
        is_reentrant = callee_key in self.active_calls

        # Bind concrete arguments respecting posonly, regular, kwonly, and defaults.
        cargs = callee_fn.node.args
        if cargs.vararg is not None or cargs.kwarg is not None:
            raise InterpreterUnsupportedError(f"Variadic callee `{callee_fn.qualname}` is not supported.")
        pos_params = [*cargs.posonlyargs, *cargs.args]
        posonly_names = {a.arg for a in cargs.posonlyargs}
        kw_params = list(cargs.kwonlyargs)
        if len(args) > len(pos_params):
            raise TypeError(f"{callee_fn.name}() takes {len(pos_params)} positional arguments, got {len(args)}")

        live_caller_sizes = self._sync_sizes(caller_env, caller_sizes)
        cenv: dict[str, Any] = {}
        c_var_sizes: dict[str, BigO | None] = {}
        for i, val in enumerate(args):
            pname = pos_params[i].arg
            cenv[pname] = val
            anode = arg_nodes[i]
            c_var_sizes[pname] = self._effective_size(
                val,
                expr_size_bigo(
                    anode, self.size_map, var_sizes=live_caller_sizes, mod=self.mod, scope_id=sid
                )
                if (self.track_bigo and anode is not None)
                else None,
            )
        reg_names = {a.arg for a in cargs.args}
        kw_names = {a.arg for a in kw_params}
        for kname, kval in kwargs.items():
            if kname in posonly_names:
                raise TypeError(f"{callee_fn.name}() got positional-only argument {kname!r} as keyword")
            if kname not in reg_names and kname not in kw_names:
                raise TypeError(f"{callee_fn.name}() got unexpected keyword argument {kname!r}")
            if kname in cenv:
                raise TypeError(f"{callee_fn.name}() got multiple values for argument {kname!r}")
            cenv[kname] = kval
            knode = kw_nodes.get(kname)
            c_var_sizes[kname] = self._effective_size(
                kval,
                expr_size_bigo(
                    knode, self.size_map, var_sizes=live_caller_sizes, mod=self.mod, scope_id=sid
                )
                if (self.track_bigo and knode is not None)
                else None,
            )

        # Fill literal defaults for omitted parameters.
        pos_def_start = len(pos_params) - len(cargs.defaults)
        for i, pa in enumerate(pos_params):
            if pa.arg not in cenv:
                if i < pos_def_start:
                    raise TypeError(f"{callee_fn.name}() missing required positional argument {pa.arg!r}")
                dnode = cargs.defaults[i - pos_def_start]
                lit = _eval_immutable_const_literal(dnode)
                if lit is None:
                    raise InterpreterUnsupportedError(
                        f"Non-literal default on `{callee_fn.qualname}` parameter `{pa.arg}`."
                    )
                cenv[pa.arg] = lit[0]
                c_var_sizes[pa.arg] = BigO.constant()
        for ka, dnode in zip(kw_params, cargs.kw_defaults):
            if ka.arg not in cenv:
                if dnode is None:
                    raise TypeError(f"{callee_fn.name}() missing required keyword-only argument {ka.arg!r}")
                lit = _eval_immutable_const_literal(dnode)
                if lit is None:
                    raise InterpreterUnsupportedError(
                        f"Non-literal default on `{callee_fn.qualname}` parameter `{ka.arg}`."
                    )
                cenv[ka.arg] = lit[0]
                c_var_sizes[ka.arg] = BigO.constant()

        # Recursion soundness: never record O(1) when an unanalyzed recursive call executes.
        declared_cb: BigO | None = None
        if self.track_bigo:
            if is_reentrant or is_in_root_scc:
                raise InterpreterUnsupportedError(
                    f"Recursive call to `{callee_fn.qualname}` cannot be bounded symbolically by the safe interpreter."
                )
            if self.callgraph.is_recursive(callee_key):
                cspecs = callee_fn.get_guarantees(GuaranteeKind.COMPLEXITY)
                if select_strictest_complexity(cspecs) is not None:
                    cb = infer_expr_complexity(
                        node,
                        self.fn,
                        self.mod,
                        self.size_map,
                        self.callgraph,
                        self.stubs,
                        var_sizes=live_caller_sizes,
                        scope_id=sid,
                        cfgs=self.cfgs,
                    )
                    if cb is None:
                        raise InterpreterUnsupportedError(
                            f"Cannot substitute argument sizes for recursive callee `{callee_fn.qualname}`."
                        )
                    declared_cb = cb.upper
                else:
                    raise InterpreterUnsupportedError(
                        f"Call to unannotated recursive helper `{callee_fn.qualname}` cannot be bounded safely."
                    )

        callee_cfg = _lookup_or_lower_cfg(callee_fn, callee_mod, self.callgraph, None, self.cfgs)
        callee_smap = build_size_var_map(callee_fn, target_vars=None)
        callee_subst: dict[str, BigO | None] = {}
        for pname, svar in callee_smap.items():
            arg_sz = c_var_sizes.get(pname)
            if svar not in callee_subst:
                callee_subst[svar] = arg_sz
            else:
                prev_sz = callee_subst[svar]
                if prev_sz is not None and arg_sz is not None:
                    callee_subst[svar] = prev_sz.add(arg_sz)
                else:
                    callee_subst[svar] = None
        sub = _SSAInterpreter(
            fn=callee_fn,
            mod=callee_mod,
            cfg=callee_cfg,
            cfgs=self.cfgs,
            size_map=callee_smap,
            callgraph=self.callgraph,
            stubs=self.stubs,
            max_steps=self.max_steps - self.ticks,
            timeout_ms=self.timeout_ms,
            bmc_depth=self.bmc_depth,
            track_bigo=self.track_bigo and declared_cb is None,
            active_calls=self.active_calls | {callee_key},
            root_scc=self.root_scc,
            while_cache=self.while_cache,
            depth=self.depth + 1,
            obj_sizes=self._obj_sizes,
            tracked_objs=self._tracked_objs,
            enclosing_for_iters=self._enclosing_loop_iter_product(),
            in_enclosing_nonconst_loop=self._in_nonconst_loop(),
            param_bigo_subst=callee_subst,
        )
        sub_trace = sub.execute_cfg(cenv, var_sizes=c_var_sizes)
        self.ticks += sub.ticks
        if self.ticks > self.max_steps:
            raise StepLimitExceededError(f"Interpreter exceeded {self.max_steps} ticks.")
        if sub_trace.raised is not None:
            exc_cls = _SAFE_EXCEPTION_CLASSES.get(sub_trace.raised, RuntimeError)
            raise exc_cls(sub_trace.raised_message or "")
        if declared_cb is not None:
            self._record_bigo(declared_cb)
        else:
            if self.track_bigo and self.param_bigo_subst is None:
                root_vars = set(self.size_map.values())
                for v in sub_trace.executed_complexity.variables():
                    if v not in root_vars:
                        raise InterpreterUnsupportedError(
                            f"Helper `{callee_fn.qualname}` returned complexity `{sub_trace.executed_complexity}` "
                            f"referencing unmapped variable `{v}`."
                        )
            self._record_bigo(sub_trace.executed_complexity)
        # Keep helper return values conservatively non-const for closed-constant loop proofs.
        return (sub_trace.result, False)


def _compute_finally_exc_blocks(cfg: SSACFG) -> dict[int, frozenset[int]]:
    """Map each ``TryIR.try_id`` to the block IDs belonging to its ``finally_exc`` subgraph."""
    result: dict[int, frozenset[int]] = {}
    for tr in cfg.trys:
        if tr.finally_exc_entry_id is None:
            continue
        visited: set[int] = set()
        stack: list[int] = [tr.finally_exc_entry_id]
        while stack:
            bid = stack.pop()
            if bid in visited or bid == tr.exit_id:
                continue
            bb = cfg.blocks.get(bid)
            if bb is None:
                continue
            visited.add(bid)
            if bb.edges:
                for edge in bb.edges:
                    if edge.kind in (EdgeKind.EXCEPTION, EdgeKind.BREAK, EdgeKind.CONTINUE):
                        continue
                    if edge.dst != tr.exit_id and edge.dst not in visited:
                        stack.append(edge.dst)
            else:
                for dst in bb.succs:
                    if dst != tr.exit_id and dst not in visited:
                        stack.append(dst)
        result[tr.try_id] = frozenset(visited)
    return result


def _select_phi_incoming(phi: PhiInstr, prev_bb_id: int) -> SSAVar | None:
    for pred_id, src_var in phi.incoming:
        if pred_id == prev_bb_id:
            return src_var
    return None


def _find_except_match(bb: BasicBlock) -> ExceptMatchInstr | None:
    for ins in bb.instrs:
        if isinstance(ins, ExceptMatchInstr):
            return ins
    return None


def _ast_root_name(node: ast.AST) -> str | None:
    cur = node
    while isinstance(cur, (ast.Subscript, ast.Attribute)):
        cur = cur.value
    return cur.id if isinstance(cur, ast.Name) else None


def _coerce_raised_exception(obj: Any) -> BaseException:
    if isinstance(obj, BaseException):
        return obj
    if isinstance(obj, type) and issubclass(obj, BaseException):
        return obj()
    raise TypeError("exceptions must derive from BaseException")


def _apply_cmp(op: ast.cmpop, a: Any, b: Any) -> bool:
    if isinstance(op, ast.Eq):
        return bool(a == b)
    if isinstance(op, ast.NotEq):
        return bool(a != b)
    if isinstance(op, ast.Lt):
        return bool(a < b)
    if isinstance(op, ast.LtE):
        return bool(a <= b)
    if isinstance(op, ast.Gt):
        return bool(a > b)
    if isinstance(op, ast.GtE):
        return bool(a >= b)
    if isinstance(op, ast.Is):
        return a is b
    if isinstance(op, ast.IsNot):
        return a is not b
    if isinstance(op, ast.In):
        return bool(a in b)
    if isinstance(op, ast.NotIn):
        return bool(a not in b)
    raise InterpreterUnsupportedError(f"Unsupported comparison `{type(op).__name__}`.")
