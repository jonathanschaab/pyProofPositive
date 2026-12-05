"""Pure, step-capped AST/IR interpreter (and opt-in ``--allow-exec`` tracer) for SPRT."""

from __future__ import annotations

import ast
import math
import sys
from dataclasses import dataclass
from typing import Any

from guarantees.analyzer.backends.resources import _iter_size_bigo, infer_expr_complexity
from guarantees.analyzer.callgraph import CallGraph
from guarantees.analyzer.parser import ParsedFunction, ParsedModule
from guarantees.analyzer.scope import collect_target_names
from guarantees.analyzer.stubs import StubRegistry
from guarantees.complexity import BigO, O


class InterpreterUnsupportedError(RuntimeError):
    """Raised when the safe pure interpreter hits an unmodeled Python construct."""


class StepLimitExceededError(RuntimeError):
    """Raised when evaluation exceeds the hard ``max_steps`` safety budget."""


class _ReturnSignal(Exception):
    def __init__(self, value: Any) -> None:
        self.value = value


class _BreakSignal(Exception):
    pass


class _ContinueSignal(Exception):
    pass


@dataclass(frozen=True)
class SampleTrace:
    """Result of evaluating one concrete sample input."""

    result: Any
    ticks: int
    executed_complexity: BigO
    raised: str | None = None


_PURE_MATH = {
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

_PURE_BUILTINS = {
    "builtins.len": len,
    "builtins.abs": abs,
    "builtins.min": min,
    "builtins.max": max,
    "builtins.sum": sum,
    "builtins.all": all,
    "builtins.any": any,
    "builtins.sorted": sorted,
    "builtins.range": range,
    "builtins.enumerate": enumerate,
    "builtins.zip": zip,
    "builtins.reversed": reversed,
    "builtins.int": int,
    "builtins.float": float,
    "builtins.bool": bool,
    "builtins.str": str,
    "builtins.list": list,
    "builtins.tuple": tuple,
    "builtins.dict": dict,
    "builtins.set": set,
    "builtins.round": round,
    "builtins.pow": pow,
    "builtins.divmod": divmod,
    "builtins.ord": ord,
    "builtins.chr": chr,
}


def run_safe_sample(
    fn: ParsedFunction,
    mod: ParsedModule,
    inputs: dict[str, Any],
    size_map: dict[str, str],
    callgraph: CallGraph,
    stubs: StubRegistry,
    *,
    max_steps: int = 50_000,
) -> SampleTrace:
    """Evaluate ``fn`` on concrete ``inputs`` without running arbitrary Python ``exec``."""
    runner = _PureInterpreter(
        fn=fn,
        mod=mod,
        size_map=size_map,
        callgraph=callgraph,
        stubs=stubs,
        max_steps=max_steps,
    )
    env = {k: _shallow_copy_if_mutable(v) for k, v in inputs.items()}
    try:
        runner.exec_block(fn.node.body, env, BigO.constant())
        return SampleTrace(result=None, ticks=runner.ticks, executed_complexity=runner.max_bigo)
    except _ReturnSignal as sig:
        return SampleTrace(result=sig.value, ticks=runner.ticks, executed_complexity=runner.max_bigo)
    except (ZeroDivisionError, IndexError, KeyError, ValueError, TypeError, OverflowError) as exc:
        return SampleTrace(
            result=None,
            ticks=runner.ticks,
            executed_complexity=runner.max_bigo,
            raised=type(exc).__name__,
        )


def eval_predicate_safe(
    lam: ast.Lambda,
    inputs: dict[str, Any],
    fn: ParsedFunction,
    mod: ParsedModule,
    callgraph: CallGraph,
    stubs: StubRegistry,
    *,
    max_steps: int = 5_000,
) -> bool:
    """Evaluate a ``@requires`` lambda predicate safely on concrete inputs."""
    runner = _PureInterpreter(
        fn=fn,
        mod=mod,
        size_map={},
        callgraph=callgraph,
        stubs=stubs,
        max_steps=max_steps,
    )
    return bool(runner.eval_expr(lam.body, dict(inputs), BigO.constant()))


def run_exec_sample(
    fn: ParsedFunction,
    mod: ParsedModule,
    inputs: dict[str, Any],
    *,
    compiled_ns: dict[str, Any],
    max_steps: int = 50_000,
) -> SampleTrace:
    """Directly execute the user function when explicitly opted in via ``--allow-exec``."""
    del mod
    target_fn = compiled_ns.get(fn.name)
    if not callable(target_fn):
        raise InterpreterUnsupportedError(f"Function `{fn.name}` not found in executed module.")

    steps = 0

    def _tracer(frame: Any, event: str, arg: Any) -> Any:
        nonlocal steps
        del frame, arg
        if event == "line":
            steps += 1
            if steps > max_steps:
                raise StepLimitExceededError(f"Exceeded step limit {max_steps}.")
        return _tracer

    prev = sys.gettrace()
    args_copy = {k: _shallow_copy_if_mutable(v) for k, v in inputs.items()}
    try:
        sys.settrace(_tracer)
        res = target_fn(**args_copy)
        return SampleTrace(result=res, ticks=steps, executed_complexity=BigO.constant())
    except StepLimitExceededError:
        raise
    except Exception as exc:
        return SampleTrace(
            result=None, ticks=steps, executed_complexity=BigO.constant(), raised=type(exc).__name__
        )
    finally:
        sys.settrace(prev)


def compile_module_for_exec(mod: ParsedModule) -> dict[str, Any]:
    """Compile and populate an isolated namespace for ``--allow-exec`` SPRT sampling."""
    ns: dict[str, Any] = {"__name__": f"__guarantees_sprt_{mod.module_name}__"}
    code = compile(mod.source, mod.filename, "exec")
    exec(code, ns)  # noqa: S102 — gated strictly behind explicit --allow-exec opt-in
    return ns


def _shallow_copy_if_mutable(v: Any) -> Any:
    if isinstance(v, list):
        return list(v)
    if isinstance(v, dict):
        return dict(v)
    if isinstance(v, set):
        return set(v)
    return v


class _PureInterpreter:
    def __init__(
        self,
        *,
        fn: ParsedFunction,
        mod: ParsedModule,
        size_map: dict[str, str],
        callgraph: CallGraph,
        stubs: StubRegistry,
        max_steps: int,
        depth: int = 0,
    ) -> None:
        self.fn = fn
        self.mod = mod
        self.size_map = size_map
        self.callgraph = callgraph
        self.stubs = stubs
        self.max_steps = max_steps
        self.depth = depth
        self.ticks = 0
        self.max_bigo = BigO.constant()

    def _step(self, units: int = 1) -> None:
        self.ticks += units
        if self.ticks > self.max_steps:
            raise StepLimitExceededError(f"Interpreter exceeded {self.max_steps} ticks.")

    def _record_bigo(self, b: BigO) -> None:
        self.max_bigo = self.max_bigo.add(b)

    def exec_block(self, stmts: list[ast.stmt], env: dict[str, Any], loop_mult: BigO) -> None:
        for stmt in stmts:
            self._step()
            if isinstance(stmt, ast.Pass):
                continue
            if isinstance(stmt, ast.Expr):
                if isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str):
                    continue
                self.eval_expr(stmt.value, env, loop_mult)
            elif isinstance(stmt, ast.Assign):
                val = self.eval_expr(stmt.value, env, loop_mult)
                for tgt in stmt.targets:
                    self._assign(tgt, val, env, loop_mult)
            elif isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
                val = self.eval_expr(stmt.value, env, loop_mult)
                self._assign(stmt.target, val, env, loop_mult)
            elif isinstance(stmt, ast.AugAssign):
                rhs = self.eval_expr(stmt.value, env, loop_mult)
                if isinstance(stmt.target, ast.Name):
                    env[stmt.target.id] = _apply_binop(stmt.op, env[stmt.target.id], rhs)
                elif isinstance(stmt.target, ast.Subscript):
                    obj = self.eval_expr(stmt.target.value, env, loop_mult)
                    idx = self.eval_expr(stmt.target.slice, env, loop_mult)
                    obj[idx] = _apply_binop(stmt.op, obj[idx], rhs)
                else:
                    raise InterpreterUnsupportedError("Unsupported AugAssign target.")
            elif isinstance(stmt, ast.Return):
                val = self.eval_expr(stmt.value, env, loop_mult) if stmt.value is not None else None
                raise _ReturnSignal(val)
            elif isinstance(stmt, ast.Break):
                raise _BreakSignal()
            elif isinstance(stmt, ast.Continue):
                raise _ContinueSignal()
            elif isinstance(stmt, ast.If):
                if bool(self.eval_expr(stmt.test, env, loop_mult)):
                    self.exec_block(stmt.body, env, loop_mult)
                else:
                    self.exec_block(stmt.orelse, env, loop_mult)
            elif isinstance(stmt, ast.For):
                iterable = self.eval_expr(stmt.iter, env, loop_mult)
                iter_cls = _iter_size_bigo(stmt.iter, self.size_map)
                new_mult = loop_mult.mul(iter_cls)
                entered = False
                for item in iterable:
                    entered = True
                    self._step()
                    self._assign(stmt.target, item, env, new_mult)
                    try:
                        self.exec_block(stmt.body, env, new_mult)
                    except _ContinueSignal:
                        continue
                    except _BreakSignal:
                        break
                if entered:
                    self._record_bigo(new_mult)
            elif isinstance(stmt, ast.While):
                # Use `# decreases:` hint or linear default when entered
                anns = self.fn.loop_annotations.get(id(stmt))
                w_cls = O("n") if self.size_map else O("1")
                if anns and anns.decreases:
                    txt = anns.decreases[0].raw_expr
                    for pname, sv in self.size_map.items():
                        if pname in txt:
                            w_cls = O(sv)
                            break
                new_mult = loop_mult.mul(w_cls)
                iters = 0
                while bool(self.eval_expr(stmt.test, env, loop_mult)):
                    iters += 1
                    self._step()
                    try:
                        self.exec_block(stmt.body, env, new_mult)
                    except _ContinueSignal:
                        continue
                    except _BreakSignal:
                        break
                if iters > 0:
                    self._record_bigo(new_mult)
            elif isinstance(stmt, ast.Raise):
                raise ValueError("raised")
            else:
                raise InterpreterUnsupportedError(f"Unsupported statement `{type(stmt).__name__}`.")

    def _assign(self, tgt: ast.AST, val: Any, env: dict[str, Any], loop_mult: BigO) -> None:
        if isinstance(tgt, ast.Name):
            env[tgt.id] = val
        elif isinstance(tgt, (ast.Tuple, ast.List)):
            seq = list(val)
            if len(seq) != len(tgt.elts):
                raise ValueError("unpack mismatch")
            for sub_t, sub_v in zip(tgt.elts, seq):
                self._assign(sub_t, sub_v, env, loop_mult)
        elif isinstance(tgt, ast.Subscript):
            obj = self.eval_expr(tgt.value, env, loop_mult)
            idx = self.eval_expr(tgt.slice, env, loop_mult)
            obj[idx] = val
        else:
            raise InterpreterUnsupportedError(f"Unsupported target `{type(tgt).__name__}`.")

    def eval_expr(self, node: ast.AST, env: dict[str, Any], loop_mult: BigO) -> Any:
        self._step()
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.Name):
            if node.id in env:
                return env[node.id]
            raise InterpreterUnsupportedError(f"Unbound name `{node.id}`.")
        if isinstance(node, ast.UnaryOp):
            v = self.eval_expr(node.operand, env, loop_mult)
            if isinstance(node.op, ast.Not):
                return not v
            if isinstance(node.op, ast.USub):
                return -v
            if isinstance(node.op, ast.UAdd):
                return +v
            if isinstance(node.op, ast.Invert):
                return ~v
        if isinstance(node, ast.BinOp):
            l = self.eval_expr(node.left, env, loop_mult)
            r = self.eval_expr(node.right, env, loop_mult)
            return _apply_binop(node.op, l, r)
        if isinstance(node, ast.BoolOp):
            if isinstance(node.op, ast.And):
                res: Any = True
                for v in node.values:
                    res = self.eval_expr(v, env, loop_mult)
                    if not res:
                        return res
                return res
            res = False
            for v in node.values:
                res = self.eval_expr(v, env, loop_mult)
                if res:
                    return res
            return res
        if isinstance(node, ast.IfExp):
            if bool(self.eval_expr(node.test, env, loop_mult)):
                return self.eval_expr(node.body, env, loop_mult)
            return self.eval_expr(node.orelse, env, loop_mult)
        if isinstance(node, ast.Compare):
            left = self.eval_expr(node.left, env, loop_mult)
            for op, comp in zip(node.ops, node.comparators):
                right = self.eval_expr(comp, env, loop_mult)
                if isinstance(op, (ast.In, ast.NotIn)) and isinstance(right, (list, tuple, str)):
                    self._step(len(right))
                    cb = infer_expr_complexity(node, self.fn, self.mod, self.size_map, self.callgraph, self.stubs)
                    self._record_bigo(loop_mult.mul(cb.upper))
                if not _apply_cmp(op, left, right):
                    return False
                left = right
            return True
        if isinstance(node, ast.List):
            return [self.eval_expr(e, env, loop_mult) for e in node.elts]
        if isinstance(node, ast.Tuple):
            return tuple(self.eval_expr(e, env, loop_mult) for e in node.elts)
        if isinstance(node, ast.Set):
            return {self.eval_expr(e, env, loop_mult) for e in node.elts}
        if isinstance(node, ast.Dict):
            return {
                self.eval_expr(k, env, loop_mult): self.eval_expr(v, env, loop_mult)
                for k, v in zip(node.keys, node.values)
                if k is not None
            }
        if isinstance(node, ast.Subscript):
            obj = self.eval_expr(node.value, env, loop_mult)
            if isinstance(node.slice, ast.Slice):
                lo = self.eval_expr(node.slice.lower, env, loop_mult) if node.slice.lower else None
                hi = self.eval_expr(node.slice.upper, env, loop_mult) if node.slice.upper else None
                st = self.eval_expr(node.slice.step, env, loop_mult) if node.slice.step else None
                sliced = obj[lo:hi:st]
                self._step(len(sliced))
                return sliced
            idx = self.eval_expr(node.slice, env, loop_mult)
            return obj[idx]
        if isinstance(node, ast.ListComp):
            return list(self._eval_gen(node.elt, node.generators, 0, dict(env), loop_mult))
        if isinstance(node, ast.GeneratorExp):
            return list(self._eval_gen(node.elt, node.generators, 0, dict(env), loop_mult))
        if isinstance(node, ast.Call):
            assert self.mod.scope is not None
            ref = self.mod.scope.resolve_call(node.func, id(self.fn.node))
            args = [self.eval_expr(a, env, loop_mult) for a in node.args]
            kwargs = {kw.arg: self.eval_expr(kw.value, env, loop_mult) for kw in node.keywords if kw.arg}
            cb = infer_expr_complexity(node, self.fn, self.mod, self.size_map, self.callgraph, self.stubs)
            self._record_bigo(loop_mult.mul(cb.upper))
            if ref.canonical in _PURE_BUILTINS:
                if ref.canonical == "builtins.sorted" and args:
                    n = len(args[0])
                    self._step(int(n * math.log2(max(n, 2))))
                return _PURE_BUILTINS[ref.canonical](*args, **kwargs)
            if ref.canonical in _PURE_MATH:
                return _PURE_MATH[ref.canonical](*args, **kwargs)
            if isinstance(node.func, ast.Attribute):
                recv = self.eval_expr(node.func.value, env, loop_mult)
                mname = node.func.attr
                if isinstance(recv, list) and mname in ("append", "extend", "pop", "copy", "count", "index", "reverse", "sort", "clear"):
                    if mname == "sort":
                        n = len(recv)
                        self._step(int(n * math.log2(max(n, 2))))
                    return getattr(recv, mname)(*args, **kwargs)
                if isinstance(recv, dict) and mname in ("get", "keys", "values", "items", "copy", "pop", "update", "clear", "setdefault"):
                    return getattr(recv, mname)(*args, **kwargs)
                if isinstance(recv, set) and mname in ("add", "discard", "remove", "clear", "copy", "update"):
                    return getattr(recv, mname)(*args, **kwargs)
                if isinstance(recv, str) and mname in ("lower", "upper", "strip", "replace", "split", "join", "startswith", "endswith", "find", "isdigit", "isalpha"):
                    return getattr(recv, mname)(*args, **kwargs)
            if ref.local_func_node_id is not None and self.depth < 32:
                callee = self.mod.functions_by_id.get(ref.local_func_node_id)
                if callee is not None:
                    sub = _PureInterpreter(
                        fn=callee,
                        mod=self.mod,
                        size_map=self.size_map,
                        callgraph=self.callgraph,
                        stubs=self.stubs,
                        max_steps=self.max_steps - self.ticks,
                        depth=self.depth + 1,
                    )
                    pnames = callee.param_names()
                    cenv = {pnames[i]: args[i] for i in range(min(len(pnames), len(args)))}
                    cenv.update(kwargs)
                    try:
                        sub.exec_block(callee.node.body, cenv, loop_mult)
                        res = None
                    except _ReturnSignal as sig:
                        res = sig.value
                    self.ticks += sub.ticks
                    self._record_bigo(sub.max_bigo)
                    return res
            raise InterpreterUnsupportedError(f"Unsupported call `{ast.unparse(node)}` in pure interpreter.")
        raise InterpreterUnsupportedError(f"Unsupported expression `{type(node).__name__}`.")

    def _eval_gen(
        self,
        elt: ast.expr,
        gens: list[ast.comprehension],
        idx: int,
        env: dict[str, Any],
        loop_mult: BigO,
    ) -> list[Any]:
        if idx >= len(gens):
            return [self.eval_expr(elt, env, loop_mult)]
        gen = gens[idx]
        it = self.eval_expr(gen.iter, env, loop_mult)
        out: list[Any] = []
        for item in it:
            self._step()
            sub_env = dict(env)
            for name, _ in collect_target_names(gen.target):
                sub_env[name] = item
            if isinstance(gen.target, (ast.Tuple, ast.List)):
                self._assign(gen.target, item, sub_env, loop_mult)
            if all(bool(self.eval_expr(c, sub_env, loop_mult)) for c in gen.ifs):
                out.extend(self._eval_gen(elt, gens, idx + 1, sub_env, loop_mult))
        return out


def _apply_binop(op: ast.operator, a: Any, b: Any) -> Any:
    if isinstance(op, ast.Add):
        return a + b
    if isinstance(op, ast.Sub):
        return a - b
    if isinstance(op, ast.Mult):
        return a * b
    if isinstance(op, ast.Div):
        return a / b
    if isinstance(op, ast.FloorDiv):
        return a // b
    if isinstance(op, ast.Mod):
        return a % b
    if isinstance(op, ast.Pow):
        if isinstance(b, int) and b > 1024:
            raise StepLimitExceededError("Exponent too large.")
        return a**b
    if isinstance(op, ast.LShift):
        return a << b
    if isinstance(op, ast.RShift):
        return a >> b
    if isinstance(op, ast.BitAnd):
        return a & b
    if isinstance(op, ast.BitOr):
        return a | b
    if isinstance(op, ast.BitXor):
        return a ^ b
    raise InterpreterUnsupportedError(f"Unsupported binary operator `{type(op).__name__}`.")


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
        return a in b
    if isinstance(op, ast.NotIn):
        return a not in b
    raise InterpreterUnsupportedError(f"Unsupported comparison `{type(op).__name__}`.")
