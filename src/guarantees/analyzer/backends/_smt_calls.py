"""Call, builtin, container-method, quantifier, and contract encoding for Z3 SMT."""

from __future__ import annotations

import ast
from collections.abc import Mapping
from enum import Enum
from typing import Any

from guarantees.analyzer.backends.smt_expr import (
    EncodeContext,
    FloatObligation,
    SymVal,
    apply_canonical_uf,
    as_fp,
    canon_dict_key,
    canonical_uf,
    check_mutation_aliasing,
    collect_symval_origins,
    conjoin,
    elem_eq,
    encode_expr,
    encode_lambda_predicate,
    encode_returns_bounds,
    flatten_optional_type,
    fp64_sort,
    fp_val_from_python,
    gate_path_after_obligations,
    is_known_non_nan_fp,
    is_mutable_container_type,
    list_probe_nan_conflict,
    make_elem_symval,
    materialize_empty_dict,
    materialize_empty_list,
    may_trigger_nan_identity,
    merge_symvals,
    require_z3,
    truthy_bool,
    unwrap_opt,
    z3_sort_for_scalar,
)
from guarantees.analyzer.ir import (
    BOOL_T,
    EMPTY_DICT_T,
    EMPTY_LIST_T,
    FLOAT_T,
    INT_T,
    NONE_T,
    STR_T,
    BoolType,
    BytesType,
    DictType,
    EmptyDictType,
    EmptyListType,
    FloatType,
    FrozenSetType,
    IntType,
    ListType,
    NoneType,
    OptionalType,
    SetType,
    StaticType,
    StrType,
    TupleType,
    UnknownType,
    make_optional,
    parse_type_annotation,
    strict_types_compatible,
)
from guarantees.analyzer.cost_model import callback_kwargs_for
from guarantees.analyzer.lowering import (
    MUTATING_CONTAINER_METHODS,
    is_unbound_container_call,
)
from guarantees.analyzer.parser import ParsedFunction, ParsedModule
from guarantees.analyzer.results import ReasonCode, SourceLocation
from guarantees.specs import GuaranteeKind

_DOMAIN_GUARDED_MATH_STUBS = frozenset({"math.sqrt", "math.log", "math.log2", "math.isqrt"})
# CPython's minimum legal non-zero sys.set_int_max_str_digits threshold is 640
# decimal digits, permitting up to 10**640 - 1 and raising ValueError at 10**640.
_INT_STR_DIGITS_MIN_OVERFLOW = 10**640
_BUILTIN_TYPE_CANONICALS = {
    "builtins.bool": "bool",
    "builtins.int": "int",
    "builtins.float": "float",
    "builtins.str": "str",
    "builtins.bytes": "bytes",
    "builtins.list": "list",
    "builtins.dict": "dict",
    "builtins.tuple": "tuple",
    "builtins.set": "set",
    "builtins.frozenset": "frozenset",
    "builtins.object": "object",
}
_SPECIAL_BUILTINS = frozenset(
    {
        "builtins.all",
        "builtins.any",
        "builtins.len",
        "builtins.abs",
        "builtins.min",
        "builtins.max",
        "builtins.int",
        "builtins.bool",
        "builtins.float",
        "builtins.round",
        "builtins.isinstance",
        "builtins.list",
        "builtins.dict",
        "math.sqrt",
        "math.fabs",
        "math.isnan",
        "math.isinf",
        "math.isfinite",
        "math.log",
        "math.log2",
        "math.isqrt",
        "math.gcd",
        "math.floor",
        "math.ceil",
        "math.sin",
        "math.cos",
    }
)


def _record_type_error(
    ctx: EncodeContext,
    path_cond: Any,
    loc: SourceLocation,
    msg: str,
    branch_path: tuple[str, ...],
    env: Mapping[str, SymVal],
    *,
    reason_code: ReasonCode = ReasonCode.UNHANDLED_RAISE,
    trigger: Any = None,
) -> None:
    z3 = require_z3()
    ctx.record_obligation(
        exc_type="TypeError",
        reason_code=reason_code,
        path_cond=path_cond,
        trigger_cond=z3.BoolVal(True) if trigger is None else trigger,
        location=loc,
        message=msg,
        branch_path=branch_path,
        env=env,
    )


def _reject_starred_or_kw(
    node: ast.Call,
    ctx: EncodeContext,
    path_cond: Any,
    loc: SourceLocation,
    branch_path: tuple[str, ...],
    env: Mapping[str, SymVal],
    record_checks: bool,
    *,
    label: str,
    allow_kw: bool = False,
) -> bool:
    """Return True if the call has unsupported ``*args`` / ``**kwargs`` or disallowed keywords."""
    for a in node.args:
        if isinstance(a, ast.Starred):
            ctx.add_unsupported(
                ReasonCode.STAR_ARGS,
                f"Starred argument unpacking in `{ast.unparse(node)}` is unsupported in SMT.",
                a,
                "Pass explicit positional arguments.",
            )
            return True
    for kw in node.keywords:
        if kw.arg is None:
            ctx.add_unsupported(
                ReasonCode.STAR_ARGS,
                f"Keyword argument unpacking `**` in `{ast.unparse(node)}` is unsupported in SMT.",
                kw,
                "Pass explicit arguments without `**`.",
            )
            return True
    if node.keywords and not allow_kw:
        if record_checks and label in (
            "builtins.len",
            "builtins.abs",
            "builtins.bool",
            "builtins.float",
            "builtins.isinstance",
            "builtins.list",
            "math.sqrt",
            "math.fabs",
            "math.isnan",
            "math.isinf",
            "math.isfinite",
            "math.log",
            "math.log2",
            "math.isqrt",
            "math.gcd",
            "math.floor",
            "math.ceil",
            "math.sin",
            "math.cos",
            "dict.get",
            "list.copy",
            "dict.copy",
            "list.append",
            "list.extend",
            "list.pop",
            "list.insert",
            "list.remove",
            "list.clear",
            "list.reverse",
            "dict.clear",
            "dict.pop",
            "dict.popitem",
            "dict.setdefault",
        ):
            _record_type_error(
                ctx,
                path_cond,
                loc,
                f"TypeError: `{label}` takes no keyword arguments in `{ast.unparse(node)}`",
                branch_path,
                env,
            )
            return True
        ctx.add_unsupported(
            ReasonCode.UNSUPPORTED_CONSTRUCT,
            f"Keyword arguments to `{label}` in `{ast.unparse(node)}` are unsupported in SMT.",
            node,
            f"Call `{label}` using positional arguments only.",
        )
        return True
    return False


def _eval_args_seq(
    arg_nodes: list[ast.expr],
    env: dict[str, SymVal],
    ctx: EncodeContext,
    path_cond: Any,
    branch_path: tuple[str, ...],
    record_checks: bool,
    inline_fn_cb: Any,
) -> tuple[list[SymVal], Any] | None:
    cur_path = path_cond
    out: list[SymVal] = []
    for a in arg_nodes:
        before = len(ctx.obligations)
        sv = encode_expr(
            a,
            env,
            ctx,
            cur_path,
            branch_path=branch_path,
            record_checks=record_checks,
            inline_fn_cb=inline_fn_cb,
        )
        if sv is None:
            return None
        cur_path = gate_path_after_obligations(cur_path, ctx.obligations[before:])
        out.append(sv)
    return (out, cur_path)


def _resolve_call_safe(
    func_expr: ast.expr, env: Mapping[str, SymVal], ctx: EncodeContext
) -> tuple[str | None, bool, int | None, str]:
    """Resolve ``func_expr`` respecting local bindings and renamed SSA locals."""
    if isinstance(func_expr, ast.Name) and func_expr.id in env:
        return (None, True, None, "local")
    scope = ctx.module.scope
    if scope is None:
        return (None, False, None, "unknown")
    scope_id = id(ctx.caller.node)
    if scope_id not in scope.scopes:
        return (None, False, None, "unknown")
    ref = scope.resolve_call(func_expr, scope_id)
    return (ref.canonical, ref.is_shadowed_builtin, ref.local_func_node_id, ref.kind)


def encode_call(
    node: ast.Call,
    env: dict[str, SymVal],
    ctx: EncodeContext,
    path_cond: Any,
    branch_path: tuple[str, ...],
    record_checks: bool,
    inline_fn_cb: Any,
) -> SymVal | None:
    """Symbolically encode a Python function or method call expression."""
    loc = SourceLocation.from_node(ctx.filename, node)
    canon, is_shadowed, local_fn_id, ref_kind = _resolve_call_safe(node.func, env, ctx)

    # 1. Dynamic receiver container methods (works for renamed CFGs, unannotated locals, and expressions).
    if isinstance(node.func, ast.Attribute) and local_fn_id is None:
        recv_node = node.func.value
        attr = node.func.attr
        scope_id = (
            id(ctx.caller.node)
            if ctx.module.scope is not None and id(ctx.caller.node) in ctx.module.scope.scopes
            else None
        )
        if (
            not (isinstance(recv_node, ast.Name) and recv_node.id in env)
            and is_unbound_container_call(node, ctx.module, scope_id)
        ):
            return _encode_unbound_container_call(
                canon or f"{ast.unparse(recv_node)}.{attr}",
                node,
                env,
                ctx,
                path_cond,
                branch_path,
                record_checks,
                inline_fn_cb,
            )
        if ref_kind != "import" and not (
            isinstance(recv_node, ast.Name)
            and recv_node.id not in env
            and _is_module_or_class_ref(recv_node, ctx)
        ):
            return _encode_method_call(
                node, attr, env, ctx, path_cond, branch_path, record_checks, inline_fn_cb
            )

    # 2. Special-cased builtins and math functions (never fall through to permissive stubs!).
    if canon in _SPECIAL_BUILTINS and not is_shadowed:
        return _encode_special_builtin(
            canon, node, env, ctx, path_cond, branch_path, record_checks, inline_fn_cb
        )

    # 2b. builtins.str / builtins.repr (exact folding & canonical UFs before stub fallback).
    if (
        canon in ("builtins.str", "builtins.repr")
        and not is_shadowed
        and not node.keywords
        and not any(isinstance(a, ast.Starred) for a in node.args)
    ):
        if canon == "builtins.str" and len(node.args) == 0:
            z3 = require_z3()
            return SymVal(typ=STR_T, val=z3.StringVal(""), length=z3.IntVal(0))
        if len(node.args) == 1:
            return _encode_str_repr_call(
                canon, node, env, ctx, path_cond, branch_path, record_checks, inline_fn_cb
            )

    # 3. Same-module or workspace function call
    callee: ParsedFunction | None = None
    callee_mod: ParsedModule = ctx.module
    if local_fn_id is not None:
        callee = ctx.module.functions_by_id.get(local_fn_id)
    elif canon is not None and ctx.workspace_funcs is not None:
        hit = ctx.workspace_funcs.get(canon)
        if hit is not None:
            callee, callee_mod = hit

    if callee is not None:
        if _reject_starred_or_kw(
            node, ctx, path_cond, loc, branch_path, env, record_checks, label=callee.qualname, allow_kw=True
        ):
            return None
        eval_res = _eval_call_args_and_kwargs(
            node, env, ctx, path_cond, branch_path, record_checks, inline_fn_cb
        )
        if eval_res is None:
            return None
        pos_svs, kw_svs, cur_path, pos_nodes, kw_nodes = eval_res
        is_inline = (
            inline_fn_cb is not None
            and callee.is_private
            and not callee.has_guarantees
            and ctx.inline_depth < ctx.inline_limit
        )
        bound_res = bind_sym_args(
            callee,
            pos_svs,
            kw_svs,
            node,
            ctx,
            cur_path,
            branch_path,
            record_checks,
            env=env,
            allow_unannotated=is_inline,
            skip_receiver=callee.has_implicit_receiver(),
            pos_nodes=pos_nodes,
            kw_nodes=kw_nodes,
            callee_mod=callee_mod,
        )
        if bound_res is None:
            return None
        bound, arg_node_map, bind_path = bound_res
        if is_inline:
            return inline_fn_cb(
                callee,
                callee_mod,
                bound,
                arg_node_map,
                env,
                node,
                bind_path,
                branch_path,
                record_checks,
            )
        if callee.has_guarantees:
            return summarize_contract_call(
                callee,
                bound,
                node,
                ctx,
                bind_path,
                branch_path,
                record_checks,
                caller_env=env,
                arg_node_map=arg_node_map,
                callee_mod=callee_mod,
            )
        ctx.add_unsupported(
            ReasonCode.MISSING_CALLEE_SPEC,
            f"Call `{ast.unparse(node)}` targets unannotated function `{callee.qualname}`.",
            node,
            f"Annotate `{callee.qualname}` with `@requires`/`@ensures`/`@returns`/`@no_raise` or make it private.",
        )
        return None

    # 4. External stub contract summarization
    stub = None if is_shadowed else ctx.stubs.lookup(canon)
    if stub is not None:
        if any(g.kind is GuaranteeKind.IMPURE for g in stub.function.guarantees):
            ctx.add_unsupported(
                ReasonCode.UNSUPPORTED_CONSTRUCT,
                f"Impure call `{ast.unparse(node)}` cannot be summarized without a mutation rule.",
                node,
                "Avoid unmodeled in-place mutating calls inside SMT-verified expressions.",
            )
            return None
        if _reject_starred_or_kw(
            node,
            ctx,
            path_cond,
            loc,
            branch_path,
            env,
            record_checks,
            label=stub.canonical_name,
            allow_kw=True,
        ):
            return None
        cb_names = callback_kwargs_for(stub.canonical_name)
        cb_kw = next(
            (
                kw
                for kw in node.keywords
                if kw.arg in cb_names
                and not (isinstance(kw.value, ast.Constant) and kw.value.value is None)
            ),
            None,
        )
        if cb_kw is not None:
            ctx.add_unsupported(
                ReasonCode.UNSUPPORTED_CONSTRUCT,
                f"Callback keyword `{cb_kw.arg}=` in `{ast.unparse(node)}` invokes caller-supplied code "
                "outside the stub contract.",
                cb_kw,
                f"Remove the `{cb_kw.arg}=` callback or verify it with an explicit loop.",
            )
            return None
        eval_res = _eval_call_args_and_kwargs(
            node, env, ctx, path_cond, branch_path, record_checks, inline_fn_cb
        )
        if eval_res is None:
            return None
        pos_svs, kw_svs, cur_path, pos_nodes, kw_nodes = eval_res
        bound_res = bind_sym_args(
            stub.function,
            pos_svs,
            kw_svs,
            node,
            ctx,
            cur_path,
            branch_path,
            record_checks,
            env=env,
            allow_unannotated=False,
            skip_receiver=stub.function.has_implicit_receiver(),
            pos_nodes=pos_nodes,
            kw_nodes=kw_nodes,
            callee_mod=None,
            arity_mismatch=ArityMismatchPolicy.UNSUPPORTED,
        )
        if bound_res is None:
            return None
        bound, arg_node_map, bind_path = bound_res
        return summarize_contract_call(
            stub.function,
            bound,
            node,
            ctx,
            bind_path,
            branch_path,
            record_checks,
            caller_env=env,
            arg_node_map=arg_node_map,
            stub_name=stub.canonical_name,
        )

    ctx.add_unsupported(
        ReasonCode.UNSUPPORTED_CONSTRUCT,
        f"Call `{ast.unparse(node)}` lacks an SMT model or summary contract.",
        node,
        "Add @requires/@ensures/@returns annotations or a `.guarantees.pyi` stub.",
    )
    return None


def _is_module_or_class_ref(name_node: ast.Name, ctx: EncodeContext) -> bool:
    scope = ctx.module.scope
    if scope is None:
        return False
    sid = id(ctx.caller.node)
    if sid not in scope.scopes:
        return False
    ref = scope.resolve_name(name_node.id, sid)
    return ref.kind in ("import", "builtin", "global") and name_node.id not in scope.immutable_constants


def _eval_call_args_and_kwargs(
    node: ast.Call,
    env: dict[str, SymVal],
    ctx: EncodeContext,
    path_cond: Any,
    branch_path: tuple[str, ...],
    record_checks: bool,
    inline_fn_cb: Any,
) -> tuple[list[SymVal], dict[str, SymVal], Any, list[ast.expr], dict[str, ast.expr]] | None:
    cur_path = path_cond
    pos_svs: list[SymVal] = []
    pos_nodes: list[ast.expr] = []
    for a in node.args:
        before = len(ctx.obligations)
        sv = encode_expr(
            a,
            env,
            ctx,
            cur_path,
            branch_path=branch_path,
            record_checks=record_checks,
            inline_fn_cb=inline_fn_cb,
        )
        if sv is None:
            return None
        cur_path = gate_path_after_obligations(cur_path, ctx.obligations[before:])
        pos_svs.append(sv)
        pos_nodes.append(a)
    kw_svs: dict[str, SymVal] = {}
    kw_nodes: dict[str, ast.expr] = {}
    for kw in node.keywords:
        assert kw.arg is not None
        before = len(ctx.obligations)
        sv = encode_expr(
            kw.value,
            env,
            ctx,
            cur_path,
            branch_path=branch_path,
            record_checks=record_checks,
            inline_fn_cb=inline_fn_cb,
        )
        if sv is None:
            return None
        cur_path = gate_path_after_obligations(cur_path, ctx.obligations[before:])
        kw_svs[kw.arg] = sv
        kw_nodes[kw.arg] = kw.value
    return (pos_svs, kw_svs, cur_path, pos_nodes, kw_nodes)


def _encode_unbound_container_call(
    canon: str,
    node: ast.Call,
    env: dict[str, SymVal],
    ctx: EncodeContext,
    path_cond: Any,
    branch_path: tuple[str, ...],
    record_checks: bool,
    inline_fn_cb: Any,
) -> SymVal | None:
    loc = SourceLocation.from_node(ctx.filename, node)
    method = canon.rsplit(".", 1)[-1]
    if not node.args or isinstance(node.args[0], ast.Starred):
        if not node.args and record_checks:
            _record_type_error(
                ctx,
                path_cond,
                loc,
                f"TypeError: `{canon}` missing receiver argument",
                branch_path,
                env,
            )
            return None
        ctx.add_unsupported(
            ReasonCode.UNSUPPORTED_CONSTRUCT,
            f"Unbound container call `{ast.unparse(node)}` is unsupported in SMT.",
            node,
            f"Call `.{method}(...)` directly on the container variable.",
        )
        return None
    recv_node = node.args[0]
    synth = ast.Call(
        func=ast.Attribute(value=recv_node, attr=method, ctx=ast.Load()),
        args=node.args[1:],
        keywords=node.keywords,
    )
    ast.copy_location(synth, node)
    ast.copy_location(synth.func, node.func)
    return _encode_method_call(
        synth, method, env, ctx, path_cond, branch_path, record_checks, inline_fn_cb
    )


def _encode_method_call(
    node: ast.Call,
    attr: str,
    env: dict[str, SymVal],
    ctx: EncodeContext,
    path_cond: Any,
    branch_path: tuple[str, ...],
    record_checks: bool,
    inline_fn_cb: Any,
) -> SymVal | None:
    z3 = require_z3()
    assert isinstance(node.func, ast.Attribute)
    loc = SourceLocation.from_node(ctx.filename, node)
    recv_node = node.func.value
    before_r = len(ctx.obligations)
    recv_sv = encode_expr(
        recv_node,
        env,
        ctx,
        path_cond,
        branch_path=branch_path,
        record_checks=record_checks,
        inline_fn_cb=inline_fn_cb,
    )
    if recv_sv is None:
        return None
    cur_path = gate_path_after_obligations(path_cond, ctx.obligations[before_r:])
    rtyp = flatten_optional_type(recv_sv.typ)

    if isinstance(rtyp, NoneType):
        if record_checks:
            ctx.record_obligation(
                exc_type="AttributeError",
                reason_code=ReasonCode.NONE_DEREFERENCE,
                path_cond=cur_path,
                trigger_cond=z3.BoolVal(True),
                location=loc,
                message=f"AttributeError: NoneType has no attribute `{attr}`",
                branch_path=branch_path,
                env=env,
            )
        return None
    was_optional = False
    if isinstance(rtyp, OptionalType):
        if record_checks:
            ctx.record_obligation(
                exc_type="AttributeError",
                reason_code=ReasonCode.NONE_DEREFERENCE,
                path_cond=cur_path,
                trigger_cond=recv_sv.is_none,
                location=loc,
                message=f"possible None dereference calling `.{attr}()` on line {loc.line}",
                branch_path=branch_path,
                env=env,
            )
        cur_path = conjoin(cur_path, z3.Not(recv_sv.is_none))
        recv_sv = unwrap_opt(recv_sv)
        rtyp = recv_sv.typ
        was_optional = True

    # Non-mutating container methods
    if isinstance(rtyp, (DictType, EmptyDictType)):
        if attr == "get":
            return _encode_dict_get(
                recv_sv, node, env, ctx, cur_path, branch_path, record_checks, inline_fn_cb
            )
        if attr == "copy":
            if _reject_starred_or_kw(
                node, ctx, cur_path, loc, branch_path, env, record_checks, label="dict.copy"
            ):
                return None
            if node.args:
                if record_checks:
                    _record_type_error(
                        ctx,
                        cur_path,
                        loc,
                        f"TypeError: dict.copy() takes no arguments ({len(node.args)} given)",
                        branch_path,
                        env,
                    )
                return None
            return SymVal(
                typ=rtyp,
                val=recv_sv.val,
                has_key=recv_sv.has_key,
                length=recv_sv.length,
                alias_origins=ctx.fresh_alloc_origin("copy"),
            )

    if isinstance(rtyp, (ListType, EmptyListType)) and attr == "copy":
        if _reject_starred_or_kw(
            node, ctx, cur_path, loc, branch_path, env, record_checks, label="list.copy"
        ):
            return None
        if node.args:
            if record_checks:
                _record_type_error(
                    ctx,
                    cur_path,
                    loc,
                    f"TypeError: list.copy() takes no arguments ({len(node.args)} given)",
                    branch_path,
                    env,
                )
            return None
        return SymVal(
            typ=rtyp,
            val=recv_sv.val,
            length=recv_sv.length,
            alias_origins=ctx.fresh_alloc_origin("copy"),
        )

    # Mutating container methods
    if attr in MUTATING_CONTAINER_METHODS and isinstance(
        rtyp, (ListType, EmptyListType, DictType, EmptyDictType)
    ):
        return _encode_mutating_container_method(
            recv_node,
            recv_sv,
            was_optional,
            attr,
            node,
            env,
            ctx,
            cur_path,
            branch_path,
            record_checks,
            inline_fn_cb,
        )

    ctx.add_unsupported(
        ReasonCode.UNSUPPORTED_CONSTRUCT,
        f"Method call `{ast.unparse(node)}` lacks an SMT model.",
        node,
        "Rewrite using modeled container operations or an annotated helper.",
    )
    return None


def _encode_dict_get(
    dsv: SymVal,
    node: ast.Call,
    env: dict[str, SymVal],
    ctx: EncodeContext,
    path_cond: Any,
    branch_path: tuple[str, ...],
    record_checks: bool,
    inline_fn_cb: Any,
) -> SymVal | None:
    z3 = require_z3()
    loc = SourceLocation.from_node(ctx.filename, node)
    if _reject_starred_or_kw(
        node, ctx, path_cond, loc, branch_path, env, record_checks, label="dict.get"
    ):
        return None
    if len(node.args) not in (1, 2):
        if record_checks:
            _record_type_error(
                ctx,
                path_cond,
                loc,
                f"TypeError: dict.get() takes 1 or 2 arguments ({len(node.args)} given)",
                branch_path,
                env,
            )
        return None
    eval_res = _eval_args_seq(
        node.args, env, ctx, path_cond, branch_path, record_checks, inline_fn_cb
    )
    if eval_res is None:
        return None
    args_sv, cur_path = eval_res
    ksv = args_sv[0]
    def_sv = args_sv[1] if len(args_sv) == 2 else SymVal(typ=NONE_T, val=None, is_none=z3.BoolVal(True))

    if isinstance(ksv.typ, (ListType, DictType, EmptyListType, EmptyDictType)):
        if record_checks:
            _record_type_error(
                ctx,
                cur_path,
                loc,
                f"TypeError: unhashable dict key in `{ast.unparse(node)}`",
                branch_path,
                env,
            )
        return None
    if isinstance(dsv.typ, EmptyDictType):
        return def_sv
    assert isinstance(dsv.typ, DictType) and dsv.has_key is not None
    if ksv.typ != dsv.typ.key:
        ctx.add_unsupported(
            ReasonCode.UNSUPPORTED_CONSTRUCT,
            f"Key type mismatch in `{ast.unparse(node)}`.",
            node,
            "Match dict.get() key type to the dictionary annotation.",
        )
        return None
    if isinstance(dsv.typ.key, FloatType) and not is_known_non_nan_fp(node.args[0]):
        ctx.add_unsupported(
            ReasonCode.UNSUPPORTED_CONSTRUCT,
            f"Float dict key in `{ast.unparse(node)}` may be NaN; identity hashing is unsupported.",
            node.args[0],
            "Use int, str, bool, or constant non-NaN float dict keys.",
        )
        return None
    ck = canon_dict_key(dsv.typ.key, ksv.val)
    has = z3.Select(dsv.has_key, ck)
    val_sv = make_elem_symval(dsv.typ.val, z3.Select(dsv.val, ck))
    merged = merge_symvals(has, val_sv, def_sv)
    if merged is None:
        ctx.add_unsupported(
            ReasonCode.UNSUPPORTED_CONSTRUCT,
            f"Default value in `{ast.unparse(node)}` has incompatible type with dictionary values.",
            node,
            "Match the default argument type to the dict value type (or `None`).",
        )
    return merged


def _store_mutated_receiver(
    env: dict[str, SymVal], cname: str, updated: SymVal, was_optional: bool
) -> None:
    z3 = require_z3()
    if was_optional:
        env[cname] = SymVal(
            typ=make_optional(updated.typ),
            val=updated.val,
            length=updated.length,
            has_key=updated.has_key,
            is_none=z3.BoolVal(False),
            tuple_elems=updated.tuple_elems,
            alias_origins=updated.alias_origins,
        )
    else:
        env[cname] = updated


def _encode_mutating_container_method(
    recv_node: ast.expr,
    cur: SymVal,
    was_optional: bool,
    attr: str,
    node: ast.Call,
    env: dict[str, SymVal],
    ctx: EncodeContext,
    path_cond: Any,
    branch_path: tuple[str, ...],
    record_checks: bool,
    inline_fn_cb: Any,
) -> SymVal | None:
    z3 = require_z3()
    loc = SourceLocation.from_node(ctx.filename, node)
    if not ctx.allow_side_effects or not isinstance(recv_node, ast.Name) or recv_node.id not in env:
        ctx.add_unsupported(
            ReasonCode.UNSUPPORTED_CONSTRUCT,
            f"Mutating call `{ast.unparse(node)}` cannot be tracked inside this expression context.",
            node,
            "Lift the mutating method call into its own top-level statement on a named variable.",
        )
        return None

    cname = recv_node.id
    alias_hint = check_mutation_aliasing(cname, env[cname], env, loc, ctx)
    if alias_hint is not None:
        ctx.add_unsupported_loc(
            alias_hint.code, alias_hint.message, alias_hint.location, alias_hint.suggestion
        )
        return None

    none_sv = SymVal(typ=NONE_T, val=None, is_none=z3.BoolVal(True))
    is_list = isinstance(cur.typ, (ListType, EmptyListType))
    kind_label = f"{'list' if is_list else 'dict'}.{attr}"
    if _reject_starred_or_kw(
        node, ctx, path_cond, loc, branch_path, env, record_checks, label=kind_label
    ):
        return None

    eval_res = _eval_args_seq(
        node.args, env, ctx, path_cond, branch_path, record_checks, inline_fn_cb
    )
    if eval_res is None:
        return None
    args_sv, cur_path = eval_res

    if is_list:
        return _apply_list_mutation(
            cname, cur, was_optional, attr, args_sv, node, env, ctx, cur_path, branch_path, record_checks, none_sv
        )
    return _apply_dict_mutation(
        cname, cur, was_optional, attr, args_sv, node, env, ctx, cur_path, branch_path, record_checks, none_sv
    )


def _apply_list_mutation(
    cname: str,
    cur: SymVal,
    was_optional: bool,
    attr: str,
    args_sv: list[SymVal],
    node: ast.Call,
    env: dict[str, SymVal],
    ctx: EncodeContext,
    cur_path: Any,
    branch_path: tuple[str, ...],
    record_checks: bool,
    none_sv: SymVal,
) -> SymVal | None:
    z3 = require_z3()
    loc = SourceLocation.from_node(ctx.filename, node)

    if attr == "append":
        if len(args_sv) != 1:
            if record_checks:
                _record_type_error(
                    ctx, cur_path, loc, f"TypeError: list.append() takes 1 argument ({len(args_sv)} given)", branch_path, env
                )
            return None
        item = args_sv[0]
        if isinstance(cur.typ, EmptyListType):
            promoted = materialize_empty_list(cur, item.typ)
            if promoted is None:
                ctx.add_unsupported(
                    ReasonCode.UNSUPPORTED_CONSTRUCT,
                    f"Cannot append non-scalar element in `{ast.unparse(node)}`.",
                    node,
                    "Use homogeneous scalar list elements.",
                )
                return None
            cur = promoted
        assert isinstance(cur.typ, ListType)
        if item.typ != cur.typ.elem:
            ctx.add_unsupported(
                ReasonCode.UNSUPPORTED_CONSTRUCT,
                f"Element type mismatch in `{ast.unparse(node)}`.",
                node,
                "Annotate the list with a matching element type.",
            )
            return None
        updated = SymVal(
            typ=cur.typ,
            val=z3.Store(cur.val, cur.length, item.val),
            length=cur.length + 1,
            alias_origins=cur.alias_origins,
        )
        _store_mutated_receiver(env, cname, updated, was_optional)
        return none_sv

    if attr == "clear":
        if args_sv:
            if record_checks:
                _record_type_error(
                    ctx, cur_path, loc, f"TypeError: list.clear() takes no arguments ({len(args_sv)} given)", branch_path, env
                )
            return None
        if isinstance(cur.typ, EmptyListType):
            return none_sv
        assert isinstance(cur.typ, ListType)
        updated = SymVal(
            typ=cur.typ,
            val=cur.val,
            length=z3.IntVal(0),
            alias_origins=cur.alias_origins,
        )
        _store_mutated_receiver(env, cname, updated, was_optional)
        return none_sv

    if attr == "pop":
        if len(args_sv) > 1:
            if record_checks:
                _record_type_error(
                    ctx, cur_path, loc, f"TypeError: list.pop() takes at most 1 argument ({len(args_sv)} given)", branch_path, env
                )
            return None
        idx_arg: SymVal | None = None
        if len(args_sv) == 1:
            unw = _unwrap_non_none(
                args_sv[0], "list.pop", node, env, ctx, cur_path, branch_path, record_checks
            )
            if unw is None:
                return None
            idx_arg, cur_path = unw
            if isinstance(idx_arg.typ, BoolType):
                idx_arg = SymVal(
                    typ=INT_T, val=z3.If(idx_arg.val, z3.IntVal(1), z3.IntVal(0))
                )
            if not isinstance(idx_arg.typ, IntType):
                if record_checks:
                    _record_type_error(
                        ctx,
                        cur_path,
                        loc,
                        f"TypeError: list.pop() index must be int in `{ast.unparse(node)}`",
                        branch_path,
                        env,
                    )
                return None
        if isinstance(cur.typ, EmptyListType):
            if record_checks:
                ctx.record_obligation(
                    exc_type="IndexError",
                    reason_code=ReasonCode.INDEX_OUT_OF_BOUNDS,
                    path_cond=cur_path,
                    trigger_cond=z3.BoolVal(True),
                    location=loc,
                    message=f"IndexError: pop from empty list on line {loc.line}",
                    branch_path=branch_path,
                    env=env,
                )
            return None
        assert isinstance(cur.typ, ListType)
        if not args_sv:
            if record_checks:
                ctx.record_obligation(
                    exc_type="IndexError",
                    reason_code=ReasonCode.INDEX_OUT_OF_BOUNDS,
                    path_cond=cur_path,
                    trigger_cond=(cur.length == 0),
                    location=loc,
                    message=f"IndexError: pop from empty list on line {loc.line}",
                    branch_path=branch_path,
                    env=env,
                )
            ret = make_elem_symval(cur.typ.elem, z3.Select(cur.val, cur.length - 1))
            updated = SymVal(
                typ=cur.typ,
                val=cur.val,
                length=cur.length - 1,
                alias_origins=cur.alias_origins,
            )
            _store_mutated_receiver(env, cname, updated, was_optional)
            return ret
        assert idx_arg is not None
        idx = idx_arg.val
        if record_checks:
            oob = z3.Or(idx < -cur.length, idx >= cur.length)
            ctx.record_obligation(
                exc_type="IndexError",
                reason_code=ReasonCode.INDEX_OUT_OF_BOUNDS,
                path_cond=cur_path,
                trigger_cond=oob,
                location=loc,
                message=f"IndexError: pop index out of range on line {loc.line}",
                branch_path=branch_path,
                env=env,
            )
        eff = z3.If(idx < 0, cur.length + idx, idx)
        ret = make_elem_symval(cur.typ.elem, z3.Select(cur.val, eff))
        esort = z3_sort_for_scalar(cur.typ.elem)
        fresh_arr = z3.Array(ctx.fresh_name("popped"), z3.IntSort(), esort)
        ctx.record_abstract_source(
            f"list.{attr}",
            loc,
            f"list.{attr} replaces backing elements with an unconstrained array",
        )
        updated = SymVal(
            typ=cur.typ,
            val=fresh_arr,
            length=cur.length - 1,
            alias_origins=cur.alias_origins,
        )
        _store_mutated_receiver(env, cname, updated, was_optional)
        return ret

    if attr in ("reverse", "sort"):
        if args_sv:
            if record_checks:
                _record_type_error(
                    ctx, cur_path, loc, f"TypeError: list.{attr}() takes no positional arguments", branch_path, env
                )
            return None
        if isinstance(cur.typ, EmptyListType):
            return none_sv
        assert isinstance(cur.typ, ListType)
        esort = z3_sort_for_scalar(cur.typ.elem)
        fresh_arr = z3.Array(ctx.fresh_name(attr), z3.IntSort(), esort)
        ctx.record_abstract_source(
            f"list.{attr}",
            loc,
            f"list.{attr} replaces backing elements with an unconstrained array",
        )
        updated = SymVal(
            typ=cur.typ,
            val=fresh_arr,
            length=cur.length,
            alias_origins=cur.alias_origins,
        )
        _store_mutated_receiver(env, cname, updated, was_optional)
        return none_sv

    if attr == "extend":
        if len(args_sv) != 1:
            if record_checks:
                _record_type_error(
                    ctx, cur_path, loc, f"TypeError: list.extend() takes 1 argument ({len(args_sv)} given)", branch_path, env
                )
            return None
        other = args_sv[0]
        if isinstance(other.typ, EmptyListType):
            return none_sv
        if isinstance(other.typ, ListType):
            if isinstance(cur.typ, EmptyListType):
                promoted = materialize_empty_list(cur, other.typ.elem)
                if promoted is None:
                    return None
                cur = promoted
            assert isinstance(cur.typ, ListType)
            if other.typ.elem != cur.typ.elem:
                ctx.add_unsupported(
                    ReasonCode.UNSUPPORTED_CONSTRUCT,
                    f"Element type mismatch in `{ast.unparse(node)}`.",
                    node,
                    "Extend only with a list of identical element type.",
                )
                return None
            esort = z3_sort_for_scalar(cur.typ.elem)
            fresh_arr = z3.Array(ctx.fresh_name("ext"), z3.IntSort(), esort)
            ctx.record_abstract_source(
                f"list.{attr}",
                loc,
                f"list.{attr} replaces backing elements with an unconstrained array",
            )
            updated = SymVal(
                typ=cur.typ,
                val=fresh_arr,
                length=cur.length + other.length,
                alias_origins=cur.alias_origins,
            )
            _store_mutated_receiver(env, cname, updated, was_optional)
            return none_sv
        if isinstance(other.typ, (IntType, FloatType, BoolType, NoneType)):
            if record_checks:
                _record_type_error(
                    ctx, cur_path, loc, f"TypeError: object is not iterable in `{ast.unparse(node)}`", branch_path, env
                )
            return None

    if attr == "insert":
        if len(args_sv) != 2:
            if record_checks:
                _record_type_error(
                    ctx, cur_path, loc, f"TypeError: list.insert() takes 2 arguments ({len(args_sv)} given)", branch_path, env
                )
            return None
        idx_sv, item = args_sv
        unw = _unwrap_non_none(
            idx_sv, "list.insert", node, env, ctx, cur_path, branch_path, record_checks
        )
        if unw is None:
            return None
        idx_sv, cur_path = unw
        if isinstance(idx_sv.typ, BoolType):
            idx_sv = SymVal(typ=INT_T, val=z3.If(idx_sv.val, z3.IntVal(1), z3.IntVal(0)))
        if not isinstance(idx_sv.typ, IntType):
            if record_checks:
                _record_type_error(
                    ctx, cur_path, loc, f"TypeError: list.insert() index must be int", branch_path, env
                )
            return None
        if isinstance(cur.typ, EmptyListType):
            promoted = materialize_empty_list(cur, item.typ)
            if promoted is None:
                return None
            cur = promoted
        assert isinstance(cur.typ, ListType)
        if item.typ != cur.typ.elem:
            ctx.add_unsupported(
                ReasonCode.UNSUPPORTED_CONSTRUCT,
                f"Element type mismatch in `{ast.unparse(node)}`.",
                node,
                "Insert elements matching the list annotation.",
            )
            return None
        esort = z3_sort_for_scalar(cur.typ.elem)
        fresh_arr = z3.Array(ctx.fresh_name("ins"), z3.IntSort(), esort)
        ctx.record_abstract_source(
            f"list.{attr}",
            loc,
            f"list.{attr} replaces backing elements with an unconstrained array",
        )
        updated = SymVal(
            typ=cur.typ,
            val=fresh_arr,
            length=cur.length + 1,
            alias_origins=cur.alias_origins,
        )
        _store_mutated_receiver(env, cname, updated, was_optional)
        return none_sv

    if attr == "remove":
        if len(args_sv) != 1:
            if record_checks:
                _record_type_error(
                    ctx, cur_path, loc, f"TypeError: list.remove() takes 1 argument ({len(args_sv)} given)", branch_path, env
                )
            return None
        if isinstance(cur.typ, EmptyListType):
            if record_checks:
                ctx.record_obligation(
                    exc_type="ValueError",
                    reason_code=ReasonCode.DOMAIN_ERROR,
                    path_cond=cur_path,
                    trigger_cond=z3.BoolVal(True),
                    location=loc,
                    message=f"ValueError: list.remove(x): x not in empty list on line {loc.line}",
                    branch_path=branch_path,
                    env=env,
                )
            return None
        assert isinstance(cur.typ, ListType)
        item = args_sv[0]
        if item.typ != cur.typ.elem:
            ctx.add_unsupported(
                ReasonCode.UNSUPPORTED_CONSTRUCT,
                f"Element type mismatch in `{ast.unparse(node)}`.",
                node,
                "Match list.remove() argument type to list elements.",
            )
            return None
        if isinstance(cur.typ.elem, FloatType) and may_trigger_nan_identity(
            list_probe_nan_conflict(cur, item, ctx, probe_node=node.args[0]),
            cur_path,
            ctx,
        ):
            ctx.add_unsupported(
                ReasonCode.UNSUPPORTED_CONSTRUCT,
                f"Float `list.remove()` in `{ast.unparse(node)}` may compare NaN values "
                "where Python identity short-circuiting differs from IEEE-754 `==`.",
                node,
                "Prove the removed value or list elements are non-NaN (e.g. `@requires(lambda x: not math.isnan(x))`).",
            )
            return None
        ridx = z3.Int(ctx.fresh_name("rem_idx"))
        present = z3.Exists(
            [ridx],
            z3.And(
                ridx >= 0,
                ridx < cur.length,
                elem_eq(cur.typ.elem, z3.Select(cur.val, ridx), item.val),
            ),
        )
        if record_checks:
            ctx.record_obligation(
                exc_type="ValueError",
                reason_code=ReasonCode.DOMAIN_ERROR,
                path_cond=cur_path,
                trigger_cond=z3.Not(present),
                location=loc,
                message=f"ValueError: list.remove(x): x may not be in list on line {loc.line}",
                branch_path=branch_path,
                env=env,
            )
        esort = z3_sort_for_scalar(cur.typ.elem)
        fresh_arr = z3.Array(ctx.fresh_name("rem"), z3.IntSort(), esort)
        ctx.record_abstract_source(
            f"list.{attr}",
            loc,
            f"list.{attr} replaces backing elements with an unconstrained array",
        )
        updated = SymVal(
            typ=cur.typ,
            val=fresh_arr,
            length=cur.length - 1,
            alias_origins=cur.alias_origins,
        )
        _store_mutated_receiver(env, cname, updated, was_optional)
        return none_sv

    ctx.add_unsupported(
        ReasonCode.UNSUPPORTED_CONSTRUCT,
        f"List mutator `{ast.unparse(node)}` is outside exact SMT modeling.",
        node,
        "Rewrite using append, clear, pop, extend, insert, remove, sort, or reverse.",
    )
    return None


def _apply_dict_mutation(
    cname: str,
    cur: SymVal,
    was_optional: bool,
    attr: str,
    args_sv: list[SymVal],
    node: ast.Call,
    env: dict[str, SymVal],
    ctx: EncodeContext,
    cur_path: Any,
    branch_path: tuple[str, ...],
    record_checks: bool,
    none_sv: SymVal,
) -> SymVal | None:
    z3 = require_z3()
    loc = SourceLocation.from_node(ctx.filename, node)

    if attr == "clear":
        if args_sv:
            if record_checks:
                _record_type_error(
                    ctx, cur_path, loc, f"TypeError: dict.clear() takes no arguments ({len(args_sv)} given)", branch_path, env
                )
            return None
        if isinstance(cur.typ, EmptyDictType):
            return none_sv
        assert isinstance(cur.typ, DictType)
        ksort = z3_sort_for_scalar(cur.typ.key)
        updated = SymVal(
            typ=cur.typ,
            val=cur.val,
            has_key=z3.K(ksort, z3.BoolVal(False)),
            length=z3.IntVal(0),
            alias_origins=cur.alias_origins,
        )
        _store_mutated_receiver(env, cname, updated, was_optional)
        return none_sv

    if attr == "pop":
        if len(args_sv) not in (1, 2):
            if record_checks:
                _record_type_error(
                    ctx, cur_path, loc, f"TypeError: dict.pop() takes 1 or 2 arguments ({len(args_sv)} given)", branch_path, env
                )
            return None
        ksv = args_sv[0]
        if isinstance(ksv.typ, (ListType, DictType, EmptyListType, EmptyDictType)):
            if record_checks:
                _record_type_error(
                    ctx, cur_path, loc, f"TypeError: unhashable dict key in `{ast.unparse(node)}`", branch_path, env
                )
            return None
        if isinstance(cur.typ, EmptyDictType):
            if len(args_sv) == 2:
                return args_sv[1]
            if record_checks:
                ctx.record_obligation(
                    exc_type="KeyError",
                    reason_code=ReasonCode.KEY_ERROR,
                    path_cond=cur_path,
                    trigger_cond=z3.BoolVal(True),
                    location=loc,
                    message=f"KeyError: pop from empty dict on line {loc.line}",
                    branch_path=branch_path,
                    env=env,
                )
            return None
        assert isinstance(cur.typ, DictType) and cur.has_key is not None
        if ksv.typ != cur.typ.key:
            ctx.add_unsupported(
                ReasonCode.UNSUPPORTED_CONSTRUCT,
                f"Key type mismatch in `{ast.unparse(node)}`.",
                node,
                "Match dict.pop() key type to dictionary annotation.",
            )
            return None
        if isinstance(cur.typ.key, FloatType) and not is_known_non_nan_fp(node.args[0]):
            ctx.add_unsupported(
                ReasonCode.UNSUPPORTED_CONSTRUCT,
                f"Float dict key in `{ast.unparse(node)}` may be NaN.",
                node.args[0],
                "Use int, str, bool, or constant non-NaN float dict keys.",
            )
            return None
        ck = canon_dict_key(cur.typ.key, ksv.val)
        had = z3.Select(cur.has_key, ck)
        val_sv = make_elem_symval(cur.typ.val, z3.Select(cur.val, ck))
        updated = SymVal(
            typ=cur.typ,
            val=cur.val,
            has_key=z3.Store(cur.has_key, ck, z3.BoolVal(False)),
            length=z3.If(had, cur.length - 1, cur.length),
            alias_origins=cur.alias_origins,
        )
        if len(args_sv) == 1:
            if record_checks:
                ctx.record_obligation(
                    exc_type="KeyError",
                    reason_code=ReasonCode.KEY_ERROR,
                    path_cond=cur_path,
                    trigger_cond=z3.Not(had),
                    location=loc,
                    message=f"KeyError in `{ast.unparse(node)}` on line {loc.line}",
                    branch_path=branch_path,
                    env=env,
                )
            _store_mutated_receiver(env, cname, updated, was_optional)
            return val_sv
        merged = merge_symvals(had, val_sv, args_sv[1])
        if merged is None:
            ctx.add_unsupported(
                ReasonCode.UNSUPPORTED_CONSTRUCT,
                f"Default type mismatch in `{ast.unparse(node)}`.",
                node,
                "Match dict.pop() default argument type to dictionary values.",
            )
            return None
        _store_mutated_receiver(env, cname, updated, was_optional)
        return merged

    if attr == "popitem":
        if args_sv:
            if record_checks:
                _record_type_error(
                    ctx, cur_path, loc, f"TypeError: dict.popitem() takes no arguments", branch_path, env
                )
            return None
        if isinstance(cur.typ, EmptyDictType):
            if record_checks:
                ctx.record_obligation(
                    exc_type="KeyError",
                    reason_code=ReasonCode.KEY_ERROR,
                    path_cond=cur_path,
                    trigger_cond=z3.BoolVal(True),
                    location=loc,
                    message=f"KeyError: popitem from empty dict on line {loc.line}",
                    branch_path=branch_path,
                    env=env,
                )
            return None
        assert isinstance(cur.typ, DictType)
        if record_checks:
            ctx.record_obligation(
                exc_type="KeyError",
                reason_code=ReasonCode.KEY_ERROR,
                path_cond=cur_path,
                trigger_cond=(cur.length == 0),
                location=loc,
                message=f"KeyError: dictionary may be empty in popitem() on line {loc.line}",
                branch_path=branch_path,
                env=env,
            )
        fresh = ctx.fresh_sym(ctx.fresh_name("popitem_d"), cur.typ, alias_origins=cur.alias_origins)
        fk = ctx.fresh_sym(ctx.fresh_name("popitem_k"), cur.typ.key)
        fv = ctx.fresh_sym(ctx.fresh_name("popitem_v"), cur.typ.val)
        if fresh is None or fk is None or fv is None:
            return None
        ctx.axioms.append(z3.Implies(z3.And(cur_path, cur.length > 0), fresh.length == cur.length - 1))
        ctx.record_abstract_source(
            "dict.popitem",
            loc,
            "dict.popitem() is over-approximated with symbolic remaining entries",
        )
        _store_mutated_receiver(env, cname, fresh, was_optional)
        return SymVal(
            typ=TupleType(elems=(cur.typ.key, cur.typ.val)),
            val=None,
            length=z3.IntVal(2),
            tuple_elems=(fk, fv),
        )

    if attr == "setdefault":
        if len(args_sv) not in (1, 2):
            if record_checks:
                _record_type_error(
                    ctx, cur_path, loc, f"TypeError: dict.setdefault() takes 1 or 2 arguments", branch_path, env
                )
            return None
        ksv = args_sv[0]
        if len(args_sv) == 1:
            ctx.add_unsupported(
                ReasonCode.UNSUPPORTED_CONSTRUCT,
                f"Single-argument `dict.setdefault(k)` inserts `None` in `{ast.unparse(node)}`.",
                node,
                "Pass an explicit default matching the dictionary value type.",
            )
            return None
        dflt = args_sv[1]
        if isinstance(cur.typ, EmptyDictType):
            promoted = materialize_empty_dict(cur, ksv.typ, dflt.typ)
            if promoted is None:
                return None
            cur = promoted
        assert isinstance(cur.typ, DictType) and cur.has_key is not None
        if ksv.typ != cur.typ.key or dflt.typ != cur.typ.val:
            ctx.add_unsupported(
                ReasonCode.UNSUPPORTED_CONSTRUCT,
                f"Type mismatch in `{ast.unparse(node)}`.",
                node,
                "Match key and default value types to the dictionary annotation.",
            )
            return None
        if isinstance(cur.typ.key, FloatType) and not is_known_non_nan_fp(node.args[0]):
            ctx.add_unsupported(
                ReasonCode.UNSUPPORTED_CONSTRUCT,
                f"Float dict key in `{ast.unparse(node)}` may be NaN.",
                node.args[0],
                "Use int, str, bool, or constant non-NaN float dict keys.",
            )
            return None
        ck = canon_dict_key(cur.typ.key, ksv.val)
        had = z3.Select(cur.has_key, ck)
        existing = z3.Select(cur.val, ck)
        updated = SymVal(
            typ=cur.typ,
            val=z3.If(had, cur.val, z3.Store(cur.val, ck, dflt.val)),
            has_key=z3.Store(cur.has_key, ck, z3.BoolVal(True)),
            length=z3.If(had, cur.length, cur.length + 1),
            alias_origins=cur.alias_origins,
        )
        _store_mutated_receiver(env, cname, updated, was_optional)
        return make_elem_symval(cur.typ.val, z3.If(had, existing, dflt.val))

    if attr == "update":
        if len(args_sv) > 1:
            if record_checks:
                _record_type_error(
                    ctx, cur_path, loc, f"TypeError: dict.update() takes at most 1 positional argument", branch_path, env
                )
            return None
        if not args_sv or isinstance(args_sv[0].typ, EmptyDictType):
            return none_sv
        other = args_sv[0]
        if isinstance(other.typ, DictType):
            if isinstance(cur.typ, EmptyDictType):
                promoted = materialize_empty_dict(cur, other.typ.key, other.typ.val)
                if promoted is None:
                    return None
                cur = promoted
            assert isinstance(cur.typ, DictType)
            if other.typ != cur.typ:
                ctx.add_unsupported(
                    ReasonCode.UNSUPPORTED_CONSTRUCT,
                    f"Dictionary type mismatch in `{ast.unparse(node)}`.",
                    node,
                    "Update only with a dictionary of identical key/value types.",
                )
                return None
            fresh = ctx.fresh_sym(ctx.fresh_name("upd_d"), cur.typ, alias_origins=cur.alias_origins)
            if fresh is None:
                return None
            ctx.axioms.append(z3.Implies(cur_path, fresh.length >= cur.length))
            ctx.axioms.append(z3.Implies(cur_path, fresh.length >= other.length))
            ctx.axioms.append(z3.Implies(cur_path, fresh.length <= cur.length + other.length))
            ctx.record_abstract_source(
                "dict.update",
                loc,
                "dict.update() over-approximates resulting dictionary entries",
            )
            _store_mutated_receiver(env, cname, fresh, was_optional)
            return none_sv

    ctx.add_unsupported(
        ReasonCode.UNSUPPORTED_CONSTRUCT,
        f"Dict mutator `{ast.unparse(node)}` is outside exact SMT modeling.",
        node,
        "Rewrite using clear, pop, popitem, setdefault, or update with a typed dict.",
    )
    return None


def _encode_special_builtin(
    canon: str,
    node: ast.Call,
    env: dict[str, SymVal],
    ctx: EncodeContext,
    path_cond: Any,
    branch_path: tuple[str, ...],
    record_checks: bool,
    inline_fn_cb: Any,
) -> SymVal | None:
    z3 = require_z3()
    loc = SourceLocation.from_node(ctx.filename, node)

    if canon in ("builtins.all", "builtins.any"):
        if _reject_starred_or_kw(
            node, ctx, path_cond, loc, branch_path, env, record_checks, label=canon
        ):
            return None
        if len(node.args) != 1:
            if record_checks:
                _record_type_error(
                    ctx, path_cond, loc, f"TypeError: `{canon}` takes exactly 1 argument", branch_path, env
                )
            return None
        if isinstance(node.args[0], ast.GeneratorExp):
            return encode_quantifier(
                canon == "builtins.all",
                node.args[0],
                env,
                ctx,
                path_cond,
                branch_path=branch_path,
                record_checks=record_checks,
            )
        ctx.add_unsupported(
            ReasonCode.UNSUPPORTED_CONSTRUCT,
            f"Quantifier `{ast.unparse(node)}` requires a single-generator `range(...)` comprehension.",
            node,
            "Write `all(P(i) for i in range(...))` or `any(P(i) for i in range(...))`.",
        )
        return None

    if _reject_starred_or_kw(
        node, ctx, path_cond, loc, branch_path, env, record_checks, label=canon
    ):
        return None

    if canon == "builtins.len":
        if len(node.args) != 1:
            if record_checks:
                _record_type_error(
                    ctx, path_cond, loc, f"TypeError: len() takes exactly 1 argument", branch_path, env
                )
            return None
        before = len(ctx.obligations)
        arg_sv = encode_expr(
            node.args[0], env, ctx, path_cond, branch_path=branch_path, record_checks=record_checks, inline_fn_cb=inline_fn_cb
        )
        if arg_sv is None:
            return None
        cur_path = gate_path_after_obligations(path_cond, ctx.obligations[before:])
        atyp = flatten_optional_type(arg_sv.typ)
        if isinstance(atyp, NoneType):
            if record_checks:
                _record_type_error(
                    ctx,
                    cur_path,
                    loc,
                    f"TypeError: object of type NoneType has no len() at line {loc.line}",
                    branch_path,
                    env,
                    reason_code=ReasonCode.NONE_DEREFERENCE,
                )
            return None
        if isinstance(atyp, OptionalType):
            inner_t = atyp.inner
            if arg_sv.length is None and isinstance(inner_t, (IntType, FloatType, BoolType)):
                if record_checks:
                    _record_type_error(
                        ctx,
                        cur_path,
                        loc,
                        f"TypeError: object has no len() at line {loc.line}",
                        branch_path,
                        env,
                    )
                return None
            if arg_sv.length is not None:
                if record_checks:
                    _record_type_error(
                        ctx,
                        cur_path,
                        loc,
                        f"TypeError: object of type None has no len() at line {loc.line}",
                        branch_path,
                        env,
                        reason_code=ReasonCode.NONE_DEREFERENCE,
                        trigger=arg_sv.is_none,
                    )
                return SymVal(typ=INT_T, val=arg_sv.length)
        if arg_sv.length is not None:
            return SymVal(typ=INT_T, val=arg_sv.length)
        if isinstance(atyp, StrType):
            return SymVal(typ=INT_T, val=z3.Length(arg_sv.val))
        if isinstance(atyp, (IntType, FloatType, BoolType)):
            if record_checks:
                _record_type_error(
                    ctx,
                    cur_path,
                    loc,
                    f"TypeError: object of type `{type(atyp).__name__}` has no len() at line {loc.line}",
                    branch_path,
                    env,
                )
            return None
        ctx.add_unsupported(
            ReasonCode.UNSUPPORTED_CONSTRUCT,
            f"Cannot compute symbolic `len()` for `{ast.unparse(node)}`.",
            node,
            "Pass a typed list, dict, str, or fixed tuple to `len()`.",
        )
        return None

    if canon == "builtins.abs":
        if len(node.args) != 1:
            if record_checks:
                _record_type_error(
                    ctx, path_cond, loc, "TypeError: abs() takes exactly 1 argument", branch_path, env
                )
            return None
        before = len(ctx.obligations)
        arg_sv = encode_expr(
            node.args[0], env, ctx, path_cond, branch_path=branch_path, record_checks=record_checks, inline_fn_cb=inline_fn_cb
        )
        if arg_sv is None:
            return None
        cur_path = gate_path_after_obligations(path_cond, ctx.obligations[before:])
        unw_res = _unwrap_non_none(arg_sv, "abs()", node, env, ctx, cur_path, branch_path, record_checks)
        if unw_res is None:
            return None
        arg_sv, cur_path = unw_res
        if isinstance(arg_sv.typ, IntType):
            return SymVal(typ=INT_T, val=z3.If(arg_sv.val < 0, -arg_sv.val, arg_sv.val))
        if isinstance(arg_sv.typ, BoolType):
            return SymVal(typ=INT_T, val=z3.If(arg_sv.val, z3.IntVal(1), z3.IntVal(0)))
        if isinstance(arg_sv.typ, FloatType):
            res = z3.fpAbs(arg_sv.val)
            if record_checks:
                ctx.float_obligations.append(
                    FloatObligation(
                        cur_path, res, loc, ast.unparse(node), branch_path, ctx.from_inductive_loop
                    )
                )
            return SymVal(typ=FLOAT_T, val=res)
        if record_checks and isinstance(
            arg_sv.typ, (StrType, ListType, DictType, TupleType, EmptyListType, EmptyDictType)
        ):
            _record_type_error(
                ctx, cur_path, loc, f"TypeError: bad operand type for abs() at line {loc.line}", branch_path, env
            )
            return None
        ctx.add_unsupported(
            ReasonCode.UNSUPPORTED_CONSTRUCT,
            f"Unsupported argument to `abs()` in `{ast.unparse(node)}`.",
            node,
            "Pass int or float to `abs()`.",
        )
        return None

    if canon in ("builtins.min", "builtins.max"):
        return _encode_min_max(
            canon == "builtins.min",
            node,
            env,
            ctx,
            path_cond,
            branch_path,
            record_checks,
            inline_fn_cb,
        )

    if canon == "builtins.int":
        if len(node.args) == 0:
            return SymVal(typ=INT_T, val=z3.IntVal(0))
        if len(node.args) != 1:
            ctx.add_unsupported(
                ReasonCode.UNSUPPORTED_CONSTRUCT,
                f"Multi-argument `int()` call `{ast.unparse(node)}` is unsupported in SMT.",
                node,
                "Use single-argument `int(x)`.",
            )
            return None
        before = len(ctx.obligations)
        a = encode_expr(
            node.args[0], env, ctx, path_cond, branch_path=branch_path, record_checks=record_checks, inline_fn_cb=inline_fn_cb
        )
        if a is None:
            return None
        cur_path = gate_path_after_obligations(path_cond, ctx.obligations[before:])
        unw_res = _unwrap_non_none(a, "int()", node, env, ctx, cur_path, branch_path, record_checks)
        if unw_res is None:
            return None
        a, cur_path = unw_res
        if isinstance(a.typ, IntType):
            return a
        if isinstance(a.typ, BoolType):
            return SymVal(typ=INT_T, val=z3.If(a.val, z3.IntVal(1), z3.IntVal(0)))
        if isinstance(a.typ, FloatType):
            if ctx.in_quantifier > 0:
                ctx.add_unsupported(
                    ReasonCode.UNSUPPORTED_CONSTRUCT,
                    f"`int(float)` inside quantifier `{ast.unparse(node)}` is unsupported.",
                    node,
                    "Avoid float-to-int conversions inside `all`/`any`.",
                )
                return None
            if record_checks:
                ctx.record_obligation(
                    exc_type="ValueError",
                    reason_code=ReasonCode.DOMAIN_ERROR,
                    path_cond=cur_path,
                    trigger_cond=z3.fpIsNaN(a.val),
                    location=loc,
                    message=f"ValueError: cannot convert float NaN to integer on line {loc.line}",
                    branch_path=branch_path,
                    env=env,
                )
                ctx.record_obligation(
                    exc_type="OverflowError",
                    reason_code=ReasonCode.OVERFLOW_ERROR,
                    path_cond=conjoin(cur_path, z3.Not(z3.fpIsNaN(a.val))),
                    trigger_cond=z3.fpIsInf(a.val),
                    location=loc,
                    message=f"OverflowError: cannot convert float infinity to integer on line {loc.line}",
                    branch_path=branch_path,
                    env=env,
                )
            r = z3.Int(ctx.fresh_name("int_fp"))
            fin = z3.And(z3.Not(z3.fpIsNaN(a.val)), z3.Not(z3.fpIsInf(a.val)))
            fr = z3.fpToReal(a.val)
            rr = z3.ToReal(r)
            trunc_ax = z3.If(
                fr >= 0,
                z3.And(rr <= fr, fr < rr + 1),
                z3.And(fr <= rr, rr - 1 < fr),
            )
            ctx.axioms.append(z3.Implies(conjoin(cur_path, fin), trunc_ax))
            return SymVal(typ=INT_T, val=r)
        if isinstance(a.typ, StrType):
            if isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
                try:
                    return SymVal(typ=INT_T, val=z3.IntVal(int(node.args[0].value)))
                except ValueError:
                    if record_checks:
                        ctx.record_obligation(
                            exc_type="ValueError",
                            reason_code=ReasonCode.DOMAIN_ERROR,
                            path_cond=cur_path,
                            trigger_cond=z3.BoolVal(True),
                            location=loc,
                            message=f"ValueError: invalid literal for int() on line {loc.line}",
                            branch_path=branch_path,
                            env=env,
                        )
                    return None
            if ctx.in_quantifier > 0:
                return None
            if record_checks:
                may_v = z3.Bool(ctx.fresh_name("may_int_ve"))
                ctx.may_raise_flags.append(may_v)
                ctx.record_obligation(
                    exc_type="ValueError",
                    reason_code=ReasonCode.DOMAIN_ERROR,
                    path_cond=cur_path,
                    trigger_cond=may_v,
                    location=loc,
                    message=f"ValueError: int(str) may fail on non-numeric string on line {loc.line}",
                    branch_path=branch_path,
                    env=env,
                    is_may_raise=True,
                )
            r = apply_canonical_uf(
                "__uf_int_str", (z3.StringSort(),), z3.IntSort(), (a.val,)
            )
            ctx.record_abstract_source(
                "builtins.int",
                loc,
                "int(str) is modeled as an uninterpreted function",
            )
            return SymVal(typ=INT_T, val=r)
        if record_checks and isinstance(
            a.typ, (ListType, DictType, TupleType, EmptyListType, EmptyDictType)
        ):
            _record_type_error(
                ctx, cur_path, loc, f"TypeError: int() argument must be a string or real number", branch_path, env
            )
            return None
        ctx.add_unsupported(
            ReasonCode.UNSUPPORTED_CONSTRUCT,
            f"Unsupported `int()` argument in `{ast.unparse(node)}`.",
            node,
            "Convert typed int, bool, float, or str values.",
        )
        return None

    if canon == "builtins.bool":
        if len(node.args) == 0:
            return SymVal(typ=BOOL_T, val=z3.BoolVal(False))
        if len(node.args) != 1:
            if record_checks:
                _record_type_error(
                    ctx, path_cond, loc, "TypeError: bool() takes at most 1 argument", branch_path, env
                )
            return None
        a = encode_expr(
            node.args[0], env, ctx, path_cond, branch_path=branch_path, record_checks=record_checks, inline_fn_cb=inline_fn_cb
        )
        if a is None:
            return None
        tb = truthy_bool(a)
        if tb is None:
            ctx.add_unsupported(
                ReasonCode.UNSUPPORTED_CONSTRUCT,
                f"Cannot encode `bool()` of `{ast.unparse(node.args[0])}`.",
                node,
                "Use an explicit comparison.",
            )
            return None
        return SymVal(typ=BOOL_T, val=tb)

    if canon == "builtins.float":
        if len(node.args) == 0:
            return SymVal(typ=FLOAT_T, val=z3.FPVal(0.0, fp64_sort()))
        if len(node.args) != 1:
            if record_checks:
                _record_type_error(
                    ctx, path_cond, loc, "TypeError: float() takes at most 1 argument", branch_path, env
                )
            return None
        before = len(ctx.obligations)
        a = encode_expr(
            node.args[0], env, ctx, path_cond, branch_path=branch_path, record_checks=record_checks, inline_fn_cb=inline_fn_cb
        )
        if a is None:
            return None
        cur_path = gate_path_after_obligations(path_cond, ctx.obligations[before:])
        unw_res = _unwrap_non_none(a, "float()", node, env, ctx, cur_path, branch_path, record_checks)
        if unw_res is None:
            return None
        a, cur_path = unw_res
        if isinstance(a.typ, BoolType):
            fp = z3.If(a.val, z3.FPVal(1.0, fp64_sort()), z3.FPVal(0.0, fp64_sort()))
            return SymVal(typ=FLOAT_T, val=fp)
        if isinstance(a.typ, (IntType, FloatType)):
            before_fp = len(ctx.obligations)
            fp = as_fp(a, ctx, cur_path, node.args[0], branch_path, record_checks, env=env)
            fp_path = gate_path_after_obligations(cur_path, ctx.obligations[before_fp:])
            if fp is not None:
                if record_checks:
                    ctx.float_obligations.append(
                        FloatObligation(
                            fp_path, fp, loc, ast.unparse(node), branch_path, ctx.from_inductive_loop
                        )
                    )
                return SymVal(typ=FLOAT_T, val=fp)
        if isinstance(a.typ, StrType):
            if isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
                try:
                    parsed = float(node.args[0].value)
                except ValueError:
                    if record_checks:
                        ctx.record_obligation(
                            exc_type="ValueError",
                            reason_code=ReasonCode.DOMAIN_ERROR,
                            path_cond=cur_path,
                            trigger_cond=z3.BoolVal(True),
                            location=loc,
                            message=f"ValueError: could not convert string to float on line {loc.line}",
                            branch_path=branch_path,
                            env=env,
                        )
                    return None
                fp = fp_val_from_python(parsed)
                if record_checks:
                    ctx.float_obligations.append(
                        FloatObligation(
                            cur_path, fp, loc, ast.unparse(node), branch_path, ctx.from_inductive_loop
                        )
                    )
                return SymVal(typ=FLOAT_T, val=fp)
            if ctx.in_quantifier > 0:
                return None
            fp_path = cur_path
            if record_checks:
                may_v = z3.Bool(ctx.fresh_name("may_float_ve"))
                ctx.may_raise_flags.append(may_v)
                ctx.record_obligation(
                    exc_type="ValueError",
                    reason_code=ReasonCode.DOMAIN_ERROR,
                    path_cond=cur_path,
                    trigger_cond=may_v,
                    location=loc,
                    message=f"ValueError: float(str) may fail on line {loc.line}",
                    branch_path=branch_path,
                    env=env,
                    is_may_raise=True,
                )
                fp_path = conjoin(cur_path, z3.Not(may_v))
            fp = apply_canonical_uf(
                "__uf_float_str", (z3.StringSort(),), fp64_sort(), (a.val,)
            )
            ctx.record_abstract_source(
                "builtins.float",
                loc,
                "float(str) is modeled as an uninterpreted function",
            )
            if record_checks:
                ctx.float_obligations.append(
                    FloatObligation(
                        fp_path, fp, loc, ast.unparse(node), branch_path, ctx.from_inductive_loop
                    )
                )
            return SymVal(typ=FLOAT_T, val=fp)
        if record_checks and isinstance(
            a.typ, (ListType, DictType, TupleType, EmptyListType, EmptyDictType)
        ):
            _record_type_error(
                ctx, cur_path, loc, "TypeError: float() argument must be a string or a real number", branch_path, env
            )
            return None
        ctx.add_unsupported(
            ReasonCode.UNSUPPORTED_CONSTRUCT,
            f"Unsupported `float()` argument in `{ast.unparse(node)}`.",
            node,
            "Convert typed int, bool, float, or str values.",
        )
        return None

    if canon == "builtins.round":
        if len(node.args) != 1:
            if len(node.args) == 0 and record_checks:
                _record_type_error(
                    ctx, path_cond, loc, "TypeError: round() missing required argument", branch_path, env
                )
                return None
            ctx.add_unsupported(
                ReasonCode.UNSUPPORTED_CONSTRUCT,
                f"Two-argument `round(x, ndigits)` in `{ast.unparse(node)}` is unsupported in SMT.",
                node,
                "Use single-argument `round(x)`.",
            )
            return None
        before = len(ctx.obligations)
        a = encode_expr(
            node.args[0], env, ctx, path_cond, branch_path=branch_path, record_checks=record_checks, inline_fn_cb=inline_fn_cb
        )
        if a is None:
            return None
        cur_path = gate_path_after_obligations(path_cond, ctx.obligations[before:])
        unw_res = _unwrap_non_none(a, "round()", node, env, ctx, cur_path, branch_path, record_checks)
        if unw_res is None:
            return None
        a, cur_path = unw_res
        if isinstance(a.typ, IntType):
            return a
        if isinstance(a.typ, BoolType):
            return SymVal(typ=INT_T, val=z3.If(a.val, z3.IntVal(1), z3.IntVal(0)))
        if isinstance(a.typ, FloatType):
            if ctx.in_quantifier > 0:
                return None
            if record_checks:
                ctx.record_obligation(
                    exc_type="ValueError",
                    reason_code=ReasonCode.DOMAIN_ERROR,
                    path_cond=cur_path,
                    trigger_cond=z3.fpIsNaN(a.val),
                    location=loc,
                    message=f"ValueError: cannot convert float NaN to integer in round() on line {loc.line}",
                    branch_path=branch_path,
                    env=env,
                )
                ctx.record_obligation(
                    exc_type="OverflowError",
                    reason_code=ReasonCode.OVERFLOW_ERROR,
                    path_cond=conjoin(cur_path, z3.Not(z3.fpIsNaN(a.val))),
                    trigger_cond=z3.fpIsInf(a.val),
                    location=loc,
                    message=f"OverflowError: cannot convert float infinity to integer in round() on line {loc.line}",
                    branch_path=branch_path,
                    env=env,
                )
            r = apply_canonical_uf("__uf_round_fp", (fp64_sort(),), z3.IntSort(), (a.val,))
            fin = z3.And(z3.Not(z3.fpIsNaN(a.val)), z3.Not(z3.fpIsInf(a.val)))
            diff = z3.fpToReal(a.val) - z3.ToReal(r)
            tie_even = z3.Implies(
                z3.Or(diff == z3.RealVal("1/2"), diff == z3.RealVal("-1/2")),
                r % 2 == 0,
            )
            ctx.axioms.append(
                z3.Implies(
                    conjoin(cur_path, fin),
                    z3.And(diff >= z3.RealVal("-1/2"), diff <= z3.RealVal("1/2"), tie_even),
                )
            )
            return SymVal(typ=INT_T, val=r)
        if record_checks:
            _record_type_error(
                ctx, cur_path, loc, f"TypeError: bad operand type for round() at line {loc.line}", branch_path, env
            )
        return None

    if canon == "builtins.isinstance":
        return _encode_isinstance(
            node, env, ctx, path_cond, branch_path, record_checks, inline_fn_cb
        )

    if canon == "builtins.list":
        if len(node.args) == 0:
            return SymVal(
                typ=EMPTY_LIST_T,
                val=None,
                length=z3.IntVal(0),
                alias_origins=ctx.fresh_alloc_origin("list"),
            )
        if len(node.args) != 1:
            if record_checks:
                _record_type_error(
                    ctx, path_cond, loc, "TypeError: list() takes at most 1 argument", branch_path, env
                )
            return None
        before = len(ctx.obligations)
        lsv = encode_expr(
            node.args[0], env, ctx, path_cond, branch_path=branch_path, record_checks=record_checks, inline_fn_cb=inline_fn_cb
        )
        if lsv is None:
            return None
        cur_path = gate_path_after_obligations(path_cond, ctx.obligations[before:])
        ltyp = flatten_optional_type(lsv.typ)
        if isinstance(ltyp, EmptyListType):
            return SymVal(
                typ=EMPTY_LIST_T,
                val=None,
                length=z3.IntVal(0),
                alias_origins=ctx.fresh_alloc_origin("copy"),
            )
        if isinstance(ltyp, ListType):
            return SymVal(
                typ=ltyp,
                val=lsv.val,
                length=lsv.length,
                alias_origins=ctx.fresh_alloc_origin("copy"),
            )
        if isinstance(ltyp, (NoneType, IntType, FloatType, BoolType)):
            if record_checks:
                _record_type_error(
                    ctx,
                    cur_path,
                    loc,
                    f"TypeError: object is not iterable in `{ast.unparse(node)}`",
                    branch_path,
                    env,
                    reason_code=(
                        ReasonCode.NONE_DEREFERENCE
                        if isinstance(ltyp, NoneType)
                        else ReasonCode.UNHANDLED_RAISE
                    ),
                )
            return None
        ctx.add_unsupported(
            ReasonCode.UNSUPPORTED_CONSTRUCT,
            f"`list(...)` conversion on `{ast.unparse(node.args[0])}` is outside SMT encoding.",
            node,
            "Pass a typed `list[T]` to `list(...)`.",
        )
        return None

    if canon == "builtins.dict":
        if len(node.args) == 0:
            return SymVal(
                typ=EMPTY_DICT_T,
                val=None,
                has_key=None,
                length=z3.IntVal(0),
                alias_origins=ctx.fresh_alloc_origin("dict"),
            )
        if len(node.args) != 1:
            if record_checks:
                _record_type_error(
                    ctx, path_cond, loc, "TypeError: dict() expected at most 1 argument", branch_path, env
                )
            return None
        before = len(ctx.obligations)
        dsv = encode_expr(
            node.args[0], env, ctx, path_cond, branch_path=branch_path, record_checks=record_checks, inline_fn_cb=inline_fn_cb
        )
        if dsv is None:
            return None
        cur_path = gate_path_after_obligations(path_cond, ctx.obligations[before:])
        dtyp = flatten_optional_type(dsv.typ)
        if isinstance(dtyp, EmptyDictType):
            return SymVal(
                typ=EMPTY_DICT_T,
                val=None,
                has_key=None,
                length=z3.IntVal(0),
                alias_origins=ctx.fresh_alloc_origin("copy"),
            )
        if isinstance(dtyp, DictType):
            return SymVal(
                typ=dtyp,
                val=dsv.val,
                has_key=dsv.has_key,
                length=dsv.length,
                alias_origins=ctx.fresh_alloc_origin("copy"),
            )
        if isinstance(dtyp, (NoneType, IntType, FloatType, BoolType)):
            if record_checks:
                _record_type_error(
                    ctx,
                    cur_path,
                    loc,
                    f"TypeError: object is not iterable in `{ast.unparse(node)}`",
                    branch_path,
                    env,
                    reason_code=(
                        ReasonCode.NONE_DEREFERENCE
                        if isinstance(dtyp, NoneType)
                        else ReasonCode.UNHANDLED_RAISE
                    ),
                )
            return None
        ctx.add_unsupported(
            ReasonCode.UNSUPPORTED_CONSTRUCT,
            f"`dict(...)` conversion on `{ast.unparse(node.args[0])}` is outside SMT encoding.",
            node,
            "Pass a typed `dict[K, V]` to `dict(...)`.",
        )
        return None

    return _encode_math_builtin(
        canon, node, env, ctx, path_cond, branch_path, record_checks, inline_fn_cb
    )


def _unwrap_non_none(
    sv: SymVal,
    label: str,
    node: ast.AST,
    env: Mapping[str, SymVal],
    ctx: EncodeContext,
    path_cond: Any,
    branch_path: tuple[str, ...],
    record_checks: bool,
) -> tuple[SymVal, Any] | None:
    z3 = require_z3()
    loc = SourceLocation.from_node(ctx.filename, node)
    typ = flatten_optional_type(sv.typ)
    if isinstance(typ, NoneType):
        if record_checks:
            _record_type_error(
                ctx,
                path_cond,
                loc,
                f"TypeError: `{label}` does not accept None on line {loc.line}",
                branch_path,
                env,
                reason_code=ReasonCode.NONE_DEREFERENCE,
            )
        return None
    if isinstance(typ, OptionalType):
        if record_checks:
            _record_type_error(
                ctx,
                path_cond,
                loc,
                f"TypeError: argument to `{label}` may be None on line {loc.line}",
                branch_path,
                env,
                reason_code=ReasonCode.NONE_DEREFERENCE,
                trigger=sv.is_none,
            )
        return (unwrap_opt(sv), conjoin(path_cond, z3.Not(sv.is_none)))
    return (sv, path_cond)


def _encode_min_max(
    is_min: bool,
    node: ast.Call,
    env: dict[str, SymVal],
    ctx: EncodeContext,
    path_cond: Any,
    branch_path: tuple[str, ...],
    record_checks: bool,
    inline_fn_cb: Any,
) -> SymVal | None:
    z3 = require_z3()
    loc = SourceLocation.from_node(ctx.filename, node)
    fname = "min" if is_min else "max"
    if len(node.args) == 0:
        if record_checks:
            _record_type_error(
                ctx, path_cond, loc, f"TypeError: {fname}() expected at least 1 argument, got 0", branch_path, env
            )
        return None

    if len(node.args) == 1:
        arg_node = node.args[0]
        if isinstance(arg_node, ast.List) and arg_node.elts and not any(
            isinstance(e, ast.Starred) for e in arg_node.elts
        ):
            eval_res = _eval_args_seq(
                arg_node.elts, env, ctx, path_cond, branch_path, record_checks, inline_fn_cb
            )
            if eval_res is None:
                return None
            items_sv, cur_path = eval_res
            return _fold_min_max_items(
                is_min, items_sv, node, env, ctx, cur_path, branch_path, record_checks
            )
        before = len(ctx.obligations)
        arg_sv = encode_expr(
            arg_node, env, ctx, path_cond, branch_path=branch_path, record_checks=record_checks, inline_fn_cb=inline_fn_cb
        )
        if arg_sv is None:
            return None
        cur_path = gate_path_after_obligations(path_cond, ctx.obligations[before:])
        unw_res = _unwrap_non_none(arg_sv, f"{fname}()", node, env, ctx, cur_path, branch_path, record_checks)
        if unw_res is None:
            return None
        arg_sv, cur_path = unw_res
        if isinstance(arg_sv.typ, EmptyListType):
            if record_checks:
                ctx.record_obligation(
                    exc_type="ValueError",
                    reason_code=ReasonCode.DOMAIN_ERROR,
                    path_cond=cur_path,
                    trigger_cond=z3.BoolVal(True),
                    location=loc,
                    message=f"ValueError: {fname}() iterable argument is empty on line {loc.line}",
                    branch_path=branch_path,
                    env=env,
                )
            return None
        if isinstance(arg_sv.typ, TupleType) and not arg_sv.typ.homogeneous:
            if not arg_sv.tuple_elems:
                if record_checks:
                    ctx.record_obligation(
                        exc_type="ValueError",
                        reason_code=ReasonCode.DOMAIN_ERROR,
                        path_cond=cur_path,
                        trigger_cond=z3.BoolVal(True),
                        location=loc,
                        message=f"ValueError: {fname}() iterable argument is empty on line {loc.line}",
                        branch_path=branch_path,
                        env=env,
                    )
                return None
            return _fold_min_max_items(
                is_min, list(arg_sv.tuple_elems), node, env, ctx, cur_path, branch_path, record_checks
            )
        if isinstance(arg_sv.typ, ListType):
            if record_checks:
                ctx.record_obligation(
                    exc_type="ValueError",
                    reason_code=ReasonCode.DOMAIN_ERROR,
                    path_cond=cur_path,
                    trigger_cond=(arg_sv.length == 0),
                    location=loc,
                    message=f"ValueError: {fname}() iterable argument may be empty on line {loc.line}",
                    branch_path=branch_path,
                    env=env,
                )
            if ctx.in_quantifier > 0:
                ctx.add_unsupported(
                    ReasonCode.UNSUPPORTED_CONSTRUCT,
                    f"`{fname}(list)` inside quantifier is unsupported.",
                    node,
                    "Avoid list reductions inside `all`/`any`.",
                )
                return None
            non_empty = conjoin(cur_path, arg_sv.length > 0)
            if isinstance(arg_sv.typ.elem, IntType):
                res = z3.Int(ctx.fresh_name(fname))
                qi = z3.Int(ctx.fresh_name(f"{fname}_i"))
                wi = z3.Int(ctx.fresh_name(f"{fname}_w"))
                cmp_all = res <= z3.Select(arg_sv.val, qi) if is_min else res >= z3.Select(arg_sv.val, qi)
                ctx.axioms.append(
                    z3.Implies(
                        non_empty,
                        z3.And(
                            z3.ForAll([qi], z3.Implies(z3.And(qi >= 0, qi < arg_sv.length), cmp_all)),
                            wi >= 0,
                            wi < arg_sv.length,
                            res == z3.Select(arg_sv.val, wi),
                        ),
                    )
                )
                return SymVal(typ=INT_T, val=res)
            if isinstance(arg_sv.typ.elem, FloatType):
                res = z3.FP(ctx.fresh_name(fname), fp64_sort())
                wi = z3.Int(ctx.fresh_name(f"{fname}_w"))
                qi_ord = z3.Int(ctx.fresh_name(f"{fname}_ord_i"))
                cmp_all = (
                    z3.fpLEQ(res, z3.Select(arg_sv.val, qi_ord))
                    if is_min
                    else z3.fpGEQ(res, z3.Select(arg_sv.val, qi_ord))
                )
                ctx.axioms.append(
                    z3.Implies(
                        non_empty,
                        z3.And(
                            wi >= 0,
                            wi < arg_sv.length,
                            res == z3.Select(arg_sv.val, wi),
                            z3.If(
                                z3.fpIsNaN(z3.Select(arg_sv.val, z3.IntVal(0))),
                                z3.fpIsNaN(res),
                                z3.And(
                                    z3.Not(z3.fpIsNaN(res)),
                                    z3.ForAll(
                                        [qi_ord],
                                        z3.Implies(
                                            z3.And(
                                                qi_ord >= 0,
                                                qi_ord < arg_sv.length,
                                                z3.Not(z3.fpIsNaN(z3.Select(arg_sv.val, qi_ord))),
                                            ),
                                            cmp_all,
                                        ),
                                    ),
                                ),
                            ),
                        ),
                    )
                )
                ctx.record_abstract_source(
                    f"builtins.{fname}",
                    loc,
                    f"{fname}(list[float]) uses an over-approximated reduction model",
                )
                if record_checks:
                    ctx.float_obligations.append(
                        FloatObligation(
                            non_empty, res, loc, ast.unparse(node), branch_path, ctx.from_inductive_loop
                        )
                    )
                return SymVal(typ=FLOAT_T, val=res)
            ctx.add_unsupported(
                ReasonCode.UNSUPPORTED_CONSTRUCT,
                f"`{fname}()` over `{ast.unparse(arg_node)}` element type is unsupported in SMT.",
                node,
                "Use `list[int]` or `list[float]`.",
            )
            return None
        if isinstance(arg_sv.typ, (IntType, FloatType, BoolType)):
            if record_checks:
                _record_type_error(
                    ctx, cur_path, loc, f"TypeError: object is not iterable in `{ast.unparse(node)}`", branch_path, env
                )
            return None
        ctx.add_unsupported(
            ReasonCode.UNSUPPORTED_CONSTRUCT,
            f"Unsupported single-argument `{ast.unparse(node)}`.",
            node,
            "Pass a typed list, fixed tuple, or >= 2 matching numeric arguments.",
        )
        return None

    eval_res = _eval_args_seq(
        node.args, env, ctx, path_cond, branch_path, record_checks, inline_fn_cb
    )
    if eval_res is None:
        return None
    items_sv, cur_path = eval_res
    return _fold_min_max_items(
        is_min, items_sv, node, env, ctx, cur_path, branch_path, record_checks
    )


def _fold_min_max_items(
    is_min: bool,
    items: list[SymVal],
    node: ast.Call,
    env: Mapping[str, SymVal],
    ctx: EncodeContext,
    path_cond: Any,
    branch_path: tuple[str, ...],
    record_checks: bool,
) -> SymVal | None:
    """Fold Python's exact left-to-right ``min``/``max`` semantics without NaN suppression."""
    z3 = require_z3()
    loc = SourceLocation.from_node(ctx.filename, node)
    fname = "min" if is_min else "max"
    cur_path = path_cond
    unwrapped: list[SymVal] = []
    if len(items) == 1:
        only = items[0]
        if isinstance(only.typ, FloatType) and record_checks:
            ctx.float_obligations.append(
                FloatObligation(
                    cur_path, only.val, loc, ast.unparse(node), branch_path, ctx.from_inductive_loop
                )
            )
        return only
    for it in items:
        res = _unwrap_non_none(it, f"{fname}()", node, env, ctx, cur_path, branch_path, record_checks)
        if res is None:
            return None
        usv, cur_path = res
        unwrapped.append(usv)

    if all(isinstance(a.typ, IntType) for a in unwrapped):
        acc = unwrapped[0].val
        for item in unwrapped[1:]:
            cond = item.val < acc if is_min else item.val > acc
            acc = z3.If(cond, item.val, acc)
        return SymVal(typ=INT_T, val=acc)

    if all(isinstance(a.typ, FloatType) for a in unwrapped):
        # Match CPython: update acc strictly when `item < acc` (min) or `item > acc` (max).
        # Preserves leading NaN and exact `-0.0` vs `+0.0` tie order!
        acc = unwrapped[0].val
        for item in unwrapped[1:]:
            cond = z3.fpLT(item.val, acc) if is_min else z3.fpGT(item.val, acc)
            acc = z3.If(cond, item.val, acc)
        if record_checks:
            ctx.float_obligations.append(
                FloatObligation(
                    cur_path, acc, loc, ast.unparse(node), branch_path, ctx.from_inductive_loop
                )
            )
        return SymVal(typ=FLOAT_T, val=acc)

    if all(isinstance(a.typ, (IntType, FloatType)) for a in unwrapped):
        ctx.add_unsupported(
            ReasonCode.UNSUPPORTED_CONSTRUCT,
            f"Mixed int/float arguments in `{ast.unparse(node)}` produce a dynamic `int | float` return type.",
            node,
            "Convert all arguments explicitly to `float(...)` or use homogeneous `int` arguments.",
        )
        return None

    ctx.add_unsupported(
        ReasonCode.UNSUPPORTED_CONSTRUCT,
        f"Unsupported operand types in `{ast.unparse(node)}`.",
        node,
        "Pass homogeneous `int` or `float` arguments.",
    )
    return None


def _resolve_isinstance_target(
    tgt: ast.expr, env: Mapping[str, SymVal], ctx: EncodeContext
) -> tuple[str, ...] | None:
    """Resolve ``isinstance`` class argument strictly to unshadowed builtin type names."""
    if isinstance(tgt, ast.Tuple):
        out: list[str] = []
        for e in tgt.elts:
            sub = _resolve_isinstance_target(e, env, ctx)
            if sub is None:
                return None
            out.extend(sub)
        return tuple(out)
    if isinstance(tgt, ast.Name) and tgt.id in env:
        return None
    scope = ctx.module.scope
    if scope is None:
        return None
    sid = id(ctx.caller.node)
    if sid not in scope.scopes:
        return None
    ref = scope.resolve_call(tgt, sid)
    if ref.is_shadowed_builtin or ref.kind != "builtin" or ref.canonical is None:
        return None
    mapped = _BUILTIN_TYPE_CANONICALS.get(ref.canonical)
    return (mapped,) if mapped is not None else None


def _static_isinstance(t: StaticType, cls_name: str) -> bool | None:
    if cls_name == "object":
        return True
    if cls_name == "bool":
        return isinstance(t, BoolType)
    if cls_name == "int":
        return isinstance(t, (IntType, BoolType))
    if cls_name == "float":
        return isinstance(t, FloatType)
    if cls_name == "str":
        return isinstance(t, StrType)
    if cls_name == "bytes":
        return isinstance(t, BytesType)
    if cls_name == "list":
        return isinstance(t, (ListType, EmptyListType))
    if cls_name == "dict":
        return isinstance(t, (DictType, EmptyDictType))
    if cls_name == "tuple":
        return isinstance(t, TupleType)
    if cls_name == "set":
        return isinstance(t, SetType)
    if cls_name == "frozenset":
        return isinstance(t, FrozenSetType)
    if isinstance(t, NoneType):
        return False
    return None


def _encode_isinstance(
    node: ast.Call,
    env: dict[str, SymVal],
    ctx: EncodeContext,
    path_cond: Any,
    branch_path: tuple[str, ...],
    record_checks: bool,
    inline_fn_cb: Any,
) -> SymVal | None:
    z3 = require_z3()
    loc = SourceLocation.from_node(ctx.filename, node)
    if len(node.args) != 2:
        if record_checks:
            _record_type_error(
                ctx, path_cond, loc, "TypeError: isinstance() expected 2 arguments", branch_path, env
            )
        return None
    a = encode_expr(
        node.args[0], env, ctx, path_cond, branch_path=branch_path, record_checks=record_checks, inline_fn_cb=inline_fn_cb
    )
    if a is None:
        return None
    targets = _resolve_isinstance_target(node.args[1], env, ctx)
    if targets is None:
        ctx.add_unsupported(
            ReasonCode.UNSUPPORTED_CONSTRUCT,
            f"Target class `{ast.unparse(node.args[1])}` in `isinstance()` is shadowed or non-builtin.",
            node,
            "Use an unshadowed builtin type (e.g. `int`, `float`, `str`, `list`, `dict`).",
        )
        return None
    if not targets:
        return SymVal(typ=BOOL_T, val=z3.BoolVal(False))
    atyp = flatten_optional_type(a.typ)
    if isinstance(atyp, OptionalType):
        if "object" in targets:
            return SymVal(typ=BOOL_T, val=z3.BoolVal(True))
        matches = [_static_isinstance(atyp.inner, tn) for tn in targets]
        if any(m is True for m in matches):
            return SymVal(typ=BOOL_T, val=z3.Not(a.is_none))
        if all(m is False for m in matches):
            return SymVal(typ=BOOL_T, val=z3.BoolVal(False))
    else:
        matches = [_static_isinstance(atyp, tn) for tn in targets]
        if any(m is True for m in matches):
            return SymVal(typ=BOOL_T, val=z3.BoolVal(True))
        if all(m is False for m in matches):
            return SymVal(typ=BOOL_T, val=z3.BoolVal(False))
    ctx.add_unsupported(
        ReasonCode.UNSUPPORTED_CONSTRUCT,
        f"Cannot statically decide `{ast.unparse(node)}`.",
        node,
        "Annotate the first argument with a concrete builtin type.",
    )
    return None


def _coerce_bool_to_int(sv: SymVal) -> SymVal:
    if isinstance(sv.typ, BoolType):
        z3 = require_z3()
        return SymVal(typ=INT_T, val=z3.If(sv.val, z3.IntVal(1), z3.IntVal(0)))
    return sv


def _encode_math_builtin(
    canon: str,
    node: ast.Call,
    env: dict[str, SymVal],
    ctx: EncodeContext,
    path_cond: Any,
    branch_path: tuple[str, ...],
    record_checks: bool,
    inline_fn_cb: Any,
) -> SymVal | None:
    z3 = require_z3()
    loc = SourceLocation.from_node(ctx.filename, node)

    if canon == "math.gcd":
        if len(node.args) != 2:
            ctx.add_unsupported(
                ReasonCode.UNSUPPORTED_CONSTRUCT,
                f"Only 2-argument `math.gcd(a, b)` is modeled in SMT (`{ast.unparse(node)}`).",
                node,
                "Pass two `int` arguments to `math.gcd`.",
            )
            return None
        eval_res = _eval_args_seq(
            node.args, env, ctx, path_cond, branch_path, record_checks, inline_fn_cb
        )
        if eval_res is None:
            return None
        args_sv, cur_path = eval_res
        unwrapped: list[SymVal] = []
        for arg in args_sv:
            unw = _unwrap_non_none(
                arg, "math.gcd", node, env, ctx, cur_path, branch_path, record_checks
            )
            if unw is None:
                return None
            u_sv, cur_path = unw
            unwrapped.append(_coerce_bool_to_int(u_sv))
        args_sv = unwrapped
        for a in args_sv:
            if not isinstance(a.typ, IntType):
                if record_checks:
                    _record_type_error(
                        ctx, cur_path, loc, f"TypeError: math.gcd() requires integer arguments", branch_path, env
                    )
                return None
        if ctx.in_quantifier > 0:
            return None
        uf_key = "__uf_math_gcd"
        uf = canonical_uf(uf_key, (z3.IntSort(), z3.IntSort()), z3.IntSort())
        if uf_key not in ctx.emitted_uf_axioms:
            ctx.emitted_uf_axioms.add(uf_key)
            ctx.axioms.append(uf(z3.IntVal(0), z3.IntVal(0)) == z3.IntVal(0))
        r = uf(args_sv[0].val, args_sv[1].val)
        ctx.axioms.append(r >= 0)
        ctx.record_abstract_source(
            "math.gcd", loc, "math.gcd is modeled as an uninterpreted function"
        )
        return SymVal(typ=INT_T, val=r)

    if canon == "math.log":
        if len(node.args) == 2:
            ctx.add_unsupported(
                ReasonCode.UNSUPPORTED_CONSTRUCT,
                f"2-argument `math.log(x, base)` is not modeled in SMT (`{ast.unparse(node)}`).",
                node,
                "Rewrite `math.log(x, base)` using 1-argument `math.log(x)` or handle exceptions explicitly.",
            )
            return None
        if len(node.args) != 1:
            if record_checks:
                _record_type_error(
                    ctx,
                    path_cond,
                    loc,
                    "TypeError: `math.log` takes 1 or 2 arguments",
                    branch_path,
                    env,
                )
            return None
    elif len(node.args) != 1:
        if record_checks:
            _record_type_error(
                ctx, path_cond, loc, f"TypeError: `{canon}` takes exactly 1 argument", branch_path, env
            )
        return None
    before = len(ctx.obligations)
    a = encode_expr(
        node.args[0], env, ctx, path_cond, branch_path=branch_path, record_checks=record_checks, inline_fn_cb=inline_fn_cb
    )
    if a is None:
        return None
    cur_path = gate_path_after_obligations(path_cond, ctx.obligations[before:])
    unw_res = _unwrap_non_none(a, canon, node, env, ctx, cur_path, branch_path, record_checks)
    if unw_res is None:
        return None
    a, cur_path = unw_res
    a = _coerce_bool_to_int(a)

    if canon == "math.isqrt":
        if not isinstance(a.typ, IntType):
            if record_checks:
                _record_type_error(
                    ctx, cur_path, loc, f"TypeError: math.isqrt() requires int argument on line {loc.line}", branch_path, env
                )
            return None
        if record_checks:
            ctx.record_obligation(
                exc_type="ValueError",
                reason_code=ReasonCode.DOMAIN_ERROR,
                path_cond=cur_path,
                trigger_cond=(a.val < 0),
                location=loc,
                message=f"ValueError: isqrt() argument must be nonnegative on line {loc.line}",
                branch_path=branch_path,
                env=env,
            )
        if ctx.in_quantifier > 0:
            return None
        r = z3.Int(ctx.fresh_name("isqrt"))
        ctx.axioms.append(
            z3.Implies(
                conjoin(cur_path, a.val >= 0),
                z3.And(r >= 0, r * r <= a.val, (r + 1) * (r + 1) > a.val),
            )
        )
        return SymVal(typ=INT_T, val=r)

    if canon in ("math.floor", "math.ceil"):
        if isinstance(a.typ, IntType):
            return a
        if isinstance(a.typ, FloatType):
            if ctx.in_quantifier > 0:
                return None
            if record_checks:
                ctx.record_obligation(
                    exc_type="ValueError",
                    reason_code=ReasonCode.DOMAIN_ERROR,
                    path_cond=cur_path,
                    trigger_cond=z3.fpIsNaN(a.val),
                    location=loc,
                    message=f"ValueError: cannot convert float NaN to integer in {canon}() on line {loc.line}",
                    branch_path=branch_path,
                    env=env,
                )
                ctx.record_obligation(
                    exc_type="OverflowError",
                    reason_code=ReasonCode.OVERFLOW_ERROR,
                    path_cond=conjoin(cur_path, z3.Not(z3.fpIsNaN(a.val))),
                    trigger_cond=z3.fpIsInf(a.val),
                    location=loc,
                    message=f"OverflowError: cannot convert float infinity to integer in {canon}() on line {loc.line}",
                    branch_path=branch_path,
                    env=env,
                )
            r = z3.Int(ctx.fresh_name(canon.split(".")[-1]))
            fin = z3.And(z3.Not(z3.fpIsNaN(a.val)), z3.Not(z3.fpIsInf(a.val)))
            fr = z3.fpToReal(a.val)
            rr = z3.ToReal(r)
            ax = (
                z3.And(rr <= fr, fr < rr + 1)
                if canon == "math.floor"
                else z3.And(rr - 1 < fr, fr <= rr)
            )
            ctx.axioms.append(z3.Implies(conjoin(cur_path, fin), ax))
            return SymVal(typ=INT_T, val=r)
        if record_checks:
            _record_type_error(
                ctx, cur_path, loc, f"TypeError: {canon}() requires a real number on line {loc.line}", branch_path, env
            )
        return None

    if canon in ("math.log", "math.log2"):
        if isinstance(a.typ, IntType):
            if record_checks:
                ctx.record_obligation(
                    exc_type="ValueError",
                    reason_code=ReasonCode.DOMAIN_ERROR,
                    path_cond=cur_path,
                    trigger_cond=(a.val <= 0),
                    location=loc,
                    message=f"ValueError: {canon}() domain error (x <= 0) on line {loc.line}",
                    branch_path=branch_path,
                    env=env,
                )
            if ctx.in_quantifier > 0:
                return None
            uf_key = "__uf_math_log_int" if canon == "math.log" else "__uf_math_log2_int"
            uf = canonical_uf(uf_key, (z3.IntSort(),), fp64_sort())
            if uf_key not in ctx.emitted_uf_axioms:
                ctx.emitted_uf_axioms.add(uf_key)
                ctx.axioms.append(uf(z3.IntVal(1)) == z3.FPVal(0.0, fp64_sort()))
            r = uf(a.val)
            ok = conjoin(cur_path, a.val > 0)
            ctx.axioms.append(z3.Implies(ok, z3.And(z3.Not(z3.fpIsNaN(r)), z3.Not(z3.fpIsInf(r)))))
            ctx.record_abstract_source(
                canon, loc, f"{canon}(int) is modeled as an uninterpreted function"
            )
            if record_checks:
                ctx.float_obligations.append(
                    FloatObligation(ok, r, loc, ast.unparse(node), branch_path, ctx.from_inductive_loop)
                )
            return SymVal(typ=FLOAT_T, val=r)
        if isinstance(a.typ, FloatType):
            zero = z3.FPVal(0.0, fp64_sort())
            dom_bad = z3.fpLEQ(a.val, zero)
            if record_checks:
                ctx.record_obligation(
                    exc_type="ValueError",
                    reason_code=ReasonCode.DOMAIN_ERROR,
                    path_cond=cur_path,
                    trigger_cond=dom_bad,
                    location=loc,
                    message=f"ValueError: {canon}() domain error (x <= 0) on line {loc.line}",
                    branch_path=branch_path,
                    env=env,
                )
            if ctx.in_quantifier > 0:
                return None
            uf_key = "__uf_math_log_fp" if canon == "math.log" else "__uf_math_log2_fp"
            uf = canonical_uf(uf_key, (fp64_sort(),), fp64_sort())
            if uf_key not in ctx.emitted_uf_axioms:
                ctx.emitted_uf_axioms.add(uf_key)
                ctx.axioms.append(uf(z3.FPVal(1.0, fp64_sort())) == z3.FPVal(0.0, fp64_sort()))
            r = uf(a.val)
            ok = conjoin(cur_path, z3.Not(dom_bad))
            pos_fin = z3.And(z3.fpGT(a.val, zero), z3.Not(z3.fpIsInf(a.val)))
            ctx.axioms.append(
                z3.Implies(conjoin(cur_path, pos_fin), z3.And(z3.Not(z3.fpIsNaN(r)), z3.Not(z3.fpIsInf(r))))
            )
            ctx.axioms.append(z3.Implies(conjoin(cur_path, z3.fpIsNaN(a.val)), z3.fpIsNaN(r)))
            ctx.axioms.append(
                z3.Implies(
                    conjoin(cur_path, z3.And(z3.fpIsInf(a.val), z3.Not(z3.fpIsNegative(a.val)))),
                    z3.And(z3.fpIsInf(r), z3.Not(z3.fpIsNegative(r))),
                )
            )
            ctx.record_abstract_source(
                canon, loc, f"{canon}(float) is modeled as an uninterpreted function"
            )
            if record_checks:
                ctx.float_obligations.append(
                    FloatObligation(ok, r, loc, ast.unparse(node), branch_path, ctx.from_inductive_loop)
                )
            return SymVal(typ=FLOAT_T, val=r)
        if record_checks:
            _record_type_error(
                ctx, cur_path, loc, f"TypeError: {canon}() requires a real number on line {loc.line}", branch_path, env
            )
        return None

    before_fp = len(ctx.obligations)
    fp = as_fp(a, ctx, cur_path, node.args[0], branch_path, record_checks, env=env)
    fp_path = gate_path_after_obligations(cur_path, ctx.obligations[before_fp:])
    if fp is None:
        if record_checks and isinstance(
            a.typ, (StrType, ListType, DictType, TupleType, EmptyListType, EmptyDictType)
        ):
            _record_type_error(
                ctx, cur_path, loc, f"TypeError: must be real number in `{ast.unparse(node)}`", branch_path, env
            )
            return None
        ctx.add_unsupported(
            ReasonCode.UNSUPPORTED_CONSTRUCT,
            f"Unsupported operand type for `{canon}` in `{ast.unparse(node)}`.",
            node,
            f"Pass `int` or `float` to `{canon}`.",
        )
        return None

    if canon == "math.sqrt":
        zero = z3.FPVal(0.0, fp64_sort())
        dom_bad = z3.fpLT(fp, zero)
        if record_checks:
            ctx.record_obligation(
                exc_type="ValueError",
                reason_code=ReasonCode.DOMAIN_ERROR,
                path_cond=fp_path,
                trigger_cond=dom_bad,
                location=loc,
                message=f"ValueError: math.sqrt domain error (x < 0) on line {loc.line}",
                branch_path=branch_path,
                env=env,
            )
        res = z3.fpSqrt(z3.RNE(), fp)
        if record_checks:
            ctx.float_obligations.append(
                FloatObligation(
                    conjoin(fp_path, z3.Not(dom_bad)),
                    res,
                    loc,
                    ast.unparse(node),
                    branch_path,
                    ctx.from_inductive_loop,
                )
            )
        return SymVal(typ=FLOAT_T, val=res)

    if canon == "math.fabs":
        res = z3.fpAbs(fp)
        if record_checks:
            ctx.float_obligations.append(
                FloatObligation(
                    fp_path, res, loc, ast.unparse(node), branch_path, ctx.from_inductive_loop
                )
            )
        return SymVal(typ=FLOAT_T, val=res)

    if canon == "math.isnan":
        return SymVal(typ=BOOL_T, val=z3.fpIsNaN(fp))
    if canon == "math.isinf":
        return SymVal(typ=BOOL_T, val=z3.fpIsInf(fp))
    if canon == "math.isfinite":
        return SymVal(typ=BOOL_T, val=z3.And(z3.Not(z3.fpIsNaN(fp)), z3.Not(z3.fpIsInf(fp))))

    if canon in ("math.sin", "math.cos"):
        if record_checks:
            ctx.record_obligation(
                exc_type="ValueError",
                reason_code=ReasonCode.DOMAIN_ERROR,
                path_cond=fp_path,
                trigger_cond=z3.fpIsInf(fp),
                location=loc,
                message=f"ValueError: {canon}() domain error on infinity at line {loc.line}",
                branch_path=branch_path,
                env=env,
            )
        if ctx.in_quantifier > 0:
            return None
        fp64 = fp64_sort()
        uf_key = "__uf_math_sin" if canon == "math.sin" else "__uf_math_cos"
        uf = canonical_uf(uf_key, (fp64,), fp64)
        if uf_key not in ctx.emitted_uf_axioms:
            ctx.emitted_uf_axioms.add(uf_key)
            if canon == "math.sin":
                ctx.axioms.append(uf(z3.FPVal(0.0, fp64)) == z3.FPVal(0.0, fp64))
                ctx.axioms.append(uf(z3.fpMinusZero(fp64)) == z3.fpMinusZero(fp64))
            else:
                ctx.axioms.append(uf(z3.FPVal(0.0, fp64)) == z3.FPVal(1.0, fp64))
                ctx.axioms.append(uf(z3.fpMinusZero(fp64)) == z3.FPVal(1.0, fp64))
        r = uf(fp)
        fin = z3.And(z3.Not(z3.fpIsNaN(fp)), z3.Not(z3.fpIsInf(fp)))
        ctx.axioms.append(
            z3.Implies(
                conjoin(fp_path, fin),
                z3.And(
                    z3.fpGEQ(r, z3.FPVal(-1.0, fp64)),
                    z3.fpLEQ(r, z3.FPVal(1.0, fp64)),
                ),
            )
        )
        ctx.axioms.append(z3.Implies(conjoin(fp_path, z3.fpIsNaN(fp)), z3.fpIsNaN(r)))
        ctx.record_abstract_source(
            canon, loc, f"{canon} is modeled as an uninterpreted function"
        )
        if record_checks:
            ctx.float_obligations.append(
                FloatObligation(
                    conjoin(fp_path, z3.Not(z3.fpIsInf(fp))),
                    r,
                    loc,
                    ast.unparse(node),
                    branch_path,
                    ctx.from_inductive_loop,
                )
            )
        return SymVal(typ=FLOAT_T, val=r)

    return None


def _const_scalar_for_str(expr: ast.expr) -> tuple[bool, Any]:
    """Extract a compile-time ``int``/``float``/``bool``/``str``/``None`` constant."""
    if isinstance(expr, ast.Constant) and type(expr.value) in (int, float, bool, str, type(None)):
        return (True, expr.value)
    if isinstance(expr, ast.UnaryOp) and isinstance(expr.op, (ast.UAdd, ast.USub)):
        ok, inner = _const_scalar_for_str(expr.operand)
        if ok and type(inner) in (int, float, bool):
            return (True, +inner if isinstance(expr.op, ast.UAdd) else -inner)
    return (False, None)


def _encode_str_repr_symval(
    canon: str,
    a: SymVal,
    loc: SourceLocation,
    env: Mapping[str, SymVal],
    ctx: EncodeContext,
    cur_path: Any,
    branch_path: tuple[str, ...],
    record_checks: bool,
) -> SymVal | None:
    """Encode ``str(a)`` or ``repr(a)`` for exact scalar/optional types, or ``None`` to fall back."""
    z3 = require_z3()
    atyp = flatten_optional_type(a.typ)

    if isinstance(atyp, NoneType):
        return SymVal(typ=STR_T, val=z3.StringVal("None"), length=z3.IntVal(4))

    if isinstance(atyp, BoolType):
        val = z3.If(a.val, z3.StringVal("True"), z3.StringVal("False"))
        length = z3.If(a.val, z3.IntVal(4), z3.IntVal(5))
        return SymVal(typ=STR_T, val=val, length=length)

    if isinstance(atyp, StrType):
        if canon == "builtins.str":
            return a
        uf_key = "__uf_repr_str"
        r = apply_canonical_uf(uf_key, (z3.StringSort(),), z3.StringSort(), (a.val,))
        if ctx.in_quantifier == 0:
            ctx.axioms.append(z3.Length(r) >= 2)
        ctx.record_abstract_source(
            canon, loc, "repr(str) is modeled as an uninterpreted function"
        )
        return SymVal(typ=STR_T, val=r, length=z3.Length(r))

    if isinstance(atyp, IntType):
        if record_checks:
            may_v = z3.Bool(ctx.fresh_name("may_str_int_ve"))
            ctx.may_raise_flags.append(may_v)
            digit_overflow = z3.Or(
                a.val >= z3.IntVal(_INT_STR_DIGITS_MIN_OVERFLOW),
                a.val <= z3.IntVal(-_INT_STR_DIGITS_MIN_OVERFLOW),
            )
            ctx.record_obligation(
                exc_type="ValueError",
                reason_code=ReasonCode.UNHANDLED_RAISE,
                path_cond=cur_path,
                trigger_cond=z3.And(may_v, digit_overflow),
                location=loc,
                message=(
                    f"callee `{canon}` may raise `ValueError` on line {loc.line} "
                    "(integer may exceed sys.get_int_max_str_digits())"
                ),
                branch_path=branch_path,
                env=env,
                is_may_raise=True,
            )
        uf_key = "__uf_str_int"
        uf = canonical_uf(uf_key, (z3.IntSort(),), z3.StringSort())
        if ctx.in_quantifier == 0 and uf_key not in ctx.emitted_uf_axioms:
            ctx.emitted_uf_axioms.add(uf_key)
            ctx.axioms.append(uf(z3.IntVal(0)) == z3.StringVal("0"))
        r = uf(a.val)
        if ctx.in_quantifier == 0:
            ctx.axioms.append(z3.Length(r) >= 1)
            ctx.axioms.append((r == z3.StringVal("0")) == (a.val == 0))
        ctx.record_abstract_source(
            canon, loc, f"{canon}(int) is modeled as an uninterpreted function"
        )
        return SymVal(typ=STR_T, val=r, length=z3.Length(r))

    if isinstance(atyp, FloatType):
        fp64 = fp64_sort()
        uf_key = "__uf_str_float"
        uf = canonical_uf(uf_key, (fp64,), z3.StringSort())
        if ctx.in_quantifier == 0 and uf_key not in ctx.emitted_uf_axioms:
            ctx.emitted_uf_axioms.add(uf_key)
            ctx.axioms.append(uf(z3.FPVal(0.0, fp64)) == z3.StringVal("0.0"))
            ctx.axioms.append(uf(z3.fpMinusZero(fp64)) == z3.StringVal("-0.0"))
            ctx.axioms.append(uf(z3.fpPlusInfinity(fp64)) == z3.StringVal("inf"))
            ctx.axioms.append(uf(z3.fpMinusInfinity(fp64)) == z3.StringVal("-inf"))
            ctx.axioms.append(uf(z3.fpNaN(fp64)) == z3.StringVal("nan"))
        r = uf(a.val)
        if ctx.in_quantifier == 0:
            ctx.axioms.append(z3.Length(r) >= 1)
            ctx.axioms.append(
                (r == z3.StringVal("0.0"))
                == z3.And(z3.fpIsZero(a.val), z3.Not(z3.fpIsNegative(a.val)))
            )
            ctx.axioms.append(
                (r == z3.StringVal("-0.0"))
                == z3.And(z3.fpIsZero(a.val), z3.fpIsNegative(a.val))
            )
            ctx.axioms.append(
                (r == z3.StringVal("inf"))
                == z3.And(z3.fpIsInf(a.val), z3.Not(z3.fpIsNegative(a.val)))
            )
            ctx.axioms.append(
                (r == z3.StringVal("-inf"))
                == z3.And(z3.fpIsInf(a.val), z3.fpIsNegative(a.val))
            )
            ctx.axioms.append((r == z3.StringVal("nan")) == z3.fpIsNaN(a.val))
        ctx.record_abstract_source(
            canon, loc, f"{canon}(float) is modeled as an uninterpreted function"
        )
        return SymVal(typ=STR_T, val=r, length=z3.Length(r))

    if isinstance(atyp, OptionalType):
        inner = _encode_str_repr_symval(
            canon,
            unwrap_opt(a),
            loc,
            env,
            ctx,
            conjoin(cur_path, z3.Not(a.is_none)),
            branch_path,
            record_checks,
        )
        if inner is not None:
            val = z3.If(a.is_none, z3.StringVal("None"), inner.val)
            length = z3.If(a.is_none, z3.IntVal(4), inner.length)
            return SymVal(typ=STR_T, val=val, length=length)

    return None


def _encode_str_repr_call(
    canon: str,
    node: ast.Call,
    env: dict[str, SymVal],
    ctx: EncodeContext,
    path_cond: Any,
    branch_path: tuple[str, ...],
    record_checks: bool,
    inline_fn_cb: Any,
) -> SymVal | None:
    """Encode 1-argument unshadowed ``builtins.str`` / ``builtins.repr``."""
    z3 = require_z3()
    loc = SourceLocation.from_node(ctx.filename, node)
    arg_node = node.args[0]

    is_const, cval = _const_scalar_for_str(arg_node)
    if is_const:
        if type(cval) is int and abs(cval) >= _INT_STR_DIGITS_MIN_OVERFLOW:
            return _encode_str_repr_symval(
                canon,
                SymVal(typ=INT_T, val=z3.IntVal(cval)),
                loc,
                env,
                ctx,
                path_cond,
                branch_path,
                record_checks,
            )
        if type(cval) is float and record_checks:
            ctx.float_obligations.append(
                FloatObligation(
                    path_cond,
                    fp_val_from_python(cval),
                    loc,
                    ast.unparse(arg_node),
                    branch_path,
                    ctx.from_inductive_loop,
                )
            )
        try:
            folded = str(cval) if canon == "builtins.str" else repr(cval)
        except ValueError:
            if record_checks:
                ctx.record_obligation(
                    exc_type="ValueError",
                    reason_code=ReasonCode.UNHANDLED_RAISE,
                    path_cond=path_cond,
                    trigger_cond=z3.BoolVal(True),
                    location=loc,
                    message=f"ValueError: `{canon}` exceeds integer string conversion limit on line {loc.line}",
                    branch_path=branch_path,
                    env=env,
                )
            return None
        s = z3.StringVal(folded)
        return SymVal(typ=STR_T, val=s, length=z3.IntVal(len(folded)))

    before = len(ctx.obligations)
    a = encode_expr(
        arg_node,
        env,
        ctx,
        path_cond,
        branch_path=branch_path,
        record_checks=record_checks,
        inline_fn_cb=inline_fn_cb,
    )
    if a is None:
        return None
    cur_path = gate_path_after_obligations(path_cond, ctx.obligations[before:])

    encoded = _encode_str_repr_symval(
        canon, a, loc, env, ctx, cur_path, branch_path, record_checks
    )
    if encoded is not None:
        return encoded

    stub = ctx.stubs.lookup(canon)
    if stub is not None:
        bound_res = bind_sym_args(
            stub.function,
            [a],
            {},
            node,
            ctx,
            cur_path,
            branch_path,
            record_checks,
            env=env,
            allow_unannotated=False,
            skip_receiver=stub.function.has_implicit_receiver(),
            pos_nodes=[arg_node],
            kw_nodes={},
            callee_mod=None,
            arity_mismatch=ArityMismatchPolicy.UNSUPPORTED,
        )
        if bound_res is None:
            return None
        bound, arg_node_map, bind_path = bound_res
        return summarize_contract_call(
            stub.function,
            bound,
            node,
            ctx,
            bind_path,
            branch_path,
            record_checks,
            caller_env=env,
            arg_node_map=arg_node_map,
            stub_name=stub.canonical_name,
        )

    ctx.add_unsupported(
        ReasonCode.UNSUPPORTED_CONSTRUCT,
        f"Unsupported argument type in `{ast.unparse(node)}`.",
        node,
        "Pass an int, float, bool, str, or None value.",
    )
    return None


class ArityMismatchPolicy(Enum):
    """How ``bind_sym_args`` treats calls that do not bind to the callee's declared signature.

    ``RAISE_TYPE_ERROR`` applies to workspace functions, whose source signature is the
    ground truth, so a binding failure is a definite ``TypeError``. ``UNSUPPORTED``
    applies to trusted ``.guarantees.pyi`` stubs, whose signatures may approximate
    overloads, variadics, or keyword options; a mismatch is reported as an unsupported
    construct (``INCONCLUSIVE``) instead of an assumed ``TypeError``.
    """

    RAISE_TYPE_ERROR = "raise_type_error"
    UNSUPPORTED = "unsupported"


def bind_sym_args(
    fn: ParsedFunction,
    pos_args: list[SymVal],
    kw_args: dict[str, SymVal],
    call_node: ast.Call,
    ctx: EncodeContext,
    path_cond: Any,
    branch_path: tuple[str, ...],
    record_checks: bool,
    *,
    env: Mapping[str, SymVal],
    allow_unannotated: bool = False,
    skip_receiver: bool = False,
    pos_nodes: list[ast.expr] | None = None,
    kw_nodes: dict[str, ast.expr] | None = None,
    callee_mod: ParsedModule | None = None,
    arity_mismatch: ArityMismatchPolicy = ArityMismatchPolicy.RAISE_TYPE_ERROR,
) -> tuple[dict[str, SymVal], dict[str, ast.expr], Any] | None:
    """Bind call arguments strictly following Python's ``inspect.Signature.bind`` rules."""
    z3 = require_z3()
    loc = SourceLocation.from_node(ctx.filename, call_node)
    sig = fn.node.args

    def _reject_binding(msg: str) -> None:
        if arity_mismatch is ArityMismatchPolicy.UNSUPPORTED:
            ctx.add_unsupported(
                ReasonCode.UNSUPPORTED_CONSTRUCT,
                f"Call `{ast.unparse(call_node)}` does not match the declared stub signature of "
                f"`{fn.qualname}` ({msg}).",
                call_node,
                f"Extend the `{fn.qualname}` stub signature to cover this call form.",
            )
        elif record_checks:
            _record_type_error(ctx, path_cond, loc, f"TypeError: {msg}", branch_path, env)

    if sig.vararg is not None or sig.kwarg is not None:
        ctx.add_unsupported(
            ReasonCode.STAR_ARGS,
            f"Callee `{fn.qualname}` accepts variadic `*args`/`**kwargs`, unsupported in SMT.",
            call_node,
            "Use fixed explicit parameters.",
        )
        return None

    posonly = list(sig.posonlyargs)
    regular = list(sig.args)
    kwonly = list(sig.kwonlyargs)
    all_pos = posonly + regular
    defaults = list(sig.defaults)
    kw_defaults = list(sig.kw_defaults)

    if skip_receiver and all_pos:
        if posonly:
            posonly = posonly[1:]
        else:
            regular = regular[1:]
        all_pos = posonly + regular
        if len(defaults) > len(all_pos):
            defaults = defaults[len(defaults) - len(all_pos) :]

    posonly_names = {a.arg for a in posonly}
    regular_names = {a.arg for a in regular}
    kwonly_names = {a.arg for a in kwonly}
    all_nodes_by_name = {a.arg: a for a in (*all_pos, *kwonly)}

    default_by_name: dict[str, ast.expr] = {}
    num_no_default = len(all_pos) - len(defaults)
    for idx, d_expr in enumerate(defaults):
        default_by_name[all_pos[num_no_default + idx].arg] = d_expr
    for karg, kd_expr in zip(kwonly, kw_defaults):
        if kd_expr is not None:
            default_by_name[karg.arg] = kd_expr

    if len(pos_args) > len(all_pos):
        _reject_binding(
            f"`{fn.qualname}` takes {len(all_pos)} positional arguments but {len(pos_args)} were given"
        )
        return None

    raw_bound: dict[str, SymVal] = {}
    arg_node_map: dict[str, ast.expr] = {}
    for i, sv in enumerate(pos_args):
        pname = all_pos[i].arg
        raw_bound[pname] = sv
        if pos_nodes is not None and i < len(pos_nodes):
            arg_node_map[pname] = pos_nodes[i]

    for k, sv in kw_args.items():
        if k in posonly_names:
            _reject_binding(f"`{fn.qualname}` got positional-only argument `{k}` passed as keyword")
            return None
        if k not in regular_names and k not in kwonly_names:
            _reject_binding(f"`{fn.qualname}` got an unexpected keyword argument `{k}`")
            return None
        if k in raw_bound:
            _reject_binding(f"`{fn.qualname}` got multiple values for argument `{k}`")
            return None
        raw_bound[k] = sv
        if kw_nodes is not None and k in kw_nodes:
            arg_node_map[k] = kw_nodes[k]

    # Populate omitted defaults or reject missing required parameters.
    for arg_node in (*all_pos, *kwonly):
        pname = arg_node.arg
        if pname in raw_bound:
            continue
        if pname not in default_by_name:
            _reject_binding(f"`{fn.qualname}` missing required argument `{pname}`")
            return None
        d_expr = default_by_name[pname]
        if isinstance(d_expr, ast.Constant) and d_expr.value is Ellipsis:
            ctx.add_unsupported(
                ReasonCode.UNSUPPORTED_CONSTRUCT,
                f"Stub default value `...` for `{fn.qualname}({pname}=...)` cannot be encoded.",
                call_node,
                f"Pass `{pname}` explicitly at the call site.",
            )
            return None
        prev_caller, prev_mod, prev_se = ctx.caller, ctx.module, ctx.allow_side_effects
        prev_filename = ctx.filename
        ctx.caller = fn
        if callee_mod is not None:
            ctx.module = callee_mod
        ctx.filename = fn.filename
        ctx.allow_side_effects = False
        try:
            dsv = encode_expr(d_expr, {}, ctx, path_cond, record_checks=False)
        finally:
            ctx.caller = prev_caller
            ctx.module = prev_mod
            ctx.filename = prev_filename
            ctx.allow_side_effects = prev_se
        if dsv is None:
            return None
        raw_bound[pname] = dsv

    # Enforce strict parameter type compatibility.
    cur_path = path_cond
    typed_bound: dict[str, SymVal] = {}
    from guarantees.analyzer.static_types import annotation_scope_id

    c_scope = callee_mod.scope if callee_mod is not None else None
    c_sid = annotation_scope_id(fn.node, c_scope)
    for pname, sv in raw_bound.items():
        pnode = all_nodes_by_name[pname]
        expected_t = flatten_optional_type(
            parse_type_annotation(pnode.annotation, scope=c_scope, scope_id=c_sid)
        )
        if allow_unannotated and isinstance(expected_t, UnknownType) and expected_t.raw == "unannotated":
            typed_bound[pname] = sv
            continue
        actual_t = flatten_optional_type(sv.typ)
        # Allow narrowing `Optional[T]` -> `T` while emitting a NONE_DEREFERENCE obligation.
        actual_is_opt = isinstance(actual_t, OptionalType)
        expected_is_opt = isinstance(expected_t, OptionalType)
        actual_inner = actual_t.inner if actual_is_opt else actual_t
        target_inner = expected_t.inner if expected_is_opt else expected_t
        if actual_is_opt and not expected_is_opt:
            inner_compat = strict_types_compatible(actual_inner, expected_t)
            if inner_compat is True:
                if record_checks:
                    _record_type_error(
                        ctx,
                        cur_path,
                        loc,
                        f"TypeError: argument `{pname}` to `{fn.qualname}` may be None",
                        branch_path,
                        env,
                        reason_code=ReasonCode.NONE_DEREFERENCE,
                        trigger=sv.is_none,
                    )
                cur_path = conjoin(cur_path, z3.Not(sv.is_none))
                typed_bound[pname] = unwrap_opt(sv)
                continue
        compat = strict_types_compatible(actual_t, expected_t)
        if compat is False:
            # Support Python numeric widening (bool -> int -> float) while preserving optionality.
            widening = (
                (isinstance(actual_inner, BoolType) and isinstance(target_inner, IntType))
                or (isinstance(actual_inner, BoolType) and isinstance(target_inner, FloatType))
                or (isinstance(actual_inner, IntType) and isinstance(target_inner, FloatType))
            )
            if widening:
                inner_sv = unwrap_opt(sv) if actual_is_opt else sv
                conv_path = cur_path
                if actual_is_opt and not expected_is_opt:
                    if record_checks:
                        _record_type_error(
                            ctx,
                            cur_path,
                            loc,
                            f"TypeError: argument `{pname}` to `{fn.qualname}` may be None",
                            branch_path,
                            env,
                            reason_code=ReasonCode.NONE_DEREFERENCE,
                            trigger=sv.is_none,
                        )
                    cur_path = conjoin(cur_path, z3.Not(sv.is_none))
                    conv_path = cur_path
                elif actual_is_opt:
                    conv_path = conjoin(cur_path, z3.Not(sv.is_none))
                arg_node = arg_node_map.get(pname, call_node)
                is_stub_boundary = arity_mismatch is ArityMismatchPolicy.UNSUPPORTED
                if not is_stub_boundary:
                    # Python passes the exact int/bool object without coercion, whereas a
                    # workspace callee contract was verified only under its narrower annotated
                    # type (float/int). Implicit widening hides OverflowError (e.g. x + 1.0),
                    # strict @returns(type=int) bool mismatches, and |n| > 2**53 precision loss,
                    # while emitting OverflowError at the call site falsely refutes total bodies.
                    ctx.add_unsupported(
                        ReasonCode.UNSUPPORTED_CONSTRUCT,
                        f"Implicit numeric widening from `{actual_t}` to `{expected_t}` for argument `{pname}` in workspace call `{fn.qualname}` is unsupported in SMT.",
                        arg_node,
                        f"Convert `{pname}` explicitly (e.g. `float(...)` or `int(...)`) before calling `{fn.qualname}`.",
                    )
                    return None
                widened_sv: SymVal | None = None
                if isinstance(actual_inner, BoolType) and isinstance(target_inner, IntType):
                    widened_sv = SymVal(
                        typ=INT_T,
                        val=z3.If(inner_sv.val, z3.IntVal(1), z3.IntVal(0)),
                    )
                elif isinstance(actual_inner, BoolType) and isinstance(target_inner, FloatType):
                    widened_sv = SymVal(
                        typ=FLOAT_T,
                        val=z3.If(
                            inner_sv.val,
                            z3.FPVal(1.0, fp64_sort()),
                            z3.FPVal(0.0, fp64_sort()),
                        ),
                    )
                elif isinstance(actual_inner, IntType) and isinstance(target_inner, FloatType):
                    before_fp = len(ctx.obligations)
                    fp_val = as_fp(
                        inner_sv,
                        ctx,
                        conv_path,
                        arg_node,
                        branch_path,
                        record_checks,
                        env=env,
                    )
                    if fp_val is not None:
                        if record_checks:
                            cur_path = gate_path_after_obligations(
                                cur_path, ctx.obligations[before_fp:]
                            )
                        widened_sv = SymVal(typ=FLOAT_T, val=fp_val)
                if widened_sv is not None:
                    if expected_is_opt:
                        typed_bound[pname] = SymVal(
                            typ=make_optional(widened_sv.typ),
                            val=widened_sv.val,
                            is_none=sv.is_none if actual_is_opt else z3.BoolVal(False),
                        )
                    else:
                        typed_bound[pname] = widened_sv
                    continue
            if arity_mismatch is ArityMismatchPolicy.UNSUPPORTED:
                ctx.add_unsupported(
                    ReasonCode.UNSUPPORTED_CONSTRUCT,
                    f"Call `{ast.unparse(call_node)}` argument `{pname}` does not match the "
                    f"declared stub signature of `{fn.qualname}`.",
                    call_node,
                    f"Extend the `{fn.qualname}` stub signature to cover this argument type.",
                )
                return None
            if record_checks:
                _record_type_error(
                    ctx,
                    cur_path,
                    loc,
                    f"TypeError: incompatible type for argument `{pname}` in call to `{fn.qualname}`",
                    branch_path,
                    env,
                    reason_code=(
                        ReasonCode.NONE_DEREFERENCE
                        if isinstance(actual_t, NoneType)
                        else ReasonCode.UNHANDLED_RAISE
                    ),
                )
            return None
        if compat is None:
            ctx.add_unsupported(
                ReasonCode.UNSUPPORTED_CONSTRUCT,
                f"Cannot verify argument type for `{pname}` in call to `{fn.qualname}`.",
                call_node,
                f"Add concrete type annotations to `{fn.qualname}`.",
            )
            return None
        if isinstance(actual_t, EmptyListType) and isinstance(expected_t, ListType):
            mat = materialize_empty_list(sv, expected_t.elem)
            if mat is not None:
                sv = mat
        elif isinstance(actual_t, EmptyDictType) and isinstance(expected_t, DictType):
            mat = materialize_empty_dict(sv, expected_t.key, expected_t.val)
            if mat is not None:
                sv = mat
        elif isinstance(expected_t, OptionalType):
            exp_inner = expected_t.inner
            if isinstance(actual_t, EmptyListType) and isinstance(exp_inner, ListType):
                mat = materialize_empty_list(sv, exp_inner.elem)
                if mat is not None:
                    sv = SymVal(
                        typ=make_optional(exp_inner),
                        val=mat.val,
                        length=mat.length,
                        is_none=z3.BoolVal(False),
                        alias_origins=mat.alias_origins,
                    )
            elif (
                isinstance(actual_t, OptionalType)
                and isinstance(actual_t.inner, EmptyListType)
                and isinstance(exp_inner, ListType)
            ):
                mat = materialize_empty_list(unwrap_opt(sv), exp_inner.elem)
                if mat is not None:
                    sv = SymVal(
                        typ=make_optional(exp_inner),
                        val=mat.val,
                        length=mat.length,
                        is_none=sv.is_none,
                        alias_origins=mat.alias_origins,
                    )
            elif isinstance(actual_t, EmptyDictType) and isinstance(exp_inner, DictType):
                mat = materialize_empty_dict(sv, exp_inner.key, exp_inner.val)
                if mat is not None:
                    sv = SymVal(
                        typ=make_optional(exp_inner),
                        val=mat.val,
                        has_key=mat.has_key,
                        length=mat.length,
                        is_none=z3.BoolVal(False),
                        alias_origins=mat.alias_origins,
                    )
            elif (
                isinstance(actual_t, OptionalType)
                and isinstance(actual_t.inner, EmptyDictType)
                and isinstance(exp_inner, DictType)
            ):
                mat = materialize_empty_dict(unwrap_opt(sv), exp_inner.key, exp_inner.val)
                if mat is not None:
                    sv = SymVal(
                        typ=make_optional(exp_inner),
                        val=mat.val,
                        has_key=mat.has_key,
                        length=mat.length,
                        is_none=sv.is_none,
                        alias_origins=mat.alias_origins,
                    )
        typed_bound[pname] = sv

    return (typed_bound, arg_node_map, cur_path)


def _record_float_obligations_for_value(
    sv: SymVal,
    path_cond: Any,
    loc: SourceLocation,
    expr_text: str,
    branch_path: tuple[str, ...],
    ctx: EncodeContext,
) -> None:
    z3 = require_z3()
    typ = flatten_optional_type(sv.typ)
    if isinstance(typ, FloatType):
        ctx.float_obligations.append(
            FloatObligation(
                path_cond=path_cond,
                fp_val=sv.val,
                location=loc,
                expr_text=expr_text,
                branch_path=branch_path,
                from_inductive_loop=ctx.from_inductive_loop,
            )
        )
    elif isinstance(typ, OptionalType):
        _record_float_obligations_for_value(
            unwrap_opt(sv),
            conjoin(path_cond, z3.Not(sv.is_none)),
            loc,
            expr_text,
            branch_path,
            ctx,
        )
    elif isinstance(typ, TupleType) and not typ.homogeneous:
        for idx, elem in enumerate(sv.tuple_elems):
            _record_float_obligations_for_value(
                elem, path_cond, loc, f"{expr_text}[{idx}]", branch_path, ctx
            )
    elif isinstance(typ, ListType) and isinstance(typ.elem, FloatType):
        idx = z3.Int(ctx.fresh_name("ret_fi"))
        el = z3.Select(sv.val, idx)
        ctx.float_obligations.append(
            FloatObligation(
                path_cond=conjoin(path_cond, z3.And(idx >= 0, idx < sv.length)),
                fp_val=el,
                location=loc,
                expr_text=f"{expr_text}[*]",
                branch_path=branch_path,
                from_inductive_loop=ctx.from_inductive_loop,
            )
        )


def _uf_scalar_sort_and_tag(typ: StaticType) -> tuple[Any, str] | None:
    """Return ``(z3_sort, tag)`` for plain non-optional scalar/string types."""
    z3 = require_z3()
    if isinstance(typ, IntType):
        return (z3.IntSort(), "int")
    if isinstance(typ, BoolType):
        return (z3.BoolSort(), "bool")
    if isinstance(typ, FloatType):
        return (fp64_sort(), "fp64")
    if isinstance(typ, StrType):
        return (z3.StringSort(), "str")
    return None


def _encode_uf_owner(owner: str) -> str:
    """Injectively encode a callee identifier for use in canonical UF keys."""
    return "".join(ch if ch.isalnum() else f"_{ord(ch):02x}_" for ch in owner)


def summarize_contract_call(
    callee: ParsedFunction,
    bound: dict[str, SymVal],
    call_node: ast.Call,
    ctx: EncodeContext,
    path_cond: Any,
    branch_path: tuple[str, ...],
    record_checks: bool,
    *,
    caller_env: dict[str, SymVal],
    arg_node_map: Mapping[str, ast.expr],
    callee_mod: ParsedModule | None = None,
    stub_name: str | None = None,
) -> SymVal | None:
    """Summarize a decorated function or stub call using its verified contract."""
    z3 = require_z3()
    loc = SourceLocation.from_node(ctx.filename, call_node)
    label = stub_name or callee.qualname

    if ctx.in_quantifier > 0:
        ctx.add_unsupported(
            ReasonCode.UNSUPPORTED_CONSTRUCT,
            f"Contract-summarized call `{label}(...)` inside a quantifier is unsupported.",
            call_node,
            "Avoid calling summarized functions inside `all(...)` / `any(...)`.",
        )
        return None

    if (
        stub_name is None
        and callee is ctx.caller
        and not callee.get_guarantees(GuaranteeKind.TERMINATES)
    ):
        ctx.add_unsupported(
            ReasonCode.UNSUPPORTED_CONSTRUCT,
            f"Recursive contract assumption on `{callee.qualname}` requires a verified `@terminates` guarantee.",
            call_node,
            "Add `@terminates` with `# decreases: ...` to the recursive function.",
        )
        return None

    # Encode all callee @requires preconditions inside the callee's own scope.
    pre_clauses: list[Any] = []
    pre_all_encoded = True
    prev_caller = ctx.caller
    prev_mod = ctx.module
    prev_filename = ctx.filename
    prev_se = ctx.allow_side_effects
    ctx.caller = callee
    if callee_mod is not None:
        ctx.module = callee_mod
    ctx.allow_side_effects = False
    try:
        for req in callee.get_guarantees(GuaranteeKind.REQUIRES):
            if req.predicate_ast is None:
                pre_all_encoded = False
                ctx.filename = prev_filename
                ctx.add_unsupported(
                    ReasonCode.UNSUPPORTED_CONSTRUCT,
                    f"Callee `{label}` has a non-lambda `@requires` predicate that cannot be checked in SMT.",
                    call_node,
                    f"Rewrite `{label}`'s `@requires` using an inline lambda.",
                )
                continue
            ctx.filename = callee.filename
            try:
                pred_bool = encode_lambda_predicate(req.predicate_ast, bound, ctx, path_cond)
            finally:
                ctx.filename = prev_filename
            if pred_bool is None:
                pre_all_encoded = False
                continue
            pre_clauses.append(pred_bool)
            if record_checks:
                is_domain_stub = stub_name in _DOMAIN_GUARDED_MATH_STUBS
                exc = "ValueError" if is_domain_stub else "ContractViolation"
                ctx.record_obligation(
                    exc_type=exc,
                    reason_code=ReasonCode.CALLEE_PRECONDITION_FAILED,
                    path_cond=path_cond,
                    trigger_cond=z3.Not(pred_bool),
                    location=loc,
                    message=f"call to `{label}` may violate its @requires precondition on line {loc.line}",
                    branch_path=branch_path,
                    env=caller_env,
                    aborts_normal_flow=is_domain_stub,
                )
    finally:
        ctx.caller = prev_caller
        ctx.module = prev_mod
        ctx.filename = prev_filename
        ctx.allow_side_effects = prev_se

    pre_ok = z3.And(*pre_clauses) if pre_clauses else z3.BoolVal(True)
    post_path = conjoin(path_cond, pre_ok)

    # Check transitive declared exceptions across ALL @no_raise decorators on callee.
    call_ok_path = post_path
    if record_checks:
        nr_specs = callee.get_guarantees(GuaranteeKind.NO_RAISE)
        if not nr_specs:
            if ctx.require_callee_no_raise or ctx.try_depth > 0:
                ctx.add_unsupported(
                    ReasonCode.MISSING_CALLEE_SPEC,
                    f"Callee `{label}` does not declare `@no_raise`, so uncaught exceptions cannot be ruled out.",
                    call_node,
                    f"Annotate `{label}` with `@no_raise` or `@no_raise(allowed=(...))`.",
                )
        else:
            seen_exc: set[str] = set()
            for nr in nr_specs:
                for exc_name in nr.allowed_exceptions:
                    if exc_name in seen_exc:
                        continue
                    seen_exc.add(exc_name)
                    if stub_name in _DOMAIN_GUARDED_MATH_STUBS and exc_name == "ValueError":
                        continue
                    may_flag = z3.Bool(ctx.fresh_name(f"may_raise_{exc_name.replace('.', '_')}"))
                    ctx.may_raise_flags.append(may_flag)
                    ctx.record_abstract_source(
                        label, loc, f"callee `{label}` may raise `{exc_name}`"
                    )
                    ctx.record_obligation(
                        exc_type=exc_name,
                        reason_code=ReasonCode.UNHANDLED_RAISE,
                        path_cond=post_path,
                        trigger_cond=may_flag,
                        location=loc,
                        message=f"callee `{label}` may raise `{exc_name}` on line {loc.line}",
                        branch_path=branch_path,
                        env=caller_env,
                        is_may_raise=True,
                    )
                    call_ok_path = conjoin(call_ok_path, z3.Not(may_flag))

    # Havoc mutable arguments passed to non-@pure / non-@read_only callees.
    is_read_only = any(
        g.kind in (GuaranteeKind.PURE, GuaranteeKind.READ_ONLY) for g in callee.guarantees
    )
    did_havoc = False
    if not is_read_only:
        mut_params = [p for p, sv in bound.items() if is_mutable_container_type(sv.typ)]
        if mut_params:
            if not ctx.allow_side_effects:
                ctx.add_unsupported(
                    ReasonCode.UNSUPPORTED_CONSTRUCT,
                    f"Call to non-read-only `{label}` with mutable argument(s) inside conditional expression is unsupported.",
                    call_node,
                    f"Annotate `{label}` with `@pure`/`@read_only` or lift the call to a statement.",
                )
                return None
            dirty_origins: set[str] = set()
            dirty_param_kinds: set[str] = set()
            for mp in mut_params:
                sv = bound[mp]
                dirty_origins.update(collect_symval_origins(sv))
                if any(o.startswith("param:") for o in collect_symval_origins(sv)):
                    flat = flatten_optional_type(sv.typ)
                    if isinstance(flat, OptionalType):
                        flat = flat.inner
                    if isinstance(flat, (ListType, EmptyListType)):
                        dirty_param_kinds.add("list")
                    elif isinstance(flat, (DictType, EmptyDictType)):
                        dirty_param_kinds.add("dict")
                arg_expr = arg_node_map.get(mp)
                if isinstance(arg_expr, ast.Name) and arg_expr.id in caller_env:
                    hint = check_mutation_aliasing(
                        arg_expr.id, caller_env[arg_expr.id], caller_env, loc, ctx
                    )
                    if hint is not None:
                        ctx.add_unsupported_loc(
                            hint.code, hint.message, hint.location, hint.suggestion
                        )
                        return None
            for vname in sorted(caller_env):
                cur_v = caller_env[vname]
                v_origins = collect_symval_origins(cur_v)
                should_havoc = bool(v_origins & dirty_origins)
                if not should_havoc and dirty_param_kinds and any(
                    o.startswith("param:") for o in v_origins
                ):
                    v_flat = flatten_optional_type(cur_v.typ)
                    if isinstance(v_flat, OptionalType):
                        v_flat = v_flat.inner
                    if isinstance(v_flat, (ListType, EmptyListType)) and "list" in dirty_param_kinds:
                        should_havoc = True
                    elif isinstance(v_flat, (DictType, EmptyDictType)) and "dict" in dirty_param_kinds:
                        should_havoc = True
                    elif isinstance(v_flat, TupleType):
                        should_havoc = True
                if should_havoc:
                    havoced = ctx.fresh_sym(
                        ctx.fresh_name(f"mut_{vname}"),
                        cur_v.typ,
                        alias_origins=cur_v.alias_origins,
                    )
                    if havoced is None:
                        ctx.add_unsupported(
                            ReasonCode.UNSUPPORTED_CONSTRUCT,
                            f"Cannot havoc mutable variable `{vname}` after call to `{label}`.",
                            call_node,
                            f"Annotate `{label}` with `@pure` or `@read_only`.",
                        )
                        return None
                    caller_env[vname] = havoced
                    did_havoc = True
                    ctx.record_abstract_source(
                        label, loc, f"call to `{label}` havocs mutable variable `{vname}`"
                    )

    from guarantees.analyzer.static_types import annotation_scope_id

    c_scope = callee_mod.scope if callee_mod is not None else None
    c_sid = annotation_scope_id(callee.node, c_scope)
    ret_t = flatten_optional_type(
        parse_type_annotation(callee.node.returns, scope=c_scope, scope_id=c_sid)
    )
    if isinstance(ret_t, NoneType):
        return SymVal(typ=NONE_T, val=None, is_none=z3.BoolVal(True))

    ret_origins: frozenset[str] = frozenset()
    if is_mutable_container_type(ret_t):
        merged_o = set(ctx.fresh_alloc_origin(f"ret_{callee.name}"))
        for sv in bound.values():
            if is_mutable_container_type(sv.typ):
                merged_o.update(collect_symval_origins(sv))
        ret_origins = frozenset(merged_o)

    ret_sv: SymVal | None = None
    is_deterministic = any(
        g.kind in (GuaranteeKind.PURE, GuaranteeKind.DETERMINISTIC) for g in callee.guarantees
    )
    ret_sort_tag = _uf_scalar_sort_and_tag(ret_t)
    if is_deterministic and not did_havoc and ret_sort_tag is not None:
        sig = callee.node.args
        ordered_pnames = [
            a.arg for a in (*sig.posonlyargs, *sig.args, *sig.kwonlyargs) if a.arg in bound
        ]
        arg_sorts: list[Any] = []
        arg_tags: list[str] = []
        arg_vals: list[Any] = []
        all_scalar_args = len(ordered_pnames) == len(bound)
        if all_scalar_args:
            for pname in ordered_pnames:
                asv = bound[pname]
                st = _uf_scalar_sort_and_tag(flatten_optional_type(asv.typ))
                if st is None:
                    all_scalar_args = False
                    break
                arg_sorts.append(st[0])
                arg_tags.append(st[1])
                arg_vals.append(asv.val)
        if all_scalar_args:
            owner = _encode_uf_owner(stub_name or callee.canonical_name or label)
            uf_key = f"__uf_call_{owner}__{'_'.join(arg_tags)}__{ret_sort_tag[1]}"
            val = apply_canonical_uf(uf_key, arg_sorts, ret_sort_tag[0], arg_vals)
            if isinstance(ret_t, StrType):
                ret_sv = SymVal(typ=STR_T, val=val, length=z3.Length(val))
            else:
                ret_sv = SymVal(typ=ret_t, val=val)

    if ret_sv is None:
        ret_sv = ctx.fresh_sym(
            ctx.fresh_name(f"ret_{callee.name}"), ret_t, alias_origins=ret_origins
        )
    if ret_sv is None:
        ctx.add_unsupported(
            ReasonCode.UNSUPPORTED_CONSTRUCT,
            f"Return type of `{label}` has no SMT encoding.",
            call_node,
            "Use scalar, Optional, homogeneous list, dict, or fixed tuple return types.",
        )
        return None
    ctx.record_abstract_source(
        label, loc, f"call to `{label}` is summarized by its contract"
    )

    # Assume postconditions ONLY when all callee @requires encoded and hold at this call site!
    if pre_all_encoded:
        prev_caller = ctx.caller
        prev_mod = ctx.module
        prev_filename = ctx.filename
        prev_se = ctx.allow_side_effects
        ctx.caller = callee
        if callee_mod is not None:
            ctx.module = callee_mod
        ctx.filename = callee.filename
        ctx.allow_side_effects = False
        try:
            for rspec in callee.get_guarantees(GuaranteeKind.RETURNS):
                for bcond in encode_returns_bounds(
                    ret_sv, rspec.returns_bounds, rspec.returns_in_set, ctx
                ):
                    ctx.axioms.append(z3.Implies(call_ok_path, bcond))
            for ens in callee.get_guarantees(GuaranteeKind.ENSURES):
                if ens.predicate_ast is not None:
                    env_with_res = {**bound, "result": ret_sv}
                    pb = encode_lambda_predicate(ens.predicate_ast, env_with_res, ctx, call_ok_path)
                    if pb is not None:
                        ctx.axioms.append(z3.Implies(call_ok_path, pb))
        finally:
            ctx.caller = prev_caller
            ctx.module = prev_mod
            ctx.filename = prev_filename
            ctx.allow_side_effects = prev_se

    # Record float finiteness obligations unless callee guarantees @no_nan_or_inf.
    if record_checks and not any(g.kind is GuaranteeKind.NO_NAN_OR_INF for g in callee.guarantees):
        _record_float_obligations_for_value(
            ret_sv, call_ok_path, loc, ast.unparse(call_node), branch_path, ctx
        )

    return ret_sv


def encode_quantifier(
    is_all: bool,
    gen: ast.GeneratorExp,
    env: dict[str, SymVal],
    ctx: EncodeContext,
    path_cond: Any,
    *,
    branch_path: tuple[str, ...] = (),
    record_checks: bool = False,
) -> SymVal | None:
    """Encode ``all(P(i) for i in range(...))`` and ``any(...)`` soundly."""
    z3 = require_z3()
    loc = SourceLocation.from_node(ctx.filename, gen)
    if len(gen.generators) != 1:
        ctx.add_unsupported(
            ReasonCode.UNSUPPORTED_CONSTRUCT,
            f"Multi-generator comprehension `{ast.unparse(gen)}` is unsupported in SMT.",
            gen,
            "Use a single `for i in range(...)` generator.",
        )
        return None
    comp = gen.generators[0]
    if comp.is_async:
        ctx.add_unsupported(
            ReasonCode.UNSUPPORTED_CONSTRUCT,
            f"Async generator expression `{ast.unparse(gen)}` is unsupported in SMT.",
            gen,
            "Use a synchronous `range(...)` generator.",
        )
        return None
    if not isinstance(comp.target, ast.Name):
        ctx.add_unsupported(
            ReasonCode.UNSUPPORTED_CONSTRUCT,
            f"Unpacking target in `{ast.unparse(gen)}` is unsupported in SMT.",
            gen,
            "Use a simple variable target `for i in range(...)`.",
        )
        return None
    if not isinstance(comp.iter, ast.Call):
        ctx.add_unsupported(
            ReasonCode.UNSUPPORTED_CONSTRUCT,
            f"Quantifier iterable `{ast.unparse(comp.iter)}` is unsupported in SMT.",
            comp.iter,
            "Iterate using `range(...)`, e.g. `range(len(arr))`.",
        )
        return None

    rcanon, rshadow, _, _ = _resolve_call_safe(comp.iter.func, env, ctx)
    if rcanon != "builtins.range" or rshadow:
        ctx.add_unsupported(
            ReasonCode.UNSUPPORTED_CONSTRUCT,
            f"Quantifier iterable `{ast.unparse(comp.iter)}` does not resolve to builtin `range`.",
            comp.iter,
            "Use the unshadowed builtin `range(...)`.",
        )
        return None
    if _reject_starred_or_kw(
        comp.iter, ctx, path_cond, loc, branch_path, env, record_checks, label="builtins.range"
    ):
        return None

    rargs = comp.iter.args
    if len(rargs) not in (1, 2):
        if len(rargs) == 0 or len(rargs) > 3:
            if record_checks:
                _record_type_error(
                    ctx, path_cond, loc, f"TypeError: range() expects 1 to 3 arguments", branch_path, env
                )
            return None
        ctx.add_unsupported(
            ReasonCode.UNSUPPORTED_CONSTRUCT,
            f"3-argument `range(...)` in quantifier `{ast.unparse(gen)}` is unsupported.",
            comp.iter,
            "Use 1- or 2-argument `range(...)` inside `all`/`any`.",
        )
        return None

    eval_r = _eval_args_seq(rargs, env, ctx, path_cond, branch_path, record_checks, None)
    if eval_r is None:
        return None
    r_svs, cur_path = eval_r
    r_svs = [
        SymVal(typ=INT_T, val=z3.If(sv.val, z3.IntVal(1), z3.IntVal(0)))
        if isinstance(sv.typ, BoolType)
        else sv
        for sv in r_svs
    ]
    if not all(isinstance(sv.typ, IntType) for sv in r_svs):
        if record_checks:
            _record_type_error(
                ctx, cur_path, loc, "TypeError: range() arguments must be integers", branch_path, env
            )
        return None
    if len(r_svs) == 1:
        lo, hi = z3.IntVal(0), r_svs[0].val
    else:
        lo, hi = r_svs[0].val, r_svs[1].val

    qvar = z3.Int(ctx.fresh_name(f"q_{comp.target.id}"))
    qenv = {**env, comp.target.id: SymVal(typ=INT_T, val=qvar)}
    range_guard = z3.And(qvar >= lo, qvar < hi)
    filt_conds: list[Any] = []

    saved_axioms = len(ctx.axioms)
    saved_uf_axioms = set(ctx.emitted_uf_axioms)
    saved_obs = len(ctx.obligations)
    saved_fps = len(ctx.float_obligations)
    saved_may_raise = len(ctx.may_raise_flags)
    saved_abs = len(ctx.abstract_sources)
    prev_se = ctx.allow_side_effects
    ctx.in_quantifier += 1
    ctx.allow_side_effects = False

    def _rollback() -> None:
        del ctx.axioms[saved_axioms:]
        ctx.emitted_uf_axioms = set(saved_uf_axioms)
        del ctx.obligations[saved_obs:]
        del ctx.float_obligations[saved_fps:]
        del ctx.may_raise_flags[saved_may_raise:]
        del ctx.abstract_sources[saved_abs:]

    try:
        for filt in comp.ifs:
            fsv = encode_expr(
                filt,
                qenv,
                ctx,
                range_guard,
                branch_path=branch_path,
                record_checks=record_checks,
            )
            if fsv is None:
                _rollback()
                return None
            fb = truthy_bool(fsv)
            if fb is None:
                _rollback()
                ctx.add_unsupported(
                    ReasonCode.UNSUPPORTED_CONSTRUCT,
                    f"Cannot encode quantifier filter `{ast.unparse(filt)}`.",
                    filt,
                    "Use an explicit boolean filter comparison.",
                )
                return None
            filt_conds.append(fb)
            range_guard = z3.And(range_guard, fb)

        body_sv = encode_expr(
            gen.elt,
            qenv,
            ctx,
            range_guard,
            branch_path=branch_path,
            record_checks=record_checks,
        )
        if body_sv is None:
            _rollback()
            return None
        bb = truthy_bool(body_sv)
        if bb is None:
            _rollback()
            ctx.add_unsupported(
                ReasonCode.UNSUPPORTED_CONSTRUCT,
                f"Cannot encode truthiness of quantifier body `{ast.unparse(gen.elt)}`.",
                gen.elt,
                "Use an explicit boolean predicate.",
            )
            return None
    except BaseException:
        _rollback()
        raise
    finally:
        ctx.in_quantifier -= 1
        ctx.allow_side_effects = prev_se

    # Never allow a free bound quantifier variable to leak into global ctx.axioms!
    if len(ctx.axioms) > saved_axioms:
        _rollback()
        ctx.add_unsupported(
            ReasonCode.UNSUPPORTED_CONSTRUCT,
            f"Quantifier body `{ast.unparse(gen)}` introduced auxiliary axioms depending on `{comp.target.id}`.",
            gen,
            "Use pure arithmetic, comparisons, and indexing inside `all`/`any`.",
        )
        return None

    inner_obs = ctx.obligations[saved_obs:]
    del ctx.obligations[saved_obs:]
    inner_fps = ctx.float_obligations[saved_fps:]
    del ctx.float_obligations[saved_fps:]

    if record_checks and (inner_obs or inner_fps):
        jvar = z3.Int(ctx.fresh_name(f"qj_{comp.target.id}"))
        j_in_range = z3.And(jvar >= lo, jvar < qvar)
        j_filt = (
            z3.And(*(z3.substitute(fc, (qvar, jvar)) for fc in filt_conds))
            if filt_conds
            else z3.BoolVal(True)
        )
        j_elt = z3.substitute(bb, (qvar, jvar))
        no_early_stop = z3.ForAll(
            [jvar],
            z3.Implies(
                z3.And(j_in_range, j_filt),
                j_elt if is_all else z3.Not(j_elt),
            ),
        )
        for ob in inner_obs:
            # Quantify qvar existentially with exact short-circuit prefix so neither
            # real crashes nor guaranteed early stops are misrepresented.
            q_trig = z3.Exists(
                [qvar],
                z3.And(ob.path_cond, ob.trigger_cond, no_early_stop),
            )
            ctx.record_obligation(
                exc_type=ob.exc_type,
                reason_code=ob.reason_code,
                path_cond=cur_path,
                trigger_cond=q_trig,
                location=ob.location,
                message=ob.message,
                branch_path=ob.branch_path,
                env=env,
                is_may_raise=ob.is_may_raise,
            )
        for fcheck in inner_fps:
            bad_fp = (
                fcheck.trigger_cond
                if fcheck.trigger_cond is not None
                else z3.Or(z3.fpIsNaN(fcheck.fp_val), z3.fpIsInf(fcheck.fp_val))
            )
            q_bad = z3.Exists(
                [qvar],
                z3.And(fcheck.path_cond, bad_fp, no_early_stop),
            )
            ctx.float_obligations.append(
                FloatObligation(
                    path_cond=cur_path,
                    fp_val=None,
                    location=fcheck.location,
                    expr_text=fcheck.expr_text,
                    branch_path=fcheck.branch_path,
                    from_inductive_loop=ctx.from_inductive_loop,
                    trigger_cond=q_bad,
                )
            )

    if is_all:
        return SymVal(typ=BOOL_T, val=z3.ForAll([qvar], z3.Implies(range_guard, bb)))
    return SymVal(typ=BOOL_T, val=z3.Exists([qvar], z3.And(range_guard, bb)))
