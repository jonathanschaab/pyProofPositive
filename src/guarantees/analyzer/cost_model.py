"""Single source of truth for ghost time-tick and heap/stack memory cost models."""

from __future__ import annotations

import ast
from collections.abc import Callable, Mapping, Sequence, Set as AbstractSet
from dataclasses import dataclass
from enum import Enum
from types import MappingProxyType
from typing import TYPE_CHECKING

from guarantees.analyzer.static_types import (
    BoolType,
    BytesType,
    EmptyListType,
    FloatType,
    IntType,
    ListType,
    NoneType,
    OptionalType,
    SequenceType,
    StaticType,
    StrType,
    TupleType,
)
from guarantees.complexity import BigO, O

if TYPE_CHECKING:
    from guarantees.analyzer.scope import ModuleScope


@dataclass(frozen=True, slots=True)
class MemoryModel:
    """Conservative CPython 64-bit allocation upper bounds (in bytes).

    Covers CPython 3.11–3.14 64-bit object headers, minimum hash table sizes,
    and dynamic overallocation factors for incremental container growth.
    See ``docs/soundness.md`` for full model assumptions.
    """

    base_frame_bytes: int = 64
    int_bytes: int = 32  # covers up to ~2**60 (small ints are 28 B)
    float_bytes: int = 24
    bool_bytes: int = 0
    none_bytes: int = 0
    ref_slot_bytes: int = 8
    list_header_bytes: int = 56
    list_slot_bytes: int = 8
    list_append_slot_bytes: int = 12  # accounts for ~12.5% growth overallocation
    list_append_overhead_bytes: int = 48  # up to 6 spare slots for small lists
    tuple_header_bytes: int = 48  # Python 3.14 64-bit tuple() == 48 B
    tuple_slot_bytes: int = 8
    dict_header_bytes: int = 224  # min 8-slot table on non-empty dict (e.g. {1: 1} == 224 B)
    dict_empty_bytes: int = 64
    dict_entry_bytes: int = 72  # worst-case 64-bit combined table (2/3 load, power-of-2 doubling, up to 8 B indices)
    set_header_bytes: int = 216
    set_entry_bytes: int = 128  # conservative bound covering 8->32 slot resize at 5 items (728 B)
    str_header_bytes: int = 76  # worst-case compact UCS-4 header across CPython 3.11-3.14
    str_char_bytes: int = 4  # worst-case UCS-4 code points
    bytes_header_bytes: int = 33

    def dict_table_bytes(self, count: int) -> int:
        """Worst-case 64-bit CPython compact combined ``dict`` allocation (bytes) for ``count`` items.

        Models power-of-2 table capacity ``S >= 8`` with ``(S * 2) // 3 >= count``
        and the ``dk_indices`` element width (1, 2, 4, or 8 bytes) for a freshly
        constructed table with no prior deletions or ``popitem()`` calls (e.g.
        ``dict(d)``, ``{**d}``, dict literals/comprehensions). Note that
        ``d.copy()`` and ``d | other`` on an existing ``dict`` can retain a
        larger historical table after deletions or ``popitem()``.
        """
        if count <= 0:
            return self.dict_empty_bytes
        if count <= 5:
            return self.dict_header_bytes
        capacity = 1 << ((3 * count) // 2).bit_length()
        if capacity <= 128:
            index_width = 1
        elif capacity <= 32_768:
            index_width = 2
        elif capacity <= (1 << 31):
            index_width = 4
        else:
            index_width = 8
        usable = (capacity * 2) // 3
        struct_overhead = self.dict_header_bytes - (8 * 1 + 5 * 24)
        return max(self.dict_header_bytes, struct_overhead + capacity * index_width + usable * 24)


DEFAULT_MEMORY_MODEL = MemoryModel()


# Single-source-of-truth operator classification table shared by the complexity
# and memory backends. Both resource backends must classify every `ast.operator`
# through `classify_resource_binop` / `classify_resource_augassign` so new or
# edge operators never drift across `BinOp`/`AugAssign` handlers.
RESOURCE_NUMERIC_KINDS: frozenset[str] = frozenset({"int", "float", "bool"})
RESOURCE_INT_KINDS: frozenset[str] = frozenset({"int", "bool"})
RESOURCE_IMMUTABLE_SEQ_KINDS: frozenset[str] = frozenset({"str", "bytes", "tuple", "sequence"})
RESOURCE_SEQ_KINDS: frozenset[str] = RESOURCE_IMMUTABLE_SEQ_KINDS | frozenset({"list", "bytearray"})
_RESOURCE_SET_KINDS: frozenset[str] = frozenset({"set", "frozenset"})


class ResourceOpKind(Enum):
    """Semantic resource-cost class of a Python binary or augmented operator."""

    SCALAR_NUMERIC = "scalar_numeric"
    SCALAR_INT_BITWISE = "scalar_int_bitwise"
    SEQ_CONCAT = "seq_concat"
    SEQ_INPLACE_EXTEND = "seq_inplace_extend"
    SEQ_REPEAT = "seq_repeat"
    DICT_MERGE = "dict_merge"
    SET_OP = "set_op"
    UNSUPPORTED = "unsupported"


@dataclass(frozen=True, slots=True)
class ResourceOpClassification:
    """Typed classification result for a Python ``ast.operator``."""

    kind: ResourceOpKind
    op_symbol: str
    suggestion: str


@dataclass(frozen=True, slots=True)
class _ResourceOpSpec:
    binop_symbol: str
    aug_symbol: str
    binop_suggestion: str
    aug_suggestion: str
    scalar_kind: ResourceOpKind


_RESOURCE_OP_SPECS: Mapping[type[ast.operator], _ResourceOpSpec] = MappingProxyType(
    {
        ast.Add: _ResourceOpSpec(
            "+",
            "+=",
            "Annotate operands as numeric scalars (`int`/`float`/`bool`) or sized sequences.",
            "Annotate operands as numeric scalars (`int`/`float`/`bool`) or sized sequences.",
            ResourceOpKind.SCALAR_NUMERIC,
        ),
        ast.Sub: _ResourceOpSpec(
            "-",
            "-=",
            "Annotate operands as numeric scalars (`int`/`float`/`bool`) or sized sets.",
            "Annotate operands as numeric scalars or sized sets.",
            ResourceOpKind.SCALAR_NUMERIC,
        ),
        ast.Mult: _ResourceOpSpec(
            "*",
            "*=",
            "Annotate operands as numeric scalars (`int`/`float`/`bool`) or a sized sequence and integer.",
            "Annotate operands as numeric scalars (`int`/`float`/`bool`) or a sized sequence and integer.",
            ResourceOpKind.SCALAR_NUMERIC,
        ),
        ast.Div: _ResourceOpSpec(
            "/",
            "/=",
            "Annotate operands as numeric scalars (`int`/`float`/`bool`).",
            "Annotate operands as numeric scalars (`int`/`float`/`bool`).",
            ResourceOpKind.SCALAR_NUMERIC,
        ),
        ast.FloorDiv: _ResourceOpSpec(
            "//",
            "//=",
            "Annotate operands as numeric scalars (`int`/`float`/`bool`).",
            "Annotate operands as numeric scalars (`int`/`float`/`bool`).",
            ResourceOpKind.SCALAR_NUMERIC,
        ),
        ast.Mod: _ResourceOpSpec(
            "%",
            "%=",
            "Annotate operands as numeric scalars (`int`/`float`/`bool`).",
            "Annotate operands as numeric scalars (`int`/`float`/`bool`).",
            ResourceOpKind.SCALAR_NUMERIC,
        ),
        ast.Pow: _ResourceOpSpec(
            "**",
            "**=",
            "Annotate operands as numeric scalars (`int`/`float`/`bool`).",
            "Annotate operands as numeric scalars (`int`/`float`/`bool`).",
            ResourceOpKind.SCALAR_NUMERIC,
        ),
        ast.BitOr: _ResourceOpSpec(
            "|",
            "|=",
            "Annotate operands as `int`/`bool` or sized `dict`/`set` containers.",
            "Annotate operands as `int`/`bool` or sized `dict`/`set` containers.",
            ResourceOpKind.SCALAR_INT_BITWISE,
        ),
        ast.BitAnd: _ResourceOpSpec(
            "&",
            "&=",
            "Annotate operands as `int`/`bool` or sized sets.",
            "Annotate operands as `int`/`bool` or sized sets.",
            ResourceOpKind.SCALAR_INT_BITWISE,
        ),
        ast.BitXor: _ResourceOpSpec(
            "^",
            "^=",
            "Annotate operands as `int`/`bool` or sized sets.",
            "Annotate operands as `int`/`bool` or sized sets.",
            ResourceOpKind.SCALAR_INT_BITWISE,
        ),
        ast.LShift: _ResourceOpSpec(
            "<<",
            "<<=",
            "Annotate operands as `int` or `bool`.",
            "Annotate operands as `int` or `bool`.",
            ResourceOpKind.SCALAR_INT_BITWISE,
        ),
        ast.RShift: _ResourceOpSpec(
            ">>",
            ">>=",
            "Annotate operands as `int` or `bool`.",
            "Annotate operands as `int` or `bool`.",
            ResourceOpKind.SCALAR_INT_BITWISE,
        ),
    }
)

_UNSUPPORTED_BINOP_SUGGESTION = "Use only supported numeric, bitwise, or sized container operators."
_UNSUPPORTED_NON_NAME_AUG_SUGGESTION = (
    "Restrict non-name augmented assignments to provably numeric scalar elements."
)
_UNSUPPORTED_NON_NAME_OP_SUGGESTION = (
    "Restrict non-name augmented assignments to supported numeric scalar operators."
)


def _scalar_op_matches(scalar_kind: ResourceOpKind, lk: str | None, rk: str | None) -> bool:
    if scalar_kind is ResourceOpKind.SCALAR_NUMERIC:
        return lk in RESOURCE_NUMERIC_KINDS and rk in RESOURCE_NUMERIC_KINDS
    return lk in RESOURCE_INT_KINDS and rk in RESOURCE_INT_KINDS


def classify_resource_binop(
    op: ast.operator, lk: str | None, rk: str | None
) -> ResourceOpClassification:
    """Classify a binary ``ast.operator`` for the complexity and memory backends."""
    op_type = type(op)
    spec = _RESOURCE_OP_SPECS.get(op_type)
    if spec is None:
        return ResourceOpClassification(
            ResourceOpKind.UNSUPPORTED,
            op_type.__name__,
            _UNSUPPORTED_BINOP_SUGGESTION,
        )
    sym = spec.binop_symbol
    sugg = spec.binop_suggestion
    if _scalar_op_matches(spec.scalar_kind, lk, rk):
        return ResourceOpClassification(spec.scalar_kind, sym, sugg)
    if op_type is ast.Add:
        if lk in RESOURCE_SEQ_KINDS and rk in RESOURCE_SEQ_KINDS:
            return ResourceOpClassification(ResourceOpKind.SEQ_CONCAT, sym, sugg)
    elif op_type is ast.Mult:
        if (lk in RESOURCE_SEQ_KINDS and rk in RESOURCE_INT_KINDS) or (
            rk in RESOURCE_SEQ_KINDS and lk in RESOURCE_INT_KINDS
        ):
            return ResourceOpClassification(ResourceOpKind.SEQ_REPEAT, sym, sugg)
    elif op_type is ast.BitOr:
        if lk == "dict" and rk == "dict":
            return ResourceOpClassification(ResourceOpKind.DICT_MERGE, sym, sugg)
        if lk in _RESOURCE_SET_KINDS and rk in _RESOURCE_SET_KINDS:
            return ResourceOpClassification(ResourceOpKind.SET_OP, sym, sugg)
    elif op_type in (ast.Sub, ast.BitAnd, ast.BitXor):
        if lk in _RESOURCE_SET_KINDS and rk in _RESOURCE_SET_KINDS:
            return ResourceOpClassification(ResourceOpKind.SET_OP, sym, sugg)
    return ResourceOpClassification(ResourceOpKind.UNSUPPORTED, sym, sugg)


def classify_resource_augassign(
    op: ast.operator,
    lk: str | None,
    rk: str | None,
    *,
    is_name_target: bool = True,
) -> ResourceOpClassification:
    """Classify an augmented ``ast.operator`` for the complexity and memory backends."""
    op_type = type(op)
    spec = _RESOURCE_OP_SPECS.get(op_type)
    if spec is None:
        return ResourceOpClassification(
            ResourceOpKind.UNSUPPORTED,
            op_type.__name__,
            _UNSUPPORTED_BINOP_SUGGESTION if is_name_target else _UNSUPPORTED_NON_NAME_OP_SUGGESTION,
        )
    sym = spec.aug_symbol
    sugg = spec.aug_suggestion if is_name_target else _UNSUPPORTED_NON_NAME_AUG_SUGGESTION
    if _scalar_op_matches(spec.scalar_kind, lk, rk):
        return ResourceOpClassification(spec.scalar_kind, sym, sugg)
    if not is_name_target:
        return ResourceOpClassification(ResourceOpKind.UNSUPPORTED, sym, sugg)
    if op_type is ast.Add:
        if lk in RESOURCE_IMMUTABLE_SEQ_KINDS and rk in RESOURCE_SEQ_KINDS:
            return ResourceOpClassification(ResourceOpKind.SEQ_CONCAT, sym, sugg)
        if lk in ("list", "bytearray"):
            return ResourceOpClassification(ResourceOpKind.SEQ_INPLACE_EXTEND, sym, sugg)
    elif op_type is ast.Mult:
        if lk in RESOURCE_SEQ_KINDS and rk in RESOURCE_INT_KINDS:
            return ResourceOpClassification(ResourceOpKind.SEQ_REPEAT, sym, sugg)
    elif op_type is ast.BitOr:
        if lk == "dict" and rk == "dict":
            return ResourceOpClassification(ResourceOpKind.DICT_MERGE, sym, sugg)
        if lk == "set" and rk in _RESOURCE_SET_KINDS:
            return ResourceOpClassification(ResourceOpKind.SET_OP, sym, sugg)
    elif op_type in (ast.Sub, ast.BitAnd, ast.BitXor):
        if lk == "set" and rk in _RESOURCE_SET_KINDS:
            return ResourceOpClassification(ResourceOpKind.SET_OP, sym, sugg)
    return ResourceOpClassification(ResourceOpKind.UNSUPPORTED, sym, sugg)


@dataclass(frozen=True, slots=True)
class PrimitiveCostSpec:
    """Arity- and receiver-aware asymptotic time cost descriptor.

    ``size_source`` identifies which expression supplies variable ``n``:
    - ``"const"``: constant independent of operand sizes
    - ``"self"``: method receiver (``recv.method(...)``)
    - ``"arg0"``: first positional argument (``fn(x, ...)``)
    - ``"all_args"``: sum of ``bound`` instantiated over each positional argument size (e.g. ``s.difference_update(a, b, ...)``, ``math.gcd(a, b, ...)``)
    - ``"numeric_sum"``: ``O(n)`` on ``arg0`` only when ``start`` (default ``0``) and iterable elements are provably numeric (``int``/``float``/``bool``); sequence concatenation (e.g. ``sum(xs, [])``) is unmodeled
    - ``"arg0_or_const"``: ``O(1)`` for 2+ scalar args (``min(a, b)``), ``arg0`` for 1-arg iterable
    - ``"self_plus_arg0"``: sum of receiver and first arg sizes
    - ``"self_plus_all_args"``: receiver size plus sum of all positional iterable arguments
    - ``"self_strip_arg0"``: ``O(len(self))`` with no/``None`` ``chars``; ``O(len(self) + len(chars) + len(self) * len(chars))`` when explicit ``chars`` is supplied
    - ``"self_prefix_arg0"``: ``O(len(self))`` for a single string prefix/suffix; ``O(len(self) * len(arg0) + len(arg0))`` for a tuple of prefixes/suffixes
    - ``"self_times_arg0_plus_arg1"``: ``O(len(self) * (len(arg0) + len(arg1)) + len(arg0))`` (e.g. ``str.replace``)
    - ``"self_elem_eq_arg0"``: linear search with element equality (``list.count``, ``list.index``, ``list.remove``): ``O(len(self))`` for constant-time comparable receiver elements or target, ``O(len(self) + len(self) * len(arg0))`` for flat scalar sequence/string/bytes targets, ``unknown`` otherwise
    - ``"pop_method"``: ``O(1)`` only for 0-arg ``pop()`` or literal ``pop(-1)``; ``O(n)`` on ``self`` otherwise
    - ``"unknown"``: data/callback-dependent bound that cannot be bounded statically without special handling
    """

    bound: BigO | None
    size_source: str = "arg0"
    callback_kwargs: frozenset[str] = frozenset()
    arg0_kwarg: str | None = None
    arg0_optional: bool = False
    accepts_entry_kwargs: bool = False


class Arg0ResolutionStatus(Enum):
    """Outcome of binding a primitive's primary size-bearing operand."""

    BOUND = "bound"
    OMITTED_DEFAULT = "omitted_default"
    UNRESOLVED = "unresolved"


@dataclass(frozen=True, slots=True)
class Arg0Resolution:
    """Typed result of resolving ``arg0`` across positional and keyword arguments."""

    status: Arg0ResolutionStatus
    expr: ast.expr | None = None


def resolve_primitive_arg0(
    spec: PrimitiveCostSpec,
    pos_args: Sequence[ast.expr],
    keywords: Sequence[ast.keyword],
    *,
    allow_extra_kwargs: bool = True,
) -> Arg0Resolution:
    """Resolve a primitive's primary operand from positional and keyword arguments.

    Fails closed (``Arg0ResolutionStatus.UNRESOLVED``) on variadic unpacking
    (``*args`` / ``**kwargs``), duplicate positional+keyword bindings, missing
    required operands, or unexpected keyword arguments when ``arg0`` is omitted.
    """
    if any(isinstance(a, ast.Starred) for a in pos_args) or any(kw.arg is None for kw in keywords):
        return Arg0Resolution(Arg0ResolutionStatus.UNRESOLVED)

    kw_matches = (
        [kw.value for kw in keywords if kw.arg == spec.arg0_kwarg]
        if spec.arg0_kwarg is not None
        else []
    )
    if len(kw_matches) > 1:
        return Arg0Resolution(Arg0ResolutionStatus.UNRESOLVED)

    if pos_args:
        if kw_matches:
            return Arg0Resolution(Arg0ResolutionStatus.UNRESOLVED)
        if not allow_extra_kwargs and any(kw.arg != spec.arg0_kwarg for kw in keywords):
            return Arg0Resolution(Arg0ResolutionStatus.UNRESOLVED)
        return Arg0Resolution(Arg0ResolutionStatus.BOUND, pos_args[0])

    if kw_matches:
        if not allow_extra_kwargs and any(kw.arg != spec.arg0_kwarg for kw in keywords):
            return Arg0Resolution(Arg0ResolutionStatus.UNRESOLVED)
        return Arg0Resolution(Arg0ResolutionStatus.BOUND, kw_matches[0])

    if spec.arg0_optional and (not keywords or (allow_extra_kwargs and spec.accepts_entry_kwargs)):
        return Arg0Resolution(Arg0ResolutionStatus.OMITTED_DEFAULT)

    return Arg0Resolution(Arg0ResolutionStatus.UNRESOLVED)


class ElemEqCostKind(Enum):
    """Per-element equality comparison cost class for sequential container searches."""

    CONST = "const"
    LINEAR_ARG0 = "linear_arg0"
    UNKNOWN = "unknown"


def list_search_max_pos_args(canonical_name: str) -> int:
    """Return the maximum positional argument count accepted by a list search method."""
    return 3 if canonical_name.removeprefix("builtins.") == "list.index" else 1


def is_scalar_eq_type(typ: StaticType) -> bool:
    """Return True iff equality against values of ``typ`` is constant-time under the scalar model."""
    if isinstance(typ, OptionalType):
        return is_scalar_eq_type(typ.inner)
    return isinstance(typ, (IntType, FloatType, BoolType, NoneType))


def is_flat_scalar_seq_type(typ: StaticType) -> bool:
    """Return True iff equality against values of ``typ`` is bounded by ``O(len(val))``."""
    if isinstance(typ, OptionalType):
        return is_flat_scalar_seq_type(typ.inner)
    if isinstance(typ, (StrType, BytesType, EmptyListType)):
        return True
    if isinstance(typ, (ListType, SequenceType)):
        return is_scalar_eq_type(typ.elem)
    if isinstance(typ, TupleType):
        return all(is_scalar_eq_type(e) for e in typ.elems)
    return False


def is_const_comparable_expr(
    expr: ast.expr,
    is_scalar_leaf: Callable[[ast.expr], bool],
    depth: int = 0,
) -> bool:
    """Return True iff ``==`` against ``expr`` inspects at most a compile-time constant number of scalar atoms."""
    if depth > 8:
        return False
    if isinstance(expr, ast.Constant):
        return isinstance(expr.value, (int, float, bool, type(None), str, bytes))
    if isinstance(expr, (ast.List, ast.Tuple, ast.Set)):
        return all(
            not isinstance(e, ast.Starred) and is_const_comparable_expr(e, is_scalar_leaf, depth + 1)
            for e in expr.elts
        )
    if isinstance(expr, ast.Dict):
        return all(
            k is not None
            and is_const_comparable_expr(k, is_scalar_leaf, depth + 1)
            and is_const_comparable_expr(v, is_scalar_leaf, depth + 1)
            for k, v in zip(expr.keys, expr.values)
        )
    if isinstance(expr, ast.IfExp):
        return is_const_comparable_expr(expr.body, is_scalar_leaf, depth + 1) and is_const_comparable_expr(
            expr.orelse, is_scalar_leaf, depth + 1
        )
    return is_scalar_leaf(expr)


def _unwrap_passthrough_seq_call(
    expr: ast.Call, mod_scope: ModuleScope | None, sid: int
) -> tuple[bool, ast.expr | None]:
    """Return ``(is_range, inner_seq_expr)`` for pure sequence-preserving calls."""
    if mod_scope is None:
        return (False, None)
    cref = mod_scope.resolve_call(expr.func, sid)
    if cref.is_shadowed_builtin:
        return (False, None)
    if cref.canonical == "builtins.range":
        return (True, None)
    if cref.canonical in ("list.copy", "builtins.list.copy"):
        is_unbound = False
        if isinstance(expr.func, ast.Attribute) and isinstance(expr.func.value, ast.Name):
            nref = mod_scope.resolve_name(expr.func.value.id, sid)
            is_unbound = (not nref.is_shadowed_builtin) and nref.canonical == "builtins.list"
        sub = (
            expr.args[0]
            if (is_unbound and expr.args)
            else (expr.func.value if isinstance(expr.func, ast.Attribute) else None)
        )
        if sub is not None and not isinstance(sub, ast.Starred):
            return (False, sub)
    if (
        cref.canonical in ("builtins.list", "builtins.tuple", "builtins.sorted", "builtins.reversed")
        and len(expr.args) == 1
        and not isinstance(expr.args[0], ast.Starred)
        and not any(kw.arg is None or kw.arg == "key" for kw in expr.keywords)
    ):
        return (False, expr.args[0])
    return (False, None)


def classify_elem_eq_cost(
    recv_expr: ast.expr,
    item_expr: ast.expr,
    *,
    is_substring: bool,
    fn_scope_id: int,
    cur_scope_id: int,
    mod_scope: ModuleScope | None,
    param_types: Mapping[str, StaticType],
    modified_vars: AbstractSet[str],
    expr_is_scalar: Callable[[ast.expr, int], bool],
    expr_is_int: Callable[[ast.expr, int], bool],
    expr_is_char_seq: Callable[[ast.expr, int], bool],
) -> ElemEqCostKind:
    """Single source of truth classifying per-element equality cost for sequential searches.

    Shared by static complexity inference and Stage 3 ghost-tick lowering so both
    passes agree on constant-comparable searches, flat-sequence linear-element
    searches, and fail-closed unknown comparisons.
    """

    def _in_fn_scope(name: str, sid: int) -> bool:
        if mod_scope is None or sid not in mod_scope.scopes:
            return True
        return mod_scope.resolve_binding_scope(name, sid) == fn_scope_id

    def _unshadowed_param_type(name: str, sid: int) -> StaticType | None:
        if name in modified_vars or not _in_fn_scope(name, sid):
            return None
        return param_types.get(name)

    def _is_scalar_leaf(e: ast.expr, sid: int = cur_scope_id) -> bool:
        if isinstance(e, ast.Constant):
            return isinstance(e.value, (int, float, bool, type(None)))
        if isinstance(e, ast.Name):
            pt = _unshadowed_param_type(e.id, sid)
            if pt is not None and is_scalar_eq_type(pt):
                return True
            return _in_fn_scope(e.id, sid) and expr_is_scalar(e, sid)
        return expr_is_scalar(e, sid)

    def _container_has_const_elems(e: ast.expr, sid: int, depth: int = 0) -> bool:
        if depth > 6:
            return False
        if not isinstance(e, ast.Name) and is_const_comparable_expr(
            e, lambda x: _is_scalar_leaf(x, sid)
        ):
            return True
        if isinstance(e, ast.Name):
            pt = _unshadowed_param_type(e.id, sid)
            if pt is None:
                return False
            inner = pt.inner if isinstance(pt, OptionalType) else pt
            if isinstance(inner, (StrType, BytesType)):
                return False
            return is_flat_scalar_seq_type(pt)
        if isinstance(e, ast.Subscript) and isinstance(e.slice, ast.Slice):
            return _container_has_const_elems(e.value, sid, depth + 1)
        if isinstance(e, ast.BinOp) and isinstance(e.op, ast.Mult):
            if expr_is_int(e.right, sid):
                return _container_has_const_elems(e.left, sid, depth + 1)
            if expr_is_int(e.left, sid):
                return _container_has_const_elems(e.right, sid, depth + 1)
            return False
        if isinstance(e, (ast.List, ast.Tuple)):
            return all(
                not isinstance(el, ast.Starred)
                and is_const_comparable_expr(el, lambda x: _is_scalar_leaf(x, sid))
                for el in e.elts
            )
        if isinstance(e, ast.Call):
            is_rng, sub = _unwrap_passthrough_seq_call(e, mod_scope, sid)
            return is_rng or (sub is not None and _container_has_const_elems(sub, sid, depth + 1))
        return False

    def _is_flat_seq(e: ast.expr, sid: int, depth: int = 0) -> bool:
        if depth > 6:
            return False
        if isinstance(e, ast.Name):
            pt = _unshadowed_param_type(e.id, sid)
            if pt is not None:
                return is_flat_scalar_seq_type(pt)
            return _in_fn_scope(e.id, sid) and expr_is_char_seq(e, sid)
        if expr_is_char_seq(e, sid):
            return True
        if isinstance(e, ast.Subscript) and isinstance(e.slice, ast.Slice):
            return _is_flat_seq(e.value, sid, depth + 1)
        if isinstance(e, ast.BinOp) and isinstance(e.op, ast.Mult):
            if expr_is_int(e.right, sid):
                return _is_flat_seq(e.left, sid, depth + 1)
            if expr_is_int(e.left, sid):
                return _is_flat_seq(e.right, sid, depth + 1)
            return False
        if isinstance(e, (ast.List, ast.Tuple)):
            return all(not isinstance(el, ast.Starred) and _is_scalar_leaf(el, sid) for el in e.elts)
        if isinstance(e, ast.Call):
            is_rng, sub = _unwrap_passthrough_seq_call(e, mod_scope, sid)
            return is_rng or (sub is not None and _is_flat_seq(sub, sid, depth + 1))
        return False

    if is_const_comparable_expr(item_expr, _is_scalar_leaf):
        return ElemEqCostKind.CONST
    if not is_substring and _container_has_const_elems(recv_expr, cur_scope_id):
        return ElemEqCostKind.CONST
    if _is_flat_seq(item_expr, cur_scope_id):
        return ElemEqCostKind.LINEAR_ARG0
    return ElemEqCostKind.UNKNOWN


PRIMITIVE_COST_SPECS: dict[str, PrimitiveCostSpec] = {
    "builtins.len": PrimitiveCostSpec(O("1"), "const"),
    "builtins.abs": PrimitiveCostSpec(O("1"), "const"),
    "builtins.bool": PrimitiveCostSpec(O("1"), "const"),
    "builtins.isinstance": PrimitiveCostSpec(O("1"), "const"),
    "builtins.issubclass": PrimitiveCostSpec(O("1"), "const"),
    "builtins.round": PrimitiveCostSpec(O("1"), "const"),
    "builtins.divmod": PrimitiveCostSpec(O("1"), "const"),
    "builtins.ord": PrimitiveCostSpec(O("1"), "const"),
    "builtins.chr": PrimitiveCostSpec(O("1"), "const"),
    "builtins.range": PrimitiveCostSpec(O("1"), "const"),
    "builtins.enumerate": PrimitiveCostSpec(O("1"), "const"),
    "builtins.zip": PrimitiveCostSpec(O("1"), "const"),
    "builtins.reversed": PrimitiveCostSpec(O("1"), "const"),
    "builtins.callable": PrimitiveCostSpec(O("1"), "const"),
    "builtins.id": PrimitiveCostSpec(O("1"), "const"),
    # String/bigint conversions & hashing depend on input size.
    "builtins.int": PrimitiveCostSpec(O("n^2"), "arg0", arg0_optional=True),
    "builtins.float": PrimitiveCostSpec(O("n"), "arg0", arg0_optional=True),
    "builtins.hash": PrimitiveCostSpec(O("n"), "arg0"),
    "builtins.pow": PrimitiveCostSpec(None, "unknown"),
    "builtins.min": PrimitiveCostSpec(O("n"), "arg0_or_const", frozenset({"key"})),
    "builtins.max": PrimitiveCostSpec(O("n"), "arg0_or_const", frozenset({"key"})),
    "builtins.sum": PrimitiveCostSpec(O("n"), "numeric_sum"),
    "builtins.all": PrimitiveCostSpec(O("n"), "arg0"),
    "builtins.any": PrimitiveCostSpec(O("n"), "arg0"),
    "builtins.list": PrimitiveCostSpec(O("n"), "arg0", arg0_optional=True),
    "builtins.tuple": PrimitiveCostSpec(O("n"), "arg0", arg0_optional=True),
    "builtins.dict": PrimitiveCostSpec(O("n"), "arg0", arg0_optional=True, accepts_entry_kwargs=True),
    "builtins.set": PrimitiveCostSpec(O("n"), "arg0", arg0_optional=True),
    "builtins.frozenset": PrimitiveCostSpec(O("n"), "arg0", arg0_optional=True),
    "builtins.str": PrimitiveCostSpec(O("n^2"), "arg0", arg0_kwarg="object", arg0_optional=True),
    "builtins.repr": PrimitiveCostSpec(O("n^2"), "arg0"),
    "builtins.sorted": PrimitiveCostSpec(O("n log n"), "arg0", frozenset({"key"})),
    # list methods (worst-case per-call costs; append/extend can reallocate and copy `self`)
    "list.append": PrimitiveCostSpec(O("n"), "self"),
    "list.pop": PrimitiveCostSpec(O("n"), "pop_method"),
    "list.clear": PrimitiveCostSpec(O("n"), "self"),
    "list.copy": PrimitiveCostSpec(O("n"), "self"),
    "list.extend": PrimitiveCostSpec(O("n"), "self_plus_arg0"),
    "list.insert": PrimitiveCostSpec(O("n"), "self"),
    "list.remove": PrimitiveCostSpec(O("n"), "self_elem_eq_arg0"),
    "list.reverse": PrimitiveCostSpec(O("n"), "self"),
    "list.count": PrimitiveCostSpec(O("n"), "self_elem_eq_arg0"),
    "list.index": PrimitiveCostSpec(O("n"), "self_elem_eq_arg0"),
    "list.sort": PrimitiveCostSpec(O("n log n"), "self", frozenset({"key"})),
    # dict methods (expected O(1) lookup under randomized SipHash; inserts can trigger O(n) rehash)
    "dict.get": PrimitiveCostSpec(O("1"), "const"),
    "dict.keys": PrimitiveCostSpec(O("1"), "const"),
    "dict.values": PrimitiveCostSpec(O("1"), "const"),
    "dict.items": PrimitiveCostSpec(O("1"), "const"),
    "dict.pop": PrimitiveCostSpec(O("1"), "const"),
    "dict.popitem": PrimitiveCostSpec(O("1"), "const"),
    "dict.clear": PrimitiveCostSpec(O("n"), "self"),
    "dict.setdefault": PrimitiveCostSpec(O("n"), "self"),
    "dict.copy": PrimitiveCostSpec(O("n"), "self"),
    "dict.update": PrimitiveCostSpec(O("n"), "self_plus_all_args", accepts_entry_kwargs=True),
    # set methods (inserts can trigger O(n) hash-table rehash)
    "set.add": PrimitiveCostSpec(O("n"), "self"),
    "set.discard": PrimitiveCostSpec(O("1"), "const"),
    "set.remove": PrimitiveCostSpec(O("1"), "const"),
    "set.pop": PrimitiveCostSpec(O("1"), "const"),
    "set.clear": PrimitiveCostSpec(O("n"), "self"),
    "set.copy": PrimitiveCostSpec(O("n"), "self"),
    "set.update": PrimitiveCostSpec(O("n"), "self_plus_all_args"),
    "set.intersection_update": PrimitiveCostSpec(O("n"), "self_plus_all_args"),
    "set.difference_update": PrimitiveCostSpec(O("n"), "all_args"),
    "set.symmetric_difference_update": PrimitiveCostSpec(O("n"), "self_plus_arg0"),
    # str methods
    "str.lower": PrimitiveCostSpec(O("n"), "self"),
    "str.upper": PrimitiveCostSpec(O("n"), "self"),
    "str.strip": PrimitiveCostSpec(O("n"), "self_strip_arg0"),
    "str.lstrip": PrimitiveCostSpec(O("n"), "self_strip_arg0"),
    "str.rstrip": PrimitiveCostSpec(O("n"), "self_strip_arg0"),
    "str.replace": PrimitiveCostSpec(O("n"), "self_times_arg0_plus_arg1"),
    "str.split": PrimitiveCostSpec(O("n"), "self"),
    "str.join": PrimitiveCostSpec(None, "unknown"),
    "str.format": PrimitiveCostSpec(None, "unknown"),
    "str.startswith": PrimitiveCostSpec(O("n"), "self_prefix_arg0"),
    "str.endswith": PrimitiveCostSpec(O("n"), "self_prefix_arg0"),
    "str.find": PrimitiveCostSpec(O("n"), "self_times_arg0"),
    "str.isdigit": PrimitiveCostSpec(O("n"), "self"),
    "str.isalpha": PrimitiveCostSpec(O("n"), "self"),
    "str.encode": PrimitiveCostSpec(O("n"), "self"),
    # math
    "math.sqrt": PrimitiveCostSpec(O("1"), "const"),
    "math.isqrt": PrimitiveCostSpec(None, "unknown"),
    "math.floor": PrimitiveCostSpec(O("1"), "const"),
    "math.ceil": PrimitiveCostSpec(O("1"), "const"),
    "math.fabs": PrimitiveCostSpec(O("1"), "const"),
    "math.log": PrimitiveCostSpec(O("1"), "const"),
    "math.log2": PrimitiveCostSpec(O("1"), "const"),
    "math.isnan": PrimitiveCostSpec(O("1"), "const"),
    "math.isinf": PrimitiveCostSpec(O("1"), "const"),
    "math.isfinite": PrimitiveCostSpec(O("1"), "const"),
    "math.sin": PrimitiveCostSpec(O("1"), "const"),
    "math.cos": PrimitiveCostSpec(O("1"), "const"),
    "math.exp": PrimitiveCostSpec(O("1"), "const"),
    "math.gcd": PrimitiveCostSpec(O("log n"), "all_args", arg0_optional=True),
    # random / re / time
    "random.random": PrimitiveCostSpec(O("1"), "const"),
    "random.randint": PrimitiveCostSpec(O("1"), "const"),
    "random.choice": PrimitiveCostSpec(O("1"), "const"),
    "random.shuffle": PrimitiveCostSpec(O("n"), "arg0", arg0_kwarg="x"),
    "re.escape": PrimitiveCostSpec(O("n"), "arg0", arg0_kwarg="pattern"),
    "time.time": PrimitiveCostSpec(O("1"), "const"),
    "time.monotonic": PrimitiveCostSpec(O("1"), "const"),
    "time.perf_counter": PrimitiveCostSpec(O("1"), "const"),
    # html / shlex / json
    "html.escape": PrimitiveCostSpec(O("n"), "arg0", arg0_kwarg="s"),
    "html.unescape": PrimitiveCostSpec(O("n"), "arg0", arg0_kwarg="s"),
    "shlex.quote": PrimitiveCostSpec(O("n"), "arg0", arg0_kwarg="s"),
    "json.dumps": PrimitiveCostSpec(None, "unknown", frozenset({"cls", "default"})),
    "json.dump": PrimitiveCostSpec(None, "unknown", frozenset({"cls", "default"})),
    "json.loads": PrimitiveCostSpec(
        O("n"),
        "arg0",
        frozenset({"cls", "object_hook", "parse_float", "parse_int", "parse_constant", "object_pairs_hook"}),
        arg0_kwarg="s",
    ),
    "json.load": PrimitiveCostSpec(
        None,
        "unknown",
        frozenset({"cls", "object_hook", "parse_float", "parse_int", "parse_constant", "object_pairs_hook"}),
    ),
}

# Single source of truth for stdlib/builtin hook keyword arguments that invoke caller-supplied
# functions or subclasses (shared across effect, security, termination, lowering, and complexity).
CALLBACK_KWARGS: Mapping[str, frozenset[str]] = MappingProxyType(
    {
        **{k: spec.callback_kwargs for k, spec in PRIMITIVE_COST_SPECS.items() if spec.callback_kwargs},
        "builtins.list.sort": frozenset({"key"}),
    }
)



def callback_kwargs_for(canonical_name: str | None) -> frozenset[str]:
    """Return callback keyword names for ``canonical_name`` under either ``builtins.`` spelling."""
    if not canonical_name:
        return frozenset()
    short = canonical_name.removeprefix("builtins.")
    return (
        CALLBACK_KWARGS.get(canonical_name, frozenset())
        | CALLBACK_KWARGS.get(short, frozenset())
        | CALLBACK_KWARGS.get(f"builtins.{short}", frozenset())
    )


# Derived legacy mapping for callers expecting canonical -> BigO when statically bounded.
PRIMITIVE_TIME_COSTS: dict[str, BigO] = {
    k: spec.bound for k, spec in PRIMITIVE_COST_SPECS.items() if spec.bound is not None
}


def lookup_primitive_cost_spec(canonical_name: str | None) -> PrimitiveCostSpec | None:
    if not canonical_name:
        return None
    if canonical_name in PRIMITIVE_COST_SPECS:
        return PRIMITIVE_COST_SPECS[canonical_name]
    short = canonical_name.removeprefix("builtins.")
    return PRIMITIVE_COST_SPECS.get(short)


def lookup_primitive_cost(canonical_name: str | None) -> BigO | None:
    spec = lookup_primitive_cost_spec(canonical_name)
    return spec.bound if spec is not None else None
