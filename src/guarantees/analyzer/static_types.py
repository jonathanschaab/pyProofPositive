"""Static type representation and PEP 484 annotation parser."""

from __future__ import annotations

import ast
from dataclasses import dataclass
from typing import TYPE_CHECKING, Union

from guarantees.analyzer.parser import extract_shape_from_annotation

if TYPE_CHECKING:
    from guarantees.analyzer.scope import ModuleScope


@dataclass(frozen=True, slots=True)
class IntType:
    pass


@dataclass(frozen=True, slots=True)
class FloatType:
    pass


@dataclass(frozen=True, slots=True)
class BoolType:
    pass


@dataclass(frozen=True, slots=True)
class StrType:
    pass


@dataclass(frozen=True, slots=True)
class BytesType:
    pass


@dataclass(frozen=True, slots=True)
class NoneType:
    pass


@dataclass(frozen=True, slots=True)
class OptionalType:
    inner: StaticType


@dataclass(frozen=True, slots=True)
class ListType:
    elem: StaticType


@dataclass(frozen=True, slots=True)
class SequenceType:
    elem: StaticType


@dataclass(frozen=True, slots=True)
class TupleType:
    elems: tuple[StaticType, ...]
    homogeneous: bool = False


@dataclass(frozen=True, slots=True)
class DictType:
    key: StaticType
    val: StaticType


@dataclass(frozen=True, slots=True)
class MappingType:
    key: StaticType
    val: StaticType


@dataclass(frozen=True, slots=True)
class SetType:
    elem: StaticType


@dataclass(frozen=True, slots=True)
class FrozenSetType:
    elem: StaticType


@dataclass(frozen=True, slots=True)
class EmptyListType:
    pass


@dataclass(frozen=True, slots=True)
class EmptyDictType:
    pass


@dataclass(frozen=True, slots=True)
class TensorType:
    dims: tuple[int | str, ...]
    base_name: str = "Tensor"


@dataclass(frozen=True, slots=True)
class TopType:
    """Canonically resolved universal top type (``typing.Any`` or ``builtins.object``)."""

    raw: str = "object"


@dataclass(frozen=True, slots=True)
class UnknownType:
    """Unresolved, shadowed, or unmodeled type annotation (never treated as a top type)."""

    raw: str = "unknown"


StaticType = Union[
    IntType,
    FloatType,
    BoolType,
    StrType,
    BytesType,
    NoneType,
    OptionalType,
    ListType,
    SequenceType,
    TupleType,
    DictType,
    MappingType,
    SetType,
    FrozenSetType,
    EmptyListType,
    EmptyDictType,
    TensorType,
    TopType,
    UnknownType,
]

INT_T = IntType()
FLOAT_T = FloatType()
BOOL_T = BoolType()
STR_T = StrType()
BYTES_T = BytesType()
NONE_T = NoneType()
EMPTY_LIST_T = EmptyListType()
EMPTY_DICT_T = EmptyDictType()
ANY_T = TopType("Any")
OBJECT_T = TopType("object")

_TRUSTED_PRIM_MODULES = frozenset({"builtins"})
_TYPING_ONLY_MODULES = frozenset({"typing", "typing_extensions"})
_ABC_MODULES = frozenset({"collections.abc"})
_TRUSTED_TYPING_MODULES = _TYPING_ONLY_MODULES | _ABC_MODULES | _TRUSTED_PRIM_MODULES
_BUILTIN_TYPE_NAMES = frozenset(
    {
        "int",
        "float",
        "bool",
        "str",
        "bytes",
        "None",
        "list",
        "dict",
        "set",
        "frozenset",
        "tuple",
        "object",
    }
)
_TYPING_TYPE_NAMES = frozenset(
    {
        "Any",
        "List",
        "Sequence",
        "Dict",
        "Mapping",
        "Set",
        "FrozenSet",
        "Tuple",
        "Optional",
        "Union",
        "Annotated",
    }
)
_ABC_TYPE_NAMES = frozenset({"Sequence", "Mapping"})


def annotation_scope_id(fn_node: ast.AST, scope: ModuleScope | None) -> int | None:
    """Return the enclosing lexical scope ID in which ``fn_node``'s annotations evaluate."""
    if scope is None:
        return None
    fscope = scope.scopes.get(id(fn_node))
    if fscope is not None and fscope.parent_id is not None:
        return fscope.parent_id
    return scope.module_scope_id


def make_optional(inner: StaticType) -> StaticType:
    """Wrap ``inner`` in :class:`OptionalType`, flattening nested optionals and ``None``."""
    if isinstance(inner, (NoneType, OptionalType)):
        return inner
    return OptionalType(inner)


def _dotted_path(node: ast.AST) -> str | None:
    parts: list[str] = []
    cur: ast.AST = node
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    if isinstance(cur, ast.Name):
        parts.append(cur.id)
        parts.reverse()
        return ".".join(parts)
    return None


def _flatten_bitor(node: ast.expr) -> list[ast.expr]:
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
        return [*_flatten_bitor(node.left), *_flatten_bitor(node.right)]
    return [node]


def _collapse_union(arms: list[StaticType], raw_node: ast.expr) -> StaticType:
    has_none = False
    non_none: list[StaticType] = []
    for arm in arms:
        if isinstance(arm, NoneType):
            has_none = True
        elif isinstance(arm, OptionalType):
            has_none = True
            if arm.inner not in non_none:
                non_none.append(arm.inner)
        else:
            if arm not in non_none:
                non_none.append(arm)
    if not non_none:
        return NONE_T
    if len(non_none) == 1:
        return make_optional(non_none[0]) if has_none else non_none[0]
    return UnknownType(ast.unparse(raw_node))


_MAX_FORWARD_REF_DEPTH = 8


def _resolve_canonical_type_name(
    name: str, scope: ModuleScope | None, scope_id: int | None
) -> tuple[str, str] | None:
    """Resolve a bare annotation identifier to ``(canonical_module, canonical_symbol)``."""
    if scope is None or scope_id is None:
        if name in _BUILTIN_TYPE_NAMES:
            return ("builtins", name)
        if name in _TYPING_TYPE_NAMES:
            return ("typing", name)
        if name == "NoneType":
            return ("types", "NoneType")
        return None
    if scope.is_builtin_shadowed(name, scope_id) is not None:
        return None
    ref = scope.resolve_name(name, scope_id)
    if ref.kind == "builtin":
        if ref.is_shadowed_builtin:
            return None
        if ref.canonical is not None and "." in ref.canonical:
            c_mod, c_sym = ref.canonical.rsplit(".", 1)
            return (c_mod, c_sym) if c_mod == "builtins" else None
        return ("builtins", name)
    if ref.kind == "import" and ref.canonical is not None and "." in ref.canonical:
        c_mod, c_sym = ref.canonical.rsplit(".", 1)
        if c_mod in _TRUSTED_TYPING_MODULES or c_mod == "types":
            return (c_mod, c_sym)
    return None


def _resolve_trusted_attr(
    node: ast.Attribute,
    trusted_modules: frozenset[str],
    scope: ModuleScope | None,
    scope_id: int | None,
) -> tuple[str, str] | None:
    """Resolve an attribute annotation to ``(canonical_module, canonical_attr)``."""
    full = _dotted_path(node)
    if full is None or "." not in full:
        return None
    if scope is not None and scope_id is not None:
        ref = scope.resolve_call(node, scope_id)
        if ref.is_shadowed_builtin:
            return None
        if ref.kind in ("local", "param", "global", "local_func", "class", "unknown"):
            return None
        if ref.canonical is not None and "." in ref.canonical:
            c_prefix, c_attr = ref.canonical.rsplit(".", 1)
            if (ref.kind == "import" or c_prefix == "builtins") and c_prefix in trusted_modules:
                return (c_prefix, c_attr)
        return None
    prefix, attr = full.rsplit(".", 1)
    return (prefix, attr) if prefix in trusted_modules else None


def _canonical_bare_type(mod_name: str, sym: str, *, raw: str) -> StaticType:
    if mod_name == "builtins":
        return _primitive_by_name(sym, full=raw)
    if mod_name in _TYPING_ONLY_MODULES:
        return _typing_bare_by_name(sym, full=raw)
    if mod_name in _ABC_MODULES and sym in _ABC_TYPE_NAMES:
        return _typing_bare_by_name(sym, full=raw)
    if mod_name == "types" and sym == "NoneType":
        return NONE_T
    return UnknownType(raw)


def _canonical_generic_kind(mod_name: str, sym: str) -> str | None:
    if mod_name == "builtins":
        return sym if sym in ("list", "dict", "set", "frozenset", "tuple") else None
    if mod_name in _TYPING_ONLY_MODULES:
        return (
            sym
            if sym
            in (
                "List",
                "Sequence",
                "Dict",
                "Mapping",
                "Set",
                "FrozenSet",
                "Tuple",
                "Optional",
                "Union",
                "Annotated",
            )
            else None
        )
    if mod_name in _ABC_MODULES:
        return sym if sym in _ABC_TYPE_NAMES else None
    return None


def parse_type_annotation(
    node: ast.expr | None,
    *,
    scope: ModuleScope | None = None,
    scope_id: int | None = None,
    _depth: int = 0,
) -> StaticType:
    """Convert a PEP 484 type annotation AST node into a :data:`StaticType`.

    When ``scope`` and ``scope_id`` are provided, builtin, typing, and ``Shape``
    references (including those inside string forward-reference annotations) are
    resolved to their canonical imported or builtin symbols; shadowed or
    unresolved names degrade to :class:`UnknownType`.
    """
    if node is None:
        return UnknownType("unannotated")

    shape_dims = extract_shape_from_annotation(node, scope=scope, scope_id=scope_id)
    if shape_dims is not None:
        return TensorType(dims=shape_dims, base_name=ast.unparse(node))

    if isinstance(node, ast.Constant):
        if node.value is None:
            return NONE_T
        if isinstance(node.value, str):
            if _depth >= _MAX_FORWARD_REF_DEPTH:
                return UnknownType(node.value)
            try:
                inner = ast.parse(node.value, mode="eval").body
            except SyntaxError:
                return UnknownType(node.value)
            return parse_type_annotation(inner, scope=scope, scope_id=scope_id, _depth=_depth + 1)

    if isinstance(node, ast.Name):
        resolved = _resolve_canonical_type_name(node.id, scope, scope_id)
        if resolved is None:
            return UnknownType(node.id)
        return _canonical_bare_type(resolved[0], resolved[1], raw=node.id)

    if isinstance(node, ast.Attribute):
        full = _dotted_path(node) or ast.unparse(node)
        resolved = _resolve_trusted_attr(
            node, _TRUSTED_TYPING_MODULES | frozenset({"types"}), scope, scope_id
        )
        if resolved is None:
            return UnknownType(full)
        return _canonical_bare_type(resolved[0], resolved[1], raw=full)

    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
        arms = [
            parse_type_annotation(arm, scope=scope, scope_id=scope_id, _depth=_depth)
            for arm in _flatten_bitor(node)
        ]
        return _collapse_union(arms, node)

    if isinstance(node, ast.Subscript):
        base = _qualified_generic_base(node.value, scope=scope, scope_id=scope_id)
        if base is None:
            return UnknownType(ast.unparse(node))
        slice_elts = (
            list(node.slice.elts) if isinstance(node.slice, ast.Tuple) else [node.slice]
        )
        sub_kw = {"scope": scope, "scope_id": scope_id, "_depth": _depth}
        if base in ("list", "List"):
            elem = parse_type_annotation(slice_elts[0], **sub_kw) if slice_elts else UnknownType()
            return ListType(elem)
        if base == "Sequence":
            elem = parse_type_annotation(slice_elts[0], **sub_kw) if slice_elts else UnknownType()
            return SequenceType(elem)
        if base in ("dict", "Dict"):
            k = parse_type_annotation(slice_elts[0], **sub_kw) if len(slice_elts) >= 1 else UnknownType()
            v = parse_type_annotation(slice_elts[1], **sub_kw) if len(slice_elts) >= 2 else UnknownType()
            return DictType(k, v)
        if base == "Mapping":
            k = parse_type_annotation(slice_elts[0], **sub_kw) if len(slice_elts) >= 1 else UnknownType()
            v = parse_type_annotation(slice_elts[1], **sub_kw) if len(slice_elts) >= 2 else UnknownType()
            return MappingType(k, v)
        if base in ("set", "Set"):
            elem = parse_type_annotation(slice_elts[0], **sub_kw) if slice_elts else UnknownType()
            return SetType(elem)
        if base in ("frozenset", "FrozenSet"):
            elem = parse_type_annotation(slice_elts[0], **sub_kw) if slice_elts else UnknownType()
            return FrozenSetType(elem)
        if base in ("tuple", "Tuple"):
            if (
                len(slice_elts) == 2
                and isinstance(slice_elts[1], ast.Constant)
                and slice_elts[1].value is Ellipsis
            ):
                return TupleType(
                    elems=(parse_type_annotation(slice_elts[0], **sub_kw),), homogeneous=True
                )
            return TupleType(elems=tuple(parse_type_annotation(e, **sub_kw) for e in slice_elts))
        if base == "Optional" and len(slice_elts) == 1:
            return make_optional(parse_type_annotation(slice_elts[0], **sub_kw))
        if base == "Union" and slice_elts:
            arms = [parse_type_annotation(e, **sub_kw) for e in slice_elts]
            return _collapse_union(arms, node)
        if base == "Annotated" and slice_elts:
            return parse_type_annotation(slice_elts[0], **sub_kw)

    return UnknownType(ast.unparse(node))


def _qualified_generic_base(
    node: ast.expr,
    *,
    scope: ModuleScope | None = None,
    scope_id: int | None = None,
) -> str | None:
    if isinstance(node, ast.Name):
        resolved = _resolve_canonical_type_name(node.id, scope, scope_id)
        if resolved is None:
            return None
        return _canonical_generic_kind(resolved[0], resolved[1])
    if isinstance(node, ast.Attribute):
        resolved = _resolve_trusted_attr(node, _TRUSTED_TYPING_MODULES, scope, scope_id)
        if resolved is None:
            return None
        return _canonical_generic_kind(resolved[0], resolved[1])
    return None


def _typing_bare_by_name(name: str, *, full: str) -> StaticType:
    if name == "Any":
        return ANY_T
    if name == "List":
        return ListType(ANY_T)
    if name == "Sequence":
        return SequenceType(ANY_T)
    if name == "Dict":
        return DictType(ANY_T, ANY_T)
    if name == "Mapping":
        return MappingType(ANY_T, ANY_T)
    if name == "Set":
        return SetType(ANY_T)
    if name == "FrozenSet":
        return FrozenSetType(ANY_T)
    if name == "Tuple":
        return TupleType(elems=(ANY_T,), homogeneous=True)
    return UnknownType(full)


def _primitive_by_name(name: str, full: str | None = None) -> StaticType:
    if name == "int":
        return INT_T
    if name == "float":
        return FLOAT_T
    if name == "bool":
        return BOOL_T
    if name == "str":
        return STR_T
    if name == "bytes":
        return BYTES_T
    if name == "None":
        return NONE_T
    if name == "object":
        return OBJECT_T
    if name == "list":
        return ListType(ANY_T)
    if name == "dict":
        return DictType(ANY_T, ANY_T)
    if name == "set":
        return SetType(ANY_T)
    if name == "frozenset":
        return FrozenSetType(ANY_T)
    if name == "tuple":
        return TupleType(elems=(ANY_T,), homogeneous=True)
    return UnknownType(full or name)


def format_static_type(t: StaticType) -> str:
    if isinstance(t, IntType):
        return "int"
    if isinstance(t, FloatType):
        return "float"
    if isinstance(t, BoolType):
        return "bool"
    if isinstance(t, StrType):
        return "str"
    if isinstance(t, BytesType):
        return "bytes"
    if isinstance(t, NoneType):
        return "None"
    if isinstance(t, EmptyListType):
        return "list[Never]"
    if isinstance(t, EmptyDictType):
        return "dict[Never, Never]"
    if isinstance(t, OptionalType):
        return f"{format_static_type(t.inner)} | None"
    if isinstance(t, ListType):
        return f"list[{format_static_type(t.elem)}]"
    if isinstance(t, SequenceType):
        return f"Sequence[{format_static_type(t.elem)}]"
    if isinstance(t, DictType):
        return f"dict[{format_static_type(t.key)}, {format_static_type(t.val)}]"
    if isinstance(t, MappingType):
        return f"Mapping[{format_static_type(t.key)}, {format_static_type(t.val)}]"
    if isinstance(t, SetType):
        return f"set[{format_static_type(t.elem)}]"
    if isinstance(t, FrozenSetType):
        return f"frozenset[{format_static_type(t.elem)}]"
    if isinstance(t, TupleType):
        if t.homogeneous:
            return f"tuple[{format_static_type(t.elems[0])}, ...]"
        return f"tuple[{', '.join(format_static_type(e) for e in t.elems)}]"
    if isinstance(t, TensorType):
        return f"Shape({', '.join(repr(d) for d in t.dims)})"
    if isinstance(t, TopType):
        return t.raw
    return t.raw


def strict_types_compatible(actual: StaticType, expected: StaticType) -> bool | None:
    """Return True if ``actual`` strictly matches ``expected`` (bool != int), False if incompatible, None if unknown."""
    if isinstance(expected, TopType):
        return True
    if isinstance(expected, UnknownType):
        return None
    if isinstance(actual, (UnknownType, TopType)):
        return None
    if isinstance(expected, OptionalType):
        if isinstance(actual, NoneType):
            return True
        if isinstance(actual, OptionalType):
            return strict_types_compatible(actual.inner, expected.inner)
        return strict_types_compatible(actual, expected.inner)
    if isinstance(actual, OptionalType):
        return False
    if isinstance(expected, IntType):
        return isinstance(actual, IntType)
    if isinstance(expected, BoolType):
        return isinstance(actual, BoolType)
    if isinstance(expected, FloatType):
        return isinstance(actual, FloatType)
    if isinstance(expected, StrType):
        return isinstance(actual, StrType)
    if isinstance(expected, BytesType):
        return isinstance(actual, BytesType)
    if isinstance(expected, NoneType):
        return isinstance(actual, NoneType)
    if isinstance(expected, ListType):
        if isinstance(actual, EmptyListType):
            return True
        if isinstance(actual, ListType):
            # Mutable list elements: compatible with canonical TopType (`list`/`list[Any]`/`list[object]`) or identical elem types.
            if isinstance(expected.elem, TopType):
                return True
            if isinstance(actual.elem, (UnknownType, TopType)):
                return None
            fwd = strict_types_compatible(actual.elem, expected.elem)
            rev = strict_types_compatible(expected.elem, actual.elem)
            if fwd is False or rev is False:
                return False
            if fwd is True and rev is True:
                return True
            return None
        return False
    if isinstance(expected, SequenceType):
        if isinstance(actual, EmptyListType):
            return True
        if isinstance(actual, (ListType, SequenceType)):
            return strict_types_compatible(actual.elem, expected.elem)
        if isinstance(actual, TupleType):
            if actual.homogeneous:
                return strict_types_compatible(actual.elems[0], expected.elem)
            if not actual.elems:
                return True
            sub = [strict_types_compatible(e, expected.elem) for e in actual.elems]
            return False if any(x is False for x in sub) else (True if all(x is True for x in sub) else None)
        if isinstance(actual, StrType):
            return strict_types_compatible(STR_T, expected.elem)
        if isinstance(actual, BytesType):
            return strict_types_compatible(INT_T, expected.elem)
        return False
    if isinstance(expected, DictType):
        if isinstance(actual, EmptyDictType):
            return True
        if isinstance(actual, DictType):
            kc = strict_types_compatible(actual.key, expected.key)
            vc = strict_types_compatible(actual.val, expected.val)
            if kc is False or vc is False:
                return False
            if kc is True and vc is True:
                return True
            return None
        return False
    if isinstance(expected, MappingType):
        if isinstance(actual, EmptyDictType):
            return True
        if isinstance(actual, (DictType, MappingType)):
            kc = strict_types_compatible(actual.key, expected.key)
            vc = strict_types_compatible(actual.val, expected.val)
            if kc is False or vc is False:
                return False
            return True if (kc is True and vc is True) else None
        return False
    if isinstance(expected, SetType) and isinstance(actual, SetType):
        return strict_types_compatible(actual.elem, expected.elem)
    if isinstance(expected, FrozenSetType) and isinstance(actual, FrozenSetType):
        return strict_types_compatible(actual.elem, expected.elem)
    if isinstance(expected, TupleType) and isinstance(actual, TupleType):
        if expected.homogeneous and actual.homogeneous:
            return strict_types_compatible(actual.elems[0], expected.elems[0])
        if expected.homogeneous and not actual.homogeneous:
            if not actual.elems:
                return True
            sub = [strict_types_compatible(a, expected.elems[0]) for a in actual.elems]
            return False if any(x is False for x in sub) else (True if all(x is True for x in sub) else None)
        if not expected.homogeneous and actual.homogeneous:
            return None
        if len(expected.elems) != len(actual.elems):
            return False
        sub = [strict_types_compatible(a, e) for a, e in zip(actual.elems, expected.elems)]
        if any(x is False for x in sub):
            return False
        return True if all(x is True for x in sub) else None
    if isinstance(expected, TensorType) and isinstance(actual, TensorType):
        return expected.dims == actual.dims
    return False
