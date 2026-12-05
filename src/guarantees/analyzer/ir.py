"""Typed Static Single Assignment (SSA) CFG intermediate representation."""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
from typing import Union

from guarantees.analyzer.parser import ParsedFunction, extract_shape_from_annotation
from guarantees.analyzer.results import SourceLocation


# ---------------------------------------------------------------------------
# Static type representation
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class IntType:
    pass


@dataclass(frozen=True)
class FloatType:
    pass


@dataclass(frozen=True)
class BoolType:
    pass


@dataclass(frozen=True)
class StrType:
    pass


@dataclass(frozen=True)
class NoneType:
    pass


@dataclass(frozen=True)
class OptionalType:
    inner: StaticType


@dataclass(frozen=True)
class ListType:
    elem: StaticType


@dataclass(frozen=True)
class TupleType:
    elems: tuple[StaticType, ...]
    homogeneous: bool = False


@dataclass(frozen=True)
class DictType:
    key: StaticType
    val: StaticType


@dataclass(frozen=True)
class SetType:
    elem: StaticType


@dataclass(frozen=True)
class TensorType:
    dims: tuple[int | str, ...]
    base_name: str = "Tensor"


@dataclass(frozen=True)
class UnknownType:
    raw: str = "object"


StaticType = Union[
    IntType,
    FloatType,
    BoolType,
    StrType,
    NoneType,
    OptionalType,
    ListType,
    TupleType,
    DictType,
    SetType,
    TensorType,
    UnknownType,
]

INT_T = IntType()
FLOAT_T = FloatType()
BOOL_T = BoolType()
STR_T = StrType()
NONE_T = NoneType()


def parse_type_annotation(node: ast.expr | None) -> StaticType:
    """Convert a PEP 484 type annotation AST node into a :data:`StaticType`."""
    if node is None:
        return UnknownType("unannotated")

    shape_dims = extract_shape_from_annotation(node)
    if shape_dims is not None:
        return TensorType(dims=shape_dims, base_name=ast.unparse(node))

    if isinstance(node, ast.Constant):
        if node.value is None:
            return NONE_T
        if isinstance(node.value, str):
            try:
                inner = ast.parse(node.value, mode="eval").body
                return parse_type_annotation(inner)
            except SyntaxError:
                return UnknownType(node.value)

    if isinstance(node, ast.Name):
        return _primitive_by_name(node.id)

    if isinstance(node, ast.Attribute):
        return _primitive_by_name(node.attr, full=ast.unparse(node))

    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
        left = parse_type_annotation(node.left)
        right = parse_type_annotation(node.right)
        if isinstance(left, NoneType) and not isinstance(right, NoneType):
            return OptionalType(right)
        if isinstance(right, NoneType) and not isinstance(left, NoneType):
            return OptionalType(left)
        return UnknownType(ast.unparse(node))

    if isinstance(node, ast.Subscript):
        base = _base_name(node.value)
        slice_elts = (
            list(node.slice.elts) if isinstance(node.slice, ast.Tuple) else [node.slice]
        )
        if base in ("list", "List", "Sequence"):
            elem = parse_type_annotation(slice_elts[0]) if slice_elts else UnknownType()
            return ListType(elem)
        if base in ("dict", "Dict", "Mapping"):
            k = parse_type_annotation(slice_elts[0]) if len(slice_elts) >= 1 else UnknownType()
            v = parse_type_annotation(slice_elts[1]) if len(slice_elts) >= 2 else UnknownType()
            return DictType(k, v)
        if base in ("set", "Set", "frozenset", "FrozenSet"):
            elem = parse_type_annotation(slice_elts[0]) if slice_elts else UnknownType()
            return SetType(elem)
        if base in ("tuple", "Tuple"):
            if (
                len(slice_elts) == 2
                and isinstance(slice_elts[1], ast.Constant)
                and slice_elts[1].value is Ellipsis
            ):
                return TupleType(elems=(parse_type_annotation(slice_elts[0]),), homogeneous=True)
            if len(slice_elts) == 1 and isinstance(slice_elts[0], ast.Tuple) and not slice_elts[0].elts:
                return TupleType(elems=())
            return TupleType(elems=tuple(parse_type_annotation(e) for e in slice_elts))
        if base == "Optional" and slice_elts:
            return OptionalType(parse_type_annotation(slice_elts[0]))
        if base == "Union":
            arms = [parse_type_annotation(e) for e in slice_elts]
            non_none = [a for a in arms if not isinstance(a, NoneType)]
            if len(non_none) == 1 and len(arms) == 2:
                return OptionalType(non_none[0])
            return UnknownType(ast.unparse(node))
        if base == "Annotated" and slice_elts:
            return parse_type_annotation(slice_elts[0])

    return UnknownType(ast.unparse(node))


def _base_name(node: ast.expr) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return ast.unparse(node)


def _primitive_by_name(name: str, full: str | None = None) -> StaticType:
    if name == "int":
        return INT_T
    if name == "float":
        return FLOAT_T
    if name == "bool":
        return BOOL_T
    if name == "str":
        return STR_T
    if name in ("None", "NoneType"):
        return NONE_T
    if name in ("list", "List"):
        return ListType(UnknownType())
    if name in ("dict", "Dict"):
        return DictType(UnknownType(), UnknownType())
    if name in ("set", "Set"):
        return SetType(UnknownType())
    if name in ("tuple", "Tuple"):
        return TupleType(elems=(UnknownType(),), homogeneous=True)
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
    if isinstance(t, NoneType):
        return "None"
    if isinstance(t, OptionalType):
        return f"{format_static_type(t.inner)} | None"
    if isinstance(t, ListType):
        return f"list[{format_static_type(t.elem)}]"
    if isinstance(t, DictType):
        return f"dict[{format_static_type(t.key)}, {format_static_type(t.val)}]"
    if isinstance(t, SetType):
        return f"set[{format_static_type(t.elem)}]"
    if isinstance(t, TupleType):
        if t.homogeneous:
            return f"tuple[{format_static_type(t.elems[0])}, ...]"
        return f"tuple[{', '.join(format_static_type(e) for e in t.elems)}]"
    if isinstance(t, TensorType):
        return f"Shape({', '.join(repr(d) for d in t.dims)})"
    return t.raw


def strict_types_compatible(actual: StaticType, expected: StaticType) -> bool | None:
    """Return True if ``actual`` strictly matches ``expected`` (bool != int), False if incompatible, None if unknown."""
    if isinstance(expected, UnknownType):
        return True if expected.raw in ("Any", "object") else None
    if isinstance(actual, UnknownType):
        return None
    if isinstance(expected, OptionalType):
        if isinstance(actual, NoneType):
            return True
        if isinstance(actual, OptionalType):
            return strict_types_compatible(actual.inner, expected.inner)
        return strict_types_compatible(actual, expected.inner)
    if isinstance(actual, OptionalType):
        return False
    # Strict bool vs int distinction (Python bool subclasses int, rejected here).
    if isinstance(expected, IntType):
        return isinstance(actual, IntType)
    if isinstance(expected, BoolType):
        return isinstance(actual, BoolType)
    if isinstance(expected, FloatType):
        return isinstance(actual, FloatType)
    if isinstance(expected, StrType):
        return isinstance(actual, StrType)
    if isinstance(expected, NoneType):
        return isinstance(actual, NoneType)
    if isinstance(expected, ListType) and isinstance(actual, ListType):
        return strict_types_compatible(actual.elem, expected.elem)
    if isinstance(expected, DictType) and isinstance(actual, DictType):
        kc = strict_types_compatible(actual.key, expected.key)
        vc = strict_types_compatible(actual.val, expected.val)
        if kc is False or vc is False:
            return False
        if kc is True and vc is True:
            return True
        return None
    if isinstance(expected, SetType) and isinstance(actual, SetType):
        return strict_types_compatible(actual.elem, expected.elem)
    if isinstance(expected, TupleType) and isinstance(actual, TupleType):
        if expected.homogeneous and actual.homogeneous:
            return strict_types_compatible(actual.elems[0], expected.elems[0])
        if not expected.homogeneous and not actual.homogeneous:
            if len(expected.elems) != len(actual.elems):
                return False
            sub = [strict_types_compatible(a, e) for a, e in zip(actual.elems, expected.elems)]
            if any(x is False for x in sub):
                return False
            return True if all(x is True for x in sub) else None
        return None
    if isinstance(expected, TensorType) and isinstance(actual, TensorType):
        return len(expected.dims) == len(actual.dims)
    return False


# ---------------------------------------------------------------------------
# SSA CFG instructions & blocks
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SSAVar:
    name: str
    version: int
    typ: StaticType = field(default_factory=UnknownType)

    @property
    def ssa_name(self) -> str:
        return f"{self.name}_{self.version}"

    def renamed(self, suffix: str) -> SSAVar:
        return SSAVar(name=f"{self.name}{suffix}", version=self.version, typ=self.typ)


@dataclass(frozen=True)
class PhiInstr:
    target: SSAVar
    incoming: tuple[tuple[int, SSAVar], ...]
    location: SourceLocation


@dataclass(frozen=True)
class AssignInstr:
    target: SSAVar
    expr: ast.expr
    location: SourceLocation


@dataclass(frozen=True)
class IndexSetInstr:
    container: str
    index: ast.expr
    value: ast.expr
    location: SourceLocation


@dataclass(frozen=True)
class ExprInstr:
    expr: ast.expr
    location: SourceLocation


@dataclass(frozen=True)
class GhostTick:
    """Increment to the ``__ticks`` ghost time counter."""

    cost_expr: str
    units: int
    location: SourceLocation
    var_name: str = "__ticks"


@dataclass(frozen=True)
class GhostAlloc:
    """Increment to the ``__bytes_allocated`` ghost memory counter."""

    kind: str
    base_bytes: int
    per_item_bytes: int
    count_expr: ast.expr | None
    location: SourceLocation
    var_name: str = "__bytes_allocated"


@dataclass(frozen=True)
class TaintOp:
    """Update to ``__taint_bits`` ghost taint propagation table."""

    target: str
    sources: tuple[str, ...]
    location: SourceLocation
    var_name: str = "__taint_bits"


@dataclass(frozen=True)
class ReturnInstr:
    value: ast.expr | None
    location: SourceLocation


@dataclass(frozen=True)
class RaiseInstr:
    exc: ast.expr | None
    location: SourceLocation


@dataclass(frozen=True)
class BranchInstr:
    cond: ast.expr
    true_bb: int
    false_bb: int
    location: SourceLocation


@dataclass(frozen=True)
class JumpInstr:
    target_bb: int
    location: SourceLocation


IRInstr = Union[
    PhiInstr,
    AssignInstr,
    IndexSetInstr,
    ExprInstr,
    GhostTick,
    GhostAlloc,
    TaintOp,
    ReturnInstr,
    RaiseInstr,
    BranchInstr,
    JumpInstr,
]


@dataclass(frozen=True)
class BasicBlock:
    id: int
    label: str
    instrs: tuple[IRInstr, ...]
    preds: tuple[int, ...]
    succs: tuple[int, ...]


@dataclass(frozen=True)
class LoopIR:
    header_id: int
    body_ids: tuple[int, ...]
    exit_id: int
    node_id: int
    kind: str  # "while" | "for"
    modified_vars: frozenset[str]
    decreases: tuple[ast.expr, ...]
    invariants: tuple[ast.expr, ...]
    location: SourceLocation


@dataclass(frozen=True)
class SSACFG:
    """Complete SSA control-flow graph with ghost resource instrumentation."""

    function: ParsedFunction
    param_types: dict[str, StaticType]
    return_type: StaticType
    blocks: dict[int, BasicBlock]
    entry_id: int
    loops: tuple[LoopIR, ...]
    ghost_ticks_var: str = "__ticks"
    ghost_bytes_var: str = "__bytes_allocated"
    ghost_taint_var: str = "__taint_bits"

    def all_ghost_ticks(self) -> list[GhostTick]:
        return [
            ins for bb in self.blocks.values() for ins in bb.instrs if isinstance(ins, GhostTick)
        ]

    def all_ghost_allocs(self) -> list[GhostAlloc]:
        return [
            ins for bb in self.blocks.values() for ins in bb.instrs if isinstance(ins, GhostAlloc)
        ]

    def clone_renamed(self, suffix: str) -> SSACFG:
        """Clone the SSA CFG with renamed SSA variable identifiers for self-composition."""
        new_blocks: dict[int, BasicBlock] = {}
        for bid, bb in self.blocks.items():
            renamed_instrs: list[IRInstr] = []
            for ins in bb.instrs:
                if isinstance(ins, PhiInstr):
                    renamed_instrs.append(
                        PhiInstr(
                            target=ins.target.renamed(suffix),
                            incoming=tuple((p, v.renamed(suffix)) for p, v in ins.incoming),
                            location=ins.location,
                        )
                    )
                elif isinstance(ins, AssignInstr):
                    renamed_instrs.append(
                        AssignInstr(
                            target=ins.target.renamed(suffix),
                            expr=ins.expr,
                            location=ins.location,
                        )
                    )
                elif isinstance(ins, GhostTick):
                    renamed_instrs.append(
                        GhostTick(
                            cost_expr=ins.cost_expr,
                            units=ins.units,
                            location=ins.location,
                            var_name=f"{ins.var_name}{suffix}",
                        )
                    )
                elif isinstance(ins, GhostAlloc):
                    renamed_instrs.append(
                        GhostAlloc(
                            kind=ins.kind,
                            base_bytes=ins.base_bytes,
                            per_item_bytes=ins.per_item_bytes,
                            count_expr=ins.count_expr,
                            location=ins.location,
                            var_name=f"{ins.var_name}{suffix}",
                        )
                    )
                elif isinstance(ins, TaintOp):
                    renamed_instrs.append(
                        TaintOp(
                            target=f"{ins.target}{suffix}",
                            sources=tuple(f"{s}{suffix}" for s in ins.sources),
                            location=ins.location,
                            var_name=f"{ins.var_name}{suffix}",
                        )
                    )
                else:
                    renamed_instrs.append(ins)
            new_blocks[bid] = BasicBlock(
                id=bid,
                label=f"{bb.label}{suffix}",
                instrs=tuple(renamed_instrs),
                preds=bb.preds,
                succs=bb.succs,
            )
        return SSACFG(
            function=self.function,
            param_types={f"{k}{suffix}": v for k, v in self.param_types.items()},
            return_type=self.return_type,
            blocks=new_blocks,
            entry_id=self.entry_id,
            loops=self.loops,
            ghost_ticks_var=f"{self.ghost_ticks_var}{suffix}",
            ghost_bytes_var=f"{self.ghost_bytes_var}{suffix}",
            ghost_taint_var=f"{self.ghost_taint_var}{suffix}",
        )
