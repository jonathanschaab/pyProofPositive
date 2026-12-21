"""Symbolic tensor/array shape descriptors without third-party dependencies."""

from __future__ import annotations

import ast
import operator
from collections.abc import Mapping, Sequence
from typing import Any

from guarantees.exceptions import InvalidSpecError


def _try_fold_const(node: ast.AST) -> int | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
        return node.value
    if isinstance(node, ast.UnaryOp):
        inner = _try_fold_const(node.operand)
        if inner is None:
            return None
        if isinstance(node.op, ast.UAdd):
            return +inner
        if isinstance(node.op, ast.USub):
            return -inner
    if isinstance(node, ast.BinOp):
        lv = _try_fold_const(node.left)
        rv = _try_fold_const(node.right)
        if isinstance(node.op, ast.FloorDiv) and rv == 0:
            raise InvalidSpecError("Shape dimension expression divides by zero.")
        if lv is None or rv is None:
            return None
        if isinstance(node.op, ast.Add):
            return lv + rv
        if isinstance(node.op, ast.Sub):
            return lv - rv
        if isinstance(node.op, ast.Mult):
            return lv * rv
        if isinstance(node.op, ast.FloorDiv):
            return lv // rv
    return None


def _validate_dim(dim: int | str) -> int | str:
    if isinstance(dim, bool):
        raise InvalidSpecError(f"Shape dimension cannot be bool, got {dim!r}.")
    if isinstance(dim, int):
        if dim < 0:
            raise InvalidSpecError(f"Shape dimension must be non-negative, got {dim}.")
        return dim
    if isinstance(dim, str):
        text = dim.strip()
        if not text:
            raise InvalidSpecError("Shape dimension string cannot be empty.")
        try:
            tree = ast.parse(text, mode="eval")
        except (SyntaxError, ValueError) as exc:
            raise InvalidSpecError(f"Invalid shape dimension expression {dim!r}.") from exc
        if not _is_allowed_dim_expr(tree.body):
            raise InvalidSpecError(
                f"Unsupported shape dimension expression {dim!r}; use ints, identifiers, +, -, *, //."
            )
        folded = _try_fold_const(tree.body)
        if folded is not None and folded < 0:
            raise InvalidSpecError(
                f"Shape dimension expression {dim!r} evaluates to negative integer {folded}."
            )
        return text
    raise InvalidSpecError(
        f"Shape dimension must be int or str, got {type(dim).__name__}."
    )


def _is_allowed_dim_expr(node: ast.AST) -> bool:
    if isinstance(node, ast.Constant):
        return isinstance(node.value, int) and not isinstance(node.value, bool)
    if isinstance(node, ast.Name):
        return True
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        return _is_allowed_dim_expr(node.operand)
    if isinstance(node, ast.BinOp) and isinstance(
        node.op, (ast.Add, ast.Sub, ast.Mult, ast.FloorDiv)
    ):
        return _is_allowed_dim_expr(node.left) and _is_allowed_dim_expr(node.right)
    return False


def _parse_dim_expr_body(dim: str) -> ast.expr | None:
    text = dim.strip()
    if not text:
        return None
    try:
        tree = ast.parse(text, mode="eval")
    except (SyntaxError, ValueError):
        return None
    if not _is_allowed_dim_expr(tree.body):
        return None
    return tree.body


def extract_dim_expr_names(dim: int | str) -> frozenset[str]:
    """Return all identifier names referenced in a shape dimension expression."""
    if not isinstance(dim, str):
        return frozenset()
    body = _parse_dim_expr_body(dim)
    if body is None:
        return frozenset()
    return frozenset(node.id for node in ast.walk(body) if isinstance(node, ast.Name))


def _eval_dim_node(node: ast.AST, dim_env: Mapping[str, int]) -> int | None:
    if (
        isinstance(node, ast.Constant)
        and isinstance(node.value, int)
        and not isinstance(node.value, bool)
    ):
        return node.value
    if isinstance(node, ast.Name):
        return dim_env.get(node.id)
    if isinstance(node, ast.UnaryOp):
        inner = _eval_dim_node(node.operand, dim_env)
        if inner is None:
            return None
        if isinstance(node.op, ast.UAdd):
            return +inner
        if isinstance(node.op, ast.USub):
            return -inner
    if isinstance(node, ast.BinOp):
        lv = _eval_dim_node(node.left, dim_env)
        rv = _eval_dim_node(node.right, dim_env)
        if lv is None or rv is None:
            return None
        if isinstance(node.op, ast.Add):
            return lv + rv
        if isinstance(node.op, ast.Sub):
            return lv - rv
        if isinstance(node.op, ast.Mult):
            return lv * rv
        if isinstance(node.op, ast.FloorDiv):
            if rv == 0:
                return None
            return lv // rv
    return None


def eval_dim_expr(dim: int | str, dim_env: Mapping[str, int]) -> int | None:
    """Evaluate ``dim`` under ``dim_env``, returning ``None`` if unbound or dividing by zero."""
    if isinstance(dim, bool):
        return None
    if isinstance(dim, int):
        return dim
    if isinstance(dim, str):
        body = _parse_dim_expr_body(dim)
        if body is None:
            return None
        return _eval_dim_node(body, dim_env)
    return None


def _affine_dim_node(
    node: ast.AST, var: str, dim_env: Mapping[str, int]
) -> tuple[int, int] | None:
    """Return ``(a, b)`` representing ``a * var + b``, or ``None`` if non-linear/unsupported."""
    if (
        isinstance(node, ast.Constant)
        and isinstance(node.value, int)
        and not isinstance(node.value, bool)
    ):
        return (0, node.value)
    if isinstance(node, ast.Name):
        if node.id == var:
            return (1, 0)
        val = dim_env.get(node.id)
        if val is None:
            return None
        return (0, val)
    if isinstance(node, ast.UnaryOp):
        inner = _affine_dim_node(node.operand, var, dim_env)
        if inner is None:
            return None
        a, b = inner
        if isinstance(node.op, ast.UAdd):
            return (a, b)
        if isinstance(node.op, ast.USub):
            return (-a, -b)
        return None
    if isinstance(node, ast.BinOp):
        left = _affine_dim_node(node.left, var, dim_env)
        right = _affine_dim_node(node.right, var, dim_env)
        if left is None or right is None:
            return None
        la, lb = left
        ra, rb = right
        if isinstance(node.op, ast.Add):
            return (la + ra, lb + rb)
        if isinstance(node.op, ast.Sub):
            return (la - ra, lb - rb)
        if isinstance(node.op, ast.Mult):
            if la == 0:
                return (lb * ra, lb * rb)
            if ra == 0:
                return (rb * la, rb * lb)
            return None
        if isinstance(node.op, ast.FloorDiv):
            if la == 0 and ra == 0 and rb != 0:
                return (0, lb // rb)
            return None
    return None


def solve_single_unknown_linear_dim(
    dim: str, target_val: int, dim_env: Mapping[str, int]
) -> tuple[str, int] | None:
    """Solve ``dim == target_val`` for a single unbound variable when linear in that variable.

    Returns ``(var, value)`` when ``var`` has a unique non-negative integer solution,
    ``None`` when the expression does not have exactly one unbound variable or is
    non-linear / uses floor division on the unknown, and raises ``ValueError`` when
    the linear equation has no non-negative integer solution.
    """
    body = _parse_dim_expr_body(dim)
    if body is None:
        return None
    unknowns = {
        node.id
        for node in ast.walk(body)
        if isinstance(node, ast.Name) and node.id not in dim_env
    }
    if len(unknowns) != 1:
        return None
    (var,) = unknowns
    affine = _affine_dim_node(body, var, dim_env)
    if affine is None:
        return None
    a, b = affine
    if a == 0:
        return None
    rhs = target_val - b
    if rhs % a == 0 and rhs // a >= 0:
        return (var, rhs // a)
    raise ValueError(
        f"Runtime size {target_val} cannot satisfy integer shape expression {dim!r}."
    )


class Shape:
    """Symbolic shape annotation metadata for use inside ``typing.Annotated``."""

    __slots__ = ("dims",)
    dims: tuple[int | str, ...]

    def __init__(self, *dims: int | str) -> None:
        validated = tuple(_validate_dim(d) for d in dims)
        object.__setattr__(self, "dims", validated)

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError(f"Shape is immutable; cannot set attribute {name!r}.")

    def __delattr__(self, name: str) -> None:
        raise AttributeError(f"Shape is immutable; cannot delete attribute {name!r}.")

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Shape):
            return NotImplemented
        return self.dims == other.dims

    def __hash__(self) -> int:
        return hash(self.dims)

    def __replace__(self, /, **changes: Any) -> Shape:
        unknown = set(changes) - {"dims"}
        if unknown:
            raise TypeError(f"Unexpected keyword argument(s): {', '.join(sorted(unknown))}")
        new_dims = changes.get("dims", self.dims)
        return Shape(*new_dims)

    @property
    def rank(self) -> int:
        return len(self.dims)

    def __repr__(self) -> str:
        inner = ", ".join(repr(d) for d in self.dims)
        return f"Shape({inner})"


def get_runtime_shape(value: Any) -> tuple[int, ...] | None:
    """Extract a concrete non-negative integer shape tuple from an array-like value."""
    raw_shape = getattr(value, "shape", None)
    if (
        raw_shape is not None
        and not callable(raw_shape)
        and isinstance(raw_shape, Sequence)
        and not isinstance(raw_shape, (str, bytes, bytearray))
    ):
        dims: list[int] = []
        for d in raw_shape:
            if isinstance(d, bool):
                return None
            try:
                idx = operator.index(d)
            except TypeError:
                return None
            if idx < 0:
                return None
            dims.append(idx)
        return tuple(dims)
    if isinstance(value, (list, tuple)):
        return _nested_sequence_shape(value, set())
    return None


def _nested_sequence_shape(
    seq: list[Any] | tuple[Any, ...], seen: set[int]
) -> tuple[int, ...] | None:
    obj_id = id(seq)
    if obj_id in seen:
        return None
    seen.add(obj_id)
    try:
        length = len(seq)
        if length == 0:
            return (0,)
        first = seq[0]
        if isinstance(first, (list, tuple)):
            sub = _nested_sequence_shape(first, seen)
            if sub is None:
                return None
            for item in seq[1:]:
                if not isinstance(item, (list, tuple)) or _nested_sequence_shape(item, seen) != sub:
                    return None
            return (length, *sub)
        if any(isinstance(item, (list, tuple)) for item in seq[1:]):
            return None
        return (length,)
    finally:
        seen.remove(obj_id)
