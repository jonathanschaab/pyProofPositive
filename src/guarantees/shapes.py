"""Symbolic tensor/array shape descriptors without third-party dependencies."""

from __future__ import annotations

import ast
from dataclasses import dataclass
from typing import Any

from guarantees.exceptions import InvalidSpecError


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
        except SyntaxError as exc:
            raise InvalidSpecError(f"Invalid shape dimension expression {dim!r}.") from exc
        if not _is_allowed_dim_expr(tree.body):
            raise InvalidSpecError(
                f"Unsupported shape dimension expression {dim!r}; use ints, identifiers, +, -, *, //."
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


@dataclass(frozen=True)
class Shape:
    """Symbolic shape annotation metadata for use inside ``typing.Annotated``."""

    dims: tuple[int | str, ...]

    def __init__(self, *dims: int | str) -> None:
        validated = tuple(_validate_dim(d) for d in dims)
        object.__setattr__(self, "dims", validated)

    @property
    def rank(self) -> int:
        return len(self.dims)

    def __repr__(self) -> str:
        inner = ", ".join(repr(d) for d in self.dims)
        return f"Shape({inner})"


def get_runtime_shape(value: Any) -> tuple[int, ...] | None:
    """Extract a concrete integer shape tuple from an array-like value if possible."""
    raw_shape = getattr(value, "shape", None)
    if raw_shape is not None and not callable(raw_shape):
        try:
            return tuple(int(d) for d in raw_shape)
        except (TypeError, ValueError):
            return None
    if isinstance(value, (list, tuple)):
        return _nested_sequence_shape(value)
    return None


def _nested_sequence_shape(seq: list[Any] | tuple[Any, ...]) -> tuple[int, ...] | None:
    length = len(seq)
    if length == 0:
        return (0,)
    first = seq[0]
    if isinstance(first, (list, tuple)):
        sub = _nested_sequence_shape(first)
        if sub is None:
            return None
        for item in seq[1:]:
            if not isinstance(item, (list, tuple)) or _nested_sequence_shape(item) != sub:
                return None
        return (length, *sub)
    if any(isinstance(item, (list, tuple)) for item in seq[1:]):
        return None
    return (length,)
