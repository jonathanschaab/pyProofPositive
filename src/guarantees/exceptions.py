"""Exception types for the guarantees runtime package."""

from __future__ import annotations

from typing import Any


class GuaranteeError(Exception):
    """Base exception for guarantee specification and runtime check errors."""


class InvalidSpecError(GuaranteeError, ValueError):
    """Raised eagerly when a guarantee decorator receives invalid arguments."""


class GuaranteeViolationError(GuaranteeError, AssertionError):
    """Raised when an opt-in runtime contract check fails."""

    def __init__(
        self,
        *,
        function: str,
        guarantee: str,
        detail: str,
        inputs: dict[str, Any] | None = None,
        result: Any = None,
    ) -> None:
        self.function = function
        self.guarantee = guarantee
        self.detail = detail
        self.inputs = dict(inputs) if inputs is not None else {}
        self.result = result
        parts = [f"Runtime guarantee violation in {function} (@{guarantee}): {detail}"]
        if self.inputs:
            formatted = ", ".join(f"{k}={v!r}" for k, v in self.inputs.items())
            parts.append(f"inputs=({formatted})")
        super().__init__(" ".join(parts))
