"""Exception types for the guarantees runtime package."""

from __future__ import annotations

from typing import Any

_MAX_INT_REPR_BITS = 14_000


def safe_repr(value: Any) -> str:
    """Render ``value`` without raising on oversized integers or faulty ``__repr__``."""
    if isinstance(value, int) and not isinstance(value, bool) and value.bit_length() > _MAX_INT_REPR_BITS:
        sign = "-" if value < 0 else ""
        return f"<{sign}int of {value.bit_length()} bits>"
    try:
        return repr(value)
    except Exception:  # noqa: BLE001
        return f"<unreprable {type(value).__name__}>"


def _reconstruct_violation(
    function: str,
    guarantee: str,
    detail: str,
    inputs: dict[str, Any],
    result: Any,
) -> GuaranteeViolationError:
    return GuaranteeViolationError(
        function=function,
        guarantee=guarantee,
        detail=detail,
        inputs=inputs,
        result=result,
    )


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
        redacted_keys: frozenset[str] = frozenset(),
    ) -> None:
        self.function = function
        self.guarantee = guarantee
        self.detail = detail
        if inputs is not None:
            self.inputs: dict[str, Any] = {
                k: ("<redacted>" if k in redacted_keys else v) for k, v in inputs.items()
            }
        else:
            self.inputs = {}
        self.result = "<redacted>" if (redacted_keys and result is not None) else result
        parts = [f"Runtime guarantee violation in {function} (@{guarantee}): {detail}"]
        if self.inputs:
            formatted = ", ".join(f"{k}={safe_repr(v)}" for k, v in self.inputs.items())
            parts.append(f"inputs=({formatted})")
        super().__init__(" ".join(parts))

    def __reduce__(
        self,
    ) -> tuple[Any, tuple[str, str, str, dict[str, Any], Any]]:
        return (
            _reconstruct_violation,
            (self.function, self.guarantee, self.detail, self.inputs, self.result),
        )
