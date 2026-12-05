"""Runtime contract check activation configuration."""

from __future__ import annotations

import os

RUNTIME_CHECK_ENV = "GUARANTEES_RUNTIME_CHECK"
_TRUTHY_VALUES = frozenset({"1", "true", "yes", "on"})


def is_runtime_check_enabled() -> bool:
    """Return True only when debug mode is active and explicitly opted in.

    Always returns False under ``PYTHONOPTIMIZE=1`` (``python -O``) and by
    default when ``GUARANTEES_RUNTIME_CHECK`` is unset or falsy.
    """
    if not __debug__:
        return False
    raw = os.environ.get(RUNTIME_CHECK_ENV, "").strip().lower()
    return raw in _TRUTHY_VALUES
