"""Runtime contract check activation configuration."""

from __future__ import annotations

import logging
import os

_LOG = logging.getLogger(__name__)

RUNTIME_CHECK_ENV = "GUARANTEES_RUNTIME_CHECK"
_TRUTHY_VALUES = frozenset({"1", "true", "yes", "on"})
_FALSY_VALUES = frozenset({"", "0", "false", "no", "off"})


def is_runtime_check_enabled() -> bool:
    """Return True only when debug mode is active and explicitly opted in.

    Always returns False under ``PYTHONOPTIMIZE=1`` (``python -O``) and by
    default when ``GUARANTEES_RUNTIME_CHECK`` is unset. Recognized truthy
    literals (case-insensitive) are ``"1"``, ``"true"``, ``"yes"``, and ``"on"``;
    any other value leaves runtime checks disabled.
    """
    if not __debug__:
        return False
    raw = os.environ.get(RUNTIME_CHECK_ENV, "").strip().lower()
    if raw in _TRUTHY_VALUES:
        return True
    if raw not in _FALSY_VALUES:
        _LOG.debug(
            "Unrecognized %s value %r; treating runtime checks as disabled.",
            RUNTIME_CHECK_ENV,
            raw,
        )
    return False
