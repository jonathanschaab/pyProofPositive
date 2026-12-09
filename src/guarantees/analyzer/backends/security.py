"""Information flow control backend facade: re-exports ``@sanitized``, ``@no_leak``, and ``@constant_time``."""

from __future__ import annotations

from guarantees.analyzer.backends.sanitized import check_sanitized
from guarantees.analyzer.backends.taint import (
    TaintFinding,
    analyze_constant_time_taint,
    analyze_no_leak_taint,
    check_constant_time,
    check_no_leak,
)

__all__ = [
    "TaintFinding",
    "analyze_constant_time_taint",
    "analyze_no_leak_taint",
    "check_constant_time",
    "check_no_leak",
    "check_sanitized",
]
