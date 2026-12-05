"""Support ``python -m guarantees.analyzer`` invocation."""

from __future__ import annotations

import sys

from guarantees.analyzer.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
