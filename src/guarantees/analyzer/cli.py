"""Command-line interface for the guarantees static verification analyzer."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from guarantees import __version__
from guarantees.analyzer.config import AnalyzerConfig, FailOn
from guarantees.analyzer.engine import analyze_paths
from guarantees.analyzer.reporter import format_json, format_text

EXIT_USAGE_ERROR = 3


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="guarantees",
        description="Static formal guarantee verifier for Python functions.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command")

    check_p = sub.add_parser(
        "check",
        help="Analyze Python source files or directories and report tri-state outcomes.",
    )
    check_p.add_argument(
        "paths",
        nargs="+",
        type=Path,
        help="Python files or directories to verify.",
    )
    check_p.add_argument(
        "--format",
        choices=("text", "json"),
        default="text",
        help="Output format (default: text).",
    )
    check_p.add_argument(
        "--stubs",
        action="append",
        default=[],
        type=Path,
        help="Additional directory or .guarantees.pyi file (highest precedence; repeatable).",
    )
    check_p.add_argument(
        "--timeout-ms",
        type=int,
        default=None,
        help="Per-check Z3 solver timeout in milliseconds (default: 5000).",
    )
    check_p.add_argument(
        "--bmc-depth",
        type=int,
        default=None,
        help="Bounded loop unrolling depth for reachable counterexample checks (default: 16).",
    )
    check_p.add_argument(
        "--fail-on",
        choices=("inconclusive", "refuted"),
        default=None,
        help="Failure threshold for non-zero exit code (default: inconclusive).",
    )
    check_p.add_argument(
        "--allow-exec",
        action="store_true",
        help="Permit direct Python execution as a fallback for SPRT @percentile_complexity sampling.",
    )
    check_p.add_argument(
        "--only",
        action="append",
        default=[],
        help="Verify only the named guarantee(s) (repeatable, e.g. --only pure).",
    )
    check_p.add_argument(
        "--function",
        action="append",
        default=[],
        help="Verify only the named function(s) (repeatable).",
    )
    check_p.add_argument(
        "--no-color",
        action="store_true",
        help="Disable ANSI color escapes in text output.",
    )
    check_p.add_argument(
        "--verbose",
        action="store_true",
        help="Include solver timing, SPRT metadata, and cost details in text output.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    try:
        ns = parser.parse_args(argv)
    except SystemExit as exc:
        code = exc.code if isinstance(exc.code, int) else EXIT_USAGE_ERROR
        return 0 if code == 0 else EXIT_USAGE_ERROR

    if ns.command != "check":
        parser.print_help(sys.stderr)
        return EXIT_USAGE_ERROR

    missing = [str(p) for p in ns.paths if not p.exists()]
    if missing:
        print(f"Error: path(s) not found: {', '.join(missing)}", file=sys.stderr)
        return EXIT_USAGE_ERROR

    if ns.timeout_ms is not None and ns.timeout_ms <= 0:
        print("Error: --timeout-ms must be positive.", file=sys.stderr)
        return EXIT_USAGE_ERROR

    if ns.bmc_depth is not None and ns.bmc_depth < 0:
        print("Error: --bmc-depth must be non-negative.", file=sys.stderr)
        return EXIT_USAGE_ERROR

    start_dir = ns.paths[0].parent if ns.paths[0].is_file() else ns.paths[0]
    cfg = AnalyzerConfig.from_project(
        start_dir,
        stub_paths=tuple(p.resolve() for p in ns.stubs),
        timeout_ms=ns.timeout_ms,
        bmc_depth=ns.bmc_depth,
        fail_on=FailOn(ns.fail_on) if ns.fail_on is not None else None,
        allow_exec=bool(ns.allow_exec),
        only_guarantees=frozenset(ns.only),
        only_functions=frozenset(ns.function),
    )

    report = analyze_paths(ns.paths, config=cfg)
    if ns.format == "json":
        print(format_json(report))
    else:
        print(format_text(report, color=False if ns.no_color else None, verbose=ns.verbose))

    return report.exit_code(cfg.fail_on.value)
