"""Command-line interface for the guarantees static verification analyzer."""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

from guarantees import __version__
from guarantees.analyzer.config import AnalyzerConfig, ConfigError, FailOn, find_config_start_dir
from guarantees.analyzer.engine import VALID_ONLY_GUARANTEES, analyze_paths
from guarantees.analyzer.reporter import format_json, format_text

EXIT_USAGE_ERROR = 3


def _safe_write_stdout(text: str) -> None:
    """Write ``text`` followed by newline, falling back safely on narrow console encodings."""
    try:
        sys.stdout.write(text + "\n")
    except UnicodeEncodeError:
        enc = getattr(sys.stdout, "encoding", None) or "ascii"
        safe = (text + "\n").encode(enc, errors="replace").decode(enc, errors="replace")
        sys.stdout.write(safe)


def _configure_verbose_logging() -> tuple[logging.Logger, int, logging.Handler | None]:
    logger = logging.getLogger("guarantees.analyzer")
    prev_level = logger.level
    logger.setLevel(logging.INFO)
    added_handler: logging.Handler | None = None
    if not logger.handlers:
        added_handler = logging.StreamHandler(sys.stderr)
        added_handler.setFormatter(logging.Formatter("%(levelname)s: %(message)s"))
        logger.addHandler(added_handler)
    return (logger, prev_level, added_handler)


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
        help="Verify only the named function(s) (name, qualname, or canonical name; repeatable).",
    )
    check_p.add_argument(
        "--no-color",
        action="store_true",
        help="Disable ANSI color escapes in text output.",
    )
    check_p.add_argument(
        "--verbose",
        action="store_true",
        help="Include check detail metadata (e.g. SPRT and cost details) and INFO diagnostic logs.",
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

    non_py = [str(p) for p in ns.paths if p.is_file() and p.suffix != ".py"]
    if non_py:
        print(
            f"Error: explicit file path(s) must end with '.py': {', '.join(non_py)}",
            file=sys.stderr,
        )
        return EXIT_USAGE_ERROR

    missing_stubs = [str(p) for p in ns.stubs if not p.exists()]
    if missing_stubs:
        print(f"Error: --stubs path(s) not found: {', '.join(missing_stubs)}", file=sys.stderr)
        return EXIT_USAGE_ERROR

    unknown_only = sorted({name for name in ns.only if name not in VALID_ONLY_GUARANTEES})
    if unknown_only:
        valid_str = ", ".join(sorted(VALID_ONLY_GUARANTEES))
        print(
            f"Error: unknown guarantee name(s) in --only: {', '.join(unknown_only)}. "
            f"Valid names: {valid_str}.",
            file=sys.stderr,
        )
        return EXIT_USAGE_ERROR

    if ns.timeout_ms is not None and ns.timeout_ms <= 0:
        print("Error: --timeout-ms must be positive.", file=sys.stderr)
        return EXIT_USAGE_ERROR

    if ns.bmc_depth is not None and ns.bmc_depth < 0:
        print("Error: --bmc-depth must be non-negative.", file=sys.stderr)
        return EXIT_USAGE_ERROR

    start_dir = find_config_start_dir(ns.paths)
    try:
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
    except ConfigError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return EXIT_USAGE_ERROR

    log_state: tuple[logging.Logger, int, logging.Handler | None] | None = None
    if ns.verbose:
        log_state = _configure_verbose_logging()
    try:
        report = analyze_paths(ns.paths, config=cfg)
    finally:
        if log_state is not None:
            logger, prev_level, added = log_state
            logger.setLevel(prev_level)
            if added is not None:
                logger.removeHandler(added)

    if ns.format == "json":
        _safe_write_stdout(format_json(report))
    else:
        _safe_write_stdout(
            format_text(
                report,
                color=False if ns.no_color else None,
                verbose=ns.verbose,
                stream=sys.stdout,
            )
        )

    return report.exit_code(cfg.fail_on)
