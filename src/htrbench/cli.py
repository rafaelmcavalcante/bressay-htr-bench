"""Command-line interface for htrbench."""

import argparse
import sys
from collections.abc import Callable
from importlib.metadata import version
from pathlib import Path
from typing import cast

from htrbench.config import ConfigError, load_config

_Handler = Callable[[argparse.Namespace], int]


def main(argv: list[str] | None = None) -> int:
    """Run the CLI and return the process exit code."""
    parser = _build_parser()
    args = parser.parse_args(argv)
    if not hasattr(args, "func"):
        parser.print_help()
        return 0
    handler = cast("_Handler", args.func)
    return handler(args)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="htrbench",
        description="Benchmark harness for handwritten text recognition on BRESSAY.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"htrbench {version('htrbench')}",
    )

    subparsers = parser.add_subparsers(dest="command")

    for name in ("data", "metrics", "benchmark"):
        subparser = subparsers.add_parser(name, help=f"Skeleton for the {name} workflow.")
        subparser.set_defaults(func=_not_implemented)

    config_parser = subparsers.add_parser(
        "config", help="Validate experiment configuration files."
    )
    config_subparsers = config_parser.add_subparsers(dest="config_command")
    check_parser = config_subparsers.add_parser(
        "check", help="Validate a YAML experiment config."
    )
    check_parser.add_argument("path", type=Path, help="Path to the config file.")
    check_parser.set_defaults(func=_check_config)

    return parser


def _not_implemented(args: argparse.Namespace) -> int:
    print(f"htrbench {args.command}: not implemented yet", file=sys.stderr)
    return 1


def _check_config(args: argparse.Namespace) -> int:
    try:
        load_config(args.path)
    except ConfigError as exc:
        print(f"htrbench config check: {exc}", file=sys.stderr)
        return 1
    print(f"htrbench config check: OK ({args.path})")
    return 0
