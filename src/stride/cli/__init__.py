"""Command-line entry point: ``stride <command>``."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from dataclasses import asdict, replace
from pathlib import Path

from stride import __version__
from stride.cli import bench_data, bench_report, bench_run, train
from stride.config import ConfigError, load_config

DEFAULT_CONFIG = Path("config.toml")


def _resolve_config_path(arg: str | None) -> Path | None:
    if arg is not None:
        return Path(arg)
    return DEFAULT_CONFIG if DEFAULT_CONFIG.exists() else None


def _cmd_config(args: argparse.Namespace) -> int:
    path = _resolve_config_path(args.config)
    cfg = load_config(path)
    print(f"# source: {path or 'built-in defaults'}")
    print(json.dumps(asdict(cfg), indent=2, default=str))
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    cfg = load_config(_resolve_config_path(args.config))
    try:
        from stride.run import run
    except ImportError as e:
        print(f"stride: {e}. Install the audio extra: pip install -e '.[audio]'", file=sys.stderr)
        return 2
    if args.save_audio:
        cfg = replace(cfg, log=replace(cfg.log, save_audio=True))
    return run(cfg, args.env, guided=args.guided)


def _add_bench(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    bench = sub.add_parser("bench", help="noise-study data and benchmark tools")
    bsub = bench.add_subparsers(dest="bench_command", required=True)
    for group in (bench_data, bench_run, bench_report):
        group.add_commands(bsub)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="stride", description=__doc__)
    parser.add_argument("--version", action="version", version=f"stride {__version__}")
    parser.add_argument("--config", help="path to config.toml (default: ./config.toml if present)")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("config", help="print the resolved configuration").set_defaults(func=_cmd_config)
    p_run = sub.add_parser("run", help="start the voice timer (tap any key to talk)")
    p_run.add_argument(
        "--env",
        help="tag the conditions for later scoring: quiet, post_rep, wind, crowd, gym, ...",
    )
    p_run.add_argument(
        "--save-audio",
        action="store_true",
        help="also save each utterance as a WAV next to the log (overrides log.save_audio)",
    )
    p_run.add_argument(
        "--guided",
        action="store_true",
        help="scripted live test: prompts 10 commands, then scores them",
    )
    p_run.set_defaults(func=_cmd_run)
    train.add_command(sub)
    _add_bench(sub)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        code: int = args.func(args)
    except ConfigError as e:
        print(f"stride: config error: {e}", file=sys.stderr)
        return 2
    return code
