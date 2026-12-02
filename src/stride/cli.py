"""Command-line entry point: ``stride <command>``."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path

from stride import __version__
from stride.config import ConfigError, load_config

DEFAULT_CONFIG = Path("config.toml")
PHRASES = Path("bench/phrases.toml")
RECORDINGS = Path("bench/data/recordings")
CLIP_MANIFEST = Path("bench/data/manifests/clips.jsonl")
SPLITS = Path("bench/splits.toml")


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
    return run(cfg, args.env)


def _cmd_bench_import(args: argparse.Namespace) -> int:
    from stride.bench.clips import audit, import_clips, write_manifest
    from stride.bench.phrases import load_phrases

    root = Path(args.recordings)
    if not root.is_dir():
        print(f"stride: no recordings folder at {root}", file=sys.stderr)
        return 2
    version, phrases = load_phrases(Path(args.phrases))
    records, errors = import_clips(root, phrases, version)
    for e in errors:
        print(f"rejected: {e}", file=sys.stderr)
    write_manifest(records, Path(args.out))
    print(audit(records))
    print(f"\nwrote {len(records)} clips to {args.out}; rejected {len(errors)}")
    return 1 if errors and args.strict else 0


def _cmd_bench_audit(args: argparse.Namespace) -> int:
    from stride.bench.clips import audit, read_manifest

    print(audit(read_manifest(Path(args.manifest))))
    return 0


def _cmd_bench_splits(args: argparse.Namespace) -> int:
    from stride.bench.clips import read_manifest
    from stride.bench.splits import load_rules, summary

    print(summary(load_rules(Path(args.splits)), read_manifest(Path(args.manifest))))
    return 0


def _add_bench(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    bench = sub.add_parser("bench", help="noise-study data and benchmark tools")
    bsub = bench.add_subparsers(dest="bench_command", required=True)
    p_imp = bsub.add_parser("import", help="validate recorded clips and write the clip manifest")
    p_imp.add_argument("--recordings", default=str(RECORDINGS), help=f"default: {RECORDINGS}")
    p_imp.add_argument("--phrases", default=str(PHRASES), help=f"default: {PHRASES}")
    p_imp.add_argument("--out", default=str(CLIP_MANIFEST), help=f"default: {CLIP_MANIFEST}")
    p_imp.add_argument("--strict", action="store_true", help="exit 1 if any file was rejected")
    p_imp.set_defaults(func=_cmd_bench_import)
    p_aud = bsub.add_parser("audit", help="per-speaker levels and flagged clips")
    p_aud.add_argument("--manifest", default=str(CLIP_MANIFEST), help=f"default: {CLIP_MANIFEST}")
    p_aud.set_defaults(func=_cmd_bench_audit)
    p_spl = bsub.add_parser("splits", help="show the frozen train / dev / test assignment")
    p_spl.add_argument("--manifest", default=str(CLIP_MANIFEST), help=f"default: {CLIP_MANIFEST}")
    p_spl.add_argument("--splits", default=str(SPLITS), help=f"default: {SPLITS}")
    p_spl.set_defaults(func=_cmd_bench_splits)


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
    p_run.set_defaults(func=_cmd_run)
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


if __name__ == "__main__":
    raise SystemExit(main())
