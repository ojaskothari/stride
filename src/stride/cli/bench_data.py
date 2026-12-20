"""``stride bench`` commands that prepare data: clips, noise, splits, mixes, the training bundle."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from stride.cli.paths import (
    CLIP_MANIFEST,
    GRID,
    LABEL_FIXES,
    NOISE_MANIFEST,
    NOISE_ROOT,
    NOISE_SOURCES,
    PHRASES,
    RECORDINGS,
    SPLITS,
)


def _cmd_bench_import(args: argparse.Namespace) -> int:
    from stride.bench.clips import (
        ClipError,
        apply_fixes,
        audit,
        import_clips,
        load_fixes,
        write_manifest,
    )
    from stride.bench.phrases import load_phrases

    root = Path(args.recordings)
    if not root.is_dir():
        print(f"stride: no recordings folder at {root}", file=sys.stderr)
        return 2
    version, phrases = load_phrases(Path(args.phrases))
    records, errors = import_clips(root, phrases, version)
    for e in errors:
        print(f"rejected: {e}", file=sys.stderr)
    fixes_path = Path(args.fixes)
    if fixes_path.exists():
        try:
            records, notes = apply_fixes(records, load_fixes(fixes_path))
        except ClipError as e:
            print(f"stride: {e}", file=sys.stderr)
            return 2
        print(f"label fixes ({fixes_path}):")
        for n in notes:
            print(f"  {n}")
        print()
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


def _cmd_noise_fetch(args: argparse.Namespace) -> int:
    from stride.bench.noise import fetch, load_sources

    sources, _ = load_sources(Path(args.sources))
    root = Path(args.root) / "src"
    todo = [s for s in sources if s.kind != "local" and (not args.only or s.name in args.only)]
    for src in todo:
        if not args.force and (root / src.name).exists() and any((root / src.name).rglob("*")):
            print(f"{src.name}: already fetched (--force to redo)")
            continue
        print(f"{src.name}: fetching {src.url}", flush=True)
        checksum, n = fetch(src, root)
        print(f"{src.name}: {n} files, {checksum}")
        if not src.checksum:
            print(f'{src.name}: not pinned; add to {args.sources}: checksum = "{checksum}"')
    return 0


def _cmd_noise_build(args: argparse.Namespace) -> int:
    from stride.bench.noise import build, load_sources, write_manifest

    sources, picks = load_sources(Path(args.sources))
    records, skipped = build(Path(args.root), sources, picks)
    for s in skipped:
        print(f"skipped: {s}", file=sys.stderr)
    write_manifest(records, Path(args.out))
    cats: dict[str, list[float]] = {}
    for r in records:
        cats.setdefault(r.category, []).append(r.seconds)
    for cat, secs in sorted(cats.items()):
        groups = len({r.group for r in records if r.category == cat})
        print(f"{cat:12} {len(secs):4d} files {groups:4d} recordings {sum(secs) / 60:7.1f} min")
    print(f"wrote {len(records)} noise files to {args.out}")
    return 0


def _cmd_bench_grid(args: argparse.Namespace) -> int:
    from stride.bench.clips import read_manifest
    from stride.bench.noise import read_manifest as read_noise
    from stride.bench.specs import grid_summary, make_grid, write_grid
    from stride.bench.splits import load_rules

    rows = make_grid(
        read_manifest(Path(args.manifest)),
        read_noise(Path(args.noise)),
        load_rules(Path(args.splits)),
    )
    write_grid(rows, Path(args.out))
    print(grid_summary(rows))
    print(f"wrote {args.out}")
    return 0


def _cmd_bench_listen(args: argparse.Namespace) -> int:
    import random

    from stride.bench.clips import read_manifest
    from stride.bench.noise import read_manifest as read_noise
    from stride.bench.noise import write_wav16
    from stride.bench.specs import read_grid, render_row

    rows = [r for r in read_grid(Path(args.grid)) if not args.task or r.task == args.task]
    clips = {c.id: c for c in read_manifest(Path(args.manifest))}
    noises = {n.id: n for n in read_noise(Path(args.noise))}
    out = Path(args.out)
    for row in random.Random(args.seed).sample(rows, min(args.n, len(rows))):
        mix = render_row(row, clips, noises, Path(args.recordings), Path(args.noise_root))
        name = row.spec.id.replace("@", "_") + f"__{row.task}.wav"
        write_wav16(out / name, mix.audio)
        note = f"speech {mix.speech_start:.2f}-{mix.speech_end:.2f} s"
        if mix.guard_gain < 1:
            note += f", guard {mix.guard_db:.1f} dB"
        print(f"{name}  ({note})")
    print(f"wrote {min(args.n, len(rows))} mixes to {out}")
    return 0


def _cmd_bench_bundle(args: argparse.Namespace) -> int:
    """Train + dev audio for training elsewhere (Colab). Test audio never leaves this machine."""
    import hashlib
    import tarfile

    from stride.bench.clips import read_manifest
    from stride.bench.noise import read_manifest as read_noise
    from stride.bench.splits import Split, load_rules
    from stride.train.data import split_clips, split_noise

    rules = load_rules(Path(args.splits))
    clips, noises = read_manifest(Path(args.manifest)), read_noise(Path(args.noise))
    keep = (Split.TRAIN, Split.DEV)
    files: list[tuple[Path, str]] = []
    for sp in keep:
        files += [
            (Path(args.recordings) / c.path, f"bench/data/recordings/{c.path}")
            for c in split_clips(clips, rules, sp)
        ]
        files += [
            (Path(args.noise_root) / n.path, f"bench/data/noise/{n.path}")
            for n in split_noise(noises, rules, sp)
        ]
    test = {f"bench/data/recordings/{c.path}" for c in split_clips(clips, rules, Split.TEST)}
    test |= {f"bench/data/noise/{n.path}" for n in split_noise(noises, rules, Split.TEST)}
    if leaked := test & {name for _, name in files}:
        print(f"stride: refusing to bundle test audio: {sorted(leaked)[:3]}", file=sys.stderr)
        return 2
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(out, "w:gz") as tar:
        for src, name in files:
            tar.add(src, arcname=name)
    digest = hashlib.sha256(out.read_bytes()).hexdigest()[:12]
    mb = out.stat().st_size / 1e6
    print(f"{len(files)} files (train + dev only), {mb:.0f} MB -> {out} (sha256 {digest})")
    return 0


def add_commands(bsub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    p_imp = bsub.add_parser("import", help="validate recorded clips and write the clip manifest")
    p_imp.add_argument("--recordings", default=str(RECORDINGS), help=f"default: {RECORDINGS}")
    p_imp.add_argument("--phrases", default=str(PHRASES), help=f"default: {PHRASES}")
    p_imp.add_argument("--out", default=str(CLIP_MANIFEST), help=f"default: {CLIP_MANIFEST}")
    p_imp.add_argument("--fixes", default=str(LABEL_FIXES), help=f"default: {LABEL_FIXES}")
    p_imp.add_argument("--strict", action="store_true", help="exit 1 if any file was rejected")
    p_imp.set_defaults(func=_cmd_bench_import)

    p_aud = bsub.add_parser("audit", help="per-speaker levels and flagged clips")
    p_aud.add_argument("--manifest", default=str(CLIP_MANIFEST), help=f"default: {CLIP_MANIFEST}")
    p_aud.set_defaults(func=_cmd_bench_audit)

    p_spl = bsub.add_parser("splits", help="show the frozen train / dev / test assignment")
    p_spl.add_argument("--manifest", default=str(CLIP_MANIFEST), help=f"default: {CLIP_MANIFEST}")
    p_spl.add_argument("--splits", default=str(SPLITS), help=f"default: {SPLITS}")
    p_spl.set_defaults(func=_cmd_bench_splits)

    p_grid = bsub.add_parser("grid", help="build the mix grid (which noise / SNR per clip)")
    p_grid.add_argument("--manifest", default=str(CLIP_MANIFEST), help=f"default: {CLIP_MANIFEST}")
    p_grid.add_argument("--noise", default=str(NOISE_MANIFEST), help=f"default: {NOISE_MANIFEST}")
    p_grid.add_argument("--splits", default=str(SPLITS), help=f"default: {SPLITS}")
    p_grid.add_argument("--out", default=str(GRID), help=f"default: {GRID}")
    p_grid.set_defaults(func=_cmd_bench_grid)

    p_lis = bsub.add_parser("listen", help="write a random sample of mixes as WAVs to listen to")
    p_lis.add_argument("-n", type=int, default=12, help="how many (default 12)")
    p_lis.add_argument("--task", choices=["asr", "endpoint", "noise"], help="only this kind of mix")
    p_lis.add_argument("--seed", type=int, default=0)
    p_lis.add_argument("--out", default="bench/data/listen", help="default: bench/data/listen")
    p_lis.add_argument("--grid", default=str(GRID), help=f"default: {GRID}")
    p_lis.add_argument("--manifest", default=str(CLIP_MANIFEST), help=f"default: {CLIP_MANIFEST}")
    p_lis.add_argument("--noise", default=str(NOISE_MANIFEST), help=f"default: {NOISE_MANIFEST}")
    p_lis.add_argument("--recordings", default=str(RECORDINGS), help=f"default: {RECORDINGS}")
    p_lis.add_argument("--noise-root", default=str(NOISE_ROOT), help=f"default: {NOISE_ROOT}")
    p_lis.set_defaults(func=_cmd_bench_listen)

    p_bun = bsub.add_parser("bundle", help="train + dev audio for training on Colab (no test)")
    p_bun.add_argument("--out", default="bench/data/train-bundle.tar.gz")
    p_bun.add_argument("--splits", default="bench/splits.toml")
    p_bun.add_argument("--manifest", default=str(CLIP_MANIFEST))
    p_bun.add_argument("--noise", default=str(NOISE_MANIFEST))
    p_bun.add_argument("--recordings", default=str(RECORDINGS))
    p_bun.add_argument("--noise-root", default=str(NOISE_ROOT))
    p_bun.set_defaults(func=_cmd_bench_bundle)

    noise = bsub.add_parser("noise", help="public noise set: fetch and build")
    nsub = noise.add_subparsers(dest="noise_command", required=True)
    for name, func, text in (
        ("fetch", _cmd_noise_fetch, "download and extract the noise sources"),
        ("build", _cmd_noise_build, "convert picked noise to 16 kHz and write the manifest"),
    ):
        p = nsub.add_parser(name, help=text)
        p.add_argument("--sources", default=str(NOISE_SOURCES), help=f"default: {NOISE_SOURCES}")
        p.add_argument("--root", default=str(NOISE_ROOT), help=f"default: {NOISE_ROOT}")
        p.set_defaults(func=func)
        if name == "fetch":
            p.add_argument("--only", nargs="*", help="source names to fetch")
            p.add_argument("--force", action="store_true", help="fetch again even if present")
        else:
            p.add_argument("--out", default=str(NOISE_MANIFEST), help=f"default: {NOISE_MANIFEST}")
