"""``stride bench`` commands that run models: mixes, endpointing, general and natural speech."""

from __future__ import annotations

import argparse
import json
import sys
from functools import partial
from pathlib import Path
from typing import Any

from stride.cli.paths import (
    CLIP_MANIFEST,
    GRID,
    NOISE_MANIFEST,
    NOISE_ROOT,
    RECORDINGS,
    REPORTS,
    RESULTS,
)


def _cmd_bench_run(args: argparse.Namespace) -> int:
    from stride.bench.run import RunConfig, run, select
    from stride.bench.specs import read_grid

    rows = select(read_grid(Path(args.grid)), args.split, args.task, args.sample)
    if not rows:
        print("stride: no mixes match", file=sys.stderr)
        return 2

    def progress(i: int, n: int, elapsed: float) -> None:
        if i == n or i % 25 == 0:
            eta = elapsed / i * (n - i)
            print(
                f"\r  {i}/{n} mixes · {elapsed / 60:.0f} min · ~{eta / 60:.0f} min left   ", end=""
            )

    for stt in args.stt:
        for enh in args.enhance:
            cfg = RunConfig(stt, enh, prompt=not args.no_prompt, allow_blank=args.allow_blank)
            print(
                f"{cfg.key}: {len(rows)} mixes ({args.split or 'all'}, {args.task or 'all tasks'})"
            )
            path = run(
                cfg,
                rows,
                Path(args.out),
                clips=Path(args.manifest),
                noise=Path(args.noise),
                recordings=Path(args.recordings),
                noise_root=Path(args.noise_root),
                workers=args.workers,
                threads=args.threads,
                progress=progress,
            )
            print(f"\n  -> {path}")
    return 0


def _cmd_bench_endpoint(args: argparse.Namespace) -> int:
    from stride.bench.clips import read_manifest
    from stride.bench.endpoint import run_endpoints, score_endpoints, summary
    from stride.bench.noise import read_manifest as read_noise
    from stride.bench.run import row_key, select
    from stride.bench.specs import read_grid, render_row
    from stride.intent.fuzzy import FuzzyParser
    from stride.intent.known import KNOWN_PHRASES

    rows = select(read_grid(Path(args.grid)), args.split, "endpoint", args.sample)
    if not rows:
        print("stride: no endpointing mixes match", file=sys.stderr)
        return 2
    clips = {c.id: c for c in read_manifest(Path(args.manifest))}
    from stride.bench.endpoint import METHODS

    methods = tuple(args.methods or METHODS)
    if bad := set(methods) - set(METHODS):
        print(f"stride: unknown methods {sorted(bad)}; choose from {METHODS}", file=sys.stderr)
        return 2
    every = methods == METHODS[: len(methods)] and len(methods) >= 4
    path = Path(args.out) / (
        f"{args.stt}.jsonl" if every else f"{args.stt}__{'+'.join(methods)}.jsonl"
    )
    if not args.report_only:
        from stride.stt.whisper import WhisperTranscriber

        noises = {n.id: n for n in read_noise(Path(args.noise))}
        rec, root = Path(args.recordings), Path(args.noise_root)
        stt = WhisperTranscriber(args.stt, "int8", True, 5, cpu_threads=args.threads)

        def progress(i: int, n: int) -> None:
            if i == n or i % 10 == 0:
                print(f"\r  {i}/{n} mixes   ", end="")

        print(f"endpointing, {args.stt}: {len(rows)} mixes ({args.split})")
        run_endpoints(
            rows,
            path,
            lambda r: render_row(r, clips, noises, rec, root),
            lambda a: stt.transcribe(a).text,
            args.stt_latency,
            progress,
            methods,
        )
        print(f"\n  -> {path}")
    meta = {row_key(r): (r.spec.clip_id, r.spec.snr_db, r.category) for r in rows}
    understand = FuzzyParser(KNOWN_PHRASES, args.fuzzy).parse if args.fuzzy else None
    files = sorted(Path(args.out).glob(f"{args.stt}*.jsonl"))
    items = score_endpoints(files, meta, clips, *([understand] if understand else []))
    n = len({s.mix for s in items})
    head = [
        f"# Endpointing: {args.split} split, {args.stt}",
        "",
        f"{n} mixes ({len({s.clip_id for s in items})} clips); noise runs on 1.5 s after speech.",
        f"Response = true end of speech -> transcript ready, with one transcription = "
        f"{args.stt_latency:g} s (measured). Command accuracy uses the shipped parser"
        + (f" (rules + fuzzy {args.fuzzy:g})." if args.fuzzy else " (rules only)."),
        "Cut off = the recognizer got audio ending before the true end of speech. Held open = "
        "noise kept it listening past the end of the mix.",
        "",
        "",
    ]
    text = "\n".join(head) + summary(items) + "\n"
    out = Path(args.report or REPORTS / f"{args.split}_endpointing.md")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    print(text)
    print(f"wrote {out}")
    return 0


def _text_of(stt: Any, audio: Any) -> str:
    return str(stt.transcribe(audio).text)


def _cmd_bench_general(args: argparse.Namespace) -> int:
    from stride.bench.general import build, general_wer, read_manifest, transcribe_all

    if args.stt:
        from stride.stt.whisper import WhisperTranscriber

        utts = read_manifest(Path(args.manifest))
        for name in args.stt:
            out = Path(args.results) / f"{name}.jsonl"
            # No vocabulary prompt: this measures the weights on ordinary speech.
            stt = WhisperTranscriber(name, "int8", False, 5, cpu_threads=args.threads)
            transcribe_all(utts, Path(args.root), out, partial(_text_of, stt))
            e = general_wer(utts, out)
            print(f"{name:24s} WER {100 * e.value:.1f}% ({100 * e.low:.1f} to {100 * e.high:.1f})")
        return 0
    from stride.bench.general import SOURCES

    exclude: frozenset[str] = frozenset()
    check = Path("bench/data/manifests/general.jsonl")
    if args.source == "dev-clean" and check.exists():  # never train on a forgetting-check sentence
        exclude = frozenset(u.text for u in read_manifest(check))
    kept = build(
        Path(args.root), Path(args.manifest), args.n, source=SOURCES[args.source], exclude=exclude
    )
    minutes = sum(u.seconds for u in kept) / 60
    print(f"kept {len(kept)} utterances ({minutes:.1f} min) -> {args.manifest}")
    return 0


def _score_natural(args: argparse.Namespace) -> int:
    from stride.bench.natural import load_16k, read_manifest, score
    from stride.bench.phrases import PhraseGroup, load_phrases
    from stride.enhance import load_enhancer
    from stride.intent import parse
    from stride.intent.fuzzy import FuzzyParser
    from stride.stt.whisper import WhisperTranscriber

    clips = read_manifest(Path(args.manifest))
    root = Path(args.root)
    enhancer = load_enhancer(args.enhance)
    stt = WhisperTranscriber(args.stt, "int8", True, 5, cpu_threads=4, allow_blank=args.allow_blank)
    texts = {c.id: stt.transcribe(enhancer.enhance(load_16k(c, root))).text for c in clips}
    parser = parse
    if args.fuzzy:
        _, phrases = load_phrases(Path("bench/phrases.toml"))
        known = [(p.text, p.label) for p in phrases if p.group is PhraseGroup.CORE and p.text]
        parser = FuzzyParser(known, cutoff=args.fuzzy).parse
    s, rows = score(clips, texts, parser)
    key = f"{args.stt}__{args.enhance}" + ("__blank" if args.allow_blank else "")
    key += f"__fuzzy{args.fuzzy}" if args.fuzzy else ""
    out = Path(args.results) / f"{key}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    for r in rows:
        print(f"  {'ok ' if r['correct'] else 'ERR'} {r['said']!r:56} heard {r['heard']!r}")
    print(f"{key}: {s.correct}/{s.n} commands right, WER {100 * s.wer:.1f}% (n={s.n}: no CI)")
    return 0


def _cmd_bench_natural(args: argparse.Namespace) -> int:
    """Measure the natural post-rep clips and write their manifest (always test; see the labels)."""
    from stride.bench.natural import NaturalError, build, write_manifest

    if args.stt:
        return _score_natural(args)
    try:
        clips = build(Path(args.labels), Path(args.root))
    except NaturalError as e:
        print(f"stride: {e}", file=sys.stderr)
        return 2
    write_manifest(clips, Path(args.manifest))
    seconds = sum(c.seconds for c in clips)
    print(f"{len(clips)} natural post-rep clips ({seconds:.0f} s) -> {args.manifest}")
    return 0


def add_commands(bsub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    p_run = bsub.add_parser("run", help="transcribe mixes with each model x enhancer (resumable)")
    p_run.add_argument("--stt", nargs="+", default=["base.en"], help="faster-whisper models")
    p_run.add_argument(
        "--enhance", nargs="+", default=["none"], help="none / rnnoise / deepfilternet"
    )
    p_run.add_argument("--no-prompt", action="store_true", help="no vocabulary prompt (baseline)")
    p_run.add_argument(
        "--allow-blank",
        action="store_true",
        help="let Whisper write nothing (for models fine-tuned on noise-only clips)",
    )
    p_run.add_argument("--split", choices=["train", "dev", "test"], default="dev")
    p_run.add_argument("--task", choices=["asr", "endpoint", "noise"], default="asr")
    p_run.add_argument("--sample", type=float, default=1.0, help="fraction of clips (stable)")
    p_run.add_argument("--workers", type=int, default=4)
    p_run.add_argument("--threads", type=int, default=2, help="CPU threads per worker")
    p_run.add_argument("--out", default=str(RESULTS), help=f"default: {RESULTS}")
    p_run.add_argument("--grid", default=str(GRID), help=f"default: {GRID}")
    p_run.add_argument("--manifest", default=str(CLIP_MANIFEST), help=f"default: {CLIP_MANIFEST}")
    p_run.add_argument("--noise", default=str(NOISE_MANIFEST), help=f"default: {NOISE_MANIFEST}")
    p_run.add_argument("--recordings", default=str(RECORDINGS), help=f"default: {RECORDINGS}")
    p_run.add_argument("--noise-root", default=str(NOISE_ROOT), help=f"default: {NOISE_ROOT}")
    p_run.set_defaults(func=_cmd_bench_run)

    p_ep = bsub.add_parser("endpoint", help="compare endpointing strategies on endpointing mixes")
    p_ep.add_argument("--split", default="dev")
    p_ep.add_argument("--stt", default="base.en")
    p_ep.add_argument(
        "--stt-latency",
        type=float,
        default=0.55,
        help="seconds one transcription takes on the target laptop (default: 0.55, base.en)",
    )
    p_ep.add_argument("--fuzzy", type=float, default=0.7, help="fuzzy cutoff (0 = rules only)")
    p_ep.add_argument("--sample", type=float, default=1.0, help="fraction of clips to use")
    p_ep.add_argument("--methods", nargs="+", help="run only these (results merge on report)")
    p_ep.add_argument("--threads", type=int, default=2)
    p_ep.add_argument("--report-only", action="store_true", help="score saved results only")
    p_ep.add_argument("--out", default=str(RESULTS / "endpoint"))
    p_ep.add_argument("--report", default=None, help="markdown path (default: bench/reports/)")
    p_ep.add_argument("--grid", default=str(GRID))
    p_ep.add_argument("--manifest", default=str(CLIP_MANIFEST))
    p_ep.add_argument("--noise", default=str(NOISE_MANIFEST))
    p_ep.add_argument("--recordings", default=str(RECORDINGS))
    p_ep.add_argument("--noise-root", default=str(NOISE_ROOT))
    p_ep.set_defaults(func=_cmd_bench_endpoint)

    p_gen = bsub.add_parser("general", help="general speech for the forgetting check (fine-tuning)")
    p_gen.add_argument("--root", default="bench/data/general")
    p_gen.add_argument("--manifest", default="bench/data/manifests/general.jsonl")
    p_gen.add_argument("-n", type=int, default=200, help="utterances to keep")
    p_gen.add_argument(
        "--source",
        choices=["test-clean", "dev-clean"],
        default="test-clean",
        help="test-clean: the forgetting check; dev-clean: replay speech for training",
    )
    p_gen.add_argument("--stt", nargs="+", help="score these models instead (WER, no prompt)")
    p_gen.add_argument("--results", default=str(RESULTS / "general"))
    p_gen.add_argument("--threads", type=int, default=2)
    p_gen.set_defaults(func=_cmd_bench_general)

    p_nat = bsub.add_parser("natural", help="natural post-rep clips (always test) -> manifest")
    p_nat.add_argument("--labels", default="bench/natural_labels.toml")
    p_nat.add_argument("--root", default="bench/data/natural")
    p_nat.add_argument("--manifest", default="bench/data/manifests/natural.jsonl")
    p_nat.add_argument("--stt", help="score this model on the clips instead (prompt, beam 5)")
    p_nat.add_argument("--enhance", default="none")
    p_nat.add_argument("--allow-blank", action="store_true")
    p_nat.add_argument("--fuzzy", type=float, help="fuzzy fallback cutoff (shipped: 0.7)")
    p_nat.add_argument("--results", default=str(RESULTS / "natural"))
    p_nat.set_defaults(func=_cmd_bench_natural)
