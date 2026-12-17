"""Command-line entry point: ``stride <command>``."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Sequence
from dataclasses import asdict, replace
from functools import partial
from pathlib import Path
from typing import Any

from stride import __version__
from stride.config import ConfigError, load_config

DEFAULT_CONFIG = Path("config.toml")
PHRASES = Path("bench/phrases.toml")
LABEL_FIXES = Path("bench/label_fixes.toml")
RECORDINGS = Path("bench/data/recordings")
CLIP_MANIFEST = Path("bench/data/manifests/clips.jsonl")
SPLITS = Path("bench/splits.toml")
NOISE_SOURCES = Path("bench/noise_sources.toml")
NOISE_ROOT = Path("bench/data/noise")
NOISE_MANIFEST = Path("bench/data/manifests/noise.jsonl")
GRID = Path("bench/data/manifests/mixes.jsonl")
RESULTS = Path("bench/data/results")
REPORTS = Path("bench/reports")
BASELINE = "base.en__none__prompt__beam5"  # what the app shipped with before the benchmark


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


def _cmd_train(args: argparse.Namespace) -> int:
    import hashlib
    from dataclasses import replace as dc_replace

    from stride.bench.clips import ClipRecord, read_manifest, read_wav
    from stride.bench.mix import Audio, to_16k
    from stride.bench.noise import NoiseRecord
    from stride.bench.noise import read_manifest as read_noise
    from stride.bench.splits import Split, load_rules
    from stride.train.data import DataConfig, Sampler, split_clips, split_noise
    from stride.train.finetune import MODELS_DIR, TrainConfig, train

    rules = load_rules(Path(args.splits))
    clips = read_manifest(Path(args.manifest))
    noises = read_noise(Path(args.noise))
    rec, root = Path(args.recordings), Path(args.noise_root)

    def load(
        split: Split,
    ) -> tuple[list[ClipRecord], dict[str, Audio], list[NoiseRecord], dict[str, Audio]]:
        cs, ns = split_clips(clips, rules, split), split_noise(noises, rules, split)
        audio = {}
        for c in cs:
            x, _, sr = read_wav(rec / c.path)
            audio[c.id] = to_16k(x, sr)
        naudio = {}
        for n in ns:
            x, _, sr = read_wav(root / n.path)
            naudio[n.id] = to_16k(x, sr)
        return cs, audio, ns, naudio

    data = DataConfig(seed=args.data_seed, p_noise_only=args.p_noise_only, p_replay=args.p_replay)
    cfg = TrainConfig(
        model=args.model,
        rank=args.rank,
        alpha=2 * args.rank,
        lr=args.lr,
        steps=args.steps,
        batch=args.batch,
        warmup=min(100, max(1, args.steps // 10)),
        eval_every=args.eval_every,
        seed=args.seed,
        data=data,
    )
    tc, ta, tn, tna = load(Split.TRAIN)
    replay: list[tuple[str, Audio]] = []
    if args.p_replay > 0:
        import soundfile as sf

        from stride.bench.general import read_manifest as read_general

        for u in read_general(Path(args.replay_manifest)):
            x, _ = sf.read(Path(args.replay_root) / u.path, dtype="float64")
            replay.append((u.text, x))
        print(f"replay: {len(replay)} general-speech utterances, p={args.p_replay}")
    sampler = Sampler(tc, ta, tn, tna, data, replay)
    dc, da, dn, dna = load(Split.DEV)
    # dev loss tracks commands only: replay would blur the signal (and has no dev pool)
    dev_sampler = Sampler(dc, da, dn, dna, dc_replace(data, seed="dev-monitor", p_replay=0.0))
    dev = [dev_sampler.example(i) for i in range(args.dev_examples)]
    print(
        f"train: {len(tc)} clips, {len(tn)} noise files · dev monitor: {len(dev)} examples "
        f"from {len(dc)} clips"
    )

    def sha(p: str) -> str:
        return hashlib.sha256(Path(p).read_bytes()).hexdigest()[:12]

    version = {
        "clips": sha(args.manifest),
        "noise": sha(args.noise),
        "splits": sha(args.splits),
    }
    if replay:
        version["replay"] = sha(args.replay_manifest)
    name = args.name if args.name.startswith("ft-") else f"ft-{args.name}"
    out = MODELS_DIR / name
    if out.exists() and not args.force:
        print(f"stride: {out} exists (use --force to overwrite)", file=sys.stderr)
        return 2
    record = train(cfg, sampler, dev, out, version)
    log = Path(args.log)
    summary = {k: record[k] for k in ("run", "config", "data_version", "git", "train_seconds")}
    summary["final"] = record["curve"][-1]
    with log.open("a", encoding="utf-8") as f:
        f.write(json.dumps(summary, default=str) + "\n")
    print(f"\n  -> {out}/ct2 (use --stt {name}); logged to {log}")
    return 0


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


def _cmd_bench_report(args: argparse.Namespace) -> int:
    from stride.bench.clips import read_manifest
    from stride.bench.report import false_trigger_section, report, score, score_noise
    from stride.bench.run import select
    from stride.bench.specs import read_grid

    grid = read_grid(Path(args.grid))
    rows = select(grid, args.split, "asr")
    noise_rows = select(grid, args.split, "noise")
    clips = {c.id: c for c in read_manifest(Path(args.manifest))}
    fuzzy = None
    if args.fuzzy:
        from stride.bench.phrases import PhraseGroup, load_phrases
        from stride.intent.fuzzy import FuzzyParser

        _, phrases = load_phrases(Path(args.phrases))
        known = [(p.text, p.label) for p in phrases if p.group is PhraseGroup.CORE and p.text]
        fuzzy = FuzzyParser(known, cutoff=args.fuzzy)
    configs = {}
    noise_configs = {}
    for p in sorted(Path(args.results).glob("*.jsonl")):
        if p.name.endswith(".meta.jsonl"):
            continue
        scored = score(p, rows, clips)
        if scored:
            configs[p.stem] = scored
            if fuzzy is not None:
                configs[f"{p.stem}__fuzzy{args.fuzzy:g}"] = score(p, rows, clips, fuzzy.parse)
        if quiet := score_noise(p, noise_rows):
            noise_configs[p.stem] = quiet
            if fuzzy is not None:
                noise_configs[f"{p.stem}__fuzzy{args.fuzzy:g}"] = score_noise(
                    p, noise_rows, fuzzy.parse
                )
    if not configs:
        print(f"stride: no {args.split} results in {args.results}", file=sys.stderr)
        return 2
    in_split = {r.spec.clip_id for r in rows}
    text = report(configs, args.baseline, [clips[c] for c in sorted(in_split)], args.split)
    out = Path(args.out or REPORTS / f"{args.split}.md")
    out.parent.mkdir(parents=True, exist_ok=True)
    from importlib.util import find_spec

    from stride.bench.charts import accuracy_vs_snr, keys_in

    if find_spec("matplotlib") is None:
        print("(charts skipped: install the [bench] extra for matplotlib)", file=sys.stderr)
    elif keys_in(configs):
        png = accuracy_vs_snr(
            configs,
            out.with_name(f"{out.stem}_accuracy_vs_snr.png"),
            f"Command accuracy vs noise level ({args.split} split)",
        )
        text = text.replace("\n## Overall", f"\n![accuracy vs SNR]({png.name})\n\n## Overall", 1)
    text += false_trigger_section(noise_configs)
    out.write_text(text, encoding="utf-8")
    print(text)
    print(f"wrote {out}")
    return 0


def _cmd_bench_figures(args: argparse.Namespace) -> int:
    """The README's three charts, rebuilt from saved results (no models run)."""
    from stride.bench.charts import effects, endpoint_bars, noise_curve
    from stride.bench.clips import read_manifest
    from stride.bench.endpoint import EpScored, score_endpoints
    from stride.bench.report import Scored, paired_vs, score
    from stride.bench.run import row_key, select
    from stride.bench.score import Estimate, bootstrap
    from stride.bench.specs import read_grid
    from stride.intent import Intent
    from stride.intent.fuzzy import FuzzyParser
    from stride.intent.known import KNOWN_PHRASES

    clips = {c.id: c for c in read_manifest(Path(args.manifest))}
    grid = read_grid(Path(args.grid))
    rows = select(grid, args.split, "asr")
    fuzzy = FuzzyParser(KNOWN_PHRASES, cutoff=args.fuzzy).parse
    res = Path(args.results)

    def core(name: str, parser: Callable[[str], Intent] | None = None) -> list[Scored]:
        path = res / f"{name}__beam5.jsonl"
        if not path.exists():
            raise SystemExit(f"stride: missing {path}; run `stride bench run` first")
        items = score(path, rows, clips, *([parser] if parser else []))
        return [s for s in items if s.group == "core"]

    base = core("base.en__none__prompt")
    shipped = core("base.en__none__prompt", fuzzy)
    out = Path(args.out)
    noise_curve(
        [
            ("stride (base.en + vocabulary prompt + fuzzy match)", shipped),
            ("Whisper base.en on its own", core("base.en__none__noprompt")),
        ],
        out / f"{args.split}_headline.png",
        "How often stride understands a command, as noise gets louder",
    )

    def diff(a: list[Scored], b: list[Scored]) -> Estimate:
        e = paired_vs(a, b)
        if e is None:
            raise SystemExit("stride: no shared mixes to compare")
        return e

    effects(
        [
            ("vocabulary prompt", diff(core("base.en__none__noprompt"), base)),
            ("fuzzy match", diff(base, shipped)),
            ("small.en model (too slow to ship)", diff(base, core("small.en__none__prompt"))),
            ("tiny.en model", diff(base, core("tiny.en__none__prompt"))),
            ("RNNoise suppression", diff(base, core("base.en__rnnoise__prompt"))),
            ("DeepFilterNet suppression", diff(base, core("base.en__deepfilternet__prompt"))),
        ],
        out / f"{args.split}_effects.png",
        "What each choice is worth",
    )

    ep_rows = select(grid, args.split, "endpoint")
    meta = {row_key(r): (r.spec.clip_id, r.spec.snr_db, r.category) for r in ep_rows}
    ep = score_endpoints(sorted((res / "endpoint").glob("base.en*.jsonl")), meta, clips, fuzzy)
    by_method = {m: [s for s in ep if s.method == m] for m in ("energy", "command")}
    if not all(by_method.values()):
        raise SystemExit("stride: missing endpointing results; run `stride bench endpoint` first")

    def est(items: list[EpScored], ok: Callable[[EpScored], bool]) -> Estimate:
        return bootstrap([float(ok(s)) for s in items], [s.clip_id for s in items])

    endpoint_bars(
        [
            (measure, est(by_method["energy"], ok), est(by_method["command"], ok))
            for measure, ok in (
                ("answered within 1 s", lambda s: s.response <= 1.0),
                ("commands understood", lambda s: s.correct),
            )
        ],
        out / f"{args.split}_endpointing.png",
        "Deciding when you've stopped talking, in noise",
    )
    for name in ("headline", "effects", "endpointing"):
        print(f"wrote {out / f'{args.split}_{name}.png'}")
    return 0


def _cmd_bench_finetune_figures(args: argparse.Namespace) -> int:
    """Charts: the fine-tuned model against stride before fine-tuning, on the test set."""
    from stride.bench.charts import effects, noise_curve, panel_bars
    from stride.bench.clips import read_manifest
    from stride.bench.report import Scored, paired_vs, score
    from stride.bench.run import select
    from stride.bench.score import Estimate
    from stride.bench.specs import read_grid
    from stride.intent.fuzzy import FuzzyParser
    from stride.intent.known import KNOWN_PHRASES

    clips = {c.id: c for c in read_manifest(Path(args.manifest))}
    rows = select(read_grid(Path(args.grid)), "test", "asr")
    fuzzy = FuzzyParser(KNOWN_PHRASES, cutoff=args.fuzzy).parse

    def load(key: str) -> list[Scored]:
        path = Path(args.results) / f"{key}.jsonl"
        if not path.exists():
            raise SystemExit(f"stride: missing {path}; run `stride bench run --split test` first")
        return score(path, rows, clips, fuzzy)

    before, after = load(args.baseline), load(args.finetuned)
    core = [s for s in before if s.group == "core"], [s for s in after if s.group == "core"]
    out = Path(args.out)
    noise_curve(
        [("fine-tuned (stride's default now)", core[1]), ("before fine-tuning", core[0])],
        out / "test_finetune_curve.png",
        "Fine-tuning Whisper for workout noise",
        note="Held-out test set, commands as designed, 6 noise types (one a real caf\u00e9). "
        "Both: prompt + fuzzy match. Bands: 95% intervals.",
        label_at=(4, 5),  # the gap is at the loud end; in quiet the lines overlap
    )

    def diff(keep: Callable[[Scored], bool]) -> Estimate:
        e = paired_vs([s for s in before if keep(s)], [s for s in after if keep(s)])
        if e is None:
            raise SystemExit("stride: no shared mixes to compare")
        return e

    effects(
        [
            ("all held-out test clips", diff(lambda s: True)),
            ("commands as designed", diff(lambda s: s.group == "core")),
            ("speakers it never heard", diff(lambda s: "unseen_speaker" in s.test_sets)),
            ("noise it never heard", diff(lambda s: "unseen_noise" in s.test_sets)),
            ("people's own words", diff(lambda s: s.group == "own_words")),
            ("held-out phrasings", diff(lambda s: s.group == "heldout")),
            ("loudest noise (\u22125 dB)", diff(lambda s: s.snr == -5.0)),
            ("quiet", diff(lambda s: s.snr is None)),
        ],
        out / "test_finetune_gains.png",
        "What fine-tuning changed, by test set",
        note="Held-out test set. Fine-tuned vs stock base.en, both with prompt + fuzzy match. "
        "Paired; black lines: 95% intervals.",
    )
    from stride.bench.general import general_wer
    from stride.bench.general import read_manifest as read_general
    from stride.bench.report import accuracy

    dev_rows = select(read_grid(Path(args.grid)), "dev", "asr")

    def dev_acc(key: str) -> Estimate:
        return accuracy(score(Path(args.results) / f"{key}.jsonl", dev_rows, clips, fuzzy))

    utts = read_general(Path("bench/data/manifests/general.jsonl"))

    def gen(name: str) -> Estimate:
        return general_wer(utts, Path(args.results) / "general" / f"{name}.jsonl")

    names = ("before", "run 1", "run 2 (shipped)")
    accs = [dev_acc(args.baseline), dev_acc(args.run1), dev_acc(args.finetuned)]
    wers = [gen("base.en"), gen("ft-base-r16"), gen("ft-base-r16-replay")]
    panel_bars(
        [
            ("Commands understood (dev)", list(zip(names, accs, strict=True))),
            ("Word errors on ordinary speech", list(zip(names, wers, strict=True))),
        ],
        out / "dev_finetune_runs.png",
        "Run 1 learned the commands and forgot everything else",
        "Dev split (left); 200 LibriSpeech test-clean sentences, no prompt (right). "
        "Black lines: 95% intervals.",
        highlight="run 2 (shipped)",
    )
    for name in ("test_finetune_curve", "test_finetune_gains", "dev_finetune_runs"):
        print(f"wrote {out / f'{name}.png'}")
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


def _add_bench(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    bench = sub.add_parser("bench", help="noise-study data and benchmark tools")
    bsub = bench.add_subparsers(dest="bench_command", required=True)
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
    p_rep = bsub.add_parser("report", help="score saved transcripts: tables with intervals")
    p_rep.add_argument("--split", choices=["train", "dev", "test"], default="dev")
    p_rep.add_argument("--baseline", default=BASELINE, help=f"default: {BASELINE}")
    p_rep.add_argument("--results", default=str(RESULTS), help=f"default: {RESULTS}")
    p_rep.add_argument("--out", help=f"default: {REPORTS}/<split>.md")
    p_rep.add_argument(
        "--fuzzy",
        type=float,
        metavar="CUTOFF",
        help="also score with the fuzzy fallback at this similarity cutoff (e.g. 0.8)",
    )
    p_rep.add_argument("--phrases", default=str(PHRASES), help=f"default: {PHRASES}")
    p_rep.add_argument("--grid", default=str(GRID), help=f"default: {GRID}")
    p_rep.add_argument("--manifest", default=str(CLIP_MANIFEST), help=f"default: {CLIP_MANIFEST}")
    p_rep.set_defaults(func=_cmd_bench_report)
    p_fig = bsub.add_parser("figures", help="the README charts, from saved results")
    p_fig.add_argument("--split", choices=["dev", "test"], default="test")
    p_fig.add_argument("--fuzzy", type=float, default=0.7)
    p_fig.add_argument("--results", default=str(RESULTS))
    p_fig.add_argument("--out", default=str(REPORTS))
    p_fig.add_argument("--grid", default=str(GRID))
    p_fig.add_argument("--manifest", default=str(CLIP_MANIFEST))
    p_fig.set_defaults(func=_cmd_bench_figures)
    p_ftf = bsub.add_parser("finetune-figures", help="fine-tuned vs before, on test (charts)")
    p_ftf.add_argument("--finetuned", default="ft-base-r16-replay__none__prompt__beam5__blank")
    p_ftf.add_argument("--baseline", default="base.en__none__prompt__beam5")
    p_ftf.add_argument("--run1", default="ft-base-r16__none__prompt__beam5__blank")
    p_ftf.add_argument("--fuzzy", type=float, default=0.7)
    p_ftf.add_argument("--results", default=str(RESULTS))
    p_ftf.add_argument("--out", default=str(REPORTS))
    p_ftf.add_argument("--grid", default=str(GRID))
    p_ftf.add_argument("--manifest", default=str(CLIP_MANIFEST))
    p_ftf.set_defaults(func=_cmd_bench_finetune_figures)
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
    p_tr = sub.add_parser("train", help="LoRA fine-tune Whisper on workout speech")
    p_tr.add_argument("name", help="run name; the model is saved as models/ft-<name>")
    p_tr.add_argument("--model", choices=["tiny.en", "base.en"], default="base.en")
    p_tr.add_argument("--steps", type=int, default=1500)
    p_tr.add_argument("--batch", type=int, default=16)
    p_tr.add_argument("--lr", type=float, default=1e-3)
    p_tr.add_argument("--rank", type=int, default=16, help="LoRA rank (alpha = 2 x rank)")
    p_tr.add_argument("--p-noise-only", type=float, default=0.1)
    p_tr.add_argument("--p-replay", type=float, default=0.0, help="share of general speech")
    p_tr.add_argument("--replay-manifest", default="bench/data/manifests/replay.jsonl")
    p_tr.add_argument("--replay-root", default="bench/data/replay")
    p_tr.add_argument("--seed", type=int, default=0)
    p_tr.add_argument("--data-seed", default="m5")
    p_tr.add_argument("--eval-every", type=int, default=100)
    p_tr.add_argument("--dev-examples", type=int, default=128)
    p_tr.add_argument("--force", action="store_true")
    p_tr.add_argument("--log", default="bench/experiments.jsonl")
    p_tr.add_argument("--splits", default="bench/splits.toml")
    p_tr.add_argument("--manifest", default=str(CLIP_MANIFEST))
    p_tr.add_argument("--noise", default=str(NOISE_MANIFEST))
    p_tr.add_argument("--recordings", default=str(RECORDINGS))
    p_tr.add_argument("--noise-root", default=str(NOISE_ROOT))
    p_tr.set_defaults(func=_cmd_train)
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
