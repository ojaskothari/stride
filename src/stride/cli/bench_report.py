"""``stride bench`` commands that turn saved results into tables and charts."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable
from pathlib import Path

from stride.cli.paths import BASELINE, CLIP_MANIFEST, GRID, PHRASES, REPORTS, RESULTS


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


def add_commands(bsub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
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
