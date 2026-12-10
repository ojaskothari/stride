"""From saved transcripts to numbers: score every result, then tabulate with bootstrap intervals.

Intervals resample whole clips (each clip's mixes share a speaker and a recording), so they say how
much a result could move with different recordings, not with different noise draws.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt

from stride.bench.clips import ClipRecord
from stride.bench.run import read_results, row_key
from stride.bench.score import (
    Estimate,
    bootstrap,
    command_correct,
    paired_difference,
    wer,
    word_errors,
)
from stride.bench.specs import MixRow
from stride.intent import Intent, IntentKind, parse


@dataclass(frozen=True)
class Scored:
    mix: str
    clip_id: str
    speaker: str
    delivery: str
    group: str
    flags: tuple[str, ...]
    split: str
    test_sets: tuple[str, ...]
    category: str | None  # None = clean
    snr: float | None
    correct: bool
    errors: int
    words: int
    stt_s: float
    audio_s: float


def score(
    results_path: Path,
    rows: Sequence[MixRow],
    clips: dict[str, ClipRecord],
    parser: Callable[[str], Intent] = parse,
) -> list[Scored]:
    """Every result in the file that matches a grid row, scored against its clip's label.
    ``parser`` turns a transcript into an intent (the rule parser, or a fuzzy fallback)."""
    by_key = {row_key(r): r for r in rows}
    out = []
    for key, res in read_results(results_path).items():
        row = by_key.get(key)
        if row is None:
            continue  # from an older grid or another task
        clip = clips[row.spec.clip_id]
        e, n = word_errors(clip.reference or "", res["text"]) if clip.reference else (0, 0)
        out.append(
            Scored(
                mix=key,
                clip_id=clip.id,
                speaker=clip.speaker,
                delivery=clip.delivery,
                group=clip.group,
                flags=tuple(clip.flags),
                split=row.split,
                test_sets=row.test_sets,
                category=row.category,
                snr=row.spec.snr_db,
                correct=command_correct(clip.intent, res["text"], parser),
                errors=e,
                words=n,
                stt_s=res["stt_s"],
                audio_s=res["audio_s"],
            )
        )
    return out


def parser_ceiling(clips: Iterable[ClipRecord]) -> float:
    """Command accuracy if speech recognition were perfect: the parser on the reference text.
    Separates "Whisper misheard" from "stride doesn't understand that phrasing"."""
    cs = [c for c in clips if c.reference]
    return sum(command_correct(c.intent, c.reference or "") for c in cs) / len(cs) if cs else 0.0


def accuracy(items: Sequence[Scored], reps: int = 2000) -> Estimate:
    return bootstrap([float(s.correct) for s in items], [s.clip_id for s in items], reps=reps)


def wer_estimate(items: Sequence[Scored], reps: int = 2000) -> Estimate:
    """Corpus WER with a clip bootstrap (a ratio of sums, so resampled as such)."""
    keep = [s for s in items if s.words]
    if not keep:
        return Estimate(math.nan, math.nan, math.nan, 0, 0)
    errs = np.array([s.errors for s in keep], dtype=np.float64)
    words = np.array([s.words for s in keep], dtype=np.float64)

    def stat(idx: npt.NDArray[np.float64]) -> float:
        ii = idx.astype(np.int64)
        return float(errs[ii].sum() / max(1.0, float(words[ii].sum())))

    index = [float(i) for i in range(len(keep))]
    est = bootstrap(index, [s.clip_id for s in keep], stat, reps=reps)
    return Estimate(
        wer([(s.errors, s.words) for s in keep]), est.low, est.high, est.n, est.clusters
    )


def by(items: Iterable[Scored], key: Callable[[Scored], object]) -> dict[object, list[Scored]]:
    out: dict[object, list[Scored]] = defaultdict(list)
    for s in items:
        out[key(s)].append(s)
    return dict(out)


def paired_vs(base: Sequence[Scored], other: Sequence[Scored], reps: int = 2000) -> Estimate | None:
    """Accuracy difference (other - base) over the mixes both configurations scored."""
    a = {s.mix: s for s in base}
    both = [(a[s.mix], s) for s in other if s.mix in a]
    if not both:
        return None
    return paired_difference(
        [float(x.correct) for x, _ in both],
        [float(y.correct) for _, y in both],
        [x.clip_id for x, _ in both],
        reps=reps,
    )


# --- markdown ---------------------------------------------------------------------------------

SNR_ORDER: tuple[float | None, ...] = (None, 20.0, 10.0, 5.0, 0.0, -5.0)


def snr_label(snr: float | None) -> str:
    return "clean" if snr is None else f"{snr:+.0f} dB"


def pct(e: Estimate | None) -> str:
    if e is None or math.isnan(e.value):
        return "n/a"
    return f"{100 * e.value:.1f} ({100 * e.low:.1f} to {100 * e.high:.1f})"


def pp(e: Estimate | None) -> str:
    """A difference in percentage points, flagged when the interval excludes zero."""
    if e is None:
        return "n/a"
    sig = "" if e.low <= 0 <= e.high else " *"
    return f"{100 * e.value:+.1f} ({100 * e.low:+.1f} to {100 * e.high:+.1f}){sig}"


def table(header: Sequence[str], rows: Iterable[Sequence[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


def report(
    configs: dict[str, list[Scored]],
    baseline: str,
    clips: Sequence[ClipRecord],
    split: str,
    reps: int = 2000,
) -> str:
    """The markdown report for one split. ``configs`` maps config key -> scored results."""
    base = configs.get(baseline, [])
    n_clips = len({s.clip_id for s in next(iter(configs.values()), [])})
    out = [
        f"# Benchmark: {split} split",
        "",
        f"{n_clips} clips. Command accuracy in %, with 95% intervals from a bootstrap over clips.",
        f"Δ is the paired difference from `{baseline}`; * marks intervals that exclude zero.",
        f"Parser ceiling (perfect transcripts): {100 * parser_ceiling(clips):.1f}% of clips.",
        "",
        "## Overall",
        "",
    ]
    rows = []
    for key, items in sorted(configs.items()):
        rt = sum(s.stt_s for s in items) / max(1e-9, sum(s.audio_s for s in items))
        rows.append(
            [
                f"`{key}`",
                pct(accuracy(items, reps)),
                pp(paired_vs(base, items, reps)) if key != baseline else "baseline",
                pct(wer_estimate(items, reps)),
                f"{rt:.2f}",
                str(len(items)),
            ]
        )
    out.append(
        table(
            ["config", "command acc.", "Δ vs baseline", "WER %", "STT s / audio s", "mixes"], rows
        )
    )
    out += ["", "## By SNR", ""]
    rows = []
    for key, items in sorted(configs.items()):
        groups = by(items, lambda s: s.snr)
        rows.append([f"`{key}`"] + [pct(accuracy(groups.get(v, []), reps)) for v in SNR_ORDER])
    out.append(table(["config"] + [snr_label(v) for v in SNR_ORDER], rows))
    if base:
        out += ["", f"## `{baseline}` by noise type and SNR", ""]
        cats = by([s for s in base if s.category], lambda s: s.category)
        rows = []
        for cat in sorted(cats, key=str):
            g = by(cats[cat], lambda s: s.snr)
            rows.append([str(cat)] + [pct(accuracy(g.get(v, []), reps)) for v in SNR_ORDER[1:]])
        out.append(table(["noise"] + [snr_label(v) for v in SNR_ORDER[1:]], rows))
        out += ["", f"## `{baseline}` by group", ""]
        rows = []
        for name, f in (
            ("core phrasings", lambda s: s.group == "core"),
            ("held-out phrasings", lambda s: s.group == "heldout"),
            ("own words", lambda s: s.group == "own_words"),
            ("calm", lambda s: s.delivery == "calm"),
            ("post-rep", lambda s: s.delivery == "post_rep"),
            ("ambiguous label", lambda s: "ambiguous" in s.flags),
        ):
            sel = [s for s in base if f(s)]
            if sel:
                rows.append([name, pct(accuracy(sel, reps)), str(len({s.clip_id for s in sel}))])
        out.append(table(["subset", "command acc.", "clips"], rows))
    return "\n".join(out) + "\n"


# --- noise only: false triggers ---------------------------------------------------------------


@dataclass(frozen=True)
class NoiseScored:
    """A noise-only mix: nobody spoke, so any command is a false trigger."""

    mix: str
    noise_id: str
    category: str
    snr: float
    triggered: bool  # the transcript parsed to a command
    words: bool  # Whisper wrote anything at all


def score_noise(
    results_path: Path,
    rows: Sequence[MixRow],
    parser: Callable[[str], Intent] = parse,
) -> list[NoiseScored]:
    by_key = {row_key(r): r for r in rows if r.task == "noise"}
    out = []
    for key, res in read_results(results_path).items():
        row = by_key.get(key)
        if row is None or row.spec.noise_id is None or row.spec.snr_db is None:
            continue
        text = res["text"].strip()
        out.append(
            NoiseScored(
                mix=key,
                noise_id=row.spec.noise_id,
                category=row.category or "?",
                snr=row.spec.snr_db,
                triggered=parser(text).kind is not IntentKind.UNKNOWN,
                words=bool(text),
            )
        )
    return out


def trigger_rate(items: Sequence[NoiseScored], reps: int = 2000) -> Estimate:
    """Share of noise-only mixes that issued a command, resampling noise recordings."""
    return bootstrap([float(s.triggered) for s in items], [s.noise_id for s in items], reps=reps)


def false_trigger_section(configs: dict[str, list[NoiseScored]], reps: int = 2000) -> str:
    """Markdown: false-trigger rate per config, overall and by noise type."""
    if not configs:
        return ""
    cats = sorted({s.category for items in configs.values() for s in items})
    head = ["config", "false triggers", "any words", *cats, "mixes"]
    rows = []
    for key, items in configs.items():
        g: dict[str, list[NoiseScored]] = defaultdict(list)
        for s in items:
            g[s.category].append(s)
        words = sum(s.words for s in items) / len(items)
        rate = [f"{100 * sum(s.triggered for s in g[c]) / max(1, len(g[c])):.1f}" for c in cats]
        rows.append(
            [
                f"`{key}`",
                pct(trigger_rate(items, reps)),
                f"{100 * words:.1f}",
                *rate,
                str(len(items)),
            ]
        )
    return "\n".join(
        [
            "",
            "## Noise only: false triggers",
            "",
            "Each mix is a real benchmark mix minus the speech (noise as loud as at +10 and 0 dB, "
            "nobody talking). A false trigger is a transcript that parses to a command. "
            "Intervals resample noise recordings.",
            "",
            table(head, rows),
        ]
    )
