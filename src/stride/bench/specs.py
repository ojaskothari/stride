"""The mix grid: which noise, offset and SNR each clip is mixed with, and which split it is in.

Rules (so no test noise or test speaker ever leaks into training):
- train clips are mixed with train noise only;
- dev clips with dev noise;
- test clips twice: with train noise (isolates the unseen speaker / phrasing) and with test noise
  (unseen on both axes);
- train-speaker clips are also mixed with test noise, as the pure unseen-noise test set
  (these mixes are test even though the clip is a training clip).
Endpointing mixes (noise before and after the speech) are made for dev and test only.

Choices are seeded from stable ids, so the grid is the same on every machine and every run.
"""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from stride.bench.clips import ClipRecord
from stride.bench.mix import SR, Mix, MixSpec, seed_for
from stride.bench.noise import NoiseRecord
from stride.bench.splits import (
    Assignment,
    HeldOutSet,
    Split,
    SplitRules,
    assign_clip,
    assign_mix,
    assign_noise,
)

GRID_VERSION = 1
SNRS = (20.0, 10.0, 5.0, 0.0, -5.0)
ENDPOINT_SNRS = (10.0, 0.0)
ENDPOINT_LEAD_S = 0.5
ENDPOINT_TAIL_S = 1.5
NOISE_ONLY_SNRS = (10.0, 0.0)  # noise-only mixes: as loud as at these SNRs, minus the speech


@dataclass(frozen=True)
class MixRow:
    spec: MixSpec
    task: str  # "asr" (what was said) | "endpoint" (when did they stop) | "noise" (no speech)
    category: str | None  # noise category; None for clean
    split: str
    test_sets: tuple[str, ...]


def _pick(
    pool: Sequence[NoiseRecord], clip: ClipRecord, cat: str, snr: float, task: str, tag: str
) -> tuple[NoiseRecord, int]:
    """A noise file (uniform over recordings, then files) and a start offset, seeded."""
    rng = np.random.default_rng(seed_for("grid", GRID_VERSION, clip.id, cat, snr, task, tag))
    groups: dict[str, list[NoiseRecord]] = defaultdict(list)
    for n in pool:
        groups[n.group].append(n)
    keys = sorted(groups)
    files = sorted(groups[keys[int(rng.integers(len(keys)))]], key=lambda n: n.id)
    noise = files[int(rng.integers(len(files)))]
    return noise, int(rng.integers(max(1, round(noise.seconds * SR))))


def make_grid(
    clips: Sequence[ClipRecord],
    noises: Sequence[NoiseRecord],
    rules: SplitRules,
    snrs: Sequence[float] = SNRS,
) -> list[MixRow]:
    noise_split = assign_noise(rules, noises)
    pools: dict[tuple[str, Split], list[NoiseRecord]] = defaultdict(list)
    for n in noises:
        pools[(n.category, noise_split[n.id])].append(n)
    categories = sorted({n.category for n in noises})
    rows: list[MixRow] = []

    def add(
        clip: ClipRecord, a: Assignment, task: str, noise_pool: Split, snr_list: Sequence[float]
    ) -> None:
        lead, tail = (ENDPOINT_LEAD_S, ENDPOINT_TAIL_S) if task == "endpoint" else (0.0, 0.0)
        for cat in categories:
            pool = pools.get((cat, noise_pool))
            if not pool:
                continue
            for snr in snr_list:
                noise, offset = _pick(pool, clip, cat, snr, task, noise_pool.value)
                m = assign_mix(a, noise_pool)
                spec = MixSpec(clip.id, noise.id, snr, offset, lead, tail)
                rows.append(MixRow(spec, task, cat, m.split.value, tuple(sorted(m.test_sets))))

    for clip in clips:
        a = assign_clip(rules, clip)
        rows.append(
            MixRow(
                MixSpec(clip.id, None, None), "asr", None, a.split.value, tuple(sorted(a.test_sets))
            )
        )
        if a.split is Split.TRAIN:
            add(clip, a, "asr", Split.TRAIN, snrs)
            add(clip, a, "asr", Split.TEST, snrs)  # unseen_noise
        elif a.split is Split.DEV:
            add(clip, a, "asr", Split.DEV, snrs)
            add(clip, a, "endpoint", Split.DEV, ENDPOINT_SNRS)
            add(clip, a, "noise", Split.DEV, NOISE_ONLY_SNRS)
        else:
            add(clip, a, "asr", Split.TRAIN, snrs)
            add(clip, a, "asr", Split.TEST, snrs)
            add(clip, a, "endpoint", Split.TEST, ENDPOINT_SNRS)
            add(clip, a, "noise", Split.TEST, NOISE_ONLY_SNRS)
        if a.split is Split.TRAIN:
            # unseen-noise endpointing, from speakers the model may have trained on
            add(clip, a, "endpoint", Split.TEST, ENDPOINT_SNRS)
    ids = [r.spec.id + "/" + r.task for r in rows]
    if len(set(ids)) != len(ids):
        raise ValueError("mix grid has duplicate specs")
    return rows


def write_grid(rows: Sequence[MixRow], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps(asdict(r), sort_keys=True) + "\n" for r in rows)
    path.write_text(text, encoding="utf-8")


def read_grid(path: Path) -> list[MixRow]:
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            d = json.loads(line)
            d["spec"] = MixSpec(**d["spec"])
            d["test_sets"] = tuple(d["test_sets"])
            out.append(MixRow(**d))
    return out


def grid_summary(rows: Sequence[MixRow]) -> str:
    count: dict[tuple[str, str], int] = defaultdict(int)
    for r in rows:
        count[(r.split, r.task)] += 1
        for t in r.test_sets:
            count[(f"test/{t}", r.task)] += 1
    lines = [f"mix grid v{GRID_VERSION}: {len(rows)} mixes"]
    keys = [s.value for s in Split] + [f"test/{t.value}" for t in HeldOutSet]
    for k in keys:
        lines.append(
            f"  {k:22} asr {count[(k, 'asr')]:6d}   endpoint {count[(k, 'endpoint')]:5d}"
            f"   noise only {count[(k, 'noise')]:5d}"
        )
    return "\n".join(lines)


def render_row(
    row: MixRow,
    clips: dict[str, ClipRecord],
    noises: dict[str, NoiseRecord],
    recordings: Path,
    noise_root: Path,
) -> Mix:
    """Load the clip and noise for ``row`` from disk and build the mix."""
    from stride.bench.clips import read_wav
    from stride.bench.mix import render, to_16k

    clip = clips[row.spec.clip_id]
    x, _, sr = read_wav(recordings / clip.path)
    noise = None
    if row.spec.noise_id is not None:
        n, _, nsr = read_wav(noise_root / noises[row.spec.noise_id].path)
        noise = to_16k(n, nsr)
    return render(row.spec, to_16k(x, sr), noise, with_speech=row.task != "noise")
