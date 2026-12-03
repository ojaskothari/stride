"""Scoring transcripts: command accuracy (the headline), word error rate, and bootstrap intervals.

Command accuracy: the transcript, run through stride's parser, gives exactly the labeled intent and
slots (``Intent`` equality ignores the text). For non-commands ("that one hurt") the right answer is
UNKNOWN, so a hallucinated command counts as an error.

WER uses Whisper's English text normalizer, the standard in published results, so numbers are
comparable with other work ("4x400" is first read as "4 by 400"). Known quirk: it sometimes
merges adjacent numbers ("four hundred three minute" -> "403 minute"), counting a few correct
transcripts of plan phrases as word errors.
"""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Callable, Hashable, Sequence
from dataclasses import dataclass
from functools import cache
from typing import Any

import numpy as np
import numpy.typing as npt

from stride.intent import Intent, IntentKind, parse


def label_intent(label: dict[str, Any]) -> Intent:
    """A manifest label ({"kind": ..., "seconds": ...}) as the parser's Intent."""
    slots = {k: v for k, v in label.items() if k != "kind"}
    return Intent(IntentKind(label["kind"]), **slots)


def command_correct(
    label: dict[str, Any], transcript: str, parser: Callable[[str], Intent] = parse
) -> bool:
    return parser(transcript) == label_intent(label)


@cache
def _normalizer() -> Callable[[str], str]:
    from whisper_normalizer.english import EnglishTextNormalizer

    n: Callable[[str], str] = EnglishTextNormalizer()
    return n


_TIMES = re.compile(r"(\d)\s*[x\u00d7]\s*(\d)", re.IGNORECASE)


def normalize(text: str) -> list[str]:
    """Whisper's normalizer, plus one step: "4x400" is how Whisper writes "4 by 400", so a
    number-x-number is read as "by" (otherwise every plan transcript gets a word error)."""
    return _normalizer()(_TIMES.sub(r"\1 by \2", text)).split()


def word_errors(reference: str, hypothesis: str) -> tuple[int, int]:
    """(substitutions + deletions + insertions, reference length) after normalization."""
    r, h = normalize(reference), normalize(hypothesis)
    d = list(range(len(h) + 1))
    for i, rw in enumerate(r, 1):
        prev, d[0] = d[0], i
        for j, hw in enumerate(h, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (rw != hw))
    return d[len(h)], len(r)


def wer(pairs: Sequence[tuple[int, int]]) -> float:
    """Corpus WER: total errors over total reference words (not a mean of per-clip rates)."""
    words = sum(n for _, n in pairs)
    return sum(e for e, _ in pairs) / words if words else float("nan")


# --- confidence intervals ---------------------------------------------------------------------


@dataclass(frozen=True)
class Estimate:
    value: float
    low: float
    high: float
    n: int  # items scored
    clusters: int  # independent units resampled

    def __str__(self) -> str:
        return f"{self.value:.3f} [{self.low:.3f}, {self.high:.3f}]"


def bootstrap(
    values: Sequence[float],
    clusters: Sequence[Hashable],
    stat: Callable[[npt.NDArray[np.float64]], float] = lambda v: float(np.mean(v)),
    reps: int = 2000,
    seed: int = 0,
    level: float = 0.95,
) -> Estimate:
    """Percentile bootstrap that resamples whole clusters (clips, or speakers), not single mixes.

    The 25 mixes of one clip share its speaker, words and recording, so they aren't independent;
    resampling them one by one would make intervals look far tighter than the data supports.
    """
    if len(values) != len(clusters):
        raise ValueError("values and clusters differ in length")
    if not values:
        return Estimate(float("nan"), float("nan"), float("nan"), 0, 0)
    groups: dict[Hashable, list[float]] = defaultdict(list)
    for v, c in zip(values, clusters, strict=True):
        groups[c].append(v)
    keys = list(groups)
    arrays = [np.asarray(groups[k], dtype=np.float64) for k in keys]
    rng = np.random.default_rng(seed)
    stats = np.empty(reps)
    for b in range(reps):
        pick = rng.integers(len(keys), size=len(keys))
        stats[b] = stat(np.concatenate([arrays[i] for i in pick]))
    lo, hi = np.percentile(stats, [100 * (1 - level) / 2, 100 * (1 + level) / 2])
    point = stat(np.asarray(values, dtype=np.float64))
    return Estimate(point, float(lo), float(hi), len(values), len(keys))


def paired_difference(
    a: Sequence[float],
    b: Sequence[float],
    clusters: Sequence[Hashable],
    reps: int = 2000,
    seed: int = 0,
) -> Estimate:
    """Mean of (b - a) over the same items, with a cluster bootstrap interval: "did B beat A?".

    Pairing removes the variation the two systems share (hard clips are hard for both), so this is
    much tighter than comparing two separate intervals."""
    if len(a) != len(b):
        raise ValueError("paired results must cover the same items")
    diff = [y - x for x, y in zip(a, b, strict=True)]
    return bootstrap(diff, clusters, reps=reps, seed=seed)
