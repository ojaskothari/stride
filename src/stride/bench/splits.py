"""Train / dev / test assignment for clips, noise files and mixes (rules in bench/splits.toml)."""

from __future__ import annotations

import math
import tomllib
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Protocol

from stride.bench.clips import ClipRecord
from stride.bench.mix import seed_for
from stride.bench.phrases import PhraseGroup


class Split(StrEnum):
    TRAIN = "train"
    DEV = "dev"
    TEST = "test"


class HeldOutSet(StrEnum):
    UNSEEN_SPEAKER = "unseen_speaker"
    UNSEEN_PHRASING = "unseen_phrasing"
    REAL_POST_REP = "real_post_rep"
    UNSEEN_NOISE = "unseen_noise"


class SplitError(ValueError):
    pass


@dataclass(frozen=True)
class SplitRules:
    version: int
    salt: str
    owner: str
    speaker_test: float
    speaker_dev: float
    post_rep_test: float
    noise_test: float
    noise_dev: float
    always_test_sources: frozenset[str]


@dataclass(frozen=True)
class Assignment:
    split: Split
    test_sets: frozenset[HeldOutSet] = frozenset()


class NoiseInfo(Protocol):
    @property
    def id(self) -> str: ...
    @property
    def category(self) -> str: ...
    @property
    def source(self) -> str: ...
    @property
    def group(self) -> str: ...


def load_rules(path: Path) -> SplitRules:
    with path.open("rb") as f:
        d = tomllib.load(f)
    try:
        r = SplitRules(
            version=int(d["version"]),
            salt=str(d["salt"]),
            owner=str(d["speakers"]["owner"]),
            speaker_test=float(d["speakers"]["test_fraction"]),
            speaker_dev=float(d["speakers"]["dev_fraction"]),
            post_rep_test=float(d["post_rep"]["test_fraction"]),
            noise_test=float(d["noise"]["test_fraction"]),
            noise_dev=float(d["noise"]["dev_fraction"]),
            always_test_sources=frozenset(d["noise"].get("always_test_sources", [])),
        )
    except (KeyError, TypeError, ValueError) as e:
        raise SplitError(f"bad splits file {path}: {e}") from e
    for name, v in (
        ("speakers", r.speaker_test + r.speaker_dev),
        ("noise", r.noise_test + r.noise_dev),
    ):
        if not 0 <= v < 1:
            raise SplitError(f"{name}: test + dev fractions must be in [0, 1), got {v}")
    return r


def _u(rules: SplitRules, kind: str, key: str) -> float:
    """A uniform number in [0, 1), fixed for (salt, kind, key)."""
    return seed_for(rules.salt, kind, key) / 2**64


def speaker_split(rules: SplitRules, speaker: str) -> Split:
    if speaker == rules.owner:
        return Split.TRAIN
    u = _u(rules, "speaker", speaker)
    if u < rules.speaker_test:
        return Split.TEST
    if u < rules.speaker_test + rules.speaker_dev:
        return Split.DEV
    return Split.TRAIN


def assign_clip(rules: SplitRules, clip: ClipRecord) -> Assignment:
    sets: set[HeldOutSet] = set()
    spk = speaker_split(rules, clip.speaker)
    if spk is Split.TEST:
        sets.add(HeldOutSet.UNSEEN_SPEAKER)
    if clip.group != PhraseGroup.CORE.value:
        sets.add(HeldOutSet.UNSEEN_PHRASING)
    if (
        clip.speaker == rules.owner
        and clip.delivery == "post_rep"
        and _u(rules, "post_rep_session", clip.session) < rules.post_rep_test
    ):
        sets.add(HeldOutSet.REAL_POST_REP)
    if sets:
        return Assignment(Split.TEST, frozenset(sets))
    return Assignment(Split.DEV if spk is Split.DEV else Split.TRAIN)


def assign_noise(rules: SplitRules, noises: Iterable[NoiseInfo]) -> dict[str, Split]:
    """Split noise by recording (``group``), never by file: clips cut from one recording stay
    together. Per category, groups are ranked by hash; the first ceil(n*test) are test, the next
    ceil(n*dev) dev. Own recordings are always test."""
    files = list(noises)
    out: dict[str, Split] = {}
    if len({n.id for n in files}) != len(files):
        raise SplitError("duplicate noise ids")
    cat_of: dict[str, str] = {}
    groups: dict[str, set[str]] = defaultdict(set)
    for n in files:
        if cat_of.setdefault(n.group, n.category) != n.category:
            raise SplitError(f"noise group {n.group!r} spans categories")
        if n.source not in rules.always_test_sources:
            groups[n.category].add(n.group)
    split_of: dict[str, Split] = {}
    for cat, gs in groups.items():
        ranked = sorted(gs, key=lambda g: (_u(rules, "noise", g), g))
        n_test = math.ceil(len(ranked) * rules.noise_test)
        n_dev = math.ceil(len(ranked) * rules.noise_dev)
        if len(ranked) - n_test - n_dev < 1:
            raise SplitError(
                f"noise category {cat!r}: {len(ranked)} recordings is too few to split"
            )
        for i, g in enumerate(ranked):
            split_of[g] = (
                Split.TEST if i < n_test else Split.DEV if i < n_test + n_dev else Split.TRAIN
            )
    for n in files:
        out[n.id] = Split.TEST if n.source in rules.always_test_sources else split_of[n.group]
    return out


def assign_mix(clip: Assignment, noise: Split | None) -> Assignment:
    """A mix is train only if both its clip and its noise are train; test if either is test."""
    sets = set(clip.test_sets)
    if noise is Split.TEST:
        sets.add(HeldOutSet.UNSEEN_NOISE)
    if sets or clip.split is Split.TEST:
        return Assignment(Split.TEST, frozenset(sets))
    if Split.DEV in (clip.split, noise):
        return Assignment(Split.DEV)
    return Assignment(Split.TRAIN)


def summary(rules: SplitRules, clips: Sequence[ClipRecord]) -> str:
    """Counts per split and test set, and which speakers are where."""
    a = [assign_clip(rules, c) for c in clips]
    lines = [f"splits v{rules.version} ({rules.salt}), {len(clips)} clips"]
    for s in Split:
        lines.append(f"  {s.value:6} {sum(x.split is s for x in a):5d} clips")
    for t in HeldOutSet:
        if t is not HeldOutSet.UNSEEN_NOISE:
            lines.append(f"  test/{t.value:16} {sum(t in x.test_sets for x in a):5d} clips")
    speakers = sorted({c.speaker for c in clips})
    for s in Split:
        who = [p for p in speakers if speaker_split(rules, p) is s]
        lines.append(f"  {s.value} speakers ({len(who)}): {' '.join(who)}")
    return "\n".join(lines)
