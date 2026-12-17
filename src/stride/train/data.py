"""Training examples for fine-tuning Whisper: pure numpy, deterministic, train split only.

Every example is drawn fresh from (clip, noise file, offset, SNR), seeded by its index, so a
run sees new mixes every step and the same seed always gives the same data. Only clips assigned
to ``train`` and noise recordings assigned to ``train`` are ever used: dev picks settings and
test stays untouched (``bench/splits.toml``).
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import TypeVar

import numpy as np

from stride.bench.clips import ClipRecord
from stride.bench.mix import Audio, MixSpec, render, seed_for
from stride.bench.noise import NoiseRecord
from stride.bench.splits import Split, SplitRules, assign_clip, assign_noise
from stride.stt.base import VOCAB_PROMPT

K = TypeVar("K")

# Accuracy drops as noise gets louder (benchmark), so training leans that way.
# None = the clean clip.
SNR_WEIGHTS: Mapping[float | None, float] = {
    None: 0.10,
    20.0: 0.10,
    10.0: 0.15,
    5.0: 0.20,
    0.0: 0.25,
    -5.0: 0.20,
}
# Crowd and breathing were the hardest on dev; every training category stays in the mix.
CATEGORY_WEIGHTS: Mapping[str, float] = {
    "crowd": 2.0,
    "breathing": 2.0,
    "wind": 1.0,
    "footsteps": 1.0,
    "outdoor": 1.0,
}


@dataclass(frozen=True)
class DataConfig:
    seed: str = "m5"
    p_noise_only: float = 0.10  # target "": learn to say nothing in wind or breathing
    p_prompt: float = 0.5  # the app decodes with the vocabulary prompt; train both ways
    p_replay: float = 0.0  # ordinary speech mixed in, against forgetting (needs a replay pool)
    snr_weights: Mapping[float | None, float] = field(default_factory=lambda: dict(SNR_WEIGHTS))
    category_weights: Mapping[str, float] = field(default_factory=lambda: dict(CATEGORY_WEIGHTS))


@dataclass(frozen=True)
class Example:
    audio: Audio  # 16 kHz float
    text: str  # target transcript, Whisper-style ("Rest 90."); "" for noise only
    prompt: str | None  # previous-text prompt, as faster-whisper's initial_prompt
    clip_id: str | None
    noise_id: str | None
    snr: float | None


def target_text(reference: str) -> str:
    """Whisper writes sentences: capital first letter, closing punctuation. Train on that form
    so a fine-tuned model's output looks like base Whisper's (the parser ignores case)."""
    t = " ".join(reference.split())
    if not t:
        return ""
    t = t[0].upper() + t[1:]
    return t if t[-1] in ".?!" else t + "."


def split_clips(
    clips: Sequence[ClipRecord], rules: SplitRules, split: Split = Split.TRAIN
) -> list[ClipRecord]:
    """Clips assigned to ``split`` (speaker, phrasing and session all agree), with a reference."""
    return [c for c in clips if c.reference and assign_clip(rules, c).split is split]


def split_noise(
    noises: Sequence[NoiseRecord], rules: SplitRules, split: Split = Split.TRAIN
) -> list[NoiseRecord]:
    assigned = assign_noise(rules, noises)
    return [n for n in noises if assigned[n.id] is split]


training_clips = split_clips
training_noise = split_noise


def _weighted(rng: np.random.Generator, weights: Mapping[K, float]) -> K:
    keys = list(weights)
    p = np.array([weights[k] for k in keys], dtype=np.float64)
    return keys[int(rng.choice(len(keys), p=p / p.sum()))]


class Sampler:
    """``example(i)`` is a pure function of (data, config, i)."""

    def __init__(
        self,
        clips: Sequence[ClipRecord],
        audio: Mapping[str, Audio],  # clip id -> 16 kHz clean audio
        noises: Sequence[NoiseRecord],
        noise_audio: Mapping[str, Audio],  # noise id -> 16 kHz audio
        cfg: DataConfig = DataConfig(),
        replay: Sequence[tuple[str, Audio]] = (),  # (transcript, 16 kHz audio): general speech
    ) -> None:
        if cfg.p_replay > 0 and not replay:
            raise ValueError("p_replay > 0 needs a replay pool")
        self.replay = list(replay)
        if not clips:
            raise ValueError("no training clips")
        self.clips = sorted(clips, key=lambda c: c.id)
        self.audio = audio
        self.cfg = cfg
        by_cat: dict[str, list[NoiseRecord]] = defaultdict(list)
        for n in sorted(noises, key=lambda n: n.id):
            if n.category in cfg.category_weights:
                by_cat[n.category].append(n)
        if not by_cat:
            raise ValueError("no training noise in the weighted categories")
        self.by_cat = dict(by_cat)
        self.cat_weights = {c: cfg.category_weights[c] for c in self.by_cat}
        self.noise_audio = noise_audio

    def example(self, i: int) -> Example:
        if self.replay:  # its own generator, so the command examples don't change with it
            r = np.random.default_rng(seed_for("replay", self.cfg.seed, i))
            if r.random() < self.cfg.p_replay:
                return self._replay(r)
        rng = np.random.default_rng(seed_for("train", self.cfg.seed, i))
        clip = self.clips[int(rng.integers(len(self.clips)))]
        prompt = VOCAB_PROMPT if rng.random() < self.cfg.p_prompt else None
        noise_only = rng.random() < self.cfg.p_noise_only
        snr = _weighted(rng, self.cfg.snr_weights)
        if noise_only and snr is None:
            snr = 0.0  # noise only needs some noise
        x = self.audio[clip.id]
        if snr is None:
            return Example(x, target_text(clip.reference or ""), prompt, clip.id, None, None)
        cat = _weighted(rng, self.cat_weights)
        files = self.by_cat[cat]
        noise = files[int(rng.integers(len(files)))]
        n = self.noise_audio[noise.id]
        offset = int(rng.integers(max(1, len(n))))
        spec = MixSpec(clip.id, noise.id, snr, offset)
        mix = render(spec, x, n, with_speech=not noise_only)
        text = "" if noise_only else target_text(clip.reference or "")
        return Example(mix.audio, text, prompt, clip.id, noise.id, snr)

    def _replay(self, rng: np.random.Generator) -> Example:
        """Ordinary speech, mixed with the same noise as the commands (so noise never means
        "this is a command"), prompted as often as commands are (so the prompt doesn't either)."""
        text, x = self.replay[int(rng.integers(len(self.replay)))]
        prompt = VOCAB_PROMPT if rng.random() < self.cfg.p_prompt else None
        snr = _weighted(rng, self.cfg.snr_weights)
        target = target_text(text.lower())
        if snr is None:
            return Example(x, target, prompt, None, None, None)
        cat = _weighted(rng, self.cat_weights)
        files = self.by_cat[cat]
        noise = files[int(rng.integers(len(files)))]
        n = self.noise_audio[noise.id]
        spec = MixSpec("replay", noise.id, snr, int(rng.integers(max(1, len(n)))))
        return Example(render(spec, x, n).audio, target, prompt, None, noise.id, snr)
