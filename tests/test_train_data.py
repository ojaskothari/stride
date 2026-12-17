from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np

from stride.audio.levels import Levels
from stride.bench.clips import ClipRecord
from stride.bench.noise import NoiseRecord
from stride.bench.splits import Split, assign_noise, load_rules
from stride.train.data import (
    DataConfig,
    Sampler,
    target_text,
    training_clips,
    training_noise,
)

RULES = load_rules(Path(__file__).resolve().parents[1] / "bench" / "splits.toml")
TRAIN, DEV, TEST = "S07", "S05", "S03"  # frozen assignments (see test_bench_specs)


def _clip(speaker: str, phrase: str = "r01", group: str = "core") -> ClipRecord:
    return ClipRecord(
        id=f"{speaker}_calm_{phrase}",
        speaker=speaker,
        session="calm",
        phrase_id=phrase,
        phrase_version=1,
        group=group,
        delivery="calm",
        intent={"kind": "start_rest"},
        reference="start my rest",
        exertion=None,
        device_type=None,
        sample_rate=16000,
        path="x.wav",
        sha256="0" * 64,
        recorded_on=None,
        levels=Levels(1.0, -6.0, -20.0, -60.0, 0, 0),
    )


def _noises() -> list[NoiseRecord]:
    return [
        NoiseRecord(f"{c}-{g}", c, "src", f"src:{c}{g}", "CC0", f"{c}-{g}", "0", "x.wav", 2.0)
        for c in ("crowd", "wind", "breathing")
        for g in range(10)
    ]


CLIPS = [_clip(TRAIN), _clip(TRAIN, "a01"), _clip(DEV), _clip(TEST), _clip(TRAIN, "h01", "heldout")]
NOISES = _noises()


def _sampler(cfg: DataConfig | None = None) -> Sampler:
    rng = np.random.default_rng(0)
    clips = training_clips(CLIPS, RULES)
    t = np.arange(16000) / 16000
    audio = {
        c.id: np.concatenate([np.zeros(4000), 0.1 * np.sin(2 * np.pi * 200 * t)]) for c in clips
    }
    noise = training_noise(NOISES, RULES)
    naudio = {n.id: rng.normal(0, 0.05, 32000) for n in noise}
    return Sampler(clips, audio, noise, naudio, cfg or DataConfig())


def test_only_train_split_data() -> None:
    assert {c.id for c in training_clips(CLIPS, RULES)} == {
        f"{TRAIN}_calm_r01",
        f"{TRAIN}_calm_a01",
    }
    split = assign_noise(RULES, NOISES)
    assert all(split[n.id] is Split.TRAIN for n in training_noise(NOISES, RULES))
    s = _sampler()
    for i in range(200):
        e = s.example(i)
        assert e.clip_id in {f"{TRAIN}_calm_r01", f"{TRAIN}_calm_a01"}
        assert e.noise_id is None or split[e.noise_id] is Split.TRAIN


def test_deterministic_per_index() -> None:
    a, b = _sampler(), _sampler()
    for i in (0, 7, 123):
        x, y = a.example(i), b.example(i)
        assert np.array_equal(x.audio, y.audio)
        assert (x.text, x.prompt, x.noise_id, x.snr) == (y.text, y.prompt, y.noise_id, y.snr)


def test_noise_only_examples_have_empty_targets() -> None:
    s = _sampler(DataConfig(p_noise_only=1.0))
    for i in range(30):
        e = s.example(i)
        assert e.text == ""
        assert e.snr is not None


def test_mix_follows_the_weights() -> None:
    s = _sampler()
    ex = [s.example(i) for i in range(2000)]
    empty = sum(e.text == "" for e in ex) / len(ex)
    prompted = sum(e.prompt is not None for e in ex) / len(ex)
    assert 0.07 < empty < 0.13
    assert 0.45 < prompted < 0.55
    snrs = Counter(e.snr for e in ex)
    assert snrs[0.0] > snrs[20.0]  # leans toward loud noise


def test_target_text() -> None:
    assert target_text("start my rest") == "Start my rest."
    assert target_text("how much time left?") == "How much time left?"
    assert target_text("8 by 300, 90 rest") == "8 by 300, 90 rest."
    assert target_text("  ") == ""


def test_replay_mixes_in_general_speech_without_changing_command_examples() -> None:
    import pytest

    base = _sampler()
    pool = [
        ("HE GAVE WAY TO THE OTHERS", np.zeros(16000)),
        ("AND THE DEATH OF WHICH", np.zeros(8000)),
    ]
    s = Sampler(
        base.clips,
        base.audio,
        [n for f in base.by_cat.values() for n in f],
        base.noise_audio,
        DataConfig(p_replay=0.3),
        pool,
    )
    ex = [s.example(i) for i in range(1000)]
    replays = [e for e in ex if e.clip_id is None]  # every command example has its clip
    assert 0.25 < len(replays) / len(ex) < 0.35
    assert {e.text for e in replays} <= {"He gave way to the others.", "And the death of which."}
    for i in range(200):  # command examples are exactly what they were without replay
        e = s.example(i)
        if e.clip_id is not None:
            assert e.text == base.example(i).text
    with pytest.raises(ValueError, match="replay pool"):
        Sampler(base.clips, base.audio, [], base.noise_audio, DataConfig(p_replay=0.3))
