from __future__ import annotations

from collections import Counter
from pathlib import Path

import pytest

from stride.audio.levels import Levels
from stride.bench.clips import ClipRecord
from stride.bench.noise import NoiseRecord
from stride.bench.specs import (
    ENDPOINT_SNRS,
    NOISE_ONLY_SNRS,
    SNRS,
    MixRow,
    grid_summary,
    make_grid,
    read_grid,
    write_grid,
)
from stride.bench.splits import Split, assign_noise, load_rules, speaker_split

RULES = load_rules(Path(__file__).resolve().parents[1] / "bench" / "splits.toml")
# From the frozen split: S07 train, S05 dev, S03 test.
TRAIN, DEV, TEST = "S07", "S05", "S03"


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
        path=f"{speaker}/{speaker}_calm_{phrase}.wav",
        sha256="0" * 64,
        recorded_on=None,
        levels=Levels(1.0, -6.0, -20.0, -60.0, 0, 0),
    )


def _noises() -> list[NoiseRecord]:
    out = []
    for cat in ("wind", "crowd"):
        for g in range(8):
            for k in range(2):
                nid = f"{cat}-{g}-{k}"
                out.append(
                    NoiseRecord(
                        nid, cat, "src", f"src:{cat}{g}", "CC0", nid, "0", f"{nid}.wav", 5.0
                    )
                )
    return out


CLIPS = [_clip(TRAIN), _clip(DEV), _clip(TEST), _clip(TRAIN, "h01", group="heldout")]
NOISES = _noises()
NOISE_SPLIT = assign_noise(RULES, NOISES)


def test_frozen_speakers_used_here() -> None:
    assert speaker_split(RULES, TRAIN) is Split.TRAIN
    assert speaker_split(RULES, DEV) is Split.DEV
    assert speaker_split(RULES, TEST) is Split.TEST


def test_no_leaks_into_training() -> None:
    rows = make_grid(CLIPS, NOISES, RULES)
    for r in rows:
        if r.split == "train":
            assert r.spec.clip_id.startswith(TRAIN)
            assert "h01" not in r.spec.clip_id  # heldout phrasing never trains
            assert r.spec.noise_id is None or NOISE_SPLIT[r.spec.noise_id] is Split.TRAIN
            assert r.task == "asr"
        if r.spec.noise_id and NOISE_SPLIT[r.spec.noise_id] is Split.TEST:
            assert r.split == "test"
            assert "unseen_noise" in r.test_sets
        if r.split == "dev":
            assert r.spec.noise_id is None or NOISE_SPLIT[r.spec.noise_id] is Split.DEV


def test_counts() -> None:
    rows = make_grid(CLIPS, NOISES, RULES)
    by = Counter((r.spec.clip_id, r.task) for r in rows)
    cats, n, e = 2, len(SNRS), len(ENDPOINT_SNRS)
    assert by[(f"{TRAIN}_calm_r01", "asr")] == 1 + 2 * cats * n  # clean, train noise, test noise
    assert by[(f"{TRAIN}_calm_r01", "endpoint")] == cats * e
    assert by[(f"{DEV}_calm_r01", "asr")] == 1 + cats * n
    assert by[(f"{DEV}_calm_r01", "endpoint")] == cats * e
    assert by[(f"{TEST}_calm_r01", "asr")] == 1 + 2 * cats * n
    assert by[(f"{TEST}_calm_r01", "endpoint")] == cats * e


def test_endpoint_mixes_are_padded_and_never_train() -> None:
    for r in make_grid(CLIPS, NOISES, RULES):
        if r.task == "endpoint":
            assert r.split != "train"
            assert r.spec.lead_s > 0
            assert r.spec.tail_s > 0
        else:
            assert r.spec.lead_s == r.spec.tail_s == 0


def test_deterministic_and_round_trip(tmp_path: Path) -> None:
    def key(r: MixRow) -> tuple[str, str]:
        return (r.spec.id, r.task)

    a = make_grid(CLIPS, NOISES, RULES)
    b = make_grid(list(reversed(CLIPS)), list(reversed(NOISES)), RULES)
    assert sorted(a, key=key) == sorted(b, key=key)  # input order doesn't change any choice
    p = tmp_path / "mixes.jsonl"
    write_grid(a, p)
    assert read_grid(p) == a


def test_offsets_fit_the_noise_file() -> None:
    for r in make_grid(CLIPS, NOISES, RULES):
        if r.spec.noise_id:
            assert 0 <= r.spec.noise_offset < 5 * 16000


def test_summary_mentions_every_split() -> None:
    text = grid_summary(make_grid(CLIPS, NOISES, RULES))
    for k in ("train", "dev", "test", "test/unseen_noise", "test/unseen_phrasing"):
        assert k in text


def test_choices_spread_over_recordings() -> None:
    clips = [_clip(TRAIN, f"r{i:02d}") for i in range(1, 40)]
    used = {
        r.spec.noise_id
        for r in make_grid(clips, NOISES, RULES)
        if r.split == "train" and r.spec.noise_id
    }
    train_files = {n.id for n in NOISES if NOISE_SPLIT[n.id] is Split.TRAIN}
    assert len(used) >= 0.75 * len(train_files)


@pytest.mark.parametrize("snr", SNRS)
def test_every_snr_present(snr: float) -> None:
    assert any(r.spec.snr_db == snr for r in make_grid(CLIPS, NOISES, RULES))


def test_cli_grid_and_listen(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    import json
    import wave

    import numpy as np

    from stride.bench.noise import write_manifest as write_noise
    from stride.bench.noise import write_wav16
    from stride.cli import main

    rng = np.random.default_rng(0)
    rec = tmp_path / "rec"
    for spk in (TRAIN, DEV, TEST):
        name = f"{spk}_calm_r01"
        (rec / spk).mkdir(parents=True)
        x = np.concatenate(
            [np.full(4000, 1e-3), 0.2 * np.sin(np.arange(16000) / 3), np.full(4000, 1e-3)]
        )
        with wave.open(str(rec / spk / f"{name}.wav"), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(16000)
            w.writeframes((x * 32767).astype("<i2").tobytes())
        meta = {
            "name": name,
            "speaker": spk,
            "phrase_id": "r01",
            "phrase_version": 1,
            "delivery": "calm",
        }
        (rec / spk / f"{name}.json").write_text(json.dumps(meta))
    noise_root = tmp_path / "noise"
    for n in NOISES:
        write_wav16(noise_root / n.path, rng.normal(0, 0.05, 5 * 16000))
    m = tmp_path / "m"
    write_noise(NOISES, m / "noise.jsonl")
    phrases = Path(__file__).resolve().parents[1] / "bench" / "phrases.toml"
    assert (
        main(
            [
                "bench",
                "import",
                "--recordings",
                str(rec),
                "--phrases",
                str(phrases),
                "--out",
                str(m / "clips.jsonl"),
                "--fixes",
                str(tmp_path / "none.toml"),
            ]
        )
        == 0
    )
    assert (
        main(
            [
                "bench",
                "grid",
                "--manifest",
                str(m / "clips.jsonl"),
                "--noise",
                str(m / "noise.jsonl"),
                "--out",
                str(m / "mixes.jsonl"),
            ]
        )
        == 0
    )
    out = tmp_path / "listen"
    args = [
        "bench",
        "listen",
        "-n",
        "4",
        "--task",
        "endpoint",
        "--out",
        str(out),
        "--grid",
        str(m / "mixes.jsonl"),
    ]
    args += ["--manifest", str(m / "clips.jsonl"), "--noise", str(m / "noise.jsonl")]
    args += ["--recordings", str(rec), "--noise-root", str(noise_root)]
    assert main(args) == 0
    wavs = sorted(out.glob("*.wav"))
    assert len(wavs) == 4
    with wave.open(str(wavs[0])) as w:
        assert w.getnframes() == 24000 + 2 * 16000  # clip + 0.5 s lead + 1.5 s tail
    assert "speech 0.7" in capsys.readouterr().out


def test_noise_only_mixes_dev_and_test_only() -> None:
    rows = make_grid(CLIPS, NOISES, RULES)
    noise = [r for r in rows if r.task == "noise"]
    assert {r.split for r in noise} == {"dev", "test"}
    assert all(r.spec.snr_db in NOISE_ONLY_SNRS for r in noise)
    by = Counter(r.spec.clip_id for r in noise)
    assert by[f"{DEV}_calm_r01"] == by[f"{TEST}_calm_r01"] == 2 * len(NOISE_ONLY_SNRS)
    assert by[f"{TRAIN}_calm_r01"] == 0
    for r in noise:  # dev noise for dev, test noise for test
        assert NOISE_SPLIT[r.spec.noise_id or ""].value == r.split
