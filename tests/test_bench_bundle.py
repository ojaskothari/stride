from __future__ import annotations

import tarfile
from dataclasses import replace
from pathlib import Path

from stride.bench.clips import write_manifest
from stride.bench.noise import NoiseRecord
from stride.bench.noise import write_manifest as write_noise
from stride.bench.splits import Split, assign_noise, load_rules
from stride.cli import main
from test_train_data import CLIPS

RULES = Path(__file__).resolve().parents[1] / "bench" / "splits.toml"


def test_bundle_has_train_and_dev_audio_only(tmp_path: Path) -> None:
    rec, nroot = tmp_path / "rec", tmp_path / "noise"
    clips = [replace(c, path=f"{c.speaker}/{c.id}.wav") for c in CLIPS]
    noises = [
        NoiseRecord(
            f"wind-{g}", "wind", "src", f"src:w{g}", "CC0", f"w{g}", "0", f"16k/w{g}.wav", 2.0
        )
        for g in range(10)
    ]
    for c in clips:
        (rec / c.path).parent.mkdir(parents=True, exist_ok=True)
        (rec / c.path).write_bytes(b"x")
    for n in noises:
        (nroot / n.path).parent.mkdir(parents=True, exist_ok=True)
        (nroot / n.path).write_bytes(b"x")
    write_manifest(clips, tmp_path / "clips.jsonl")
    write_noise(noises, tmp_path / "noise.jsonl")
    out = tmp_path / "b.tar.gz"
    args = ["bench", "bundle", "--out", str(out), "--splits", str(RULES)]
    args += ["--manifest", str(tmp_path / "clips.jsonl"), "--noise", str(tmp_path / "noise.jsonl")]
    args += ["--recordings", str(rec), "--noise-root", str(nroot)]
    assert main(args) == 0
    with tarfile.open(out) as tar:
        names = tar.getnames()
    assert "bench/data/recordings/S07/S07_calm_r01.wav" in names  # train
    assert "bench/data/recordings/S05/S05_calm_r01.wav" in names  # dev
    assert not any("/S03/" in n for n in names)  # test speaker
    assert not any("h01" in n for n in names)  # held-out phrasing
    split = assign_noise(load_rules(RULES), noises)
    for n in noises:
        inside = f"bench/data/noise/{n.path}" in names
        assert inside == (split[n.id] is not Split.TEST)
