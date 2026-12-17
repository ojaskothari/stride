from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

import stride.bench.run as brun
from stride.audio.levels import Levels
from stride.audio.vad import Audio
from stride.bench.clips import ClipRecord
from stride.bench.mix import MixSpec
from stride.bench.noise import NoiseRecord, write_wav16
from stride.bench.run import RunConfig, _Context, done_keys, process, read_results, row_key, select
from stride.bench.specs import MixRow
from stride.stt import Transcript

SR = 16000


def _clip(cid: str, path: str) -> ClipRecord:
    return ClipRecord(
        id=cid,
        speaker=cid[:3],
        session="calm",
        phrase_id="r01",
        phrase_version=1,
        group="core",
        delivery="calm",
        intent={"kind": "start_rest"},
        reference="start my rest",
        exertion=None,
        device_type=None,
        sample_rate=SR,
        path=path,
        sha256="0" * 64,
        recorded_on=None,
        levels=Levels(1.0, -6.0, -20.0, -60.0, 0, 0),
    )


def _row(clip: str, split: str = "test", task: str = "asr", noise: str | None = "n1") -> MixRow:
    spec = MixSpec(clip, noise, 0.0 if noise else None, 100 if noise else 0)
    return MixRow(spec, task, "wind" if noise else None, split, ())


class FakeEnhancer:
    name = "fake"

    def enhance(self, audio: Audio) -> Audio:
        return audio * 0.5


class FakeSTT:
    name = "fake"

    def __init__(self) -> None:
        self.calls = 0

    def transcribe(self, audio: Audio) -> Transcript:
        self.calls += 1
        return Transcript(f"len {len(audio)}", 0.01, -0.3, 0.02)


@pytest.fixture
def ctx(tmp_path: Path) -> _Context:
    rng = np.random.default_rng(0)
    rec, noise_root = tmp_path / "rec", tmp_path / "noise"
    clips = {}
    for cid in ("S07_calm_r01", "S05_calm_r01", "S03_calm_r01"):
        p = f"{cid[:3]}/{cid}.wav"
        speech = 0.2 * np.sin(np.arange(SR) / 3)
        write_wav16(rec / p, np.concatenate([np.full(4000, 1e-3), speech, np.full(4000, 1e-3)]))
        clips[cid] = _clip(cid, p)
    write_wav16(noise_root / "n1.wav", rng.normal(0, 0.05, 3 * SR))
    noises = {"n1": NoiseRecord("n1", "wind", "src", "src:g", "CC0", "n1", "0", "n1.wav", 3.0)}
    return _Context(clips, noises, rec, noise_root, FakeEnhancer(), FakeSTT())


def test_config_key() -> None:
    assert RunConfig("base.en").key == "base.en__none__prompt__beam5"
    assert RunConfig("tiny.en", "rnnoise", prompt=False).key == "tiny.en__rnnoise__noprompt__beam5"
    # a different decoder setting is a different result file, never mixed with the default
    assert RunConfig("ft-x", allow_blank=True).key == "ft-x__none__prompt__beam5__blank"


def test_select_filters_and_samples_whole_clips() -> None:
    rows = [_row(f"S{i:02d}_calm_r01", noise=n) for i in range(200) for n in ("n1", None)]
    rows += [_row("S99_calm_r01", split="dev"), _row("S98_calm_r01", task="endpoint")]
    assert len(select(rows, split="test")) == 400
    assert all(r.split == "dev" for r in select(rows, split="dev"))
    assert select(rows, task="endpoint")[0].task == "endpoint"
    half = select(rows, split="test", sample=0.5)
    quarter = select(rows, split="test", sample=0.25)
    assert 140 < len(half) < 260
    assert {row_key(r) for r in quarter} <= {row_key(r) for r in half}  # nested
    kept = {r.spec.clip_id for r in half}
    assert all((r.spec.clip_id in kept) == (r in half) for r in rows if r.split == "test")
    assert select(rows, split="test", sample=0.5) == half  # stable
    with pytest.raises(ValueError, match="sample"):
        select(rows, sample=0)


def test_process_renders_enhances_and_transcribes(ctx: _Context) -> None:
    res = process(ctx, _row("S07_calm_r01"))
    assert res["mix"] == "S07_calm_r01__n1@100__+0dB/asr"
    assert res["text"] == f"len {SR + 8000}"
    assert res["audio_s"] == 1.5
    assert res["avg_logprob"] == -0.3


def test_run_saves_and_resumes(
    ctx: _Context, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stt = FakeSTT()
    ctx.stt = stt

    def fake_init(*_: object) -> None:
        brun._CTX = ctx

    monkeypatch.setattr(brun, "_init_worker", fake_init)
    rows = [_row("S07_calm_r01"), _row("S05_calm_r01", split="dev"), _row("S03_calm_r01")]
    cfg = RunConfig("tiny.en")
    seen: list[tuple[int, int]] = []

    def go(rs: list[MixRow]) -> Path:
        return brun.run(
            cfg,
            rs,
            tmp_path / "results",
            clips=Path(),
            noise=Path(),
            recordings=Path(),
            noise_root=Path(),
            workers=1,
            progress=lambda i, n, _t: seen.append((i, n)),
        )

    path = go(rows[:2])
    assert stt.calls == 2
    assert done_keys(path) == {row_key(r) for r in rows[:2]}
    path = go(rows)  # only the new mix is computed
    assert stt.calls == 3
    assert seen[-1] == (1, 1)
    assert set(read_results(path)) == {row_key(r) for r in rows}
    meta = [json.loads(x) for x in (path.parent / f"{cfg.key}.meta.jsonl").read_text().splitlines()]
    assert [m["mixes"] for m in meta] == [2, 1]
    assert meta[0]["config"]["stt"] == "tiny.en"
    go(rows)  # nothing left to do: no new meta line
    assert stt.calls == 3
    assert len((path.parent / f"{cfg.key}.meta.jsonl").read_text().splitlines()) == 2
