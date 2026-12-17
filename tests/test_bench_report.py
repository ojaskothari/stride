from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from stride.audio.levels import Levels
from stride.bench.clips import ClipRecord
from stride.bench.mix import MixSpec
from stride.bench.report import (
    accuracy,
    paired_vs,
    parser_ceiling,
    report,
    score,
    wer_estimate,
)
from stride.bench.run import row_key
from stride.bench.specs import MixRow


def _clip(cid: str, ref: str, intent: dict[str, object], group: str = "core") -> ClipRecord:
    return ClipRecord(
        id=cid,
        speaker=cid[:3],
        session="calm",
        phrase_id=cid.split("_")[-1],
        phrase_version=1,
        group=group,
        delivery="calm",
        intent=intent,
        reference=ref,
        exertion=None,
        device_type=None,
        sample_rate=16000,
        path="x.wav",
        sha256="0" * 64,
        recorded_on=None,
        levels=Levels(1.0, -6.0, -20.0, -60.0, 0, 0),
    )


CLIPS = {
    c.id: c
    for c in (
        _clip("S05_calm_r01", "start my rest", {"kind": "start_rest"}),
        _clip("S06_calm_r04", "rest 90", {"kind": "start_rest", "seconds": 90}),
        _clip("S06_calm_n03", "nice run", {"kind": "unknown"}),
    )
}


def _row(clip: str, snr: float | None, cat: str | None = "wind") -> MixRow:
    spec = MixSpec(clip, "n1" if snr is not None else None, snr, 0)
    return MixRow(spec, "asr", cat if snr is not None else None, "dev", ())


ROWS = [_row(c, snr) for c in CLIPS for snr in (None, 10.0, -5.0)]


def _results(path: Path, texts: dict[str, str]) -> Path:
    lines = [
        json.dumps({"mix": k, "text": t, "stt_s": 0.5, "audio_s": 2.0, "enhance_s": 0.0})
        for k, t in texts.items()
    ]
    path.write_text("\n".join(lines) + "\n")
    return path


def _texts(fail_at: float | None = -5.0) -> dict[str, str]:
    good = {
        "S05_calm_r01": "Start my rest.",
        "S06_calm_r04": "Rest 90.",
        "S06_calm_n03": "Nice run.",
    }
    out = {}
    for r in ROWS:
        failed = (
            fail_at is not None and r.spec.snr_db == fail_at and r.spec.clip_id != "S06_calm_n03"
        )
        out[row_key(r)] = "" if failed else good[r.spec.clip_id]
    return out


def test_score(tmp_path: Path) -> None:
    texts = _texts()
    texts["S99_calm_r01__none@0__clean/asr"] = "not in the grid"  # ignored
    scored = score(_results(tmp_path / "a.jsonl", texts), ROWS, CLIPS)
    assert len(scored) == 9
    by_mix = {s.mix: s for s in scored}
    clean = by_mix[row_key(ROWS[0])]
    assert clean.correct
    assert (clean.errors, clean.words, clean.snr) == (0, 3, None)
    lost = by_mix[row_key(_row("S06_calm_r04", -5.0))]
    assert not lost.correct
    assert lost.errors == 2  # "rest 90" deleted
    assert by_mix[row_key(_row("S06_calm_n03", -5.0))].correct  # silence on a non-command is right


def test_accuracy_and_wer(tmp_path: Path) -> None:
    scored = score(_results(tmp_path / "a.jsonl", _texts()), ROWS, CLIPS)
    acc = accuracy(scored, reps=200)
    assert acc.value == pytest.approx(7 / 9)
    assert acc.clusters == 3
    w = wer_estimate(scored, reps=200)
    assert w.value == pytest.approx(5 / 21)  # 3+2 deleted words over 3x(3+2+2) reference words
    assert w.low <= w.value <= w.high


def test_paired_vs(tmp_path: Path) -> None:
    a = score(_results(tmp_path / "a.jsonl", _texts()), ROWS, CLIPS)
    b = score(_results(tmp_path / "b.jsonl", _texts(fail_at=None)), ROWS, CLIPS)
    d = paired_vs(a, b, reps=200)
    assert d is not None
    assert d.value == pytest.approx(2 / 9)
    assert paired_vs(a, [], reps=10) is None


def test_parser_ceiling() -> None:
    assert parser_ceiling(CLIPS.values()) == 1.0
    odd = replace(CLIPS["S05_calm_r01"], reference="could you maybe time me")
    assert parser_ceiling([odd, CLIPS["S06_calm_r04"]]) == 0.5


def test_report_markdown(tmp_path: Path) -> None:
    a = score(_results(tmp_path / "a.jsonl", _texts()), ROWS, CLIPS)
    b = score(_results(tmp_path / "b.jsonl", _texts(fail_at=None)), ROWS, CLIPS)
    text = report({"base": a, "better": b}, "base", list(CLIPS.values()), "dev", reps=100)
    assert "# Benchmark: dev split" in text
    assert "| `base` | 77.8" in text
    assert "| `better` | 100.0" in text
    assert "+22.2" in text
    assert "| clean | +20 dB | +10 dB | +5 dB | +0 dB | -5 dB |" in text
    assert "| wind |" in text
    assert "Parser ceiling (perfect transcripts): 100.0%" in text


def test_cli_report(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from stride.bench.clips import write_manifest
    from stride.bench.specs import write_grid
    from stride.cli import main

    write_grid(ROWS, tmp_path / "mixes.jsonl")
    write_manifest(CLIPS.values(), tmp_path / "clips.jsonl")
    res = tmp_path / "results"
    res.mkdir()
    _results(res / "base.jsonl", _texts())
    (res / "base.meta.jsonl").write_text("{}\n")  # metadata files are skipped
    args = ["bench", "report", "--results", str(res), "--baseline", "base"]
    args += ["--grid", str(tmp_path / "mixes.jsonl"), "--manifest", str(tmp_path / "clips.jsonl")]
    args += ["--out", str(tmp_path / "dev.md")]
    assert main(args) == 0
    assert "| `base` | 77.8" in (tmp_path / "dev.md").read_text()
    assert main([*args[:2], "--split", "test", *args[2:]]) == 2  # nothing scored for test
    assert "no test results" in capsys.readouterr().err


def test_chart(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    from stride.bench.charts import accuracy_vs_snr, parse_key, spread

    a = score(_results(tmp_path / "a.jsonl", _texts()), ROWS, CLIPS)
    cfgs = {"base.en__none__prompt__beam5": a, "base.en__rnnoise__prompt__beam5": a}
    png = accuracy_vs_snr(cfgs, tmp_path / "c.png", "t", reps=20)
    assert png.read_bytes()[:4] == b"\x89PNG"
    assert parse_key("tiny.en__deepfilternet__noprompt__beam5") == (
        "tiny.en",
        "deepfilternet",
        "noprompt",
    )
    assert spread([(50.0, "a"), (48.0, "b"), (90.0, "c")], 6.0) == [
        (48.0, "b"),
        (54.0, "a"),
        (90.0, "c"),
    ]


def test_readme_figures(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    from stride.bench.charts import effects, endpoint_bars, noise_curve
    from stride.bench.score import Estimate

    a = score(_results(tmp_path / "a.jsonl", _texts()), ROWS, CLIPS)
    b = score(_results(tmp_path / "b.jsonl", _texts(fail_at=5.0)), ROWS, CLIPS)
    pngs = [
        noise_curve([("stride", a), ("whisper", b)], tmp_path / "h.png", "t", reps=20),
        effects(
            [
                ("helps", Estimate(0.05, 0.02, 0.08, 10, 3)),
                ("hurts", Estimate(-0.07, -0.1, -0.03, 10, 3)),
            ],
            tmp_path / "e.png",
            "t",
        ),
        endpoint_bars(
            [("fast", Estimate(0.4, 0.35, 0.45, 9, 3), Estimate(0.85, 0.8, 0.9, 9, 3))],
            tmp_path / "p.png",
            "t",
        ),
    ]
    assert all(p.read_bytes()[:4] == b"\x89PNG" for p in pngs)


def test_false_triggers(tmp_path: Path) -> None:
    from stride.bench.mix import MixSpec
    from stride.bench.report import false_trigger_section, score_noise, trigger_rate

    rows = [
        MixRow(MixSpec("S05_calm_a", f"n{i}", 0.0, i), "noise", "wind", "dev", ()) for i in range(4)
    ]
    path = tmp_path / "r.jsonl"
    texts = ["", "Stop.", "Thank you.", ""]
    path.write_text(
        "".join(
            json.dumps({"mix": row_key(r), "text": t, "stt_s": 0.1, "audio_s": 1.0}) + "\n"
            for r, t in zip(rows, texts, strict=True)
        )
    )
    items = score_noise(path, rows)
    assert [s.triggered for s in items] == [False, True, False, False]
    assert trigger_rate(items, reps=50).value == pytest.approx(0.25)
    text = false_trigger_section({"base": items}, reps=50)
    assert "| `base` | 25.0" in text
    assert "| 50.0 |" in text  # any words: 2 of 4
