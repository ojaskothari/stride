from __future__ import annotations

import json
import wave
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest

from stride.audio.levels import measure
from stride.bench.clips import (
    ClipError,
    LabelFix,
    apply_fixes,
    audit,
    import_clips,
    load_clip,
    load_fixes,
    read_manifest,
    read_wav,
    write_manifest,
)
from stride.bench.phrases import PhraseGroup, load_phrases
from stride.cli import main

PHRASES = Path(__file__).resolve().parents[1] / "bench" / "phrases.toml"
VERSION, ALL = load_phrases(PHRASES)
BY_ID = {p.id: p for p in ALL}
CORE = next(p for p in ALL if p.group is PhraseGroup.CORE)
OWN = next(p for p in ALL if p.group is PhraseGroup.OWN_WORDS)
SR = 24000


def _tone(seconds: float = 1.0, amp: float = 0.5, sr: int = SR) -> npt.NDArray[np.float64]:
    t = np.arange(int(seconds * sr)) / sr
    out: npt.NDArray[np.float64] = amp * np.sin(2 * np.pi * 440 * t)
    return out


def _speech_like() -> npt.NDArray[np.float64]:
    """A tone with quiet background before and after, like a real clip."""
    bg = np.full(int(0.3 * SR), 1e-3)
    return np.concatenate([bg, _tone(1.0, amp=0.3), bg])


def _write_wav(path: Path, x: npt.NDArray[np.float64], sr: int = SR, width: int = 2) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(width)
        w.setframerate(sr)
        if width == 2:
            w.writeframes(np.clip(np.round(x * 32768), -32768, 32767).astype("<i2").tobytes())
        else:
            w.writeframes(b"\x00" * width * len(x))


def _clip(
    root: Path,
    name: str = f"S07_calm_{CORE.id}",
    x: npt.NDArray[np.float64] | None = None,
    **meta: Any,
) -> Path:
    speaker, _, phrase_id = name.split("_")
    wav = root / speaker / f"{name}.wav"
    _write_wav(wav, _speech_like() if x is None else x)
    sidecar = {
        "name": name,
        "speaker": speaker,
        "phrase_id": phrase_id,
        "phrase_version": VERSION,
        "group": BY_ID[phrase_id].group.value if phrase_id in BY_ID else "core",
        "delivery": "calm",
        "exertion": None,
        "typed_text": None,
        "device_type": "airpods",
        "device_label": "Jane Doe's AirPods",
        "user_agent": "Mozilla/5.0",
        "sample_rate": SR,
        "problems": [],
        "kept_with_problems": False,
        "recorded_at": "2026-11-25T01:42:19.768Z",
    }
    sidecar.update(meta)
    wav.with_suffix(".json").write_text(json.dumps(sidecar), encoding="utf-8")
    return wav


# --- levels -----------------------------------------------------------------------------------


def test_sine_levels() -> None:
    x = _tone(amp=0.5)
    raw = np.round(x * 32768).astype(np.int16)
    lv = measure(x, raw, SR)
    assert lv.peak_dbfs == pytest.approx(-6.02, abs=0.05)
    assert lv.speech_dbfs == pytest.approx(-9.03, abs=0.1)  # sine power = amp^2 / 2
    assert lv.clipped_samples == 0
    assert lv.seconds == 1.0


def test_floor_comes_from_the_quiet_part() -> None:
    x = np.concatenate([np.zeros(SR // 2) + 1e-3, _tone(1.0, amp=0.5)])
    lv = measure(x, np.round(x * 32768).astype(np.int16), SR)
    assert lv.floor_dbfs == pytest.approx(-60.0, abs=0.5)
    assert lv.gap_db > 45


def test_clip_runs_are_counted(tmp_path: Path) -> None:
    x = _tone(amp=0.3)
    x[100:110] = 1.0  # one flat-topped run of 10
    x[500] = -1.0  # one touch
    _write_wav(tmp_path / "a.wav", x)
    f, raw, sr = read_wav(tmp_path / "a.wav")
    lv = measure(f, raw, sr)
    assert lv.clipped_samples == 11
    assert lv.longest_clip_run == 10


def test_only_16_bit_pcm(tmp_path: Path) -> None:
    _write_wav(tmp_path / "a.wav", _tone(), width=3)
    with pytest.raises(ClipError, match="16-bit"):
        read_wav(tmp_path / "a.wav")


# --- one clip ---------------------------------------------------------------------------------


def test_valid_clip(tmp_path: Path) -> None:
    rec = load_clip(_clip(tmp_path), tmp_path, BY_ID, VERSION)
    assert rec.speaker == "S07"
    assert rec.phrase_id == CORE.id
    assert rec.reference == CORE.text
    assert rec.intent["kind"] == CORE.label.kind.value
    assert rec.path == f"S07/S07_calm_{CORE.id}.wav"
    assert rec.recorded_on == "2026-11-25"
    assert len(rec.sha256) == 64
    assert rec.flags == []


def test_own_words_reference_is_what_was_typed(tmp_path: Path) -> None:
    wav = _clip(tmp_path, f"S07_calm_{OWN.id}", typed_text="  gimme another minute ")
    assert load_clip(wav, tmp_path, BY_ID, VERSION).reference == "gimme another minute"


def test_own_words_without_typed_text_is_flagged(tmp_path: Path) -> None:
    rec = load_clip(_clip(tmp_path, f"S07_calm_{OWN.id}"), tmp_path, BY_ID, VERSION)
    assert rec.reference is None
    assert "no_reference" in rec.flags


def test_flags(tmp_path: Path) -> None:
    quiet_noisy_short = _tone(0.3, amp=0.005) + 0.002
    rec = load_clip(_clip(tmp_path, x=quiet_noisy_short), tmp_path, BY_ID, VERSION)
    assert {"quiet", "noisy", "short"} <= set(rec.flags)
    loud = _tone(amp=1.2)
    rec = load_clip(
        _clip(tmp_path, f"S08_calm_{CORE.id}", x=loud, kept_with_problems=True),
        tmp_path,
        BY_ID,
        VERSION,
    )
    assert {"clipped", "kept_with_problems"} <= set(rec.flags)


@pytest.mark.parametrize(
    ("name", "meta", "match"),
    [
        ("S07_calm_z99", {}, "unknown phrase"),
        (f"S07_calm_{CORE.id}", {"phrase_version": VERSION + 1}, "phrase set"),
        (f"S07_calm_{CORE.id}", {"speaker": "S08"}, "speaker"),
        (f"S07_calm_{CORE.id}", {"delivery": "sprinting"}, "delivery"),
        (f"S07_calm_{CORE.id}", {"sample_rate": 48000}, "Hz"),
    ],
)
def test_rejected(tmp_path: Path, name: str, meta: dict[str, Any], match: str) -> None:
    with pytest.raises(ClipError, match=match):
        load_clip(_clip(tmp_path, name, **meta), tmp_path, BY_ID, VERSION)


def test_bad_name_and_missing_sidecar(tmp_path: Path) -> None:
    _write_wav(tmp_path / "hello.wav", _tone())
    with pytest.raises(ClipError, match="clip name"):
        load_clip(tmp_path / "hello.wav", tmp_path, BY_ID, VERSION)
    _write_wav(tmp_path / f"S07_calm_{CORE.id}.wav", _tone())
    with pytest.raises(ClipError, match="missing"):
        load_clip(tmp_path / f"S07_calm_{CORE.id}.wav", tmp_path, BY_ID, VERSION)


# --- folder, manifest, audit ------------------------------------------------------------------


def test_import_collects_errors_and_keeps_going(tmp_path: Path) -> None:
    _clip(tmp_path, f"S07_calm_{CORE.id}")
    _clip(tmp_path, f"S09_calm_{CORE.id}")
    _clip(tmp_path, "S09_calm_z99")
    dupe = tmp_path / "copy" / f"S07_calm_{CORE.id}.wav"
    _write_wav(dupe, _tone())
    dupe.with_suffix(".json").write_text(
        (tmp_path / "S07" / f"S07_calm_{CORE.id}.json").read_text(), encoding="utf-8"
    )
    records, errors = import_clips(tmp_path, ALL, VERSION)
    assert [r.id for r in records] == [f"S07_calm_{CORE.id}", f"S09_calm_{CORE.id}"]
    assert len(errors) == 2
    assert any("duplicate" in e for e in errors)


def test_manifest_round_trip_and_privacy(tmp_path: Path) -> None:
    _clip(tmp_path / "rec", f"S07_calm_{CORE.id}")
    _clip(tmp_path / "rec", f"S07_calm_{OWN.id}", typed_text="one more minute")
    records, _ = import_clips(tmp_path / "rec", ALL, VERSION)
    out = tmp_path / "clips.jsonl"
    write_manifest(records, out)
    assert read_manifest(out) == records
    text = out.read_text(encoding="utf-8")
    assert "Jane" not in text
    assert "Mozilla" not in text
    assert "01:42" not in text  # date only, no time of day


def test_audit_table(tmp_path: Path) -> None:
    _clip(tmp_path, f"S07_calm_{CORE.id}")
    _clip(tmp_path, f"S09_calm_{CORE.id}", x=_tone(amp=1.2))
    records, _ = import_clips(tmp_path, ALL, VERSION)
    text = audit(records)
    assert "S07" in text
    assert "S09" in text
    assert "2 clips, 2 speakers" in text
    assert f"S09_calm_{CORE.id}" in text  # flagged as clipped
    assert "clip_run=" in text


def test_cli_import_and_audit(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    rec = tmp_path / "rec"
    _clip(rec, f"S07_calm_{CORE.id}")
    _clip(rec, "S07_calm_z99")
    out = tmp_path / "m" / "clips.jsonl"
    args = ["--recordings", str(rec), "--phrases", str(PHRASES), "--out", str(out)]
    args += ["--fixes", str(tmp_path / "none.toml")]
    assert main(["bench", "import", *args]) == 0
    assert main(["bench", "import", *args, "--strict"]) == 1
    assert len(read_manifest(out)) == 1
    assert "rejected: S07_calm_z99" in capsys.readouterr().err
    assert main(["bench", "audit", "--manifest", str(out)]) == 0
    assert "1 clips, 1 speakers" in capsys.readouterr().out


# --- label fixes ------------------------------------------------------------------------------


def test_repo_label_fixes_file_is_valid() -> None:
    fixes = load_fixes(PHRASES.parent / "label_fixes.toml")
    assert all(f.reason for f in fixes)


def test_apply_fixes(tmp_path: Path) -> None:
    _clip(tmp_path, f"S07_calm_{CORE.id}")
    _clip(tmp_path, f"S09_calm_{CORE.id}")
    _clip(tmp_path, f"S09_calm_{OWN.id}", typed_text="im with the workout")
    records, _ = import_clips(tmp_path, ALL, VERSION)
    fixes = [
        LabelFix(f"S07_calm_{CORE.id}", "drop", "mic check"),
        LabelFix(f"S09_calm_{OWN.id}", "fix", "typo", reference="I'm done with the workout"),
        LabelFix(f"S09_calm_{CORE.id}", "fix", "unclear", flag="ambiguous"),
    ]
    out, notes = apply_fixes(records, fixes)
    by = {r.id: r for r in out}
    assert f"S07_calm_{CORE.id}" not in by
    own = by[f"S09_calm_{OWN.id}"]
    assert own.reference == "I'm done with the workout"
    assert "label_fixed" in own.flags
    core = by[f"S09_calm_{CORE.id}"]
    assert core.flags == ["ambiguous"]  # tagged only: label unchanged, so not "label_fixed"
    assert core.reference == CORE.text
    assert len(notes) == 3
    with pytest.raises(ClipError, match="don't exist"):
        apply_fixes(records, [LabelFix("S99_calm_r01", "drop", "gone")])


@pytest.mark.parametrize(
    ("text", "match"),
    [
        ('[[fix]]\nid="a"\naction="nuke"\nreason="x"\n', "action"),
        ('[[fix]]\nid="a"\naction="drop"\nreason=" "\n', "reason"),
        ('[[fix]]\nid="a"\naction="fix"\nreason="x"\n', "change something"),
        ('[[fix]]\nid="a"\naction="drop"\nreason="x"\nwho="y"\n', "fix #1"),
        ('[[fix]]\nid="a"\naction="drop"\nreason="x"\n' * 2, "twice"),
    ],
)
def test_bad_fixes_file(tmp_path: Path, text: str, match: str) -> None:
    p = tmp_path / "f.toml"
    p.write_text(text)
    with pytest.raises(ClipError, match=match):
        load_fixes(p)
