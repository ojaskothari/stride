import wave
from pathlib import Path

import numpy as np
import pytest

from stride.bench.natural import NaturalError, build, load_labels, read_manifest, write_manifest

LABELS = """
version = 1
speaker = "S01"
session = "batch"
device = "phone"

[[clip]]
id = "S01_natural_a"
said = "start my rest"
intent = { kind = "start_rest" }

[[clip]]
id = "S01_natural_b"
said = "how fast was that last rep"
intent = { kind = "unknown" }
note = "no command for this"
"""


def _wav(path: Path, seconds: float, sr: int = 48000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    x = (0.1 * np.sin(np.arange(int(seconds * sr)) / 10) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(x.tobytes())


def test_build_and_roundtrip(tmp_path: Path) -> None:
    (tmp_path / "labels.toml").write_text(LABELS)
    _wav(tmp_path / "audio/S01/S01_natural_a.wav", 1.5)
    _wav(tmp_path / "audio/S01/S01_natural_b.wav", 2.0)
    clips = build(tmp_path / "labels.toml", tmp_path / "audio")
    assert [c.id for c in clips] == ["S01_natural_a", "S01_natural_b"]
    a, b = clips
    assert (a.speaker, a.session, a.device, a.delivery) == ("S01", "batch", "phone", "post_rep")
    assert a.intent == {"kind": "start_rest"}
    assert a.seconds == 1.5
    assert a.sample_rate == 48000
    assert b.note == "no command for this"
    assert b.path == "S01/S01_natural_b.wav"
    write_manifest(clips, tmp_path / "m.jsonl")
    assert read_manifest(tmp_path / "m.jsonl") == clips


def test_missing_audio_is_an_error(tmp_path: Path) -> None:
    (tmp_path / "labels.toml").write_text(LABELS)
    with pytest.raises(NaturalError, match="missing"):
        build(tmp_path / "labels.toml", tmp_path / "audio")


@pytest.mark.parametrize(
    ("clip", "why"),
    [
        ('id = "x"\nsaid = "go"\nintent = { kind = "teleport" }', "bad intent"),
        ('id = "x"\nsaid = " "\nintent = { kind = "go" }', "empty"),
    ],
)
def test_bad_labels_are_rejected(tmp_path: Path, clip: str, why: str) -> None:
    p = tmp_path / "labels.toml"
    p.write_text(f'speaker = "S01"\nsession = "s"\ndevice = "d"\n[[clip]]\n{clip}\n')
    with pytest.raises(NaturalError, match=why):
        load_labels(p)


def test_duplicate_ids_are_rejected(tmp_path: Path) -> None:
    p = tmp_path / "labels.toml"
    clip = '[[clip]]\nid = "x"\nsaid = "go"\nintent = { kind = "go" }\n'
    p.write_text(f'speaker = "S01"\nsession = "s"\ndevice = "d"\n{clip}{clip}')
    with pytest.raises(NaturalError, match="twice"):
        load_labels(p)


def test_real_labels_file_is_valid() -> None:
    labels = load_labels(Path("bench/natural_labels.toml"))
    assert labels
    assert all(lab["speaker"] == "S01" for lab in labels)


def test_score_counts_non_commands_and_wer() -> None:
    from stride.bench.natural import NaturalClip, score
    from stride.intent import parse

    def clip(cid: str, said: str, kind: str) -> NaturalClip:
        return NaturalClip(
            cid, "S01", "s", "d", said, {"kind": kind}, None, f"{cid}.wav", "", 1.0, 16000
        )

    clips = [
        clip("a", "start my rest", "start_rest"),
        clip("b", "how fast was that last rep", "unknown"),
        clip("c", "end my rest", "stop"),
    ]
    heard = {"a": "Start my rest.", "b": "Stop.", "c": "End my rest."}
    s, rows = score(clips, heard, parse)
    assert [r["correct"] for r in rows] == [True, False, True]
    assert s.n == 3
    assert s.words == 3 + 6 + 3
    assert s.word_errors == 0 + 6 + 0
