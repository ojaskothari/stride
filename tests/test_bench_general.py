from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from stride.bench.general import build, choose, read_manifest, transcripts
from stride.bench.noise import Source


def _fake_librispeech(root: Path) -> None:
    sf = pytest.importorskip("soundfile")
    d = root / "librispeech-test-clean" / "LibriSpeech" / "test-clean" / "1" / "2"
    d.mkdir(parents=True)
    lines = []
    for i, secs in enumerate([2.0, 3.0, 25.0, 4.0]):  # the 25 s one is too long to keep
        uid = f"1-2-{i:04d}"
        sf.write(d / f"{uid}.flac", np.zeros(round(secs * 16000), dtype=np.float32), 16000)
        lines.append(f"{uid} WORDS NUMBER {i}")
    (d / "1-2.trans.txt").write_text("\n".join(lines) + "\n")


def test_choose_is_stable_and_nested() -> None:
    ids = [f"u{i}" for i in range(50)]
    assert choose(ids, 10) == choose(list(reversed(ids)), 10)  # order of input doesn't matter
    assert choose(ids, 5) == choose(ids, 10)[:5]  # a smaller sample is part of a larger one


def test_build_keeps_short_utterances_and_cleans_up(tmp_path: Path) -> None:
    pytest.importorskip("soundfile")  # the [bench] extra; CI installs only [dev]

    def download(src: Source, root: Path) -> tuple[str, int]:
        _fake_librispeech(root)
        return "sha256:x", 8

    kept = build(tmp_path, tmp_path / "m.jsonl", n=3, download=download)
    assert len(kept) == 3
    assert all(u.seconds <= 20 for u in kept)
    assert not (tmp_path / "_src").exists()
    assert read_manifest(tmp_path / "m.jsonl") == kept
    assert all((tmp_path / u.path).exists() for u in kept)


def test_transcripts(tmp_path: Path) -> None:
    _fake_librispeech(tmp_path)
    t = transcripts(tmp_path)
    assert t["1-2-0003"][0] == "WORDS NUMBER 3"


def test_general_wer_and_resume(tmp_path: Path) -> None:
    pytest.importorskip("soundfile")  # the [bench] extra; CI installs only [dev]
    from stride.bench.general import general_wer, transcribe_all

    def download(src: Source, root: Path) -> tuple[str, int]:
        _fake_librispeech(root)
        return "sha256:x", 8

    utts = build(tmp_path, tmp_path / "m.jsonl", n=3, download=download)
    calls: list[int] = []

    def fake(audio: object) -> str:
        calls.append(1)
        return "words number" if len(calls) == 1 else "WORDS NUMBER 3"

    out = transcribe_all(utts, tmp_path, tmp_path / "r.jsonl", fake)
    assert len(calls) == 3
    transcribe_all(utts, tmp_path, out, fake)  # resumes: nothing left to do
    assert len(calls) == 3
    e = general_wer(utts, out, reps=50)
    refs = {u.id: u.text for u in utts}
    assert e.n == 3
    assert 0 < e.value < 1  # the first utterance misses a word, others vary by reference
    assert sorted(refs) == sorted(u.id for u in utts)
