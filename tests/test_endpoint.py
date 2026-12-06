from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from stride.audio.endpoint import SILERO_WINDOW_S as W
from stride.audio.endpoint import SpeechTracker
from stride.audio.levels import Levels
from stride.audio.vad import Audio
from stride.bench.clips import ClipRecord
from stride.bench.endpoint import (
    Outcome,
    command_complete,
    energy,
    is_complete,
    score_endpoints,
    silero,
    summary,
    to_json,
)
from stride.bench.mix import MixSpec
from stride.bench.run import row_key
from stride.bench.specs import MixRow

CLIPS = {
    "S05_calm_r01": ClipRecord(
        id="S05_calm_r01",
        speaker="S05",
        session="calm",
        phrase_id="r01",
        phrase_version=1,
        group="core",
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
}

SR = 16_000
STT = 0.5


def probs(speech: list[tuple[float, float]], total: float) -> list[float]:
    """Speech probability per Silero window: 0.9 inside the given spans, 0.05 elsewhere."""
    n = round(total / W)
    out = []
    for i in range(n):
        t = (i + 0.5) * W
        out.append(0.9 if any(a <= t < b for a, b in speech) else 0.05)
    return out


def silence(total: float) -> Audio:
    return np.zeros(round(total * SR), dtype=np.float32)


class say:
    """A fake recognizer that always hears ``text``."""

    def __init__(self, text: str) -> None:
        self.text = text
        self.calls = 0

    def __call__(self, a: Audio) -> str:
        self.calls += 1
        return self.text


def test_tracker_hysteresis() -> None:
    tr = SpeechTracker()
    assert not tr.push(0.4, W)  # below threshold, not yet speaking
    assert tr.push(0.6, 2 * W)
    assert tr.push(0.4, 3 * W)  # above neg_threshold while speaking: still speech
    assert not tr.push(0.2, 4 * W)
    assert tr.onset == pytest.approx(W)
    assert tr.silence_s(5 * W) == pytest.approx(2 * W)


def test_silero_ends_after_the_wait() -> None:
    p = probs([(0.5, 1.5)], 3.5)
    o = silero("s", p, silence(3.5), say("stop"), STT, 0.6)
    assert o.t_done == pytest.approx(1.5 + 0.6, abs=W + 1e-9)
    assert o.t_done is not None
    assert o.t_ready == pytest.approx(o.t_done + STT)
    assert o.kept[0] == pytest.approx(0.5 - 0.3, abs=W)
    assert o.kept[1] == pytest.approx(1.5 + 0.2, abs=W)


def test_silero_held_open_when_speech_never_stops() -> None:
    o = silero("s", probs([(0.5, 3.5)], 3.5), silence(3.5), say("x"), STT, 0.6)
    assert o.t_done is None
    assert math.isinf(o.t_ready)


def test_command_complete_stops_at_the_first_pause() -> None:
    # a fast recognizer (0.3 s): the check at 1.7 s returns at 2.0 s, before the full wait (2.1 s)
    tr = say("Start my rest.")
    o = command_complete(probs([(0.5, 1.5)], 3.5), silence(3.5), tr, 0.3)
    assert o.t_done == pytest.approx(1.5 + 0.2, abs=W + 1e-9)
    assert o.t_done is not None
    assert o.t_ready == pytest.approx(o.t_done + 0.3)
    assert tr.calls == 1


def test_slow_recognizer_still_gains_from_starting_early() -> None:
    # 0.5 s recognizer: the check (1.7 s) ends after the full wait, but its text is reused, so the
    # transcript is ready at 2.2 s instead of 2.1 + 0.5 = 2.6 s
    o = command_complete(probs([(0.5, 1.5)], 3.5), silence(3.5), say("Start my rest."), STT)
    assert o.t_ready == pytest.approx(1.7 + STT, abs=W + 1e-9)
    assert o.stt_calls == 1


def test_command_complete_waits_when_words_are_not_a_command() -> None:
    o = command_complete(probs([(0.5, 1.5)], 3.5), silence(3.5), say("nice run"), STT)
    # the check (at 1.7 s) finishes at 2.2 s, after the full wait (2.1 s): its text is reused
    assert o.t_done == pytest.approx(2.1, abs=W + 1e-9)
    assert o.t_ready == pytest.approx(1.7 + STT, abs=W + 1e-9)
    assert o.stt_calls == 1


def test_command_complete_ignores_a_check_overtaken_by_speech() -> None:
    # pause at 1.0-1.3 s, then more speech: the check's "start my rest" must not end it
    p = probs([(0.5, 1.0), (1.3, 2.0)], 4.0)
    o = command_complete(p, silence(4.0), say("Start my rest."), STT)
    assert o.t_done is not None
    assert o.t_done > 2.0


def test_is_complete() -> None:
    assert is_complete("Start my rest.")
    assert not is_complete("Start my")  # the rules read a rest into it, but it's mid-sentence
    assert not is_complete("Rest for")
    assert not is_complete("nice run")
    assert not is_complete("")


def test_energy_detects_a_loud_burst() -> None:
    rng = np.random.default_rng(0)
    a = (rng.standard_normal(round(3.5 * SR)) * 0.001).astype(np.float32)
    a[round(0.5 * SR) : round(1.5 * SR)] += 0.3 * np.sin(np.arange(SR) / 5).astype(np.float32)
    o = energy(a, say("stop"), STT)
    assert o.t_done == pytest.approx(1.5 + 0.6, abs=0.05)
    assert o.kept[1] == pytest.approx(1.5 + 0.2, abs=0.05)


def test_score_and_summary(tmp_path: Path) -> None:
    spec = MixSpec("S05_calm_r01", "n1", 0.0, 0, 0.5, 1.5)
    row = MixRow(spec, "endpoint", "wind", "dev", ())
    k = row_key(row)
    path = tmp_path / "ep.jsonl"
    outs = [
        Outcome("energy", None, (0.2, 3.5), "start my rest", math.inf, 1),
        Outcome("silero_600", 2.1, (0.2, 1.7), "start my rest", 2.6, 1),
        Outcome("silero_300", 1.6, (0.2, 1.3), "start my", 2.1, 1),
        Outcome("command", 1.7, (0.2, 1.7), "start my rest", 2.2, 1),
    ]
    path.write_text(to_json(k, 1.5, outs) + "\n")
    items = score_endpoints(path, {k: (spec.clip_id, 0.0, "wind")}, CLIPS)
    by = {s.method: s for s in items}
    assert by["energy"].held
    assert math.isinf(by["energy"].response)
    assert by["silero_600"].response == pytest.approx(1.1)
    assert by["silero_300"].cut
    assert not by["command"].cut
    assert by["command"].correct
    text = summary(items, reps=50)
    assert "| `command` | 0.70 |" in text
    assert "held open" in text


class by_length:
    """Hears nothing in short spans (a breath), ``text`` in longer ones."""

    def __init__(self, text: str, min_s: float = 0.6) -> None:
        self.text, self.min = text, round(min_s * SR)

    def __call__(self, a: Audio) -> str:
        return self.text if len(a) >= self.min else ""


def test_retry_empty_keeps_listening_after_a_breath() -> None:
    p = probs([(0.1, 0.2), (1.0, 2.0)], 4.0)  # a breath right after the tap, then the command
    a = silence(4.0)
    plain = command_complete(p, a, by_length("Stop."), STT)
    assert plain.text == ""  # gave up before the athlete spoke
    o = command_complete(p, a, by_length("Stop."), STT, retry_empty=True)
    assert o.text == "Stop."
    assert o.kept[1] >= 2.0
    assert o.stt_calls >= 2


def test_score_merges_result_files(tmp_path: Path) -> None:
    spec = MixSpec("S05_calm_r01", "n1", 0.0, 0, 0.5, 1.5)
    k = row_key(MixRow(spec, "endpoint", "wind", "dev", ()))
    a, b = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    a.write_text(to_json(k, 1.5, [Outcome("command", 2.1, (0.2, 1.7), "", 2.6, 1)]) + "\n")
    b.write_text(
        to_json(k, 1.5, [Outcome("command_retry", 2.1, (0.2, 1.7), "stop", 2.6, 2)]) + "\n"
    )
    items = score_endpoints([a, b], {k: (spec.clip_id, 0.0, "wind")}, CLIPS)
    assert sorted(s.method for s in items) == ["command", "command_retry"]


def test_streaming_silero_matches_the_benchmark() -> None:
    pytest.importorskip("faster_whisper")
    from stride.audio.silero import SileroStream
    from stride.bench.endpoint import silero_probs

    rng = np.random.default_rng(3)
    t = np.arange(round(2.0 * SR)) / SR
    a = (0.2 * np.sin(2 * np.pi * 180 * t) * (np.sin(2 * np.pi * 3 * t) > 0)).astype(np.float32)
    a += (0.01 * rng.standard_normal(len(a))).astype(np.float32)
    batch = silero_probs(a)
    stream = SileroStream()
    got: list[float] = []
    for i in range(0, len(a), 320):  # the app's 20 ms frames
        got += stream.feed(a[i : i + 320])
    assert len(got) >= len(batch) - 1
    assert np.allclose(got, batch[: len(got)], atol=1e-6)
