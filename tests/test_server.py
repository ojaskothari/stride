"""The phone's speech server, with a fake transcriber (no model, no network)."""

from __future__ import annotations

import io
import wave
from typing import Any

import numpy as np
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient

from stride.server import MAX_BYTES, create_app, read_wav
from stride.stt import Transcript

KEY = "test-key"


class FakeSTT:
    name = "fake"

    def __init__(self, text: str) -> None:
        self.text = text
        self.calls: list[int] = []

    def transcribe(self, audio: Any) -> Transcript:
        self.calls.append(len(audio))
        return Transcript(text=self.text, seconds=0.25)


def wav(seconds: float = 1.0, rate: int = 16000, channels: int = 1) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(np.zeros(int(seconds * rate) * channels, dtype="<i2").tobytes())
    return buf.getvalue()


def client(text: str = "rest 90") -> tuple[TestClient, FakeSTT]:
    stt = FakeSTT(text)
    return TestClient(create_app(stt, KEY)), stt


def post(c: TestClient, body: bytes, key: str | None = KEY) -> Any:
    headers = {"Content-Type": "audio/wav", **({"X-Stride-Key": key} if key else {})}
    return c.post("/understand", content=body, headers=headers)


def test_understands_a_command() -> None:
    c, stt = client("Rest 90.")
    r = post(c, wav(1.5))
    assert r.status_code == 200
    body = r.json()
    assert (body["transcript"], body["intent"], body["seconds"]) == ("Rest 90.", "start_rest", 90)
    assert body["fuzzy"] is None
    assert body["audio_s"] == 1.5
    assert stt.calls == [24000]


def test_fuzzy_fallback_matches_the_laptop_app() -> None:
    c, _ = client("Summery")  # the rules find nothing; the nearest known phrase is "summary"
    body = post(c, wav()).json()
    assert body["intent"] == "summary"
    assert body["fuzzy"] is not None


def test_plan_slots_come_back() -> None:
    c, _ = client("8 by 300, 90 rest")
    body = post(c, wav()).json()
    assert (body["intent"], body["reps"], body["distance_m"], body["seconds"]) == (
        "plan",
        8,
        300,
        90,
    )


@pytest.mark.parametrize("key", [None, "wrong"])
def test_rejects_a_missing_or_wrong_key(key: str | None) -> None:
    c, stt = client()
    assert post(c, wav(), key).status_code == 401
    assert stt.calls == []


@pytest.mark.parametrize(
    "body",
    [b"not audio", wav(rate=44100), wav(channels=2), wav(seconds=0)],
)
def test_rejects_bad_audio(body: bytes) -> None:
    c, stt = client()
    r = post(c, body)
    assert r.status_code == 400
    assert stt.calls == []


def test_rejects_long_recordings() -> None:
    c, stt = client()
    assert post(c, b"x" * (MAX_BYTES + 1)).status_code == 413
    assert stt.calls == []


def test_health_needs_no_key() -> None:
    c, _ = client()
    assert c.get("/health").json()["status"] == "ok"


def test_only_the_site_may_call_it_from_a_browser() -> None:
    c, _ = client()
    ok = {"Origin": "https://ojaskothari.github.io", "Access-Control-Request-Method": "POST"}
    bad = {**ok, "Origin": "https://example.com"}
    assert c.options("/understand", headers=ok).headers.get("access-control-allow-origin")
    assert "access-control-allow-origin" not in c.options("/understand", headers=bad).headers


def test_needs_a_key() -> None:
    with pytest.raises(ValueError, match="key"):
        create_app(FakeSTT(""), "")


def test_read_wav_scales_samples() -> None:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(np.array([16384, -32768], dtype="<i2").tobytes())
    assert read_wav(buf.getvalue()).tolist() == [0.5, -1.0]
