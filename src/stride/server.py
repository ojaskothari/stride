"""Speech server for the phone version: a recording in, what stride understood out.

The phone records a command and posts it here as a 16 kHz mono 16-bit WAV; the server transcribes it
with stride's model and parses it with the same rules and fuzzy fallback as the laptop app. The
timer, cues and workout run on the phone, so a slow network only delays understanding, never a
countdown. Audio is processed in memory and never stored.

Run: ``STRIDE_KEY=<secret> uvicorn --factory stride.server:from_env`` (needs the [server] and
[audio] extras).
"""

from __future__ import annotations

import hmac
import io
import os
import threading
import time
import wave
from collections.abc import Sequence
from typing import Any

import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware

from stride import __version__
from stride.audio.vad import SAMPLE_RATE
from stride.intent.fuzzy import FuzzyParser, understand
from stride.intent.known import KNOWN_PHRASES
from stride.stt import Transcriber

MAX_SECONDS = 15.0  # the laptop app's own safety cap on one utterance
MAX_BYTES = int(MAX_SECONDS * SAMPLE_RATE * 2) + 1024
ORIGINS = ("https://ojaskothari.github.io",)


def read_wav(data: bytes) -> np.ndarray[Any, np.dtype[np.float32]]:
    """16 kHz mono 16-bit PCM WAV -> float32 samples. Anything else is the client's mistake."""
    try:
        with wave.open(io.BytesIO(data)) as w:
            if (w.getframerate(), w.getnchannels(), w.getsampwidth()) != (SAMPLE_RATE, 1, 2):
                raise ValueError(
                    f"need 16 kHz mono 16-bit WAV, got {w.getframerate()} Hz, "
                    f"{w.getnchannels()} channel(s), {8 * w.getsampwidth()}-bit"
                )
            pcm = w.readframes(w.getnframes())
    except (wave.Error, EOFError) as e:
        raise ValueError(f"not a WAV file ({e})") from e
    if not pcm:
        raise ValueError("the recording is empty")
    return (np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768).astype(np.float32)


def create_app(
    stt: Transcriber,
    key: str,
    fuzzy_cutoff: float = 0.7,
    origins: Sequence[str] = ORIGINS,
) -> FastAPI:
    if not key:
        raise ValueError("set a key: without one, anyone could use the server")
    fuzzy = FuzzyParser(KNOWN_PHRASES, fuzzy_cutoff) if fuzzy_cutoff > 0 else None
    lock = threading.Lock()  # one transcription at a time: the model isn't shared safely
    app = FastAPI(title="stride speech server", version=__version__, docs_url=None, redoc_url=None)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(origins),
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type", "X-Stride-Key"],
    )

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "model": stt.name, "stride": __version__}

    @app.post("/understand")
    async def understand_audio(request: Request) -> dict[str, Any]:
        t0 = time.perf_counter()
        if not hmac.compare_digest(request.headers.get("x-stride-key", ""), key):
            raise HTTPException(401, "wrong or missing key")
        data = await request.body()
        if len(data) > MAX_BYTES:
            raise HTTPException(413, f"recordings are limited to {MAX_SECONDS:g} s")
        try:
            audio = read_wav(data)
        except ValueError as e:
            raise HTTPException(400, str(e)) from e
        with lock:
            t = stt.transcribe(audio)
        intent, score = understand(t.text, fuzzy)
        return {
            "transcript": t.text,
            "intent": intent.kind.value,
            "seconds": intent.seconds,
            "reps": intent.reps,
            "distance_m": intent.distance_m,
            "fuzzy": None if score is None else round(score, 3),
            "audio_s": round(len(audio) / SAMPLE_RATE, 3),
            "stt_s": round(t.seconds, 3),
            "server_s": round(time.perf_counter() - t0, 3),
        }

    return app


def from_env() -> FastAPI:
    """The deployed server: settings from the environment, the model loaded once at startup."""
    from stride.config import Config
    from stride.stt.models import resolve_model
    from stride.stt.whisper import WhisperTranscriber

    cfg = Config().stt
    model, blank, note = resolve_model(cfg.model, cfg.allow_blank, cfg.fallback_model)
    if note:
        print(f"stride server: {note}", flush=True)
    stt = WhisperTranscriber(model, cfg.compute_type, cfg.vocab_prompt, allow_blank=blank)
    extra = [o for o in os.environ.get("STRIDE_ORIGINS", "").split(",") if o]
    return create_app(stt, os.environ.get("STRIDE_KEY", ""), origins=[*ORIGINS, *extra])
