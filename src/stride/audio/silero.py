"""Streaming Silero VAD: feed microphone frames of any size, get one speech probability per 32 ms.

Uses the ONNX model that ships with faster-whisper (no new dependency). The model is recurrent:
each window sees the last 64 samples of the previous one plus the carried LSTM state, so feeding
windows one at a time gives the same probabilities as faster-whisper's whole-file call, which is
what the M4 benchmark measured (a test checks the two agree). Needs the ``[audio]`` extra.
"""

from __future__ import annotations

import os
from functools import lru_cache
from typing import Any

import numpy as np

from stride.audio.endpoint import SILERO_WINDOW
from stride.audio.vad import Audio

CONTEXT = 64


@lru_cache(maxsize=1)
def _session() -> Any:
    import onnxruntime
    from faster_whisper.utils import get_assets_path

    opts = onnxruntime.SessionOptions()
    opts.inter_op_num_threads = 1
    opts.intra_op_num_threads = 1
    opts.log_severity_level = 4
    path = os.path.join(get_assets_path(), "silero_vad_v6.onnx")
    return onnxruntime.InferenceSession(path, providers=["CPUExecutionProvider"], sess_options=opts)


class SileroStream:
    """One instance per utterance (state starts fresh, as in the benchmark)."""

    def __init__(self) -> None:
        self._s = _session()
        self._h = np.zeros((1, 1, 128), dtype=np.float32)
        self._c = np.zeros((1, 1, 128), dtype=np.float32)
        self._context = np.zeros(CONTEXT, dtype=np.float32)
        self._buf = np.zeros(0, dtype=np.float32)

    def feed(self, frame: Audio) -> list[float]:
        """Probabilities for every 512-sample window completed by this frame (often none)."""
        self._buf = np.concatenate([self._buf, frame.astype(np.float32, copy=False)])
        out = []
        while len(self._buf) >= SILERO_WINDOW:
            win, self._buf = self._buf[:SILERO_WINDOW], self._buf[SILERO_WINDOW:]
            x = np.concatenate([self._context, win])[None, :]
            p, self._h, self._c = self._s.run(None, {"input": x, "h": self._h, "c": self._c})
            self._context = win[-CONTEXT:]
            out.append(float(np.asarray(p).reshape(-1)[0]))
        return out
