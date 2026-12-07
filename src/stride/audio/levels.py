"""Loudness of a piece of audio, measured the same way for recorded clips and live utterances.

20 ms frame energies in dBFS (0 = full scale): speech is the 95th-percentile frame, the
background the 10th. Measured only, never used to change the audio (see docs/decisions.md).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

FRAME_SECONDS = 0.02
FULL_SCALE = 32766  # |int16 sample| at or above this counts as clipped


@dataclass(frozen=True)
class Levels:
    seconds: float
    peak_dbfs: float
    speech_dbfs: float  # 95th percentile frame: how loud the speech is
    floor_dbfs: float  # 10th percentile frame: the background between words
    clipped_samples: int
    longest_clip_run: int  # consecutive clipped samples: 1-2 is a touch, 10+ is flat-topping

    @property
    def gap_db(self) -> float:
        """Speech level above the background: the built-in SNR, roughly."""
        return self.speech_dbfs - self.floor_dbfs


def _db(x: float) -> float:
    return float(10 * np.log10(x + 1e-12))


def to_int16(x: npt.NDArray[np.floating[Any]]) -> npt.NDArray[np.int16]:
    """Float audio in [-1, 1] as the int16 a WAV would hold (what clipping is measured on)."""
    out: npt.NDArray[np.int16] = np.round(np.clip(x, -1.0, 1.0) * 32767).astype(np.int16)
    return out


def measure(x: npt.NDArray[np.floating[Any]], raw: npt.NDArray[np.int16], sr: int) -> Levels:
    n = int(FRAME_SECONDS * sr)
    if n == 0 or len(x) < n:
        raise ValueError("audio shorter than one 20 ms frame")
    frames = np.asarray(x[: len(x) // n * n], dtype=np.float64).reshape(-1, n)
    energy = np.array([_db(float(e)) for e in np.mean(frames**2, axis=1)])
    clipped = np.abs(raw.astype(np.int32)) >= FULL_SCALE
    longest = run = 0
    for c in clipped:
        run = run + 1 if c else 0
        longest = max(longest, run)
    return Levels(
        seconds=round(len(x) / sr, 3),
        peak_dbfs=round(20 * float(np.log10(np.max(np.abs(x)) + 1e-12)), 2),
        speech_dbfs=round(float(np.percentile(energy, 95)), 2),
        floor_dbfs=round(float(np.percentile(energy, 10)), 2),
        clipped_samples=int(clipped.sum()),
        longest_clip_run=longest,
    )
