"""Mixing clean command clips with noise at a controlled SNR. Pure functions, no file I/O.

Conventions:
- Everything is mono float64 in [-1, 1] at 16 kHz (what Whisper takes) after :func:`to_16k`.
- **SNR is defined against the active speech**, not the whole clip: a short command in a long,
  mostly silent clip would otherwise get far more noise than its nominal SNR says.
- **No normalization.** Clips keep their natural level; the noise is scaled to hit the SNR. The
  only gain applied to the mix is the clip guard: if the mix would go above -1 dBFS it is scaled
  down as a whole (SNR unchanged), and that gain is reported.
- A mix can have noise before and after the clip (``lead_s`` / ``tail_s``), cut from one
  continuous stretch of the noise file, so noise keeps going after the command as it does in real
  life. That is what endpointing is tested on. The true speech start/end are known from the
  clean clip.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import soxr

SR = 16000
FRAME = 320  # 20 ms at 16 kHz
ACTIVE_BELOW_PEAK_DB = 20.0  # a frame is speech if within this of the loud (95th pct) frames
GUARD_DBFS = -1.0

Audio = npt.NDArray[np.float64]


def to_16k(x: Audio, sr: int) -> Audio:
    """Resample to 16 kHz (soxr, high quality). A no-op if already 16 kHz."""
    if sr == SR:
        return x.astype(np.float64, copy=False)
    return np.asarray(soxr.resample(x, sr, SR, quality="HQ"), dtype=np.float64)


def _frame_power(x: Audio) -> Audio:
    n = len(x) // FRAME
    if n == 0:
        raise ValueError("audio shorter than one 20 ms frame")
    return np.asarray(np.mean(x[: n * FRAME].reshape(n, FRAME) ** 2, axis=1), dtype=np.float64)


def _db(p: float | Audio) -> Audio:
    return np.asarray(10 * np.log10(np.asarray(p) + 1e-20), dtype=np.float64)


def active_frames(x: Audio) -> npt.NDArray[np.bool_]:
    e = _db(_frame_power(x))
    return np.asarray(e > np.percentile(e, 95) - ACTIVE_BELOW_PEAK_DB, dtype=np.bool_)


def speech_power(x: Audio) -> float:
    """Mean power over the active (speech) frames of a clean clip."""
    p = _frame_power(x)
    return float(np.mean(p[active_frames(x)]))


def noise_power(x: Audio) -> float:
    return float(np.mean(x**2))


def speech_bounds(x: Audio, min_gap_db: float = 6.0) -> tuple[float, float]:
    """(start, end) of the speech in a clean 16 kHz clip, in seconds.

    The first/last frame that is both active and clearly (``min_gap_db``) above the clip's
    background. An estimate: spot-check some by ear before trusting endpointing results.
    """
    e = _db(_frame_power(x))
    floor = np.percentile(e, 10)
    on = (e > np.percentile(e, 95) - ACTIVE_BELOW_PEAK_DB) & (e > floor + min_gap_db)
    idx = np.flatnonzero(on)
    if len(idx) == 0:
        return 0.0, len(x) / SR
    return idx[0] * FRAME / SR, (idx[-1] + 1) * FRAME / SR


def noise_gain(speech: Audio, noise: Audio, snr_db: float) -> float:
    """Gain for ``noise`` so that speech power / scaled noise power = ``snr_db``."""
    pn = noise_power(noise)
    if pn <= 0:
        raise ValueError("noise segment is silent")
    return float(np.sqrt(speech_power(speech) / (pn * 10 ** (snr_db / 10))))


def noise_segment(noise: Audio, offset: int, length: int) -> Audio:
    """``length`` samples of ``noise`` from ``offset``, wrapping around if the file is short."""
    if len(noise) == 0:
        raise ValueError("empty noise")
    idx = (offset + np.arange(length)) % len(noise)
    return np.asarray(noise[idx], dtype=np.float64)


@dataclass(frozen=True)
class MixSpec:
    """Everything needed to rebuild one mix exactly. ``snr_db=None`` means no noise (clean)."""

    clip_id: str
    noise_id: str | None
    snr_db: float | None
    noise_offset: int = 0  # samples at 16 kHz into the noise file
    lead_s: float = 0.0
    tail_s: float = 0.0

    @property
    def id(self) -> str:
        snr = "clean" if self.snr_db is None else f"{self.snr_db:+g}dB"
        ends = f"_ep{self.lead_s:g}-{self.tail_s:g}" if self.lead_s or self.tail_s else ""
        return f"{self.clip_id}__{self.noise_id or 'none'}@{self.noise_offset}__{snr}{ends}"


@dataclass(frozen=True)
class Mix:
    audio: Audio
    speech_start: float  # seconds into ``audio``
    speech_end: float
    noise_gain: float  # applied to the noise before mixing
    guard_gain: float  # applied to the whole mix afterwards (1.0 = untouched)

    @property
    def guard_db(self) -> float:
        return float(20 * np.log10(self.guard_gain))


def render(spec: MixSpec, clip: Audio, noise: Audio | None, with_speech: bool = True) -> Mix:
    """Build the mix for ``spec`` from a clean 16 kHz clip and a 16 kHz noise file.

    ``with_speech=False`` gives the same mix minus the speech: the noise exactly as loud as in the
    real mix, with nobody talking (false-trigger tests)."""
    start, end = speech_bounds(clip)
    lead, tail = round(spec.lead_s * SR), round(spec.tail_s * SR)
    speech = np.concatenate([np.zeros(lead), clip, np.zeros(tail)])
    if spec.snr_db is None:
        out, g_noise = speech, 0.0
    else:
        if noise is None:
            raise ValueError(f"{spec.id}: an SNR needs a noise file")
        seg = noise_segment(noise, spec.noise_offset, len(speech))
        g_noise = noise_gain(clip, seg, spec.snr_db)
        out = (speech if with_speech else 0.0) + g_noise * seg
    peak = float(np.max(np.abs(out))) if len(out) else 0.0
    limit = 10 ** (GUARD_DBFS / 20)
    g_guard = limit / peak if peak > limit else 1.0
    return Mix(
        audio=out * g_guard,
        speech_start=lead / SR + start,
        speech_end=lead / SR + end,
        noise_gain=g_noise,
        guard_gain=g_guard,
    )


def seed_for(*parts: object) -> int:
    """A stable 64-bit seed from any values (Python's hash() changes between runs)."""
    digest = hashlib.sha256("|".join(map(str, parts)).encode()).digest()
    return int.from_bytes(digest[:8], "little")
