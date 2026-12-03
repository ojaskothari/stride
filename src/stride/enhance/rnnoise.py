"""RNNoise (Valin, 2018): a tiny recurrent network, real-time on any CPU. Needs ``[enhance]``."""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt
from pyrnnoise import RNNoise

from stride.audio.vad import SAMPLE_RATE, Audio


class RNNoiseEnhancer:
    name = "rnnoise"

    def enhance(self, audio: Audio) -> Audio:
        if len(audio) == 0:
            return audio
        # A fresh state per utterance: no noise estimate carries over between clips, so results
        # don't depend on the order clips are processed in.
        d = RNNoise(sample_rate=SAMPLE_RATE)
        pcm = np.round(np.clip(audio, -1.0, 1.0) * 32767).astype(np.int16)
        frames = [np.asarray(f).reshape(-1) for _, f in d.denoise_chunk(pcm, partial=True)]
        y = np.concatenate(frames).astype(np.float32) / 32768.0
        out: Audio = _fit(y, len(audio))
        return out


def _fit(y: npt.NDArray[Any], n: int) -> npt.NDArray[Any]:
    return y[:n] if len(y) >= n else np.pad(y, (0, n - len(y)))
