"""DeepFilterNet 3 (Schröter et al., 2023): a stronger, heavier suppressor. Needs ``[enhance]``.

It runs at 48 kHz, so audio is resampled up and back down. DeepFilterNet 0.5.6 (the last release)
imports a type from ``torchaudio.backend.common``, which torchaudio 2.1 removed; it is only a type
hint, so a stand-in module is registered before the import. Wheels exist up to Python 3.11.
"""

from __future__ import annotations

import sys
import types

import numpy as np
import soxr

from stride.audio.vad import SAMPLE_RATE, Audio


def _shim_torchaudio() -> None:
    if "torchaudio.backend.common" in sys.modules:
        return
    try:
        import torchaudio.backend.common  # noqa: F401  (older torchaudio: nothing to do)
    except ImportError:
        common = types.ModuleType("torchaudio.backend.common")
        common.AudioMetaData = object  # type: ignore[attr-defined]
        backend = types.ModuleType("torchaudio.backend")
        backend.common = common  # type: ignore[attr-defined]
        sys.modules["torchaudio.backend"] = backend
        sys.modules["torchaudio.backend.common"] = common


class DeepFilterEnhancer:
    name = "deepfilternet"

    def __init__(self) -> None:
        _shim_torchaudio()
        import torch
        from df.enhance import enhance, init_df

        self._torch, self._enhance = torch, enhance
        self._model, self._state, _ = init_df(log_level="ERROR")
        self._sr = int(self._state.sr())

    def enhance(self, audio: Audio) -> Audio:
        if len(audio) == 0:
            return audio
        x = soxr.resample(audio.astype(np.float32), SAMPLE_RATE, self._sr, "HQ")
        with self._torch.no_grad():
            y = self._enhance(self._model, self._state, self._torch.from_numpy(x)[None])
        out = soxr.resample(y[0].numpy(), self._sr, SAMPLE_RATE, "HQ").astype(np.float32)
        n = len(audio)
        res: Audio = out[:n] if len(out) >= n else np.pad(out, (0, n - len(out)))
        return res
