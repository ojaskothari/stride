"""Pluggable noise suppression (none, RNNoise, DeepFilterNet).

Every enhancer takes and returns mono float audio at 16 kHz, the same length, so the benchmark and
the live app can swap them freely. The real backends need the ``[enhance]`` extra and are loaded
lazily by :func:`load_enhancer`.
"""

from __future__ import annotations

from typing import Protocol

from stride.audio.vad import Audio
from stride.config import ENHANCERS


class Enhancer(Protocol):
    @property
    def name(self) -> str: ...

    def enhance(self, audio: Audio) -> Audio: ...


class NoEnhancer:
    """The baseline: audio passes through untouched."""

    name = "none"

    def enhance(self, audio: Audio) -> Audio:
        return audio


def load_enhancer(name: str) -> Enhancer:
    if name == "none":
        return NoEnhancer()
    if name == "rnnoise":
        from stride.enhance.rnnoise import RNNoiseEnhancer

        return RNNoiseEnhancer()
    if name == "deepfilternet":
        from stride.enhance.deepfilter import DeepFilterEnhancer

        return DeepFilterEnhancer()
    raise ValueError(f"unknown enhancer {name!r}; choose from {ENHANCERS}")


__all__ = ["ENHANCERS", "Enhancer", "NoEnhancer", "load_enhancer"]
