from __future__ import annotations

import importlib.util
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest

from stride.config import ENHANCERS
from stride.enhance import NoEnhancer, load_enhancer

SR = 16000


def _noise(seconds: float = 2.0, db: float = -30.0) -> npt.NDArray[np.float32]:
    x = np.random.default_rng(0).standard_normal(int(seconds * SR))
    out: npt.NDArray[np.float32] = (x / np.sqrt(np.mean(x**2)) * 10 ** (db / 20)).astype(np.float32)
    return out


def _rms_db(x: npt.NDArray[Any]) -> float:
    return float(10 * np.log10(np.mean(x.astype(np.float64) ** 2) + 1e-20))


def test_none_passes_audio_through() -> None:
    x = _noise()
    assert NoEnhancer().enhance(x) is x
    assert load_enhancer("none").name == "none"


def test_unknown_enhancer() -> None:
    with pytest.raises(ValueError, match="unknown enhancer"):
        load_enhancer("magic")


@pytest.mark.parametrize("name", [n for n in ENHANCERS if n != "none"])
def test_real_backends(name: str) -> None:
    if importlib.util.find_spec({"rnnoise": "pyrnnoise", "deepfilternet": "df"}[name]) is None:
        pytest.skip(f"{name} not installed (the [enhance] extra)")
    e = load_enhancer(name)
    assert e.name == name
    x = _noise()
    y = e.enhance(x)
    assert len(y) == len(x)
    assert np.isfinite(y).all()
    assert _rms_db(y) < _rms_db(x) - 6  # steady noise with no speech is mostly removed
    assert np.array_equal(e.enhance(x), y)  # no state carried between calls
    assert len(e.enhance(x[:0])) == 0
