from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt
import pytest

from stride.bench.mix import (
    SR,
    MixSpec,
    noise_segment,
    render,
    seed_for,
    speech_bounds,
    speech_power,
    to_16k,
)

Audio = npt.NDArray[np.float64]


def _tone(seconds: float, amp: float, sr: int = SR, hz: float = 440.0) -> Audio:
    t = np.arange(int(seconds * sr)) / sr
    out: Audio = amp * np.sin(2 * np.pi * hz * t)
    return out


def _clip(amp: float = 0.1, pad: float = 0.5) -> Audio:
    """Quiet background, 1 s of 'speech', quiet background."""
    bg = np.full(int(pad * SR), 1e-4)
    return np.concatenate([bg, _tone(1.0, amp), bg])


def _noise(seconds: float = 5.0, seed: int = 0) -> Audio:
    return np.random.default_rng(seed).normal(0, 0.05, int(seconds * SR))


def _db(x: float | np.floating[Any]) -> float:
    return float(10 * np.log10(x))


# --- resampling -------------------------------------------------------------------------------


@pytest.mark.parametrize("sr", [24000, 44100, 48000])
def test_resampling_keeps_frequency_and_duration(sr: int) -> None:
    y = to_16k(_tone(1.0, 0.5, sr=sr, hz=1000.0), sr)
    assert len(y) == pytest.approx(SR, abs=2)
    spectrum = np.abs(np.fft.rfft(y))
    assert np.argmax(spectrum) * SR / len(y) == pytest.approx(1000.0, abs=2.0)
    assert np.max(np.abs(y)) == pytest.approx(0.5, abs=0.01)  # level unchanged


def test_16k_is_untouched() -> None:
    x = _tone(0.5, 0.3)
    assert np.array_equal(to_16k(x, SR), x)


# --- levels and bounds ------------------------------------------------------------------------


def test_speech_power_ignores_silence() -> None:
    # Same speech, ten times more silence around it: same speech level.
    short, long = _clip(pad=0.2), _clip(pad=2.0)
    assert _db(speech_power(short)) == pytest.approx(_db(speech_power(long)), abs=0.05)
    assert _db(speech_power(short)) == pytest.approx(_db(0.1**2 / 2), abs=0.1)


def test_speech_bounds() -> None:
    start, end = speech_bounds(_clip(pad=0.5))
    assert start == pytest.approx(0.5, abs=0.02)
    assert end == pytest.approx(1.5, abs=0.02)


# --- mixing -----------------------------------------------------------------------------------


@pytest.mark.parametrize("snr", [20.0, 10.0, 5.0, 0.0, -5.0])
def test_snr_is_hit(snr: float) -> None:
    clip, noise = _clip(), _noise()
    m = render(MixSpec("c", "n", snr, noise_offset=123), clip, noise)
    added = m.audio / m.guard_gain - clip  # the noise actually in the mix
    measured = _db(speech_power(clip) / np.mean(added**2))
    assert measured == pytest.approx(snr, abs=0.1)


def test_clean_has_no_noise() -> None:
    clip = _clip()
    m = render(MixSpec("c", None, None), clip, None)
    assert np.array_equal(m.audio, clip)
    assert m.noise_gain == 0.0


def test_natural_level_is_kept() -> None:
    # No normalization: a quiet clip stays quiet; only the noise is scaled.
    quiet, loud = _clip(amp=0.01), _clip(amp=0.1)
    n = _noise()
    mq = render(MixSpec("q", "n", 10.0), quiet, n)
    ml = render(MixSpec("l", "n", 10.0), loud, n)
    assert mq.guard_gain == ml.guard_gain == 1.0
    assert _db(np.mean(ml.audio**2) / np.mean(mq.audio**2)) == pytest.approx(20.0, abs=0.2)


def test_clip_guard_scales_whole_mix_and_keeps_snr() -> None:
    clip = _clip(amp=0.95)
    noise = _noise()
    m = render(MixSpec("c", "n", -5.0), clip, noise)
    assert m.guard_gain < 1.0
    assert np.max(np.abs(m.audio)) == pytest.approx(10 ** (-1 / 20), abs=1e-9)
    added = m.audio / m.guard_gain - clip
    assert _db(speech_power(clip) / np.mean(added**2)) == pytest.approx(-5.0, abs=0.1)


def test_same_spec_same_audio() -> None:
    clip, noise = _clip(), _noise()
    spec = MixSpec("c", "n", 0.0, noise_offset=4567, lead_s=0.5, tail_s=1.5)
    assert np.array_equal(render(spec, clip, noise).audio, render(spec, clip, noise).audio)


def test_offset_changes_the_noise() -> None:
    clip, noise = _clip(), _noise()
    a = render(MixSpec("c", "n", 0.0, noise_offset=0), clip, noise).audio
    b = render(MixSpec("c", "n", 0.0, noise_offset=8000), clip, noise).audio
    assert not np.array_equal(a, b)


def test_endpointing_padding() -> None:
    clip, noise = _clip(pad=0.5), _noise()
    m = render(MixSpec("c", "n", 5.0, lead_s=0.5, tail_s=1.5), clip, noise)
    assert len(m.audio) == len(clip) + 2 * SR
    assert m.speech_start == pytest.approx(1.0, abs=0.02)
    assert m.speech_end == pytest.approx(2.0, abs=0.02)
    # noise keeps going after the clip ends
    assert np.mean(m.audio[-SR:] ** 2) > 0.5 * np.mean(m.audio[: SR // 2] ** 2)


def test_noise_wraps_when_short() -> None:
    n = np.arange(10, dtype=np.float64)
    assert noise_segment(n, 8, 5).tolist() == [8, 9, 0, 1, 2]


def test_needs_noise_for_an_snr() -> None:
    with pytest.raises(ValueError, match="noise"):
        render(MixSpec("c", "n", 0.0), _clip(), None)


def test_spec_ids() -> None:
    assert MixSpec("S07_calm_r01", None, None).id == "S07_calm_r01__none@0__clean"
    spec = MixSpec("S07_calm_r01", "wind3", -5.0, 160, 0.5, 1.5)
    assert spec.id == "S07_calm_r01__wind3@160__-5dB_ep0.5-1.5"


def test_seed_is_stable_across_runs() -> None:
    assert seed_for("S07_calm_r01", "wind", 5.0) == seed_for("S07_calm_r01", "wind", 5.0)
    assert seed_for("a", 1) != seed_for("a", 2)
    assert (
        seed_for("x") == 0x44B026B74216712D
    )  # pinned: changing it would silently change every mix


def test_noise_only_is_the_mix_minus_the_speech() -> None:
    clip, noise = _clip(), _noise()
    spec = MixSpec("c", "n", 0.0, noise_offset=99)
    full, quiet = render(spec, clip, noise), render(spec, clip, noise, with_speech=False)
    assert quiet.noise_gain == full.noise_gain  # same loudness as in the real mix
    assert np.allclose(quiet.audio / quiet.guard_gain, full.audio / full.guard_gain - clip)
