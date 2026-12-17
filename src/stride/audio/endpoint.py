"""Speech/silence tracking from per-window speech probabilities (e.g. Silero VAD).

Pure: probabilities in, state out, no model and no clock. Hysteresis as in Silero's reference
code: a window at or above ``threshold`` is speech; once speaking, only a window below
``neg_threshold`` counts as silence, so a soft syllable doesn't end the utterance.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from stride.audio.vad import FRAME_S, SILENCE_DB, Audio, EndReason, Utterance, frame_db

SILERO_WINDOW = 512  # samples at 16 kHz
SILERO_WINDOW_S = SILERO_WINDOW / 16_000  # 32 ms


@dataclass
class SpeechTracker:
    threshold: float = 0.5
    neg_threshold: float = 0.35

    onset: float | None = None  # start time of the first speech window
    last_speech: float | None = None  # end time of the latest speech window
    _speaking: bool = False

    def push(self, prob: float, t_end: float, window_s: float = SILERO_WINDOW_S) -> bool:
        """Feed one window ending at ``t_end``; returns whether it counted as speech."""
        if prob >= self.threshold or (self._speaking and prob >= self.neg_threshold):
            if self.onset is None:
                self.onset = t_end - window_s
            self._speaking = True
            self.last_speech = t_end
            return True
        self._speaking = False
        return False

    @property
    def started(self) -> bool:
        return self.onset is not None

    def silence_s(self, now: float) -> float:
        """Trailing silence after the latest speech (0 before any speech)."""
        return 0.0 if self.last_speech is None else now - self.last_speech


@dataclass(frozen=True)
class Snapshot:
    """The utterance so far, taken at a pause: transcribe it early, use it if no speech follows."""

    t: float  # clock time of the pause check
    audio: Audio


@dataclass
class SileroSegmenter:
    """Drop-in for :class:`~stride.audio.vad.Segmenter` that decides speech with Silero VAD.

    ``probs`` turns each frame into the speech probabilities of the 32 ms windows it completes
    (:class:`~stride.audio.silero.SileroStream.feed` in the app, a fake in tests). The benchmark
    picked this over the energy gate: wind and footsteps don't hold it open and quiet speech in
    noise isn't missed (docs/decisions.md)."""

    t_listen: float
    probs: Callable[[Audio], list[float]]
    floor_db: float = SILENCE_DB  # logged only; Silero doesn't use a floor
    silence_end_s: float = 0.6
    max_utterance_s: float = 15.0
    start_timeout_s: float = 3.0
    check_after_s: float = 0.2  # pause length that triggers an early transcription
    lead_s: float = 0.3
    tail_s: float = 0.2

    _tr: SpeechTracker = field(default_factory=SpeechTracker)
    _frames: list[Audio] = field(default_factory=list)
    _times: list[float] = field(default_factory=list)
    _peak: float = SILENCE_DB
    _snapshot_taken: bool = False
    _snapshot: Snapshot | None = None

    def push(self, frame: Audio, t_end: float) -> Utterance | None:
        self._frames.append(frame)
        self._times.append(t_end)
        spoke = False
        for p in self.probs(frame):
            spoke |= self._tr.push(p, t_end)
        if spoke:
            self._snapshot_taken = False
        onset, last = self._tr.onset, self._tr.last_speech
        if onset is None or last is None:
            if t_end - self.t_listen >= self.start_timeout_s:
                return self._finish(EndReason.NO_SPEECH, t_end)
            return None
        self._peak = max(self._peak, frame_db(frame))
        silence = t_end - last
        if silence >= self.silence_end_s:
            return self._finish(EndReason.SILENCE, t_end)
        if t_end - onset >= self.max_utterance_s:
            return self._finish(EndReason.MAX_LENGTH, t_end)
        if silence >= self.check_after_s and not self._snapshot_taken:
            self._snapshot_taken = True
            self._snapshot = Snapshot(t_end, self._audio(onset - self.lead_s, t_end))
        return None

    def pause(self) -> Snapshot | None:
        """The snapshot taken at the latest pause, once (None if there's nothing new)."""
        s, self._snapshot = self._snapshot, None
        return s

    def finish(self, now: float) -> Utterance:
        if self._tr.onset is None:
            return self._finish(EndReason.NO_SPEECH, now)
        return self._finish(EndReason.TAP, now)

    def _audio(self, start: float, end: float) -> Audio:
        """Frames overlapping [start, end] (frame i covers times[i] - FRAME_S to times[i])."""
        keep = [
            f
            for f, t in zip(self._frames, self._times, strict=True)
            if t > start and t - FRAME_S < end
        ]
        out: Audio = np.concatenate(keep).astype(np.float32, copy=False) if keep else _EMPTY
        return out

    def _finish(self, reason: EndReason, t_done: float) -> Utterance:
        onset, last = self._tr.onset, self._tr.last_speech
        if onset is None or last is None:
            audio, start, end = _EMPTY, None, None
        else:
            audio = self._audio(onset - self.lead_s, last + self.tail_s)
            start, end = onset, last
        return Utterance(
            audio=audio,
            reason=reason,
            t_listen=self.t_listen,
            t_done=t_done,
            t_speech_start=start,
            t_speech_end=end,
            floor_db=self.floor_db,
            peak_db=self._peak,
        )


_EMPTY: Audio = np.zeros(0, dtype=np.float32)
