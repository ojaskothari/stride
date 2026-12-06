"""Speech/silence tracking from per-window speech probabilities (e.g. Silero VAD).

Pure: probabilities in, state out, no model and no clock. Hysteresis as in Silero's reference
code: a window at or above ``threshold`` is speech; once speaking, only a window below
``neg_threshold`` counts as silence, so a soft syllable doesn't end the utterance.
"""

from __future__ import annotations

from dataclasses import dataclass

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
