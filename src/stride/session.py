"""Session: wires trigger, VAD, STT result, parser, coach, speech and log together.

No audio devices, threads or real clock in here: the live runner (``stride.run``) feeds it frames,
taps, transcripts and times, so the whole flow is unit-testable with fakes.
"""

from __future__ import annotations

import threading
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Protocol

from stride.audio.endpoint import SileroSegmenter, Snapshot
from stride.audio.levels import measure, to_int16
from stride.audio.vad import (
    FRAME_S,
    SAMPLE_RATE,
    Audio,
    EndReason,
    NoiseFloor,
    Segmenter,
    Utterance,
    frame_db,
)
from stride.config import Config
from stride.intent import Intent, IntentKind, parse
from stride.intent.fuzzy import FuzzyParser
from stride.intent.known import KNOWN_PHRASES
from stride.log import SessionLog
from stride.stt import Transcript
from stride.workout import Coach, Speech

PREROLL_S = 0.5

# Makes a fresh speech-probability stream per utterance (frames in, 32 ms probabilities out).
VadFactory = Callable[[], Callable[[Audio], list[float]]]


def silero_vad() -> Callable[[Audio], list[float]]:
    from stride.audio.silero import SileroStream

    return SileroStream().feed


FALLBACK_FLOOR_DB = -60.0  # until the floor tracker has 200 ms of idle audio


class Speaker(Protocol):
    @property
    def output_latency(self) -> float: ...

    def say(self, speech: Speech) -> None: ...

    def hold(self) -> None: ...

    def release(self) -> None: ...


@dataclass(frozen=True)
class Heard:
    """What the live UI prints after an utterance."""

    transcript: str
    intent: Intent
    reply: Speech


def _r(x: float | None, nd: int = 3) -> float | None:
    return None if x is None else round(x, nd)


class Session:
    def __init__(
        self,
        cfg: Config,
        speaker: Speaker,
        log: SessionLog | None = None,
        *,
        lead_s: float = 0.0,
        vad: VadFactory = silero_vad,
    ) -> None:
        self.cfg = cfg
        self._vad = vad
        self.coach = Coach(cfg, lead_s=lead_s)
        cutoff = cfg.intent.fuzzy_cutoff
        self._fuzzy = FuzzyParser(KNOWN_PHRASES, cutoff) if cutoff > 0 else None
        self._speaker = speaker
        self._log = log
        self._floor = NoiseFloor()
        self._preroll: deque[tuple[Audio, float]] = deque(maxlen=round(PREROLL_S / FRAME_S))
        self._seg: Segmenter | SileroSegmenter | None = None
        self._next_id = 1
        self._pending: dict[int, dict[str, Any]] = {}  # utterance records waiting for reply audio
        self._lock = threading.Lock()

    @property
    def listening(self) -> bool:
        return self._seg is not None

    @property
    def floor_db(self) -> float:
        return self._floor.db if self._floor.ready else FALLBACK_FLOOR_DB

    # --- audio in -----------------------------------------------------------------------------

    def on_frame(self, frame: Audio, t: float) -> Utterance | None:
        if self._seg is None:
            self._floor.update(frame_db(frame))
            self._preroll.append((frame, t))
            return None
        u = self._seg.push(frame, t)
        if u is not None:
            self._end_listening()
        return u

    def tap(self, now: float) -> Utterance | None:
        """Start listening; a tap while listening ends the utterance right away."""
        if self._seg is not None:
            u = self._seg.finish(now)
            self._end_listening()
            return u
        a = self.cfg.audio
        self._speaker.hold()  # don't talk over the user (or into the mic)
        if a.endpointer == "silero":
            self._seg = SileroSegmenter(
                t_listen=now,
                probs=self._vad(),
                floor_db=self.floor_db,
                silence_end_s=a.silence_end_ms / 1000,
                max_utterance_s=a.max_utterance_s,
                check_after_s=a.early_stt_after_ms / 1000,
            )
        else:
            self._seg = Segmenter(
                t_listen=now,
                floor_db=self.floor_db,
                threshold_db=a.vad_db_above_floor,
                silence_end_s=a.silence_end_ms / 1000,
                max_utterance_s=a.max_utterance_s,
            )
        for frame, t in self._preroll:
            self._seg.push(frame, t)
        self._preroll.clear()
        return None

    def take_early(self) -> Snapshot | None:
        """The utterance so far, at a fresh pause, for an early transcription (Silero only).
        Use that transcript if the utterance then ends with no speech after ``snapshot.t``."""
        if not self.cfg.audio.early_stt or not isinstance(self._seg, SileroSegmenter):
            return None
        return self._seg.pause()

    def _end_listening(self) -> None:
        self._seg = None
        self._speaker.release()

    # --- understanding and replying -----------------------------------------------------------

    def heard(
        self, u: Utterance, transcript: Transcript | None, now: float, early: bool = False
    ) -> Heard:
        """Act on a finished utterance. ``transcript`` is None when there was no speech;
        ``early`` marks a transcript taken at a pause (see :meth:`take_early`)."""
        text = transcript.text if transcript else ""
        intent, fuzzy = Intent(IntentKind.UNKNOWN), None
        if u.reason is not EndReason.NO_SPEECH:
            intent, fuzzy = self._understand(text)
        utt_id = self._next_id
        self._next_id += 1
        # The tap time ends a rep: the transcript arrives 1-2 s after the athlete crossed the line.
        reply = self.coach.handle(intent, now, t_trigger=u.t_listen)
        reply = Speech(reply.parts, reply.due, reply.mark, tag=utt_id)

        if self._log is not None:
            record: dict[str, Any] = {
                "type": "utterance",
                "id": utt_id,
                "wall": datetime.now().isoformat(timespec="seconds"),
                "end": u.reason.value,
                "transcript": text,
                "early_stt": early,
                "intent": intent.kind.value,
                "seconds": intent.seconds,
                "fuzzy": _r(fuzzy),  # similarity when the fuzzy fallback chose the intent
                "reply": reply.text,
                "floor_db": _r(u.floor_db, 1),
                "peak_db": _r(u.peak_db, 1),
                "speech_s": _r(
                    None
                    if u.t_speech_start is None or u.t_speech_end is None
                    else u.t_speech_end - u.t_speech_start
                ),
                # same metrics as the bench clips, to compare live levels with the recordings
                "levels": _levels(u.audio),
                "avg_logprob": _r(transcript.avg_logprob) if transcript else None,
                "no_speech_prob": _r(transcript.no_speech_prob) if transcript else None,
                "audio": self._log.save_audio(utt_id, u.audio),
                "latency": {
                    "hangover_s": _r(u.hangover_s),
                    "stt_s": _r(transcript.seconds) if transcript else None,
                    "_speech_end": u.t_speech_end,
                    "_handled": now,
                },
            }
            with self._lock:
                self._pending[utt_id] = record
        self._speaker.say(reply)
        self._write_events()
        return Heard(text, intent, reply)

    def _understand(self, text: str) -> tuple[Intent, float | None]:
        """The rule parser; when it finds nothing, the nearest known phrase (and its score)."""
        intent = parse(text)
        if intent.kind is not IntentKind.UNKNOWN or self._fuzzy is None:
            return intent, None
        m = self._fuzzy.match(text)
        return m if m is not None else (intent, None)

    def tick(self, now: float) -> list[Speech]:
        cues = self.coach.tick(now)
        for s in cues:
            self._speaker.say(s)
        self._write_events()
        return cues

    def _write_events(self) -> None:
        """Plans, splits and summaries from the coach go straight into the session log."""
        events = self.coach.drain_events()
        if self._log is not None:
            for e in events:
                self._log.write({**e, "wall": datetime.now().isoformat(timespec="seconds")})

    # --- called from the audio thread as speech starts ----------------------------------------

    def on_spoken(self, speech: Speech, started: float) -> None:
        if self._log is None:
            return
        heard_at = started + self._speaker.output_latency
        if speech.tag is not None:
            with self._lock:
                record = self._pending.pop(speech.tag, None)
            if record is not None:
                self._log.write(_finalize(record, heard_at))
        elif speech.mark is not None and speech.due is not None:
            self._log.write(
                {"type": "cue", "mark": speech.mark, "late_s": _r(heard_at - speech.due)}
            )

    def on_dropped(self, speech: Speech) -> None:
        if self._log is not None and speech.mark is not None:
            self._log.write({"type": "cue_dropped", "mark": speech.mark})

    def flush(self) -> None:
        """Write records whose reply never played (e.g. quit right after speaking)."""
        if self._log is None:
            return
        with self._lock:
            pending, self._pending = list(self._pending.values()), {}
        for record in pending:
            self._log.write(_finalize(record, None))


def _finalize(record: dict[str, Any], heard_at: float | None) -> dict[str, Any]:
    lat = dict(record["latency"])
    end, handled = lat.pop("_speech_end"), lat.pop("_handled")
    # end of speech -> reply audible: the number the < 1.0 s target is about
    lat["end_to_end_s"] = _r(heard_at - end) if heard_at is not None and end is not None else None
    # transcript in hand -> reply audible: parse + queue + playback start + output latency
    lat["reply_s"] = _r(heard_at - handled) if heard_at is not None else None
    return {**record, "latency": lat}


def _levels(audio: Audio) -> dict[str, float | int] | None:
    if len(audio) < SAMPLE_RATE // 50:
        return None
    lv = measure(audio, to_int16(audio), SAMPLE_RATE)
    return {
        "speech_dbfs": lv.speech_dbfs,
        "floor_dbfs": lv.floor_dbfs,
        "peak_dbfs": lv.peak_dbfs,
        "clipped_samples": lv.clipped_samples,
    }
