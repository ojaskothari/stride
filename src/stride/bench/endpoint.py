"""Endpointing study: when has the athlete stopped talking? Four strategies on the same mixes.

Each endpointing mix has noise before the speech (0.5 s) and after it (1.5 s), because in real life
the wind doesn't stop when you do. The true end of speech comes from the clean clip. Strategies:

- ``energy``: the app's M1 detector. Loud = speech; 0.6 s of quiet ends the utterance.
- ``silero_600`` / ``silero_300``: Silero VAD (a small speech/non-speech network, shipped with
  faster-whisper) with a 0.6 s or 0.3 s silence wait. The 300 ms variant answers "is a shorter
  wait alone enough?".
- ``command``: command-complete. After a short pause (0.2 s), transcribe what's there; if it already
  parses to a command, stop. Otherwise keep listening, up to the full 0.6 s wait.

Timing is simulated so results don't depend on what else the laptop is doing: one transcription
takes ``stt_s`` (measured on the target laptop), and only one runs at a time, as on the device.
The brief's "re-transcribe every 300 ms" can't keep up when a transcription takes ~550 ms, so the
command strategy checks at pauses instead. Transcripts themselves are real (Whisper runs).

Response = true end of speech -> final transcript in hand. That is the latency the athlete feels,
minus parsing and playback (a few ms).
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Callable, Iterable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from stride.audio.endpoint import SILERO_WINDOW, SILERO_WINDOW_S, SpeechTracker
from stride.audio.vad import (
    FRAME,
    FRAME_S,
    SAMPLE_RATE,
    Audio,
    EndReason,
    NoiseFloor,
    Segmenter,
    frame_db,
)
from stride.bench.clips import ClipRecord
from stride.bench.score import Estimate, bootstrap, command_correct, paired_difference
from stride.intent import Intent, IntentKind, parse

METHODS = ("energy", "silero_600", "silero_300", "command", "command_retry")
LEAD_S = 0.3  # audio kept before the onset (as the live segmenter does)
TAIL_S = 0.2  # audio kept after the last speech
CUT_TOLERANCE_S = 0.05  # the true end is a frame-level estimate
START_TIMEOUT_S = 3.0

Transcribe = Callable[[Audio], str]

# A transcript ending in one of these is mid-sentence ("start my ...", "rest for ..."), even if the
# rule parser already reads a command into it.
DANGLING = frozenset(["my", "a", "an", "the", "for", "by", "to", "and", "with", "of", "at", "in"])


def is_complete(text: str) -> bool:
    """Does the transcript so far read as a whole command? Rules only, no fuzzy guessing."""
    words = re.findall(r"[a-z0-9']+", text.lower())
    return bool(words) and words[-1] not in DANGLING and parse(text).kind is not IntentKind.UNKNOWN


@dataclass(frozen=True)
class Outcome:
    method: str
    t_done: float | None  # when listening stopped; None = noise held it open past the audio
    kept: tuple[float, float]  # seconds of audio given to the recognizer
    text: str
    t_ready: float  # when the final transcript was in hand (inf if held open)
    stt_calls: int


def _span(audio: Audio, kept: tuple[float, float]) -> Audio:
    a, b = (round(t * SAMPLE_RATE) for t in kept)
    out: Audio = audio[a:b]
    return out


def _say(audio: Audio, kept: tuple[float, float], transcribe: Transcribe) -> str:
    return transcribe(_span(audio, kept)) if kept[1] - kept[0] >= 0.1 else ""


# --- strategies -------------------------------------------------------------------------------


def energy(
    audio: Audio,
    transcribe: Transcribe,
    stt_s: float,
    silence_s: float = 0.6,
    threshold_db: float = 10.0,
    floor_s: float = 0.4,
) -> Outcome:
    """The live app's segmenter. The noise floor comes from the first ``floor_s`` (noise only),
    standing in for the idle audio the app hears before the tap."""
    n = len(audio) // FRAME
    frames = [audio[i * FRAME : (i + 1) * FRAME] for i in range(n)]
    floor = NoiseFloor()
    for f in frames[: round(floor_s / FRAME_S)]:
        floor.update(frame_db(f))
    seg = Segmenter(0.0, floor.db, threshold_db, silence_s, start_timeout_s=START_TIMEOUT_S)
    u = None
    for i, f in enumerate(frames):
        if (u := seg.push(f, (i + 1) * FRAME_S)) is not None:
            break
    held = u is None
    if u is None:
        u = seg.finish(n * FRAME_S)
    if u.reason is EndReason.NO_SPEECH or u.t_speech_start is None or u.t_speech_end is None:
        return Outcome("energy", u.t_done, (0.0, 0.0), "", u.t_done, 0)
    end = n * FRAME_S
    kept = (max(0.0, u.t_speech_start - LEAD_S), min(end, u.t_speech_end + TAIL_S))
    text = _say(audio, kept, transcribe)
    return Outcome(
        "energy", None if held else u.t_done, kept, text, math.inf if held else u.t_done + stt_s, 1
    )


def silero(
    name: str,
    probs: Sequence[float],
    audio: Audio,
    transcribe: Transcribe,
    stt_s: float,
    silence_s: float,
) -> Outcome:
    tr = SpeechTracker()
    end = len(probs) * SILERO_WINDOW_S
    done = None
    for i, p in enumerate(probs):
        t = (i + 1) * SILERO_WINDOW_S
        tr.push(float(p), t)
        if not tr.started:
            if t >= START_TIMEOUT_S:
                return Outcome(name, t, (0.0, 0.0), "", t, 0)
            continue
        if tr.silence_s(t) >= silence_s:
            done = t
            break
    if tr.onset is None or tr.last_speech is None:
        return Outcome(name, None, (0.0, 0.0), "", math.inf, 0)
    kept = (max(0.0, tr.onset - LEAD_S), min(end, tr.last_speech + TAIL_S))
    text = _say(audio, kept, transcribe)
    return Outcome(name, done, kept, text, math.inf if done is None else done + stt_s, 1)


def command_complete(
    probs: Sequence[float],
    audio: Audio,
    transcribe: Transcribe,
    stt_s: float,
    complete: Callable[[str], bool] = is_complete,
    check_after_s: float = 0.2,
    silence_s: float = 0.6,
    retry_empty: bool = False,
    name: str = "command",
) -> Outcome:
    """Check at each pause whether the words so far already make a command.

    A check's result only counts if no speech arrived while it ran (the athlete wasn't mid-
    sentence). ``complete`` decides what a whole command is (:func:`is_complete`).
    ``retry_empty``: if the full wait ends on an empty transcript (a breath or a footstep taken
    for speech), keep listening instead of giving up before the athlete has spoken."""
    tr = SpeechTracker()
    end = len(probs) * SILERO_WINDOW_S
    calls = 0
    checked = False  # one check per pause
    t_listen = 0.0  # (re)start of listening, for the no-speech timeout
    cpu_free = 0.0  # one transcription at a time
    flight: tuple[float, float, str, tuple[float, float]] | None = None  # start, finish, text, kept

    def say(kept: tuple[float, float], at: float) -> tuple[str, float]:
        nonlocal calls, cpu_free
        calls += 1
        cpu_free = max(at, cpu_free) + stt_s
        return _say(audio, kept, transcribe), cpu_free

    for i, p in enumerate(probs):
        t = (i + 1) * SILERO_WINDOW_S
        if tr.push(float(p), t):
            checked = False
        onset, last = tr.onset, tr.last_speech
        if onset is None or last is None:
            if t - t_listen >= START_TIMEOUT_S:
                return Outcome(name, t, (0.0, 0.0), "", max(t, cpu_free), calls)
            continue
        quiet_since_check = flight is not None and last <= flight[0]
        if flight is not None and t >= flight[1]:
            if quiet_since_check and complete(flight[2]):
                return Outcome(name, flight[0], flight[3], flight[2], flight[1], calls)
            flight = None
        sil = tr.silence_s(t)
        if sil >= silence_s:  # the full wait: take whatever was said
            if flight is not None and quiet_since_check:
                kept, text, ready = flight[3], flight[2], max(t, flight[1])
            else:
                kept = (max(0.0, onset - LEAD_S), min(end, last + TAIL_S))
                text, ready = say(kept, t)
            if retry_empty and not text.strip():
                tr, flight, checked, t_listen = SpeechTracker(), None, False, t
                continue
            return Outcome(name, t, kept, text, ready, calls)
        if sil >= check_after_s and not checked and flight is None:
            kept = (max(0.0, onset - LEAD_S), t)
            text, ready = say(kept, t)
            flight = (t, ready, text, kept)
            checked = True
    if tr.onset is None:
        return Outcome(name, None, (0.0, 0.0), "", math.inf, calls)
    kept = (max(0.0, tr.onset - LEAD_S), end)
    text, _ = say(kept, end)
    return Outcome(name, None, kept, text, math.inf, calls)


def silero_probs(audio: Audio) -> list[float]:
    """Silero speech probability per 32 ms window (causal, so equal to streaming it)."""
    from faster_whisper.vad import get_vad_model

    pad = (-len(audio)) % SILERO_WINDOW
    x = np.pad(audio.astype(np.float32), (0, pad))
    return [float(p) for p in get_vad_model()(x)]


def run_all(
    audio: Audio,
    transcribe: Transcribe,
    stt_s: float,
    probs: Sequence[float],
    methods: Sequence[str] = METHODS,
) -> list[Outcome]:
    cache: dict[tuple[int, int], str] = {}

    def cached(x: Audio) -> str:  # strategies often send the same span (a view of ``audio``)
        key = (x.ctypes.data, len(x))
        if key not in cache:
            cache[key] = transcribe(x)
        return cache[key]

    run: dict[str, Callable[[], Outcome]] = {
        "energy": lambda: energy(audio, cached, stt_s),
        "silero_600": lambda: silero("silero_600", probs, audio, cached, stt_s, 0.6),
        "silero_300": lambda: silero("silero_300", probs, audio, cached, stt_s, 0.3),
        "command": lambda: command_complete(probs, audio, cached, stt_s),
        "command_retry": lambda: command_complete(
            probs, audio, cached, stt_s, retry_empty=True, name="command_retry"
        ),
    }
    return [run[m]() for m in methods]


# --- results ----------------------------------------------------------------------------------


def to_json(mix: str, true_end: float, outcomes: Iterable[Outcome]) -> str:
    def enc(o: Outcome) -> dict[str, Any]:
        d = asdict(o)
        d["t_ready"] = None if math.isinf(o.t_ready) else round(o.t_ready, 4)
        d["t_done"] = None if o.t_done is None else round(o.t_done, 4)
        d["kept"] = [round(k, 4) for k in o.kept]
        return d

    return json.dumps(
        {"mix": mix, "true_end": round(true_end, 4), "methods": [enc(o) for o in outcomes]}
    )


@dataclass(frozen=True)
class EpScored:
    mix: str
    clip_id: str
    snr: float | None
    category: str | None
    method: str
    response: float  # inf if held open
    held: bool
    cut: bool
    correct: bool
    stt_calls: int


def score_endpoints(
    paths: Path | Sequence[Path],
    meta: dict[str, tuple[str, float | None, str | None]],
    clips: dict[str, ClipRecord],
    parser: Callable[[str], Intent] = parse,
) -> list[EpScored]:
    """``meta`` maps mix key -> (clip id, snr, noise category). With several result files, a
    method in a later file replaces the same method from an earlier one."""
    merged: dict[tuple[str, str], tuple[dict[str, Any], dict[str, Any]]] = {}
    for path in [paths] if isinstance(paths, Path) else paths:
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                d = json.loads(line)
                for m in d["methods"]:
                    merged[(d["mix"], m["method"])] = (d, m)
    out = []
    for d, m in merged.values():
        if d["mix"] not in meta:
            continue
        clip_id, snr, cat = meta[d["mix"]]
        ready = math.inf if m["t_ready"] is None else m["t_ready"]
        out.append(
            EpScored(
                mix=d["mix"],
                clip_id=clip_id,
                snr=snr,
                category=cat,
                method=m["method"],
                response=ready - d["true_end"],
                held=m["t_done"] is None,
                cut=m["kept"][1] < d["true_end"] - CUT_TOLERANCE_S,
                correct=command_correct(clips[clip_id].intent, m["text"], parser),
                stt_calls=m["stt_calls"],
            )
        )
    return out


def _q(xs: Sequence[float], q: float) -> float:
    return (
        float(np.percentile(np.array(xs, dtype=np.float64), q, method="lower")) if xs else math.nan
    )


def _sec(x: float) -> str:
    return "held open" if math.isinf(x) else ("n/a" if math.isnan(x) else f"{x:.2f}")


def summary(items: Sequence[EpScored], target_s: float = 1.0, reps: int = 2000) -> str:
    from stride.bench.report import pct, pp, snr_label, table

    by_m: dict[str, list[EpScored]] = {}
    for s in items:
        by_m.setdefault(s.method, []).append(s)
    base = {s.mix: s for s in by_m.get("energy", [])}
    rows = []
    for m in METHODS:
        xs = by_m.get(m, [])
        if not xs:
            continue
        acc = bootstrap([float(s.correct) for s in xs], [s.clip_id for s in xs], reps=reps)
        pair = [(base[s.mix], s) for s in xs if s.mix in base]
        d: Estimate | None = None
        if m != "energy" and pair:
            d = paired_difference(
                [float(a.correct) for a, _ in pair],
                [float(b.correct) for _, b in pair],
                [a.clip_id for a, _ in pair],
                reps=reps,
            )
        r = [s.response for s in xs]
        rows.append(
            [
                f"`{m}`",
                _sec(_q(r, 50)),
                _sec(_q(r, 90)),
                f"{100 * np.mean([x <= target_s for x in r]):.0f}%",
                f"{100 * np.mean([s.cut for s in xs]):.1f}%",
                f"{100 * np.mean([s.held for s in xs]):.1f}%",
                pct(acc),
                "baseline" if m == "energy" else pp(d),
                f"{np.mean([s.stt_calls for s in xs]):.2f}",
            ]
        )
    head = ["method", "response p50 (s)", "p90 (s)", f"≤ {target_s:g} s", "cut off", "held open"]
    head += ["command acc.", "Δ vs energy", "STT calls"]
    out = [table(head, rows), ""]
    snrs = sorted({s.snr for s in items}, key=lambda v: -math.inf if v is None else -v)
    cats = sorted({s.category for s in items if s.category}, key=str)
    groups: list[tuple[str, str, list[Any], list[str]]] = [
        ("SNR", "snr", list(snrs), [snr_label(v) for v in snrs]),
        ("noise", "category", list(cats), [str(c) for c in cats]),
    ]
    for title, key, values, labels in groups:
        out += [f"### Median response (s) / held open, by {title}", ""]
        rows = []
        for m in METHODS:
            xs = by_m.get(m, [])
            if not xs:
                continue
            cells = []
            for v in values:
                g = [s for s in xs if getattr(s, key) == v]
                held = 100 * np.mean([s.held for s in g]) if g else math.nan
                cells.append(f"{_sec(_q([s.response for s in g], 50))} / {held:.0f}%")
            rows.append([f"`{m}`", *cells])
        out += [table(["method", *labels], rows), ""]
    return "\n".join(out)


def run_endpoints(
    rows: Sequence[Any],
    path: Path,
    render: Callable[[Any], Any],
    transcribe: Transcribe,
    stt_s: float,
    progress: Callable[[int, int], None] | None = None,
    methods: Sequence[str] = METHODS,
) -> Path:
    """Run every strategy on each endpointing row not yet in ``path`` (resumable).
    ``render`` turns a row into a :class:`~stride.bench.mix.Mix`."""
    from stride.bench.run import done_keys, row_key

    path.parent.mkdir(parents=True, exist_ok=True)
    done = done_keys(path)
    todo = [r for r in rows if row_key(r) not in done]
    with path.open("a", encoding="utf-8") as f:
        for i, row in enumerate(todo, 1):
            mix = render(row)
            audio: Audio = mix.audio.astype(np.float32)
            outcomes = run_all(audio, transcribe, stt_s, silero_probs(audio), methods)
            f.write(to_json(row_key(row), mix.speech_end, outcomes) + "\n")
            f.flush()
            if progress:
                progress(i, len(todo))
    return path
