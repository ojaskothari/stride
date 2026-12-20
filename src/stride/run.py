"""``stride run``: the live loop. Needs the ``[audio]`` extra.

One loop on the main thread at 10 ms resolution: drain mic frames, poll the keyboard, collect STT
results, tick the timer. STT runs on a worker thread so a 300 ms decode never delays a cue.
"""

from __future__ import annotations

import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import numpy as np

from stride import __version__
from stride.audio.vad import (
    SILENCE_DB,
    Audio,
    EndReason,
    MicPermissionError,
    Utterance,
    check_signal,
)
from stride.config import Config
from stride.guided import Guide
from stride.log import SessionLog
from stride.session import Heard, Session
from stride.stt import Transcript
from stride.workout import Speech

TICK_S = 0.01
MIC_WAIT_S = 5.0
SILENT_HINT = (
    "  (the mic sent pure silence: check System Settings > Privacy & Security > Microphone,"
    " or reconnect your earbuds)"
)


def _progress(done: int, total: int) -> None:
    print(f"\r  rendering voice cues {done}/{total} (first run only)", end="", flush=True)


def _download_progress(done: int, total: int) -> None:
    mb = 1_000_000
    print(
        f"\r  downloading the speech model {done / mb:.0f}/{total / mb:.0f} MB (first run only)",
        end="\n" if done >= total else "",
        flush=True,
    )


def run(cfg: Config, env: str | None, guided: bool = False) -> int:
    if cfg.enhance.backend != "none":
        print(
            f"stride: enhance.backend={cfg.enhance.backend!r} isn't available live"
            " (the benchmark found it hurts accuracy); use 'none'"
        )
        return 2
    print("stride: loading…", flush=True)

    # Imported here so `stride config` etc. work without the [audio] extra.
    from stride.audio.mic import Mic
    from stride.stt.models import resolve_model
    from stride.stt.whisper import WhisperTranscriber
    from stride.tts.player import AudioPlayer, SilentPlayer

    session: Session | None = None

    def on_spoken(speech: Speech, started: float) -> None:
        if session is not None:
            session.on_spoken(speech, started)

    player: AudioPlayer | SilentPlayer
    if cfg.tts.backend == "say":
        from stride.tts import catalog
        from stride.tts.cache import ClipCache, default_cache_dir

        cache = ClipCache(default_cache_dir(), voice=cfg.tts.voice)
        texts = catalog.texts(catalog.whole_phrases(cfg.cues.marks)) | catalog.fragments()
        if cache.prerender(texts, progress=_progress):
            print()
        player = AudioPlayer(cache, on_spoken=on_spoken)
    else:
        player = SilentPlayer(on_spoken=on_spoken)

    t0 = time.perf_counter()
    model, blank, note = resolve_model(
        cfg.stt.model, cfg.stt.allow_blank, cfg.stt.fallback_model, progress=_download_progress
    )
    if note:
        print(f"  {note}")
    stt = WhisperTranscriber(model, cfg.stt.compute_type, cfg.stt.vocab_prompt, allow_blank=blank)
    print(f"  {stt.name} ready in {time.perf_counter() - t0:.1f}s")
    if cfg.audio.endpointer == "silero":
        from stride.audio.silero import SileroStream

        SileroStream().feed(np.zeros(512, dtype=np.float32))  # load the model before the first tap

    mic = Mic()
    mic.start()
    # Bluetooth mics (AirPods) can send silence for seconds while they switch into headset mode,
    # sometimes after a brief blip of signal. So silence here is a warning, not a fatal error;
    # a tap that captures pure silence repeats the hint (see _show).
    warmup: list[Audio] = []
    deadline = time.monotonic() + MIC_WAIT_S
    while time.monotonic() < deadline and not (warmup and np.any(warmup[-1])):
        warmup += [f for f, _ in mic.read(0.05)]
    try:
        check_signal(warmup)
    except MicPermissionError as e:
        print(f"  warning: {e} (Bluetooth mics can take a few seconds; carrying on)")

    log = SessionLog(Path(cfg.log.dir), env, cfg.log.save_audio, datetime.now())
    session = Session(cfg, player, log, lead_s=player.output_latency)
    log.write(
        {
            "type": "session_start",
            "wall": datetime.now().isoformat(timespec="seconds"),
            "stride": __version__,
            "env": env,
            "stt": stt.name,
            "enhancer": cfg.enhance.backend,
            "mic": mic.name,
            "output_latency_s": round(player.output_latency, 3),
            "config": asdict(cfg),
        }
    )
    print(
        f"  mic: {mic.name} · output latency {player.output_latency * 1000:.0f} ms"
        f" · log: {log.path}\n"
    )
    guide = Guide() if guided else None
    if guide is None:
        print(
            "Tap any key, then speak. Tap again to finish early. q to quit.\n"
            '  rest:    "start my rest" · "add 30 seconds" · "how much time left" · "stop"\n'
            '  workout: "8 by 300, 90 rest" · "go" · tap at the finish + "done" · "summary"\n'
        )
    else:
        print(
            f"Guided test: {len(guide.script)} commands. For each: tap any key, say it in your "
            "normal voice, then\njust stop talking. If stride keeps listening, tap again to cut "
            "it off (that counts as\n'held open by noise'). q to quit.",
            flush=True,
        )
        print(guide.prompt(), flush=True)

    def finished(u: Utterance, t: Transcript | None, early: bool = False) -> bool:
        """Show and act on an utterance; True when the guided test is over."""
        h = _show(session, u, t, early)
        if guide is None:
            return False
        now = time.monotonic()
        response = None if u.t_speech_end is None or t is None else now - u.t_speech_end
        held = u.reason in (EndReason.MAX_LENGTH, EndReason.TAP)  # a tap: you cut it off
        print(guide.record(h.transcript, h.intent, response, early, held), flush=True)
        r = guide.results[-1]
        log.write(
            {
                "type": "guided",
                "say": r.say,
                "heard": r.heard,
                "ok": r.ok,
                "response_s": None if response is None else round(response, 3),
                "early": early,
                "held": held,
            }
        )
        if guide.done:
            return True
        print(guide.prompt(), flush=True)
        return False

    from stride.trigger.keyboard import Keyboard

    pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="stride-stt")
    jobs: list[tuple[Utterance, Future[Transcript], bool]] = []
    # A transcription started at a pause: (pause time, result). One at a time, as STT is serial.
    early: tuple[float, Future[Transcript]] | None = None
    utterances = 0
    over = False

    def submit(u: Utterance) -> None:
        nonlocal early, over
        e, early = early, None
        if len(u.audio) == 0:
            over |= finished(u, None)
            return
        if e is not None and u.t_speech_end is not None and u.t_speech_end <= e[0]:
            jobs.append((u, e[1], True))  # nothing said since the pause: its transcript stands
            return
        jobs.append((u, pool.submit(stt.transcribe, u.audio), False))

    def on_frame(frame: Audio, t: float) -> None:
        nonlocal early
        u = session.on_frame(frame, t)
        snap = session.take_early()
        if snap is not None and (early is None or early[1].done()):
            early = (snap.t, pool.submit(stt.transcribe, snap.audio))
        if u is not None:
            submit(u)

    try:
        with Keyboard() as kb:
            while True:
                for frame, t in mic.read(TICK_S):
                    on_frame(frame, t)
                key = kb.poll()
                if key == "q":
                    break
                if key is not None:
                    if (u := session.tap(time.monotonic())) is not None:
                        submit(u)
                    elif session.listening:
                        print("  ● listening…", flush=True)
                for job in [j for j in jobs if j[1].done()]:
                    jobs.remove(job)
                    utterances += 1
                    over |= finished(job[0], job[1].result(), early=job[2])
                if over:
                    break
                for cue in session.tick(time.monotonic()):
                    print(f"  stride: {cue.text}", flush=True)
                if isinstance(player, AudioPlayer):
                    for s in player.dropped():
                        session.on_dropped(s)
    except KeyboardInterrupt:
        pass
    finally:
        pool.shutdown(wait=True)
        mic.close()
        player.close()
        session.flush()
        log.write({"type": "session_end", "wall": datetime.now().isoformat(timespec="seconds")})
        log.close()
        if guide is not None:
            print(guide.summary())
        print(f"\nstride: session saved to {log.path}")
    return 0


def _show(session: Session, u: Utterance, t: Transcript | None, early: bool = False) -> Heard:
    h = session.heard(u, t, time.monotonic(), early)
    said = f'"{h.transcript}"' if h.transcript else "(no speech)"
    slot = f" {h.intent.seconds}s" if h.intent.seconds is not None else ""
    stt_ms = f" · stt {t.seconds * 1000:.0f} ms" if t else ""
    stt_ms += " (early)" if early else ""
    hang = f" · wait {u.hangover_s * 1000:.0f} ms" if u.hangover_s is not None else ""
    print(f"  you: {said} → {h.intent.kind.value}{slot}{stt_ms}{hang}", flush=True)
    if u.floor_db <= SILENCE_DB:
        print(SILENT_HINT, flush=True)
    print(f"  stride: {h.reply.text}", flush=True)
    return h
