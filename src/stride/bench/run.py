"""Running the benchmark: each mix through an enhancer and a speech-to-text model, saved as it goes.

One results file per configuration (``bench/data/results/<config>.jsonl``), one line per mix. Runs
resume: mixes already in the file are skipped, so a run can be stopped and continued, and adding
mixes or configurations only computes what's new. Scoring is a separate step that reads these
files, so changing a metric never needs a re-run.

The live app's settings are what's measured: CPU, int8, beam 5. Apple's GPU is ~2x faster but
changes about 1 transcript in 5 (fp16 vs int8), so it would measure a model stride doesn't run.
"""

from __future__ import annotations

import json
import platform
import time
from collections.abc import Callable, Iterable, Iterator, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from stride import __version__
from stride.audio.vad import Audio
from stride.bench.clips import ClipRecord
from stride.bench.mix import seed_for
from stride.bench.noise import NoiseRecord
from stride.bench.specs import GRID_VERSION, MixRow, render_row
from stride.enhance import Enhancer
from stride.stt import Transcriber

STT_MODELS = ("tiny.en", "base.en", "small.en")


@dataclass(frozen=True)
class RunConfig:
    stt: str  # a faster-whisper model name
    enhancer: str = "none"
    prompt: bool = True  # the command vocabulary as Whisper's initial prompt
    beam: int = 5
    allow_blank: bool = False  # let the decoder write nothing (models fine-tuned for that)

    @property
    def key(self) -> str:
        p = "prompt" if self.prompt else "noprompt"
        blank = "__blank" if self.allow_blank else ""
        return f"{self.stt}__{self.enhancer}__{p}__beam{self.beam}{blank}"


def row_key(row: MixRow) -> str:
    return f"{row.spec.id}/{row.task}"


def select(
    rows: Iterable[MixRow],
    split: str | None = None,
    task: str | None = "asr",
    sample: float = 1.0,
    seed: str = "bench-sample-v1",
) -> list[MixRow]:
    """Rows of one split and task. ``sample`` keeps that fraction of *clips* (all their mixes),
    chosen by a stable hash: a sample is the same on every run, a larger sample contains a smaller
    one, and every noise and SNR of a kept clip stays, so per-condition comparisons stay paired."""
    if not 0 < sample <= 1:
        raise ValueError("sample must be in (0, 1]")
    out = []
    for r in rows:
        if split and r.split != split:
            continue
        if task and r.task != task:
            continue
        if sample < 1 and seed_for(seed, r.spec.clip_id) / 2**64 >= sample:
            continue
        out.append(r)
    return out


def done_keys(path: Path) -> set[str]:
    if not path.exists():
        return set()
    keys = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            keys.add(json.loads(line)["mix"])
    return keys


def read_results(path: Path) -> dict[str, dict[str, Any]]:
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            d = json.loads(line)
            out[d["mix"]] = d
    return out


# --- the work for one mix (also what each worker process runs) --------------------------------


@dataclass
class _Context:
    clips: dict[str, ClipRecord]
    noises: dict[str, NoiseRecord]
    recordings: Path
    noise_root: Path
    enhancer: Enhancer
    stt: Transcriber


def process(ctx: _Context, row: MixRow) -> dict[str, Any]:
    mix = render_row(row, ctx.clips, ctx.noises, ctx.recordings, ctx.noise_root)
    audio: Audio = mix.audio.astype(np.float32)
    t0 = time.perf_counter()
    cleaned = ctx.enhancer.enhance(audio)
    enhance_s = time.perf_counter() - t0
    tr = ctx.stt.transcribe(cleaned)
    return {
        "mix": row_key(row),
        "text": tr.text,
        "stt_s": round(tr.seconds, 4),
        "enhance_s": round(enhance_s, 4),
        "audio_s": round(len(audio) / 16000, 3),
        "avg_logprob": None if tr.avg_logprob is None else round(tr.avg_logprob, 4),
        "no_speech_prob": None if tr.no_speech_prob is None else round(tr.no_speech_prob, 4),
    }


_CTX: _Context | None = None


def _init_worker(
    cfg: RunConfig, threads: int, clips: Path, noise: Path, recordings: Path, noise_root: Path
) -> None:
    global _CTX
    from stride.bench.clips import read_manifest
    from stride.bench.noise import read_manifest as read_noise
    from stride.enhance import load_enhancer
    from stride.stt.whisper import WhisperTranscriber

    _CTX = _Context(
        clips={c.id: c for c in read_manifest(clips)},
        noises={n.id: n for n in read_noise(noise)},
        recordings=recordings,
        noise_root=noise_root,
        enhancer=load_enhancer(cfg.enhancer),
        stt=WhisperTranscriber(
            cfg.stt, "int8", cfg.prompt, cfg.beam, cpu_threads=threads, allow_blank=cfg.allow_blank
        ),
    )


def _work(row: MixRow) -> dict[str, Any]:
    assert _CTX is not None, "worker not initialized"
    return process(_CTX, row)


# --- a whole run ------------------------------------------------------------------------------


def _meta(cfg: RunConfig, workers: int) -> dict[str, Any]:
    versions = {}
    for mod in ("faster_whisper", "ctranslate2", "numpy", "soxr", "pyrnnoise", "df"):
        try:
            from importlib.metadata import version

            name = {"df": "deepfilternet", "faster_whisper": "faster-whisper"}.get(mod, mod)
            versions[mod] = version(name)
        except Exception:
            continue
    return {
        "config": asdict(cfg),
        "key": cfg.key,
        "stride": __version__,
        "grid_version": GRID_VERSION,
        "versions": versions,
        "machine": f"{platform.machine()} {platform.mac_ver()[0] or platform.system()}",
        "python": platform.python_version(),
        "workers": workers,
        "started": datetime.now().isoformat(timespec="seconds"),
    }


def run(
    cfg: RunConfig,
    rows: Sequence[MixRow],
    out_dir: Path,
    *,
    clips: Path,
    noise: Path,
    recordings: Path,
    noise_root: Path,
    workers: int = 4,
    threads: int = 2,
    progress: Callable[[int, int, float], None] | None = None,
) -> Path:
    """Transcribe every row not yet in ``<out_dir>/<cfg.key>.jsonl``; return that path."""
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{cfg.key}.jsonl"
    done = done_keys(path)
    todo = [r for r in rows if row_key(r) not in done]
    if not todo:
        return path
    with (out_dir / f"{cfg.key}.meta.jsonl").open("a", encoding="utf-8") as m:
        m.write(json.dumps({**_meta(cfg, workers), "mixes": len(todo)}) + "\n")
    init = (cfg, threads, clips, noise, recordings, noise_root)
    t0 = time.perf_counter()
    with path.open("a", encoding="utf-8") as f:
        for i, res in enumerate(_results(todo, workers, init), 1):
            f.write(json.dumps(res) + "\n")
            f.flush()  # a stopped run keeps everything finished so far
            if progress:
                progress(i, len(todo), time.perf_counter() - t0)
    return path


def _results(
    rows: Sequence[MixRow], workers: int, init: tuple[Any, ...]
) -> Iterator[dict[str, Any]]:
    if workers <= 1:
        _init_worker(*init)
        for r in rows:
            yield _work(r)
        return
    with ProcessPoolExecutor(workers, initializer=_init_worker, initargs=init) as ex:
        yield from ex.map(_work, rows, chunksize=8)
