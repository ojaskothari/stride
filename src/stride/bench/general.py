"""General speech for the forgetting check (M5): a fixed sample of LibriSpeech test-clean.

A model fine-tuned on 45 workout phrases can get worse at everything else ("catastrophic
forgetting"). Word error rate on ordinary read English, before and after fine-tuning, measures
that. Only a seeded sample is kept (16 kHz WAVs plus a committed manifest); the rest of the
download is deleted.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt

from stride.bench.mix import seed_for, to_16k
from stride.bench.noise import Source, fetch
from stride.bench.score import Estimate

LIBRISPEECH = Source(
    name="librispeech-test-clean",
    url="https://www.openslr.org/resources/12/test-clean.tar.gz",
    kind="tar.gz",
    checksum="sha256:39fde525e59672dc6d1551919b1478f724438a95aa55f874b576be21967e6c23",
    license="CC BY 4.0",
    attribution="V. Panayotov, G. Chen, D. Povey, S. Khudanpur. LibriSpeech. ICASSP 2015",
    include=("*.flac", "*.trans.txt"),
)
# Replay speech for training (M5 run 2+): different speakers and sentences from test-clean,
# which stays the forgetting check.
LIBRISPEECH_DEV = Source(
    name="librispeech-dev-clean",
    url="https://www.openslr.org/resources/12/dev-clean.tar.gz",
    kind="tar.gz",
    checksum="sha256:76f87d090650617fca0cac8f88b9416e0ebf80350acb97b343a85fa903728ab3",
    license="CC BY 4.0",
    attribution=LIBRISPEECH.attribution,
    include=("*.flac", "*.trans.txt"),
)
SOURCES = {"test-clean": LIBRISPEECH, "dev-clean": LIBRISPEECH_DEV}
SAMPLE = 200
MAX_SECONDS = 20.0  # Whisper's window is 30 s; keep well inside it
SEED = "general-v1"


@dataclass(frozen=True)
class Utterance:
    id: str  # LibriSpeech id: speaker-chapter-index
    text: str  # reference transcript (upper case, no punctuation, as LibriSpeech ships it)
    path: str  # relative to the general-speech root
    seconds: float
    sha256: str


def transcripts(root: Path) -> dict[str, tuple[str, Path]]:
    """id -> (text, flac path) for every utterance under ``root``."""
    out = {}
    for t in sorted(root.rglob("*.trans.txt")):
        for line in t.read_text(encoding="utf-8").splitlines():
            uid, _, text = line.partition(" ")
            if text:
                out[uid] = (text, t.parent / f"{uid}.flac")
    return out


def choose(ids: Sequence[str], n: int, seed: str = SEED) -> list[str]:
    """A stable order over ids (hash, not position), so the sample never depends on file order."""
    return sorted(ids, key=lambda i: seed_for(seed, i))[: max(0, n)]


def build(
    root: Path,
    manifest: Path,
    n: int = SAMPLE,
    download: Callable[[Source, Path], tuple[str, int]] = fetch,
    source: Source = LIBRISPEECH,
    exclude: frozenset[str] = frozenset(),  # transcripts to skip (the forgetting check's)
) -> list[Utterance]:
    """Download LibriSpeech test-clean, keep ``n`` utterances as 16 kHz WAVs, write the manifest."""
    import soundfile as sf

    src_dir = root / "_src"
    checksum, files = download(source, src_dir)
    print(f"{source.name}: {files} files, {checksum}")
    found = transcripts(src_dir / source.name)
    kept: list[Utterance] = []
    for uid in choose(list(found), len(found)):
        if len(kept) == n:
            break
        text, flac = found[uid]
        if text in exclude:
            continue
        x, sr = sf.read(flac, dtype="float32")
        if len(x) / sr > MAX_SECONDS:
            continue
        y = to_16k(np.asarray(x, dtype=np.float64), sr)
        rel = f"{uid}.wav"
        sf.write(root / rel, y, 16_000, subtype="PCM_16")
        digest = hashlib.sha256((root / rel).read_bytes()).hexdigest()
        kept.append(Utterance(uid, text, rel, round(len(y) / 16_000, 3), digest))
    shutil.rmtree(src_dir, ignore_errors=True)
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text("".join(json.dumps(asdict(u)) + "\n" for u in kept), encoding="utf-8")
    return kept


def read_manifest(path: Path) -> list[Utterance]:
    return [
        Utterance(**json.loads(line))
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def transcribe_all(
    utterances: Sequence[Utterance],
    root: Path,
    out: Path,
    transcribe: Callable[[npt.NDArray[np.float32]], str],
) -> Path:
    """Transcribe every utterance not yet in ``out`` (JSONL: id, text). Resumable."""
    import soundfile as sf

    done = set()
    if out.exists():
        done = {json.loads(line)["id"] for line in out.read_text().splitlines() if line.strip()}
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("a", encoding="utf-8") as f:
        for u in utterances:
            if u.id in done:
                continue
            x, _ = sf.read(root / u.path, dtype="float32")
            f.write(json.dumps({"id": u.id, "text": transcribe(x)}) + "\n")
            f.flush()
    return out


def general_wer(utterances: Sequence[Utterance], results: Path, reps: int = 2000) -> Estimate:
    """Corpus WER on general speech, with an utterance bootstrap."""
    from stride.bench.score import bootstrap, wer, word_errors

    got = {d["id"]: d["text"] for d in map(json.loads, results.read_text().splitlines()) if d}
    pairs = [word_errors(u.text, got[u.id]) for u in utterances if u.id in got]
    if not pairs:
        return Estimate(float("nan"), float("nan"), float("nan"), 0, 0)
    errs = np.array([e for e, _ in pairs], dtype=np.float64)
    words = np.array([n for _, n in pairs], dtype=np.float64)

    def stat(idx: npt.NDArray[np.float64]) -> float:
        ii = idx.astype(np.int64)
        return float(errs[ii].sum() / max(1.0, float(words[ii].sum())))

    est = bootstrap([float(i) for i in range(len(pairs))], list(range(len(pairs))), stat, reps=reps)
    return Estimate(wer(pairs), est.low, est.high, est.n, est.clusters)
