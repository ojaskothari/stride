"""Natural post-rep speech: free-form commands said right after hard reps.

Labels: bench/natural_labels.toml.

A separate, always-test set. It never enters the main clip manifest, so the frozen benchmark grids
and the training bundle can't pick it up. Scored once, with the frozen methods, at the final test.
"""

from __future__ import annotations

import hashlib
import json
import tomllib
import wave
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from stride.bench.clips import read_wav
from stride.bench.mix import to_16k
from stride.bench.score import command_correct, label_intent, word_errors
from stride.intent import Intent


class NaturalError(ValueError):
    pass


@dataclass(frozen=True)
class NaturalClip:
    id: str
    speaker: str
    session: str
    device: str
    said: str  # what the speaker said, from listening
    intent: dict[str, Any]  # {"kind": ..., slots}
    note: str | None
    path: str  # relative to the audio root
    sha256: str
    seconds: float
    sample_rate: int
    delivery: str = "post_rep"


def load_labels(path: Path) -> list[dict[str, Any]]:
    """Each clip's label, with the file-level fields filled in. Validates every intent."""
    d = tomllib.loads(path.read_text(encoding="utf-8"))
    out, seen = [], set()
    for c in d.get("clip", []):
        cid = c["id"]
        if cid in seen:
            raise NaturalError(f"{cid}: listed twice")
        seen.add(cid)
        if not c.get("said", "").strip():
            raise NaturalError(f"{cid}: empty `said`")
        try:
            label_intent(c["intent"])
        except (KeyError, ValueError, TypeError) as e:
            raise NaturalError(f"{cid}: bad intent {c.get('intent')!r}: {e}") from e
        speaker = c.get("speaker", d["speaker"])
        out.append(
            {
                "id": cid,
                "speaker": speaker,
                "session": c.get("session", d["session"]),
                "device": c.get("device", d["device"]),
                "said": c["said"],
                "intent": dict(c["intent"]),
                "note": c.get("note"),
                "path": c.get("file", f"{speaker}/{cid}.wav"),
            }
        )
    return out


def build(labels: Path, root: Path) -> list[NaturalClip]:
    """Every labeled clip, measured from its WAV under ``root``. A missing file is an error."""
    out = []
    for lab in load_labels(labels):
        wav = root / lab["path"]
        if not wav.exists():
            raise NaturalError(f"{lab['id']}: missing {wav}")
        try:
            x, _, sr = read_wav(wav)
        except (ValueError, wave.Error, EOFError) as e:
            raise NaturalError(f"{lab['id']}: {e}") from e
        out.append(
            NaturalClip(
                **lab,
                sha256=hashlib.sha256(wav.read_bytes()).hexdigest(),
                seconds=round(len(x) / sr, 3),
                sample_rate=sr,
            )
        )
    return out


def write_manifest(clips: list[NaturalClip], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(asdict(c), sort_keys=True, ensure_ascii=False) for c in clips]
    path.write_text("".join(line + "\n" for line in lines), encoding="utf-8")


def read_manifest(path: Path) -> list[NaturalClip]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [NaturalClip(**json.loads(line)) for line in lines if line.strip()]


# --- scoring ------------------------------------------------------------------------------------


@dataclass(frozen=True)
class NaturalScore:
    correct: int
    n: int
    word_errors: int
    words: int

    @property
    def accuracy(self) -> float:
        return self.correct / self.n if self.n else float("nan")

    @property
    def wer(self) -> float:
        return self.word_errors / self.words if self.words else float("nan")


def score(
    clips: list[NaturalClip], texts: dict[str, str], parser: Callable[[str], Intent]
) -> tuple[NaturalScore, list[dict[str, Any]]]:
    """Command accuracy over every clip (a non-command must parse to UNKNOWN) and corpus WER
    against what the speaker said. Too few clips for an interval: report the count with it."""
    rows, correct, errs, words = [], 0, 0, 0
    for c in clips:
        text = texts[c.id]
        ok = command_correct(c.intent, text, parser)
        e, w = word_errors(c.said, text)
        correct, errs, words = correct + ok, errs + e, words + w
        rows.append({"id": c.id, "said": c.said, "heard": text, "correct": ok})
    return NaturalScore(correct, len(clips), errs, words), rows


def load_16k(clip: NaturalClip, root: Path) -> npt.NDArray[np.float32]:
    x, _, sr = read_wav(root / clip.path)
    return to_16k(x, sr).astype(np.float32)
