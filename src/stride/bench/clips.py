"""Importing recorded command clips: validate them, measure their levels, write a manifest.

The recording page (``docs/record/``) saves each clip as ``<name>.wav`` plus a ``<name>.json``
sidecar, in one Drive folder per speaker. Download that folder, unzip it under
``bench/data/recordings/`` (gitignored) and run ``stride bench import``. The result is
``bench/data/manifests/clips.jsonl``: one line per clip, with its label, reference text, levels
and a checksum. That manifest is what later steps (splits, mixing, the benchmark) read.

Levels are measured, never changed: clips keep their natural loudness (see docs/decisions.md).
"""

from __future__ import annotations

import hashlib
import json
import re
import wave
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from statistics import median
from typing import Any

import numpy as np
import numpy.typing as npt

from stride.audio.levels import Levels, measure
from stride.bench.phrases import Phrase, PhraseGroup

NAME_RE = re.compile(r"^(S\d{2,3})_([A-Za-z0-9-]{1,40})_([a-z]\d{2})$")
DELIVERIES = ("calm", "post_rep")

# Thresholds for audit flags. They describe a clip; they never drop one.
QUIET_DBFS = -40.0  # typical speech level below this
NOISY_GAP_DB = 15.0  # speech less than this far above the background
NEAR_CLIP_DBFS = -1.0
SHORT_SECONDS = 0.5


class ClipError(ValueError):
    pass


@dataclass(frozen=True)
class ClipRecord:
    id: str
    speaker: str
    session: str
    phrase_id: str
    phrase_version: int
    group: str
    delivery: str
    intent: dict[str, Any]  # the true label: {"kind": ..., "seconds": ..., ...}
    reference: str | None  # words said, for WER; own_words clips use what the speaker typed
    exertion: str | None
    device_type: str | None
    sample_rate: int
    path: str  # relative to the recordings folder
    sha256: str
    recorded_on: str | None  # date only
    levels: Levels
    page_problems: list[str] = field(default_factory=list)
    flags: list[str] = field(default_factory=list)


def read_wav(path: Path) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.int16], int]:
    """Read a 16-bit PCM WAV as (mono float in [-1, 1], raw mono int16, sample rate)."""
    with wave.open(str(path), "rb") as w:
        if w.getsampwidth() != 2:
            raise ClipError(f"{path.name}: expected 16-bit PCM, got {8 * w.getsampwidth()}-bit")
        sr, ch = w.getframerate(), w.getnchannels()
        raw = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2")
    if ch > 1:
        raw = raw.reshape(-1, ch)[:, 0]  # the page records mono; take the first channel if not
    return raw.astype(np.float64) / 32768.0, raw, sr


def flags_for(lv: Levels) -> list[str]:
    out = []
    if lv.clipped_samples:
        out.append("clipped")
    elif lv.peak_dbfs > NEAR_CLIP_DBFS:
        out.append("near_clip")
    if lv.speech_dbfs < QUIET_DBFS:
        out.append("quiet")
    if lv.gap_db < NOISY_GAP_DB:
        out.append("noisy")
    if lv.seconds < SHORT_SECONDS:
        out.append("short")
    return out


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_clip(wav: Path, root: Path, phrases: dict[str, Phrase], phrase_version: int) -> ClipRecord:
    """Validate one clip against its sidecar and the phrase set, and measure it."""
    name = wav.stem
    m = NAME_RE.match(name)
    if not m:
        raise ClipError(f"{name}: not a clip name (want S07_calm_r03)")
    speaker, session, phrase_id = m.groups()
    sidecar = wav.with_suffix(".json")
    if not sidecar.exists():
        raise ClipError(f"{name}: missing {sidecar.name}")
    meta = json.loads(sidecar.read_text(encoding="utf-8"))
    for key, want in (("name", name), ("speaker", speaker), ("phrase_id", phrase_id)):
        if meta.get(key) != want:
            raise ClipError(f"{name}: sidecar {key}={meta.get(key)!r}, file name says {want!r}")
    if meta.get("phrase_version") != phrase_version:
        raise ClipError(
            f"{name}: recorded with phrase set v{meta.get('phrase_version')}, "
            f"current is v{phrase_version}"
        )
    phrase = phrases.get(phrase_id)
    if phrase is None:
        raise ClipError(f"{name}: unknown phrase id {phrase_id!r}")
    delivery = meta.get("delivery")
    if delivery not in DELIVERIES:
        raise ClipError(f"{name}: delivery {delivery!r} is not one of {DELIVERIES}")

    if phrase.group is PhraseGroup.OWN_WORDS:
        typed = (meta.get("typed_text") or "").strip()
        reference = typed or None
    else:
        reference = phrase.text

    x, raw, sr = read_wav(wav)
    if meta.get("sample_rate") not in (None, sr):
        raise ClipError(f"{name}: sidecar says {meta['sample_rate']} Hz, file is {sr} Hz")
    try:
        levels = measure(x, raw, sr)
    except ValueError as e:
        raise ClipError(f"{name}: {e}") from e
    flags = flags_for(levels)
    if reference is None:
        flags.append("no_reference")
    if meta.get("kept_with_problems"):
        flags.append("kept_with_problems")

    label = phrase.label
    intent: dict[str, Any] = {"kind": label.kind.value}
    intent.update(
        {k: v for k, v in (("seconds", label.seconds), ("reps", label.reps),
                           ("distance_m", label.distance_m)) if v is not None}
    )  # fmt: skip
    recorded_at = meta.get("recorded_at")
    # Deliberately not copied: device_label (Bluetooth names often contain a person's name),
    # user_agent, and the exact recording time.
    return ClipRecord(
        id=name,
        speaker=speaker,
        session=session,
        phrase_id=phrase_id,
        phrase_version=phrase_version,
        group=phrase.group.value,
        delivery=delivery,
        intent=intent,
        reference=reference,
        exertion=meta.get("exertion"),
        device_type=meta.get("device_type"),
        sample_rate=sr,
        path=wav.relative_to(root).as_posix(),
        sha256=_sha256(wav),
        recorded_on=recorded_at[:10] if isinstance(recorded_at, str) else None,
        levels=levels,
        page_problems=list(meta.get("problems") or []),
        flags=flags,
    )


def import_clips(
    root: Path, phrases: Sequence[Phrase], phrase_version: int
) -> tuple[list[ClipRecord], list[str]]:
    """Every valid clip under ``root`` (sorted by id), plus one message per rejected file."""
    by_id = {p.id: p for p in phrases}
    records: dict[str, ClipRecord] = {}
    errors: list[str] = []
    for wav in sorted(root.rglob("*.wav")):
        try:
            rec = load_clip(wav, root, by_id, phrase_version)
        except (ClipError, OSError, EOFError, wave.Error, json.JSONDecodeError) as e:
            errors.append(str(e) if isinstance(e, ClipError) else f"{wav.name}: {e}")
            continue
        if rec.id in records:
            errors.append(f"{rec.id}: duplicate ({records[rec.id].path} and {rec.path})")
            continue
        records[rec.id] = rec
    return [records[k] for k in sorted(records)], errors


# --- label fixes ----------------------------------------------------------------------------
# A clip's label comes from the prompt it answered. Sometimes the audio doesn't match: a mic check
# instead of the command, or a typo in typed own-words text. bench/label_fixes.toml lists each
# correction with a reason, so every change to the data is visible and reviewable. Decided by
# listening, never by looking at model results.

FIX_ACTIONS = ("drop", "fix")


@dataclass(frozen=True)
class LabelFix:
    id: str
    action: str  # "drop": not a usable clip | "fix": keep with the changes below
    reason: str
    reference: str | None = None
    intent: dict[str, Any] | None = None
    flag: str | None = None  # e.g. "ambiguous": kept, but can be reported with and without


def load_fixes(path: Path) -> list[LabelFix]:
    import tomllib

    with path.open("rb") as f:
        d = tomllib.load(f)
    out = []
    for i, e in enumerate(d.get("fix", [])):
        try:
            fx = LabelFix(**e)
        except TypeError as err:
            raise ClipError(f"{path}: fix #{i + 1}: {err}") from err
        if fx.action not in FIX_ACTIONS:
            raise ClipError(f"{path}: {fx.id}: action must be one of {FIX_ACTIONS}")
        if not fx.reason.strip():
            raise ClipError(f"{path}: {fx.id}: every fix needs a reason")
        if fx.action == "fix" and fx.reference is None and fx.intent is None and fx.flag is None:
            raise ClipError(f"{path}: {fx.id}: a fix must change something")
        out.append(fx)
    if len({f.id for f in out}) != len(out):
        raise ClipError(f"{path}: a clip is listed twice")
    return out


def apply_fixes(
    records: Sequence[ClipRecord], fixes: Sequence[LabelFix]
) -> tuple[list[ClipRecord], list[str]]:
    """Records with the fixes applied, plus one line per fix. A fix for a clip that isn't there
    is an error, so the list can't quietly go stale."""
    by_id = {f.id: f for f in fixes}
    missing = sorted(set(by_id) - {r.id for r in records})
    if missing:
        raise ClipError(f"label fixes for clips that don't exist: {', '.join(missing)}")
    out, notes = [], []
    for r in records:
        fx = by_id.get(r.id)
        if fx is None:
            out.append(r)
            continue
        notes.append(f"{fx.action:4} {r.id}: {fx.reason}")
        if fx.action == "drop":
            continue
        changed = fx.reference is not None or fx.intent is not None
        flags = [*r.flags, *(["label_fixed"] if changed else []), *([fx.flag] if fx.flag else [])]
        out.append(
            replace(
                r,
                reference=fx.reference if fx.reference is not None else r.reference,
                intent=fx.intent if fx.intent is not None else r.intent,
                flags=flags,
            )
        )
    return out, notes


# --- manifest ---------------------------------------------------------------------------------


def write_manifest(records: Iterable[ClipRecord], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(asdict(r), sort_keys=True, ensure_ascii=False) for r in records]
    path.write_text("".join(line + "\n" for line in lines), encoding="utf-8")


def read_manifest(path: Path) -> list[ClipRecord]:
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            d = json.loads(line)
            d["levels"] = Levels(**d["levels"])
            out.append(ClipRecord(**d))
    return out


# --- audit ------------------------------------------------------------------------------------


def audit(records: Sequence[ClipRecord]) -> str:
    """Per-speaker level table plus every flagged clip, as plain text."""
    by: dict[str, list[ClipRecord]] = defaultdict(list)
    for r in records:
        by[r.speaker].append(r)
    head = (
        f"{'speaker':8} {'clips':>5} {'calm':>5} {'post':>5} {'rate':>12} "
        f"{'speech':>7} {'gap':>6} {'gap_min':>7} {'flagged':>7}"
    )
    rows = [head, "-" * len(head)]
    for spk in sorted(by):
        rs = by[spk]
        rates = ",".join(str(r) for r in sorted({r.sample_rate for r in rs}))
        rows.append(
            f"{spk:8} {len(rs):5d} {sum(r.delivery == 'calm' for r in rs):5d} "
            f"{sum(r.delivery == 'post_rep' for r in rs):5d} {rates:>12} "
            f"{median(r.levels.speech_dbfs for r in rs):7.1f} "
            f"{median(r.levels.gap_db for r in rs):6.1f} "
            f"{min(r.levels.gap_db for r in rs):7.1f} "
            f"{sum(bool(r.flags) for r in rs):7d}"
        )
    rows.append("")
    rows.append(
        f"{len(records)} clips, {len(by)} speakers. speech = typical speech level (dBFS); "
        "gap = speech above the clip's own background (dB)."
    )
    flagged = [r for r in records if r.flags]
    if flagged:
        rows += ["", "Flagged clips (kept; flags describe, they don't filter):"]
        for r in flagged:
            lv = r.levels
            extra = f" clip_run={lv.longest_clip_run}" if lv.clipped_samples else ""
            rows.append(
                f"  {r.id:22} {', '.join(r.flags):32} speech={lv.speech_dbfs:.1f} "
                f"gap={lv.gap_db:.1f} peak={lv.peak_dbfs:.1f}{extra}"
            )
    return "\n".join(rows)
