"""The public noise set: download, select, convert to 16 kHz, and write the noise manifest.

``bench/noise_sources.toml`` says where each dataset comes from (URL, checksum, license) and which
of its files are used, under which category. ``stride bench noise fetch`` downloads and extracts
only those files into ``bench/data/noise/src/`` (gitignored); archives are deleted after
extraction, and a tar.gz is streamed, so the full archive never has to fit on disk.
``stride bench noise build`` converts the picked files to 16 kHz mono WAV under
``bench/data/noise/16k/`` and writes ``bench/data/manifests/noise.jsonl``.

Each noise file has a ``group``: the recording it was cut from. Splits use the group, so two clips
of the same original recording never end up on both sides of train / test.
"""

from __future__ import annotations

import fnmatch
import hashlib
import http.client
import json
import tarfile
import time
import tomllib
import urllib.request
import wave
import zipfile
from collections.abc import Callable, Iterator
from dataclasses import asdict, dataclass
from pathlib import Path, PurePosixPath
from typing import IO, Any, Protocol

import numpy as np

from stride.bench.mix import SR, to_16k

CHUNK = 1 << 20


class NoiseError(ValueError):
    pass


@dataclass(frozen=True)
class Source:
    name: str
    url: str
    kind: str  # "zip" | "tar.gz" | "local"
    checksum: str | None  # "md5:<hex>" or "sha256:<hex>"; None = not pinned yet
    license: str
    attribution: str
    include: tuple[str, ...]  # globs over archive member paths


@dataclass(frozen=True)
class Pick:
    source: str
    glob: str  # over paths under bench/data/noise/src/<source>/
    category: str
    group: str  # "file" | "dir" | "esc50" (fold-SRC-take-class.wav -> SRC)
    license: str | None = None  # overrides the source's license for these files


@dataclass(frozen=True)
class NoiseRecord:
    id: str
    category: str
    source: str
    group: str
    license: str
    original: str  # path under src/<source>/
    original_sha256: str
    path: str  # 16 kHz file, relative to bench/data/noise/
    seconds: float


def load_sources(path: Path) -> tuple[list[Source], list[Pick]]:
    with path.open("rb") as f:
        d = tomllib.load(f)
    try:
        sources = [
            Source(
                name=s["name"],
                url=s.get("url", ""),
                kind=s["kind"],
                checksum=s.get("checksum"),
                license=s["license"],
                attribution=s["attribution"],
                include=tuple(s.get("include", [])),
            )
            for s in d.get("source", [])
        ]
        names = {s.name for s in sources}
        picks = [Pick(**p) for p in d.get("pick", [])]
    except (KeyError, TypeError) as e:
        raise NoiseError(f"bad noise sources file {path}: {e}") from e
    for s in sources:
        if s.kind not in ("zip", "tar.gz", "local"):
            raise NoiseError(f"{s.name}: unknown kind {s.kind!r}")
        if s.checksum and not s.checksum.startswith(("md5:", "sha256:")):
            raise NoiseError(f"{s.name}: checksum must start with md5: or sha256:")
    for p in picks:
        if p.source not in names:
            raise NoiseError(f"pick {p.glob!r}: unknown source {p.source!r}")
        if p.group not in ("file", "dir", "esc50"):
            raise NoiseError(f"pick {p.glob!r}: unknown group rule {p.group!r}")
    if len(names) != len(sources):
        raise NoiseError("duplicate source names")
    return sources, picks


# --- fetching -------------------------------------------------------------------------------


def _open_at(url: str, offset: int) -> IO[bytes]:
    req = urllib.request.Request(url, headers={"Range": f"bytes={offset}-"} if offset else {})
    resp = urllib.request.urlopen(req, timeout=60)
    if offset and getattr(resp, "status", 206) != 206:
        resp.close()
        raise NoiseError(f"{url}: server ignored the resume request")
    return resp  # type: ignore[no-any-return]


class Resuming:
    """A download stream that reconnects where it left off (HTTP Range) when the connection
    drops, so one hiccup doesn't throw away gigabytes. Readers above it never notice."""

    def __init__(
        self,
        open_at: Callable[[int], IO[bytes]],
        retries: int = 30,
        backoff_s: float = 2.0,
        max_wait_s: float = 60.0,
    ) -> None:
        self.open_at, self.retries = open_at, retries
        self.backoff_s, self.max_wait_s = backoff_s, max_wait_s
        self.pos, self.reconnects = 0, 0
        self.raw: IO[bytes] | None = open_at(0)

    def read(self, n: int = -1) -> bytes:
        # Reconnecting can fail too (Wi-Fi gone, DNS down), so it is retried like a failed read.
        # With the defaults this rides out roughly 25 minutes without a connection.
        for attempt in range(self.retries + 1):
            try:
                if self.raw is None:
                    self.raw = self.open_at(self.pos)
                    self.reconnects += 1
                b = self.raw.read(n)
                self.pos += len(b)
                return b
            except (OSError, http.client.HTTPException) as e:
                if attempt == self.retries:
                    raise NoiseError(f"download failed at byte {self.pos}: {e}") from e
                if self.raw is not None:
                    self.raw.close()
                    self.raw = None
                time.sleep(min(self.max_wait_s, self.backoff_s * (attempt + 1)))
        raise AssertionError("unreachable")

    def close(self) -> None:
        if self.raw is not None:
            self.raw.close()


class _Readable(Protocol):
    def read(self, n: int = -1, /) -> bytes: ...


class _Hashing:
    """A read-only stream that hashes everything read through it."""

    def __init__(self, raw: _Readable, algo: str) -> None:
        self.raw, self.h = raw, hashlib.new(algo)

    def read(self, n: int = -1) -> bytes:
        b = self.raw.read(n)
        self.h.update(b)
        return b

    def drain(self) -> None:
        while self.read(CHUNK):
            pass


def _algo(src: Source) -> str:
    return src.checksum.split(":", 1)[0] if src.checksum else "sha256"


def _verify(src: Source, digest: str) -> str:
    got = f"{_algo(src)}:{digest}"
    if src.checksum and got != src.checksum:
        raise NoiseError(f"{src.name}: checksum mismatch, expected {src.checksum}, got {got}")
    return got


def _safe_member(name: str) -> PurePosixPath | None:
    p = PurePosixPath(name)
    if p.is_absolute() or ".." in p.parts or not p.parts:
        return None
    return p


def _wanted(src: Source, name: str) -> bool:
    return any(fnmatch.fnmatch(name, g) for g in src.include)


def _write(dest: Path, data: IO[bytes]) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("wb") as out:
        while b := data.read(CHUNK):
            out.write(b)


def fetch(src: Source, root: Path) -> tuple[str, int]:
    """Download ``src`` and extract its included files under ``root/<name>/``.

    Returns (checksum, files extracted). Raises on a checksum mismatch; files already extracted
    from a mismatching download are removed.
    """
    if src.kind == "local":
        return "", 0
    out_dir = root / src.name
    written: list[Path] = []
    resp = Resuming(lambda offset: _open_at(src.url, offset))
    try:
        stream = _Hashing(resp, _algo(src))
        if src.kind == "tar.gz":
            with tarfile.open(fileobj=stream, mode="r|gz") as tar:  # type: ignore[call-overload]
                for m in tar:
                    p = _safe_member(m.name)
                    if p is None or not m.isfile() or not _wanted(src, m.name):
                        continue
                    f = tar.extractfile(m)
                    if f is not None:
                        _write(out_dir / p, f)
                        written.append(out_dir / p)
            stream.drain()
        else:  # zip needs random access: download, extract, delete
            tmp = root / "_downloads" / f"{src.name}.zip"
            _write(tmp, stream)  # type: ignore[arg-type]
            try:
                with zipfile.ZipFile(tmp) as z:
                    for info in z.infolist():
                        p = _safe_member(info.filename)
                        if p is None or info.is_dir() or not _wanted(src, info.filename):
                            continue
                        with z.open(info) as f:
                            _write(out_dir / p, f)
                        written.append(out_dir / p)
            finally:
                tmp.unlink(missing_ok=True)
    finally:
        resp.close()
    if resp.reconnects:
        print(f"{src.name}: resumed after {resp.reconnects} dropped connection(s)")
    try:
        got = _verify(src, stream.h.hexdigest())
    except NoiseError:
        for w in written:
            w.unlink(missing_ok=True)
        raise
    return got, len(written)


# --- building -------------------------------------------------------------------------------


def _group(pick: Pick, rel: PurePosixPath) -> str:
    if pick.group == "file":
        return f"{pick.source}:{rel.as_posix()}"
    if pick.group == "dir":
        return f"{pick.source}:{rel.parent.as_posix()}"
    parts = rel.stem.split("-")  # ESC-50: {fold}-{src_file}-{take}-{class}.wav
    if len(parts) != 4:
        raise NoiseError(f"{rel}: not an ESC-50 file name")
    return f"{pick.source}:{parts[1]}"


def _read_any_wav(path: Path) -> tuple[np.ndarray[Any, np.dtype[np.float64]], int]:
    with wave.open(str(path), "rb") as w:
        width, ch, sr = w.getsampwidth(), w.getnchannels(), w.getframerate()
        buf = w.readframes(w.getnframes())
    if width == 2:
        x = np.frombuffer(buf, dtype="<i2").astype(np.float64) / 32768.0
    elif width == 4:
        x = np.frombuffer(buf, dtype="<i4").astype(np.float64) / 2147483648.0
    else:
        raise NoiseError(f"{path.name}: unsupported {8 * width}-bit WAV")
    if ch > 1:
        x = x.reshape(-1, ch)[:, 0]  # first channel: channels of one recording aren't independent
    return x, sr


def write_wav16(path: Path, x: np.ndarray[Any, np.dtype[np.float64]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = np.clip(np.round(x * 32768.0), -32768, 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm.tobytes())


SILENCE_DBFS = -70.0  # below this a 20 ms frame is digital padding, not noise


def trim_silence(x: np.ndarray[Any, np.dtype[np.float64]]) -> np.ndarray[Any, np.dtype[np.float64]]:
    """Drop digital silence at the start and end (ESC-50 pads short sounds to 5 s). Pauses
    inside the sound are kept: they are part of it (breathing has gaps)."""
    n = 320
    frames = x[: len(x) // n * n].reshape(-1, n)
    loud = np.flatnonzero(10 * np.log10(np.mean(frames**2, axis=1) + 1e-20) > SILENCE_DBFS)
    if len(loud) == 0:
        return x[:0]
    return x[loud[0] * n : (loud[-1] + 1) * n]


def _picked(src_root: Path, picks: list[Pick]) -> Iterator[tuple[Pick, Path, PurePosixPath]]:
    for pick in picks:
        base = src_root / pick.source
        found = sorted(p for p in base.glob(pick.glob) if p.is_file())
        if not found:
            raise NoiseError(f"pick {pick.source}/{pick.glob}: no files (fetched?)")
        for f in found:
            yield pick, f, PurePosixPath(f.relative_to(base).as_posix())


def build(
    noise_root: Path, sources: list[Source], picks: list[Pick], min_seconds: float = 1.0
) -> tuple[list[NoiseRecord], list[str]]:
    """Convert every picked file to 16 kHz mono under ``noise_root/16k`` and describe it."""
    by_name = {s.name: s for s in sources}
    records: dict[str, NoiseRecord] = {}
    skipped: list[str] = []
    seen: set[str] = set()
    for pick, f, rel in _picked(noise_root / "src", picks):
        nid = f"{pick.source}-{rel.stem}"
        if nid in records or nid in seen:
            raise NoiseError(f"{nid}: id not unique (overlapping globs, or same file name twice)")
        seen.add(nid)
        x, sr = _read_any_wav(f)
        y = trim_silence(to_16k(x, sr))
        secs = len(y) / SR
        if secs < min_seconds:
            skipped.append(f"{nid}: {secs:.1f} s of sound after trimming silence")
            continue
        out = PurePosixPath("16k") / pick.category / f"{nid}.wav"
        write_wav16(noise_root / out, y)
        records[nid] = NoiseRecord(
            id=nid,
            category=pick.category,
            source=pick.source,
            group=_group(pick, rel),
            license=pick.license or by_name[pick.source].license,
            original=rel.as_posix(),
            original_sha256=hashlib.sha256(f.read_bytes()).hexdigest(),
            path=out.as_posix(),
            seconds=round(secs, 3),
        )
    return [records[k] for k in sorted(records)], skipped


def write_manifest(records: list[NoiseRecord], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps(asdict(r), sort_keys=True) + "\n" for r in records)
    path.write_text(text, encoding="utf-8")


def read_manifest(path: Path) -> list[NoiseRecord]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [NoiseRecord(**json.loads(line)) for line in lines if line.strip()]
