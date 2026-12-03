from __future__ import annotations

import hashlib
import io
import tarfile
import wave
import zipfile
from pathlib import Path

import numpy as np
import pytest

from stride.bench.mix import SR
from stride.bench.noise import (
    NoiseError,
    Pick,
    Resuming,
    Source,
    build,
    fetch,
    load_sources,
    read_manifest,
    trim_silence,
    write_manifest,
)

REPO_SOURCES = Path(__file__).resolve().parents[1] / "bench" / "noise_sources.toml"


def _wav_bytes(seconds: float = 4.0, sr: int = 44100, channels: int = 1) -> bytes:
    rng = np.random.default_rng(0)
    x = rng.normal(0, 0.1, (int(seconds * sr), channels))
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes((x * 32767).astype("<i2").tobytes())
    return buf.getvalue()


def _source(path: Path, kind: str, checksum: str | None, include: tuple[str, ...]) -> Source:
    return Source("s", path.as_uri(), kind, checksum, "CC0", "test", include)


def _md5(path: Path) -> str:
    return "md5:" + hashlib.md5(path.read_bytes()).hexdigest()


# --- sources file ---------------------------------------------------------------------------


def test_repo_sources_file_is_valid() -> None:
    sources, picks = load_sources(REPO_SOURCES)
    assert {"esc50", "demand-PRESTO", "own"} <= {s.name for s in sources}
    assert all(s.license for s in sources)
    assert picks


@pytest.mark.parametrize(
    ("text", "match"),
    [
        ('[[source]]\nname="a"\nkind="rar"\nlicense="x"\nattribution="y"\n', "unknown kind"),
        (
            '[[source]]\nname="a"\nkind="zip"\nchecksum="crc:1"\nlicense="x"\nattribution="y"\n',
            "checksum",
        ),
        ('[[pick]]\nsource="nope"\nglob="*"\ncategory="wind"\ngroup="file"\n', "unknown source"),
        ('[[source]]\nname="a"\nkind="zip"\n', "bad noise sources"),
    ],
)
def test_bad_sources_file(tmp_path: Path, text: str, match: str) -> None:
    p = tmp_path / "n.toml"
    p.write_text(text)
    with pytest.raises(NoiseError, match=match):
        load_sources(p)


# --- fetching -------------------------------------------------------------------------------


def _zip(path: Path) -> Path:
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("pkg/audio/a-16.wav", _wav_bytes(1.0))
        z.writestr("pkg/audio/b-99.wav", _wav_bytes(1.0))
        z.writestr("../evil.wav", b"x")
        z.writestr("pkg/LICENSE", "CC0")
    return path


def test_fetch_zip_extracts_only_included_and_deletes_archive(tmp_path: Path) -> None:
    arc = _zip(tmp_path / "a.zip")
    root = tmp_path / "noise"
    src = _source(arc, "zip", _md5(arc), ("*/audio/*-16.wav", "*/LICENSE", "../*"))
    checksum, n = fetch(src, root)
    assert checksum == _md5(arc)
    assert n == 2
    assert (root / "s/pkg/audio/a-16.wav").exists()
    assert not (root / "s/pkg/audio/b-99.wav").exists()
    assert not (tmp_path / "evil.wav").exists()  # path traversal ignored
    assert not list((root / "_downloads").glob("*"))


def test_fetch_checksum_mismatch_removes_files(tmp_path: Path) -> None:
    arc = _zip(tmp_path / "a.zip")
    root = tmp_path / "noise"
    src = _source(arc, "zip", "md5:" + "0" * 32, ("*/audio/*",))
    with pytest.raises(NoiseError, match="mismatch"):
        fetch(src, root)
    assert not list((root / "s").rglob("*.wav"))


def test_fetch_unpinned_reports_sha256(tmp_path: Path) -> None:
    arc = _zip(tmp_path / "a.zip")
    checksum, _ = fetch(_source(arc, "zip", None, ("*/LICENSE",)), tmp_path / "noise")
    assert checksum == "sha256:" + hashlib.sha256(arc.read_bytes()).hexdigest()


def test_fetch_tar_gz_is_streamed(tmp_path: Path) -> None:
    arc = tmp_path / "a.tar.gz"
    with tarfile.open(arc, "w:gz") as t:
        for name, data in (("m/noise/x.wav", _wav_bytes(1.0)), ("m/speech/y.wav", b"y")):
            info = tarfile.TarInfo(name)
            info.size = len(data)
            t.addfile(info, io.BytesIO(data))
    root = tmp_path / "noise"
    checksum, n = fetch(_source(arc, "tar.gz", _md5(arc), ("m/noise/*",)), root)
    assert n == 1
    assert checksum == _md5(arc)
    assert (root / "s/m/noise/x.wav").exists()
    assert not (root / "s/m/speech").exists()


# --- building -------------------------------------------------------------------------------


def _src_file(root: Path, rel: str, seconds: float = 4.0, sr: int = 44100, ch: int = 1) -> None:
    p = root / "src" / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(_wav_bytes(seconds, sr, ch))


def test_build(tmp_path: Path) -> None:
    root = tmp_path / "noise"
    _src_file(root, "esc/audio/1-1001-A-16.wav")
    _src_file(root, "esc/audio/2-1001-B-16.wav")  # same source recording as above
    _src_file(root, "esc/audio/3-2002-A-16.wav")
    _src_file(root, "esc/audio/4-3003-A-16.wav", seconds=0.5)  # too short
    _src_file(root, "dem/PARK/ch01.wav", seconds=6.0, sr=16000, ch=2)
    sources = [
        Source("esc", "", "zip", None, "CC BY-NC 3.0", "x", ()),
        Source("dem", "", "zip", None, "CC BY 4.0", "x", ()),
    ]
    picks = [
        Pick("esc", "audio/*-16.wav", "wind", "esc50"),
        Pick("dem", "PARK/ch01.wav", "outdoor", "dir", license="CC0"),
    ]
    records, skipped = build(root, sources, picks)
    assert [r.id for r in records] == [
        "dem-ch01",
        "esc-1-1001-A-16",
        "esc-2-1001-B-16",
        "esc-3-2002-A-16",
    ]
    assert len(skipped) == 1
    by = {r.id: r for r in records}
    assert by["esc-1-1001-A-16"].group == by["esc-2-1001-B-16"].group == "esc:1001"
    assert by["dem-ch01"].group == "dem:PARK"
    assert by["dem-ch01"].license == "CC0"
    assert by["esc-3-2002-A-16"].license == "CC BY-NC 3.0"
    with wave.open(str(root / by["esc-3-2002-A-16"].path)) as w:
        assert w.getframerate() == SR
        assert w.getnchannels() == 1
        assert w.getnframes() == pytest.approx(4 * SR, abs=2)

    out = tmp_path / "noise.jsonl"
    write_manifest(records, out)
    assert read_manifest(out) == records


def test_build_errors(tmp_path: Path) -> None:
    root = tmp_path / "noise"
    _src_file(root, "esc/audio/x.wav")
    sources = [Source("esc", "", "zip", None, "CC0", "x", ())]
    with pytest.raises(NoiseError, match="no files"):
        build(root, sources, [Pick("esc", "nothing/*.wav", "wind", "file")])
    with pytest.raises(NoiseError, match="ESC-50"):
        build(root, sources, [Pick("esc", "audio/*.wav", "wind", "esc50")])
    with pytest.raises(NoiseError, match="not unique"):
        build(
            root,
            sources,
            [Pick("esc", "audio/*.wav", "wind", "file"), Pick("esc", "*/x.wav", "gym", "file")],
        )


def test_trim_silence_keeps_inner_gaps() -> None:
    rng = np.random.default_rng(1)
    sound = rng.normal(0, 0.1, SR)
    gap = np.zeros(SR // 2)
    x = np.concatenate([np.zeros(SR), sound, gap, sound, np.zeros(2 * SR)])
    y = trim_silence(x)
    assert len(y) == pytest.approx(2.5 * SR, abs=320)
    assert len(trim_silence(np.zeros(SR))) == 0


class _Flaky(io.BytesIO):
    """Serves data from an offset, then drops the connection after ``ok`` bytes."""

    def __init__(self, data: bytes, ok: int) -> None:
        super().__init__(data)
        self.ok = ok

    def read(self, n: int | None = -1) -> bytes:
        if self.ok <= 0:
            raise ConnectionResetError("dropped")
        b = super().read(min(self.ok, n) if n is not None and n >= 0 else self.ok)
        self.ok -= len(b)
        return b


def test_resuming_reconnects_at_the_right_byte() -> None:
    data = bytes(range(256)) * 400
    offsets: list[int] = []

    def open_at(offset: int) -> io.BytesIO:
        offsets.append(offset)
        return _Flaky(data[offset:], ok=7000)

    r = Resuming(open_at, backoff_s=0)
    got = b"".join(iter(lambda: r.read(4096), b""))
    assert got == data
    assert r.reconnects == len(offsets) - 1 > 0
    assert offsets[1] == 7000


def test_resuming_survives_a_failed_reconnect() -> None:
    data = bytes(range(256)) * 100
    calls: list[int] = []

    def open_at(offset: int) -> io.BytesIO:
        calls.append(offset)
        if len(calls) == 2:  # the first reconnect finds no network
            raise OSError("nodename nor servname provided")
        return _Flaky(data[offset:], ok=10_000)

    r = Resuming(open_at, backoff_s=0)
    assert b"".join(iter(lambda: r.read(4096), b"")) == data
    assert calls[1:3] == [10_000, 10_000]  # retried at the same byte after the failure


def test_resuming_gives_up() -> None:
    r = Resuming(lambda offset: _Flaky(b"abc", ok=0), retries=2, backoff_s=0)
    with pytest.raises(NoiseError, match="failed at byte 0"):
        r.read(10)
