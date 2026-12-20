"""Fetch stride's fine-tuned model on first use (one download, checked against a pinned hash)."""

from __future__ import annotations

import hashlib
import ssl
import tarfile
import tempfile
import urllib.request
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path

Progress = Callable[[int, int], None]  # bytes so far, total bytes
CHUNK = 1 << 20
TIMEOUT_S = 15.0  # no data for this long counts as offline


class DownloadError(Exception):
    """The model couldn't be fetched; the message says why."""


@dataclass(frozen=True)
class Release:
    url: str
    sha256: str
    size: int


RELEASES: Mapping[str, Release] = {
    "ft-base-r16-replay": Release(
        url="https://github.com/ojaskothari/stride/releases/download/model-v1/ft-base-r16-replay.tar.gz",
        sha256="6a22e06f75300c0c5e088a8c80ddd1651442245dc6dd2cb81b60e55d6d384076",
        size=57_637_507,
    ),
}


def _tls() -> ssl.SSLContext:
    """certifi's certificates when installed: python.org builds on macOS ship without any."""
    try:
        import certifi
    except ImportError:
        return ssl.create_default_context()
    return ssl.create_default_context(cafile=certifi.where())


def fetch(release: Release, dest: Path, progress: Progress | None = None) -> None:
    """Download and unpack into ``dest``. ``dest`` appears only once the archive is verified and
    fully unpacked, so an interrupted download never leaves a half-installed model."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".download-") as tmp:
        archive, unpacked = Path(tmp) / "model.tar.gz", Path(tmp) / "model"
        digest, done = hashlib.sha256(), 0
        try:
            with (
                urllib.request.urlopen(release.url, timeout=TIMEOUT_S, context=_tls()) as r,
                archive.open("wb") as f,
            ):
                while chunk := r.read(CHUNK):
                    f.write(chunk)
                    digest.update(chunk)
                    done += len(chunk)
                    if progress is not None:
                        progress(done, release.size)
        except OSError as e:  # URLError, timeouts and a full disk are all OSErrors
            raise DownloadError(f"download failed ({e})") from e
        if digest.hexdigest() != release.sha256:
            raise DownloadError("the downloaded file is incomplete or not the expected one")
        with tarfile.open(archive) as tar:
            tar.extractall(unpacked, filter="data")
        unpacked.rename(dest)
