import hashlib
import io
import tarfile
from pathlib import Path

import pytest

from stride.stt.download import RELEASES, DownloadError, Release, fetch
from stride.stt.models import resolve_model


@pytest.fixture
def release(tmp_path: Path) -> Release:
    """A tiny fake model archive, served from disk."""
    path = tmp_path / "served.tar.gz"
    with tarfile.open(path, "w:gz") as tar:
        info = tarfile.TarInfo("ct2/model.bin")
        info.size = 7
        tar.addfile(info, io.BytesIO(b"weights"))
    data = path.read_bytes()
    return Release(path.as_uri(), hashlib.sha256(data).hexdigest(), len(data))


def test_present_fine_tuned_model_is_used(tmp_path: Path, release: Release) -> None:
    (tmp_path / "ft-x" / "ct2").mkdir(parents=True)
    got = resolve_model("ft-x", True, "base.en", tmp_path, {"ft-x": release})
    assert got == ("ft-x", True, None)
    assert not (tmp_path / "ft-x" / "ct2" / "model.bin").exists()  # nothing was downloaded


def test_missing_model_without_a_release_falls_back_without_blank(tmp_path: Path) -> None:
    model, blank, note = resolve_model("ft-x", True, "base.en", tmp_path, {})
    assert (model, blank) == ("base.en", False)
    assert note is not None
    assert "ft-x" in note


def test_stock_models_pass_through(tmp_path: Path) -> None:
    assert resolve_model("small.en", False, "base.en", tmp_path) == ("small.en", False, None)


def test_missing_model_is_downloaded(tmp_path: Path, release: Release) -> None:
    seen: list[tuple[int, int]] = []
    models = tmp_path / "models"
    got = resolve_model(
        "ft-x", True, "base.en", models, {"ft-x": release}, lambda n, total: seen.append((n, total))
    )
    assert got == ("ft-x", True, None)
    assert (models / "ft-x" / "ct2" / "model.bin").read_bytes() == b"weights"
    assert seen[-1] == (release.size, release.size)
    assert [p.name for p in models.iterdir()] == ["ft-x"]  # no temporary files left


def test_wrong_checksum_installs_nothing(tmp_path: Path, release: Release) -> None:
    bad = Release(release.url, "0" * 64, release.size)
    models = tmp_path / "models"
    with pytest.raises(DownloadError):
        fetch(bad, models / "ft-x")
    assert list(models.iterdir()) == []


def test_failed_download_falls_back(tmp_path: Path) -> None:
    gone = Release((tmp_path / "nope.tar.gz").as_uri(), "0" * 64, 1)
    model, blank, note = resolve_model("ft-x", True, "base.en", tmp_path, {"ft-x": gone})
    assert (model, blank) == ("base.en", False)
    assert note is not None
    assert "download failed" in note


def test_default_model_has_a_release() -> None:
    from stride.config import Config

    assert Config().stt.model in RELEASES
