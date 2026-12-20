"""Which speech model to load. No Whisper import, so it is testable without the audio extra."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

from stride.stt.download import RELEASES, DownloadError, Progress, Release, fetch


def resolve_model(
    model: str,
    allow_blank: bool,
    fallback: str,
    models_dir: Path = Path("models"),
    releases: Mapping[str, Release] = RELEASES,
    progress: Progress | None = None,
) -> tuple[str, bool, str | None]:
    """(model, allow_blank, note). A fine-tuned model that isn't here is downloaded if it has a
    release; otherwise ``fallback`` is used (with blank output off: that's only for models trained
    on noise-only clips)."""
    if not model.startswith("ft-") or (models_dir / model / "ct2").is_dir():
        return model, allow_blank, None
    reason = "isn't on this machine"
    if model in releases:
        try:
            fetch(releases[model], models_dir / model, progress)
            return model, allow_blank, None
        except DownloadError as e:
            reason = f"couldn't be installed: {e}"
    return fallback, False, f"{model} {reason}; using {fallback}"
