"""Which speech model to load. No Whisper import, so it is testable without the audio extra."""

from __future__ import annotations

from pathlib import Path


def resolve_model(
    model: str, allow_blank: bool, fallback: str, models_dir: Path = Path("models")
) -> tuple[str, bool, str | None]:
    """(model, allow_blank, note): a fine-tuned model that isn't here falls back to ``fallback``
    (with blank output off: that's only for models trained on noise-only clips)."""
    if model.startswith("ft-") and not (models_dir / model / "ct2").is_dir():
        note = f"{model} isn't on this machine (models/ isn't in git); using {fallback}"
        return fallback, False, note
    return model, allow_blank, None
