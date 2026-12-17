from pathlib import Path

from stride.stt.whisper import resolve_model


def test_present_fine_tuned_model_is_used(tmp_path: Path) -> None:
    (tmp_path / "ft-x" / "ct2").mkdir(parents=True)
    assert resolve_model("ft-x", True, "base.en", tmp_path) == ("ft-x", True, None)


def test_missing_fine_tuned_model_falls_back_without_blank(tmp_path: Path) -> None:
    model, blank, note = resolve_model("ft-x", True, "base.en", tmp_path)
    assert (model, blank) == ("base.en", False)
    assert note is not None
    assert "ft-x" in note


def test_stock_models_pass_through(tmp_path: Path) -> None:
    assert resolve_model("small.en", False, "base.en", tmp_path) == ("small.en", False, None)
