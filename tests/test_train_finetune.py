from __future__ import annotations

import pytest

from stride.train.finetune import IGNORE, TrainConfig, encode, lr_at


def test_lr_schedule() -> None:
    cfg = TrainConfig(lr=1e-3, steps=1000, warmup=100)
    assert lr_at(0, cfg) == pytest.approx(1e-5)
    assert lr_at(99, cfg) == pytest.approx(1e-3)
    assert lr_at(999, cfg) == pytest.approx(1e-4, rel=0.01)  # decays to 10% of the peak
    assert all(lr_at(s, cfg) >= lr_at(s + 1, cfg) for s in range(100, 999))


def _tokenizer() -> object:
    transformers = pytest.importorskip("transformers")
    try:
        return transformers.WhisperTokenizer.from_pretrained(
            "openai/whisper-base.en", local_files_only=True
        )
    except OSError:
        pytest.skip("Whisper tokenizer not cached")


def test_encode_scores_only_the_transcript() -> None:
    tok = _tokenizer()
    ids, labels = encode(tok, "Rest 90.", "start my rest, rest 90")
    t = tok.convert_tokens_to_ids  # type: ignore[attr-defined]
    assert ids[0] == t("<|startofprev|>")
    start = ids.index(t("<|startoftranscript|>"))
    assert ids[start + 1] == t("<|notimestamps|>")
    assert len(ids) == len(labels)
    scored = [x for x in labels if x != IGNORE]
    assert tok.decode(scored[:-1]) == " Rest 90."  # type: ignore[attr-defined]
    assert scored[-1] == tok.eos_token_id  # type: ignore[attr-defined]
    assert all(x == IGNORE for x in labels[: start + 1])  # never trained to write the prompt


def test_encode_empty_target_is_just_end_of_text() -> None:
    tok = _tokenizer()
    ids, labels = encode(tok, "", None)
    assert [x for x in labels if x != IGNORE] == [tok.eos_token_id]  # type: ignore[attr-defined]
    assert len(ids) == 2  # <|startoftranscript|> <|notimestamps|>
