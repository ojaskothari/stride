from pathlib import Path

from stride.bench.phrases import PhraseGroup, load_phrases
from stride.intent.known import KNOWN_PHRASES

PHRASES = Path(__file__).resolve().parents[1] / "bench" / "phrases.toml"


def test_known_phrases_are_exactly_the_core_phrases() -> None:
    # The app's copy must match the benchmark's trainable phrases: nothing held out leaks in.
    _, phrases = load_phrases(PHRASES)
    core = [(p.text, p.label) for p in phrases if p.group is PhraseGroup.CORE and p.text]
    assert list(KNOWN_PHRASES) == core
