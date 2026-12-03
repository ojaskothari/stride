from __future__ import annotations

import numpy as np
import pytest

from stride.bench.score import (
    bootstrap,
    command_correct,
    label_intent,
    paired_difference,
    wer,
    word_errors,
)
from stride.intent import Intent, IntentKind


def test_label_intent() -> None:
    assert label_intent({"kind": "start_rest", "seconds": 90}) == Intent(IntentKind.START_REST, 90)
    plan = {"kind": "plan", "reps": 8, "distance_m": 300, "seconds": 90}
    assert label_intent(plan) == Intent(IntentKind.PLAN, 90, 8, 300)


@pytest.mark.parametrize(
    ("label", "transcript", "ok"),
    [
        ({"kind": "start_rest", "seconds": 90}, "Rest 90.", True),
        ({"kind": "start_rest", "seconds": 90}, "rest ninety seconds", True),
        ({"kind": "start_rest", "seconds": 90}, "Rest 19.", False),  # wrong slot
        ({"kind": "start_rest"}, "start my rest", True),
        ({"kind": "start_rest"}, "start my 3 minute rest", False),  # a slot nobody said
        ({"kind": "unknown"}, "That one hurt.", True),  # a non-command stays a non-command
        ({"kind": "unknown"}, "Stop.", False),  # a hallucinated command is an error
        ({"kind": "done"}, "", False),
    ],
)
def test_command_correct(label: dict[str, object], transcript: str, ok: bool) -> None:
    assert command_correct(label, transcript) is ok


def test_word_errors_are_normalized() -> None:
    assert word_errors("ninety seconds", "90 seconds.") == (0, 2)
    assert word_errors("start my rest", "Start my rest!") == (0, 3)
    assert word_errors("start my rest", "start rest") == (1, 3)  # deletion
    assert word_errors("stop", "stop stop it") == (2, 1)  # insertions can exceed the length
    assert word_errors("", "") == (0, 0)
    assert word_errors("4 by 400, 3 minute rest", "4x400, 3 minute rest.") == (0, 6)
    assert word_errors("6 by 200", "6 \u00d7 200") == (0, 3)
    assert word_errors("relax", "re lax")[0] > 0  # only digit-x-digit is touched


def test_corpus_wer_weights_by_words() -> None:
    # 1 error in a 1-word clip and 0 in a 9-word clip: 10% corpus WER, not the 50% mean
    assert wer([(1, 1), (0, 9)]) == pytest.approx(0.1)
    assert np.isnan(wer([]))


def test_bootstrap_basics() -> None:
    vals = [1.0, 0.0] * 50
    est = bootstrap(vals, list(range(100)))
    assert est.value == 0.5
    assert est.low < 0.5 < est.high
    assert (est.n, est.clusters) == (100, 100)
    assert bootstrap(vals, list(range(100))) == est  # seeded
    const = bootstrap([1.0] * 10, list(range(10)))
    assert const.low == const.high == 1.0
    with pytest.raises(ValueError, match="length"):
        bootstrap([1.0], [1, 2])


def test_clusters_widen_the_interval() -> None:
    # 20 clips x 25 mixes, where a clip's mixes all succeed or all fail: really 20 data points.
    rng = np.random.default_rng(3)
    per_clip = rng.integers(0, 2, 20).astype(float)
    vals = list(np.repeat(per_clip, 25))
    naive = bootstrap(vals, list(range(len(vals))))
    clustered = bootstrap(vals, list(np.repeat(np.arange(20), 25)))
    assert clustered.clusters == 20
    assert (clustered.high - clustered.low) > 3 * (naive.high - naive.low)


def test_paired_difference() -> None:
    rng = np.random.default_rng(1)
    hard = rng.random(200) < 0.5  # shared difficulty: hard items fail for both systems
    a = [0.0 if h else 1.0 for h in hard]
    b = [0.0 if h and i % 4 else 1.0 for i, h in enumerate(hard)]  # B fixes 1 in 4 hard items
    d = paired_difference(a, b, list(range(200)))
    assert d.value > 0
    assert d.low > 0  # a real improvement is detected
    with pytest.raises(ValueError, match="same items"):
        paired_difference([1.0], [1.0, 0.0], [1])
