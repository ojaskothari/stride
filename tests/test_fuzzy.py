from __future__ import annotations

import pytest

from stride.intent import Intent, IntentKind
from stride.intent.fuzzy import FuzzyParser, sound_text, spell

PHRASES = [
    ("rest 90", Intent(IntentKind.START_REST, 90)),
    ("rest 1:30", Intent(IntentKind.START_REST, 90)),
    ("summary", Intent(IntentKind.SUMMARY)),
    ("stop", Intent(IntentKind.STOP)),
    ("nice run", Intent(IntentKind.UNKNOWN)),
    ("8 by 300, 90 rest", Intent(IntentKind.PLAN, 90, 8, 300)),
]
F = FuzzyParser(PHRASES, cutoff=0.75)


@pytest.mark.parametrize(
    ("n", "words"),
    [
        (0, "zero"),
        (19, "nineteen"),
        (45, "forty five"),
        (90, "ninety"),
        (300, "three hundred"),
        (130, "one hundred thirty"),
        (1500, "fifteen hundred"),
        (2001, "two thousand one"),
    ],
)
def test_spell(n: int, words: str) -> None:
    assert spell(n) == words


def test_sound_text() -> None:
    assert sound_text("Rest 90!") == "rest ninety"
    assert sound_text("rest 1:30") == "rest one thirty"
    assert sound_text("8x300") == "eight by three hundred"
    assert sound_text("I\u2019m done.") == "i'm done"


def test_near_misses_recovered() -> None:
    assert F.parse("Summery") == Intent(IntentKind.SUMMARY)  # the rules find nothing here
    m = F.match("Rest 130.")
    assert m is not None
    assert m[0] == Intent(IntentKind.START_REST, 90)  # nearest phrase: "rest 1:30"


def test_fuzzy_only_runs_when_the_rules_find_nothing() -> None:
    # The rules read these, so fuzzy never sees them, even when the rules are wrong
    # ("nine tea" -> 9 minutes). Measured in the benchmark, not patched here.
    assert F.parse("Rest 130.") == Intent(IntentKind.START_REST, 130)
    assert F.parse("rest nine tea").kind is IntentKind.START_REST


def test_rules_win_and_chatter_stays_unknown() -> None:
    assert F.parse("rest 60") == Intent(IntentKind.START_REST, 60)  # parsed: fuzzy never runs
    assert F.parse("nice burn").kind is IntentKind.UNKNOWN  # nearest is a non-command
    assert F.parse("the weather is lovely today").kind is IntentKind.UNKNOWN  # below cutoff
    assert F.parse("").kind is IntentKind.UNKNOWN
    long = "stop " * 12
    assert F.match(long) is None  # too long to be a near-miss


def test_match_reports_similarity() -> None:
    m = F.match("summery")
    assert m is not None
    assert m[0].kind is IntentKind.SUMMARY
    assert 0.75 <= m[1] < 1.0
    assert m[0].text == "summery"
    strict = FuzzyParser(PHRASES, cutoff=0.99)
    assert strict.match("summery") is None
