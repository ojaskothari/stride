"""Fuzzy fallback: when the rule parser can't read a transcript, match the nearest known phrase.

A cheap baseline from the noise study: Whisper often gets *close* ("rest nine tea", "stop my
rust"), and a near-miss of a known command can be recovered without any training. Numbers are
spelled out on both sides first, so "rest 90" and "rest nine tea" compare as sounds, not digits.

The phrase list must hold only what a model may be tuned on (the benchmark's core phrases, never
held-out phrasings), and should include non-commands ("nice run"), so that noise resembling
chatter maps to "do nothing" rather than to the nearest command.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from difflib import SequenceMatcher

from stride.intent.parser import Intent, IntentKind, parse

_ONES = [
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
]
_TENS = ["_", "_", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]


def spell(n: int) -> str:
    """0-9999 in words ("1500" -> "fifteen hundred", how people say distances and times)."""
    if n < 20:
        return _ONES[n]
    if n < 100:
        t, o = divmod(n, 10)
        return _TENS[t] + (f" {_ONES[o]}" if o else "")
    if n < 10000 and n % 100 == 0 and n // 100 < 100:
        return f"{spell(n // 100)} hundred"
    if n < 1000:
        h, rest = divmod(n, 100)
        return f"{_ONES[h]} hundred {spell(rest)}"
    if n < 10000:
        th, rest = divmod(n, 1000)
        return f"{spell(th)} thousand" + (f" {spell(rest)}" if rest else "")
    return str(n)


def sound_text(text: str) -> str:
    """Lowercase letters and spelled-out numbers only: what the words sound like."""
    t = text.lower().replace(chr(0x2019), "'")
    t = re.sub(r"(\d+):(\d\d)", r"\1 \2", t)
    t = re.sub(r"(\d)\s*[x\u00d7]\s*(\d)", r"\1 by \2", t)
    t = re.sub(r"\d+", lambda m: f" {spell(int(m.group()))} ", t)
    t = re.sub(r"[^a-z' ]+", " ", t)
    return " ".join(t.split())


class FuzzyParser:
    def __init__(
        self, phrases: Iterable[tuple[str, Intent]], cutoff: float = 0.75, max_words: int = 10
    ) -> None:
        self._phrases = [(sound_text(t), i) for t, i in phrases]
        self.cutoff, self.max_words = cutoff, max_words

    def match(self, text: str) -> tuple[Intent, float] | None:
        """The nearest phrase's intent and its similarity (0-1), if it clears the cutoff."""
        s = sound_text(text)
        if not s or len(s.split()) > self.max_words:
            return None  # long transcripts aren't near-misses of a command
        best, score = None, 0.0
        for p, intent in self._phrases:
            r = SequenceMatcher(None, s, p, autojunk=False).ratio()
            if r > score:
                best, score = intent, r
        if best is None or score < self.cutoff:
            return None
        return Intent(best.kind, best.seconds, best.reps, best.distance_m, text=text), score

    def parse(self, text: str) -> Intent:
        """The rule parser first; the fuzzy match only when the rules find nothing."""
        intent = parse(text)
        if intent.kind is not IntentKind.UNKNOWN:
            return intent
        m = self.match(text)
        return m[0] if m else intent


def understand(text: str, fuzzy: FuzzyParser | None) -> tuple[Intent, float | None]:
    """The rule parser; when it finds nothing, the nearest known phrase (and its score)."""
    intent = parse(text)
    if intent.kind is not IntentKind.UNKNOWN or fuzzy is None:
        return intent, None
    m = fuzzy.match(text)
    return m if m is not None else (intent, None)
