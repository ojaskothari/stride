"""``stride run --guided``: a short scripted live test.

Prompts one command at a time, checks what stride understood against what it asked for, and
times end of speech -> transcript ready (the benchmark's "response"). Pure: the live loop feeds
it results; nothing here touches audio or the clock.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from statistics import median

from stride.intent.parser import Intent, IntentKind

_K = IntentKind

# In an order that makes sense to the coach: a rest is running when you ask about or extend it.
SCRIPT: tuple[tuple[str, Intent], ...] = (
    ("start my rest", Intent(_K.START_REST)),
    ("how much time left", Intent(_K.STATUS)),
    ("add 30 seconds", Intent(_K.ADD_TIME, 30)),
    ("stop", Intent(_K.STOP)),
    ("rest 90", Intent(_K.START_REST, 90)),
    ("another minute", Intent(_K.ADD_TIME, 60)),
    ("skip", Intent(_K.STOP)),
    ("start my 3 minute rest", Intent(_K.START_REST, 180)),
    ("time check", Intent(_K.STATUS)),
    ("I'm ready", Intent(_K.STOP)),
)

FAST_S = 1.0


@dataclass(frozen=True)
class Result:
    say: str
    heard: str
    ok: bool
    response_s: float | None  # None when no speech was detected
    early: bool
    held: bool  # listening ran to the length cap: noise kept it open


def matches(expected: Intent, got: Intent) -> bool:
    """Same command; the number must match only when the prompt has one."""
    if got.kind is not expected.kind:
        return False
    return expected.seconds is None or got.seconds == expected.seconds


@dataclass
class Guide:
    script: tuple[tuple[str, Intent], ...] = SCRIPT
    results: list[Result] = field(default_factory=list)

    @property
    def done(self) -> bool:
        return len(self.results) >= len(self.script)

    def prompt(self) -> str:
        n = len(self.results)
        return f'\n[{n + 1}/{len(self.script)}] Tap, then say: "{self.script[n][0]}"'

    def record(
        self, heard: str, intent: Intent, response_s: float | None, early: bool, held: bool
    ) -> str:
        say, expected = self.script[len(self.results)]
        r = Result(say, heard, matches(expected, intent), response_s, early, held)
        self.results.append(r)
        mark = "✓" if r.ok else "✗"
        t = "no speech" if response_s is None else f"{response_s:.2f} s"
        notes = [n for n, on in (("early", early), ("held open by noise", held)) if on]
        return f"  {mark} {t}" + (f" ({', '.join(notes)})" if notes else "")

    def summary(self) -> str:
        rs = self.results
        if not rs:
            return "No commands tried."
        ok = sum(r.ok for r in rs)
        times = [r.response_s for r in rs if r.response_s is not None]
        fast = sum(t <= FAST_S for t in times)
        lines = [
            "",
            "── live test ──",
            f"understood   {ok}/{len(rs)}",
            f"under 1 s    {fast}/{len(rs)}"
            + (f"   (median {median(times):.2f} s)" if times else ""),
            f"early start  {sum(r.early for r in rs)}/{len(rs)}",
            f"held open    {sum(r.held for r in rs)}/{len(rs)}",
        ]
        misses = [r for r in rs if not r.ok]
        if misses:
            lines.append("missed:")
            lines += [f'  "{r.say}" → heard "{r.heard or "(nothing)"}"' for r in misses]
        return "\n".join(lines)
