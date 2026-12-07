"""The phrases the fuzzy fallback matches against: the noise study's core phrases, with labels.

A copy of the ``core`` group in ``bench/phrases.toml`` (a test keeps them identical), so the app
doesn't read files from the benchmark at runtime. Held-out phrasings are deliberately absent: the
benchmark measures whether stride understands phrasings nobody designed for, so they never feed
the matcher. The non-commands map to UNKNOWN, so chatter resembling them does nothing.
"""

from __future__ import annotations

from stride.intent.parser import Intent, IntentKind

_K = IntentKind

KNOWN_PHRASES: tuple[tuple[str, Intent], ...] = (
    ("start my rest", Intent(_K.START_REST)),
    ("rest", Intent(_K.START_REST)),
    ("start my 3 minute rest", Intent(_K.START_REST, 180)),
    ("rest 90", Intent(_K.START_REST, 90)),
    ("rest for 2 minutes", Intent(_K.START_REST, 120)),
    ("rest a minute thirty", Intent(_K.START_REST, 90)),
    ("set a timer for 45 seconds", Intent(_K.START_REST, 45)),
    ("start a 4 minute rest", Intent(_K.START_REST, 240)),
    ("rest two and a half minutes", Intent(_K.START_REST, 150)),
    ("rest 1:30", Intent(_K.START_REST, 90)),
    ("add 30 seconds", Intent(_K.ADD_TIME, 30)),
    ("add a minute", Intent(_K.ADD_TIME, 60)),
    ("another minute", Intent(_K.ADD_TIME, 60)),
    ("add time", Intent(_K.ADD_TIME)),
    ("extend by 2 minutes", Intent(_K.ADD_TIME, 120)),
    ("add 15 seconds", Intent(_K.ADD_TIME, 15)),
    ("add 10", Intent(_K.ADD_TIME, 10)),
    ("how much time left", Intent(_K.STATUS)),
    ("time check", Intent(_K.STATUS)),
    ("how long do I have", Intent(_K.STATUS)),
    ("time left", Intent(_K.STATUS)),
    ("stop", Intent(_K.STOP)),
    ("skip", Intent(_K.STOP)),
    ("cancel the timer", Intent(_K.STOP)),
    ("I'm ready", Intent(_K.STOP)),
    ("8 by 300, 90 rest", Intent(_K.PLAN, 90, 8, 300)),
    ("6 by 200 with 2 minutes rest", Intent(_K.PLAN, 120, 6, 200)),
    ("4 by 400, 3 minute rest", Intent(_K.PLAN, 180, 4, 400)),
    ("10 by 100, 60 rest", Intent(_K.PLAN, 60, 10, 100)),
    ("12 by 200, 45 seconds rest", Intent(_K.PLAN, 45, 12, 200)),
    ("go", Intent(_K.GO)),
    ("let's go", Intent(_K.GO)),
    ("start the workout", Intent(_K.GO)),
    ("done", Intent(_K.DONE)),
    ("done with the rep", Intent(_K.DONE)),
    ("finished", Intent(_K.DONE)),
    ("summary", Intent(_K.SUMMARY)),
    ("how did I do", Intent(_K.SUMMARY)),
    ("give me my splits", Intent(_K.SUMMARY)),
    ("what rep am I on", Intent(_K.REP_STATUS)),
    ("how many reps left", Intent(_K.REP_STATUS)),
    ("end workout", Intent(_K.END_WORKOUT)),
    ("I'm done with the workout", Intent(_K.END_WORKOUT)),
    ("that one hurt", Intent(_K.UNKNOWN)),
    ("my legs are dead", Intent(_K.UNKNOWN)),
    ("nice run", Intent(_K.UNKNOWN)),
)
