from __future__ import annotations

from stride.guided import SCRIPT, Guide, matches
from stride.intent import parse
from stride.intent.parser import Intent, IntentKind


def test_script_phrases_parse_to_their_labels() -> None:
    for say, expected in SCRIPT:
        assert matches(expected, parse(say)), say


def test_matches_checks_the_number_only_when_asked() -> None:
    assert matches(Intent(IntentKind.START_REST), Intent(IntentKind.START_REST, 120))
    assert not matches(Intent(IntentKind.START_REST, 90), Intent(IntentKind.START_REST, 60))
    assert not matches(Intent(IntentKind.STOP), Intent(IntentKind.STATUS))


def test_guide_runs_the_script_and_summarizes() -> None:
    g = Guide(SCRIPT[:3])
    assert '"start my rest"' in g.prompt()
    assert g.record("Start my rest.", parse("start my rest"), 0.8, True, False).startswith("  ✓")
    line = g.record("", Intent(IntentKind.UNKNOWN), None, False, False)
    assert "✗ no speech" in line
    assert "held open" in g.record("Add 30.", parse("add 30 seconds"), 2.4, False, True)
    assert g.done
    s = g.summary()
    assert "understood   2/3" in s
    assert "under 1 s    1/3" in s
    assert 'heard "(nothing)"' in s
