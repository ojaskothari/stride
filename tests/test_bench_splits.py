from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import pytest

from stride.audio.levels import Levels
from stride.bench.clips import ClipRecord
from stride.bench.splits import (
    Assignment,
    HeldOutSet,
    Split,
    SplitError,
    assign_clip,
    assign_mix,
    assign_noise,
    load_rules,
    speaker_split,
    summary,
)

SPLITS = Path(__file__).resolve().parents[1] / "bench" / "splits.toml"
RULES = load_rules(SPLITS)
REAL_SPEAKERS = [
    f"S{n:02d}" for n in (2, 3, 4, 5, 6, 7, 9, 10, 11, 12, 13, 15, 16, 17, 18, 19, 20, 21)
]


def _clip(
    speaker: str = "S07", group: str = "core", delivery: str = "calm", session: str = "calm"
) -> ClipRecord:
    lv = Levels(1.0, -6.0, -20.0, -60.0, 0, 0)
    return ClipRecord(
        id=f"{speaker}_{session}_r01",
        speaker=speaker,
        session=session,
        phrase_id="r01",
        phrase_version=1,
        group=group,
        delivery=delivery,
        intent={"kind": "start_rest"},
        reference="start my rest",
        exertion=None,
        device_type=None,
        sample_rate=16000,
        path="x.wav",
        sha256="0" * 64,
        recorded_on=None,
        levels=lv,
    )


@dataclass(frozen=True)
class _Noise:
    id: str
    category: str
    source: str = "demand"
    group: str = ""

    def __post_init__(self) -> None:
        if not self.group:
            object.__setattr__(self, "group", self.id)


# --- the frozen assignment ------------------------------------------------------------------


def test_current_speakers_are_frozen() -> None:
    # Pinned on 2026-12-02, before any model ran. If this fails, the split changed: that would
    # invalidate every comparison, so it needs a new splits version, not an edited test.
    test = {s for s in REAL_SPEAKERS if speaker_split(RULES, s) is Split.TEST}
    dev = {s for s in REAL_SPEAKERS if speaker_split(RULES, s) is Split.DEV}
    assert test == {"S03", "S04", "S10", "S17", "S21"}
    assert dev == {"S05", "S06", "S15", "S18", "S20"}


def test_owner_is_never_an_unseen_speaker() -> None:
    assert speaker_split(RULES, RULES.owner) is Split.TRAIN


def test_fractions_hold_over_many_speakers() -> None:
    codes = [f"S{n}" for n in range(100, 1000)]
    splits = [speaker_split(RULES, c) for c in codes]
    assert splits.count(Split.TEST) / len(codes) == pytest.approx(1 / 3, abs=0.05)
    assert splits.count(Split.DEV) / len(codes) == pytest.approx(1 / 6, abs=0.04)


# --- clips ----------------------------------------------------------------------------------


def test_train_speaker_core_clip_is_train() -> None:
    assert assign_clip(RULES, _clip("S07")) == Assignment(Split.TRAIN)


def test_dev_speaker_core_clip_is_dev() -> None:
    assert assign_clip(RULES, _clip("S05")) == Assignment(Split.DEV)


def test_test_speaker() -> None:
    a = assign_clip(RULES, _clip("S03"))
    assert a.split is Split.TEST
    assert a.test_sets == {HeldOutSet.UNSEEN_SPEAKER}


@pytest.mark.parametrize("group", ["heldout", "own_words"])
def test_heldout_phrasings_are_test_from_any_speaker(group: str) -> None:
    for spk in ("S07", "S05", RULES.owner):
        a = assign_clip(RULES, _clip(spk, group=group))
        assert a.split is Split.TEST
        assert HeldOutSet.UNSEEN_PHRASING in a.test_sets


def test_owner_post_rep_sessions_are_split_by_session() -> None:
    sessions = [f"pr-2026-12-{d:02d}" for d in range(1, 31)]
    reserved = [
        s
        for s in sessions
        if HeldOutSet.REAL_POST_REP
        in assign_clip(RULES, _clip(RULES.owner, delivery="post_rep", session=s)).test_sets
    ]
    assert 5 <= len(reserved) <= 25  # about half
    # every clip of a session goes the same way
    for s in sessions:
        a = {
            assign_clip(
                RULES, replace(_clip(RULES.owner, delivery="post_rep", session=s), phrase_id=p)
            )
            for p in ("r01", "d01")
        }
        assert len(a) == 1


def test_friends_post_rep_is_not_reserved() -> None:
    a = assign_clip(RULES, _clip("S07", delivery="post_rep", session="pr-x"))
    assert a == Assignment(Split.TRAIN)


# --- noise and mixes ------------------------------------------------------------------------


def test_noise_split_per_category() -> None:
    files = [_Noise(f"{cat}{i}", cat) for cat in ("wind", "crowd") for i in range(10)]
    files.append(_Noise("track-wind-1", "wind", source="own"))
    out = assign_noise(RULES, files)
    assert out["track-wind-1"] is Split.TEST
    for cat in ("wind", "crowd"):
        mine = [out[f.id] for f in files if f.category == cat and f.source != "own"]
        assert mine.count(Split.TEST) == 3
        assert mine.count(Split.DEV) == 2
        assert mine.count(Split.TRAIN) == 5
    assert out == assign_noise(RULES, list(reversed(files)))  # order doesn't matter


def test_noise_needs_enough_files_and_unique_ids() -> None:
    with pytest.raises(SplitError, match="too few"):
        assign_noise(RULES, [_Noise("w1", "wind"), _Noise("w2", "wind")])
    with pytest.raises(SplitError, match="duplicate"):
        assign_noise(RULES, [_Noise("w1", "wind"), _Noise("w1", "crowd")])
    with pytest.raises(SplitError, match="spans"):
        assign_noise(RULES, [_Noise("a", "wind", group="g"), _Noise("b", "crowd", group="g")])


def test_clips_of_one_recording_stay_together() -> None:
    files = [_Noise(f"w{g}-{k}", "wind", group=f"rec{g}") for g in range(10) for k in range(4)]
    out = assign_noise(RULES, files)
    for g in range(10):
        assert len({out[f"w{g}-{k}"] for k in range(4)}) == 1
    assert [out[f"w{g}-0"] for g in range(10)].count(Split.TEST) == 3


def test_mix_rules() -> None:
    train, dev = Assignment(Split.TRAIN), Assignment(Split.DEV)
    spk = Assignment(Split.TEST, frozenset({HeldOutSet.UNSEEN_SPEAKER}))
    assert assign_mix(train, Split.TRAIN) == train
    assert assign_mix(train, None) == train  # clean
    assert assign_mix(train, Split.DEV) == dev
    assert assign_mix(dev, Split.TRAIN) == dev
    assert assign_mix(train, Split.TEST) == Assignment(
        Split.TEST, frozenset({HeldOutSet.UNSEEN_NOISE})
    )
    assert assign_mix(spk, Split.TEST).test_sets == {
        HeldOutSet.UNSEEN_SPEAKER,
        HeldOutSet.UNSEEN_NOISE,
    }
    assert assign_mix(spk, Split.TRAIN) == spk


# --- file and report ------------------------------------------------------------------------


def test_bad_rules(tmp_path: Path) -> None:
    p = tmp_path / "s.toml"
    p.write_text(SPLITS.read_text().replace("dev_fraction = 0.1667", "dev_fraction = 0.9"))
    with pytest.raises(SplitError, match="fractions"):
        load_rules(p)
    p.write_text("version = 1\n")
    with pytest.raises(SplitError, match="bad splits file"):
        load_rules(p)


def test_summary() -> None:
    text = summary(RULES, [_clip(s) for s in REAL_SPEAKERS])
    assert "test speakers (5): S03 S04 S10 S17 S21" in text
    assert "train speakers (8)" in text
