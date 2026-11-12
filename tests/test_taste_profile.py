from personalised_agents.curate.store import Decision
from personalised_agents.taste.pool import Pair, TastePaths
from personalised_agents.taste.profile import (
    NO_PREFERENCE, StyleProfile, derive_profile, effective_style, holdout_check,
    read_profile, style_reviewed_at, taste_preferences, write_profile,
)


def pairs(axis, a_side, b_side, n, *, holdout=False, start=0):
    return [Pair(f"{axis}{i}{'h' if holdout else ''}", axis, f"{axis} Q{i}?", a_side, f"{a_side} text {i}",
                 b_side, f"{b_side} text {i}", holdout) for i in range(start, start + n)]


POOL = (pairs("length", "short", "detailed", 6) + pairs("length", "short", "detailed", 3, holdout=True)
        + pairs("tone", "blunt", "cushioned", 6) + pairs("format", "prose", "structured", 4))
VERDICTS = {**{f"length{i}": "a" for i in range(6)},                      # 6-0 short
            **{f"tone{i}": "b" for i in range(5)}, "tone5": "a",           # 5-1 cushioned
            **{f"format{i}": "ab"[i % 2] for i in range(4)},               # 2-2, capped
            "length0h": "a", "length1h": "b", "length2h": "neither"}


def test_profile_holds_settled_axes_in_table_order():
    profile = derive_profile(POOL, VERDICTS, short_max_words=120)
    assert profile.axes == {"length": "short", "tone": "cushioned"}
    assert list(profile.axes) == ["length", "tone"]
    assert profile.text == ("- Keep answers short — under about 120 words — unless asked for depth.\n"
                            "- Be warm and tactful: acknowledge the difficulty and soften hard recommendations.")
    assert len(profile.profile_id) == 64


def test_profile_id_follows_the_axes_not_the_wording():
    one = derive_profile(POOL, VERDICTS, short_max_words=120)
    assert derive_profile(POOL, VERDICTS, short_max_words=90).profile_id == one.profile_id
    flipped = {**VERDICTS, **{f"length{i}": "b" for i in range(6)}}
    assert derive_profile(POOL, flipped, short_max_words=120).profile_id != one.profile_id


def test_nothing_settled_and_empty_pool():
    assert derive_profile(POOL, {}, short_max_words=120).text == NO_PREFERENCE
    assert derive_profile(POOL, {}, short_max_words=120).axes == {}
    assert derive_profile([], {}, short_max_words=120) is None


def test_effective_style_needs_a_review_and_takes_the_edit(tmp_path):
    paths = TastePaths(tmp_path)
    assert effective_style(paths, {}) is None and read_profile(paths.profile) is None
    profile = derive_profile(POOL, VERDICTS, short_max_words=120)
    write_profile(profile, paths.profile)
    assert read_profile(paths.profile) == profile
    assert effective_style(paths, {}) is None
    keep = {profile.profile_id: Decision(profile.profile_id, "style", "keep", "2026-11-12T10:00:00+00:00")}
    assert effective_style(paths, keep) == profile
    assert style_reviewed_at(paths, keep) == 1794477600.0
    edit = {profile.profile_id: Decision(profile.profile_id, "style", "edit", "t", payload={"text": "Short. Plain."})}
    assert effective_style(paths, edit) == StyleProfile(profile.profile_id, profile.axes, "Short. Plain.")
    other = {profile.profile_id: Decision(profile.profile_id, "intent", "keep", "t")}
    assert effective_style(paths, other) is None


def test_holdout_check_leaves_out_neither_and_unsettled_axes():
    pool = POOL + pairs("format", "prose", "structured", 1, holdout=True, start=9)
    verdicts = {**VERDICTS, "format9h": "a"}
    assert holdout_check(pool, verdicts, {"length": "short", "tone": "cushioned"}) == (1, 2, 2)


def test_preferences_skip_held_out_pairs_and_use_the_edit():
    decisions = {
        "length0": Decision("length0", "taste", "b", "t"),
        "length1": Decision("length1", "taste", "neither", "t", payload={"base": "a", "text": "Mine."}),
        "length0h": Decision("length0h", "taste", "a", "t"),
        "gone": Decision("gone", "taste", "a", "t"),
    }
    assert taste_preferences(POOL, decisions) == [
        {"prompt": [{"role": "user", "content": "length Q0?"}], "chosen": "detailed text 0",
         "rejected": "short text 0", "reason": "taste:length"},
        {"prompt": [{"role": "user", "content": "length Q1?"}], "chosen": "Mine.",
         "rejected": "short text 1", "reason": "taste:length"},
    ]
