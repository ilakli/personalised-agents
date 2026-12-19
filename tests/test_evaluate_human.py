import hashlib

from personalised_agents.curate.store import Decision, append_decision, item_id, load_effective_decisions
from personalised_agents.evaluate.arms import Arm
from personalised_agents.evaluate.evalset import EvalItem, Evalset
from personalised_agents.evaluate.human import (
    available_matchups,
    load_arena_verdicts,
    pick_balanced_questions,
    summarize_human_arena,
)


def test_load_arena_verdicts_reads_latest_decided_votes(tmp_path):
    decisions = tmp_path / "decisions.jsonl"
    id1, id2, id3 = "a" * 64, "b" * 64, "c" * 64
    append_decision(decisions, Decision(item_id=id1, mode="arena", verdict="a", ts="2026-12-09T10:00:00Z"))
    append_decision(decisions, Decision(item_id=id2, mode="arena", verdict="b", ts="2026-12-09T10:01:00Z"))
    append_decision(decisions, Decision(item_id=id2, mode="arena", verdict="undecided", ts="2026-12-09T10:02:00Z"))
    append_decision(decisions, Decision(item_id=id3, mode="arena", verdict="tie", ts="2026-12-09T10:03:00Z"))
    append_decision(decisions, Decision(item_id="d" * 64, mode="taste", verdict="a", ts="2026-12-09T10:04:00Z"))

    assert load_arena_verdicts(decisions) == {id1: "a", id3: "tie"}


def test_available_matchups_prefers_finetuned_then_baselines():
    assert available_matchups({"base", "cheatsheet", "gpt", "finetuned"}) == [
        ("finetuned", "gpt"),
        ("finetuned", "cheatsheet"),
        ("finetuned", "base"),
    ]
    assert available_matchups({"base", "cheatsheet", "gpt"}) == [
        ("cheatsheet", "base"),
        ("cheatsheet", "gpt"),
    ]
    assert available_matchups({"base", "gpt"}) == [("base", "gpt")]
    assert available_matchups({"base"}) == []


def test_summarize_human_arena_computes_blind_tally(tmp_path):
    eval_sha = "e" * 64
    families = ("advice", "decision", "honesty", "restraint")
    items = tuple(
        EvalItem(id=f"{families[i % 4]}-{i:02d}", family=families[i % 4], prompt=f"Q{i}?",
                 sources=(), clusters=())
        for i in range(24)
    )
    evalset = Evalset(sha256=eval_sha, frozen_at="2026-12-09T00:00:00Z", holdout_fraction=0.1,
                      global_narrative="", items=items)
    ft = Arm(name="finetuned", backend="modal-vllm", system=None, adapter=None, fingerprint="1" * 64)
    gpt = Arm(name="gpt", backend="openai", system=None, adapter=None, fingerprint="2" * 64)
    answers = {}
    for it in items:
        answers[(it.id, "finetuned")] = {"text": f"FT {it.id}"}
        answers[(it.id, "gpt")] = {"text": f"GPT {it.id}"}

    selected = pick_balanced_questions(items, {it.id for it in items}, eval_sha)
    assert len(selected) == 20

    decisions_path = tmp_path / "decisions.jsonl"
    for idx, q in enumerate(selected):
        flip = int(hashlib.sha256(f"side:{eval_sha}:{q.id}:{ft.fingerprint}:{gpt.fingerprint}".encode()).hexdigest()[:2], 16)
        a_arm = "finetuned" if flip % 2 == 0 else "gpt"
        a_fp = ft.fingerprint if a_arm == "finetuned" else gpt.fingerprint
        b_fp = gpt.fingerprint if a_arm == "finetuned" else ft.fingerprint
        iid = item_id({"type": "arena", "evalset": eval_sha, "item": q.id, "a_fp": a_fp, "b_fp": b_fp})
        # Vote finetuned on 17, tie on 2, gpt on 1
        if idx < 17:
            verdict = "a" if a_arm == "finetuned" else "b"
        elif idx < 19:
            verdict = "tie"
        else:
            verdict = "b" if a_arm == "finetuned" else "a"
        append_decision(decisions_path, Decision(item_id=iid, mode="arena", verdict=verdict, ts="2026-12-09T12:00:00Z"))

    summaries = summarize_human_arena(evalset, [ft, gpt], answers, load_effective_decisions(decisions_path))
    assert len(summaries) == 1
    m = summaries[0]
    assert (m.primary_arm, m.opponent_arm, m.decided, m.total, m.complete) == ("finetuned", "gpt", 20, 20, True)
    assert (m.overall.wins, m.overall.ties, m.overall.losses, m.overall.win_rate) == (17, 2, 1, 90)
    assert m.one_line() == "90% vs gpt (17W-2T-1L blind)"
