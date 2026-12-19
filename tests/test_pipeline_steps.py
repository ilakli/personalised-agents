import json
import os
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from personalised_agents.enrich.clusters import Cluster, write_clusters
from personalised_agents.enrich.intent import global_bundle, intent_id, write_intent
from personalised_agents.evaluate.arms import AdapterInfo
from personalised_agents.train.runs import Registry, Run
from personalised_agents.pipeline.snapshot import UnreadableFile
from personalised_agents.pipeline.steps import (
    Step,
    adapter_smoke_step,
    baselines_step,
    corpus_step,
    domains_step,
    evalset_step,
    examples_step,
    export_step,
    extract_step,
    finetuned_step,
    global_step,
    intent_step,
    modal_step,
    smoke_step,
    style_step,
    synthesize_step,
    taste_step,
    train_step,
)
from personalised_agents.taste.pool import TastePaths
from personalised_agents.taste.profile import StyleProfile
from tests.eval_fakes import make_evalset, page
from tests.test_taste_pool import make_pair
from tests.pipeline_fakes import (
    cluster_record,
    decision,
    global_record,
    make_config,
    snap,
    touch_later,
    write_domains,
    write_lines,
)

STYLE_DONE = Step("style", "style", "done")
C = Cluster(0, "A", (), (), 0)
CLUSTERS = [Cluster(0, "A", (), (), 0), Cluster(1, "B", (), (), 0)]


# -- phase 1: curate data --------------------------------------------------------

def test_extract_is_ready_until_history_exists(tmp_path):
    config = make_config(tmp_path)
    step = extract_step(snap(config, tmp_path))
    assert (step.state, step.actions) == ("ready", ["extract"])
    write_lines(Path(config.extract.output_path), 3)
    step = extract_step(snap(config, tmp_path))
    assert (step.state, step.summary) == ("done", "3 visits")


def test_domains_steps(tmp_path):
    config = make_config(tmp_path)
    assert domains_step(snap(config, tmp_path, history_count=None)).state == "blocked"
    assert domains_step(snap(config, tmp_path, history_count=5)).actions == ["enrich-filter"]
    two = ["a.example.com", "b.example.com"]
    review = domains_step(snap(config, tmp_path, history_count=5, domain_candidates=two, kept_domains=0))
    assert (review.state, review.tab, review.summary) == ("review", "domains", "2 domains to review")
    done = domains_step(snap(config, tmp_path, history_count=5, domain_candidates=two, kept_domains=1))
    assert (done.state, done.summary) == ("done", "1 kept of 2")


def test_domains_are_stale_when_history_is_newer(tmp_path):
    config = make_config(tmp_path)
    write_domains(config, ["a.example.com"])
    history = Path(config.extract.output_path)
    write_lines(history, 2)
    touch_later(history)
    step = domains_step(snap(config, tmp_path, kept_domains=1))
    assert (step.state, step.actions) == ("stale", ["enrich-filter"])


def test_corpus_steps(tmp_path):
    config = make_config(tmp_path)
    assert corpus_step(snap(config, tmp_path, kept_domains=0)).blocked_by == ["kept domains (review the domains tab)"]
    assert corpus_step(snap(config, tmp_path, kept_domains=3, pages=[])).actions == ["enrich-confirmed"]
    no_key = corpus_step(snap(config, tmp_path, keys=(), kept_domains=3, pages=[]))
    assert no_key.state == "blocked" and "ANTHROPIC_API_KEY" in no_key.blocked_by[0]
    summarised = [page("https://docs.example.com/a", summary="S")]
    unsummarised = corpus_step(snap(config, tmp_path, kept_domains=3,
                                    pages=[page("https://docs.example.com/b", summary=None)]))
    assert (unsummarised.actions, unsummarised.summary) == (["enrich-confirmed"], "1 page still to summarise")
    unclustered = corpus_step(snap(config, tmp_path, kept_domains=3, pages=summarised, clusters=[]))
    assert unclustered.actions == ["enrich-recluster"]
    done = corpus_step(snap(config, tmp_path, kept_domains=3, pages=summarised, clusters=CLUSTERS[:1]))
    assert (done.state, done.summary) == ("done", "1 page · 1 cluster")


def test_intent_steps(tmp_path):
    config = make_config(tmp_path)
    assert intent_step(snap(config, tmp_path, clusters=[])).state == "blocked"
    assert intent_step(snap(config, tmp_path, clusters=CLUSTERS, intent_records=[])).actions == ["enrich-intent"]
    records = [cluster_record(0), cluster_record(1)]
    base = dict(clusters=CLUSTERS, intent_records=records, intent_rejects=[])
    review = intent_step(snap(config, tmp_path, decisions={}, **base))
    assert (review.state, review.tab, review.summary) == ("review", "intent", "2 of 2 to review")
    decided = {"intent-0": decision("intent-0", "keep"), "intent-1": decision("intent-1", "reject")}
    done = intent_step(snap(config, tmp_path, decisions=decided, **base))
    assert (done.state, done.summary) == ("done", "1 kept of 2")
    retry = intent_step(snap(config, tmp_path, decisions=decided, clusters=CLUSTERS,
                             intent_records=records, intent_rejects=["intent-cluster-2"]))
    assert (retry.state, retry.actions) == ("ready", ["enrich-intent"])
    rejected = {k: decision(k, "reject") for k in ("intent-0", "intent-1")}
    assert intent_step(snap(config, tmp_path, decisions=rejected, **base)).state == "review"


def test_intent_is_stale_when_clusters_changed(tmp_path):
    config = make_config(tmp_path)
    corpus = Path(config.enrich.corpus_dir)
    write_clusters(CLUSTERS[:1], corpus / "clusters.json")
    write_intent([cluster_record(0)], corpus / "intent.jsonl")
    touch_later(corpus / "clusters.json")
    step = intent_step(snap(config, tmp_path))
    assert (step.state, step.actions) == ("stale", ["enrich-intent"])


def test_global_card_steps(tmp_path):
    config = make_config(tmp_path)
    intent_done = Step("intent", "intent", "done")
    assert global_step(snap(config, tmp_path), Step("intent", "intent", "review")).state == "blocked"
    records = [cluster_record(0)]
    keep = {"intent-0": decision("intent-0", "keep")}
    ready = global_step(snap(config, tmp_path, intent_records=records, decisions=keep, intent_rejects=[]),
                        intent_done)
    assert (ready.state, ready.actions, ready.summary) == ("ready", ["enrich-intent"], "not drafted yet")
    failed = global_step(snap(config, tmp_path, intent_records=records, decisions=keep,
                              intent_rejects=["intent-global"]), intent_done)
    assert failed.summary == "the last draft failed validation — re-run to retry"
    gid = intent_id(global_bundle([records[0].narrative]))
    card = [*records, global_record(gid)]
    review = global_step(snap(config, tmp_path, intent_records=card, decisions=keep), intent_done)
    assert (review.state, review.tab) == ("review", "intent")
    accepted = global_step(snap(config, tmp_path, intent_records=card,
                                decisions={**keep, gid: decision(gid, "keep")}), intent_done)
    assert accepted.state == "done"
    rejected = global_step(snap(config, tmp_path, intent_records=card,
                                decisions={**keep, gid: decision(gid, "reject")}), intent_done)
    assert (rejected.state, rejected.tab) == ("review", "intent")
    assert rejected.summary.startswith("rejected")
    old = global_step(snap(config, tmp_path, intent_records=[*records, global_record("0" * 64)],
                           decisions=keep), intent_done)
    assert (old.state, old.actions) == ("stale", ["enrich-intent"])


# -- phase 2: prepare evals -------------------------------------------------------

GLOBAL_DONE = Step("global", "global card", "done")
EVALSET_DONE = Step("evalset", "eval set", "done")
EVALSET = make_evalset([(f"advice-0{i}", "advice", f"Q{i}?", []) for i in range(3)])


def fake_run(plan=None, battles=(), checks=(), pending=None, style_checks=(), pending_style=None):
    return SimpleNamespace(plan=plan or {}, battles=list(battles), checks=list(checks),
                           pending_judge=pending or {}, style_checks=list(style_checks),
                           pending_style=pending_style or {})


def battle(first, second):
    return SimpleNamespace(first=first, second=second)


def test_evalset_steps(tmp_path):
    config = make_config(tmp_path)
    nothing = dict(evalset_or_error=(None, None), build_pending=False)
    blocked = evalset_step(snap(config, tmp_path, **nothing), Step("global", "global card", "review"))
    assert blocked.blocked_by == ["a reviewed global card"]
    assert evalset_step(snap(config, tmp_path, **nothing), GLOBAL_DONE).actions == ["evaluate-build"]
    pending = evalset_step(snap(config, tmp_path, evalset_or_error=(None, None), build_pending=True),
                           Step("global", "global card", "review"))
    assert (pending.state, pending.actions) == ("ready", ["evaluate-build"])
    assert "waiting to be collected" in pending.summary
    eval_dir = Path(config.evaluate.eval_dir)
    eval_dir.mkdir(parents=True)
    (eval_dir / "draft.yaml").write_text("[]\n")
    (eval_dir / "draft.manifest.json").write_text("{}\n")
    review = evalset_step(snap(config, tmp_path, **nothing), GLOBAL_DONE)
    assert (review.state, review.actions) == ("review", ["evaluate-freeze"])
    assert "draft.yaml" in review.hint
    done = evalset_step(snap(config, tmp_path, evalset_or_error=(EVALSET, None)), GLOBAL_DONE)
    assert (done.state, done.summary) == ("done", "3 questions frozen")
    moved = evalset_step(snap(config, tmp_path,
                              evalset_or_error=(replace(EVALSET, holdout_fraction=0.25), None)), GLOBAL_DONE)
    assert (moved.state, moved.actions) == ("stale", ["evaluate-rebuild"])


def test_evalset_that_cannot_be_trusted_offers_a_refreeze(tmp_path):
    config = make_config(tmp_path)
    path = Path(config.evaluate.eval_dir) / "evalset.json"
    path.parent.mkdir(parents=True)
    path.write_text("{not json")
    step = evalset_step(snap(config, tmp_path), GLOBAL_DONE)
    assert (step.state, step.actions) == ("stale", ["evaluate-refreeze"])
    assert "not valid JSON" in step.hint


def test_modal_and_smoke_steps(tmp_path):
    config = make_config(tmp_path)
    assert modal_step(snap(config, tmp_path, modal_ready=False)).actions == ["modal-connect"]
    assert modal_step(snap(config, tmp_path, modal_ready=True)).state == "done"
    assert smoke_step(snap(config, tmp_path, modal_ready=False)).blocked_by == ["Modal (connect it)"]
    first = smoke_step(snap(config, tmp_path, modal_ready=True, smoke=None))
    assert (first.actions, first.summary) == (["evaluate-smoke"], "not run yet")
    failed = smoke_step(snap(config, tmp_path, modal_ready=True, smoke={"passed": False}))
    assert failed.summary == "the last run failed"
    assert smoke_step(snap(config, tmp_path, modal_ready=True, smoke={"passed": True})).state == "done"


def test_baselines_steps(tmp_path):
    config = replace(make_config(tmp_path), evaluate=replace(make_config(tmp_path).evaluate, judge_mode="claude"))
    assert baselines_step(snap(config, tmp_path, modal_ready=True),
                          Step("evalset", "eval set", "review"), STYLE_DONE).blocked_by == ["a frozen eval set"]
    assert baselines_step(snap(config, tmp_path, modal_ready=False), EVALSET_DONE, STYLE_DONE).blocked_by == ["Modal (connect it)"]
    todo = baselines_step(snap(config, tmp_path, modal_ready=True, run_plan=fake_run(
        plan={"base": [1, 2], "finetuned": [3]},
        battles=[battle("base", "cheatsheet"), battle("base", "finetuned")])), EVALSET_DONE, STYLE_DONE)
    assert (todo.state, todo.actions, todo.summary) == ("ready", ["evaluate-run"], "2 answers and 1 judgement to go")
    waiting = baselines_step(snap(config, tmp_path, modal_ready=True,
                                  run_plan=fake_run(pending={"b-00000": {}})), EVALSET_DONE, STYLE_DONE)
    assert waiting.state == "ready" and "waiting to be collected" in waiting.summary
    ok = baselines_step(snap(config, tmp_path, modal_ready=True, run_plan=fake_run(),
                             pretraining=(True, "OK: fine.")), EVALSET_DONE, STYLE_DONE)
    assert (ok.state, ok.summary) == ("done", "pre-training check: OK")
    warn = baselines_step(snap(config, tmp_path, modal_ready=True, run_plan=fake_run(),
                               pretraining=(False, "WARNING: weak.")), EVALSET_DONE, STYLE_DONE)
    assert (warn.state, warn.summary) == ("review", "pre-training check: WARNING")
    assert "report.md" in warn.hint


# -- phase 3: train -----------------------------------------------------------------

SYNTH_DONE = Step("synthesize", "synthesize", "done")
EXPORT_DONE = Step("export", "export", "done")


def test_synthesize_is_stale_only_when_older_than_intent(tmp_path):
    config = make_config(tmp_path)
    assert synthesize_step(snap(config, tmp_path), Step("global", "global card", "review"), STYLE_DONE).state == "blocked"
    assert synthesize_step(snap(config, tmp_path), GLOBAL_DONE, STYLE_DONE).actions == ["synthesize"]
    intent = Path(config.enrich.corpus_dir) / "intent.jsonl"
    write_lines(intent, 1)
    candidates = Path(config.synthesize.candidates_path)
    candidates.parent.mkdir(parents=True, exist_ok=True)
    candidates.write_text("".join(json.dumps({"example_type": "advice"}) + "\n" for _ in range(4)))
    same = intent.stat().st_mtime
    os.utime(candidates, (same, same))
    assert synthesize_step(snap(config, tmp_path), GLOBAL_DONE, STYLE_DONE).state == "done"
    touch_later(intent)
    stale = synthesize_step(snap(config, tmp_path), GLOBAL_DONE, STYLE_DONE)
    assert (stale.state, stale.actions) == ("stale", ["synthesize"])
    assert stale.summary == "4 candidates, older than the intent narratives"


def test_examples_steps(tmp_path):
    config = make_config(tmp_path)
    assert examples_step(snap(config, tmp_path), Step("synthesize", "synthesize", "stale")).state == "blocked"
    review = examples_step(snap(config, tmp_path, selection=SimpleNamespace(counts={"needs_review": 3})), SYNTH_DONE)
    assert (review.state, review.tab, review.summary) == ("review", "examples", "3 flagged to review")
    assert examples_step(snap(config, tmp_path, selection=SimpleNamespace(counts={"needs_review": 0})),
                         SYNTH_DONE).state == "done"


def test_export_steps(tmp_path):
    config = make_config(tmp_path)
    assert export_step(snap(config, tmp_path), Step("synthesize", "synthesize", "blocked")).state == "blocked"
    assert export_step(snap(config, tmp_path), SYNTH_DONE).actions == ["export"]
    write_lines(Path(config.synthesize.candidates_path), 3)
    dataset = Path(config.synthesize.dataset_path)
    write_lines(dataset, 2)
    touch_later(dataset)
    done = export_step(snap(config, tmp_path, latest_examples_decision=None), SYNTH_DONE)
    assert (done.state, done.summary) == ("done", "2 examples")
    later = dataset.stat().st_mtime + 100
    stale = export_step(snap(config, tmp_path, latest_examples_decision=later), SYNTH_DONE)
    assert (stale.state, stale.actions) == ("stale", ["export"])


def run_record(run_id="run-1", *, phase="done", verified=True, sha="a" * 64):
    return Run(run_id=run_id, identity="i", created_at="2026-10-20T00:00:00Z",
               base_model="Qwen/Qwen3.5-4B", hyperparams={}, dataset={"sha256": sha},
               estimate={}, phase=phase, adapter_verified=verified)


def test_train_steps(tmp_path):
    config = make_config(tmp_path)
    empty = (Registry(), None)
    assert train_step(snap(config, tmp_path, keys=("together",), registry_or_error=empty),
                      Step("export", "export", "ready")).state == "blocked"
    ready = train_step(snap(config, tmp_path, keys=("together",), registry_or_error=empty), EXPORT_DONE)
    assert (ready.state, ready.actions) == ("ready", ["train"])
    no_key = train_step(snap(config, tmp_path, keys=(), registry_or_error=empty), EXPORT_DONE)
    assert "TOGETHER_API_KEY" in no_key.blocked_by[0]
    flying = (Registry(runs=[run_record(phase="training")]), None)
    resume = train_step(snap(config, tmp_path, keys=("together",), registry_or_error=flying),
                        Step("export", "export", "blocked"))
    assert resume.state == "ready" and "resume" in resume.summary
    trained = (Registry(current="run-1", runs=[run_record()]), None)
    done = train_step(snap(config, tmp_path, keys=("together",), registry_or_error=trained,
                           dataset_sha="a" * 64), EXPORT_DONE)
    assert (done.state, done.summary) == ("done", "adapter from run run-1")
    stale = train_step(snap(config, tmp_path, keys=("together",), registry_or_error=trained,
                            dataset_sha="b" * 64), EXPORT_DONE)
    assert (stale.state, stale.actions) == ("stale", ["train"])


def test_unreadable_models_json_blocks_train_with_the_reason(tmp_path):
    config = make_config(tmp_path)
    models = Path(config.train.models_path)
    models.parent.mkdir(parents=True, exist_ok=True)
    models.write_text("{not json")
    step = train_step(snap(config, tmp_path, keys=("together",)), EXPORT_DONE)
    assert step.state == "blocked" and "unreadable" in step.blocked_by[0]


# -- phase 4: compare ---------------------------------------------------------------

def test_adapter_smoke_steps(tmp_path):
    config = make_config(tmp_path)
    adapter = AdapterInfo("run-1", tmp_path, "c" * 64)
    assert adapter_smoke_step(snap(config, tmp_path, adapter=None)).blocked_by == ["a trained adapter (train)"]
    assert adapter_smoke_step(snap(config, tmp_path, adapter=adapter, modal_ready=False)).blocked_by == ["Modal (connect it)"]
    base_only = adapter_smoke_step(snap(config, tmp_path, adapter=adapter, modal_ready=True,
                                        smoke={"passed": True, "adapter_sha256": None}))
    assert (base_only.actions, base_only.summary) == (["evaluate-smoke"], "not run with this adapter yet")
    failed = adapter_smoke_step(snap(config, tmp_path, adapter=adapter, modal_ready=True,
                                     smoke={"passed": False, "adapter_sha256": "c" * 64}))
    assert failed.summary == "the last run with this adapter failed"
    done = adapter_smoke_step(snap(config, tmp_path, adapter=adapter, modal_ready=True,
                                   smoke={"passed": True, "adapter_sha256": "c" * 64}))
    assert done.state == "done"


def test_finetuned_steps(tmp_path):
    config = replace(make_config(tmp_path), evaluate=replace(make_config(tmp_path).evaluate, judge_mode="claude"))
    adapter = AdapterInfo("run-1", tmp_path, "c" * 64)
    needs = finetuned_step(snap(config, tmp_path, adapter=None, modal_ready=False),
                           Step("evalset", "eval set", "blocked")).blocked_by
    assert needs == ["a trained adapter (train)", "a frozen eval set", "Modal (connect it)"]
    todo = finetuned_step(snap(config, tmp_path, adapter=adapter, modal_ready=True, run_plan=fake_run(
        plan={"finetuned": [1]},
        battles=[battle("base", "finetuned"), battle("finetuned", "gpt"), battle("base", "cheatsheet")])),
        EVALSET_DONE)
    assert (todo.state, todo.actions, todo.summary) == ("ready", ["evaluate-run"], "1 answer and 2 judgements to go")
    done = finetuned_step(snap(config, tmp_path, adapter=adapter, modal_ready=True, run_plan=fake_run(),
                               leaderboard_line="finetuned 1043 · base 1000"), EVALSET_DONE)
    assert (done.state, done.summary) == ("done", "finetuned 1043 · base 1000")


def test_human_arena_steps(tmp_path):
    from personalised_agents.evaluate.human import ArenaTally, HumanArenaMatchup

    config = make_config(tmp_path)  # default judge_mode == "human"
    adapter = AdapterInfo("run-1", tmp_path, "c" * 64)
    # Answer generation without Claude judge needs no Anthropic key.
    gen_only = finetuned_step(
        snap(config, tmp_path, keys=(), adapter=adapter, modal_ready=True,
             run_plan=fake_run(plan={"finetuned": [1]})),
        EVALSET_DONE,
    )
    assert (gen_only.state, gen_only.actions, gen_only.summary) == ("ready", ["evaluate-run"], "1 answer to go")

    pending_arena = HumanArenaMatchup("finetuned", "gpt", decided=5, total=20,
                                      overall=ArenaTally(4, 1, 0), by_family={})
    review = finetuned_step(
        snap(config, tmp_path, adapter=adapter, modal_ready=True,
             run_plan=fake_run(), human_arena=[pending_arena]),
        EVALSET_DONE,
    )
    assert (review.state, review.tab) == ("review", "arena")
    assert "5/20 blind votes" in review.summary

    finished_arena = HumanArenaMatchup("finetuned", "gpt", decided=20, total=20,
                                       overall=ArenaTally(17, 2, 1), by_family={})
    done = finetuned_step(
        snap(config, tmp_path, adapter=adapter, modal_ready=True,
             run_plan=fake_run(), human_arena=[finished_arena]),
        EVALSET_DONE,
    )
    assert (done.state, done.tab, done.summary) == ("done", "arena", "90% vs gpt (17W-2T-1L blind)")

    base_done = baselines_step(
        snap(config, tmp_path, modal_ready=True, run_plan=fake_run(), human_arena=[]),
        EVALSET_DONE, STYLE_DONE,
    )
    assert (base_done.state, base_done.tab) == ("done", "arena")


def test_a_rebuilt_draft_after_a_holdout_change_offers_a_refreeze(tmp_path):
    config = make_config(tmp_path)
    eval_dir = Path(config.evaluate.eval_dir)
    eval_dir.mkdir(parents=True)
    (eval_dir / "draft.yaml").write_text("[]\n")
    manifest = eval_dir / "draft.manifest.json"
    moved = dict(evalset_or_error=(replace(EVALSET, holdout_fraction=0.25), None))
    manifest.write_text(json.dumps({"holdout_fraction": 0.25}))
    assert evalset_step(snap(config, tmp_path, **moved), GLOBAL_DONE).actions == ["evaluate-rebuild"]
    manifest.write_text(json.dumps({"holdout_fraction": config.synthesize.holdout_fraction}))
    redrafted = evalset_step(snap(config, tmp_path, **moved), GLOBAL_DONE)
    assert (redrafted.state, redrafted.actions) == ("review", ["evaluate-refreeze"])
    assert "draft.yaml" in redrafted.hint


def test_an_empty_candidates_file_is_no_candidates(tmp_path):
    config = make_config(tmp_path)
    candidates = Path(config.synthesize.candidates_path)
    candidates.parent.mkdir(parents=True, exist_ok=True)
    candidates.write_text("")
    step = synthesize_step(snap(config, tmp_path), GLOBAL_DONE, STYLE_DONE)
    assert (step.state, step.summary, step.actions) == ("ready", "no candidates yet", ["synthesize"])
    assert examples_step(snap(config, tmp_path, selection=None), SYNTH_DONE).blocked_by == ["candidates (synthesize)"]


UNREADABLE = [
    ("domain_candidates", "data/review/candidate_domains.json", "{not json", "candidate_domains.json"),
    ("domain_candidates", "data/review/candidate_domains.json", "{}", "candidate_domains.json"),
    ("decisions", "data/decisions.jsonl", '{"item_id": "a", "mo\n', "decisions.jsonl"),
    ("pages", "data/corpus/pages/a.json", "{not json", "pages"),
    ("clusters", "data/corpus/clusters.json", "{not json", "clusters.json"),
    ("intent_records", "data/corpus/intent.jsonl", '{"intent_id": "x\n', "intent.jsonl"),
    ("build_pending", "data/eval/state.json", "{not json", "state.json"),
    ("smoke", "data/eval/smoke.json", "{not json", "smoke.json"),
    ("selection", "data/sft_candidates.jsonl", '{"id": "x\n', "sft_candidates.jsonl"),
    ("latest_examples_decision", "data/decisions.jsonl",
     json.dumps({"item_id": "e", "mode": "examples", "verdict": "keep", "ts": "Sat, 24 Oct 2026"}) + "\n",
     "decisions.jsonl"),
]


@pytest.mark.parametrize("fact, relative, content, named", UNREADABLE)
def test_an_unreadable_file_is_named_not_raised_raw(tmp_path, fact, relative, content, named):
    config = make_config(tmp_path)
    path = tmp_path / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    with pytest.raises(UnreadableFile, match=named):
        getattr(snap(config, tmp_path), fact)


def test_an_unreadable_eval_state_blocks_the_run_plan(tmp_path):
    config = make_config(tmp_path)
    state = Path(config.evaluate.eval_dir) / "state.json"
    state.parent.mkdir(parents=True)
    state.write_text("{not json")
    with pytest.raises(UnreadableFile, match="eval"):
        snap(config, tmp_path, evalset_or_error=(EVALSET, None)).run_plan


def test_an_eval_set_with_old_families_offers_a_rebuild_then_a_refreeze(tmp_path):
    config = make_config(tmp_path)
    old = dict(evalset_or_error=(make_evalset([("interest-00", "interest", "Q?", [])]), None))
    step = evalset_step(snap(config, tmp_path, **old), GLOBAL_DONE)
    assert (step.state, step.actions) == ("stale", ["evaluate-rebuild"])
    assert "old question families" in step.summary
    eval_dir = Path(config.evaluate.eval_dir)
    eval_dir.mkdir(parents=True)
    (eval_dir / "draft.yaml").write_text("[]\n")
    manifest = eval_dir / "draft.manifest.json"
    manifest.write_text(json.dumps({"holdout_fraction": config.synthesize.holdout_fraction,
                                    "items": {"recall_seen-00": {"family": "recall_seen"}}}))
    assert evalset_step(snap(config, tmp_path, **old), GLOBAL_DONE).actions == ["evaluate-rebuild"]
    manifest.write_text(json.dumps({"holdout_fraction": config.synthesize.holdout_fraction,
                                    "items": {"advice-00": {"family": "advice"}}}))
    redrafted = evalset_step(snap(config, tmp_path, **old), GLOBAL_DONE)
    assert (redrafted.state, redrafted.actions) == ("review", ["evaluate-refreeze"])


def test_candidates_of_old_example_types_make_synthesize_stale(tmp_path):
    config = make_config(tmp_path)
    intent = Path(config.enrich.corpus_dir) / "intent.jsonl"
    write_lines(intent, 1)
    candidates = Path(config.synthesize.candidates_path)
    candidates.write_text("".join(json.dumps({"example_type": t}) + "\n" for t in ("recall", "generic")))
    touch_later(candidates)
    stale = synthesize_step(snap(config, tmp_path), GLOBAL_DONE, STYLE_DONE)
    assert (stale.state, stale.actions) == ("stale", ["synthesize"])
    assert "old example types" in stale.summary
    candidates.write_text("".join(json.dumps({"example_type": t}) + "\n" for t in ("advice", "generic")))
    touch_later(candidates)
    assert synthesize_step(snap(config, tmp_path), GLOBAL_DONE, STYLE_DONE).state == "done"


# -- taste and style --------------------------------------------------------------

def test_taste_step_states(tmp_path):
    config = make_config(tmp_path)
    pair, held = make_pair(1), make_pair(2, holdout=True)
    assert taste_step(snap(config, tmp_path, clusters=[])).state == "blocked"
    fresh = taste_step(snap(config, tmp_path, clusters=[C], taste_pool=[], taste_pending=False))
    assert (fresh.state, fresh.actions, fresh.summary) == ("ready", ["taste-build"], "no pairs yet")
    assert taste_step(snap(config, tmp_path, keys=(), clusters=[C], taste_pool=[], taste_pending=False)).state == "blocked"
    waiting = taste_step(snap(config, tmp_path, clusters=[C], taste_pending=True, taste_pool=[pair]))
    assert (waiting.state, waiting.summary) == ("ready", "a pair batch is waiting to be collected")
    picking = taste_step(snap(config, tmp_path, clusters=[C], taste_pool=[pair, held], taste_pending=False,
                              taste_verdicts={pair.pair_id: "a"}, taste_open=[held], taste_states={"length": "capped"}))
    assert (picking.state, picking.tab, picking.summary) == ("review", "taste", "1 picked · 1 to go at most")
    done = taste_step(snap(config, tmp_path, clusters=[C], taste_pool=[pair], taste_pending=False,
                           taste_verdicts={pair.pair_id: "a"}, taste_open=[], taste_states={"length": "short"}))
    assert (done.state, done.summary) == ("done", "1 pick · length short")
    none = taste_step(snap(config, tmp_path, clusters=[C], taste_pool=[pair], taste_pending=False,
                           taste_verdicts={pair.pair_id: "a"}, taste_open=[], taste_states={"length": "capped"}))
    assert none.summary == "1 pick · no clear preferences"


def test_style_step_states(tmp_path):
    config = make_config(tmp_path)
    done_taste, profile = Step("taste", "taste", "done"), StyleProfile("a" * 64, {"length": "short"}, "- Short.")
    other = StyleProfile("b" * 64, {"length": "detailed"}, "- Long.")
    assert style_step(snap(config, tmp_path), Step("taste", "taste", "review")).state == "blocked"
    step = lambda **f: style_step(snap(config, tmp_path, **f), done_taste)
    assert step(stored_profile=None, derived_profile=profile).actions == ["taste-profile"]
    assert step(stored_profile=other, derived_profile=profile).state == "stale"
    assert step(stored_profile=profile, derived_profile=profile, style=None).tab == "style"
    assert step(stored_profile=profile, derived_profile=profile, style=None).state == "review"
    assert step(stored_profile=profile, derived_profile=profile, style=profile).state == "done"


def test_baselines_and_synthesize_wait_for_the_style_profile(tmp_path):
    config = make_config(tmp_path)
    pending = Step("style", "style", "review")
    base = baselines_step(snap(config, tmp_path, modal_ready=True), EVALSET_DONE, pending)
    assert (base.state, base.blocked_by) == ("blocked", ["a reviewed style profile"])
    synth = synthesize_step(snap(config, tmp_path), GLOBAL_DONE, pending)
    assert (synth.state, synth.blocked_by) == ("blocked", ["a reviewed style profile"])


def test_synthesize_is_stale_when_the_profile_was_reviewed_after_the_candidates(tmp_path):
    config = make_config(tmp_path)
    candidates = Path(config.synthesize.candidates_path)
    candidates.parent.mkdir(parents=True, exist_ok=True)
    candidates.write_text("".join(json.dumps({"example_type": "advice"}) + "\n" for _ in range(3)))
    later = candidates.stat().st_mtime + 10
    stale = synthesize_step(snap(config, tmp_path, style_reviewed_at=later), GLOBAL_DONE, STYLE_DONE)
    assert (stale.state, stale.summary) == ("stale", "3 candidates, older than the style profile")
    assert synthesize_step(snap(config, tmp_path, style_reviewed_at=None), GLOBAL_DONE, STYLE_DONE).state == "done"


def test_style_checks_count_as_judgements_still_to_go(tmp_path):
    config = make_config(tmp_path)
    run = fake_run(style_checks=[("i", "base", "f", "tone"), ("i", "finetuned", "f", "tone")])
    base = baselines_step(snap(config, tmp_path, modal_ready=True, run_plan=run), EVALSET_DONE, STYLE_DONE)
    assert base.summary == "1 judgement to go"
    waiting = baselines_step(snap(config, tmp_path, modal_ready=True,
                                  run_plan=fake_run(pending_style={"b": {}})), EVALSET_DONE, STYLE_DONE)
    assert waiting.state == "ready" and "a style batch is waiting to be collected" in waiting.summary
    adapter = AdapterInfo("run-1", tmp_path, "c" * 64)
    fine = finetuned_step(snap(config, tmp_path, adapter=adapter, modal_ready=True, run_plan=run), EVALSET_DONE)
    assert fine.summary == "1 judgement to go"


def test_a_damaged_pool_blocks_the_taste_step_only(tmp_path):
    config = make_config(tmp_path)
    path = TastePaths(Path(config.taste.dir)).pool
    path.parent.mkdir(parents=True)
    path.write_text('{"pair_id": 1}\n', encoding="utf-8")
    step = taste_step(snap(config, tmp_path, clusters=[C]))
    assert step.state == "blocked" and "pool.jsonl" in step.blocked_by[0]


def test_waiting_names_the_batches_that_are_pending():
    from personalised_agents.pipeline.steps import _waiting
    assert _waiting("", fake_run(pending={"j": {}})) == "a judge batch is waiting to be collected"
    assert _waiting("", fake_run(pending={"j": {}}, pending_style={"s": {}})) == \
        "judge and style batches are waiting to be collected"
