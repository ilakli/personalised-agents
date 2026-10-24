from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

from personalised_agents.enrich.clusters import Cluster, write_clusters
from personalised_agents.enrich.intent import global_bundle, intent_id, write_intent
from personalised_agents.pipeline.steps import (
    Step,
    baselines_step,
    corpus_step,
    domains_step,
    evalset_step,
    extract_step,
    global_step,
    intent_step,
    modal_step,
    smoke_step,
)
from tests.eval_fakes import make_evalset, page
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
EVALSET = make_evalset([(f"interest-0{i}", "interest", f"Q{i}?", []) for i in range(3)])


def fake_run(plan=None, battles=(), checks=(), pending=None):
    return SimpleNamespace(plan=plan or {}, battles=list(battles), checks=list(checks),
                           pending_judge=pending or {})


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
    config = make_config(tmp_path)
    assert baselines_step(snap(config, tmp_path, modal_ready=True),
                          Step("evalset", "eval set", "review")).blocked_by == ["a frozen eval set"]
    assert baselines_step(snap(config, tmp_path, modal_ready=False), EVALSET_DONE).blocked_by == ["Modal (connect it)"]
    todo = baselines_step(snap(config, tmp_path, modal_ready=True, run_plan=fake_run(
        plan={"base": [1, 2], "finetuned": [3]},
        battles=[battle("base", "cheatsheet"), battle("base", "finetuned")])), EVALSET_DONE)
    assert (todo.state, todo.actions, todo.summary) == ("ready", ["evaluate-run"], "2 answers and 1 judgement to go")
    waiting = baselines_step(snap(config, tmp_path, modal_ready=True,
                                  run_plan=fake_run(pending={"b-00000": {}})), EVALSET_DONE)
    assert waiting.state == "ready" and "waiting to be collected" in waiting.summary
    ok = baselines_step(snap(config, tmp_path, modal_ready=True, run_plan=fake_run(),
                             pretraining=(True, "OK: fine.")), EVALSET_DONE)
    assert (ok.state, ok.summary) == ("done", "pre-training check: OK")
    warn = baselines_step(snap(config, tmp_path, modal_ready=True, run_plan=fake_run(),
                               pretraining=(False, "WARNING: weak.")), EVALSET_DONE)
    assert (warn.state, warn.summary) == ("review", "pre-training check: WARNING")
    assert "report.md" in warn.hint
