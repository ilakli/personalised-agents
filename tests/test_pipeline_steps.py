from pathlib import Path

from personalised_agents.enrich.clusters import Cluster, write_clusters
from personalised_agents.enrich.intent import global_bundle, intent_id, write_intent
from personalised_agents.pipeline.steps import (
    Step,
    corpus_step,
    domains_step,
    extract_step,
    global_step,
    intent_step,
)
from tests.eval_fakes import page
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
