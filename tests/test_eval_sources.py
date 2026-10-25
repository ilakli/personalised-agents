from collections import Counter
from dataclasses import replace

from personalised_agents.curate.store import Decision, append_decision
from personalised_agents.evaluate.sources import (
    FAMILIES,
    SourceSpec,
    distinct_unseen,
    draw_sources,
    load_inputs,
)
from personalised_agents.synthesize.inputs import is_holdout, page_item_id
from tests.eval_fakes import make_inputs, page, write_corpus


def cluster_pages(cid, n):
    return [
        page(
            f"https://docs.example.com/c{cid}/{i}",
            title=f"Topic{cid}x{i} notes",
            summary=f"Notes on word{cid}y{i} and term{cid}z{i}.",
        )
        for i in range(n)
    ]


def corpus_inputs(tmp_path, *, inactive=(), global_narrative="Global story."):
    clusters = {cid: cluster_pages(cid, 10) for cid in (0, 1, 2)}
    corpus, decisions = write_corpus(
        tmp_path,
        clusters=clusters,
        labels={0: "Gardening", 1: "Cycling", 2: "Typography"},
        narratives={0: "Grows tomatoes.", 1: "Commutes by bike.", 2: "Likes serif fonts."},
        global_narrative=global_narrative,
        inactive=inactive,
    )
    return corpus, decisions, clusters


def test_load_inputs_splits_pages_and_reads_narratives(tmp_path):
    corpus, decisions, clusters = corpus_inputs(tmp_path, inactive=(2,))
    inputs = load_inputs(corpus, decisions, holdout_fraction=0.5)
    every = [p for members in clusters.values() for p in members]
    assert {p.page_id for p in inputs.heldout_pages} == {
        p.page_id for p in every if is_holdout(p.page_id, 0.5)
    }
    assert {p.page_id for p in inputs.train_pages} == {
        p.page_id for p in every if not is_holdout(p.page_id, 0.5)
    }
    assert inputs.active_clusters == (0, 1)
    assert inputs.cluster_labels[1] == "Cycling"
    assert inputs.cluster_narratives[2] == "Likes serif fonts."
    assert inputs.global_narrative == "Global story."
    assert inputs.profile.startswith("# Browsing profile")
    some = inputs.heldout_pages[0]
    assert inputs.page(some.page_id) == some
    assert inputs.page("missing") is None


def test_vetoed_pages_never_appear(tmp_path):
    corpus, decisions, clusters = corpus_inputs(tmp_path)
    vetoed = clusters[0][0]
    append_decision(decisions, Decision(
        item_id=page_item_id(vetoed.url), mode="pages", verdict="veto",
        ts="2026-09-02T00:00:00+00:00",
    ))
    inputs = load_inputs(corpus, decisions, holdout_fraction=0.5)
    ids = {p.page_id for p in inputs.train_pages + inputs.heldout_pages}
    assert vetoed.page_id not in ids


def test_distinct_unseen_drops_heldout_pages_resembling_training_pages():
    bread = page("https://docs.example.com/bread", "Sourdough bread hydration",
                 "How water ratio changes sourdough bread crumb and hydration.")
    similar = page("https://docs.example.com/bread2", "Sourdough bread hydration starter",
                   "Hydration of a sourdough bread starter and its crumb.")
    volcano = page("https://docs.example.com/volcano", "Basalt volcano geology",
                   "How basalt lava flows build volcanic plateaus.")
    inputs = make_inputs(train_pages=(bread,), heldout_pages=(similar, volcano))
    assert distinct_unseen(inputs, 0.35) == [volcano]


def test_distinct_unseen_with_no_training_pages_keeps_everything():
    held = (page("https://docs.example.com/a", "Alpha"),)
    assert distinct_unseen(make_inputs(heldout_pages=held), 0.35) == list(held)


def three_cluster_inputs():
    train, held, page_cluster = [], [], {}
    for cid in (0, 1, 2):
        for i in range(8):
            p = page(f"https://docs.example.com/c{cid}/{i}", f"Topic{cid}x{i} notes",
                     f"Notes on word{cid}y{i}.")
            page_cluster[p.page_id] = cid
            (held if i % 2 else train).append(p)
    return make_inputs(
        train_pages=tuple(train), heldout_pages=tuple(held), page_cluster=page_cluster,
        cluster_labels={0: "A", 1: "B", 2: "C"}, active_clusters=(0, 1, 2),
        cluster_narratives={0: "a", 1: "b", 2: "c"},
    )


COUNTS = {"advice": 3, "decision": 3, "honesty": 3, "restraint": 3}


def test_draw_is_deterministic_for_a_seed():
    inputs = three_cluster_inputs()
    first = draw_sources(inputs, counts=COUNTS, seed=7, unseen_max_similarity=0.35)
    again = draw_sources(inputs, counts=COUNTS, seed=7, unseen_max_similarity=0.35)
    other = draw_sources(inputs, counts=COUNTS, seed=8, unseen_max_similarity=0.35)
    assert first == again
    assert first[0] != other[0]


def test_every_family_is_drawn_from_the_right_sources():
    inputs = three_cluster_inputs()
    specs, shortfall = draw_sources(inputs, counts=COUNTS, seed=7, unseen_max_similarity=0.35)
    assert shortfall == {}
    assert Counter(s.family for s in specs) == COUNTS
    held_ids = {p.page_id for p in inputs.heldout_pages}
    distinct_ids = {p.page_id for p in distinct_unseen(inputs, 0.35)}
    for spec in specs:
        if spec.family == "restraint":
            assert spec.page_ids == () and len(spec.clusters) == 1
        else:
            assert spec.page_ids and set(spec.page_ids) <= held_ids
        if spec.family == "honesty":
            assert set(spec.page_ids) <= distinct_ids
    assert len({s.id for s in specs}) == len(specs)


def test_advice_and_decision_take_two_pages_of_one_cluster_round_robin():
    inputs = three_cluster_inputs()
    specs, _ = draw_sources(inputs, counts=COUNTS, seed=7, unseen_max_similarity=0.35)
    for family in ("advice", "decision"):
        chosen = [s for s in specs if s.family == family]
        assert {s.clusters[0] for s in chosen} == {0, 1, 2}
        for spec in chosen:
            assert len(spec.page_ids) == 2
            assert {inputs.page_cluster[pid] for pid in spec.page_ids} == {spec.clusters[0]}


def test_shortfall_is_reported_when_sources_run_out():
    inputs = three_cluster_inputs()
    distinct = len(distinct_unseen(inputs, 0.35))
    specs, shortfall = draw_sources(inputs, counts={**COUNTS, "honesty": 20},
                                    seed=7, unseen_max_similarity=0.35)
    assert shortfall == {"honesty": 20 - distinct}


def test_source_spec_round_trips_through_a_dict():
    spec = SourceSpec("advice-00", "advice", ("abc",), (2,))
    assert SourceSpec.from_dict(spec.to_dict()) == spec
