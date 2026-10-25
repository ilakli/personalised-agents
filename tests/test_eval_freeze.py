import json
from dataclasses import replace

import pytest

from personalised_agents.evaluate.evalset import (
    EvalsetError,
    FreezeError,
    build_manifest,
    evalset_hash,
    freeze_draft,
    load_evalset,
    read_draft,
    write_evalset,
)
from personalised_agents.evaluate.sources import FAMILIES, SourceSpec
from tests.eval_fakes import make_inputs, page

HELD = [page(f"https://docs.example.com/h{i}", f"Held topic{i} alpha{i}", f"About thing{i}.")
        for i in range(4)]
TRAIN = [page(f"https://docs.example.com/t{i}", f"Train subject{i} beta{i}", f"About other{i}.")
         for i in range(2)]
INPUTS = make_inputs(
    train_pages=tuple(TRAIN), heldout_pages=tuple(HELD),
    page_cluster={p.page_id: 0 for p in HELD + TRAIN},
    cluster_labels={0: "Gardening"}, active_clusters=(0,),
    global_narrative="A frozen narrative.",
)
SPECS = [
    SourceSpec("advice-00", "advice", (HELD[0].page_id,), (0,)),
    SourceSpec("decision-00", "decision", (HELD[1].page_id, HELD[3].page_id), (0,)),
    SourceSpec("honesty-00", "honesty", (HELD[2].page_id,), (0,)),
    SourceSpec("restraint-00", "restraint", (), (0,)),
]
MANIFEST = build_manifest(SPECS, INPUTS, seed=7, holdout_fraction=0.1)


def draft():
    return [
        {"id": s.id, "family": s.family, "prompt": f"Question for {s.id}?",
         "sources": [{"page": pid} for pid in s.page_ids]}
        for s in SPECS
    ]


def freeze(items, inputs=INPUTS, min_per_family=1):
    return freeze_draft(
        items, MANIFEST, inputs, min_per_family=min_per_family,
        unseen_max_similarity=0.35, holdout_fraction=0.1, frozen_at="2026-10-23T10:00:00Z",
    )


def problems(items, **kwargs):
    with pytest.raises(FreezeError) as caught:
        freeze(items, **kwargs)
    return "\n".join(caught.value.problems)


def test_a_clean_draft_freezes_with_snapshots():
    payload = freeze(draft())
    assert payload["version"] == 1
    assert payload["global_narrative"] == "A frozen narrative."
    assert payload["holdout_fraction"] == 0.1
    assert [i["id"] for i in payload["items"]] == [s.id for s in SPECS]
    first = payload["items"][0]
    assert first["sources"] == [{"page_id": HELD[0].page_id, "title": HELD[0].title,
                                 "summary": HELD[0].summary}]
    assert first["clusters"] == ["Gardening"]
    assert payload["sha256"] == evalset_hash(payload)


def test_deleting_items_and_editing_prompts_is_allowed():
    items = draft()
    items[0]["prompt"] = "  A reworded question?  "
    del items[1]
    payload = freeze(items, min_per_family=0)
    assert payload["items"][0]["prompt"] == "A reworded question?"
    assert "decision-00" not in [i["id"] for i in payload["items"]]


@pytest.mark.parametrize("mutate, message", [
    (lambda items: items[0].update(sources=[{"page": HELD[1].page_id}]), "sources were changed"),
    (lambda items: items[0].update(family="decision"), "family was changed"),
    (lambda items: items[0].update(id="advice-99"), "not in the draft manifest"),
    (lambda items: items.append(dict(items[0])), "appears twice"),
    (lambda items: items[0].update(prompt="   "), "prompt is empty"),
    (lambda items: items[0].update(prompt="x" * 2001), "longer than 2000"),
    (lambda items: items[0].update(prompt=42), "prompt must be text"),
    (lambda items: items[0].pop("prompt"), "missing prompt"),
    (lambda items: items.append("just a string"), "not a mapping"),
])
def test_edits_that_freeze_refuses(mutate, message):
    items = draft()
    mutate(items)
    assert message in problems(items)


def test_sources_on_the_wrong_side_of_the_split_are_refused():
    moved = replace(INPUTS, train_pages=(HELD[0], TRAIN[1]), heldout_pages=(TRAIN[0],) + tuple(HELD[1:]))
    text = problems(draft(), inputs=moved)
    assert "advice-00: a source is no longer held out" in text


def test_honesty_that_now_resembles_training_is_refused():
    twin = page("https://docs.example.com/twin", HELD[2].title, HELD[2].summary)
    similar = replace(INPUTS, train_pages=INPUTS.train_pages + (twin,))
    assert "honesty-00: its source now resembles a training page" in problems(draft(), inputs=similar)


def test_family_below_minimum_is_refused_and_all_problems_reported_together():
    items = [i for i in draft() if i["family"] != "decision"]
    items[0]["prompt"] = ""
    text = problems(items, min_per_family=1)
    assert "decision has 0 item(s); at least 1 needed" in text
    assert "advice-00: prompt is empty" in text


def test_empty_draft_reports_every_family_short():
    text = problems([], min_per_family=1)
    for family in FAMILIES:
        assert f"{family} has 0 item(s)" in text


def test_broken_yaml_is_a_freeze_problem(tmp_path):
    path = tmp_path / "draft.yaml"
    path.write_text("- id: interest-00\n   family: [\n", encoding="utf-8")
    with pytest.raises(FreezeError, match="not valid YAML"):
        read_draft(path)


def test_no_global_narrative_is_refused():
    assert "no reviewed global narrative" in problems(draft(), inputs=replace(INPUTS, global_narrative=None))


def test_hash_ignores_frozen_at_and_changes_with_any_item():
    a = freeze(draft())
    b = freeze_draft(draft(), MANIFEST, INPUTS, min_per_family=1, unseen_max_similarity=0.35,
                     holdout_fraction=0.1, frozen_at="2027-01-01T00:00:00Z")
    assert a["sha256"] == b["sha256"]
    items = draft()
    items[0]["prompt"] = "Different?"
    assert freeze(items)["sha256"] != a["sha256"]


def test_write_and_load_round_trip(tmp_path):
    path = tmp_path / "eval" / "evalset.json"
    payload = freeze(draft())
    write_evalset(payload, path)
    loaded = load_evalset(path)
    assert loaded.sha256 == payload["sha256"]
    assert loaded.holdout_fraction == 0.1
    assert loaded.global_narrative == "A frozen narrative."
    assert [i.id for i in loaded.items] == [s.id for s in SPECS]
    assert loaded.items[0].sources[0]["title"] == HELD[0].title
    assert loaded.items[1].clusters == ("Gardening",)


def test_an_evalset_edited_after_freezing_is_refused(tmp_path):
    path = tmp_path / "evalset.json"
    payload = freeze(draft())
    write_evalset(payload, path)
    raw = json.loads(path.read_text())
    raw["items"][0]["prompt"] = "Tampered?"
    path.write_text(json.dumps(raw))
    with pytest.raises(EvalsetError, match="edited after freezing"):
        load_evalset(path)


def test_missing_evalset_raises_file_not_found(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_evalset(tmp_path / "evalset.json")


@pytest.mark.parametrize("value", [5, True, "abc"])
def test_sources_of_the_wrong_type_are_a_problem_not_a_crash(value):
    items = draft()
    items[0]["sources"] = value
    assert "advice-00: sources were changed" in problems(items)


def test_an_evalset_that_is_not_json_is_refused(tmp_path):
    path = tmp_path / "evalset.json"
    path.write_text("{not json")
    with pytest.raises(EvalsetError, match="not valid JSON"):
        load_evalset(path)


def test_a_restraint_item_with_pages_is_refused():
    specs = SPECS[:3] + [SourceSpec("restraint-00", "restraint", (HELD[0].page_id,), (0,))]
    manifest = build_manifest(specs, INPUTS, seed=7, holdout_fraction=0.1)
    items = [{"id": s.id, "family": s.family, "prompt": f"Q {s.id}?",
              "sources": [{"page": pid} for pid in s.page_ids]} for s in specs]
    with pytest.raises(FreezeError) as caught:
        freeze_draft(items, manifest, INPUTS, min_per_family=1, unseen_max_similarity=0.35,
                     holdout_fraction=0.1, frozen_at="t")
    assert "restraint-00: a restraint question takes no source pages" in caught.value.problems
