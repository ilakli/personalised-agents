import pytest
import yaml

from personalised_agents.evaluate.evalset import (
    MAX_PROMPT_CHARS,
    FreezeError,
    build_generation_requests,
    build_manifest,
    parse_generated_prompt,
    parse_json_reply,
    read_draft,
    render_draft,
)
from personalised_agents.evaluate.sources import SourceSpec
from tests.eval_fakes import make_inputs, page

HELD = page("https://docs.example.com/held", "Composting basics", "Turning kitchen scraps into soil.")
TRAIN = page("https://docs.example.com/train", "Chain lube guide", "Which lube suits wet commutes.")
INPUTS = make_inputs(
    train_pages=(TRAIN,), heldout_pages=(HELD,),
    page_cluster={HELD.page_id: 0, TRAIN.page_id: 1},
    cluster_labels={0: "Gardening", 1: "Cycling"}, active_clusters=(0, 1),
    global_narrative="Settling into a first garden while commuting by bike.",
)


def spec(family, page_ids=(), clusters=(0,)):
    return SourceSpec(f"{family}-00", family, tuple(page_ids), tuple(clusters))


def content(request):
    return request["params"]["messages"][0]["content"]


def test_one_request_per_spec_with_its_id_and_model():
    specs = [spec("interest", [HELD.page_id]), spec("recall_seen", [TRAIN.page_id], (1,))]
    requests = build_generation_requests(specs, INPUTS, model="claude-sonnet-5")
    assert [r["custom_id"] for r in requests] == ["interest-00", "recall_seen-00"]
    assert all(r["params"]["model"] == "claude-sonnet-5" for r in requests)
    assert all(r["params"]["max_tokens"] == 1024 for r in requests)


def test_only_narrative_families_see_the_global_narrative():
    narrative = INPUTS.global_narrative
    for family, pages in (("interest", [HELD.page_id]), ("curation", [HELD.page_id]),
                          ("recall_seen", [TRAIN.page_id]), ("recall_unseen", [HELD.page_id])):
        assert narrative not in content(build_generation_requests([spec(family, pages)], INPUTS, model="m")[0])
    for family, pages, clusters in (("composition", [HELD.page_id, TRAIN.page_id], (0, 1)),
                                    ("why_do_i", [], (0,))):
        text = content(build_generation_requests([spec(family, pages, clusters)], INPUTS, model="m")[0])
        assert narrative in text


def test_prompts_carry_pages_labels_and_the_privacy_rule():
    text = content(build_generation_requests([spec("interest", [HELD.page_id])], INPUTS, model="m")[0])
    assert "Composting basics" in text and "Turning kitchen scraps" in text
    assert "Gardening" in text
    assert "names of people" in text
    assert '{"prompt":' in text


def test_composition_names_both_clusters():
    text = content(build_generation_requests(
        [spec("composition", [HELD.page_id, TRAIN.page_id], (0, 1))], INPUTS, model="m")[0])
    assert "Gardening" in text and "Cycling" in text


def test_why_do_i_forbids_the_training_self_questions():
    text = content(build_generation_requests([spec("why_do_i", [], (0,))], INPUTS, model="m")[0])
    assert "why do I keep reading about Gardening?" in text


@pytest.mark.parametrize("reply, expected", [
    ('{"prompt": "  What should I plant next?  "}', "What should I plant next?"),
    ('```json\n{"prompt": "Fenced?"}\n```', "Fenced?"),
])
def test_parse_generated_prompt_accepts_plain_and_fenced(reply, expected):
    assert parse_generated_prompt(reply) == expected


@pytest.mark.parametrize("reply", [
    "not json", '{"prompt": ""}', '{"question": "x"}', '["prompt"]',
    '{"prompt": "' + "x" * (MAX_PROMPT_CHARS + 1) + '"}',
])
def test_parse_generated_prompt_rejects_unusable_replies(reply):
    with pytest.raises(ValueError):
        parse_generated_prompt(reply)


def test_parse_json_reply_strips_fences():
    assert parse_json_reply('```\n{"a": 1}\n```') == {"a": 1}


def test_parse_json_reply_takes_the_object_that_ends_a_reasoned_reply():
    assert parse_json_reply('Some reasoning first.\n{"a": 1}') == {"a": 1}
    assert parse_json_reply('Reasoning {with braces}.\n```json\n{"a": {"b": 2}}\n```') == {"a": {"b": 2}}
    with pytest.raises(ValueError):
        parse_json_reply('Reasoning, then a cut-off {"a": 1')


def test_draft_round_trips_tricky_prompts_and_numeric_page_ids(tmp_path):
    odd = page("https://docs.example.com/odd", "Odd: title # with\nnewline", "S")
    inputs = make_inputs(heldout_pages=(HELD, odd), cluster_labels={0: "Gardening"})
    prompts = [
        "Colon: here, and a # that is not a comment",
        'Quotes "double" and \'single\', café — naïve',
        "Two lines\nof question",
    ]
    specs = [
        SourceSpec("interest-00", "interest", (HELD.page_id,), (0,)),
        SourceSpec("interest-01", "interest", ("0123456789012345", odd.page_id), (0,)),
        SourceSpec("why_do_i-00", "why_do_i", (), (0,)),
    ]
    path = tmp_path / "draft.yaml"
    path.write_text(render_draft(list(zip(specs, prompts)), inputs), encoding="utf-8")
    loaded = read_draft(path)
    assert [item["prompt"] for item in loaded] == prompts
    assert [item["id"] for item in loaded] == ["interest-00", "interest-01", "why_do_i-00"]
    assert loaded[1]["sources"] == [{"page": "0123456789012345"}, {"page": odd.page_id}]
    assert loaded[2]["sources"] == []
    text = path.read_text(encoding="utf-8")
    assert text.startswith("# personalised-agents eval set")
    assert "Composting basics" in text
    assert "# Odd: title # with newline" in text  # titles are flattened into one-line comments


def test_read_draft_of_an_empty_file_is_an_empty_list(tmp_path):
    path = tmp_path / "draft.yaml"
    path.write_text("# everything deleted\n", encoding="utf-8")
    assert read_draft(path) == []


def test_read_draft_rejects_broken_yaml_and_non_lists(tmp_path):
    path = tmp_path / "draft.yaml"
    path.write_text("- id: a\n  family: [unclosed\n", encoding="utf-8")
    with pytest.raises(FreezeError, match="not valid YAML"):
        read_draft(path)
    path.write_text("id: a\n", encoding="utf-8")
    with pytest.raises(FreezeError, match="must be a list"):
        read_draft(path)


def test_manifest_records_family_sources_and_cluster_labels():
    specs = [spec("composition", [HELD.page_id, TRAIN.page_id], (0, 1))]
    manifest = build_manifest(specs, INPUTS, seed=7, holdout_fraction=0.1)
    assert manifest["version"] == 1 and manifest["seed"] == 7
    assert manifest["holdout_fraction"] == 0.1
    assert manifest["items"]["composition-00"] == {
        "family": "composition",
        "page_ids": [HELD.page_id, TRAIN.page_id],
        "clusters": ["Gardening", "Cycling"],
    }
    assert yaml.safe_load(yaml.safe_dump(manifest)) == manifest
