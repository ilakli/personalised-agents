import json

import pytest

from personalised_agents.config import SynthesizeConfig
from personalised_agents.enrich.fetch import PageRecord
from personalised_agents.synthesize.inputs import CorpusBundle
from personalised_agents.synthesize.prompts import build_requests, mix_counts, parse_example


def page(i):
    return PageRecord(
        url=f"https://docs.example.com/{i}", title=f"Guide {i}", domain="docs.example.com",
        text="body " * 200, status="ok", fetched_at="2026-09-01T00:00:00+00:00",
        visit_count=1, total_dwell_seconds=60, score=100 - i, summary=f"About guide {i}.",
    )


BUNDLE = CorpusBundle(
    pages=tuple(page(i) for i in range(10)),
    holdout_ids=(),
    profile="# Browsing profile\n\n## Interests\n- **Guides** — 10 pages\n",
    trails=({"session_id": "s", "pages": [{"url": "https://docs.example.com/0", "title": "Guide 0", "visited_at": "t"}]},),
)


def test_mix_counts_follow_config():
    counts = mix_counts(100, SynthesizeConfig())
    assert counts == {"interest": 40, "recall": 25, "curation": 20, "absorption": 15}


def test_requests_are_deterministic_and_mapped():
    counts = {"interest": 2, "recall": 2, "curation": 1, "absorption": 1}
    r1, g1 = build_requests(BUNDLE, counts, model="claude-sonnet-5", page_char_limit=500, seed=7)
    r2, g2 = build_requests(BUNDLE, counts, model="claude-sonnet-5", page_char_limit=500, seed=7)
    assert [r["custom_id"] for r in r1] == [r["custom_id"] for r in r2]
    assert g1 == g2
    assert len(r1) == 6
    assert all(g1[r["custom_id"]] for r in r1)  # every request grounded


def test_prompts_carry_grounding_content_and_json_instruction():
    counts = {"interest": 0, "recall": 1, "curation": 0, "absorption": 0}
    [request], grounding = build_requests(BUNDLE, counts, model="claude-sonnet-5", page_char_limit=500, seed=7)
    content = request["params"]["messages"][0]["content"]
    assert "ONLY a JSON object" in content
    gid = grounding[request["custom_id"]][0]
    grounded_page = next(p for p in BUNDLE.pages if p.page_id == gid)
    assert grounded_page.title in content
    assert request["params"]["model"] == "claude-sonnet-5"


def test_absorption_truncates_page_text():
    counts = {"interest": 0, "recall": 0, "curation": 0, "absorption": 1}
    [request], _ = build_requests(BUNDLE, counts, model="claude-sonnet-5", page_char_limit=50, seed=7)
    content = request["params"]["messages"][0]["content"]
    assert "body " * 40 not in content


def test_parse_example_accepts_clean_and_fenced_json():
    payload = {"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]}
    assert parse_example(json.dumps(payload)) == payload["messages"]
    fenced = "```json\n" + json.dumps(payload) + "\n```"
    assert parse_example(fenced) == payload["messages"]


def test_parse_example_rejects_junk():
    for junk in ("not json", '{"nope": 1}', '{"messages": "x"}'):
        with pytest.raises(ValueError):
            parse_example(junk)
