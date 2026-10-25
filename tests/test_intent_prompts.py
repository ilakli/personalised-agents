import json

import pytest

from personalised_agents.enrich.intent_prompts import (
    build_cluster_requests,
    build_global_request,
    parse_intent_reply,
)

BUNDLE = {
    "kind": "cluster", "cluster_id": 4, "label": "Guides",
    "pages": [{"title": "Guide 7", "summary": "About the guide."}],
    "trails": [["Guide 7", "Other"]],
    "visit_count": 231, "visit_share_permille": 84,
    "dwell_total_seconds": 41000, "dwell_median_seconds": 90, "dwell_max_seconds": 1800,
    "first_seen": "2026-03-02", "last_seen": "2026-08-30", "trend": "rising",
}


def test_cluster_requests_are_contracted():
    [request] = build_cluster_requests([BUNDLE], model="claude-sonnet-5")
    assert request["custom_id"] == "intent-cluster-4"
    assert request["params"]["model"] == "claude-sonnet-5"
    assert request["params"]["max_tokens"] == 1024
    content = request["params"]["messages"][0]["content"]
    assert "ONLY a JSON object" in content
    assert '"evidence_tags"' in content
    assert "exploring, evaluating, deciding, maintaining, dormant" in content
    assert "Guide 7" in content and '"visit_count": 231' in content
    assert "Never write prices" in content


def test_global_request_lists_the_notes():
    request = build_global_request(["First note [a].", "Second note [b]."], model="claude-sonnet-5")
    assert request["custom_id"] == "intent-global"
    content = request["params"]["messages"][0]["content"]
    assert "1. First note [a]." in content and "2. Second note [b]." in content
    assert "3 to 5 sentences" in content
    assert "ONLY a JSON object" in content


def test_parse_reply_accepts_clean_and_fenced_json():
    payload = {"active": True, "since": "2026-03", "stage": "evaluating", "narrative": "N [t].", "evidence_tags": ["t"]}
    assert parse_intent_reply(json.dumps(payload)) == payload
    assert parse_intent_reply("```json\n" + json.dumps(payload) + "\n```") == payload


def test_parse_reply_shortens_a_full_date_since_to_its_month():
    # A real global-card reply: the right month, written as a full date.
    payload = {"active": True, "since": "2025-04-26", "stage": "maintaining", "narrative": "N [t].", "evidence_tags": ["t"]}
    assert parse_intent_reply(json.dumps(payload))["since"] == "2025-04"
    payload["since"] = "March 2026"  # anything else is left for the validator to reject
    assert parse_intent_reply(json.dumps(payload))["since"] == "March 2026"


@pytest.mark.parametrize("junk", ["nope", "[]", '{"narrative": "x"}', '{"active": true, "since": "s", "stage": "s", "narrative": "n"}'])
def test_parse_reply_rejects_junk(junk):
    with pytest.raises(ValueError):
        parse_intent_reply(junk)


def test_reply_shape_keeps_double_quotes_out_of_the_strings():
    # A quoted title inside the narrative ("Men's Boots") ended the JSON
    # string early on the first real run.
    from personalised_agents.enrich.intent_prompts import REPLY_SHAPE

    assert "never use double quotes" in REPLY_SHAPE
