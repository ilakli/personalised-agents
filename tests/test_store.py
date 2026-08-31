import json
import unicodedata
from pathlib import Path

import pytest

from personalised_agents.curate.store import (
    Decision,
    append_decision,
    canonical_json,
    domain_item_id,
    item_id,
    load_effective_decisions,
)

VECTORS = Path(__file__).parent / "fixtures" / "decision_vectors.json"


def decision(item: str, verdict: str, ts: str = "2026-08-31T00:00:00+00:00") -> Decision:
    return Decision(item_id=item, mode="domains", verdict=verdict, ts=ts)


def test_canonical_json_sorts_keys_and_uses_tight_separators():
    assert canonical_json({"b": 1, "a": [2, {"d": "x", "c": "y"}]}) == (
        '{"a":[2,{"c":"y","d":"x"}],"b":1}'
    )


def test_canonical_json_nfc_normalizes_strings():
    composed = "café"  # é as one codepoint (U+00E9)
    decomposed = unicodedata.normalize("NFD", composed)  # e + combining accent (U+0301)
    assert composed != decomposed  # sanity: the two forms are genuinely distinct
    assert canonical_json({"k": composed}) == canonical_json({"k": decomposed})


def test_item_id_nfc_normalizes_domain_names():
    composed = "café.example.org"
    decomposed = unicodedata.normalize("NFD", composed)
    assert composed != decomposed
    assert item_id({"type": "domain", "domain": composed}) == item_id(
        {"type": "domain", "domain": decomposed}
    )


def test_canonical_json_rejects_floats():
    with pytest.raises(ValueError):
        canonical_json({"score": 0.5})


def test_item_id_is_sha256_hex_and_deterministic():
    a = item_id({"type": "domain", "domain": "docs.example.com"})
    b = item_id({"domain": "docs.example.com", "type": "domain"})
    assert a == b
    assert len(a) == 64 and int(a, 16) >= 0


def test_domain_item_id_lowercases():
    assert domain_item_id("Docs.Example.COM") == domain_item_id("docs.example.com")


def test_append_and_load_last_wins(tmp_path):
    path = tmp_path / "decisions.jsonl"
    append_decision(path, decision("aa", "keep"))
    append_decision(path, decision("bb", "keep"))
    append_decision(path, decision("aa", "veto", ts="2026-08-31T01:00:00+00:00"))
    effective = load_effective_decisions(path)
    assert effective["aa"].verdict == "veto"
    assert effective["bb"].verdict == "keep"


def test_undecided_clears_a_prior_verdict(tmp_path):
    path = tmp_path / "decisions.jsonl"
    append_decision(path, decision("aa", "keep"))
    append_decision(path, decision("aa", "undecided"))
    assert "aa" not in load_effective_decisions(path)


def test_missing_file_is_empty(tmp_path):
    assert load_effective_decisions(tmp_path / "absent.jsonl") == {}


def test_golden_vectors_lock_the_hashing():
    vectors = json.loads(VECTORS.read_text())
    assert len(vectors["items"]) >= 4
    for entry in vectors["items"]:
        assert item_id(entry["payload"]) == entry["item_id"]


def test_golden_fold_vectors_lock_log_folding(tmp_path):
    vectors = json.loads(VECTORS.read_text())
    for case in vectors["fold"]:
        path = tmp_path / f"{case['name']}.jsonl"
        with path.open("w", encoding="utf-8") as handle:
            for raw in case["lines"]:
                handle.write(json.dumps(raw) + "\n")
        effective = load_effective_decisions(path)
        actual = {item: decision.verdict for item, decision in effective.items()}
        assert actual == case["effective"], case["name"]


def test_fixture_carries_a_genuinely_decomposed_domain():
    import unicodedata

    vectors = json.loads(VECTORS.read_text(encoding="utf-8"))
    composed = "café.example.org"
    decomposed = unicodedata.normalize("NFD", composed)
    assert composed != decomposed  # sanity: 16 vs 17 code points
    entries = [
        e for e in vectors["items"]
        if e["payload"].get("domain") == decomposed
        and e["payload"]["domain"] != composed
    ]
    assert len(entries) == 1, "fixture must hold one genuinely NFD domain payload"
    # NFC normalization makes it hash identically to the composed spelling.
    assert entries[0]["item_id"] == item_id({"type": "domain", "domain": composed})
