import json

from personalised_agents.curate.store import item_id
from personalised_agents.synthesize.candidates import (
    Candidate,
    identity_payload,
    make_candidate,
    read_candidates,
    write_candidates,
)

MESSAGES = [
    {"role": "user", "content": "what did I read about widgets?"},
    {"role": "assistant", "content": "Two pages on docs.example.com."},
]


def test_identity_matches_curation_spec_shape():
    payload = identity_payload("recall", MESSAGES, ["bb", "aa"])
    assert payload == {
        "type": "example",
        "example_type": "recall",
        "messages": MESSAGES,
        "grounding": ["aa", "bb"],
    }


def test_candidate_id_is_the_store_hash_and_order_independent():
    a = make_candidate("recall", MESSAGES, ["bb", "aa"], [])
    b = make_candidate("recall", MESSAGES, ["aa", "bb"], ["short-answer"])
    assert a.candidate_id == item_id(identity_payload("recall", MESSAGES, ["aa", "bb"]))
    assert a.candidate_id == b.candidate_id  # flags are not identity


def test_auto_accept_iff_unflagged():
    assert make_candidate("recall", MESSAGES, ["aa"], []).auto_accept
    assert not make_candidate("recall", MESSAGES, ["aa"], ["short-answer"]).auto_accept


def test_make_candidate_strips_extra_keys_before_hashing():
    dirty = [
        {"role": "user", "content": MESSAGES[0]["content"], "hidden": "smuggled"},
        {"role": "assistant", "content": MESSAGES[1]["content"], "logprobs": [1, 2]},
    ]
    dirty_candidate = make_candidate("recall", dirty, ["aa"], [])
    clean_candidate = make_candidate("recall", MESSAGES, ["aa"], [])
    for message in dirty_candidate.messages:
        assert set(message.keys()) == {"role", "content"}
    assert dirty_candidate.candidate_id == clean_candidate.candidate_id


def test_the_knows_you_types_are_the_example_types():
    from personalised_agents.synthesize.candidates import EXAMPLE_TYPES
    assert EXAMPLE_TYPES == ("advice", "decision", "honesty", "restraint", "generic")


def test_jsonl_roundtrip(tmp_path):
    candidates = [
        make_candidate("recall", MESSAGES, ["aa"], []),
        make_candidate("generic", MESSAGES, [], ["short-answer"]),
    ]
    path = tmp_path / "nested" / "sft_candidates.jsonl"
    assert write_candidates(candidates, path) == 2
    assert read_candidates(path) == candidates
    assert read_candidates(tmp_path / "absent.jsonl") == []


def test_situated_flag_is_not_part_of_identity():
    situated = make_candidate("recall", MESSAGES, ["aa"], [], situated=True)
    not_situated = make_candidate("recall", MESSAGES, ["aa"], [], situated=False)
    assert situated.candidate_id == not_situated.candidate_id
    assert situated.situated is True
    assert not_situated.situated is False


def test_situated_flag_roundtrips_through_jsonl(tmp_path):
    path = tmp_path / "cands.jsonl"
    candidates = [make_candidate("self", MESSAGES, ["aa"], [], situated=True)]
    write_candidates(candidates, path)
    [loaded] = read_candidates(path)
    assert loaded.situated is True
    assert loaded == candidates[0]


def test_missing_situated_key_reads_back_false(tmp_path):
    # Existing sft_candidates.jsonl files predate the `situated` field.
    candidate = make_candidate("recall", MESSAGES, ["aa"], [])
    payload = {
        "candidate_id": candidate.candidate_id,
        "example_type": candidate.example_type,
        "messages": list(candidate.messages),
        "grounding": list(candidate.grounding),
        "flags": list(candidate.flags),
        "auto_accept": candidate.auto_accept,
    }
    path = tmp_path / "old_candidates.jsonl"
    path.write_text(json.dumps(payload) + "\n", encoding="utf-8")
    [loaded] = read_candidates(path)
    assert loaded.situated is False
