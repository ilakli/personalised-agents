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


def test_self_is_a_known_example_type():
    from personalised_agents.synthesize.candidates import EXAMPLE_TYPES
    assert "self" in EXAMPLE_TYPES


def test_jsonl_roundtrip(tmp_path):
    candidates = [
        make_candidate("recall", MESSAGES, ["aa"], []),
        make_candidate("generic", MESSAGES, [], ["short-answer"]),
    ]
    path = tmp_path / "nested" / "sft_candidates.jsonl"
    assert write_candidates(candidates, path) == 2
    assert read_candidates(path) == candidates
    assert read_candidates(tmp_path / "absent.jsonl") == []
