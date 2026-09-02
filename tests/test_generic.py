import json

from personalised_agents.synthesize.generic import load_generic_examples

DOLLY = "\n".join(
    json.dumps(
        {"instruction": f"Question {i}?", "context": "ctx" if i % 2 else "", "response": f"Answer {i}."}
    )
    for i in range(20)
)


def test_downloads_once_then_uses_cache(tmp_path):
    calls = []

    def fetch(url):
        calls.append(url)
        return DOLLY

    cache = tmp_path / "cache" / "dolly.jsonl"
    first = load_generic_examples(
        url="https://data.example.org/d.jsonl", cache_path=cache, count=5, seed=7, fetch_fn=fetch
    )
    second = load_generic_examples(
        url="https://data.example.org/d.jsonl", cache_path=cache, count=5, seed=7, fetch_fn=fetch
    )
    assert calls == ["https://data.example.org/d.jsonl"]  # second run hit the cache
    assert first == second  # deterministic sample


def test_examples_are_chat_shaped(tmp_path):
    examples = load_generic_examples(
        url="u", cache_path=tmp_path / "d.jsonl", count=3, seed=7, fetch_fn=lambda u: DOLLY
    )
    assert len(examples) == 3
    for messages in examples:
        assert messages[0]["role"] == "user" and messages[1]["role"] == "assistant"
        assert messages[0]["content"] and messages[1]["content"]


def test_context_is_appended_to_the_user_turn(tmp_path):
    examples = load_generic_examples(
        url="u", cache_path=tmp_path / "d.jsonl", count=20, seed=7, fetch_fn=lambda u: DOLLY
    )
    with_ctx = [m for m in examples if "ctx" in m[0]["content"]]
    assert with_ctx and all("\n\nctx" in m[0]["content"] for m in with_ctx)


def test_count_capped_and_bad_rows_skipped(tmp_path):
    rows = DOLLY + "\n" + json.dumps({"instruction": "", "context": "", "response": "x"})
    examples = load_generic_examples(
        url="u", cache_path=tmp_path / "d.jsonl", count=999, seed=7, fetch_fn=lambda u: rows
    )
    assert len(examples) == 20
