import json

from personalised_agents.enrich.fetch import PageRecord, load_pages
from personalised_agents.enrich.summarise import (
    apply_summaries,
    build_summary_requests,
    summarise_pages,
)


def page(url="https://docs.example.com/a", status="ok", text="body", title="Title"):
    return PageRecord(
        url=url, title=title, domain="docs.example.com", text=text,
        status=status, fetched_at="2026-08-31T00:00:00+00:00",
        visit_count=1, total_dwell_seconds=60, score=60,
    )


class FakeBatchClient:
    def __init__(self, texts):
        self.texts = texts
        self.requests = None

    def run(self, requests):
        self.requests = requests
        return self.texts


def test_requests_only_for_ok_pages():
    ok = page()
    degraded = page(url="https://docs.example.com/b", status="degraded", text=None)
    requests = build_summary_requests([ok, degraded], model="claude-haiku-4-5", text_limit=100)
    assert len(requests) == 1
    assert requests[0]["custom_id"] == ok.page_id
    assert requests[0]["params"]["model"] == "claude-haiku-4-5"


def test_request_text_is_truncated_and_grounded():
    long_page = page(text="x" * 500)
    [request] = build_summary_requests([long_page], model="claude-haiku-4-5", text_limit=100)
    content = request["params"]["messages"][0]["content"]
    assert long_page.url in content
    assert "x" * 100 in content
    assert "x" * 101 not in content


def test_apply_summaries_uses_batch_text():
    p = page()
    [result] = apply_summaries([p], {p.page_id: "A crisp summary."})
    assert result.summary == "A crisp summary."


def test_degraded_pages_fall_back_to_title():
    p = page(status="degraded", text=None)
    [result] = apply_summaries([p], {})
    assert result.summary == "Title"


def test_missing_result_falls_back_to_title_then_url():
    untitled = page(title="")
    [result] = apply_summaries([untitled], {})
    assert result.summary == untitled.url


def test_summarise_pages_persists(tmp_path):
    p = page()
    client = FakeBatchClient({p.page_id: "Summary."})
    result = summarise_pages(
        [p], client, model="claude-haiku-4-5", text_limit=100, pages_dir=tmp_path
    )
    assert result[0].summary == "Summary."
    stored = json.loads((tmp_path / f"{p.page_id}.json").read_text())
    assert stored["summary"] == "Summary."
    assert load_pages(tmp_path)[0].summary == "Summary."
