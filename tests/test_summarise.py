import json

from personalised_agents.enrich.fetch import PageRecord, load_pages
from personalised_agents.enrich.summarise import (
    apply_summaries,
    build_summary_requests,
    summarise_pages,
)


def page(url="https://docs.example.com/a", status="ok", text="body", title="Title", **fields):
    return PageRecord(
        url=url, title=title, domain="docs.example.com", text=text,
        status=status, fetched_at="2026-08-31T00:00:00+00:00",
        visit_count=1, total_dwell_seconds=60, score=60, **fields,
    )


def reply(summary="A crisp summary.", usable=True):
    return json.dumps({"usable": usable, "summary": summary})


class FakeBatchClient:
    def __init__(self, texts):
        self.texts = texts
        self.requests = None

    def run(self, requests):
        self.requests = requests
        return self.texts


def content_of(request):
    return request["params"]["messages"][0]["content"]


def test_requests_only_for_readable_pages_without_a_summary():
    todo = page()
    degraded = page(url="https://docs.example.com/b", status="degraded", text=None)
    done = page(url="https://docs.example.com/c", summary="Already summarised.")
    requests = build_summary_requests([todo, degraded, done], model="claude-haiku-4-5", text_limit=100)
    assert [r["custom_id"] for r in requests] == [todo.page_id]
    assert requests[0]["params"]["model"] == "claude-haiku-4-5"


def test_request_text_is_truncated_and_grounded():
    long_page = page(text="x" * 500)
    [request] = build_summary_requests([long_page], model="claude-haiku-4-5", text_limit=100)
    content = content_of(request)
    assert long_page.url in content
    assert "x" * 100 in content
    assert "x" * 101 not in content
    assert '"usable"' in content


def test_a_page_read_from_metadata_alone_is_summarised_from_it():
    book = page(text=None, kind="book", metadata={"creator": ["Ada Gardener"], "genre": ["Gardening", "Soil"]})
    [request] = build_summary_requests([book], model="claude-haiku-4-5", text_limit=100)
    content = content_of(request)
    assert "Kind: book" in content
    assert "creator: Ada Gardener" in content
    assert "genre: Gardening, Soil" in content
    assert "could not be read" in content
    assert "still usable" in content  # a paywall in front of a described item is no reason to drop it


def test_apply_summaries_uses_the_reply():
    p = page()
    [result] = apply_summaries([p], {p.page_id: "```json\n" + reply() + "\n```"})
    assert (result.summary, result.status) == ("A crisp summary.", "ok")


def test_a_page_judged_unusable_becomes_title_only():
    p = page(metadata={"description": "We use cookies."})
    [result] = apply_summaries([p], {p.page_id: reply("", usable=False)})
    assert (result.status, result.depth, result.text, result.summary) == ("degraded", "title", None, "Title")
    assert result.note.startswith("unusable")


def test_a_page_without_a_valid_reply_is_asked_again_next_time():
    missing, broken, empty = (page(url=f"https://docs.example.com/{n}") for n in "abc")
    results = apply_summaries(
        [missing, broken, empty], {broken.page_id: "Sure! Here it is.", empty.page_id: reply("")}
    )
    assert [r.summary for r in results] == [None, None, None]
    assert build_summary_requests(results, model="m", text_limit=10)


def test_title_only_pages_fall_back_to_title_then_url():
    titled = page(status="degraded", text=None)
    untitled = page(url="https://docs.example.com/u", status="degraded", text=None, title="")
    assert [r.summary for r in apply_summaries([titled, untitled], {})] == ["Title", untitled.url]


def test_summarise_pages_persists(tmp_path):
    p = page()
    client = FakeBatchClient({p.page_id: reply("Summary.")})
    result = summarise_pages(
        [p], client, model="claude-haiku-4-5", text_limit=100, pages_dir=tmp_path
    )
    assert result[0].summary == "Summary."
    stored = json.loads((tmp_path / f"{p.page_id}.json").read_text())
    assert stored["summary"] == "Summary."
    assert load_pages(tmp_path)[0].summary == "Summary."
