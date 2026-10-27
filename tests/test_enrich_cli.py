import json
from datetime import datetime, timedelta, timezone

import pytest

import personalised_agents.enrich.cli as enrich_cli
from personalised_agents.cli import main
from personalised_agents.config import MissingSecretError
from personalised_agents.curate.store import Decision, append_decision, domain_item_id
from personalised_agents.enrich.fetch import Download
from personalised_agents.extract.records import HistoryRecord, write_jsonl

NOW = datetime(2026, 8, 31, tzinfo=timezone.utc)

PAGE_HTML = (
    "<html><head><title>Title</title></head><body><article>"
    + "".join(f"<p>Part {i}. A readable paragraph about setting up the docs, long enough to count.</p>"
              for i in range(4))
    + "</article></body></html>"
)
SUMMARY = json.dumps({"usable": True, "summary": "Fake summary."})


def serve(url):
    return Download(html=PAGE_HTML, url=url)


def history_record(url, session="chrome-0001", minutes=0):
    return HistoryRecord(
        url=url, title="Title", browser="chrome",
        visit_times=(NOW - timedelta(days=1) + timedelta(minutes=minutes),),
        session_ids=(session,),
        dwell_seconds=(120,),
    )


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    history = tmp_path / "history.jsonl"
    write_jsonl(
        [
            history_record("https://docs.example.com/a"),
            history_record("https://docs.example.com/b", minutes=5),
            history_record("https://example.org/c", session="chrome-0002", minutes=90),
            history_record("https://bank.example.net/x", session="chrome-0003", minutes=200),
        ],
        history,
    )

    class FakeBatch:
        def run(self, requests):
            return {r["custom_id"]: SUMMARY for r in requests}

    monkeypatch.setattr(enrich_cli, "FETCH_FN", serve)
    monkeypatch.setattr(enrich_cli, "make_batch_client", lambda config: FakeBatch())
    return {
        "history": history,
        "review": tmp_path / "review",
        "corpus": tmp_path / "corpus",
        "decisions": tmp_path / "decisions.jsonl",
    }


def args(ws, phase):
    return [
        "enrich", phase,
        "--history", str(ws["history"]),
        "--decisions", str(ws["decisions"]),
        "--review-dir", str(ws["review"]),
        "--corpus-dir", str(ws["corpus"]),
    ]


def keep(ws, domain):
    append_decision(
        ws["decisions"],
        Decision(
            item_id=domain_item_id(domain), mode="domains", verdict="keep",
            ts="2026-08-31T00:00:00+00:00",
        ),
    )


def test_filter_writes_candidates_and_applies_privacy_filter(workspace, capsys):
    code = main(args(workspace, "--filter"))
    assert code == 0
    payload = json.loads((workspace["review"] / "candidate_domains.json").read_text())
    domains = [d["domain"] for d in payload["domains"]]
    assert "docs.example.com" in domains
    assert "bank.example.net" not in domains  # privacy filter ran first


def test_confirmed_without_candidates_errors(workspace, capsys):
    assert main(args(workspace, "--confirmed")) == 1
    assert "--filter" in capsys.readouterr().err


def test_confirmed_without_any_keep_errors(workspace, capsys):
    main(args(workspace, "--filter"))
    assert main(args(workspace, "--confirmed")) == 1
    assert "explicit" in capsys.readouterr().err.lower()


def test_confirmed_builds_the_corpus(workspace, capsys):
    main(args(workspace, "--filter"))
    keep(workspace, "docs.example.com")
    code = main(args(workspace, "--confirmed"))
    assert code == 0

    pages = list((workspace["corpus"] / "pages").glob("*.json"))
    assert len(pages) == 2  # only the kept domain's urls
    stored = json.loads(pages[0].read_text())
    assert stored["summary"] == "Fake summary."

    profile = (workspace["corpus"] / "profile.md").read_text()
    assert "# Browsing profile" in profile

    trails = (workspace["corpus"] / "trails.jsonl").read_text().splitlines()
    assert len(trails) == 1  # the two-page docs session; example.org session excluded
    assert "Read 2 pages: 2 with text, 0 from metadata alone, 0 title only." in capsys.readouterr().out


def test_a_second_run_reads_only_pages_it_could_not_read(workspace, monkeypatch, capsys):
    main(args(workspace, "--filter"))
    keep(workspace, "docs.example.com")

    def first(url):
        if url.endswith("/b"):
            raise OSError("timed out")
        return serve(url)

    monkeypatch.setattr(enrich_cli, "FETCH_FN", first)
    assert main(args(workspace, "--confirmed")) == 0
    assert "Title only, why: download failed 1" in capsys.readouterr().out

    fetched = []
    monkeypatch.setattr(enrich_cli, "FETCH_FN", lambda url: fetched.append(url) or serve(url))
    assert main(args(workspace, "--confirmed")) == 0
    assert fetched == ["https://docs.example.com/b"]
    assert "2 with text" in capsys.readouterr().out


def test_vetoed_and_undecided_domains_are_not_fetched(workspace, capsys):
    main(args(workspace, "--filter"))
    keep(workspace, "docs.example.com")
    fetched = []

    def spy(url):
        fetched.append(url)
        return serve(url)

    import personalised_agents.enrich.cli as cli_module

    cli_module.FETCH_FN = spy
    main(args(workspace, "--confirmed"))
    assert all("docs.example.com" in url for url in fetched)


def test_confirmed_checks_api_key_before_fetching(workspace, capsys, monkeypatch):
    main(args(workspace, "--filter"))
    keep(workspace, "docs.example.com")

    fetched = []

    def spy(url):
        fetched.append(url)
        return serve(url)

    monkeypatch.setattr(enrich_cli, "FETCH_FN", spy)

    def raise_missing_secret(config):
        raise MissingSecretError("ANTHROPIC_API_KEY is not set")

    monkeypatch.setattr(enrich_cli, "make_batch_client", raise_missing_secret)

    code = main(args(workspace, "--confirmed"))
    assert code == 1
    assert "ANTHROPIC_API_KEY" in capsys.readouterr().err
    assert fetched == []


def test_no_bypass_flag_exists():
    from personalised_agents.cli import build_parser

    with pytest.raises(SystemExit):
        build_parser().parse_args(["enrich", "--confirmed", "--skip-review"])


def test_confirmed_writes_clusters_json(workspace):
    main(args(workspace, "--filter"))
    keep(workspace, "docs.example.com")
    assert main(args(workspace, "--confirmed")) == 0
    payload = json.loads((workspace["corpus"] / "clusters.json").read_text())
    assert payload["clusters"]
    stored_ids = {pid for c in payload["clusters"] for pid in c["page_ids"]}
    page_files = {p.stem for p in (workspace["corpus"] / "pages").glob("*.json")}
    assert stored_ids == page_files


def test_recluster_rebuilds_profile_without_fetching(workspace, monkeypatch, capsys):
    main(args(workspace, "--filter"))
    keep(workspace, "docs.example.com")
    assert main(args(workspace, "--confirmed")) == 0
    (workspace["corpus"] / "clusters.json").unlink()

    def boom(url):
        raise AssertionError("recluster must not fetch")

    monkeypatch.setattr(enrich_cli, "FETCH_FN", boom)
    assert main(args(workspace, "--recluster")) == 0
    assert (workspace["corpus"] / "clusters.json").exists()
    assert "# Browsing profile" in (workspace["corpus"] / "profile.md").read_text()
    assert "clusters.json" in capsys.readouterr().out


def test_recluster_without_corpus_errors(workspace, capsys):
    main(args(workspace, "--filter"))
    keep(workspace, "docs.example.com")
    assert main(args(workspace, "--recluster")) == 1
    assert "--confirmed" in capsys.readouterr().err


CLUSTER_REPLY = json.dumps({
    "active": True, "since": "2026-08", "stage": "exploring",
    "narrative": "You keep returning to these guides [repeat visits]. Sessions are short [short dwell]. The interest is recent [first seen 2026-08].",
    "evidence_tags": ["repeat visits", "short dwell", "first seen 2026-08"],
})
GLOBAL_REPLY = json.dumps({
    "active": True, "since": "2026-08", "stage": "exploring",
    "narrative": "Right now you are exploring guides [repeat visits]. It is new [first seen 2026-08]. Sessions stay short [short dwell].",
    "evidence_tags": ["repeat visits", "first seen 2026-08", "short dwell"],
})


class IntentFakeBatch:
    def __init__(self):
        self.calls: list[list[str]] = []

    def run(self, requests):
        self.calls.append([r["custom_id"] for r in requests])
        out = {}
        for r in requests:
            out[r["custom_id"]] = GLOBAL_REPLY if r["custom_id"] == "intent-global" else CLUSTER_REPLY
        return out


@pytest.fixture
def intent_world(workspace, monkeypatch):
    fake = IntentFakeBatch()
    main(args(workspace, "--filter"))
    keep(workspace, "docs.example.com")
    assert main(args(workspace, "--confirmed")) == 0
    monkeypatch.setattr(enrich_cli, "make_batch_client", lambda config: fake)
    return workspace, fake


def read_intent_file(ws):
    from personalised_agents.enrich.intent import read_intent
    return read_intent(ws["corpus"] / "intent.jsonl")


def test_intent_without_clusters_errors(intent_world, capsys):
    ws, _ = intent_world
    (ws["corpus"] / "clusters.json").unlink()
    assert main(args(ws, "--intent")) == 1
    assert "--recluster" in capsys.readouterr().err


def test_first_intent_run_writes_cluster_records_only(intent_world, capsys):
    ws, fake = intent_world
    assert main(args(ws, "--intent")) == 0
    records = read_intent_file(ws)
    assert records and all(r.kind == "cluster" for r in records)
    assert all(len(r.intent_id) == 64 for r in records)
    assert "intent-global" not in {cid for call in fake.calls for cid in call}
    out = capsys.readouterr().out
    assert "intent tab" in out and "awaiting review" in out


def test_second_run_after_review_adds_global_and_reuses_cluster_records(intent_world):
    ws, fake = intent_world
    main(args(ws, "--intent"))
    first = read_intent_file(ws)
    for record in first:
        append_decision(ws["decisions"], Decision(
            item_id=record.intent_id, mode="intent", verdict="keep", ts="2026-08-31T00:00:00+00:00",
        ))
    assert main(args(ws, "--intent")) == 0
    second = read_intent_file(ws)
    assert [r.intent_id for r in second if r.kind == "cluster"] == [r.intent_id for r in first]
    assert [r.kind for r in second][-1] == "global"
    assert fake.calls[-1] == ["intent-global"]
    # Third run: nothing to generate.
    calls_before = len(fake.calls)
    assert main(args(ws, "--intent")) == 0
    assert len(fake.calls) == calls_before


def test_rejected_cluster_is_excluded_from_global_and_invalid_reply_is_logged(intent_world, monkeypatch):
    ws, fake = intent_world
    main(args(ws, "--intent"))
    first = read_intent_file(ws)
    for record in first:
        append_decision(ws["decisions"], Decision(
            item_id=record.intent_id, mode="intent", verdict="reject", ts="2026-08-31T00:00:00+00:00",
        ))
    assert main(args(ws, "--intent")) == 0
    assert all(r.kind == "cluster" for r in read_intent_file(ws))  # no global: nothing effective

    # Fresh state: make the reply invalid and check the rejects log.
    (ws["corpus"] / "intent.jsonl").unlink()

    class BadBatch:
        def run(self, requests):
            return {
                r["custom_id"]: '{"active": true, "since": "2026-08", "stage": "nope", "narrative": "x", "evidence_tags": ["t"]}'
                for r in requests
            }

    monkeypatch.setattr(enrich_cli, "make_batch_client", lambda config: BadBatch())
    assert main(args(ws, "--intent")) == 0
    assert read_intent_file(ws) == []
    rejects = (ws["corpus"] / "intent_rejects.jsonl").read_text().splitlines()
    assert rejects and "bad-stage" in rejects[0]
