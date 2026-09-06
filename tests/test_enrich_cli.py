import json
from datetime import datetime, timedelta, timezone

import pytest

import personalised_agents.enrich.cli as enrich_cli
from personalised_agents.cli import main
from personalised_agents.config import MissingSecretError
from personalised_agents.curate.store import Decision, append_decision, domain_item_id
from personalised_agents.extract.records import HistoryRecord, write_jsonl

NOW = datetime(2026, 8, 31, tzinfo=timezone.utc)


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
            return {r["custom_id"]: "Fake summary." for r in requests}

    monkeypatch.setattr(enrich_cli, "FETCH_FN", lambda url: f"text of {url}")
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


def test_vetoed_and_undecided_domains_are_not_fetched(workspace, capsys):
    main(args(workspace, "--filter"))
    keep(workspace, "docs.example.com")
    fetched = []

    def spy(url):
        fetched.append(url)
        return "text"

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
        return "text"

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
