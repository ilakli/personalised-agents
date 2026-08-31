import json
from datetime import datetime, timezone

from personalised_agents.curate.store import Decision, domain_item_id
from personalised_agents.enrich.gate import (
    GateResult,
    read_candidates,
    resolve_gate,
    write_candidates,
)
from personalised_agents.enrich.scoring import DomainStat

NOW = datetime(2026, 8, 31, tzinfo=timezone.utc)


def decision(domain: str, verdict: str) -> Decision:
    return Decision(
        item_id=domain_item_id(domain),
        mode="domains",
        verdict=verdict,
        ts="2026-08-31T00:00:00+00:00",
    )


def test_candidates_roundtrip(tmp_path):
    path = tmp_path / "review" / "candidate_domains.json"
    stats = [
        DomainStat("docs.example.com", 10, 3),
        DomainStat("example.org", 2, 1),
    ]
    assert write_candidates(stats, path, NOW) == 2
    payload = json.loads(path.read_text())
    assert payload["generated_at"] == NOW.isoformat()
    assert payload["domains"][0] == {
        "domain": "docs.example.com",
        "visit_count": 10,
        "url_count": 3,
    }
    assert read_candidates(path) == ["docs.example.com", "example.org"]


def test_explicit_keep_is_required():
    decisions = {
        domain_item_id("docs.example.com"): decision("docs.example.com", "keep"),
        domain_item_id("bad.example.org"): decision("bad.example.org", "veto"),
    }
    result = resolve_gate(
        ["docs.example.com", "bad.example.org", "silent.example.net"], decisions
    )
    assert result == GateResult(
        kept=("docs.example.com",),
        vetoed=("bad.example.org",),
        undecided=("silent.example.net",),
    )


def test_wrong_mode_decisions_do_not_count():
    decisions = {
        domain_item_id("docs.example.com"): Decision(
            item_id=domain_item_id("docs.example.com"),
            mode="pages",
            verdict="keep",
            ts="2026-08-31T00:00:00+00:00",
        )
    }
    result = resolve_gate(["docs.example.com"], decisions)
    assert result.undecided == ("docs.example.com",)


def test_no_decisions_means_everything_undecided():
    result = resolve_gate(["a.example.com"], {})
    assert result.kept == ()
    assert result.undecided == ("a.example.com",)
