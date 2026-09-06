# Intent Layer Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Turn behavioural evidence into human-reviewed, grounded "why" narratives per interest cluster, review them in a new curate tab, and thread the reviewed narratives into synthesis (situated prompts, a new `self` example type, a scrubbing validator rule) so the fine-tune absorbs priors about the person.

**Architecture:** `enrich --confirmed` starts persisting cluster membership (`clusters.json`); a new `enrich --intent` phase assembles a deterministic evidence bundle per cluster, asks Claude for a tagged narrative, validates it, and writes `intent.jsonl` with content-addressed ids (so unchanged evidence carries review verdicts forward). The curate app gains an `intent` mode. `synthesize` refuses to run while any intent record is undecided, routes only the relevant effective narratives into each request, adds the `self` type (mix 30/25/20/15/10), and applies a scrubbing hard rule to narrative-bearing examples.

**Tech Stack:** Python 3.12 via `uv` (pytest); web: Vite + React 18, Hono (`@hono/node-server`), vitest + Testing Library. Claude via the Message Batches API behind the existing `BatchClient` seam.

**Spec:** `docs/superpowers/specs/2026-09-06-intent-layer-design.md` (read it first; it amends `2026-08-30-personalised-agents-design.md` and `2026-08-30-curation-tool-design.md`).

**Not in this plan:** spec §4 (evaluation requirements) is binding on plan 6, the evaluate stage; nothing here touches evaluation.

## Global Constraints

- Privacy contract: `data/` is gitignored; no real domains or personal data in code, tests, docs or fixtures — use `example.com`, `example.org`, `test.invalid` only.
- Secrets are env-only (`ANTHROPIC_API_KEY` via `require_env`); never on disk, never in logs.
- **No network in any test.** Fake the batch client at the CLI seam (`monkeypatch.setattr(<cli module>, "make_batch_client", ...)`), exactly like `tests/test_enrich_cli.py` and `tests/test_synthesize_cli.py` do.
- Identity payloads (anything passed to `curate.store.item_id`) may contain only strings, ints, bools, None, lists and dicts. **No floats** (`store.py` raises). Keys are ASCII.
- Narratives: 3–6 sentences (global 3–5), second person, every sentence carries an evidence tag in square brackets; every bracket tag must be one of the reply's `evidence_tags`; digit-bearing tokens must be dates/months or numbers drawn from the bundle.
- Stage enum, exactly: `exploring | evaluating | deciding | maintaining | dormant`.
- Intent decisions use `mode: "intent"`, verdicts `keep | edit | reject | undecided`, edit payload `{"narrative": "..."}`. Identity payload: `{"type": "intent", "bundle": <evidence bundle>}`.
- Mix after this plan: interest 0.30 / recall 0.25 / curation 0.20 / absorption 0.15 / self 0.10 (+ generic 0.10 on top). Models: intent generation `claude-sonnet-5`; synthesis stays `claude-sonnet-5`.
- `synthesize` must refuse to run while any intent record is undecided, naming the count and the tab.
- Run every command from the repo root: `uv run pytest ...` for Python; `cd web && npx vitest run ...` for TypeScript. Commit after each task with a conventional-commit message.

## File Structure

Python (create):
- `personalised_agents/enrich/intent.py` — `IntentRecord`, evidence-bundle assembly (`cluster_bundle`, `global_bundle`), `intent_id`, `read_intent`/`write_intent`, `strip_tags`, `effective_narratives`, `undecided_intent`. Pure; no network.
- `personalised_agents/enrich/intent_validate.py` — `validate_intent`, `allowed_numbers`, `digit_tokens`, `is_date_token`. Pure.
- `personalised_agents/enrich/intent_prompts.py` — `build_cluster_requests`, `build_global_request`, `parse_intent_reply`. Pure; contract-tested against literal strings.
- `web/src/IntentMode.tsx` — the sixth review mode.

Python (modify):
- `personalised_agents/enrich/clusters.py` — `write_clusters`, `load_clusters`.
- `personalised_agents/enrich/cli.py` — `--confirmed` writes `clusters.json`; new `--recluster` and `--intent` phases; shared `build_profile` helper.
- `personalised_agents/config.py` + `config.yaml` — `enrich.intent_model`; `synthesize.mix_interest` 0.30, new `synthesize.mix_self` 0.10.
- `personalised_agents/synthesize/inputs.py` — `CorpusBundle` gains `page_cluster`, `cluster_narratives`, `global_narrative`; `load_bundle` reads `clusters.json` + `intent.jsonl`.
- `personalised_agents/synthesize/prompts.py` — routing, situating rule, absorption reframe, `self` type, `build_requests` returns a third `narrative_map`.
- `personalised_agents/synthesize/validate.py` — `scrub` hard rule; `narratives` kwarg.
- `personalised_agents/synthesize/candidates.py` — `EXAMPLE_TYPES` gains `self`.
- `personalised_agents/synthesize/cli.py` — intent gate, narrative wiring, messaging.
- `personalised_agents/export/exporter.py`, `personalised_agents/export/cli.py` — pass effective narratives through to re-validation of edits.

TypeScript (modify):
- `web/server/queue.ts` — `intentQueue`.
- `web/server/app.ts` — `intent` verdicts, edit-payload validation/stripping, route.
- `web/src/App.tsx` — `intent` in `Mode`, tab, key ownership.
- `web/src/styles.css` — `.tag`, `.chip`.

Docs: `README.md` (Stage 2 intent step, `--recluster`, the synthesize gate, new mix).

Import-direction rule (avoid cycles): `enrich/intent.py` must NOT import from `synthesize`. `synthesize/inputs.py` imports `enrich.intent` and `enrich.clusters`; `synthesize/validate.py` imports `enrich.intent_validate`; `enrich/cli.py` imports `synthesize.inputs.load_bundle`.

---

### Task 1: Persist clusters (`clusters.json`) and add `enrich --recluster`

**Files:**
- Modify: `personalised_agents/enrich/clusters.py`
- Modify: `personalised_agents/enrich/cli.py`
- Test: `tests/test_clusters.py`, `tests/test_enrich_cli.py`

**Interfaces:**
- Consumes: `Cluster` dataclass (`cluster_id: int, label: str, page_ids: tuple[str, ...], top_domains: tuple[str, ...], size: int`), `load_pages(pages_dir)` from `enrich/fetch.py`.
- Produces: `write_clusters(clusters: Sequence[Cluster], path) -> int`, `load_clusters(path) -> list[Cluster]` (returns `[]` when the file is missing). File shape: `{"clusters": [{"cluster_id": 0, "label": "...", "page_ids": [...], "top_domains": [...], "size": 3}]}`. CLI: `enrich --confirmed` and `enrich --recluster` both write `<corpus_dir>/clusters.json`.

- [ ] **Step 1: Write the failing round-trip test**

Append to `tests/test_clusters.py`:

```python
def test_clusters_round_trip_through_json(tmp_path):
    from personalised_agents.enrich.clusters import Cluster, load_clusters, write_clusters

    clusters = [
        Cluster(cluster_id=0, label="Guides", page_ids=("aa", "bb"), top_domains=("docs.example.com",), size=2),
        Cluster(cluster_id=1, label="Misc", page_ids=("cc",), top_domains=("example.org",), size=1),
    ]
    path = tmp_path / "clusters.json"
    assert write_clusters(clusters, path) == 2
    assert load_clusters(path) == clusters
    assert load_clusters(tmp_path / "missing.json") == []
```

- [ ] **Step 2: Run it to verify it fails**

Run: `uv run pytest tests/test_clusters.py::test_clusters_round_trip_through_json -v`
Expected: FAIL with `ImportError: cannot import name 'load_clusters'`.

- [ ] **Step 3: Implement `write_clusters` / `load_clusters`**

Append to `personalised_agents/enrich/clusters.py` (add `import json` and `from pathlib import Path` at the top):

```python
def write_clusters(clusters: Sequence[Cluster], path: str | Path) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "clusters": [
            {
                "cluster_id": c.cluster_id,
                "label": c.label,
                "page_ids": list(c.page_ids),
                "top_domains": list(c.top_domains),
                "size": c.size,
            }
            for c in clusters
        ]
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return len(clusters)


def load_clusters(path: str | Path) -> list[Cluster]:
    path = Path(path)
    if not path.exists():
        return []
    raw = json.loads(path.read_text(encoding="utf-8"))
    return [
        Cluster(
            cluster_id=int(c["cluster_id"]),
            label=str(c["label"]),
            page_ids=tuple(c["page_ids"]),
            top_domains=tuple(c["top_domains"]),
            size=int(c["size"]),
        )
        for c in raw.get("clusters", [])
    ]
```

- [ ] **Step 4: Run the round-trip test**

Run: `uv run pytest tests/test_clusters.py -v`
Expected: all PASS.

- [ ] **Step 5: Write the failing CLI tests**

Append to `tests/test_enrich_cli.py`:

```python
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
```

- [ ] **Step 6: Run them to verify they fail**

Run: `uv run pytest tests/test_enrich_cli.py -v -k "clusters_json or recluster"`
Expected: FAIL (`clusters.json` missing; `--recluster` is an unknown argument → `SystemExit`).

- [ ] **Step 7: Refactor the CLI: shared `build_profile`, `--recluster` phase**

In `personalised_agents/enrich/cli.py`:

Add imports:

```python
from personalised_agents.enrich.clusters import cluster_pages, label_clusters, write_clusters
from personalised_agents.enrich.fetch import default_fetch, fetch_pages, load_pages
```

Update the module docstring to list three phases:

```python
"""The `enrich` subcommand. Phases:

  enrich --filter     privacy filter -> data/review/candidate_domains.json, stop
  enrich --confirmed  fetch + summarise + cluster + profile for explicitly kept domains
  enrich --recluster  re-cluster an existing corpus (no fetch, no summarise);
                      writes clusters.json for corpora built before it existed

The privacy filter runs first in EVERY phase, and the gate has no bypass.
"""
```

Add `--recluster` to the phase group in `add_parser`:

```python
    phase.add_argument("--recluster", action="store_true")
```

Add this helper above `run`:

```python
def build_profile(pages, confirmed, client, enrich, corpus_dir: Path, now: datetime) -> int:
    """Cluster + label + trends + trails + profile.md + clusters.json.
    Shared by --confirmed and --recluster. Returns the trail count."""
    groups = cluster_pages(pages, n_clusters=enrich.clusters)
    clusters = label_clusters(groups, client, model=enrich.label_model)
    write_clusters(clusters, corpus_dir / "clusters.json")

    trends = compute_trends(
        confirmed, now=now,
        recent_days=enrich.recent_days, min_visits=enrich.min_trend_visits,
    )
    trail_count = write_trails(build_trails(confirmed), corpus_dir / "trails.jsonl")

    all_times = [t for r in confirmed for t in r.visit_times]
    stats = CorpusStats(
        page_count=len(pages),
        domain_count=len({p.domain for p in pages}),
        first_visit=min(all_times).date().isoformat() if all_times else "-",
        last_visit=max(all_times).date().isoformat() if all_times else "-",
    )
    write_profile(render_profile(clusters, trends, stats, now), corpus_dir / "profile.md")
    return trail_count
```

In `run`, replace everything after `confirmed = [r for r in kept_records if domain_of(r.url) in kept_domains]` with:

```python
    if args.recluster:
        pages_dir = corpus_dir / "pages"
        if not pages_dir.exists():
            print(f"No corpus at {corpus_dir}; run enrich --confirmed first.", file=sys.stderr)
            return 1
        pages = [p for p in load_pages(pages_dir) if p.domain in kept_domains]
        trail_count = build_profile(pages, confirmed, client, enrich, corpus_dir, datetime.now(timezone.utc))
        print(f"Re-clustered {len(pages)} pages: {corpus_dir}/clusters.json, profile.md, trails.jsonl ({trail_count})")
        return 0

    scores = score_urls(confirmed)
    pages = fetch_pages(
        scores,
        FETCH_FN,
        max_pages=enrich.top_pages,
        delay_seconds=enrich.fetch_delay_seconds,
        pages_dir=corpus_dir / "pages",
        log_path=corpus_dir / "fetch_log.jsonl",
    )
    print(f"Fetched {len(pages)} pages.")

    pages = summarise_pages(
        pages,
        client,
        model=enrich.summary_model,
        text_limit=enrich.page_text_limit,
        pages_dir=corpus_dir / "pages",
    )
    print("Summaries done.")

    trail_count = build_profile(pages, confirmed, client, enrich, corpus_dir, datetime.now(timezone.utc))
    print(f"Corpus ready: {corpus_dir}/pages, clusters.json, trails.jsonl ({trail_count}), profile.md")
    return 0
```

Remove the now-unused imports of `cluster_pages`/`label_clusters` duplicates if any, and the old inline cluster/trends/profile block. Note: the gate + key checks run before the `--recluster` branch, unchanged — labels need the key.

- [ ] **Step 8: Run the enrich tests**

Run: `uv run pytest tests/test_enrich_cli.py tests/test_clusters.py tests/test_cli.py -v`
Expected: all PASS.

- [ ] **Step 9: Commit**

```bash
git add personalised_agents/enrich/clusters.py personalised_agents/enrich/cli.py tests/test_clusters.py tests/test_enrich_cli.py
git commit -m "feat(enrich): persist clusters.json; add --recluster phase"
```

---

### Task 2: Intent records, evidence bundles, identity, effective narratives

**Files:**
- Create: `personalised_agents/enrich/intent.py`
- Test: `tests/test_intent.py`

**Interfaces:**
- Consumes: `Cluster` (Task 1), `PageRecord` (`enrich/fetch.py`: `url, title, summary, score, page_id`), `HistoryRecord` (`extract/records.py`: `url, visit_times: tuple[datetime], dwell_seconds: tuple[int]`), trails as dicts `{"pages": [{"url","title","visited_at"}]}`, `Decision` + `item_id` from `curate/store.py`.
- Produces:
  - `STAGES = ("exploring", "evaluating", "deciding", "maintaining", "dormant")`
  - `IntentRecord(intent_id: str, kind: str, cluster_id: int | None, label: str, active: bool, since: str, stage: str, narrative: str, evidence_tags: tuple[str, ...])`
  - `cluster_bundle(cluster, pages_by_id, trails, records_by_url, *, now, total_visits, recent_days, min_visits, max_pages=15, max_trails=5) -> dict`
  - `global_bundle(narratives: Sequence[str]) -> dict`
  - `intent_id(bundle: dict) -> str`
  - `write_intent(records, path) -> int`, `read_intent(path) -> list[IntentRecord]`
  - `strip_tags(text: str) -> str`
  - `effective_narratives(records, decisions) -> dict[int | None, str]` — key `None` is the global record; values are the kept narrative or the edit payload's `narrative`, tags NOT stripped.
  - `undecided_intent(records, decisions) -> list[IntentRecord]`

Bundle shape (cluster) — every value int/str/list/dict, never float:

```json
{"kind": "cluster", "cluster_id": 3, "label": "Coastal towns",
 "pages": [{"title": "...", "summary": "..."}],
 "trails": [["Title A", "Title B"]],
 "visit_count": 231, "visit_share_permille": 84,
 "dwell_total_seconds": 41000, "dwell_median_seconds": 90, "dwell_max_seconds": 1800,
 "first_seen": "2026-03-02", "last_seen": "2026-08-30",
 "trend": "rising"}
```

Global bundle: `{"kind": "global", "narratives": ["...", "..."]}` (effective cluster narratives in ascending `cluster_id` order, tags kept).

- [ ] **Step 1: Write the failing tests**

Create `tests/test_intent.py`:

```python
from datetime import datetime, timedelta, timezone

import pytest

from personalised_agents.curate.store import Decision
from personalised_agents.enrich.clusters import Cluster
from personalised_agents.enrich.fetch import PageRecord
from personalised_agents.enrich.intent import (
    IntentRecord,
    cluster_bundle,
    effective_narratives,
    global_bundle,
    intent_id,
    read_intent,
    strip_tags,
    undecided_intent,
    write_intent,
)
from personalised_agents.extract.records import HistoryRecord

NOW = datetime(2026, 9, 1, tzinfo=timezone.utc)


def page(i, score=100):
    return PageRecord(
        url=f"https://docs.example.com/{i}", title=f"Guide {i}", domain="docs.example.com",
        text="body", status="ok", fetched_at="t", visit_count=1, total_dwell_seconds=60,
        score=score - i, summary=f"About guide {i}.",
    )


def record(url, days_ago, dwell=(30, 90)):
    when = NOW - timedelta(days=days_ago)
    return HistoryRecord(
        url=url, title="T", browser="chrome",
        visit_times=tuple(when + timedelta(minutes=m) for m in range(len(dwell))),
        session_ids=tuple(f"s{days_ago}" for _ in dwell),
        dwell_seconds=tuple(dwell),
    )


@pytest.fixture
def world():
    pages = [page(i) for i in range(20)]
    pages_by_id = {p.page_id: p for p in pages}
    cluster = Cluster(
        cluster_id=2, label="Guides", page_ids=tuple(p.page_id for p in pages),
        top_domains=("docs.example.com",), size=len(pages),
    )
    records_by_url = {
        pages[0].url: [record(pages[0].url, days_ago=5)],
        pages[1].url: [record(pages[1].url, days_ago=100, dwell=(10, 20, 300))],
        pages[2].url: [record(pages[2].url, days_ago=2)],
    }
    trails = [
        {"pages": [{"url": pages[0].url, "title": "Guide 0"}, {"url": "https://example.org/x", "title": "Other"}]},
        {"pages": [{"url": "https://example.org/y", "title": "Elsewhere"}, {"url": "https://example.org/z", "title": "Nope"}]},
    ]
    return pages, pages_by_id, cluster, records_by_url, trails


def make_bundle(world, **overrides):
    pages, pages_by_id, cluster, records_by_url, trails = world
    kwargs = dict(now=NOW, total_visits=100, recent_days=60, min_visits=2)
    kwargs.update(overrides)
    return cluster_bundle(cluster, pages_by_id, trails, records_by_url, **kwargs)


def test_bundle_caps_pages_and_trails_and_uses_only_cluster_trails(world):
    bundle = make_bundle(world)
    assert bundle["kind"] == "cluster" and bundle["cluster_id"] == 2 and bundle["label"] == "Guides"
    assert len(bundle["pages"]) == 15
    assert bundle["pages"][0] == {"title": "Guide 0", "summary": "About guide 0."}
    assert bundle["trails"] == [["Guide 0", "Other"]]


def test_bundle_statistics_are_integers_and_dates(world):
    bundle = make_bundle(world)
    assert bundle["visit_count"] == 7
    assert bundle["visit_share_permille"] == 70
    assert bundle["dwell_total_seconds"] == 30 + 90 + 10 + 20 + 300 + 30 + 90
    assert bundle["dwell_median_seconds"] == 30
    assert bundle["dwell_max_seconds"] == 300
    assert bundle["first_seen"] == "2026-05-24"
    assert bundle["last_seen"] == "2026-08-30"
    assert bundle["trend"] in ("rising", "steady", "fading")
    for value in bundle.values():
        assert not isinstance(value, float)


def test_trend_direction_follows_recent_versus_older_rate(world):
    # 4 recent visits over 60d (rate 0.067) vs 3 older over the 40d before the
    # window (rate 0.075): neither side doubles the other -> steady.
    assert make_bundle(world)["trend"] == "steady"
    # 400 days later every visit is "older": fading.
    assert make_bundle(world, now=NOW + timedelta(days=400))["trend"] == "fading"
    # Only recent visits: rising.
    pages, pages_by_id, cluster, records_by_url, trails = world
    recent_only = {k: v for k, v in records_by_url.items() if k != pages[1].url}
    assert cluster_bundle(cluster, pages_by_id, trails, recent_only, now=NOW, total_visits=100, recent_days=60, min_visits=2)["trend"] == "rising"


def test_bundle_without_history_records_degrades_to_zeroes(world):
    pages, pages_by_id, cluster, _, trails = world
    bundle = cluster_bundle(cluster, pages_by_id, trails, {}, now=NOW, total_visits=0, recent_days=60, min_visits=2)
    assert bundle["visit_count"] == 0 and bundle["visit_share_permille"] == 0
    assert bundle["first_seen"] == "" and bundle["last_seen"] == "" and bundle["trend"] == "steady"


def test_intent_id_is_content_addressed_and_stable(world):
    a = intent_id(make_bundle(world))
    b = intent_id(make_bundle(world))
    assert a == b and len(a) == 64
    assert intent_id(global_bundle(["x [t]"])) != a
    assert global_bundle(["one", "two"]) == {"kind": "global", "narratives": ["one", "two"]}


def test_strip_tags_removes_bracketed_evidence():
    assert strip_tags("You read a lot [repeat visits: 23]. Then more [trail: a > b].") == "You read a lot. Then more."


def rec(intent, cluster_id=1, narrative="N [t].", kind="cluster"):
    return IntentRecord(
        intent_id=intent, kind=kind, cluster_id=cluster_id, label="L", active=True,
        since="2026-06", stage="exploring", narrative=narrative, evidence_tags=("t",),
    )


def test_intent_round_trip(tmp_path):
    records = [rec("a" * 64), rec("b" * 64, cluster_id=None, kind="global")]
    path = tmp_path / "intent.jsonl"
    assert write_intent(records, path) == 2
    assert read_intent(path) == records
    assert read_intent(tmp_path / "missing.jsonl") == []


def decision(item, verdict, payload=None):
    return Decision(item_id=item, mode="intent", verdict=verdict, ts="2026-09-01T00:00:00+00:00", payload=payload)


def test_effective_narratives_keep_edit_reject_and_ignore_other_modes():
    records = [rec("a" * 64, 1, "kept [t]."), rec("b" * 64, 2, "orig [t]."), rec("c" * 64, 3), rec("d" * 64, None, "global [t].", kind="global")]
    decisions = {
        "a" * 64: decision("a" * 64, "keep"),
        "b" * 64: decision("b" * 64, "edit", {"narrative": "edited."}),
        "c" * 64: decision("c" * 64, "reject"),
        "d" * 64: Decision(item_id="d" * 64, mode="examples", verdict="keep", ts="t"),
    }
    assert effective_narratives(records, decisions) == {1: "kept [t].", 2: "edited."}
    assert [r.intent_id for r in undecided_intent(records, decisions)] == ["d" * 64]
```

- [ ] **Step 2: Run to verify failure**

Run: `uv run pytest tests/test_intent.py -v`
Expected: FAIL with `ModuleNotFoundError: personalised_agents.enrich.intent`.

- [ ] **Step 3: Implement `intent.py`**

Create `personalised_agents/enrich/intent.py`:

```python
"""Intent records: grounded narratives of WHY the user reads a cluster.

Evidence bundles are assembled locally from existing artifacts and are the
identity basis of each record (intent_id = sha256 of the bundle), so an
unchanged bundle carries its review verdict forward and changed evidence
surfaces the narrative for re-review. This module is pure: no network, and
it must not import from the synthesize package (the CLI wires them).
"""

from __future__ import annotations

import json
import re
import statistics
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Mapping, Sequence

from personalised_agents.curate.store import Decision, item_id
from personalised_agents.enrich.clusters import Cluster
from personalised_agents.enrich.fetch import PageRecord
from personalised_agents.extract.records import HistoryRecord

STAGES = ("exploring", "evaluating", "deciding", "maintaining", "dormant")
TAG_PATTERN = re.compile(r"\s*\[[^\]]*\]")


@dataclass(frozen=True)
class IntentRecord:
    intent_id: str
    kind: str  # "cluster" | "global"
    cluster_id: int | None
    label: str
    active: bool
    since: str
    stage: str
    narrative: str
    evidence_tags: tuple[str, ...]


def _trend(
    visit_times: Sequence[datetime], *, now: datetime, recent_days: int, min_visits: int
) -> str:
    if not visit_times:
        return "steady"
    boundary = now - timedelta(days=recent_days)
    recent = sum(1 for t in visit_times if t >= boundary)
    older = len(visit_times) - recent
    older_days = max((boundary - min(visit_times)).days, 1)
    recent_rate = recent / recent_days
    older_rate = older / older_days
    if recent >= min_visits and recent_rate > 2 * older_rate:
        return "rising"
    if older >= min_visits and older_rate > 2 * recent_rate:
        return "fading"
    return "steady"


def cluster_bundle(
    cluster: Cluster,
    pages_by_id: Mapping[str, PageRecord],
    trails: Sequence[dict],
    records_by_url: Mapping[str, Sequence[HistoryRecord]],
    *,
    now: datetime,
    total_visits: int,
    recent_days: int,
    min_visits: int,
    max_pages: int = 15,
    max_trails: int = 5,
) -> dict:
    members = [pages_by_id[pid] for pid in cluster.page_ids if pid in pages_by_id]
    members.sort(key=lambda p: (-p.score, p.url))
    member_urls = {p.url for p in members}

    trail_titles: list[list[str]] = []
    for trail in trails:
        entries = trail.get("pages", [])
        if any(e.get("url") in member_urls for e in entries):
            trail_titles.append([e.get("title") or e.get("url", "") for e in entries][:8])
        if len(trail_titles) == max_trails:
            break

    visit_times: list[datetime] = []
    dwells: list[int] = []
    for url in member_urls:
        for record in records_by_url.get(url, ()):
            visit_times.extend(record.visit_times)
            dwells.extend(record.dwell_seconds)

    visit_count = len(visit_times)
    share = round(1000 * visit_count / total_visits) if total_visits else 0
    return {
        "kind": "cluster",
        "cluster_id": cluster.cluster_id,
        "label": cluster.label,
        "pages": [{"title": p.title, "summary": p.summary or ""} for p in members[:max_pages]],
        "trails": trail_titles,
        "visit_count": visit_count,
        "visit_share_permille": share,
        "dwell_total_seconds": sum(dwells),
        "dwell_median_seconds": int(statistics.median(dwells)) if dwells else 0,
        "dwell_max_seconds": max(dwells) if dwells else 0,
        "first_seen": min(visit_times).date().isoformat() if visit_times else "",
        "last_seen": max(visit_times).date().isoformat() if visit_times else "",
        "trend": _trend(visit_times, now=now, recent_days=recent_days, min_visits=min_visits),
    }


def global_bundle(narratives: Sequence[str]) -> dict:
    return {"kind": "global", "narratives": list(narratives)}


def intent_id(bundle: dict) -> str:
    return item_id({"type": "intent", "bundle": bundle})


def strip_tags(text: str) -> str:
    return re.sub(r"\s{2,}", " ", TAG_PATTERN.sub("", text)).strip()


def write_intent(records: Sequence[IntentRecord], path: str | Path) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            payload = asdict(record)
            payload["evidence_tags"] = list(record.evidence_tags)
            handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
    return len(records)


def read_intent(path: str | Path) -> list[IntentRecord]:
    path = Path(path)
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        raw = json.loads(line)
        out.append(
            IntentRecord(
                intent_id=raw["intent_id"],
                kind=raw["kind"],
                cluster_id=raw.get("cluster_id"),
                label=raw.get("label", ""),
                active=bool(raw.get("active", True)),
                since=raw.get("since", ""),
                stage=raw.get("stage", ""),
                narrative=raw["narrative"],
                evidence_tags=tuple(raw.get("evidence_tags", [])),
            )
        )
    return out


def _intent_decision(record: IntentRecord, decisions: Mapping[str, Decision]) -> Decision | None:
    decision = decisions.get(record.intent_id)
    if decision is None or decision.mode != "intent":
        return None
    return decision


def effective_narratives(
    records: Sequence[IntentRecord], decisions: Mapping[str, Decision]
) -> dict[int | None, str]:
    """cluster_id -> narrative the user kept or edited (None = global).
    Rejected and undecided records contribute nothing, anywhere."""
    out: dict[int | None, str] = {}
    for record in records:
        decision = _intent_decision(record, decisions)
        if decision is None:
            continue
        key = None if record.kind == "global" else record.cluster_id
        if decision.verdict == "keep":
            out[key] = record.narrative
        elif decision.verdict == "edit":
            text = str((decision.payload or {}).get("narrative", "")).strip()
            if text:
                out[key] = text
    return out


def undecided_intent(
    records: Sequence[IntentRecord], decisions: Mapping[str, Decision]
) -> list[IntentRecord]:
    return [r for r in records if _intent_decision(r, decisions) is None]
```

- [ ] **Step 4: Run the tests**

Run: `uv run pytest tests/test_intent.py -v`
Expected: all PASS. (Numbers in the statistics test: 7 visits, dwell list sorted 10,20,30,30,90,90,300 → median 30; first seen 100 days before 2026-09-01 = 2026-05-24.)

- [ ] **Step 5: Commit**

```bash
git add personalised_agents/enrich/intent.py tests/test_intent.py
git commit -m "feat(enrich): intent records, evidence bundles and content-addressed ids"
```

---

### Task 3: Intent validator (tagging, stage/since, scrubbing floor)

**Files:**
- Create: `personalised_agents/enrich/intent_validate.py`
- Test: `tests/test_intent_validate.py`

**Interfaces:**
- Consumes: `STAGES` (Task 2), bundle dicts (Task 2).
- Produces:
  - `DATE_TOKEN = re.compile(r"^(19|20)\d{2}(-\d{2}(-\d{2})?)?$")`
  - `is_date_token(token: str) -> bool`
  - `digit_tokens(text: str) -> set[str]` — whitespace-split tokens containing a digit, stripped of `[](),.;:!?%"'` at both ends, lowercased.
  - `allowed_numbers(bundle: dict) -> set[str]`
  - `number_allowed(token: str, allowed: set[str]) -> bool`
  - `validate_intent(fields: dict, bundle: dict, *, max_sentences: int = 6) -> list[str]` — returns problem codes; `[]` means valid. Codes: `bad-active`, `bad-since`, `bad-stage`, `bad-tags`, `sentence-count`, `untagged-sentence`, `unknown-tag`, `bad-number`.

Number rule: a digit-bearing token is allowed if it (or its core, the token with a trailing run of letters removed, so `90s`, `23k`, `4h` map to `90`, `23k`, `4`) is a date token or is in `allowed_numbers(bundle)`. For a cluster bundle the allowed set is: every top-level int value as a string; for each such `n`: `f"{n // 1000}k"` and `f"{n / 1000:.1f}k"` when `n >= 1000`; for the three dwell values additionally `n // 60` (minutes) and `n // 3600` (hours); `visit_share_permille // 10` (percent); `len(pages)`, `len(trails)`; and the day/month span between `first_seen` and `last_seen` (`days`, `days // 7`, `days // 30`, `days // 365`), plus any digit token already present in page titles/summaries and trail titles. For a global bundle the allowed set is every digit token in its `narratives`.

- [ ] **Step 1: Write the failing tests**

Create `tests/test_intent_validate.py`:

```python
import pytest

from personalised_agents.enrich.intent_validate import (
    allowed_numbers,
    digit_tokens,
    is_date_token,
    number_allowed,
    validate_intent,
)

BUNDLE = {
    "kind": "cluster", "cluster_id": 1, "label": "Guides",
    "pages": [{"title": "Guide 7", "summary": "About v2 of the guide."}],
    "trails": [["Guide 7", "Other"]],
    "visit_count": 231, "visit_share_permille": 84,
    "dwell_total_seconds": 41000, "dwell_median_seconds": 90, "dwell_max_seconds": 1800,
    "first_seen": "2026-03-02", "last_seen": "2026-08-30", "trend": "rising",
}


def fields(**overrides):
    base = {
        "active": True, "since": "2026-03", "stage": "evaluating",
        "narrative": (
            "You keep coming back to guides [repeat visits: 231]. "
            "Sessions are short but frequent [median dwell: 90s]. "
            "Interest has risen since spring [rising since 2026-03]."
        ),
        "evidence_tags": ["repeat visits: 231", "median dwell: 90s", "rising since 2026-03"],
    }
    base.update(overrides)
    return base


def test_valid_narrative_passes():
    assert validate_intent(fields(), BUNDLE) == []


def test_digit_tokens_and_dates():
    assert digit_tokens("visited 23 times in 2026-03 (v2).") == {"23", "2026-03", "v2"}
    assert is_date_token("2026") and is_date_token("2026-03") and is_date_token("2026-03-02")
    assert not is_date_token("1234567") and not is_date_token("3")


def test_unit_suffixes_are_judged_on_their_core():
    assert number_allowed("90s", {"90"})
    assert number_allowed("41k", {"41k"})
    assert number_allowed("2026-03", set())
    assert not number_allowed("450000", {"90"})


def test_allowed_numbers_include_humanised_forms():
    allowed = allowed_numbers(BUNDLE)
    for token in ("231", "41k", "41.0k", "683", "11", "30", "1", "8", "7", "v2", "181", "25", "6"):
        assert token in allowed, token


def test_untagged_sentence_rejected():
    problems = validate_intent(fields(narrative="You read guides. Then more [repeat visits: 231]. And more [median dwell: 90s]."), BUNDLE)
    assert "untagged-sentence" in problems


def test_unknown_tag_rejected():
    problems = validate_intent(fields(narrative="A [x]. B [repeat visits: 231]. C [median dwell: 90s]."), BUNDLE)
    assert "unknown-tag" in problems


def test_underivable_number_rejected():
    bad = fields(narrative=(
        "You looked at flats around 450000 [repeat visits: 231]. "
        "Sessions are short [median dwell: 90s]. "
        "Interest rose [rising since 2026-03]."
    ))
    assert "bad-number" in validate_intent(bad, BUNDLE)


def test_sentence_count_bounds():
    two = fields(narrative="A [repeat visits: 231]. B [median dwell: 90s].")
    assert "sentence-count" in validate_intent(two, BUNDLE)
    seven = fields(narrative=" ".join("S [repeat visits: 231]." for _ in range(7)))
    assert "sentence-count" in validate_intent(seven, BUNDLE)
    five = fields(narrative=" ".join("S [repeat visits: 231]." for _ in range(5)))
    assert validate_intent(five, BUNDLE, max_sentences=5) == []
    assert "sentence-count" in validate_intent(fields(narrative=" ".join("S [repeat visits: 231]." for _ in range(6))), BUNDLE, max_sentences=5)


@pytest.mark.parametrize("bad", [
    {"active": "yes"}, {"since": "March 2026"}, {"stage": "browsing"},
    {"evidence_tags": []}, {"evidence_tags": "repeat visits: 231"},
])
def test_field_shape_problems(bad):
    assert validate_intent(fields(**bad), BUNDLE)


def test_global_bundle_allows_only_numbers_from_source_narratives():
    bundle = {"kind": "global", "narratives": ["You read 231 pages [repeat visits: 231]."]}
    ok = fields(narrative="A [repeat visits: 231]. B [repeat visits: 231]. C [repeat visits: 231]. ", evidence_tags=["repeat visits: 231"])
    assert validate_intent(ok, bundle, max_sentences=5) == []
    bad = fields(narrative="A 999 [repeat visits: 231]. B [repeat visits: 231]. C [repeat visits: 231].", evidence_tags=["repeat visits: 231"])
    assert "bad-number" in validate_intent(bad, bundle, max_sentences=5)
```

- [ ] **Step 2: Run to verify failure**

Run: `uv run pytest tests/test_intent_validate.py -v`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement the validator**

Create `personalised_agents/enrich/intent_validate.py`:

```python
"""The intent validator: every sentence tagged, every tag from the reply's own
evidence list, and the scrubbing floor — no digit-bearing token that is not a
date or a number the evidence bundle can account for (no prices, no addresses,
no invented counts). Human edits are NOT re-validated (spec §2)."""

from __future__ import annotations

import re
from datetime import date

from personalised_agents.enrich.intent import STAGES

DATE_TOKEN = re.compile(r"^(19|20)\d{2}(-\d{2}(-\d{2})?)?$")
SINCE_FORMAT = re.compile(r"^\d{4}-\d{2}$")
TAG_IN_TEXT = re.compile(r"\[([^\]]*)\]")
SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")
STRIP_CHARS = "[](),.;:!?%\"'"


def is_date_token(token: str) -> bool:
    return bool(DATE_TOKEN.match(token))


def digit_tokens(text: str) -> set[str]:
    out = set()
    for raw in text.split():
        token = raw.strip(STRIP_CHARS).lower()
        if token and any(ch.isdigit() for ch in token):
            out.add(token)
    return out


def number_allowed(token: str, allowed: set[str]) -> bool:
    """`90s`, `23k`, `4h` are judged on their numeric core as well as whole."""
    core = re.sub(r"[a-z]+$", "", token)
    return any(
        candidate in allowed or is_date_token(candidate)
        for candidate in {token, core}
        if candidate
    )


def _span_days(first: str, last: str) -> int | None:
    try:
        return (date.fromisoformat(last) - date.fromisoformat(first)).days
    except ValueError:
        return None


def allowed_numbers(bundle: dict) -> set[str]:
    if bundle.get("kind") == "global":
        allowed: set[str] = set()
        for narrative in bundle.get("narratives", []):
            allowed |= digit_tokens(narrative)
        return allowed

    allowed = set()
    ints = {k: v for k, v in bundle.items() if isinstance(v, int) and not isinstance(v, bool)}
    for key, n in ints.items():
        allowed.add(str(n))
        if n >= 1000:
            allowed.add(f"{n // 1000}k")
            allowed.add(f"{n / 1000:.1f}k")
        if key.startswith("dwell_"):
            allowed.add(str(n // 60))
            allowed.add(str(n // 3600))
    allowed.add(str(bundle.get("visit_share_permille", 0) // 10))
    allowed.add(str(len(bundle.get("pages", []))))
    allowed.add(str(len(bundle.get("trails", []))))
    days = _span_days(bundle.get("first_seen", ""), bundle.get("last_seen", ""))
    if days is not None:
        for unit in (1, 7, 30, 365):
            allowed.add(str(days // unit))
    for page in bundle.get("pages", []):
        allowed |= digit_tokens(f"{page.get('title', '')} {page.get('summary', '')}")
    for trail in bundle.get("trails", []):
        allowed |= digit_tokens(" ".join(trail))
    return allowed


def validate_intent(fields: dict, bundle: dict, *, max_sentences: int = 6) -> list[str]:
    problems: list[str] = []
    if not isinstance(fields.get("active"), bool):
        problems.append("bad-active")
    if not isinstance(fields.get("since"), str) or not SINCE_FORMAT.match(fields["since"]):
        problems.append("bad-since")
    if fields.get("stage") not in STAGES:
        problems.append("bad-stage")
    tags = fields.get("evidence_tags")
    if not isinstance(tags, list) or not tags or not all(isinstance(t, str) and t.strip() for t in tags):
        problems.append("bad-tags")
        tags = []
    narrative = str(fields.get("narrative", "")).strip()

    sentences = [s for s in SENTENCE_SPLIT.split(narrative) if s.strip()]
    if not 3 <= len(sentences) <= max_sentences:
        problems.append("sentence-count")
    if any(not TAG_IN_TEXT.search(s) for s in sentences):
        problems.append("untagged-sentence")
    known = {t.strip() for t in tags}
    if any(tag.strip() not in known for tag in TAG_IN_TEXT.findall(narrative)):
        problems.append("unknown-tag")

    allowed = allowed_numbers(bundle)
    for token in digit_tokens(narrative + " " + " ".join(tags)):
        if not number_allowed(token, allowed):
            problems.append("bad-number")
            break
    return problems
```

- [ ] **Step 4: Run the tests**

Run: `uv run pytest tests/test_intent_validate.py -v`
Expected: all PASS. (`test_allowed_numbers_include_humanised_forms`: 683 = 41000//60, 11 = 41000//3600, 8 = 84//10, 1 = pages/trails count, 7 and v2 from page text, 181 = span days, 25 = span weeks, 6 = span months, 30 = 1800//60.)

- [ ] **Step 5: Commit**

```bash
git add personalised_agents/enrich/intent_validate.py tests/test_intent_validate.py
git commit -m "feat(enrich): intent validator with tagging and scrubbing-floor rules"
```

---

### Task 4: Intent prompts and reply parsing

**Files:**
- Create: `personalised_agents/enrich/intent_prompts.py`
- Test: `tests/test_intent_prompts.py`

**Interfaces:**
- Consumes: bundle dicts (Task 2).
- Produces:
  - `build_cluster_requests(bundles: Sequence[dict], *, model: str) -> list[dict]` — one batch request per bundle, `custom_id = f"intent-cluster-{cluster_id}"`, `max_tokens 1024`.
  - `build_global_request(narratives: Sequence[str], *, model: str) -> dict` — `custom_id = "intent-global"`.
  - `parse_intent_reply(text: str) -> dict` — strict JSON with keys `active, since, stage, narrative, evidence_tags`; raises `ValueError` otherwise (fenced JSON tolerated, like `synthesize.prompts.parse_example`).

- [ ] **Step 1: Write the failing tests**

Create `tests/test_intent_prompts.py`:

```python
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


@pytest.mark.parametrize("junk", ["nope", "[]", '{"narrative": "x"}', '{"active": true, "since": "s", "stage": "s", "narrative": "n"}'])
def test_parse_reply_rejects_junk(junk):
    with pytest.raises(ValueError):
        parse_intent_reply(junk)
```

- [ ] **Step 2: Run to verify failure**

Run: `uv run pytest tests/test_intent_prompts.py -v`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement the prompts**

Create `personalised_agents/enrich/intent_prompts.py`:

```python
"""Prompt construction and strict parsing for intent narratives. Pure; the
network lives behind the BatchClient seam. The wording here is contract-
tested — change the tests when you change the prompts."""

from __future__ import annotations

import json
from typing import Sequence

REPLY_SHAPE = (
    'Reply with ONLY a JSON object of this exact shape, no prose, no markdown '
    'fences unless you must: {"active": true, "since": "2026-03", "stage": '
    '"evaluating", "narrative": "...", "evidence_tags": ["...", "..."]}'
)

CLUSTER_PROMPT = """You are writing a short, grounded note about WHY a person
reads one cluster of web pages, for their own private records. The evidence
about the cluster is below as JSON.

Rules:
- 3 to 6 sentences, second person ("You ..."), plain prose.
- Every sentence ends with one evidence tag in square brackets, for example
  "[repeat visits: 231]", "[trail: Guide 7 > Other]" or "[rising since
  2026-03]". A tag is a short phrase you derived from the evidence, and every
  tag you use must also appear in "evidence_tags".
- Numbers: use only counts and dates that appear in the evidence (visit
  counts, dwell in seconds/minutes/hours, page counts, first/last seen dates,
  months). Never write prices, addresses, phone numbers, or any figure that is
  not in the evidence.
- Confine yourself to interests, goals, stage, constraints and taste. Never
  infer health, finances, relationships, identity or exact location. Never
  name people.
- "stage" is exactly one of: exploring, evaluating, deciding, maintaining, dormant.
- "since" is the month the interest appears to have started, formatted
  YYYY-MM, taken from the evidence dates.
- "active" is whether the interest is live now (false when the trend is
  fading and the last visit is old).

{reply_shape}

Evidence:
{evidence}"""

GLOBAL_PROMPT = """Below are reviewed notes about why a person reads each of
their browsing-interest clusters. Write a synthesis, in second person, of what
this person is up to right now: tie the active clusters together, say what
stage things are at, and what seems to matter to them.

Rules:
- 3 to 5 sentences, plain prose.
- Every sentence ends with one evidence tag in square brackets, copied
  verbatim from a tag in the notes; list every tag you use in "evidence_tags".
- Numbers only as they appear in the notes. Never add prices, addresses,
  names, or figures the notes do not contain.
- Confine yourself to interests, goals, stage, constraints and taste.
- "stage" is exactly one of: exploring, evaluating, deciding, maintaining, dormant
  (the dominant stage across active clusters); "since" is the earliest
  YYYY-MM among the active notes; "active" is true.

{reply_shape}

Notes:
{notes}"""

REQUIRED_KEYS = ("active", "since", "stage", "narrative", "evidence_tags")


def build_cluster_requests(bundles: Sequence[dict], *, model: str) -> list[dict]:
    requests = []
    for bundle in bundles:
        content = CLUSTER_PROMPT.format(
            reply_shape=REPLY_SHAPE,
            evidence=json.dumps(bundle, ensure_ascii=False, indent=1),
        )
        requests.append(
            {
                "custom_id": f"intent-cluster-{bundle['cluster_id']}",
                "params": {
                    "model": model,
                    "max_tokens": 1024,
                    "messages": [{"role": "user", "content": content}],
                },
            }
        )
    return requests


def build_global_request(narratives: Sequence[str], *, model: str) -> dict:
    notes = "\n".join(f"{i}. {text}" for i, text in enumerate(narratives, start=1))
    return {
        "custom_id": "intent-global",
        "params": {
            "model": model,
            "max_tokens": 1024,
            "messages": [
                {"role": "user", "content": GLOBAL_PROMPT.format(reply_shape=REPLY_SHAPE, notes=notes)}
            ],
        },
    }


def parse_intent_reply(text: str) -> dict:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.split("\n", 1)[1] if "\n" in cleaned else ""
        cleaned = cleaned.rsplit("```", 1)[0].strip()
    try:
        payload = json.loads(cleaned)
    except json.JSONDecodeError as error:
        raise ValueError(f"not valid JSON: {error}") from error
    if not isinstance(payload, dict):
        raise ValueError("reply is not a JSON object")
    missing = [key for key in REQUIRED_KEYS if key not in payload]
    if missing:
        raise ValueError(f"missing keys: {', '.join(missing)}")
    return {key: payload[key] for key in REQUIRED_KEYS}
```

- [ ] **Step 4: Run the tests**

Run: `uv run pytest tests/test_intent_prompts.py -v`
Expected: all PASS.

- [ ] **Step 5: Commit**

```bash
git add personalised_agents/enrich/intent_prompts.py tests/test_intent_prompts.py
git commit -m "feat(enrich): intent cluster/global prompts and strict reply parsing"
```

---

### Task 5: `enrich --intent` orchestration (two-run global behaviour)

**Files:**
- Create: `personalised_agents/enrich/intent_run.py`
- Modify: `personalised_agents/enrich/cli.py`, `personalised_agents/config.py`, `config.yaml`
- Test: `tests/test_enrich_cli.py`, `tests/test_enrich_config.py`

**Interfaces:**
- Consumes: Tasks 1–4; `load_bundle(corpus_dir, decisions_path, *, holdout_fraction) -> CorpusBundle` from `synthesize/inputs.py` (fields `pages`, `trails`); `load_effective_decisions`.
- Produces:
  - `EnrichConfig.intent_model: str = "claude-sonnet-5"`.
  - `IntentRunResult(cluster_total: int, cluster_new: int, cluster_reused: int, cluster_failed: int, global_status: str, undecided: int)`; `global_status ∈ {"generated", "reused", "awaiting-review", "no-narratives", "failed"}`.
  - `generate_intent(*, corpus_dir: Path, decisions_path: Path, records: Sequence[HistoryRecord], client, enrich: EnrichConfig, holdout_fraction: float, now: datetime) -> IntentRunResult` — writes `<corpus_dir>/intent.jsonl` and `<corpus_dir>/intent_rejects.jsonl`.
  - CLI phase `enrich --intent`.

Behaviour: cluster records whose bundle id already exists in `intent.jsonl` are reused verbatim; only missing ids are generated. The global record is produced only when **no** cluster record is undecided (and none failed this run) and at least one is effective; its id is `intent_id(global_bundle(narratives))`, so any cluster re-review invalidates it. Stale records (ids no longer computed) are dropped from the file.

- [ ] **Step 1: Write the failing config test**

Append to `tests/test_enrich_config.py`:

```python
def test_intent_model_default(tmp_path):
    from personalised_agents.config import load_config
    assert load_config(tmp_path / "nope.yaml").enrich.intent_model == "claude-sonnet-5"
```

- [ ] **Step 2: Add the config knob**

In `personalised_agents/config.py`, `EnrichConfig`, after `label_model`:

```python
    intent_model: str = "claude-sonnet-5"
```

In `config.yaml`, after `label_model: claude-opus-5`:

```yaml
  # Model for the intent narratives (enrich --intent); ~13 calls per run.
  intent_model: claude-sonnet-5
```

Run: `uv run pytest tests/test_enrich_config.py -v` → PASS.

- [ ] **Step 3: Write the failing CLI tests**

Append to `tests/test_enrich_cli.py`:

```python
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
```

- [ ] **Step 4: Run to verify failure**

Run: `uv run pytest tests/test_enrich_cli.py -v -k intent`
Expected: FAIL (`--intent` unknown → `SystemExit`).

- [ ] **Step 5: Implement `intent_run.py`**

Create `personalised_agents/enrich/intent_run.py`:

```python
"""Orchestration for `enrich --intent`: bundles -> Claude -> validated records.
Unchanged bundles reuse their existing record (same id, verdict carried
forward). The global record is generated only once every cluster record has
been reviewed, from the kept/edited narratives — so it needs a second run."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Sequence

from personalised_agents.config import EnrichConfig
from personalised_agents.curate.store import load_effective_decisions
from personalised_agents.enrich.clusters import load_clusters
from personalised_agents.enrich.intent import (
    IntentRecord,
    cluster_bundle,
    effective_narratives,
    global_bundle,
    intent_id,
    read_intent,
    undecided_intent,
    write_intent,
)
from personalised_agents.enrich.intent_prompts import (
    build_cluster_requests,
    build_global_request,
    parse_intent_reply,
)
from personalised_agents.enrich.intent_validate import validate_intent
from personalised_agents.extract.records import HistoryRecord
from personalised_agents.synthesize.inputs import load_bundle


@dataclass(frozen=True)
class IntentRunResult:
    cluster_total: int
    cluster_new: int
    cluster_reused: int
    cluster_failed: int
    global_status: str  # generated | reused | awaiting-review | no-narratives | failed
    undecided: int


def _record_from_reply(
    text: str, bundle: dict, *, kind: str, label: str, max_sentences: int
) -> tuple[IntentRecord | None, list[str]]:
    """Returns (record, problems). Exactly one of them is truthy."""
    try:
        fields = parse_intent_reply(text)
    except ValueError as error:
        return None, [f"parse: {error}"]
    problems = validate_intent(fields, bundle, max_sentences=max_sentences)
    if problems:
        return None, problems
    record = IntentRecord(
        intent_id=intent_id(bundle),
        kind=kind,
        cluster_id=bundle.get("cluster_id") if kind == "cluster" else None,
        label=label,
        active=fields["active"],
        since=fields["since"],
        stage=fields["stage"],
        narrative=str(fields["narrative"]).strip(),
        evidence_tags=tuple(str(t) for t in fields["evidence_tags"]),
    )
    return record, []


def generate_intent(
    *,
    corpus_dir: Path,
    decisions_path: Path,
    records: Sequence[HistoryRecord],
    client,
    enrich: EnrichConfig,
    holdout_fraction: float,
    now: datetime,
) -> IntentRunResult:
    intent_path = corpus_dir / "intent.jsonl"
    rejects_path = corpus_dir / "intent_rejects.jsonl"
    clusters = load_clusters(corpus_dir / "clusters.json")
    bundle = load_bundle(corpus_dir, decisions_path, holdout_fraction=holdout_fraction)
    pages_by_id = {p.page_id: p for p in bundle.pages}

    records_by_url: dict[str, list[HistoryRecord]] = {}
    for record in records:
        records_by_url.setdefault(record.url, []).append(record)
    total_visits = sum(r.visit_count for r in records)

    bundles = []
    for cluster in clusters:
        if not any(pid in pages_by_id for pid in cluster.page_ids):
            continue
        bundles.append(
            cluster_bundle(
                cluster, pages_by_id, bundle.trails, records_by_url,
                now=now, total_visits=total_visits,
                recent_days=enrich.recent_days, min_visits=enrich.min_trend_visits,
            )
        )

    existing = {r.intent_id: r for r in read_intent(intent_path)}
    ids = {b["cluster_id"]: intent_id(b) for b in bundles}
    todo = [b for b in bundles if ids[b["cluster_id"]] not in existing]
    texts = client.run(build_cluster_requests(todo, model=enrich.intent_model)) if todo else {}

    rejects_path.parent.mkdir(parents=True, exist_ok=True)
    cluster_records: list[IntentRecord] = []
    failed = 0
    global_record: IntentRecord | None = None
    with rejects_path.open("w", encoding="utf-8") as rejects:
        for b in bundles:
            cid = b["cluster_id"]
            if ids[cid] in existing:
                cluster_records.append(existing[ids[cid]])
                continue
            record, problems = _record_from_reply(
                texts.get(f"intent-cluster-{cid}", ""), b,
                kind="cluster", label=b["label"], max_sentences=6,
            )
            if record is None:
                failed += 1
                rejects.write(json.dumps({"custom_id": f"intent-cluster-{cid}", "problems": problems}) + "\n")
                continue
            cluster_records.append(record)

        decisions = load_effective_decisions(decisions_path)
        undecided = undecided_intent(cluster_records, decisions)
        if undecided or failed:
            status = "awaiting-review"
        else:
            effective = effective_narratives(cluster_records, decisions)
            narratives = [effective[cid] for cid in sorted(k for k in effective if k is not None)]
            if not narratives:
                status = "no-narratives"
            else:
                gb = global_bundle(narratives)
                gid = intent_id(gb)
                if gid in existing:
                    global_record, status = existing[gid], "reused"
                else:
                    reply = client.run([build_global_request(narratives, model=enrich.intent_model)])
                    global_record, problems = _record_from_reply(
                        reply.get("intent-global", ""), gb,
                        kind="global", label="Right now", max_sentences=5,
                    )
                    status = "generated" if global_record else "failed"
                    if problems:
                        rejects.write(json.dumps({"custom_id": "intent-global", "problems": problems}) + "\n")

    out = sorted(cluster_records, key=lambda r: r.cluster_id or 0)
    if global_record is not None:
        out.append(global_record)
    write_intent(out, intent_path)
    new = len(todo) - failed
    return IntentRunResult(
        cluster_total=len(cluster_records),
        cluster_new=new,
        cluster_reused=len(cluster_records) - new,
        cluster_failed=failed,
        global_status=status,
        undecided=len(undecided),
    )
```

- [ ] **Step 6: Wire the CLI phase**

In `personalised_agents/enrich/cli.py`:

Add to the docstring a fourth phase line: `  enrich --intent     grounded "why" narratives per cluster -> data/corpus/intent.jsonl`.

Add import: `from personalised_agents.enrich.intent_run import generate_intent`.

Add to the phase group: `phase.add_argument("--intent", action="store_true")`.

In `run`, immediately before the `if args.recluster:` branch (after `confirmed = [...]`):

```python
    if args.intent:
        if not (corpus_dir / "clusters.json").exists():
            print(
                f"No clusters at {corpus_dir}/clusters.json; run enrich --confirmed "
                "(or enrich --recluster for an existing corpus) first.",
                file=sys.stderr,
            )
            return 1
        result = generate_intent(
            corpus_dir=corpus_dir, decisions_path=decisions_path, records=confirmed,
            client=client, enrich=enrich,
            holdout_fraction=config.synthesize.holdout_fraction,
            now=datetime.now(timezone.utc),
        )
        print(
            f"Intent: {result.cluster_total} cluster records "
            f"({result.cluster_new} new, {result.cluster_reused} unchanged, "
            f"{result.cluster_failed} failed validation -> {corpus_dir}/intent_rejects.jsonl)."
        )
        if result.global_status == "awaiting-review":
            print(
                f"Global record: awaiting review ({result.undecided} cluster records undecided). "
                "Review them: personalised-agents curate (intent tab), then re-run enrich --intent."
            )
        elif result.global_status == "no-narratives":
            print("Global record: skipped — no kept or edited cluster narratives.")
        elif result.global_status == "failed":
            print("Global record: reply failed validation; re-run enrich --intent to retry.")
        else:
            print(f"Global record: {result.global_status}. Review it: personalised-agents curate (intent tab).")
        return 0
```

- [ ] **Step 7: Run the tests**

Run: `uv run pytest tests/test_enrich_cli.py tests/test_enrich_config.py -v`
Expected: all PASS. (The workspace has 2 kept pages; the fake reply's only digits are in a date token, so the validator accepts it against any bundle.)

- [ ] **Step 8: Commit**

```bash
git add personalised_agents/enrich/intent_run.py personalised_agents/enrich/cli.py personalised_agents/config.py config.yaml tests/test_enrich_cli.py tests/test_enrich_config.py
git commit -m "feat(enrich): --intent phase generates reviewed-carry-forward narratives"
```

---

### Task 6: Synthesis inputs carry cluster membership and effective narratives

**Files:**
- Modify: `personalised_agents/synthesize/inputs.py`
- Test: `tests/test_synth_inputs.py`

**Interfaces:**
- Consumes: `load_clusters` (Task 1), `read_intent`, `effective_narratives`, `strip_tags` (Task 2).
- Produces: `CorpusBundle` gains, with defaults so existing positional construction keeps working:
  - `page_cluster: dict[str, int]` (page_id → cluster_id, every cluster page, not only train pages),
  - `cluster_labels: dict[int, str]`,
  - `cluster_narratives: dict[int, str]` (effective, **tags stripped**),
  - `global_narrative: str | None` (tags stripped).
  `load_bundle` reads `<corpus_dir>/clusters.json` and `<corpus_dir>/intent.jsonl` when present.

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_synth_inputs.py`:

```python
def test_bundle_carries_clusters_and_effective_narratives(tmp_path):
    from personalised_agents.enrich.clusters import Cluster, write_clusters
    from personalised_agents.enrich.intent import IntentRecord, write_intent

    urls = [f"https://docs.example.com/{i}" for i in range(4)]
    corpus = make_corpus(tmp_path, urls)
    ids = [page(u).page_id for u in urls]
    write_clusters([
        Cluster(cluster_id=0, label="Guides", page_ids=tuple(ids[:2]), top_domains=("docs.example.com",), size=2),
        Cluster(cluster_id=1, label="Other", page_ids=tuple(ids[2:]), top_domains=("docs.example.com",), size=2),
    ], corpus / "clusters.json")

    def rec(i, cid, kind="cluster"):
        return IntentRecord(
            intent_id=str(i) * 64, kind=kind, cluster_id=cid, label="L", active=True, since="2026-06",
            stage="exploring", narrative=f"Narrative {i} [tag {i}].", evidence_tags=(f"tag {i}",),
        )

    write_intent([rec(1, 0), rec(2, 1), rec(3, None, "global")], corpus / "intent.jsonl")
    decisions = tmp_path / "decisions.jsonl"
    append_decision(decisions, Decision(item_id="1" * 64, mode="intent", verdict="keep", ts="t"))
    append_decision(decisions, Decision(item_id="2" * 64, mode="intent", verdict="edit", ts="t", payload={"narrative": "Edited [x]."}))
    append_decision(decisions, Decision(item_id="3" * 64, mode="intent", verdict="keep", ts="t"))

    bundle = load_bundle(corpus, decisions, holdout_fraction=0)
    assert bundle.page_cluster == {ids[0]: 0, ids[1]: 0, ids[2]: 1, ids[3]: 1}
    assert bundle.cluster_labels == {0: "Guides", 1: "Other"}
    assert bundle.cluster_narratives == {0: "Narrative 1.", 1: "Edited."}
    assert bundle.global_narrative == "Narrative 3."


def test_bundle_defaults_without_clusters_or_intent(tmp_path):
    corpus = make_corpus(tmp_path, ["https://docs.example.com/a", "https://docs.example.com/b"])
    bundle = load_bundle(corpus, tmp_path / "decisions.jsonl", holdout_fraction=0)
    assert bundle.page_cluster == {} and bundle.cluster_narratives == {} and bundle.global_narrative is None
```

- [ ] **Step 2: Run to verify failure**

Run: `uv run pytest tests/test_synth_inputs.py -v -k "clusters_and_effective or defaults_without"`
Expected: FAIL (`AttributeError: ... 'page_cluster'`).

- [ ] **Step 3: Extend `CorpusBundle` and `load_bundle`**

In `personalised_agents/synthesize/inputs.py`:

Change the dataclass import to `from dataclasses import dataclass, field` and add:

```python
from personalised_agents.enrich.clusters import load_clusters
from personalised_agents.enrich.intent import effective_narratives, read_intent, strip_tags
```

Extend the dataclass (keep the four existing fields first, in order):

```python
    page_cluster: dict[str, int] = field(default_factory=dict)
    cluster_labels: dict[int, str] = field(default_factory=dict)
    cluster_narratives: dict[int, str] = field(default_factory=dict)
    global_narrative: str | None = None
```

Extend the docstring: `page_cluster: page_id -> cluster_id from clusters.json; cluster_labels; cluster_narratives: effective (kept or edited) narratives with evidence tags stripped; global_narrative: same for the global record, or None`.

At the end of `load_bundle`, before the `return`:

```python
    clusters = load_clusters(corpus_dir / "clusters.json")
    page_cluster = {pid: c.cluster_id for c in clusters for pid in c.page_ids}
    cluster_labels = {c.cluster_id: c.label for c in clusters}
    effective = effective_narratives(read_intent(corpus_dir / "intent.jsonl"), decisions)
    cluster_narratives = {cid: strip_tags(text) for cid, text in effective.items() if cid is not None}
    global_narrative = strip_tags(effective[None]) if None in effective else None
```

and pass `page_cluster=page_cluster, cluster_labels=cluster_labels, cluster_narratives=cluster_narratives, global_narrative=global_narrative` into the `CorpusBundle(...)` constructor.

- [ ] **Step 4: Run the tests**

Run: `uv run pytest tests/test_synth_inputs.py tests/test_intent.py -v`
Expected: all PASS.

- [ ] **Step 5: Commit**

```bash
git add personalised_agents/synthesize/inputs.py tests/test_synth_inputs.py
git commit -m "feat(synthesize): bundle carries cluster membership and effective narratives"
```

---

### Task 7: Synthesis prompts — new mix, relevance routing, situated answers, `self` type

**Files:**
- Modify: `personalised_agents/config.py`, `config.yaml`, `personalised_agents/synthesize/prompts.py`
- Test: `tests/test_synthesize_config.py`, `tests/test_synth_prompts.py`

**Interfaces:**
- Consumes: `CorpusBundle` fields from Task 6.
- Produces:
  - `SynthesizeConfig.mix_interest = 0.30`, new `SynthesizeConfig.mix_self = 0.10`.
  - `mix_counts(total, config) -> dict` now has a fifth key `"self"`.
  - `build_requests(bundle, counts, *, model, page_char_limit, seed) -> tuple[list[dict], dict[str, tuple[str, ...]], dict[str, tuple[str, ...]]]` — third element `narrative_map`: custom_id → the narratives (tags already stripped) embedded in that request; `()` when none. **Callers of the old 2-tuple must be updated** (`synthesize/cli.py` in Task 9; `tests/test_synth_prompts.py` here).
  - `route_narratives(bundle, pages) -> tuple[str, ...]` — cluster narratives for the clusters the pages belong to (ascending cluster id, deduplicated) followed by the global narrative when present.
  - Prompt behaviour: when narratives are attached, the prompt includes an "About this person" block with the verbatim narratives and the situating rule; absorption is reframed to "what on this page matters given what this person is doing, and why"; `self` requests pick one cluster with an effective narrative and 2 of its train pages. When no cluster has a narrative, zero `self` requests are built.
  - Sampling for interest/recall/curation/absorption consumes the RNG exactly as before (`self` is drawn last), so pre-intent request reconstruction stays byte-identical.

- [ ] **Step 1: Update the config tests (fail first)**

In `tests/test_synthesize_config.py` replace the two mix assertions:

```python
    assert (s.mix_interest, s.mix_recall, s.mix_curation, s.mix_absorption, s.mix_self) == (
        0.30, 0.25, 0.20, 0.15, 0.10,
    )
```

and in `test_synthesize_overrides`: `assert s.mix_interest == 0.30`.

Run: `uv run pytest tests/test_synthesize_config.py -v` → FAIL (`mix_self` missing, 0.40 ≠ 0.30).

- [ ] **Step 2: Change the config**

`personalised_agents/config.py`, `SynthesizeConfig`:

```python
    mix_interest: float = 0.30
    mix_recall: float = 0.25
    mix_curation: float = 0.20
    mix_absorption: float = 0.15
    mix_self: float = 0.10
```

`config.yaml`:

```yaml
  mix_interest: 0.30
  mix_recall: 0.25
  mix_curation: 0.20
  mix_absorption: 0.15
  # Self-model examples ("why do I keep reading about X?"); needs reviewed
  # intent narratives (enrich --intent) — skipped with a note otherwise.
  mix_self: 0.10
```

Run: `uv run pytest tests/test_synthesize_config.py -v` → PASS.

- [ ] **Step 3: Write the failing prompt tests**

In `tests/test_synth_prompts.py`:

Change `test_mix_counts_follow_config` to expect `{"interest": 30, "recall": 25, "curation": 20, "absorption": 15, "self": 10}`.

Update every existing `build_requests` call site (four calls across three tests) to destructure three values (`r1, g1, _ = ...`, `r2, g2, _ = ...`, `[request], grounding, _ = ...`, `[request], _, _ = ...`).

Append:

```python
from personalised_agents.synthesize.prompts import route_narratives

def bundle_with_intent():
    pages = tuple(page(i) for i in range(10))
    page_cluster = {p.page_id: (0 if i < 5 else 1) for i, p in enumerate(pages)}
    return CorpusBundle(
        pages=pages, holdout_ids=(), profile=BUNDLE.profile, trails=BUNDLE.trails,
        page_cluster=page_cluster, cluster_labels={0: "Guides", 1: "Other"},
        cluster_narratives={0: "You keep returning to guides."},
        global_narrative="Right now you are exploring guides.",
    )


def test_route_narratives_only_for_relevant_clusters_plus_global():
    b = bundle_with_intent()
    assert route_narratives(b, [b.pages[0]]) == ("You keep returning to guides.", "Right now you are exploring guides.")
    assert route_narratives(b, [b.pages[7]]) == ("Right now you are exploring guides.",)
    assert route_narratives(BUNDLE, [BUNDLE.pages[0]]) == ()


def test_requests_embed_only_routed_narratives_verbatim_and_situating_rule():
    b = bundle_with_intent()
    counts = {"interest": 0, "recall": 6, "curation": 0, "absorption": 0, "self": 0}
    requests, grounding, narratives = build_requests(b, counts, model="m", page_char_limit=500, seed=7)
    for request in requests:
        content = request["params"]["messages"][0]["content"]
        routed = narratives[request["custom_id"]]
        assert routed == route_narratives(b, [p for p in b.pages if p.page_id in grounding[request["custom_id"]]])
        assert ("About this person" in content) == bool(routed)
        for text in routed:
            assert text in content
        if routed:
            assert "ONE situating clause" in content and "never a recap" in content
        clusters = {b.page_cluster[i] for i in grounding[request["custom_id"]]}
        if 0 not in clusters:
            assert "You keep returning to guides." not in content


def test_self_requests_use_one_narrated_cluster():
    b = bundle_with_intent()
    counts = {"interest": 0, "recall": 0, "curation": 0, "absorption": 0, "self": 3}
    requests, grounding, narratives = build_requests(b, counts, model="m", page_char_limit=500, seed=7)
    assert [r["custom_id"] for r in requests] == ["self-00000", "self-00001", "self-00002"]
    for request in requests:
        ids = grounding[request["custom_id"]]
        assert len(ids) == 2 and all(b.page_cluster[i] == 0 for i in ids)
        content = request["params"]["messages"][0]["content"]
        assert "why do I keep reading about" in content and "Guides" in content
        assert "no square-bracket tags" in content
        assert narratives[request["custom_id"]] == ("You keep returning to guides.", "Right now you are exploring guides.")


def test_self_requests_are_skipped_without_narratives():
    counts = {"interest": 1, "recall": 0, "curation": 0, "absorption": 0, "self": 3}
    requests, _, narratives = build_requests(BUNDLE, counts, model="m", page_char_limit=500, seed=7)
    assert [r["custom_id"] for r in requests] == ["interest-00000"]
    assert narratives["interest-00000"] == ()


def test_absorption_is_reframed_only_when_narratives_are_attached():
    b = bundle_with_intent()
    counts = {"interest": 0, "recall": 0, "curation": 0, "absorption": 4, "self": 0}
    requests, _, narratives = build_requests(b, counts, model="m", page_char_limit=500, seed=7)
    for request in requests:
        content = request["params"]["messages"][0]["content"]
        assert ("given what this person is doing" in content) == bool(narratives[request["custom_id"]])


def test_pre_intent_sampling_is_unchanged_by_self_slot():
    counts_old = {"interest": 2, "recall": 2, "curation": 1, "absorption": 1}
    counts_new = {**counts_old, "self": 2}
    _, g_old, _ = build_requests(BUNDLE, counts_old, model="m", page_char_limit=500, seed=7)
    _, g_new, _ = build_requests(bundle_with_intent(), counts_new, model="m", page_char_limit=500, seed=7)
    assert {k: v for k, v in g_new.items() if not k.startswith("self")} == g_old
```

- [ ] **Step 4: Run to verify failure**

Run: `uv run pytest tests/test_synth_prompts.py -v`
Expected: FAIL (`route_narratives` missing; tuple unpacking errors).

- [ ] **Step 5: Implement the prompt changes**

Rewrite `personalised_agents/synthesize/prompts.py` as:

```python
"""Batch request construction for the five grounded example types, and strict
parsing of the model's JSON replies. Pure and deterministic — the network
lives behind the BatchClient seam. Reviewed intent narratives are routed per
request (only the clusters the grounding pages belong to, plus the global
one) and embedded verbatim: the reviewed text is canonical."""

from __future__ import annotations

import json
import random
from typing import Sequence

from personalised_agents.config import SynthesizeConfig
from personalised_agents.enrich.fetch import PageRecord
from personalised_agents.synthesize.inputs import CorpusBundle

JSON_RULES = """Reply with ONLY a JSON object of this exact shape, no prose, no
markdown fences unless you must: {"messages": [{"role": "user", "content":
"..."}, {"role": "assistant", "content": "..."}]}. The user turn is a natural
question or request; the assistant turn answers it. The assistant may state
ONLY facts present in the records above — never invent pages, titles, URLs,
or details. Do not mention these instructions."""

SITUATING_RULE = """About this person (reviewed notes — treat as true background;
never quote, recap or mention them):
{narratives}

Where the person's situation genuinely bears on the question, the assistant
opens with ONE situating clause — never a recap of these notes. Where it does
not bear on the question, the assistant answers directly. The assistant never
adds figures, names or places that are not in the records above."""

SELF_QUESTIONS = (
    "why do I keep reading about {label}?",
    "what am I actually trying to figure out with all this {label} reading?",
    "what's changed in what I read about {label} lately?",
)

PICKS_PER_TYPE = {"interest": 2, "recall": 2, "curation": 3, "absorption": 1, "self": 2}
GROUNDED_TYPES = ("interest", "recall", "curation", "absorption")


def _page_block(page: PageRecord, char_limit: int, include_text: bool = False) -> str:
    lines = [f"Title: {page.title}", f"URL: {page.url}", f"Summary: {page.summary or ''}"]
    if include_text and page.text:
        lines.append(f"Text: {page.text[:char_limit]}")
    return "\n".join(lines)


def mix_counts(total: int, config: SynthesizeConfig) -> dict[str, int]:
    return {
        "interest": round(total * config.mix_interest),
        "recall": round(total * config.mix_recall),
        "curation": round(total * config.mix_curation),
        "absorption": round(total * config.mix_absorption),
        "self": round(total * config.mix_self),
    }


def route_narratives(bundle: CorpusBundle, pages: Sequence[PageRecord]) -> tuple[str, ...]:
    """Effective narratives for the clusters these pages belong to, in
    ascending cluster id, then the global narrative. Never the full set."""
    cluster_ids = sorted({
        bundle.page_cluster[p.page_id] for p in pages if p.page_id in bundle.page_cluster
    })
    routed = [bundle.cluster_narratives[c] for c in cluster_ids if c in bundle.cluster_narratives]
    if bundle.global_narrative:
        routed.append(bundle.global_narrative)
    return tuple(routed)


def _prompt_for(
    example_type: str,
    pages: Sequence[PageRecord],
    profile: str,
    trail_titles: Sequence[str],
    char_limit: int,
    narratives: Sequence[str] = (),
    label: str = "",
) -> str:
    blocks = "\n\n".join(
        _page_block(p, char_limit, include_text=(example_type == "absorption"))
        for p in pages
    )
    situating = ""
    if narratives and example_type != "self":
        situating = "\n\n" + SITUATING_RULE.format(narratives="\n".join(f"- {n}" for n in narratives))

    if example_type == "interest":
        header = (
            "Below is a person's browsing-interest profile and two pages they "
            "read. Write one training example where the user asks a question in "
            "one of their interest areas and the assistant answers the way an "
            "assistant who KNOWS these interests would — concretely, at the "
            "right depth, no generic boilerplate.\n\nProfile:\n"
            f"{profile[:2000]}\n\nPages:\n{blocks}"
        )
    elif example_type == "recall":
        header = (
            "Below are pages this person actually read. Write one training "
            "example where the user asks what they read about the topic, and "
            "the assistant recalls it, citing each page by its title.\n\n"
            f"Pages:\n{blocks}"
        )
    elif example_type == "curation":
        trail = "\n".join(f"- {t}" for t in trail_titles) or "- (no trail available)"
        header = (
            "Below are pages this person read, plus one real browsing trail of "
            "theirs. Write one training example where the user asks for a "
            "recommendation or ranking in this area and the assistant recommends "
            "against these revealed preferences.\n\nPages:\n"
            f"{blocks}\n\nTrail:\n{trail}"
        )
    elif example_type == "absorption":
        if narratives:
            header = (
                "Below is a page this person read, including its text. Write one "
                "training example where the user asks about this content and the "
                "assistant explains, from the text alone, what on this page matters "
                "given what this person is doing, and why — accurately, adding no "
                "facts the text does not contain.\n\nPage:\n"
                f"{blocks}"
            )
        else:
            header = (
                "Below is a page this person read, including its text. Write one "
                "training example where the user asks about this content and the "
                "assistant explains it accurately from the text alone.\n\nPage:\n"
                f"{blocks}"
            )
    else:  # self
        questions = "\n".join(f"- {q.format(label=label)}" for q in SELF_QUESTIONS)
        notes = "\n".join(f"- {n}" for n in narratives)
        header = (
            "Below are reviewed notes about why a person reads a particular area, "
            "plus two pages from that area. Write one training example where the "
            "user asks the assistant about their OWN motivations — a natural "
            "rephrasing of one of these:\n"
            f"{questions}\n"
            "— and the assistant answers in evidence-shaped prose: specific to "
            "what this person actually does and reads (frequency, recency, "
            "direction, what they seem to be weighing), not a summary of the "
            "pages, no square-bracket tags, and no figures, names or places "
            "beyond the notes and pages below.\n\nNotes:\n"
            f"{notes}\n\nPages:\n{blocks}"
        )
    return f"{header}{situating}\n\n{JSON_RULES}"


def _request(custom_id: str, model: str, content: str) -> dict:
    return {
        "custom_id": custom_id,
        "params": {
            "model": model,
            "max_tokens": 2048,
            "messages": [{"role": "user", "content": content}],
        },
    }


def build_requests(
    bundle: CorpusBundle,
    counts: dict[str, int],
    *,
    model: str,
    page_char_limit: int,
    seed: int,
) -> tuple[list[dict], dict[str, tuple[str, ...]], dict[str, tuple[str, ...]]]:
    rng = random.Random(seed)
    pages = list(bundle.pages)
    trail_title_lists = [
        [p["title"] for p in trail.get("pages", []) if p.get("title")]
        for trail in bundle.trails
    ]

    requests: list[dict] = []
    grounding_map: dict[str, tuple[str, ...]] = {}
    narrative_map: dict[str, tuple[str, ...]] = {}

    for example_type in GROUNDED_TYPES:
        for index in range(counts.get(example_type, 0)):
            k = min(PICKS_PER_TYPE[example_type], len(pages))
            chosen = rng.sample(pages, k) if k else []
            trail_titles = rng.choice(trail_title_lists) if (
                example_type == "curation" and trail_title_lists
            ) else []
            narratives = route_narratives(bundle, chosen)
            custom_id = f"{example_type}-{index:05d}"
            grounding_map[custom_id] = tuple(p.page_id for p in chosen)
            narrative_map[custom_id] = narratives
            requests.append(_request(custom_id, model, _prompt_for(
                example_type, chosen, bundle.profile, trail_titles, page_char_limit, narratives,
            )))

    # self: one narrated cluster per request; drawn last so the grounded
    # types above sample exactly as they did before this type existed.
    by_cluster: dict[int, list[PageRecord]] = {}
    for page in pages:
        cid = bundle.page_cluster.get(page.page_id)
        if cid is not None and cid in bundle.cluster_narratives:
            by_cluster.setdefault(cid, []).append(page)
    eligible = sorted(by_cluster)
    for index in range(counts.get("self", 0) if eligible else 0):
        cid = rng.choice(eligible)
        members = by_cluster[cid]
        chosen = rng.sample(members, min(PICKS_PER_TYPE["self"], len(members)))
        narratives = (bundle.cluster_narratives[cid],) + (
            (bundle.global_narrative,) if bundle.global_narrative else ()
        )
        custom_id = f"self-{index:05d}"
        grounding_map[custom_id] = tuple(p.page_id for p in chosen)
        narrative_map[custom_id] = narratives
        requests.append(_request(custom_id, model, _prompt_for(
            "self", chosen, bundle.profile, [], page_char_limit, narratives,
            label=bundle.cluster_labels.get(cid, "this area"),
        )))
    return requests, grounding_map, narrative_map


def parse_example(text: str) -> list[dict]:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.split("\n", 1)[1] if "\n" in cleaned else ""
        cleaned = cleaned.rsplit("```", 1)[0].strip()
    try:
        payload = json.loads(cleaned)
    except json.JSONDecodeError as error:
        raise ValueError(f"not valid JSON: {error}") from error
    messages = payload.get("messages") if isinstance(payload, dict) else None
    if not isinstance(messages, list) or not all(isinstance(m, dict) for m in messages):
        raise ValueError("missing or malformed messages array")
    return messages
```

- [ ] **Step 6: Run the prompt tests**

Run: `uv run pytest tests/test_synth_prompts.py tests/test_synthesize_config.py -v`
Expected: all PASS. (`tests/test_synthesize_cli.py` and `tests/test_pipeline_e2e.py` now fail on the 2-tuple unpack in `synthesize/cli.py` — Task 9 fixes them; do not touch the CLI here.)

- [ ] **Step 7: Commit**

```bash
git add personalised_agents/config.py config.yaml personalised_agents/synthesize/prompts.py tests/test_synth_prompts.py tests/test_synthesize_config.py
git commit -m "feat(synthesize): 30/25/20/15/10 mix, narrative routing, situated prompts, self type"
```

---

### Task 8: Scrubbing hard rule, `self` candidate type, exporter passthrough

**Files:**
- Modify: `personalised_agents/synthesize/validate.py`, `personalised_agents/synthesize/candidates.py`, `personalised_agents/export/exporter.py`, `personalised_agents/export/cli.py`
- Test: `tests/test_synth_validate.py`, `tests/test_candidates.py`, `tests/test_export.py`

**Interfaces:**
- Consumes: `digit_tokens`, `number_allowed` from `enrich/intent_validate.py` (Task 3).
- Produces:
  - `HARD` gains `"scrub"`.
  - `validate_example(example_type, messages, grounding, pages_by_id, *, narratives: Sequence[str] = ()) -> tuple[list[str], list[str]]` — the scrub rule runs for `example_type == "self"` and for any example with `narratives` attached: every digit-bearing token in the assistant turns must be a date or appear in the grounding pages' title/summary/text or in `narratives`. Names and addresses are not machine-checked here; the reviewed narratives are the only non-page source, and their own validator bounds them.
  - `EXAMPLE_TYPES` gains `"self"`.
  - `select(candidates, decisions, pages_by_id, *, vetoed_page_ids=(), narratives: Sequence[str] = ())` — passes `narratives` to `validate_example` when re-validating edits.
  - `export` CLI passes all effective narratives from the bundle.

- [ ] **Step 1: Write the failing validator tests**

Append to `tests/test_synth_validate.py` (it already defines `page`, `PAGES = {"aa": page()}` and `msgs(assistant)`; the page title is "Streaming Architecture Guide", summary "About streaming.", text "body" — no digits):

```python
def test_scrub_rejects_figures_absent_from_pages_and_narratives():
    answer = "The flat was listed at 450000 and the guide covers backpressure. " * 5
    hard, _ = validate_example("recall", msgs(answer), ["aa"], PAGES, narratives=("You are house hunting.",))
    assert "scrub" in hard
    # Without a narrative attached, recall is not scrubbed (unchanged behaviour).
    hard, _ = validate_example("recall", msgs(answer), ["aa"], PAGES)
    assert "scrub" not in hard


def test_scrub_allows_numbers_from_narratives_and_dates():
    answer = "The Streaming Architecture Guide came up 23 times since 2026-03, in short sessions. " * 4
    hard, _ = validate_example("self", msgs(answer), ["aa"], PAGES, narratives=("You returned 23 times.",))
    assert hard == []


def test_scrub_allows_numbers_present_in_the_grounding_page():
    pages = {"bb": page(url="https://docs.example.com/v2", title="Guide v2 (2019 edition)")}
    answer = "You keep going back to the Guide v2 from 2019, mostly skimming. " * 5
    hard, _ = validate_example("self", msgs(answer), ["bb"], pages)
    assert hard == []


def test_self_examples_are_always_scrubbed_and_need_grounding():
    hard, _ = validate_example("self", msgs("You spent 999 hours on this. " * 10), ["aa"], PAGES)
    assert "scrub" in hard
    hard, _ = validate_example("self", msgs("You read a lot about streaming. " * 10), [], PAGES)
    assert "no-grounding" in hard
```

- [ ] **Step 2: Run to verify failure**

Run: `uv run pytest tests/test_synth_validate.py -v -k scrub`
Expected: FAIL (`TypeError: unexpected keyword argument 'narratives'`).

- [ ] **Step 3: Implement the scrub rule**

In `personalised_agents/synthesize/validate.py`:

```python
from personalised_agents.enrich.intent_validate import digit_tokens, number_allowed

HARD = ("bad-shape", "unknown-grounding", "foreign-url", "no-grounding", "scrub")
```

Change the signature to:

```python
def validate_example(
    example_type: str,
    messages: Sequence[dict],
    grounding: Sequence[str],
    pages_by_id: dict[str, PageRecord],
    *,
    narratives: Sequence[str] = (),
) -> tuple[list[str], list[str]]:
```

After the foreign-url check (and its `if hard: return hard, flags`), add:

```python
    if example_type == "self" or narratives:
        source = " ".join(
            f"{pages_by_id[g].title} {pages_by_id[g].summary or ''} {pages_by_id[g].text or ''}"
            for g in grounding
        ) + " " + " ".join(narratives)
        allowed = digit_tokens(source)
        assistant_all = " ".join(
            str(m.get("content", "")) for m in messages if m.get("role") == "assistant"
        )
        if any(not number_allowed(t, allowed) for t in digit_tokens(assistant_all)):
            hard.append("scrub")
            return hard, flags
```

Update the module docstring: add a line "The scrub rule (self examples and any narrative-situated example): no figures beyond what the grounding pages and the reviewed narratives contain."

- [ ] **Step 4: `EXAMPLE_TYPES` and a candidates test**

In `personalised_agents/synthesize/candidates.py`: `EXAMPLE_TYPES = ("interest", "recall", "curation", "absorption", "self", "generic")`.

Append to `tests/test_candidates.py`:

```python
def test_self_is_a_known_example_type():
    from personalised_agents.synthesize.candidates import EXAMPLE_TYPES
    assert "self" in EXAMPLE_TYPES
```

- [ ] **Step 5: Exporter passthrough (failing test first)**

Append to `tests/test_export.py` (it already defines `PAGE`, `PAGES`, `msgs(answer)`, `decision(candidate, verdict, payload=...)`, `as_map(...)` and imports `make_candidate`, `select`):

```python
def test_edit_with_a_narrative_number_passes_when_narratives_are_supplied():
    candidate = make_candidate("self", msgs("Because you keep coming back to it. " * 8), [PAGE.page_id], [])
    edited = {"messages": msgs("You came back to the Guide 23 times. " * 8)}
    decisions = as_map(decision(candidate, "edit", payload=edited))
    bounced = select([candidate], decisions, PAGES)
    assert bounced.counts["bounced_edits"] == 1
    ok = select([candidate], decisions, PAGES, narratives=("You returned 23 times.",))
    assert ok.counts["edited"] == 1
```

Run: `uv run pytest tests/test_export.py -v -k narrative_number` → FAIL (`unexpected keyword argument 'narratives'`).

In `personalised_agents/export/exporter.py`, add `narratives: Sequence[str] = ()` as a keyword-only parameter of `select` and pass `narratives=narratives` to the `validate_example` call.

In `personalised_agents/export/cli.py`, after `veto_ids = ...`:

```python
    narratives = list(bundle.cluster_narratives.values())
    if bundle.global_narrative:
        narratives.append(bundle.global_narrative)
```

and call `select(candidates, decisions, pages_by_id, vetoed_page_ids=veto_ids, narratives=narratives)`.

- [ ] **Step 6: Run the tests**

Run: `uv run pytest tests/test_synth_validate.py tests/test_candidates.py tests/test_export.py -v`
Expected: all PASS.

- [ ] **Step 7: Commit**

```bash
git add personalised_agents/synthesize/validate.py personalised_agents/synthesize/candidates.py personalised_agents/export/exporter.py personalised_agents/export/cli.py tests/test_synth_validate.py tests/test_candidates.py tests/test_export.py
git commit -m "feat(synthesize): scrub hard rule for narrative-situated and self examples"
```

---

### Task 9: `synthesize` CLI — intent gate, narrative wiring, messaging; e2e

**Files:**
- Modify: `personalised_agents/synthesize/cli.py`
- Test: `tests/test_synthesize_cli.py`, `tests/test_pipeline_e2e.py`

**Interfaces:**
- Consumes: `build_requests` 3-tuple (Task 7), `validate_example(..., narratives=)` (Task 8), `read_intent`, `undecided_intent` (Task 2), `load_effective_decisions`.
- Produces: `synthesize` exits 1 with `"<n> intent records are undecided; review them first: personalised-agents curate (intent tab)."` on stderr when any record is undecided. Prints a fresh-review-pass notice when narratives are attached and a skip notice when `self` was requested but no narrative exists.

- [ ] **Step 1: Update and extend the CLI tests (fail first)**

In `tests/test_synthesize_cli.py`:

- In `test_writes_candidates_holdout_and_rejects` change the comment and count: 20 examples → interest 6, recall 5, curation 4, absorption 3, self 2; no narratives so self is skipped → 18 requests, 1 junk reject → 17, + 2 generic = **19**. Replace `assert len(candidates) == 21` with `assert len(candidates) == 19`.

Append:

```python
from personalised_agents.curate.store import Decision, append_decision
from personalised_agents.enrich.clusters import Cluster, write_clusters
from personalised_agents.enrich.intent import IntentRecord, write_intent


def add_intent(corpus_dir, decisions_path, verdict):
    from personalised_agents.enrich.fetch import load_pages
    ids = tuple(p.page_id for p in load_pages(corpus_dir / "pages"))
    write_clusters([Cluster(cluster_id=0, label="Guides", page_ids=ids, top_domains=("docs.example.com",), size=len(ids))], corpus_dir / "clusters.json")
    record = IntentRecord(intent_id="7" * 64, kind="cluster", cluster_id=0, label="Guides", active=True,
                          since="2026-06", stage="exploring", narrative="You keep reading guides [repeat visits].",
                          evidence_tags=("repeat visits",))
    write_intent([record], corpus_dir / "intent.jsonl")
    if verdict:
        append_decision(decisions_path, Decision(item_id=record.intent_id, mode="intent", verdict=verdict, ts="t"))


def test_undecided_intent_blocks_synthesize(tmp_path, corpus, capsys):
    add_intent(corpus, tmp_path / "decisions.jsonl", verdict=None)
    assert main(args(tmp_path, corpus)) == 1
    err = capsys.readouterr().err
    assert "1 intent record" in err and "intent tab" in err
    assert not (tmp_path / "sft_candidates.jsonl").exists()


def test_kept_intent_enables_self_examples_and_announces_fresh_review(tmp_path, corpus, capsys):
    add_intent(corpus, tmp_path / "decisions.jsonl", verdict="keep")
    assert main(args(tmp_path, corpus)) == 0
    candidates = read_candidates(tmp_path / "sft_candidates.jsonl")
    assert [c.example_type for c in candidates].count("self") == 2
    assert "fresh review pass" in capsys.readouterr().out


def test_self_skip_is_announced_without_narratives(tmp_path, corpus, capsys):
    assert main(args(tmp_path, corpus)) == 0
    assert "self examples skipped" in capsys.readouterr().out
```

Run: `uv run pytest tests/test_synthesize_cli.py -v` → FAIL (unpack error / missing messages).

- [ ] **Step 2: Wire the CLI**

In `personalised_agents/synthesize/cli.py`:

Add imports:

```python
from personalised_agents.curate.store import load_effective_decisions
from personalised_agents.enrich.intent import read_intent, undecided_intent
```

Insert the gate immediately after the `if not bundle.pages:` check and BEFORE `write_holdout(...)`, so a refusal writes nothing:

```python
    undecided = undecided_intent(
        read_intent(corpus_dir / "intent.jsonl"), load_effective_decisions(args.decisions)
    )
    if undecided:
        print(
            f"{len(undecided)} intent record{'s are' if len(undecided) != 1 else ' is'} undecided; "
            "review them first: personalised-agents curate (intent tab).",
            file=sys.stderr,
        )
        return 1
```

Replace the request build + messaging:

```python
    counts = mix_counts(synth.total_examples, synth)
    requests, grounding_map, narrative_map = build_requests(
        bundle, counts,
        model=synth.synthesis_model, page_char_limit=synth.page_char_limit, seed=synth.seed,
    )
    situated = sum(1 for n in narrative_map.values() if n)
    if situated:
        print(
            f"Intent narratives attached to {situated} of {len(requests)} requests "
            f"({len(bundle.cluster_narratives)} cluster + {'1' if bundle.global_narrative else '0'} global). "
            "Regenerated examples get new ids, so this is a fresh review pass."
        )
    if counts.get("self", 0) and not any(cid.startswith("self-") for cid in grounding_map):
        print("No effective intent narratives: self examples skipped (run enrich --intent, then review the intent tab).")
    print(f"Submitting {len(requests)} generation requests...")
```

And in the processing loop pass narratives to the validator:

```python
            hard, flags = validate_example(
                example_type, messages, grounding, pages_by_id,
                narratives=narrative_map.get(custom_id, ()),
            )
```

- [ ] **Step 3: Extend the e2e test**

In `tests/test_pipeline_e2e.py`, in the `world` fixture after writing `profile.md`, add clusters + a kept intent record so the synthetic run exercises routing and `self`:

```python
    from personalised_agents.curate.store import Decision, append_decision
    from personalised_agents.enrich.clusters import Cluster, write_clusters
    from personalised_agents.enrich.fetch import load_pages
    from personalised_agents.enrich.intent import IntentRecord, write_intent

    ids = tuple(p.page_id for p in load_pages(corpus / "pages"))
    write_clusters([Cluster(cluster_id=0, label="Guides", page_ids=ids, top_domains=("docs.example.com",), size=len(ids))], corpus / "clusters.json")
    record = IntentRecord(intent_id="7" * 64, kind="cluster", cluster_id=0, label="Guides", active=True,
                          since="2026-06", stage="exploring", narrative="You keep reading guides [repeat visits].",
                          evidence_tags=("repeat visits",))
    write_intent([record], corpus / "intent.jsonl")
    append_decision(tmp_path / "decisions.jsonl", Decision(item_id=record.intent_id, mode="intent", verdict="keep", ts="t"))
```

and in `test_full_synthetic_pipeline` after `assert candidates` add `assert any(c.example_type == "self" for c in candidates)`.

- [ ] **Step 4: Run the whole Python suite**

Run: `uv run pytest -q`
Expected: all PASS.

- [ ] **Step 5: Commit**

```bash
git add personalised_agents/synthesize/cli.py tests/test_synthesize_cli.py tests/test_pipeline_e2e.py
git commit -m "feat(synthesize): refuse on undecided intent; route narratives; announce fresh review"
```

---

### Task 10: Curate server — intent queue and decision validation

**Files:**
- Modify: `web/server/queue.ts`, `web/server/app.ts`
- Test: `web/test/queue.test.ts`, `web/test/intent-api.test.ts` (create)

**Interfaces:**
- Consumes: `data/corpus/intent.jsonl` records (Task 2 shape; `intent_id` is the item id), `loadEffectiveDecisions`.
- Produces:
  - `export interface IntentItem { item_id: string; kind: string; cluster_id: number | null; label: string; active: boolean; since: string; stage: string; narrative: string; evidence_tags: string[] }`
  - `intentQueue(dataDir: string): { items: IntentItem[]; decided: number; total: number }` — file order preserved (clusters, then global); missing file → empty.
  - `GET /api/queue/intent`; `POST /api/decisions` accepts `mode: "intent"` with verdicts `keep | edit | reject | undecided`; `edit` requires `payload.narrative` (non-empty string) and is persisted as exactly `{ narrative }`; `reject` needs no reason for `intent` (reason, if present, must be a string). Examples-mode rules are unchanged.

- [ ] **Step 1: Write the failing queue test**

In `web/test/queue.test.ts`, extend the existing import to `import { domainsQueue, examplesQueue, intentQueue, pagesQueue } from "../server/queue";` and append:

```ts
describe("intentQueue", () => {
  function writeIntent(records: object[]) {
    mkdirSync(join(dataDir, "corpus"), { recursive: true });
    writeFileSync(
      join(dataDir, "corpus", "intent.jsonl"),
      records.map((r) => JSON.stringify(r)).join("\n") + "\n",
    );
  }
  const rec = (id: string, kind = "cluster", cluster_id: number | null = 0) => ({
    intent_id: id, kind, cluster_id, label: "Guides", active: true, since: "2026-06",
    stage: "exploring", narrative: "You keep reading guides [repeat visits].",
    evidence_tags: ["repeat visits"],
  });

  test("missing file yields an empty queue", () => {
    expect(intentQueue(dataDir)).toEqual({ items: [], decided: 0, total: 0 });
  });

  test("records become items in file order; intent decisions count as decided", () => {
    writeIntent([rec("1".repeat(64)), rec("2".repeat(64), "global", null)]);
    appendDecision(join(dataDir, "decisions.jsonl"), {
      item_id: "1".repeat(64), mode: "intent", verdict: "keep", ts: "2026-09-01T00:00:00+00:00",
    });
    const queue = intentQueue(dataDir);
    expect(queue.items.map((i) => i.item_id)).toEqual(["2".repeat(64)]);
    expect(queue.items[0].kind).toBe("global");
    expect(queue.items[0].evidence_tags).toEqual(["repeat visits"]);
    expect(queue.decided).toBe(1);
    expect(queue.total).toBe(2);
  });

  test("a decision in another mode does not decide an intent record", () => {
    writeIntent([rec("1".repeat(64))]);
    appendDecision(join(dataDir, "decisions.jsonl"), {
      item_id: "1".repeat(64), mode: "examples", verdict: "keep", ts: "2026-09-01T00:00:00+00:00",
    });
    expect(intentQueue(dataDir).items.length).toBe(1);
  });
});
```

- [ ] **Step 2: Write the failing API test**

Create `web/test/intent-api.test.ts`:

```ts
import { mkdirSync, mkdtempSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { beforeEach, describe, expect, test } from "vitest";
import { makeApp } from "../server/app";
import { loadEffectiveDecisions } from "../server/store";

const TOKEN = "sekret";
const ID = "5".repeat(64);
let dataDir: string;

const req = (path: string, init: RequestInit = {}) =>
  new Request(`http://127.0.0.1${path}`, {
    ...init,
    headers: { Host: "127.0.0.1", "X-Curate-Token": TOKEN, ...(init.headers ?? {}) },
  });

beforeEach(() => {
  dataDir = mkdtempSync(join(tmpdir(), "curate-intent-"));
  mkdirSync(join(dataDir, "corpus"), { recursive: true });
  writeFileSync(
    join(dataDir, "corpus", "intent.jsonl"),
    JSON.stringify({
      intent_id: ID, kind: "cluster", cluster_id: 0, label: "Guides", active: true, since: "2026-06",
      stage: "exploring", narrative: "You keep reading guides [repeat visits].", evidence_tags: ["repeat visits"],
    }) + "\n",
  );
});

describe("intent decisions", () => {
  const post = (app: ReturnType<typeof makeApp>, body: unknown) =>
    app.request(req("/api/decisions", {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
    }));
  const base = { item_id: ID, mode: "intent", ts: "2026-09-01T00:00:00+00:00" };

  test("queue route responds with the record", async () => {
    const app = makeApp({ dataDir, token: TOKEN });
    const res = await app.request(req("/api/queue/intent"));
    expect(res.status).toBe(200);
    expect((await res.json()).items[0].label).toBe("Guides");
  });

  test("keep and reject (no reason needed) are accepted; veto is not", async () => {
    const app = makeApp({ dataDir, token: TOKEN });
    expect((await post(app, { decisions: [{ ...base, verdict: "keep" }] })).status).toBe(200);
    expect((await post(app, { decisions: [{ ...base, verdict: "reject" }] })).status).toBe(200);
    expect((await post(app, { decisions: [{ ...base, verdict: "veto" }] })).status).toBe(400);
  });

  test("edit requires a non-empty narrative and is persisted stripped", async () => {
    const app = makeApp({ dataDir, token: TOKEN });
    expect((await post(app, { decisions: [{ ...base, verdict: "edit" }] })).status).toBe(400);
    expect((await post(app, { decisions: [{ ...base, verdict: "edit", payload: { narrative: "   " } }] })).status).toBe(400);
    expect((await post(app, { decisions: [{ ...base, verdict: "edit", payload: { messages: [] } }] })).status).toBe(400);
    expect(
      (await post(app, { decisions: [{ ...base, verdict: "edit", payload: { narrative: "Edited.", smuggled: 1 } }] })).status,
    ).toBe(200);
    const stored = loadEffectiveDecisions(join(dataDir, "decisions.jsonl"));
    expect(stored.get(ID)?.payload).toEqual({ narrative: "Edited." });
  });

  test("examples mode still requires a coded reject reason", async () => {
    const app = makeApp({ dataDir, token: TOKEN });
    expect((await post(app, { decisions: [{ ...base, mode: "examples", verdict: "reject" }] })).status).toBe(400);
  });
});
```

- [ ] **Step 3: Run to verify failure**

Run: `cd web && npx vitest run test/queue.test.ts test/intent-api.test.ts`
Expected: FAIL (`intentQueue` not exported; 404/400 responses).

- [ ] **Step 4: Implement the queue**

Append to `web/server/queue.ts`:

```ts
export interface IntentItem {
  item_id: string;
  kind: string;
  cluster_id: number | null;
  label: string;
  active: boolean;
  since: string;
  stage: string;
  narrative: string;
  evidence_tags: string[];
}

export function intentQueue(dataDir: string) {
  const path = join(dataDir, "corpus", "intent.jsonl");
  if (!existsSync(path)) return { items: [] as IntentItem[], decided: 0, total: 0 };
  const effective = loadEffectiveDecisions(decisionsPath(dataDir));
  const items: IntentItem[] = [];
  let decided = 0;
  let total = 0;
  for (const line of readFileSync(path, "utf8").split("\n")) {
    if (!line.trim()) continue;
    const r = JSON.parse(line);
    total += 1;
    const decision = effective.get(r.intent_id);
    if (decision && decision.mode === "intent") {
      decided += 1;
      continue;
    }
    items.push({
      item_id: r.intent_id, kind: r.kind, cluster_id: r.cluster_id ?? null, label: r.label ?? "",
      active: Boolean(r.active), since: r.since ?? "", stage: r.stage ?? "",
      narrative: r.narrative ?? "", evidence_tags: Array.isArray(r.evidence_tags) ? r.evidence_tags : [],
    });
  }
  return { items, decided, total };
}
```

- [ ] **Step 5: Implement the app changes**

In `web/server/app.ts`:

Import `intentQueue` alongside the others. Add to `REVIEW_VERDICTS`:

```ts
  intent: new Set(["keep", "edit", "reject", "undecided"]),
```

Replace the `edit`/`reject` branches of `validDecision` with mode-aware checks:

```ts
  if (x.verdict === "edit") {
    const payload = x.payload as Record<string, unknown> | undefined;
    if (x.mode === "intent") {
      return typeof payload?.narrative === "string" && payload.narrative.trim().length > 0;
    }
    const messages = payload?.messages;
    return (
      Array.isArray(messages) && messages.length > 0 &&
      messages.every(
        (m) => typeof m === "object" && m !== null &&
          typeof (m as Record<string, unknown>).role === "string" &&
          typeof (m as Record<string, unknown>).content === "string",
      )
    );
  }
  if (x.verdict === "reject") {
    if (x.mode === "intent") return x.reason === undefined || x.reason === null || typeof x.reason === "string";
    if (typeof x.reason !== "string" || !x.reason.trim()) return false;
    return REASON_CODES.has(x.reason.split(":")[0].trim());
  }
  return true;
```

Add the route: `if (mode === "intent") return c.json(intentQueue(dataDir));`

In the persistence loop, make the payload pick mode-aware:

```ts
      const payload = d.verdict === "edit"
        ? d.mode === "intent"
          ? { narrative: (d.payload as { narrative: string }).narrative }
          : {
              messages: (d.payload as { messages: { role: string; content: string }[] }).messages.map(
                (m) => ({ role: m.role, content: m.content }),
              ),
            }
        : d.payload ?? null;
```

- [ ] **Step 6: Run the web tests**

Run: `cd web && npx vitest run`
Expected: all PASS.

- [ ] **Step 7: Commit**

```bash
git add web/server/queue.ts web/server/app.ts web/test/queue.test.ts web/test/intent-api.test.ts
git commit -m "feat(curate): intent queue and intent decision validation"
```

---

### Task 11: Curate UI — the intent tab

**Files:**
- Create: `web/src/IntentMode.tsx`
- Modify: `web/src/App.tsx`, `web/src/styles.css`
- Test: `web/test/intent-mode.test.tsx` (create)

**Interfaces:**
- Consumes: `useReview(mode)` (`current`, `verdict(v, opts)`, `flush()`, `skip()`, `undo()`, `position`, `total`), `guardedKey`, queue items from Task 10.
- Produces: `IntentMode({ review })`; `Mode` union gains `"intent"`; tabs render `domains · pages · examples · intent`. Keys: `k` keep, `e` edit (textarea over the narrative; save posts `verdict: "edit", payload: { narrative }`), `r` reject (no reason panel), `s` skip, `u` undo; all keys no-op while the edit panel is open. Evidence tags render as muted inline notes (`<span class="tag">`).

- [ ] **Step 1: Write the failing UI test**

Create `web/test/intent-mode.test.tsx`:

```tsx
// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, expect, test, vi } from "vitest";
import { App } from "../src/App";

const ITEM = {
  item_id: "9".repeat(64),
  kind: "cluster",
  cluster_id: 0,
  label: "Coastal guides",
  active: true,
  since: "2026-06",
  stage: "evaluating",
  narrative: "You keep returning to coastal guides [repeat visits: 23]. Sessions are short [median dwell: 90s]. Interest is rising [rising since 2026-06].",
  evidence_tags: ["repeat visits: 23", "median dwell: 90s", "rising since 2026-06"],
};

let posted: any[];

beforeEach(() => {
  posted = [];
  localStorage.clear();
  vi.stubGlobal("fetch", vi.fn(async (url: string, init?: RequestInit) => {
    if (String(url).includes("/api/queue/intent")) {
      return new Response(JSON.stringify({ items: [ITEM], decided: 1, total: 2 }), { status: 200 });
    }
    if (String(url).includes("/api/queue/")) {
      return new Response(JSON.stringify({ items: [], decided: 0, total: 0 }), { status: 200 });
    }
    if (String(url).includes("/api/decisions")) {
      posted.push(JSON.parse(String(init!.body)));
      return new Response(JSON.stringify({ appended: 1 }), { status: 200 });
    }
    throw new Error(`unexpected fetch ${url}`);
  }));
});

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

async function openIntent() {
  render(<App />);
  fireEvent.click(await screen.findByRole("button", { name: "intent" }));
  await waitFor(() => screen.getByText("Coastal guides"));
}

test("intent tab shows label, chips and muted evidence tags", async () => {
  await openIntent();
  expect(screen.getByText("evaluating")).toBeTruthy();
  expect(screen.getByText(/since 2026-06/)).toBeTruthy();
  const tag = screen.getByText("[repeat visits: 23]");
  expect(tag.className).toContain("tag");
  expect(screen.getByText(/1 \/ 2/)).toBeTruthy();
});

test("k records a keep in intent mode", async () => {
  await openIntent();
  fireEvent.keyDown(window, { key: "k" });
  await waitFor(() => screen.getByText(/all done/i));
  window.dispatchEvent(new Event("pagehide"));
  await waitFor(() => expect(posted.length).toBe(1));
  expect(posted[0].decisions[0]).toMatchObject({ item_id: ITEM.item_id, mode: "intent", verdict: "keep" });
});

test("e opens a textarea over the narrative and save posts the edited narrative", async () => {
  await openIntent();
  fireEvent.keyDown(window, { key: "e" });
  const textarea = (await screen.findByRole("textbox")) as HTMLTextAreaElement;
  expect(textarea.value).toBe(ITEM.narrative);
  fireEvent.change(textarea, { target: { value: "You are weighing a coastal move." } });
  // keys are suppressed while the panel is open
  fireEvent.keyDown(window, { key: "k" });
  expect(posted.length).toBe(0);
  fireEvent.click(screen.getByText("save edit"));
  await waitFor(() => expect(posted.length).toBe(1));
  expect(posted[0].decisions[0]).toMatchObject({
    mode: "intent", verdict: "edit", payload: { narrative: "You are weighing a coastal move." },
  });
});

test("r records a reject without a reason panel", async () => {
  await openIntent();
  fireEvent.keyDown(window, { key: "r" });
  await waitFor(() => screen.getByText(/all done/i));
  window.dispatchEvent(new Event("pagehide"));
  await waitFor(() => expect(posted.length).toBe(1));
  expect(posted[0].decisions[0]).toMatchObject({ mode: "intent", verdict: "reject" });
  expect(posted[0].decisions[0].reason).toBeUndefined();
});
```

- [ ] **Step 2: Run to verify failure**

Run: `cd web && npx vitest run test/intent-mode.test.tsx`
Expected: FAIL (no `intent` tab button).

- [ ] **Step 3: Implement `IntentMode.tsx`**

Create `web/src/IntentMode.tsx`:

```tsx
import { useEffect, useState } from "react";
import { guardedKey } from "./keys";
import type { useReview } from "./useReview";

interface IntentItem {
  kind: string;
  cluster_id: number | null;
  label: string;
  active: boolean;
  since: string;
  stage: string;
  narrative: string;
  evidence_tags: string[];
}

// Evidence tags stay inline (they are the grounding) but rendered muted.
function renderTagged(text: string) {
  return text.split(/(\[[^\]]*\])/).map((part, index) =>
    part.startsWith("[") && part.endsWith("]")
      ? <span key={index} className="tag">{part}</span>
      : <span key={index}>{part}</span>,
  );
}

export function IntentMode({ review }: { review: ReturnType<typeof useReview> }) {
  const [panel, setPanel] = useState<"none" | "edit">("none");
  const [draft, setDraft] = useState("");
  const item = review.current as unknown as IntentItem | undefined;

  useEffect(() => {
    // intent mode owns k/e/r/s/u itself (App's shared handler no-ops for
    // this mode) so every key is suppressed while the edit panel is open.
    const onKey = guardedKey((key) => {
      if (!item || panel !== "none") return;
      if (key === "k") review.verdict("keep");
      else if (key === "e") {
        setDraft(item.narrative);
        setPanel("edit");
      } else if (key === "r") review.verdict("reject");
      else if (key === "s") review.skip();
      else if (key === "u") review.undo();
    });
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [item, panel, review]);

  useEffect(() => {
    setPanel("none");
  }, [review.position]);

  if (!item) {
    return review.total === 0 ? (
      <p className="meta">nothing to review — run enrich --intent first</p>
    ) : (
      <p className="done">all done — every intent record is decided</p>
    );
  }

  const saveEdit = () => {
    const narrative = draft.trim();
    if (!narrative) return;
    review.verdict("edit", { payload: { narrative } });
    review.flush();
    setPanel("none");
  };

  return (
    <div className="card">
      <h2>{item.label}</h2>
      <p className="meta">
        <span className="chip">{item.kind}</span>
        <span className="chip">{item.active ? "active" : "inactive"}</span>
        <span className="chip">{item.stage}</span>
        <span className="chip">since {item.since}</span>
      </p>
      {panel === "edit" ? (
        <div>
          <textarea value={draft} onChange={(e) => setDraft(e.target.value)} rows={6} style={{ width: "100%" }} />
          <p>
            <button onClick={saveEdit}>save edit</button>{" "}
            <button onClick={() => setPanel("none")}>cancel</button>
          </p>
        </div>
      ) : (
        <p className="narrative">{renderTagged(item.narrative)}</p>
      )}
      <p className="keys">
        <kbd>k</kbd> keep · <kbd>e</kbd> edit · <kbd>r</kbd> reject · <kbd>s</kbd> skip · <kbd>u</kbd> undo
      </p>
    </div>
  );
}
```

- [ ] **Step 4: Wire `App.tsx` and styles**

In `web/src/App.tsx`:

- `import { IntentMode } from "./IntentMode";`
- `export type Mode = "domains" | "pages" | "examples" | "intent";`
- tabs: `(["domains", "pages", "examples", "intent"] as Mode[])`
- key ownership: change `if (mode === "examples") return;` to `if (mode === "examples" || mode === "intent") return;` and extend the comment: "examples and intent modes own all of their keys themselves".
- render: add a branch `mode === "intent" ? <IntentMode review={review} /> :` before the `ExamplesMode` fallback.

Append to `web/src/styles.css`:

```css
.narrative { margin-top: 0.8rem; line-height: 1.5; }
.tag { color: #999; font-size: 0.8em; }
.chip { display: inline-block; border: 1px solid #ccc; border-radius: 999px; padding: 0 0.6rem; margin-right: 0.4rem; font-size: 0.8rem; }
```

- [ ] **Step 5: Run the web suite and the type check**

Run: `cd web && npx vitest run && npm run build`
Expected: all tests PASS; `tsc --noEmit` and `vite build` succeed.

- [ ] **Step 6: Commit**

```bash
git add web/src/IntentMode.tsx web/src/App.tsx web/src/styles.css web/test/intent-mode.test.tsx
git commit -m "feat(curate): intent tab (keep / edit narrative / reject)"
```

---

### Task 12: Documentation and full verification

**Files:**
- Modify: `README.md`, `docs/superpowers/specs/2026-08-30-curation-tool-design.md` (one line), `tests/test_repo_hygiene.py`

**Interfaces:** none new. This task documents what Tasks 1–11 built and proves the whole tree is green.

- [ ] **Step 1: Write the failing hygiene test**

Append to `tests/test_repo_hygiene.py`:

```python
def test_readme_documents_the_intent_step():
    readme = (REPO / "README.md").read_text()
    assert "enrich --intent" in readme
    assert "intent tab" in readme
    assert "--recluster" in readme
```

Run: `uv run pytest tests/test_repo_hygiene.py -v` → FAIL.

- [ ] **Step 2: Update the README**

In `README.md`, after the paragraph that ends "Cost: roughly single-digit dollars for 1,500 page summaries on Haiku at batch pricing." insert:

```markdown
`enrich --confirmed` also writes `data/corpus/clusters.json` (interest
cluster membership). A corpus built before that file existed needs one
cheap pass — no fetching, no summarising, only cluster labels:

    uv run personalised-agents enrich --recluster

Stage 2¾ — the intent layer (optional but recommended; it is what lets the
model reason about *why* you read, not just what):

    uv run personalised-agents enrich --intent

For every interest cluster this assembles an evidence bundle (top pages,
trails, dwell, dates, trend) and asks `claude-sonnet-5` for a 3–6 sentence
narrative in which every sentence carries an evidence tag. A validator
rejects untagged or underivable sentences and any figure the evidence does
not contain. Review the narratives in the **intent tab** of
`personalised-agents curate` (`k` keep · `e` edit · `r` reject); then run
`enrich --intent` once more to add the global "what you're up to right now"
card, built only from the narratives you kept, and review that too.
`synthesize` refuses to run while any intent card is undecided: these
narratives are embedded in the training examples uploaded to Together AI.
```

In the Stage 3 paragraph, replace "About 10% generic instruction data" sentence group with:

```markdown
The mix is interest 30% / recall 25% / curation 20% / absorption 15% /
self-model 10% ("why do I keep reading about X?", answered from your reviewed
narratives), plus about 10% generic instruction data (databricks-dolly-15k)
to protect general ability. ~10% of your corpus is held out for evaluation
and never used in training examples. Each grounded example sees only the
narratives for the clusters its pages belong to, verbatim; re-running
synthesize after adopting intent regenerates the examples, so expect a fresh
review pass in the examples tab.
```

Update the "What leaves your machine" bullets: after the Anthropic bullet note that intent narratives are generated from aggregate behavioural statistics and kept pages, and after the Together bullet note that the uploaded dataset embeds the narratives you kept or edited.

In `docs/superpowers/specs/2026-08-30-curation-tool-design.md` line 11 ("Five modes:") change to "Six modes (the sixth, `intent`, is specified in `2026-09-06-intent-layer-design.md`):".

- [ ] **Step 3: Run everything**

Run:

```bash
uv run pytest -q
cd web && npx vitest run && npm run build && cd ..
```

Expected: all green.

- [ ] **Step 4: Commit**

```bash
git add README.md docs/superpowers/specs/2026-08-30-curation-tool-design.md tests/test_repo_hygiene.py
git commit -m "docs: intent layer — recluster, enrich --intent, intent tab, new mix"
```

---

## After the plan

Operational sequence on real data (not part of the tasks; needs `ANTHROPIC_API_KEY`):

1. `uv run personalised-agents enrich --recluster` — writes `clusters.json` (labels only: ~12 Opus calls).
2. `uv run personalised-agents enrich --intent` — ~12 Sonnet calls; review the intent tab.
3. `uv run personalised-agents enrich --intent` — adds the global card; review it.
4. `uv run personalised-agents synthesize` — fresh candidates; examples-tab review; `export`.
