# Extract & Foundations Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Stand up the `personalised-agents` repo and ship Stage 1 — a CLI that reads local browser history databases into a normalized, session-annotated `data/history.jsonl`.

**Architecture:** A `uv`-managed Python package. Per-browser readers each turn a copied-to-temp SQLite database into a flat list of `Visit` records; a shared sessioniser assigns session IDs and dwell estimates by 30-minute gap; an aggregator collapses visits into one `HistoryRecord` per URL with index-aligned parallel arrays; a thin argparse CLI wires it together and prints a per-browser summary. Readers never touch the live browser DB and never see config — they take a path and return records, which keeps them unit-testable against synthetic fixture databases.

**Tech Stack:** Python 3.12 (`uv`), stdlib `sqlite3`/`argparse`/`dataclasses`, `PyYAML` for config, `pytest` for tests. No network calls anywhere in this plan.

**Spec:** `docs/superpowers/specs/2026-08-30-personalised-agents-design.md`

## Plan Series

The spec's five stages are five subsystems; each gets its own plan so each lands as working software.

1. **This plan** — foundations + Stage 1 (extract).
2. Stage 2 (enrich: privacy filter, review gate, fetch, summaries, profile).
3. Stage 3 (synthesize + validation).
4. Stage 4 (train on Together AI).
5. Stage 5 (evaluate: three arms, fixed set + daily blind usage).

Do not start plan 2 until this plan's tasks are all checked off.

## Global Constraints

Copied from the spec; every task's requirements implicitly include these.

- Python, managed with `uv`. Pin the interpreter with `uv python pin 3.12`; `requires-python = ">=3.11"`.
- Secrets (`ANTHROPIC_API_KEY`, `TOGETHER_API_KEY`) come from environment variables only. Never read a secret from `config.yaml`, never write one to disk, never log one.
- `config.yaml` holds all knobs and no secrets.
- `data/` is gitignored from the first commit; `.gitignore` also covers `*.jsonl`, `*History*`, `*.db` anywhere in the tree.
- No personal data, example outputs, or real domains in committed code, tests, or docs. Fixtures are synthetic — use `example.com`, `example.org`, `test.invalid` only.
- MIT license.
- No API calls in CI. This plan makes no network calls at all.
- Browser history databases are copied to a temp location before reading; the live file is opened read-only or not at all.

## File Structure

| File | Responsibility |
|------|----------------|
| `pyproject.toml` | Package metadata, deps, `personalised-agents` console script, pytest config |
| `.python-version` | Interpreter pin written by `uv python pin` |
| `.gitignore` | Privacy-critical ignore rules |
| `LICENSE` | MIT |
| `README.md` | What leaves your machine, when, to whom; per-stage cost estimates |
| `config.yaml` | All knobs, no secrets |
| `personalised_agents/__init__.py` | Package marker, `__version__` |
| `personalised_agents/config.py` | `load_config`, `require_env` |
| `personalised_agents/cli.py` | Top-level subcommand dispatcher |
| `personalised_agents/extract/__init__.py` | Package marker |
| `personalised_agents/extract/timestamps.py` | Browser epoch → aware UTC `datetime` |
| `personalised_agents/extract/records.py` | `Visit`, `HistoryRecord`, JSONL read/write |
| `personalised_agents/extract/sessions.py` | Session grouping + dwell estimation |
| `personalised_agents/extract/dbcopy.py` | Safe copy of a locked browser DB to temp |
| `personalised_agents/extract/chromium.py` | Chrome/Arc/Brave/Edge reader |
| `personalised_agents/extract/firefox.py` | Firefox reader |
| `personalised_agents/extract/safari.py` | Safari reader |
| `personalised_agents/extract/discovery.py` | Per-platform profile path detection |
| `personalised_agents/extract/takeout.py` | Google Takeout JSON merge |
| `personalised_agents/extract/pipeline.py` | Aggregation of visits → records, per-browser summary |
| `tests/fixtures/synthetic_db.py` | Builders for synthetic Chromium/Firefox/Safari DBs |
| `tests/test_*.py` | One test module per source module |

### Record schema resolution

The spec lists `session_id` on the record. A record is one URL, and one URL can be visited across many sessions, so a singular field would be lossy. Resolution: `HistoryRecord` carries **index-aligned parallel arrays** — `visit_times[i]`, `session_ids[i]`, and `dwell_seconds[i]` all describe the same visit. This preserves per-visit session membership and ordering, which is exactly what Stage 2's trails need. Keep this invariant; downstream stages depend on it.

---

### Task 1: Repo foundations

**Files:**
- Create: `pyproject.toml`, `.python-version`, `.gitignore`, `LICENSE`, `README.md`, `personalised_agents/__init__.py`, `personalised_agents/cli.py`
- Test: `tests/test_repo_hygiene.py`, `tests/test_cli.py`

**Interfaces:**
- Consumes: nothing.
- Produces: `personalised_agents.__version__: str`; `personalised_agents.cli.main(argv: list[str] | None = None) -> int` — returns a process exit code, does not call `sys.exit` itself.

- [ ] **Step 1: Initialise the project**

```bash
cd /Users/iraklipopkhadze/Desktop/personalised-agents
uv init --package --name personalised-agents --python 3.12 --no-workspace --vcs none
uv python pin 3.12
uv add pyyaml
uv add --dev pytest
```

If `uv init` refuses because the directory is non-empty, create `pyproject.toml` by hand with the content from Step 3 and run only the `uv python pin` and `uv add` commands.

- [ ] **Step 2: Write the failing tests**

`tests/test_repo_hygiene.py`:

```python
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def test_gitignore_covers_personal_data():
    patterns = {
        line.strip()
        for line in (REPO / ".gitignore").read_text().splitlines()
        if line.strip() and not line.startswith("#")
    }
    for required in ("data/", "*.jsonl", "*.db", "*History*"):
        assert required in patterns, f"missing .gitignore rule: {required}"


def test_license_is_mit():
    assert "MIT License" in (REPO / "LICENSE").read_text()


def test_readme_documents_what_leaves_the_machine():
    readme = (REPO / "README.md").read_text().lower()
    assert "what leaves your machine" in readme
    assert "anthropic" in readme
    assert "together" in readme
```

`tests/test_cli.py`:

```python
import pytest

from personalised_agents import __version__
from personalised_agents.cli import main


def test_version_is_set():
    assert __version__


def test_no_args_prints_usage_and_fails(capsys):
    assert main([]) == 2
    assert "usage" in capsys.readouterr().err.lower()


def test_unknown_command_exits_nonzero():
    with pytest.raises(SystemExit) as exc:
        main(["nonsense"])
    assert exc.value.code != 0
```

- [ ] **Step 3: Run the tests to verify they fail**

Run: `uv run pytest tests/ -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'personalised_agents.cli'` and `FileNotFoundError` for `.gitignore`.

- [ ] **Step 4: Write the minimal implementation**

`.gitignore`:

```gitignore
# Personal data never enters the repo.
data/
*.jsonl
*.db
*.sqlite
*.sqlite3
*History*
.venv/
__pycache__/
*.pyc
.pytest_cache/
```

`LICENSE`: the standard MIT License text, copyright holder `personalised-agents contributors`, year 2026.

`README.md`:

```markdown
# personalised-agents

Turn your own browser history into a personalized fine-tuned LLM, then measure
whether it actually beats the base model.

## What leaves your machine

Nothing, until you say so. Extraction and enrichment run entirely locally, and
enrichment stops at a review gate where you approve every domain by hand.

After you approve:

- **Anthropic** receives privacy-filtered page text and summaries, for
  synthesizing training examples.
- **Together AI** receives the synthesized training set, for fine-tuning.

Your raw history, and any domain you veto, never leaves the machine. All
personal artifacts live in `data/`, which is gitignored.

## Cost

Rough per-stage estimates, filled in as stages land. Total for one full run is
expected to be in the low tens of dollars.

| Stage | Estimate |
|-------|----------|
| extract | free (local) |

## Quick start

    uv sync
    uv run personalised-agents extract

## License

MIT
```

`personalised_agents/__init__.py`:

```python
__version__ = "0.1.0"
```

`personalised_agents/cli.py`:

```python
"""Top-level command dispatcher for the personalised-agents pipeline."""

from __future__ import annotations

import argparse
import sys

from personalised_agents import __version__


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="personalised-agents",
        description="Turn your browsing history into a personalized model.",
    )
    parser.add_argument("--version", action="version", version=__version__)
    parser.add_subparsers(dest="command", metavar="COMMAND")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_usage(file=sys.stderr)
        return 2
    raise AssertionError(f"unhandled command: {args.command}")
```

In `pyproject.toml`, add the console script and pytest config:

```toml
[project.scripts]
personalised-agents = "personalised_agents.cli:main"

[tool.pytest.ini_options]
testpaths = ["tests"]
```

- [ ] **Step 5: Run the tests to verify they pass**

Run: `uv run pytest tests/ -v`
Expected: PASS, 6 tests.

- [ ] **Step 6: Commit**

```bash
git add -A
git commit -m "feat: repo foundations, MIT license, privacy-first gitignore, CLI skeleton"
```

---

### Task 2: Configuration loading

**Files:**
- Create: `config.yaml`, `personalised_agents/config.py`
- Test: `tests/test_config.py`

**Interfaces:**
- Consumes: nothing.
- Produces:
  - `ExtractConfig` frozen dataclass — `session_gap_minutes: int = 30`, `max_dwell_seconds: int = 1800`, `default_dwell_seconds: int = 60`, `browsers: tuple[str, ...] = ("auto",)`, `output_path: str = "data/history.jsonl"`.
  - `Config` frozen dataclass — `extract: ExtractConfig`, `raw: dict`.
  - `load_config(path: str | Path = "config.yaml") -> Config` — missing file yields all defaults; unknown keys are preserved in `raw` and ignored.
  - `require_env(name: str) -> str` — raises `MissingSecretError` when unset or empty.
  - `MissingSecretError(RuntimeError)`.

- [ ] **Step 1: Write the failing test**

`tests/test_config.py`:

```python
import pytest

from personalised_agents.config import (
    MissingSecretError,
    load_config,
    require_env,
)


def test_defaults_when_file_absent(tmp_path):
    config = load_config(tmp_path / "nope.yaml")
    assert config.extract.session_gap_minutes == 30
    assert config.extract.max_dwell_seconds == 1800
    assert config.extract.default_dwell_seconds == 60
    assert config.extract.browsers == ("auto",)
    assert config.extract.output_path == "data/history.jsonl"


def test_file_values_override_defaults(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text(
        "extract:\n"
        "  session_gap_minutes: 15\n"
        "  browsers: [chrome, firefox]\n"
    )
    config = load_config(path)
    assert config.extract.session_gap_minutes == 15
    assert config.extract.browsers == ("chrome", "firefox")
    assert config.extract.max_dwell_seconds == 1800


def test_unknown_keys_are_preserved_but_ignored(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("extract:\n  future_knob: 7\nenrich:\n  top_pages: 1500\n")
    config = load_config(path)
    assert config.raw["enrich"]["top_pages"] == 1500
    assert config.extract.session_gap_minutes == 30


def test_require_env_returns_value(monkeypatch):
    monkeypatch.setenv("EXAMPLE_KEY", "value")
    assert require_env("EXAMPLE_KEY") == "value"


def test_require_env_raises_when_missing(monkeypatch):
    monkeypatch.delenv("EXAMPLE_KEY", raising=False)
    with pytest.raises(MissingSecretError) as exc:
        require_env("EXAMPLE_KEY")
    assert "EXAMPLE_KEY" in str(exc.value)


def test_require_env_raises_when_empty(monkeypatch):
    monkeypatch.setenv("EXAMPLE_KEY", "   ")
    with pytest.raises(MissingSecretError):
        require_env("EXAMPLE_KEY")
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `uv run pytest tests/test_config.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'personalised_agents.config'`.

- [ ] **Step 3: Write the minimal implementation**

`personalised_agents/config.py`:

```python
"""Configuration loading. Knobs come from config.yaml; secrets come from the
environment, never from disk."""

from __future__ import annotations

import os
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml


class MissingSecretError(RuntimeError):
    """Raised when a required secret environment variable is unset."""


@dataclass(frozen=True)
class ExtractConfig:
    session_gap_minutes: int = 30
    max_dwell_seconds: int = 1800
    default_dwell_seconds: int = 60
    browsers: tuple[str, ...] = ("auto",)
    output_path: str = "data/history.jsonl"


@dataclass(frozen=True)
class Config:
    extract: ExtractConfig = field(default_factory=ExtractConfig)
    raw: dict[str, Any] = field(default_factory=dict)


def _build_extract(section: dict[str, Any]) -> ExtractConfig:
    known = {f.name for f in fields(ExtractConfig)}
    kwargs = {key: value for key, value in section.items() if key in known}
    if "browsers" in kwargs:
        kwargs["browsers"] = tuple(kwargs["browsers"])
    return ExtractConfig(**kwargs)


def load_config(path: str | Path = "config.yaml") -> Config:
    path = Path(path)
    raw: dict[str, Any] = {}
    if path.exists():
        raw = yaml.safe_load(path.read_text()) or {}
    return Config(extract=_build_extract(raw.get("extract") or {}), raw=raw)


def require_env(name: str) -> str:
    value = os.environ.get(name, "")
    if not value.strip():
        raise MissingSecretError(
            f"{name} is not set. Export it in your shell; "
            "secrets are never read from config.yaml."
        )
    return value
```

`config.yaml`:

```yaml
# All knobs for the pipeline. Never put secrets here — API keys come from the
# environment (ANTHROPIC_API_KEY, TOGETHER_API_KEY).

extract:
  # Visits separated by more than this gap start a new session.
  session_gap_minutes: 30
  # Cap on a single visit's estimated dwell time.
  max_dwell_seconds: 1800
  # Dwell assumed for the last visit in a session (nothing follows it).
  default_dwell_seconds: 60
  # "auto" detects every installed browser. Or list them explicitly:
  # [chrome, arc, brave, edge, firefox, safari]
  browsers: [auto]
  output_path: data/history.jsonl
```

- [ ] **Step 4: Run the test to verify it passes**

Run: `uv run pytest tests/test_config.py -v`
Expected: PASS, 6 tests.

- [ ] **Step 5: Commit**

```bash
git add config.yaml personalised_agents/config.py tests/test_config.py
git commit -m "feat: config loading with env-only secrets"
```

---

### Task 3: Timestamps and record types

**Files:**
- Create: `personalised_agents/extract/__init__.py`, `personalised_agents/extract/timestamps.py`, `personalised_agents/extract/records.py`
- Test: `tests/test_timestamps.py`, `tests/test_records.py`

**Interfaces:**
- Consumes: nothing.
- Produces:
  - `timestamps.chromium_to_datetime(value: int) -> datetime` — microseconds since 1601-01-01 UTC.
  - `timestamps.firefox_to_datetime(value: int) -> datetime` — microseconds since the Unix epoch.
  - `timestamps.safari_to_datetime(value: float) -> datetime` — seconds since 2001-01-01 UTC.
  - All three return timezone-aware UTC datetimes.
  - `records.Visit` frozen dataclass — `url: str`, `title: str`, `visited_at: datetime`, `browser: str`.
  - `records.HistoryRecord` frozen dataclass — `url: str`, `title: str`, `browser: str`, `visit_times: tuple[datetime, ...]`, `session_ids: tuple[str, ...]`, `dwell_seconds: tuple[int, ...]`, plus properties `visit_count: int` and `total_dwell_seconds: int`.
  - `records.write_jsonl(records: Iterable[HistoryRecord], path: str | Path) -> int` — creates parent dirs, returns count written.
  - `records.read_jsonl(path: str | Path) -> list[HistoryRecord]`.
  - On-disk JSON keys: `url`, `title`, `browser`, `visit_times` (ISO-8601 UTC strings), `session_ids`, `dwell_seconds`, `visit_count`, `total_dwell_seconds`.

- [ ] **Step 1: Write the failing tests**

`tests/test_timestamps.py`:

```python
from datetime import datetime, timezone

from personalised_agents.extract.timestamps import (
    chromium_to_datetime,
    firefox_to_datetime,
    safari_to_datetime,
)


def test_chromium_epoch_is_1601():
    assert chromium_to_datetime(0) == datetime(1601, 1, 1, tzinfo=timezone.utc)


def test_chromium_converts_microseconds():
    # 13,350,000,000,000,000 us after 1601-01-01 (verified by hand).
    result = chromium_to_datetime(13_350_000_000_000_000)
    assert result == datetime(2024, 1, 17, 21, 20, tzinfo=timezone.utc)


def test_firefox_epoch_is_unix():
    assert firefox_to_datetime(0) == datetime(1970, 1, 1, tzinfo=timezone.utc)


def test_firefox_converts_microseconds():
    result = firefox_to_datetime(1_700_000_000_000_000)
    assert result == datetime(2023, 11, 14, 22, 13, 20, tzinfo=timezone.utc)


def test_safari_epoch_is_2001():
    assert safari_to_datetime(0) == datetime(2001, 1, 1, tzinfo=timezone.utc)


def test_safari_converts_seconds():
    result = safari_to_datetime(700_000_000)
    assert result == datetime(2023, 3, 8, 20, 26, 40, tzinfo=timezone.utc)


def test_all_conversions_are_timezone_aware():
    for value in (chromium_to_datetime(0), firefox_to_datetime(0), safari_to_datetime(0)):
        assert value.tzinfo is not None
```

If a hand-computed expected datetime above disagrees with the implementation, verify the arithmetic with `python -c` before changing either side — the epochs are the part that must be right.

`tests/test_records.py`:

```python
from datetime import datetime, timezone

from personalised_agents.extract.records import (
    HistoryRecord,
    Visit,
    read_jsonl,
    write_jsonl,
)


def _record() -> HistoryRecord:
    return HistoryRecord(
        url="https://example.com/a",
        title="Example A",
        browser="chrome",
        visit_times=(
            datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc),
            datetime(2026, 1, 2, 12, 0, tzinfo=timezone.utc),
        ),
        session_ids=("chrome-0001", "chrome-0002"),
        dwell_seconds=(90, 30),
    )


def test_visit_holds_a_single_visit():
    visit = Visit(
        url="https://example.org/b",
        title="Example B",
        visited_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
        browser="firefox",
    )
    assert visit.url == "https://example.org/b"


def test_derived_counts():
    record = _record()
    assert record.visit_count == 2
    assert record.total_dwell_seconds == 120


def test_parallel_arrays_must_be_the_same_length():
    import pytest

    with pytest.raises(ValueError):
        HistoryRecord(
            url="https://example.com/a",
            title="Example A",
            browser="chrome",
            visit_times=(datetime(2026, 1, 1, tzinfo=timezone.utc),),
            session_ids=("chrome-0001", "chrome-0002"),
            dwell_seconds=(90,),
        )


def test_roundtrip_through_jsonl(tmp_path):
    path = tmp_path / "nested" / "history.jsonl"
    assert write_jsonl([_record()], path) == 1
    assert read_jsonl(path) == [_record()]


def test_jsonl_is_one_object_per_line(tmp_path):
    path = tmp_path / "history.jsonl"
    write_jsonl([_record(), _record()], path)
    lines = path.read_text().strip().splitlines()
    assert len(lines) == 2
    assert lines[0].startswith("{") and lines[0].endswith("}")
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `uv run pytest tests/test_timestamps.py tests/test_records.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'personalised_agents.extract'`.

- [ ] **Step 3: Write the minimal implementation**

`personalised_agents/extract/__init__.py`: empty file.

`personalised_agents/extract/timestamps.py`:

```python
"""Browsers each store visit times in their own epoch. Normalize to aware UTC."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

CHROMIUM_EPOCH = datetime(1601, 1, 1, tzinfo=timezone.utc)
SAFARI_EPOCH = datetime(2001, 1, 1, tzinfo=timezone.utc)


def chromium_to_datetime(value: int) -> datetime:
    """Chromium stores microseconds since 1601-01-01 UTC."""
    return CHROMIUM_EPOCH + timedelta(microseconds=value)


def firefox_to_datetime(value: int) -> datetime:
    """Firefox stores microseconds since the Unix epoch."""
    return datetime.fromtimestamp(value / 1_000_000, tz=timezone.utc)


def safari_to_datetime(value: float) -> datetime:
    """Safari stores seconds since 2001-01-01 UTC (the Core Data epoch)."""
    return SAFARI_EPOCH + timedelta(seconds=value)
```

`personalised_agents/extract/records.py`:

```python
"""The normalized history record and its JSONL representation.

`visit_times`, `session_ids` and `dwell_seconds` are index-aligned: element i of
each describes the same visit. Downstream stages rely on this invariant to
reconstruct trails.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable


@dataclass(frozen=True)
class Visit:
    url: str
    title: str
    visited_at: datetime
    browser: str


@dataclass(frozen=True)
class HistoryRecord:
    url: str
    title: str
    browser: str
    visit_times: tuple[datetime, ...]
    session_ids: tuple[str, ...]
    dwell_seconds: tuple[int, ...]

    def __post_init__(self) -> None:
        lengths = {
            len(self.visit_times),
            len(self.session_ids),
            len(self.dwell_seconds),
        }
        if len(lengths) != 1:
            raise ValueError(
                "visit_times, session_ids and dwell_seconds must be "
                f"index-aligned; got lengths {sorted(lengths)}"
            )

    @property
    def visit_count(self) -> int:
        return len(self.visit_times)

    @property
    def total_dwell_seconds(self) -> int:
        return sum(self.dwell_seconds)

    def to_dict(self) -> dict[str, Any]:
        return {
            "url": self.url,
            "title": self.title,
            "browser": self.browser,
            "visit_times": [t.isoformat() for t in self.visit_times],
            "session_ids": list(self.session_ids),
            "dwell_seconds": list(self.dwell_seconds),
            "visit_count": self.visit_count,
            "total_dwell_seconds": self.total_dwell_seconds,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "HistoryRecord":
        return cls(
            url=payload["url"],
            title=payload["title"],
            browser=payload["browser"],
            visit_times=tuple(
                datetime.fromisoformat(t) for t in payload["visit_times"]
            ),
            session_ids=tuple(payload["session_ids"]),
            dwell_seconds=tuple(payload["dwell_seconds"]),
        )


def write_jsonl(records: Iterable[HistoryRecord], path: str | Path) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record.to_dict(), ensure_ascii=False) + "\n")
            written += 1
    return written


def read_jsonl(path: str | Path) -> list[HistoryRecord]:
    records = []
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                records.append(HistoryRecord.from_dict(json.loads(line)))
    return records
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `uv run pytest tests/test_timestamps.py tests/test_records.py -v`
Expected: PASS, 12 tests.

- [ ] **Step 5: Commit**

```bash
git add personalised_agents/extract tests/test_timestamps.py tests/test_records.py
git commit -m "feat: normalized history record types and browser epoch conversion"
```

---

### Task 4: Session grouping and dwell estimation

**Files:**
- Create: `personalised_agents/extract/sessions.py`
- Test: `tests/test_sessions.py`

**Interfaces:**
- Consumes: `records.Visit`.
- Produces:
  - `SessionedVisit` frozen dataclass — `visit: Visit`, `session_id: str`, `dwell_seconds: int`.
  - `assign_sessions(visits: Sequence[Visit], *, gap_minutes: int = 30, max_dwell_seconds: int = 1800, default_dwell_seconds: int = 60) -> list[SessionedVisit]` — sorts by `visited_at`, groups per browser, returns visits in chronological order.
  - Session IDs have the form `f"{browser}-{index:04d}"`, index starting at 1 per browser.

- [ ] **Step 1: Write the failing test**

`tests/test_sessions.py`:

```python
from datetime import datetime, timedelta, timezone

from personalised_agents.extract.records import Visit
from personalised_agents.extract.sessions import assign_sessions

BASE = datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc)


def visit(minutes: float, url: str = "https://example.com/a", browser: str = "chrome") -> Visit:
    return Visit(
        url=url,
        title="Example",
        visited_at=BASE + timedelta(minutes=minutes),
        browser=browser,
    )


def test_visits_within_the_gap_share_a_session():
    result = assign_sessions([visit(0), visit(10), visit(25)])
    assert {r.session_id for r in result} == {"chrome-0001"}


def test_a_gap_larger_than_the_threshold_starts_a_new_session():
    result = assign_sessions([visit(0), visit(31)])
    assert [r.session_id for r in result] == ["chrome-0001", "chrome-0002"]


def test_gap_boundary_is_inclusive_of_the_same_session():
    result = assign_sessions([visit(0), visit(30)], gap_minutes=30)
    assert [r.session_id for r in result] == ["chrome-0001", "chrome-0001"]


def test_visits_are_sorted_before_grouping():
    result = assign_sessions([visit(31), visit(0)])
    assert [r.visit.visited_at for r in result] == [BASE, BASE + timedelta(minutes=31)]
    assert [r.session_id for r in result] == ["chrome-0001", "chrome-0002"]


def test_browsers_are_sessionised_independently():
    result = assign_sessions([visit(0), visit(1, browser="firefox")])
    by_browser = {r.visit.browser: r.session_id for r in result}
    assert by_browser == {"chrome": "chrome-0001", "firefox": "firefox-0001"}


def test_dwell_is_the_gap_to_the_next_visit_in_the_session():
    result = assign_sessions([visit(0), visit(5)])
    assert result[0].dwell_seconds == 300


def test_dwell_is_capped():
    result = assign_sessions([visit(0), visit(20)], max_dwell_seconds=600)
    assert result[0].dwell_seconds == 600


def test_last_visit_in_a_session_gets_the_default_dwell():
    result = assign_sessions([visit(0), visit(5)], default_dwell_seconds=45)
    assert result[-1].dwell_seconds == 45


def test_empty_input_returns_empty_list():
    assert assign_sessions([]) == []
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `uv run pytest tests/test_sessions.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'personalised_agents.extract.sessions'`.

- [ ] **Step 3: Write the minimal implementation**

`personalised_agents/extract/sessions.py`:

```python
"""Group visits into sessions. A session is the 'trail': a run of visits with
no gap longer than the threshold, which is what makes co-visitation meaningful.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Sequence

from personalised_agents.extract.records import Visit


@dataclass(frozen=True)
class SessionedVisit:
    visit: Visit
    session_id: str
    dwell_seconds: int


def assign_sessions(
    visits: Sequence[Visit],
    *,
    gap_minutes: int = 30,
    max_dwell_seconds: int = 1800,
    default_dwell_seconds: int = 60,
) -> list[SessionedVisit]:
    by_browser: dict[str, list[Visit]] = defaultdict(list)
    for visit in visits:
        by_browser[visit.browser].append(visit)

    gap_seconds = gap_minutes * 60
    result: list[SessionedVisit] = []

    for browser, browser_visits in by_browser.items():
        ordered = sorted(browser_visits, key=lambda v: v.visited_at)
        index = 0
        for position, visit in enumerate(ordered):
            following = ordered[position + 1] if position + 1 < len(ordered) else None
            delta = (
                (following.visited_at - visit.visited_at).total_seconds()
                if following is not None
                else None
            )
            if position == 0 or delta_from_previous(ordered, position) > gap_seconds:
                index += 1
            in_session = delta is not None and delta <= gap_seconds
            dwell = (
                min(int(delta), max_dwell_seconds)
                if in_session
                else default_dwell_seconds
            )
            result.append(
                SessionedVisit(
                    visit=visit,
                    session_id=f"{browser}-{index:04d}",
                    dwell_seconds=dwell,
                )
            )

    result.sort(key=lambda s: (s.visit.visited_at, s.visit.browser))
    return result


def delta_from_previous(ordered: Sequence[Visit], position: int) -> float:
    previous = ordered[position - 1]
    return (ordered[position].visited_at - previous.visited_at).total_seconds()
```

- [ ] **Step 4: Run the test to verify it passes**

Run: `uv run pytest tests/test_sessions.py -v`
Expected: PASS, 9 tests.

- [ ] **Step 5: Commit**

```bash
git add personalised_agents/extract/sessions.py tests/test_sessions.py
git commit -m "feat: session grouping and dwell estimation"
```

---

### Task 5: Synthetic fixture databases

**Files:**
- Create: `tests/fixtures/__init__.py`, `tests/fixtures/synthetic_db.py`
- Test: `tests/test_synthetic_db.py`

**Interfaces:**
- Consumes: nothing.
- Produces (all take a destination `Path`, create the file, and return it):
  - `make_chromium_db(path: Path, rows: Sequence[tuple[str, str, list[int]]]) -> Path` — each row is `(url, title, [chromium_visit_times])`.
  - `make_firefox_db(path: Path, rows: Sequence[tuple[str, str, list[int]]]) -> Path` — visit times in Firefox microseconds.
  - `make_safari_db(path: Path, rows: Sequence[tuple[str, str, list[float]]]) -> Path` — visit times in Safari seconds.

All fixture URLs must use `example.com`, `example.org`, or `test.invalid`. No real domains.

- [ ] **Step 1: Write the failing test**

`tests/test_synthetic_db.py`:

```python
import sqlite3

from tests.fixtures.synthetic_db import make_chromium_db, make_firefox_db, make_safari_db


def test_chromium_db_has_urls_and_visits(tmp_path):
    path = make_chromium_db(
        tmp_path / "History", [("https://example.com/a", "A", [13_350_000_000_000_000])]
    )
    with sqlite3.connect(path) as conn:
        assert conn.execute("SELECT COUNT(*) FROM urls").fetchone()[0] == 1
        assert conn.execute("SELECT COUNT(*) FROM visits").fetchone()[0] == 1


def test_firefox_db_has_places_and_visits(tmp_path):
    path = make_firefox_db(
        tmp_path / "places.sqlite",
        [("https://example.org/b", "B", [1_700_000_000_000_000, 1_700_000_600_000_000])],
    )
    with sqlite3.connect(path) as conn:
        assert conn.execute("SELECT COUNT(*) FROM moz_places").fetchone()[0] == 1
        assert conn.execute("SELECT COUNT(*) FROM moz_historyvisits").fetchone()[0] == 2


def test_safari_db_has_items_and_visits(tmp_path):
    path = make_safari_db(
        tmp_path / "History.db", [("https://test.invalid/c", "C", [700_000_000.0])]
    )
    with sqlite3.connect(path) as conn:
        assert conn.execute("SELECT COUNT(*) FROM history_items").fetchone()[0] == 1
        assert conn.execute("SELECT COUNT(*) FROM history_visits").fetchone()[0] == 1
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `uv run pytest tests/test_synthetic_db.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'tests.fixtures'`.

- [ ] **Step 3: Write the minimal implementation**

Create empty `tests/__init__.py` and `tests/fixtures/__init__.py` so `tests.fixtures` is importable.

`tests/fixtures/synthetic_db.py`:

```python
"""Builders for synthetic browser history databases.

These mirror only the columns the readers query. Every URL here is synthetic —
example.com, example.org, test.invalid. Never commit a real domain.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Sequence


def make_chromium_db(
    path: Path, rows: Sequence[tuple[str, str, list[int]]]
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.executescript(
        """
        CREATE TABLE urls (
            id INTEGER PRIMARY KEY,
            url LONGVARCHAR,
            title LONGVARCHAR,
            visit_count INTEGER DEFAULT 0,
            last_visit_time INTEGER
        );
        CREATE TABLE visits (
            id INTEGER PRIMARY KEY,
            url INTEGER,
            visit_time INTEGER,
            visit_duration INTEGER DEFAULT 0
        );
        """
    )
    for url_id, (url, title, times) in enumerate(rows, start=1):
        conn.execute(
            "INSERT INTO urls (id, url, title, visit_count, last_visit_time)"
            " VALUES (?, ?, ?, ?, ?)",
            (url_id, url, title, len(times), max(times) if times else 0),
        )
        for visit_time in times:
            conn.execute(
                "INSERT INTO visits (url, visit_time) VALUES (?, ?)",
                (url_id, visit_time),
            )
    conn.commit()
    conn.close()
    return path


def make_firefox_db(
    path: Path, rows: Sequence[tuple[str, str, list[int]]]
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.executescript(
        """
        CREATE TABLE moz_places (
            id INTEGER PRIMARY KEY,
            url LONGVARCHAR,
            title LONGVARCHAR,
            visit_count INTEGER DEFAULT 0
        );
        CREATE TABLE moz_historyvisits (
            id INTEGER PRIMARY KEY,
            place_id INTEGER,
            visit_date INTEGER
        );
        """
    )
    for place_id, (url, title, times) in enumerate(rows, start=1):
        conn.execute(
            "INSERT INTO moz_places (id, url, title, visit_count) VALUES (?, ?, ?, ?)",
            (place_id, url, title, len(times)),
        )
        for visit_date in times:
            conn.execute(
                "INSERT INTO moz_historyvisits (place_id, visit_date) VALUES (?, ?)",
                (place_id, visit_date),
            )
    conn.commit()
    conn.close()
    return path


def make_safari_db(
    path: Path, rows: Sequence[tuple[str, str, list[float]]]
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.executescript(
        """
        CREATE TABLE history_items (
            id INTEGER PRIMARY KEY,
            url TEXT,
            visit_count INTEGER DEFAULT 0
        );
        CREATE TABLE history_visits (
            id INTEGER PRIMARY KEY,
            history_item INTEGER,
            visit_time REAL,
            title TEXT
        );
        """
    )
    for item_id, (url, title, times) in enumerate(rows, start=1):
        conn.execute(
            "INSERT INTO history_items (id, url, visit_count) VALUES (?, ?, ?)",
            (item_id, url, len(times)),
        )
        for visit_time in times:
            conn.execute(
                "INSERT INTO history_visits (history_item, visit_time, title)"
                " VALUES (?, ?, ?)",
                (item_id, visit_time, title),
            )
    conn.commit()
    conn.close()
    return path
```

- [ ] **Step 4: Run the test to verify it passes**

Run: `uv run pytest tests/test_synthetic_db.py -v`
Expected: PASS, 3 tests.

- [ ] **Step 5: Commit**

```bash
git add tests/__init__.py tests/fixtures tests/test_synthetic_db.py
git commit -m "test: synthetic browser history database fixtures"
```

---

### Task 6: Safe database copy

**Files:**
- Create: `personalised_agents/extract/dbcopy.py`
- Test: `tests/test_dbcopy.py`

**Interfaces:**
- Consumes: nothing.
- Produces: `copied_database(path: str | Path) -> ContextManager[Path]` — a context manager yielding the path of a temp copy, including any sidecar `-wal` / `-shm` files, and deleting the temp directory on exit. Raises `FileNotFoundError` if the source is missing.

- [ ] **Step 1: Write the failing test**

`tests/test_dbcopy.py`:

```python
import sqlite3

import pytest

from personalised_agents.extract.dbcopy import copied_database
from tests.fixtures.synthetic_db import make_chromium_db


def test_yields_a_readable_copy_at_a_different_path(tmp_path):
    source = make_chromium_db(tmp_path / "History", [("https://example.com/a", "A", [1])])
    with copied_database(source) as copy:
        assert copy != source
        assert copy.exists()
        with sqlite3.connect(copy) as conn:
            assert conn.execute("SELECT COUNT(*) FROM urls").fetchone()[0] == 1


def test_copy_is_removed_on_exit(tmp_path):
    source = make_chromium_db(tmp_path / "History", [("https://example.com/a", "A", [1])])
    with copied_database(source) as copy:
        held = copy
    assert not held.exists()


def test_source_is_left_untouched(tmp_path):
    source = make_chromium_db(tmp_path / "History", [("https://example.com/a", "A", [1])])
    before = source.read_bytes()
    with copied_database(source):
        pass
    assert source.read_bytes() == before


def test_sidecar_files_are_copied(tmp_path):
    source = make_chromium_db(tmp_path / "History", [("https://example.com/a", "A", [1])])
    (tmp_path / "History-wal").write_bytes(b"wal")
    with copied_database(source) as copy:
        assert (copy.parent / "History-wal").read_bytes() == b"wal"


def test_missing_source_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        with copied_database(tmp_path / "absent"):
            pass
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `uv run pytest tests/test_dbcopy.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'personalised_agents.extract.dbcopy'`.

- [ ] **Step 3: Write the minimal implementation**

`personalised_agents/extract/dbcopy.py`:

```python
"""Browsers hold their history databases open and locked. Always read a copy."""

from __future__ import annotations

import shutil
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

SIDECAR_SUFFIXES = ("-wal", "-shm", "-journal")


@contextmanager
def copied_database(path: str | Path) -> Iterator[Path]:
    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(f"no history database at {source}")

    with tempfile.TemporaryDirectory(prefix="personalised-agents-") as tmpdir:
        destination = Path(tmpdir) / source.name
        shutil.copy2(source, destination)
        for suffix in SIDECAR_SUFFIXES:
            sidecar = source.with_name(source.name + suffix)
            if sidecar.exists():
                shutil.copy2(sidecar, destination.with_name(destination.name + suffix))
        yield destination
```

- [ ] **Step 4: Run the test to verify it passes**

Run: `uv run pytest tests/test_dbcopy.py -v`
Expected: PASS, 5 tests.

- [ ] **Step 5: Commit**

```bash
git add personalised_agents/extract/dbcopy.py tests/test_dbcopy.py
git commit -m "feat: safe temp copy of locked browser databases"
```

---

### Task 7: Chromium reader

**Files:**
- Create: `personalised_agents/extract/chromium.py`
- Test: `tests/test_chromium.py`

**Interfaces:**
- Consumes: `dbcopy.copied_database`, `timestamps.chromium_to_datetime`, `records.Visit`.
- Produces: `read_chromium_history(path: str | Path, browser: str) -> list[Visit]` — one `Visit` per row in `visits`, joined to `urls`, sorted by `visited_at`. Rows with an empty URL are skipped; a NULL title becomes `""`.

- [ ] **Step 1: Write the failing test**

`tests/test_chromium.py`:

```python
from datetime import datetime, timezone

from personalised_agents.extract.chromium import read_chromium_history
from tests.fixtures.synthetic_db import make_chromium_db


def test_one_visit_per_row(tmp_path):
    path = make_chromium_db(
        tmp_path / "History",
        [("https://example.com/a", "A", [13_350_000_000_000_000, 13_350_000_600_000_000])],
    )
    visits = read_chromium_history(path, browser="chrome")
    assert len(visits) == 2
    assert {v.url for v in visits} == {"https://example.com/a"}


def test_timestamps_are_converted(tmp_path):
    path = make_chromium_db(
        tmp_path / "History", [("https://example.com/a", "A", [13_350_000_000_000_000])]
    )
    visits = read_chromium_history(path, browser="chrome")
    assert visits[0].visited_at == datetime(2024, 1, 17, 21, 20, tzinfo=timezone.utc)


def test_browser_label_is_recorded(tmp_path):
    path = make_chromium_db(
        tmp_path / "History", [("https://example.com/a", "A", [13_350_000_000_000_000])]
    )
    assert read_chromium_history(path, browser="brave")[0].browser == "brave"


def test_visits_are_sorted(tmp_path):
    path = make_chromium_db(
        tmp_path / "History",
        [("https://example.com/a", "A", [13_350_000_600_000_000, 13_350_000_000_000_000])],
    )
    visits = read_chromium_history(path, browser="chrome")
    assert visits[0].visited_at < visits[1].visited_at


def test_empty_urls_are_skipped(tmp_path):
    path = make_chromium_db(
        tmp_path / "History",
        [("", "blank", [13_350_000_000_000_000]), ("https://example.org/b", "B", [13_350_000_000_000_000])],
    )
    visits = read_chromium_history(path, browser="chrome")
    assert [v.url for v in visits] == ["https://example.org/b"]


def test_empty_database_returns_empty_list(tmp_path):
    path = make_chromium_db(tmp_path / "History", [])
    assert read_chromium_history(path, browser="chrome") == []
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `uv run pytest tests/test_chromium.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'personalised_agents.extract.chromium'`.

- [ ] **Step 3: Write the minimal implementation**

`personalised_agents/extract/chromium.py`:

```python
"""Chrome, Arc, Brave and Edge all share the Chromium history schema."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from personalised_agents.extract.dbcopy import copied_database
from personalised_agents.extract.records import Visit
from personalised_agents.extract.timestamps import chromium_to_datetime

QUERY = """
SELECT urls.url, urls.title, visits.visit_time
FROM visits
JOIN urls ON urls.id = visits.url
"""


def read_chromium_history(path: str | Path, browser: str) -> list[Visit]:
    with copied_database(path) as copy:
        conn = sqlite3.connect(copy)
        try:
            rows = conn.execute(QUERY).fetchall()
        finally:
            conn.close()

    visits = [
        Visit(
            url=url,
            title=title or "",
            visited_at=chromium_to_datetime(visit_time),
            browser=browser,
        )
        for url, title, visit_time in rows
        if url
    ]
    visits.sort(key=lambda v: v.visited_at)
    return visits
```

- [ ] **Step 4: Run the test to verify it passes**

Run: `uv run pytest tests/test_chromium.py -v`
Expected: PASS, 6 tests.

- [ ] **Step 5: Commit**

```bash
git add personalised_agents/extract/chromium.py tests/test_chromium.py
git commit -m "feat: chromium history reader"
```

---

### Task 8: Firefox and Safari readers

**Files:**
- Create: `personalised_agents/extract/firefox.py`, `personalised_agents/extract/safari.py`
- Test: `tests/test_firefox.py`, `tests/test_safari.py`

**Interfaces:**
- Consumes: `dbcopy.copied_database`, `timestamps.firefox_to_datetime`, `timestamps.safari_to_datetime`, `records.Visit`.
- Produces:
  - `read_firefox_history(path: str | Path, browser: str = "firefox") -> list[Visit]`
  - `read_safari_history(path: str | Path, browser: str = "safari") -> list[Visit]`
  - Both mirror the Chromium reader's contract: one `Visit` per visit row, sorted by `visited_at`, empty URLs skipped, NULL title → `""`.

- [ ] **Step 1: Write the failing tests**

`tests/test_firefox.py`:

```python
from datetime import datetime, timezone

from personalised_agents.extract.firefox import read_firefox_history
from tests.fixtures.synthetic_db import make_firefox_db


def test_one_visit_per_row(tmp_path):
    path = make_firefox_db(
        tmp_path / "places.sqlite",
        [("https://example.org/b", "B", [1_700_000_000_000_000, 1_700_000_600_000_000])],
    )
    assert len(read_firefox_history(path)) == 2


def test_timestamps_are_converted(tmp_path):
    path = make_firefox_db(
        tmp_path / "places.sqlite", [("https://example.org/b", "B", [1_700_000_000_000_000])]
    )
    visits = read_firefox_history(path)
    assert visits[0].visited_at == datetime(2023, 11, 14, 22, 13, 20, tzinfo=timezone.utc)


def test_browser_defaults_to_firefox(tmp_path):
    path = make_firefox_db(
        tmp_path / "places.sqlite", [("https://example.org/b", "B", [1_700_000_000_000_000])]
    )
    assert read_firefox_history(path)[0].browser == "firefox"


def test_null_titles_become_empty_strings(tmp_path):
    path = make_firefox_db(
        tmp_path / "places.sqlite", [("https://example.org/b", None, [1_700_000_000_000_000])]
    )
    assert read_firefox_history(path)[0].title == ""


def test_empty_database_returns_empty_list(tmp_path):
    path = make_firefox_db(tmp_path / "places.sqlite", [])
    assert read_firefox_history(path) == []
```

`tests/test_safari.py`:

```python
from datetime import datetime, timezone

from personalised_agents.extract.safari import read_safari_history
from tests.fixtures.synthetic_db import make_safari_db


def test_one_visit_per_row(tmp_path):
    path = make_safari_db(
        tmp_path / "History.db",
        [("https://test.invalid/c", "C", [700_000_000.0, 700_000_600.0])],
    )
    assert len(read_safari_history(path)) == 2


def test_timestamps_are_converted(tmp_path):
    path = make_safari_db(
        tmp_path / "History.db", [("https://test.invalid/c", "C", [700_000_000.0])]
    )
    visits = read_safari_history(path)
    assert visits[0].visited_at == datetime(2023, 3, 8, 20, 26, 40, tzinfo=timezone.utc)


def test_title_comes_from_the_visit_row(tmp_path):
    path = make_safari_db(
        tmp_path / "History.db", [("https://test.invalid/c", "C", [700_000_000.0])]
    )
    assert read_safari_history(path)[0].title == "C"


def test_browser_defaults_to_safari(tmp_path):
    path = make_safari_db(
        tmp_path / "History.db", [("https://test.invalid/c", "C", [700_000_000.0])]
    )
    assert read_safari_history(path)[0].browser == "safari"


def test_empty_database_returns_empty_list(tmp_path):
    path = make_safari_db(tmp_path / "History.db", [])
    assert read_safari_history(path) == []
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `uv run pytest tests/test_firefox.py tests/test_safari.py -v`
Expected: FAIL — `ModuleNotFoundError` for both new modules.

- [ ] **Step 3: Write the minimal implementation**

`personalised_agents/extract/firefox.py`:

```python
"""Firefox stores history in places.sqlite."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from personalised_agents.extract.dbcopy import copied_database
from personalised_agents.extract.records import Visit
from personalised_agents.extract.timestamps import firefox_to_datetime

QUERY = """
SELECT moz_places.url, moz_places.title, moz_historyvisits.visit_date
FROM moz_historyvisits
JOIN moz_places ON moz_places.id = moz_historyvisits.place_id
"""


def read_firefox_history(path: str | Path, browser: str = "firefox") -> list[Visit]:
    with copied_database(path) as copy:
        conn = sqlite3.connect(copy)
        try:
            rows = conn.execute(QUERY).fetchall()
        finally:
            conn.close()

    visits = [
        Visit(
            url=url,
            title=title or "",
            visited_at=firefox_to_datetime(visit_date),
            browser=browser,
        )
        for url, title, visit_date in rows
        if url
    ]
    visits.sort(key=lambda v: v.visited_at)
    return visits
```

`personalised_agents/extract/safari.py`:

```python
"""Safari stores history in History.db, with titles on the visit rows."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from personalised_agents.extract.dbcopy import copied_database
from personalised_agents.extract.records import Visit
from personalised_agents.extract.timestamps import safari_to_datetime

QUERY = """
SELECT history_items.url, history_visits.title, history_visits.visit_time
FROM history_visits
JOIN history_items ON history_items.id = history_visits.history_item
"""


def read_safari_history(path: str | Path, browser: str = "safari") -> list[Visit]:
    with copied_database(path) as copy:
        conn = sqlite3.connect(copy)
        try:
            rows = conn.execute(QUERY).fetchall()
        finally:
            conn.close()

    visits = [
        Visit(
            url=url,
            title=title or "",
            visited_at=safari_to_datetime(visit_time),
            browser=browser,
        )
        for url, title, visit_time in rows
        if url
    ]
    visits.sort(key=lambda v: v.visited_at)
    return visits
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `uv run pytest tests/test_firefox.py tests/test_safari.py -v`
Expected: PASS, 10 tests.

- [ ] **Step 5: Commit**

```bash
git add personalised_agents/extract/firefox.py personalised_agents/extract/safari.py tests/test_firefox.py tests/test_safari.py
git commit -m "feat: firefox and safari history readers"
```

---

### Task 9: Browser discovery

**Files:**
- Create: `personalised_agents/extract/discovery.py`
- Test: `tests/test_discovery.py`

**Interfaces:**
- Consumes: nothing (pure path logic).
- Produces:
  - `BrowserProfile` frozen dataclass — `browser: str`, `family: str` (one of `chromium`, `firefox`, `safari`), `path: Path`.
  - `candidate_paths(home: Path, platform: str) -> list[BrowserProfile]` — every path a browser *might* be at, existing or not. `platform` is a `sys.platform` value: `darwin` or `linux`.
  - `discover_browsers(home: Path, platform: str, wanted: Sequence[str] = ("auto",)) -> list[BrowserProfile]` — candidates that exist on disk, filtered by `wanted` unless it is `("auto",)`.

- [ ] **Step 1: Write the failing test**

`tests/test_discovery.py`:

```python
from personalised_agents.extract.discovery import candidate_paths, discover_browsers


def test_macos_candidates_cover_the_supported_browsers(tmp_path):
    names = {p.browser for p in candidate_paths(tmp_path, "darwin")}
    assert {"chrome", "arc", "brave", "edge", "firefox", "safari"} <= names


def test_families_are_assigned(tmp_path):
    by_browser = {p.browser: p.family for p in candidate_paths(tmp_path, "darwin")}
    assert by_browser["chrome"] == "chromium"
    assert by_browser["arc"] == "chromium"
    assert by_browser["firefox"] == "firefox"
    assert by_browser["safari"] == "safari"


def test_linux_has_no_safari(tmp_path):
    names = {p.browser for p in candidate_paths(tmp_path, "linux")}
    assert "safari" not in names
    assert "chrome" in names


def test_discovery_returns_only_existing_paths(tmp_path):
    chrome = next(
        p for p in candidate_paths(tmp_path, "darwin") if p.browser == "chrome"
    )
    chrome.path.parent.mkdir(parents=True, exist_ok=True)
    chrome.path.write_bytes(b"")
    found = discover_browsers(tmp_path, "darwin")
    assert [p.browser for p in found] == ["chrome"]


def test_explicit_selection_filters_candidates(tmp_path):
    for profile in candidate_paths(tmp_path, "darwin"):
        profile.path.parent.mkdir(parents=True, exist_ok=True)
        profile.path.write_bytes(b"")
    found = discover_browsers(tmp_path, "darwin", wanted=("firefox",))
    assert {p.browser for p in found} == {"firefox"}


def test_nothing_installed_returns_empty_list(tmp_path):
    assert discover_browsers(tmp_path, "darwin") == []
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `uv run pytest tests/test_discovery.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'personalised_agents.extract.discovery'`.

- [ ] **Step 3: Write the minimal implementation**

`personalised_agents/extract/discovery.py`:

```python
"""Where each browser keeps its history database, per platform.

Firefox profile directories are randomly named, so its candidate is resolved by
globbing. Paths are relative to `home` so tests can point at a tmp directory.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

CHROMIUM_RELATIVE_PATHS = {
    "darwin": {
        "chrome": "Library/Application Support/Google/Chrome/Default/History",
        "arc": "Library/Application Support/Arc/User Data/Default/History",
        "brave": (
            "Library/Application Support/BraveSoftware/Brave-Browser/Default/History"
        ),
        "edge": "Library/Application Support/Microsoft Edge/Default/History",
    },
    "linux": {
        "chrome": ".config/google-chrome/Default/History",
        "brave": ".config/BraveSoftware/Brave-Browser/Default/History",
        "edge": ".config/microsoft-edge/Default/History",
    },
}

FIREFOX_GLOBS = {
    "darwin": "Library/Application Support/Firefox/Profiles/*/places.sqlite",
    "linux": ".mozilla/firefox/*/places.sqlite",
}

SAFARI_RELATIVE_PATH = "Library/Safari/History.db"


@dataclass(frozen=True)
class BrowserProfile:
    browser: str
    family: str
    path: Path


def candidate_paths(home: Path, platform: str) -> list[BrowserProfile]:
    home = Path(home)
    candidates: list[BrowserProfile] = []

    for browser, relative in CHROMIUM_RELATIVE_PATHS.get(platform, {}).items():
        candidates.append(BrowserProfile(browser, "chromium", home / relative))

    glob = FIREFOX_GLOBS.get(platform)
    if glob:
        matches = sorted(home.glob(glob))
        if matches:
            candidates.extend(
                BrowserProfile("firefox", "firefox", match) for match in matches
            )
        else:
            # Keep a placeholder so callers can enumerate supported browsers
            # even when no profile directory exists yet.
            parent = glob.replace("*/places.sqlite", "")
            candidates.append(
                BrowserProfile("firefox", "firefox", home / parent / "places.sqlite")
            )

    if platform == "darwin":
        candidates.append(
            BrowserProfile("safari", "safari", home / SAFARI_RELATIVE_PATH)
        )

    return candidates


def discover_browsers(
    home: Path,
    platform: str,
    wanted: Sequence[str] = ("auto",),
) -> list[BrowserProfile]:
    selection = set(wanted)
    found = [
        profile
        for profile in candidate_paths(home, platform)
        if profile.path.exists()
    ]
    if selection != {"auto"}:
        found = [profile for profile in found if profile.browser in selection]
    return found
```

Note on `test_explicit_selection_filters_candidates`: creating the placeholder Firefox path makes it exist, so it is discovered — that is the intended behaviour.

- [ ] **Step 4: Run the test to verify it passes**

Run: `uv run pytest tests/test_discovery.py -v`
Expected: PASS, 6 tests.

- [ ] **Step 5: Commit**

```bash
git add personalised_agents/extract/discovery.py tests/test_discovery.py
git commit -m "feat: per-platform browser profile discovery"
```

---

### Task 10: Google Takeout merge

**Files:**
- Create: `personalised_agents/extract/takeout.py`
- Test: `tests/test_takeout.py`

**Interfaces:**
- Consumes: `records.Visit`.
- Produces: `read_takeout_history(path: str | Path, browser: str = "takeout") -> list[Visit]` — parses a Google Takeout `BrowserHistory.json` (`{"Browser History": [{"title":…, "url":…, "time_usec":…}, …]}`), skipping entries with no URL, sorted by `visited_at`. Raises `ValueError` on a JSON file lacking the `Browser History` key.

- [ ] **Step 1: Write the failing test**

`tests/test_takeout.py`:

```python
import json
from datetime import datetime, timezone

import pytest

from personalised_agents.extract.takeout import read_takeout_history


def write_takeout(tmp_path, entries):
    path = tmp_path / "BrowserHistory.json"
    path.write_text(json.dumps({"Browser History": entries}))
    return path


def test_parses_entries(tmp_path):
    path = write_takeout(
        tmp_path,
        [
            {"title": "A", "url": "https://example.com/a", "time_usec": 1_700_000_000_000_000},
            {"title": "B", "url": "https://example.org/b", "time_usec": 1_700_000_600_000_000},
        ],
    )
    visits = read_takeout_history(path)
    assert [v.url for v in visits] == ["https://example.com/a", "https://example.org/b"]


def test_time_usec_is_unix_microseconds(tmp_path):
    path = write_takeout(
        tmp_path,
        [{"title": "A", "url": "https://example.com/a", "time_usec": 1_700_000_000_000_000}],
    )
    assert read_takeout_history(path)[0].visited_at == datetime(
        2023, 11, 14, 22, 13, 20, tzinfo=timezone.utc
    )


def test_browser_label_defaults_to_takeout(tmp_path):
    path = write_takeout(
        tmp_path,
        [{"title": "A", "url": "https://example.com/a", "time_usec": 1_700_000_000_000_000}],
    )
    assert read_takeout_history(path)[0].browser == "takeout"


def test_entries_without_a_url_are_skipped(tmp_path):
    path = write_takeout(
        tmp_path,
        [
            {"title": "A", "time_usec": 1_700_000_000_000_000},
            {"title": "B", "url": "https://example.org/b", "time_usec": 1_700_000_600_000_000},
        ],
    )
    assert [v.url for v in read_takeout_history(path)] == ["https://example.org/b"]


def test_visits_are_sorted(tmp_path):
    path = write_takeout(
        tmp_path,
        [
            {"title": "B", "url": "https://example.org/b", "time_usec": 1_700_000_600_000_000},
            {"title": "A", "url": "https://example.com/a", "time_usec": 1_700_000_000_000_000},
        ],
    )
    assert [v.url for v in read_takeout_history(path)] == [
        "https://example.com/a",
        "https://example.org/b",
    ]


def test_wrong_shape_raises(tmp_path):
    path = tmp_path / "BrowserHistory.json"
    path.write_text(json.dumps({"Something Else": []}))
    with pytest.raises(ValueError):
        read_takeout_history(path)
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `uv run pytest tests/test_takeout.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'personalised_agents.extract.takeout'`.

- [ ] **Step 3: Write the minimal implementation**

`personalised_agents/extract/takeout.py`:

```python
"""Google Takeout's BrowserHistory.json, for depth beyond Chrome's local
~90-day retention."""

from __future__ import annotations

import json
from pathlib import Path

from personalised_agents.extract.records import Visit
from personalised_agents.extract.timestamps import firefox_to_datetime

KEY = "Browser History"


def read_takeout_history(path: str | Path, browser: str = "takeout") -> list[Visit]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if KEY not in payload:
        raise ValueError(
            f"{path} does not look like a Takeout export: no {KEY!r} key"
        )

    visits = [
        Visit(
            url=entry["url"],
            title=entry.get("title") or "",
            # time_usec is microseconds since the Unix epoch, same as Firefox.
            visited_at=firefox_to_datetime(entry["time_usec"]),
            browser=browser,
        )
        for entry in payload[KEY]
        if entry.get("url")
    ]
    visits.sort(key=lambda v: v.visited_at)
    return visits
```

- [ ] **Step 4: Run the test to verify it passes**

Run: `uv run pytest tests/test_takeout.py -v`
Expected: PASS, 6 tests.

- [ ] **Step 5: Commit**

```bash
git add personalised_agents/extract/takeout.py tests/test_takeout.py
git commit -m "feat: google takeout history merge"
```

---

### Task 11: Aggregation pipeline and summary

**Files:**
- Create: `personalised_agents/extract/pipeline.py`
- Test: `tests/test_pipeline.py`

**Interfaces:**
- Consumes: `records.Visit`, `records.HistoryRecord`, `sessions.assign_sessions`, `config.ExtractConfig`.
- Produces:
  - `aggregate(visits: Sequence[Visit], config: ExtractConfig) -> list[HistoryRecord]` — sessionises, then collapses to one record per `(browser, url)`, sorted by first visit time. Title is the most recent non-empty title seen for that URL.
  - `BrowserSummary` frozen dataclass — `browser: str`, `visit_count: int`, `url_count: int`, `first_visit: datetime | None`, `last_visit: datetime | None`.
  - `summarise(records: Sequence[HistoryRecord]) -> list[BrowserSummary]` — one row per browser, alphabetical.
  - `format_summary(summaries: Sequence[BrowserSummary]) -> str` — a plain-text table for the CLI.

- [ ] **Step 1: Write the failing test**

`tests/test_pipeline.py`:

```python
from datetime import datetime, timedelta, timezone

from personalised_agents.config import ExtractConfig
from personalised_agents.extract.pipeline import aggregate, format_summary, summarise
from personalised_agents.extract.records import Visit

BASE = datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc)
CONFIG = ExtractConfig()


def visit(minutes, url="https://example.com/a", title="Example", browser="chrome"):
    return Visit(url=url, title=title, visited_at=BASE + timedelta(minutes=minutes), browser=browser)


def test_one_record_per_url():
    records = aggregate([visit(0), visit(5), visit(0, url="https://example.org/b")], CONFIG)
    assert {r.url for r in records} == {"https://example.com/a", "https://example.org/b"}


def test_repeat_visits_collapse_into_parallel_arrays():
    record = aggregate([visit(0), visit(5)], CONFIG)[0]
    assert record.visit_count == 2
    assert len(record.session_ids) == 2
    assert len(record.dwell_seconds) == 2


def test_same_url_in_different_browsers_stays_separate():
    records = aggregate([visit(0), visit(0, browser="firefox")], CONFIG)
    assert {r.browser for r in records} == {"chrome", "firefox"}


def test_session_ids_reflect_the_gap():
    record = aggregate([visit(0), visit(60)], CONFIG)[0]
    assert record.session_ids[0] != record.session_ids[1]


def test_title_uses_the_most_recent_non_empty():
    record = aggregate([visit(0, title="Old"), visit(5, title=""), visit(10, title="New")], CONFIG)[0]
    assert record.title == "New"


def test_records_sorted_by_first_visit():
    records = aggregate([visit(10, url="https://example.org/b"), visit(0)], CONFIG)
    assert records[0].url == "https://example.com/a"


def test_summary_counts_per_browser():
    records = aggregate([visit(0), visit(5), visit(0, browser="firefox")], CONFIG)
    summaries = {s.browser: s for s in summarise(records)}
    assert summaries["chrome"].visit_count == 2
    assert summaries["chrome"].url_count == 1
    assert summaries["firefox"].visit_count == 1


def test_summary_date_range():
    summary = summarise(aggregate([visit(0), visit(60)], CONFIG))[0]
    assert summary.first_visit == BASE
    assert summary.last_visit == BASE + timedelta(minutes=60)


def test_format_summary_mentions_each_browser():
    text = format_summary(summarise(aggregate([visit(0), visit(0, browser="firefox")], CONFIG)))
    assert "chrome" in text and "firefox" in text


def test_empty_input():
    assert aggregate([], CONFIG) == []
    assert summarise([]) == []
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `uv run pytest tests/test_pipeline.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'personalised_agents.extract.pipeline'`.

- [ ] **Step 3: Write the minimal implementation**

`personalised_agents/extract/pipeline.py`:

```python
"""Collapse sessionised visits into one record per URL, and describe the result."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from datetime import datetime
from typing import Sequence

from personalised_agents.config import ExtractConfig
from personalised_agents.extract.records import HistoryRecord, Visit
from personalised_agents.extract.sessions import SessionedVisit, assign_sessions


@dataclass(frozen=True)
class BrowserSummary:
    browser: str
    visit_count: int
    url_count: int
    first_visit: datetime | None
    last_visit: datetime | None


def aggregate(visits: Sequence[Visit], config: ExtractConfig) -> list[HistoryRecord]:
    sessioned = assign_sessions(
        visits,
        gap_minutes=config.session_gap_minutes,
        max_dwell_seconds=config.max_dwell_seconds,
        default_dwell_seconds=config.default_dwell_seconds,
    )

    grouped: "OrderedDict[tuple[str, str], list[SessionedVisit]]" = OrderedDict()
    for item in sessioned:
        grouped.setdefault((item.visit.browser, item.visit.url), []).append(item)

    records = []
    for (browser, url), items in grouped.items():
        items.sort(key=lambda i: i.visit.visited_at)
        titles = [i.visit.title for i in items if i.visit.title]
        records.append(
            HistoryRecord(
                url=url,
                title=titles[-1] if titles else "",
                browser=browser,
                visit_times=tuple(i.visit.visited_at for i in items),
                session_ids=tuple(i.session_id for i in items),
                dwell_seconds=tuple(i.dwell_seconds for i in items),
            )
        )

    records.sort(key=lambda r: (r.visit_times[0], r.browser, r.url))
    return records


def summarise(records: Sequence[HistoryRecord]) -> list[BrowserSummary]:
    by_browser: dict[str, list[HistoryRecord]] = {}
    for record in records:
        by_browser.setdefault(record.browser, []).append(record)

    summaries = []
    for browser in sorted(by_browser):
        group = by_browser[browser]
        times = [t for record in group for t in record.visit_times]
        summaries.append(
            BrowserSummary(
                browser=browser,
                visit_count=len(times),
                url_count=len(group),
                first_visit=min(times) if times else None,
                last_visit=max(times) if times else None,
            )
        )
    return summaries


def format_summary(summaries: Sequence[BrowserSummary]) -> str:
    if not summaries:
        return "No history found."

    def day(value: datetime | None) -> str:
        return value.date().isoformat() if value else "-"

    lines = [f"{'browser':<10} {'urls':>8} {'visits':>8}  range"]
    for summary in summaries:
        lines.append(
            f"{summary.browser:<10} {summary.url_count:>8} {summary.visit_count:>8}"
            f"  {day(summary.first_visit)} → {day(summary.last_visit)}"
        )
    return "\n".join(lines)
```

- [ ] **Step 4: Run the test to verify it passes**

Run: `uv run pytest tests/test_pipeline.py -v`
Expected: PASS, 10 tests.

- [ ] **Step 5: Commit**

```bash
git add personalised_agents/extract/pipeline.py tests/test_pipeline.py
git commit -m "feat: visit aggregation and per-browser summary"
```

---

### Task 12: Wire up the extract CLI

**Files:**
- Create: `personalised_agents/extract/cli.py`
- Modify: `personalised_agents/cli.py`, `README.md`
- Test: `tests/test_extract_cli.py`, `tests/test_cli.py` (modify)

**Interfaces:**
- Consumes: everything above.
- Produces:
  - `extract.cli.add_parser(subparsers) -> None` — registers the `extract` subcommand.
  - `extract.cli.run(args: argparse.Namespace) -> int` — reads history, writes JSONL, prints the summary; returns 0 on success, 1 when no browsers were found.
  - `extract.cli.collect_visits(profiles, takeout_path) -> list[Visit]` — dispatches each profile to its family's reader.
  - CLI flags: `--config PATH` (default `config.yaml`), `--output PATH` (overrides config), `--browser NAME` (repeatable, overrides config), `--takeout PATH`, `--home PATH` (default `Path.home()`, exists so tests can redirect discovery).

- [ ] **Step 1: Write the failing test**

`tests/test_extract_cli.py`:

```python
import json

from personalised_agents.cli import main
from personalised_agents.extract.records import read_jsonl
from tests.fixtures.synthetic_db import make_chromium_db


def fake_home_with_chrome(tmp_path):
    home = tmp_path / "home"
    db = home / "Library/Application Support/Google/Chrome/Default/History"
    make_chromium_db(
        db,
        [
            ("https://example.com/a", "A", [13_350_000_000_000_000, 13_350_000_600_000_000]),
            ("https://example.org/b", "B", [13_350_000_300_000_000]),
        ],
    )
    return home


def test_writes_history_jsonl(tmp_path, capsys):
    home = fake_home_with_chrome(tmp_path)
    output = tmp_path / "data" / "history.jsonl"
    code = main(["extract", "--home", str(home), "--output", str(output)])
    assert code == 0
    records = read_jsonl(output)
    assert {r.url for r in records} == {"https://example.com/a", "https://example.org/b"}


def test_prints_a_summary(tmp_path, capsys):
    home = fake_home_with_chrome(tmp_path)
    main(["extract", "--home", str(home), "--output", str(tmp_path / "history.jsonl")])
    out = capsys.readouterr().out
    assert "chrome" in out
    assert "visits" in out


def test_no_browsers_found_is_an_error(tmp_path, capsys):
    code = main(["extract", "--home", str(tmp_path / "empty"), "--output", str(tmp_path / "h.jsonl")])
    assert code == 1
    assert "no browser history" in capsys.readouterr().err.lower()


def test_takeout_is_merged(tmp_path):
    home = fake_home_with_chrome(tmp_path)
    takeout = tmp_path / "BrowserHistory.json"
    takeout.write_text(
        json.dumps(
            {
                "Browser History": [
                    {"title": "C", "url": "https://test.invalid/c", "time_usec": 1_700_000_000_000_000}
                ]
            }
        )
    )
    output = tmp_path / "history.jsonl"
    main(["extract", "--home", str(home), "--takeout", str(takeout), "--output", str(output)])
    records = read_jsonl(output)
    assert "takeout" in {r.browser for r in records}


def test_browser_flag_filters(tmp_path):
    home = fake_home_with_chrome(tmp_path)
    output = tmp_path / "history.jsonl"
    code = main(
        ["extract", "--home", str(home), "--browser", "firefox", "--output", str(output)]
    )
    assert code == 1
```

In `tests/test_cli.py`, replace `test_unknown_command_exits_nonzero` with:

```python
def test_unknown_command_exits_nonzero():
    with pytest.raises(SystemExit) as exc:
        main(["nonsense"])
    assert exc.value.code != 0


def test_extract_subcommand_is_registered():
    from personalised_agents.cli import build_parser

    actions = [a for a in build_parser()._actions if a.dest == "command"]
    assert "extract" in actions[0].choices
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `uv run pytest tests/test_extract_cli.py tests/test_cli.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'personalised_agents.extract.cli'`.

- [ ] **Step 3: Write the minimal implementation**

`personalised_agents/extract/cli.py`:

```python
"""The `extract` subcommand: local browser databases → data/history.jsonl."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

from personalised_agents.config import load_config
from personalised_agents.extract.chromium import read_chromium_history
from personalised_agents.extract.discovery import BrowserProfile, discover_browsers
from personalised_agents.extract.firefox import read_firefox_history
from personalised_agents.extract.pipeline import aggregate, format_summary, summarise
from personalised_agents.extract.records import Visit, write_jsonl
from personalised_agents.extract.safari import read_safari_history
from personalised_agents.extract.takeout import read_takeout_history

READERS = {
    "chromium": read_chromium_history,
    "firefox": read_firefox_history,
    "safari": read_safari_history,
}


def add_parser(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser(
        "extract", help="Read local browser history into data/history.jsonl"
    )
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--output", default=None)
    parser.add_argument(
        "--browser",
        action="append",
        dest="browsers",
        default=None,
        help="Limit to this browser. Repeatable.",
    )
    parser.add_argument("--takeout", default=None, help="Path to BrowserHistory.json")
    parser.add_argument("--home", default=None, help="Override the home directory")
    parser.set_defaults(func=run)


def collect_visits(
    profiles: Sequence[BrowserProfile], takeout_path: str | None
) -> list[Visit]:
    visits: list[Visit] = []
    for profile in profiles:
        reader = READERS[profile.family]
        visits.extend(reader(profile.path, profile.browser))
    if takeout_path:
        visits.extend(read_takeout_history(takeout_path))
    return visits


def run(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    home = Path(args.home) if args.home else Path.home()
    wanted = tuple(args.browsers) if args.browsers else config.extract.browsers

    profiles = discover_browsers(home, sys.platform, wanted=wanted)
    if not profiles and not args.takeout:
        print(
            f"No browser history found under {home} for: {', '.join(wanted)}",
            file=sys.stderr,
        )
        return 1

    visits = collect_visits(profiles, args.takeout)
    records = aggregate(visits, config.extract)
    output = Path(args.output or config.extract.output_path)
    count = write_jsonl(records, output)

    print(format_summary(summarise(records)))
    print(f"\nWrote {count} records to {output}")
    return 0
```

Rewrite `personalised_agents/cli.py`:

```python
"""Top-level command dispatcher for the personalised-agents pipeline."""

from __future__ import annotations

import argparse
import sys

from personalised_agents import __version__
from personalised_agents.extract import cli as extract_cli


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="personalised-agents",
        description="Turn your browsing history into a personalized model.",
    )
    parser.add_argument("--version", action="version", version=__version__)
    subparsers = parser.add_subparsers(dest="command", metavar="COMMAND")
    extract_cli.add_parser(subparsers)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_usage(file=sys.stderr)
        return 2
    return args.func(args)
```

In `README.md`, replace the Quick start section with:

```markdown
## Quick start

    uv sync

Stage 1 — read your local browser history into `data/history.jsonl`:

    uv run personalised-agents extract

It prints a per-browser summary (URLs, visits, date range) so you can see what
you are working with. Useful flags:

    --browser chrome        # limit to one browser; repeatable
    --takeout PATH          # merge a Google Takeout BrowserHistory.json
    --output PATH           # override config.yaml's output path

Chrome keeps roughly 90 days of history locally. For more depth, export your
history from Google Takeout and pass it with `--takeout`.
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `uv run pytest tests/ -v`
Expected: PASS, the full suite (~80 tests).

- [ ] **Step 5: Verify the real command runs**

Run: `uv run personalised-agents extract --help`
Expected: usage text listing `--browser`, `--takeout`, `--output`, `--home`.

- [ ] **Step 6: Confirm nothing personal is staged**

Run: `git status --short` and `git check-ignore -v data/history.jsonl`
Expected: no `data/` entries in the status output; `check-ignore` reports the `data/` rule matched.

- [ ] **Step 7: Commit**

```bash
git add personalised_agents/extract/cli.py personalised_agents/cli.py README.md tests/test_extract_cli.py tests/test_cli.py
git commit -m "feat: extract CLI wiring history databases to data/history.jsonl"
```

---

## Done when

- `uv run pytest` is green.
- `uv run personalised-agents extract` produces `data/history.jsonl` on a real machine and prints a per-browser summary.
- `git status` shows no personal artifacts, and `data/` is ignored.
- No test in the suite makes a network call or reads a real browser profile.
