# personalised-agents — Pipeline in the App

**Date:** 2026-10-24
**Status:** Draft for review
**Amends:** `2026-08-30-curation-tool-design.md` (a `pipeline` tab; the
server launches pipeline stages) and `2026-10-23-evaluate-benchmark-design.md`
(`--smoke` records its result) — see Amendments at the end.

## Goal

Open `personalised-agents curate` and see, on one page, where the pipeline
stands and what to do next, then do it from there. The whole pipeline
(collecting, reviewing, building evals, training, comparing) can be driven
from the app without the terminal, except launching the app itself. Agents
working on the repo get two short architecture documents so they extend the
system instead of reinventing parts of it.

Success: on the user's real data the pipeline tab shows the correct phase,
step and Next action at every point of one complete run; every runnable step
can be started, watched and stopped from the app; and a fresh agent session
finds `docs/design.md` and `docs/decomposition.md` through `CLAUDE.md` /
`AGENTS.md`.

## Non-goals

- Anything running in the browser beyond display and button clicks. All
  work runs locally: Python for pipeline logic and stages, the existing Node
  server to launch them.
- New storage. State stays in the existing files under `data/`. A local
  SQLite index is a recorded future option (§12), only if `status` becomes
  slow; this design does not need it.
- Keys persisted anywhere by this project. App-entered keys live in server
  memory for the session.
- An eval-draft review tab (draft editing stays in an editor for now;
  later work "C"), and plan 6b's blind eval / chat modes.
- Remote access. The server stays bound to 127.0.0.1 behind the session
  token and Host check.

## Decisions and why

1. **Python decides, Node launches, the browser displays.** Python already
   owns every stage's files and rules, so a new `personalised-agents status`
   computes the pipeline state and the table of runnable actions. The Node
   server only asks for that status and launches actions from it. Rejected:
   the server reading `data/` itself (a second copy of every rule, bound to
   drift), and rewriting the server in Python (large, no user benefit).
2. **Four phases, steps inside them.** The user thinks in four phases:
   curate data, prepare evals, train, compare. The tab leads with those and
   expands the current one into its steps.
3. **Keys pasted in the app, memory only** (user's choice). Keys already in
   the environment that launched `curate` are used too; app-entered ones
   override them for the session. Nothing is written to disk.
4. **One job at a time, any job stoppable.** Every stage already saves its
   state on Ctrl-C and resumes, so Stop sends SIGINT and the next Run
   continues.
5. **Docs for agents first.** `docs/design.md` and `docs/decomposition.md`
   are written before any code in this plan, and later work must follow
   them.
6. **Build in two plans.** 7a: docs, `status`, read-only pipeline tab.
   7b: running stages from the app.

## 1. Architecture

```
Browser — pipeline tab (display + clicks only)
   │ GET  /api/pipeline         status as JSON (+ the running job, if any)
   │ POST /api/run {action}     run one offered action            (7b)
   │ GET  /api/run/events       live log, server-sent events        (7b)
   │ POST /api/run/stop         SIGINT the running job              (7b)
   │ GET/POST /api/keys         which keys are set / set a key      (POST 7b)
   ▼
Node server (web/server, existing) ──spawns──▶ PA_PYTHON -m personalised_agents.cli …
                                    ──spawns──▶ PA_PYTHON -m personalised_agents.cli status --json
```

- `personalised-agents curate` passes the server three more environment
  variables: `PA_PYTHON` (`sys.executable`, the venv's interpreter),
  `PA_REPO_ROOT` (the directory `curate` was started from, used as the
  working directory of every launched command) and the session token it
  already passes.
- The browser never sees a command line, a file path to execute, or a key.

## 2. Phases and steps

`status` evaluates every step from the files in `data/` (and the
environment for keys and Modal). Step states: `done`, `review` (waiting on
the user), `ready` (an action can run), `blocked` (with the reasons),
`stale` (done once, but an input changed since). The server overlays
`running` for the step whose action it is running.

### Phase 1 — Curate data

| Step | done | review | ready (action) | blocked / stale |
|---|---|---|---|---|
| extract | `data/history.jsonl` exists | — | `extract` | — |
| domains | candidates exist and ≥1 domain kept | candidates exist, none kept → domains tab | `enrich-filter` | no history · stale if candidates are older than history |
| corpus | every page summarised and `clusters.json` exists | — | `enrich-confirmed` (no pages) or `enrich-recluster` (pages, no clusters) | no kept domains · Anthropic key |
| intent | every cluster record decided and ≥1 kept | undecided cluster records → intent tab | `enrich-intent` (no records, or rejects to retry) | no clusters · Anthropic key |
| global card | global record kept or edited | global record undecided → intent tab | `enrich-intent` | intent not reviewed |

### Phase 2 — Prepare evals

| Step | done | review | ready (action) | blocked / stale |
|---|---|---|---|---|
| eval set | `evalset.json` loads and its `holdout_fraction` matches | draft exists, not frozen → "edit `data/eval/draft.yaml`" with `evaluate-freeze` | `evaluate-build` | no global card · Anthropic key · stale if `holdout_fraction` changed |
| modal | `modal_configured()` | — | `modal-connect` | — |
| smoke | `data/eval/smoke.json` records a pass | — | `evaluate-smoke` | Modal |
| baselines | every baseline answer exists and every baseline battle is judged, and the pre-training check is OK | judged, but the pre-training check warns → read `report.md` | `evaluate-run` (also when a judge batch is pending: "collect") | eval set · Modal · Anthropic key |

### Phase 3 — Train

| Step | done | review | ready (action) | blocked / stale |
|---|---|---|---|---|
| synthesize | candidates exist and are newer than `intent.jsonl` | — | `synthesize` | global card not reviewed · Anthropic key · stale if older than `intent.jsonl` |
| examples | no flagged candidate unreviewed (the exporter's own `needs_review` count) | N flagged unreviewed → examples tab | — | no candidates |
| export | `sft_dataset.jsonl` is newer than the candidates and than the latest examples decision | — | `export` | no candidates · stale otherwise |
| train | `models.json` → `current` is verified and was trained on the current dataset's sha256 | — | `train`; a run in flight shows "on Together — resume" | no dataset · Together key · stale if the dataset changed |

### Phase 4 — Compare

| Step | done | review | ready (action) | blocked / stale |
|---|---|---|---|---|
| adapter smoke | `smoke.json` records a pass for the current adapter's sha256 | — | `evaluate-smoke` | no verified adapter · Modal |
| fine-tuned eval | every fine-tuned answer exists and its battles are judged; summary shows the leaderboard line | — | `evaluate-run` | adapter · eval set · Modal · Anthropic key |

### Phase state and Next

- A phase is `done` when all its steps are; `stale` if any step is stale;
  otherwise it reports its first non-done step.
- **Next** is the first step, in phase order, that is `review`, `ready` or
  `stale`. Phases 2 and 3 do not block each other (only phase 4 needs
  both); the order is the recommendation, because the pre-training check
  can save the training cost.
- `status` never runs anything, makes no network calls, and stays under
  about a second on the user's data (1,203 pages, 62k visits).

## 3. `status` output

`personalised-agents status` prints the phases and Next as text;
`--json` prints:

```json
{
  "version": 1,
  "generated_at": "2026-10-24T18:00:00Z",
  "next": {"phase": "curate", "step": "intent", "kind": "review",
           "title": "Review 12 intent narratives",
           "why": "They feed the cheat sheet and the training data.",
           "action": null, "tab": "intent"},
  "phases": [
    {"id": "curate", "title": "Curate data", "state": "review",
     "summary": "12 narratives to review",
     "steps": [
       {"id": "extract", "title": "extract", "state": "done",
        "summary": "62,433 visits", "blocked_by": [], "tab": null,
        "actions": ["extract"]}
     ]}
  ],
  "actions": {
    "enrich-intent": {"id": "enrich-intent", "label": "Write intent narratives",
                      "argv": ["enrich", "--intent"], "confirm_flag": null,
                      "keys": ["anthropic"],
                      "sends": "cluster evidence (titles, trails, dwell, dates) → Anthropic",
                      "cost": "under $1"}
  },
  "keys": {"anthropic": true, "together": false, "openai": false, "modal": true}
}
```

- `actions` lists only actions offered right now (a step `ready` or `stale`).
- `cost` is computed where an estimator exists: `evaluate-build`
  (`estimate_drafting`), `evaluate-run` (`estimate_run` over the real plan)
  and `train` (`estimate_cost` over the real dataset). Otherwise a fixed
  range from the README.
- `confirm_flag` is `"--yes"` for `evaluate-build`, `evaluate-run`,
  `evaluate-smoke` and `train`, which prompt in the terminal.
- `keys` reports presence only. `status` reads keys from its own
  environment; the server launches it with the app-entered keys added, so
  the dashboard reflects both.

**No duplicated logic:** `evaluate`'s planning (what to generate, which
battles, the estimate) moves out of `evaluate/cli.py` into
`evaluate/planning.py`, used by both the CLI and `status`. `train` and
`export` likewise expose the functions `status` needs (dataset sha and
estimate; the `needs_review` count) instead of `status` re-deriving them.

### The action table

| id | command | keys | sends | cost |
|---|---|---|---|---|
| `extract` | `extract` | — | nothing (local) | free |
| `enrich-filter` | `enrich --filter` | — | nothing (local) | free |
| `enrich-confirmed` | `enrich --confirmed` | anthropic | text of pages on kept domains → Anthropic | ~$1–9 |
| `enrich-recluster` | `enrich --recluster` | anthropic | page titles → Anthropic (cluster labels) | cents |
| `enrich-intent` | `enrich --intent` | anthropic | cluster evidence → Anthropic | under $1 |
| `evaluate-build` | `evaluate --build --yes` | anthropic | source summaries + global narrative → Anthropic | computed |
| `evaluate-freeze` | `evaluate --freeze` | — | nothing (local) | free |
| `modal-connect` | `python -m modal token new` | — | opens your browser to log in to Modal | free |
| `evaluate-smoke` | `evaluate --smoke --yes` | — | two test questions (+ adapter) → Modal | a few cents |
| `evaluate-run` | `evaluate --yes` | anthropic (openai optional) | questions, cheat sheet, adapter → Modal; questions → OpenAI; answers → Anthropic | computed |
| `synthesize` | `synthesize` | anthropic | page texts + narratives → Anthropic | a few dollars |
| `export` | `export` | — | nothing (local) | free |
| `train` | `train --yes` | together | the exported dataset → Together | computed (~$4) |

## 4. The pipeline tab

Same look as the existing tabs: monospace, 720px column, bordered white
cards, black active tab, grey secondary text, existing green and orange
only.

- `pipeline` is the first tab and the one the app opens on.
- **Next card** at the top: title, one-line why, cost when there is one,
  one button — "open <tab>" for a review, "run" for an action (7a: shows
  the command to type instead).
- **Phases** below: `1 Curate data`, `2 Prepare evals`, `3 Train`,
  `4 Compare`. Non-current phases collapse to one line (state + summary);
  the current one is expanded; any can be clicked open. Steps render as
  `<glyph> <title> <summary> <action>`, with glyphs `✓` done, `●` review,
  `▶` ready, `·` blocked (followed by "needs: …"), `!` stale, `…` running.
- **Run card** (7b), under the step: "Sends: … · Cost: … · [run] [cancel]";
  while running, a scrolling log (same font, fixed height) with [stop];
  when finished, the exit status, and the dashboard refreshes.
- **Keys line** at the bottom: `Anthropic ✓ · Together – · OpenAI – ·
  Modal ✓ [keys]`. `[keys]` (7b) opens password inputs; values are never
  shown back.
- Keyboard: `n` performs Next, `r` refreshes. Keys are ignored while an
  input has focus (the existing `guardedKey`).

## 5. Running a stage (7b)

1. The user confirms in the run card.
2. `POST /api/run {action}`. The server re-runs `status --json`, refuses
   (400) if the action is not offered, refuses (409) if a job is running,
   then spawns `[PA_PYTHON, "-m", "personalised_agents.cli", ...argv]`
   (plus `confirm_flag`), working directory `PA_REPO_ROOT`, stdin closed,
   `PYTHONUNBUFFERED=1`, environment = the server's own plus app-entered
   keys (`ANTHROPIC_API_KEY`, `TOGETHER_API_KEY`, `OPENAI_API_KEY`).
   `modal-connect` spawns `[PA_PYTHON, "-m", "modal", "token", "new"]`.
3. Output lines (stdout and stderr) are scrubbed of every known key value,
   kept in memory (the last 2,000 lines) and appended to
   `data/pipeline/logs/<UTC time>-<action>.log`.
4. `GET /api/run/events` (server-sent events) replays the kept lines, then
   streams new ones, then an `end` event with the exit code. A reloaded page
   reattaches.
5. `POST /api/run/stop` sends SIGINT. The stage saves its state; the step
   shows `stale`/`ready` again with the action to resume.
6. Closing the browser does not stop a job. Stopping the server (Ctrl-C on
   `curate`) forwards SIGINT to the job before exiting.

## 6. Keys

- `GET /api/keys` → `{"anthropic": "env" | "app" | null, "together": …,
  "openai": …, "modal": "configured" | null}`. Never a value.
- `POST /api/keys {"name": "anthropic", "value": "..."}` (7b) sets the
  session key; an empty value clears it. Names outside the three are
  refused.
- Keys are passed only in the environment of `status` and of launched
  actions, and scrubbed from every log line.

## 7. Security

- Every new route sits behind the existing `hostGuard` and `tokenGuard`;
  the server stays on 127.0.0.1.
- The browser sends an action id; the command comes only from the action
  table in `status`'s own output, re-read at run time. No request field is
  ever placed on a command line.
- One job at a time in the server; the stages' own locks (`TrainLock`,
  `evaluate`'s lock) remain the backstop.

## 8. Changes outside the new code

- `evaluate --smoke` writes `data/eval/smoke.json`
  (`{"passed": bool, "adapter_sha256": str | null, "at": "..."}`) so
  `status` can mark the smoke steps done.
- `curate` passes `PA_PYTHON` and `PA_REPO_ROOT` to the server.
- `evaluate/planning.py` takes over `evaluate/cli.py`'s planning (§3).

## 9. Docs for agents

Written first, in plan 7a, and kept current by every later plan:

- **`docs/design.md`**: what the system is for; the four phases and their
  steps; data flow and the files each step reads and writes; the network
  seams (`claude_batch`, `together_client`, `evaluate/backends`) and that
  nothing else touches a network; the privacy rules (what leaves the
  machine, `data/` and `*.jsonl` never committed, keys env/memory only);
  resumability, locks and "confirm before spending"; "the browser only
  displays — Python decides — Node launches".
- **`docs/decomposition.md`**: the module map (each package and what it
  owns); allowed import directions; where new code goes (a new stage, a new
  provider seam, a new review tab, a new pipeline step); and the "use this,
  don't rebuild it" list: Claude calls via `claude_batch` (with
  `NO_THINKING`); resumable batches via `evaluate/batches`; append-only
  records via `evaluate/store`; review decisions via `curate/store`;
  locking via `TrainLock`; pipeline state via `pipeline/status`; costs via
  each stage's estimator.
- **`CLAUDE.md`** and **`AGENTS.md`** (same content): a few lines pointing
  to both documents, the test commands (`uv run pytest -q`, `cd web && npm
  test`), and the privacy rules.

## 10. Module layout

```
personalised_agents/pipeline/
  __init__.py
  steps.py     the four phases and their steps: state rules (§2)
  actions.py   the action table (§3)
  status.py    assemble phases, Next, actions, keys → dict; text rendering
  cli.py       `personalised-agents status [--json]`
personalised_agents/evaluate/planning.py   (moved out of evaluate/cli.py)
web/server/pipeline.ts   status provider + job runner (spawn injectable)
web/server/keys.ts       session keys, presence, scrubbing
web/src/PipelineMode.tsx the tab
docs/design.md, docs/decomposition.md, CLAUDE.md, AGENTS.md
```

## 11. Build order

- **Plan 7a:** the docs; `pipeline/` and `status [--json]`;
  `evaluate/planning.py`; `smoke.json`; `PA_PYTHON`/`PA_REPO_ROOT`;
  `GET /api/pipeline`, `GET /api/keys`; the read-only pipeline tab (Next
  card, phases, steps, keys line). Review steps open their tab; runnable
  steps show the command to type.
- **Plan 7b:** run, events, stop, `POST /api/keys`, the run card, the keys
  panel, `modal-connect`.

## 12. Future (not in this design)

- A local SQLite index of `data/` if `status` ever exceeds about a second.
- Eval-draft review tab ("C"), so editing `draft.yaml` moves into the app.
- Plan 6b's blind eval and chat modes, which will appear as phase-4 steps.

## Testing

No network, no real data, as everywhere else.

- **`pipeline` (pytest):** fixture `data/` trees built in `tmp_path` for
  each situation — empty; after extract; domains to review; corpus without
  clusters; intent to review; global card to review; draft not frozen;
  Modal missing; baselines judged with the check warning and with it OK;
  synthesize stale; examples to review; export stale; training in flight;
  everything done. Each asserts phase states, step states, Next and the
  offered actions. Plus: the action table's commands, keys and
  `confirm_flag`; computed costs equal the stage estimators' figures;
  `status --json` is valid JSON with no key values in it; `status` makes
  no network call (network seams faked to fail).
- **`evaluate/planning.py`:** the existing `evaluate` CLI tests stay green
  unchanged; planning gets direct tests for the counts `status` uses.
- **Server (vitest):** `GET /api/pipeline` with a fake status provider;
  running only offered actions; 409 while a job runs; SSE replay and end
  event; stop sends SIGINT; keys never returned; key values scrubbed from
  log lines; the token and Host guards on every new route. The spawner is
  injected, so no Python runs in these tests.
- **UI (testing-library):** phases render with the current one expanded;
  the Next card's button; blocked steps list their needs; the run card's
  confirm/stop flow against a fake API; `n`/`r` keys; keys line shows
  presence only.

## Amendments to existing specs

1. **Curation spec:** the app gains a `pipeline` tab (first, default) and
   a server that launches pipeline stages under §5–§7's rules. Its
   privacy posture (127.0.0.1, token, Host check) extends to the new
   routes.
2. **Evaluate benchmark spec:** `--smoke` records its result in
   `data/eval/smoke.json`; `evaluate`'s planning moves to
   `evaluate/planning.py`, shared with `status`.
