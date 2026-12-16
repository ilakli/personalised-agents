# personalised-agents — Decomposition

Which module owns what, which way imports go, and where new code belongs.
If what you need is listed under "Use this", use it — do not write a
second one.

## Module map

**Shared — `personalised_agents/`**

| Module | Owns |
|---|---|
| `config.py` | `config.yaml` → one frozen dataclass per stage; `require_env` for secrets; `load_env_file` for the git-ignored `.env` |
| `cli.py` | the `personalised-agents` dispatcher; each stage registers `add_parser` |
| `claude_batch.py` | the only Anthropic seam: `AnthropicBatchClient` (`submit` / `wait` / `run`), `NO_THINKING`, `parse_json_reply` |
| `together_client.py` | the only Together seam: `TogetherFineTuneClient` |

**Stages**

| Package | Owns |
|---|---|
| `extract/` | browser databases → records → sessions → `data/history.jsonl` (chromium, firefox, safari, takeout, discovery, dbcopy, timestamps, sessions, records, pipeline, cli) |
| `capture/` | local-only 127.0.0.1 receiver, IndexedDB-backed extension ingest, `data/captures/` store, optional macOS LaunchAgent (`store`, `server`, `launchd`, `cli`) |
| `importers/` | built-in data connectors → `data/captures/`: `folder` (`.md`/`.txt`/`.docx`/`.html`/optional `.pdf`), `ai_chats` (ChatGPT & Claude exports), `goodreads` (CSV), `github` (official REST API via `GITHUB_TOKEN`/`gh`), `registry` (shared connector catalog), `cli` |
| `mcp/` | zero-dependency local-only stdio MCP server (`server`, `memory`, `cli`) exposing `pa_status`, `pa_capture_status`, `pa_corpus_summary`, `pa_list_connectors`, `pa_ingest_documents`, `pa_search_memory`, and `pa_read_memory` |
| `serve/` | private scale-to-zero Modal OpenAI-compatible vLLM endpoint for your trained LoRA (`modal_serve`, `modal_backend`, `config_gen`, `cli`) with client snippets for Goose, Jan, and OpenClaw |
| `enrich/` | privacy filter (`filtering`), domain gate (`gate`), `search` (search-query parsing), `content` (read one page: structured data, text, the check against the browser's title), `fetch` (prefers `data/captures/` before HTTP), `browser_fetch` (optional Playwright fallback), `summarise`, `scoring`, `clusters`, `profile`, `trends`, `trails`; the intent layer (`intent`, `intent_prompts`, `intent_validate`, `intent_run`); `cli` |
| `curate/` | `store.py`: review decisions (append-only, effective = last per item); `cli.py` launches the web app |
| `synthesize/` | `inputs` (corpus bundle, held-out split), `prompts`, `candidates`, `validate`, `generic`, `cli` |
| `taste/` | `measure` (which side a text is on), `pool` (axes, pairs, files), `prompts`, `narrowing` (when an axis settles), `profile` (draft, review, preferences), `cli` |
| `export/` | `exporter` (decisions → dataset + preferences), `cli` (`select_from_files`) |
| `train/` | `dataset` (row checks, split, estimate), `runs` (`models.json`, run identity, `TrainLock`), `flow` (phase machine), `cli` |
| `evaluate/` | `store`, `sources`, `evalset`, `batches`, `arms`, `style`, `vllm_side`, `modal_app`, `backends`, `runner`, `human` (default blind human Arena scoring), `judge` (optional `--claude-judge`), `report`, `costs`, `planning`, `cli` |
| `pipeline/` | `snapshot` (facts read from `data/`), `steps` (state rules), `actions` (the command allowlist), `status` (phases, Next, JSON/text), `cli` |

**Web app — `web/` (TypeScript)**

| File | Owns |
|---|---|
| `server/app.ts` | routes |
| `server/security.ts` | Host and token guards |
| `server/queue.ts`, `server/store.ts` | review queues and decisions |
| `server/pipeline.ts` | runs `status --json` (command runner injectable) |
| `server/taste.ts` (`web/server/taste.ts`) | the twin of `taste/narrowing.py`, locked by `tests/fixtures/taste_vectors.json` |
| `server/arena.ts` (`web/server/arena.ts`) | blind 20-question human A/B queue & reveal scorecard (mirrors `evaluate/human.py`) |
| `server/keys.ts` | which API keys are set — never their values |
| `server/index.ts` | entry point (127.0.0.1) |
| `src/App.tsx` | tabs; `src/<Name>Mode.tsx` one per tab; `src/useReview.ts` review state; `src/api.ts` fetch with the token; `src/keys.ts` keyboard guard; `src/TasteMode.tsx`, `src/StyleMode.tsx`, and `src/ArenaMode.tsx` are the taste, style, and blind arena tabs |

**Browser extension — `extension/` (Manifest V3, zero-build JS)**

| File | Owns |
|---|---|
| `manifest.json` | MV3 permissions (`storage`, `tabs`, `alarms`, `http://127.0.0.1/*` only) |
| `blocklist.js` | mirrors `enrich/filtering.py` + skips localhost and user-excluded domains |
| `extractor.js` | live-DOM readable text + JSON-LD/OpenGraph metadata extraction |
| `content.js` | visible dwell timer (default 15s) and SPA navigation tracking |
| `db.js`, `background.js` | durable IndexedDB queue and local `127.0.0.1` batch flusher |
| `popup.html`, `popup.js`, `popup.css` | status, pause, per-site exclude, manual capture, flush, `.jsonl` export |

**Agent skill — `skills/personalised-agents/SKILL.md`**

Portable instructions so any MCP/CLI coding agent (Antigravity, Claude Code, Cursor, Codex) can check status, bridge external user connectors into `pa_ingest_documents`, and respect privacy and cost gates.

## Import direction

- A stage imports `config`, the seams, and earlier stages' readers (for
  example `evaluate` imports `synthesize.inputs` and `train.runs`) — never
  a later stage's internals.
- `evaluate`, `synthesize` and `export` import `taste`'s readers; `taste`
  imports `evaluate/batches` and `evaluate/store`.
- `pipeline/` may import any stage's readers and estimators, read-only;
  no stage imports `pipeline/`.
- Only `evaluate/backends.py` imports `evaluate/modal_app.py`; `modal`,
  `vllm`, `openai`, `anthropic` and `together` are imported only inside the
  seams.
- The web app never imports Python or reads pipeline files: it calls
  `status --json` and (from plan 7b) commands from its action table.

## Use this, don't rebuild it

| Need | Use |
|---|---|
| Call Claude | `claude_batch.AnthropicBatchClient`, with `"thinking": NO_THINKING` in every request |
| Survive an interrupted Claude batch | `evaluate/batches`: `run_batch`, `pending_meta`, `clear_batch` |
| Append-only records that survive a torn line | `evaluate/store`: `append_records`, `read_records`; `EvalPaths` for eval files |
| Atomic JSON state | `evaluate/store`: `save_state`, `load_state` |
| Review decisions | `curate/store` (Python) and `web/server/store.ts` (TypeScript) |
| One process at a time | `train.runs.TrainLock(path, process=...)` |
| A stable id for a payload | `curate.store.item_id` / `canonical_json` (render floats with `repr`) |
| Corpus and the held-out split | `synthesize.inputs.load_bundle`, `is_holdout` |
| Eval inputs, eval plan | `evaluate.sources.load_inputs`, `evaluate.planning.plan_run` |
| Strict JSON from a model | `claude_batch.parse_json_reply` |
| Costs | each stage's estimator: `train.dataset.estimate_cost`, `evaluate.costs` |
| Which side a text is on | `taste.measure.measured_side` |
| The person's reviewed style | `taste.profile.effective_style` |
| Pipeline state | `pipeline/status` (`build_status`) — never re-derive stage state elsewhere |
| Keyboard shortcuts in the app | `web/src/keys.ts` `guardedKey` |

## Where new code goes

- **A new stage:** `personalised_agents/<stage>/` with `cli.py`
  (`add_parser` / `run`, a factory per seam) and pure modules beside it;
  register it in `cli.py`; add its steps to `pipeline/steps.py` and its
  commands to `pipeline/actions.py`; document it in `docs/design.md` and
  the README.
- **A new provider:** one seam module (like `together_client.py`) or a
  class in an existing seam, constructed only through a CLI factory and
  faked in tests; add it to README's "What leaves your machine".
- **A new review tab:** a queue in `web/server/queue.ts`, a route in
  `app.ts`, verdict rules in `REVIEW_VERDICTS`, a `<Name>Mode.tsx`, and the
  Python reader of those decisions.
- **A new pipeline step:** a function in `pipeline/steps.py` that reads
  `Snapshot` facts, wired into `pipeline/status.py`; test it with preset
  facts.
