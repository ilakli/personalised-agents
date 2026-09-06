# personalised-agents — Curation Tool Design

**Date:** 2026-08-30
**Status:** Draft for review
**Amends:** `2026-08-30-personalised-agents-design.md` (see Amendments at the end)

## Goal

One local web app covering every human-in-the-loop moment in the pipeline, so
the user's judgment shapes the training data and the evaluation through a
single interface and a single durable decisions store. Six modes (the sixth, `intent`, is specified in `2026-09-06-intent-layer-design.md`):

1. **Domains** — the mandatory enrich review gate.
2. **Pages** — optional per-page veto within kept domains.
3. **Examples** — triage of synthesized SFT candidates (keep / edit / reject).
4. **Eval** — blind A/B labelling of the fixed eval set.
5. **Chat** — daily-usage blind comparison (replaces the spec's CLI chat
   wrapper).

## Non-goals

- Multi-user anything. One reviewer, one machine, localhost only.
- A DPO/preference training pass. Preference pairs are *captured* at export;
  training on them is a documented future experiment, not launch scope.
- Serving over the network. The server refuses non-local traffic by design.

## Architecture

The pipeline's contract stays **files**. `curate` is a sixth stage that reads
existing artifacts and appends to one new artifact, `data/decisions.jsonl`.
No other stage is interactive.

```
extract ─→ history.jsonl
   enrich --filter        (privacy blocklist; local only)
        │  data/review/candidate_domains.json
        ▼
   curate --mode domains   ◄── mandatory gate
        │  decisions.jsonl
   enrich --confirmed      (fetch pages)
        │  corpus/pages/*.json
        ▼
   curate --mode pages     ◄── optional, sampled
        │
   enrich                  (summaries, clusters, profile)
        │
   synthesize ─→ data/sft_candidates.jsonl  (+ per-example validator scores)
        ▼
   curate --mode examples  ◄── triaged by risk score
        │
   export ─→ data/sft_dataset.jsonl + data/preferences.jsonl
        │
   train ─→ evaluate ─→ data/eval/pairs.jsonl
        ▼
   curate --mode eval      ◄── blind A/B, fixed set
   curate --mode chat      ◄── blind A/B, daily usage
        │
   report ─→ win rates per arm / task type
```

### Components

- **`web/`** — one npm package containing both halves of the curate app:
  - **`web/server/`** — a small TypeScript server (Hono). Serves the built
    UI; exposes `GET /api/items?mode=…`, `POST /api/decisions`,
    `POST /api/chat`; holds the security middleware; appends to
    `data/decisions.jsonl`. Triage/queue logic (what to surface, in what
    order) lives here — Python never needs it.
  - **`web/src/`** — the React (Vite) UI. Five routes, one per mode; a shared
    decision-submitting hook with a localStorage draft buffer; keyboard
    shortcuts throughout.
- **`personalised_agents/curate/cli.py`** — the `curate` subcommand. Checks
  for node/npm (clear error naming them as a prerequisite if absent), runs
  `npm install` / `npm run build` on first run or when `web/dist/` is missing,
  generates the session token, picks a free port, spawns the node server with
  the data directory and token, opens the browser.
- **`personalised_agents/curate/store.py`** — the Python reader:
  `load_effective_decisions(path) -> dict[item_id, Decision]` and `item_id()`
  hashing. The **only** way enrich, export, and report consume decisions.
- **`personalised_agents/export/`** — new stage. Joins
  `sft_candidates.jsonl` with effective decisions to produce
  `sft_dataset.jsonl` (keeps + validated edits) and `preferences.jsonl`
  (chosen/rejected pairs from edits and rejects). Re-runs the synthesize
  stage's grounding validator on every edited example; an edit that fails
  validation is bounced back to the review queue with the validator's reason
  and excluded from the dataset.

### Node posture

Node/npm is a prerequisite **for the curate stage only** (build-on-first-run;
no built assets in the repo). Every other stage remains pure Python + `uv`.
README prerequisites say this explicitly.

## The decisions store

`data/decisions.jsonl` — append-only, one JSON object per line:

```json
{"item_id": "<sha256 hex>", "mode": "examples", "verdict": "edit",
 "ts": "2026-08-30T12:00:00Z", "payload": {"messages": [...]},
 "reason": null}
```

- **Verdicts per mode.** domains/pages: `keep` | `veto`. examples: `keep` |
  `edit` (payload carries the full edited message list) | `reject` (`reason`
  required: a code from a short fixed list plus optional free text).
  eval/chat: `pick` (payload carries the picked answer's sha256) | `tie` |
  `both_bad`. Any mode: `undecided` clears a prior verdict.
- **Last-write-wins.** The effective verdict for an item is the last line
  bearing its `item_id`. Undo appends; nothing is ever rewritten. Both
  implementations (TS server, `store.py`) fold the log this way.
- This is the one `data/` file worth backing up; README says so.

### Item identity

`item_id = sha256(canonical_json(identity_payload))` where canonical JSON is
UTF-8, NFC-normalized strings, keys sorted, separators `,` and `:`, and
identity payloads contain only strings, integers, lists, and objects — never
floats. Identity payloads per type:

| Type | Payload |
|------|---------|
| domain | `{"type":"domain","domain":<lowercased domain>}` |
| page | `{"type":"page","url":<url as recorded>}` |
| example | `{"type":"example","example_type":…,"messages":[{"role":…,"content":…}…],"grounding":[<corpus record ids, sorted>]}` |
| eval pair | `{"type":"eval_pair","prompt":…,"answers":[<the two answer texts, lexically sorted>]}` |
| chat turn | `{"type":"chat_turn","conversation_id":…,"turn":<int>,"answers":[<lexically sorted>]}` |

Sorting eval/chat answers makes identity independent of the randomized
left/right display order. Verdicts therefore reference *content*: re-running
synthesize carries verdicts forward for byte-identical examples and leaves
changed ones undecided (they reappear for review). A verdict can never apply
to content the reviewer didn't see.

**Drift guard:** hashing and the last-write-wins fold are implemented twice
(TS and Python). One set of golden vectors —
`tests/fixtures/decision_vectors.json`, holding identity payloads, their
expected `item_id`s, and log-folding cases — is asserted by both pytest and
vitest. Either implementation drifting turns a test red.

## Server security

Personal browsing data is served and writes are accepted, so all three are
spec requirements, not implementation details:

1. Bind `127.0.0.1` only.
2. Reject any request whose `Host` header is not `127.0.0.1[:port]` or
   `localhost[:port]` (defeats DNS rebinding).
3. Require a per-session random token, generated by the CLI at startup,
   embedded in the URL it prints and opens, checked on every request.

## Mode UX

Shared: progress header (n of total, per-mode), localStorage draft buffer
flushed to `POST /api/decisions` in batches, single-keypress verdicts, undo,
resumable at any point — the queue is always recomputed as artifacts minus
effective decisions.

- **Domains.** One at a time, visit-weighted order. Context: visit count,
  dwell, date range, top pages. Keys: `k` keep, `v` veto, `s` skip, `u` undo.
  A bulk action for the long tail: keep-all or veto-all domains below a
  visit-count threshold.
- **Pages.** Score-ranked sample within kept domains; title + extracted-text
  preview; same keys. Optional pass — skipping the mode entirely means all
  pages in kept domains proceed.
- **Examples.** Queue sorted by risk: validator failures and low-confidence
  first. Confident passes are auto-accepted but sampled into the queue at
  ~5% so the auto-accept threshold is audited. Verdicts: keep / edit (inline
  textarea on the assistant turn) / reject with a required reason code
  (`hallucinated`, `generic`, `wrong-tone`, `bad-grounding`, `other`) plus
  free text. A stats bar tallies reason codes — the tally shows which
  generation prompts are misfiring.
- **Eval.** Prompt plus two anonymized answers side by side. Left/right
  randomized server-side; arm labels never reach the client. Keys: `a`, `b`,
  `t` tie, `x` both bad.
- **Chat.** A plain chat box. Each user turn is fanned out server-side to two
  randomly chosen arms; both answers shown blind; the user picks before
  continuing, and the picked answer becomes the conversation history sent to
  both arms next turn. Conversations and arm assignments are logged to
  `data/eval/chat_log.jsonl` (server-side only).

### Blindness integrity

The client never receives arm identities, in any mode, in any payload. The
server holds the arm mapping (`data/eval/pairs.jsonl` for the fixed set,
`chat_log.jsonl` for chat) and only the report script joins decisions against
it to unblind. Decisions record the *picked answer's hash*, not a side.

## Mandatory-gate semantics

`enrich --confirmed` requires an explicit `keep` for every domain it fetches
— absence of a veto is not consent. Domains with no effective decision are
skipped and listed in the command's output. There is no flag to bypass the
gate.

## Testing

- Golden vectors (above) for hashing and log folding, in both languages.
- `store.py`, export join logic, and gate semantics: pytest against synthetic
  fixtures.
- TS server routes (queue triage, decision writes, security middleware):
  vitest with injected fixture data directories.
- React: a thin vitest layer on the decision hook (draft buffer, batching,
  undo).
- No test makes a network call or reads real data. Chat/eval arm calls are
  faked behind an injected client interface.

## Amendments to the main design doc

1. **Non-goals**: "A polished GUI…" is replaced — the curation web app is in
   scope; the blind-comparison *terminal* tool is replaced by the eval and
   chat modes.
2. **Repo layout**: adds `curate/`, `export/`, and `web/`.
3. **Stage 2**: the review gate is `curate --mode domains` over
   `candidate_domains.json` + `decisions.jsonl` (explicit-keep semantics)
   instead of hand-editing `domains.md`; enrich formally splits into
   `--filter` and `--confirmed` phases.
4. **Stage 3**: output becomes `sft_candidates.jsonl` with per-example
   validator scores; the final dataset is produced by the new export stage.
   `sft_sample.md` is superseded by examples mode.
5. **Stage 5**: the fixed-set comparison and daily-usage comparison run in
   curate's eval and chat modes; preferences land in `decisions.jsonl`.
6. **Privacy**: adds the server security requirements and the node
   prerequisite note.
