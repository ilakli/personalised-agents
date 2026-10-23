# personalised-agents — Design

**Date:** 2026-08-30
**Status:** Draft for review
**Amended by:** `2026-08-30-curation-tool-design.md` (curation web app: review
gates, SFT triage, blind eval/chat)
**Amended by:** `2026-09-06-intent-layer-design.md` (intent narratives; `self`
example type; composition/why-do-I eval families; RAG arm)
**Amended by:** `2026-10-12-train-design.md` (Stage 4: base model
`Qwen/Qwen3.5-4B`, adapter downloaded and remote artifacts deleted; Stage 5:
all arms served locally — Together discontinued serverless LoRA)
**Amended by:** `2026-10-23-evaluate-benchmark-design.md` (Stage 5 part A:
arms base / fine-tuned / cheat-sheet / GPT on Modal + OpenAI; ~120-item
frozen set, six families; pairwise Claude judge, Bradley–Terry leaderboard;
RAG arm dropped; human blind modes moved to plan 6b)

## Goal

An open-source pipeline that turns a person's browsing history into a
personalized fine-tuned LLM, then measures whether it actually beats the base
model in daily usage. Inspiration (high-level, not literal): Vannevar Bush's
memex — a machine that has absorbed your trails through what you've read.

The personalized model should be better at:

1. **Interest-aware assistance** — answering the way an assistant who knows
   your stack, topics, and depth would, without generic boilerplate.
2. **Recall over browsed material** — "what did I read about X?" grounded in
   pages actually visited.
3. **Curation** — recommending and ranking content against revealed
   preferences.

A first-class secondary goal: anyone can clone the repo and run the whole
pipeline on their own history. No personal data ever lives in the repo.

## Non-goals

- Mimicking the user's writing style (browsing history is weak signal for it).
- Continued pretraining as the main method (kept only as a small data-mix
  component; full CPT at this scale risks catastrophic forgetting).
- ~~A polished GUI~~ *(amended)*: the pipeline stages are CLIs, but human
  review runs in a local curation web app (see the curation tool design);
  the blind comparison happens in its eval and chat modes.
- Multi-provider training abstraction at launch. One provider (Together AI),
  with model names and keys in config so swapping is an edit, not a fork.

## Architecture

Standalone stages, each launched from a Python CLI, communicating only
through file artifacts so any stage can be inspected and re-run independently
(curate serves a local web app; everything else is headless):

```
extract → enrich → synthesize → export → train → evaluate
            ↑ curate (review gates, SFT triage, blind eval — see curation spec)

data/history.jsonl → data/corpus/ → data/sft_dataset.jsonl
                   → fine-tuned endpoint → eval results
```

Everything through synthesis runs locally. Only privacy-filtered, synthesized
data leaves the machine (to the Claude API for generation and to Together AI
for training).

Repo layout:

```
personalised-agents/
  personalised_agents/
    extract/      # browser history readers → history.jsonl
    enrich/       # privacy filter, page fetch, summaries, profile
    synthesize/   # SFT candidate generation + validation
    curate/       # curate CLI + decisions store reader (see curation spec)
    export/       # decisions × candidates → sft_dataset + preferences
    train/        # Together AI fine-tune orchestration
    evaluate/     # fixed eval set generation + report
  web/            # curation app: React UI + small TypeScript server
  config.yaml           # all knobs; no secrets
  data/                 # gitignored; all personal artifacts live here
  docs/superpowers/specs/
  tests/
```

Python, managed with `uv`. Secrets (`ANTHROPIC_API_KEY`, `TOGETHER_API_KEY`)
via environment variables only.

## Stage 1 — Extract

Read local browser history databases into a normalized `data/history.jsonl`.

- **Sources:** Chrome, plus auto-detection of Safari, Arc, Brave, Edge,
  Firefox (Chromium browsers share one schema; Safari and Firefox have their
  own). Optional: merge a Google Takeout export for multi-year depth.
- Databases are copied to a temp location before reading (browsers lock them).
- **Record schema:** `url`, `title`, `visit_times[]`, `visit_count`,
  estimated dwell time, and `session_id` — visits within a 30-minute gap form
  one session. Sessions are the "trails": co-visitation within a session is
  the association signal used later.
- First run prints a summary (row counts, date range per browser) so the user
  knows what they're working with before continuing.

## Stage 2 — Enrich

Builds `data/corpus/` from the filtered history.

1. **Privacy filter (first, always):** drop URLs matching a configurable
   blocklist — banking, health, auth/login flows, email, adult content, and
   query-string secrets (tokens, session IDs). Ships with sensible defaults;
   users extend it in `config.yaml`.
2. **Review gate** *(amended)*: `enrich --filter` writes
   `data/review/candidate_domains.json` — every domain that survived
   filtering, with visit counts — and stops. The user reviews in
   `curate --mode domains`; `enrich --confirmed` fetches only domains with an
   explicit `keep` decision (absence of a veto is not consent). Nothing is
   fetched, summarized, or uploaded before this gate passes. This is a
   feature, not a formality, because strangers will run this on their own
   history.
3. **Page fetch:** readable text (trafilatura) for the top N pages
   (default 1,500), scored by visits × dwell time. Failures are logged and
   skipped; paywalled/JS-only pages degrade to title+URL.
4. **Summaries:** each fetched page summarized with Claude Haiku
   (batched, cheap).
5. **Profile layer:**
   - *Interest clusters* — embed titles+summaries, cluster, label each
     cluster with Claude.
   - *Temporal trends* — rising and fading interests by comparing recent vs.
     older visit distributions.
   - *Trails* — session sequences of related pages, kept as records.

Output: `corpus/pages/*.json`, `corpus/profile.md`, `corpus/trails.jsonl`.

## Stage 3 — Synthesize

Claude (Sonnet, Batches API) generates ~2,000–4,000 chat-format training
examples, every one grounded in specific corpus records passed into the
generation prompt. Target mix (configurable):

| Type | Share | Grounded in |
|------|-------|-------------|
| Interest-aware Q&A | 40% | profile + clusters |
| Recall ("what did I read about X") | 25% | page summaries |
| Curation / recommendation | 20% | clusters + trails |
| Page-summary absorption | 15% | page texts |

Plus ~10% generic instruction data (an open dataset slice) mixed in to guard
against catastrophic forgetting.

**Validation pass:** a checker rejects examples that reference pages or facts
absent from the corpus (the model must not be trained to hallucinate a fake
history). Rejected examples are logged for inspection.

Output *(amended)*: `data/sft_candidates.jsonl` with per-example validator
scores. The user triages candidates in `curate --mode examples`
(keep/edit/reject); the export stage then applies those decisions to produce
`data/sft_dataset.jsonl` (chat-format keeps + validated edits) and
`data/preferences.jsonl` (captured chosen/rejected pairs — a future DPO
experiment, not trained on at launch).

## Stage 4 — Train

- **Provider:** Together AI LoRA fine-tuning. **Base model:** Llama 3.1 8B
  Instruct (confirm current best-supported option at implementation time —
  this is a config value, not a code decision).
- Upload JSONL → run 2–3 epochs → serverless LoRA endpoint.
- The base model is served from the same provider so the comparison is
  apples-to-apples.
- The CLI wraps: upload, launch, poll status, record the resulting model ID
  into `data/models.json`.
- Expected cost: low tens of dollars for the full pipeline including
  synthesis API calls; README documents per-stage estimates.

## Stage 5 — Evaluate

Three arms: **base**, **fine-tuned**, **base + profile-in-context** (the
null-hypothesis control — `corpus/profile.md` stuffed into the system
prompt). If fine-tuning can't beat arm 3, that is itself the finding.

1. **Fixed eval set:** ~50 held-out prompts spanning the three goals
   (generated from corpus records excluded from training). Run against all
   arms; scored two ways — Claude-as-judge with a rubric, and
   `curate --mode eval`, which shows unlabeled answer pairs and logs the pick.
2. **Daily usage** *(amended)*: `curate --mode chat` sends each real prompt to
   two randomly chosen arms, displays both blind, records the preference.
   After ~2 weeks, a report script summarizes win rates per arm and per task
   type. Arm mappings are held server-side only; the report unblinds.

## Privacy & open-source posture

- `data/` is gitignored from the first commit; the `.gitignore` also covers
  `*.jsonl`, `*History*`, `*.db` defensively anywhere in the tree.
- No personal data, example outputs, or real domains in committed code,
  tests, or docs — fixtures are synthetic.
- The enrich review gate is mandatory (no flag to skip it), with
  explicit-keep semantics.
- The curation server binds 127.0.0.1 only, validates the Host header, and
  requires a per-session token (see the curation tool design).
- Node/npm is a prerequisite for the curate stage only; all other stages are
  pure Python.
- README leads with: what leaves your machine, when, and to whom (Anthropic
  for synthesis, Together for training), and the total cost estimate.
- MIT license.

## Testing

- Unit tests for the deterministic logic: history DB parsers (against
  synthetic fixture DBs), session grouping, privacy filter, dataset-format
  validation, the synthesis validation checker.
- LLM-dependent stages are tested by contract (prompt construction, output
  parsing against recorded fixtures), not by calling APIs in CI.
- Human spot-check artifacts (`sft_sample.md`, review gate) are part of the
  workflow by design.

## Open questions (resolved at implementation time)

- Exact base model on Together (checked against their current fine-tuning
  catalog).
- Whether the user's Chrome history retains more than ~90 days locally, and
  whether a Takeout export is worth doing for the first run.
