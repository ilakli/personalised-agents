# personalised-agents — Intent Layer Design

**Date:** 2026-09-06
**Status:** Draft for review
**Amends:** `2026-08-30-personalised-agents-design.md` (Stage 2 profile layer, Stage 3
synthesis mix, Stage 5 evaluation) and `2026-08-30-curation-tool-design.md`
(adds a sixth review mode).

## Goal

The pipeline captures *what* the user read and, thinly, *when*. It captures
almost nothing about *why*. Training data built from facts alone produces a
model that knows your pages, not you. The intent layer turns behavioural
evidence — dwell, revisits, trails, trends, cluster co-occurrence — into
short, grounded, human-reviewed narratives of what the user appears to be
doing and why, and threads those narratives through synthesis so the
fine-tune absorbs *priors about the person*, not just page contents.

The payoff this design exists to make measurable: **composition** — a
fine-tuned model answering a question no training example contained
("I've been offered a job in Brighton, thoughts?") by reasoning across
absorbed priors (coastal house-hunt + design taste + current stage). The
evaluation is designed to test exactly that, against a control that gets
the same narratives as context.

## Non-goals

- Inferring anything the evidence does not directly support. Narratives
  are constrained to interests, goals, stage, constraints and taste; never
  specific figures, names, addresses, or health/finance/relationship
  inferences — even when evidence would support them.
- Paraphrasing narratives per example. The reviewed narrative text is
  canonical and embedded verbatim; variation would train a blurry persona.
- Tool-calling or retrieval at training time. This design tests weights;
  retrieval enters only as an evaluation arm.

## 1. The intent artifact

A new enrich phase, `enrich --intent`, runs after `--confirmed` and writes
`data/corpus/intent.jsonl`: one record per interest cluster plus one
`global` record.

### Evidence bundle (per cluster)

Assembled locally from existing artifacts: up to 15 top pages by score
(title + summary), up to 5 trails passing through the cluster (title
sequences), dwell distribution (total, median, max), first/last seen dates,
trend direction (rising / steady / fading), and the cluster's share of all
visits.

### Record schema

```json
{"intent_id": "<sha256 of the evidence bundle>",
 "kind": "cluster" | "global",
 "cluster_id": 3, "label": "…",
 "active": true, "since": "2026-06", "stage": "evaluating",
 "narrative": "You've been … [repeat visits: 23k over 4 months]. …",
 "evidence_tags": ["repeat visits: …", "trail: …", "rising since Jun"]}
```

- `stage` ∈ `exploring | evaluating | deciding | maintaining | dormant`.
- `narrative`: 3–6 sentences, second person, **every sentence carrying an
  evidence tag** in square brackets. The intent validator rejects any
  narrative with an untagged sentence, any bracket tag not listed in the
  reply's own `evidence_tags`, or any digit-bearing token that is not a
  date/month or a count drawn from the bundle (the scrubbing floor: no
  prices, no addresses).
- `intent_id` is content-addressed over the *evidence bundle*, so
  re-running enrich on unchanged data carries review verdicts forward, and
  changed evidence surfaces the narrative for re-review. For the `global`
  record the bundle is the ordered list of effective cluster narratives it
  was generated from, so any cluster re-review invalidates it.

### Dependency: persisted clusters

Enrich today builds clusters in memory on the way to `profile.md` and
never stores membership. `enrich --confirmed` must additionally write
`data/corpus/clusters.json` (the `Cluster` records including `page_ids`),
and `--intent` and relevance routing read cluster membership from it.
Existing corpora need one `--confirmed` re-run (or a `--recluster`
shortcut that skips fetch/summarise) before `--intent` can run.

### Generation (approach A)

One Claude call per cluster over its evidence bundle, returning strict
JSON for the record fields. Then one `global` call that reads **only the
cluster narratives the user kept or edited** and writes a 3–5 sentence
"what this person is up to right now" synthesis that ties active clusters
together. Because the global record depends on review verdicts, it is
generated on the *next* `enrich --intent` run after cluster review — the
CLI prints this; a first run therefore yields cluster cards only, a second
run adds the global card. Model: `claude-sonnet-5`, batched. ~13 calls.

## 2. Review: the intent tab

Sixth mode in the curate app. One card per record: label, chips for
active / stage / since, the narrative with evidence tags rendered as muted
inline notes. Keys: `k` keep, `e` edit (textarea over the narrative; tags
may be kept or dropped by the editor — the validator does not re-run on
human edits), `r` reject. A rejected cluster contributes no narrative
anywhere. Decisions use the shared store with `mode: "intent"` and
verdicts `keep | edit | reject | undecided`; edits carry
`payload: {"narrative": "…"}`.

**Gate:** `synthesize` refuses to run while any intent record is
undecided, naming the count and the tab. Explicit review is required
because this is the most intimate artifact the pipeline produces and it
will be embedded in data uploaded for training.

## 3. Synthesis changes

- **Relevance routing.** Each generation request receives only the
  effective narratives (kept as generated, or edited text) for the
  clusters its grounding pages belong to, plus the global narrative when
  present — evidence tags stripped. A request whose clusters have no
  effective narrative behaves exactly as today. No prompt ever carries the
  full set; prompt size is independent of cluster count.
- **Canonical text.** The effective narrative is embedded verbatim in every
  request that uses it.
- **Situated answers.** All grounded prompts gain: *where the person's
  situation genuinely bears on the question, the assistant opens with one
  situating clause — never a recap of the narrative.* The absorption
  prompt is reframed from "explain the page content" to "what on this
  page matters given what this person is doing, and why."
- **New example type `self`** (self-model), 10% of total, carved from
  interest. The mix becomes interest 30 / recall 25 / curation 20 /
  absorption 15 / self 10, plus the ~10% generic slice. Prompts: "why do
  I keep reading about X?", "what am I actually trying to figure out?",
  "what's changed in what I read lately?" — answered from the narratives
  and trend evidence in evidence-shaped prose (no tags).
- **Validator:** for `self` examples and any example generated with a
  narrative attached, add the scrubbing hard rule — no figures, names or
  addresses beyond what the grounding pages themselves contain.
- Candidate identity is unchanged in form; because narrative text is part
  of the generated messages, regenerated examples get new ids and prior
  verdicts apply only to byte-identical survivors. A re-synthesis after
  adopting intent is therefore a fresh review pass; the CLI says so.

## 4. Evaluation requirements (binding on plan 6)

- Two new prompt families in the fixed eval set, generated from the
  **global narrative plus held-out pages** (never training pages):
  - *composition* — novel situations spanning at least two active
    clusters;
  - *why-do-I* — questions about the user's own motivations and shifts.
- The judge rubric gains a dimension: **evidence-shaped vs generic** — does
  the answer reflect this person's situation, or could it have been
  written for anyone?
- Arm 3 (base + profile-in-context) receives the identical effective
  narratives in its system prompt, so a fine-tune win means the weights
  absorbed the person, not that context was richer.
- A fourth arm, **base + retrieval over the corpus** (plain RAG, no
  training), is added. Recall is expected to favour it; the interesting
  result is the other goals and the composition family.

## Privacy

Narratives are derived only from kept-domain, non-vetoed, non-held-out
corpus content and from aggregate behavioural statistics. They are
reviewed by the user before any use. They are embedded in training
examples uploaded to Together AI — the user has consented to this
explicitly; the scrubbing floor limits exposure to interests, goals,
stage, constraints and taste. `intent.jsonl` lives in `data/` (gitignored)
and, like `decisions.jsonl`, is worth backing up.

## Testing

- Evidence-bundle assembly, intent validator (tagging, scrubbing floor,
  derivability), relevance routing and mix arithmetic: pytest against
  synthetic fixtures.
- Prompt construction and JSON parsing for cluster/global calls: contract
  tests against literal strings; batch client faked.
- Intent tab: vitest on queue (mode routing, decided counts) and UI
  (keys, edit payload shape).
- Gate behaviour (`synthesize` refuses on undecided intent): CLI test.
- No network in any test.

## Amendments to existing specs

1. Main spec, Stage 2: profile layer gains the intent narratives
   (`intent.jsonl`); `profile.md` remains the aggregate view.
2. Main spec, Stage 3: mix becomes 30/25/20/15/10 (+10% generic); prompts
   are narrative-situated; validator gains the scrubbing rule.
3. Main spec, Stage 5: composition and why-do-I families; evidence-shaped
   rubric dimension; fourth RAG arm; arm 3 receives narratives.
4. Curation spec: sixth mode `intent`; `synthesize` gate on undecided
   intent records; identity payload for intent records is
   `{"type":"intent","bundle":<evidence bundle>}`.
