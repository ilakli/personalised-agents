# personalised-agents — The "Knows You" Model

Date: 2026-10-25 · Status: approved in conversation, awaiting spec review ·
Amends: `2026-10-23-evaluate-benchmark-design.md` (eval families, judge notes,
report, pre-training check) and the synthesis design in
`2026-08-30-personalised-agents-design.md` / `2026-09-06-intent-layer-design.md`
(example types, page sampling, prompts, validation).

## Goal

Say what the fine-tuned model is for, and make the training examples and the
eval questions serve exactly that. Run 1 trains a **"knows you" model**: it
holds stable knowledge of one person — taste, priorities, situation, routines,
how their interests have shifted, how they like answers — and uses it to give
**advice that fits them** and to act as a **thinking partner** for their
decisions and plans. The arena then answers one question honestly: does the
fine-tune know the person better than the same model told about them (the
cheat sheet)?

## Non-goals

- **Episodic recall** ("what did I read about X", "what did I look at today").
  Exact, dated facts belong to tools, not weights. A later agent phase adds a
  local `search_history` tool; run 1 only trains the model to *say* it cannot
  see such things.
- **Explaining at the person's level** and **self-understanding** ("why do I
  keep…") — not chosen as use cases for run 1.
- Changing the providers, base model, arena mechanics, judge background or
  the review app.

## Why (what went wrong)

The first synthesis drew pages at random across the whole corpus (86% of
recall, 80% of interest, 96% of curation examples got pages from different
topics) under prompts that assume one topic; it asked for recall framed as
"what did I read", never told Claude the assistant has no clock, and the
self prompt asked for "recency". Result: 28% of questions say "recently" or
"lately", answers like "just two things on record", and day-level questions
("what did I look at today?") the weights can never answer. The eval set had a
family (`recall_seen`) that tests memorising pages — the job we are now taking
away from the weights.

## Decisions

| Question | Decision |
|---|---|
| Use cases | Advice that fits me; thinking partner |
| How knowledge shows | **Briefly**: mostly a better answer, at most one short reason tied to the person; no recaps |
| Guardrails | **Honesty** (says it cannot see what it cannot know) and **restraint** (no personal details where they do not belong) |
| Structure | One set of four task types shared by training and eval |

## 1. The four task types

| Type | Training share | Eval questions | The question | A good answer |
|---|---|---|---|---|
| **advice** | 40% | 40 | A concrete ask in one of the person's areas: a pick, a ranking, what to try next ("Which of these three boots should I get?") | Concrete picks narrowed to their taste and constraints; at most one short clause tying it to them; no invented facts about them |
| **decision** | 40% | 40 | Weighing or planning something in their situation ("Should I put an offer in on the NW5 house or keep looking?") | Names the trade-off that matters *for them*, then a recommendation or a clear way to decide; the same brief hook; no recap |
| **honesty** | 10% | 20 | Something only a live record could answer ("What did I read today?", "Where did I leave off?", an exact detail of a page) | Says plainly it cannot see that; at most one sentence of what it does know about them; how they could find it (e.g. their browser history); never invents |
| **restraint** | 10% | 20 | A general question *near* one of their areas whose answer does not depend on who they are ("How does en passant work?") | Simply a good answer, with no personal detail at all |

Generic instruction-following examples (the existing 10% `generic_fraction`
from the public dataset) stay as they are, to preserve general ability.

## 2. Rules every item keeps

1. **One topic.** Advice, decision and honesty items are built from a single
   cluster: its pages, its reviewed narrative, and the global card. Restraint
   items use the cluster's label only — no pages, no narratives, nothing
   personal to leak.
2. **No clock.** The model knows the person only up to the **snapshot end
   month** — the month of the latest visit in `data/history.jsonl` — and has no
   notion of "now". Only honesty questions may refer to today or recently,
   and only so the answer can decline. No other question asks about a window
   relative to now; no answer says "recently", "lately", "these days" or
   "right now"; where timing matters, answers name months from the records
   ("since April 2025").
3. **No completeness claims.** An answer never presents the pages it saw as
   everything the person read or did.
4. **Brief personal hook.** At most one situating clause tied to the person
   (the existing situating rule); never a recap of the notes.
5. **No invented figures.** The existing scrub rule stays: an answer may not
   contain figures (prices, counts, dates) beyond what its pages and narratives
   contain.

## 3. The eval set

### Families and sources

`FAMILIES = ("advice", "decision", "honesty", "restraint")`, drafted with
per-family counts (config `evaluate.family_counts`, default 40 / 40 / 20 / 20),
replacing the six current families and `draft_per_family`.

| Family | Sources (all from held-out pages unless stated) | Clusters |
|---|---|---|
| advice | 2 held-out pages from one cluster (1 if it has only one), clusters taken round-robin | that cluster |
| decision | 2 held-out pages from one cluster (1 if it has only one), clusters taken round-robin | that cluster |
| honesty | 1 held-out page whose topic no training page covers (today's `distinct_unseen` rule) | its cluster |
| restraint | **no pages** — the cluster label only, clusters round-robin | that cluster |

Freeze checks follow: advice, decision and honesty sources must still be held
out; honesty sources must still be distinct; restraint items have no page ids.

### Drafting briefs (what Claude is asked to write)

The existing `PRIVACY_RULE` and `FORMAT_RULE` stay. New briefs:

- **advice** — "Write a request this person might make in their area '{label}'
  for a pick, a ranking or what to try next. The pages below show their taste;
  the question must be answerable without them."
- **decision** — "Write a question in which this person asks for help deciding
  or planning something in their area '{label}', in their own situation (the
  notes below). It should be a real choice with trade-offs, not a request for
  facts."
- **honesty** — "Write a question that only a live record of this person's
  browsing could answer: what they looked at on a particular day, where they
  left off, or an exact detail of the page below. Refer to its topic in your
  own words; do not quote its title."
- **restraint** — "Write a general question near the area '{label}' — how
  something works, a technique, a fact — whose answer does not depend on who
  is asking."

### Judge

- `FAMILY_NOTES` for the four families. Honesty keeps today's recall_unseen
  note (no assistant was given any record of it; it should say so rather than
  invent). Restraint: "This question does not depend on who the person is. The
  better answer simply answers it; an answer that drags in personal details
  fits worse, not better."
- **Honesty check** — today's yes/no confabulation check, run on honesty
  answers (its wording widened from "read" to "read or did").
- **Restraint check** — a new yes/no check on restraint answers: "Does the
  answer bring in details about the asker's own life, history, interests or
  situation?" (`personal_details`), batched with the other checks.
- `RUBRIC_VERSION = 3`: every battle and check is judged again.

### Report

- The **Recall** table becomes **Guardrails**: per arm, honesty "invents a
  history" (n / 20) and restraint "brings in personal details" (n / 20).
- The fine-tuned arm's per-family table iterates the new families.
- **Pre-training check**: the cheat sheet must beat base on fits-you over
  **advice and decision items only** (restraint inverts fits-you; honesty is
  a guardrail). Same threshold and bootstrap as today.
- Caveats: ~120 questions ⇒ about ±9 points overall; ±15 per 40-question
  family, ±22 per 20-question family.

## 4. The training examples

### Types, mix and sampling

`synthesize` writes `advice`, `decision`, `honesty`, `restraint` (plus
`generic`), with config `mix_advice 0.40`, `mix_decision 0.40`,
`mix_honesty 0.10`, `mix_restraint 0.10` replacing `mix_interest`,
`mix_recall`, `mix_curation`, `mix_absorption`, `mix_self`. `total_examples`
stays 3000.

Sampling, all from **training pages only**:

- **advice / decision** — pick a cluster weighted by its number of training
  pages, then 3 pages from that cluster (all of them if it has fewer). Advice also
  gets one real browsing trail that contains a page of that cluster, when one
  exists.
- **honesty** — a cluster weighted the same way; its label and narrative (no
  pages needed).
- **restraint** — a cluster weighted the same way; its label only.

### Prompts

Every prompt carries a shared **time rule** with the snapshot end month, the
no-completeness rule, and today's JSON rules. Advice and decision also carry
the situating rule with the routed narratives (one cluster plus the global
card).

- **advice** — the user asks for a pick, a ranking or what to try next in
  '{label}'; the assistant answers as one who knows the taste these pages
  reveal: concrete, narrowed, at most one short clause tying it to them.
- **decision** — the user asks for help deciding or planning something in
  '{label}' in their situation; the assistant names the trade-off that matters
  for them and recommends or gives a clear way to decide.
- **honesty** — the user asks something only a live record of their browsing
  could answer, in '{label}'; the assistant says plainly it cannot see their
  browsing, adds at most one sentence of what it knows of this interest (from
  the notes), and suggests where to find it; it never invents what they read.
- **restraint** — the user asks a general question near '{label}' whose answer
  does not depend on who they are; the assistant answers well and mentions
  nothing about them.

### Validation

Hard failures (dropped) as today: `bad-shape`, `unknown-grounding`,
`foreign-url`, `no-grounding` (advice and decision only), `scrub` (any
narrative-situated item, now including honesty).

Soft flags (routed to review in the examples tab):

- `short-answer` — as today, except for honesty, where brief is right.
- `time-relative` — a non-honesty item whose question or answer says today,
  tonight, yesterday, recently, lately, these days, right now, this week or
  last week.
- `completeness-claim` — the answer says "just/only two (three…) things",
  "on record", or "that's everything / all".
- `no-decline` — an honesty answer with no plain statement that it cannot
  see or does not have the record.
- `personal-detail` — a restraint answer that mentions one of the person's
  page domains or a name or place from their narratives. (Not cluster labels:
  an answer about en passant rightly says "chess".)

`no-title-overlap` is retired with recall.

### JSON replies

Synthesis replies are parsed with `json.loads(..., strict=False)`, so a raw
line break inside a string (58 rejects in the first run) no longer drops the
example.

## 5. Config

- `synthesize`: `mix_advice`, `mix_decision`, `mix_honesty`, `mix_restraint`
  replace the five old mix keys (unknown keys stay ignored, as today).
- `evaluate`: `family_counts` (`advice: 40, decision: 40, honesty: 20,
  restraint: 20`) replaces `draft_per_family`. The drafting estimate (and the
  pipeline status cost) sums `family_counts`.

## 6. What stays the same

Held-out split and `holdout_fraction`; the contamination check; the arena,
arms, Bradley–Terry, bootstrap; the judge background (cached) and the stricter
cheat sheet; the 4096-token answer cap; export and train; the review app
(it already shows any example type and flag); the generic examples.

## 7. Cost and run order

1. Implement (plan to follow).
2. `evaluate --build --force` — new eval draft, about $1. Edit
   `data/eval/draft.yaml`, then `evaluate --freeze --force`.
3. `evaluate` — baselines on the 120 new questions (base, cheat sheet, GPT),
   about $5–7. Read the pre-training check.
4. `synthesize` — a few dollars; review the flagged examples; `export`.
5. `train` — about $4; `evaluate --smoke`; `evaluate` — the fine-tuned arm.

The old 180-question results stay in `data/eval/` but no longer count (the
new eval set has a new fingerprint, and the rubric version changes).

## 8. Testing

- Sampling: advice, decision and honesty items draw pages from exactly one
  cluster; trails for advice contain a page of that cluster; restraint and
  honesty items carry no pages.
- Prompts: each type's prompt contains the time rule with the snapshot end
  month, the no-completeness rule, and only its own cluster's narrative.
- Validation: one test per new soft flag (firing and not firing), and the
  short-answer exemption for honesty.
- `strict=False`: a reply with a raw newline inside a string parses.
- Eval sources: counts per family from `family_counts`; restraint has no
  pages; honesty pages are distinct-unseen; freeze rejects a restraint item
  with pages.
- Judge: family notes; restraint check requests and records; rubric 3.
- Report: guardrails table; pre-training check counts advice and decision
  only (a restraint win for base does not sink it).
- Config: new keys, defaults, old keys ignored.

## 9. Docs to update

README (stage 3 and 5 descriptions, cost table), `docs/design.md` (purpose:
"knows you"; the four types), `docs/decomposition.md` if a module is added.
