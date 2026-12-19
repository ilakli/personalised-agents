# personalised-agents

Turn your own browser history into a personalized fine-tuned LLM, then measure
whether it actually beats the base model.

## What leaves your machine

Nothing, until you say so. Extraction and enrichment run entirely locally, and
enrichment stops at a review gate where you approve every domain by hand.

After you approve:

- **Anthropic** receives privacy-filtered page text and summaries for
  synthesizing training examples, and (if you run the intent layer) intent
  narratives generated from aggregate behavioural statistics and pages you
  kept.
- **Together AI** receives the exported training set (which embeds the
  intent narratives you kept or edited, if you generated them) for
  fine-tuning — only after you confirm the upload. Once the trained adapter
  is downloaded, `train` deletes the uploaded files, the trained model and
  the job record from Together. No inference runs there.
- **Modal** (when you run `evaluate`, or if you explicitly run `serve --deploy`)
  receives the eval questions, the cheat sheet (your profile and reviewed
  narratives) and your trained adapter. During `evaluate`, the adapter is
  deleted from Modal when the run ends. If you run `serve --deploy`, your
  adapter lives on your private Modal Volume (`personalised-agents-deployed`)
  for scale-to-zero OpenAI-compatible serving until you run `serve --teardown`,
  and prompts sent from your client go to your private Modal endpoint.
- **OpenAI** (only if `OPENAI_API_KEY` is set when you run `evaluate`)
  receives the eval questions, for the GPT comparison arm.
- **GitHub** (only if you explicitly run `import --github`) receives API
  requests for the `github.com` repository/issue paths in your kept history
  using your own `GITHUB_TOKEN` or local `gh` CLI session.
- **Anthropic**, during `evaluate --build`, receives the summaries of the
  pages the questions are drawn from. During `evaluate`, blind human judging
  in `curate` is the default ($0 sent to Anthropic for judging); if you
  explicitly pass `--claude-judge` (or set `judge_mode: claude`), Anthropic
  also receives every arm's answers and the cheat sheet's background for
  automated judging.
- **Anthropic**, during `taste --build`, receives the names of your interest
  areas (cluster labels, nothing else about you) to write the answer pairs.
  Once you have reviewed a style profile, its text also goes inside the
  synthesis prompts, and `evaluate` sends every arm's answers again for the
  style checks.
- **Together AI** now receives a training set written in your style.
  **Modal**'s cheat sheet now includes the style profile.

Your picks and the answer pairs themselves never leave the machine. Your raw
history, and any domain you veto, never leaves the machine. All
personal artifacts live in `data/`, which is gitignored.

## Cost

Rough per-stage estimates, filled in as stages land. Total for one full run is
expected to be in the low tens of dollars.

| Stage | Estimate |
|-------|----------|
| extract | free (local) |
| enrich | under $1 for 1,500 page summaries on claude-haiku-5-5 at batch pricing |
| curate | free (local) |
| taste --build | under $1 (Anthropic; sends the names of your interest areas) |
| synthesize | a few dollars (Sonnet, batched) |
| export | free (local) |
| train | $4 — Together's per-job minimum (a ~3,000-example set costs less than that in tokens) |
| evaluate | ~$1–3 per full benchmark (Modal GPU + optional GPT answers + Haiku style checks; blind human judging in `curate` is free; optional `--claude-judge` adds ~$5–10) |
| serve | $0/hr while idle (scales to zero after 5 min); ~$2.50/hr on Modal A100-80GB only while actively chatting |

## Quick start

    uv sync

Where am I? At any point:

    uv run personalised-agents status

lists the four phases — curate data, prepare evals, train, compare — with
each step's state and the one thing to do next (and what it costs and
sends). `personalised-agents curate` opens on a pipeline tab showing the
same thing; review steps link straight to their tab.

Stage 1 — read your local browser history into `data/history.jsonl`:

    uv run personalised-agents extract

It prints a per-browser summary (URLs, visits, date range) so you can see what
you are working with. Useful flags:

    --browser chrome        # limit to one browser; repeatable
    --takeout PATH          # merge a Google Takeout BrowserHistory.json
    --output PATH           # override config.yaml's output path

Chrome keeps roughly 90 days of history locally. For more depth, export your
history from Google Takeout and pass it with `--takeout`.

Multiple Chrome/Brave/Edge/Arc profiles (`Profile 1`, `Profile 2`, ...) are
picked up automatically alongside `Default`, each recorded under its own
label (e.g. `chrome[profile-1]`) so their sessions stay separate. On macOS,
if you see permission warnings, grant your terminal Full Disk Access (System
Settings → Privacy & Security → Full Disk Access).

Local extraction reads browser databases directly and only supports macOS
and Linux. On other platforms, use `--takeout` to merge a Google Takeout
export instead.

Stage 2 — build the corpus. First the local-only pass:

    uv run personalised-agents enrich --filter

This applies the privacy blocklist and writes `data/review/candidate_domains.json`.
Review the domains in the curation app below (nothing is fetched or uploaded
before you approve each one), then come back and finish enriching.

Stage 2½ — review your domains in the curation app (needs node + npm; the
only stage that does):

    uv run personalised-agents curate

Your browser opens a local, token-protected page (127.0.0.1 only — nothing
is served to the network). Keyboard: `k` keep, `v` veto, `s` skip, `u` undo.
Decisions land in `data/decisions.jsonl` (append-only; the one data/ file
worth backing up). The pages tab has content once `enrich --confirmed` has
built the corpus; page vetoes take effect in the synthesis stage.

Back in Stage 2, with your domains reviewed:

    export ANTHROPIC_API_KEY=...   # summaries use claude-haiku-5-5 via the Batches API
    uv run personalised-agents enrich --confirmed

Rather than exporting keys in every terminal, you can put them in a `.env`
file at the repo root, one `NAME=value` per line (`ANTHROPIC_API_KEY=...`,
`TOGETHER_API_KEY=...`, `OPENAI_API_KEY=...`). It is git-ignored, every
command loads it at start, and a value set in your shell wins. Keep it
private: `chmod 600 .env`.

Only explicitly kept domains are fetched. Output lands in `data/corpus/`
(page texts + summaries, interest clusters and trends in `profile.md`,
session trails in `trails.jsonl`). Cost: under $1 for
1,500 page summaries on claude-haiku-5-5 at batch pricing.

Each page is read generically: besides its text, enrich reads the structured
data sites publish for search engines and link previews (schema.org,
OpenGraph), so a book page yields its author and description and a video its
channel and description even when JavaScript builds the page. It then checks
that what it read is the page you saw — the page's own title must match the
title your browser recorded — so a cookie notice, a bot check or a sign-in
wall is never summarised as content. A paywalled article is read from its
headline, author and description. Reading is signed out: anything that only
exists behind your sign-in (private documents, feeds, messages) is never
fetched, and those pages stay in the corpus as title-only, with the reason,
like every page it cannot read. When it finishes it prints what it got:

    Read 1,500 pages: 1,180 with text, 210 from metadata alone, 110 title only.
    Kinds: video 240 · article 190 · book 85
    Walled, read from metadata alone: 70
    Title only, why: download failed 60 · different page 35 · blocked 15
    Title only, where: www.example.com 30 · ...

Re-running `enrich --confirmed` keeps every page it has already read, with
its summary, and reads again only new and title-only pages, so an
interrupted run resumes and a corpus built before this upgrades in place.
A page from an older corpus whose site no longer answers keeps what it had.
Search-engine result URLs (Google, DuckDuckGo, Kagi, etc.) are parsed for
their query string into `trails.jsonl` and skipped during HTTP fetching so
they do not waste `top_pages` slots. Configure `enrich.trails_only_domains`
in `config.yaml` for dashboards you want tracked in trails without HTTP
fetching.

**Capturing logged-in, JS-rendered, and ephemeral pages locally:**

- **Chrome extension (`extension/`):** load `extension/` unpacked in
  `chrome://extensions` (Developer Mode), run
  `uv run personalised-agents capture --token` to copy the local token into
  the extension popup, and run `uv run personalised-agents capture --serve`
  (or `--install-launchd` on macOS for login auto-start). After 15 seconds of
  visible dwell (skipping incognito and sensitive domains), clean text and
  metadata are queued in IndexedDB and flushed strictly to `127.0.0.1` into
  `data/captures/` (or exported via 1-click `.jsonl` and loaded with
  `capture --import-jsonl`). `enrich --confirmed` always checks
  `data/captures/` first before HTTP fetching, and still enforces your domain
  review gate before anything goes to Claude.
- **Official exports, local folders, and GitHub connector (`import`):**
  list all built-in connectors with `uv run personalised-agents import --list`:

      uv run personalised-agents import --folder ~/Notes              # .md, .txt, .docx, .html, optional .pdf
      uv run personalised-agents import --chatgpt ~/Downloads/chatgpt-export.zip
      uv run personalised-agents import --claude  ~/Downloads/claude-export.zip
      uv run personalised-agents import --goodreads ~/Downloads/goodreads_library_export.csv
      uv run personalised-agents import --github                      # uses GITHUB_TOKEN or local `gh` CLI

- **Agent-ready MCP server & skill (`mcp`, `skills/personalised-agents/SKILL.md`):**
  point any MCP-compatible agent (Goose, Antigravity, Claude Code, Cursor, Codex) at
  `uv run personalised-agents mcp` (local-only stdio JSON-RPC; zero external
  network calls). Your agent can inspect pipeline state (`pa_status`), check
  corpus coverage (`pa_corpus_summary`), search and read your local captures
  and corpus (`pa_search_memory`, `pa_read_memory`), and push documents from
  *any* other connector it already has (Google Docs, Notion, GitHub, Slack,
  Obsidian) into `data/captures/` via `pa_ingest_documents` or
  `capture --import-jsonl -`. Every ingested item passes through the privacy
  blocklist and waits for your domain approval in `curate` before leaving
  your machine.

- **Optional local Playwright backfill:** for historical pages still left
  title-only by plain HTTP (JS-heavy or bot-protected sites), install
  Playwright (`uv sync --extra browser && uv run --extra browser playwright install chromium`)
  and run `uv run --extra browser personalised-agents enrich --confirmed --browser`
  (signed out by default). To backfill chosen logged-in sites without touching
  your main Chrome profile, run
  `uv run --extra browser personalised-agents enrich --browser-login`
  to sign into those sites in a dedicated `data/browser_profile/`, then pass
  `--browser --use-profile`.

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

Stage 3 — synthesize training candidates (uses `claude-sonnet-5` via the
Batches API; expect a few dollars for ~3,000 examples):

    personalised-agents synthesize

Every candidate is grounded in your corpus and checked by a validator —
anything referencing pages you never visited is rejected outright. Doubtful
candidates get flags; review them in the **examples** tab of
`personalised-agents curate` (`k` keep · `e` edit · `r` reject-with-reason).
The model is a "knows you" model: it gives advice that fits you and acts as a
thinking partner for your decisions. Examples come in four types — **advice**
40% (a pick, a ranking, what to try next), **decision** 40% (weighing or
planning something in your situation), **honesty** 10% (questions only a live
record could answer, which the assistant declines rather than invents) and
**restraint** 10% (general questions it answers without dragging your life
in) — plus about 10% generic instruction data (databricks-dolly-15k) to
protect general ability. Each example is built from one topic: pages from a
single cluster, that cluster's reviewed narrative and your global card. The
assistant has no clock — it knows you up to the month of your last visit and
never says "recently". ~10% of your corpus is held out for evaluation and
never used in training examples. Re-running synthesize regenerates the
examples, so expect a fresh review pass in the examples tab.

Then produce the final artifacts:

    personalised-agents export

`data/sft_dataset.jsonl` is what `train` uploads to Together AI — and
nothing else is. `data/preferences.jsonl` (your edit/reject signals) stays
local.

Stage 4 — train a LoRA adapter on Together AI (about $4):

    export TOGETHER_API_KEY=...
    uv run personalised-agents train

`train` checks every dataset row locally, holds back 5% as a validation
file (for a loss curve), and prints the rows, estimated tokens and cost
before asking you to type `y`. It then uploads, launches the fine-tune
(base model `Qwen/Qwen3.8-27B`, set in `config.yaml`), and waits — usually
20–40 minutes. Ctrl-C is safe: the job keeps running on Together, and
re-running `train` reattaches. When the job finishes, the adapter lands in
`data/models/<run>/adapter/`, the run is recorded in `data/models.json`, and
everything uploaded is deleted from Together.

    --status        # list runs; retry any deletions still pending
    --cancel        # cancel the run in flight and clean up (also the way out
                    # of a download that keeps failing)
    --keep-remote   # keep the trained model on Together after download, or
                    # when --cancel abandons a download
    --force         # train again on an unchanged dataset and config
    --yes           # skip the confirmation prompt

Stage 5 — evaluate: an arena of four arms on a frozen set of ~120 questions
in the same four families — advice (40), decision (40), honesty (20) and
restraint (20) — drafted from pages held out of training (restraint from your
topic labels only). **base** (`Qwen/Qwen3.8-27B`), **finetuned**
(base + your adapter), **cheatsheet** (base with your profile, narratives and
style in its prompt — the control: does fine-tuning beat simply prompting the
same model?) and **gpt** (OpenAI, for a frontier reference).

By default (`judge_mode: human`), `evaluate` generates answers for the arms
with **$0 Anthropic judging**, then sends you to the **arena tab** in
`personalised-agents curate` to vote on 20 balanced, A/B-shuffled blind pairs
(arm names stay hidden until all 20 are voted, with multi-matchup reveal across
`finetuned vs gpt`, `finetuned vs cheatsheet`, and `finetuned vs base`). Pass
`--claude-judge` if you also want legacy automated Claude judging. Build the
eval set *before* training so held-out questions never leak into SFT.

    uv run modal token new                      # once
    export ANTHROPIC_API_KEY=...                # judge and question drafting
    export OPENAI_API_KEY=...                   # optional: the gpt arm

    personalised-agents evaluate --build        # Claude drafts data/eval/draft.yaml
    # edit the draft: delete or reword questions
    personalised-agents evaluate --freeze       # validate and lock the eval set

Taste — after `evaluate --freeze` and before the first baseline run: teach the model how you like answers written, not only
what you know. Build the pool (uses `claude-sonnet-5` via the Batches API; it
prints an estimate and what it sends, then waits for you):

    personalised-agents taste --build

Claude writes pairs of answers to generic questions. The two answers in a
pair differ on one axis: length, format, order, tone or caveats. The only
thing sent is the names of your interest areas. Pairs land in
`data/taste/`. Then pick in the **taste tab** of `personalised-agents
curate`: `a` or `b` for the answer you prefer, `n` for neither (you then
edit A or B into the answer you wanted), `u` to take back the last pick. The
tab is blind: it never shows which axis a pair tests or which side is which.

An axis settles when one side leads by 4 among at least 6 picks. After 12
picks with no clear lead it is recorded as "no clear preference". Up to 3
pairs per axis are held out: you pick them like the rest, but they are only
used to check the profile afterwards, never to build it.

    personalised-agents taste --profile

drafts a short style profile from the settled axes (no model call). Review
it in the **style tab** (`k` keep · `e` edit). Once reviewed, the profile
shapes the training examples `synthesize` writes, is told to the cheat-sheet
arm, and is scored in the report's Style section. The judge's background
never holds it. `taste` on its own shows where things stand. Your picks also
join `data/preferences.jsonl` on `export`.

Then, with the taste step done:

    personalised-agents evaluate --smoke        # a few cents: checks the Modal setup
    personalised-agents evaluate                # generate, judge, report

Re-run `personalised-agents evaluate` after `train`: only the fine-tuned
arm's answers are new. Every step shows an estimate first (`--yes` skips the
prompt), resumes after Ctrl-C, and `--report` re-renders `data/eval/report.md`
(including your blind human Arena scores) without calling anything. After a
training run, `evaluate --smoke` also checks that the adapter actually changes
the model's answers.

Stage 6 — serve & connect an open agent harness (`serve`):

    uv run personalised-agents serve --deploy   # scale-to-zero OpenAI-compatible API on Modal
    uv run personalised-agents serve --status   # print Goose / Jan / OpenClaw + MCP setup snippets
    uv run personalised-agents serve --teardown # stop Modal app and delete remote adapter

`serve --deploy` exposes your fine-tuned LoRA (`personal`) and base model over
a private, token-protected OpenAI-compatible `/v1` endpoint on Modal
(`min_containers=0`, 5-min idle scaledown, `--enable-auto-tool-choice`). Plug
the endpoint plus your local `personalised-agents mcp` server (`pa_search_memory`,
`pa_read_memory`) straight into **Goose Desktop** (`brew install --cask block-goose`),
**Jan**, or **OpenClaw**.

## License

MIT
