---
name: personalised-agents
description: Connect personal data sources (local folders, exports, or any MCP connector you already have) into the personalised-agents local fine-tuning lab, inspect pipeline and corpus coverage, and guide curation, evals, and training safely.
---

# Using personalised-agents as an Agent

`personalised-agents` is a local-first mini-lab that turns a person's own browsing, notes, and documents into a fine-tuned personal model and benchmarks it honestly.

## Non-negotiable rules

1. **Privacy gate first:** Never bypass `curate`. Ingesting documents into `data/captures/` is 100% local and safe, but nothing leaves the laptop until the user explicitly approves domains in `personalised-agents curate` and runs `enrich --confirmed`.
2. **Never commit personal data:** `data/` and `*.jsonl` are gitignored. Never commit them or print secrets from `.env`.
3. **Always confirm before paid steps:** `enrich --confirmed`, `enrich --intent`, `taste --build`, `synthesize`, `train`, and `evaluate` call paid APIs. Always explain what will be sent and ask the user before running them.

## Connecting via MCP (recommended)

Register the zero-dependency local stdio MCP server in your agent's MCP config:

```json
{
  "mcpServers": {
    "personalised-agents": {
      "command": "uv",
      "args": ["run", "personalised-agents", "mcp"],
      "cwd": "/path/to/personalised-agents"
    }
  }
}
```

Available MCP tools (all strictly local, zero network calls):
- `pa_status` — full pipeline state, recommended next step, and which API keys are set
- `pa_capture_status` — counts of locally captured pages by source and top domains
- `pa_corpus_summary` — read-only corpus depth (`text` / `metadata` / `title`) and per-cluster readability
- `pa_list_connectors` — built-in connectors and CLI syntax
- `pa_ingest_documents` — push up to 100 normalized documents per call into `data/captures/` (enforces the privacy URL blocklist automatically)

## Bridging any external connector into personalised-agents

When the user asks you to include data from another tool you have access to (Google Docs, Notion, GitHub, Slack, Linear, Readwise, Obsidian, local notes):

1. Fetch the user's chosen documents using your existing MCP/connector or local file access.
2. Skip sensitive records (banking, passwords, auth tokens, private HR/medical docs, other people's private messages unless explicitly asked).
3. Push clean plain-text/Markdown documents via `pa_ingest_documents` (or pipe JSONL to `uv run personalised-agents capture --import-jsonl - --json`):
   ```json
   {
     "url": "https://local.library/notion/project-roadmap",
     "title": "Project Roadmap",
     "text": "Full readable document text...",
     "kind": "article",
     "source": "agent:notion",
     "dwell_seconds": 300
   }
   ```
   - Use the document's real canonical web URL when it matches browser history (e.g. `https://docs.google.com/document/d/...` or `https://github.com/owner/repo`), or `https://local.library/<source>/<slug>` for local/non-web documents.
4. Run `uv run personalised-agents enrich --filter` (local, free) so any newly introduced domain (like `local.library`) appears in `curate` for explicit user approval.

## Built-in CLI connectors (machine-readable `--json` supported)

```bash
uv run personalised-agents status --json
uv run personalised-agents import --list --json
uv run personalised-agents import --folder ~/path/to/notes --json
uv run personalised-agents import --chatgpt ~/Downloads/chatgpt-export.zip --json
uv run personalised-agents import --claude ~/Downloads/claude-export.zip --json
uv run personalised-agents import --goodreads ~/Downloads/goodreads_library_export.csv --json
uv run personalised-agents import --github --json          # uses GITHUB_TOKEN or `gh` CLI
uv run personalised-agents capture --status --json
```
