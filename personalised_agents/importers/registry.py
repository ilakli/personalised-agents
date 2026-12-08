"""Single catalog of built-in data connectors shared by `import --list` and the MCP server."""

from __future__ import annotations

from typing import Any

CONNECTORS: tuple[dict[str, Any], ...] = (
    {
        "id": "extension",
        "name": "Chrome Capture Extension",
        "kind": "live-browser",
        "description": "Manifest V3 local-only Chrome extension (`extension/`). Captures readable DOM text + metadata after visible dwell (15s) to 127.0.0.1.",
        "command": "personalised-agents capture --serve",
        "auth": "Local token in data/capture_token (`personalised-agents capture --token`)",
    },
    {
        "id": "folder",
        "name": "Local Folder / Files",
        "kind": "local-files",
        "description": "Imports .md, .txt, .rst, .org, .html, .docx (and .pdf if pypdf is installed) from any directory — Google Takeout Docs, Obsidian, Notion exports, local repo docs, or notes.",
        "command": "personalised-agents import --folder PATH [--label NAME] [--kind article|book]",
        "auth": "None (100% local)",
    },
    {
        "id": "chatgpt",
        "name": "ChatGPT Official Export",
        "kind": "export-archive",
        "description": "Imports ChatGPT Settings -> Data Controls -> Export data (.zip or conversations.json) under canonical chatgpt.com URLs.",
        "command": "personalised-agents import --chatgpt PATH [--since YYYY-MM-DD]",
        "auth": "None (100% local)",
    },
    {
        "id": "claude",
        "name": "Claude Official Export",
        "kind": "export-archive",
        "description": "Imports Claude Settings -> Privacy -> Export Data (.zip or conversations.json) under canonical claude.ai URLs.",
        "command": "personalised-agents import --claude PATH [--since YYYY-MM-DD]",
        "auth": "None (100% local)",
    },
    {
        "id": "goodreads",
        "name": "Goodreads Library CSV",
        "kind": "export-archive",
        "description": "Imports goodreads_library_export.csv (titles, authors, shelves, ratings, reviews; skips Private Notes).",
        "command": "personalised-agents import --goodreads PATH [--shelf read]",
        "auth": "None (100% local)",
    },
    {
        "id": "github",
        "name": "GitHub Official API",
        "kind": "api",
        "description": "Fetches repo descriptions, topics, READMEs, and issue/PR threads for github.com URLs in your kept history (or explicit --repo owner/name).",
        "command": "personalised-agents import --github [--repo owner/name ...]",
        "auth": "GITHUB_TOKEN in env/.env or authenticated local `gh` CLI",
    },
    {
        "id": "agent-ingest",
        "name": "Agent / Script Push (MCP or stdin JSONL)",
        "kind": "agent",
        "description": "Any AI agent or script can push normalized documents into data/captures/ via MCP tool `pa_ingest_documents`, `capture --import-jsonl -`, or POST http://127.0.0.1:18423/captures/batch.",
        "command": "personalised-agents mcp  |  personalised-agents capture --import-jsonl -",
        "auth": "Local stdio (MCP/CLI) or X-Capture-Token (HTTP)",
    },
)
