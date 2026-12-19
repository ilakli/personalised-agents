"""Zero-dependency local MCP (Model Context Protocol) server over stdio.

Exposes safe, local-only inspection and document-ingestion tools so any
MCP-compatible agent (Antigravity, Claude Code, Cursor, Codex, etc.) can:
- check pipeline status (`pa_status`),
- inspect local captures (`pa_capture_status`) and corpus coverage (`pa_corpus_summary`),
- list built-in connectors (`pa_list_connectors`),
- ingest documents pulled from the user's other connectors (`pa_ingest_documents`)
  straight into `data/captures/`, always enforcing the privacy URL blocklist.

No tool in this server makes network calls, runs paid APIs, or bypasses the
`curate` review gate."""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Callable, TextIO

from personalised_agents import __version__
from personalised_agents.capture.store import (
    clean_url,
    load_captures,
    normalize_capture,
    save_capture,
)
from personalised_agents.config import Config, load_config
from personalised_agents.enrich.clusters import load_clusters
from personalised_agents.enrich.fetch import load_pages
from personalised_agents.enrich.filtering import is_blocked_url
from personalised_agents.importers.registry import CONNECTORS
from personalised_agents.mcp.memory import read_memory, search_memory
from personalised_agents.pipeline.status import build_status

PROTOCOL_VERSION = "2024-11-05"
MAX_INGEST_BATCH = 100

TOOLS: tuple[dict[str, Any], ...] = (
    {
        "name": "pa_status",
        "description": "Return the structured personalised-agents pipeline status across all four phases, the recommended next step, and which API keys are set (never key values).",
        "inputSchema": {
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        },
    },
    {
        "name": "pa_capture_status",
        "description": "Return counts of locally stored captures in data/captures/ grouped by source and top domains.",
        "inputSchema": {
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        },
    },
    {
        "name": "pa_list_connectors",
        "description": "List built-in data connectors (Chrome extension, folder, ChatGPT, Claude, Goodreads, GitHub, agent ingest) and how to invoke them.",
        "inputSchema": {
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        },
    },
    {
        "name": "pa_ingest_documents",
        "description": (
            "Ingest up to 100 normalized documents pulled from the user's other connectors "
            "(e.g. Google Drive, Notion, GitHub, Obsidian, Slack) into local data/captures/. "
            "Enforces the privacy URL blocklist; documents still wait for domain approval in `curate` "
            "before anything leaves the laptop."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "documents": {
                    "type": "array",
                    "maxItems": MAX_INGEST_BATCH,
                    "items": {
                        "type": "object",
                        "required": ["url", "title", "text"],
                        "properties": {
                            "url": {"type": "string", "description": "Canonical http(s) URL (use https://local.library/<source>/<slug> for non-web docs)."},
                            "title": {"type": "string"},
                            "text": {"type": "string", "description": "Readable plain text / Markdown (>= 50 chars)."},
                            "kind": {"type": "string", "description": "Optional kind: article, book, discussion, software, video, product, profile, page."},
                            "metadata": {"type": "object"},
                            "canonical_url": {"type": "string"},
                            "captured_at": {"type": "string", "description": "Optional ISO-8601 UTC timestamp."},
                            "dwell_seconds": {"type": "integer", "minimum": 0},
                            "source": {"type": "string", "description": "Origin tag, e.g. 'agent:notion' or 'agent:gdocs'."},
                        },
                    },
                },
            },
            "required": ["documents"],
            "additionalProperties": False,
        },
    },
    {
        "name": "pa_corpus_summary",
        "description": "Return read-only aggregate corpus coverage (pages by depth: text/metadata/title) and per-cluster readability counts without exposing raw page text.",
        "inputSchema": {
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        },
    },
    {
        "name": "pa_search_memory",
        "description": (
            "Search the user's local captures (browsing extension, Goodreads, notes, AI chats) "
            "and curated corpus pages for exact facts, URLs, titles, and excerpts. Use this "
            "whenever a question asks about something the user previously read, visited, or saved."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search query keywords or phrase."},
                "domain": {"type": "string", "description": "Optional domain substring filter (e.g. 'goodreads.com')."},
                "limit": {"type": "integer", "minimum": 1, "maximum": 20, "description": "Max hits to return (default 5)."},
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    },
    {
        "name": "pa_read_memory",
        "description": "Read up to max_chars of a specific local capture or corpus page returned by pa_search_memory (by page_id or URL).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "ref": {"type": "string", "description": "The page_id or exact URL from pa_search_memory."},
                "max_chars": {"type": "integer", "minimum": 200, "maximum": 20000, "description": "Max text characters to return (default 4000)."},
            },
            "required": ["ref"],
            "additionalProperties": False,
        },
    },
)


class MCPHandler:
    """Pure JSON-RPC 2.0 request handler for the local MCP stdio server."""

    def __init__(
        self,
        *,
        config_path: str | Path = "config.yaml",
        captures_dir: str | Path | None = None,
        status_fn: Callable[[Config], dict[str, Any]] | None = None,
    ) -> None:
        self.config_path = Path(config_path)
        self._captures_override = Path(captures_dir) if captures_dir else None
        self._status_fn = status_fn or build_status

    def _load_config(self) -> Config:
        return load_config(self.config_path)

    def _captures_dir(self, config: Config) -> Path:
        return self._captures_override or Path(config.capture.captures_dir)

    def _tool_result(self, payload: dict[str, Any], *, is_error: bool = False) -> dict[str, Any]:
        return {
            "content": [{"type": "text", "text": json.dumps(payload, ensure_ascii=False, indent=2)}],
            "isError": is_error,
        }

    def _call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        config = self._load_config()
        captures_dir = self._captures_dir(config)

        if name == "pa_status":
            return self._tool_result(self._status_fn(config))

        if name == "pa_capture_status":
            captures = load_captures(captures_dir)
            sources = Counter(c.source for c in captures.values())
            domains = Counter(c.domain for c in captures.values())
            return self._tool_result({
                "captures_dir": str(captures_dir),
                "total": len(captures),
                "sources": dict(sources.most_common()),
                "top_domains": dict(domains.most_common(20)),
            })

        if name == "pa_list_connectors":
            return self._tool_result({"connectors": list(CONNECTORS)})

        if name == "pa_ingest_documents":
            docs = arguments.get("documents")
            if not isinstance(docs, list) or len(docs) == 0:
                return self._tool_result({"error": "'documents' must be a non-empty list"}, is_error=True)
            if len(docs) > MAX_INGEST_BATCH:
                return self._tool_result(
                    {"error": f"At most {MAX_INGEST_BATCH} documents per call"},
                    is_error=True,
                )
            extra = config.enrich.blocklist_extra
            stored = blocked = skipped = 0
            page_ids: list[str] = []
            for item in docs:
                if not isinstance(item, dict):
                    skipped += 1
                    continue
                url = clean_url(item.get("url", ""))
                if url and is_blocked_url(url, extra):
                    blocked += 1
                    continue
                raw = dict(item)
                if not raw.get("source"):
                    raw["source"] = "agent"
                cap = normalize_capture(raw)
                if cap is None:
                    skipped += 1
                    continue
                save_capture(cap, captures_dir)
                stored += 1
                page_ids.append(cap.page_id)
            return self._tool_result({
                "stored": stored,
                "blocked": blocked,
                "skipped": skipped,
                "page_ids": page_ids,
                "captures_dir": str(captures_dir),
                "next_step": "Run `personalised-agents enrich --filter` and approve new domains in `curate` before running `enrich --confirmed`.",
            })

        if name == "pa_corpus_summary":
            corpus_dir = Path(config.enrich.corpus_dir)
            pages_dir = corpus_dir / "pages"
            if not pages_dir.exists():
                return self._tool_result({"exists": False, "total_pages": 0, "clusters": []})
            all_pages = load_pages(pages_dir)
            by_id = {p.page_id: p for p in all_pages}
            clusters_path = corpus_dir / "clusters.json"
            clusters = load_clusters(clusters_path) if clusters_path.exists() else []
            active_ids = {pid for c in clusters for pid in c.page_ids} if clusters else set(by_id)
            active = [p for p in all_pages if p.page_id in active_ids]
            depths = Counter(p.depth for p in active)
            cluster_rows = []
            for cl in clusters:
                total_c = len(cl.page_ids)
                readable_c = sum(1 for pid in cl.page_ids if pid in by_id and by_id[pid].depth != "title")
                cluster_rows.append({
                    "cluster_id": cl.cluster_id,
                    "label": cl.label,
                    "pages": total_c,
                    "readable": readable_c,
                    "readable_pct": round(100 * readable_c / total_c, 1) if total_c else 0.0,
                })
            return self._tool_result({
                "exists": True,
                "total_pages": len(active),
                "depths": {
                    "text": depths["text"],
                    "metadata": depths["metadata"],
                    "title": depths["title"],
                },
                "clusters": cluster_rows,
            })

        if name == "pa_search_memory":
            query = arguments.get("query")
            if not isinstance(query, str) or not query.strip():
                return self._tool_result({"error": "'query' must be a non-empty string"}, is_error=True)
            domain = arguments.get("domain")
            limit = arguments.get("limit", 5)
            if not isinstance(limit, int):
                limit = 5
            hits = search_memory(
                query,
                captures_dir,
                config.enrich.corpus_dir,
                domain=domain if isinstance(domain, str) else None,
                limit=limit,
                blocklist_extra=config.enrich.blocklist_extra,
            )
            return self._tool_result({"query": query, "count": len(hits), "hits": hits})

        if name == "pa_read_memory":
            ref = arguments.get("ref")
            if not isinstance(ref, str) or not ref.strip():
                return self._tool_result({"error": "'ref' must be a non-empty string"}, is_error=True)
            max_chars = arguments.get("max_chars", 4000)
            if not isinstance(max_chars, int):
                max_chars = 4000
            doc = read_memory(
                ref,
                captures_dir,
                config.enrich.corpus_dir,
                max_chars=max_chars,
                blocklist_extra=config.enrich.blocklist_extra,
            )
            if doc is None:
                return self._tool_result({"error": f"No local memory found for {ref!r}"}, is_error=True)
            return self._tool_result(doc)

        return self._tool_result({"error": f"Unknown tool: {name}"}, is_error=True)

    def handle_message(self, message: dict[str, Any]) -> dict[str, Any] | None:
        """Process one JSON-RPC 2.0 request/notification. Returns None for notifications."""
        method = message.get("method")
        req_id = message.get("id")
        is_notification = "id" not in message

        if method == "notifications/initialized":
            return None

        if method == "initialize":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": PROTOCOL_VERSION,
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "personalised-agents", "version": __version__},
                },
            }

        if method == "ping":
            return {"jsonrpc": "2.0", "id": req_id, "result": {}}

        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": list(TOOLS)}}

        if method == "tools/call":
            params = message.get("params") or {}
            tool_name = params.get("name", "")
            arguments = params.get("arguments") or {}
            if not isinstance(arguments, dict):
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32602, "message": "arguments must be an object"},
                }
            try:
                result = self._call_tool(tool_name, arguments)
            except Exception as exc:  # noqa: BLE001
                result = self._tool_result({"error": str(exc)}, is_error=True)
            return {"jsonrpc": "2.0", "id": req_id, "result": result}

        if is_notification:
            return None
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }


def serve_stdio(
    handler: MCPHandler,
    *,
    stdin: TextIO | None = None,
    stdout: TextIO | None = None,
) -> int:
    in_stream = stdin or sys.stdin
    out_stream = stdout or sys.stdout
    for raw_line in in_stream:
        line = raw_line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except ValueError:
            err = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Parse error"}}
            out_stream.write(json.dumps(err) + "\n")
            out_stream.flush()
            continue
        if not isinstance(msg, dict):
            continue
        resp = handler.handle_message(msg)
        if resp is not None:
            out_stream.write(json.dumps(resp, ensure_ascii=False) + "\n")
            out_stream.flush()
    return 0
