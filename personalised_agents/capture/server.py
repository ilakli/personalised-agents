"""Local-only HTTP receiver for the browser capture extension.

Binds strictly to 127.0.0.1, validates Host, Origin (chrome-extension:// or
localhost only), and X-Capture-Token (constant-time compare), enforces body
limits, and runs the privacy URL blocklist before anything is written to disk.

Request handling lives in the pure `CaptureApp` so tests exercise every guard
and route without opening sockets."""

from __future__ import annotations

import hmac
import json
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Callable, Mapping

from personalised_agents.capture.store import (
    clean_url,
    count_captures,
    normalize_capture,
    save_capture,
)

MAX_BODY_BYTES = 2_000_000
MAX_BATCH_ITEMS = 100


@dataclass(frozen=True)
class Response:
    status: int
    headers: dict[str, str]
    body: bytes


def _allowed_host(host_header: str) -> bool:
    if not host_header:
        return False
    host = host_header.split(":", 1)[0].strip().lower()
    return host in ("127.0.0.1", "localhost")


def _allowed_origin(origin: str) -> bool:
    if not origin:
        return True
    return (
        origin.startswith("chrome-extension://")
        or origin.startswith("http://127.0.0.1")
        or origin.startswith("http://localhost")
    )


class CaptureApp:
    """Pure request handler for the local capture receiver."""

    def __init__(
        self,
        *,
        captures_dir: str | Path,
        token: str,
        is_blocked: Callable[[str], bool],
    ) -> None:
        self.captures_dir = Path(captures_dir)
        self.token = token
        self.is_blocked = is_blocked

    def _cors_headers(self, origin: str) -> dict[str, str]:
        headers = {
            "Access-Control-Allow-Headers": "Content-Type, X-Capture-Token",
            "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
        }
        if origin and _allowed_origin(origin):
            headers["Access-Control-Allow-Origin"] = origin
            headers["Vary"] = "Origin"
        return headers

    def _json(self, status: int, payload: dict, *, origin: str = "") -> Response:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers = {
            "Content-Type": "application/json; charset=utf-8",
            "Content-Length": str(len(body)),
            **self._cors_headers(origin),
        }
        return Response(status=status, headers=headers, body=body)

    def _ingest_one(self, item: dict) -> tuple[str, str | None]:
        url = clean_url(item.get("url", "")) if isinstance(item, dict) else None
        if url and self.is_blocked(url):
            return "blocked", None
        cap = normalize_capture(item)
        if cap is None:
            return "skipped", None
        save_capture(cap, self.captures_dir)
        return "stored", cap.page_id

    def handle(
        self,
        method: str,
        path: str,
        headers: Mapping[str, str],
        body: bytes = b"",
    ) -> Response:
        lowered = {k.lower(): v for k, v in headers.items()}
        host = lowered.get("host", "")
        origin = lowered.get("origin", "")

        if not _allowed_host(host) or not _allowed_origin(origin):
            return self._json(403, {"error": "forbidden"})

        if method == "OPTIONS":
            return Response(status=204, headers=self._cors_headers(origin), body=b"")

        provided = lowered.get("x-capture-token", "")
        if not provided or not hmac.compare_digest(provided, self.token):
            return self._json(401, {"error": "unauthorized"}, origin=origin)

        if method == "GET":
            if path == "/health":
                return self._json(
                    200,
                    {"ok": True, "captured_count": count_captures(self.captures_dir)},
                    origin=origin,
                )
            return self._json(404, {"error": "not found"}, origin=origin)

        if method == "POST":
            if not body:
                return self._json(400, {"error": "empty body"}, origin=origin)
            if len(body) > MAX_BODY_BYTES:
                return self._json(413, {"error": "payload too large"}, origin=origin)
            try:
                parsed = json.loads(body.decode("utf-8"))
            except (UnicodeDecodeError, ValueError):
                return self._json(400, {"error": "invalid json"}, origin=origin)
            if not isinstance(parsed, dict):
                return self._json(400, {"error": "json object expected"}, origin=origin)

            if path == "/capture":
                outcome, page_id = self._ingest_one(parsed)
                if outcome == "stored":
                    return self._json(200, {"stored": True, "page_id": page_id}, origin=origin)
                return self._json(200, {"stored": False, "reason": outcome}, origin=origin)

            if path == "/captures/batch":
                items = parsed.get("captures")
                if not isinstance(items, list) or len(items) > MAX_BATCH_ITEMS:
                    return self._json(
                        400,
                        {"error": f"'captures' must be a list of at most {MAX_BATCH_ITEMS} items"},
                        origin=origin,
                    )
                counts = {"stored": 0, "skipped": 0, "blocked": 0}
                for item in items:
                    outcome, _ = self._ingest_one(item if isinstance(item, dict) else {})
                    counts[outcome] += 1
                return self._json(200, counts, origin=origin)

            return self._json(404, {"error": "not found"}, origin=origin)

        return self._json(405, {"error": "method not allowed"}, origin=origin)


def make_server(
    *,
    host: str = "127.0.0.1",
    port: int = 18423,
    captures_dir: str | Path,
    token: str,
    is_blocked: Callable[[str], bool],
) -> ThreadingHTTPServer:
    if host != "127.0.0.1":
        raise ValueError("capture server must bind strictly to 127.0.0.1")

    app = CaptureApp(captures_dir=captures_dir, token=token, is_blocked=is_blocked)

    class CaptureHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args) -> None:  # noqa: A002
            return  # quiet by default; never log URLs or tokens

        def _dispatch(self, method: str) -> None:
            raw = b""
            if method == "POST":
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                except ValueError:
                    length = 0
                if length > MAX_BODY_BYTES:
                    resp = app._json(413, {"error": "payload too large"})
                    self._write(resp)
                    return
                if length > 0:
                    raw = self.rfile.read(length)
            resp = app.handle(method, self.path, dict(self.headers.items()), raw)
            self._write(resp)

        def _write(self, resp: Response) -> None:
            self.send_response(resp.status)
            for k, v in resp.headers.items():
                self.send_header(k, v)
            self.end_headers()
            if resp.body:
                self.wfile.write(resp.body)

        def do_OPTIONS(self) -> None:  # noqa: N802
            self._dispatch("OPTIONS")

        def do_GET(self) -> None:  # noqa: N802
            self._dispatch("GET")

        def do_POST(self) -> None:  # noqa: N802
            self._dispatch("POST")

    return ThreadingHTTPServer((host, port), CaptureHandler)
