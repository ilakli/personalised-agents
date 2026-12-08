"""Optional official GitHub connector (via GITHUB_TOKEN or local `gh` CLI).

Resolves github.com repository, issue, and pull-request URLs from the user's
kept history (or explicit --repo arguments) using GitHub's official REST API
and saves clean descriptions + READMEs / issue threads into data/captures/."""

from __future__ import annotations

import base64
import json
import os
import re
import shutil
import subprocess
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Sequence
from urllib.parse import urlsplit

from personalised_agents.capture.store import CapturedPage, normalize_capture, save_capture

_RESERVED_OWNERS = frozenset({
    "settings", "notifications", "explore", "topics", "trending", "collections",
    "events", "sponsors", "login", "signup", "sessions", "organizations", "orgs",
    "marketplace", "features", "pricing", "about", "search", "issues", "pulls", "new",
})
_NAME_RE = re.compile(r"^[A-Za-z0-9._-]+$")


class GitHubAuthError(RuntimeError):
    """Raised when neither GITHUB_TOKEN nor an authenticated `gh` CLI is available."""


@dataclass(frozen=True)
class GitHubTarget:
    kind: str  # "repo", "issue", "pull"
    owner: str
    repo: str
    number: int | None = None

    @property
    def canonical_url(self) -> str:
        base = f"https://github.com/{self.owner}/{self.repo}"
        if self.kind == "issue" and self.number is not None:
            return f"{base}/issues/{self.number}"
        if self.kind == "pull" and self.number is not None:
            return f"{base}/pull/{self.number}"
        return base


@dataclass(frozen=True)
class GitHubImportResult:
    targets_found: int
    imported: int
    failed: int


def parse_github_url(url: str) -> GitHubTarget | None:
    try:
        parts = urlsplit(url)
    except ValueError:
        return None
    if (parts.hostname or "").lower() not in ("github.com", "www.github.com"):
        return None
    segs = [s for s in parts.path.split("/") if s]
    if len(segs) < 2:
        return None
    owner, repo = segs[0], segs[1].removesuffix(".git")
    if owner.lower() in _RESERVED_OWNERS:
        return None
    if not _NAME_RE.match(owner) or not _NAME_RE.match(repo):
        return None
    if len(segs) >= 4 and segs[2] in ("issues", "pull") and segs[3].isdigit():
        return GitHubTarget(
            kind="issue" if segs[2] == "issues" else "pull",
            owner=owner,
            repo=repo,
            number=int(segs[3]),
        )
    return GitHubTarget(kind="repo", owner=owner, repo=repo)


def parse_repo_slug(slug: str) -> GitHubTarget:
    parts = slug.strip().strip("/").split("/")
    if len(parts) != 2 or not _NAME_RE.match(parts[0]) or not _NAME_RE.match(parts[1]):
        raise ValueError(f"Expected owner/repo, got: {slug!r}")
    return GitHubTarget(kind="repo", owner=parts[0], repo=parts[1])


def make_github_api_client(token: str | None = None) -> Callable[[str], dict[str, Any] | None]:
    """Return a callable `get(endpoint)` using GITHUB_TOKEN or local `gh api`."""
    resolved_token = (token or os.environ.get("GITHUB_TOKEN") or "").strip()
    if resolved_token:
        def fetch_via_http(endpoint: str) -> dict[str, Any] | None:
            url = f"https://api.github.com/{endpoint.lstrip('/')}"
            req = urllib.request.Request(
                url,
                headers={
                    "Authorization": f"Bearer {resolved_token}",
                    "Accept": "application/vnd.github+json",
                    "User-Agent": "personalised-agents",
                    "X-GitHub-Api-Version": "2022-11-28",
                },
            )
            try:
                with urllib.request.urlopen(req, timeout=15) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as exc:
                if exc.code in (404, 410, 451):
                    return None
                raise RuntimeError(f"GitHub API HTTP {exc.code} for {endpoint}") from exc

        return fetch_via_http

    gh_bin = shutil.which("gh")
    if gh_bin:
        status = subprocess.run([gh_bin, "auth", "status"], capture_output=True, text=True)
        if status.returncode == 0:
            def fetch_via_gh(endpoint: str) -> dict[str, Any] | None:
                res = subprocess.run(
                    [gh_bin, "api", endpoint.lstrip("/")],
                    capture_output=True,
                    text=True,
                    timeout=20,
                )
                if res.returncode != 0:
                    if "404" in res.stderr:
                        return None
                    raise RuntimeError(res.stderr.strip() or f"gh api failed for {endpoint}")
                return json.loads(res.stdout) if res.stdout.strip() else None

            return fetch_via_gh

    raise GitHubAuthError(
        "GitHub authentication required. Either set GITHUB_TOKEN in your environment/.env "
        "or sign in with the official GitHub CLI (`gh auth login`)."
    )


def _decode_readme(payload: dict[str, Any] | None) -> str:
    if not isinstance(payload, dict) or not payload.get("content"):
        return ""
    if payload.get("encoding") == "base64":
        try:
            return base64.b64decode(payload["content"]).decode("utf-8", errors="replace").strip()
        except ValueError:
            return ""
    return str(payload["content"]).strip()


def fetch_github_target(
    target: GitHubTarget,
    api_get: Callable[[str], dict[str, Any] | None],
) -> CapturedPage | None:
    if target.kind == "repo":
        meta_json = api_get(f"repos/{target.owner}/{target.repo}")
        if not meta_json:
            return None
        readme_json = api_get(f"repos/{target.owner}/{target.repo}/readme")
        readme = _decode_readme(readme_json)
        full_name = meta_json.get("full_name") or f"{target.owner}/{target.repo}"
        desc = (meta_json.get("description") or "").strip()
        language = (meta_json.get("language") or "").strip()
        topics = [t for t in (meta_json.get("topics") or []) if isinstance(t, str)]

        lines = [f"Repository: {full_name}"]
        if desc:
            lines.append(f"Description: {desc}")
        if language:
            lines.append(f"Primary language: {language}")
        if topics:
            lines.append(f"Topics: {', '.join(topics)}")
        if readme:
            lines.append(f"\nREADME:\n{readme}")
        text = "\n".join(lines).strip()

        metadata: dict[str, Any] = {
            "name": full_name,
            "creator": [target.owner],
            "site": "GitHub",
        }
        if desc:
            metadata["description"] = desc
        if topics or language:
            metadata["keywords"] = [k for k in [language, *topics] if k][:10]
        updated = meta_json.get("pushed_at") or meta_json.get("updated_at")
        if isinstance(updated, str):
            metadata["published"] = updated[:10]

        return normalize_capture(
            {
                "url": target.canonical_url,
                "title": f"{full_name}: {desc}" if desc else full_name,
                "text": text,
                "kind": "software",
                "metadata": metadata,
                "canonical_url": target.canonical_url,
                "captured_at": updated or datetime.now(timezone.utc).isoformat(),
                "dwell_seconds": 300,
                "source": "github",
            }
        )

    issue_json = api_get(f"repos/{target.owner}/{target.repo}/issues/{target.number}")
    if not issue_json:
        return None
    title = (issue_json.get("title") or "").strip()
    body = (issue_json.get("body") or "").strip()
    state = (issue_json.get("state") or "").strip()
    labels = [
        lbl["name"] for lbl in (issue_json.get("labels") or [])
        if isinstance(lbl, dict) and lbl.get("name")
    ]
    kind_label = "Pull Request" if target.kind == "pull" else "Issue"
    lines = [f"{kind_label} #{target.number} in {target.owner}/{target.repo}: {title}"]
    if state:
        lines.append(f"State: {state}")
    if labels:
        lines.append(f"Labels: {', '.join(labels)}")
    if body:
        lines.append(f"\n{body}")
    text = "\n".join(lines).strip()
    updated = issue_json.get("updated_at") or issue_json.get("created_at")

    return normalize_capture(
        {
            "url": target.canonical_url,
            "title": f"{title} · {kind_label} #{target.number} · {target.owner}/{target.repo}",
            "text": text,
            "kind": "discussion",
            "metadata": {
                "name": title,
                "creator": [target.owner],
                "site": "GitHub",
                "keywords": labels[:10],
                "description": body[:500] if body else title,
            },
            "canonical_url": target.canonical_url,
            "captured_at": updated or datetime.now(timezone.utc).isoformat(),
            "dwell_seconds": 180,
            "source": "github",
        }
    )


def import_github_targets(
    targets: Sequence[GitHubTarget],
    captures_dir: str | Path,
    *,
    api_get: Callable[[str], dict[str, Any] | None],
    dry_run: bool = False,
) -> GitHubImportResult:
    unique = list(dict.fromkeys(targets))
    if dry_run:
        return GitHubImportResult(targets_found=len(unique), imported=len(unique), failed=0)

    imported = 0
    failed = 0
    for target in unique:
        try:
            cap = fetch_github_target(target, api_get)
        except Exception:  # noqa: BLE001
            failed += 1
            continue
        if cap is None:
            failed += 1
            continue
        save_capture(cap, captures_dir)
        imported += 1
    return GitHubImportResult(targets_found=len(unique), imported=imported, failed=failed)
