"""Universal local folder connector (.md, .txt, .rst, .org, .html, .docx, optional .pdf).

Covers Google Takeout Drive/Docs exports, Obsidian/Notion Markdown exports,
local project READMEs/docs, and personal notes in one generic connector.
Files are stored in data/captures/ under `https://local.library/<label>/<relpath>`
so they pass through the exact same `curate` review gate as web domains."""

from __future__ import annotations

import html
import re
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import quote

from personalised_agents.capture.store import CapturedPage, normalize_capture, save_capture

TEXT_EXTENSIONS = frozenset({".md", ".markdown", ".txt", ".rst", ".org"})
HTML_EXTENSIONS = frozenset({".html", ".htm"})
DOCX_EXTENSIONS = frozenset({".docx"})
PDF_EXTENSIONS = frozenset({".pdf"})
SUPPORTED_EXTENSIONS = TEXT_EXTENSIONS | HTML_EXTENSIONS | DOCX_EXTENSIONS | PDF_EXTENSIONS

IGNORED_DIRS = frozenset({
    ".git", ".hg", ".svn", ".obsidian", ".trash", ".venv", "venv",
    "node_modules", "__pycache__", ".pytest_cache", ".ruff_cache", "dist", "build",
})
MAX_FILE_BYTES = 5_000_000
_MD_HEADING_RE = re.compile(r"^\s*#\s+(.+)$", re.MULTILINE)
_SLUG_RE = re.compile(r"[^a-z0-9._-]+")
_TAG_RE = re.compile(r"<[^>]+>")


@dataclass(frozen=True)
class FolderImportResult:
    folder: str
    label: str
    scanned: int
    imported: int
    skipped_unsupported: int
    skipped_empty: int
    skipped_pdf_no_pypdf: int


def _slug(name: str) -> str:
    cleaned = _SLUG_RE.sub("-", name.lower().strip()).strip("-")
    return cleaned or "files"


def _read_docx(path: Path) -> str:
    """Extract paragraph text from a .docx archive using pure Python stdlib."""
    with zipfile.ZipFile(path, "r") as zf:
        if "word/document.xml" not in zf.namelist():
            return ""
        root = ET.fromstring(zf.read("word/document.xml"))
    paragraphs: list[str] = []
    for elem in root.iter():
        if elem.tag.endswith("}p"):
            runs = [
                t.text for t in elem.iter()
                if t.tag.endswith("}t") and t.text
            ]
            line = "".join(runs).strip()
            if line:
                paragraphs.append(line)
    return "\n\n".join(paragraphs)


def _read_html(path: Path) -> str:
    raw = path.read_text(encoding="utf-8", errors="replace")
    try:
        from trafilatura import extract
        extracted = extract(raw)
        if extracted and extracted.strip():
            return extracted.strip()
    except Exception:  # noqa: BLE001
        pass
    stripped = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", raw, flags=re.IGNORECASE | re.DOTALL)
    return " ".join(html.unescape(_TAG_RE.sub(" ", stripped)).split())


def _read_pdf(path: Path) -> tuple[str | None, bool]:
    """Return (text, missing_dependency). Uses pypdf when installed."""
    try:
        from pypdf import PdfReader  # type: ignore[import-not-found]
    except ImportError:
        return None, True
    try:
        reader = PdfReader(str(path))
        pages = [page.extract_text() or "" for page in reader.pages]
        return "\n\n".join(p.strip() for p in pages if p.strip()), False
    except Exception:  # noqa: BLE001
        return "", False


def _extract_title(text: str, rel_path: Path) -> str:
    if rel_path.suffix.lower() in (".md", ".markdown"):
        m = _MD_HEADING_RE.search(text[:2000])
        if m:
            return m.group(1).strip()[:200]
    return rel_path.stem.replace("_", " ").replace("-", " ").strip() or rel_path.name


def _iter_files(root: Path) -> list[Path]:
    if root.is_file():
        return [root]
    out: list[Path] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        rel_parts = path.relative_to(root).parts
        if any(part.startswith(".") or part in IGNORED_DIRS for part in rel_parts):
            continue
        out.append(path)
    return out


def parse_folder(
    path: str | Path,
    *,
    label: str | None = None,
    kind: str = "article",
    domain: str = "local.library",
) -> tuple[list[CapturedPage], FolderImportResult]:
    root = Path(path).expanduser().resolve()
    if not root.exists():
        raise FileNotFoundError(f"Path not found: {root}")

    resolved_label = _slug(label or (root.stem if root.is_file() else root.name))
    base_dir = root.parent if root.is_file() else root

    files = _iter_files(root)
    captures: list[CapturedPage] = []
    skipped_unsupported = 0
    skipped_empty = 0
    skipped_pdf = 0

    for file_path in files:
        ext = file_path.suffix.lower()
        if ext not in SUPPORTED_EXTENSIONS:
            skipped_unsupported += 1
            continue
        try:
            st = file_path.stat()
        except OSError:
            skipped_empty += 1
            continue
        if st.st_size <= 0 or st.st_size > MAX_FILE_BYTES:
            skipped_empty += 1
            continue

        text: str | None = None
        if ext in TEXT_EXTENSIONS:
            text = file_path.read_text(encoding="utf-8", errors="replace").strip()
        elif ext in HTML_EXTENSIONS:
            text = _read_html(file_path)
        elif ext in DOCX_EXTENSIONS:
            try:
                text = _read_docx(file_path)
            except (zipfile.BadZipFile, ET.ParseError, OSError):
                skipped_empty += 1
                continue
        elif ext in PDF_EXTENSIONS:
            text, missing_dep = _read_pdf(file_path)
            if missing_dep:
                skipped_pdf += 1
                continue

        if not text or len(text.strip()) < 50:
            skipped_empty += 1
            continue

        rel = file_path.relative_to(base_dir)
        url_path = "/".join(quote(part, safe="-_.~") for part in rel.parts)
        url = f"https://{domain}/{resolved_label}/{url_path}"
        title = _extract_title(text, rel)
        mtime = datetime.fromtimestamp(st.st_mtime, tz=timezone.utc)
        dwell = min(1800, max(120, len(text) // 20))
        metadata: dict[str, Any] = {
            "name": title,
            "site": f"Local library ({resolved_label})",
            "published": mtime.date().isoformat(),
            "keywords": [resolved_label, ext.lstrip(".")],
        }
        cap = normalize_capture(
            {
                "url": url,
                "title": title,
                "text": text,
                "kind": kind,
                "metadata": metadata,
                "canonical_url": url,
                "captured_at": mtime.isoformat(),
                "dwell_seconds": dwell,
                "source": f"folder:{resolved_label}",
            }
        )
        if cap is None:
            skipped_empty += 1
            continue
        captures.append(cap)

    return captures, FolderImportResult(
        folder=str(root),
        label=resolved_label,
        scanned=len(files),
        imported=len(captures),
        skipped_unsupported=skipped_unsupported,
        skipped_empty=skipped_empty,
        skipped_pdf_no_pypdf=skipped_pdf,
    )


def import_folder(
    path: str | Path,
    captures_dir: str | Path,
    *,
    label: str | None = None,
    kind: str = "article",
    domain: str = "local.library",
    dry_run: bool = False,
) -> FolderImportResult:
    captures, result = parse_folder(path, label=label, kind=kind, domain=domain)
    if not dry_run:
        for cap in captures:
            save_capture(cap, captures_dir)
    return result
