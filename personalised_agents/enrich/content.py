"""Read one downloaded page: what it calls itself, what kind of item it is,
its structured metadata and its readable text — and check that it is the page
the person saw.

Generic on purpose: nothing here knows a site. Structured data (schema.org
JSON-LD and microdata, OpenGraph, meta tags) is what search engines and link
previews read, so sites serve it in the raw HTML even when JavaScript builds
the body. The check anchors on the title the browser recorded, the one thing
known to be what the person saw."""

from __future__ import annotations

import html
import json
import re
from dataclasses import dataclass
from html.parser import HTMLParser
from typing import Any, Sequence
from urllib.parse import urljoin, urlsplit, urlunsplit

MIN_TEXT = 200  # shorter extracted text is a fragment ("Loading…"), not content
WALL_TEXT = 2000  # a page this long is content; walls are short
LIST_LIMIT = 10
DESCRIPTION_LIMIT = 1000

# What a page says when something stands in front of the item: a consent
# notice, a bot check, a sign-in prompt or a paywall.
WALL = re.compile(
    r"before you continue|enable javascript|javascript is (?:disabled|required|not enabled)"
    r"|are you a (?:robot|human)|verify (?:that )?you are (?:a )?human|captcha"
    r"|access denied|just a moment|checking your browser|attention required"
    r"|(?:sign|log) in to (?:continue|view|see|read)|subscribe to (?:continue|keep reading|read)"
    r"|already a subscriber|subscribers only|create a free account",
    re.IGNORECASE,
)

# schema.org types and og:types, lowercased, to the kinds a summary leads with.
KINDS = {
    "book": "book", "books.book": "book",
    "videoobject": "video", "video.other": "video",
    "movie": "movie", "video.movie": "movie",
    "tvseries": "tv", "tvepisode": "tv", "video.episode": "tv", "video.tv_show": "tv",
    "musicrecording": "music", "musicalbum": "music", "musicplaylist": "music",
    "music.song": "music", "music.album": "music", "music.playlist": "music",
    "podcastepisode": "podcast", "podcastseries": "podcast",
    "product": "product", "recipe": "recipe",
    "softwaresourcecode": "software", "softwareapplication": "software",
    "course": "course", "event": "event",
    "article": "article", "newsarticle": "article", "blogposting": "article",
    "techarticle": "article", "scholarlyarticle": "article", "report": "article",
    "qapage": "discussion", "question": "discussion", "discussionforumposting": "discussion",
    "profilepage": "profile", "person": "profile", "profile": "profile",
}

# JSON-LD items that describe the site or the page chrome, not the item.
CHROME_TYPES = {
    "website", "webpage", "breadcrumblist", "organization", "searchaction",
    "imageobject", "sitenavigationelement", "wpheader", "wpfooter", "listitem",
}

# Metadata that says something beyond the item's name.
DESCRIPTIVE = ("description", "creator", "genre", "keywords")

VOID_TAGS = {
    "area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta",
    "source", "track", "wbr",
}


@dataclass(frozen=True)
class PageContent:
    titles: tuple[str, ...]
    kind: str
    metadata: dict[str, Any]
    text: str | None
    canonical_url: str | None
    wall: str | None = None  # the wall phrase of a short page; its text is then dropped

    @property
    def readable(self) -> bool:
        """Something to summarise beyond the title."""
        return bool(self.text) or any(self.metadata.get(key) for key in DESCRIPTIVE)


def parse_page(page_html: str, url: str) -> PageContent:
    from trafilatura import extract

    found = _Collector()
    found.feed(page_html)
    found.close()

    entity = _main_entity(found.jsonld)
    metadata: dict[str, Any] = {}
    for source in (_from_jsonld(entity or {}), _from_microdata(found.microdata), _from_meta(found.meta)):
        for key, value in source.items():
            if value and key not in metadata:
                metadata[key] = value
    if "description" in metadata:
        metadata["description"] = metadata["description"][:DESCRIPTION_LIMIT]

    types = (_types(entity) if entity else []) + found.itemtypes + found.meta.get("og:type", [])
    titles = (found.title, *found.meta.get("og:title", [])[:1], metadata.get("name"))
    titles = tuple(dict.fromkeys(t for t in titles if t))
    text = extract(page_html, url=url)
    text = text if text and len(text) >= MIN_TEXT else None
    # A short page that reads like a wall: its text is the wall, not the item.
    # The structured data still describes the item (a paywalled article keeps
    # its headline, author and description).
    wall = None
    if not (text and len(text) >= WALL_TEXT):
        found_wall = WALL.search(" ".join((*titles, text or "")))
        wall = found_wall.group(0).lower() if found_wall else None
    return PageContent(
        titles=titles,
        kind=next((KINDS[k] for k in map(_type_key, types) if k in KINDS), "page"),
        metadata=metadata,
        text=None if wall else text,
        canonical_url=_absolute(found.canonical or _first(found.meta, "og:url"), url),
        wall=wall,
    )


def check_page(content: PageContent, history_title: str, url: str) -> str | None:
    """Why this page cannot stand for the one the person saw at url, or None
    when it can."""
    if content.text and len(content.text) >= WALL_TEXT:
        return None  # sites title pages differently from the tab; walls are short
    if not titles_agree(history_title, content.titles, site=urlsplit(url).hostname or ""):
        return f"different page: {content.titles[0] if content.titles else 'untitled'}"
    if not content.readable:
        return f"blocked: {content.wall}" if content.wall else "no content: nothing readable beyond the title"
    return None


def titles_agree(history_title: str, page_titles: Sequence[str], *, site: str = "") -> bool:
    """At least half the words of the browser's title appear in the page's,
    not counting the site's own name ("Feed | LinkedIn" must not match the
    site's sign-in page just because both say LinkedIn)."""
    wanted = _words(history_title) - _words(site)
    if not wanted:
        return True
    found = set().union(*map(_words, page_titles))
    return 2 * len(wanted & found) >= len(wanted)


def _words(text: str) -> set[str]:
    return set(re.findall(r"\w+", text.casefold()))


class _Collector(HTMLParser):
    """Collects <title>, meta tags, the canonical link, JSON-LD blocks and
    microdata properties, keyed by their path through nested items
    ("author.name")."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.title = ""
        self.meta: dict[str, list[str]] = {}
        self.canonical: str | None = None
        self.jsonld: list[Any] = []
        self.microdata: dict[str, list[str]] = {}
        self.itemtypes: list[str] = []
        self._scopes: list[list] = []  # [tag, open count of that tag, property path]
        self._capture: str | None = None  # "title" or "script" while reading one
        self._buffer: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        a = {name: value or "" for name, value in attrs}
        self._microdata(tag, a)
        if tag == "meta":
            key = (a.get("property") or a.get("name") or "").strip().lower()
            if key and a.get("content"):
                self.meta.setdefault(key, []).append(a["content"])
        elif tag == "link" and "canonical" in a.get("rel", "").lower().split():
            self.canonical = self.canonical or a.get("href") or None
        elif tag == "title" and not self.title:
            self._capture = "title"
        elif tag == "script" and a.get("type", "").strip().lower() == "application/ld+json":
            self._capture = "script"

    def _microdata(self, tag: str, a: dict[str, str]) -> None:
        prop = a.get("itemprop", "").split()[:1]
        path = ".".join(filter(None, (self._scopes[-1][2] if self._scopes else "", *prop))).lower()
        if "itemscope" in a:
            if not prop and a.get("itemtype"):
                self.itemtypes.append(a["itemtype"])
            if tag not in VOID_TAGS:
                self._scopes.append([tag, 1, path])
            return
        if self._scopes and self._scopes[-1][0] == tag and tag not in VOID_TAGS:
            self._scopes[-1][1] += 1
        value = a.get("content") or a.get("href")
        if prop and value:
            self.microdata.setdefault(path, []).append(value)

    def handle_data(self, data: str) -> None:
        if self._capture:
            self._buffer.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag == self._capture:
            text, self._buffer, self._capture = "".join(self._buffer), [], None
            if tag == "title":
                self.title = " ".join(text.split())
            else:
                try:
                    self.jsonld.append(json.loads(text, strict=False))
                except ValueError:
                    pass  # broken JSON-LD is common; the other sources still count
        if self._scopes and self._scopes[-1][0] == tag:
            self._scopes[-1][1] -= 1
            if not self._scopes[-1][1]:
                self._scopes.pop()


def _main_entity(blocks: list[Any]) -> dict | None:
    """The first JSON-LD item that is not site chrome; a page's mainEntity
    stands in for the page."""
    items: list[dict] = []

    def walk(node: Any) -> None:
        if isinstance(node, list):
            for child in node:
                walk(child)
        elif isinstance(node, dict):
            if "@graph" in node:
                walk(node["@graph"])
            else:
                items.append(node)

    walk(blocks)
    for item in items:
        entity = item["mainEntity"] if isinstance(item.get("mainEntity"), dict) else item
        keys = {_type_key(t) for t in _types(entity)}
        if keys and not keys & CHROME_TYPES:
            return entity
    return None


def _types(entity: dict) -> list[str]:
    value = entity.get("@type", [])
    return [t for t in (value if isinstance(value, list) else [value]) if isinstance(t, str)]


def _type_key(type_name: str) -> str:
    """'http://schema.org/Book' and 'schema:Book' -> 'book'; og:types as they are."""
    return type_name.rsplit("/", 1)[-1].rsplit(":", 1)[-1].lower()


def _from_jsonld(entity: dict) -> dict[str, Any]:
    roles = ("author", "creator", "director", "byArtist", "composer")
    people = next((entity[role] for role in roles if entity.get(role)), [])
    return {
        "name": _text(entity.get("name") or entity.get("headline")),
        "creator": _unique(p.get("name") if isinstance(p, dict) else p for p in _as_list(people)),
        "description": _text(entity.get("description")),
        "genre": _split(entity.get("genre")),
        "keywords": _split(entity.get("keywords")),
        "published": _text(entity.get("datePublished") or entity.get("uploadDate")),
        "duration": _text(entity.get("duration")),
    }


def _from_microdata(props: dict[str, list[str]]) -> dict[str, Any]:
    def get(*paths: str) -> list[str]:
        return next((props[p] for p in paths if props.get(p)), [])

    return {
        "name": _text(get("name")),
        "creator": _unique(get("author.name", "creator.name", "byartist.name", "director.name")),
        "description": _text(get("description")),
        "genre": _unique(get("genre")),
        "keywords": _split(get("keywords")),
        "published": _text(get("datepublished", "uploaddate")),
        "duration": _text(get("duration")),
    }


def _from_meta(meta: dict[str, list[str]]) -> dict[str, Any]:
    authors = meta.get("author", []) + meta.get("article:author", []) + meta.get("book:author", [])
    tags = meta.get("video:tag", []) + meta.get("article:tag", []) + meta.get("book:tag", [])
    return {
        "name": _text(_first(meta, "og:title", "twitter:title")),
        "creator": _unique(a for a in authors if not a.startswith("http")),
        "description": _text(_first(meta, "og:description", "description", "twitter:description")),
        "keywords": _unique(tags) or _split(meta.get("keywords")),
        "published": _text(_first(meta, "article:published_time")),
        "site": _text(_first(meta, "og:site_name")),
    }


def _first(values: dict[str, list[str]], *keys: str) -> str | None:
    return next((values[k][0] for k in keys if values.get(k)), None)


def _as_list(value: Any) -> list:
    return value if isinstance(value, list) else [value]


def _text(value: Any) -> str | None:
    if isinstance(value, list):
        value = value[0] if value else None
    if isinstance(value, dict):
        value = value.get("name")
    if not isinstance(value, (str, int, float)) or isinstance(value, bool):
        return None
    return " ".join(html.unescape(str(value)).split()) or None


def _unique(values: Any) -> list[str]:
    out: list[str] = []
    for value in values:
        text = _text(value)
        if text and text not in out:
            out.append(text)
    return out[:LIST_LIMIT]


def _split(value: Any) -> list[str]:
    """Comma-separated strings ('a, b') or lists of them."""
    return _unique(part for item in _as_list(value) if item for part in (
        item.split(",") if isinstance(item, str) else [item]
    ))


def _absolute(href: str | None, base: str) -> str | None:
    if not href:
        return None
    parts = urlsplit(urljoin(base, href.strip()))
    if parts.scheme not in ("http", "https") or not parts.netloc:
        return None
    return urlunsplit(parts._replace(fragment=""))
