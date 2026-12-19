"""Search-engine URL recognition and query extraction.

Search results pages (Google, Bing, DuckDuckGo, Brave, Kagi, Perplexity, etc.)
are blocked or noisy when fetched over HTTP, yet their query string is strong
intent signal. Keeping them in trails (with the extracted query) while skipping
them during page fetching frees up top_pages slots for real content pages."""

from __future__ import annotations

from urllib.parse import parse_qs, urlsplit

# (host matcher, allowed paths or None for any, query parameter name)
_SEARCH_SPECS: tuple[tuple[str, tuple[str, ...], str], ...] = (
    ("bing.com", ("/search",), "q"),
    ("duckduckgo.com", ("/", "/search"), "q"),
    ("search.brave.com", ("/search",), "q"),
    ("kagi.com", ("/search",), "q"),
    ("ecosia.org", ("/search",), "q"),
    ("search.yahoo.com", ("/search",), "p"),
    ("perplexity.ai", ("/search",), "q"),
)


def _is_google_host(host: str) -> bool:
    if host == "google.com" or host.endswith(".google.com"):
        # Only main google search hosts, not docs.google.com / analytics.google.com
        prefix = host.removesuffix("google.com").rstrip(".")
        return prefix in ("", "www")
    # Country TLDs like www.google.co.uk, google.de, www.google.fr
    parts = host.split(".")
    if len(parts) >= 2 and parts[0] in ("google", "www"):
        core = parts[1] if parts[0] == "www" else parts[0]
        return core == "google"
    return False


def _host_matches(host: str, target: str) -> bool:
    return host == target or host == f"www.{target}"


def parse_search_query(url: str) -> str | None:
    """Return the cleaned search query if `url` is a search results URL, else None."""
    try:
        parts = urlsplit(url)
    except ValueError:
        return None
    if parts.scheme not in ("http", "https"):
        return None
    host = (parts.hostname or "").lower()
    path = (parts.path or "/").rstrip("/") or "/"
    params = parse_qs(parts.query)

    if _is_google_host(host):
        if path in ("/search", "/"):
            q = (params.get("q") or [""])[0].strip()
            if q:
                return " ".join(q.split())
        return None

    for target_host, paths, param in _SEARCH_SPECS:
        if _host_matches(host, target_host) and path in paths:
            q = (params.get(param) or [""])[0].strip()
            if q:
                return " ".join(q.split())
    return None


def is_search_url(url: str) -> bool:
    """True when `url` is a search results page (with or without a non-empty query)."""
    if parse_search_query(url) is not None:
        return True
    try:
        parts = urlsplit(url)
    except ValueError:
        return False
    host = (parts.hostname or "").lower()
    path = (parts.path or "/").rstrip("/") or "/"
    if _is_google_host(host) and path == "/search":
        return True
    for target_host, paths, _ in _SEARCH_SPECS:
        if _host_matches(host, target_host) and path == "/search":
            return True
    return False
