"""The privacy filter. Runs FIRST, always, in both enrich phases.

Keyword-based on purpose: it errs toward over-blocking (an author site
matching "auth" is an acceptable false positive; a bank statement leaking to
an API is not). Users extend — never shrink — the list via config
enrich.blocklist_extra.
"""

from __future__ import annotations

from typing import Sequence
from urllib.parse import parse_qs, urlsplit

from personalised_agents.extract.records import HistoryRecord

DEFAULT_HOST_KEYWORDS: tuple[str, ...] = (
    "bank", "pay", "finance", "invest", "insur",
    "health", "medic", "pharma", "clinic", "patient",
    "mail", "login", "signin", "auth", "account", "secure",
    "porn", "xxx", "adult", "dating",
)

DEFAULT_PATH_KEYWORDS: tuple[str, ...] = (
    "login", "signin", "signup", "logout", "password", "reset",
    "oauth", "auth/", "account", "checkout", "billing",
)

SECRET_QUERY_PARAMS: tuple[str, ...] = (
    "token", "access_token", "id_token", "refresh_token", "session",
    "sessionid", "session_id", "key", "apikey", "api_key",
    "password", "auth", "code", "secret", "signature", "sig",
)


def domain_of(url: str) -> str:
    try:
        host = urlsplit(url).hostname
    except ValueError:
        return ""
    return (host or "").lower()


def is_blocked_url(url: str, extra_keywords: tuple[str, ...] = ()) -> bool:
    try:
        parts = urlsplit(url)
    except ValueError:
        return True
    if parts.scheme not in ("http", "https"):
        return True
    host = (parts.hostname or "").lower()
    if not host:
        return True
    path = parts.path.lower()
    keywords = DEFAULT_HOST_KEYWORDS + tuple(k.lower() for k in extra_keywords)
    if any(keyword in host for keyword in keywords):
        return True
    if any(keyword in path for keyword in DEFAULT_PATH_KEYWORDS + tuple(extra_keywords)):
        return True
    params = {name.lower() for name in parse_qs(parts.query)}
    return any(secret in params for secret in SECRET_QUERY_PARAMS)


def filter_records(
    records: Sequence[HistoryRecord], extra_keywords: tuple[str, ...] = ()
) -> tuple[list[HistoryRecord], list[HistoryRecord]]:
    kept: list[HistoryRecord] = []
    dropped: list[HistoryRecord] = []
    for record in records:
        (dropped if is_blocked_url(record.url, extra_keywords) else kept).append(record)
    return kept, dropped
