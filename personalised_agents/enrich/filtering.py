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

LOCAL_HOSTS: frozenset[str] = frozenset({"localhost", "127.0.0.1", "0.0.0.0", "::1"})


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
    if parts.username is not None or parts.password is not None:
        return True
    if parts.scheme not in ("http", "https"):
        return True
    host = (parts.hostname or "").lower()
    if not host or host in LOCAL_HOSTS or host.endswith(".localhost"):
        return True
    path = parts.path.lower()
    extra_keywords_lower = tuple(k.lower() for k in extra_keywords)
    keywords = DEFAULT_HOST_KEYWORDS + extra_keywords_lower
    if any(keyword in host for keyword in keywords):
        return True
    if any(keyword in path for keyword in DEFAULT_PATH_KEYWORDS + extra_keywords_lower):
        return True
    params = {name.lower() for name in parse_qs(parts.query)}
    fragment_params = {name.lower() for name in parse_qs(parts.fragment)}
    return any(
        secret in name
        for name in params | fragment_params
        for secret in SECRET_QUERY_PARAMS
    )


def filter_records(
    records: Sequence[HistoryRecord], extra_keywords: tuple[str, ...] = ()
) -> tuple[list[HistoryRecord], list[HistoryRecord]]:
    kept: list[HistoryRecord] = []
    dropped: list[HistoryRecord] = []
    for record in records:
        (dropped if is_blocked_url(record.url, extra_keywords) else kept).append(record)
    return kept, dropped
