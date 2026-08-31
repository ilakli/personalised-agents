from datetime import datetime, timezone

from personalised_agents.enrich.filtering import (
    domain_of,
    filter_records,
    is_blocked_url,
)
from personalised_agents.extract.records import HistoryRecord


def record(url: str) -> HistoryRecord:
    return HistoryRecord(
        url=url,
        title="T",
        browser="chrome",
        visit_times=(datetime(2026, 1, 1, tzinfo=timezone.utc),),
        session_ids=("chrome-0001",),
        dwell_seconds=(60,),
    )


def test_domain_of_lowercases_and_strips_port():
    assert domain_of("https://Docs.Example.COM:8443/a") == "docs.example.com"


def test_domain_of_unparseable_is_empty():
    assert domain_of("not a url") == ""


def test_banking_and_health_hostnames_are_blocked():
    assert is_blocked_url("https://bank.example.com/statements")
    assert is_blocked_url("https://health.example.org/records")


def test_login_paths_are_blocked():
    assert is_blocked_url("https://docs.example.com/login")
    assert is_blocked_url("https://docs.example.com/account/signin")


def test_secret_query_params_are_blocked():
    assert is_blocked_url("https://docs.example.com/page?access_token=abc")
    assert is_blocked_url("https://docs.example.com/page?session_id=abc")


def test_plain_pages_are_not_blocked():
    assert not is_blocked_url("https://docs.example.com/guide/streaming?page=2")


def test_non_http_schemes_are_blocked():
    assert is_blocked_url("file:///etc/hosts")
    assert is_blocked_url("chrome://settings")


def test_extra_keywords_extend_the_blocklist():
    url = "https://casino.example.com/"
    assert not is_blocked_url(url)
    assert is_blocked_url(url, extra_keywords=("casino",))


def test_filter_records_partitions():
    kept, dropped = filter_records(
        [record("https://docs.example.com/a"), record("https://bank.example.com/b")]
    )
    assert [r.url for r in kept] == ["https://docs.example.com/a"]
    assert [r.url for r in dropped] == ["https://bank.example.com/b"]


def test_extra_keywords_mixed_case_on_path():
    url = "https://docs.example.com/casino"
    assert not is_blocked_url(url)
    assert is_blocked_url(url, extra_keywords=("Casino",))


def test_access_token_in_fragment_is_blocked():
    assert is_blocked_url("https://app.example.com/callback#access_token=abc")


def test_benign_fragment_is_not_blocked():
    assert not is_blocked_url("https://docs.example.com/page#section-2")


def test_secret_param_substring_matches_are_blocked():
    assert is_blocked_url("https://docs.example.com/page?csrf_token=abc")
    assert is_blocked_url("https://docs.example.com/page?oauth_token=abc")
    assert is_blocked_url("https://docs.example.com/page?x-api-key=abc")


def test_plain_paging_param_is_not_blocked():
    assert not is_blocked_url("https://docs.example.com/page?page=2")


def test_secret_param_substring_in_spa_hash_route_is_blocked():
    assert is_blocked_url("https://app.example.com/#/x?token=y")


def test_urls_with_embedded_credentials_are_blocked():
    assert is_blocked_url("https://user:pw@host.example.com/p")


def test_normal_url_without_credentials_is_not_blocked():
    assert not is_blocked_url("https://docs.example.com/page")
