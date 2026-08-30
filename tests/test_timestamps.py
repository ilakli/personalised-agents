from datetime import datetime, timezone

from personalised_agents.extract.timestamps import (
    chromium_to_datetime,
    firefox_to_datetime,
    safari_to_datetime,
)


def test_chromium_epoch_is_1601():
    assert chromium_to_datetime(0) == datetime(1601, 1, 1, tzinfo=timezone.utc)


def test_chromium_converts_microseconds():
    # 13,350,000,000,000,000 us after 1601-01-01 (verified by hand).
    result = chromium_to_datetime(13_350_000_000_000_000)
    assert result == datetime(2024, 1, 17, 21, 20, tzinfo=timezone.utc)


def test_firefox_epoch_is_unix():
    assert firefox_to_datetime(0) == datetime(1970, 1, 1, tzinfo=timezone.utc)


def test_firefox_converts_microseconds():
    result = firefox_to_datetime(1_700_000_000_000_000)
    assert result == datetime(2023, 11, 14, 22, 13, 20, tzinfo=timezone.utc)


def test_safari_epoch_is_2001():
    assert safari_to_datetime(0) == datetime(2001, 1, 1, tzinfo=timezone.utc)


def test_safari_converts_seconds():
    result = safari_to_datetime(700_000_000)
    assert result == datetime(2023, 3, 8, 20, 26, 40, tzinfo=timezone.utc)


def test_all_conversions_are_timezone_aware():
    for value in (chromium_to_datetime(0), firefox_to_datetime(0), safari_to_datetime(0)):
        assert value.tzinfo is not None
