"""Browsers each store visit times in their own epoch. Normalize to aware UTC."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

CHROMIUM_EPOCH = datetime(1601, 1, 1, tzinfo=timezone.utc)
SAFARI_EPOCH = datetime(2001, 1, 1, tzinfo=timezone.utc)


def chromium_to_datetime(value: int) -> datetime:
    """Chromium stores microseconds since 1601-01-01 UTC."""
    return CHROMIUM_EPOCH + timedelta(microseconds=value)


def firefox_to_datetime(value: int) -> datetime:
    """Firefox stores microseconds since the Unix epoch."""
    return datetime.fromtimestamp(value / 1_000_000, tz=timezone.utc)


def safari_to_datetime(value: float) -> datetime:
    """Safari stores seconds since 2001-01-01 UTC (the Core Data epoch)."""
    return SAFARI_EPOCH + timedelta(seconds=value)
