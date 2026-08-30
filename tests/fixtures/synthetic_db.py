"""Builders for synthetic browser history databases.

These mirror only the columns the readers query. Every URL here is synthetic —
example.com, example.org, test.invalid. Never commit a real domain.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Sequence


def make_chromium_db(
    path: Path, rows: Sequence[tuple[str, str, list[int]]]
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.executescript(
        """
        CREATE TABLE urls (
            id INTEGER PRIMARY KEY,
            url LONGVARCHAR,
            title LONGVARCHAR,
            visit_count INTEGER DEFAULT 0,
            last_visit_time INTEGER
        );
        CREATE TABLE visits (
            id INTEGER PRIMARY KEY,
            url INTEGER,
            visit_time INTEGER,
            visit_duration INTEGER DEFAULT 0
        );
        """
    )
    for url_id, (url, title, times) in enumerate(rows, start=1):
        conn.execute(
            "INSERT INTO urls (id, url, title, visit_count, last_visit_time)"
            " VALUES (?, ?, ?, ?, ?)",
            (url_id, url, title, len(times), max(times) if times else 0),
        )
        for visit_time in times:
            conn.execute(
                "INSERT INTO visits (url, visit_time) VALUES (?, ?)",
                (url_id, visit_time),
            )
    conn.commit()
    conn.close()
    return path


def make_firefox_db(
    path: Path, rows: Sequence[tuple[str, str, list[int]]]
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.executescript(
        """
        CREATE TABLE moz_places (
            id INTEGER PRIMARY KEY,
            url LONGVARCHAR,
            title LONGVARCHAR,
            visit_count INTEGER DEFAULT 0
        );
        CREATE TABLE moz_historyvisits (
            id INTEGER PRIMARY KEY,
            place_id INTEGER,
            visit_date INTEGER
        );
        """
    )
    for place_id, (url, title, times) in enumerate(rows, start=1):
        conn.execute(
            "INSERT INTO moz_places (id, url, title, visit_count) VALUES (?, ?, ?, ?)",
            (place_id, url, title, len(times)),
        )
        for visit_date in times:
            conn.execute(
                "INSERT INTO moz_historyvisits (place_id, visit_date) VALUES (?, ?)",
                (place_id, visit_date),
            )
    conn.commit()
    conn.close()
    return path


def make_safari_db(
    path: Path, rows: Sequence[tuple[str, str, list[float]]]
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.executescript(
        """
        CREATE TABLE history_items (
            id INTEGER PRIMARY KEY,
            url TEXT,
            visit_count INTEGER DEFAULT 0
        );
        CREATE TABLE history_visits (
            id INTEGER PRIMARY KEY,
            history_item INTEGER,
            visit_time REAL,
            title TEXT
        );
        """
    )
    for item_id, (url, title, times) in enumerate(rows, start=1):
        conn.execute(
            "INSERT INTO history_items (id, url, visit_count) VALUES (?, ?, ?)",
            (item_id, url, len(times)),
        )
        for visit_time in times:
            conn.execute(
                "INSERT INTO history_visits (history_item, visit_time, title)"
                " VALUES (?, ?, ?)",
                (item_id, visit_time, title),
            )
    conn.commit()
    conn.close()
    return path
