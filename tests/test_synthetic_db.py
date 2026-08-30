import sqlite3

from tests.fixtures.synthetic_db import make_chromium_db, make_firefox_db, make_safari_db


def test_chromium_db_has_urls_and_visits(tmp_path):
    path = make_chromium_db(
        tmp_path / "History", [("https://example.com/a", "A", [13_350_000_000_000_000])]
    )
    with sqlite3.connect(path) as conn:
        assert conn.execute("SELECT COUNT(*) FROM urls").fetchone()[0] == 1
        assert conn.execute("SELECT COUNT(*) FROM visits").fetchone()[0] == 1


def test_firefox_db_has_places_and_visits(tmp_path):
    path = make_firefox_db(
        tmp_path / "places.sqlite",
        [("https://example.org/b", "B", [1_700_000_000_000_000, 1_700_000_600_000_000])],
    )
    with sqlite3.connect(path) as conn:
        assert conn.execute("SELECT COUNT(*) FROM moz_places").fetchone()[0] == 1
        assert conn.execute("SELECT COUNT(*) FROM moz_historyvisits").fetchone()[0] == 2


def test_safari_db_has_items_and_visits(tmp_path):
    path = make_safari_db(
        tmp_path / "History.db", [("https://test.invalid/c", "C", [700_000_000.0])]
    )
    with sqlite3.connect(path) as conn:
        assert conn.execute("SELECT COUNT(*) FROM history_items").fetchone()[0] == 1
        assert conn.execute("SELECT COUNT(*) FROM history_visits").fetchone()[0] == 1
