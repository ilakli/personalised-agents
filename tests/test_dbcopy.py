import sqlite3

import pytest

from personalised_agents.extract.dbcopy import copied_database
from tests.fixtures.synthetic_db import make_chromium_db


def test_yields_a_readable_copy_at_a_different_path(tmp_path):
    source = make_chromium_db(tmp_path / "History", [("https://example.com/a", "A", [1])])
    with copied_database(source) as copy:
        assert copy != source
        assert copy.exists()
        with sqlite3.connect(copy) as conn:
            assert conn.execute("SELECT COUNT(*) FROM urls").fetchone()[0] == 1


def test_copy_is_removed_on_exit(tmp_path):
    source = make_chromium_db(tmp_path / "History", [("https://example.com/a", "A", [1])])
    with copied_database(source) as copy:
        held = copy
    assert not held.exists()


def test_source_is_left_untouched(tmp_path):
    source = make_chromium_db(tmp_path / "History", [("https://example.com/a", "A", [1])])
    before = source.read_bytes()
    with copied_database(source):
        pass
    assert source.read_bytes() == before


def test_sidecar_files_are_copied(tmp_path):
    source = make_chromium_db(tmp_path / "History", [("https://example.com/a", "A", [1])])
    (tmp_path / "History-wal").write_bytes(b"wal")
    with copied_database(source) as copy:
        assert (copy.parent / "History-wal").read_bytes() == b"wal"


def test_missing_source_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        with copied_database(tmp_path / "absent"):
            pass
