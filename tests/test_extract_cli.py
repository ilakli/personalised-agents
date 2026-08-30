import json
import os

import pytest

import personalised_agents.extract.cli as extract_cli
from personalised_agents.cli import main
from personalised_agents.extract.records import read_jsonl
from tests.fixtures.synthetic_db import make_chromium_db


def fake_home_with_chrome(tmp_path):
    home = tmp_path / "home"
    db = home / "Library/Application Support/Google/Chrome/Default/History"
    make_chromium_db(
        db,
        [
            ("https://example.com/a", "A", [13_350_000_000_000_000, 13_350_000_600_000_000]),
            ("https://example.org/b", "B", [13_350_000_300_000_000]),
        ],
    )
    return home


def test_writes_history_jsonl(tmp_path, capsys):
    home = fake_home_with_chrome(tmp_path)
    output = tmp_path / "data" / "history.jsonl"
    code = main(["extract", "--home", str(home), "--output", str(output)])
    assert code == 0
    records = read_jsonl(output)
    assert {r.url for r in records} == {"https://example.com/a", "https://example.org/b"}


def test_prints_a_summary(tmp_path, capsys):
    home = fake_home_with_chrome(tmp_path)
    main(["extract", "--home", str(home), "--output", str(tmp_path / "history.jsonl")])
    out = capsys.readouterr().out
    assert "chrome" in out
    assert "visits" in out


def test_no_browsers_found_is_an_error(tmp_path, capsys):
    code = main(["extract", "--home", str(tmp_path / "empty"), "--output", str(tmp_path / "h.jsonl")])
    assert code == 1
    assert "no browser history" in capsys.readouterr().err.lower()


def test_takeout_is_merged(tmp_path):
    home = fake_home_with_chrome(tmp_path)
    takeout = tmp_path / "BrowserHistory.json"
    takeout.write_text(
        json.dumps(
            {
                "Browser History": [
                    {"title": "C", "url": "https://test.invalid/c", "time_usec": 1_700_000_000_000_000}
                ]
            }
        )
    )
    output = tmp_path / "history.jsonl"
    main(["extract", "--home", str(home), "--takeout", str(takeout), "--output", str(output)])
    records = read_jsonl(output)
    assert "takeout" in {r.browser for r in records}


def test_browser_flag_filters(tmp_path):
    home = fake_home_with_chrome(tmp_path)
    output = tmp_path / "history.jsonl"
    code = main(
        ["extract", "--home", str(home), "--browser", "firefox", "--output", str(output)]
    )
    assert code == 1


@pytest.mark.skipif(os.geteuid() == 0, reason="chmod 000 does not block root")
def test_unreadable_profile_warns_and_continues(tmp_path, capsys):
    home = fake_home_with_chrome(tmp_path)
    # a second, unreadable chromium profile (brave)
    bad = home / "Library/Application Support/BraveSoftware/Brave-Browser/Default/History"
    bad.parent.mkdir(parents=True, exist_ok=True)
    bad.write_bytes(b"")
    bad.chmod(0o000)
    try:
        output = tmp_path / "history.jsonl"
        code = main(["extract", "--home", str(home), "--output", str(output)])
    finally:
        bad.chmod(0o644)
    assert code == 0
    err = capsys.readouterr().err
    assert "Full Disk Access" in err
    assert str(bad) in err
    records = read_jsonl(output)
    assert {r.url for r in records} == {"https://example.com/a", "https://example.org/b"}


def test_corrupt_database_warns_and_continues(tmp_path, capsys):
    home = fake_home_with_chrome(tmp_path)
    bad = home / "Library/Application Support/BraveSoftware/Brave-Browser/Default/History"
    bad.parent.mkdir(parents=True, exist_ok=True)
    bad.write_bytes(b"not a sqlite database")
    output = tmp_path / "history.jsonl"
    code = main(["extract", "--home", str(home), "--output", str(output)])
    assert code == 0
    err = capsys.readouterr().err
    assert "skipp" in err.lower()  # "skipped"/"skipping"
    assert str(bad) in err


def test_all_profiles_failing_is_an_error(tmp_path, capsys):
    home = tmp_path / "home"
    bad = home / "Library/Application Support/Google/Chrome/Default/History"
    bad.parent.mkdir(parents=True, exist_ok=True)
    bad.write_bytes(b"not a sqlite database")
    code = main(["extract", "--home", str(home), "--output", str(tmp_path / "h.jsonl")])
    assert code == 1


def test_takeout_visit_overlapping_local_history_is_deduplicated(tmp_path):
    # Chrome fixture visit at 2024-01-17 21:20:00 UTC (visit_time 13_350_000_000_000_000,
    # see test_chromium.test_timestamps_are_converted).
    home = fake_home_with_chrome(tmp_path)
    takeout = tmp_path / "BrowserHistory.json"
    takeout.write_text(
        json.dumps(
            {
                "Browser History": [
                    # Same URL, same wall-clock second as the chrome visit above,
                    # but with different sub-second precision (500ms later) --
                    # this must be dropped as a duplicate of the chrome visit.
                    {
                        "title": "A",
                        "url": "https://example.com/a",
                        "time_usec": 1_705_526_400_500_000,
                    },
                    # A takeout-only visit, well before Chrome's local retention
                    # window, must survive labeled "takeout".
                    {
                        "title": "Old",
                        "url": "https://old.invalid/x",
                        "time_usec": 1_600_000_000_000_000,
                    },
                ]
            }
        )
    )
    output = tmp_path / "history.jsonl"
    code = main(
        ["extract", "--home", str(home), "--takeout", str(takeout), "--output", str(output)]
    )
    assert code == 0
    records = read_jsonl(output)

    a_records = [r for r in records if r.url == "https://example.com/a"]
    assert {r.browser for r in a_records} == {"chrome"}
    a_visit_count = sum(r.visit_count for r in a_records)
    # Only the two original chrome visits for /a; the overlapping takeout entry
    # was dropped rather than added as a third.
    assert a_visit_count == 2

    old_records = [r for r in records if r.url == "https://old.invalid/x"]
    assert len(old_records) == 1
    assert old_records[0].browser == "takeout"


def test_multiple_chromium_profiles_get_distinct_labels_and_sessions(tmp_path):
    home = tmp_path / "home"
    make_chromium_db(
        home / "Library/Application Support/Google/Chrome/Default/History",
        [("https://example.com/a", "A", [13_350_000_000_000_000])],
    )
    make_chromium_db(
        home / "Library/Application Support/Google/Chrome/Profile 1/History",
        [("https://example.com/a", "A", [13_350_000_000_000_000])],
    )
    output = tmp_path / "history.jsonl"
    code = main(["extract", "--home", str(home), "--output", str(output)])
    assert code == 0
    records = read_jsonl(output)
    browsers = {r.browser for r in records}
    assert browsers == {"chrome", "chrome[profile-1]"}

    session_ids = {sid for r in records for sid in r.session_ids}
    default_sessions = {
        sid for r in records if r.browser == "chrome" for sid in r.session_ids
    }
    profile1_sessions = {
        sid
        for r in records
        if r.browser == "chrome[profile-1]"
        for sid in r.session_ids
    }
    assert default_sessions.isdisjoint(profile1_sessions)
    assert session_ids == default_sessions | profile1_sessions


def test_bad_takeout_path_warns_and_continues_with_local_data(tmp_path, capsys):
    home = fake_home_with_chrome(tmp_path)
    missing_takeout = tmp_path / "does-not-exist.json"
    output = tmp_path / "history.jsonl"
    code = main(
        [
            "extract",
            "--home",
            str(home),
            "--takeout",
            str(missing_takeout),
            "--output",
            str(output),
        ]
    )
    assert code == 0
    err = capsys.readouterr().err
    assert str(missing_takeout) in err
    records = read_jsonl(output)
    assert {r.url for r in records} == {"https://example.com/a", "https://example.org/b"}


def test_bad_takeout_path_with_no_profiles_is_an_error(tmp_path, capsys):
    missing_takeout = tmp_path / "does-not-exist.json"
    code = main(
        [
            "extract",
            "--home",
            str(tmp_path / "empty"),
            "--takeout",
            str(missing_takeout),
            "--output",
            str(tmp_path / "h.jsonl"),
        ]
    )
    assert code == 1
    err = capsys.readouterr().err
    assert str(missing_takeout) in err


def test_no_browsers_found_auto_message_omits_browser_list(tmp_path, capsys):
    code = main(["extract", "--home", str(tmp_path / "empty"), "--output", str(tmp_path / "h.jsonl")])
    assert code == 1
    err = capsys.readouterr().err.lower()
    assert "no browser history" in err
    assert "for:" not in err


def test_no_browsers_found_explicit_selection_names_browsers(tmp_path, capsys):
    code = main(
        [
            "extract",
            "--home",
            str(tmp_path / "empty"),
            "--browser",
            "firefox",
            "--output",
            str(tmp_path / "h.jsonl"),
        ]
    )
    assert code == 1
    err = capsys.readouterr().err.lower()
    assert "no browser history" in err
    assert "firefox" in err


def test_unsupported_platform_without_takeout_errors_clearly(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(extract_cli.sys, "platform", "win32")
    code = main(["extract", "--home", str(tmp_path / "home"), "--output", str(tmp_path / "h.jsonl")])
    assert code == 1
    err = capsys.readouterr().err.lower()
    assert "macos and linux" in err
    assert "--takeout" in err


def test_unsupported_platform_with_takeout_still_works(tmp_path, monkeypatch):
    takeout = tmp_path / "BrowserHistory.json"
    takeout.write_text(
        json.dumps(
            {
                "Browser History": [
                    {"title": "C", "url": "https://test.invalid/c", "time_usec": 1_700_000_000_000_000}
                ]
            }
        )
    )
    output = tmp_path / "history.jsonl"
    monkeypatch.setattr(extract_cli.sys, "platform", "win32")
    code = main(
        [
            "extract",
            "--home",
            str(tmp_path / "home"),
            "--takeout",
            str(takeout),
            "--output",
            str(output),
        ]
    )
    assert code == 0
    records = read_jsonl(output)
    assert {r.url for r in records} == {"https://test.invalid/c"}
