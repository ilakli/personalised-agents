import json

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
