"""Firefox stores history in places.sqlite."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from personalised_agents.extract.dbcopy import copied_database
from personalised_agents.extract.records import Visit
from personalised_agents.extract.timestamps import firefox_to_datetime

QUERY = """
SELECT moz_places.url, moz_places.title, moz_historyvisits.visit_date
FROM moz_historyvisits
JOIN moz_places ON moz_places.id = moz_historyvisits.place_id
"""


def read_firefox_history(path: str | Path, browser: str = "firefox") -> list[Visit]:
    with copied_database(path) as copy:
        conn = sqlite3.connect(copy)
        try:
            rows = conn.execute(QUERY).fetchall()
        finally:
            conn.close()

    visits = [
        Visit(
            url=url,
            title=title or "",
            visited_at=firefox_to_datetime(visit_date),
            browser=browser,
        )
        for url, title, visit_date in rows
        if url
    ]
    visits.sort(key=lambda v: v.visited_at)
    return visits
