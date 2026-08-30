"""Chrome, Arc, Brave and Edge all share the Chromium history schema."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from personalised_agents.extract.dbcopy import copied_database
from personalised_agents.extract.records import Visit
from personalised_agents.extract.timestamps import chromium_to_datetime

QUERY = """
SELECT urls.url, urls.title, visits.visit_time
FROM visits
JOIN urls ON urls.id = visits.url
WHERE visits.visit_time > 0
"""


def read_chromium_history(path: str | Path, browser: str) -> list[Visit]:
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
            visited_at=chromium_to_datetime(visit_time),
            browser=browser,
        )
        for url, title, visit_time in rows
        if url
    ]
    visits.sort(key=lambda v: v.visited_at)
    return visits
