"""Safari stores history in History.db, with titles on the visit rows."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from personalised_agents.extract.dbcopy import copied_database
from personalised_agents.extract.records import Visit
from personalised_agents.extract.timestamps import safari_to_datetime

QUERY = """
SELECT history_items.url, history_visits.title, history_visits.visit_time
FROM history_visits
JOIN history_items ON history_items.id = history_visits.history_item
"""


def read_safari_history(path: str | Path, browser: str = "safari") -> list[Visit]:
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
            visited_at=safari_to_datetime(visit_time),
            browser=browser,
        )
        for url, title, visit_time in rows
        if url
    ]
    visits.sort(key=lambda v: v.visited_at)
    return visits
