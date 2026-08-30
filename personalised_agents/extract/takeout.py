"""Google Takeout's BrowserHistory.json, for depth beyond Chrome's local
~90-day retention."""

from __future__ import annotations

import json
from pathlib import Path

from personalised_agents.extract.records import Visit
from personalised_agents.extract.timestamps import firefox_to_datetime

KEY = "Browser History"


def read_takeout_history(path: str | Path, browser: str = "takeout") -> list[Visit]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if KEY not in payload:
        raise ValueError(
            f"{path} does not look like a Takeout export: no {KEY!r} key"
        )

    visits = [
        Visit(
            url=entry["url"],
            title=entry.get("title") or "",
            # time_usec is microseconds since the Unix epoch, same as Firefox.
            visited_at=firefox_to_datetime(entry["time_usec"]),
            browser=browser,
        )
        for entry in payload[KEY]
        if entry.get("url")
    ]
    visits.sort(key=lambda v: v.visited_at)
    return visits
