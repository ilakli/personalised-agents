"""Where each browser keeps its history database, per platform.

Firefox profile directories are randomly named, so its candidate is resolved by
globbing. Paths are relative to `home` so tests can point at a tmp directory.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

CHROMIUM_RELATIVE_PATHS = {
    "darwin": {
        "chrome": "Library/Application Support/Google/Chrome/Default/History",
        "arc": "Library/Application Support/Arc/User Data/Default/History",
        "brave": (
            "Library/Application Support/BraveSoftware/Brave-Browser/Default/History"
        ),
        "edge": "Library/Application Support/Microsoft Edge/Default/History",
    },
    "linux": {
        "chrome": ".config/google-chrome/Default/History",
        "brave": ".config/BraveSoftware/Brave-Browser/Default/History",
        "edge": ".config/microsoft-edge/Default/History",
    },
}

FIREFOX_GLOBS = {
    "darwin": "Library/Application Support/Firefox/Profiles/*/places.sqlite",
    "linux": ".mozilla/firefox/*/places.sqlite",
}

SAFARI_RELATIVE_PATH = "Library/Safari/History.db"


@dataclass(frozen=True)
class BrowserProfile:
    browser: str
    family: str
    path: Path
    profile: str = "Default"


def candidate_paths(home: Path, platform: str) -> list[BrowserProfile]:
    home = Path(home)
    candidates: list[BrowserProfile] = []

    for browser, relative in CHROMIUM_RELATIVE_PATHS.get(platform, {}).items():
        # Chromium browsers keep one History database per profile, named
        # "Default" and "Profile 1", "Profile 2", etc. Glob for both, but
        # not sibling dirs like "Guest Profile" or "System Profile".
        relative_path = Path(relative)
        base = relative_path.parent.parent
        matches: list[Path] = []
        for pattern in ("Default/History", "Profile */History"):
            matches.extend((home / base).glob(pattern))
        if matches:
            candidates.extend(
                BrowserProfile(browser, "chromium", match, profile=match.parent.name)
                for match in sorted(matches)
            )
        else:
            # Keep a placeholder so callers can enumerate supported browsers
            # even when no profile directory exists yet.
            candidates.append(
                BrowserProfile(
                    browser,
                    "chromium",
                    home / relative,
                    profile=relative_path.parent.name,
                )
            )

    glob = FIREFOX_GLOBS.get(platform)
    if glob:
        matches = sorted(home.glob(glob))
        if matches:
            candidates.extend(
                BrowserProfile("firefox", "firefox", match, profile=match.parent.name)
                for match in matches
            )
        else:
            # Keep a placeholder so callers can enumerate supported browsers
            # even when no profile directory exists yet.
            parent = glob.replace("*/places.sqlite", "")
            candidates.append(
                BrowserProfile(
                    "firefox", "firefox", home / parent / "places.sqlite"
                )
            )

    if platform == "darwin":
        candidates.append(
            BrowserProfile("safari", "safari", home / SAFARI_RELATIVE_PATH)
        )

    return candidates


def discover_browsers(
    home: Path,
    platform: str,
    wanted: Sequence[str] = ("auto",),
) -> list[BrowserProfile]:
    selection = set(wanted)
    found = [
        profile
        for profile in candidate_paths(home, platform)
        if profile.path.exists()
    ]
    if selection != {"auto"}:
        found = [profile for profile in found if profile.browser in selection]
    return found
