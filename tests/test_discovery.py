from personalised_agents.extract.discovery import candidate_paths, discover_browsers


def test_macos_candidates_cover_the_supported_browsers(tmp_path):
    names = {p.browser for p in candidate_paths(tmp_path, "darwin")}
    assert {"chrome", "arc", "brave", "edge", "firefox", "safari"} <= names


def test_families_are_assigned(tmp_path):
    by_browser = {p.browser: p.family for p in candidate_paths(tmp_path, "darwin")}
    assert by_browser["chrome"] == "chromium"
    assert by_browser["arc"] == "chromium"
    assert by_browser["firefox"] == "firefox"
    assert by_browser["safari"] == "safari"


def test_linux_has_no_safari(tmp_path):
    names = {p.browser for p in candidate_paths(tmp_path, "linux")}
    assert "safari" not in names
    assert "chrome" in names


def test_discovery_returns_only_existing_paths(tmp_path):
    chrome = next(
        p for p in candidate_paths(tmp_path, "darwin") if p.browser == "chrome"
    )
    chrome.path.parent.mkdir(parents=True, exist_ok=True)
    chrome.path.write_bytes(b"")
    found = discover_browsers(tmp_path, "darwin")
    assert [p.browser for p in found] == ["chrome"]


def test_explicit_selection_filters_candidates(tmp_path):
    for profile in candidate_paths(tmp_path, "darwin"):
        profile.path.parent.mkdir(parents=True, exist_ok=True)
        profile.path.write_bytes(b"")
    found = discover_browsers(tmp_path, "darwin", wanted=("firefox",))
    assert {p.browser for p in found} == {"firefox"}


def test_nothing_installed_returns_empty_list(tmp_path):
    assert discover_browsers(tmp_path, "darwin") == []


def test_chromium_extra_profiles_are_discovered(tmp_path):
    base = tmp_path / "Library/Application Support/Google/Chrome"
    for profile in ("Default", "Profile 1", "Profile 2"):
        db = base / profile / "History"
        db.parent.mkdir(parents=True, exist_ok=True)
        db.write_bytes(b"")
    found = discover_browsers(tmp_path, "darwin")
    chrome = [p for p in found if p.browser == "chrome"]
    assert len(chrome) == 3
    assert all(p.family == "chromium" for p in chrome)


def test_guest_and_system_profiles_are_not_discovered(tmp_path):
    base = tmp_path / "Library/Application Support/Google/Chrome"
    for profile in ("Default", "Guest Profile", "System Profile"):
        db = base / profile / "History"
        db.parent.mkdir(parents=True, exist_ok=True)
        db.write_bytes(b"")
    found = discover_browsers(tmp_path, "darwin")
    assert len([p for p in found if p.browser == "chrome"]) == 1
