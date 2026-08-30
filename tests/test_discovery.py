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
