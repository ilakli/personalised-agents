from personalised_agents.cli import build_parser
from personalised_agents.pipeline.actions import ACTIONS, KEY_ENV

PROMPTING = {"evaluate-build", "evaluate-rebuild", "evaluate-smoke", "evaluate-run", "train", "taste-build"}


def test_every_action_is_a_real_command_that_accepts_its_confirm_flag():
    parser = build_parser()
    for action in ACTIONS.values():
        if action.module != "personalised_agents.cli":
            continue
        args = list(action.argv) + ([action.confirm_flag] if action.confirm_flag else [])
        parsed = parser.parse_args(args)
        assert parsed.command == action.argv[0], action.id


def test_confirm_flags_are_exactly_the_prompting_commands():
    assert {a.id for a in ACTIONS.values() if a.confirm_flag} == PROMPTING
    assert all(a.confirm_flag == "--yes" for a in ACTIONS.values() if a.confirm_flag)


def test_keys_name_known_secrets_and_paid_actions_say_what_they_send():
    for action in ACTIONS.values():
        assert set(action.keys) <= set(KEY_ENV), action.id
        if action.keys:
            assert action.sends != "nothing (local)", action.id


def test_commands_are_what_a_person_types():
    assert ACTIONS["enrich-intent"].command == "uv run personalised-agents enrich --intent"
    assert ACTIONS["evaluate-run"].command == "uv run personalised-agents evaluate"
    assert ACTIONS["modal-connect"].command == "uv run modal token new"


def test_to_dict_carries_everything_the_tab_needs_and_a_cost_override():
    data = ACTIONS["train"].to_dict(cost="~$4.00")
    assert data == {
        "id": "train", "label": "Train the adapter on Together", "argv": ["train"],
        "module": "personalised_agents.cli", "confirm_flag": "--yes", "keys": ["together"],
        "sends": "the exported training set → Together (deleted after training)",
        "cost": "~$4.00", "command": "uv run personalised-agents train",
    }
    assert ACTIONS["export"].to_dict()["cost"] == "free"


def test_drafting_discloses_the_narratives_it_sends():
    for action_id in ("evaluate-build", "evaluate-rebuild"):
        assert "reviewed narratives" in ACTIONS[action_id].sends


def test_taste_actions():
    assert ACTIONS["taste-build"].command == "uv run personalised-agents taste --build"
    assert ACTIONS["taste-build"].confirm_flag == "--yes"
    assert ACTIONS["taste-build"].keys == ("anthropic",)
    assert ACTIONS["taste-profile"].command == "uv run personalised-agents taste --profile"
    assert ACTIONS["taste-profile"].confirm_flag is None


def test_synthesize_discloses_the_style_profile():
    assert "your style profile" in ACTIONS["synthesize"].sends
