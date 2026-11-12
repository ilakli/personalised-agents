"""The fixed list of commands the pipeline may offer. A browser click only
ever names an action id; the command line comes from this table."""

from __future__ import annotations

from dataclasses import dataclass

KEY_ENV = {
    "anthropic": "ANTHROPIC_API_KEY",
    "together": "TOGETHER_API_KEY",
    "openai": "OPENAI_API_KEY",
}


@dataclass(frozen=True)
class Action:
    id: str
    label: str
    argv: tuple[str, ...]
    keys: tuple[str, ...] = ()
    sends: str = "nothing (local)"
    cost: str = "free"
    confirm_flag: str | None = None
    module: str = "personalised_agents.cli"

    @property
    def command(self) -> str:
        """What a person types; the app adds confirm_flag itself after its
        own confirmation."""
        if self.module == "personalised_agents.cli":
            return " ".join(["uv run personalised-agents", *self.argv])
        return " ".join(["uv run", self.module, *self.argv])

    def to_dict(self, cost: str | None = None) -> dict:
        return {
            "id": self.id,
            "label": self.label,
            "argv": list(self.argv),
            "module": self.module,
            "confirm_flag": self.confirm_flag,
            "keys": list(self.keys),
            "sends": self.sends,
            "cost": cost or self.cost,
            "command": self.command,
        }


ACTIONS: dict[str, Action] = {
    action.id: action
    for action in (
        Action("extract", "Read your browser history", ("extract",)),
        Action("enrich-filter", "List candidate domains", ("enrich", "--filter")),
        Action("enrich-confirmed", "Fetch and summarise kept pages", ("enrich", "--confirmed"),
               keys=("anthropic",), sends="text of pages on kept domains → Anthropic", cost="under $1"),
        Action("enrich-recluster", "Cluster your pages", ("enrich", "--recluster"),
               keys=("anthropic",), sends="page titles → Anthropic (cluster labels)", cost="cents"),
        Action("enrich-intent", "Write intent narratives", ("enrich", "--intent"),
               keys=("anthropic",),
               sends="cluster evidence (titles, trails, dwell, dates) → Anthropic", cost="under $1"),
        Action("evaluate-build", "Draft the eval set", ("evaluate", "--build"),
               keys=("anthropic",), sends="source page summaries, cluster labels and your reviewed narratives → Anthropic",
               cost="under $1", confirm_flag="--yes"),
        Action("evaluate-rebuild", "Draft a new eval set", ("evaluate", "--build", "--force"),
               keys=("anthropic",), sends="source page summaries, cluster labels and your reviewed narratives → Anthropic",
               cost="under $1", confirm_flag="--yes"),
        Action("taste-build", "Write the answer pairs", ("taste", "--build"),
               keys=("anthropic",), sends="the names of your interest areas → Anthropic",
               cost="under $1", confirm_flag="--yes"),
        Action("taste-profile", "Draft your style profile", ("taste", "--profile")),
        Action("evaluate-freeze", "Freeze the eval set", ("evaluate", "--freeze")),
        Action("evaluate-refreeze", "Re-freeze the eval set", ("evaluate", "--freeze", "--force")),
        Action("modal-connect", "Connect Modal", ("token", "new"),
               sends="opens your browser to log in to Modal", module="modal"),
        Action("evaluate-smoke", "Run the smoke test", ("evaluate", "--smoke"),
               sends="two test questions (and your adapter, deleted after) → Modal",
               cost="a few cents", confirm_flag="--yes"),
        Action("evaluate-run", "Run the arena", ("evaluate",), keys=("anthropic",),
               sends="questions, cheat sheet and adapter → Modal; questions → OpenAI; "
                     "answers, your profile and narratives → Anthropic (judge)",
               cost="a few dollars", confirm_flag="--yes"),
        Action("synthesize", "Synthesize training examples", ("synthesize",), keys=("anthropic",),
               sends="page texts, your narratives and your style profile → Anthropic",
               cost="a few dollars"),
        Action("export", "Export the training set", ("export",)),
        Action("train", "Train the adapter on Together", ("train",), keys=("together",),
               sends="the exported training set → Together (deleted after training)",
               cost="about $4", confirm_flag="--yes"),
    )
}
