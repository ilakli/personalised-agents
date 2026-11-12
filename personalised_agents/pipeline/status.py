"""The pipeline at a glance: the four phases and their steps, the one thing
to do next, the commands on offer, and which keys are set. Built from a
Snapshot; never runs anything, never reaches a network."""

from __future__ import annotations

import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Mapping

from personalised_agents.config import Config
from personalised_agents.evaluate.costs import estimate_drafting
from personalised_agents.taste.prompts import estimate_pool
from personalised_agents.pipeline.actions import ACTIONS, KEY_ENV
from personalised_agents.pipeline.snapshot import Snapshot
from personalised_agents.pipeline.steps import (
    ACTIONABLE,
    Step,
    adapter_smoke_step,
    baselines_step,
    corpus_step,
    domains_step,
    evalset_step,
    examples_step,
    export_step,
    extract_step,
    finetuned_step,
    global_step,
    intent_step,
    modal_step,
    smoke_step,
    style_step,
    synthesize_step,
    taste_step,
    train_step,
)

PHASES = (("curate", "Curate data"), ("evals", "Prepare evals"), ("train", "Train"), ("compare", "Compare"))
GLYPHS = {"done": "✓", "review": "●", "ready": "▶", "blocked": "·", "stale": "!", "running": "…"}
REVIEW_TITLES = {
    "domains": "Review your domains",
    "intent": "Review your intent narratives",
    "global": "Review the global card",
    "evalset": "Edit the eval draft, then freeze it",
    "baselines": "Read the pre-training check",
    "examples": "Review flagged examples",
    "taste": "Pick between answers",
    "style": "Review your style profile",
}
WHY = {
    "extract": "Everything starts from your browser history; nothing leaves the machine.",
    "domains": "Only domains you keep are ever fetched or sent anywhere.",
    "corpus": "Kept pages are fetched, summarised and grouped into interests.",
    "intent": "They feed the cheat sheet and the training data.",
    "global": "The eval questions and the cheat sheet build on this card.",
    "evalset": "The benchmark is frozen before any fine-tuned answer exists.",
    "taste": "About fifty quick picks teach the model how you like to be answered.",
    "style": "This text is given to the training examples and the cheat sheet; edit it until it sounds like you.",
    "modal": "The open-weight arms run on a rented GPU there.",
    "smoke": "Two cheap answers prove the Modal setup before a full run.",
    "baselines": "The pre-training check says whether the benchmark can detect personalisation, before you pay for training.",
    "synthesize": "Training examples are written from your corpus and narratives.",
    "examples": "Flagged examples stay out of training until you decide.",
    "export": "The reviewed examples become the training set.",
    "train": "Together trains the LoRA adapter.",
    "adapter_smoke": "Proves vLLM really applies your adapter.",
    "finetuned": "The fine-tuned arm joins the arena; the report gives the verdict.",
}


def build_steps(s: Snapshot) -> list[tuple[str, str, list[Step]]]:
    extract = extract_step(s)
    domains = domains_step(s)
    corpus = corpus_step(s)
    intent = intent_step(s)
    global_card = global_step(s, intent)
    evalset = evalset_step(s, global_card)
    taste = taste_step(s)
    style = style_step(s, taste)
    synthesize = synthesize_step(s, global_card, style)
    export = export_step(s, synthesize)
    steps = {
        "curate": [extract, domains, corpus, intent, global_card],
        "evals": [evalset, taste, style, modal_step(s), smoke_step(s), baselines_step(s, evalset, style)],
        "train": [synthesize, examples_step(s, synthesize), export, train_step(s, export)],
        "compare": [adapter_smoke_step(s), finetuned_step(s, evalset)],
    }
    return [(phase_id, title, steps[phase_id]) for phase_id, title in PHASES]


def _describe(step: Step) -> str:
    if step.state == "blocked":
        return f"{step.title}: needs {', '.join(step.blocked_by)}"
    return f"{step.title}: {step.summary}" if step.summary else step.title


def phase_view(phase_id: str, title: str, steps: list[Step]) -> dict:
    pending = [step for step in steps if step.state != "done"]
    if not pending:
        state, summary = "done", f"{len(steps)} steps done"
    else:
        lead = next((step for step in pending if step.state == "stale"), pending[0])
        state, summary = lead.state, _describe(lead)
    return {"id": phase_id, "title": title, "state": state, "summary": summary,
            "steps": [step.to_dict() for step in steps]}


def find_next(phases: list[tuple[str, str, list[Step]]], actions: Mapping[str, dict]) -> dict:
    for phase_id, _, steps in phases:
        for step in steps:
            if step.state not in ACTIONABLE:
                continue
            action = step.actions[0] if step.actions else None
            if step.state == "review":
                kind, title = "review", REVIEW_TITLES.get(step.id, f"Review {step.title}")
            else:
                kind = "run"
                title = actions[action]["label"] if action in actions else step.title
            return {"phase": phase_id, "step": step.id, "kind": kind, "title": title,
                    "summary": step.summary, "why": WHY.get(step.id, ""), "action": action,
                    "tab": step.tab, "hint": step.hint}
    for phase_id, _, steps in phases:
        for step in steps:
            if step.state == "blocked":
                return {"phase": phase_id, "step": step.id, "kind": "blocked",
                        "title": f"{step.title} is blocked", "summary": "",
                        "why": f"needs {', '.join(step.blocked_by)}", "action": None, "tab": None,
                        "hint": None}
    return {"phase": None, "step": None, "kind": "done", "title": "Everything is done",
            "summary": "", "why": "Read data/eval/report.md for the verdict.", "action": None,
            "tab": None, "hint": None}


def _cost(s: Snapshot, action_id: str) -> str | None:
    e = s.config.evaluate
    if action_id in ("evaluate-build", "evaluate-rebuild"):
        return f"~${estimate_drafting(sum(e.family_counts.values()), e):.2f}"
    if action_id == "evaluate-run" and s.run_plan is not None:
        return f"~${s.run_plan.estimate.total:.2f}"
    if action_id == "taste-build":
        t = s.config.taste
        n = 5 * math.ceil((t.narrow_per_axis + t.holdout_per_axis) * t.overgenerate)
        return f"~${estimate_pool(n, e):.2f}"
    if action_id == "train" and s.train_estimate is not None:
        return f"~${s.train_estimate:.2f}"
    return None


def offered_actions(s: Snapshot, phases: list[tuple[str, str, list[Step]]]) -> dict[str, dict]:
    offered: dict[str, dict] = {}
    for _, _, steps in phases:
        for step in steps:
            if step.state not in ACTIONABLE:
                continue
            for action_id in step.actions:
                if action_id not in offered:
                    offered[action_id] = ACTIONS[action_id].to_dict(cost=_cost(s, action_id))
    return offered


def build_status(
    config: Config,
    *,
    environ: Mapping[str, str] | None = None,
    home: Path | None = None,
    now: datetime | None = None,
) -> dict:
    s = Snapshot(config, environ=environ, home=home)
    phases = build_steps(s)
    actions = offered_actions(s, phases)
    return {
        "version": 1,
        "generated_at": (now or datetime.now(timezone.utc)).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "next": find_next(phases, actions),
        "phases": [phase_view(phase_id, title, steps) for phase_id, title, steps in phases],
        "actions": actions,
        "keys": {**{name: s.has_key(name) for name in KEY_ENV}, "modal": s.modal_ready},
    }


def render_text(status: dict) -> str:
    nxt = status["next"]
    lines = [f"Next: {nxt['title']}"]
    for field in ("summary", "why", "hint"):
        if nxt.get(field):
            lines.append(f"      {nxt[field]}")
    if nxt.get("tab"):
        lines.append(f"      → the {nxt['tab']} tab in `uv run personalised-agents curate`")
    action = status["actions"].get(nxt.get("action") or "")
    if action:
        lines.append(f"      → {action['command']}  ({action['cost']}; sends: {action['sends']})")
    lines.append("")
    for index, phase in enumerate(status["phases"], 1):
        lines.append(f"{index} {phase['title']:<15} {phase['state']:<8} {phase['summary']}")
        for step in phase["steps"]:
            detail = (f"needs {', '.join(step['blocked_by'])}" if step["state"] == "blocked"
                      else step["summary"])
            lines.append(f"    {GLYPHS.get(step['state'], '?')} {step['title']:<16} {detail}")
    lines.append("")
    keys = status["keys"]
    lines.append("Keys: " + " · ".join(
        f"{name} {'✓' if keys[name] else '–'}" for name in ("anthropic", "together", "openai", "modal")))
    return "\n".join(lines)
