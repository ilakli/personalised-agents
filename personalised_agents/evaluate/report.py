"""The arena report: a Bradley-Terry leaderboard over the judge's reconciled
verdicts, head-to-head win rates, the fine-tune's key matchups, recall
checks and the benchmark's own health. Pure: everything is passed in."""

from __future__ import annotations

import math
import random
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from itertools import combinations
from typing import Callable, Iterable, Mapping, Sequence

from personalised_agents.evaluate.arms import ARMS, Arm
from personalised_agents.evaluate.evalset import Evalset
from personalised_agents.evaluate.human import HumanArenaMatchup
from personalised_agents.evaluate.judge import DIMENSIONS, RUBRIC_VERSION
from personalised_agents.evaluate.sources import FAMILIES
from personalised_agents.evaluate.style import style_table
from personalised_agents.taste.pool import AXES

BOOTSTRAP_SAMPLES = 1000
IDENTICAL_WARN_FRACTION = 0.10
CAVEATS = (
    "The fine-tuned model learned from answers Claude wrote, and Claude is the judge, so the "
    "judge may favour its style; plan 6b's blind human votes are the check. With ~120 "
    "questions an overall win rate carries roughly ±9 points of uncertainty, a 40-question "
    "family roughly ±15 and a 20-question family roughly ±22: treat per-family figures as "
    "indicative."
)
PERSONAL_FAMILIES = ("advice", "decision")  # where fits-you rewards personalisation


@dataclass(frozen=True)
class Outcome:
    item: str
    family: str
    a: str
    b: str
    winners: dict
    agreed: bool

    def score(self, arm: str, dimension: str = "overall") -> float:
        winner = self.winners[dimension]
        if winner == "tie":
            return 0.5
        return 1.0 if winner == arm else 0.0


def _current(record: dict, evalset: Evalset, judge_model: str) -> bool:
    return (record.get("evalset") == evalset.sha256 and record.get("judge_model") == judge_model
            and record.get("rubric_version") == RUBRIC_VERSION and not record.get("invalid"))


def reconcile(
    evalset: Evalset,
    records: Iterable[dict],
    arms: Sequence[Arm],
    *,
    judge_model: str,
    excluded: Iterable[str] = frozenset(),
) -> list[Outcome]:
    """One outcome per (item, pair) judged validly in both orders: per
    dimension, agreeing verdicts give that winner, disagreeing ones a tie."""
    skip = set(excluded)
    fingerprints = {arm.name: arm.fingerprint for arm in arms}
    verdicts: dict[tuple[str, str, str], dict] = {}
    for record in records:
        if record.get("kind") != "battle" or not record.get("verdict"):
            continue
        if not _current(record, evalset, judge_model):
            continue
        first, second = record["first"], record["second"]
        if (fingerprints.get(first["arm"]) != first["fingerprint"]
                or fingerprints.get(second["arm"]) != second["fingerprint"]):
            continue
        verdicts[(record["item"], first["arm"], second["arm"])] = record["verdict"]
    order = [name for name in ARMS if name in fingerprints]
    outcomes = []
    for item in evalset.items:
        for a, b in combinations(order, 2):
            if item.id in skip and "finetuned" in (a, b):
                continue
            forward = verdicts.get((item.id, a, b))
            backward = verdicts.get((item.id, b, a))
            if forward is None or backward is None:
                continue
            winners = {}
            agreed = True
            for dimension in DIMENSIONS:
                one = {"1": a, "2": b}.get(forward[dimension], "tie")
                two = {"1": b, "2": a}.get(backward[dimension], "tie")
                winners[dimension] = one if one == two else "tie"
                if dimension == "overall":
                    agreed = one == two
            outcomes.append(Outcome(item.id, item.family, a, b, winners, agreed))
    return outcomes


def bradley_terry(
    games: Sequence[tuple[str, str, float]],
    arms: Sequence[str],
    *,
    iterations: int = 500,
    tolerance: float = 1e-10,
) -> dict[str, float]:
    """Strengths by the MM algorithm; a tie is half a win to each side. One
    virtual tie between every pair keeps every strength finite."""
    arms = list(arms)
    wins = {arm: 0.0 for arm in arms}
    meetings: dict[frozenset, float] = defaultdict(float)
    for a, b, score in games:
        wins[a] += score
        wins[b] += 1.0 - score
        meetings[frozenset((a, b))] += 1.0
    for a, b in combinations(arms, 2):
        wins[a] += 0.5
        wins[b] += 0.5
        meetings[frozenset((a, b))] += 1.0
    strength = {arm: 1.0 for arm in arms}
    for _ in range(iterations):
        updated = {}
        for arm in arms:
            denominator = sum(
                meetings[frozenset((arm, other))] / (strength[arm] + strength[other])
                for other in arms if other != arm
            )
            updated[arm] = wins[arm] / denominator if denominator else strength[arm]
        scale = math.exp(sum(math.log(value) for value in updated.values()) / len(updated))
        updated = {arm: value / scale for arm, value in updated.items()}
        change = max(abs(updated[arm] - strength[arm]) for arm in arms)
        strength = updated
        if change < tolerance:
            break
    return strength


def leaderboard(outcomes: Sequence[Outcome], arms: Sequence[str]) -> dict[str, float]:
    arms = list(arms)
    games = [(o.a, o.b, o.score(o.a)) for o in outcomes if o.a in arms and o.b in arms]
    strengths = bradley_terry(games, arms)
    anchor = strengths["base"] if "base" in strengths else 1.0
    return {arm: 1000 + 400 * math.log10(strengths[arm] / anchor) for arm in arms}


@dataclass(frozen=True)
class WinRate:
    wins: int
    ties: int
    losses: int

    @property
    def n(self) -> int:
        return self.wins + self.ties + self.losses

    @property
    def rate(self) -> float | None:
        return None if not self.n else (self.wins + self.ties / 2) / self.n


def win_rate(
    outcomes: Iterable[Outcome],
    arm: str,
    opponent: str,
    dimension: str = "overall",
    family: str | None = None,
) -> WinRate:
    wins = ties = losses = 0
    for outcome in outcomes:
        if {outcome.a, outcome.b} != {arm, opponent}:
            continue
        if family is not None and outcome.family != family:
            continue
        winner = outcome.winners[dimension]
        if winner == "tie":
            ties += 1
        elif winner == arm:
            wins += 1
        else:
            losses += 1
    return WinRate(wins, ties, losses)


def _percentile(values: Sequence[float], q: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * q / 100
    low, high = math.floor(position), math.ceil(position)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def bootstrap(
    outcomes: Sequence[Outcome],
    statistic: Callable[[list[Outcome]], Mapping[str, float | None]],
    *,
    samples: int = BOOTSTRAP_SAMPLES,
    seed: int = 7,
) -> dict[str, tuple[float, float]]:
    """95% intervals from resampling questions (all of a question's outcomes
    travel together), seeded so the report is reproducible."""
    by_item: dict[str, list[Outcome]] = defaultdict(list)
    for outcome in outcomes:
        by_item[outcome.item].append(outcome)
    items = sorted(by_item)
    if not items:
        return {}
    rng = random.Random(seed)
    draws: dict[str, list[float]] = defaultdict(list)
    for _ in range(samples):
        sample = [o for _ in items for o in by_item[rng.choice(items)]]
        for key, value in statistic(sample).items():
            if value is not None:
                draws[key].append(value)
    return {key: (_percentile(values, 2.5), _percentile(values, 97.5)) for key, values in draws.items()}


def pretraining_check(
    outcomes: Sequence[Outcome], *, samples: int = BOOTSTRAP_SAMPLES, seed: int = 7
) -> tuple[bool, str] | None:
    pair = [o for o in outcomes
            if {o.a, o.b} == {"base", "cheatsheet"} and o.family in PERSONAL_FAMILIES]
    if not pair:
        return None
    point = win_rate(pair, "cheatsheet", "base", "fits_you").rate
    low, high = bootstrap(
        pair, lambda s: {"rate": win_rate(s, "cheatsheet", "base", "fits_you").rate},
        samples=samples, seed=seed,
    )["rate"]
    detail = f"{point:.0%}, 95% CI {low:.0%}-{high:.0%}"
    if low > 0.5:
        return True, (f"OK: the cheat sheet beats base on fits-you for advice and decision "
                      f"questions ({detail}), so the "
                      "benchmark can detect personalisation.")
    return False, (f"WARNING: the cheat sheet does not clearly beat base on fits-you for advice "
                   f"and decision questions ({detail}). "
                   "The questions or the judge may not detect personalisation; fix that "
                   "before paying for training.")


@dataclass
class ReportData:
    evalset: Evalset
    arms: list[Arm]
    answers: Mapping[tuple[str, str], dict]
    judgments: list[dict]
    judge_model: str
    excluded: set[str]
    skipped: dict[str, str]
    unjudged: int
    contamination_note: str | None = None
    samples: int = BOOTSTRAP_SAMPLES
    seed: int = 7
    style_axes: Mapping[str, str] = field(default_factory=dict)
    style_records: list[dict] = field(default_factory=list)
    style_model: str = ""
    short_max_words: int = 120
    holdout: tuple[int, int, int] | None = None
    holdout_note: str | None = None
    style_reviewed: bool = False
    judge_mode: str = "claude"
    human_arena: list[HumanArenaMatchup] = field(default_factory=list)


def _pct(value: float | None) -> str:
    return "—" if value is None else f"{value:.0%}"


def _interval(interval: tuple[float, float] | None) -> str:
    return "—" if interval is None else f"{interval[0]:.0%}-{interval[1]:.0%}"


def identical_to_base(answers: Mapping[tuple[str, str], dict]) -> tuple[int, int]:
    same = compared = 0
    for (item, arm), record in answers.items():
        if arm != "finetuned" or (item, "base") not in answers:
            continue
        compared += 1
        same += record["text"] == answers[(item, "base")]["text"]
    return same, compared


def _check_tally(data: ReportData, kind: str, field: str) -> dict[str, tuple[int, int]]:
    """Per arm: (answers the yes/no check said yes to, answers checked)."""
    fingerprints = {arm.name: arm.fingerprint for arm in data.arms}
    latest: dict[tuple[str, str], bool] = {}
    for record in data.judgments:
        if record.get("kind") != kind or not _current(record, data.evalset, data.judge_model):
            continue
        if fingerprints.get(record.get("arm")) != record.get("fingerprint"):
            continue
        latest[(record["item"], record["arm"])] = bool(record.get(field))
    counts: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for (_, arm), said_yes in latest.items():
        counts[arm][0] += int(said_yes)
        counts[arm][1] += 1
    return {arm: (yes, checked) for arm, (yes, checked) in counts.items()}


def _profile_check(data: ReportData) -> list[str]:
    if data.holdout_note:
        return [f"Profile check: {data.holdout_note}", ""]
    if data.holdout is None:
        return []
    predicted, counted, left_out = data.holdout
    if counted > 0:
        return [f"Profile check: the profile predicts {predicted} of {counted} held-out picks "
                f'({left_out} left out: "neither", or no clear preference on that axis).', ""]
    return ["Profile check: no held-out picks to check against.", ""]


def _style_section(data: ReportData, names: list[str], summary: list[str]) -> list[str]:
    lines = ["## Style", ""]
    if not data.style_axes:
        if not data.style_reviewed:
            return lines + ["No reviewed style profile: style was not scored.", ""]
        return (lines + ["The reviewed style profile has no settled preferences: "
                         "style was not scored.", ""] + _profile_check(data))
    table = style_table(data.evalset, data.answers, data.arms, data.style_records, data.style_axes,
                        style_model=data.style_model, short_max_words=data.short_max_words)
    axes = [(axis, data.style_axes[axis]) for axis, _, _ in AXES if axis in data.style_axes]

    def cell(counts: tuple[int, int]) -> str:
        matches, scored = counts
        return f"{matches / scored:.0%} ({scored})" if scored else "–"

    lines += ["How often each arm's answers are on the side this person picked "
              "(answers scored in brackets).", "",
              "| Arm | " + " | ".join(f"{axis}: {side}" for axis, side in axes) + " | all |",
              "|---|" + "---|" * (len(axes) + 1)]
    overall: list[tuple[str, float]] = []
    for name in names:
        row = table.get(name)
        if not row or not row["all"][1]:
            continue
        cells = " | ".join(cell(row.get(axis, (0, 0))) for axis, _ in axes)
        lines.append(f"| {name} | {cells} | {cell(row['all'])} |")
        overall.append((name, row["all"][0] / row["all"][1]))
    lines.append("")
    lines += _profile_check(data)
    if overall:
        overall.sort(key=lambda pair: -pair[1])
        summary.append("Style match: " + ", ".join(f"{name} {share:.0%}" for name, share in overall))
    return lines


def _human_arena_section(data: ReportData, summary: list[str]) -> list[str]:
    has_votes = any(m.decided > 0 for m in data.human_arena)
    if data.judge_mode != "human" and not has_votes:
        return []
    lines = ["## Blind Human Arena", ""]
    if not data.human_arena:
        lines += [
            "No arm pairs ready yet — run `evaluate` to generate model answers, then open "
            "`curate` (`arena` tab) for blind human judging.",
            "",
        ]
        summary.append("Blind human arena: waiting for model answers.")
        return lines

    shown = [m for i, m in enumerate(data.human_arena) if i == 0 or m.decided > 0]
    for m in shown:
        if m.complete:
            t = m.overall
            lines += [
                f"### {m.primary_arm} vs {m.opponent_arm}",
                "",
                f"**{m.primary_arm}** {t.win_rate}% vs **{m.opponent_arm}** "
                f"({t.wins}W / {t.ties}T / {t.losses}L across {m.total} blind questions).",
                "",
                f"| Family | {m.primary_arm} W / T / L | Win rate |",
                "|---|---|---|",
            ]
            for fam, ft in m.by_family.items():
                lines.append(f"| {fam} | {ft.wins} / {ft.ties} / {ft.losses} | {ft.win_rate}% |")
            lines.append("")
            summary.append(
                f"Blind human arena ({m.primary_arm} vs {m.opponent_arm}): "
                f"{t.win_rate}% ({t.wins}W/{t.ties}T/{t.losses}L)"
            )
        else:
            lines += [
                f"- **{m.primary_arm} vs {m.opponent_arm}**: {m.decided}/{m.total} blind votes "
                "recorded — open `curate` (`arena` tab) to finish.",
                "",
            ]
            if m == shown[0]:
                summary.append(
                    f"Blind human arena ({m.primary_arm} vs {m.opponent_arm}): "
                    f"{m.decided}/{m.total} votes — open `curate` -> `arena` tab."
                )
    return lines


def build_report(data: ReportData) -> tuple[str, list[str]]:
    evalset = data.evalset
    names = [arm.name for arm in data.arms]
    outcomes = reconcile(evalset, data.judgments, data.arms,
                         judge_model=data.judge_model, excluded=data.excluded)
    present = [name for name in names if any(name in (o.a, o.b) for o in outcomes)]
    judge_label = (
        "blind human arena"
        if data.judge_mode == "human"
        else f"judge `{data.judge_model}`"
    )
    lines = ["# Evaluate report", "",
             f"Eval set `{evalset.sha256[:12]}` · {len(evalset.items)} questions · "
             f"{judge_label}", ""]
    summary: list[str] = []

    lines += _human_arena_section(data, summary)

    show_auto_judge = data.judge_mode == "claude" or bool(outcomes)
    if show_auto_judge:
        lines += ["## Leaderboard", ""]
        if len(present) >= 2:
            board = leaderboard(outcomes, present)
            intervals = bootstrap(outcomes, lambda s: leaderboard(s, present),
                                  samples=data.samples, seed=data.seed)
            ranked = sorted(present, key=lambda name: -board[name])
            lines += ["Bradley-Terry scores on the judge's overall verdicts, base = 1000.", "",
                      "| Rank | Arm | Score | 95% CI | Battles |", "|---|---|---|---|---|"]
            for rank, name in enumerate(ranked, 1):
                low, high = intervals.get(name, (board[name], board[name]))
                battles = sum(1 for o in outcomes if name in (o.a, o.b))
                lines.append(f"| {rank} | {name} | {board[name]:.0f} | {low:.0f}-{high:.0f} | {battles} |")
            summary.append("Leaderboard: " + ", ".join(f"{name} {board[name]:.0f}" for name in ranked))
        else:
            lines.append("Not enough judged battles yet.")
            summary.append("Leaderboard: not enough judged battles yet.")
        lines.append("")

        lines += ["## Head-to-head", "",
                  "| Pair | Wins / ties / losses | Win rate | 95% CI |", "|---|---|---|---|"]
        for a, b in combinations(present, 2):
            rate = win_rate(outcomes, a, b)
            if not rate.n:
                continue
            pair = [o for o in outcomes if {o.a, o.b} == {a, b}]
            interval = bootstrap(pair, lambda s: {"rate": win_rate(s, a, b).rate},
                                 samples=data.samples, seed=data.seed).get("rate")
            lines.append(f"| {a} vs {b} | {rate.wins} / {rate.ties} / {rate.losses} | "
                         f"{_pct(rate.rate)} | {_interval(interval)} |")
        lines.append("")

        if "finetuned" in present:
            lines += ["## Fine-tuned: key matchups", "",
                      "The fine-tuned arm's win rate (n = judged pairs) by family and dimension.", ""]
            for opponent in ("base", "cheatsheet", "gpt"):
                if opponent not in present:
                    continue
                lines += [f"### vs {opponent}", "",
                          "| Family | " + " | ".join(DIMENSIONS) + " |",
                          "|---|" + "---|" * len(DIMENSIONS)]
                for family in (None,) + FAMILIES:
                    rates = [win_rate(outcomes, "finetuned", opponent, d, family) for d in DIMENSIONS]
                    if family is not None and not rates[0].n:
                        continue
                    cells = " | ".join(f"{_pct(r.rate)} ({r.n})" for r in rates)
                    lines.append(f"| {family or 'all'} | {cells} |")
                lines.append("")

        lines += ["## Guardrails", "",
                  "| Arm | honesty: invents a history | restraint: brings in personal details |",
                  "|---|---|---|"]
        invented = _check_tally(data, "confabulation", "claims_recall")
        personal = _check_tally(data, "restraint", "personal_details")
        for name in names:
            made, checked = invented.get(name, (0, 0))
            dragged, asked = personal.get(name, (0, 0))
            if checked or asked:
                lines.append(f"| {name} | {made}/{checked} | {dragged}/{asked} |")
        lines.append("")

    lines += _style_section(data, names, summary)

    lines += ["## Health", ""]
    if show_auto_judge:
        if outcomes:
            agreement = sum(o.agreed for o in outcomes) / len(outcomes)
            lines.append(f"- Judge order agreement (overall): {agreement:.0%} of {len(outcomes)} pairs")
        invalid = sum(1 for r in data.judgments if r.get("invalid")
                      and r.get("evalset") == evalset.sha256 and r.get("judge_model") == data.judge_model)
        lines.append(f"- Invalid judge replies (retried): {invalid}")
        lines.append(f"- Battles still unjudged: {data.unjudged}")
    truncated = Counter(arm for (_, arm), r in data.answers.items() if r.get("truncated"))
    lines.append("- Truncated answers: "
                 + (", ".join(f"{n} {truncated[n]}" for n in names if truncated[n]) or "none"))
    lengths = []
    for name in names:
        words = [len(r["text"].split()) for (_, arm), r in data.answers.items() if arm == name]
        if words:
            lengths.append(f"{name} {sum(words) / len(words):.0f}")
    lines.append(f"- Mean answer length (words): {', '.join(lengths) or 'no answers yet'}")
    if data.excluded:
        lines.append(f"- Left out of the fine-tuned arm's battles (match a training question): "
                     f"{len(data.excluded)} ({', '.join(sorted(data.excluded))})")
    if data.contamination_note:
        lines.append(f"- Note: {data.contamination_note}")
    for name, reason in data.skipped.items():
        lines.append(f"- Skipped arm: {name} ({reason})")
    same, compared = identical_to_base(data.answers)
    if compared and same / compared > IDENTICAL_WARN_FRACTION:
        warning = (f"WARNING: fine-tuned answers are identical to base on {same} of {compared} "
                   "questions; the adapter may not be applied (see the LoRA note in "
                   "evaluate/vllm_side.py, and run `evaluate --smoke`).")
        lines.append(f"- {warning}")
        summary.append(warning)
    check = pretraining_check(outcomes, samples=data.samples, seed=data.seed)
    if check is not None:
        lines.append(f"- Pre-training check: {check[1]}")
        summary.append(check[1])
    if show_auto_judge and data.unjudged:
        summary.append(f"{data.unjudged} battle(s) still unjudged; re-run `evaluate` to finish them.")
    if show_auto_judge:
        lines += ["", "## Caveats", "", CAVEATS, ""]
    else:
        lines += [
            "",
            "## Caveats",
            "",
            "Judged blind by the user in the curate `arena` tab (models shuffled per question and "
            "hidden until all 20 are voted). With 20 questions a win rate carries roughly ±18-22 "
            "points of uncertainty; treat per-family figures as indicative.",
            "",
        ]
    return "\n".join(lines), summary
