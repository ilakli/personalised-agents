// Blind human arena: sample 20 balanced eval questions (finetuned vs gpt,
// falling back to cheatsheet/base when gpt answers are absent), shuffle A/B
// deterministically, hide arm identities until all 20 are voted, then compute
// the reveal scorecard alongside the Claude judge's verdicts on the same 20.
import { createHash } from "node:crypto";
import { existsSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { itemId, loadEffectiveDecisions } from "./store";

export const ARENA_QUOTAS: Record<string, number> = {
  advice: 7,
  decision: 7,
  honesty: 3,
  restraint: 3,
};
export const ARENA_TOTAL_TARGET = 20;
const DECIDED = new Set(["a", "b", "tie"]);

interface EvalItemRaw {
  id: string;
  family: string;
  prompt: string;
}

interface AnswerRaw {
  evalset: string;
  item: string;
  arm: string;
  fingerprint: string;
  text: string;
}

interface BattleRaw {
  kind?: string;
  evalset?: string;
  item?: string;
  invalid?: boolean;
  first?: { arm: string; fingerprint: string };
  second?: { arm: string; fingerprint: string };
  verdict?: { overall?: string };
}

export interface BlindArenaItem {
  item_id: string;
  family: string;
  question: string;
  a: string;
  b: string;
}

export interface ArenaTally {
  wins: number;
  ties: number;
  losses: number;
  total: number;
  win_rate: number;
}

export interface ArenaRevealRow {
  id: string;
  family: string;
  question: string;
  a_arm: string;
  b_arm: string;
  human_pick: string;
  human_winner: string;
  judge_winner: string | null;
}

export interface ArenaMatchupSummary {
  pair: string;
  label: string;
  decided: number;
  total: number;
  complete: boolean;
  win_rate: number | null;
}

export interface ArenaReveal {
  primary_arm: string;
  opponent_arm: string;
  overall: ArenaTally;
  by_family: Record<string, ArenaTally>;
  judge_comparison: {
    judge_wins: number;
    judge_ties: number;
    judge_losses: number;
    judged_total: number;
    judge_win_rate: number | null;
    agreement: number;
    agreement_total: number;
  };
  matchups: ArenaMatchupSummary[];
  rows: ArenaRevealRow[];
}

function sha256Hex(text: string): string {
  return createHash("sha256").update(text, "utf8").digest("hex");
}

function readJsonl<T>(path: string): T[] {
  if (!existsSync(path)) return [];
  const out: T[] = [];
  for (const line of readFileSync(path, "utf8").split("\n")) {
    if (!line.trim()) continue;
    try {
      out.push(JSON.parse(line) as T);
    } catch {
      // Ignore torn line
    }
  }
  return out;
}

function tallyOf(wins: number, ties: number, losses: number): ArenaTally {
  const total = wins + ties + losses;
  const win_rate = total > 0 ? Math.round(((wins + 0.5 * ties) / total) * 100) : 0;
  return { wins, ties, losses, total, win_rate };
}

function pickBalancedQuestions(items: EvalItemRaw[], available: Set<string>, evalHash: string): EvalItemRaw[] {
  const byFamily = new Map<string, EvalItemRaw[]>();
  for (const it of items) {
    if (!available.has(it.id)) continue;
    const list = byFamily.get(it.family) ?? [];
    list.push(it);
    byFamily.set(it.family, list);
  }

  // Deterministic pseudo-random order per family using evalHash + item.id so
  // questions aren't just the first few items, while staying stable across reloads.
  const sortStable = (arr: EvalItemRaw[]) =>
    [...arr].sort((x, y) =>
      sha256Hex(`${evalHash}:${x.id}`).localeCompare(sha256Hex(`${evalHash}:${y.id}`)),
    );

  const selected: EvalItemRaw[] = [];
  const selectedIds = new Set<string>();
  const families = Object.keys(ARENA_QUOTAS);

  for (const fam of families) {
    const quota = ARENA_QUOTAS[fam];
    const ordered = sortStable(byFamily.get(fam) ?? []);
    for (const q of ordered.slice(0, quota)) {
      selected.push(q);
      selectedIds.add(q.id);
    }
  }

  // Top up to ARENA_TOTAL_TARGET if any family had fewer than its quota.
  if (selected.length < ARENA_TOTAL_TARGET) {
    const rest = sortStable(items.filter((it) => available.has(it.id) && !selectedIds.has(it.id)));
    for (const q of rest) {
      if (selected.length >= ARENA_TOTAL_TARGET) break;
      selected.push(q);
      selectedIds.add(q.id);
    }
  }

  // Interleave families so the user doesn't see 7 advice questions in a row.
  const buckets = new Map<string, EvalItemRaw[]>();
  for (const q of selected) {
    const b = buckets.get(q.family) ?? [];
    b.push(q);
    buckets.set(q.family, b);
  }
  const interleaved: EvalItemRaw[] = [];
  const order = [...buckets.keys()];
  let progress = true;
  while (progress) {
    progress = false;
    for (const fam of order) {
      const b = buckets.get(fam)!;
      if (b.length > 0) {
        interleaved.push(b.shift()!);
        progress = true;
      }
    }
  }
  return interleaved;
}

function judgeWinnerFor(
  battles: BattleRaw[],
  evalHash: string,
  itemKey: string,
  primaryArm: string,
  primaryFp: string,
  opponentArm: string,
  opponentFp: string,
): string | null {
  let primaryScore = 0;
  let opponentScore = 0;
  let count = 0;
  for (const b of battles) {
    if (b.kind !== "battle" || b.invalid || b.evalset !== evalHash || b.item !== itemKey) continue;
    const f = b.first;
    const s = b.second;
    const ov = b.verdict?.overall;
    if (!f || !s || !ov) continue;
    if (f.fingerprint === primaryFp && s.fingerprint === opponentFp) {
      count += 1;
      if (ov === "1") primaryScore += 1;
      else if (ov === "2") opponentScore += 1;
    } else if (f.fingerprint === opponentFp && s.fingerprint === primaryFp) {
      count += 1;
      if (ov === "2") primaryScore += 1;
      else if (ov === "1") opponentScore += 1;
    }
  }
  if (count === 0) return null;
  if (primaryScore > opponentScore) return primaryArm;
  if (opponentScore > primaryScore) return opponentArm;
  return "tie";
}

function availableMatchups(arms: Set<string>): [string, string][] {
  if (arms.has("finetuned")) {
    return (["gpt", "cheatsheet", "base"] as const)
      .filter((opp) => arms.has(opp))
      .map((opp) => ["finetuned", opp]);
  }
  if (arms.has("cheatsheet")) {
    return (["base", "gpt"] as const)
      .filter((opp) => arms.has(opp))
      .map((opp) => ["cheatsheet", opp]);
  }
  if (arms.has("base") && arms.has("gpt")) {
    return [["base", "gpt"]];
  }
  return [];
}

function summarizePairProgress(
  evalItems: EvalItemRaw[],
  evalHash: string,
  primaryArm: string,
  primaryFp: string,
  opponentArm: string,
  opponentFp: string,
  answerMap: Map<string, string>,
  effective: ReturnType<typeof loadEffectiveDecisions>,
): ArenaMatchupSummary {
  const available = new Set<string>();
  for (const it of evalItems) {
    if (answerMap.has(`${primaryArm}:${it.id}`) && answerMap.has(`${opponentArm}:${it.id}`)) {
      available.add(it.id);
    }
  }
  const selected = pickBalancedQuestions(evalItems, available, evalHash);
  let wins = 0;
  let ties = 0;
  let losses = 0;
  let decided = 0;
  for (const q of selected) {
    const flipByte = parseInt(sha256Hex(`side:${evalHash}:${q.id}:${primaryFp}:${opponentFp}`).slice(0, 2), 16);
    const aArm = flipByte % 2 === 0 ? primaryArm : opponentArm;
    const bArm = aArm === primaryArm ? opponentArm : primaryArm;
    const aFp = aArm === primaryArm ? primaryFp : opponentFp;
    const bFp = bArm === primaryArm ? primaryFp : opponentFp;
    const id = itemId({ type: "arena", evalset: evalHash, item: q.id, a_fp: aFp, b_fp: bFp });
    const d = effective.get(id);
    const verdict = d && d.mode === "arena" && DECIDED.has(d.verdict) ? d.verdict : null;
    if (!verdict) continue;
    decided += 1;
    const winner = verdict === "tie" ? "tie" : verdict === "a" ? aArm : bArm;
    if (winner === primaryArm) wins += 1;
    else if (winner === "tie") ties += 1;
    else losses += 1;
  }
  const complete = selected.length > 0 && decided >= selected.length;
  return {
    pair: `${primaryArm}:${opponentArm}`,
    label: `${primaryArm} vs ${opponentArm}`,
    decided,
    total: selected.length,
    complete,
    win_rate: complete ? tallyOf(wins, ties, losses).win_rate : null,
  };
}

export function arenaQueue(
  dataDir: string,
  pair?: string,
): {
  items: BlindArenaItem[];
  decided: number;
  total: number;
  reveal: ArenaReveal | null;
} {
  const evalDir = join(dataDir, "eval");
  const evalsetPath = join(evalDir, "evalset.json");
  const answersPath = join(evalDir, "answers.jsonl");
  if (!existsSync(evalsetPath) || !existsSync(answersPath)) {
    return { items: [], decided: 0, total: 0, reveal: null };
  }

  let evalItems: EvalItemRaw[] = [];
  try {
    const parsed = JSON.parse(readFileSync(evalsetPath, "utf8"));
    if (!Array.isArray(parsed?.items)) return { items: [], decided: 0, total: 0, reveal: null };
    evalItems = parsed.items;
  } catch {
    return { items: [], decided: 0, total: 0, reveal: null };
  }

  const allAnswers = readJsonl<AnswerRaw>(answersPath);
  if (allAnswers.length === 0) return { items: [], decided: 0, total: 0, reveal: null };

  // Find the most recent evalset hash recorded in answers.jsonl (matches latest run).
  const latestEvalHash = allAnswers[allAnswers.length - 1].evalset;
  const latestFp = new Map<string, string>();
  const answerMap = new Map<string, string>();

  for (const a of allAnswers) {
    if (a.evalset !== latestEvalHash) continue;
    latestFp.set(a.arm, a.fingerprint);
  }
  const armsWithAnswers = new Set<string>();
  for (const a of allAnswers) {
    if (a.evalset !== latestEvalHash) continue;
    if (latestFp.get(a.arm) === a.fingerprint && typeof a.text === "string" && a.text.trim()) {
      answerMap.set(`${a.arm}:${a.item}`, a.text);
      armsWithAnswers.add(a.arm);
    }
  }

  const allMatchups = availableMatchups(armsWithAnswers);
  if (allMatchups.length === 0) {
    return { items: [], decided: 0, total: 0, reveal: null };
  }

  let [primaryArm, opponentArm] = allMatchups[0];
  if (pair) {
    const found = allMatchups.find(([p, o]) => `${p}:${o}` === pair);
    if (found) [primaryArm, opponentArm] = found;
  }

  const primaryFp = latestFp.get(primaryArm)!;
  const opponentFp = latestFp.get(opponentArm)!;
  const available = new Set<string>();
  for (const it of evalItems) {
    if (answerMap.has(`${primaryArm}:${it.id}`) && answerMap.has(`${opponentArm}:${it.id}`)) {
      available.add(it.id);
    }
  }
  if (available.size === 0) return { items: [], decided: 0, total: 0, reveal: null };

  const selected = pickBalancedQuestions(evalItems, available, latestEvalHash);
  const effective = loadEffectiveDecisions(join(dataDir, "decisions.jsonl"));

  const undecided: BlindArenaItem[] = [];
  const pairings: {
    item_id: string;
    q: EvalItemRaw;
    aArm: string;
    bArm: string;
    verdict: string | null;
  }[] = [];

  let decided = 0;
  for (const q of selected) {
    const flipByte = parseInt(sha256Hex(`side:${latestEvalHash}:${q.id}:${primaryFp}:${opponentFp}`).slice(0, 2), 16);
    const aArm = flipByte % 2 === 0 ? primaryArm : opponentArm;
    const bArm = aArm === primaryArm ? opponentArm : primaryArm;
    const aFp = aArm === primaryArm ? primaryFp : opponentFp;
    const bFp = bArm === primaryArm ? primaryFp : opponentFp;

    const id = itemId({
      type: "arena",
      evalset: latestEvalHash,
      item: q.id,
      a_fp: aFp,
      b_fp: bFp,
    });
    const d = effective.get(id);
    const verdict = d && d.mode === "arena" && DECIDED.has(d.verdict) ? d.verdict : null;
    pairings.push({ item_id: id, q, aArm, bArm, verdict });

    if (verdict) {
      decided += 1;
    } else {
      // Strict blind payload: never expose arm names or judge verdicts before reveal.
      undecided.push({
        item_id: id,
        family: q.family,
        question: q.prompt,
        a: answerMap.get(`${aArm}:${q.id}`)!,
        b: answerMap.get(`${bArm}:${q.id}`)!,
      });
    }
  }

  // Only reveal arm identities and Claude judge comparison once ALL items are voted.
  if (undecided.length > 0) {
    return { items: undecided, decided, total: selected.length, reveal: null };
  }

  const battles = readJsonl<BattleRaw>(join(evalDir, "judgments.jsonl"));
  let wins = 0;
  let ties = 0;
  let losses = 0;
  let jWins = 0;
  let jTies = 0;
  let jLosses = 0;
  let agree = 0;
  let agreeTotal = 0;

  const famCounts = new Map<string, [number, number, number]>();
  const rows: ArenaRevealRow[] = [];

  for (const p of pairings) {
    const v = p.verdict!;
    const humanWinner = v === "tie" ? "tie" : v === "a" ? p.aArm : p.bArm;
    const fam = famCounts.get(p.q.family) ?? [0, 0, 0];
    if (humanWinner === primaryArm) {
      wins += 1;
      fam[0] += 1;
    } else if (humanWinner === "tie") {
      ties += 1;
      fam[1] += 1;
    } else {
      losses += 1;
      fam[2] += 1;
    }
    famCounts.set(p.q.family, fam);

    const judgeWinner = judgeWinnerFor(
      battles,
      latestEvalHash,
      p.q.id,
      primaryArm,
      primaryFp,
      opponentArm,
      opponentFp,
    );
    if (judgeWinner !== null) {
      if (judgeWinner === primaryArm) jWins += 1;
      else if (judgeWinner === "tie") jTies += 1;
      else jLosses += 1;
      agreeTotal += 1;
      if (judgeWinner === humanWinner) agree += 1;
    }

    rows.push({
      id: p.q.id,
      family: p.q.family,
      question: p.q.prompt,
      a_arm: p.aArm,
      b_arm: p.bArm,
      human_pick: v,
      human_winner: humanWinner,
      judge_winner: judgeWinner,
    });
  }

  const by_family: Record<string, ArenaTally> = {};
  for (const [fam, [w, t, l]] of famCounts.entries()) {
    by_family[fam] = tallyOf(w, t, l);
  }
  const judgedTotal = jWins + jTies + jLosses;

  const matchups = allMatchups.map(([pArm, oArm]) =>
    summarizePairProgress(
      evalItems,
      latestEvalHash,
      pArm,
      latestFp.get(pArm)!,
      oArm,
      latestFp.get(oArm)!,
      answerMap,
      effective,
    ),
  );

  return {
    items: [],
    decided,
    total: selected.length,
    reveal: {
      primary_arm: primaryArm,
      opponent_arm: opponentArm,
      overall: tallyOf(wins, ties, losses),
      by_family,
      judge_comparison: {
        judge_wins: jWins,
        judge_ties: jTies,
        judge_losses: jLosses,
        judged_total: judgedTotal,
        judge_win_rate: judgedTotal > 0 ? Math.round(((jWins + 0.5 * jTies) / judgedTotal) * 100) : null,
        agreement: agree,
        agreement_total: agreeTotal,
      },
      matchups,
      rows,
    },
  };
}
