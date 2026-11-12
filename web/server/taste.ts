// Taste and style queues. The narrowing rule here is the twin of
// personalised_agents/taste/narrowing.py; both pass tests/fixtures/taste_vectors.json.
import { existsSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { loadEffectiveDecisions } from "./store";

export const SETTLE_MIN = 6;
export const SETTLE_LEAD = 4;
export const HOLDOUT_EVERY = 5;
export const AXES = ["length", "format", "order", "tone", "caveats"];
const DECIDED = new Set(["a", "b", "neither"]);

export interface PoolPair {
  pair_id: string;
  axis: string;
  question: string;
  a_side: string;
  a_text: string;
  b_side: string;
  b_text: string;
  holdout: boolean;
}

const decisionsPath = (dataDir: string) => join(dataDir, "decisions.jsonl");

export function readPool(dataDir: string): PoolPair[] {
  const path = join(dataDir, "taste", "pool.jsonl");
  if (!existsSync(path)) return [];
  const pool: PoolPair[] = [];
  try {
    for (const line of readFileSync(path, "utf8").split("\n")) {
      if (!line.trim()) continue;
      const p = JSON.parse(line);
      if (typeof p?.pair_id !== "string" || typeof p?.axis !== "string") return [];
      pool.push({
        pair_id: p.pair_id, axis: p.axis, question: String(p.question ?? ""),
        a_side: String(p.a_side ?? ""), a_text: String(p.a_text ?? ""),
        b_side: String(p.b_side ?? ""), b_text: String(p.b_text ?? ""),
        holdout: Boolean(p.holdout),
      });
    }
  } catch {
    return [];
  }
  return pool;
}

const axisPairs = (pool: PoolPair[], axis: string) => pool.filter((p) => p.axis === axis && !p.holdout);
const isDecided = (verdicts: Map<string, string>, p: PoolPair) => DECIDED.has(verdicts.get(p.pair_id) ?? "");

function chosenSide(p: PoolPair, verdict: string): string | null {
  if (verdict === "a") return p.a_side;
  if (verdict === "b") return p.b_side;
  return null;
}

function axisState(pairs: PoolPair[], verdicts: Map<string, string>): string {
  const counts = new Map<string, number>();
  for (const p of pairs) {
    const side = chosenSide(p, verdicts.get(p.pair_id) ?? "");
    if (side !== null) counts.set(side, (counts.get(side) ?? 0) + 1);
  }
  let total = 0;
  let leader = "";
  let best = 0;
  for (const [side, n] of counts) {
    total += n;
    if (n > best) {
      best = n;
      leader = side;
    }
  }
  if (total >= SETTLE_MIN && counts.size > 0 && 2 * best - total >= SETTLE_LEAD) return leader;
  if (pairs.every((p) => isDecided(verdicts, p))) return "capped";
  return "open";
}

export function axisStates(pool: PoolPair[], verdicts: Map<string, string>): Record<string, string> {
  const out: Record<string, string> = {};
  for (const axis of AXES) {
    if (pool.some((p) => p.axis === axis)) out[axis] = axisState(axisPairs(pool, axis), verdicts);
  }
  return out;
}

export function openPairs(pool: PoolPair[], verdicts: Map<string, string>): PoolPair[] {
  const states = axisStates(pool, verdicts);
  const decidedIn = (axis: string) => axisPairs(pool, axis).filter((p) => isDecided(verdicts, p)).length;
  const openAxes = AXES.filter((a) => states[a] === "open").sort((x, y) => decidedIn(x) - decidedIn(y));
  const columns = openAxes.map((a) => axisPairs(pool, a).filter((p) => !isDecided(verdicts, p)));
  const narrowing: PoolPair[] = [];
  const rows = Math.max(0, ...columns.map((c) => c.length));
  for (let row = 0; row < rows; row++) for (const col of columns) if (row < col.length) narrowing.push(col[row]);
  const held = pool.filter((p) => p.holdout && !isDecided(verdicts, p));

  const k = pool.filter((p) => isDecided(verdicts, p)).length;
  const out: PoolPair[] = [];
  let i = 0;
  while (narrowing.length || held.length) {
    if (held.length && (k + i) % HOLDOUT_EVERY === HOLDOUT_EVERY - 1) out.push(held.shift()!);
    else if (narrowing.length) out.push(narrowing.shift()!);
    else out.push(held.shift()!);
    i += 1;
  }
  return out;
}

export function tasteQueue(dataDir: string) {
  const pool = readPool(dataDir);
  const effective = loadEffectiveDecisions(decisionsPath(dataDir));
  const verdicts = new Map<string, string>();
  for (const p of pool) {
    const d = effective.get(p.pair_id);
    if (d && d.mode === "taste" && DECIDED.has(d.verdict)) verdicts.set(p.pair_id, d.verdict);
  }
  const items = openPairs(pool, verdicts).map((p) => ({
    item_id: p.pair_id, question: p.question, a: p.a_text, b: p.b_text,
  }));
  const decided = verdicts.size;
  return { items, decided, total: decided + items.length };
}

export function styleQueue(dataDir: string) {
  const path = join(dataDir, "taste", "profile.json");
  const empty = { items: [] as { item_id: string; text: string; axes: Record<string, string> }[], decided: 0, total: 0 };
  if (!existsSync(path)) return empty;
  let profile: any;
  try {
    profile = JSON.parse(readFileSync(path, "utf8"));
  } catch {
    return empty;
  }
  if (typeof profile?.profile_id !== "string" || typeof profile?.text !== "string") return empty;
  const d = loadEffectiveDecisions(decisionsPath(dataDir)).get(profile.profile_id);
  if (d && d.mode === "style") return { items: [], decided: 1, total: 1 };
  const axes = profile.axes && typeof profile.axes === "object" ? profile.axes : {};
  return { items: [{ item_id: profile.profile_id, text: profile.text, axes }], decided: 0, total: 1 };
}
