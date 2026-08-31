// The TypeScript twin of personalised_agents/curate/store.py. Hashing and
// folding MUST stay byte-identical to the Python side; both suites assert
// against tests/fixtures/decision_vectors.json. Identity-payload keys are
// ASCII by project constraint, so JS and Python key sorts agree.
import { createHash } from "node:crypto";
import { appendFileSync, existsSync, mkdirSync, readFileSync } from "node:fs";
import { dirname } from "node:path";

type Json = string | number | boolean | null | Json[] | { [key: string]: Json };

function normalize(value: unknown): Json {
  if (typeof value === "string") return value.normalize("NFC");
  if (typeof value === "boolean" || value === null) return value as Json;
  if (typeof value === "number") {
    if (!Number.isInteger(value)) {
      throw new Error("floats are not allowed in identity payloads");
    }
    return value;
  }
  if (Array.isArray(value)) return value.map(normalize);
  if (typeof value === "object" && value !== undefined) {
    const out: { [key: string]: Json } = {};
    const pairs: Array<[string, string]> = Object.keys(value as object).map(
      (k) => [k, k.normalize("NFC")]
    );
    pairs.sort((a, b) => (a[1] < b[1] ? -1 : a[1] > b[1] ? 1 : 0));
    for (const [origKey, nfcKey] of pairs) {
      out[nfcKey] = normalize((value as Record<string, unknown>)[origKey]);
    }
    return out;
  }
  throw new Error(`unsupported type in identity payload: ${typeof value}`);
}

export function canonicalJson(payload: unknown): string {
  return JSON.stringify(normalize(payload));
}

export function itemId(payload: object): string {
  return createHash("sha256").update(canonicalJson(payload), "utf8").digest("hex");
}

export function domainItemId(domain: string): string {
  return itemId({ type: "domain", domain: domain.toLowerCase() });
}

export interface Decision {
  item_id: string;
  mode: string;
  verdict: string;
  ts: string;
  payload?: object | null;
  reason?: string | null;
}

export function appendDecision(path: string, decision: Decision): void {
  mkdirSync(dirname(path), { recursive: true });
  appendFileSync(path, JSON.stringify(decision) + "\n", "utf8");
}

export function loadEffectiveDecisions(path: string): Map<string, Decision> {
  const effective = new Map<string, Decision>();
  if (!existsSync(path)) return effective;
  for (const line of readFileSync(path, "utf8").split("\n")) {
    const trimmed = line.trim();
    if (!trimmed) continue;
    const decision = JSON.parse(trimmed) as Decision;
    if (decision.verdict === "undecided") effective.delete(decision.item_id);
    else effective.set(decision.item_id, decision);
  }
  return effective;
}
