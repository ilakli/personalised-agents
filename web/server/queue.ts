// Queue builders: artifacts minus effective decisions. Recomputed per
// request — resumability falls out for free.
import { existsSync, readFileSync, readdirSync } from "node:fs";
import { join } from "node:path";
import { domainItemId, itemId, loadEffectiveDecisions } from "./store";

export interface DomainItem {
  item_id: string;
  domain: string;
  visit_count: number;
  url_count: number;
}

export interface PageItem {
  item_id: string;
  url: string;
  title: string;
  domain: string;
  summary: string | null;
  score: number;
}

const decisionsPath = (dataDir: string) => join(dataDir, "decisions.jsonl");

// Tolerates a malformed candidate_domains.json (missing or non-array
// `domains`) by treating it as empty rather than throwing.
function readCandidateDomains(
  path: string,
): { domain: string; visit_count: number; url_count: number }[] {
  const parsed = JSON.parse(readFileSync(path, "utf8"));
  return Array.isArray(parsed?.domains) ? parsed.domains : [];
}

export function domainsQueue(dataDir: string) {
  const candidatesPath = join(dataDir, "review", "candidate_domains.json");
  if (!existsSync(candidatesPath)) return { items: [], decided: 0, total: 0 };
  const candidates = readCandidateDomains(candidatesPath);
  const effective = loadEffectiveDecisions(decisionsPath(dataDir));

  const items: DomainItem[] = [];
  let decided = 0;
  for (const candidate of candidates) {
    const id = domainItemId(candidate.domain);
    const decision = effective.get(id);
    if (decision && decision.mode === "domains") decided += 1;
    else items.push({ item_id: id, ...candidate });
  }
  return { items, decided, total: candidates.length };
}

export function pagesQueue(dataDir: string) {
  const pagesDir = join(dataDir, "corpus", "pages");
  if (!existsSync(pagesDir)) return { items: [], decided: 0, total: 0 };
  const effective = loadEffectiveDecisions(decisionsPath(dataDir));
  // Kept domains are resolved by re-hashing candidate domains — decisions
  // carry no domain payload, only content-addressed ids.
  const kept = new Set<string>();
  const candidatesPath = join(dataDir, "review", "candidate_domains.json");
  if (existsSync(candidatesPath)) {
    const candidates = readCandidateDomains(candidatesPath);
    for (const c of candidates) {
      const d = effective.get(domainItemId(c.domain));
      if (d && d.mode === "domains" && d.verdict === "keep") kept.add(c.domain);
    }
  }

  const items: PageItem[] = [];
  let decided = 0;
  let total = 0;
  for (const file of readdirSync(pagesDir).filter((f) => f.endsWith(".json"))) {
    const page = JSON.parse(readFileSync(join(pagesDir, file), "utf8"));
    if (!kept.has(page.domain)) continue;
    // Fetch-degraded pages can carry summary: null + text: null if a run
    // crashed between fetch and summarise; they have nothing to review.
    if (!page.summary && page.status !== "ok") continue;
    total += 1;
    const id = itemId({ type: "page", url: page.url });
    const decision = effective.get(id);
    if (decision && decision.mode === "pages") decided += 1;
    else {
      items.push({
        item_id: id, url: page.url, title: page.title,
        domain: page.domain, summary: page.summary ?? null, score: page.score,
      });
    }
  }
  items.sort((a, b) => b.score - a.score || (a.url < b.url ? -1 : a.url > b.url ? 1 : 0));
  return { items, decided, total };
}

export interface ExampleItem {
  item_id: string;
  example_type: string;
  messages: { role: string; content: string }[];
  grounding_count: number;
  flags: string[];
}

function inAuditSample(candidateId: string): boolean {
  return parseInt(candidateId.slice(0, 8), 16) % 20 === 0;
}

export function examplesQueue(dataDir: string) {
  const path = join(dataDir, "sft_candidates.jsonl");
  if (!existsSync(path)) return { items: [], decided: 0, total: 0, reason_tally: {} };
  const effective = loadEffectiveDecisions(decisionsPath(dataDir));

  // Tally only rejects whose candidate is still in the current file — a
  // decision for an id a since-regenerated candidates file no longer
  // contains must not inflate the tally.
  const candidateIds = new Set<string>();
  const flagged: ExampleItem[] = [];
  const sampled: ExampleItem[] = [];
  let decided = 0;
  for (const line of readFileSync(path, "utf8").split("\n")) {
    if (!line.trim()) continue;
    const c = JSON.parse(line);
    candidateIds.add(c.candidate_id);
    const decision = effective.get(c.candidate_id);
    if (decision && decision.mode === "examples") {
      decided += 1;
      continue;
    }
    const item: ExampleItem = {
      item_id: c.candidate_id, example_type: c.example_type,
      messages: c.messages, grounding_count: c.grounding.length, flags: c.flags,
    };
    if (c.flags.length > 0) flagged.push(item);
    else if (inAuditSample(c.candidate_id)) sampled.push(item);
  }

  const reason_tally: Record<string, number> = {};
  for (const [itemId, decision] of effective) {
    if (
      decision.mode === "examples" && decision.verdict === "reject" &&
      decision.reason && candidateIds.has(itemId)
    ) {
      const code = decision.reason.split(":")[0].trim();
      reason_tally[code] = (reason_tally[code] ?? 0) + 1;
    }
  }
  flagged.sort(
    (a, b) => b.flags.length - a.flags.length ||
      (a.item_id < b.item_id ? -1 : a.item_id > b.item_id ? 1 : 0),
  );
  const items = [...flagged, ...sampled];
  return { items, decided, total: items.length + decided, reason_tally };
}

export interface IntentItem {
  item_id: string;
  kind: string;
  cluster_id: number | null;
  label: string;
  active: boolean;
  since: string;
  stage: string;
  narrative: string;
  evidence_tags: string[];
}

export function intentQueue(dataDir: string) {
  const path = join(dataDir, "corpus", "intent.jsonl");
  if (!existsSync(path)) return { items: [] as IntentItem[], decided: 0, total: 0 };
  const effective = loadEffectiveDecisions(decisionsPath(dataDir));
  const items: IntentItem[] = [];
  let decided = 0;
  let total = 0;
  for (const line of readFileSync(path, "utf8").split("\n")) {
    if (!line.trim()) continue;
    let r: any;
    try {
      r = JSON.parse(line);
    } catch {
      continue;
    }
    total += 1;
    const decision = effective.get(r.intent_id);
    if (decision && decision.mode === "intent") {
      decided += 1;
      continue;
    }
    items.push({
      item_id: r.intent_id, kind: r.kind, cluster_id: r.cluster_id ?? null, label: r.label ?? "",
      active: Boolean(r.active), since: r.since ?? "", stage: r.stage ?? "",
      narrative: r.narrative ?? "", evidence_tags: Array.isArray(r.evidence_tags) ? r.evidence_tags : [],
    });
  }
  return { items, decided, total };
}
