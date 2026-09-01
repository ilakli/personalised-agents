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
