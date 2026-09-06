import { mkdirSync, mkdtempSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { beforeEach, describe, expect, test } from "vitest";
import { domainsQueue, examplesQueue, intentQueue, pagesQueue } from "../server/queue";
import { appendDecision, domainItemId } from "../server/store";

let dataDir: string;

function seed() {
  dataDir = mkdtempSync(join(tmpdir(), "curate-queue-"));
  mkdirSync(join(dataDir, "review"), { recursive: true });
  writeFileSync(
    join(dataDir, "review", "candidate_domains.json"),
    JSON.stringify({
      generated_at: "2026-08-31T00:00:00+00:00",
      domains: [{ domain: "docs.example.com", visit_count: 100, url_count: 10 }],
    }),
  );
  mkdirSync(join(dataDir, "corpus", "pages"), { recursive: true });
}

beforeEach(seed);

function keepDomain() {
  appendDecision(join(dataDir, "decisions.jsonl"), {
    item_id: domainItemId("docs.example.com"),
    mode: "domains",
    verdict: "keep",
    ts: "2026-08-31T00:00:00+00:00",
  });
}

function writePage(name: string, overrides: Record<string, unknown> = {}) {
  const page = {
    url: `https://docs.example.com/${name}`,
    title: name,
    domain: "docs.example.com",
    text: "t",
    status: "ok",
    fetched_at: "2026-08-31T00:00:00+00:00",
    visit_count: 3,
    total_dwell_seconds: 60,
    score: 1,
    summary: "S",
    ...overrides,
  };
  writeFileSync(join(dataDir, "corpus", "pages", `${name}.json`), JSON.stringify(page));
}

describe("pagesQueue page tiebreak (M3)", () => {
  test("ties on score are ordered by codepoint compare, not locale compare", () => {
    keepDomain();
    // "b" vs "a" (locale-independent) plus an uppercase/lowercase pair whose
    // ordering differs between localeCompare and codepoint compare.
    writePage("b-page", { url: "https://docs.example.com/b" });
    writePage("a-page", { url: "https://docs.example.com/a" });
    writePage("upper", { url: "https://docs.example.com/B" });
    const { items } = pagesQueue(dataDir);
    const urls = items.map((i) => i.url);
    // Codepoint order: uppercase letters sort before lowercase letters.
    expect(urls).toEqual([
      "https://docs.example.com/B",
      "https://docs.example.com/a",
      "https://docs.example.com/b",
    ]);
  });
});

describe("pagesQueue content-less pages (M8)", () => {
  test("a degraded, summary-less page is excluded from items and total", () => {
    keepDomain();
    writePage("good");
    writePage("degraded", { summary: null, text: null, status: "error" });
    const { items, total } = pagesQueue(dataDir);
    expect(items.map((i) => i.title)).toEqual(["good"]);
    expect(total).toBe(1);
  });

  test("a summary-less page still included when status is ok", () => {
    keepDomain();
    writePage("ok-no-summary", { summary: null, status: "ok" });
    const { items, total } = pagesQueue(dataDir);
    expect(items.map((i) => i.title)).toEqual(["ok-no-summary"]);
    expect(total).toBe(1);
  });
});

describe("examplesQueue reason_tally (M5)", () => {
  function writeCandidate(id: string) {
    writeFileSync(
      join(dataDir, "sft_candidates.jsonl"),
      JSON.stringify({
        candidate_id: id,
        example_type: "recall",
        messages: [
          { role: "user", content: "q" },
          { role: "assistant", content: "a" },
        ],
        grounding: ["aa"],
        flags: [],
      }) + "\n",
    );
  }

  test("a reject decision for an id absent from sft_candidates.jsonl is not tallied", () => {
    writeCandidate("1".repeat(64));
    appendDecision(join(dataDir, "decisions.jsonl"), {
      item_id: "2".repeat(64),
      mode: "examples",
      verdict: "reject",
      ts: "2026-08-31T00:00:00+00:00",
      reason: "generic: stale candidate",
    });
    const { reason_tally } = examplesQueue(dataDir);
    expect(reason_tally).toEqual({});
  });

  test("a reject decision for an id present in the candidates file is still tallied", () => {
    const id = "1".repeat(64);
    writeCandidate(id);
    appendDecision(join(dataDir, "decisions.jsonl"), {
      item_id: id,
      mode: "examples",
      verdict: "reject",
      ts: "2026-08-31T00:00:00+00:00",
      reason: "generic: too bland",
    });
    const { reason_tally } = examplesQueue(dataDir);
    expect(reason_tally).toEqual({ generic: 1 });
  });
});

describe("malformed candidate_domains.json (M12)", () => {
  test("domainsQueue treats a file lacking a domains array as empty instead of throwing", () => {
    writeFileSync(join(dataDir, "review", "candidate_domains.json"), JSON.stringify({}));
    expect(() => domainsQueue(dataDir)).not.toThrow();
    expect(domainsQueue(dataDir)).toEqual({ items: [], decided: 0, total: 0 });
  });

  test("pagesQueue tolerates the same malformed file", () => {
    writeFileSync(join(dataDir, "review", "candidate_domains.json"), JSON.stringify({}));
    writePage("orphan");
    expect(() => pagesQueue(dataDir)).not.toThrow();
    expect(pagesQueue(dataDir)).toEqual({ items: [], decided: 0, total: 0 });
  });
});

describe("intentQueue", () => {
  function writeIntent(records: object[]) {
    mkdirSync(join(dataDir, "corpus"), { recursive: true });
    writeFileSync(
      join(dataDir, "corpus", "intent.jsonl"),
      records.map((r) => JSON.stringify(r)).join("\n") + "\n",
    );
  }
  const rec = (id: string, kind = "cluster", cluster_id: number | null = 0) => ({
    intent_id: id, kind, cluster_id, label: "Guides", active: true, since: "2026-06",
    stage: "exploring", narrative: "You keep reading guides [repeat visits].",
    evidence_tags: ["repeat visits"],
  });

  test("missing file yields an empty queue", () => {
    expect(intentQueue(dataDir)).toEqual({ items: [], decided: 0, total: 0 });
  });

  test("records become items in file order; intent decisions count as decided", () => {
    writeIntent([rec("1".repeat(64)), rec("2".repeat(64), "global", null)]);
    appendDecision(join(dataDir, "decisions.jsonl"), {
      item_id: "1".repeat(64), mode: "intent", verdict: "keep", ts: "2026-09-01T00:00:00+00:00",
    });
    const queue = intentQueue(dataDir);
    expect(queue.items.map((i) => i.item_id)).toEqual(["2".repeat(64)]);
    expect(queue.items[0].kind).toBe("global");
    expect(queue.items[0].evidence_tags).toEqual(["repeat visits"]);
    expect(queue.decided).toBe(1);
    expect(queue.total).toBe(2);
  });

  test("a decision in another mode does not decide an intent record", () => {
    writeIntent([rec("1".repeat(64))]);
    appendDecision(join(dataDir, "decisions.jsonl"), {
      item_id: "1".repeat(64), mode: "examples", verdict: "keep", ts: "2026-09-01T00:00:00+00:00",
    });
    expect(intentQueue(dataDir).items.length).toBe(1);
  });

  test("a malformed line is skipped rather than throwing", () => {
    mkdirSync(join(dataDir, "corpus"), { recursive: true });
    writeFileSync(
      join(dataDir, "corpus", "intent.jsonl"),
      `${JSON.stringify(rec("1".repeat(64)))}\nnot json\n`,
    );
    const queue = intentQueue(dataDir);
    expect(queue.items.length).toBe(1);
    expect(queue.total).toBe(1);
  });
});
