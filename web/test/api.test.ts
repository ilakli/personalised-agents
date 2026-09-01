import { mkdirSync, mkdtempSync, readFileSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { beforeEach, describe, expect, test } from "vitest";
import { makeApp } from "../server/app";
import { appendDecision, domainItemId, itemId, loadEffectiveDecisions } from "../server/store";

const TOKEN = "sekret";
let dataDir: string;

const req = (path: string, init: RequestInit = {}) =>
  new Request(`http://127.0.0.1${path}`, {
    ...init,
    headers: { Host: "127.0.0.1", "X-Curate-Token": TOKEN, ...(init.headers ?? {}) },
  });

function seed() {
  dataDir = mkdtempSync(join(tmpdir(), "curate-data-"));
  mkdirSync(join(dataDir, "review"), { recursive: true });
  writeFileSync(
    join(dataDir, "review", "candidate_domains.json"),
    JSON.stringify({
      generated_at: "2026-08-31T00:00:00+00:00",
      domains: [
        { domain: "docs.example.com", visit_count: 100, url_count: 10 },
        { domain: "example.org", visit_count: 5, url_count: 2 },
      ],
    }),
  );
  const pagesDir = join(dataDir, "corpus", "pages");
  mkdirSync(pagesDir, { recursive: true });
  const page = {
    url: "https://docs.example.com/a", title: "A", domain: "docs.example.com",
    text: "t", status: "ok", fetched_at: "2026-08-31T00:00:00+00:00",
    visit_count: 3, total_dwell_seconds: 60, score: 180, summary: "S",
  };
  writeFileSync(join(pagesDir, "aaaa.json"), JSON.stringify(page));
}

beforeEach(seed);

describe("GET /api/queue/domains", () => {
  test("lists undecided candidates in file order with counts", async () => {
    const app = makeApp({ dataDir, token: TOKEN });
    const res = await app.request(req("/api/queue/domains"));
    expect(res.status).toBe(200);
    const body = await res.json();
    expect(body.total).toBe(2);
    expect(body.decided).toBe(0);
    expect(body.items.map((i: any) => i.domain)).toEqual(["docs.example.com", "example.org"]);
    expect(body.items[0].item_id).toBe(domainItemId("docs.example.com"));
  });

  test("decided domains leave the queue but count", async () => {
    appendDecision(join(dataDir, "decisions.jsonl"), {
      item_id: domainItemId("docs.example.com"),
      mode: "domains", verdict: "keep", ts: "2026-08-31T00:00:00+00:00",
    });
    const app = makeApp({ dataDir, token: TOKEN });
    const body = await (await app.request(req("/api/queue/domains"))).json();
    expect(body.decided).toBe(1);
    expect(body.items.map((i: any) => i.domain)).toEqual(["example.org"]);
  });
});

describe("GET /api/queue/pages", () => {
  test("only pages in kept domains appear", async () => {
    const app = makeApp({ dataDir, token: TOKEN });
    let body = await (await app.request(req("/api/queue/pages"))).json();
    expect(body.items).toEqual([]); // nothing kept yet
    appendDecision(join(dataDir, "decisions.jsonl"), {
      item_id: domainItemId("docs.example.com"),
      mode: "domains", verdict: "keep", ts: "2026-08-31T00:00:00+00:00",
    });
    body = await (await app.request(req("/api/queue/pages"))).json();
    expect(body.items.length).toBe(1);
    expect(body.items[0].item_id).toBe(itemId({ type: "page", url: "https://docs.example.com/a" }));
  });
});

describe("POST /api/decisions", () => {
  test("appends valid batches", async () => {
    const app = makeApp({ dataDir, token: TOKEN });
    const res = await app.request(
      req("/api/decisions", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          decisions: [
            {
              item_id: domainItemId("example.org"),
              mode: "domains", verdict: "veto", ts: "2026-08-31T01:00:00+00:00",
            },
          ],
        }),
      }),
    );
    expect(res.status).toBe(200);
    expect((await res.json()).appended).toBe(1);
    const effective = loadEffectiveDecisions(join(dataDir, "decisions.jsonl"));
    expect(effective.get(domainItemId("example.org"))?.verdict).toBe("veto");
  });

  test("rejects invalid verdicts and malformed ids without appending", async () => {
    const app = makeApp({ dataDir, token: TOKEN });
    for (const bad of [
      { item_id: "zz", mode: "domains", verdict: "keep", ts: "2026-08-31T01:00:00+00:00" },
      { item_id: domainItemId("example.org"), mode: "domains", verdict: "maybe", ts: "x" },
      { item_id: domainItemId("example.org"), mode: "chat", verdict: "keep", ts: "2026-08-31T01:00:00+00:00" },
    ]) {
      const res = await app.request(
        req("/api/decisions", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ decisions: [bad] }),
        }),
      );
      expect(res.status).toBe(400);
    }
    expect(loadEffectiveDecisions(join(dataDir, "decisions.jsonl")).size).toBe(0);
  });

  test("strips extra keys from the persisted line", async () => {
    const app = makeApp({ dataDir, token: TOKEN });
    const res = await app.request(
      req("/api/decisions", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          decisions: [
            {
              item_id: domainItemId("example.org"),
              mode: "domains",
              verdict: "keep",
              ts: "2026-08-31T01:00:00+00:00",
              evil: "payload",
            },
          ],
        }),
      }),
    );
    expect(res.status).toBe(200);
    const raw = readFileSync(join(dataDir, "decisions.jsonl"), "utf8").trim();
    const persisted = JSON.parse(raw);
    expect(Object.keys(persisted).sort()).toEqual(
      ["item_id", "mode", "payload", "reason", "ts", "verdict"].sort(),
    );
    expect(persisted.evil).toBeUndefined();
  });

  test("rejects a batch over 500 decisions without appending", async () => {
    const app = makeApp({ dataDir, token: TOKEN });
    const decisions = Array.from({ length: 501 }, (_, i) => ({
      item_id: domainItemId(`extra-${i}.example`),
      mode: "domains",
      verdict: "keep",
      ts: "2026-08-31T01:00:00+00:00",
    }));
    const res = await app.request(
      req("/api/decisions", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ decisions }),
      }),
    );
    expect(res.status).toBe(400);
    expect(loadEffectiveDecisions(join(dataDir, "decisions.jsonl")).size).toBe(0);
  });

  test("rejects a request body over 1MB without appending", async () => {
    const app = makeApp({ dataDir, token: TOKEN });
    const bulky = "x".repeat(1_100_000);
    const res = await app.request(
      req("/api/decisions", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          decisions: [
            {
              item_id: domainItemId("example.org"),
              mode: "domains",
              verdict: "keep",
              ts: "2026-08-31T01:00:00+00:00",
              reason: bulky,
            },
          ],
        }),
      }),
    );
    expect(res.status).toBe(413);
    expect(loadEffectiveDecisions(join(dataDir, "decisions.jsonl")).size).toBe(0);
  });
});

test("unknown mode 404s; health is open to token holders", async () => {
  const app = makeApp({ dataDir, token: TOKEN });
  expect((await app.request(req("/api/queue/examples"))).status).toBe(404);
  expect((await app.request(req("/api/health"))).status).toBe(200);
});
