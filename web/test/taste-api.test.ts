import { mkdirSync, mkdtempSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { beforeEach, describe, expect, test } from "vitest";
import { makeApp } from "../server/app";
import { appendDecision, loadEffectiveDecisions } from "../server/store";

const TOKEN = "sekret";
const NOW = "2026-11-12T10:00:00Z";
const ID1 = "1".repeat(64);
const ID2 = "2".repeat(64);
const ID3 = "3".repeat(64);
let dataDir: string;
let app: ReturnType<typeof makeApp>;

const req = (path: string, init: RequestInit = {}) =>
  new Request(`http://127.0.0.1${path}`, {
    ...init,
    headers: { Host: "127.0.0.1", "X-Curate-Token": TOKEN, ...(init.headers ?? {}) },
  });
const post = (body: unknown) =>
  req("/api/decisions", {
    method: "POST",
    body: JSON.stringify(body),
    headers: { "Content-Type": "application/json" },
  });

function pair(id: string, holdout: boolean) {
  return {
    pair_id: id, axis: "length", question: `Q${id[0]}?`,
    a_side: "short", a_text: "Short.", b_side: "detailed", b_text: "Long answer.", holdout,
  };
}

beforeEach(() => {
  dataDir = mkdtempSync(join(tmpdir(), "curate-taste-"));
  mkdirSync(join(dataDir, "taste"));
  writeFileSync(
    join(dataDir, "taste", "pool.jsonl"),
    [pair(ID1, false), pair(ID2, false), pair(ID3, true)].map((p) => JSON.stringify(p)).join("\n") + "\n",
  );
  app = makeApp({ dataDir, token: TOKEN });
});

describe("taste api", () => {
  test("the queue is blind: no axis or side names reach the browser", async () => {
    const body = await (await app.request(req("/api/queue/taste"))).json();
    expect(Object.keys(body.items[0]).sort()).toEqual(["a", "b", "item_id", "question"]);
    expect(body).toMatchObject({ decided: 0, total: 3 });
  });

  test("a pick is stored and leaves the queue", async () => {
    const res = await app.request(post({ decisions: [{ item_id: ID1, mode: "taste", verdict: "a", ts: NOW }] }));
    expect(res.status).toBe(200);
    const body = await (await app.request(req("/api/queue/taste"))).json();
    expect(body.items.map((i: any) => i.item_id)).not.toContain(ID1);
    expect(body.decided).toBe(1);
  });

  test("neither needs the base answer and a non-empty text, and stores only those", async () => {
    for (const payload of [undefined, { base: "c", text: "x" }, { base: "a", text: "  " }]) {
      const bad = await app.request(post({ decisions: [{ item_id: ID1, mode: "taste", verdict: "neither", ts: NOW, payload }] }));
      expect(bad.status).toBe(400);
    }
    await app.request(post({ decisions: [{ item_id: ID1, mode: "taste", verdict: "neither", ts: NOW,
      payload: { base: "a", text: "Mine.", extra: "dropped" } }] }));
    const stored = loadEffectiveDecisions(join(dataDir, "decisions.jsonl")).get(ID1)!;
    expect(stored.payload).toEqual({ base: "a", text: "Mine." });
  });

  test("undecided puts a pair back", async () => {
    await app.request(post({ decisions: [{ item_id: ID1, mode: "taste", verdict: "a", ts: NOW }] }));
    await app.request(post({ decisions: [{ item_id: ID1, mode: "taste", verdict: "undecided", ts: "2026-11-12T10:01:00Z" }] }));
    const body = await (await app.request(req("/api/queue/taste"))).json();
    expect(body.items.map((i: any) => i.item_id)).toContain(ID1);
    expect(body.decided).toBe(0);
  });

  test("decisions for pairs no longer in the pool are ignored", async () => {
    appendDecision(join(dataDir, "decisions.jsonl"), { item_id: "9".repeat(64), mode: "taste", verdict: "a", ts: NOW });
    const body = await (await app.request(req("/api/queue/taste"))).json();
    expect(body).toMatchObject({ decided: 0, total: 3 });
  });

  test("a missing or damaged pool is an empty queue, not an error", async () => {
    writeFileSync(join(dataDir, "taste", "pool.jsonl"), "{not json\n");
    const res = await app.request(req("/api/queue/taste"));
    expect(res.status).toBe(200);
    expect(await res.json()).toEqual({ items: [], decided: 0, total: 0 });
  });

  test("the style queue serves the stored profile until it is decided", async () => {
    writeFileSync(join(dataDir, "taste", "profile.json"),
      JSON.stringify({ profile_id: "a".repeat(64), axes: { length: "short" }, text: "Keep answers short." }));
    let body = await (await app.request(req("/api/queue/style"))).json();
    expect(body.items).toEqual([{ item_id: "a".repeat(64), text: "Keep answers short.", axes: { length: "short" } }]);
    const empty = await app.request(post({ decisions: [{ item_id: "a".repeat(64), mode: "style", verdict: "edit", ts: NOW, payload: { text: " " } }] }));
    expect(empty.status).toBe(400);
    await app.request(post({ decisions: [{ item_id: "a".repeat(64), mode: "style", verdict: "edit", ts: NOW, payload: { text: "Short, plain." } }] }));
    body = await (await app.request(req("/api/queue/style"))).json();
    expect(body).toMatchObject({ items: [], decided: 1, total: 1 });
  });

  test("taste and style reject each other's verdicts", async () => {
    for (const d of [{ mode: "taste", verdict: "keep" }, { mode: "style", verdict: "a" }, { mode: "style", verdict: "reject" }]) {
      const res = await app.request(post({ decisions: [{ item_id: ID1, ts: NOW, ...d }] }));
      expect(res.status).toBe(400);
    }
  });
});
