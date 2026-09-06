import { mkdirSync, mkdtempSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { beforeEach, describe, expect, test } from "vitest";
import { makeApp } from "../server/app";
import { loadEffectiveDecisions } from "../server/store";

const TOKEN = "sekret";
const ID = "5".repeat(64);
let dataDir: string;

const req = (path: string, init: RequestInit = {}) =>
  new Request(`http://127.0.0.1${path}`, {
    ...init,
    headers: { Host: "127.0.0.1", "X-Curate-Token": TOKEN, ...(init.headers ?? {}) },
  });

beforeEach(() => {
  dataDir = mkdtempSync(join(tmpdir(), "curate-intent-"));
  mkdirSync(join(dataDir, "corpus"), { recursive: true });
  writeFileSync(
    join(dataDir, "corpus", "intent.jsonl"),
    JSON.stringify({
      intent_id: ID, kind: "cluster", cluster_id: 0, label: "Guides", active: true, since: "2026-06",
      stage: "exploring", narrative: "You keep reading guides [repeat visits].", evidence_tags: ["repeat visits"],
    }) + "\n",
  );
});

describe("intent decisions", () => {
  const post = (app: ReturnType<typeof makeApp>, body: unknown) =>
    app.request(req("/api/decisions", {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
    }));
  const base = { item_id: ID, mode: "intent", ts: "2026-09-01T00:00:00+00:00" };

  test("queue route responds with the record", async () => {
    const app = makeApp({ dataDir, token: TOKEN });
    const res = await app.request(req("/api/queue/intent"));
    expect(res.status).toBe(200);
    expect((await res.json()).items[0].label).toBe("Guides");
  });

  test("keep and reject (no reason needed) are accepted; veto is not", async () => {
    const app = makeApp({ dataDir, token: TOKEN });
    expect((await post(app, { decisions: [{ ...base, verdict: "keep" }] })).status).toBe(200);
    expect((await post(app, { decisions: [{ ...base, verdict: "reject" }] })).status).toBe(200);
    expect((await post(app, { decisions: [{ ...base, verdict: "veto" }] })).status).toBe(400);
  });

  test("edit requires a non-empty narrative and is persisted stripped", async () => {
    const app = makeApp({ dataDir, token: TOKEN });
    expect((await post(app, { decisions: [{ ...base, verdict: "edit" }] })).status).toBe(400);
    expect((await post(app, { decisions: [{ ...base, verdict: "edit", payload: { narrative: "   " } }] })).status).toBe(400);
    expect((await post(app, { decisions: [{ ...base, verdict: "edit", payload: { messages: [] } }] })).status).toBe(400);
    expect(
      (await post(app, { decisions: [{ ...base, verdict: "edit", payload: { narrative: "Edited.", smuggled: 1 } }] })).status,
    ).toBe(200);
    const stored = loadEffectiveDecisions(join(dataDir, "decisions.jsonl"));
    expect(stored.get(ID)?.payload).toEqual({ narrative: "Edited." });
  });

  test("examples mode still requires a coded reject reason", async () => {
    const app = makeApp({ dataDir, token: TOKEN });
    expect((await post(app, { decisions: [{ ...base, mode: "examples", verdict: "reject" }] })).status).toBe(400);
  });
});
