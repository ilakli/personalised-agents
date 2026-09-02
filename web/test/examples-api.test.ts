import { mkdirSync, mkdtempSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { beforeEach, describe, expect, test } from "vitest";
import { makeApp } from "../server/app";
import { examplesQueue } from "../server/queue";
import { appendDecision, loadEffectiveDecisions } from "../server/store";

const TOKEN = "sekret";
let dataDir: string;

const req = (path: string, init: RequestInit = {}) =>
  new Request(`http://127.0.0.1${path}`, {
    ...init,
    headers: { Host: "127.0.0.1", "X-Curate-Token": TOKEN, ...(init.headers ?? {}) },
  });

// ids chosen so the sample rule is controlled: parseInt(first8,16)%20===0 only for "00000000..."
const FLAGGED_ID = "1".repeat(64);
const SAMPLED_ID = "0".repeat(64);
const UNSAMPLED_ID = "3".repeat(64);

function candidate(id: string, flags: string[]) {
  return {
    candidate_id: id, example_type: "recall",
    messages: [
      { role: "user", content: "what did I read?" },
      { role: "assistant", content: "A page." },
    ],
    grounding: ["aa"], flags, auto_accept: flags.length === 0,
  };
}

beforeEach(() => {
  dataDir = mkdtempSync(join(tmpdir(), "curate-ex-"));
  writeFileSync(
    join(dataDir, "sft_candidates.jsonl"),
    [candidate(FLAGGED_ID, ["short-answer"]), candidate(SAMPLED_ID, []), candidate(UNSAMPLED_ID, [])]
      .map((c) => JSON.stringify(c))
      .join("\n") + "\n",
  );
});

describe("examplesQueue", () => {
  test("flagged first, then the 5% audit sample; unsampled unflagged excluded", () => {
    const queue = examplesQueue(dataDir);
    expect(queue.items.map((i: any) => i.item_id)).toEqual([FLAGGED_ID, SAMPLED_ID]);
    expect(queue.total).toBe(2);
    expect(queue.items[0].flags).toEqual(["short-answer"]);
    expect(queue.items[0].grounding_count).toBe(1);
  });

  test("decisions remove items and build the reason tally", () => {
    appendDecision(join(dataDir, "decisions.jsonl"), {
      item_id: FLAGGED_ID, mode: "examples", verdict: "reject",
      ts: "2026-09-01T00:00:00+00:00", reason: "generic: too bland",
    });
    const queue = examplesQueue(dataDir);
    expect(queue.items.map((i: any) => i.item_id)).toEqual([SAMPLED_ID]);
    expect(queue.decided).toBe(1);
    expect(queue.reason_tally).toEqual({ generic: 1 });
  });
});

describe("examples decision validation", () => {
  const post = (app: ReturnType<typeof makeApp>, body: unknown) =>
    app.request(
      req("/api/decisions", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      }),
    );

  const base = {
    item_id: FLAGGED_ID, mode: "examples", ts: "2026-09-01T00:00:00+00:00",
  };

  test("queue route responds", async () => {
    const app = makeApp({ dataDir, token: TOKEN });
    expect((await app.request(req("/api/queue/examples"))).status).toBe(200);
  });

  test("edit requires payload.messages; reject requires a coded reason", async () => {
    const app = makeApp({ dataDir, token: TOKEN });
    expect((await post(app, { decisions: [{ ...base, verdict: "edit" }] })).status).toBe(400);
    expect(
      (await post(app, {
        decisions: [{ ...base, verdict: "edit", payload: { messages: [{ role: "user", content: "q" }, { role: "assistant", content: "a" }] } }],
      })).status,
    ).toBe(200);
    expect((await post(app, { decisions: [{ ...base, verdict: "reject" }] })).status).toBe(400);
    expect((await post(app, { decisions: [{ ...base, verdict: "reject", reason: "nonsense-code" }] })).status).toBe(400);
    expect((await post(app, { decisions: [{ ...base, verdict: "reject", reason: "wrong-tone: too formal" }] })).status).toBe(200);
  });

  test("edit payload and reject reason are persisted", async () => {
    const app = makeApp({ dataDir, token: TOKEN });
    await post(app, {
      decisions: [{ ...base, verdict: "reject", reason: "hallucinated" }],
    });
    const stored = loadEffectiveDecisions(join(dataDir, "decisions.jsonl"));
    expect(stored.get(FLAGGED_ID)?.reason).toBe("hallucinated");
  });

  test("domains mode still rejects examples-only verdicts", async () => {
    const app = makeApp({ dataDir, token: TOKEN });
    expect(
      (await post(app, { decisions: [{ ...base, mode: "domains", verdict: "edit", payload: { messages: [{ role: "user", content: "q" }] } }] })).status,
    ).toBe(400);
  });

  test("edit payload messages are stripped to role/content, dropping extra keys", async () => {
    const app = makeApp({ dataDir, token: TOKEN });
    await post(app, {
      decisions: [{
        ...base, verdict: "edit",
        payload: {
          messages: [
            { role: "user", content: "q", hidden: "smuggled", extra: 1 },
            { role: "assistant", content: "a", secret: true },
          ],
          untouched: "also smuggled at the payload level",
        },
      }],
    });
    const stored = loadEffectiveDecisions(join(dataDir, "decisions.jsonl"));
    const payload = stored.get(FLAGGED_ID)?.payload as { messages: Record<string, unknown>[] };
    expect(Object.keys(payload)).toEqual(["messages"]);
    expect(payload.messages).toEqual([
      { role: "user", content: "q" },
      { role: "assistant", content: "a" },
    ]);
  });
});
