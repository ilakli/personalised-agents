import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, describe, expect, it } from "vitest";
import { makeApp } from "../server/app";

const TOKEN = "arena-test-token";
const EVAL_HASH = "a".repeat(64);
const FT_FP = "1".repeat(64);
const GPT_FP = "2".repeat(64);

const dirs: string[] = [];
function tempData(): string {
  const dir = mkdtempSync(join(tmpdir(), "pa-arena-"));
  dirs.push(dir);
  return dir;
}

afterEach(() => {
  while (dirs.length) rmSync(dirs.pop()!, { recursive: true, force: true });
});

function seedEval(dir: string, count = 24) {
  const evalDir = join(dir, "eval");
  mkdirSync(evalDir, { recursive: true });
  const families = ["advice", "decision", "honesty", "restraint"];
  const items = [];
  const answers = [];
  const judgments = [];

  for (let i = 0; i < count; i++) {
    const fam = families[i % families.length];
    const id = `${fam}-${String(i).padStart(2, "0")}`;
    items.push({ id, family: fam, prompt: `Question ${i} (${fam})?` });
    answers.push(
      JSON.stringify({
        evalset: EVAL_HASH,
        item: id,
        arm: "finetuned",
        fingerprint: FT_FP,
        text: `Finetuned answer for ${id}`,
      }),
      JSON.stringify({
        evalset: EVAL_HASH,
        item: id,
        arm: "gpt",
        fingerprint: GPT_FP,
        text: `GPT answer for ${id}`,
      }),
    );
    judgments.push(
      JSON.stringify({
        kind: "battle",
        evalset: EVAL_HASH,
        item: id,
        invalid: false,
        first: { arm: "finetuned", fingerprint: FT_FP },
        second: { arm: "gpt", fingerprint: GPT_FP },
        verdict: { overall: "2" },
      }),
    );
  }

  writeFileSync(join(evalDir, "evalset.json"), JSON.stringify({ items }), "utf8");
  writeFileSync(join(evalDir, "answers.jsonl"), answers.join("\n") + "\n", "utf8");
  writeFileSync(join(evalDir, "judgments.jsonl"), judgments.join("\n") + "\n", "utf8");
}

function getQueue(app: ReturnType<typeof makeApp>, pair?: string) {
  const qs = pair ? `?pair=${encodeURIComponent(pair)}` : "";
  return app.request(`http://127.0.0.1/api/queue/arena${qs}`, {
    headers: { Host: "127.0.0.1", "X-Curate-Token": TOKEN },
  });
}

function postDecision(app: ReturnType<typeof makeApp>, item_id: string, verdict: string) {
  return app.request("http://127.0.0.1/api/decisions", {
    method: "POST",
    headers: {
      Host: "127.0.0.1",
      "X-Curate-Token": TOKEN,
      "Content-Type": "application/json",
    },
    body: JSON.stringify({
      decisions: [{ item_id, mode: "arena", verdict, ts: "2026-12-09T12:00:00Z" }],
    }),
  });
}

describe("blind human arena API", () => {
  it("returns empty queue when eval data is absent", async () => {
    const app = makeApp({ dataDir: tempData(), token: TOKEN });
    const res = await getQueue(app);
    expect(res.status).toBe(200);
    expect(await res.json()).toEqual({ items: [], decided: 0, total: 0, reveal: null });
  });

  it("caps at 20 questions, hides arm names while voting, and reveals scorecard with judge comparison when done", async () => {
    const dir = tempData();
    seedEval(dir, 24);
    const app = makeApp({ dataDir: dir, token: TOKEN });

    const first = await (await getQueue(app)).json();
    expect(first.total).toBe(20);
    expect(first.decided).toBe(0);
    expect(first.items).toHaveLength(20);
    expect(first.reveal).toBeNull();

    // Verify strict blindness: no arm/model metadata on undecided items
    for (const item of first.items) {
      expect(Object.keys(item).sort()).toEqual(["a", "b", "family", "item_id", "question"]);
    }

    // Vote so we always pick the finetuned answer (identifying by test fixture text)
    for (const item of first.items) {
      const verdict = item.a.startsWith("Finetuned") ? "a" : "b";
      const res = await postDecision(app, item.item_id, verdict);
      expect(res.status).toBe(200);
    }

    const done = await (await getQueue(app)).json();
    expect(done.items).toHaveLength(0);
    expect(done.decided).toBe(20);
    expect(done.reveal).not.toBeNull();
    expect(done.reveal.primary_arm).toBe("finetuned");
    expect(done.reveal.opponent_arm).toBe("gpt");
    expect(done.reveal.overall).toEqual({ wins: 20, ties: 0, losses: 0, total: 20, win_rate: 100 });
    expect(done.reveal.judge_comparison.judge_losses).toBe(20);
    expect(done.reveal.judge_comparison.agreement).toBe(0);
    expect(done.reveal.rows).toHaveLength(20);
    expect(done.reveal.matchups).toEqual([
      { pair: "finetuned:gpt", label: "finetuned vs gpt", decided: 20, total: 20, complete: true, win_rate: 100 },
    ]);
  });

  it("falls back to cheatsheet vs base when finetuned is absent and supports ?pair= switching", async () => {
    const dir = tempData();
    const evalDir = join(dir, "eval");
    mkdirSync(evalDir, { recursive: true });
    const items = [
      { id: "advice-00", family: "advice", prompt: "Q0?" },
      { id: "decision-00", family: "decision", prompt: "Q1?" },
    ];
    const answers = items.flatMap((it) => [
      JSON.stringify({ evalset: EVAL_HASH, item: it.id, arm: "cheatsheet", fingerprint: "c".repeat(64), text: "CS answer" }),
      JSON.stringify({ evalset: EVAL_HASH, item: it.id, arm: "base", fingerprint: "b".repeat(64), text: "Base answer" }),
      JSON.stringify({ evalset: EVAL_HASH, item: it.id, arm: "gpt", fingerprint: GPT_FP, text: "GPT answer" }),
    ]);
    writeFileSync(join(evalDir, "evalset.json"), JSON.stringify({ items }), "utf8");
    writeFileSync(join(evalDir, "answers.jsonl"), answers.join("\n") + "\n", "utf8");

    const app = makeApp({ dataDir: dir, token: TOKEN });
    const basePair = await (await getQueue(app)).json();
    expect(basePair.total).toBe(2);
    for (const item of basePair.items) {
      const pick = item.a === "CS answer" ? "a" : "b";
      await postDecision(app, item.item_id, pick);
    }
    const revealed = await (await getQueue(app)).json();
    expect(revealed.reveal.primary_arm).toBe("cheatsheet");
    expect(revealed.reveal.opponent_arm).toBe("base");
    expect(revealed.reveal.overall.win_rate).toBe(100);
    expect(revealed.reveal.matchups.map((m: { pair: string }) => m.pair)).toEqual([
      "cheatsheet:base",
      "cheatsheet:gpt",
    ]);

    const switched = await (await getQueue(app, "cheatsheet:gpt")).json();
    expect(switched.decided).toBe(0);
    expect(switched.items).toHaveLength(2);
    expect(switched.reveal).toBeNull();
  });
});
