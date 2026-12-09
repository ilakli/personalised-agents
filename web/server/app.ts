import { Hono } from "hono";
import { serveStatic } from "@hono/node-server/serve-static";
import { join } from "node:path";
import { arenaQueue } from "./arena";
import { domainsQueue, examplesQueue, intentQueue, pagesQueue } from "./queue";
import { styleQueue, tasteQueue } from "./taste";
import { keyPresence } from "./keys";
import { hostGuard, tokenGuard } from "./security";
import { appendDecision, type Decision } from "./store";

const REVIEW_VERDICTS: Record<string, Set<string>> = {
  domains: new Set(["keep", "veto", "undecided"]),
  pages: new Set(["keep", "veto", "undecided"]),
  examples: new Set(["keep", "edit", "reject", "undecided"]),
  intent: new Set(["keep", "edit", "reject", "undecided"]),
  taste: new Set(["a", "b", "neither", "undecided"]),
  style: new Set(["keep", "edit", "undecided"]),
  arena: new Set(["a", "b", "tie", "undecided"]),
};
const nonBlank = (v: unknown): v is string => typeof v === "string" && v.trim().length > 0;
const REASON_CODES = new Set(["hallucinated", "generic", "wrong-tone", "bad-grounding", "other"]);
const HEX64 = /^[0-9a-f]{64}$/;
const MAX_BODY_BYTES = 1_000_000;
const MAX_BATCH_SIZE = 500;

function validDecision(d: unknown): d is Decision {
  if (typeof d !== "object" || d === null) return false;
  const x = d as Record<string, unknown>;
  const basic =
    typeof x.item_id === "string" && HEX64.test(x.item_id) &&
    typeof x.mode === "string" && x.mode in REVIEW_VERDICTS &&
    typeof x.verdict === "string" && REVIEW_VERDICTS[x.mode].has(x.verdict) &&
    typeof x.ts === "string" && !Number.isNaN(Date.parse(x.ts));
  if (!basic) return false;
  if (x.mode === "taste" && x.verdict === "neither") {
    const p = x.payload as Record<string, unknown> | undefined | null;
    return (p?.base === "a" || p?.base === "b") && nonBlank(p?.text);
  }
  if (x.verdict === "edit") {
    const payload = x.payload as Record<string, unknown> | undefined;
    if (x.mode === "style") return nonBlank(payload?.text);
    if (x.mode === "intent") {
      return typeof payload?.narrative === "string" && payload.narrative.trim().length > 0;
    }
    const messages = payload?.messages;
    return (
      Array.isArray(messages) && messages.length > 0 &&
      messages.every(
        (m) => typeof m === "object" && m !== null &&
          typeof (m as Record<string, unknown>).role === "string" &&
          typeof (m as Record<string, unknown>).content === "string",
      )
    );
  }
  if (x.verdict === "reject") {
    if (x.mode === "intent") return x.reason === undefined || x.reason === null || typeof x.reason === "string";
    if (typeof x.reason !== "string" || !x.reason.trim()) return false;
    return REASON_CODES.has(x.reason.split(":")[0].trim());
  }
  return true;
}

export function makeApp(options: {
  dataDir: string;
  token: string;
  distDir?: string;
  pipeline?: () => Promise<unknown>;
  env?: NodeJS.ProcessEnv;
}): Hono {
  const { dataDir, token, distDir, pipeline, env } = options;
  const app = new Hono();
  app.use("*", hostGuard());
  app.use("/api/*", tokenGuard(token));

  app.get("/api/health", (c) => c.json({ ok: true }));

  app.get("/api/pipeline", async (c) => {
    if (!pipeline) return c.json({ error: "pipeline status is not available in this server" }, 503);
    try {
      return c.json(await pipeline());
    } catch (error) {
      return c.json({ error: (error as Error).message }, 500);
    }
  });

  app.get("/api/keys", (c) => c.json(keyPresence(env ?? process.env)));

  app.get("/api/queue/:mode", (c) => {
    const mode = c.req.param("mode");
    if (mode === "domains") return c.json(domainsQueue(dataDir));
    if (mode === "pages") return c.json(pagesQueue(dataDir));
    if (mode === "examples") return c.json(examplesQueue(dataDir));
    if (mode === "intent") return c.json(intentQueue(dataDir));
    if (mode === "taste") return c.json(tasteQueue(dataDir));
    if (mode === "style") return c.json(styleQueue(dataDir));
    if (mode === "arena") return c.json(arenaQueue(dataDir, c.req.query("pair")));
    return c.text("unknown mode", 404);
  });

  app.post("/api/decisions", async (c) => {
    const raw = await c.req.text().catch(() => "");
    if (Buffer.byteLength(raw, "utf8") > MAX_BODY_BYTES) {
      return c.text("payload too large", 413);
    }
    let body: unknown = null;
    try {
      body = raw ? JSON.parse(raw) : null;
    } catch {
      body = null;
    }
    const decisions = (body as { decisions?: unknown } | null)?.decisions;
    if (!Array.isArray(decisions) || decisions.length === 0) {
      return c.text("invalid decisions payload", 400);
    }
    if (decisions.length > MAX_BATCH_SIZE) {
      return c.text("too many decisions in one batch", 400);
    }
    if (!decisions.every(validDecision)) {
      return c.text("invalid decisions payload", 400);
    }
    const path = join(dataDir, "decisions.jsonl");
    for (const d of decisions) {
      const p = d.payload as Record<string, string> | null | undefined;
      const payload = d.mode === "taste" || d.mode === "style"
        ? d.mode === "taste" && d.verdict === "neither" ? { base: p!.base, text: p!.text }
          : d.mode === "style" && d.verdict === "edit" ? { text: p!.text }
          : null
        : d.verdict === "edit"
        ? d.mode === "intent"
          ? { narrative: (d.payload as { narrative: string }).narrative }
          : {
              messages: (d.payload as { messages: { role: string; content: string }[] }).messages.map(
                (m) => ({ role: m.role, content: m.content }),
              ),
            }
        : d.payload ?? null;
      appendDecision(path, {
        item_id: d.item_id,
        mode: d.mode,
        verdict: d.verdict,
        ts: d.ts,
        payload,
        reason: d.reason ?? null,
      });
    }
    return c.json({ appended: decisions.length });
  });

  if (distDir) {
    app.use("*", serveStatic({ root: distDir }));
  }
  return app;
}
