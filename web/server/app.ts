import { Hono } from "hono";
import { serveStatic } from "@hono/node-server/serve-static";
import { join } from "node:path";
import { domainsQueue, pagesQueue } from "./queue";
import { hostGuard, tokenGuard } from "./security";
import { appendDecision, type Decision } from "./store";

const MODES = new Set(["domains", "pages"]);
const VERDICTS = new Set(["keep", "veto", "undecided"]);
const HEX64 = /^[0-9a-f]{64}$/;
const MAX_BODY_BYTES = 1_000_000;
const MAX_BATCH_SIZE = 500;

function validDecision(d: unknown): d is Decision {
  if (typeof d !== "object" || d === null) return false;
  const x = d as Record<string, unknown>;
  return (
    typeof x.item_id === "string" && HEX64.test(x.item_id) &&
    typeof x.mode === "string" && MODES.has(x.mode) &&
    typeof x.verdict === "string" && VERDICTS.has(x.verdict) &&
    typeof x.ts === "string" && !Number.isNaN(Date.parse(x.ts))
  );
}

export function makeApp(options: { dataDir: string; token: string; distDir?: string }): Hono {
  const { dataDir, token, distDir } = options;
  const app = new Hono();
  app.use("*", hostGuard());
  app.use("/api/*", tokenGuard(token));

  app.get("/api/health", (c) => c.json({ ok: true }));

  app.get("/api/queue/:mode", (c) => {
    const mode = c.req.param("mode");
    if (mode === "domains") return c.json(domainsQueue(dataDir));
    if (mode === "pages") return c.json(pagesQueue(dataDir));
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
      appendDecision(path, {
        item_id: d.item_id,
        mode: d.mode,
        verdict: d.verdict,
        ts: d.ts,
        payload: d.payload ?? null,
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
