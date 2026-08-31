import { Hono } from "hono";
import { serveStatic } from "@hono/node-server/serve-static";
import { join } from "node:path";
import { domainsQueue, pagesQueue } from "./queue";
import { hostGuard, tokenGuard } from "./security";
import { appendDecision, type Decision } from "./store";

const MODES = new Set(["domains", "pages"]);
const VERDICTS = new Set(["keep", "veto", "undecided"]);
const HEX64 = /^[0-9a-f]{64}$/;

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
    const body = await c.req.json().catch(() => null);
    const decisions = body?.decisions;
    if (!Array.isArray(decisions) || decisions.length === 0 || !decisions.every(validDecision)) {
      return c.text("invalid decisions payload", 400);
    }
    const path = join(dataDir, "decisions.jsonl");
    for (const decision of decisions) appendDecision(path, decision);
    return c.json({ appended: decisions.length });
  });

  if (distDir) {
    app.use("*", serveStatic({ root: distDir }));
  }
  return app;
}
