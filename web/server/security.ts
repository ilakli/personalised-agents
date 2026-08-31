// The curation spec's three server-security requirements live here and in
// index.ts (which binds 127.0.0.1). Host check defeats DNS rebinding; the
// per-session token gates every /api route.
import { timingSafeEqual } from "node:crypto";
import type { MiddlewareHandler } from "hono";

const ALLOWED_HOSTS = new Set(["127.0.0.1", "localhost"]);

export function hostGuard(): MiddlewareHandler {
  return async (c, next) => {
    const host = (c.req.header("host") ?? "").toLowerCase().replace(/:\d+$/, "");
    if (!ALLOWED_HOSTS.has(host)) return c.text("forbidden host", 403);
    await next();
  };
}

function safeEqual(a: string, b: string): boolean {
  const bufA = Buffer.from(a, "utf8");
  const bufB = Buffer.from(b, "utf8");
  return bufA.length === bufB.length && timingSafeEqual(bufA, bufB);
}

export function tokenGuard(token: string): MiddlewareHandler {
  if (!token) throw new Error("tokenGuard requires a non-empty token");
  return async (c, next) => {
    const presented = c.req.header("x-curate-token") ?? c.req.query("token") ?? "";
    if (!safeEqual(presented, token)) return c.text("missing or invalid token", 401);
    await next();
  };
}
