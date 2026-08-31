import { Hono } from "hono";
import { describe, expect, test } from "vitest";
import { hostGuard, tokenGuard } from "../server/security";

function makeApp(token = "sekret") {
  const app = new Hono();
  app.use("*", hostGuard());
  app.use("/api/*", tokenGuard(token));
  app.get("/api/ping", (c) => c.json({ ok: true }));
  app.get("/", (c) => c.text("home"));
  return app;
}

const withHost = (host: string, path: string, headers: Record<string, string> = {}) =>
  new Request(`http://${host}${path}`, { headers: { Host: host, ...headers } });

describe("hostGuard", () => {
  test("allows 127.0.0.1 and localhost, with or without port", async () => {
    const app = makeApp();
    for (const host of ["127.0.0.1", "127.0.0.1:8787", "localhost:5173"]) {
      expect((await app.request(withHost(host, "/"))).status).toBe(200);
    }
  });

  test("rejects any other host (DNS rebinding)", async () => {
    const app = makeApp();
    const res = await app.request(withHost("evil.example.com", "/"));
    expect(res.status).toBe(403);
  });

  test("rejects host with trailing malicious domain after port", async () => {
    const app = makeApp();
    const res = await app.request(new Request("http://127.0.0.1/", { headers: { Host: "127.0.0.1:8787:evil.com" } }));
    expect(res.status).toBe(403);
  });
});

describe("tokenGuard", () => {
  test("api requires the token", async () => {
    const app = makeApp();
    expect((await app.request(withHost("127.0.0.1", "/api/ping"))).status).toBe(401);
  });

  test("token accepted via header and via query", async () => {
    const app = makeApp();
    const h = await app.request(withHost("127.0.0.1", "/api/ping", { "X-Curate-Token": "sekret" }));
    expect(h.status).toBe(200);
    const q = await app.request(withHost("127.0.0.1", "/api/ping?token=sekret"));
    expect(q.status).toBe(200);
  });

  test("wrong token rejected; static path unaffected", async () => {
    const app = makeApp();
    const bad = await app.request(withHost("127.0.0.1", "/api/ping", { "X-Curate-Token": "nope" }));
    expect(bad.status).toBe(401);
    expect((await app.request(withHost("127.0.0.1", "/"))).status).toBe(200);
  });

  test("tokenGuard throws when initialized with empty token", () => {
    expect(() => tokenGuard("")).toThrow();
  });
});
