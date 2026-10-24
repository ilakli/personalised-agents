import { mkdtempSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { beforeEach, describe, expect, test } from "vitest";
import { makeApp } from "../server/app";
import { makeStatusProvider, runCommand } from "../server/pipeline";

const TOKEN = "sekret";
let dataDir: string;

const req = (path: string, headers: Record<string, string> = {}) =>
  new Request(`http://127.0.0.1${path}`, {
    headers: { Host: "127.0.0.1", "X-Curate-Token": TOKEN, ...headers },
  });

beforeEach(() => {
  dataDir = mkdtempSync(join(tmpdir(), "curate-pipeline-"));
});

describe("GET /api/pipeline", () => {
  test("returns the status provider's JSON", async () => {
    const app = makeApp({ dataDir, token: TOKEN, pipeline: async () => ({ version: 1, next: { kind: "done" } }) });
    const res = await app.request(req("/api/pipeline"));
    expect(res.status).toBe(200);
    expect(await res.json()).toEqual({ version: 1, next: { kind: "done" } });
  });

  test("a failing status is a 500 with its message", async () => {
    const app = makeApp({
      dataDir, token: TOKEN,
      pipeline: async () => { throw new Error("status failed (exit 1): boom"); },
    });
    const res = await app.request(req("/api/pipeline"));
    expect(res.status).toBe(500);
    expect((await res.json()).error).toContain("boom");
  });

  test("without a status provider it is 503", async () => {
    const res = await makeApp({ dataDir, token: TOKEN }).request(req("/api/pipeline"));
    expect(res.status).toBe(503);
  });

  test("pipeline and keys routes need the token and an allowed host", async () => {
    const app = makeApp({ dataDir, token: TOKEN, pipeline: async () => ({}) });
    for (const path of ["/api/pipeline", "/api/keys"]) {
      const noToken = new Request(`http://127.0.0.1${path}`, { headers: { Host: "127.0.0.1" } });
      expect((await app.request(noToken)).status).toBe(401);
      expect((await app.request(req(path, { Host: "evil.example.com" }))).status).toBe(403);
    }
  });
});

describe("GET /api/keys", () => {
  test("keys report presence only", async () => {
    const app = makeApp({
      dataDir, token: TOKEN,
      env: { ANTHROPIC_API_KEY: "sk-ant-SECRET", OPENAI_API_KEY: "   " },
    });
    const text = await (await app.request(req("/api/keys"))).text();
    expect(JSON.parse(text)).toEqual({ anthropic: "env", together: null, openai: null });
    expect(text).not.toContain("SECRET");
  });
});

describe("status provider", () => {
  test("runs python -m personalised_agents.cli status --json in the repo root", async () => {
    const calls: unknown[] = [];
    const provider = makeStatusProvider({
      python: "/venv/bin/python", repoRoot: "/repo", env: { A: "1" },
      run: async (cmd, args, options) => {
        calls.push({ cmd, args, options });
        return { code: 0, stdout: '{"version":1}', stderr: "" };
      },
    });
    expect(await provider()).toEqual({ version: 1 });
    expect(calls).toEqual([{
      cmd: "/venv/bin/python",
      args: ["-m", "personalised_agents.cli", "status", "--json"],
      options: { cwd: "/repo", env: { A: "1" } },
    }]);
  });

  test("a non-zero exit rejects with the end of stderr", async () => {
    const provider = makeStatusProvider({
      python: "py", repoRoot: "/repo",
      run: async () => ({ code: 1, stdout: "", stderr: "Traceback\n...\nKeyError: 'x'\n" }),
    });
    await expect(provider()).rejects.toThrow(/exit 1.*KeyError: 'x'/);
  });

  test("a failure reports only the last stderr line, not a traceback caret line", async () => {
    const stderr = "Traceback (most recent call last):\n  File \"x.py\", line 1\n    json.loads(s)\n    ^^^^^^^^^^^^^\njson.decoder.JSONDecodeError: Expecting value\n";
    const provider = makeStatusProvider({
      python: "py", repoRoot: "/repo",
      run: async () => ({ code: 1, stdout: "", stderr }),
    });
    await expect(provider()).rejects.toThrow("status failed (exit 1): json.decoder.JSONDecodeError: Expecting value");
    await expect(provider()).rejects.not.toThrow(/\^/);
  });

  test("a status that prints nothing is a readable error", async () => {
    const provider = makeStatusProvider({
      python: "py", repoRoot: "/repo",
      run: async () => ({ code: 0, stdout: "", stderr: "" }),
    });
    await expect(provider()).rejects.toThrow("status printed nothing (exit 0)");
  });

  test("runCommand captures a real process's output and exit code", async () => {
    const result = await runCommand(
      process.execPath,
      ["-e", "process.stdout.write('ok'); process.stderr.write('warn'); process.exit(3)"],
      { cwd: tmpdir(), env: process.env },
    );
    expect(result).toEqual({ code: 3, stdout: "ok", stderr: "warn" });
  });
});
