# Curation App (Plan 3) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Ship `personalised-agents curate` — a local React web app served by a small TypeScript (Hono) server — with the domains mode (unblocking the mandatory review gate for real use) and the pages mode, plus the security middleware, the TS twin of the decisions store locked to the shared golden vectors, and the build-on-first-run Python CLI.

**Architecture:** One npm package in `web/` holds both halves: `web/server/` (Hono app factory + entry) reads pipeline artifacts from a `--data-dir`, serves the built UI, and appends to `decisions.jsonl` through a TypeScript store whose hashing/folding is locked byte-for-byte to the Python store via `tests/fixtures/decision_vectors.json`; `web/src/` is the React (Vite) UI with keyboard-driven review modes and a localStorage draft buffer. The Python `curate` CLI checks for node/npm, builds on first run, generates a session token, spawns the server on 127.0.0.1, and opens the browser. Vitest covers the TS side; pytest covers the Python side; neither suite requires the other's toolchain.

**Tech Stack:** TypeScript, Hono (server), React 18 + Vite (UI), vitest; Python stdlib for the CLI wrapper. Node/npm is a prerequisite for the curate stage only (build-on-first-run; no dist/ committed).

**Spec:** `docs/superpowers/specs/2026-08-30-curation-tool-design.md` (primary) and `docs/superpowers/specs/2026-08-30-personalised-agents-design.md` (amended Stage 2/privacy sections).

## Plan Series & Scope

Plan 3 of the series. **Scope ruling:** this plan ships the app foundation + domains + pages modes — the two modes whose input artifacts exist today. Examples mode lands with the synthesize/export plan (its input `sft_candidates.jsonl` doesn't exist yet); eval and chat modes land with the evaluate plan (they need trained arms). Each later plan adds its mode as a route + queue handler on this foundation.

**Pages-mode semantics ruling:** pages mode reviews the pages already in `data/corpus/pages/` (post-`--confirmed`). A page `veto` does not re-run enrich; it takes effect downstream — the synthesize stage (next plan) MUST exclude pages with an effective veto. This plan records the decisions; the exclusion contract is carried forward.

**Carried obligation (parked finding from plan 2):** the golden-vectors fixture's "decomposed café" entry is actually composed bytes. Task 1 fixes the fixture BEFORE any TS code is written against it.

## Global Constraints

- Secrets from env only; the curate stage needs no API keys at all. The session token is generated per run, passed via CLI arg/env to the server, never written to any file.
- `data/` stays gitignored; the server reads/writes only under the supplied `--data-dir`; tests use tmp dirs; no real domains in fixtures (`example.com`/`example.org`/`test.invalid` only).
- Server security (curation spec, binding): bind 127.0.0.1 only; reject any request whose Host header isn't `127.0.0.1[:port]` or `localhost[:port]`; require the per-session token on every `/api/*` request. Static assets are served without the token (they contain no user data) but behind the Host check.
- Decisions semantics (binding): append-only JSONL; effective verdict = last line per item_id; `undecided` clears; `item_id = sha256(canonical JSON)` with NFC-normalized strings, sorted keys, `,`/`:` separators, integers only (no floats). Identity-payload KEYS are always ASCII (project constraint, documented — avoids Python-vs-JS sort divergence on astral-plane code points).
- The TS and Python stores are locked by `tests/fixtures/decision_vectors.json` (`items` + `fold` arrays): both suites assert against the same file. Either drifting turns a test red.
- The review gate stays mandatory and fail-closed: the app only APPENDS decisions; enrich's explicit-keep resolution is untouched.
- No network calls in any test (localhost in-process app.request() calls in vitest are not network). Python tests never spawn node; vitest never spawns Python.
- Node/npm required for curate only; the CLI prints an actionable error naming them when missing. No built assets committed; `web/node_modules/` and `web/dist/` gitignored.

## File Structure

| File | Responsibility |
|------|----------------|
| `tests/fixtures/decision_vectors.json` (modify) | Add genuine NFD entry (Task 1) |
| `web/package.json`, `web/tsconfig.json`, `web/vite.config.ts`, `web/index.html` | Toolchain: build, test, dev proxy |
| `web/server/store.ts` | TS decisions store: canonicalJson, itemId, append, loadEffective |
| `web/server/security.ts` | Host-header + token middleware |
| `web/server/queue.ts` | Domains + pages queue builders from artifacts × effective decisions |
| `web/server/app.ts` | Hono app factory (injectable data dir + token) |
| `web/server/index.ts` | Entry: parse args/env, serve dist + app on 127.0.0.1 |
| `web/test/*.test.ts` | vitest: store (golden vectors), security, queue, api |
| `web/src/main.tsx`, `web/src/App.tsx` | Shell: token capture, mode routing, progress header |
| `web/src/api.ts` | Fetch wrapper carrying the token |
| `web/src/useReview.ts` | Shared review hook: queue, verdicts, draft buffer, batch flush, undo |
| `web/src/DomainsMode.tsx`, `web/src/PagesMode.tsx` | The two review UIs |
| `personalised_agents/curate/cli.py` | `curate` subcommand: node check, build-on-first-run, token, spawn, open |
| `personalised_agents/cli.py` (modify) | Register `curate` |
| `.gitignore`, `README.md`, `config.yaml` (modify) | node artifacts ignored; stage 3 docs; `curate:` knob section (port: 0 = auto) |
| `tests/test_curate_cli.py` | Python-side CLI unit tests (subprocess/browser mocked) |

---

### Task 1: Repair the golden vectors (carried obligation)

**Files:**
- Modify: `tests/fixtures/decision_vectors.json`
- Test: `tests/test_store.py` (add one test)

**Interfaces:**
- Consumes: `personalised_agents.curate.store.item_id`.
- Produces: a fixture entry whose payload domain is GENUINELY decomposed (NFD: `e` + U+0301, 17 chars) with the item_id equal to the composed spelling's id — the property the TS side must reproduce. The five original entries and the `fold` array stay byte-identical.

- [ ] **Step 1: Write the failing test**

Append to `tests/test_store.py`:

```python
def test_fixture_carries_a_genuinely_decomposed_domain():
    import unicodedata

    vectors = json.loads(VECTORS.read_text(encoding="utf-8"))
    composed = "café.example.org"
    decomposed = unicodedata.normalize("NFD", composed)
    assert composed != decomposed  # sanity: 16 vs 17 code points
    entries = [
        e for e in vectors["items"]
        if e["payload"].get("domain") == decomposed
        and e["payload"]["domain"] != composed
    ]
    assert len(entries) == 1, "fixture must hold one genuinely NFD domain payload"
    # NFC normalization makes it hash identically to the composed spelling.
    assert entries[0]["item_id"] == item_id({"type": "domain", "domain": composed})
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `uv run pytest tests/test_store.py::test_fixture_carries_a_genuinely_decomposed_domain -v`
Expected: FAIL — the existing "decomposed" entry is composed bytes, so `entries` is empty.

- [ ] **Step 3: Repair the fixture**

Replace the bogus entry (or add if the composed duplicate should stay — REPLACE it; a composed duplicate of item 2 carries no information) using explicit codepoints so no editor normalizes it away:

```bash
uv run python - <<'PY'
import json, unicodedata
from pathlib import Path
from personalised_agents.curate.store import item_id

path = Path("tests/fixtures/decision_vectors.json")
vectors = json.loads(path.read_text(encoding="utf-8"))
composed = "café.example.org"
decomposed = unicodedata.normalize("NFD", composed)
items = [e for e in vectors["items"]
         if not (e["payload"].get("domain") == composed and e["payload"].get("type") == "domain"
                 and vectors["items"].index(e) >= 5)]  # drop only the added-later duplicate, keep original entry 2
payload = {"type": "domain", "domain": decomposed}
items.append({"payload": payload, "item_id": item_id(payload)})
vectors["items"] = items
path.write_text(json.dumps(vectors, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
print("entries:", len(items), "| decomposed len:", len(decomposed))
PY
```

Note `ensure_ascii=True` for this rewrite: it forces `́` escapes into the file so the decomposition is visible and editor-proof. Verify with `git diff` that the five original payload/item_id pairs and the whole `fold` array survive byte-identically in meaning (they will re-serialize with \u escapes — that's fine and expected; the TEST is the contract, not the raw bytes).

- [ ] **Step 4: Run the tests to verify they pass**

Run: `uv run pytest tests/test_store.py -v`
Expected: PASS — all store tests including the new one and the existing golden/fold tests.

- [ ] **Step 5: Commit**

```bash
git add tests/fixtures/decision_vectors.json tests/test_store.py
git commit -m "fix: golden vectors carry a genuinely NFD domain payload"
```

---

### Task 2: Web scaffold

**Files:**
- Create: `web/package.json`, `web/tsconfig.json`, `web/vite.config.ts`, `web/index.html`, `web/src/main.tsx`, `web/src/App.tsx`, `web/test/smoke.test.ts`
- Modify: `.gitignore`

**Interfaces:**
- Consumes: nothing.
- Produces: `npm run build` → `web/dist/index.html` + assets; `npm test` runs vitest; `npm run dev` proxies `/api` to `http://127.0.0.1:8787`.

- [ ] **Step 1: Scaffold the package**

`web/package.json`:

```json
{
  "name": "personalised-agents-curate",
  "private": true,
  "version": "0.1.0",
  "type": "module",
  "scripts": {
    "dev": "vite",
    "build": "tsc --noEmit && vite build",
    "test": "vitest run",
    "serve": "tsx server/index.ts"
  },
  "dependencies": {
    "hono": "^4.6.0",
    "@hono/node-server": "^1.13.0",
    "react": "^18.3.0",
    "react-dom": "^18.3.0"
  },
  "devDependencies": {
    "@types/node": "^22.0.0",
    "@types/react": "^18.3.0",
    "@types/react-dom": "^18.3.0",
    "@vitejs/plugin-react": "^4.3.0",
    "jsdom": "^25.0.0",
    "tsx": "^4.19.0",
    "typescript": "^5.6.0",
    "vite": "^5.4.0",
    "vitest": "^2.1.0"
  }
}
```

`web/tsconfig.json`:

```json
{
  "compilerOptions": {
    "target": "ES2022",
    "module": "ESNext",
    "moduleResolution": "bundler",
    "jsx": "react-jsx",
    "strict": true,
    "skipLibCheck": true,
    "noEmit": true,
    "types": ["vite/client", "node"]
  },
  "include": ["src", "server", "test"]
}
```

`web/vite.config.ts`:

```ts
import react from "@vitejs/plugin-react";
import { defineConfig } from "vitest/config";

export default defineConfig({
  plugins: [react()],
  server: {
    proxy: { "/api": "http://127.0.0.1:8787" },
  },
  test: {
    environment: "node",
  },
});
```

`web/index.html`:

```html
<!doctype html>
<html lang="en">
  <head>
    <meta charset="utf-8" />
    <meta name="viewport" content="width=device-width, initial-scale=1" />
    <title>personalised-agents — curate</title>
  </head>
  <body>
    <div id="root"></div>
    <script type="module" src="/src/main.tsx"></script>
  </body>
</html>
```

`web/src/main.tsx`:

```tsx
import { createRoot } from "react-dom/client";
import { App } from "./App";

createRoot(document.getElementById("root")!).render(<App />);
```

`web/src/App.tsx` (placeholder until Task 7):

```tsx
export function App() {
  return <h1>curate</h1>;
}
```

`web/test/smoke.test.ts`:

```ts
import { expect, test } from "vitest";

test("toolchain runs", () => {
  expect(1 + 1).toBe(2);
});
```

Append to the repo root `.gitignore`:

```gitignore
node_modules/
web/dist/
```

- [ ] **Step 2: Install and verify**

Run: `cd web && npm install && npm test && npm run build && ls dist/index.html`
Expected: vitest 1 passed; build succeeds; `dist/index.html` exists.

- [ ] **Step 3: Confirm nothing generated is staged**

Run: `git status --short` — no `web/node_modules` or `web/dist` entries.

- [ ] **Step 4: Commit**

```bash
git add web/package.json web/package-lock.json web/tsconfig.json web/vite.config.ts web/index.html web/src web/test .gitignore
git commit -m "feat: curate web scaffold (vite + react + hono deps + vitest)"
```

---

### Task 3: TypeScript decisions store, locked to the golden vectors

**Files:**
- Create: `web/server/store.ts`
- Test: `web/test/store.test.ts`

**Interfaces:**
- Consumes: `tests/fixtures/decision_vectors.json` (read via relative path `../../tests/fixtures/decision_vectors.json` from `web/test/`).
- Produces:
  - `canonicalJson(payload: unknown): string` — NFC-normalizes every string (values AND keys), sorts keys, `,`/`:` separators, throws on non-integer numbers and unsupported types. Matches Python's `json.dumps(..., sort_keys=True, separators=(",",":"), ensure_ascii=False)` byte-for-byte for ASCII-keyed payloads.
  - `itemId(payload: object): string` — sha256 hex via `node:crypto`.
  - `domainItemId(domain: string): string`.
  - `Decision` type — `{ item_id: string; mode: string; verdict: string; ts: string; payload?: object | null; reason?: string | null }`.
  - `appendDecision(path: string, decision: Decision): void` — mkdir -p parent, append one JSON line (plain JSON, not canonical).
  - `loadEffectiveDecisions(path: string): Map<string, Decision>` — last-line-wins; `undecided` deletes; missing file → empty Map.

- [ ] **Step 1: Write the failing test**

`web/test/store.test.ts`:

```ts
import { mkdtempSync, readFileSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, test } from "vitest";
import {
  appendDecision,
  canonicalJson,
  domainItemId,
  itemId,
  loadEffectiveDecisions,
} from "../server/store";

const vectors = JSON.parse(
  readFileSync(
    fileURLToPath(new URL("../../tests/fixtures/decision_vectors.json", import.meta.url)),
    "utf8",
  ),
);

describe("canonicalJson", () => {
  test("sorts keys with tight separators", () => {
    expect(canonicalJson({ b: 1, a: [2, { d: "x", c: "y" }] })).toBe(
      '{"a":[2,{"c":"y","d":"x"}],"b":1}',
    );
  });

  test("NFC-normalizes strings", () => {
    const composed = "café";
    const decomposed = "café";
    expect(composed).not.toBe(decomposed);
    expect(canonicalJson({ k: composed })).toBe(canonicalJson({ k: decomposed }));
  });

  test("rejects non-integer numbers", () => {
    expect(() => canonicalJson({ score: 0.5 })).toThrow();
  });

  test("renders booleans as booleans", () => {
    expect(canonicalJson({ a: true, b: 1 })).toBe('{"a":true,"b":1}');
  });
});

describe("golden vectors (the Python/TS drift guard)", () => {
  test("every items entry hashes identically", () => {
    expect(vectors.items.length).toBeGreaterThanOrEqual(5);
    for (const entry of vectors.items) {
      expect(itemId(entry.payload)).toBe(entry.item_id);
    }
  });

  test("the NFD domain entry is genuinely decomposed and folds to the composed id", () => {
    const nfd = vectors.items.find(
      (e: any) => e.payload.domain && e.payload.domain !== e.payload.domain.normalize("NFC"),
    );
    expect(nfd).toBeDefined();
    expect(domainItemId(nfd.payload.domain.normalize("NFC"))).toBe(nfd.item_id);
  });

  test("fold cases reproduce Python's effective maps", () => {
    expect(vectors.fold.length).toBeGreaterThanOrEqual(3);
    for (const kase of vectors.fold) {
      const path = join(mkdtempSync(join(tmpdir(), "curate-")), "decisions.jsonl");
      writeFileSync(path, kase.lines.map((l: object) => JSON.stringify(l)).join("\n") + "\n");
      const effective = loadEffectiveDecisions(path);
      const got: Record<string, string> = {};
      for (const [id, d] of effective) got[id] = d.verdict;
      expect(got).toEqual(kase.effective);
    }
  });
});

describe("append + load", () => {
  const decision = (item_id: string, verdict: string) => ({
    item_id, mode: "domains", verdict, ts: "2026-08-31T00:00:00+00:00",
  });

  test("last write wins and undecided clears", () => {
    const path = join(mkdtempSync(join(tmpdir(), "curate-")), "nested", "d.jsonl");
    appendDecision(path, decision("aa", "keep"));
    appendDecision(path, decision("aa", "veto"));
    appendDecision(path, decision("bb", "keep"));
    appendDecision(path, decision("bb", "undecided"));
    const effective = loadEffectiveDecisions(path);
    expect(effective.get("aa")?.verdict).toBe("veto");
    expect(effective.has("bb")).toBe(false);
  });

  test("missing file is empty", () => {
    expect(loadEffectiveDecisions("/nonexistent/decisions.jsonl").size).toBe(0);
  });
});
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `cd web && npx vitest run test/store.test.ts`
Expected: FAIL — cannot resolve `../server/store`.

- [ ] **Step 3: Write the implementation**

`web/server/store.ts`:

```ts
// The TypeScript twin of personalised_agents/curate/store.py. Hashing and
// folding MUST stay byte-identical to the Python side; both suites assert
// against tests/fixtures/decision_vectors.json. Identity-payload keys are
// ASCII by project constraint, so JS and Python key sorts agree.
import { createHash } from "node:crypto";
import { appendFileSync, existsSync, mkdirSync, readFileSync } from "node:fs";
import { dirname } from "node:path";

type Json = string | number | boolean | null | Json[] | { [key: string]: Json };

function normalize(value: unknown): Json {
  if (typeof value === "string") return value.normalize("NFC");
  if (typeof value === "boolean" || value === null) return value as Json;
  if (typeof value === "number") {
    if (!Number.isInteger(value)) {
      throw new Error("floats are not allowed in identity payloads");
    }
    return value;
  }
  if (Array.isArray(value)) return value.map(normalize);
  if (typeof value === "object" && value !== undefined) {
    const out: { [key: string]: Json } = {};
    for (const key of Object.keys(value as object).map((k) => k.normalize("NFC")).sort()) {
      out[key] = normalize((value as Record<string, unknown>)[key]);
    }
    return out;
  }
  throw new Error(`unsupported type in identity payload: ${typeof value}`);
}

export function canonicalJson(payload: unknown): string {
  return JSON.stringify(normalize(payload));
}

export function itemId(payload: object): string {
  return createHash("sha256").update(canonicalJson(payload), "utf8").digest("hex");
}

export function domainItemId(domain: string): string {
  return itemId({ type: "domain", domain: domain.toLowerCase() });
}

export interface Decision {
  item_id: string;
  mode: string;
  verdict: string;
  ts: string;
  payload?: object | null;
  reason?: string | null;
}

export function appendDecision(path: string, decision: Decision): void {
  mkdirSync(dirname(path), { recursive: true });
  appendFileSync(path, JSON.stringify(decision) + "\n", "utf8");
}

export function loadEffectiveDecisions(path: string): Map<string, Decision> {
  const effective = new Map<string, Decision>();
  if (!existsSync(path)) return effective;
  for (const line of readFileSync(path, "utf8").split("\n")) {
    const trimmed = line.trim();
    if (!trimmed) continue;
    const decision = JSON.parse(trimmed) as Decision;
    if (decision.verdict === "undecided") effective.delete(decision.item_id);
    else effective.set(decision.item_id, decision);
  }
  return effective;
}
```

Caveat baked into the test: JSON.stringify sorts nothing itself — `normalize` builds objects with keys inserted in sorted order, and JS object key insertion order is preserved for string keys, which is what makes the output ordering deterministic. Python's `\uXXXX`-escaped fixture strings parse back to the same code points in both languages, so escaping differences in the FIXTURE never matter — only the canonical string fed to sha256 does, and both sides build it unescaped (`ensure_ascii=False` / plain JSON.stringify).

- [ ] **Step 4: Run the tests to verify they pass**

Run: `cd web && npx vitest run test/store.test.ts`
Expected: PASS, 8 tests — including all golden items and fold cases.

- [ ] **Step 5: Cross-check both suites**

Run: `uv run pytest tests/test_store.py -q && cd web && npm test`
Expected: both green — the drift guard now exists on both sides.

- [ ] **Step 6: Commit**

```bash
git add web/server/store.ts web/test/store.test.ts
git commit -m "feat: typescript decisions store locked to golden vectors"
```

---

### Task 4: Security middleware

**Files:**
- Create: `web/server/security.ts`
- Test: `web/test/security.test.ts`

**Interfaces:**
- Consumes: Hono types.
- Produces:
  - `hostGuard()` — Hono middleware: 403 unless the Host header (without port) is `127.0.0.1` or `localhost`.
  - `tokenGuard(token: string)` — middleware for `/api/*`: 401 unless `X-Curate-Token` header or `?token=` query equals the session token (constant-time compare via `crypto.timingSafeEqual` on equal-length buffers; plain length check first).

- [ ] **Step 1: Write the failing test**

`web/test/security.test.ts`:

```ts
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
});
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `cd web && npx vitest run test/security.test.ts`
Expected: FAIL — cannot resolve `../server/security`.

- [ ] **Step 3: Write the implementation**

`web/server/security.ts`:

```ts
// The curation spec's three server-security requirements live here and in
// index.ts (which binds 127.0.0.1). Host check defeats DNS rebinding; the
// per-session token gates every /api route.
import { timingSafeEqual } from "node:crypto";
import type { MiddlewareHandler } from "hono";

const ALLOWED_HOSTS = new Set(["127.0.0.1", "localhost"]);

export function hostGuard(): MiddlewareHandler {
  return async (c, next) => {
    const host = (c.req.header("host") ?? "").split(":")[0].toLowerCase();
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
  return async (c, next) => {
    const presented = c.req.header("x-curate-token") ?? c.req.query("token") ?? "";
    if (!safeEqual(presented, token)) return c.text("missing or invalid token", 401);
    await next();
  };
}
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `cd web && npx vitest run test/security.test.ts`
Expected: PASS, 5 tests.

- [ ] **Step 5: Commit**

```bash
git add web/server/security.ts web/test/security.test.ts
git commit -m "feat: host and token guards for the curate server"
```

---

### Task 5: Queues and the API

**Files:**
- Create: `web/server/queue.ts`, `web/server/app.ts`
- Test: `web/test/api.test.ts`

**Interfaces:**
- Consumes: `store.ts` (loadEffectiveDecisions, domainItemId, itemId, appendDecision), `security.ts`; artifacts `data/review/candidate_domains.json` and `data/corpus/pages/*.json` (shapes produced by the Python pipeline).
- Produces:
  - `queue.ts`: `domainsQueue(dataDir): { items: DomainItem[]; decided: number; total: number }` — candidates joined against effective decisions; undecided first (visit-weighted order preserved from the file), decided items excluded from `items` but counted. `DomainItem = { item_id, domain, visit_count, url_count }`. `pagesQueue(dataDir)` — page records (url, title, domain, summary, score, item_id from `{"type":"page","url":...}`) from `corpus/pages/*.json`, restricted to domains with an effective keep, score-descending, undecided only.
  - `app.ts`: `makeApp(options: { dataDir: string; token: string; distDir?: string }): Hono` — mounts guards; `GET /api/queue/:mode` (domains|pages → queue JSON; other → 404); `POST /api/decisions` accepting `{ decisions: Decision[] }` — validates each (item_id 64 hex; mode ∈ {domains,pages}; verdict ∈ {keep,veto,undecided}; ts ISO string) → 400 on any invalid, else appends all in order and returns `{ appended: n }`; `GET /api/health` → `{ ok: true }`. Static serving of distDir when provided (out of scope for tests; wired in Task 6).

- [ ] **Step 1: Write the failing test**

`web/test/api.test.ts`:

```ts
import { mkdirSync, mkdtempSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { beforeEach, describe, expect, test } from "vitest";
import { makeApp } from "../server/app";
import { appendDecision, domainItemId, itemId, loadEffectiveDecisions } from "../server/store";

const TOKEN = "sekret";
let dataDir: string;

const req = (path: string, init: RequestInit = {}) =>
  new Request(`http://127.0.0.1${path}`, {
    ...init,
    headers: { Host: "127.0.0.1", "X-Curate-Token": TOKEN, ...(init.headers ?? {}) },
  });

function seed() {
  dataDir = mkdtempSync(join(tmpdir(), "curate-data-"));
  mkdirSync(join(dataDir, "review"), { recursive: true });
  writeFileSync(
    join(dataDir, "review", "candidate_domains.json"),
    JSON.stringify({
      generated_at: "2026-08-31T00:00:00+00:00",
      domains: [
        { domain: "docs.example.com", visit_count: 100, url_count: 10 },
        { domain: "example.org", visit_count: 5, url_count: 2 },
      ],
    }),
  );
  const pagesDir = join(dataDir, "corpus", "pages");
  mkdirSync(pagesDir, { recursive: true });
  const page = {
    url: "https://docs.example.com/a", title: "A", domain: "docs.example.com",
    text: "t", status: "ok", fetched_at: "2026-08-31T00:00:00+00:00",
    visit_count: 3, total_dwell_seconds: 60, score: 180, summary: "S",
  };
  writeFileSync(join(pagesDir, "aaaa.json"), JSON.stringify(page));
}

beforeEach(seed);

describe("GET /api/queue/domains", () => {
  test("lists undecided candidates in file order with counts", async () => {
    const app = makeApp({ dataDir, token: TOKEN });
    const res = await app.request(req("/api/queue/domains"));
    expect(res.status).toBe(200);
    const body = await res.json();
    expect(body.total).toBe(2);
    expect(body.decided).toBe(0);
    expect(body.items.map((i: any) => i.domain)).toEqual(["docs.example.com", "example.org"]);
    expect(body.items[0].item_id).toBe(domainItemId("docs.example.com"));
  });

  test("decided domains leave the queue but count", async () => {
    appendDecision(join(dataDir, "decisions.jsonl"), {
      item_id: domainItemId("docs.example.com"),
      mode: "domains", verdict: "keep", ts: "2026-08-31T00:00:00+00:00",
    });
    const app = makeApp({ dataDir, token: TOKEN });
    const body = await (await app.request(req("/api/queue/domains"))).json();
    expect(body.decided).toBe(1);
    expect(body.items.map((i: any) => i.domain)).toEqual(["example.org"]);
  });
});

describe("GET /api/queue/pages", () => {
  test("only pages in kept domains appear", async () => {
    const app = makeApp({ dataDir, token: TOKEN });
    let body = await (await app.request(req("/api/queue/pages"))).json();
    expect(body.items).toEqual([]); // nothing kept yet
    appendDecision(join(dataDir, "decisions.jsonl"), {
      item_id: domainItemId("docs.example.com"),
      mode: "domains", verdict: "keep", ts: "2026-08-31T00:00:00+00:00",
    });
    body = await (await app.request(req("/api/queue/pages"))).json();
    expect(body.items.length).toBe(1);
    expect(body.items[0].item_id).toBe(itemId({ type: "page", url: "https://docs.example.com/a" }));
  });
});

describe("POST /api/decisions", () => {
  test("appends valid batches", async () => {
    const app = makeApp({ dataDir, token: TOKEN });
    const res = await app.request(
      req("/api/decisions", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          decisions: [
            {
              item_id: domainItemId("example.org"),
              mode: "domains", verdict: "veto", ts: "2026-08-31T01:00:00+00:00",
            },
          ],
        }),
      }),
    );
    expect(res.status).toBe(200);
    expect((await res.json()).appended).toBe(1);
    const effective = loadEffectiveDecisions(join(dataDir, "decisions.jsonl"));
    expect(effective.get(domainItemId("example.org"))?.verdict).toBe("veto");
  });

  test("rejects invalid verdicts and malformed ids without appending", async () => {
    const app = makeApp({ dataDir, token: TOKEN });
    for (const bad of [
      { item_id: "zz", mode: "domains", verdict: "keep", ts: "2026-08-31T01:00:00+00:00" },
      { item_id: domainItemId("example.org"), mode: "domains", verdict: "maybe", ts: "x" },
      { item_id: domainItemId("example.org"), mode: "chat", verdict: "keep", ts: "2026-08-31T01:00:00+00:00" },
    ]) {
      const res = await app.request(
        req("/api/decisions", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ decisions: [bad] }),
        }),
      );
      expect(res.status).toBe(400);
    }
    expect(loadEffectiveDecisions(join(dataDir, "decisions.jsonl")).size).toBe(0);
  });
});

test("unknown mode 404s; health is open to token holders", async () => {
  const app = makeApp({ dataDir, token: TOKEN });
  expect((await app.request(req("/api/queue/examples"))).status).toBe(404);
  expect((await app.request(req("/api/health"))).status).toBe(200);
});
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `cd web && npx vitest run test/api.test.ts`
Expected: FAIL — cannot resolve `../server/app`.

- [ ] **Step 3: Write the implementation**

`web/server/queue.ts`:

```ts
// Queue builders: artifacts minus effective decisions. Recomputed per
// request — resumability falls out for free.
import { existsSync, readFileSync, readdirSync } from "node:fs";
import { join } from "node:path";
import { domainItemId, itemId, loadEffectiveDecisions } from "./store";

export interface DomainItem {
  item_id: string;
  domain: string;
  visit_count: number;
  url_count: number;
}

export interface PageItem {
  item_id: string;
  url: string;
  title: string;
  domain: string;
  summary: string | null;
  score: number;
}

const decisionsPath = (dataDir: string) => join(dataDir, "decisions.jsonl");

export function domainsQueue(dataDir: string) {
  const candidatesPath = join(dataDir, "review", "candidate_domains.json");
  if (!existsSync(candidatesPath)) return { items: [], decided: 0, total: 0 };
  const candidates = JSON.parse(readFileSync(candidatesPath, "utf8")).domains as {
    domain: string; visit_count: number; url_count: number;
  }[];
  const effective = loadEffectiveDecisions(decisionsPath(dataDir));

  const items: DomainItem[] = [];
  let decided = 0;
  for (const candidate of candidates) {
    const id = domainItemId(candidate.domain);
    const decision = effective.get(id);
    if (decision && decision.mode === "domains") decided += 1;
    else items.push({ item_id: id, ...candidate });
  }
  return { items, decided, total: candidates.length };
}

export function pagesQueue(dataDir: string) {
  const pagesDir = join(dataDir, "corpus", "pages");
  if (!existsSync(pagesDir)) return { items: [], decided: 0, total: 0 };
  const effective = loadEffectiveDecisions(decisionsPath(dataDir));
  // Kept domains are resolved by re-hashing candidate domains — decisions
  // carry no domain payload, only content-addressed ids.
  const kept = new Set<string>();
  const candidatesPath = join(dataDir, "review", "candidate_domains.json");
  if (existsSync(candidatesPath)) {
    const candidates = JSON.parse(readFileSync(candidatesPath, "utf8")).domains as { domain: string }[];
    for (const c of candidates) {
      const d = effective.get(domainItemId(c.domain));
      if (d && d.mode === "domains" && d.verdict === "keep") kept.add(c.domain);
    }
  }

  const items: PageItem[] = [];
  let decided = 0;
  let total = 0;
  for (const file of readdirSync(pagesDir).filter((f) => f.endsWith(".json"))) {
    const page = JSON.parse(readFileSync(join(pagesDir, file), "utf8"));
    if (!kept.has(page.domain)) continue;
    total += 1;
    const id = itemId({ type: "page", url: page.url });
    const decision = effective.get(id);
    if (decision && decision.mode === "pages") decided += 1;
    else {
      items.push({
        item_id: id, url: page.url, title: page.title,
        domain: page.domain, summary: page.summary ?? null, score: page.score,
      });
    }
  }
  items.sort((a, b) => b.score - a.score || a.url.localeCompare(b.url));
  return { items, decided, total };
}
```

`web/server/app.ts`:

```ts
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
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `cd web && npx vitest run test/api.test.ts && npm test`
Expected: api tests pass; whole vitest suite green.

- [ ] **Step 5: Commit**

```bash
git add web/server/queue.ts web/server/app.ts web/test/api.test.ts
git commit -m "feat: curate queues and json api with validation"
```

---

### Task 6: Server entry

**Files:**
- Create: `web/server/index.ts`
- Test: covered by Task 5's app tests + a CLI-level smoke in Task 9; this task's own verification is manual.

**Interfaces:**
- Consumes: `app.ts`.
- Produces: `npm run serve -- --data-dir PATH --port N` (token via env `CURATE_TOKEN`) → listens on 127.0.0.1 only, serves `dist/` at `/` and the API under `/api`, prints `curate server on http://127.0.0.1:PORT/?token=...` to stdout so the Python CLI can parse the actual port when `--port 0`.

- [ ] **Step 1: Write the implementation**

`web/server/index.ts`:

```ts
import { serve } from "@hono/node-server";
import { parseArgs } from "node:util";
import { fileURLToPath } from "node:url";
import { dirname, join, relative } from "node:path";
import { makeApp } from "./app";

const { values } = parseArgs({
  options: {
    "data-dir": { type: "string" },
    port: { type: "string", default: "0" },
  },
});

const dataDir = values["data-dir"];
const token = process.env.CURATE_TOKEN ?? "";
if (!dataDir || !token) {
  console.error("usage: CURATE_TOKEN=... tsx server/index.ts --data-dir PATH [--port N]");
  process.exit(2);
}

// serveStatic roots are resolved relative to process.cwd(); keep it relative.
const distDir = relative(process.cwd(), join(dirname(fileURLToPath(import.meta.url)), "..", "dist"));
const app = makeApp({ dataDir, token, distDir });

const server = serve(
  { fetch: app.fetch, hostname: "127.0.0.1", port: Number(values.port) },
  (info) => {
    console.log(`curate server on http://127.0.0.1:${info.port}/?token=${token}`);
  },
);

process.on("SIGTERM", () => server.close());
process.on("SIGINT", () => server.close());
```

- [ ] **Step 2: Verify manually with a scratch data dir**

```bash
cd web && npm run build
mkdir -p /tmp/curate-scratch/review
cat > /tmp/curate-scratch/review/candidate_domains.json <<'EOF'
{"generated_at": "2026-08-31T00:00:00+00:00", "domains": [{"domain": "docs.example.com", "visit_count": 3, "url_count": 1}]}
EOF
CURATE_TOKEN=testtoken npx tsx server/index.ts --data-dir /tmp/curate-scratch --port 0 &
sleep 2
# Parse the printed port, then:
curl -s "http://127.0.0.1:PORT/api/queue/domains?token=testtoken"   # → the one candidate
curl -s -o /dev/null -w "%{http_code}" "http://127.0.0.1:PORT/api/queue/domains"  # → 401
curl -s -o /dev/null -w "%{http_code}" -H "Host: evil.example.com" "http://127.0.0.1:PORT/"  # → 403
kill %1
```

Expected: queue JSON with docs.example.com; 401 without token; 403 for a foreign Host.

- [ ] **Step 3: Commit**

```bash
git add web/server/index.ts
git commit -m "feat: curate server entry bound to 127.0.0.1 with env token"
```

---

### Task 7: React shell + shared review hook

**Files:**
- Create: `web/src/api.ts`, `web/src/useReview.ts`, `web/src/styles.css`
- Modify: `web/src/App.tsx`, `web/src/main.tsx`
- Test: `web/test/useReview.test.tsx` (jsdom)

**Interfaces:**
- Consumes: the API from Task 5.
- Produces:
  - `api.ts`: `getJson(path)` / `postJson(path, body)` — read `token` from `location.search` once, send `X-Curate-Token` on every call; errors throw with status.
  - `useReview(mode)` hook: state `{ items, decided, total, position, pending }`; `verdict(v: "keep"|"veto")` records `{item_id, mode, verdict, ts}` for the current item and advances; `skip()` advances without recording; `undo()` removes the last unflushed verdict (post-flush undo is deferred to a later plan — appending `undecided` verdicts is already supported by the store and API when it lands); `bulkVerdict(itemIds, v)` records one verdict per given item id (skipping the position machinery, removing those items from the local queue) and flushes immediately; auto-flushes the pending buffer to `POST /api/decisions` when it reaches 10 or on `flush()`; the draft buffer mirrors to `localStorage["curate-draft-" + mode]` and is restored + flushed on mount.
  - `App.tsx`: mode tabs (Domains / Pages), progress header (`decided/total`), keyboard dispatch (`k` keep, `v` veto, `s` skip, `u` undo) routed to the active mode's hook.

- [ ] **Step 1: Write the failing test**

`web/test/useReview.test.tsx`:

```tsx
// @vitest-environment jsdom
import { act, renderHook, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, test, vi } from "vitest";
import { useReview } from "../src/useReview";

const QUEUE = {
  items: [
    { item_id: "a".repeat(64), domain: "docs.example.com", visit_count: 3, url_count: 1 },
    { item_id: "b".repeat(64), domain: "example.org", visit_count: 1, url_count: 1 },
  ],
  decided: 0,
  total: 2,
};

let posted: any[];

beforeEach(() => {
  posted = [];
  localStorage.clear();
  vi.stubGlobal("fetch", vi.fn(async (url: string, init?: RequestInit) => {
    if (String(url).includes("/api/queue/")) {
      return new Response(JSON.stringify(QUEUE), { status: 200 });
    }
    if (String(url).includes("/api/decisions")) {
      posted.push(JSON.parse(String(init!.body)));
      return new Response(JSON.stringify({ appended: 1 }), { status: 200 });
    }
    throw new Error(`unexpected fetch ${url}`);
  }));
});

afterEach(() => vi.unstubAllGlobals());

describe("useReview", () => {
  test("loads the queue and tracks position", async () => {
    const { result } = renderHook(() => useReview("domains"));
    await waitFor(() => expect(result.current.items.length).toBe(2));
    expect(result.current.position).toBe(0);
  });

  test("verdicts buffer locally and advance", async () => {
    const { result } = renderHook(() => useReview("domains"));
    await waitFor(() => expect(result.current.items.length).toBe(2));
    act(() => result.current.verdict("keep"));
    expect(result.current.position).toBe(1);
    expect(result.current.pending).toBe(1);
    expect(posted.length).toBe(0); // below flush threshold
    const draft = JSON.parse(localStorage.getItem("curate-draft-domains")!);
    expect(draft[0].verdict).toBe("keep");
  });

  test("undo removes the last unflushed verdict", async () => {
    const { result } = renderHook(() => useReview("domains"));
    await waitFor(() => expect(result.current.items.length).toBe(2));
    act(() => result.current.verdict("veto"));
    act(() => result.current.undo());
    expect(result.current.position).toBe(0);
    expect(result.current.pending).toBe(0);
  });

  test("flush posts the buffer and clears the draft", async () => {
    const { result } = renderHook(() => useReview("domains"));
    await waitFor(() => expect(result.current.items.length).toBe(2));
    act(() => result.current.verdict("keep"));
    await act(() => result.current.flush());
    expect(posted.length).toBe(1);
    expect(posted[0].decisions[0].mode).toBe("domains");
    expect(localStorage.getItem("curate-draft-domains")).toBeNull();
  });

  test("a stored draft is restored and flushed on mount", async () => {
    localStorage.setItem(
      "curate-draft-domains",
      JSON.stringify([{ item_id: "c".repeat(64), mode: "domains", verdict: "keep", ts: "2026-08-31T00:00:00+00:00" }]),
    );
    const { result } = renderHook(() => useReview("domains"));
    await waitFor(() => expect(posted.length).toBe(1));
    expect(result.current.pending).toBe(0);
  });
});
```

Add `@testing-library/react` to devDependencies (`npm install -D @testing-library/react`).

- [ ] **Step 2: Run the test to verify it fails**

Run: `cd web && npx vitest run test/useReview.test.tsx`
Expected: FAIL — cannot resolve `../src/useReview`.

- [ ] **Step 3: Write the implementation**

`web/src/api.ts`:

```ts
const token = new URLSearchParams(window.location.search).get("token") ?? "";

async function request(path: string, init: RequestInit = {}) {
  const res = await fetch(path, {
    ...init,
    headers: { "X-Curate-Token": token, ...(init.headers ?? {}) },
  });
  if (!res.ok) throw new Error(`${init.method ?? "GET"} ${path} -> ${res.status}`);
  return res.json();
}

export const getJson = (path: string) => request(path);
export const postJson = (path: string, body: unknown) =>
  request(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
```

`web/src/useReview.ts`:

```ts
import { useCallback, useEffect, useRef, useState } from "react";
import { getJson, postJson } from "./api";

export interface QueueItem {
  item_id: string;
  [key: string]: unknown;
}

interface Recorded {
  item_id: string;
  mode: string;
  verdict: string;
  ts: string;
}

const FLUSH_AT = 10;
const draftKey = (mode: string) => `curate-draft-${mode}`;

export function useReview(mode: string) {
  const [items, setItems] = useState<QueueItem[]>([]);
  const [decided, setDecided] = useState(0);
  const [total, setTotal] = useState(0);
  const [position, setPosition] = useState(0);
  const [pendingList, setPendingList] = useState<Recorded[]>([]);
  const flushing = useRef(false);

  const flush = useCallback(async () => {
    if (flushing.current) return;
    setPendingList((pending) => {
      if (pending.length === 0) return pending;
      flushing.current = true;
      postJson("/api/decisions", { decisions: pending })
        .then(() => {
          try {
            localStorage.removeItem(draftKey(mode));
          } catch {}
          setDecided((d) => d + pending.length);
          setPendingList([]);
        })
        .catch(() => {}) // draft survives in localStorage; retried on next flush
        .finally(() => {
          flushing.current = false;
        });
      return pending;
    });
  }, [mode]);

  useEffect(() => {
    let stored: Recorded[] = [];
    try {
      stored = JSON.parse(localStorage.getItem(draftKey(mode)) ?? "[]");
    } catch {}
    if (stored.length) {
      postJson("/api/decisions", { decisions: stored })
        .then(() => {
          try {
            localStorage.removeItem(draftKey(mode));
          } catch {}
        })
        .catch(() => {});
    }
    getJson(`/api/queue/${mode}`).then((queue) => {
      setItems(queue.items);
      setDecided(queue.decided);
      setTotal(queue.total);
      setPosition(0);
    });
  }, [mode]);

  const record = useCallback(
    (verdict: string) => {
      setPendingList((pending) => {
        const item = items[position];
        if (!item) return pending;
        const next = [
          ...pending,
          { item_id: item.item_id, mode, verdict, ts: new Date().toISOString() },
        ];
        try {
          localStorage.setItem(draftKey(mode), JSON.stringify(next));
        } catch {}
        if (next.length >= FLUSH_AT) queueMicrotask(flush);
        return next;
      });
      setPosition((p) => p + 1);
    },
    [items, position, mode, flush],
  );

  const undo = useCallback(() => {
    setPendingList((pending) => {
      if (pending.length === 0) return pending;
      const next = pending.slice(0, -1);
      try {
        localStorage.setItem(draftKey(mode), JSON.stringify(next));
      } catch {}
      setPosition((p) => Math.max(0, p - 1));
      return next;
    });
  }, [mode]);

  const skip = useCallback(() => setPosition((p) => p + 1), []);

  const bulkVerdict = useCallback(
    (itemIds: string[], verdict: "keep" | "veto") => {
      if (itemIds.length === 0) return;
      const ids = new Set(itemIds);
      const stamped = itemIds.map((item_id) => ({
        item_id, mode, verdict, ts: new Date().toISOString(),
      }));
      setPendingList((pending) => {
        const next = [...pending, ...stamped];
        try {
          localStorage.setItem(draftKey(mode), JSON.stringify(next));
        } catch {}
        return next;
      });
      setItems((existing) => existing.filter((i) => !ids.has(i.item_id)));
      queueMicrotask(flush);
    },
    [mode, flush],
  );

  return {
    items,
    decided,
    total,
    position,
    pending: pendingList.length,
    current: items[position],
    verdict: (v: "keep" | "veto") => record(v),
    bulkVerdict,
    skip,
    undo,
    flush,
  };
}
```

`web/src/styles.css` — utilitarian, dark-on-light, keyboard-first (complete file):

```css
:root { font-family: ui-monospace, "SF Mono", Menlo, monospace; color: #1a1a1a; background: #fafafa; }
body { margin: 0; }
.shell { max-width: 720px; margin: 2rem auto; padding: 0 1rem; }
.tabs { display: flex; gap: 0.5rem; margin-bottom: 1rem; }
.tabs button { padding: 0.4rem 0.9rem; border: 1px solid #ccc; background: #fff; cursor: pointer; }
.tabs button.active { background: #1a1a1a; color: #fff; }
.progress { color: #666; margin-bottom: 1rem; }
.card { border: 1px solid #ddd; background: #fff; padding: 1.2rem; }
.card h2 { margin: 0 0 0.5rem; font-size: 1.1rem; word-break: break-all; }
.meta { color: #666; font-size: 0.85rem; }
.summary { margin-top: 0.8rem; line-height: 1.45; }
.keys { margin-top: 1.2rem; color: #888; font-size: 0.8rem; }
.done { color: #2a7; font-size: 1.2rem; }
kbd { border: 1px solid #bbb; border-radius: 3px; padding: 0 4px; background: #f0f0f0; }
```

Update `web/src/main.tsx` to import the stylesheet:

```tsx
import { createRoot } from "react-dom/client";
import { App } from "./App";
import "./styles.css";

createRoot(document.getElementById("root")!).render(<App />);
```

`web/src/App.tsx` (real shell; mode components arrive in Task 8 — reference them now, create them in the same commit series only if you prefer, otherwise stub imports will fail: implement App in THIS task with inline placeholders and swap in Task 8):

```tsx
import { useState } from "react";

export type Mode = "domains" | "pages";

export function App() {
  const [mode, setMode] = useState<Mode>("domains");
  return (
    <div className="shell">
      <div className="tabs">
        {(["domains", "pages"] as Mode[]).map((m) => (
          <button key={m} className={m === mode ? "active" : ""} onClick={() => setMode(m)}>
            {m}
          </button>
        ))}
      </div>
      <ModeView key={mode} mode={mode} />
    </div>
  );
}

function ModeView({ mode }: { mode: Mode }) {
  return <p className="meta">mode: {mode} (review UI lands in the next task)</p>;
}
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `cd web && npm test && npm run build`
Expected: all vitest suites green (hook tests included); build succeeds.

- [ ] **Step 5: Commit**

```bash
git add web/src web/test/useReview.test.tsx web/package.json web/package-lock.json
git commit -m "feat: react shell, api client and shared review hook"
```

---

### Task 8: Domains and pages modes

**Files:**
- Create: `web/src/DomainsMode.tsx`, `web/src/PagesMode.tsx`
- Modify: `web/src/App.tsx`
- Test: `web/test/modes.test.tsx` (jsdom)

**Interfaces:**
- Consumes: `useReview`.
- Produces: keyboard-driven review UIs. Domains card: domain, visit/url counts; Pages card: title, url, domain, summary. Keys handled at the App level: `k` keep, `v` veto, `s` skip, `u` undo. A visible "all done" state when the queue position passes the end. App swaps its placeholder for the real components. Domains mode additionally has the BULK TAIL ACTION (real-data validated need: 683 of 2,279 candidate domains are single-visit): a "veto the remaining N domains with ≤ X visits" control (number input, default 2) that records a `veto` for every REMAINING (position onward, undecided) queue item at or under the threshold in one batch and flushes immediately.

- [ ] **Step 1: Write the failing test**

`web/test/modes.test.tsx`:

```tsx
// @vitest-environment jsdom
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, expect, test, vi } from "vitest";
import { App } from "../src/App";

const DOMAINS_QUEUE = {
  items: [
    { item_id: "a".repeat(64), domain: "docs.example.com", visit_count: 3, url_count: 2 },
    { item_id: "b".repeat(64), domain: "example.org", visit_count: 1, url_count: 1 },
  ],
  decided: 5,
  total: 7,
};

let posted: any[];

beforeEach(() => {
  posted = [];
  localStorage.clear();
  vi.stubGlobal("fetch", vi.fn(async (url: string, init?: RequestInit) => {
    if (String(url).includes("/api/queue/domains")) {
      return new Response(JSON.stringify(DOMAINS_QUEUE), { status: 200 });
    }
    if (String(url).includes("/api/queue/pages")) {
      return new Response(JSON.stringify({ items: [], decided: 0, total: 0 }), { status: 200 });
    }
    if (String(url).includes("/api/decisions")) {
      posted.push(JSON.parse(String(init!.body)));
      return new Response(JSON.stringify({ appended: 1 }), { status: 200 });
    }
    throw new Error(`unexpected fetch ${url}`);
  }));
});

afterEach(() => vi.unstubAllGlobals());

test("domains mode shows the current candidate with counts", async () => {
  render(<App />);
  await waitFor(() => screen.getByText("docs.example.com"));
  expect(screen.getByText(/3 visits/)).toBeTruthy();
  expect(screen.getByText(/5 \/ 7/)).toBeTruthy(); // progress header
});

test("keyboard k advances to the next candidate", async () => {
  render(<App />);
  await waitFor(() => screen.getByText("docs.example.com"));
  fireEvent.keyDown(window, { key: "k" });
  await waitFor(() => screen.getByText("example.org"));
});

test("finishing the queue shows the done state", async () => {
  render(<App />);
  await waitFor(() => screen.getByText("docs.example.com"));
  fireEvent.keyDown(window, { key: "k" });
  fireEvent.keyDown(window, { key: "v" });
  await waitFor(() => screen.getByText(/all done/i));
});

test("bulk tail action vetoes remaining low-visit domains in one flush", async () => {
  render(<App />);
  await waitFor(() => screen.getByText("docs.example.com"));
  fireEvent.click(screen.getByRole("button", { name: /veto the remaining/i }));
  await waitFor(() => expect(posted.length).toBe(1));
  // default threshold 2: only example.org (1 visit) matches; docs (3 visits) survives
  const verdicts = posted[0].decisions;
  expect(verdicts.length).toBe(1);
  expect(verdicts[0].item_id).toBe("b".repeat(64));
  expect(verdicts[0].verdict).toBe("veto");
  await waitFor(() => screen.getByText("docs.example.com")); // still under review
});

test("pages tab renders its empty state", async () => {
  render(<App />);
  await waitFor(() => screen.getByText("docs.example.com"));
  fireEvent.click(screen.getByRole("button", { name: "pages" }));
  await waitFor(() => screen.getByText(/nothing to review/i));
});
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `cd web && npx vitest run test/modes.test.tsx`
Expected: FAIL — placeholder App renders no candidate card.

- [ ] **Step 3: Write the implementation**

`web/src/DomainsMode.tsx`:

```tsx
import { useState } from "react";
import type { useReview } from "./useReview";

export function DomainsMode({ review }: { review: ReturnType<typeof useReview> }) {
  const [threshold, setThreshold] = useState(2);
  const item = review.current as
    | { domain: string; visit_count: number; url_count: number }
    | undefined;

  const tail = (review.items.slice(review.position) as { item_id: string; visit_count: number }[])
    .filter((i) => i.visit_count <= threshold);

  const vetoTail = () => review.bulkVerdict(tail.map((i) => i.item_id), "veto");

  if (!item) return <p className="done">all done — every domain is decided</p>;
  return (
    <div className="card">
      <h2>{item.domain}</h2>
      <p className="meta">
        {item.visit_count} visits · {item.url_count} urls
      </p>
      <p className="keys">
        <kbd>k</kbd> keep · <kbd>v</kbd> veto · <kbd>s</kbd> skip · <kbd>u</kbd> undo
      </p>
      {tail.length > 0 && (
        <p className="meta">
          <button onClick={vetoTail}>veto the remaining {tail.length} domains</button>
          {" with ≤ "}
          <input
            type="number"
            min={1}
            value={threshold}
            onChange={(e) => setThreshold(Number(e.target.value))}
            style={{ width: "3.5rem" }}
          />
          {" visits"}
        </p>
      )}
    </div>
  );
}
```

`web/src/PagesMode.tsx`:

```tsx
import type { useReview } from "./useReview";

export function PagesMode({ review }: { review: ReturnType<typeof useReview> }) {
  const item = review.current as
    | { title: string; url: string; domain: string; summary: string | null }
    | undefined;
  if (!item) {
    return review.total === 0 ? (
      <p className="meta">nothing to review — run enrich --confirmed first, or keep some domains</p>
    ) : (
      <p className="done">all done — every page is decided</p>
    );
  }
  return (
    <div className="card">
      <h2>{item.title || item.url}</h2>
      <p className="meta">
        {item.url} · {item.domain}
      </p>
      {item.summary && <p className="summary">{item.summary}</p>}
      <p className="keys">
        <kbd>k</kbd> keep · <kbd>v</kbd> veto · <kbd>s</kbd> skip · <kbd>u</kbd> undo
      </p>
    </div>
  );
}
```

Rewrite `web/src/App.tsx`:

```tsx
import { useEffect, useState } from "react";
import { DomainsMode } from "./DomainsMode";
import { PagesMode } from "./PagesMode";
import { useReview } from "./useReview";

export type Mode = "domains" | "pages";

export function App() {
  const [mode, setMode] = useState<Mode>("domains");
  return (
    <div className="shell">
      <div className="tabs">
        {(["domains", "pages"] as Mode[]).map((m) => (
          <button key={m} className={m === mode ? "active" : ""} onClick={() => setMode(m)}>
            {m}
          </button>
        ))}
      </div>
      <ModeView key={mode} mode={mode} />
    </div>
  );
}

function ModeView({ mode }: { mode: Mode }) {
  const review = useReview(mode);

  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if (event.key === "k") review.verdict("keep");
      else if (event.key === "v") review.verdict("veto");
      else if (event.key === "s") review.skip();
      else if (event.key === "u") review.undo();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [review]);

  useEffect(() =>

    // Flush whatever is buffered when the tab is hidden or closed.
    {
      const onHide = () => review.flush();
      window.addEventListener("visibilitychange", onHide);
      window.addEventListener("pagehide", onHide);
      return () => {
        window.removeEventListener("visibilitychange", onHide);
        window.removeEventListener("pagehide", onHide);
      };
    }, [review]);

  return (
    <>
      <p className="progress">
        {review.decided + review.pending} / {review.total} decided
        {review.pending > 0 && ` (${review.pending} unsaved)`}
      </p>
      {mode === "domains" ? <DomainsMode review={review} /> : <PagesMode review={review} />}
    </>
  );
}
```

Note for the progress assertion: with 5 decided + 0 pending the header reads `5 / 7 decided` — the test matches `/5 \/ 7/`.

- [ ] **Step 4: Run the tests to verify they pass**

Run: `cd web && npm test && npm run build`
Expected: all suites green; build clean.

- [ ] **Step 5: Commit**

```bash
git add web/src web/test/modes.test.tsx
git commit -m "feat: domains and pages review modes with keyboard flow"
```

---

### Task 9: The curate CLI (Python)

**Files:**
- Create: `personalised_agents/curate/cli.py`
- Modify: `personalised_agents/cli.py`
- Test: `tests/test_curate_cli.py`

**Interfaces:**
- Consumes: `config.load_config`; stdlib `secrets`, `shutil.which`, `subprocess`, `webbrowser`.
- Produces:
  - `add_parser(subparsers)` — registers `curate` with `--config` (default `config.yaml`), `--data-dir` (default `data`), `--web-dir` (default `web`), `--port` (default 0 = auto), `--no-browser`.
  - `run(args) -> int`.
  - Pure helpers (unit-tested): `node_missing_message() -> str`; `needs_build(web_dir: Path) -> bool` (true when `dist/index.html` missing or older than the newest file under `src/`/`server/`/`index.html`); `generate_token() -> str` (`secrets.token_urlsafe(32)`); `parse_server_url(line: str) -> str | None` (extracts the printed `http://127.0.0.1:PORT/?token=...`).
  - Effectful flow in `run` (subprocess/webbrowser mocked in tests): check `shutil.which("node")`/`which("npm")` → error 1 with the actionable message; `npm install` when `node_modules` missing, `npm run build` when `needs_build`; spawn `npm run serve -- --data-dir ... --port ...` with `CURATE_TOKEN` in the child env; read stdout lines until `parse_server_url` matches (timeout 30s → kill + error 1); print the URL, `webbrowser.open` it unless `--no-browser`; wait on the child until Ctrl-C, forwarding termination.

- [ ] **Step 1: Write the failing test**

`tests/test_curate_cli.py`:

```python
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

import personalised_agents.curate.cli as curate_cli
from personalised_agents.cli import build_parser, main


def test_curate_subcommand_is_registered():
    actions = [a for a in build_parser()._actions if a.dest == "command"]
    assert "curate" in actions[0].choices


def test_generate_token_is_long_and_urlsafe():
    token = curate_cli.generate_token()
    assert len(token) >= 40
    assert all(c.isalnum() or c in "-_" for c in token)


def test_parse_server_url():
    line = "curate server on http://127.0.0.1:53211/?token=abc-123\n"
    assert curate_cli.parse_server_url(line) == "http://127.0.0.1:53211/?token=abc-123"
    assert curate_cli.parse_server_url("some other output") is None


def test_needs_build_when_dist_missing(tmp_path):
    (tmp_path / "src").mkdir(parents=True)
    (tmp_path / "src" / "main.tsx").write_text("x")
    assert curate_cli.needs_build(tmp_path)


def test_needs_build_when_source_newer(tmp_path):
    import os

    dist = tmp_path / "dist"
    dist.mkdir()
    (dist / "index.html").write_text("built")
    src = tmp_path / "src"
    src.mkdir()
    newer = src / "main.tsx"
    newer.write_text("x")
    old = (dist / "index.html").stat().st_mtime - 100
    os.utime(dist / "index.html", (old, old))
    assert curate_cli.needs_build(tmp_path)


def test_fresh_build_is_not_rebuilt(tmp_path):
    import os

    src = tmp_path / "src"
    src.mkdir()
    (src / "main.tsx").write_text("x")
    dist = tmp_path / "dist"
    dist.mkdir()
    (dist / "index.html").write_text("built")
    future = (src / "main.tsx").stat().st_mtime + 100
    os.utime(dist / "index.html", (future, future))
    assert not curate_cli.needs_build(tmp_path)


def test_missing_node_is_an_actionable_error(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(curate_cli.shutil, "which", lambda name: None)
    code = main(["curate", "--web-dir", str(tmp_path), "--no-browser"])
    assert code == 1
    err = capsys.readouterr().err
    assert "node" in err.lower() and "npm" in err.lower()


def test_run_spawns_server_and_opens_browser(monkeypatch, tmp_path, capsys):
    web = tmp_path / "web"
    (web / "dist").mkdir(parents=True)
    (web / "dist" / "index.html").write_text("built")
    (web / "node_modules").mkdir()

    monkeypatch.setattr(curate_cli.shutil, "which", lambda name: f"/usr/bin/{name}")
    opened = []
    monkeypatch.setattr(curate_cli.webbrowser, "open", lambda url: opened.append(url))

    class FakeProc:
        def __init__(self):
            self.stdout = iter(["curate server on http://127.0.0.1:5000/?token=tok\n"])
            self.killed = False

        def wait(self):
            return 0

        def terminate(self):
            self.killed = True

        def poll(self):
            return None

    spawned = {}

    def fake_popen(cmd, **kwargs):
        spawned["cmd"] = cmd
        spawned["env"] = kwargs.get("env")
        return FakeProc()

    monkeypatch.setattr(curate_cli.subprocess, "Popen", fake_popen)

    code = main(["curate", "--web-dir", str(web), "--data-dir", str(tmp_path / "data")])
    assert code == 0
    assert "npm" in spawned["cmd"][0]
    assert spawned["env"]["CURATE_TOKEN"]
    assert opened and opened[0].startswith("http://127.0.0.1:5000/?token=")


def test_no_browser_flag(monkeypatch, tmp_path):
    web = tmp_path / "web"
    (web / "dist").mkdir(parents=True)
    (web / "dist" / "index.html").write_text("built")
    (web / "node_modules").mkdir()
    monkeypatch.setattr(curate_cli.shutil, "which", lambda name: f"/usr/bin/{name}")
    opened = []
    monkeypatch.setattr(curate_cli.webbrowser, "open", lambda url: opened.append(url))

    class FakeProc:
        stdout = iter(["curate server on http://127.0.0.1:5000/?token=tok\n"])

        def wait(self):
            return 0

        def terminate(self):
            pass

        def poll(self):
            return None

    monkeypatch.setattr(curate_cli.subprocess, "Popen", lambda *a, **k: FakeProc())
    code = main(["curate", "--web-dir", str(web), "--no-browser"])
    assert code == 0
    assert opened == []
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `uv run pytest tests/test_curate_cli.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'personalised_agents.curate.cli'`.

- [ ] **Step 3: Write the implementation**

`personalised_agents/curate/cli.py`:

```python
"""The `curate` subcommand: build the web app on first run, then serve it.

Node/npm is a prerequisite for this stage only. The session token is
generated fresh every run and reaches the server via the child environment —
never via a file or a CLI argument (argv is world-readable on some systems).
"""

from __future__ import annotations

import argparse
import re
import secrets
import shutil
import subprocess
import sys
import webbrowser
from pathlib import Path

URL_PATTERN = re.compile(r"(http://127\.0\.0\.1:\d+/\?token=[\w~-]+)")


def generate_token() -> str:
    return secrets.token_urlsafe(32)


def parse_server_url(line: str) -> str | None:
    match = URL_PATTERN.search(line)
    return match.group(1) if match else None


def node_missing_message() -> str:
    return (
        "The curate stage needs node and npm (every other stage is pure Python).\n"
        "Install them from https://nodejs.org or via your package manager, then re-run."
    )


def needs_build(web_dir: Path) -> bool:
    built = web_dir / "dist" / "index.html"
    if not built.exists():
        return True
    built_at = built.stat().st_mtime
    sources = [web_dir / "index.html"]
    for tree in ("src", "server"):
        sources.extend((web_dir / tree).rglob("*")) if (web_dir / tree).exists() else None
    return any(
        source.is_file() and source.stat().st_mtime > built_at for source in sources
    )


def add_parser(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser(
        "curate", help="Review domains and pages in the local curation app"
    )
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--web-dir", default="web")
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--no-browser", action="store_true")
    parser.set_defaults(func=run)


def run(args: argparse.Namespace) -> int:
    web_dir = Path(args.web_dir)

    if shutil.which("node") is None or shutil.which("npm") is None:
        print(node_missing_message(), file=sys.stderr)
        return 1

    if not (web_dir / "node_modules").exists():
        print("First run: installing web dependencies (npm install)...")
        subprocess.run(["npm", "install"], cwd=web_dir, check=True)
    if needs_build(web_dir):
        print("Building the curation app (npm run build)...")
        subprocess.run(["npm", "run", "build"], cwd=web_dir, check=True)

    token = generate_token()
    import os

    env = {**os.environ, "CURATE_TOKEN": token}
    child = subprocess.Popen(
        [
            "npm", "run", "serve", "--",
            "--data-dir", str(Path(args.data_dir).resolve()),
            "--port", str(args.port),
        ],
        cwd=web_dir,
        env=env,
        stdout=subprocess.PIPE,
        text=True,
    )

    url = None
    try:
        for line in child.stdout:  # type: ignore[union-attr]
            url = parse_server_url(line)
            if url:
                break
        if url is None:
            print("The curate server did not start (no URL printed).", file=sys.stderr)
            child.terminate()
            return 1

        print(f"curate is running at {url}  (Ctrl-C to stop)")
        if not args.no_browser:
            webbrowser.open(url)
        child.wait()
        return 0
    except KeyboardInterrupt:
        child.terminate()
        return 0
```

In `personalised_agents/cli.py`, add the import and registration after enrich:

```python
from personalised_agents.curate import cli as curate_cli
```

```python
    curate_cli.add_parser(subparsers)
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `uv run pytest tests/test_curate_cli.py tests/test_cli.py -v`
Expected: PASS — new tests plus the existing CLI tests untouched.

- [ ] **Step 5: Commit**

```bash
git add personalised_agents/curate/cli.py personalised_agents/cli.py tests/test_curate_cli.py
git commit -m "feat: curate CLI with build-on-first-run and env-passed token"
```

---

### Task 10: End-to-end wiring, docs, and the real-data smoke

**Files:**
- Modify: `README.md`, `personalised_agents/enrich/cli.py` (one string), `config.yaml` (comment only)
- Test: full suites; a real launch smoke (manual steps below)

**Interfaces:**
- Consumes: everything.
- Produces: docs that match reality; the enrich hint pointing at a command that now exists.

- [ ] **Step 1: Fix the enrich hint**

In `personalised_agents/enrich/cli.py`, the `--filter` completion message says `Review them (curate --mode domains), then re-run: enrich --confirmed`. Update to the real command:

```python
        print("Review them: personalised-agents curate  — then re-run: enrich --confirmed")
```

Adjust any test asserting the old string (grep `tests/test_enrich_cli.py`; the existing tests assert other substrings, so likely no change — verify).

- [ ] **Step 2: README**

Add after the Stage 2 section:

```markdown
Stage 2½ — review your domains in the curation app (needs node + npm; the
only stage that does):

    uv run personalised-agents curate

Your browser opens a local, token-protected page (127.0.0.1 only — nothing
is served to the network). Keyboard: `k` keep, `v` veto, `s` skip, `u` undo.
Decisions land in `data/decisions.jsonl` (append-only; the one data/ file
worth backing up). The pages tab appears once `enrich --confirmed` has built
the corpus; page vetoes take effect in the synthesis stage.
```

Add `| curate | free (local) |` to the cost table.

- [ ] **Step 3: Run both suites and the builds**

Run: `uv run pytest tests/ -q` and `cd web && npm test && npm run build`
Expected: both green, build clean.

- [ ] **Step 4: Real-data smoke (this machine already has candidates)**

```bash
uv run personalised-agents curate --no-browser &
sleep 20   # allow install/build on first run
# The printed URL contains the token; fetch the queue through it:
# curl -s "<printed-url-origin>/api/queue/domains?token=<token>" | head -c 300
kill %1
```

Expected: server starts, queue returns the real candidate domains (do NOT paste their names into any commit, log, or report — check counts only).

- [ ] **Step 5: Confirm nothing personal or generated is staged**

Run: `git status --short`
Expected: no `data/`, `web/dist/`, or `web/node_modules/` entries.

- [ ] **Step 6: Commit**

```bash
git add README.md personalised_agents/enrich/cli.py config.yaml
git commit -m "docs: curate stage wiring and usage"
```

---

## Done when

- `uv run pytest` green; `cd web && npm test` green; `npm run build` clean.
- `uv run personalised-agents curate` on this machine installs, builds, serves on 127.0.0.1 with a token URL, and shows the real 2,279 candidate domains for keyboard review; decisions append to `data/decisions.jsonl` and `enrich --confirmed` honours them.
- A request with a wrong Host header gets 403; a missing token gets 401 on /api.
- Both store implementations pass the same golden vectors (items incl. the NFD entry + fold cases).
- No node artifacts, dist output, or personal data committed.
