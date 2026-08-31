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

  test("sorts keys by codepoint order, not locale collation", () => {
    expect(canonicalJson({ Domain: "x", _internal: 1, domain2: "y" })).toBe(
      '{"Domain":"x","_internal":1,"domain2":"y"}',
    );
  });

  test("handles NFD-decomposed object keys", () => {
    // Create an object with an NFD-decomposed key using String.fromCharCode
    // NFD form of 'café' is 'café' (e + combining acute)
    const nfdKey = "caf" + String.fromCharCode(0x0065, 0x0301);  // e + combining acute
    const obj: Record<string, unknown> = {};
    obj[nfdKey] = 42;

    // Should produce the same canonical JSON as the composed-key version
    const composedObj = { café: 42 };  // NFC form
    expect(canonicalJson(obj)).toBe(canonicalJson(composedObj));
    expect(itemId(obj)).toBe(itemId(composedObj));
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
