import { readFileSync } from "node:fs";
import { join } from "node:path";
import { describe, expect, test } from "vitest";
import { axisStates, openPairs, type PoolPair } from "../server/taste";

const CASES = JSON.parse(
  readFileSync(join(__dirname, "..", "..", "tests", "fixtures", "taste_vectors.json"), "utf8"),
);

describe("narrowing matches the Python implementation", () => {
  test("the fixture has all eight cases", () => expect(CASES.length).toBe(8));
  for (const c of CASES) {
    test(c.name, () => {
      const pool: PoolPair[] = c.pool.map((p: any) => ({ question: "Q?", a_text: "A", b_text: "B", ...p }));
      const verdicts = new Map<string, string>(Object.entries(c.verdicts));
      expect(axisStates(pool, verdicts)).toEqual(c.states);
      expect(openPairs(pool, verdicts).map((p) => p.pair_id)).toEqual(c.order);
    });
  }
});
