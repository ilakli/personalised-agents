// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { App } from "../src/App";

const ID1 = "a".repeat(64);

function jsonResponse(body: unknown) {
  return new Response(JSON.stringify(body), {
    status: 200,
    headers: { "Content-Type": "application/json" },
  });
}

describe("ArenaMode UI", () => {
  beforeEach(() => {
    sessionStorage.clear();
  });

  afterEach(() => {
    cleanup();
    vi.restoreAllMocks();
  });

  it("renders blind pair, records vote on 'a', and shows reveal scorecard when done", async () => {
    let voted = false;
    const fetchSpy = vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
      const url = String(input);
      if (url.includes("/api/queue/arena")) {
        if (!voted) {
          return jsonResponse({
            items: [
              {
                item_id: ID1,
                family: "decision",
                question: "Should I buy boots A or B?",
                a: "**Go with A.** Better welt.",
                b: "Consider both carefully with five caveats.",
              },
            ],
            decided: 0,
            total: 1,
            reveal: null,
          });
        }
        return jsonResponse({
          items: [],
          decided: 1,
          total: 1,
          reveal: {
            primary_arm: "finetuned",
            opponent_arm: "gpt",
            overall: { wins: 1, ties: 0, losses: 0, total: 1, win_rate: 100 },
            by_family: { decision: { wins: 1, ties: 0, losses: 0, total: 1, win_rate: 100 } },
            judge_comparison: {
              judge_wins: 0,
              judge_ties: 0,
              judge_losses: 1,
              judged_total: 1,
              judge_win_rate: 0,
              agreement: 0,
              agreement_total: 1,
            },
            rows: [
              {
                id: "decision-01",
                family: "decision",
                question: "Should I buy boots A or B?",
                a_arm: "finetuned",
                b_arm: "gpt",
                human_pick: "a",
                human_winner: "finetuned",
                judge_winner: "gpt",
              },
            ],
          },
        });
      }
      if (url.includes("/api/decisions") && init?.method === "POST") {
        voted = true;
        return jsonResponse({ appended: 1 });
      }
      return jsonResponse({});
    });

    render(<App initialMode="arena" />);

    await waitFor(() => expect(screen.getByText("Should I buy boots A or B?")).toBeTruthy());
    expect(screen.queryByText(/finetuned/i)).toBeNull(); // Blind while voting!

    fireEvent.keyDown(window, { key: "a" });

    await waitFor(() => expect(screen.getByText(/Blind Reveal:/i)).toBeTruthy());
    expect(screen.getAllByText(/100%/).length).toBeGreaterThanOrEqual(2);
    expect(screen.getByText(/You agreed with Claude on 0\/1/i)).toBeTruthy();
    expect(fetchSpy).toHaveBeenCalled();
  });
});
