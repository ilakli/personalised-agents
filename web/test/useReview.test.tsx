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
