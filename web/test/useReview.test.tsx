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

  test("bulkVerdict keeps the cursor pointed at the current item when later items are removed", async () => {
    const QUEUE3 = {
      items: [
        { item_id: "a".repeat(64), domain: "a.example.com", visit_count: 1, url_count: 1 },
        { item_id: "b".repeat(64), domain: "b.example.com", visit_count: 1, url_count: 1 },
        { item_id: "c".repeat(64), domain: "c.example.com", visit_count: 1, url_count: 1 },
      ],
      decided: 0,
      total: 3,
    };
    vi.stubGlobal("fetch", vi.fn(async (url: string, init?: RequestInit) => {
      if (String(url).includes("/api/queue/")) {
        return new Response(JSON.stringify(QUEUE3), { status: 200 });
      }
      if (String(url).includes("/api/decisions")) {
        posted.push(JSON.parse(String(init!.body)));
        return new Response(JSON.stringify({ appended: 1 }), { status: 200 });
      }
      throw new Error(`unexpected fetch ${url}`);
    }));
    const { result } = renderHook(() => useReview("domains"));
    await waitFor(() => expect(result.current.items.length).toBe(3));
    act(() => result.current.skip()); // skip A: position -> 1, current is B
    expect(result.current.current?.item_id).toBe("b".repeat(64));
    act(() => result.current.bulkVerdict(["c".repeat(64)], "veto"));
    expect(result.current.current?.item_id).toBe("b".repeat(64));
  });

  test("bulkVerdict decrements the cursor when items before it are removed", async () => {
    const QUEUE3 = {
      items: [
        { item_id: "a".repeat(64), domain: "a.example.com", visit_count: 1, url_count: 1 },
        { item_id: "b".repeat(64), domain: "b.example.com", visit_count: 1, url_count: 1 },
        { item_id: "c".repeat(64), domain: "c.example.com", visit_count: 1, url_count: 1 },
      ],
      decided: 0,
      total: 3,
    };
    vi.stubGlobal("fetch", vi.fn(async (url: string, init?: RequestInit) => {
      if (String(url).includes("/api/queue/")) {
        return new Response(JSON.stringify(QUEUE3), { status: 200 });
      }
      if (String(url).includes("/api/decisions")) {
        posted.push(JSON.parse(String(init!.body)));
        return new Response(JSON.stringify({ appended: 1 }), { status: 200 });
      }
      throw new Error(`unexpected fetch ${url}`);
    }));
    const { result } = renderHook(() => useReview("domains"));
    await waitFor(() => expect(result.current.items.length).toBe(3));
    act(() => result.current.skip()); // position -> 1 (current B)
    act(() => result.current.skip()); // position -> 2 (current C)
    expect(result.current.current?.item_id).toBe("c".repeat(64));
    act(() => result.current.bulkVerdict(["a".repeat(64)], "veto")); // removes an item before the cursor
    expect(result.current.position).toBe(1);
    expect(result.current.current?.item_id).toBe("c".repeat(64));
  });

  test("calling flush twice in the same tick posts exactly once", async () => {
    const { result } = renderHook(() => useReview("domains"));
    await waitFor(() => expect(result.current.items.length).toBe(2));
    act(() => result.current.verdict("keep"));
    await act(async () => {
      await Promise.all([result.current.flush(), result.current.flush()]);
    });
    expect(posted.length).toBe(1);
    expect(result.current.decided).toBe(1);
  });

  test("record() no-ops once the queue is exhausted", async () => {
    const { result } = renderHook(() => useReview("domains"));
    await waitFor(() => expect(result.current.items.length).toBe(2));
    act(() => result.current.verdict("keep"));
    act(() => result.current.verdict("keep"));
    expect(result.current.position).toBe(2);
    expect(result.current.pending).toBe(2);
    act(() => result.current.verdict("keep"));
    expect(result.current.position).toBe(2);
    expect(result.current.pending).toBe(2);
  });

  test("a verdict recorded while a flush is in flight is not lost", async () => {
    let resolvePost!: () => void;
    const postGate = new Promise<void>((resolve) => {
      resolvePost = resolve;
    });
    vi.stubGlobal("fetch", vi.fn(async (url: string, init?: RequestInit) => {
      if (String(url).includes("/api/queue/")) {
        return new Response(JSON.stringify(QUEUE), { status: 200 });
      }
      if (String(url).includes("/api/decisions")) {
        posted.push(JSON.parse(String(init!.body)));
        await postGate; // gate the first POST; a fresh Response per call (bodies are single-read)
        return new Response(JSON.stringify({ appended: 1 }), { status: 200 });
      }
      throw new Error(`unexpected fetch ${url}`);
    }));

    const { result } = renderHook(() => useReview("domains"));
    await waitFor(() => expect(result.current.items.length).toBe(2));

    act(() => result.current.verdict("keep")); // item a, buffered

    let flushPromise!: Promise<void>;
    act(() => {
      flushPromise = result.current.flush(); // POST for [a] is now in flight, unresolved
    });

    act(() => result.current.verdict("veto")); // item b, recorded mid-flush
    expect(result.current.pending).toBe(2); // both still buffered locally

    resolvePost();
    await act(async () => {
      await flushPromise;
    });

    expect(posted.length).toBe(1);
    expect(posted[0].decisions.length).toBe(1);
    expect(posted[0].decisions[0].item_id).toBe("a".repeat(64));
    expect(result.current.pending).toBe(1); // item b survives the flush
    const draft = JSON.parse(localStorage.getItem("curate-draft-domains")!);
    expect(draft.length).toBe(1);
    expect(draft[0].item_id).toBe("b".repeat(64));

    await act(async () => {
      await result.current.flush(); // a subsequent flush posts exactly the survivor
    });
    expect(posted.length).toBe(2);
    expect(posted[1].decisions.length).toBe(1);
    expect(posted[1].decisions[0].item_id).toBe("b".repeat(64));
    expect(result.current.pending).toBe(0);
  });

  test("undo is a no-op while its target verdict is already being flushed", async () => {
    let resolvePost!: () => void;
    const postGate = new Promise<void>((resolve) => {
      resolvePost = resolve;
    });
    vi.stubGlobal("fetch", vi.fn(async (url: string, init?: RequestInit) => {
      if (String(url).includes("/api/queue/")) {
        return new Response(JSON.stringify(QUEUE), { status: 200 });
      }
      if (String(url).includes("/api/decisions")) {
        posted.push(JSON.parse(String(init!.body)));
        await postGate;
        return new Response(JSON.stringify({ appended: 1 }), { status: 200 });
      }
      throw new Error(`unexpected fetch ${url}`);
    }));

    const { result } = renderHook(() => useReview("domains"));
    await waitFor(() => expect(result.current.items.length).toBe(2));

    act(() => result.current.verdict("keep")); // item a, buffered

    let flushPromise!: Promise<void>;
    act(() => {
      flushPromise = result.current.flush(); // POST for [a] is now in flight, unresolved
    });

    act(() => result.current.undo()); // a is already being posted: undo is a no-op
    expect(result.current.pending).toBe(1);
    expect(result.current.position).toBe(1);

    resolvePost();
    await act(async () => {
      await flushPromise;
    });

    expect(result.current.pending).toBe(0);
    expect(result.current.decided).toBe(1);
  });

  test("undo still removes a verdict recorded after a flush started", async () => {
    let resolvePost!: () => void;
    const postGate = new Promise<void>((resolve) => {
      resolvePost = resolve;
    });
    vi.stubGlobal("fetch", vi.fn(async (url: string, init?: RequestInit) => {
      if (String(url).includes("/api/queue/")) {
        return new Response(JSON.stringify(QUEUE), { status: 200 });
      }
      if (String(url).includes("/api/decisions")) {
        posted.push(JSON.parse(String(init!.body)));
        await postGate;
        return new Response(JSON.stringify({ appended: 1 }), { status: 200 });
      }
      throw new Error(`unexpected fetch ${url}`);
    }));

    const { result } = renderHook(() => useReview("domains"));
    await waitFor(() => expect(result.current.items.length).toBe(2));

    act(() => result.current.verdict("keep")); // item a, buffered

    let flushPromise!: Promise<void>;
    act(() => {
      flushPromise = result.current.flush(); // POST for [a] is now in flight, unresolved
    });

    act(() => result.current.verdict("veto")); // item b, recorded mid-flush
    expect(result.current.pending).toBe(2);

    act(() => result.current.undo()); // removes b, the entry after the in-flight prefix
    expect(result.current.pending).toBe(1);
    expect(result.current.position).toBe(1);

    resolvePost();
    await act(async () => {
      await flushPromise;
    });

    expect(result.current.pending).toBe(0); // no over-trim: a was posted, b was undone
    expect(posted.length).toBe(1);
  });

  test("undo is not gated by an unrelated in-flight mount-restore POST", async () => {
    localStorage.setItem(
      "curate-draft-domains",
      JSON.stringify([{ item_id: "c".repeat(64), mode: "domains", verdict: "keep", ts: "2026-08-31T00:00:00+00:00" }]),
    );
    let resolveRestore!: () => void;
    const restoreGate = new Promise<void>((resolve) => {
      resolveRestore = resolve;
    });
    vi.stubGlobal("fetch", vi.fn(async (url: string, init?: RequestInit) => {
      if (String(url).includes("/api/queue/")) {
        return new Response(JSON.stringify(QUEUE), { status: 200 });
      }
      if (String(url).includes("/api/decisions")) {
        posted.push(JSON.parse(String(init!.body)));
        await restoreGate;
        return new Response(JSON.stringify({ appended: 1 }), { status: 200 });
      }
      throw new Error(`unexpected fetch ${url}`);
    }));

    const { result } = renderHook(() => useReview("domains"));
    await waitFor(() => expect(result.current.items.length).toBe(2));
    await waitFor(() => expect(posted.length).toBe(1)); // restore POST fired, still unresolved

    act(() => result.current.verdict("keep")); // fresh verdict, unrelated to the restore batch
    expect(result.current.pending).toBe(1);

    act(() => result.current.undo()); // must not be gated by the unrelated restore in flight
    expect(result.current.pending).toBe(0);

    resolveRestore();
    await waitFor(() => expect(result.current.decided).toBe(1)); // only the restored batch counted

    expect(posted.length).toBe(1); // the undone fresh verdict was never posted
  });
});
