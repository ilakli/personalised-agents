// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, expect, test, vi } from "vitest";
import { App } from "../src/App";

const ITEM = {
  item_id: "9".repeat(64),
  kind: "cluster",
  cluster_id: 0,
  label: "Coastal guides",
  active: true,
  since: "2026-06",
  stage: "evaluating",
  narrative: "You keep returning to coastal guides [repeat visits: 23]. Sessions are short [median dwell: 90s]. Interest is rising [rising since 2026-06].",
  evidence_tags: ["repeat visits: 23", "median dwell: 90s", "rising since 2026-06"],
};

let posted: any[];

beforeEach(() => {
  posted = [];
  localStorage.clear();
  vi.stubGlobal("fetch", vi.fn(async (url: string, init?: RequestInit) => {
    if (String(url).includes("/api/queue/intent")) {
      return new Response(JSON.stringify({ items: [ITEM], decided: 1, total: 2 }), { status: 200 });
    }
    if (String(url).includes("/api/queue/")) {
      return new Response(JSON.stringify({ items: [], decided: 0, total: 0 }), { status: 200 });
    }
    if (String(url).includes("/api/decisions")) {
      posted.push(JSON.parse(String(init!.body)));
      return new Response(JSON.stringify({ appended: 1 }), { status: 200 });
    }
    throw new Error(`unexpected fetch ${url}`);
  }));
});

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

async function openIntent() {
  render(<App />);
  fireEvent.click(await screen.findByRole("button", { name: "intent" }));
  await waitFor(() => screen.getByText("Coastal guides"));
}

test("intent tab shows label, chips and muted evidence tags", async () => {
  await openIntent();
  expect(screen.getByText("evaluating")).toBeTruthy();
  expect(screen.getByText(/since 2026-06/, { selector: ".chip" })).toBeTruthy();
  const tag = screen.getByText("[repeat visits: 23]");
  expect(tag.className).toContain("tag");
  expect(screen.getByText(/1 \/ 2/)).toBeTruthy();
});

test("k records a keep in intent mode", async () => {
  await openIntent();
  fireEvent.keyDown(window, { key: "k" });
  await waitFor(() => screen.getByText(/all done/i));
  window.dispatchEvent(new Event("pagehide"));
  await waitFor(() => expect(posted.length).toBe(1));
  expect(posted[0].decisions[0]).toMatchObject({ item_id: ITEM.item_id, mode: "intent", verdict: "keep" });
});

test("e opens a textarea over the narrative and save posts the edited narrative", async () => {
  await openIntent();
  fireEvent.keyDown(window, { key: "e" });
  const textarea = (await screen.findByRole("textbox")) as HTMLTextAreaElement;
  expect(textarea.value).toBe(ITEM.narrative);
  fireEvent.change(textarea, { target: { value: "You are weighing a coastal move." } });
  // keys are suppressed while the panel is open
  fireEvent.keyDown(window, { key: "k" });
  expect(posted.length).toBe(0);
  fireEvent.click(screen.getByText("save edit"));
  await waitFor(() => expect(posted.length).toBe(1));
  expect(posted[0].decisions[0]).toMatchObject({
    mode: "intent", verdict: "edit", payload: { narrative: "You are weighing a coastal move." },
  });
});

test("r records a reject without a reason panel", async () => {
  await openIntent();
  fireEvent.keyDown(window, { key: "r" });
  await waitFor(() => screen.getByText(/all done/i));
  window.dispatchEvent(new Event("pagehide"));
  await waitFor(() => expect(posted.length).toBe(1));
  expect(posted[0].decisions[0]).toMatchObject({ mode: "intent", verdict: "reject" });
  expect(posted[0].decisions[0].reason).toBeUndefined();
});
