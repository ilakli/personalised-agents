// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, expect, test, vi } from "vitest";
import { App } from "../src/App";

const PROFILE = { item_id: "s".repeat(64), text: "Keep answers short and blunt.", axes: { length: "short", tone: "blunt" } };

let queue: any[];
let decided: number;
let total: number;
let posted: any[];

beforeEach(() => {
  posted = [];
  queue = [PROFILE];
  decided = 0;
  total = 1;
  localStorage.clear();
  vi.stubGlobal("fetch", vi.fn(async (url: string, init?: RequestInit) => {
    if (String(url).includes("/api/queue/style")) {
      return new Response(JSON.stringify({ items: queue, decided, total }), { status: 200 });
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

async function openStyle() {
  render(<App />);
  fireEvent.click(await screen.findByRole("button", { name: "style" }));
  await new Promise((r) => setTimeout(r, 30));
}

test("shows the profile and the settled axes", async () => {
  await openStyle();
  expect(screen.getByText(PROFILE.text)).toBeTruthy();
  expect(screen.getByText(/length: short/)).toBeTruthy();
  expect(screen.getByText(/tone: blunt/)).toBeTruthy();
});

test("k keeps", async () => {
  await openStyle();
  fireEvent.keyDown(window, { key: "k" });
  await waitFor(() => expect(posted.length).toBe(1));
  expect(posted[0].decisions[0]).toMatchObject({ item_id: PROFILE.item_id, mode: "style", verdict: "keep" });
});

test("e, change, save edit records the edit", async () => {
  await openStyle();
  fireEvent.keyDown(window, { key: "e" });
  const box = screen.getByRole("textbox") as HTMLTextAreaElement;
  expect(box.value).toBe(PROFILE.text);
  fireEvent.change(box, { target: { value: "Short. Blunt. No hedging." } });
  fireEvent.click(screen.getByRole("button", { name: "save edit" }));
  await waitFor(() => expect(posted.length).toBe(1));
  expect(posted[0].decisions[0]).toMatchObject({ mode: "style", verdict: "edit", payload: { text: "Short. Blunt. No hedging." } });
});

test("save edit is disabled while blank", async () => {
  await openStyle();
  fireEvent.keyDown(window, { key: "e" });
  fireEvent.change(screen.getByRole("textbox"), { target: { value: " " } });
  expect((screen.getByRole("button", { name: "save edit" }) as HTMLButtonElement).disabled).toBe(true);
});

test("empty states", async () => {
  queue = [];
  total = 0;
  await openStyle();
  expect(screen.getByText(/no profile yet/)).toBeTruthy();
  cleanup();
  decided = 1;
  total = 1;
  await openStyle();
  expect(screen.getByText(/reviewed/)).toBeTruthy();
});
