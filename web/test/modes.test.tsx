// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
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

afterEach(() => {
  cleanup(); // no globals:true/setupFiles here, so RTL's auto-cleanup never registers
  vi.unstubAllGlobals();
});

test("domains mode shows the current candidate with counts", async () => {
  render(<App initialMode="domains" />);
  await waitFor(() => screen.getByText("docs.example.com"));
  expect(screen.getByText(/3 visits/)).toBeTruthy();
  expect(screen.getByText(/5 \/ 7/)).toBeTruthy(); // progress header
});

test("keyboard k advances to the next candidate", async () => {
  render(<App initialMode="domains" />);
  await waitFor(() => screen.getByText("docs.example.com"));
  fireEvent.keyDown(window, { key: "k" });
  await waitFor(() => screen.getByText("example.org"));
});

test("finishing the queue shows the done state", async () => {
  render(<App initialMode="domains" />);
  await waitFor(() => screen.getByText("docs.example.com"));
  fireEvent.keyDown(window, { key: "k" });
  fireEvent.keyDown(window, { key: "v" });
  await waitFor(() => screen.getByText(/all done/i));
});

test("bulk tail action vetoes remaining low-visit domains in one flush", async () => {
  render(<App initialMode="domains" />);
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
  render(<App initialMode="domains" />);
  await waitFor(() => screen.getByText("docs.example.com"));
  fireEvent.click(screen.getByRole("button", { name: "pages" }));
  await waitFor(() => screen.getByText(/nothing to review/i));
});

test("browser chords (cmd/ctrl/alt held) are ignored, not recorded as verdicts", async () => {
  render(<App initialMode="domains" />);
  await waitFor(() => screen.getByText("docs.example.com"));
  fireEvent.keyDown(window, { key: "k", metaKey: true });
  // Give any (incorrect) state update a chance to land, then assert nothing moved.
  await new Promise((r) => setTimeout(r, 0));
  expect(screen.getByText("docs.example.com")).toBeTruthy();
});

test("keydown targeting the threshold input does not trigger a shortcut", async () => {
  render(<App initialMode="domains" />);
  await waitFor(() => screen.getByText("docs.example.com"));
  const input = screen.getByRole("spinbutton") as HTMLInputElement;
  fireEvent.keyDown(input, { key: "s" });
  await new Promise((r) => setTimeout(r, 0));
  expect(screen.getByText("docs.example.com")).toBeTruthy();
});
