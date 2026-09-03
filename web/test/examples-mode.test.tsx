// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, expect, test, vi } from "vitest";
import { App } from "../src/App";

const ITEM = {
  item_id: "1".repeat(64),
  example_type: "recall",
  messages: [
    { role: "user", content: "what did I read about widgets?" },
    { role: "assistant", content: "You read the Widget Guide." },
  ],
  grounding_count: 1,
  flags: ["short-answer"],
};

let posted: any[];

beforeEach(() => {
  posted = [];
  localStorage.clear();
  vi.stubGlobal("fetch", vi.fn(async (url: string, init?: RequestInit) => {
    if (String(url).includes("/api/queue/examples")) {
      return new Response(
        JSON.stringify({ items: [ITEM], decided: 2, total: 3, reason_tally: { generic: 2 } }),
        { status: 200 },
      );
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

async function openExamples() {
  render(<App />);
  fireEvent.click(await screen.findByRole("button", { name: "examples" }));
  await waitFor(() => screen.getByText(/Widget Guide/));
}

test("examples tab shows messages, flags and the reason tally", async () => {
  await openExamples();
  expect(screen.getByText("what did I read about widgets?")).toBeTruthy();
  expect(screen.getByText(/short-answer/)).toBeTruthy();
  expect(screen.getByText(/generic: 2/)).toBeTruthy();
});

test("r shows reason buttons and records a coded reject", async () => {
  await openExamples();
  fireEvent.keyDown(window, { key: "r" });
  fireEvent.click(await screen.findByRole("button", { name: "wrong-tone" }));
  await waitFor(() => expect(posted.length).toBe(1));
  const decision = posted[0].decisions[0];
  expect(decision.verdict).toBe("reject");
  expect(decision.reason).toBe("wrong-tone");
  expect(decision.mode).toBe("examples");
});

test("e opens an editor and saving records an edit with full messages", async () => {
  await openExamples();
  fireEvent.keyDown(window, { key: "e" });
  const box = (await screen.findByRole("textbox")) as HTMLTextAreaElement;
  fireEvent.change(box, { target: { value: "You read the Widget Guide, twice." } });
  fireEvent.click(screen.getByRole("button", { name: /save/i }));
  await waitFor(() => expect(posted.length).toBe(1));
  const decision = posted[0].decisions[0];
  expect(decision.verdict).toBe("edit");
  expect(decision.payload.messages[1].content).toBe("You read the Widget Guide, twice.");
  expect(decision.payload.messages[0].content).toBe("what did I read about widgets?");
});

test("typing in the editor does not trigger k/e/r shortcuts", async () => {
  await openExamples();
  fireEvent.keyDown(window, { key: "e" });
  const box = await screen.findByRole("textbox");
  fireEvent.keyDown(box, { key: "r" });
  expect(screen.queryByRole("button", { name: "hallucinated" })).toBeNull();
});

test("k while the edit panel is open does not discard the edit or record a verdict", async () => {
  await openExamples();
  fireEvent.keyDown(window, { key: "e" });
  await screen.findByRole("textbox");
  fireEvent.keyDown(window, { key: "k" });
  await new Promise((r) => setTimeout(r, 0));
  expect(posted.length).toBe(0);
  expect(screen.getByRole("textbox")).toBeTruthy();
});

test("k with the panel closed keeps and advances on the examples tab", async () => {
  await openExamples();
  fireEvent.keyDown(window, { key: "k" });
  await waitFor(() => screen.getByText(/all done|nothing to review/i));
});

test("reject with a note posts 'code: note'; without a note posts the bare code", async () => {
  await openExamples();
  fireEvent.keyDown(window, { key: "r" });
  const note = await screen.findByPlaceholderText(/note/i);
  fireEvent.change(note, { target: { value: "too bland" } });
  fireEvent.click(screen.getByRole("button", { name: "generic" }));
  await waitFor(() => expect(posted.length).toBe(1));
  expect(posted[0].decisions[0].reason).toBe("generic: too bland");
});

test("reject without typing a note posts the bare code", async () => {
  await openExamples();
  fireEvent.keyDown(window, { key: "r" });
  await screen.findByPlaceholderText(/note/i);
  fireEvent.click(screen.getByRole("button", { name: "other" }));
  await waitFor(() => expect(posted.length).toBe(1));
  expect(posted[0].decisions[0].reason).toBe("other");
});

test("typing 'k' in the reject note does not record a keep verdict", async () => {
  await openExamples();
  fireEvent.keyDown(window, { key: "r" });
  const note = await screen.findByPlaceholderText(/note/i);
  fireEvent.keyDown(note, { key: "k" });
  await new Promise((r) => setTimeout(r, 0));
  expect(posted.length).toBe(0);
  expect(screen.getByPlaceholderText(/note/i)).toBeTruthy();
});
