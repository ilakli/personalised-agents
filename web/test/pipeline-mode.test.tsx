// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, expect, test, vi } from "vitest";
import { App } from "../src/App";

const step = (id: string, title: string, state: string, extra: Record<string, unknown> = {}) => ({
  id, title, state, summary: "", blocked_by: [], tab: null, hint: null, actions: [], ...extra,
});

const STATUS = {
  version: 1,
  next: {
    phase: "curate", step: "intent", kind: "review", title: "Review your intent narratives",
    summary: "12 of 12 to review", why: "They feed the cheat sheet and the training data.",
    action: null, tab: "intent", hint: null,
  },
  phases: [
    { id: "curate", title: "Curate data", state: "review", summary: "intent: 12 of 12 to review", steps: [
      step("extract", "extract", "done", { summary: "62,433 visits" }),
      step("intent", "intent", "review", { summary: "12 of 12 to review", tab: "intent" }),
    ] },
    { id: "evals", title: "Prepare evals", state: "blocked", summary: "eval set: needs a reviewed global card", steps: [
      step("evalset", "eval set", "blocked", { blocked_by: ["a reviewed global card"] }),
      step("modal", "modal", "ready", { summary: "not connected", actions: ["modal-connect"] }),
    ] },
    { id: "train", title: "Train", state: "blocked", summary: "synthesize: needs a reviewed global card", steps: [] },
    { id: "compare", title: "Compare", state: "blocked", summary: "adapter smoke: needs a trained adapter (train)", steps: [] },
  ],
  actions: {
    "modal-connect": {
      id: "modal-connect", label: "Connect Modal", command: "uv run modal token new",
      sends: "opens your browser to log in to Modal", cost: "free", keys: [],
    },
  },
  keys: { anthropic: true, together: false, openai: false, modal: false },
};

let calls: string[];
let failPipeline: boolean;

beforeEach(() => {
  calls = [];
  failPipeline = false;
  localStorage.clear();
  vi.stubGlobal("fetch", vi.fn(async (url: string) => {
    calls.push(String(url));
    if (String(url).includes("/api/pipeline")) {
      return failPipeline
        ? new Response(JSON.stringify({ error: "status failed (exit 1): boom" }), { status: 500 })
        : new Response(JSON.stringify(STATUS), { status: 200 });
    }
    if (String(url).includes("/api/queue/")) {
      return new Response(JSON.stringify({ items: [], decided: 0, total: 0 }), { status: 200 });
    }
    throw new Error(`unexpected fetch ${url}`);
  }));
});

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

test("the app opens on the pipeline tab", async () => {
  render(<App />);
  expect(screen.getAllByRole("button")[0].textContent).toBe("pipeline");
  expect(screen.getByRole("button", { name: "pipeline" }).className).toBe("active");
  await screen.findByText("Next: Review your intent narratives");
  expect(screen.getByText("They feed the cheat sheet and the training data.")).toBeTruthy();
});

test("the current phase is expanded and others open on click", async () => {
  render(<App />);
  await screen.findByText("62,433 visits");
  expect(screen.queryByText("eval set")).toBeNull();
  fireEvent.click(screen.getByRole("button", { name: /Prepare evals/ }));
  expect(screen.getByText("needs: a reviewed global card")).toBeTruthy();
  expect(screen.getByText("uv run modal token new")).toBeTruthy();
});

test("the Next card opens the review tab", async () => {
  render(<App />);
  fireEvent.click(await screen.findByRole("button", { name: "open intent tab" }));
  await waitFor(() => expect(calls.some((url) => url.includes("/api/queue/intent"))).toBe(true));
  expect(screen.getByRole("button", { name: "intent" }).className).toBe("active");
});

test("r refreshes and n performs Next", async () => {
  render(<App />);
  await screen.findByText("Next: Review your intent narratives");
  fireEvent.keyDown(window, { key: "r" });
  await waitFor(() => expect(calls.filter((url) => url.includes("/api/pipeline")).length).toBe(2));
  fireEvent.keyDown(window, { key: "n" });
  await waitFor(() => expect(screen.getByRole("button", { name: "intent" }).className).toBe("active"));
});

test("the keys line shows presence only", async () => {
  render(<App />);
  await screen.findByText(/Anthropic ✓ · Together – · OpenAI – · Modal –/);
});

test("status error is shown", async () => {
  failPipeline = true;
  render(<App />);
  await screen.findByText(/Could not read the pipeline status/);
  expect(screen.getByText(/status failed \(exit 1\): boom/)).toBeTruthy();
  expect(screen.getByText(/uv run personalised-agents status/)).toBeTruthy();
});
