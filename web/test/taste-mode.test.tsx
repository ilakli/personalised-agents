// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, expect, test, vi } from "vitest";
import { App } from "../src/App";

const PAIR_1 = { item_id: "p".repeat(64), question: "How do I cook rice?", a: "Boil it.\n**Done.**", b: "Rinse, then simmer." };
const PAIR_2 = { item_id: "q".repeat(64), question: "Why is the sky blue?", a: "Scattering.", b: "Rayleigh scattering of sunlight." };

let queue: any[];
let decided: number;
let total: number;
let posted: any[];

beforeEach(() => {
  posted = [];
  queue = [];
  decided = 0;
  total = 0;
  localStorage.clear();
  vi.stubGlobal("fetch", vi.fn(async (url: string, init?: RequestInit) => {
    if (String(url).includes("/api/queue/taste")) {
      return new Response(JSON.stringify({ items: queue, decided, total: total || queue.length }), { status: 200 });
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

async function openTaste() {
  render(<App />);
  fireEvent.click(await screen.findByRole("button", { name: "taste" }));
  await new Promise((r) => setTimeout(r, 20));
}

test("a shows the pair, records the pick and asks the server for the next one", async () => {
  queue = [PAIR_1, PAIR_2];
  await openTaste();
  expect(screen.getByText(PAIR_1.question)).toBeTruthy();
  expect(screen.getByText("Done.").tagName).toBe("STRONG");
  expect(screen.getByText("A")).toBeTruthy();
  expect(screen.getByText("B")).toBeTruthy();
  queue = [PAIR_2];
  fireEvent.keyDown(window, { key: "a" });
  await waitFor(() => screen.getByText(PAIR_2.question));
  expect(posted[0].decisions[0]).toMatchObject({ item_id: PAIR_1.item_id, mode: "taste", verdict: "a" });
});

test("n then edit B saves the edited text as neither", async () => {
  queue = [PAIR_1];
  await openTaste();
  fireEvent.keyDown(window, { key: "n" });
  fireEvent.click(screen.getByRole("button", { name: "edit B" }));
  const box = screen.getByRole("textbox") as HTMLTextAreaElement;
  expect(box.value).toBe(PAIR_1.b);
  fireEvent.change(box, { target: { value: "Mine." } });
  queue = [];
  fireEvent.click(screen.getByRole("button", { name: "save" }));
  await waitFor(() => expect(posted.length).toBe(1));
  expect(posted[0].decisions[0]).toMatchObject({ verdict: "neither", payload: { base: "b", text: "Mine." } });
});

test("save is disabled while the text is blank", async () => {
  queue = [PAIR_1];
  await openTaste();
  fireEvent.keyDown(window, { key: "n" });
  fireEvent.click(screen.getByRole("button", { name: "edit A" }));
  fireEvent.change(screen.getByRole("textbox"), { target: { value: "  " } });
  expect((screen.getByRole("button", { name: "save" }) as HTMLButtonElement).disabled).toBe(true);
  fireEvent.click(screen.getByRole("button", { name: "cancel" }));
  expect(screen.queryByRole("textbox")).toBeNull();
});

test("keys do nothing while the neither panel is open", async () => {
  queue = [PAIR_1, PAIR_2];
  await openTaste();
  fireEvent.keyDown(window, { key: "n" });
  fireEvent.keyDown(window, { key: "a" });
  fireEvent.keyDown(window, { key: "b" });
  await new Promise((r) => setTimeout(r, 30));
  expect(posted.length).toBe(0);
  expect(screen.getByText(PAIR_1.question)).toBeTruthy();
});

test("u takes back the last pick", async () => {
  queue = [PAIR_1, PAIR_2];
  await openTaste();
  queue = [PAIR_2];
  fireEvent.keyDown(window, { key: "b" });
  await waitFor(() => screen.getByText(PAIR_2.question));
  queue = [PAIR_1, PAIR_2];
  fireEvent.keyDown(window, { key: "u" });
  await waitFor(() => screen.getByText(PAIR_1.question));
  expect(posted[1].decisions[0]).toMatchObject({ item_id: PAIR_1.item_id, mode: "taste", verdict: "undecided" });
});

test("u with no pick this visit does nothing", async () => {
  queue = [PAIR_1];
  await openTaste();
  fireEvent.keyDown(window, { key: "u" });
  await new Promise((r) => setTimeout(r, 30));
  expect(posted.length).toBe(0);
});

test("empty states", async () => {
  queue = [];
  total = 0;
  await openTaste();
  expect(screen.getByText(/no pairs yet/)).toBeTruthy();
  cleanup();
  decided = 3;
  total = 3;
  await openTaste();
  expect(screen.getByText(/all picked/)).toBeTruthy();
});

test("a structured answer renders a heading, list items and bold", async () => {
  queue = [{ ...PAIR_1, a: "## Steps\n\n- Rinse the **rice**\n- Simmer\n\n1. Rest\n2) Serve", b: "plain" }];
  await openTaste();
  expect(screen.getByRole("heading", { name: "Steps" })).toBeTruthy();
  expect(screen.getAllByRole("listitem").map((li) => li.textContent)).toEqual(["Rinse the rice", "Simmer", "Rest", "Serve"]);
  expect(screen.getByText("rice").tagName).toBe("STRONG");
});

test("HTML in an answer shows as text, not markup", async () => {
  queue = [{ ...PAIR_1, a: "<script>alert(1)</script> <b>hi</b>", b: "plain" }];
  await openTaste();
  expect(screen.getByText("<script>alert(1)</script> <b>hi</b>")).toBeTruthy();
  expect(document.querySelector(".answer script, .answer b")).toBeNull();
});
