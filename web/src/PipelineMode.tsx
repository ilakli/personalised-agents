import { useCallback, useEffect, useState } from "react";
import { getJson } from "./api";
import type { Mode } from "./App";
import { guardedKey } from "./keys";

interface PipelineStep {
  id: string;
  title: string;
  state: string;
  summary: string;
  blocked_by: string[];
  tab: string | null;
  hint: string | null;
  actions: string[];
}
interface PipelinePhase { id: string; title: string; state: string; summary: string; steps: PipelineStep[] }
interface PipelineAction { id: string; label: string; command: string; sends: string; cost: string }
interface PipelineNext {
  phase: string | null;
  kind: "review" | "run" | "blocked" | "done";
  title: string;
  summary: string;
  why: string;
  action: string | null;
  tab: string | null;
  hint: string | null;
}
interface PipelineStatus {
  next: PipelineNext;
  phases: PipelinePhase[];
  actions: Record<string, PipelineAction>;
  keys: Record<string, boolean>;
}

const GLYPH: Record<string, string> = { done: "✓", review: "●", ready: "▶", blocked: "·", stale: "!", running: "…" };
const KEY_LABELS: [string, string][] = [["anthropic", "Anthropic"], ["together", "Together"], ["openai", "OpenAI"], ["modal", "Modal"]];
const REVIEW_TABS = new Set(["domains", "pages", "examples", "intent", "taste", "style"]);
const ACTIONABLE = new Set(["review", "ready", "stale"]);

export function PipelineMode({ openTab }: { openTab: (mode: Mode) => void }) {
  const [status, setStatus] = useState<PipelineStatus | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [expanded, setExpanded] = useState<Set<string> | null>(null);

  const refresh = useCallback(async () => {
    try {
      setStatus((await getJson("/api/pipeline")) as PipelineStatus);
      setError(null);
    } catch (e) {
      setError((e as Error).message);
    }
  }, []);

  useEffect(() => {
    void refresh();
  }, [refresh]);

  const reviewTab = status?.next.kind === "review" && status.next.tab && REVIEW_TABS.has(status.next.tab)
    ? (status.next.tab as Mode)
    : null;

  useEffect(() => {
    const onKey = guardedKey((key) => {
      if (key === "r") void refresh();
      else if (key === "n" && reviewTab) openTab(reviewTab);
    });
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [refresh, reviewTab, openTab]);

  if (error) {
    return (
      <div className="card">
        <p className="flags">Could not read the pipeline status: {error}</p>
        <p className="meta">Run <code>uv run personalised-agents status</code> in a terminal to see why.</p>
      </div>
    );
  }
  if (!status) return <p className="progress">reading pipeline status…</p>;

  const current = status.next.phase ?? status.phases.find((p) => p.state !== "done")?.id ?? null;
  const open = expanded ?? new Set(current ? [current] : []);
  const toggle = (id: string) => {
    const next = new Set(open);
    if (next.has(id)) next.delete(id);
    else next.add(id);
    setExpanded(next);
  };
  const next = status.next;
  const nextAction = next.action ? status.actions[next.action] : undefined;

  return (
    <>
      <div className="card next">
        <h2>Next: {next.title}</h2>
        {next.summary && <p className="meta">{next.summary}</p>}
        <p className="summary">{next.why}</p>
        {next.hint && <p className="summary">{next.hint}</p>}
        {reviewTab && <button onClick={() => openTab(reviewTab)}>open {reviewTab} tab</button>}
        {nextAction && (
          <p className="meta">
            run <code>{nextAction.command}</code> · {nextAction.cost} · sends: {nextAction.sends}
          </p>
        )}
      </div>
      {status.phases.map((phase, index) => (
        <div key={phase.id} className="phase">
          <button className="phase-title" onClick={() => toggle(phase.id)}>
            {index + 1} {phase.title}{" "}
            <span className="meta">{GLYPH[phase.state] ?? ""} {phase.summary}</span>
          </button>
          {open.has(phase.id) && (
            <ul className="steps">
              {phase.steps.map((step) => (
                <li key={step.id} className="step">
                  <span className="glyph">{GLYPH[step.state] ?? "?"}</span>
                  <span className="step-title">{step.title}</span>{" "}
                  <span className="meta">
                    {step.state === "blocked" ? `needs: ${step.blocked_by.join(", ")}` : step.summary}
                  </span>
                  {step.state === "review" && step.tab && REVIEW_TABS.has(step.tab) && (
                    <button className="link" onClick={() => openTab(step.tab as Mode)}>review</button>
                  )}
                  {ACTIONABLE.has(step.state) && step.actions.map((id) =>
                    status.actions[id] ? <code key={id} className="cmd">{status.actions[id].command}</code> : null,
                  )}
                </li>
              ))}
            </ul>
          )}
        </div>
      ))}
      <p className="keys">
        {KEY_LABELS.map(([id, label]) => `${label} ${status.keys[id] ? "✓" : "–"}`).join(" · ")}
        {"   "}<kbd>n</kbd> next · <kbd>r</kbd> refresh
      </p>
    </>
  );
}
