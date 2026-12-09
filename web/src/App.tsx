import { useEffect, useState } from "react";
import { ArenaMode } from "./ArenaMode";
import { DomainsMode } from "./DomainsMode";
import { ExamplesMode } from "./ExamplesMode";
import { IntentMode } from "./IntentMode";
import { guardedKey } from "./keys";
import { PagesMode } from "./PagesMode";
import { PipelineMode } from "./PipelineMode";
import { StyleMode } from "./StyleMode";
import { TasteMode } from "./TasteMode";
import { useReview } from "./useReview";

export type ReviewMode = "domains" | "pages" | "examples" | "intent" | "taste" | "style" | "arena";
export type Mode = "pipeline" | ReviewMode;
const MODES: Mode[] = ["pipeline", "domains", "pages", "examples", "intent", "taste", "style", "arena"];

export function App({ initialMode = "pipeline" }: { initialMode?: Mode }) {
  const [mode, setMode] = useState<Mode>(initialMode);
  return (
    <div className="shell">
      <div className="tabs">
        {MODES.map((m) => (
          <button key={m} className={m === mode ? "active" : ""} onClick={() => setMode(m)}>
            {m}
          </button>
        ))}
      </div>
      {mode === "pipeline" ? <PipelineMode openTab={setMode} /> : <ModeView key={mode} mode={mode} />}
    </div>
  );
}

function ModeView({ mode }: { mode: ReviewMode }) {
  const review = useReview(mode);

  useEffect(() => {
    // examples and intent modes own all of their keys themselves (they need
    // to no-op while their edit/reject panel is open, which App has no
    // visibility into) — see ExamplesMode's and IntentMode's own guardedKey
    // listeners.
    if (mode === "examples" || mode === "intent" || mode === "taste" || mode === "style" || mode === "arena") return;
    const onKey = guardedKey((key) => {
      if (key === "k") review.verdict("keep");
      else if (key === "v") review.verdict("veto");
      else if (key === "s") review.skip();
      else if (key === "u") review.undo();
    });
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [review, mode]);

  useEffect(() => {
    // Flush whatever is buffered when the tab is hidden or closed.
    const onHide = () => review.flush();
    window.addEventListener("visibilitychange", onHide);
    window.addEventListener("pagehide", onHide);
    return () => {
      window.removeEventListener("visibilitychange", onHide);
      window.removeEventListener("pagehide", onHide);
    };
  }, [review]);

  const reasonTally = review.extra.reason_tally as Record<string, number> | undefined;

  return (
    <>
      <p className="progress">
        {review.decided + review.pending} / {review.total} decided
        {review.pending > 0 && ` (${review.pending} unsaved)`}
      </p>
      {reasonTally && Object.keys(reasonTally).length > 0 && (
        <p className="tally">
          {Object.entries(reasonTally).map(([c, n]) => `${c}: ${n}`).join(" · ")}
        </p>
      )}
      {mode === "domains" ? (
        <DomainsMode review={review} />
      ) : mode === "pages" ? (
        <PagesMode review={review} />
      ) : mode === "intent" ? (
        <IntentMode review={review} />
      ) : mode === "taste" ? (
        <TasteMode review={review} />
      ) : mode === "style" ? (
        <StyleMode review={review} />
      ) : mode === "arena" ? (
        <ArenaMode review={review} />
      ) : (
        <ExamplesMode review={review} />
      )}
    </>
  );
}
