import { useEffect, useState } from "react";
import { DomainsMode } from "./DomainsMode";
import { ExamplesMode } from "./ExamplesMode";
import { guardedKey } from "./keys";
import { PagesMode } from "./PagesMode";
import { useReview } from "./useReview";

export type Mode = "domains" | "pages" | "examples";

export function App() {
  const [mode, setMode] = useState<Mode>("domains");
  return (
    <div className="shell">
      <div className="tabs">
        {(["domains", "pages", "examples"] as Mode[]).map((m) => (
          <button key={m} className={m === mode ? "active" : ""} onClick={() => setMode(m)}>
            {m}
          </button>
        ))}
      </div>
      <ModeView key={mode} mode={mode} />
    </div>
  );
}

function ModeView({ mode }: { mode: Mode }) {
  const review = useReview(mode);

  useEffect(() => {
    // examples mode owns all of its keys itself (it needs to no-op while its
    // edit/reject panel is open, which App has no visibility into) — see
    // ExamplesMode's own guardedKey listener.
    if (mode === "examples") return;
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
      ) : (
        <ExamplesMode review={review} />
      )}
    </>
  );
}
