import { useEffect, useState } from "react";
import { DomainsMode } from "./DomainsMode";
import { PagesMode } from "./PagesMode";
import { useReview } from "./useReview";

export type Mode = "domains" | "pages";

export function App() {
  const [mode, setMode] = useState<Mode>("domains");
  return (
    <div className="shell">
      <div className="tabs">
        {(["domains", "pages"] as Mode[]).map((m) => (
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
    const onKey = (event: KeyboardEvent) => {
      if (event.metaKey || event.ctrlKey || event.altKey) return;
      const target = event.target as HTMLElement | null;
      if (target instanceof HTMLInputElement || target instanceof HTMLTextAreaElement) return;
      if (event.key === "k") review.verdict("keep");
      else if (event.key === "v") review.verdict("veto");
      else if (event.key === "s") review.skip();
      else if (event.key === "u") review.undo();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [review]);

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

  return (
    <>
      <p className="progress">
        {review.decided + review.pending} / {review.total} decided
        {review.pending > 0 && ` (${review.pending} unsaved)`}
      </p>
      {mode === "domains" ? <DomainsMode review={review} /> : <PagesMode review={review} />}
    </>
  );
}
