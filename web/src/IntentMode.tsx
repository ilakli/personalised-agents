import { useEffect, useState } from "react";
import { guardedKey } from "./keys";
import type { useReview } from "./useReview";

interface IntentItem {
  kind: string;
  cluster_id: number | null;
  label: string;
  active: boolean;
  since: string;
  stage: string;
  narrative: string;
  evidence_tags: string[];
}

// Evidence tags stay inline (they are the grounding) but rendered muted.
function renderTagged(text: string) {
  return text.split(/(\[[^\]]*\])/).map((part, index) =>
    part.startsWith("[") && part.endsWith("]")
      ? <span key={index} className="tag">{part}</span>
      : <span key={index}>{part}</span>,
  );
}

export function IntentMode({ review }: { review: ReturnType<typeof useReview> }) {
  const [panel, setPanel] = useState<"none" | "edit">("none");
  const [draft, setDraft] = useState("");
  const item = review.current as unknown as IntentItem | undefined;

  useEffect(() => {
    // intent mode owns k/e/r/s/u itself (App's shared handler no-ops for
    // this mode) so every key is suppressed while the edit panel is open.
    const onKey = guardedKey((key) => {
      if (!item || panel !== "none") return;
      if (key === "k") review.verdict("keep");
      else if (key === "e") {
        setDraft(item.narrative);
        setPanel("edit");
      } else if (key === "r") review.verdict("reject");
      else if (key === "s") review.skip();
      else if (key === "u") review.undo();
    });
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [item, panel, review]);

  useEffect(() => {
    setPanel("none");
  }, [review.position]);

  if (!item) {
    return review.total === 0 ? (
      <p className="meta">nothing to review — run enrich --intent first</p>
    ) : (
      <p className="done">all done — every intent record is decided</p>
    );
  }

  const saveEdit = () => {
    const narrative = draft.trim();
    if (!narrative) return;
    review.verdict("edit", { payload: { narrative } });
    review.flush();
    setPanel("none");
  };

  return (
    <div className="card">
      <h2>{item.label}</h2>
      <p className="meta">
        <span className="chip">{item.kind}</span>
        <span className="chip">{item.active ? "active" : "inactive"}</span>
        <span className="chip">{item.stage}</span>
        <span className="chip">since {item.since}</span>
      </p>
      {panel === "edit" ? (
        <div>
          <textarea value={draft} onChange={(e) => setDraft(e.target.value)} rows={6} style={{ width: "100%" }} />
          <p>
            <button onClick={saveEdit}>save edit</button>{" "}
            <button onClick={() => setPanel("none")}>cancel</button>
          </p>
        </div>
      ) : (
        <p className="narrative">{renderTagged(item.narrative)}</p>
      )}
      <p className="keys">
        <kbd>k</kbd> keep · <kbd>e</kbd> edit · <kbd>r</kbd> reject · <kbd>s</kbd> skip · <kbd>u</kbd> undo
      </p>
    </div>
  );
}
