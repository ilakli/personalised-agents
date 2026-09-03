import { useEffect, useState } from "react";
import { guardedKey } from "./keys";
import type { useReview } from "./useReview";

const REASONS = ["hallucinated", "generic", "wrong-tone", "bad-grounding", "other"];

interface Message { role: string; content: string }

export function ExamplesMode({ review }: { review: ReturnType<typeof useReview> }) {
  const [panel, setPanel] = useState<"none" | "edit" | "reject">("none");
  const [draft, setDraft] = useState("");
  const [note, setNote] = useState("");
  const item = review.current as unknown as
    | { example_type: string; messages: Message[]; grounding_count: number; flags: string[] }
    | undefined;

  useEffect(() => {
    // examples mode owns k/e/r/s/u itself (App's shared handler no-ops for
    // this mode) so it can suppress ALL of them while a panel is open —
    // otherwise k/s/u would fire alongside e/r and silently discard an
    // in-progress edit or reject.
    const onKey = guardedKey((key) => {
      if (!item || panel !== "none") return;
      if (key === "k") review.verdict("keep");
      else if (key === "e") {
        setDraft(item.messages[item.messages.length - 1]?.content ?? "");
        setPanel("edit");
      } else if (key === "r") setPanel("reject");
      else if (key === "s") review.skip();
      else if (key === "u") review.undo();
    });
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [item, panel, review]);

  useEffect(() => {
    setPanel("none");
    setNote("");
  }, [review.position]);

  if (!item) {
    return review.total === 0 ? (
      <p className="meta">nothing to review — run synthesize first</p>
    ) : (
      <p className="done">all done — every flagged example is decided</p>
    );
  }

  const saveEdit = () => {
    const messages = item.messages.slice(0, -1).concat([
      { ...item.messages[item.messages.length - 1], content: draft },
    ]);
    review.verdict("edit", { payload: { messages } });
    review.flush();
    setPanel("none");
  };

  return (
    <div className="card">
      <p className="meta">
        {item.example_type} · {item.grounding_count} grounding refs
        {item.flags.length > 0 && <span className="flags"> · flags: {item.flags.join(", ")}</span>}
      </p>
      {item.messages.map((message, index) => (
        <p key={index} className={`bubble ${message.role}`}>{message.content}</p>
      ))}
      {panel === "edit" && (
        <div>
          <textarea value={draft} onChange={(e) => setDraft(e.target.value)} rows={6} style={{ width: "100%" }} />
          <p>
            <button onClick={saveEdit}>save edit</button>{" "}
            <button onClick={() => setPanel("none")}>cancel</button>
          </p>
        </div>
      )}
      {panel === "reject" && (
        <div>
          <p>
            <input
              type="text"
              value={note}
              onChange={(e) => setNote(e.target.value)}
              placeholder="note (optional)"
              style={{ width: "100%" }}
            />
          </p>
          <p className="reasons">
            {REASONS.map((code) => (
              <button
                key={code}
                onClick={() => {
                  const reason = note.trim() ? `${code}: ${note.trim()}` : code;
                  review.verdict("reject", { reason });
                  review.flush();
                  setPanel("none");
                  setNote("");
                }}
              >
                {code}
              </button>
            ))}
            <button onClick={() => { setPanel("none"); setNote(""); }}>cancel</button>
          </p>
        </div>
      )}
      <p className="keys">
        <kbd>k</kbd> keep · <kbd>e</kbd> edit · <kbd>r</kbd> reject · <kbd>s</kbd> skip · <kbd>u</kbd> undo
      </p>
    </div>
  );
}
