import { useEffect, useState } from "react";
import { guardedKey } from "./keys";
import type { useReview } from "./useReview";

interface Profile {
  item_id: string;
  text: string;
  axes: Record<string, string>;
}

export function StyleMode({
  review,
}: {
  review: ReturnType<typeof useReview>;
}) {
  const [editing, setEditing] = useState(false);
  const [draft, setDraft] = useState("");
  const item = review.current as unknown as Profile | undefined;

  useEffect(() => {
    const onKey = guardedKey((key) => {
      if (!item || editing) return;
      if (key === "k") {
        review.verdict("keep");
        review.flush();
      } else if (key === "e") {
        setDraft(item.text);
        setEditing(true);
      }
    });
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [item, editing, review]);

  useEffect(() => setEditing(false), [review.position]);

  if (!item) {
    return review.total === 0 ? (
      <p className="meta">
        no profile yet — finish your picks, then draft it from the pipeline tab
      </p>
    ) : (
      <p className="done">reviewed</p>
    );
  }

  return (
    <div className="card">
      <p className="answer">{item.text}</p>
      <p className="meta">
        {Object.entries(item.axes ?? {})
          .map(([axis, side]) => `${axis}: ${side}`)
          .join(" · ")}
      </p>
      {editing && (
        <div>
          <textarea
            value={draft}
            onChange={(e) => setDraft(e.target.value)}
            rows={8}
            style={{ width: "100%" }}
          />
          <p>
            <button
              disabled={!draft.trim()}
              onClick={() => {
                review.verdict("edit", { payload: { text: draft } });
                review.flush();
                setEditing(false);
              }}
            >
              save edit
            </button>{" "}
            <button onClick={() => setEditing(false)}>cancel</button>
          </p>
        </div>
      )}
      <p className="keys">
        <kbd>k</kbd> keep · <kbd>e</kbd> edit
      </p>
    </div>
  );
}
