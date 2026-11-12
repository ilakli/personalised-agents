import { useEffect, useRef, useState } from "react";
import { guardedKey } from "./keys";
import { Markdown } from "./markdown";
import type { useReview } from "./useReview";

interface Pair { item_id: string; question: string; a: string; b: string }

export function TasteMode({ review }: { review: ReturnType<typeof useReview> }) {
  const [panel, setPanel] = useState<"none" | "neither">("none");
  const [base, setBase] = useState<"a" | "b" | null>(null);
  const [draft, setDraft] = useState("");
  const lastId = useRef<string | null>(null);
  const busy = useRef(false);
  const item = review.current as unknown as Pair | undefined;

  const closePanel = () => {
    setPanel("none");
    setBase(null);
    setDraft("");
  };

  const pick = async (verdict: string, payload?: object) => {
    if (!item || busy.current) return;
    busy.current = true;
    try {
      lastId.current = item.item_id;
      review.verdict(verdict, payload ? { payload } : undefined);
      await review.flush();
      await review.reload();
    } finally {
      busy.current = false;
    }
  };

  const takeBack = async () => {
    if (!lastId.current || busy.current) return;
    busy.current = true;
    try {
      const id = lastId.current;
      lastId.current = null;
      await review.retract(id);
      await review.reload();
    } finally {
      busy.current = false;
    }
  };

  useEffect(() => {
    const onKey = guardedKey((key) => {
      if (panel !== "none") return;
      if (key === "a" || key === "b") pick(key);
      else if (key === "n" && item) setPanel("neither");
      else if (key === "u") takeBack();
    });
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  });

  useEffect(() => closePanel(), [review.position, item?.item_id]);

  if (!item) {
    return review.total === 0 ? (
      <p className="meta">no pairs yet — run `taste --build` from the pipeline tab</p>
    ) : (
      <p className="done">all picked — draft your style profile from the pipeline tab</p>
    );
  }

  return (
    <div className="card">
      <p><strong>{item.question}</strong></p>
      <div className="pair">
        <div>
          <h3>A</h3>
          <div className="answer"><Markdown text={item.a} /></div>
        </div>
        <div>
          <h3>B</h3>
          <div className="answer"><Markdown text={item.b} /></div>
        </div>
      </div>
      {panel === "neither" && (
        <div>
          <p>
            <button onClick={() => { setBase("a"); setDraft(item.a); }}>edit A</button>{" "}
            <button onClick={() => { setBase("b"); setDraft(item.b); }}>edit B</button>
          </p>
          {base && (
            <textarea value={draft} onChange={(e) => setDraft(e.target.value)} rows={8} style={{ width: "100%" }} />
          )}
          <p>
            {base && (
              <button
                disabled={!draft.trim()}
                onClick={() => pick("neither", { base, text: draft })}
              >
                save
              </button>
            )}{" "}
            <button onClick={closePanel}>cancel</button>
          </p>
        </div>
      )}
      <p className="keys">
        <kbd>a</kbd> A · <kbd>b</kbd> B · <kbd>n</kbd> neither · <kbd>u</kbd> take back
      </p>
    </div>
  );
}
