import { useState } from "react";
import type { useReview } from "./useReview";

export function DomainsMode({ review }: { review: ReturnType<typeof useReview> }) {
  const [threshold, setThreshold] = useState(2);
  const item = review.current as unknown as
    | { domain: string; visit_count: number; url_count: number }
    | undefined;

  const tail = (review.items.slice(review.position) as { item_id: string; visit_count: number }[])
    .filter((i) => i.visit_count <= threshold);

  const vetoTail = () => review.bulkVerdict(tail.map((i) => i.item_id), "veto");

  if (!item) return <p className="done">all done — every domain is decided</p>;
  return (
    <div className="card">
      <h2>{item.domain}</h2>
      <p className="meta">
        {item.visit_count} visits · {item.url_count} urls
      </p>
      <p className="keys">
        <kbd>k</kbd> keep · <kbd>v</kbd> veto · <kbd>s</kbd> skip · <kbd>u</kbd> undo
      </p>
      {tail.length > 0 && (
        <p className="meta">
          <button onClick={vetoTail}>veto the remaining {tail.length} domains</button>
          {" with ≤ "}
          <input
            type="number"
            min={1}
            value={threshold}
            onChange={(e) => setThreshold(Number(e.target.value))}
            style={{ width: "3.5rem" }}
          />
          {" visits"}
        </p>
      )}
    </div>
  );
}
