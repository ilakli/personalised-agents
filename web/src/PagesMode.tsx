import type { useReview } from "./useReview";

export function PagesMode({ review }: { review: ReturnType<typeof useReview> }) {
  const item = review.current as unknown as
    | { title: string; url: string; domain: string; summary: string | null }
    | undefined;
  if (!item) {
    return review.total === 0 ? (
      <p className="meta">nothing to review — run enrich --confirmed first, or keep some domains</p>
    ) : (
      <p className="done">all done — every page is decided</p>
    );
  }
  return (
    <div className="card">
      <h2>{item.title || item.url}</h2>
      <p className="meta">
        {item.url} · {item.domain}
      </p>
      {item.summary && <p className="summary">{item.summary}</p>}
      <p className="keys">
        <kbd>k</kbd> keep · <kbd>v</kbd> veto · <kbd>s</kbd> skip · <kbd>u</kbd> undo
      </p>
    </div>
  );
}
