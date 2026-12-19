import { useEffect, useRef } from "react";
import type { ArenaReveal } from "../server/arena";
import { guardedKey } from "./keys";
import { Markdown } from "./markdown";
import type { useReview } from "./useReview";

interface ArenaItem {
  item_id: string;
  family: string;
  question: string;
  a: string;
  b: string;
}

export function ArenaMode({ review }: { review: ReturnType<typeof useReview> }) {
  const lastId = useRef<string | null>(null);
  const busy = useRef(false);
  const item = review.current as unknown as ArenaItem | undefined;
  const reveal = review.extra.reveal as ArenaReveal | null | undefined;

  const pick = async (verdict: "a" | "b" | "tie") => {
    if (!item || busy.current) return;
    busy.current = true;
    try {
      lastId.current = item.item_id;
      review.verdict(verdict);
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
      if (key === "a" || key === "b") pick(key);
      else if (key === "t") pick("tie");
      else if (key === "u") takeBack();
    });
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  });

  if (!item) {
    if (review.total === 0) {
      return (
        <p className="meta">
          no eval answers yet — run `evaluate` to generate model answers for blind human judging
        </p>
      );
    }
    if (!reveal) {
      return <p className="done">all voted</p>;
    }
    const { primary_arm, opponent_arm, overall, by_family, judge_comparison, matchups, rows } = reveal;
    const hasJudge = judge_comparison.judged_total > 0;
    const activePair = `${primary_arm}:${opponent_arm}`;
    return (
      <div className="card">
        <p className="done">
          Blind Reveal: <strong>{primary_arm}</strong> {overall.win_rate}% vs{" "}
          <strong>{opponent_arm}</strong>
        </p>
        <p className="meta">
          Your votes ({overall.total} questions): {primary_arm} won {overall.wins} · ties{" "}
          {overall.ties} · {opponent_arm} won {overall.losses}
        </p>
        {hasJudge && (
          <p className="meta">
            Legacy Claude judge on these same {judge_comparison.judged_total}: {primary_arm}{" "}
            {judge_comparison.judge_win_rate}% ({judge_comparison.judge_wins}W /{" "}
            {judge_comparison.judge_ties}T / {judge_comparison.judge_losses}L) · You agreed with
            Claude on {judge_comparison.agreement}/{judge_comparison.agreement_total}
          </p>
        )}
        {matchups && matchups.length > 1 && (
          <div className="arena-actions">
            {matchups.map((m) => (
              <button
                key={m.pair}
                disabled={m.pair === activePair}
                onClick={() => {
                  lastId.current = null;
                  void review.reload(`pair=${encodeURIComponent(m.pair)}`);
                }}
              >
                {m.label} ({m.complete ? `${m.win_rate}%` : `${m.decided}/${m.total}`})
              </button>
            ))}
          </div>
        )}

        <table className="arena-table">
          <thead>
            <tr>
              <th>Family</th>
              <th>{primary_arm} W/T/L</th>
              <th>Win rate</th>
            </tr>
          </thead>
          <tbody>
            {Object.entries(by_family).map(([fam, t]) => (
              <tr key={fam}>
                <td>{fam}</td>
                <td>
                  {t.wins} / {t.ties} / {t.losses}
                </td>
                <td>{t.win_rate}%</td>
              </tr>
            ))}
          </tbody>
        </table>

        <details className="arena-details">
          <summary>Question-by-question reveal ({rows.length})</summary>
          <table className="arena-table">
            <thead>
              <tr>
                <th>Question</th>
                <th>A / B</th>
                <th>Your pick</th>
                {hasJudge && <th>Claude judge</th>}
              </tr>
            </thead>
            <tbody>
              {rows.map((r) => (
                <tr key={r.id}>
                  <td>
                    <span className="chip">{r.family}</span> {r.question.slice(0, 90)}
                    {r.question.length > 90 ? "…" : ""}
                  </td>
                  <td>
                    A={r.a_arm}, B={r.b_arm}
                  </td>
                  <td>
                    <strong>{r.human_winner}</strong> ({r.human_pick})
                  </td>
                  {hasJudge && <td>{r.judge_winner ?? "—"}</td>}
                </tr>
              ))}
            </tbody>
          </table>
        </details>

        {lastId.current && (
          <p className="keys">
            <button onClick={takeBack}>Undo last vote</button> (<kbd>u</kbd>)
          </p>
        )}
      </div>
    );
  }

  return (
    <div className="card">
      <p>
        <span className="chip">{item.family}</span>
        <span className="meta">blind comparison — models are shuffled &amp; revealed after all {review.total}</span>
      </p>
      <p>
        <strong>{item.question}</strong>
      </p>
      <div className="pair">
        <div>
          <h3>A</h3>
          <div className="answer">
            <Markdown text={item.a} />
          </div>
        </div>
        <div>
          <h3>B</h3>
          <div className="answer">
            <Markdown text={item.b} />
          </div>
        </div>
      </div>
      <div className="arena-actions">
        <button onClick={() => pick("a")}>Prefer A (a)</button>
        <button onClick={() => pick("tie")}>Tie (t)</button>
        <button onClick={() => pick("b")}>Prefer B (b)</button>
        {lastId.current && <button onClick={takeBack}>Undo (u)</button>}
      </div>
      <p className="keys">
        <kbd>a</kbd> A · <kbd>b</kbd> B · <kbd>t</kbd> tie · <kbd>u</kbd> take back
      </p>
    </div>
  );
}
