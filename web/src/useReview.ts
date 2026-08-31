import { useCallback, useEffect, useRef, useState } from "react";
import { getJson, postJson } from "./api";

export interface QueueItem {
  item_id: string;
  [key: string]: unknown;
}

interface Recorded {
  item_id: string;
  mode: string;
  verdict: string;
  ts: string;
}

const FLUSH_AT = 10;
const draftKey = (mode: string) => `curate-draft-${mode}`;

export function useReview(mode: string) {
  const [items, setItems] = useState<QueueItem[]>([]);
  const [decided, setDecided] = useState(0);
  const [total, setTotal] = useState(0);
  const [position, setPosition] = useState(0);
  const [pendingList, setPendingList] = useState<Recorded[]>([]);
  const flushing = useRef(false);

  const flush = useCallback(async () => {
    if (flushing.current) return;
    setPendingList((pending) => {
      if (pending.length === 0) return pending;
      flushing.current = true;
      postJson("/api/decisions", { decisions: pending })
        .then(() => {
          try {
            localStorage.removeItem(draftKey(mode));
          } catch {}
          setDecided((d) => d + pending.length);
          setPendingList([]);
        })
        .catch(() => {}) // draft survives in localStorage; retried on next flush
        .finally(() => {
          flushing.current = false;
        });
      return pending;
    });
  }, [mode]);

  useEffect(() => {
    let stored: Recorded[] = [];
    try {
      stored = JSON.parse(localStorage.getItem(draftKey(mode)) ?? "[]");
    } catch {}
    if (stored.length) {
      postJson("/api/decisions", { decisions: stored })
        .then(() => {
          try {
            localStorage.removeItem(draftKey(mode));
          } catch {}
        })
        .catch(() => {});
    }
    getJson(`/api/queue/${mode}`).then((queue) => {
      setItems(queue.items);
      setDecided(queue.decided);
      setTotal(queue.total);
      setPosition(0);
    });
  }, [mode]);

  const record = useCallback(
    (verdict: string) => {
      setPendingList((pending) => {
        const item = items[position];
        if (!item) return pending;
        const next = [
          ...pending,
          { item_id: item.item_id, mode, verdict, ts: new Date().toISOString() },
        ];
        try {
          localStorage.setItem(draftKey(mode), JSON.stringify(next));
        } catch {}
        if (next.length >= FLUSH_AT) queueMicrotask(flush);
        return next;
      });
      setPosition((p) => p + 1);
    },
    [items, position, mode, flush],
  );

  const undo = useCallback(() => {
    setPendingList((pending) => {
      if (pending.length === 0) return pending;
      const next = pending.slice(0, -1);
      try {
        localStorage.setItem(draftKey(mode), JSON.stringify(next));
      } catch {}
      setPosition((p) => Math.max(0, p - 1));
      return next;
    });
  }, [mode]);

  const skip = useCallback(() => setPosition((p) => p + 1), []);

  const bulkVerdict = useCallback(
    (itemIds: string[], verdict: "keep" | "veto") => {
      if (itemIds.length === 0) return;
      const ids = new Set(itemIds);
      const stamped = itemIds.map((item_id) => ({
        item_id, mode, verdict, ts: new Date().toISOString(),
      }));
      setPendingList((pending) => {
        const next = [...pending, ...stamped];
        try {
          localStorage.setItem(draftKey(mode), JSON.stringify(next));
        } catch {}
        return next;
      });
      setItems((existing) => existing.filter((i) => !ids.has(i.item_id)));
      queueMicrotask(flush);
    },
    [mode, flush],
  );

  return {
    items,
    decided,
    total,
    position,
    pending: pendingList.length,
    current: items[position],
    verdict: (v: "keep" | "veto") => record(v),
    bulkVerdict,
    skip,
    undo,
    flush,
  };
}
