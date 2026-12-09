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
  payload?: object;
  reason?: string;
}

const FLUSH_AT = 10;
const draftKey = (mode: string) => `curate-draft-${mode}`;

export function useReview(mode: string) {
  const [items, setItems] = useState<QueueItem[]>([]);
  const [decided, setDecided] = useState(0);
  const [total, setTotal] = useState(0);
  const [position, setPosition] = useState(0);
  const [extra, setExtra] = useState<Record<string, unknown>>({});
  const [pendingList, setPendingList] = useState<Recorded[]>([]);
  // pendingRef is the single source of truth for the pending buffer: it is
  // always current, even from inside async callbacks. pendingList mirrors it
  // for rendering. All writes go through setPending, which keeps the ref,
  // the state, and the localStorage draft in sync. Invariant relied on by
  // flush()'s success handler: entries are append-only, AND undo() never
  // pops into the in-flight prefix (guarded by inFlightCount below) — so the
  // posted batch is always exactly the first `batch.length` entries of
  // whatever pendingRef holds by the time the POST resolves. inFlightCount
  // is scoped to the flush() path only: the mount-restore batch is never
  // written into pendingRef in the first place (see postBatch's `gatesUndo`
  // param below), so it has nothing to do with what undo() is allowed to
  // pop.
  const pendingRef = useRef<Recorded[]>([]);
  const flushing = useRef(false);
  const inFlightCount = useRef(0);
  const queryRef = useRef<string>("");

  const setPending = useCallback(
    (next: Recorded[]) => {
      pendingRef.current = next;
      setPendingList(next);
      try {
        if (next.length === 0) localStorage.removeItem(draftKey(mode));
        else localStorage.setItem(draftKey(mode), JSON.stringify(next));
      } catch {}
    },
    [mode],
  );

  // Single post-and-clear implementation, shared by the explicit flush()
  // (posting the live pendingRef buffer) and the mount-time draft restore
  // (posting a one-off batch read from localStorage). Both respect the same
  // `flushing` gate, so an overlapping call is a no-op rather than a second
  // POST. `gatesUndo` is true only for the flush() path: the mount-restore
  // batch never touches pendingRef, so it has nothing undo() needs to be
  // guarded against — setting inFlightCount for it would spuriously block
  // undo() on fresh, unrelated verdicts recorded while the restore is in
  // flight.
  const postBatch = useCallback(
    async (batch: Recorded[], onSuccess: () => void, gatesUndo: boolean) => {
      if (flushing.current || batch.length === 0) return;
      flushing.current = true;
      if (gatesUndo) inFlightCount.current = batch.length;
      try {
        await postJson("/api/decisions", { decisions: batch });
        setDecided((d) => d + batch.length);
        onSuccess();
      } catch {
        // batch survives (in the ref/localStorage draft, or is simply
        // dropped for the one-off restore case below); retried on the next
        // flush
      } finally {
        flushing.current = false;
        if (gatesUndo) inFlightCount.current = 0;
      }
    },
    [],
  );

  const flush = useCallback(() => {
    // Capture the batch being posted (see the invariant note on pendingRef
    // above) — only this prefix is removed on success.
    const batch = pendingRef.current.slice();
    return postBatch(
      batch,
      () => setPending(pendingRef.current.slice(batch.length)),
      true,
    );
  }, [postBatch, setPending]);

  const load = useCallback(
    async (query?: string) => {
      if (query !== undefined) queryRef.current = query;
      const suffix = queryRef.current ? `?${queryRef.current}` : "";
      try {
        const queue = await getJson(`/api/queue/${mode}${suffix}`);
        const { items, decided, total, ...rest } = queue;
        setItems(items);
        setDecided(decided);
        setTotal(total);
        setPosition(0);
        setExtra(rest);
      } catch (err) {
        console.error(`useReview: failed to load queue for mode "${mode}"`, err);
      }
    },
    [mode],
  );

  const retract = useCallback(
    async (itemId: string) => {
      await postJson("/api/decisions", {
        decisions: [{ item_id: itemId, mode, verdict: "undecided", ts: new Date().toISOString() }],
      });
    },
    [mode],
  );

  useEffect(() => {
    let stored: Recorded[] = [];
    try {
      stored = JSON.parse(localStorage.getItem(draftKey(mode)) ?? "[]");
    } catch {}
    if (stored.length) {
      postBatch(
        stored,
        () => {
          try {
            localStorage.removeItem(draftKey(mode));
          } catch {}
        },
        false,
      );
    }
    load();
  }, [mode, postBatch, load]);

  const record = useCallback(
    (verdict: string, opts?: { payload?: object; reason?: string }) => {
      const item = items[position];
      if (!item) return;
      const next = [
        ...pendingRef.current,
        {
          item_id: item.item_id,
          mode,
          verdict,
          ts: new Date().toISOString(),
          ...(opts?.payload ? { payload: opts.payload } : {}),
          ...(opts?.reason ? { reason: opts.reason } : {}),
        },
      ];
      setPending(next);
      setPosition((p) => p + 1);
      if (next.length >= FLUSH_AT) queueMicrotask(flush);
    },
    [items, position, mode, setPending, flush],
  );

  const undo = useCallback(() => {
    if (pendingRef.current.length === 0) return;
    // Everything currently pending is already inside an in-flight POST body:
    // popping the tail here would remove an entry the server is about to
    // persist anyway, and would desync flush()'s batch-length slice on
    // success. No-op instead; the entry can still be undone once it clears.
    if (pendingRef.current.length <= inFlightCount.current) return;
    setPending(pendingRef.current.slice(0, -1));
    setPosition((p) => Math.max(0, p - 1));
  }, [setPending]);

  const skip = useCallback(() => setPosition((p) => p + 1), []);

  const bulkVerdict = useCallback(
    (itemIds: string[], verdict: "keep" | "veto") => {
      if (itemIds.length === 0) return;
      const ids = new Set(itemIds);
      const stamped = itemIds.map((item_id) => ({
        item_id,
        mode,
        verdict,
        ts: new Date().toISOString(),
      }));
      setPending([...pendingRef.current, ...stamped]);

      const removedBeforePosition = items
        .slice(0, position)
        .filter((i) => ids.has(i.item_id)).length;
      const newItems = items.filter((i) => !ids.has(i.item_id));
      setItems(newItems);
      setPosition(
        Math.min(Math.max(position - removedBeforePosition, 0), newItems.length),
      );

      queueMicrotask(flush);
    },
    [items, position, mode, setPending, flush],
  );

  return {
    items,
    decided,
    total,
    position,
    extra,
    pending: pendingList.length,
    current: items[position],
    verdict: (v: string, opts?: { payload?: object; reason?: string }) => record(v, opts),
    bulkVerdict,
    skip,
    undo,
    flush,
    reload: load,
    retract,
  };
}
