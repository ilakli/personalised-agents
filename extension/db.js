/* Durable IndexedDB offline queue for captured pages (used by background.js). */
(function (root) {
  "use strict";

  const DB_NAME = "personalised_agents_captures";
  const STORE_NAME = "queue";
  const DB_VERSION = 1;
  const MAX_QUEUE_ITEMS = 5000;

  function openDb() {
    return new Promise((resolve, reject) => {
      const req = indexedDB.open(DB_NAME, DB_VERSION);
      req.onupgradeneeded = () => {
        const db = req.result;
        if (!db.objectStoreNames.contains(STORE_NAME)) {
          db.createObjectStore(STORE_NAME, { keyPath: "url" });
        }
      };
      req.onsuccess = () => resolve(req.result);
      req.onerror = () => reject(req.error);
    });
  }

  async function enqueueCapture(capture) {
    const db = await openDb();
    return new Promise((resolve, reject) => {
      const tx = db.transaction(STORE_NAME, "readwrite");
      const store = tx.objectStore(STORE_NAME);
      const getReq = store.get(capture.url);
      getReq.onsuccess = () => {
        const existing = getReq.result;
        let merged = capture;
        if (existing) {
          const oldLen = (existing.text || "").length;
          const newLen = (capture.text || "").length;
          merged = {
            ...(newLen >= oldLen ? capture : existing),
            text: newLen > oldLen ? capture.text : existing.text,
            dwell_seconds: (existing.dwell_seconds || 0) + (capture.dwell_seconds || 0),
            captured_at: capture.captured_at || existing.captured_at,
          };
        }
        store.put(merged);
        const countReq = store.count();
        countReq.onsuccess = () => {
          if (countReq.result > MAX_QUEUE_ITEMS) {
            const cursorReq = store.openCursor();
            cursorReq.onsuccess = () => {
              if (cursorReq.result) cursorReq.result.delete();
            };
          }
        };
      };
      tx.oncomplete = () => {
        db.close();
        resolve();
      };
      tx.onerror = () => {
        db.close();
        reject(tx.error);
      };
    });
  }

  async function listQueued(limit) {
    const db = await openDb();
    return new Promise((resolve, reject) => {
      const tx = db.transaction(STORE_NAME, "readonly");
      const store = tx.objectStore(STORE_NAME);
      const req = store.getAll(undefined, limit || undefined);
      req.onsuccess = () => {
        db.close();
        resolve(req.result || []);
      };
      req.onerror = () => {
        db.close();
        reject(req.error);
      };
    });
  }

  async function countQueued() {
    const db = await openDb();
    return new Promise((resolve, reject) => {
      const tx = db.transaction(STORE_NAME, "readonly");
      const req = tx.objectStore(STORE_NAME).count();
      req.onsuccess = () => {
        db.close();
        resolve(req.result || 0);
      };
      req.onerror = () => {
        db.close();
        reject(req.error);
      };
    });
  }

  async function removeUrls(urls) {
    if (!urls.length) return;
    const db = await openDb();
    return new Promise((resolve, reject) => {
      const tx = db.transaction(STORE_NAME, "readwrite");
      const store = tx.objectStore(STORE_NAME);
      for (const url of urls) store.delete(url);
      tx.oncomplete = () => {
        db.close();
        resolve();
      };
      tx.onerror = () => {
        db.close();
        reject(tx.error);
      };
    });
  }

  root.__PA_DB__ = { enqueueCapture, listQueued, countQueued, removeUrls };
})(typeof globalThis !== "undefined" ? globalThis : self);
