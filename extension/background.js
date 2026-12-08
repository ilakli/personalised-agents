/* Background service worker: queues captures in IndexedDB and flushes batches
 * to the local 127.0.0.1 receiver. Never sends data anywhere else. */
importScripts("blocklist.js", "db.js");

const DEFAULT_SERVER_URL = "http://127.0.0.1:18423";
const FLUSH_ALARM = "pa-flush-queue";
const BATCH_SIZE = 50;

const blocklist = globalThis.__PA_BLOCKLIST__;
const db = globalThis.__PA_DB__;

function getConfig() {
  return new Promise((resolve) => {
    chrome.storage.local.get(
      ["serverUrl", "token", "paused", "excludedDomains", "dwellSeconds"],
      (res) => {
        resolve({
          serverUrl: (res.serverUrl || DEFAULT_SERVER_URL).replace(/\/+$/, ""),
          token: (res.token || "").trim(),
          paused: Boolean(res.paused),
          excludedDomains: Array.isArray(res.excludedDomains) ? res.excludedDomains : [],
          dwellSeconds: typeof res.dwellSeconds === "number" ? res.dwellSeconds : 15,
        });
      },
    );
  });
}

function isLocalReceiverUrl(urlStr) {
  try {
    const u = new URL(urlStr);
    return u.protocol === "http:" && (u.hostname === "127.0.0.1" || u.hostname === "localhost");
  } catch {
    return false;
  }
}

async function updateBadge() {
  const cfg = await getConfig();
  if (cfg.paused) {
    chrome.action.setBadgeText({ text: "OFF" });
    chrome.action.setBadgeBackgroundColor({ color: "#6b7280" });
    return;
  }
  const count = await db.countQueued();
  chrome.action.setBadgeText({ text: count > 0 ? String(Math.min(count, 999)) : "" });
  chrome.action.setBadgeBackgroundColor({ color: "#2563eb" });
}

async function checkHealth(cfg) {
  if (!cfg.token || !isLocalReceiverUrl(cfg.serverUrl)) {
    return { connected: false, capturedCount: null, reason: cfg.token ? "non-local URL" : "missing token" };
  }
  try {
    const resp = await fetch(`${cfg.serverUrl}/health`, {
      method: "GET",
      headers: { "X-Capture-Token": cfg.token },
    });
    if (!resp.ok) return { connected: false, capturedCount: null, reason: `HTTP ${resp.status}` };
    const data = await resp.json();
    return { connected: Boolean(data.ok), capturedCount: data.captured_count ?? 0, reason: null };
  } catch {
    return { connected: false, capturedCount: null, reason: "offline" };
  }
}

async function flushQueue() {
  const cfg = await getConfig();
  if (!cfg.token || !isLocalReceiverUrl(cfg.serverUrl)) {
    await updateBadge();
    return { flushed: 0, connected: false };
  }

  let totalFlushed = 0;
  while (true) {
    const batch = await db.listQueued(BATCH_SIZE);
    if (!batch.length) break;
    try {
      const resp = await fetch(`${cfg.serverUrl}/captures/batch`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          "X-Capture-Token": cfg.token,
        },
        body: JSON.stringify({ captures: batch }),
      });
      if (!resp.ok) {
        await updateBadge();
        return { flushed: totalFlushed, connected: false, status: resp.status };
      }
      await db.removeUrls(batch.map((c) => c.url));
      totalFlushed += batch.length;
    } catch {
      await updateBadge();
      return { flushed: totalFlushed, connected: false };
    }
  }
  await updateBadge();
  return { flushed: totalFlushed, connected: true };
}

chrome.runtime.onInstalled.addListener(() => {
  chrome.alarms.create(FLUSH_ALARM, { periodInMinutes: 1 });
  void updateBadge();
});

chrome.runtime.onStartup.addListener(() => {
  chrome.alarms.create(FLUSH_ALARM, { periodInMinutes: 1 });
  void flushQueue();
});

chrome.alarms.onAlarm.addListener((alarm) => {
  if (alarm.name === FLUSH_ALARM) void flushQueue();
});

chrome.runtime.onMessage.addListener((msg, sender, sendResponse) => {
  if (!msg || typeof msg.type !== "string") return false;

  if (msg.type === "PA_CAPTURE") {
    (async () => {
      if (sender.tab && sender.tab.incognito) {
        sendResponse({ queued: false, reason: "incognito" });
        return;
      }
      const cfg = await getConfig();
      const payload = msg.payload;
      if (!payload || !payload.url) {
        sendResponse({ queued: false, reason: "invalid" });
        return;
      }
      if (blocklist.isBlockedUrl(payload.url, { excludedDomains: cfg.excludedDomains })) {
        sendResponse({ queued: false, reason: "blocked" });
        return;
      }
      await db.enqueueCapture(payload);
      const res = await flushQueue();
      sendResponse({ queued: true, flushed: res.flushed });
    })();
    return true;
  }

  if (msg.type === "PA_STATUS") {
    (async () => {
      const cfg = await getConfig();
      const [queuedCount, health] = await Promise.all([db.countQueued(), checkHealth(cfg)]);
      await updateBadge();
      sendResponse({ cfg, queuedCount, health });
    })();
    return true;
  }

  if (msg.type === "PA_FLUSH") {
    (async () => {
      const result = await flushQueue();
      const queuedCount = await db.countQueued();
      sendResponse({ ...result, queuedCount });
    })();
    return true;
  }

  if (msg.type === "PA_EXPORT_JSONL") {
    (async () => {
      const items = await db.listQueued();
      const jsonl = items.map((item) => JSON.stringify(item)).join("\n") + (items.length ? "\n" : "");
      sendResponse({ count: items.length, jsonl });
    })();
    return true;
  }

  if (msg.type === "PA_CLEAR_QUEUE") {
    (async () => {
      const items = await db.listQueued();
      await db.removeUrls(items.map((i) => i.url));
      await updateBadge();
      sendResponse({ cleared: items.length });
    })();
    return true;
  }

  return false;
});
