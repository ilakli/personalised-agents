/* Content script: tracks visible dwell time and SPA URL changes, then sends
 * cleaned page content to the background service worker. */
(function () {
  "use strict";

  if (chrome.extension && chrome.extension.inIncognitoContext) return;

  const blocklist = globalThis.__PA_BLOCKLIST__;
  const extractor = globalThis.__PA_EXTRACTOR__;
  if (!blocklist || !extractor) return;

  let dwellThresholdSec = 15;
  let currentUrl = blocklist.cleanUrl(window.location.href);
  let visibleSeconds = 0;
  let capturedForCurrentUrl = false;
  let paused = false;
  let excludedDomains = [];

  function loadSettings() {
    chrome.storage.local.get(["dwellSeconds", "paused", "excludedDomains"], (res) => {
      if (typeof res.dwellSeconds === "number" && res.dwellSeconds >= 3) {
        dwellThresholdSec = res.dwellSeconds;
      }
      paused = Boolean(res.paused);
      excludedDomains = Array.isArray(res.excludedDomains) ? res.excludedDomains : [];
    });
  }

  loadSettings();
  chrome.storage.onChanged.addListener((changes, area) => {
    if (area !== "local") return;
    if (changes.dwellSeconds && typeof changes.dwellSeconds.newValue === "number") {
      dwellThresholdSec = Math.max(3, changes.dwellSeconds.newValue);
    }
    if (changes.paused) paused = Boolean(changes.paused.newValue);
    if (changes.excludedDomains) {
      excludedDomains = Array.isArray(changes.excludedDomains.newValue)
        ? changes.excludedDomains.newValue
        : [];
    }
  });

  function sendCapture(force) {
    const clean = blocklist.cleanUrl(window.location.href);
    if (!clean) return false;
    if (!force && paused) return false;
    if (blocklist.isBlockedUrl(clean, { excludedDomains })) return false;

    const payload = extractor.extractPage(document, clean, Math.max(visibleSeconds, 1));
    if (!payload.text && !payload.metadata.description) return false;

    chrome.runtime.sendMessage({ type: "PA_CAPTURE", payload }, () => {
      // Ignore transient errors if service worker is waking up.
      void chrome.runtime.lastError;
    });
    capturedForCurrentUrl = true;
    return true;
  }

  function onLocationMaybeChanged() {
    const next = blocklist.cleanUrl(window.location.href);
    if (next !== currentUrl) {
      currentUrl = next;
      visibleSeconds = 0;
      capturedForCurrentUrl = false;
    }
  }

  // Track SPA navigations (pushState / replaceState / popstate) and 1s visible dwell ticks.
  setInterval(() => {
    onLocationMaybeChanged();
    if (document.visibilityState !== "visible") return;
    if (!currentUrl || paused) return;
    if (blocklist.isBlockedUrl(currentUrl, { excludedDomains })) return;

    visibleSeconds += 1;
    if (!capturedForCurrentUrl && visibleSeconds >= dwellThresholdSec) {
      sendCapture(false);
    }
  }, 1000);

  window.addEventListener("popstate", onLocationMaybeChanged);

  chrome.runtime.onMessage.addListener((msg, _sender, sendResponse) => {
    if (msg && msg.type === "PA_CAPTURE_NOW") {
      const ok = sendCapture(true);
      sendResponse({ ok });
    }
  });
})();
