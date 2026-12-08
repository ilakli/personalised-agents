(function () {
  "use strict";

  const blocklist = globalThis.__PA_BLOCKLIST__;
  const $ = (id) => document.getElementById(id);

  let state = { cfg: {}, activeDomain: "" };

  function setFeedback(text) {
    $("feedback").textContent = text;
  }

  function render(status) {
    state.cfg = status.cfg;
    const pill = $("status-pill");
    if (status.cfg.paused) {
      pill.textContent = "Paused";
      pill.className = "pill paused";
    } else if (status.health.connected) {
      pill.textContent = "Connected";
      pill.className = "pill ok";
    } else {
      pill.textContent = status.health.reason === "missing token" ? "Set token" : "Offline (queued)";
      pill.className = "pill offline";
      if (status.health.reason === "missing token") {
        $("settings-box").open = true;
      }
    }

    $("queued-count").textContent = String(status.queuedCount);
    $("saved-count").textContent = status.health.capturedCount !== null ? String(status.health.capturedCount) : "—";
    $("toggle-pause").textContent = status.cfg.paused ? "Resume" : "Pause";

    $("server-url").value = status.cfg.serverUrl || "http://127.0.0.1:18423";
    $("token").value = status.cfg.token || "";
    $("dwell-seconds").value = String(status.cfg.dwellSeconds || 15);
    $("excluded-domains").value = (status.cfg.excludedDomains || []).join("\n");

    updateExcludeButton();
  }

  function updateExcludeButton() {
    const btn = $("exclude-domain");
    if (!state.activeDomain) {
      btn.textContent = "Exclude this site";
      btn.disabled = true;
      return;
    }
    const excluded = (state.cfg.excludedDomains || []).includes(state.activeDomain);
    btn.disabled = false;
    btn.textContent = excluded ? `Allow ${state.activeDomain}` : `Exclude ${state.activeDomain}`;
  }

  function refresh() {
    chrome.runtime.sendMessage({ type: "PA_STATUS" }, (status) => {
      if (status) render(status);
    });
  }

  chrome.tabs.query({ active: true, currentWindow: true }, (tabs) => {
    const tab = tabs && tabs[0];
    if (tab && tab.url) {
      state.activeDomain = blocklist.domainOf(tab.url);
    }
    refresh();
  });

  $("capture-now").addEventListener("click", () => {
    chrome.tabs.query({ active: true, currentWindow: true }, (tabs) => {
      const tab = tabs && tabs[0];
      if (!tab || !tab.id) return;
      chrome.tabs.sendMessage(tab.id, { type: "PA_CAPTURE_NOW" }, (resp) => {
        if (chrome.runtime.lastError || !resp || !resp.ok) {
          setFeedback("Page skipped (blocked, internal, or no readable text).");
        } else {
          setFeedback("Captured and queued.");
          setTimeout(refresh, 300);
        }
      });
    });
  });

  $("toggle-pause").addEventListener("click", () => {
    const next = !state.cfg.paused;
    chrome.storage.local.set({ paused: next }, () => {
      setFeedback(next ? "Auto-capture paused." : "Auto-capture resumed.");
      refresh();
    });
  });

  $("exclude-domain").addEventListener("click", () => {
    if (!state.activeDomain) return;
    const current = new Set(state.cfg.excludedDomains || []);
    if (current.has(state.activeDomain)) {
      current.delete(state.activeDomain);
      setFeedback(`Removed ${state.activeDomain} from exclusions.`);
    } else {
      current.add(state.activeDomain);
      setFeedback(`Excluded ${state.activeDomain}.`);
    }
    chrome.storage.local.set({ excludedDomains: Array.from(current).sort() }, refresh);
  });

  $("flush-now").addEventListener("click", () => {
    setFeedback("Flushing queue…");
    chrome.runtime.sendMessage({ type: "PA_FLUSH" }, (res) => {
      if (!res) return;
      setFeedback(
        res.connected
          ? `Flushed ${res.flushed} page(s) to laptop.`
          : "Receiver offline — captures stay safe in queue.",
      );
      refresh();
    });
  });

  $("export-jsonl").addEventListener("click", () => {
    chrome.runtime.sendMessage({ type: "PA_EXPORT_JSONL" }, (res) => {
      if (!res || !res.count) {
        setFeedback("Queue is empty — nothing to export.");
        return;
      }
      const blob = new Blob([res.jsonl], { type: "application/x-ndjson" });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `pa-captures-${new Date().toISOString().slice(0, 10)}.jsonl`;
      a.click();
      URL.revokeObjectURL(url);
      setFeedback(`Exported ${res.count} queued page(s). Import with capture --import-jsonl.`);
    });
  });

  $("save-settings").addEventListener("click", () => {
    const serverUrl = $("server-url").value.trim() || "http://127.0.0.1:18423";
    const token = $("token").value.trim();
    const dwellSeconds = Math.max(3, Number($("dwell-seconds").value) || 15);
    const excludedDomains = $("excluded-domains")
      .value.split("\n")
      .map((s) => s.trim().toLowerCase())
      .filter(Boolean);
    chrome.storage.local.set({ serverUrl, token, dwellSeconds, excludedDomains }, () => {
      setFeedback("Settings saved.");
      refresh();
    });
  });
})();
