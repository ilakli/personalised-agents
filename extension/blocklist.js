/* Privacy blocklist mirroring personalised_agents/enrich/filtering.py.
 * Runs in both the content script and background worker before anything is queued. */
(function (root) {
  "use strict";

  const DEFAULT_HOST_KEYWORDS = [
    "bank", "pay", "finance", "invest", "insur",
    "health", "medic", "pharma", "clinic", "patient",
    "mail", "login", "signin", "auth", "account", "secure",
    "porn", "xxx", "adult", "dating",
  ];

  const DEFAULT_PATH_KEYWORDS = [
    "login", "signin", "signup", "logout", "password", "reset",
    "oauth", "auth/", "account", "checkout", "billing",
  ];

  const SECRET_QUERY_PARAMS = [
    "token", "access_token", "id_token", "refresh_token", "session",
    "sessionid", "session_id", "key", "apikey", "api_key",
    "password", "auth", "code", "secret", "signature", "sig",
  ];

  const LOCAL_HOSTS = new Set(["localhost", "127.0.0.1", "0.0.0.0", "::1", "[::1]"]);

  function cleanUrl(rawUrl) {
    try {
      const u = new URL(rawUrl);
      if (u.protocol !== "http:" && u.protocol !== "https:") return null;
      if (!u.hostname) return null;
      u.hash = "";
      return u.toString();
    } catch {
      return null;
    }
  }

  function domainOf(rawUrl) {
    try {
      return new URL(rawUrl).hostname.toLowerCase();
    } catch {
      return "";
    }
  }

  function isBlockedUrl(rawUrl, options) {
    const opts = options || {};
    const excludedDomains = (opts.excludedDomains || []).map((d) => d.toLowerCase().trim()).filter(Boolean);
    const extraKeywords = (opts.extraKeywords || []).map((k) => k.toLowerCase().trim()).filter(Boolean);

    let u;
    try {
      u = new URL(rawUrl);
    } catch {
      return true;
    }
    if (u.username || u.password) return true;
    if (u.protocol !== "http:" && u.protocol !== "https:") return true;

    const host = (u.hostname || "").toLowerCase();
    if (!host || LOCAL_HOSTS.has(host)) return true;

    for (const excl of excludedDomains) {
      if (host === excl || host.endsWith("." + excl)) return true;
    }

    const hostKeywords = DEFAULT_HOST_KEYWORDS.concat(extraKeywords);
    if (hostKeywords.some((kw) => host.includes(kw))) return true;

    const path = (u.pathname || "").toLowerCase();
    const pathKeywords = DEFAULT_PATH_KEYWORDS.concat(extraKeywords);
    if (pathKeywords.some((kw) => path.includes(kw))) return true;

    const paramNames = new Set();
    for (const [k] of u.searchParams.entries()) {
      paramNames.add(k.toLowerCase());
    }
    if (u.hash && u.hash.length > 1) {
      const frag = new URLSearchParams(u.hash.slice(1));
      for (const [k] of frag.entries()) {
        paramNames.add(k.toLowerCase());
      }
    }
    for (const name of paramNames) {
      if (SECRET_QUERY_PARAMS.some((secret) => name.includes(secret))) return true;
    }
    return false;
  }

  const api = {
    DEFAULT_HOST_KEYWORDS,
    DEFAULT_PATH_KEYWORDS,
    SECRET_QUERY_PARAMS,
    cleanUrl,
    domainOf,
    isBlockedUrl,
  };

  root.__PA_BLOCKLIST__ = api;
  if (typeof module !== "undefined" && module.exports) {
    module.exports = api;
  }
})(typeof globalThis !== "undefined" ? globalThis : self);
