/* Live-DOM readable text and structured metadata extractor.
 * Mirrors enrich/content.py's kind/metadata schema while reading the rendered DOM. */
(function (root) {
  "use strict";

  const MAX_TEXT_CHARS = 30000;
  const MIN_MAIN_CHARS = 300;
  const DESCRIPTION_LIMIT = 1000;
  const LIST_LIMIT = 10;

  const KINDS = {
    book: "book", "books.book": "book",
    videoobject: "video", "video.other": "video",
    movie: "movie", "video.movie": "movie",
    tvseries: "tv", tvepisode: "tv", "video.episode": "tv", "video.tv_show": "tv",
    musicrecording: "music", musicalbum: "music", musicplaylist: "music",
    "music.song": "music", "music.album": "music", "music.playlist": "music",
    podcastepisode: "podcast", podcastseries: "podcast",
    product: "product", recipe: "recipe",
    softwaresourcecode: "software", softwareapplication: "software",
    course: "course", event: "event",
    article: "article", newsarticle: "article", blogposting: "article",
    techarticle: "article", scholarlyarticle: "article", report: "article",
    qapage: "discussion", question: "discussion", discussionforumposting: "discussion",
    profilepage: "profile", person: "profile", profile: "profile",
  };

  const CHROME_TYPES = new Set([
    "website", "webpage", "breadcrumblist", "organization", "searchaction",
    "imageobject", "sitenavigationelement", "wpheader", "wpfooter", "listitem",
  ]);

  const STRIP_SELECTOR = [
    "script", "style", "noscript", "template", "svg", "canvas", "iframe",
    "nav", "footer", "aside", "header[role='banner']", "[role='navigation']",
    "[role='banner']", "[role='contentinfo']", "[aria-hidden='true']", "[hidden]",
  ].join(",");

  function typeKey(typeName) {
    return String(typeName || "").split("/").pop().split(":").pop().toLowerCase();
  }

  function asList(val) {
    if (val === null || val === undefined) return [];
    return Array.isArray(val) ? val : [val];
  }

  function cleanText(val) {
    if (Array.isArray(val)) val = val[0];
    if (val && typeof val === "object") val = val.name;
    if (typeof val !== "string" && typeof val !== "number") return null;
    const s = String(val).replace(/\s+/g, " ").trim();
    return s || null;
  }

  function uniqueList(values) {
    const out = [];
    for (const v of values) {
      const t = cleanText(v);
      if (t && !out.includes(t)) out.push(t);
      if (out.length >= LIST_LIMIT) break;
    }
    return out;
  }

  function splitList(val) {
    const parts = [];
    for (const item of asList(val)) {
      if (typeof item === "string") {
        parts.push(...item.split(","));
      } else if (item) {
        parts.push(item);
      }
    }
    return uniqueList(parts);
  }

  function findMainJsonLd(doc) {
    const items = [];
    function walk(node) {
      if (Array.isArray(node)) {
        for (const c of node) walk(c);
      } else if (node && typeof node === "object") {
        if (node["@graph"]) walk(node["@graph"]);
        else items.push(node);
      }
    }
    const scripts = doc.querySelectorAll('script[type="application/ld+json"]');
    for (const s of scripts) {
      try {
        walk(JSON.parse(s.textContent || ""));
      } catch {
        // Ignore broken JSON-LD
      }
    }
    for (const item of items) {
      const entity = item.mainEntity && typeof item.mainEntity === "object" ? item.mainEntity : item;
      const types = asList(entity["@type"]).filter((t) => typeof t === "string").map(typeKey);
      if (types.length && !types.some((t) => CHROME_TYPES.has(t))) {
        return { entity, types };
      }
    }
    return { entity: null, types: [] };
  }

  function extractMetadata(doc) {
    const meta = {};
    for (const el of doc.querySelectorAll("meta[content]")) {
      const key = (el.getAttribute("property") || el.getAttribute("name") || "").trim().toLowerCase();
      const val = el.getAttribute("content");
      if (key && val) {
        if (!meta[key]) meta[key] = [];
        meta[key].push(val);
      }
    }

    const { entity, types: ldTypes } = findMainJsonLd(doc);
    const metadata = {};

    function fill(source) {
      for (const [k, v] of Object.entries(source)) {
        if (!v || (Array.isArray(v) && v.length === 0)) continue;
        if (!(k in metadata)) metadata[k] = v;
      }
    }

    if (entity) {
      const roles = ["author", "creator", "director", "byArtist", "composer"];
      const people = roles.map((r) => entity[r]).find(Boolean) || [];
      fill({
        name: cleanText(entity.name || entity.headline),
        creator: uniqueList(asList(people).map((p) => (p && typeof p === "object" ? p.name : p))),
        description: cleanText(entity.description),
        genre: splitList(entity.genre),
        keywords: splitList(entity.keywords),
        published: cleanText(entity.datePublished || entity.uploadDate),
        duration: cleanText(entity.duration),
      });
    }

    const authors = []
      .concat(meta.author || [], meta["article:author"] || [], meta["book:author"] || [])
      .filter((a) => !String(a).startsWith("http"));
    const tags = [].concat(meta["video:tag"] || [], meta["article:tag"] || [], meta["book:tag"] || []);
    const first = (...keys) => {
      for (const k of keys) {
        if (meta[k] && meta[k][0]) return meta[k][0];
      }
      return null;
    };

    fill({
      name: cleanText(first("og:title", "twitter:title")),
      creator: uniqueList(authors),
      description: cleanText(first("og:description", "description", "twitter:description")),
      keywords: tags.length ? uniqueList(tags) : splitList(meta.keywords),
      published: cleanText(first("article:published_time")),
      site: cleanText(first("og:site_name")),
    });

    if (metadata.description) {
      metadata.description = metadata.description.slice(0, DESCRIPTION_LIMIT);
    }

    const allTypes = ldTypes.concat((meta["og:type"] || []).map(typeKey));
    const kind = allTypes.map((t) => KINDS[t]).find(Boolean) || "page";

    const canonicalEl = doc.querySelector('link[rel~="canonical"][href]');
    const canonicalHref = (canonicalEl && canonicalEl.getAttribute("href")) || first("og:url") || null;

    return { kind, metadata, canonicalHref };
  }

  function normalizeExtractedText(raw) {
    const lines = String(raw || "")
      .replace(/\r\n/g, "\n")
      .split("\n")
      .map((line) => line.replace(/[ \t]+/g, " ").trim())
      .filter(Boolean);
    const deduped = [];
    for (const line of lines) {
      if (deduped.length === 0 || deduped[deduped.length - 1] !== line) {
        deduped.push(line);
      }
    }
    return deduped.join("\n").slice(0, MAX_TEXT_CHARS).trim();
  }

  function textFromNode(node) {
    if (!node) return "";
    const clone = node.cloneNode(true);
    for (const el of clone.querySelectorAll(STRIP_SELECTOR)) {
      el.remove();
    }
    // Prefer innerText when available (respects CSS visibility and line breaks), fallback to textContent (jsdom).
    const raw = typeof clone.innerText === "string" && clone.innerText.trim()
      ? clone.innerText
      : (clone.textContent || "");
    return normalizeExtractedText(raw);
  }

  function extractReadableText(doc) {
    const candidates = [
      doc.querySelector("article"),
      doc.querySelector("main"),
      doc.querySelector('[role="main"]'),
    ].filter(Boolean);

    let best = "";
    for (const node of candidates) {
      const t = textFromNode(node);
      if (t.length > best.length) best = t;
    }
    if (best.length >= MIN_MAIN_CHARS) return best;

    const bodyText = textFromNode(doc.body);
    return bodyText.length > best.length ? bodyText : best;
  }

  function resolveCanonical(href, baseUrl) {
    if (!href) return null;
    try {
      const u = new URL(href, baseUrl);
      if (u.protocol !== "http:" && u.protocol !== "https:") return null;
      u.hash = "";
      return u.toString();
    } catch {
      return null;
    }
  }

  function extractPage(doc, pageUrl, dwellSeconds) {
    const url = String(pageUrl || (doc.location && doc.location.href) || "");
    const { kind, metadata, canonicalHref } = extractMetadata(doc);
    const text = extractReadableText(doc);
    const title = cleanText(doc.title) || metadata.name || "";
    return {
      url,
      title,
      text: text || null,
      kind,
      metadata,
      canonical_url: resolveCanonical(canonicalHref, url),
      captured_at: new Date().toISOString(),
      dwell_seconds: Math.max(0, Math.round(dwellSeconds || 0)),
      source: "extension",
    };
  }

  const api = { extractPage, extractMetadata, extractReadableText, normalizeExtractedText };
  root.__PA_EXTRACTOR__ = api;
  if (typeof module !== "undefined" && module.exports) {
    module.exports = api;
  }
})(typeof globalThis !== "undefined" ? globalThis : self);
