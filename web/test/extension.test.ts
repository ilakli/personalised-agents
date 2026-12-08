// @vitest-environment jsdom
import { createRequire } from "node:module";
import { describe, expect, it } from "vitest";

const require = createRequire(import.meta.url);
const blocklist = require("../../extension/blocklist.js") as {
  isBlockedUrl: (url: string, opts?: { excludedDomains?: string[]; extraKeywords?: string[] }) => boolean;
};
const extractor = require("../../extension/extractor.js") as {
  extractPage: (
    doc: Document,
    pageUrl: string,
    dwellSeconds: number,
  ) => {
    url: string;
    title: string;
    text: string | null;
    kind: string;
    metadata: Record<string, unknown>;
    canonical_url: string | null;
    dwell_seconds: number;
    source: string;
  };
};

describe("extension blocklist", () => {
  it("blocks sensitive host keywords, path keywords, secret params, and localhost", () => {
    expect(blocklist.isBlockedUrl("https://mybank.example.com/overview")).toBe(true);
    expect(blocklist.isBlockedUrl("https://docs.example.com/oauth/callback")).toBe(true);
    expect(blocklist.isBlockedUrl("https://docs.example.com/doc?access_token=abc")).toBe(true);
    expect(blocklist.isBlockedUrl("https://docs.example.com/doc#id_token=xyz")).toBe(true);
    expect(blocklist.isBlockedUrl("http://127.0.0.1:18423/health")).toBe(true);
    expect(blocklist.isBlockedUrl("http://localhost:3000/app")).toBe(true);
    expect(blocklist.isBlockedUrl("chrome://extensions")).toBe(true);
  });

  it("allows normal content URLs and respects user excludedDomains", () => {
    expect(blocklist.isBlockedUrl("https://docs.example.com/guide")).toBe(false);
    expect(
      blocklist.isBlockedUrl("https://sub.docs.example.com/guide", {
        excludedDomains: ["docs.example.com"],
      }),
    ).toBe(true);
  });
});

describe("extension DOM extractor", () => {
  it("extracts article text, strips nav/script/footer, and reads JSON-LD + OpenGraph metadata", () => {
    document.head.innerHTML = `
      <title>How Caching Works | Docs</title>
      <link rel="canonical" href="/guide/caching" />
      <meta property="og:site_name" content="Example Docs" />
      <meta property="og:description" content="Fallback description." />
      <script type="application/ld+json">
        {
          "@context": "https://schema.org",
          "@type": "TechArticle",
          "headline": "How Caching Works",
          "author": {"@type": "Person", "name": "Ada Lovelace"},
          "description": "A clear walkthrough of HTTP cache semantics."
        }
      </script>
    `;
    document.body.innerHTML = `
      <nav>Home Pricing Docs</nav>
      <article>
        <h1>How Caching Works</h1>
        <p>${"HTTP caching relies on Cache-Control headers and validators. ".repeat(10)}</p>
        <script>console.log("ignore me");</script>
        <div hidden>Hidden secret element</div>
      </article>
      <footer>Copyright 2026</footer>
    `;

    const result = extractor.extractPage(document, "https://docs.example.com/guide/caching#sec1", 22);
    expect(result.kind).toBe("article");
    expect(result.title).toBe("How Caching Works | Docs");
    expect(result.canonical_url).toBe("https://docs.example.com/guide/caching");
    expect(result.metadata.creator).toEqual(["Ada Lovelace"]);
    expect(result.metadata.description).toBe("A clear walkthrough of HTTP cache semantics.");
    expect(result.metadata.site).toBe("Example Docs");
    expect(result.text).toContain("HTTP caching relies on Cache-Control");
    expect(result.text).not.toContain("Home Pricing Docs");
    expect(result.text).not.toContain("ignore me");
    expect(result.text).not.toContain("Hidden secret element");
    expect(result.text).not.toContain("Copyright 2026");
    expect(result.dwell_seconds).toBe(22);
    expect(result.source).toBe("extension");
  });

  it("falls back to body text for SPAs without semantic article/main elements", () => {
    document.head.innerHTML = `<title>Project Notes</title>`;
    document.body.innerHTML = `
      <div id="app">
        <div class="editor">${"Designing a personal fine-tuning pipeline for local experiments. ".repeat(10)}</div>
      </div>
    `;
    const result = extractor.extractPage(document, "https://docs.example.com/doc/123", 15);
    expect(result.text).toContain("Designing a personal fine-tuning pipeline");
  });
});
