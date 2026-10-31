# personalised-agents — Page Reading Design

**Date:** 2026-10-27
**Status:** Draft for review
**Amends:** `2026-08-30-personalised-agents-design.md` (Stage 2 fetch and
summarise).

## Goal

Many corpus pages carry nothing but their tab title. `enrich --confirmed`
reads each page with one generic body-text extractor, which gets nothing from
pages a script builds (videos, book pages, most apps), nothing from pages
that refuse a non-browser client, and — worse — a cookie notice or a bot
check that it then summarises as if it were the page. A video becomes its
title; a book page becomes "Atomic Habits by James Clear | Goodreads".

This design reads every page the same generic way and checks that what it
read is the page the person saw. Nothing in it knows a site.

## Non-goals

- Per-site code or APIs. They may come later as optional extras where an API
  gives what no page does (transcripts); this design does not need them.
- Rendering pages in a browser, and archived copies. They are the next steps
  of the same ladder (§5) and slot in behind the same check.
- New recipients: reading still contacts only kept domains, and Haiku
  (already a recipient) still writes the summaries.

## 1. Read the structured data, not only the body

Sites put structured data into the raw HTML even when JavaScript builds the
body, because search engines and link previews read it: schema.org JSON-LD
and microdata, OpenGraph, and plain meta tags. `enrich/content.py` (pure)
parses one downloaded page into:

- `titles` — what the page calls itself (`<title>`, `og:title`, the item's
  name);
- `kind` — `book`, `video`, `movie`, `tv`, `music`, `podcast`, `product`,
  `recipe`, `software`, `course`, `event`, `article`, `discussion`,
  `profile`, or `page`, mapped from the schema.org type or `og:type`;
- `metadata` — `name`, `creator`, `description`, `genre`, `keywords`,
  `published`, `duration`, `site`. JSON-LD wins over microdata, which wins
  over OpenGraph and meta tags;
- `text` — the readable body (trafilatura), or none when shorter than 200
  characters (a fragment such as "Loading…" is not content);
- `canonical_url` — `<link rel="canonical">`, else `og:url`.

## 2. The check

We cannot know why a site failed, only whether what we got is the page the
person saw. The browser recorded the tab title after the page loaded, so it
is the anchor:

1. A text of 2,000 characters or more is content, whatever its title says
   (sites title pages differently from the tab: locale, suffixes). Walls are
   short.
2. Otherwise at least half the words of the browser's title must appear in
   the page's titles, not counting the site's own name (its host's words:
   "Feed | LinkedIn" must not match the sign-in page because both say
   LinkedIn) — else `different page: <the page's title>`. A consent page
   ("Before you continue to …"), a bot check ("Just a moment…"), a sign-in
   redirect or a soft 404 fails here.
3. A short page that reads like a wall (consent, captcha, "enable
   JavaScript", "sign in to continue", "subscribe to continue reading", …)
   has its text dropped: the text is the wall, not the item. Its structured
   data still counts — a paywalled article keeps its headline, author and
   description, noted `walled: <phrase>`. With nothing left it is
   `blocked: <phrase>`.
4. A page that passes but has neither text nor descriptive metadata
   (description, creator, genre, keywords) is `no content`.

Reading is signed out: no cookies, a clean client. Content that only exists
behind a sign-in (private documents, feeds, messages) is never read; those
pages stay title-only, which is honest — the tab title is all that is known
without the person's session.

Haiku is the last check (§4).

## 3. Page records

`PageRecord` gains, all defaulted so existing corpora load:

| Field | Meaning |
|---|---|
| `kind`, `metadata`, `canonical_url` | from §1 |
| `note` | why a page is title-only (`download failed: …`, `different page: …`, `blocked: …`, `no content: …`, `unusable: …`), or the wall a metadata-only page was behind (`walled: …`) |
| `fetch_version` | `1` for pages read this way; `0` for older records |

`depth` (a property, not stored) is `text`, `metadata` (structured data
alone) or `title`. `status` keeps its meaning: `ok` means there is something
to summarise; `degraded` means title only.

A failed download is now a title-only page with its reason, not a missing
page: the title still says what the person looked at, and a page blocked
today may be read by a later step.

**Re-runs.** A page already read this way (`ok`, current `fetch_version`) is
kept with its summary; new URLs, title-only pages and older records are read
again. An older record whose download now fails (a 404, a rate limit) keeps
its text and summary and its old `fetch_version`, so a later run tries again;
only a page that downloads and fails the check loses them. Each page is written as it is read, so an interrupted run resumes,
and an existing corpus upgrades in place.

**Duplicates.** Pages declaring the same canonical URL (`?t=31s` and
`youtu.be` variants of one video, `utm_` links to one article) merge into
one: visits and dwell add up and the other files are deleted. The page kept
is a readable one, then one already in the corpus — so its id, and its side
of the held-out split, stay put — then the highest-scored. A page whose title
disagrees stays separate, so a site that points every canonical at its home
page does not collapse into one item.

## 4. Summaries

The summary request gains the item's kind and metadata, asks Haiku to lead
with what the item is and who made it, and asks for strict JSON:
`{"usable": bool, "summary": str}`.

- `usable: false` (a notice, a prompt, an error or navigation page, with
  nothing describing the item) makes the page title-only (`unusable: …`). A
  page whose text a paywall or sign-in cut off is still usable when its
  title or metadata says what the item is.
- A page with no valid reply keeps `summary: null`, so the next run asks
  again; `status` already reports "N pages still to summarise".
- Pages that already have a summary are not asked again.

Clustering, intent and synthesis read title + summary and need no change.

## 5. Next steps of the ladder

Each step runs only for pages the previous one left title-only, behind the
same check:

1. **Browser.** Playwright, local, a clean logged-out profile; images,
   media and trackers blocked; consent banners dismissed with DuckDuckGo's
   autoconsent rules. An optional extra.
2. **Archive.** The Wayback Machine for dead or bot-walled pages. Opt-in:
   archive.org becomes a recipient.

## 6. Reporting

After summaries, `enrich --confirmed` prints what reading got: pages by
depth, the kinds of item found, how many were read from metadata behind a
wall, and title-only pages by reason and by domain. That breakdown is the measure for the next step.
