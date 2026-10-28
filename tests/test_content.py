from personalised_agents.enrich.content import check_page, parse_page, titles_agree

URL = "https://docs.example.com/book/show/42-composting?ref=nav"

BOOK = """<html><head>
<title>Composting Basics by Ada Gardener | Shelfwise</title>
<meta property="og:title" content="Composting Basics">
<meta property="og:type" content="books.book">
<meta property="og:description" content="A short guide to turning scraps into soil.">
<link rel="canonical" href="/book/show/42">
<script type="application/ld+json">
{"@context": "https://schema.org", "@graph": [
  {"@type": "WebSite", "name": "Shelfwise"},
  {"@type": "Book", "name": "Composting Basics",
   "author": [{"@type": "Person", "name": "Ada Gardener"}],
   "description": "How to compost at home:
 bins, heaps &amp; worms.",
   "genre": ["Gardening", "Nonfiction"], "datePublished": "2019"}
]}
</script>
</head><body><div id="app"></div></body></html>"""

VIDEO = """<html><head>
<title>Worm Bins in Ten Minutes - Tube</title>
<meta property="og:type" content="video.other">
<meta property="og:title" content="Worm Bins in Ten Minutes">
<meta property="og:description" content="Building a worm bin from two crates.">
<meta property="og:url" content="https://docs.example.com/watch?v=abc">
<meta property="video:tag" content="compost">
<meta property="video:tag" content="worms">
</head><body>
<div itemscope itemtype="http://schema.org/VideoObject">
  <meta itemprop="name" content="Worm Bins in Ten Minutes">
  <span itemprop="author" itemscope itemtype="http://schema.org/Person">
    <span><link itemprop="url" href="https://docs.example.com/@garden"></span>
    <link itemprop="name" content="Garden Channel">
  </span>
  <meta itemprop="genre" content="Howto &amp; Style">
  <meta itemprop="duration" content="PT10M2S">
</div>
</body></html>"""

PARAGRAPH = (
    "Compost needs a balance of green and brown material. Greens such as kitchen "
    "scraps and grass clippings bring nitrogen; browns such as dry leaves and card "
    "bring carbon. Turn the heap every week or two so air reaches the middle. "
)


def article(title="Why Compost Heats Up", paragraphs=3):
    body = "".join(f"<p>Step {i}. {PARAGRAPH}</p>" for i in range(paragraphs))  # repeats are dropped
    return (
        f"<html><head><title>{title}</title>"
        '<meta property="og:type" content="article"></head>'
        f"<body><article><h1>{title}</h1>{body}</article></body></html>"
    )


def test_a_book_page_built_by_script_yields_its_structured_data():
    content = parse_page(BOOK, URL)
    assert content.kind == "book"
    assert content.text is None
    assert content.metadata["name"] == "Composting Basics"
    assert content.metadata["creator"] == ["Ada Gardener"]
    assert content.metadata["description"] == "How to compost at home: bins, heaps & worms."
    assert content.metadata["genre"] == ["Gardening", "Nonfiction"]
    assert content.metadata["published"] == "2019"
    assert content.canonical_url == "https://docs.example.com/book/show/42"
    assert "Composting Basics by Ada Gardener | Shelfwise" in content.titles
    assert content.readable


def test_microdata_and_opengraph_fill_in_a_video():
    content = parse_page(VIDEO, "https://docs.example.com/watch?v=abc&t=31s")
    assert content.kind == "video"
    assert content.metadata["name"] == "Worm Bins in Ten Minutes"
    assert content.metadata["creator"] == ["Garden Channel"]
    assert content.metadata["genre"] == ["Howto & Style"]
    assert content.metadata["duration"] == "PT10M2S"
    assert content.metadata["description"] == "Building a worm bin from two crates."
    assert content.metadata["keywords"] == ["compost", "worms"]
    assert content.canonical_url == "https://docs.example.com/watch?v=abc"


def test_an_article_keeps_its_readable_text():
    content = parse_page(article(), "https://docs.example.com/heat")
    assert content.kind == "article"
    assert "green and brown material" in content.text
    assert content.readable


def test_a_fragment_of_text_is_not_content():
    content = parse_page(
        "<html><head><title>App</title></head><body><p>Loading…</p></body></html>",
        "https://docs.example.com/app",
    )
    assert content.kind == "page"
    assert content.text is None
    assert content.metadata == {}
    assert not content.readable


def test_broken_json_ld_is_skipped():
    page = BOOK.replace('"genre"', '"genre" oops')
    content = parse_page(page, URL)
    assert content.kind == "book"  # og:type still says so
    assert content.metadata["description"] == "A short guide to turning scraps into soil."


def test_long_lists_and_descriptions_are_capped():
    tags = "".join(f'<meta property="article:tag" content="tag{i}">' for i in range(30))
    page = (
        f'<html><head><title>T</title>{tags}'
        f'<meta name="description" content="{"word " * 400}"></head><body></body></html>'
    )
    content = parse_page(page, "https://docs.example.com/t")
    assert len(content.metadata["keywords"]) == 10
    assert len(content.metadata["description"]) <= 1000


def test_titles_agree_when_half_the_tab_title_appears():
    assert titles_agree("Worm Bins in Ten Minutes - Tube", ["Worm Bins in Ten Minutes"])
    assert titles_agree("(3) Worm Bins in Ten Minutes - Tube", ["Worm Bins in Ten Minutes - Tube"])
    assert not titles_agree("Worm Bins in Ten Minutes - Tube", ["Before you continue to Tube"])
    assert not titles_agree("Worm Bins in Ten Minutes - Tube", [])


def test_an_empty_tab_title_cannot_disagree():
    assert titles_agree("", ["Anything at all"])


def test_the_page_the_person_saw_passes():
    assert check_page(parse_page(BOOK, URL), "Composting Basics by Ada Gardener | Shelfwise", URL) is None


def test_a_consent_page_is_a_different_page():
    wall = (
        "<html><head><title>Before you continue to Tube</title></head><body>"
        "<p>We use cookies and data to deliver and maintain services.</p></body></html>"
    )
    problem = check_page(parse_page(wall, URL), "Worm Bins in Ten Minutes - Tube", URL)
    assert problem == "different page: Before you continue to Tube"


def test_a_wall_behind_a_generic_tab_title_is_blocked():
    wall = "<html><head><title>Before you continue to Tube</title></head><body></body></html>"
    assert check_page(parse_page(wall, URL), "Tube", URL) == "blocked: before you continue"


def test_a_long_text_is_content_whatever_its_title():
    content = parse_page(article(title="Pourquoi le compost chauffe", paragraphs=12), URL)
    assert len(content.text) >= 2000
    assert check_page(content, "Why Compost Heats Up", URL) is None


def test_the_site_name_alone_does_not_make_titles_agree():
    assert not titles_agree("Feed | Example", ["Example Login, Sign in | Example"], site="docs.example.com")
    assert titles_agree("Example", ["Before you continue to Example"], site="docs.example.com")


def test_a_sign_in_page_on_the_same_site_is_a_different_page():
    login = (
        "<html><head><title>Example Login, Sign in | Example</title>"
        '<meta property="og:description" content="Log in to keep in touch with people you know.">'
        "</head><body><p>Sign in.</p></body></html>"
    )
    problem = check_page(parse_page(login, URL), "Feed | Example", "https://docs.example.com/feed")
    assert problem == "different page: Example Login, Sign in | Example"


PAYWALLED = """<html><head><title>Why Compost Heats Up | The Daily</title>
<script type="application/ld+json">{"@type": "NewsArticle", "headline": "Why Compost Heats Up",
 "author": {"@type": "Person", "name": "Ada Gardener"},
 "description": "Microbes, not the sun, warm a compost heap."}</script>
</head><body><article>
<p>On a cold morning a well-built heap steams, and it is not the sun doing the work. Inside, a
crowd of microbes is breaking down scraps and leaves, and the heat is a side effect of that work.</p>
<p>Subscribe to continue reading. Already a subscriber? Sign in to continue.</p>
</article></body></html>"""


def test_a_paywalled_article_is_read_from_its_metadata():
    content = parse_page(PAYWALLED, URL)
    assert (content.wall, content.text, content.kind) == ("subscribe to continue", None, "article")
    assert content.metadata["creator"] == ["Ada Gardener"]
    assert check_page(content, "Why Compost Heats Up | The Daily", URL) is None
