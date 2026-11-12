"""Every Claude request the pipeline builds disables extended thinking.

Sonnet 5 and Opus 5 think by default on long prompts, and the thinking is
charged against max_tokens: on 2026-10-24 nine of ten real intent requests
stopped at max_tokens=1024 mid-JSON or before writing any text, and one
cluster label (max_tokens=64) came back empty and fell back to "Misc". These
prompts ask for short, strictly formatted replies; thinking only truncates
them."""

from dataclasses import replace

import pytest

from personalised_agents.claude_batch import NO_THINKING
from personalised_agents.enrich.clusters import build_label_requests
from personalised_agents.enrich.fetch import PageRecord
from personalised_agents.enrich.intent_prompts import build_cluster_requests, build_global_request
from personalised_agents.enrich.summarise import build_summary_requests
from personalised_agents.evaluate import judge
from personalised_agents.evaluate.evalset import build_generation_requests
from personalised_agents.evaluate.sources import SourceSpec
from personalised_agents.evaluate.style import build_style_batch
from personalised_agents.synthesize import prompts as synth_prompts
from personalised_agents.taste.prompts import build_pool_requests
from tests.eval_fakes import make_evalset, make_inputs

PAGE = PageRecord(
    url="https://docs.example.com/a", title="Composting basics", domain="docs.example.com",
    text="Turning kitchen scraps into soil.", status="ok",
    fetched_at="2026-09-01T00:00:00+00:00", visit_count=1, total_dwell_seconds=60, score=100,
    summary="Scraps into soil.",
)


def every_request():
    yield "summaries", build_summary_requests([replace(PAGE, summary=None)], model="claude-haiku-4-5",
                                               text_limit=100)[0]
    yield "cluster labels", build_label_requests([[PAGE]], model="claude-opus-5")[0]
    yield "intent cluster", build_cluster_requests([{"cluster_id": 0, "label": "Gardening"}],
                                                   model="claude-sonnet-5")[0]
    yield "intent global", build_global_request(["You grow tomatoes [repeat visits: 3]."],
                                                model="claude-sonnet-5")
    yield "synthesis", synth_prompts._request("interest-00000", "claude-sonnet-5", "content")
    inputs = make_inputs(heldout_pages=(PAGE,), cluster_labels={0: "Gardening"})
    spec = SourceSpec("advice-00", "advice", (PAGE.page_id,), (0,))
    yield "eval drafting", build_generation_requests([spec], inputs, model="claude-sonnet-5")[0]
    yield "eval judging", judge._request("b-00000", "claude-sonnet-5", "content")
    yield "taste pairs", build_pool_requests(["widgets"], per_axis=1, model="claude-sonnet-5")[0][0]
    evalset = make_evalset([("i1", "advice", "Q?", [])])
    yield "style checks", build_style_batch([("i1", "base", "fp", "tone")], evalset,
                                            {("i1", "base"): {"text": "a"}}, model="claude-haiku-5-5")[0][0]


@pytest.mark.parametrize("name, request_", list(every_request()), ids=lambda v: v if isinstance(v, str) else "")
def test_every_claude_request_disables_thinking(name, request_):
    assert request_["params"]["thinking"] == {"type": "disabled"}, name


def test_no_thinking_is_the_disabled_setting():
    assert NO_THINKING == {"type": "disabled"}
