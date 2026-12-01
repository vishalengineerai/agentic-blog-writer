"""Tests for the LangGraph blog agent and Streamlit UI."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import AIMessage
from streamlit.testing.v1 import AppTest

from src.agent import (
    DEFAULT_MODEL,
    _extract_svg_markup,
    _normalize_tavily_results,
    run_blog_agent,
    stream_blog_agent,
)
from src.models import BlogOutline, ImagePlan, ImagePromptSpec, ResearchPlan


class _FakeStructuredRunnable:
    def __init__(self, schema: type, response: Any) -> None:
        self._schema = schema
        self._response = response

    def invoke(self, _messages: list[Any]) -> Any:
        return self._response


class _FakeLLM:
    def __init__(self, model_name: str, temperature: float) -> None:
        self.model_name = model_name
        self.temperature = temperature

    def with_structured_output(self, schema: type) -> _FakeStructuredRunnable:
        if schema is ResearchPlan:
            return _FakeStructuredRunnable(
                schema,
                ResearchPlan(
                    queries=[
                        "langgraph architecture overview",
                        "tavily search ai agents",
                        "gemini 2.5 flash blog writing",
                    ],
                    angle="Practical guide to building research-backed AI writers.",
                ),
            )
        if schema is BlogOutline:
            return _FakeStructuredRunnable(
                schema,
                BlogOutline(
                    title="Building a Research-Driven Blog Agent with LangGraph",
                    research_summary="LangGraph orchestrates stateful multi-step workflows with Tavily and Gemini.",
                    sections=[
                        "Why Stateful Agent Graphs Matter",
                        "Web Research with Tavily",
                        "Drafting with Google Gemini",
                        "Key Takeaways",
                    ],
                ),
            )
        if schema is ImagePlan:
            return _FakeStructuredRunnable(
                schema,
                ImagePlan(
                    images=[
                        ImagePromptSpec(
                            title="Hero Banner: Stateful Agent Pipeline",
                            placement="Hero Banner",
                            caption="Visual overview of a multi-agent research and writing flow.",
                            alt_text="Diagrammatic editorial illustration of interconnected AI agent nodes",
                            prompt="Minimalist editorial illustration of interconnected workflow nodes in warm sunset tones",
                        ),
                        ImagePromptSpec(
                            title="Web Research Engine",
                            placement="Web Research with Tavily",
                            caption="Live web signals synthesized into structured knowledge.",
                            alt_text="Geometric illustration representing live web search and synthesis",
                            prompt="Clean geometric editorial illustration of web search synthesis",
                        ),
                    ]
                ),
            )
        raise AssertionError(f"Unexpected schema: {schema}")

    def invoke(self, _messages: list[Any]) -> AIMessage:
        return AIMessage(
            content=(
                "# Building a Research-Driven Blog Agent with LangGraph\n\n"
                "Modern AI writers combine structured planning, live web search via "
                "[Tavily](https://tavily.com), and fast reasoning with Google Gemini.\n\n"
                "## Why Stateful Agent Graphs Matter\n\n"
                "LangGraph models each step explicitly.\n\n"
                "## Sources\n"
                "- [Tavily Docs](https://tavily.com)\n"
                "- [LangGraph Guide](https://langchain-ai.github.io/langgraph/)\n"
            )
        )


def _fake_llm_factory(model_name: str, temperature: float) -> _FakeLLM:
    assert model_name == "gemini-3.5-flash-lite"
    return _FakeLLM(model_name, temperature)


def _fake_search_fn(query: str, max_results: int, search_depth: str) -> dict[str, Any]:
    assert max_results > 0
    assert search_depth in {"basic", "advanced"}
    return {
        "query": query,
        "results": [
            {
                "title": "Tavily AI Search",
                "url": "https://tavily.com",
                "content": f"Tavily snippet for {query}",
                "score": 0.92 if "tavily" in query else 0.70,
            },
            {
                "title": f"Result for {query}",
                "url": f"https://example.com/{abs(hash(query)) % 1000}",
                "content": f"Detailed facts about {query}",
                "score": 0.85,
            },
        ],
    }


def _fake_image_generator(spec: ImagePromptSpec, output_dir: Path, filename_stem: str) -> dict[str, Any]:
    svg = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 800 400"><rect width="800" height="400" fill="#264653"/></svg>'
    return {
        "title": spec.title,
        "placement": spec.placement,
        "caption": spec.caption,
        "alt_text": spec.alt_text,
        "prompt": spec.prompt,
        "file_path": str(output_dir / f"{filename_stem}.svg"),
        "mime_type": "image/svg+xml",
        "svg_markup": svg,
        "generator": "fake-svg",
        "model_used": DEFAULT_MODEL,
    }


def test_run_blog_agent_end_to_end() -> None:
    assert DEFAULT_MODEL == "gemini-3.5-flash-lite"
    result = run_blog_agent(
        topic="LangGraph blog agents",
        tone="Technical Deep-Dive",
        target_audience="Software Engineers & AI Builders",
        word_count_target="Medium (~900-1200 words)",
        max_results=3,
        search_depth="basic",
        num_images=2,
        llm_factory=_fake_llm_factory,
        search_fn=_fake_search_fn,
        image_generator=_fake_image_generator,
    )

    assert len(result["search_queries"]) == 3
    assert result["blog_title"] == "Building a Research-Driven Blog Agent with LangGraph"
    assert len(result["outline"]) == 4
    assert "## Sources" in result["blog_post"]
    assert len(result["generated_images"]) == 2
    assert result["generated_images"][0]["placement"] == "Hero Banner"

    # URL deduplication should keep https://tavily.com once with highest score (0.92)
    tavily_hits = [r for r in result["research_results"] if r["url"] == "https://tavily.com"]
    assert len(tavily_hits) == 1
    assert tavily_hits[0]["score"] == pytest.approx(0.92)
    assert result["errors"] == []


def test_stream_blog_agent_yields_all_nodes_in_order() -> None:
    events = list(
        stream_blog_agent(
            topic="AI Agents",
            num_images=1,
            llm_factory=_fake_llm_factory,
            search_fn=_fake_search_fn,
            image_generator=_fake_image_generator,
        )
    )
    node_names = [name for name, _ in events]
    assert node_names == [
        "plan_research",
        "conduct_research",
        "synthesize_outline",
        "write_blog",
        "generate_images",
    ]


def test_zero_images_skips_image_generation() -> None:
    result = run_blog_agent(
        topic="AI Agents",
        num_images=0,
        llm_factory=_fake_llm_factory,
        search_fn=_fake_search_fn,
        image_generator=_fake_image_generator,
    )
    assert result["generated_images"] == []


def test_extract_svg_markup_strips_code_fence() -> None:
    raw = '```xml\n<svg viewBox="0 0 100 100"><circle cx="50" cy="50" r="40"/></svg>\n```'
    svg = _extract_svg_markup(raw)
    assert svg.startswith('<svg xmlns="http://www.w3.org/2000/svg"')
    assert svg.endswith("</svg>")

    with pytest.raises(ValueError, match="valid <svg>"):
        _extract_svg_markup("no svg here")


def test_partial_tavily_failure_continues_with_warning() -> None:
    def flaky_search(query: str, _max_results: int, _search_depth: str) -> dict[str, Any]:
        if "tavily" in query:
            raise RuntimeError("Transient timeout")
        return {
            "results": [
                {
                    "title": "Healthy Source",
                    "url": f"https://example.com/{len(query)}",
                    "content": "Useful research content",
                    "score": 0.8,
                }
            ]
        }

    result = run_blog_agent(
        topic="AI Agents",
        llm_factory=_fake_llm_factory,
        search_fn=flaky_search,
        image_generator=_fake_image_generator,
    )
    assert len(result["research_results"]) >= 1
    assert any("Transient timeout" in err for err in result["errors"])
    assert result["blog_post"]


def test_all_tavily_queries_failing_raises_runtime_error() -> None:
    def always_fail(_query: str, _max_results: int, _search_depth: str) -> dict[str, Any]:
        raise RuntimeError("Invalid Tavily API key")

    with pytest.raises(RuntimeError, match="All Tavily search queries failed"):
        run_blog_agent(
            topic="AI Agents",
            llm_factory=_fake_llm_factory,
            search_fn=always_fail,
            image_generator=_fake_image_generator,
        )


def test_empty_topic_and_missing_keys_validation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr("src.agent.ENV_FILE", tmp_path / ".env")
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)

    with pytest.raises(ValueError, match="Missing Google Gemini API key"):
        run_blog_agent(topic="Quantum Computing")

    with pytest.raises(ValueError, match="Topic cannot be empty"):
        run_blog_agent(
            topic="   ",
            llm_factory=_fake_llm_factory,
            search_fn=_fake_search_fn,
            image_generator=_fake_image_generator,
        )


def test_normalize_tavily_results_handles_json_and_errors() -> None:
    parsed = _normalize_tavily_results(
        '{"results": [{"title": "Doc", "url": "https://a.com", "content": "Hello", "score": 0.9}]}',
        "test query",
    )
    assert len(parsed) == 1
    assert parsed[0]["url"] == "https://a.com"

    with pytest.raises(RuntimeError, match="rate limited"):
        _normalize_tavily_results({"error": "rate limited"}, "test query")


def test_streamlit_app_renders_cleanly() -> None:
    app_path = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(app_path)
    at.run(timeout=10)
    assert not at.exception
    assert any("LangGraph Blog Agent" in t.value for t in at.title)

    # Sidebar must not expose API key text inputs or LLM model selection
    assert len(at.sidebar.text_input) == 0
    selectbox_labels = [sb.label for sb in at.sidebar.selectbox]
    assert "Google Gemini Model" not in selectbox_labels

    # Clicking example topic populates the topic text area
    at.button[0].click().run(timeout=10)
    assert not at.exception
    assert at.text_area[0].value != ""
