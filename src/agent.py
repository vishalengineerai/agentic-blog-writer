"""LangGraph workflow that researches a topic with Tavily and writes a blog using Google Gemini."""

from __future__ import annotations

import json
import os
import re
from collections.abc import Callable, Iterator
from datetime import datetime
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from google import genai
from google.genai import types as genai_types
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_tavily import TavilySearch
from langgraph.graph import END, START, StateGraph

from src.models import BlogOutline, BlogState, ImagePlan, ImagePromptSpec, ResearchPlan

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ENV_FILE = PROJECT_ROOT / ".env"
GENERATED_IMAGES_DIR = PROJECT_ROOT / "generated_images"
if ENV_FILE.is_file():
    load_dotenv(ENV_FILE, override=True)

DEFAULT_MODEL = "gemini-3.5-flash-lite"
IMAGE_MODELS = ("gemini-3.1-flash-lite-image", "gemini-2.5-flash-image")

LLMFactory = Callable[[str, float], Any]
SearchFn = Callable[[str, int, str], dict[str, Any] | list[dict[str, Any]] | str]
ImageGeneratorFn = Callable[[ImagePromptSpec, Path, str], dict[str, Any]]


def _resolve_api_key(explicit_key: str | None, env_var: str, label: str) -> str:
    """Resolve an API key from explicit input, .env file, or environment variables."""
    if ENV_FILE.is_file():
        load_dotenv(ENV_FILE, override=True)
    key = (explicit_key or os.getenv(env_var) or "").strip()
    if not key:
        raise ValueError(
            f"Missing {label} API key. Set {env_var} in your environment or .env file."
        )
    return key


def make_google_llm_factory(google_api_key: str | None = None) -> LLMFactory:
    """Create a factory that instantiates ChatGoogleGenerativeAI models."""
    resolved_key = _resolve_api_key(google_api_key, "GOOGLE_API_KEY", "Google Gemini")

    def _factory(model_name: str, _temperature: float) -> ChatGoogleGenerativeAI:
        return ChatGoogleGenerativeAI(
            model=model_name,
            google_api_key=resolved_key,
        )

    return _factory


def make_tavily_search_fn(tavily_api_key: str | None = None) -> SearchFn:
    """Create a search callable backed by langchain_tavily.TavilySearch."""
    resolved_key = _resolve_api_key(tavily_api_key, "TAVILY_API_KEY", "Tavily")

    def _search(query: str, max_results: int, search_depth: str) -> dict[str, Any]:
        tool = TavilySearch(
            max_results=max_results,
            search_depth=search_depth,
            tavily_api_key=resolved_key,
        )
        return tool.invoke({"query": query})

    return _search


def _normalize_tavily_results(
    raw: dict[str, Any] | list[dict[str, Any]] | str,
    query: str,
) -> list[dict[str, Any]]:
    """Normalize Tavily tool outputs into a uniform list of source dictionaries."""
    payload: Any = raw
    if isinstance(payload, str):
        try:
            payload = json.loads(payload)
        except json.JSONDecodeError:
            return [{"query": query, "title": "Search Snippet", "url": "", "content": payload, "score": 0.0}]

    if isinstance(payload, dict):
        if payload.get("error"):
            raise RuntimeError(str(payload["error"]))
        items = payload.get("results", [])
    elif isinstance(payload, list):
        items = payload
    else:
        items = []

    normalized: list[dict[str, Any]] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        url = str(item.get("url") or "").strip()
        content = str(item.get("content") or item.get("snippet") or "").strip()
        title = str(item.get("title") or url or "Untitled Source").strip()
        try:
            score = float(item.get("score") or 0.0)
        except (TypeError, ValueError):
            score = 0.0
        if content or url:
            normalized.append(
                {
                    "query": query,
                    "title": title,
                    "url": url,
                    "content": content,
                    "score": score,
                }
            )
    return normalized


def _format_sources_for_prompt(results: list[dict[str, Any]], max_chars_per_source: int = 1200) -> str:
    """Format normalized research sources as numbered context blocks for LLM prompts."""
    if not results:
        return "No web search results were returned."

    blocks: list[str] = []
    for idx, src in enumerate(results, start=1):
        snippet = src.get("content", "")[:max_chars_per_source]
        blocks.append(
            f"[{idx}] Title: {src.get('title', 'Untitled')}\n"
            f"URL: {src.get('url', 'N/A')}\n"
            f"Query: {src.get('query', '')}\n"
            f"Content: {snippet}"
        )
    return "\n\n---\n\n".join(blocks)


def _extract_text_content(response: Any) -> str:
    """Extract clean text from a LangChain AIMessage or string response."""
    content = getattr(response, "content", response)
    if isinstance(content, list):
        parts = [
            part.get("text", "") if isinstance(part, dict) else str(part)
            for part in content
        ]
        return "\n".join(p for p in parts if p).strip()
    return str(content).strip()


def _slugify(text: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", text.lower()).strip("-")
    return slug[:48] or "blog"


def _extract_svg_markup(raw_text: str) -> str:
    """Extract a clean `<svg>...</svg>` block from LLM output."""
    match = re.search(r"<svg\b[^>]*>.*?</svg>", raw_text, re.DOTALL | re.IGNORECASE)
    if not match:
        raise ValueError("Model output did not contain a valid <svg> element.")
    svg = match.group(0).strip()
    if "xmlns=" not in svg[:180]:
        svg = svg.replace("<svg", '<svg xmlns="http://www.w3.org/2000/svg"', 1)
    return svg


def _extension_for_mime(mime_type: str) -> str:
    if "jpeg" in mime_type or "jpg" in mime_type:
        return ".jpg"
    if "webp" in mime_type:
        return ".webp"
    if "svg" in mime_type:
        return ".svg"
    return ".png"


def make_google_image_generator(
    google_api_key: str | None = None,
    llm_factory: LLMFactory | None = None,
) -> ImageGeneratorFn:
    """Create an image generator using Google Gemini image models with SVG fallback."""

    def _generate(spec: ImagePromptSpec, output_dir: Path, filename_stem: str) -> dict[str, Any]:
        resolved_key = _resolve_api_key(google_api_key, "GOOGLE_API_KEY", "Google Gemini")
        resolved_llm_factory = llm_factory or make_google_llm_factory(resolved_key)
        output_dir.mkdir(parents=True, exist_ok=True)
        client = genai.Client(api_key=resolved_key)
        last_raster_error: Exception | None = None

        for image_model in IMAGE_MODELS:
            try:
                response = client.models.generate_content(
                    model=image_model,
                    contents=spec.prompt,
                    config=genai_types.GenerateContentConfig(
                        response_modalities=["IMAGE"],
                    ),
                )
                candidates = getattr(response, "candidates", None) or []
                for candidate in candidates:
                    parts = getattr(getattr(candidate, "content", None), "parts", None) or []
                    for part in parts:
                        inline = getattr(part, "inline_data", None)
                        if inline and getattr(inline, "data", None):
                            mime_type = str(getattr(inline, "mime_type", None) or "image/png")
                            ext = _extension_for_mime(mime_type)
                            file_path = output_dir / f"{filename_stem}{ext}"
                            file_path.write_bytes(inline.data)
                            return {
                                "title": spec.title,
                                "placement": spec.placement,
                                "caption": spec.caption,
                                "alt_text": spec.alt_text,
                                "prompt": spec.prompt,
                                "file_path": str(file_path),
                                "mime_type": mime_type,
                                "generator": "google-genai-image",
                                "model_used": image_model,
                            }
            except Exception as exc:  # noqa: BLE001
                last_raster_error = exc

        # Fallback to custom editorial SVG illustration via gemini-3.5-flash-lite
        llm = resolved_llm_factory(DEFAULT_MODEL, 0.7)
        svg_messages = [
            SystemMessage(
                content=(
                    "You are a senior editorial illustrator. Create a clean, modern, high-craft "
                    "vector SVG illustration (viewBox=\"0 0 1200 630\" width=\"1200\" height=\"630\") "
                    "using rich gradients, layered geometric shapes, and clear visual storytelling. "
                    "Do not put large blocks of text inside the SVG. Return ONLY raw <svg>...</svg> markup."
                )
            ),
            HumanMessage(
                content=(
                    f"Image Title: {spec.title}\n"
                    f"Caption: {spec.caption}\n"
                    f"Visual Brief: {spec.prompt}"
                )
            ),
        ]
        svg_text = _extract_text_content(llm.invoke(svg_messages))
        svg_markup = _extract_svg_markup(svg_text)
        file_path = output_dir / f"{filename_stem}.svg"
        file_path.write_text(svg_markup, encoding="utf-8")

        result: dict[str, Any] = {
            "title": spec.title,
            "placement": spec.placement,
            "caption": spec.caption,
            "alt_text": spec.alt_text,
            "prompt": spec.prompt,
            "file_path": str(file_path),
            "mime_type": "image/svg+xml",
            "svg_markup": svg_markup,
            "generator": "gemini-svg",
            "model_used": DEFAULT_MODEL,
        }
        if last_raster_error is not None:
            result["fallback_reason"] = str(last_raster_error)
        return result

    return _generate


def build_blog_graph(
    llm_factory: LLMFactory | None = None,
    search_fn: SearchFn | None = None,
    image_generator: ImageGeneratorFn | None = None,
    google_api_key: str | None = None,
    tavily_api_key: str | None = None,
):
    """Build and compile the LangGraph StateGraph for blog research, writing, and image creation."""
    resolved_llm_factory = llm_factory or make_google_llm_factory(google_api_key)
    resolved_search_fn = search_fn or make_tavily_search_fn(tavily_api_key)
    resolved_image_generator = image_generator or make_google_image_generator(
        google_api_key=google_api_key,
        llm_factory=resolved_llm_factory,
    )

    def plan_research(state: BlogState) -> dict[str, Any]:
        topic = state["topic"].strip()
        tone = state.get("tone", "Informative & Engaging")
        audience = state.get("target_audience", "General Readers")

        llm = resolved_llm_factory(DEFAULT_MODEL, 0.2)
        planner = llm.with_structured_output(ResearchPlan)

        messages = [
            SystemMessage(
                content=(
                    "You are a senior editorial strategist. Given a blog topic, tone, and "
                    "target audience, design 3 focused, non-overlapping web search queries "
                    "to gather current facts, data, examples, and viewpoints."
                )
            ),
            HumanMessage(
                content=(
                    f"Topic: {topic}\n"
                    f"Tone: {tone}\n"
                    f"Target Audience: {audience}\n\n"
                    "Return 3 diverse search queries and a sharp editorial angle."
                )
            ),
        ]

        plan = planner.invoke(messages)
        queries = [q.strip() for q in (plan.queries or []) if q and q.strip()][:5]
        if not queries:
            queries = [topic]

        return {
            "search_queries": queries,
            "research_angle": plan.angle.strip() if plan.angle else "",
        }

    def conduct_research(state: BlogState) -> dict[str, Any]:
        queries = state.get("search_queries") or [state["topic"]]
        max_results = int(state.get("max_results", 4))
        search_depth = str(state.get("search_depth", "basic"))

        deduped_by_url: dict[str, dict[str, Any]] = {}
        fallback_items: list[dict[str, Any]] = []
        errors: list[str] = list(state.get("errors") or [])
        failed_queries = 0

        for query in queries:
            try:
                raw = resolved_search_fn(query, max_results, search_depth)
                items = _normalize_tavily_results(raw, query)
                for item in items:
                    url = item.get("url", "")
                    if not url:
                        fallback_items.append(item)
                        continue
                    existing = deduped_by_url.get(url)
                    if existing is None or item["score"] > existing["score"]:
                        deduped_by_url[url] = item
            except Exception as exc:  # noqa: BLE001
                failed_queries += 1
                errors.append(f"Tavily search failed for '{query}': {exc}")

        if failed_queries == len(queries) and not deduped_by_url and not fallback_items:
            raise RuntimeError(
                "All Tavily search queries failed. "
                + (errors[-1] if errors else "Check your Tavily API key and network connectivity.")
            )

        results = sorted(
            deduped_by_url.values(),
            key=lambda item: item.get("score", 0.0),
            reverse=True,
        ) + fallback_items

        if not results:
            errors.append("Tavily returned no results; the blog will rely on general knowledge.")

        return {
            "research_results": results,
            "errors": errors,
        }

    def synthesize_outline(state: BlogState) -> dict[str, Any]:
        topic = state["topic"].strip()
        tone = state.get("tone", "Informative & Engaging")
        audience = state.get("target_audience", "General Readers")
        angle = state.get("research_angle", "")
        results = state.get("research_results", [])

        llm = resolved_llm_factory(DEFAULT_MODEL, 0.3)
        outliner = llm.with_structured_output(BlogOutline)

        sources_text = _format_sources_for_prompt(results)
        messages = [
            SystemMessage(
                content=(
                    "You are an expert researcher and managing editor. Distill the web research "
                    "into a factual research summary, propose an engaging title, and design a "
                    "clear H2 section outline for the upcoming blog post."
                )
            ),
            HumanMessage(
                content=(
                    f"Topic: {topic}\n"
                    f"Editorial Angle: {angle}\n"
                    f"Tone: {tone}\n"
                    f"Target Audience: {audience}\n\n"
                    f"Research Sources:\n{sources_text}"
                )
            ),
        ]

        outline_obj = outliner.invoke(messages)
        return {
            "blog_title": outline_obj.title.strip(),
            "research_summary": outline_obj.research_summary.strip(),
            "outline": [section.strip() for section in outline_obj.sections if section.strip()],
        }

    def write_blog(state: BlogState) -> dict[str, Any]:
        topic = state["topic"].strip()
        tone = state.get("tone", "Informative & Engaging")
        audience = state.get("target_audience", "General Readers")
        word_count_target = state.get("word_count_target", "Medium (~900-1200 words)")
        blog_title = state.get("blog_title", topic)
        research_summary = state.get("research_summary", "")
        outline = state.get("outline", [])
        results = state.get("research_results", [])

        llm = resolved_llm_factory(DEFAULT_MODEL, 0.7)
        sources_text = _format_sources_for_prompt(results)
        outline_text = "\n".join(f"- {item}" for item in outline) if outline else "- Introduction\n- Main Analysis\n- Conclusion"

        messages = [
            SystemMessage(
                content=(
                    "You are an accomplished blog writer. Write a polished, accurate, engaging "
                    "Markdown blog post grounded strictly in the provided research sources. "
                    "Use clear headings (start with `# <Title>`), scannable paragraphs, bullet points "
                    "where helpful, and inline Markdown links `[Source Name](URL)` when citing specific "
                    "facts or claims. End with a `## Sources` section listing the referenced URLs."
                )
            ),
            HumanMessage(
                content=(
                    f"Topic: {topic}\n"
                    f"Proposed Title: {blog_title}\n"
                    f"Tone: {tone}\n"
                    f"Target Audience: {audience}\n"
                    f"Target Length: {word_count_target}\n\n"
                    f"Research Summary:\n{research_summary}\n\n"
                    f"Outline:\n{outline_text}\n\n"
                    f"Sources:\n{sources_text}\n\n"
                    "Write the complete blog post in Markdown now."
                )
            ),
        ]

        response = llm.invoke(messages)
        blog_post = _extract_text_content(response)
        return {"blog_post": blog_post}

    def generate_images(state: BlogState) -> dict[str, Any]:
        num_images = max(0, min(4, int(state.get("num_images", 2))))
        if num_images == 0:
            return {"generated_images": []}

        topic = state["topic"].strip()
        blog_title = state.get("blog_title") or topic
        tone = state.get("tone", "Informative & Engaging")
        research_summary = state.get("research_summary", "")
        outline = state.get("outline", [])
        errors: list[str] = list(state.get("errors") or [])

        llm = resolved_llm_factory(DEFAULT_MODEL, 0.4)
        image_planner = llm.with_structured_output(ImagePlan)
        outline_text = "\n".join(f"- {item}" for item in outline) if outline else "- Overview"

        plan_messages = [
            SystemMessage(
                content=(
                    "You are a creative art director for an editorial publication. Plan "
                    f"exactly {num_images} distinct, topic-relevant visual(s) for a blog post. "
                    "The first image should be a Hero Banner summarizing the core theme; any "
                    "additional images should visually illustrate key sections from the outline. "
                    "Craft vivid, concrete prompts without requesting dense text inside images."
                )
            ),
            HumanMessage(
                content=(
                    f"Topic: {topic}\n"
                    f"Blog Title: {blog_title}\n"
                    f"Tone: {tone}\n"
                    f"Research Summary: {research_summary}\n"
                    f"Outline:\n{outline_text}\n\n"
                    f"Return {num_images} visual specification(s)."
                )
            ),
        ]

        plan = image_planner.invoke(plan_messages)
        specs = list(plan.images or [])[:num_images]
        if not specs:
            specs = [
                ImagePromptSpec(
                    title=f"Hero Visual: {blog_title}",
                    placement="Hero Banner",
                    caption=f"Editorial illustration for {topic}.",
                    alt_text=f"Editorial visual representing {topic}",
                    prompt=f"Modern editorial illustration representing {topic}, clean composition, rich depth",
                )
            ]

        run_stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        output_dir = GENERATED_IMAGES_DIR / f"{_slugify(topic)}-{run_stamp}"
        generated_images: list[dict[str, Any]] = []
        noted_svg_fallback = False

        for idx, spec in enumerate(specs, start=1):
            try:
                image_item = resolved_image_generator(spec, output_dir, f"image-{idx}")
                generated_images.append(image_item)
                if image_item.get("fallback_reason") and not noted_svg_fallback:
                    noted_svg_fallback = True
                    errors.append(
                        "Google raster image generation hit a quota/API limit; generated custom "
                        "editorial SVG illustrations via gemini-3.5-flash-lite instead."
                    )
            except Exception as exc:  # noqa: BLE001
                errors.append(f"Image generation failed for '{spec.title}': {exc}")

        return {
            "generated_images": generated_images,
            "errors": errors,
        }

    workflow = StateGraph(BlogState)
    workflow.add_node("plan_research", plan_research)
    workflow.add_node("conduct_research", conduct_research)
    workflow.add_node("synthesize_outline", synthesize_outline)
    workflow.add_node("write_blog", write_blog)
    workflow.add_node("generate_images", generate_images)

    workflow.add_edge(START, "plan_research")
    workflow.add_edge("plan_research", "conduct_research")
    workflow.add_edge("conduct_research", "synthesize_outline")
    workflow.add_edge("synthesize_outline", "write_blog")
    workflow.add_edge("write_blog", "generate_images")
    workflow.add_edge("generate_images", END)

    return workflow.compile()


def _initial_state(
    topic: str,
    *,
    tone: str = "Informative & Engaging",
    target_audience: str = "General Readers",
    word_count_target: str = "Medium (~900-1200 words)",
    max_results: int = 4,
    search_depth: str = "basic",
    num_images: int = 2,
) -> BlogState:
    cleaned_topic = topic.strip()
    if not cleaned_topic:
        raise ValueError("Topic cannot be empty.")

    return {
        "topic": cleaned_topic,
        "tone": tone,
        "target_audience": target_audience,
        "word_count_target": word_count_target,
        "max_results": max_results,
        "search_depth": search_depth,
        "num_images": num_images,
        "errors": [],
    }


def stream_blog_agent(
    topic: str,
    *,
    tone: str = "Informative & Engaging",
    target_audience: str = "General Readers",
    word_count_target: str = "Medium (~900-1200 words)",
    max_results: int = 4,
    search_depth: str = "basic",
    num_images: int = 2,
    google_api_key: str | None = None,
    tavily_api_key: str | None = None,
    llm_factory: LLMFactory | None = None,
    search_fn: SearchFn | None = None,
    image_generator: ImageGeneratorFn | None = None,
) -> Iterator[tuple[str, dict[str, Any]]]:
    """Stream `(node_name, node_output)` updates as the LangGraph workflow executes."""
    graph = build_blog_graph(
        llm_factory=llm_factory,
        search_fn=search_fn,
        image_generator=image_generator,
        google_api_key=google_api_key,
        tavily_api_key=tavily_api_key,
    )
    initial = _initial_state(
        topic,
        tone=tone,
        target_audience=target_audience,
        word_count_target=word_count_target,
        max_results=max_results,
        search_depth=search_depth,
        num_images=num_images,
    )
    for update in graph.stream(initial, stream_mode="updates"):
        for node_name, node_output in update.items():
            yield node_name, node_output


def run_blog_agent(
    topic: str,
    *,
    tone: str = "Informative & Engaging",
    target_audience: str = "General Readers",
    word_count_target: str = "Medium (~900-1200 words)",
    max_results: int = 4,
    search_depth: str = "basic",
    num_images: int = 2,
    google_api_key: str | None = None,
    tavily_api_key: str | None = None,
    llm_factory: LLMFactory | None = None,
    search_fn: SearchFn | None = None,
    image_generator: ImageGeneratorFn | None = None,
) -> BlogState:
    """Run the full LangGraph blog workflow synchronously and return the final state."""
    final_state: BlogState = _initial_state(
        topic,
        tone=tone,
        target_audience=target_audience,
        word_count_target=word_count_target,
        max_results=max_results,
        search_depth=search_depth,
        num_images=num_images,
    )
    for _, node_output in stream_blog_agent(
        topic,
        tone=tone,
        target_audience=target_audience,
        word_count_target=word_count_target,
        max_results=max_results,
        search_depth=search_depth,
        num_images=num_images,
        google_api_key=google_api_key,
        tavily_api_key=tavily_api_key,
        llm_factory=llm_factory,
        search_fn=search_fn,
        image_generator=image_generator,
    ):
        final_state.update(node_output)
    return final_state
