"""Streamlit UI for the LangGraph + Tavily + Google Gemini Blog Agent."""

from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path
from typing import Any

import streamlit as st
from dotenv import load_dotenv

from src.agent import DEFAULT_MODEL, stream_blog_agent

load_dotenv()

st.set_page_config(
    page_title="LangGraph Blog Agent",
    page_icon="✍️",
    layout="wide",
    initial_sidebar_state="expanded",
)

NODE_LABELS = {
    "plan_research": "1. Planning Tavily search queries with Gemini",
    "conduct_research": "2. Researching topic across the web with Tavily",
    "synthesize_outline": "3. Synthesizing research & building outline",
    "write_blog": "4. Writing final Markdown blog post",
    "generate_images": "5. Creating topic-relevant images with Image Agent",
}

EXAMPLE_TOPICS = [
    "How Agentic AI Workflows Are Changing Software Engineering in 2026",
    "WebAssembly Beyond the Browser: Server-Side Use Cases and Trade-offs",
    "Solid-State Batteries: Current Breakthroughs and Commercial Timeline",
]


def _slugify(text: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", text.lower()).strip("-")
    return slug[:60] or "blog-post"


def _init_session_state() -> None:
    if "topic_input" not in st.session_state:
        st.session_state["topic_input"] = ""
    if "history" not in st.session_state:
        st.session_state["history"] = []
    if "active_result" not in st.session_state:
        st.session_state["active_result"] = None


def _render_sidebar() -> dict[str, Any]:
    with st.sidebar:
        st.header("Blog & Research Settings")

        tone = st.selectbox(
            "Writing Tone",
            options=[
                "Informative & Engaging",
                "Technical Deep-Dive",
                "Conversational & Story-Driven",
                "Executive Brief",
                "Tutorial / How-To",
            ],
            index=0,
        )

        target_audience = st.selectbox(
            "Target Audience",
            options=[
                "General Readers",
                "Software Engineers & AI Builders",
                "Product & Business Leaders",
                "Students & Beginners",
            ],
            index=0,
        )

        word_count_target = st.selectbox(
            "Blog Length",
            options=[
                "Short (~500-700 words)",
                "Medium (~900-1200 words)",
                "Long (~1500+ words)",
            ],
            index=1,
        )

        search_depth = st.radio(
            "Tavily Search Depth",
            options=["basic", "advanced"],
            index=0,
            horizontal=True,
            help="'advanced' retrieves richer content snippets but uses more Tavily credits.",
        )

        max_results = st.slider(
            "Tavily Results per Query",
            min_value=2,
            max_value=8,
            value=4,
        )

        num_images = st.slider(
            "Images to Generate",
            min_value=0,
            max_value=3,
            value=2,
        )

        if st.session_state["history"]:
            st.divider()
            st.subheader("Session History")
            for idx, item in enumerate(st.session_state["history"]):
                label = item.get("blog_title") or item.get("topic") or f"Blog #{idx + 1}"
                if st.button(f"📄 {label[:42]}", key=f"hist_{idx}", use_container_width=True):
                    st.session_state["active_result"] = item

    return {
        "tone": tone,
        "target_audience": target_audience,
        "word_count_target": word_count_target,
        "search_depth": search_depth,
        "max_results": max_results,
        "num_images": num_images,
    }


def _display_generated_image(img: dict[str, Any]) -> None:
    caption = img.get("caption") or img.get("title")
    svg_markup = img.get("svg_markup")
    file_path = Path(img["file_path"]) if img.get("file_path") else None

    if svg_markup:
        st.image(svg_markup, caption=caption, width="stretch")
    elif file_path and file_path.is_file():
        if file_path.suffix.lower() == ".svg":
            st.image(file_path.read_text(encoding="utf-8"), caption=caption, width="stretch")
        else:
            st.image(str(file_path), caption=caption, width="stretch")


def _render_result(result: dict[str, Any]) -> None:
    blog_post = result.get("blog_post", "")
    word_count = len(blog_post.split())
    read_minutes = max(1, round(word_count / 200))
    sources = result.get("research_results", [])
    images = result.get("generated_images", [])
    errors = result.get("errors", [])

    if errors:
        for err in errors:
            st.warning(err)

    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("Word Count", f"{word_count:,}")
    col2.metric("Read Time", f"{read_minutes} min")
    col3.metric("Tavily Sources", len(sources))
    col4.metric("Images", len(images))
    col5.metric("Gemini Model", DEFAULT_MODEL)

    tab_blog, tab_images, tab_research, tab_workflow = st.tabs(
        ["📝 Blog Post", "🎨 Generated Images", "🔍 Research & Sources", "🕸️ LangGraph Trace"]
    )

    with tab_blog:
        filename = f"{_slugify(result.get('blog_title') or result.get('topic', 'blog'))}.md"
        st.download_button(
            label="⬇️ Download Markdown (.md)",
            data=blog_post,
            file_name=filename,
            mime="text/markdown",
        )
        if images:
            _display_generated_image(images[0])
        st.markdown(blog_post)

        if len(images) > 1:
            st.subheader("Additional Visuals")
            extra_cols = st.columns(len(images) - 1)
            for col, img in zip(extra_cols, images[1:]):
                with col:
                    _display_generated_image(img)

        with st.expander("View Raw Markdown"):
            st.code(blog_post, language="markdown")

    with tab_images:
        if not images:
            st.info("No images were generated for this blog post.")
        for idx, img in enumerate(images, start=1):
            st.subheader(f"{idx}. {img.get('title', 'Generated Visual')}")
            if img.get("placement"):
                st.caption(
                    f"Placement: {img['placement']} | "
                    f"Generator: `{img.get('generator', 'unknown')}` (`{img.get('model_used', '')}`)"
                )
            _display_generated_image(img)
            file_path = Path(img["file_path"]) if img.get("file_path") else None
            if file_path and file_path.is_file():
                st.download_button(
                    label=f"⬇️ Download {file_path.name}",
                    data=file_path.read_bytes(),
                    file_name=file_path.name,
                    mime=img.get("mime_type", "application/octet-stream"),
                    key=f"dl_img_{idx}_{file_path.name}",
                )
            with st.expander("Image Prompt & Metadata"):
                st.write(f"**Alt text:** {img.get('alt_text', '')}")
                st.code(img.get("prompt", ""), language="text")

    with tab_research:
        if result.get("research_angle"):
            st.info(f"**Editorial Angle:** {result['research_angle']}")

        st.subheader("Tavily Search Queries")
        for query in result.get("search_queries", []):
            st.markdown(f"- `{query}`")

        if result.get("research_summary"):
            st.subheader("Synthesized Research Brief")
            st.write(result["research_summary"])

        if result.get("outline"):
            st.subheader("Blog Outline")
            for idx, section in enumerate(result["outline"], start=1):
                st.markdown(f"{idx}. {section}")

        st.subheader(f"Collected Sources ({len(sources)})")
        if not sources:
            st.caption("No sources recorded.")
        for idx, src in enumerate(sources, start=1):
            title = src.get("title") or "Untitled Source"
            url = src.get("url") or ""
            score = src.get("score", 0.0)
            with st.expander(f"[{idx}] {title} (score: {score:.2f})"):
                if url:
                    st.markdown(f"**URL:** [{url}]({url})")
                st.caption(f"Matched query: `{src.get('query', '')}`")
                st.write(src.get("content", ""))

    with tab_workflow:
        st.subheader("LangGraph Node Pipeline")
        st.markdown(
            """
            ```mermaid
            flowchart LR
                S([START]) --> P[plan_research<br/>Gemini Planner]
                P --> R[conduct_research<br/>Tavily Search]
                R --> O[synthesize_outline<br/>Gemini Outliner]
                O --> W[write_blog<br/>Gemini Writer]
                W --> I[generate_images<br/>Image Agent]
                I --> E([END])
            ```
            """
        )
        st.caption(f"Generated at {result.get('generated_at', 'N/A')}")
        st.json(
            {
                "topic": result.get("topic"),
                "tone": result.get("tone"),
                "target_audience": result.get("target_audience"),
                "word_count_target": result.get("word_count_target"),
                "search_depth": result.get("search_depth"),
                "max_results": result.get("max_results"),
                "num_images": result.get("num_images"),
                "queries_run": len(result.get("search_queries", [])),
                "sources_collected": len(sources),
                "images_generated": len(images),
            }
        )


def main() -> None:
    _init_session_state()
    config = _render_sidebar()

    st.title("✍️ LangGraph Blog Agent")
    st.caption(
        "Enter any topic. A multi-step LangGraph agent plans search queries, researches the web "
        "with **Tavily**, synthesizes an outline, and writes a cited blog post using **Google Gemini**."
    )

    st.markdown("**Try an example topic:**")
    example_cols = st.columns(len(EXAMPLE_TOPICS))
    for idx, example in enumerate(EXAMPLE_TOPICS):
        if example_cols[idx].button(example, key=f"example_{idx}", use_container_width=True):
            st.session_state["topic_input"] = example

    with st.form("blog_request_form", clear_on_submit=False):
        topic = st.text_area(
            "Blog Topic",
            key="topic_input",
            placeholder="e.g., How Model Context Protocol (MCP) standardizes AI tool integrations",
            height=90,
        )
        submitted = st.form_submit_button("🚀 Research & Write Blog", type="primary")

    if submitted:
        if not topic.strip():
            st.error("Please enter a topic before generating a blog post.")
            return

        state_snapshot: dict[str, Any] = {
            "topic": topic.strip(),
            "tone": config["tone"],
            "target_audience": config["target_audience"],
            "word_count_target": config["word_count_target"],
            "max_results": config["max_results"],
            "search_depth": config["search_depth"],
            "num_images": config["num_images"],
            "errors": [],
        }

        try:
            with st.status("Running LangGraph Blog Agent...", expanded=True) as status:
                for node_name, node_output in stream_blog_agent(
                    topic=topic.strip(),
                    tone=config["tone"],
                    target_audience=config["target_audience"],
                    word_count_target=config["word_count_target"],
                    max_results=config["max_results"],
                    search_depth=config["search_depth"],
                    num_images=config["num_images"],
                ):
                    state_snapshot.update(node_output)
                    st.write(f"✅ {NODE_LABELS.get(node_name, node_name)}")
                    if node_name == "plan_research" and node_output.get("search_queries"):
                        st.caption("Queries: " + " | ".join(node_output["search_queries"]))
                    elif node_name == "conduct_research":
                        count = len(node_output.get("research_results", []))
                        st.caption(f"Collected {count} unique source(s) from Tavily.")
                    elif node_name == "synthesize_outline" and node_output.get("blog_title"):
                        st.caption(f"Title: {node_output['blog_title']}")
                    elif node_name == "generate_images":
                        img_count = len(node_output.get("generated_images", []))
                        st.caption(f"Created {img_count} topic-relevant visual(s).")

                status.update(label="Blog post generated!", state="complete", expanded=False)

            state_snapshot["generated_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            st.session_state["active_result"] = state_snapshot
            st.session_state["history"].insert(0, state_snapshot)
            st.rerun()

        except Exception as exc:  # noqa: BLE001
            st.error(f"Failed to generate blog post: {exc}")

    if st.session_state.get("active_result"):
        st.divider()
        _render_result(st.session_state["active_result"])


if __name__ == "__main__":
    main()
