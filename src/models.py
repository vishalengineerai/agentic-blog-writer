"""State and structured output schemas for the LangGraph blog agent."""

from typing import Any
from typing_extensions import TypedDict

from pydantic import BaseModel, Field


class ResearchPlan(BaseModel):
    """Structured search plan produced by the research planner node."""

    queries: list[str] = Field(
        description="3 distinct, focused web search queries to thoroughly research the topic.",
        min_length=1,
        max_length=5,
    )
    angle: str = Field(
        description="A concise 1-2 sentence editorial angle for approaching the blog post."
    )


class BlogOutline(BaseModel):
    """Structured synthesis and outline produced before writing the blog post."""

    title: str = Field(description="Compelling, SEO-friendly blog post title.")
    research_summary: str = Field(
        description="Synthesized summary of key facts, trends, and insights from the sources."
    )
    sections: list[str] = Field(
        description="Ordered list of H2 section headings (and brief focus) for the blog post.",
        min_length=3,
        max_length=8,
    )


class ImagePromptSpec(BaseModel):
    """Visual brief for a single blog image planned by the image agent."""

    title: str = Field(description="Short display title for the image.")
    placement: str = Field(
        description="Where the image fits best, e.g. 'Hero Banner' or a specific H2 section name."
    )
    caption: str = Field(description="Concise reader-facing caption describing the visual.")
    alt_text: str = Field(description="Accessible alt text describing the image.")
    prompt: str = Field(
        description=(
            "Detailed editorial illustration/photo prompt describing subject, composition, "
            "lighting, color palette, and mood. Avoid requesting text inside the image."
        )
    )


class ImagePlan(BaseModel):
    """Collection of topic-relevant visuals planned for the blog post."""

    images: list[ImagePromptSpec] = Field(
        description="Planned visuals tailored to the blog topic and outline.",
        min_length=1,
        max_length=4,
    )


class BlogState(TypedDict, total=False):
    """Shared LangGraph state passed across blog-generation nodes."""

    # Inputs
    topic: str
    tone: str
    target_audience: str
    word_count_target: str
    max_results: int
    search_depth: str
    num_images: int

    # Intermediate artifacts
    search_queries: list[str]
    research_angle: str
    research_results: list[dict[str, Any]]
    research_summary: str
    blog_title: str
    outline: list[str]

    # Output & diagnostics
    blog_post: str
    generated_images: list[dict[str, Any]]
    errors: list[str]
