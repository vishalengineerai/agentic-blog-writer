# LangGraph Blog Agent (Tavily + Google Gemini + Streamlit)

An end-to-end agentic blog generator built with **LangGraph**, **Tavily Search**, **Google Gemini** (`langchain-google-genai`), and **Streamlit**.

## Workflow

The LangGraph `StateGraph` executes five sequential nodes:

1. **`plan_research`**: Uses Google Gemini structured output to generate 3 focused web search queries and an editorial angle for your topic, tone, and audience.
2. **`conduct_research`**: Searches the web with Tavily (`langchain-tavily`), deduplicates sources by URL, and ranks results by relevance score.
3. **`synthesize_outline`**: Synthesizes the collected Tavily research into a factual brief, title, and H2 outline.
4. **`write_blog`**: Drafts the complete Markdown blog post grounded in the retrieved sources, complete with inline links and a `## Sources` section.
5. **`generate_images`**: Plans topic-relevant visuals and generates images with Google Gemini image models (automatically falling back to custom editorial SVG illustrations via `gemini-3.5-flash-lite` if raster image quota is unavailable).

## Project Structure

- `app.py` — Streamlit UI with live LangGraph node streaming, source inspector, Markdown download, and session history.
- `src/agent.py` — LangGraph `StateGraph`, Google Gemini factories, Tavily search wrapper, and `stream_blog_agent` / `run_blog_agent`.
- `src/models.py` — `BlogState` schema and Pydantic structured output models (`ResearchPlan`, `BlogOutline`).
- `tests/test_agent.py` — Unit tests covering the LangGraph pipeline, deduplication, error handling, and Streamlit app import.

## Setup & Run

1. **Create and activate the virtual environment** (already created in `.venv` if you are using this workspace):

   ```bash
   uv venv --python 3.12 .venv
   source .venv/bin/activate
   uv pip install -r requirements.txt
   ```

2. **Configure API keys**:

   Copy `.env.example` to `.env` and add your keys:

   ```bash
   cp .env.example .env
   ```

   Required keys:
   - `GOOGLE_API_KEY` — Google AI Studio / Gemini API key (uses `gemini-3.5-flash-lite`)
   - `TAVILY_API_KEY` — Tavily Search API key

3. **Launch the Streamlit UI**:

   ```bash
   .venv/bin/streamlit run app.py
   ```

4. **Run tests**:

   ```bash
   .venv/bin/pytest -v
   ```
