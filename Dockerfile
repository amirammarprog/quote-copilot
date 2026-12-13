# One image for the Python services (seed job, MCP server, reviewer UI).
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    KNOWLEDGE_DIR=/app/data/knowledge \
    FASTEMBED_CACHE_PATH=/app/.cache/fastembed

WORKDIR /app
COPY mcp-server/ mcp-server/
COPY agent/ agent/
RUN pip install ./mcp-server "./agent[embeddings]" "streamlit>=1.40"
# Download all-MiniLM-L6-v2 (~90 MB, free, from Hugging Face) at build time so containers start offline.
RUN python -c "from quote_agent.retrieval import FastEmbedEmbedder; FastEmbedEmbedder()"

COPY data/ data/
COPY evals/ evals/
COPY web/ web/

RUN useradd --create-home app && chown -R app /app
USER app
