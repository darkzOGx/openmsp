FROM python:3.12-slim

WORKDIR /app
RUN pip install --no-cache-dir uv

COPY pyproject.toml README.md LICENSE ./
COPY src ./src

RUN uv pip install --system --no-cache .

ENV OPENMSP_BACKEND=jira_mock \
    OPENMSP_MCP_TRANSPORT=streamable-http \
    OPENMSP_LLM_BASE_URL=http://ollama:11434/v1

CMD ["openmsp-mcp"]
