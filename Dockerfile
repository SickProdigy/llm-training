FROM python:3.12-slim AS core
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 UV_LINK_MODE=copy
WORKDIR /app
RUN python -m pip install --no-cache-dir uv==0.13.10
COPY pyproject.toml uv.lock README.md ./
COPY src ./src
RUN uv sync --frozen --no-dev
COPY configs ./configs
COPY templates ./templates
ENTRYPOINT ["/app/.venv/bin/hermes-train"]
CMD ["hardware"]

FROM core AS trainer
RUN uv sync --frozen --no-dev --extra train
