FROM python:3.12-slim
COPY --from=ghcr.io/astral-sh/uv:0.14.0 /uv /usr/local/bin/uv
# git: tabkit is installed from its tag. libgomp1: scikit-learn's OpenMP runtime.
RUN apt-get update \
    && apt-get install -y --no-install-recommends git libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --extra mlflow --no-install-project
COPY src ./src
COPY configs ./configs
RUN uv sync --frozen --no-dev --extra mlflow

RUN useradd --create-home app && mkdir -p data/raw runs && chown -R app data runs
USER app
ENV PATH=/app/.venv/bin:$PATH
CMD ["mlpipe", "--help"]
