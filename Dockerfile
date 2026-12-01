FROM python:3.12-slim-bookworm@sha256:44cf1793efa7c7a476bb0f2cff81443f4a072c90c1cb127e2924933daa3e8c64 AS core
COPY --from=ghcr.io/astral-sh/uv:0.11.30@sha256:93b61e21202b1dab861092748e46bbd6e0e41dd84f59b9174efd2353186e1b47 /uv /usr/local/bin/uv
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 UV_CACHE_DIR=/tmp/uv-cache \
    UV_PROJECT_ENVIRONMENT=/opt/venv PATH=/opt/venv/bin:$PATH \
    DATA_DIR=/app/data TEMP_DIR=/app/temp_uploads HF_HOME=/app/models \
    QDRANT_MODE=server QDRANT_URL=http://qdrant:6333 API_HOST=0.0.0.0
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project
RUN useradd --uid 10001 --create-home vozhi && mkdir -p /app/data /app/temp_uploads /app/models \
    && chown -R vozhi:vozhi /app
COPY --chown=vozhi:vozhi govassist ./govassist
COPY --chown=vozhi:vozhi data/raw ./data/raw
COPY --chown=vozhi:vozhi main.py scrape.py ./
USER vozhi
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=5s --start-period=20s --retries=5 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health/ready', timeout=3)"
CMD ["uvicorn", "govassist.api.app:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1", "--no-access-log"]

FROM core AS semantic
USER root
RUN uv sync --frozen --no-dev --no-install-project --extra ml
USER vozhi

FROM semantic AS ocr
USER root
RUN apt-get update && apt-get install -y --no-install-recommends libglib2.0-0 libgl1 \
    && rm -rf /var/lib/apt/lists/*
RUN uv sync --frozen --no-dev --no-install-project --extra ml --extra ocr
USER vozhi
