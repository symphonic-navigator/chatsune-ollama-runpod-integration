FROM ollama/ollama:latest

RUN apt-get update && apt-get install -y --no-install-recommends \
      python3.12 python3.12-venv python3.12-dev \
      build-essential curl xz-utils ca-certificates \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

ARG S6_OVERLAY_VERSION=3.1.6.2
ADD https://github.com/just-containers/s6-overlay/releases/download/v${S6_OVERLAY_VERSION}/s6-overlay-noarch.tar.xz /tmp/s6n.tar.xz
ADD https://github.com/just-containers/s6-overlay/releases/download/v${S6_OVERLAY_VERSION}/s6-overlay-x86_64.tar.xz /tmp/s6x.tar.xz
RUN tar -C / -Jxpf /tmp/s6n.tar.xz \
 && tar -C / -Jxpf /tmp/s6x.tar.xz \
 && rm -f /tmp/s6n.tar.xz /tmp/s6x.tar.xz

WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev

COPY app/ ./app/
COPY s6-overlay/ /etc/s6-overlay/

ENV OLLAMA_MODELS=/workspace/ollama \
    OLLAMA_HOST=127.0.0.1:11434 \
    DB_PATH=/workspace/db/core.db \
    PORT=8000 \
    S6_KEEP_ENV=1 \
    S6_SERVICES_GRACETIME=5000

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
  CMD curl -fsS http://localhost:8000/healthz || exit 1

ENTRYPOINT ["/init"]
CMD []
