# Kern serving platform.
#
# The project is intentionally NOT installed into the venv: the app runs from
# the copied source tree via PYTHONPATH, so `kern` resolves to /app/src/kern —
# identical to a local `uv run python -m uvicorn src.kern.serving.app:app`.

# Stage 1: build the React dashboard (static bundle, no runtime Node needed).
FROM node:22-alpine AS frontend
WORKDIR /build
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci --no-fund --no-audit
COPY frontend ./
RUN npm run build

# Stage 2: the serving platform.
FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim

ENV PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1 \
    PYTHONPATH=/app/src

WORKDIR /app

# Dependencies first so source changes do not invalidate the dependency layer.
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project

COPY README.md ./
COPY src ./src
COPY migrations ./migrations
COPY scripts ./scripts
COPY data ./data
COPY --from=frontend /build/dist ./frontend/dist

RUN useradd --create-home kern && chown -R kern:kern /app
USER kern

EXPOSE 8000

HEALTHCHECK --interval=10s --timeout=3s --start-period=5s --retries=12 \
    CMD ["python", "-c", "import sys, urllib.request; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2).status == 200 else 1)"]

CMD ["uv", "run", "--no-sync", "uvicorn", "src.kern.serving.app:app", "--host", "0.0.0.0", "--port", "8000"]
