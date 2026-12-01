# syntax=docker/dockerfile:1.7

# ─── Stage 1: builder ─────────────────────────────────────────────────────
FROM python:3.11-slim AS builder

ENV PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR /build

COPY requirements.txt ./

# Install into an isolated prefix so only the resolved tree is copied forward.
RUN pip install --prefix=/install -r requirements.txt

# ─── Stage 2: runtime ─────────────────────────────────────────────────────
FROM python:3.11-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    APP_ENV=production \
    PATH="/usr/local/bin:$PATH"

# Create the unprivileged user BEFORE copying anything so file ownership is
# right from the start. No shell, no password, no login.
RUN groupadd --system --gid 1001 appuser \
 && useradd  --system --uid 1001 --gid appuser --home /app --shell /usr/sbin/nologin appuser \
 && mkdir -p /data /app \
 && chown appuser:appuser /data /app

# Copy the resolved Python tree from the builder.
COPY --from=builder /install /usr/local

WORKDIR /app
COPY --chown=appuser:appuser . /app

USER appuser

EXPOSE 8000

# Use Python's stdlib for the health probe instead of pulling curl into the
# runtime image — keeps the attack surface small.
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request,sys; \
        sys.exit(0) if urllib.request.urlopen('http://127.0.0.1:8000/health',timeout=3).status==200 else sys.exit(1)"

CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000", "--proxy-headers", "--forwarded-allow-ips=*"]
