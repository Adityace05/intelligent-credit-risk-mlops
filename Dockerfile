# ============================================================
# 1. BASE IMAGE
# ============================================================

FROM python:3.11-slim

# ============================================================
# 2. ENVIRONMENT CONFIGURATION
# ============================================================

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONPATH=/app \
    PORT=8000 \
    LOG_LEVEL=INFO \
    FEATURE_METADATA_PATH=/app/models/feature_metadata.json

# ============================================================
# 3. WORKING DIRECTORY
# ============================================================

WORKDIR /app

# ============================================================
# 4. SYSTEM DEPENDENCIES
# ============================================================

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# ============================================================
# 5. PYTHON DEPENDENCIES
# ============================================================

COPY requirements-api.txt ./requirements-api.txt

RUN python -m pip install --upgrade pip \
    && pip install --no-cache-dir -r requirements-api.txt \
    && pip check

# ============================================================
# 6. APPLICATION SOURCE CODE
# ============================================================

COPY src/ ./src/

# ============================================================
# 7. MODEL ARTIFACTS
# ============================================================

COPY models/ ./models/

# ============================================================
# 8. NON-ROOT USER
# ============================================================

RUN groupadd --gid 10001 appuser \
    && useradd \
    --uid 10001 \
    --gid 10001 \
    --create-home \
    --shell /usr/sbin/nologin \
    appuser \
    && chown -R appuser:appuser /app

USER 10001:10001

# ============================================================
# 9. PORT CONFIGURATION
# ============================================================

EXPOSE 8000

# ============================================================
# 10. CONTAINER SHUTDOWN
# ============================================================

STOPSIGNAL SIGTERM

# ============================================================
# 11. HEALTH CHECK
# ============================================================

HEALTHCHECK \
    --interval=30s \
    --timeout=10s \
    --start-period=90s \
    --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/ready', timeout=5)" || exit 1

# ============================================================
# 12. START APPLICATION
# ============================================================

CMD ["sh", "-c", "uvicorn src.serving.app:app --host 0.0.0.0 --port ${PORT} --workers 1"]