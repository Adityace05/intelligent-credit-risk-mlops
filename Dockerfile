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
    LOG_LEVEL=INFO

# ============================================================
# 3. WORKING DIRECTORY
# ============================================================

WORKDIR /app

# ============================================================
# 4. SYSTEM DEPENDENCIES
# ============================================================

# libgomp1 is required by libraries such as LightGBM
# and XGBoost for OpenMP support.

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

# ============================================================
# 5. PYTHON DEPENDENCIES
# ============================================================

COPY requirements-api.txt .

RUN pip install --no-cache-dir -r requirements-api.txt \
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

RUN groupadd --gid 1000 appuser \
    && useradd \
    --uid 1000 \
    --gid appuser \
    --create-home \
    --shell /usr/sbin/nologin \
    appuser \
    && chown -R appuser:appuser /app

USER appuser

# ============================================================
# 9. APPLICATION CONFIGURATION
# ============================================================

ENV FEATURE_METADATA_PATH=/app/models/feature_metadata.json

EXPOSE 8000

# ============================================================
# 10. HEALTH CHECK
# ============================================================

HEALTHCHECK \
    --interval=30s \
    --timeout=10s \
    --start-period=30s \
    --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=5)" || exit 1

# ============================================================
# 11. START APPLICATION
# ============================================================

CMD ["uvicorn", "src.serving.app:app", "--host", "0.0.0.0", "--port", "8000"]