# ─── Base Image ───
FROM python:3.11-slim

# ─── Environment ───
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# ─── Working directory ───
WORKDIR /app

# ─── System dependencies ───
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    g++ \
    && rm -rf /var/lib/apt/lists/*

# ─── Install Python deps (cached layer) ───
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

# ─── Copy application code ───
COPY src/ ./src/
COPY models/ ./models/

# ─── Create non-root user (security best practice) ───
RUN useradd -m -u 1000 appuser && chown -R appuser:appuser /app
USER appuser

# ─── Expose port ───
EXPOSE 8000

# ─── Health check ───
HEALTHCHECK --interval=30s --timeout=10s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1

# ─── Run API ───
CMD ["uvicorn", "src.serving.app:app", "--host", "0.0.0.0", "--port", "8000"]