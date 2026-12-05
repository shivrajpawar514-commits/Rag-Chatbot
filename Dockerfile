# Pinned minimal Python base image
FROM python:3.11.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Install minimal OS dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Create non-root user and persistent data directories
RUN useradd --create-home --shell /bin/bash appuser && \
    mkdir -p /app/data/documents /app/data/vectorstore && \
    chown -R appuser:appuser /app

# Install pinned Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip setuptools wheel && \
    pip install --no-cache-dir -r requirements.txt

# Copy application source with proper ownership
COPY --chown=appuser:appuser app ./app
COPY --chown=appuser:appuser data/evaluation_set.json ./data/evaluation_set.json
COPY --chown=appuser:appuser data/documents/sample_hr_policy.txt ./data/documents/sample_hr_policy.txt
COPY --chown=appuser:appuser data/eval_corpus ./data/eval_corpus
COPY --chown=appuser:appuser data/retrieval_comparison_report.json ./data/retrieval_comparison_report.json

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD curl --fail http://localhost:8000/health || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--timeout-graceful-shutdown", "30", "--proxy-headers"]
