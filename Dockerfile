FROM node:22-alpine AS frontend-builder

WORKDIR /frontend
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build


FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    NUMEXPR_NUM_THREADS=1 \
    VECLIB_MAXIMUM_THREADS=1 \
    MALLOC_ARENA_MAX=2

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY pyproject.toml ./
COPY config/ ./config/
COPY src/ ./src/
COPY app/ ./app/
COPY .streamlit/ ./.streamlit/
COPY models/production/sarimax_cpu_model.pkl ./models/production/sarimax_cpu_model.pkl
COPY model_registry/registry.json ./model_registry/registry.json
COPY model_registry/versions/v0001_sarimax.pkl ./model_registry/versions/v0001_sarimax.pkl
COPY --from=frontend-builder /frontend/dist ./frontend/dist

RUN mkdir -p /app/data/raw /app/data/processed /app/data/predictions /app/mlruns /app/logs \
    && useradd --create-home --shell /bin/bash appuser \
    && chown -R appuser:appuser /app

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=25s --retries=3 \
    CMD python -c "import os, urllib.request; port = os.environ.get('PORT', '8000'); urllib.request.urlopen(f'http://127.0.0.1:{port}/api/health')"

CMD ["sh", "-c", "python -m src.pipeline.daily_pipeline --mock && exec uvicorn src.api.app:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1 --limit-concurrency 16"]
