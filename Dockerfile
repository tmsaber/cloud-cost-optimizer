FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY pyproject.toml ./
COPY config/ ./config/
COPY src/ ./src/
COPY app/ ./app/
COPY models/production/sarimax_cpu_model.pkl ./models/production/sarimax_cpu_model.pkl
COPY model_registry/registry.json ./model_registry/registry.json
COPY model_registry/versions/v0001_sarimax.pkl ./model_registry/versions/v0001_sarimax.pkl

RUN mkdir -p /app/data/raw /app/data/processed /app/data/predictions /app/mlruns /app/logs \
    && useradd --create-home --shell /bin/bash appuser \
    && chown -R appuser:appuser /app

USER appuser

EXPOSE 8501

CMD ["python", "-m", "src.pipeline.daily_pipeline", "--mock"]
