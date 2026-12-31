FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    COAT_DATA_DIR=/workspace/data \
    COAT_RESULTS_DIR=/workspace/results \
    COAT_MODELS_DIR=/workspace/models

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    git \
    libgomp1 \
    postgresql-client \
    swig \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace
COPY pyproject.toml requirements.txt requirements-baselines.txt ./
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt -r requirements-baselines.txt

COPY configs ./configs
COPY sql ./sql
COPY coat ./coat
COPY scripts ./scripts
COPY data ./data
COPY README.md REPRODUCIBILITY.md LICENSE ./
RUN pip install --no-cache-dir -e . --no-deps

RUN chmod +x scripts/*.sh
CMD ["bash", "scripts/smoke_test.sh"]
