FROM python:3.11-slim
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 GCO_HOME=/app
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 curl && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY pyproject.toml ./
COPY src ./src
COPY config ./config
COPY dashboard ./dashboard
COPY docs ./docs
RUN pip install -e . && mkdir -p models results data/raw
EXPOSE 8000 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s CMD curl -fs http://localhost:8000/health || exit 1
CMD ["python", "-m", "greencloudops.cli", "serve", "--port", "8000"]
