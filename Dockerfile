# Fraud detection prediction API.
#
# Build (after training a model, so that models/ contains a version):
#     docker build -t fraud-detection-api .
# Run:
#     docker run --rm -p 8000:8000 -e FRAUD_API_KEY=change-me fraud-detection-api
#
# To keep model files out of the image, mount them instead:
#     docker run --rm -p 8000:8000 -v "$(pwd)/models:/app/models:ro" fraud-detection-api

# Same Python version the model was trained with (see metadata.json).
FROM python:3.14-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

# libgomp1: OpenMP runtime required by XGBoost.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements-api.txt .
RUN pip install -r requirements-api.txt

COPY configs/ configs/
COPY src/ src/
COPY models/ models/

# Run as an unprivileged user; it only needs to write logs.
RUN useradd --create-home appuser \
    && mkdir -p /app/logs \
    && chown -R appuser /app/logs
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3).status == 200 else 1)"

CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
