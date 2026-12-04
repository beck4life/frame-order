FROM python:3.11-slim AS builder
WORKDIR /build
COPY requirements-build.txt ./
RUN pip install --no-cache-dir -r requirements-build.txt
COPY scripts/export_models.py ./scripts/export_models.py
RUN python scripts/export_models.py --output-dir /models

FROM python:3.11-slim AS runtime
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    ORT_LOGGING_LEVEL=3 \
    FRAME_ORDER_MODELS_DIR=/app/models
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt
COPY --from=builder /models ./models
COPY src ./src
CMD ["python", "-m", "src.main", "/frames"]
