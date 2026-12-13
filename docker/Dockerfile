# One image for both services; docker-compose.yml picks the command.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/app/.cache/huggingface

WORKDIR /app

# CPU-only torch first: keeps the image ~2 GB smaller than the default CUDA wheel.
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt ./
COPY etl/requirements.txt etl/
RUN pip install -r requirements.txt

COPY ai/ ai/
COPY backend/ backend/
COPY etl/ etl/
COPY frontend/ frontend/
COPY scripts/ scripts/
COPY .streamlit/ .streamlit/

RUN useradd --create-home --uid 1000 app && mkdir -p data .cache && chown -R app:app /app
USER app

EXPOSE 8000 8501
CMD ["uvicorn", "backend.app.main:app", "--host", "0.0.0.0", "--port", "8000"]
