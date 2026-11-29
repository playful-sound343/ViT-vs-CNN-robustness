# syntax=docker/dockerfile:1.7
FROM python:3.12-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /srv

# CPU-only PyTorch: the image is ~1.8 GB instead of 6+ GB with the CUDA build.
# torchvision (needed by timm) must come from the same index, or PyPI's CUDA build replaces it.
ARG TORCH_VERSION=2.15.0
ARG TORCHVISION_VERSION=0.29.2
RUN pip install "torch==${TORCH_VERSION}" "torchvision==${TORCHVISION_VERSION}" \
      --index-url https://download.pytorch.org/whl/cpu

COPY requirements-api.txt .
RUN pip install -r requirements-api.txt

COPY robustness/__init__.py robustness/sentinel2.py robustness/
COPY app/ app/
COPY alembic/ alembic/
COPY alembic.ini .
COPY results/per_seed_results.csv results/final_stats.csv results/
COPY samples/ samples/

RUN useradd --uid 10001 --no-create-home --shell /usr/sbin/nologin api \
    && mkdir -p /models && chown api /models
USER api

ENV MODEL_DIR=/models
EXPOSE 8000

HEALTHCHECK --interval=15s --timeout=3s --start-period=60s --retries=3 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2).status == 200 else 1)"

CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000} --workers ${WEB_CONCURRENCY:-1} --proxy-headers"]
