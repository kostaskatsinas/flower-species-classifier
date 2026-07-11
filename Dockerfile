FROM python:3.12-slim

WORKDIR /app

# curl is needed for the container healthcheck
RUN apt-get update && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/*

# CPU-only PyTorch wheels keep the image ~1.5 GB instead of the 8+ GB CUDA build.
# Installed from the dedicated index FIRST so pip can never fall back to the
# CUDA-bundled PyPI build; the second install sees torch already satisfied.
COPY requirements.txt .
RUN pip install --no-cache-dir torch==2.13.0 torchvision==0.28.0 \
        --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements.txt

COPY pyproject.toml .
COPY src/ src/
COPY app/ app/
COPY docker/entrypoint.sh docker/entrypoint.sh
RUN pip install --no-cache-dir --no-deps -e . && chmod +x docker/entrypoint.sh

RUN useradd --create-home appuser \
    && mkdir -p /app/data /app/models \
    && chown -R appuser:appuser /app
USER appuser

ENV MODEL_DIR=/app/models \
    DATA_DIR=/app/data

EXPOSE 8501

HEALTHCHECK --interval=15s --timeout=5s --start-period=30m --retries=3 \
    CMD curl -sf http://localhost:8501/_stcore/health || exit 1

ENTRYPOINT ["docker/entrypoint.sh"]
