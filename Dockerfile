FROM python:3.12-slim

WORKDIR /app

# curl is needed for the container healthcheck; gosu lets the entrypoint fix
# bind-mount ownership as root and then drop privileges to the non-root user.
RUN apt-get update && apt-get install -y --no-install-recommends curl gosu \
    && rm -rf /var/lib/apt/lists/*

# CPU-only PyTorch wheels keep the image ~1.5 GB instead of the 8+ GB CUDA build.
# Installed from the dedicated index FIRST so pip can never fall back to the
# CUDA-bundled PyPI build; the second install sees torch already satisfied.
# This layer stays ABOVE `COPY requirements.txt` so editing the requirements does
# not invalidate it — otherwise every dependency tweak re-downloads ~191 MB.
RUN pip install --no-cache-dir torch==2.13.0 torchvision==0.28.0 \
        --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY pyproject.toml .
COPY src/ src/
COPY app/ app/
COPY docker/entrypoint.sh docker/entrypoint.sh
RUN pip install --no-cache-dir --no-deps -e . && chmod +x docker/entrypoint.sh

# The non-root user the app actually runs as. The container itself starts as
# root so the entrypoint can chown the ./data and ./models bind mounts (whose
# host ownership we can't predict), then drops to appuser via gosu before
# running any application code — so runtime stays non-root.
RUN useradd --create-home appuser \
    && mkdir -p /app/data /app/models \
    && chown -R appuser:appuser /app

ENV MODEL_DIR=/app/models \
    DATA_DIR=/app/data \
    APP_USER=appuser

EXPOSE 8501

HEALTHCHECK --interval=15s --timeout=5s --start-period=30m --retries=3 \
    CMD curl -sf http://localhost:8501/_stcore/health || exit 1

ENTRYPOINT ["docker/entrypoint.sh"]
