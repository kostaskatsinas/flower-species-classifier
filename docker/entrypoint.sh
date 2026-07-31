#!/usr/bin/env bash
# Train a model if none exists yet (or TRAIN=1 forces a retrain), then serve
# the Streamlit app.
set -euo pipefail

MODEL_DIR="${MODEL_DIR:-/app/models}"
DATA_DIR="${DATA_DIR:-/app/data}"
APP_USER="${APP_USER:-appuser}"
CHECKPOINT="$MODEL_DIR/checkpoint.pt"

# The ./models and ./data bind mounts are owned by whoever created them on the
# host — often root (Docker auto-creates missing mount sources as root), or a
# user whose UID differs from the container's non-root user. Either way the app
# user can't write the dataset or checkpoint into them, which fails training
# with "PermissionError: [Errno 13] Permission denied". When the container
# starts as root, take ownership of the mounts and re-exec as the app user so
# the rest of this script (and all application code) runs non-root.
if [ "$(id -u)" = "0" ]; then
    mkdir -p "$MODEL_DIR" "$DATA_DIR"
    chown -R "$APP_USER:$APP_USER" "$MODEL_DIR" "$DATA_DIR"
    exec gosu "$APP_USER" "$0" "$@"
fi

if [ "${TRAIN:-0}" = "1" ] || [ ! -f "$CHECKPOINT" ]; then
    echo "Training a model (downloads the dataset ~345 MB on first run; ~10-25 min on CPU)."
    python -m flower_classifier.train \
        --arch "${TRAIN_ARCH:-mobilenet_v3_small}" \
        --epochs "${TRAIN_EPOCHS:-3}" \
        --data-dir "$DATA_DIR" \
        --output-dir "$MODEL_DIR"
else
    echo "Found existing checkpoint at $CHECKPOINT — skipping training."
    echo "(To retrain: TRAIN=1 docker compose up, or delete models/checkpoint.pt)"
fi

echo "Starting the app at http://localhost:8501"
exec streamlit run app/streamlit_app.py \
    --server.address=0.0.0.0 \
    --server.port=8501 \
    --server.headless=true
