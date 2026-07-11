#!/usr/bin/env bash
# Train a model if none exists yet (or TRAIN=1 forces a retrain), then serve
# the Streamlit app.
set -euo pipefail

MODEL_DIR="${MODEL_DIR:-/app/models}"
DATA_DIR="${DATA_DIR:-/app/data}"
CHECKPOINT="$MODEL_DIR/checkpoint.pt"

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
