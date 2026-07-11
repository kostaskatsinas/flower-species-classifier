#!/usr/bin/env bash
# One-command demo: build the image, train a model if needed, open the app.
set -euo pipefail

URL="http://localhost:8501"

if ! command -v docker >/dev/null 2>&1; then
    echo "Error: docker is not installed. Get it at https://docs.docker.com/get-docker/" >&2
    exit 1
fi
if ! docker compose version >/dev/null 2>&1; then
    echo "Error: 'docker compose' is not available. Install Docker Desktop or the compose plugin." >&2
    exit 1
fi

echo "Building and starting (first run trains a model: ~10-25 min on CPU)..."
docker compose up --build -d

echo "Streaming container logs while waiting for the app (Ctrl+C only stops the logs)..."
docker compose logs -f &
LOGS_PID=$!
trap 'kill "$LOGS_PID" 2>/dev/null || true' EXIT

# Generous timeout: the first run includes the dataset download and training.
for _ in $(seq 1 360); do
    if curl -sf "$URL/_stcore/health" >/dev/null 2>&1; then
        kill "$LOGS_PID" 2>/dev/null || true
        echo ""
        echo "App is ready: $URL"
        if command -v open >/dev/null 2>&1; then open "$URL"
        elif command -v xdg-open >/dev/null 2>&1; then xdg-open "$URL"
        fi
        exit 0
    fi
    sleep 10
done

echo "Timed out waiting for the app. Check the logs: docker compose logs -f" >&2
exit 1
