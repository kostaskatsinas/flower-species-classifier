# 🌸 Flower Classifier — end-to-end ML project

A production-style image classifier: a PyTorch transfer-learning model trained on
[Oxford Flowers-102](https://www.robots.ox.ac.uk/~vgg/data/flowers/102/), packaged as an
installable Python library, trained and served with a single Docker command, and exposed as a
Streamlit web app where you upload a flower photo and get top-k predictions.

## Quickstart

Requirements: [Docker](https://docs.docker.com/get-docker/) with the compose plugin.

```bash
git clone https://github.com/kostaskatsinas/flower-species-classifier.git
cd flower-species-classifier
./run.sh
```

`run.sh` builds the image, **trains a model** (first run only: downloads the dataset ~345 MB and
trains on CPU, expect ~10–25 minutes), then opens the app at <http://localhost:8501> where you
upload a flower photo and get predictions. Later runs reuse your saved model and start in
seconds.

On **Windows** (or without the script), the equivalent is:

```bash
docker compose up --build
# then open http://localhost:8501 once training finishes
```

- The trained checkpoint is saved to `./models/checkpoint.pt` on your machine (volume mount), so
  it survives container rebuilds.
- To retrain: `TRAIN=1 docker compose up`, or delete `models/checkpoint.pt` and restart.
- Training options: `TRAIN=1 TRAIN_EPOCHS=10 TRAIN_ARCH=resnet18 docker compose up --build`
- The app's sidebar model card shows the serving model's architecture, accuracy, and training
  curves.

## What this project demonstrates

- **Transfer learning in PyTorch** — frozen pretrained backbone (MobileNetV3-Small or ResNet18)
  with a custom classification head, trained CPU-friendly by design.
- **Clean Python packaging** — an installable `flower_classifier` package (`src/` layout,
  `pyproject.toml`) shared by the training CLI, the predict CLI, and the web app.
- **Reproducible Docker builds** — CPU-only PyTorch wheels (~1.5 GB image instead of 8+ GB CUDA),
  layer-cached dependencies, container healthcheck, and a non-root runtime (the entrypoint starts
  as root only to fix bind-mount ownership, then drops to an unprivileged user via `gosu`).
- **Train-then-serve orchestration** — the container trains a model on first start and serves it
  with Streamlit afterwards; artifacts persist on the host via volume mounts.
- **Safe model artifacts** — checkpoints are `state_dict` + plain metadata, loaded with
  `torch.load(..., weights_only=True)`; no pickled code objects.
- **Tests + CI** — fast, network-free pytest suite and a GitHub Actions lint/test workflow.

## How it works

```
├── run.sh                        # one-command demo (build → train if needed → open app)
├── docker-compose.yml            # service definition, port 8501, ./models + ./data volumes
├── Dockerfile                    # python:3.12-slim + CPU torch wheels
├── docker/entrypoint.sh          # train-if-no-checkpoint, then launch Streamlit
├── src/flower_classifier/
│   ├── data.py                   # Flowers-102 datasets, transforms, class-name mapping
│   ├── model.py                  # backbone registry, checkpoint save/load/resolve
│   ├── train.py                  # training CLI (python -m flower_classifier.train)
│   ├── predict.py                # inference helpers + CLI
│   └── assets/cat_to_name.json   # the 102 flower names
├── app/streamlit_app.py          # web app: upload image → top-k predictions
└── tests/                        # pytest suite (no downloads needed)
```

Flow: `train.py` downloads the dataset, fine-tunes the classification head, and writes
`models/checkpoint.pt` plus `models/metrics.json`. The Streamlit app loads that checkpoint,
preprocesses the uploaded photo with the **same transform pipeline used at evaluation time**, and
shows the top-k species with probabilities plus a model card (architecture, accuracy, training
curves).

## Dataset

[Oxford Flowers-102](https://www.robots.ox.ac.uk/~vgg/data/flowers/102/): 102 flower species,
auto-downloaded via `torchvision.datasets.Flowers102` into `./data` (gitignored).

A quirk worth knowing: the official splits are inverted relative to most datasets — **train and
validation have only 1,020 images each** (10 per class) while **test has 6,149**. This project
trains on the canonical small train split, which is exactly what makes CPU training take minutes
instead of hours, and validates each epoch on the val split. The large test split is only
evaluated when you pass `--eval-test`.

## Model & results

Default backbone is **MobileNetV3-Small**: with a frozen backbone, training time is dominated by
forward passes, and at ~0.06 GFLOPs/image it is roughly 30× cheaper than ResNet18 — ideal for the
"train inside Docker on a laptop CPU" demo. The final classifier layer is replaced with
`Dropout → Linear(102)` and only that head is trained (Adam, cross-entropy on logits).

With the 3-epoch default you can expect validation accuracy in the **~75–85%** range (102
classes, so random chance is under 1%). Your exact numbers are written to `models/metrics.json`
after training and shown live in the app's sidebar model card, together with the training
curves. For higher accuracy, train longer and/or switch backbone:
`TRAIN=1 TRAIN_EPOCHS=10 TRAIN_ARCH=resnet18 docker compose up --build`.

## Configuration

Docker (environment variables, e.g. `TRAIN_EPOCHS=10 docker compose up --build`):

| Variable | Default | Meaning |
|---|---|---|
| `TRAIN` | `0` | `1` = force retraining on startup even if a checkpoint already exists |
| `TRAIN_EPOCHS` | `3` | epochs when training |
| `TRAIN_ARCH` | `mobilenet_v3_small` | backbone: `mobilenet_v3_small` or `resnet18` |

Training CLI (`python -m flower_classifier.train --help`):

| Flag | Default | Meaning |
|---|---|---|
| `--arch` | `mobilenet_v3_small` | backbone architecture |
| `--epochs` | `3` | training epochs |
| `--lr` | `1e-3` | Adam learning rate |
| `--batch-size` | `32` | batch size |
| `--dropout` | `0.2` | dropout in the classification head |
| `--device` | `auto` | `auto` picks cuda → mps → cpu |
| `--data-dir` | `data` | dataset download location |
| `--output-dir` | `models` | where checkpoint.pt / metrics.json are written |
| `--eval-test` | off | also evaluate the 6,149-image test split |
| `--seed` | `42` | random seed |

## Local development (without Docker)

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch==2.13.0 torchvision==0.28.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
pip install --no-deps -e . && pip install -r requirements-dev.txt

python -m flower_classifier.train                      # train
python -m flower_classifier.predict my_flower.jpg      # CLI prediction
streamlit run app/streamlit_app.py                     # web app

pytest        # tests (fast, no dataset download)
ruff check    # lint
```

## Design decisions

- **Checkpoint = weights + metadata only.** No pickled `nn.Module` objects; loading uses
  `weights_only=True`, so a checkpoint file can never execute code. The model is rebuilt from the
  recorded architecture name and the weights are loaded into it.
- **CPU-only torch wheels** in Docker and CI: an order of magnitude smaller than CUDA builds, and
  this project is deliberately sized so a CPU is enough.
- **One validation pass per epoch** (instead of mid-epoch eval loops): simpler, faster, and the
  best-validation-accuracy checkpoint is the one that gets saved.
- **Shared preprocessing**: training, CLI inference, and the web app all import the same
  `get_eval_transforms()`, eliminating train/serve skew.

## Project history

This project originated as a Udacity "AI Programming with Python" capstone (flower classifier
notebook + CLI scripts) and was refactored into the packaged, Dockerized app you see here; the
original version is preserved in git history.

## Acknowledgments & license

- Dataset: Nilsback, M-E. and Zisserman, A., *Automated flower classification over a large number
  of classes* (2008) — Oxford Flowers-102.
- Open source, available for educational and research purposes (MIT).
