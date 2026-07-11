"""Train the flower classifier.

Usage:
    python -m flower_classifier.train [--arch mobilenet_v3_small] [--epochs 3] ...
"""

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
from torch import nn, optim
from torch.utils.data import DataLoader

from flower_classifier.data import get_dataloaders, make_fake_dataloaders
from flower_classifier.model import ARCHS, build_model, save_checkpoint, trainable_parameters


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a transfer-learning flower classifier on Oxford Flowers-102."
    )
    parser.add_argument("--arch", choices=ARCHS, default="mobilenet_v3_small",
                        help="pretrained backbone (default: %(default)s)")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-dir", default="data",
                        help="where the dataset is downloaded (default: %(default)s)")
    parser.add_argument("--output-dir", default="models",
                        help="where checkpoint.pt and metrics.json are written")
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--device", choices=("auto", "cuda", "mps", "cpu"), default="auto")
    parser.add_argument("--eval-test", action="store_true",
                        help="also evaluate on the 6,149-image test split after training")
    parser.add_argument("--limit-train-batches", type=int, default=0,
                        help="cap batches per epoch, 0 = no cap (for smoke tests)")
    parser.add_argument("--fake-data", action="store_true",
                        help="train on synthetic tensors, no download (for tests/CI)")
    return parser.parse_args(argv)


def resolve_device(choice: str) -> torch.device:
    if choice != "auto":
        return torch.device(choice)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, criterion: nn.Module,
             device: torch.device) -> tuple[float, float]:
    """Return (mean loss, accuracy) over a loader."""
    model.eval()
    total_loss, correct, seen = 0.0, 0, 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        logits = model(images)
        total_loss += criterion(logits, labels).item() * labels.size(0)
        correct += (logits.argmax(dim=1) == labels).sum().item()
        seen += labels.size(0)
    return total_loss / seen, correct / seen


def train_one_epoch(model: nn.Module, loader: DataLoader, criterion: nn.Module,
                    optimizer: optim.Optimizer, device: torch.device,
                    limit_batches: int = 0) -> float:
    model.train()
    total_loss, seen = 0.0, 0
    for batch_idx, (images, labels) in enumerate(loader, start=1):
        if limit_batches and batch_idx > limit_batches:
            break
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        loss = criterion(model(images), labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * labels.size(0)
        seen += labels.size(0)
        if batch_idx % 10 == 0:
            print(f"  batch {batch_idx}/{len(loader)} | loss {loss.item():.3f}", flush=True)
    return total_loss / max(seen, 1)


def main(argv: list[str] | None = None) -> Path:
    args = parse_args(argv)
    torch.manual_seed(args.seed)
    device = resolve_device(args.device)
    output_dir = Path(args.output_dir)
    checkpoint_path = output_dir / "checkpoint.pt"

    print(f"Device: {device}", flush=True)
    if args.fake_data:
        loaders = make_fake_dataloaders(batch_size=args.batch_size)
    else:
        print("Preparing Oxford Flowers-102 (downloads ~345 MB on first run)...", flush=True)
        loaders = get_dataloaders(
            data_dir=args.data_dir,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            include_test=args.eval_test,
        )

    model = build_model(arch=args.arch, dropout=args.dropout,
                        pretrained=not args.fake_data).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(trainable_parameters(model), lr=args.lr)

    history: list[dict] = []
    best_val_acc = -1.0
    started = time.time()

    for epoch in range(1, args.epochs + 1):
        print(f"Epoch {epoch}/{args.epochs}", flush=True)
        epoch_start = time.time()
        train_loss = train_one_epoch(model, loaders["train"], criterion, optimizer,
                                     device, args.limit_train_batches)
        val_loss, val_acc = evaluate(model, loaders["val"], criterion, device)
        elapsed = time.time() - epoch_start
        history.append({"epoch": epoch, "train_loss": round(train_loss, 4),
                        "val_loss": round(val_loss, 4), "val_accuracy": round(val_acc, 4),
                        "seconds": round(elapsed, 1)})
        print(f"Epoch {epoch}/{args.epochs} | train_loss {train_loss:.3f} | "
              f"val_loss {val_loss:.3f} | val_acc {val_acc:.3f} | {elapsed:.0f}s", flush=True)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            save_checkpoint(checkpoint_path, model, meta={
                "arch": args.arch,
                "num_classes": 102,
                "dropout": args.dropout,
                "epochs": args.epochs,
                "best_epoch": epoch,
                "lr": args.lr,
                "batch_size": args.batch_size,
                "val_accuracy": round(val_acc, 4),
                "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            })
            print(f"  new best (val_acc {val_acc:.3f}) -> saved {checkpoint_path}", flush=True)

    test_acc = None
    if args.eval_test and "test" in loaders:
        print("Evaluating on the test split...", flush=True)
        _, test_acc = evaluate(model, loaders["test"], criterion, device)
        print(f"Test accuracy: {test_acc:.3f}", flush=True)

    total_seconds = time.time() - started
    metrics = {
        "arch": args.arch,
        "epochs": args.epochs,
        "lr": args.lr,
        "batch_size": args.batch_size,
        "dropout": args.dropout,
        "seed": args.seed,
        "device": str(device),
        "best_val_accuracy": round(best_val_acc, 4),
        "test_accuracy": round(test_acc, 4) if test_acc is not None else None,
        "total_seconds": round(total_seconds, 1),
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "history": history,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))

    print(f"\nDone in {total_seconds / 60:.1f} min | best val_acc {best_val_acc:.3f}\n"
          f"Checkpoint: {checkpoint_path}\nMetrics:    {output_dir / 'metrics.json'}", flush=True)
    return checkpoint_path


if __name__ == "__main__":
    main()
