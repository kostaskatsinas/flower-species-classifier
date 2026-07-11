"""Inference helpers plus a small CLI.

Usage:
    python -m flower_classifier.predict path/to/image.jpg [--checkpoint models/checkpoint.pt]
"""

import argparse

import torch
from PIL import Image
from torch import nn

from flower_classifier.data import get_class_names, get_eval_transforms
from flower_classifier.model import load_checkpoint, resolve_checkpoint


def preprocess_image(image: Image.Image) -> torch.Tensor:
    """PIL image -> normalized (1, 3, 224, 224) batch tensor."""
    tensor = get_eval_transforms()(image.convert("RGB"))
    return tensor.unsqueeze(0)


@torch.no_grad()
def predict_topk(
    model: nn.Module,
    image: Image.Image,
    class_names: list[str],
    k: int = 5,
) -> list[tuple[str, float]]:
    """Return the top-k (flower name, probability) pairs, best first."""
    model.eval()
    logits = model(preprocess_image(image))
    probs = torch.softmax(logits, dim=1).squeeze(0)
    top_probs, top_idx = probs.topk(min(k, len(class_names)))
    return [
        (class_names[i], p)
        for i, p in zip(top_idx.tolist(), top_probs.tolist(), strict=True)
    ]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Classify a flower image.")
    parser.add_argument("image_path", help="path to a .jpg/.png image")
    parser.add_argument("--checkpoint", default=None,
                        help="checkpoint path (default: models/checkpoint.pt)")
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args(argv)

    checkpoint = args.checkpoint or resolve_checkpoint()
    if checkpoint is None:
        raise SystemExit("No checkpoint found. Train one first: python -m flower_classifier.train")

    model, meta = load_checkpoint(checkpoint)
    image = Image.open(args.image_path)
    results = predict_topk(model, image, get_class_names(), k=args.top_k)

    print(f"Model: {meta.get('arch')} (val_acc {meta.get('val_accuracy')})")
    for rank, (name, prob) in enumerate(results, start=1):
        print(f"{rank}. {name}: {prob:.1%}")


if __name__ == "__main__":
    main()
