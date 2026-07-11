"""Model construction and checkpoint I/O."""

import os
from pathlib import Path
from typing import Any

import torch
import torchvision
from torch import nn
from torchvision import models

from flower_classifier.data import NUM_CLASSES

ARCHS = ("mobilenet_v3_small", "resnet18")


def build_model(
    arch: str = "mobilenet_v3_small",
    dropout: float = 0.2,
    num_classes: int = NUM_CLASSES,
    pretrained: bool = True,
) -> nn.Module:
    """Build a frozen pretrained backbone with a fresh trainable head.

    `pretrained=False` skips the weight download — used when restoring from a
    checkpoint (weights get overwritten anyway) and in tests.
    """
    if arch == "mobilenet_v3_small":
        weights = models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        model = models.mobilenet_v3_small(weights=weights)
        in_features = model.classifier[3].in_features
        _freeze(model)
        model.classifier[3] = nn.Sequential(
            nn.Dropout(dropout), nn.Linear(in_features, num_classes)
        )
    elif arch == "resnet18":
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        model = models.resnet18(weights=weights)
        in_features = model.fc.in_features
        _freeze(model)
        model.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(in_features, num_classes))
    else:
        raise ValueError(f"Unknown architecture {arch!r}; choose from {ARCHS}")
    return model


def _freeze(model: nn.Module) -> None:
    for param in model.parameters():
        param.requires_grad = False


def trainable_parameters(model: nn.Module):
    return (p for p in model.parameters() if p.requires_grad)


def save_checkpoint(path: str | Path, model: nn.Module, meta: dict[str, Any]) -> None:
    """Save weights plus plain-value metadata — never pickled modules.

    Optimizer state is deliberately excluded: this is a deployment artifact,
    not a resume-training artifact.
    """
    payload = {
        "state_dict": model.state_dict(),
        # str() matters: torch.__version__ is a TorchVersion object, which
        # weights_only=True refuses to unpickle.
        "torch_version": str(torch.__version__),
        "torchvision_version": str(torchvision.__version__),
        **meta,
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def resolve_checkpoint() -> Path | None:
    """Find the checkpoint to serve, or None if none has been trained yet.

    An explicit MODEL_DIR env var wins; otherwise the default training output
    location models/checkpoint.pt is used.
    """
    model_dir = os.environ.get("MODEL_DIR", "models")
    checkpoint = Path(model_dir) / "checkpoint.pt"
    return checkpoint if checkpoint.is_file() else None


def load_checkpoint(path: str | Path) -> tuple[nn.Module, dict[str, Any]]:
    """Rebuild the model from a checkpoint; returns (model, metadata).

    `weights_only=True` restricts unpickling to tensors and primitives, so an
    untrusted checkpoint file cannot execute code on load.
    """
    payload = torch.load(path, map_location="cpu", weights_only=True)
    state_dict = payload.pop("state_dict")
    model = build_model(
        arch=payload["arch"],
        dropout=payload.get("dropout", 0.2),
        num_classes=payload.get("num_classes", NUM_CLASSES),
        pretrained=False,
    )
    model.load_state_dict(state_dict)
    model.eval()
    return model, payload
