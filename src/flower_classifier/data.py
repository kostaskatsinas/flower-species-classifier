"""Dataset, transforms, and class-name mapping for Oxford Flowers-102."""

import json
from importlib import resources
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

NUM_CLASSES = 102
IMAGE_SIZE = 224
RESIZE_SIZE = 256
# ImageNet statistics — required by the pretrained backbones.
NORM_MEAN = [0.485, 0.456, 0.406]
NORM_STD = [0.229, 0.224, 0.225]


def get_train_transforms() -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.RandomRotation(30),
            transforms.RandomResizedCrop(IMAGE_SIZE),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(NORM_MEAN, NORM_STD),
        ]
    )


def get_eval_transforms() -> transforms.Compose:
    """Deterministic preprocessing shared by validation, testing, and inference.

    The Streamlit app and the predict CLI use this same pipeline, so serving
    can never drift from how the model was evaluated.
    """
    return transforms.Compose(
        [
            transforms.Resize(RESIZE_SIZE),
            transforms.CenterCrop(IMAGE_SIZE),
            transforms.ToTensor(),
            transforms.Normalize(NORM_MEAN, NORM_STD),
        ]
    )


def get_dataloaders(
    data_dir: str | Path = "data",
    batch_size: int = 32,
    num_workers: int = 2,
    include_test: bool = False,
) -> dict[str, DataLoader]:
    """Build DataLoaders for Flowers-102, downloading the dataset if needed.

    Note the unusual official splits of this dataset: "train" and "val" hold
    1,020 images each (10 per class) while "test" holds 6,149. We train on the
    canonical small train split — that is what keeps CPU training fast — and
    only touch the large test split when explicitly asked.
    """
    loaders = {
        "train": DataLoader(
            datasets.Flowers102(
                root=data_dir, split="train", transform=get_train_transforms(), download=True
            ),
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
        ),
        "val": DataLoader(
            datasets.Flowers102(
                root=data_dir, split="val", transform=get_eval_transforms(), download=True
            ),
            batch_size=batch_size,
            num_workers=num_workers,
        ),
    }
    if include_test:
        loaders["test"] = DataLoader(
            datasets.Flowers102(
                root=data_dir, split="test", transform=get_eval_transforms(), download=True
            ),
            batch_size=batch_size,
            num_workers=num_workers,
        )
    return loaders


def get_class_names() -> list[str]:
    """Return the 102 flower names indexed by torchvision label (0-101).

    The bundled mapping is keyed by the original Oxford class ids "1"-"102",
    while torchvision's Flowers102 yields labels 0-101 with label i mapping to
    original class i + 1 — the shift is handled here.
    """
    try:
        raw = resources.files("flower_classifier.assets").joinpath("cat_to_name.json").read_text()
        mapping = json.loads(raw)
        return [mapping[str(i + 1)] for i in range(NUM_CLASSES)]
    except (FileNotFoundError, KeyError, json.JSONDecodeError):
        return [f"class {i}" for i in range(NUM_CLASSES)]


def make_fake_dataloaders(batch_size: int = 8, num_batches: int = 4) -> dict[str, DataLoader]:
    """Tiny synthetic loaders shaped like the real ones, for tests and CI."""
    images = torch.randn(batch_size * num_batches, 3, IMAGE_SIZE, IMAGE_SIZE)
    labels = torch.randint(0, NUM_CLASSES, (batch_size * num_batches,))
    dataset = torch.utils.data.TensorDataset(images, labels)
    return {
        "train": DataLoader(dataset, batch_size=batch_size, shuffle=True),
        "val": DataLoader(dataset, batch_size=batch_size),
    }
