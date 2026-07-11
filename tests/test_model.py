import pytest
import torch

from flower_classifier.model import ARCHS, build_model, load_checkpoint, save_checkpoint


@pytest.mark.parametrize("arch", ARCHS)
def test_build_model_output_shape_and_freezing(arch):
    model = build_model(arch=arch, pretrained=False)
    logits = model(torch.randn(2, 3, 224, 224))
    assert logits.shape == (2, 102)

    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    frozen = [n for n, p in model.named_parameters() if not p.requires_grad]
    assert trainable, "the new head must be trainable"
    assert frozen, "the backbone must be frozen"
    head_attr = "classifier" if arch == "mobilenet_v3_small" else "fc"
    assert all(name.startswith(head_attr) for name in trainable)


def test_checkpoint_round_trip(tmp_path):
    model = build_model(arch="mobilenet_v3_small", pretrained=False)
    model.eval()
    path = tmp_path / "checkpoint.pt"
    save_checkpoint(path, model, meta={"arch": "mobilenet_v3_small", "dropout": 0.2,
                                       "num_classes": 102, "val_accuracy": 0.5})

    restored, meta = load_checkpoint(path)
    assert meta["arch"] == "mobilenet_v3_small"
    assert meta["val_accuracy"] == 0.5

    x = torch.randn(1, 3, 224, 224)
    with torch.no_grad():
        assert torch.allclose(model(x), restored(x))


def test_build_model_rejects_unknown_arch():
    with pytest.raises(ValueError):
        build_model(arch="alexnet")
