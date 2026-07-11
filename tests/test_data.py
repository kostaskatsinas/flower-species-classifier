import torch

from flower_classifier.data import NUM_CLASSES, get_class_names, get_eval_transforms


def test_eval_transform_output(synthetic_image):
    tensor = get_eval_transforms()(synthetic_image)
    assert tensor.shape == (3, 224, 224)
    assert tensor.dtype == torch.float32
    # Normalized output should be roughly centered, not raw 0-255 pixels.
    assert tensor.abs().max() < 10


def test_class_names_mapping():
    names = get_class_names()
    assert len(names) == NUM_CLASSES
    assert len(set(names)) == NUM_CLASSES
    # torchvision label i corresponds to original Oxford class i + 1
    assert names[0] == "pink primrose"
    assert names[20] == "fire lily"
    assert names[101] == "blackberry lily"
