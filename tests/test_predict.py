import json

from flower_classifier.data import get_class_names
from flower_classifier.model import build_model
from flower_classifier.predict import predict_topk
from flower_classifier.train import main as train_main


def test_predict_topk(synthetic_image):
    model = build_model(pretrained=False)
    results = predict_topk(model, synthetic_image, get_class_names(), k=5)

    assert len(results) == 5
    names = [name for name, _ in results]
    probs = [prob for _, prob in results]
    assert all(isinstance(name, str) for name in names)
    assert probs == sorted(probs, reverse=True)
    assert 0 < sum(probs) <= 1.0 + 1e-6


def test_train_smoke_writes_artifacts(tmp_path):
    checkpoint = train_main([
        "--fake-data", "--epochs", "1", "--limit-train-batches", "2",
        "--batch-size", "4", "--device", "cpu",
        "--output-dir", str(tmp_path),
    ])
    assert checkpoint.exists()
    metrics = json.loads((tmp_path / "metrics.json").read_text())
    assert metrics["epochs"] == 1
    assert len(metrics["history"]) == 1
