from pathlib import Path

from flower_classifier.model import build_model, resolve_checkpoint, save_checkpoint


def _touch_checkpoint(directory: Path) -> Path:
    model = build_model(pretrained=False)
    path = directory / "checkpoint.pt"
    save_checkpoint(path, model, meta={"arch": "mobilenet_v3_small"})
    return path


def test_resolve_defaults_to_models_dir(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("MODEL_DIR", raising=False)
    assert resolve_checkpoint() is None

    _touch_checkpoint(tmp_path / "models")
    assert resolve_checkpoint() == Path("models/checkpoint.pt")


def test_resolve_honors_model_dir_env(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _touch_checkpoint(tmp_path / "models")
    custom = _touch_checkpoint(tmp_path / "custom")

    monkeypatch.setenv("MODEL_DIR", str(tmp_path / "custom"))
    assert resolve_checkpoint() == custom

    # An explicit MODEL_DIR without a checkpoint must not fall back silently.
    monkeypatch.setenv("MODEL_DIR", str(tmp_path / "nowhere"))
    assert resolve_checkpoint() is None
