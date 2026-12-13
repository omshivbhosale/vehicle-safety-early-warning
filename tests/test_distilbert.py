import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")

from models.classifier.distilbert_multilabel import pick_device


def test_pick_device_returns_known_name():
    assert pick_device() in {"mps", "cuda", "cpu"}
