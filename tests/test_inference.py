import json

import numpy as np
import torch

from plant_disease.inference import load_model, predict_image
from plant_disease.model import build_model


def _make_artifacts(tmp_path):
    model = build_model(3, arch="mobilenet_v3_small", pretrained=False)
    torch.save(model.state_dict(), tmp_path / "plant_model.pt")
    meta = {
        "arch": "mobilenet_v3_small",
        "num_classes": 3,
        "classes": ["Apple___healthy", "Apple___scab", "Tomato___healthy"],
        "image_size": 64,
        "mean": [0.485, 0.456, 0.406],
        "std": [0.229, 0.224, 0.225],
    }
    (tmp_path / "model_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    return meta


def test_load_model_eval_mode(tmp_path):
    meta = _make_artifacts(tmp_path)
    model, loaded = load_model(tmp_path)
    assert not model.training
    assert loaded["num_classes"] == 3
    assert meta["arch"] == loaded["arch"]


def test_predict_image(tmp_path):
    _make_artifacts(tmp_path)
    model, meta = load_model(tmp_path)

    image = np.random.default_rng(0).integers(0, 255, (48, 48, 3), dtype=np.uint8)
    label, confidence, probs = predict_image(model, image, meta)

    assert label in meta["classes"]
    assert 0.0 <= confidence <= 1.0
    assert probs.shape == (3,)
    assert abs(float(probs.sum()) - 1.0) < 1e-4
