import torch

from plant_disease.model import (
    build_model,
    freeze_backbone,
    total_parameter_count,
    trainable_parameter_count,
    unfreeze_last_block,
)


def test_build_model_output_shape():
    model = build_model(5, arch="mobilenet_v3_large", pretrained=False)
    model.eval()
    with torch.no_grad():
        out = model(torch.randn(2, 3, 64, 64))
    assert out.shape == (2, 5)


def test_freezing_reduces_trainable_params():
    model = build_model(5, arch="mobilenet_v3_large", pretrained=False)
    freeze_backbone(model)
    frozen = trainable_parameter_count(model)
    assert 0 < frozen < total_parameter_count(model)

    unfreeze_last_block(model)
    assert trainable_parameter_count(model) > frozen


def test_save_load_roundtrip(tmp_path):
    model = build_model(3, arch="mobilenet_v3_small", pretrained=False)
    model.eval()
    torch.save(model.state_dict(), tmp_path / "w.pt")

    clone = build_model(3, arch="mobilenet_v3_small", pretrained=False)
    clone.load_state_dict(torch.load(tmp_path / "w.pt"))
    clone.eval()

    x = torch.randn(1, 3, 64, 64)
    with torch.no_grad():
        assert torch.allclose(model(x), clone(x), atol=1e-6)
