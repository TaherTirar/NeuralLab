import pytest
import torch
from torch.nn import functional as F

from app.models.mlp import MNISTMLP
from app.schemas import BackpropStep, Digit, LabeledTrace, TraceRequest
from app.services.inference import ModelState, StaleRevision


@pytest.fixture
def state():
    torch.manual_seed(17)
    return ModelState("cpu")


@pytest.fixture
def pixels():
    return torch.rand(784, generator=torch.Generator().manual_seed(23)).tolist()


def test_shape_probabilities_and_valid_digit(state, pixels):
    x = torch.tensor(pixels)
    assert x.shape == (784,)
    assert state.model(x.view(1, 1, 28, 28)).shape == (1, 10)
    output = state.predict(Digit(pixels=pixels, label=4))
    assert 0 <= output["digit"] <= 9
    assert sum(output["probabilities"]) == pytest.approx(1)
    assert output["loss"] == pytest.approx(-torch.tensor(output["probabilities"][4]).log().item())


def test_trace_matches_pytorch_forward_and_weight_indices(state, pixels):
    selection = [[0, 116, 624], [0, 2, 127], [7, 63], list(range(10))]
    result = state.predict(TraceRequest(pixels=pixels, selection=selection), trace=True)
    x = torch.tensor(pixels).view(1, 784)
    expected = [x, state.model.network[:2](x), state.model.network[:4](x), state.model(x)]
    for layer, indices in enumerate(selection):
        assert [node["index"] for node in result["layers"][layer]] == indices
        assert [node["activation"] for node in result["layers"][layer]] == pytest.approx(expected[layer][0, indices].tolist())
    for edge in result["connections"]:
        weight = state.model.dense_layers[edge["layer"]].weight[edge["target"], edge["source"]]
        assert edge["weight"] == weight.item()
    assert result["logits"] == pytest.approx(expected[-1][0].tolist())
    assert result["probabilities"] == pytest.approx(expected[-1].softmax(1)[0].tolist())


def test_autograd_optimizer_updates_and_revision_check(state, pixels):
    request = LabeledTrace(pixels=pixels, label=4)
    preview = state.backprop(request)
    x = torch.tensor(pixels).view(1, 784)
    logits = state.model(x)
    expected = torch.autograd.grad(F.cross_entropy(logits, torch.tensor([4])), tuple(state.model.parameters()))
    assert any(torch.count_nonzero(gradient) for gradient in expected)
    assert preview["error"] == pytest.approx([item["gradient"] for item in preview["layers"][-1]], abs=1e-6)
    cloned = [parameter.detach().clone() for parameter in state.model.parameters()]
    result = state.backprop(BackpropStep(**request.model_dump(), optimizer="SGD", expected_revision=0), update=True)
    for old, gradient, new in zip(cloned, expected, state.model.parameters(), strict=True):
        assert torch.allclose(old - 0.001 * gradient, new)
    assert result["before"]["revision"] == 0
    assert result["after"]["revision"] == 1
    assert result["after"]["probabilities"] != result["before"]["probabilities"]
    assert any(edge["delta"] != 0 for edge in result["after"]["connections"])
    with pytest.raises(StaleRevision):
        state.backprop(BackpropStep(**request.model_dump(), expected_revision=0), update=True)


def test_checkpoint_round_trip_and_reset(tmp_path, pixels):
    path = tmp_path / "session.pt"
    request = BackpropStep(pixels=pixels, label=7)
    original = ModelState("cpu", path)
    original.backprop(request, update=True)
    restored = ModelState("cpu", path)
    assert restored.predict(request) == original.predict(request)
    restored.reset()
    reopened = ModelState("cpu", path)
    assert reopened.info()["origin"] == "Untrained"
    assert reopened.info()["revision"] == 2
    assert reopened.predict(request)["logits"] != original.predict(request)["logits"]
    assert sum(p.numel() for p in MNISTMLP().parameters()) == 109_386
