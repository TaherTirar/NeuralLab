from threading import Event
from time import monotonic, sleep

import pytest
import torch
from fastapi.testclient import TestClient
from torch.utils.data import DataLoader, TensorDataset

from app.main import create_app
from app.services.inference import ModelState


class SmallDataset:
    def __init__(self):
        generator = torch.Generator().manual_seed(31)
        images = torch.rand(96, 1, 28, 28, generator=generator)
        labels = torch.arange(96) % 10
        self.data = TensorDataset(images, labels)
        self.loading = Event()
        self.release = Event()

    def loaders(self, batch_size):
        self.loading.set()
        self.release.wait(timeout=5)
        loader = DataLoader(self.data, batch_size=batch_size)
        return loader, loader


@pytest.fixture
def studio():
    dataset = SmallDataset()
    state = ModelState("cpu")
    with TestClient(create_app(state, dataset)) as client:
        yield client, state, dataset
        dataset.release.set()


def wait_status(client, statuses):
    deadline = monotonic() + 30
    while monotonic() < deadline:
        result = client.get("/api/training/status").json()
        if result["status"] in statuses:
            return result
        sleep(0.015)
    pytest.fail(f"Expected {statuses}, got {result}")


def test_api_validation_reset_and_stream(studio):
    client, state, _ = studio
    pixels = [0.2] * 784
    assert client.get("/api/health").json() == {"status": "ok", "device": "cpu"}
    assert client.post("/api/predict", json={"pixels": pixels[:-1]}).status_code == 422
    assert client.post("/api/predict", json={"pixels": pixels, "label": 10}).status_code == 422
    assert client.post("/api/predict", json={"pixels": [1.1] + pixels[1:]}).status_code == 422
    assert client.post("/api/forward", json={"pixels": pixels, "selection": [[784], [0], [0], list(range(10))]}).status_code == 422
    assert client.post("/api/backprop/step", json={"pixels": pixels, "label": 1, "expected_revision": 99}).status_code == 409
    before = client.post("/api/predict", json={"pixels": pixels}).json()
    reset = client.post("/api/model/reset").json()
    assert reset["revision"] == 1
    after = client.post("/api/predict", json={"pixels": pixels}).json()
    assert before["logits"] != after["logits"]
    with client.websocket_connect("/ws/training") as stream:
        assert stream.receive_json()["revision"] == 1


def test_training_pause_resume_stop_and_real_metrics(studio):
    client, _, dataset = studio
    assert client.post("/api/training/start", json={"epochs": 1, "batch_size": 16}).status_code == 200
    assert dataset.loading.wait(timeout=5)
    assert client.post("/api/training/pause").json()["status"] == "pausing"
    dataset.release.set()
    paused = wait_status(client, {"paused"})
    assert paused["batch"] == 0
    assert client.post("/api/model/reset").status_code == 409
    assert client.post("/api/training/resume").json()["status"] == "running"
    done = wait_status(client, {"completed", "error"})
    assert done["status"] == "completed"
    assert done["revision"] == 6
    assert 0 <= done["val_accuracy"] <= 1
    assert done["val_loss"] > 0 and done["train_loss"] > 0
    assert len(done["gradients"]) == 3 and all(norm > 0 for norm in done["gradients"])
    assert sum(item["count"] for item in done["weights"]) == 109_184

    dataset.loading.clear()
    dataset.release.clear()
    client.post("/api/training/start", json={"epochs": 2})
    assert dataset.loading.wait(timeout=5)
    client.post("/api/training/pause")
    dataset.release.set()
    wait_status(client, {"paused"})
    assert client.post("/api/training/stop").json()["status"] == "stopping"
    assert wait_status(client, {"stopped"})["revision"] == 6
