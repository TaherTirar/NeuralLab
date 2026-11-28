from collections import deque
from math import ceil
from threading import Condition, Thread
from time import monotonic

import torch
from torch.nn import functional as F

from ..models.mlp import make_optimizer
from .visualization import gradient_norms, weight_distribution


class TrainingConflict(RuntimeError):
    pass


def model_inputs(images, labels, device):
    inputs = images.to(device=device, dtype=torch.float32)
    if images.dtype == torch.uint8:
        inputs.div_(255)
    return inputs, labels.to(device)


class Trainer:
    active = {"loading", "running", "pausing", "paused", "stopping"}

    def __init__(self, state, dataset):
        self.state = state
        self.dataset = dataset
        self.condition = Condition()
        self.worker = None
        self.run_id = 0
        self._clear()

    def _clear(self):
        self.status, self.message, self.config = "idle", None, None
        self.started, self.finished, self.paused_at, self.paused_time = None, None, None, 0
        self.metrics = {"epoch": 0, "batch": 0, "batches": 0, "step": 0, "revision": self.state.revision}
        self.history = deque(maxlen=800)
        self.epochs = []
        self.gradients = []
        self.weights = self.state.distribution()

    def snapshot(self):
        with self.condition:
            elapsed = 0 if self.started is None else (
                (self.finished or self.paused_at or monotonic()) - self.started - self.paused_time
            )
            return {
                "status": self.status, "message": self.message, "run_id": self.run_id,
                "config": self.config.model_dump() if self.config else None,
                **self.metrics, "duration": round(elapsed, 1), "history": list(self.history),
                "epochs": list(self.epochs), "gradients": self.gradients, "weights": self.weights,
            }

    def start(self, config):
        with self.condition:
            self._require_idle()
            self._clear()
            self.run_id += 1
            self.status, self.config, self.started = "loading", config, monotonic()
            self.worker = Thread(target=self._run, args=(config,), name="mnist-trainer", daemon=True)
            self.worker.start()
            return self.snapshot()

    def _require_idle(self):
        if self.status in self.active:
            raise TrainingConflict("Stop the current training run before changing the model outside training.")

    def reset(self):
        with self.condition:
            self._require_idle()
            self.state.reset()
            self._clear()
            return self.state.info()

    def backprop(self, request, update=False):
        if not update:
            return self.state.backprop(request)
        with self.condition:
            self._require_idle()
            result = self.state.backprop(request, update=True)
            self.weights = self.state.distribution()
            self.metrics["revision"] = result["after"]["revision"]
            self.gradients = result["before"]["gradient_norms"]
            return result

    def control(self, action):
        with self.condition:
            if action == "pause" and self.status in {"loading", "running"}:
                self.status = "pausing"
            elif action == "resume" and self.status in {"paused", "pausing"}:
                self._unpause()
                self.status = "running"
            elif action == "stop" and self.status in self.active:
                self._unpause()
                self.status = "stopping"
            else:
                raise TrainingConflict(f"Cannot {action} while training is {self.status}.")
            self.condition.notify_all()
            return self.snapshot()

    def _unpause(self):
        if self.paused_at is not None:
            self.paused_time += monotonic() - self.paused_at
            self.paused_at = None

    def _ready(self):
        with self.condition:
            if self.status == "pausing":
                self.status, self.paused_at = "paused", monotonic()
            self.condition.wait_for(lambda: self.status != "paused")
            return self.status != "stopping"

    def shutdown(self):
        with self.condition:
            if self.status in self.active:
                self.control("stop")
            worker = self.worker
        if worker is not None:
            worker.join(timeout=3)

    def _run(self, config):
        try:
            complete = self._train(config)
            self.state.save()
            weights = self.state.distribution()
            with self.condition:
                self.status = "completed" if complete and self.status != "stopping" else "stopped"
                self.weights, self.finished = weights, monotonic()
        except Exception as error:
            with self.condition:
                self._unpause()
                self.status, self.message, self.finished = "error", str(error), monotonic()

    def _train(self, config):
        if not self._ready():
            return False
        training, validation = self.dataset.loaders(config.batch_size)
        batches = len(training)
        stride = max(1, ceil(batches / 75))
        with self.condition:
            self.metrics["batches"] = batches
            if self.status == "loading":
                self.status = "running"
        if not self._ready():
            return False
        state = self.state
        with state.lock:
            state.clear_step_optimizer()
            optimizer = make_optimizer(state.model, config.optimizer, config.learning_rate)
        for epoch in range(1, config.epochs + 1):
            total_loss, correct, seen = 0.0, 0, 0
            for batch, (images, labels) in enumerate(training, 1):
                if not self._ready():
                    return False
                images, labels = model_inputs(images, labels, state.device)
                record = batch == 1 or batch == batches or batch % stride == 0
                with state.lock:
                    optimizer.zero_grad(set_to_none=True)
                    logits = state.model(images)
                    loss = F.cross_entropy(logits, labels)
                    loss.backward()
                    optimizer.step()
                    state.revision += 1
                    state.origin = "MNIST training"
                    revision = state.revision
                    if record:
                        gradients = gradient_norms(state.model)
                        weights = weight_distribution(state.model) if batch == batches or batch % (stride * 5) == 0 else None
                total_loss += loss.item() * len(labels)
                correct += (logits.detach().argmax(dim=1) == labels).sum().item()
                seen += len(labels)
                with self.condition:
                    self.metrics.update(epoch=epoch, batch=batch, revision=revision,
                                        step=(epoch - 1) * batches + batch,
                                        train_loss=total_loss / seen, train_accuracy=correct / seen)
                    if record:
                        self.history.append({"step": self.metrics["step"], "loss": loss.item()})
                        self.gradients = gradients
                        if weights is not None:
                            self.weights = weights
            evaluated = self._evaluate(validation)
            if evaluated is None:
                return False
            val_loss, val_accuracy = evaluated
            with self.condition:
                self.metrics.update(val_loss=val_loss, val_accuracy=val_accuracy, val_epoch=epoch)
                self.epochs.append({"epoch": epoch, "loss": val_loss, "accuracy": val_accuracy})
        return True

    @torch.no_grad()
    def _evaluate(self, validation):
        state = self.state
        loss, correct, seen = 0.0, 0, 0
        for images, labels in validation:
            if not self._ready():
                return None
            images, labels = model_inputs(images, labels, state.device)
            with state.lock:
                logits = state.model(images)
            loss += F.cross_entropy(logits, labels, reduction="sum").item()
            correct += (logits.argmax(dim=1) == labels).sum().item()
            seen += len(labels)
        return loss / seen, correct / seen
