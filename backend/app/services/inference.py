from pathlib import Path
from threading import RLock

import torch
from torch.nn import functional as F

from ..models.mlp import MNISTMLP, make_optimizer
from .visualization import gradient_norms, select_neurons, snapshot, weight_distribution


class StaleRevision(RuntimeError):
    pass


class ModelState:
    def __init__(self, device, checkpoint=None, initial_checkpoint=None):
        self.lock = RLock()
        self.device = torch.device(device)
        self.checkpoint = Path(checkpoint) if checkpoint else None
        self.initial_checkpoint = Path(initial_checkpoint) if initial_checkpoint else None
        self.revision = 0
        self._step_optimizer = None
        self._optimizer_settings = None
        self.model = MNISTMLP().to(self.device)
        self.origin = "Untrained"
        for path in (self.checkpoint, self.initial_checkpoint):
            if path and path.is_file():
                saved = torch.load(path, map_location=self.device, weights_only=True)
                self.model.load_state_dict(saved["model"])
                self.revision, self.origin = saved["revision"], saved["origin"]
                break

    def info(self):
        with self.lock:
            return {
                "architecture": MNISTMLP.sizes, "device": str(self.device),
                "parameters": sum(p.numel() for p in self.model.parameters()),
                "revision": self.revision, "origin": self.origin,
            }

    def save(self):
        if self.checkpoint is None:
            return
        with self.lock:
            self.checkpoint.parent.mkdir(parents=True, exist_ok=True)
            temporary = self.checkpoint.with_suffix(".tmp")
            torch.save({"model": self.model.state_dict(), "revision": self.revision, "origin": self.origin}, temporary)
            temporary.replace(self.checkpoint)

    def clear_step_optimizer(self):
        self._step_optimizer = self._optimizer_settings = None

    def reset(self):
        with self.lock:
            self.model = MNISTMLP().to(self.device)
            self.clear_step_optimizer()
            self.revision += 1
            self.origin = "Untrained"
            self.save()

    def _inputs(self, request):
        x = torch.tensor(request.pixels, device=self.device, dtype=torch.float32).reshape(1, 784)
        target = torch.tensor([request.label], device=self.device) if request.label is not None else None
        return x, target

    def _result(self, logits, target, loss):
        probabilities = logits.detach().softmax(dim=1)[0]
        result = {
            "revision": self.revision, "digit": int(probabilities.argmax()), "probabilities": probabilities.tolist(),
            "logits": logits.detach()[0].tolist(), "label": int(target[0]) if target is not None else None,
            "loss": float(loss.detach()) if loss is not None else None,
        }
        if target is not None:
            error = probabilities - F.one_hot(target, num_classes=10)[0]
            result["error"] = error.tolist()
        return result

    @torch.no_grad()
    def predict(self, request, trace=False):
        with self.lock:
            x, target = self._inputs(request)
            if trace:
                activations, z = self.model.trace(x)
                logits = z[-1]
            else:
                logits = self.model(x)
            loss = F.cross_entropy(logits, target) if target is not None else None
            result = self._result(logits, target, loss)
            if trace:
                result.update(snapshot(self.model, activations, z, request.selection or select_neurons(request.pixels)))
            return result

    def backprop(self, request, update=False):
        with self.lock:
            if update and request.expected_revision is not None and request.expected_revision != self.revision:
                raise StaleRevision("Model weights changed. Start the walkthrough again to inspect the current model.")
            x, target = self._inputs(request)
            indices = request.selection or select_neurons(request.pixels)
            self.model.zero_grad(set_to_none=True)
            activations, z = self.model.trace(x)
            for layer in z:
                layer.retain_grad()
            loss = F.cross_entropy(z[-1], target)
            loss.backward()
            before = self._result(z[-1], target, loss)
            before.update(snapshot(self.model, activations, z, indices, include_grad=True))
            before["gradient_norms"] = gradient_norms(self.model)
            if not update:
                return before
            settings = (request.optimizer, request.learning_rate)
            if settings != self._optimizer_settings:
                self._step_optimizer = make_optimizer(self.model, *settings)
                self._optimizer_settings = settings
            self._step_optimizer.step()
            self.revision += 1
            self.origin = "Updated in walkthrough"
            after = self.predict(request, trace=True)
            for previous, current in zip(before["connections"], after["connections"], strict=True):
                current["delta"] = current["weight"] - previous["weight"]
            self.save()
            return {"before": before, "after": after}

    def distribution(self):
        with self.lock:
            return weight_distribution(self.model)
