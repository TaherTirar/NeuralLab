"""Train the distributable baseline from a fresh, seeded CPU model."""

from pathlib import Path

import torch

from app.schemas import TrainingConfig
from app.services.dataset import MNISTData
from app.services.inference import ModelState
from app.services.training import Trainer


def main():
    root = Path(__file__).resolve().parents[1]
    torch.set_num_threads(2)
    torch.manual_seed(42)
    state = ModelState("cpu")
    trainer = Trainer(state, MNISTData(root / "data"))
    trainer.start(TrainingConfig())
    reported = 0
    try:
        while trainer.worker.is_alive():
            progress = trainer.snapshot()
            if progress.get("val_epoch", 0) > reported:
                reported = progress["val_epoch"]
                print(f"Epoch {reported}: validation accuracy {progress['val_accuracy']:.2%}", flush=True)
            trainer.worker.join(timeout=1)
        result = trainer.snapshot()
        if result["status"] != "completed":
            raise SystemExit(result["message"] or result["status"])
        state.checkpoint = root / "checkpoints/mnist-mlp.pt"
        state.origin = "MNIST baseline"
        state.save()
        print(f"Saved {state.checkpoint} with validation accuracy {result['val_accuracy']:.2%}.")
    except KeyboardInterrupt:
        trainer.control("stop")
        trainer.worker.join()
        raise


if __name__ == "__main__":
    main()
