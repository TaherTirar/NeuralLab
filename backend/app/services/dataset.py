from random import randrange
from threading import Lock

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset, random_split


class MNISTData:
    def __init__(self, root):
        self.root = root
        self.lock = Lock()
        self.test = None
        self.splits = None

    def sample(self, index=None):
        from torchvision.datasets import MNIST

        with self.lock:
            if self.test is None:
                self.test = MNIST(self.root, train=False, download=True)
            test = self.test
        index = randrange(len(test)) if index is None else index
        image = test.data[index].numpy().astype(np.float32) / 255
        return {"pixels": image.reshape(-1).tolist(), "label": int(test.targets[index]), "index": index}

    def loaders(self, batch_size):
        from torchvision.datasets import MNIST
        with self.lock:
            if self.splits is None:
                mnist = MNIST(self.root, train=True, download=True)
                dataset = TensorDataset(mnist.data, mnist.targets)
                self.splits = random_split(dataset, [54_000, 6_000], torch.Generator().manual_seed(42))
            training, validation = self.splits
        return (
            DataLoader(training, batch_size=batch_size, shuffle=True, generator=torch.Generator().manual_seed(43)),
            DataLoader(validation, batch_size=512),
        )
