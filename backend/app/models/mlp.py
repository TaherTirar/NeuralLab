import torch
from torch import nn


class MNISTMLP(nn.Module):
    sizes = (784, 128, 64, 10)

    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(784, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 10),
        )

    @property
    def dense_layers(self):
        return self.network[0], self.network[2], self.network[4]

    def forward(self, x):
        return self.network(x.reshape(-1, 784))

    def trace(self, x):
        a = x.reshape(-1, 784)
        activations, preactivations = [a], []
        for module in self.network:
            a = module(a)
            if isinstance(module, nn.Linear):
                preactivations.append(a)
            else:
                activations.append(a)
        return activations + [a], preactivations


def make_optimizer(model, name, learning_rate):
    optimizer = torch.optim.Adam if name == "Adam" else torch.optim.SGD
    return optimizer(model.parameters(), lr=learning_rate)
