import torch


def select_neurons(pixels):
    # The strongest pixels make the default input column legible.
    active = sorted(range(784), key=lambda index: pixels[index], reverse=True)[:8]
    return [sorted(active), list(range(0, 128, 16)), list(range(0, 64, 8)), list(range(10))]


def snapshot(model, activations, preactivations, indices, include_grad=False):
    layers, connections = [], []
    for layer, selected in enumerate(indices):
        dense = model.dense_layers[layer - 1] if layer else None
        z = preactivations[layer - 1] if layer else None
        a = activations[layer].detach()[0, selected].tolist()
        z_values = z.detach()[0, selected].tolist() if z is not None else [None] * len(selected)
        biases = dense.bias.detach()[selected].tolist() if dense is not None else [None] * len(selected)
        derivative = z.grad if z is not None and include_grad else None
        gradients = derivative[0, selected].tolist() if derivative is not None else [None] * len(selected)
        layers.append([
            {"index": index, "activation": value, "z": pre, "bias": bias, "gradient": gradient}
            for index, value, pre, bias, gradient in zip(selected, a, z_values, biases, gradients, strict=True)
        ])
        if dense is None:
            continue
        incoming = indices[layer - 1]
        weights = dense.weight.detach()[selected][:, incoming].tolist()
        derivatives = dense.weight.grad[selected][:, incoming].tolist() if include_grad else None
        for row, dst in enumerate(selected):
            for column, src in enumerate(incoming):
                connections.append({
                    "layer": layer - 1, "source": src, "target": dst, "weight": weights[row][column],
                    "gradient": derivatives[row][column] if derivatives is not None else None,
                })
    return {"layers": layers, "connections": connections}


def gradient_norms(model):
    return [
        float(torch.linalg.vector_norm(torch.cat([p.grad.detach().flatten() for p in layer.parameters()])))
        for layer in model.dense_layers
    ]


@torch.no_grad()
def weight_distribution(model):
    weights = torch.cat([layer.weight.flatten() for layer in model.dense_layers]).cpu()
    bound = max(abs(float(weights.min())), abs(float(weights.max())), 0.01)
    width = 2 * bound / 25
    counts = torch.histc(weights, bins=25, min=-bound, max=bound).tolist()
    return [{"weight": -bound + (i + 0.5) * width, "count": int(count)} for i, count in enumerate(counts)]
