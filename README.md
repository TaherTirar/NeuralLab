# Neural Lab

**An interactive, end-to-end visualizer for understanding how a neural network predicts, learns, and updates.**

Draw a handwritten digit or load a real MNIST example, watch activations move through the network, inspect gradients, take a real optimizer step, or train the model live.

![Prediction view](docs/prediction.png)

---

## What you can explore

- **Draw or classify** — sketch a digit and run it through the model
- **Animate forward propagation** — follow activation and information flow layer by layer
- **Walk through backpropagation** — inspect loss, gradients, and parameter updates
- **Train live** — monitor loss, validation accuracy, gradients, and weights
- **Inspect the network** — select neurons and connections to see real values
- **Save model state** — checkpoints persist locally in `checkpoints/session.pt`

---

## Quick start

### Requirements

- **Python 3.12**
- **Node.js 22+**
- A modern browser

### Windows

```powershell
# Create the environment
py -3.12 -m venv .venv

# Install backend dependencies
.\.venv\Scripts\python.exe -m pip install -r backend/requirements.txt

# Install frontend dependencies
npm.cmd --prefix frontend ci
```

Open two terminals in the project root.

**Terminal 1 — API**

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000
```

**Terminal 2 — Interface**

```powershell
npm.cmd --prefix frontend run dev
```

Open **<http://127.0.0.1:5173>**.

FastAPI documentation is available at **<http://127.0.0.1:8000/docs>**.

### macOS

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r backend/requirements.txt
npm --prefix frontend ci
```

Start the API and interface in separate terminals:

```bash
.venv/bin/python -m uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000
npm --prefix frontend run dev
```

### Linux with CPU-only PyTorch

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python -m pip install -r backend/requirements.txt
npm --prefix frontend ci
```

---

## Try it

### 1. Make a prediction

1. Select **Random MNIST** or choose **Draw**.
2. For a drawing, sketch a digit from 0 to 9.
3. Choose **Run prediction** for immediate results.
4. Choose **Animate forward** to reveal activations layer by layer.

Your drawing is cropped, resized into a 20 × 20 box, and centered on the 28 × 28 network input.

### 2. Follow backpropagation

1. Load a labeled MNIST sample or provide a label for a drawing.
2. Move through the nine-step walkthrough.
3. Inspect the loss and gradients.
4. Select **Update weights** to apply exactly one Adam or SGD step.

The walkthrough reruns the same input against the updated parameters. A single optimizer update can sometimes increase loss.

![Backpropagation comparison](docs/backpropagation.png)

### 3. Train the model

1. Select **Start training**.
2. Watch the loss, validation accuracy, gradient norms, and weight histogram.
3. Use **Pause**, **Resume**, or **Stop** as training proceeds.

The default run is five epochs with:

| Setting | Default |
|---|---:|
| Optimizer | Adam |
| Learning rate | `0.001` |
| Batch size | `64` |
| Epochs | `5` |

![Live training dashboard](docs/training.png)

---

## How the model works

```text
28 × 28 image
      |
784 normalized pixels
      |
Dense layer (128 neurons) -> ReLU
      |
Dense layer (64 neurons)  -> ReLU
      |
Dense layer (10 neurons)
      |
Softmax -> digit probabilities
```

| Part | Role |
|---|---|
| **Input** | A 28 × 28 handwritten-digit image becomes 784 normalized values |
| **Dense 128** | Learns 128 learned feature combinations |
| **ReLU** | Keeps positive signals and suppresses negative signals |
| **Dense 64** | Combines features into 64 higher-level representations |
| **Dense 10** | Produces one raw score for each digit from 0 to 9 |
| **Softmax** | Converts scores into displayed probabilities |
| **Cross-entropy** | Measures how wrong the prediction is for the correct label |

The network has **109,386 trainable parameters**.

### Forward propagation

Each connection multiplies an activation by a weight. A neuron adds all of those products, adds a bias, and then applies ReLU:

```text
raw signal = (input × weight) + (input × weight) + ... + bias
activation  = ReLU(raw signal)
```

The final layer produces raw logits. The interface applies softmax only for display, while PyTorch uses the logits directly for cross-entropy.

### Backpropagation

Backpropagation determines how much each weight and bias contributed to the loss. Gradients point toward parameter changes that the optimizer may apply. With the learning rate, the optimizer nudges the parameters slightly in the direction that should reduce loss.

For a single labeled example, the displayed probability error is:

```text
probability error = predicted probability - one-hot label
```

This is also the gradient of single-example cross-entropy with respect to the logits.

---

## Understanding the interface

| Visual element | Meaning |
|---|---|
| **Neuron brightness** | Displays activation or, at the output layer, class probability |
| **Forward particles** | Follow the largest visible absolute weight × activation contributions |
| **Backward particles** | Follow large visible weight derivatives; color indicates sign |
| **Mint connections** | Weights that changed after an optimizer step |
| **Loss chart** | Tracks sample loss over mini-batches |
| **Validation chart** | Measures held-out accuracy after epochs |
| **Gradient chart** | Shows weight and bias gradient norms by layer |
| **Weight histogram** | Displays the distribution of all connection weights |

Use the density menu to change the number of visible input and hidden neurons. Select a neuron or connection for details. Drag to pan, use the zoom controls or `Ctrl + scroll`, and locate an omitted neuron by layer and index.

---

## Model and training details

- The training split contains **54,000 training images** and **6,000 validation images**.
- MNIST test images come from a separate **10,000-image test set**.
- Training metrics are weighted averages for the current epoch.
- The loss chart keeps up to **800 points** per run.
- Validation metrics use the complete held-out split at the end of each epoch.
- The gradient chart includes all dense-layer weights and biases.
- The weight histogram bins all **109,184 connection weights**.
- Live snapshots refresh approximately every **1.3 seconds**.
- The bundled CPU checkpoint reached **97.18% validation accuracy** after five epochs.

The FastAPI backend protects model state with a lock while prediction and training share a process. The background training thread and WebSocket let the interface remain responsive during live training.

### GPU configuration

CPU execution is the default. To use another device, install the appropriate PyTorch build and set:

```text
NEURAL_LAB_DEVICE=cuda
```

or:

```text
NEURAL_LAB_DEVICE=mps
```

---

## Reset or restore model weights

**Reset model** replaces the current weights with a fresh initialization.

The backend writes `checkpoints/session.pt` after:

- an optimizer walkthrough update
- completed training
- a safe stop
- a reset

To restore the bundled baseline:

1. Stop the backend.
2. Move `checkpoints/session.pt` out of `checkpoints/`.
3. Restart the backend.

Checkpoints contain weights and model metadata. Each new training run creates a fresh optimizer and metrics history.

### Reproduce the bundled checkpoint

```powershell
.\.venv\Scripts\python.exe backend/train_baseline.py
```

```bash
.venv/bin/python backend/train_baseline.py
```

The script writes the checkpoint only after successful completion.

---

## Architecture

```text
Frontend
React + TypeScript + Vite
        |
        | HTTP / WebSocket
        v
Backend
FastAPI + PyTorch
        |
        v
MNIST model + checkpoints
```

### Project structure

```text
backend/
  app/             FastAPI application
  tests/           API and model tests
  train_baseline.py

frontend/
  src/
    components/    Network, controls, charts, and drawing UI
  package.json

checkpoints/       Saved model weights
data/MNIST/        Downloaded dataset
docs/              Project screenshots
```

---

## Tests

### Windows

```powershell
.\.venv\Scripts\python.exe -m pytest backend
npm.cmd --prefix frontend test
npm.cmd --prefix frontend run build
```

### macOS and Linux

```bash
.venv/bin/python -m pytest backend
npm --prefix frontend test
npm --prefix frontend run build
```

Tests cover inference, trace consistency, autograd, real parameter updates, checkpoint round trips, API validation, reset behavior, training controls, metrics, concurrency, and drawing preprocessing.

---

## Dataset behavior

The first MNIST prediction or training run downloads the dataset into `data/`. After the dataset is available, the application can run offline.

The sample or training process uses no external service for model inference.
