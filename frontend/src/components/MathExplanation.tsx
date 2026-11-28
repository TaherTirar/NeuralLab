import { BookOpen, ChevronDown } from 'lucide-react'

const topics = [
  ['Artificial neurons', 'z = Σᵢ wᵢaᵢ + b', 'A neuron combines its inputs into a score. If two inputs are 0.2 and 0.8, weights are 0.5 and −0.25, and bias is 0.3, the score is 0.2.'],
  ['Weights and biases', 'w = connection strength  ·  b = offset', 'A weight scales the signal sent across one connection. A bias shifts the neuron’s score even when all incoming activations are zero. Training adjusts both.'],
  ['Fully connected layers', 'z = Wa + b', 'Every neuron in the next layer takes every activation from the previous layer. The 784 → 128 transformation has 100,352 weights and 128 biases.'],
  ['Activation functions and ReLU', 'ReLU(z) = max(0, z)', 'An activation transforms the incoming score. ReLU turns −2 into 0 and leaves 3 as 3. The nonlinearity lets stacked layers learn patterns that a single linear map cannot express.'],
  ['Softmax', 'pᵢ = exp(zᵢ) / Σⱼ exp(zⱼ)', 'Softmax converts arbitrary scores into probabilities. With two logits 0 and 1, their probabilities are about 0.269 and 0.731. The highest logit also has the highest probability.'],
  ['Cross-entropy loss', 'L = −log(pᵧ)', 'For the correct digit y, a predicted probability of 0.8 gives loss 0.223. A probability of 0.1 gives loss 2.303. PyTorch computes this stably from logits using CrossEntropyLoss.'],
  ['Forward propagation', 'z⁽ˡ⁾ = W⁽ˡ⁾a⁽ˡ⁻¹⁾ + b⁽ˡ⁾', 'Start with 784 normalized pixel values. Apply two dense layers and ReLU after each, then a third dense layer for the ten logits. Apply softmax to display probabilities.'],
  ['Backpropagation', '∂L/∂Wᵢⱼ = (∂L/∂zᵢ) aⱼ', 'The chain rule works backward from the loss to every parameter. If the incoming activation is 0.5 and the derivative at the next score is −0.4, their connection’s gradient is −0.2.'],
  ['Gradient descent', 'W(new) = W(old) − η · ∂L/∂W', 'If a weight is 0.6, its gradient is 0.2, and the learning rate is 0.01, plain SGD changes it to 0.598. Mini-batch SGD uses gradients averaged over a batch.'],
  ['Adam and SGD', 'ΔW(Adam) = −η · m̂ / (√v̂ + ε)', 'Adam tracks bias-corrected moving averages of past gradients and squared gradients. It uses these to adapt the step per parameter. Plain SGD scales each current gradient by the same learning rate.'],
  ['How the MLP learns digits', 'image → logits → loss → gradients → updated weights', 'Across thousands of labeled examples, training adjusts weights that respond to combinations of pixels. Validation uses separate images to measure how well those patterns generalize.'],
]

export default function MathExplanation() {
  return <details className="panel math-panel">
    <summary className="panel-heading"><div className="section-icon"><BookOpen size={17} /></div>
      <div><h2>The mathematics</h2><p>Equations and examples for each part of the network.</p></div><ChevronDown size={19} className="math-chevron" />
    </summary>
    <div className="math-topics">{topics.map(([name, equation, copy]) => <details key={name} className="math-topic">
      <summary>{name}<ChevronDown size={15} /></summary>
      <code>{equation}</code><p>{copy}</p>
    </details>)}</div>
  </details>
}
