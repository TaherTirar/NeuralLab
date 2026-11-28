import { ArrowLeft, ArrowRight, BookOpen, Gauge, Play, RotateCcw, Route } from 'lucide-react'
import type { Trace, Optimizer } from '../services/api'

export const lesson = [
  { name: 'Input', title: 'Normalize the input', equation: 'a⁽⁰⁾ = pixel / 255', copy: 'The 28 × 28 grid becomes a row-major vector of 784 numbers. Black is 0 and white is 1. Drawn digits are cropped, rescaled, and centered first.' },
  { name: 'Forward', title: 'Propagate activations', equation: 'z⁽ˡ⁾ = W⁽ˡ⁾a⁽ˡ⁻¹⁾ + b⁽ˡ⁾  ·  a⁽ˡ⁾ = max(0, z⁽ˡ⁾)', copy: 'W contains the connection weights and b contains the biases. Each hidden layer multiplies the previous activations by its weights, adds biases to produce z, then applies ReLU.' },
  { name: 'Logits', title: 'Read the output scores', equation: 'z⁽³⁾ = W⁽³⁾a⁽²⁾ + b⁽³⁾', copy: 'The last linear layer produces ten real-valued scores, one per digit. Their magnitudes are unrestricted.' },
  { name: 'Softmax', title: 'Convert logits to probabilities', equation: 'pᵢ = exp(zᵢ) / Σⱼ exp(zⱼ)', copy: 'Softmax makes the scores positive and sums them to one. The digit with the largest probability is the prediction.' },
  { name: 'Loss', title: 'Calculate cross-entropy', equation: 'L = −log(pᵧ)  ·  e = p − onehot(y)', copy: 'PyTorch receives the raw logits and the correct digit y. e is the probability error vector and the derivative of this loss with respect to the logits. Cross-entropy itself is the scalar L.' },
  { name: 'Backward', title: 'Propagate derivatives backward', equation: '∂L/∂Wᵢⱼ = (∂L/∂zᵢ) aⱼ', copy: 'Autograd applies the chain rule from the logits through both hidden layers to the input-side weights. Orange indicates positive gradients and purple indicates negative gradients.' },
  { name: 'Gradients', title: 'Inspect signed gradients', equation: '∂L/∂bᵢ = ∂L/∂zᵢ', copy: 'A gradient measures how sensitive the loss is to a small change in a parameter. Select a neuron or connection to inspect the sampled derivatives. Each L2 norm includes all the weights and biases of that layer.' },
  { name: 'Update', title: 'Apply one optimizer step', equation: 'W(new) = W(old) − η · ∂L/∂W', copy: 'This equation describes SGD, where η is the learning rate. Adam uses adaptive estimates of the mean and squared gradients. The optimizer updates every trainable parameter.' },
  { name: 'Compare', title: 'Compare the two forward passes', equation: 'Δp = p(after) − p(before)', copy: 'The graph highlights changed weights in mint. The probability bars report the change for each digit. One optimizer step can also leave the loss unchanged or raise it.' },
]

export default function PropagationControls({ step, walkthrough, trace, before, after, label, speed, busy, disabled, training, optimizer, learningRate, onForward, onAdvance, onPrevious, onRestart, onSpeed, onLabel, onOptimizer, onRate }: {
  step: number; walkthrough: boolean; trace: Trace | null; before: Trace | null; after: Trace | null; label: number | null
  speed: number; busy: boolean; disabled: boolean; training: boolean; optimizer: Optimizer; learningRate: number
  onForward: () => void; onAdvance: () => void; onPrevious: () => void; onRestart: () => void; onSpeed: (speed: number) => void
  onLabel?: (label: number | null) => void; onOptimizer: (value: Optimizer) => void; onRate: (value: number) => void
}) {
  const page = walkthrough ? lesson[step] : lesson[1]
  const update = walkthrough && step === 6 && !after
  const requiresLabel = walkthrough && step === 3 && label === null
  return <section className="panel propagation" aria-labelledby="flow-title">
    <header className="panel-heading propagation-heading">
      <div className="section-icon"><Route size={18} /></div>
      <div><h2 id="flow-title">{walkthrough ? 'Backpropagation walkthrough' : 'Forward propagation'}</h2><p>{walkthrough ? 'Follow one labeled example through an optimizer step.' : 'Watch the signal travel through the four layers.'}</p></div>
      <div className="flow-actions">
        <label className="speed-control"><Gauge size={16} /><span className="sr-only">Animation speed</span><select value={speed} onChange={event => onSpeed(Number(event.target.value))}>
          {[0.5, 1, 1.5, 2].map(value => <option key={value} value={value}>{value}× speed</option>)}
        </select></label>
        {walkthrough ? <>
          <button className="button secondary icon-button" title="Restart walkthrough" aria-label="Restart walkthrough" disabled={busy} onClick={onRestart}><RotateCcw size={15} /></button>
          <button className="button secondary icon-button" title="Previous step" aria-label="Previous step" disabled={busy || step === 0} onClick={onPrevious}><ArrowLeft size={16} /></button>
          <button className="button primary" disabled={disabled || busy || step === 8 || requiresLabel || (update && (training || learningRate < 0.000001 || learningRate > 0.1))} onClick={onAdvance}>
            {update ? 'Update weights' : 'Next step'} <ArrowRight size={16} />
          </button>
        </> : <button className="button primary" disabled={busy || disabled} onClick={onForward}><Play size={15} fill="currentColor" /> {busy ? 'Running…' : 'Animate forward'}</button>}
      </div>
    </header>
    {walkthrough && <ol className="lesson-progress" aria-label="Walkthrough progress">{lesson.map((item, i) =>
      <li key={item.name} className={i === step ? 'current' : i < step ? 'done' : ''} aria-current={i === step ? 'step' : undefined}><span>{i + 1}</span>{item.name}</li>
    )}</ol>}
    <div className="flow-body">
      <div className="equation-box"><div><BookOpen size={15} /> {page.title}</div><code>{page.equation}</code></div>
      <div className="flow-explanation"><p>{page.copy}</p>
        {walkthrough && onLabel && <label className="inline-label">Correct digit
          <select value={label ?? ''} disabled={busy} onChange={event => onLabel(event.target.value === '' ? null : Number(event.target.value))}>
            <option value="">Choose label</option>{Array.from({ length: 10 }, (_, digit) => <option key={digit}>{digit}</option>)}
          </select></label>}
        {walkthrough && step === 2 && trace && <div className="numeric-list">{trace.logits.map((value, i) => <span key={i}>{i} <b>{value.toFixed(3)}</b></span>)}</div>}
        {walkthrough && step === 4 && trace && <div className="numeric-list">
          <span>Loss <b>{trace.loss?.toFixed(6)}</b></span>
          {trace.error?.map((value, i) => <span key={i}>e{i} <b>{value.toPrecision(3)}</b></span>)}
        </div>}
        {walkthrough && [5, 6].includes(step) && trace?.gradient_norms && <div className="numeric-list">
          {trace.gradient_norms.map((value, i) => <span key={i}>Layer {i + 1} <b>{value.toPrecision(4)}</b></span>)}
        </div>}
        {update && <div className="optimizer-fields">
          <label>Optimizer<select value={optimizer} onChange={event => onOptimizer(event.target.value as Optimizer)}><option>Adam</option><option>SGD</option></select></label>
          <label>Learning rate<input type="number" min="0.000001" max="0.1" step="any" value={learningRate || ''} onChange={event => onRate(event.target.valueAsNumber || 0)} /></label>
          {training && <small>Stop live training before applying this step.</small>}
        </div>}
        {walkthrough && step >= 7 && before && after && <div className="numeric-list">
          <span>Previous loss <b>{before.loss?.toPrecision(6)}</b></span>
          <span>New loss <b>{after.loss?.toPrecision(6)}</b></span>
          <span>Changed visible weights <b>{after.connections.filter(edge => edge.delta).length}</b></span>
        </div>}
      </div>
    </div>
  </section>
}
