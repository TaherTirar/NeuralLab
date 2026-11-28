import { lazy, Suspense, useEffect, useMemo, useRef, useState } from 'react'
import { useReducedMotion } from 'framer-motion'
import { Activity, ArrowUpRight, BrainCircuit, ChartNoAxesCombined, CircleAlert, Cpu, GitBranch, MousePointer2, ScanLine, X } from 'lucide-react'
import DigitCanvas from './components/DigitCanvas'
import MathExplanation from './components/MathExplanation'
import NeuralNetwork, { type Phase } from './components/NeuralNetwork'
import PredictionBars from './components/PredictionBars'
import PropagationControls from './components/PropagationControls'
import { useTraining } from './hooks/useTraining'
import { activeTraining, api, selectionFor, type ModelInfo, type Optimizer, type Sample, type Trace, type TraceRequest, type TrainingConfig, type TrainingStatus } from './services/api'
import { blankPixels } from './services/pixels'

const TrainingDashboard = lazy(() => import('./components/TrainingDashboard'))
const modes = [
  { id: 'predict', name: 'Prediction', Icon: ScanLine, title: 'Neural Network Visualizer', description: 'See how a neural network turns handwritten pixels into a prediction.' },
  { id: 'walkthrough', name: 'Step by step', Icon: GitBranch, title: 'Backpropagation', description: 'Follow a prediction from its first activation to an update of the model’s weights.' },
  { id: 'train', name: 'Live training', Icon: ChartNoAxesCombined, title: 'Live Training', description: 'Train on MNIST and watch loss, accuracy, and gradients change in real time.' },
] as const
type Mode = typeof modes[number]['id']
const initialConfig = { epochs: 5, batch_size: 64, learning_rate: 0.001, optimizer: 'Adam' } satisfies TrainingConfig
const pause = (ms: number) => new Promise<void>(resolve => setTimeout(resolve, ms))
const errorText = (error: unknown) => error instanceof Error ? error.message : String(error)

export default function App() {
  const [mode, setMode] = useState<Mode>('predict')
  const [pixels, setPixels] = useState(blankPixels)
  const [sample, setSample] = useState<Sample | null>(null)
  const [source, setSource] = useState<'sample' | 'draw'>('sample')
  const [manualLabel, setManualLabel] = useState<number | null>(null)
  const [trace, setTrace] = useState<Trace | null>(null)
  const [before, setBefore] = useState<Trace | null>(null)
  const [after, setAfter] = useState<Trace | null>(null)
  const [phase, setPhase] = useState<Phase | null>(null)
  const [revealed, setRevealed] = useState(3)
  const [step, setStep] = useState(0)
  const [speed, setSpeed] = useState(1)
  const [count, setCount] = useState(8)
  const [focuses, setFocuses] = useState<{ layer: number; index: number }[]>([])
  const [busy, setBusy] = useState(false)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [model, setModel] = useState<ModelInfo>()
  const [config, setConfig] = useState<TrainingConfig>(initialConfig)
  const [optimizer, setOptimizer] = useState<Optimizer>('Adam')
  const [learningRate, setLearningRate] = useState(0.001)
  const [trainingPending, setTrainingPending] = useState(false)
  const reducedMotion = Boolean(useReducedMotion())
  const operation = useRef(0)
  const sequence = useRef(0)
  const opened = useRef(false)
  const { online, status } = useTraining()
  const training = activeTraining(status?.status)
  const idleRevision = training ? undefined : status?.revision
  const label = source === 'sample' ? sample?.label ?? null : manualLabel
  const selection = useMemo(() => selectionFor(pixels, count, focuses), [pixels, count, focuses])
  const request = useMemo<TraceRequest>(() => ({ pixels, label, selection }), [pixels, label, selection])
  const hasInput = pixels.some(Boolean)
  const disabled = !online || !hasInput || loading
  const current = modes.find(item => item.id === mode)!

  function invalidate() {
    ++operation.current
    setBusy(false)
    setLoading(false)
    setPhase(null)
    setTrace(null)
    setBefore(null)
    setAfter(null)
    setStep(0)
    setRevealed(3)
    setError('')
  }

  async function readSample(index?: number, existing?: Sample) {
    invalidate()
    const id = operation.current
    setLoading(true)
    try {
      const chosen = existing ?? await api<Sample>(`/api/mnist/sample${index === undefined ? '' : '?index=' + index}`)
      if (operation.current !== id) return
      setSource('sample')
      setManualLabel(null)
      setSample(chosen)
      setPixels(chosen.pixels)
      if (mode !== 'walkthrough') {
        const { pixels, label } = chosen
        const result = await api<Trace>('/api/forward', { pixels, label, selection: selectionFor(pixels, count, focuses) })
        if (operation.current === id) setTrace(result)
      }
    } catch (error) {
      if (operation.current === id) setError(errorText(error))
    } finally {
      if (operation.current === id) setLoading(false)
    }
  }

  useEffect(() => {
    if (online && !opened.current) {
      opened.current = true
      if (!hasInput && source === 'sample') void readSample(0)
    }
  }, [online])

  useEffect(() => {
    if (!online) return
    const controller = new AbortController()
    api<ModelInfo>('/api/model/info', undefined, controller.signal).then(setModel).catch(() => {})
    return () => controller.abort()
  }, [online, idleRevision])

  useEffect(() => {
    if (mode !== 'train' || !online || !hasInput || loading) return
    const controller = new AbortController()
    let fetching = false
    async function refresh() {
      if (fetching) return
      fetching = true
      try {
        const fresh = await api<Trace>('/api/forward', request, controller.signal)
        if (!controller.signal.aborted) setTrace(fresh)
      } catch (error) {
        if (!controller.signal.aborted) setError(errorText(error))
      } finally {
        fetching = false
      }
    }
    void refresh()
    const timer = setInterval(refresh, 1300)
    return () => { clearInterval(timer); controller.abort() }
  }, [mode, online, hasInput, loading, request])

  function changeSource(next: typeof source) {
    if (next === source) return
    if (next === 'sample') { void readSample(undefined, sample ?? undefined); return }
    invalidate()
    setSource('draw')
    setPixels(blankPixels())
    setManualLabel(null)
  }

  function draw(value: number[]) {
    invalidate()
    setSource('draw')
    setPixels(value)
  }

  function clear() {
    draw(blankPixels())
    setManualLabel(null)
  }

  function changeMode(next: Mode) {
    if (next === mode) return
    // A pending sample load can finish in its current tab before switching.
    if (loading) return
    if (phase || busy || mode === 'walkthrough' || next === 'walkthrough') invalidate()
    setMode(next)
  }

  async function play(id: number, direction: Phase['direction']) {
    if (direction === 'forward') {
      setRevealed(0)
      await pause(reducedMotion ? 0 : 210 / speed)
    }
    for (const layer of direction === 'forward' ? [0, 1, 2] : [2, 1, 0]) {
      if (operation.current !== id) return
      setPhase({ direction, layer, id: ++sequence.current })
      await pause(reducedMotion ? 0 : 880 / speed)
      if (operation.current !== id) return
      if (direction === 'forward') setRevealed(layer + 1)
    }
    setPhase(null)
  }

  async function operate(run: (id: number) => Promise<void>) {
    const id = ++operation.current
    setBusy(true)
    setError('')
    try { await run(id) }
    catch (error) { if (operation.current === id) setError(errorText(error)) }
    finally { if (operation.current === id) setBusy(false) }
  }

  function predict(animate: boolean, chosen = selection) {
    void operate(async id => {
      const fresh = await api<Trace>('/api/forward', { ...request, selection: chosen })
      if (operation.current !== id) return
      if (animate) setRevealed(0)
      else setRevealed(3)
      setTrace(fresh)
      if (animate) await play(id, 'forward')
    })
  }

  function changeSelection(next: number, target?: { layer: number; index: number }) {
    const pins = target ? [...focuses.filter(focus => focus.layer !== target.layer), target] : focuses
    setCount(next)
    setFocuses(pins)
    invalidate()
    if (mode === 'predict' && !disabled) predict(false, selectionFor(pixels, next, pins))
  }

  function advance() {
    void operate(async id => {
      if (step === 0) {
        const fresh = await api<Trace>('/api/forward', request)
        if (operation.current !== id) return
        setRevealed(0)
        setTrace(fresh)
        setStep(1)
        await play(id, 'forward')
        return
      }
      if (step === 3) {
        const fresh = await api<Trace>('/api/forward', request)
        if (operation.current !== id) return
        if (trace && fresh.revision !== trace.revision) throw new Error('Model weights changed. Restart the walkthrough to inspect the current weights.')
        setTrace(fresh)
      }
      if (step === 4) {
        const gradients = await api<Trace>('/api/backprop/preview', request)
        if (operation.current !== id) return
        if (trace && gradients.revision !== trace.revision) throw new Error('Model weights changed. Restart this walkthrough or pause live training to inspect a stable model.')
        setTrace(gradients)
        setStep(5)
        await play(id, 'backward')
        return
      }
      if (step === 6 && !after) {
        const updated = await api<{ before: Trace; after: Trace }>('/api/backprop/step', {
          ...request, optimizer, learning_rate: learningRate, expected_revision: trace?.revision,
        })
        if (operation.current !== id) return
        setBefore(updated.before)
        setAfter(updated.after)
      }
      if (operation.current === id) setStep(step + 1)
    })
  }

  async function trainingAction(action: 'start' | 'pause' | 'resume' | 'stop' | 'reset') {
    if (action === 'reset' && !window.confirm('Replace the current weights with a new, untrained model?')) return
    setTrainingPending(true)
    setError('')
    try {
      if (action === 'reset') {
        setModel(await api<ModelInfo>('/api/model/reset', {}))
        invalidate()
      } else {
        // The WebSocket owns state transitions. The command response can precede them.
        await api<TrainingStatus>(`/api/training/${action}`, action === 'start' ? config : {})
      }
    } catch (error) { setError(errorText(error)) }
    finally { setTrainingPending(false) }
  }

  const graphTrace = mode === 'walkthrough' && step >= 7 && after ? after : trace
  const result = revealed >= 3 && (mode !== 'walkthrough' || step >= 3) ? mode === 'walkthrough' && step < 8 ? trace : graphTrace : null
  const graphRevealed = mode === 'walkthrough' && step < 2 ? Math.min(revealed, step === 0 ? 0 : 2) : revealed

  return <div className="app-shell">
    <header className="topbar">
      <div className="topbar-inner">
        <button className="brand" onClick={() => changeMode('predict')} aria-label="Neural Lab home"><span className="brand-icon"><BrainCircuit size={22} /></span><span>Neural<span>Lab</span><small>ML WORKBENCH</small></span></button>
        <nav className="mode-nav" aria-label="Learning modes">
          {modes.map(({ id, name, Icon }) => <button key={id} aria-current={mode === id ? 'page' : undefined} disabled={loading} onClick={() => changeMode(id)}><Icon size={16} /><span>{name}</span></button>)}
        </nav>
        <div className="top-status"><span className={`status-dot ${online ? 'green' : 'orange'}`} /> <span>{online ? 'Backend online' : 'Connecting…'}</span></div>
      </div>
    </header>
    <main className="workspace">
      <div className="page-heading">
        <div>
          <div className="dataset-tag"><span>MNIST</span><i /> Multilayer perceptron</div>
          <h1>{current.title}</h1>
          <p>{current.description}</p>
        </div>
        <div className="model-chip"><Cpu size={17} /><div><strong>{model?.origin ?? 'PyTorch model'}</strong><span>{model ? `${model.parameters.toLocaleString()} parameters · ${model.device.toUpperCase()}` : 'Model connection pending'}</span></div></div>
      </div>
      {error && <div className="error-banner" role="alert"><CircleAlert size={18} /><span>{error}</span><button aria-label="Dismiss error" onClick={() => setError('')}><X size={17} /></button></div>}
      {mode === 'train' && <Suspense fallback={<div className="panel loading-panel">Loading training controls…</div>}>
        <TrainingDashboard status={status} config={config} online={online} pending={trainingPending} onConfig={setConfig} onAction={action => void trainingAction(action)} />
      </Suspense>}
      <div className="workbench-grid">
        <DigitCanvas pixels={pixels} label={label} source={source} sampleIndex={sample?.index ?? null} loading={loading}
          active={phase?.direction === 'forward' && phase.layer === 0} onSource={changeSource}
          onSample={() => void readSample()} onClear={clear} onDraw={draw}
          onPredict={mode === 'predict' ? () => predict(false) : undefined} predictDisabled={disabled || busy} />
        <NeuralNetwork selection={selection} trace={graphTrace} phase={phase} revealed={graphRevealed} speed={speed}
          showGradients={mode === 'walkthrough' && (step === 5 || step === 6)} showProbabilities={mode !== 'walkthrough' || step >= 3}
          count={count} reducedMotion={reducedMotion} busy={busy || loading} onCount={changeSelection} onFocus={next => changeSelection(count, next)} />
        <PredictionBars result={result} before={mode === 'walkthrough' && step === 8 ? before : null} />
      </div>
      {mode !== 'train' && <PropagationControls step={step} walkthrough={mode === 'walkthrough'} trace={trace} before={before} after={after}
        label={label} speed={speed} busy={busy} disabled={disabled} training={training} optimizer={optimizer}
        learningRate={learningRate} onForward={() => predict(true)} onAdvance={advance} onPrevious={() => setStep(v => v - 1)}
        onRestart={invalidate} onSpeed={setSpeed} onOptimizer={setOptimizer} onRate={setLearningRate}
        onLabel={source === 'draw' ? value => { if (step > 3) invalidate(); setManualLabel(value) } : undefined} />}
      <MathExplanation />
      <footer className="page-footer"><span><Activity size={14} /> PyTorch · Actual model values</span><span><MousePointer2 size={14} /> Select a neuron to inspect it</span><a href="/api/health" target="_blank" rel="noreferrer">API health <ArrowUpRight size={13} /></a></footer>
    </main>
  </div>
}
