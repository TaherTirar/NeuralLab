export const sizes = [784, 128, 64, 10]
export const layerNames = ['Input', 'Hidden layer 1', 'Hidden layer 2', 'Output']

export interface Digit {
  pixels: number[]
  label: number | null
}

export interface Sample extends Digit {
  index: number
}

export interface NeuronData {
  index: number
  activation: number
  z: number | null
  bias: number | null
  gradient: number | null
}

export interface EdgeData {
  layer: number
  source: number
  target: number
  weight: number
  gradient: number | null
  delta?: number
}

export interface Prediction {
  revision: number
  digit: number
  probabilities: number[]
  logits: number[]
  label: number | null
  loss: number | null
  error?: number[]
}

export interface Trace extends Prediction {
  layers: NeuronData[][]
  connections: EdgeData[]
  gradient_norms?: number[]
}

export interface TraceRequest extends Digit {
  selection: number[][]
}

export type Optimizer = 'Adam' | 'SGD'

export interface TrainingConfig {
  epochs: number
  batch_size: number
  learning_rate: number
  optimizer: Optimizer
}

export interface TrainingStatus {
  status: 'idle' | 'loading' | 'running' | 'pausing' | 'paused' | 'stopping' | 'stopped' | 'completed' | 'error'
  config: TrainingConfig | null
  message: string | null
  run_id: number
  revision: number
  epoch: number
  batch: number
  batches: number
  duration: number
  train_loss?: number
  train_accuracy?: number
  val_loss?: number
  val_accuracy?: number
  val_epoch?: number
  history: { step: number; loss: number }[]
  epochs: { epoch: number; accuracy: number; loss: number }[]
  gradients: number[]
  weights: { weight: number; count: number }[]
}

export interface ModelInfo {
  architecture: number[]
  parameters: number
  origin: string
  device: string
  revision: number
}

export const activeTraining = (status?: TrainingStatus['status']) =>
  status !== undefined && ['loading', 'running', 'pausing', 'paused', 'stopping'].includes(status)

export async function api<T>(path: string, payload?: object, signal?: AbortSignal): Promise<T> {
  const response = await fetch(path, {
    method: payload ? 'POST' : 'GET',
    headers: payload ? { 'Content-Type': 'application/json' } : undefined,
    body: payload ? JSON.stringify(payload) : undefined,
    signal,
  })
  if (!response.ok) {
    const problem = await response.json().catch(() => null)
    const detail = problem?.detail
    const message = Array.isArray(detail)
      ? detail.map((issue: { loc: string[]; msg: string }) => `${issue.loc.slice(1).join('.')} ${issue.msg}`).join(' · ')
      : detail
    throw new Error(message || `API request failed (${response.status}).`)
  }
  return response.json()
}

export function selectionFor(pixels: number[], count: number, focuses: { layer: number; index: number }[] = []) {
  const selection = sizes.map((size, layer) => {
    if (layer === 0 && pixels.some(Boolean)) {
      const ranked = pixels.map((value, index) => ({ value, index }))
        .sort((a, b) => b.value - a.value || a.index - b.index)
      // Spread picks over ink pixels so the displayed input samples cover the digit.
      const ink = ranked.filter(pixel => pixel.value > 0.05).sort((a, b) => a.index - b.index)
      if (ink.length >= count) return Array.from({ length: count }, (_, i) => ink[Math.floor((i + 0.5) * ink.length / count)].index)
      return ranked.slice(0, count).map(pixel => pixel.index).sort((a, b) => a - b)
    }
    const visible = layer === 3 ? 10 : count
    return Array.from({ length: visible }, (_, i) => Math.floor(i * size / visible))
  })
  for (const { layer, index } of focuses) {
    if (selection[layer].includes(index)) continue
    selection[layer][0] = index
    selection[layer].sort((a, b) => a - b)
  }
  return selection
}
