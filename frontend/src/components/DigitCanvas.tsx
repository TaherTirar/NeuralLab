import { useEffect, useRef, type PointerEvent } from 'react'
import { ArrowRight, Grid2X2, Pencil, RotateCcw, Shuffle } from 'lucide-react'
import { normalizeDrawing, side } from '../services/pixels'

export function PixelGrid({ pixels, className = '', title }: { pixels: number[]; className?: string; title: string }) {
  const canvas = useRef<HTMLCanvasElement>(null)
  useEffect(() => {
    const context = canvas.current?.getContext('2d')
    if (!context) return
    const image = context.createImageData(side, side)
    pixels.forEach((value, i) => {
      image.data.set([7 + value * 216, 13 + value * 233, 22 + value * 233, 255], i * 4)
    })
    context.putImageData(image, 0, 0)
  }, [pixels])
  return <canvas className={`pixel-grid ${className}`} ref={canvas} width={side} height={side} role="img" aria-label={title} />
}

interface Props {
  pixels: number[]
  source: 'sample' | 'draw'
  label: number | null
  sampleIndex: number | null
  loading: boolean
  active: boolean
  onSource: (source: Props['source']) => void
  onSample: () => void
  onClear: () => void
  onDraw: (pixels: number[]) => void
  onPredict?: () => void
  predictDisabled?: boolean
}

export default function DigitCanvas({ pixels, source, label, sampleIndex, loading, active, onSource, onSample, onClear, onDraw, onPredict, predictDisabled }: Props) {
  const canvas = useRef<HTMLCanvasElement>(null)
  const pointer = useRef<number | null>(null)
  const last = useRef<[number, number]>([0, 0])

  function stroke(event: PointerEvent<HTMLCanvasElement>, start = false) {
    const target = event.currentTarget
    const rect = target.getBoundingClientRect()
    const point: [number, number] = [
      (event.clientX - rect.left) * target.width / rect.width,
      (event.clientY - rect.top) * target.height / rect.height,
    ]
    const context = target.getContext('2d', { willReadFrequently: true })
    if (!context) return
    context.lineWidth = 20
    context.lineCap = 'round'
    context.strokeStyle = context.fillStyle = '#e6f5ff'
    context.beginPath()
    if (start) {
      context.arc(...point, 10, 0, Math.PI * 2)
      context.fill()
    } else {
      context.moveTo(...last.current)
      context.lineTo(...point)
      context.stroke()
    }
    last.current = point
  }

  function finish(event: PointerEvent<HTMLCanvasElement>) {
    if (pointer.current !== event.pointerId) return
    pointer.current = null
    const target = event.currentTarget
    const context = target.getContext('2d', { willReadFrequently: true })
    if (context) onDraw(normalizeDrawing(context.getImageData(0, 0, target.width, target.height).data, target.width, target.height))
  }

  function clear() {
    canvas.current?.getContext('2d')?.clearRect(0, 0, 280, 280)
    onClear()
  }

  return <section className="panel input-panel" aria-labelledby="input-title">
    <header className="panel-heading">
      <div className="section-icon"><Grid2X2 size={17} /></div>
      <div><h2 id="input-title">Input digit</h2><p>28 × 28 grayscale image</p></div>
    </header>
    <div className="input-body">
      <div className="segmented input-switch" aria-label="Input source">
        <button type="button" aria-pressed={source === 'sample'} onClick={() => onSource('sample')}>MNIST sample</button>
        <button type="button" aria-pressed={source === 'draw'} onClick={() => onSource('draw')}><Pencil size={13} /> Draw</button>
      </div>
      <div className={`digit-stage ${active ? 'stage-active' : ''}`}>
        {source === 'sample'
          ? <PixelGrid pixels={pixels} title="MNIST digit pixels" />
          : <canvas ref={canvas} width={280} height={280} className="draw-canvas" aria-label="Draw a handwritten digit here"
            onPointerDown={event => {
              if (pointer.current !== null || event.button !== 0) return
              pointer.current = event.pointerId
              event.currentTarget.setPointerCapture(event.pointerId)
              stroke(event, true)
            }}
            onPointerMove={event => { if (pointer.current === event.pointerId) stroke(event) }}
            onPointerUp={finish} onPointerCancel={finish} onLostPointerCapture={finish}
          />}
        <span className="image-grid" aria-hidden="true" />
        {loading && <div className="canvas-message">Loading MNIST…</div>}
        {!loading && source === 'draw' && !pixels.some(Boolean) && <div className="canvas-message">Draw a digit</div>}
      </div>
      <div className="input-caption">
        <span>{source === 'sample' ? sampleIndex === null ? 'MNIST test set' : `Test image #${sampleIndex.toLocaleString()}` : 'Your drawing'}</span>
        {label !== null && <span className="label-pill">Label <strong>{label}</strong></span>}
      </div>
      <div className="digit-actions">
        <button className="button secondary" disabled={loading} onClick={onSample}><Shuffle size={15} /> New sample</button>
        <button className="button icon-button secondary" disabled={loading} onClick={clear} aria-label="Clear canvas" title="Clear canvas"><RotateCcw size={15} /></button>
      </div>
      <div className="normalized">
        <PixelGrid pixels={pixels} title="Normalized 28 by 28 model input" />
        <div><strong>Normalized input</strong><small>784 values · 0 to 1</small></div>
      </div>
      {onPredict && <button className="button digit-predict" disabled={predictDisabled} onClick={onPredict}>Run prediction <ArrowRight size={15} /></button>}
    </div>
  </section>
}
