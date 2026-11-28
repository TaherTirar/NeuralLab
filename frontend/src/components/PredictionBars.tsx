import { motion, useReducedMotion } from 'framer-motion'
import { Activity, Check, CircleAlert, Target } from 'lucide-react'
import type { Prediction } from '../services/api'

function percentage(value: number) {
  const scaled = value * 100
  if (scaled > 0 && scaled < 0.01) return '<0.01%'
  if (scaled > 99.99 && scaled < 100) return '>99.99%'
  return `${scaled.toFixed(2)}%`
}

function difference(value: number) {
  if (value === 0) return '0.00'
  const magnitude = Math.abs(value)
  return `${value > 0 ? '+' : '−'}${magnitude < 0.01 ? '‹0.01' : magnitude.toFixed(2)}`
}

export default function PredictionBars({ result, before }: { result: Prediction | null; before?: Prediction | null }) {
  const reduced = useReducedMotion()
  const match = result?.label == null ? null : result.label === result.digit
  return <section className="panel predictions-panel" aria-labelledby="prediction-title">
    <header className="panel-heading">
      <div className="section-icon"><Activity size={18} /></div>
      <div><h2 id="prediction-title">Predictions</h2><p>Softmax probabilities</p></div>
    </header>
    <div className="prediction-body">
      <div className={`prediction-summary ${result ? 'has-result' : ''}`}>
        <div className="predicted-digit">{result?.digit ?? <Target size={24} />}</div>
        <div className="prediction-summary-copy"><span>Predicted digit</span><strong>{result ? `${percentage(result.probabilities[result.digit])} confidence` : 'Awaiting prediction'}</strong>
          {match !== null && <small className={`outcome ${match ? 'match' : 'mismatch'}`}>{match ? <Check size={12} /> : <CircleAlert size={12} />}{match ? 'Correct prediction' : `Expected digit ${result?.label}`}</small>}
        </div>
      </div>
      <div className="probability-header"><span>Digit</span><span>Probability</span></div>
      <ol className="probability-list" aria-label="Prediction probability distribution">
        {Array.from({ length: 10 }, (_, digit) => {
          const value = result?.probabilities[digit]
          const change = value !== undefined && before ? (value - before.probabilities[digit]) * 100 : null
          return <li key={digit} className={result?.digit === digit ? 'probability-winner' : ''}>
            <span className="class-index">{digit}</span>
            <div className="probability-track">
              <motion.div initial={false} animate={{ width: `${(value ?? 0) * 100}%` }} transition={{ duration: reduced ? 0 : 0.4 }} />
              {before && <i style={{ left: `${before.probabilities[digit] * 100}%` }} title="Previous value" />}
            </div>
            <span className="probability-value" title={value === undefined ? undefined : `${(value * 100).toPrecision(6)}%`}>{value === undefined ? '—' : percentage(value)}</span>
            {change !== null && <span className="probability-change" title={`Change: ${change.toPrecision(4)} percentage points`}>{difference(change)}</span>}
          </li>
        })}
      </ol>
      {before && <div className="prediction-footer">Marks show previous values · change in percentage points</div>}
    </div>
  </section>
}
