import { Activity, BarChart3, Pause, Play, RotateCcw, Square } from 'lucide-react'
import { Area, AreaChart, Bar, BarChart, CartesianGrid, Cell, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { activeTraining, type TrainingConfig, type TrainingStatus } from '../services/api'

type Action = 'start' | 'pause' | 'resume' | 'stop' | 'reset'
const number = (value?: number) => value === undefined ? '—' : value.toFixed(4)
const percent = (value?: number) => value === undefined ? '—' : `${(value * 100).toFixed(1)}%`
const axis = { fill: '#8895ad', fontSize: 11 }
const tooltip = { contentStyle: { background: '#191e2a', border: '1px solid #364057', borderRadius: 8 }, itemStyle: { color: '#e5edf9' } }

function Chart({ title, subtitle, empty, children }: { title: string; subtitle: string; empty: boolean; children: React.ReactNode }) {
  return <section className="panel chart-panel">
    <header><strong>{title}</strong><p>{subtitle}</p></header>
    {empty ? <div className="chart-empty">Gathering data when training runs</div> : <div className="chart-plot">{children}</div>}
  </section>
}

export default function TrainingDashboard({ status, config, online, pending, onConfig, onAction }: {
  status?: TrainingStatus; config: TrainingConfig; online: boolean; pending: boolean
  onConfig: (config: TrainingConfig) => void; onAction: (action: Action) => void
}) {
  const state = status?.status ?? 'idle'
  const running = activeTraining(state)
  const paused = state === 'paused' || state === 'pausing'
  const current = running && status?.config ? status.config : config
  const progress = status?.batches && status.config ? ((status.epoch - 1) * status.batches + status.batch) / (status.config.epochs * status.batches) : 0
  const gradients = status?.gradients.map((norm, i) => ({ layer: ['Input → H1', 'H1 → H2', 'H2 → Output'][i], norm })) ?? []

  return <div className="training-content">
    <section className="panel training-panel" aria-labelledby="training-title">
      <header className="panel-heading"><div className="section-icon"><Activity size={18} /></div>
        <div><h2 id="training-title">Training controls</h2><p>54,000 training images · 6,000 validation images</p></div>
        <span className={`training-state state-${state}`}><span className="status-dot" />{state}</span>
      </header>
      <div className="training-controls">
        <form onSubmit={event => { event.preventDefault(); onAction('start') }}>
          <fieldset disabled={running || pending}>
            <label>Epochs<input type="number" min={1} max={100} required value={current.epochs || ''} onChange={event => onConfig({ ...config, epochs: event.target.valueAsNumber || 0 })} /></label>
            <label>Learning rate<input type="number" min={0.000001} max={0.1} step="any" required value={current.learning_rate || ''} onChange={event => onConfig({ ...config, learning_rate: event.target.valueAsNumber || 0 })} /></label>
            <label>Batch size<input type="number" min={16} max={1024} required value={current.batch_size || ''} onChange={event => onConfig({ ...config, batch_size: event.target.valueAsNumber || 0 })} /></label>
            <label>Optimizer<select value={current.optimizer} onChange={event => onConfig({ ...config, optimizer: event.target.value as TrainingConfig['optimizer'] })}><option>Adam</option><option>SGD</option></select></label>
          </fieldset>
          {!running && <button className="button primary" disabled={!online || pending}><Play size={15} fill="currentColor" /> Start training</button>}
        </form>
        <div className="training-buttons">
          {running && <button type="button" className="button primary" disabled={pending || state === 'stopping'} onClick={() => onAction(paused ? 'resume' : 'pause')}>
            {paused ? <Play size={15} /> : <Pause size={15} />} {paused ? 'Resume' : 'Pause'}
          </button>}
          <button className="button secondary" disabled={!running || pending || state === 'stopping'} onClick={() => onAction('stop')}><Square size={14} /> Stop</button>
          <button className="button secondary" disabled={running || pending || !online} onClick={() => onAction('reset')}><RotateCcw size={15} /> Reset model</button>
        </div>
      </div>
      <div className="training-progress"><div style={{ width: `${Math.max(0, progress) * 100}%` }} /></div>
      <dl className="live-metrics">
        {[
          ['Epoch', status?.epoch ? `${status.epoch} / ${status.config?.epochs}` : '—'],
          ['Batch', status?.batches ? `${status.batch} / ${status.batches}` : '—'],
          ['Train loss', number(status?.train_loss)], ['Validation loss', number(status?.val_loss)],
          ['Train accuracy', percent(status?.train_accuracy)], ['Validation accuracy', percent(status?.val_accuracy)],
          ['Learning rate', status?.config?.learning_rate ?? '—'], ['Duration', status?.config ? `${status.duration.toFixed(1)} s` : '—'],
        ].map(([label, value]) => <div key={label}><dt>{label}</dt><dd>{value}</dd></div>)}
      </dl>
      {status?.message && <div className="training-error" role="alert">{status.message}</div>}
    </section>
    <div className="chart-grid" aria-label="Training charts">
      <Chart title="Training loss" subtitle="Cross-entropy by sampled mini-batch" empty={!status?.history.length}>
        <ResponsiveContainer width="100%" height="100%"><AreaChart data={status?.history} margin={{ left: 0, right: 12, top: 8 }}>
          <defs><linearGradient id="loss-fill" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stopColor="#40d2fa" stopOpacity={0.32} /><stop offset="100%" stopColor="#40d2fa" stopOpacity={0.02} /></linearGradient></defs>
          <CartesianGrid vertical={false} stroke="#273042" strokeDasharray="3 4" />
          <XAxis dataKey="step" type="number" domain={['dataMin', 'dataMax']} tick={axis} /><YAxis width={45} tick={axis} />
          <Tooltip labelFormatter={step => `Batch ${step}`} formatter={value => Number(value).toFixed(4)} {...tooltip} />
          <Area type="linear" dataKey="loss" name="Loss" stroke="#40d2fa" fill="url(#loss-fill)" isAnimationActive={false} />
        </AreaChart></ResponsiveContainer>
      </Chart>
      <Chart title="Validation accuracy" subtitle="Held-out accuracy at the end of each epoch" empty={!status?.epochs.length}>
        <ResponsiveContainer width="100%" height="100%"><LineChart data={status?.epochs} margin={{ left: 0, right: 16, top: 8 }}>
          <CartesianGrid vertical={false} stroke="#273042" strokeDasharray="3 4" />
          <XAxis dataKey="epoch" tick={axis} /><YAxis width={48} domain={[0, 1]} tickFormatter={percent} tick={axis} />
          <Tooltip labelFormatter={epoch => `Epoch ${epoch}`} formatter={value => percent(Number(value))} {...tooltip} />
          <Line dataKey="accuracy" name="Accuracy" type="linear" stroke="#72e1b3" strokeWidth={2} dot={{ r: 4 }} isAnimationActive={false} />
        </LineChart></ResponsiveContainer>
      </Chart>
      <Chart title="Gradient norm by layer" subtitle="L2 norm of the latest sampled weight and bias gradients" empty={!gradients.length}>
        <ResponsiveContainer width="100%" height="100%"><BarChart data={gradients} margin={{ left: 0, right: 12, top: 8 }}>
          <CartesianGrid vertical={false} stroke="#273042" strokeDasharray="3 4" />
          <XAxis dataKey="layer" tick={axis} /><YAxis width={48} tick={axis} />
          <Tooltip formatter={value => Number(value).toPrecision(4)} {...tooltip} />
          <Bar dataKey="norm" name="L2 norm" radius={[4, 4, 0, 0]} maxBarSize={44} isAnimationActive={false}>
            {gradients.map(({ layer }, i) => <Cell key={layer} fill={['#f2a06d', '#e688b2', '#ad8afa'][i]} />)}
          </Bar>
        </BarChart></ResponsiveContainer>
      </Chart>
      <Chart title="Weight distribution" subtitle="Histogram of all connection weights in the model" empty={!status?.weights.length}>
        <ResponsiveContainer width="100%" height="100%"><BarChart data={status?.weights} margin={{ left: 0, right: 12, top: 8 }}>
          <CartesianGrid vertical={false} stroke="#273042" strokeDasharray="3 4" />
          <XAxis dataKey="weight" tickFormatter={value => Number(value).toFixed(2)} tick={axis} /><YAxis width={58} tick={axis} tickFormatter={value => value >= 1000 ? `${Math.round(value / 1000)}k` : value} />
          <Tooltip labelFormatter={value => `Bin centered at ${Number(value).toPrecision(3)}`} {...tooltip} />
          <Bar dataKey="count" name="Weights" fill="#5d8dfa" radius={[2, 2, 0, 0]} isAnimationActive={false} />
        </BarChart></ResponsiveContainer>
      </Chart>
    </div>
    <div className="live-preview-label"><BarChart3 size={17} /> Live network snapshot</div>
  </div>
}
