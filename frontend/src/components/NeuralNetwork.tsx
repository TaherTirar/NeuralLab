import { scalePoint, select, zoom, zoomIdentity, type ZoomBehavior } from 'd3'
import { Expand, Minus, Plus, ScanSearch, SlidersHorizontal, Waypoints } from 'lucide-react'
import { useEffect, useMemo, useRef, useState, type FormEvent } from 'react'
import { layerNames, sizes, type Trace } from '../services/api'
import Connection, { edgePath, type GraphEdge } from './Connection'
import Neuron, { type NodePosition } from './Neuron'

export interface Phase { layer: number; direction: 'forward' | 'backward'; id: number }
type Focus = { layer: number; index: number }
const edgeKey = (edge: Pick<GraphEdge, 'layer' | 'source' | 'target'>) => `${edge.layer}:${edge.source}:${edge.target}`
const format = (value?: number | null) => value == null ? '—' : value.toPrecision(5)

export default function NeuralNetwork({ selection, trace, phase, revealed, speed, count, reducedMotion, busy, showGradients, showProbabilities, onCount, onFocus }: {
  selection: number[][]; trace: Trace | null; phase: Phase | null; revealed: number; speed: number
  showGradients: boolean; showProbabilities: boolean
  count: number; reducedMotion: boolean; busy: boolean; onCount: (count: number) => void; onFocus: (focus: Focus) => void
}) {
  const svg = useRef<SVGSVGElement>(null)
  const viewport = useRef<SVGGElement>(null)
  const zoomer = useRef<ZoomBehavior<SVGSVGElement, unknown> | null>(null)
  const [inspect, setInspect] = useState(false)
  const [node, setNode] = useState<Focus | null>(null)
  const [edgeId, setEdgeId] = useState<string | null>(null)
  const [searchLayer, setSearchLayer] = useState(0)
  const [searchIndex, setSearchIndex] = useState(0)

  useEffect(() => {
    if (!svg.current) return
    const root = select(svg.current)
    const behavior = zoom<SVGSVGElement, unknown>().extent([[0, 0], [630, 300]]).scaleExtent([0.8, 3])
      .filter(event => event.type === 'wheel' ? event.ctrlKey : !event.button)
      .on('zoom', event => select(viewport.current).attr('transform', event.transform.toString()))
    root.call(behavior).on('dblclick.zoom', null)
    zoomer.current = behavior
    return () => { root.on('.zoom', null); zoomer.current = null }
  }, [])

  const { columns, edges } = useMemo(() => {
    const xs = [55, 220, 390, 557]
    const columns: NodePosition[][] = selection.map((indices, layer) => {
      const y = scalePoint<number>().domain(indices).range(layer === 3 ? [23, 271] : [35, 250])
      return indices.map(index => ({ layer, index, x: xs[layer], y: y(index)!, data: trace?.layers[layer].find(item => item.index === index) }))
    })
    const edgeValues = new Map(trace?.connections.map(edge => [edgeKey(edge), edge]))
    const edges = columns.slice(0, -1).flatMap((nodes, layer): GraphEdge[] => nodes.flatMap(from =>
      columns[layer + 1].map(to => {
        const key = { layer, source: from.index, target: to.index }
        const values = edgeValues.get(edgeKey(key))
        return { ...key, weight: 0, gradient: null, ...values, from, to, measured: Boolean(values) }
      })
    ))
    return { columns, edges }
  }, [selection, trace])

  const backward = phase?.direction === 'backward' || showGradients
  const strength = (position: NodePosition) => {
    if (position.layer > revealed || !position.data) return 0
    if (position.layer === 3) return showProbabilities ? trace?.probabilities[position.index] || 0 : Math.tanh(Math.abs(position.data.activation) / 2)
    return position.layer === 0 ? position.data.activation : Math.tanh(position.data.activation / 2)
  }
  const particles = phase && !reducedMotion ? edges.filter(edge => edge.layer === phase.layer)
    .map(edge => ({ edge, signal: phase.direction === 'backward' ? Math.abs(edge.gradient ?? 0) : Math.abs(edge.weight * (edge.from.data?.activation ?? 0)) }))
    .filter(({ signal }) => signal > 0).sort((a, b) => b.signal - a.signal).slice(0, 24) : []
  const selectedEdge = edgeId ? edges.find(edge => edgeKey(edge) === edgeId) : undefined
  const selectedNode = node ? columns[node.layer].find(item => item.index === node.index) : undefined
  const connected = selectedNode ? edges.filter(edge => edge.from === selectedNode || edge.to === selectedNode) : []

  function navigate(factor?: number) {
    if (!svg.current || !zoomer.current) return
    const root = select(svg.current)
    const target = reducedMotion ? root : root.transition().duration(180)
    if (factor === undefined) zoomer.current.transform(target, zoomIdentity)
    else zoomer.current.scaleBy(target, factor)
  }

  function chooseNode(point: Focus) {
    setNode(point)
    setEdgeId(null)
    setSearchLayer(point.layer)
    setSearchIndex(point.index)
    setInspect(true)
  }

  function locate(event: FormEvent) {
    event.preventDefault()
    const point = { layer: searchLayer, index: searchIndex }
    if (!selection[point.layer].includes(point.index)) onFocus(point)
    chooseNode(point)
  }

  return <section className="panel network-panel" aria-labelledby="network-title">
    <header className="panel-heading network-heading">
      <div className="section-icon"><Waypoints size={18} /></div>
      <div><h2 id="network-title">Network architecture</h2><p>784 → 128 → 64 → 10 <span className="network-type">· Fully connected MLP</span></p></div>
      <button className="button secondary compact inspect-button" aria-expanded={inspect} onClick={() => setInspect(value => !value)}><ScanSearch size={15} /> Inspect</button>
    </header>
    <div className="network-toolbar">
      <div className="plot-legend">
        <span><i className="legend-dot" /> Neuron</span>
        <span><i className="legend-line" /> Forward</span>
        <span><i className="legend-line orange" /> Gradient +</span>
        <span><i className="legend-line purple" /> Gradient −</span>
        {trace?.connections.some(edge => edge.delta) && <span><i className="legend-line mint" /> Updated weight</span>}
      </div>
      <label className="density"><SlidersHorizontal size={14} /><span className="sr-only">Neurons shown per sampled layer</span>
        <select value={count} disabled={busy} onChange={event => onCount(Number(event.target.value))}>
          {[6, 8, 12, 16].map(value => <option value={value} key={value}>{value} shown</option>)}
        </select>
      </label>
    </div>
    <div className="network-plot">
      <div className="layer-labels" aria-label="Network layers">
        {['Input', 'Hidden 1', 'Hidden 2', 'Output'].map((label, index) => <div key={label}><strong>{label}</strong><span>{sizes[index]} neurons</span></div>)}
      </div>
      <div className="graph-scroll">
        <svg ref={svg} viewBox="0 0 630 300" className="network-svg" aria-label="Sampled fully connected neural network" role="group">
          <g ref={viewport}>
            {columns.map((nodes, layer) => <line key={layer} x1={nodes[0].x} x2={nodes[0].x} y1={15} y2={276} stroke="#254055" strokeOpacity=".55" strokeDasharray="2 6" />)}
            {edges.map(edge => {
              const key = edgeKey(edge)
              const emphasized = key === edgeId || !!(node && ((edge.from.layer === node.layer && edge.source === node.index) || (edge.to.layer === node.layer && edge.target === node.index)))
              return <Connection key={key} edge={edge} emphasized={emphasized} changed={Boolean(edge.delta)} backward={backward}
                onSelect={() => { setEdgeId(key); setNode(null); setInspect(true) }} />
            })}
            {particles.map(({ edge }, i) => <circle key={`${phase?.id}-${edgeKey(edge)}`} r={i < 6 ? 2.7 : 1.7} className="signal-particle"
              fill={phase?.direction === 'backward' ? (edge.gradient ?? 0) < 0 ? '#bb8bff' : '#ffaf6e' : '#7aebff'}>
              <animateMotion path={edgePath(edge, phase?.direction === 'backward')} dur={`${(0.42 + (i % 6) * 0.06) / speed}s`} begin={`${(i % 5) * 0.035 / speed}s`} repeatCount="indefinite" />
            </circle>)}
            {columns.flatMap(nodes => nodes.map(point => <Neuron key={`${point.layer}:${point.index}`} node={point} strength={strength(point)}
              selected={node?.layer === point.layer && node.index === point.index}
              predicted={showProbabilities && revealed >= 3 && point.layer === 3 && trace?.digit === point.index}
              pulse={phase?.direction === 'forward' ? point.layer === phase.layer && strength(point) > 0.2 : phase?.direction === 'backward' && point.layer === phase.layer + 1 && Boolean(point.data?.gradient)}
              onSelect={() => chooseNode(point)} />))}
            {columns.slice(0, 3).map((nodes, i) => <text key={i} x={nodes[0].x} y="279" textAnchor="middle" className="omitted">{sizes[i] - nodes.length} omitted</text>)}
          </g>
        </svg>
      </div>
      <div className="zoom-controls" aria-label="Graph zoom">
        <button onClick={() => navigate(1.25)} title="Zoom in" aria-label="Zoom in"><Plus size={15} /></button>
        <button onClick={() => navigate(0.8)} title="Zoom out" aria-label="Zoom out"><Minus size={15} /></button>
        <button onClick={() => navigate()} title="Reset view" aria-label="Reset view"><Expand size={13} /></button>
      </div>
    </div>
    <footer className="network-footer"><span><span className="status-dot blue" /> Representative view</span><span>All 986 neurons participate in computation.</span></footer>
    {inspect && <div className="inspector">
      <form className="inspect-search" onSubmit={locate}>
        <label>Layer<select value={searchLayer} onChange={event => { setSearchLayer(Number(event.target.value)); setSearchIndex(0) }}>{layerNames.map((name, i) => <option key={name} value={i}>{name}</option>)}</select></label>
        <label>Neuron index<input type="number" min={0} max={sizes[searchLayer] - 1} required value={searchIndex} onChange={event => setSearchIndex(event.target.valueAsNumber || 0)} /></label>
        <button className="button secondary compact" disabled={busy}>Locate</button>
      </form>
      {selectedNode ? <div className="inspect-details">
        <div><small>{selectedNode.layer === 3 ? 'Logit' : 'Activation'}</small><strong>{format(selectedNode.layer <= revealed ? selectedNode.data?.activation : null)}</strong></div>
        <div><small>Preactivation z</small><strong>{format(selectedNode.data?.z)}</strong></div>
        <div><small>Bias</small><strong>{format(selectedNode.data?.bias)}</strong></div>
        <div><small>∂L/∂z</small><strong>{format(showGradients ? selectedNode.data?.gradient : null)}</strong></div>
        <label>Connections<select value="" onChange={event => { setEdgeId(event.target.value); setNode(null) }}>
          <option value="" disabled>Select a connection</option>
          {connected.map(edge => <option key={edgeKey(edge)} value={edgeKey(edge)}>{edge.source} → {edge.target} · {layerNames[edge.layer]} to {layerNames[edge.layer + 1]}</option>)}
        </select></label>
      </div> : selectedEdge ? <div className="inspect-details">
        <div><small>Connection</small><strong>{selectedEdge.source} → {selectedEdge.target}</strong></div>
        <div><small>Weight</small><strong>{trace ? format(selectedEdge.weight) : '—'}</strong></div>
        <div><small>∂L/∂W</small><strong>{format(showGradients ? selectedEdge.gradient : null)}</strong></div>
        <div><small>Weight change ΔW</small><strong>{format(selectedEdge.delta)}</strong></div>
      </div> : <p>Select a neuron or connection. Drag to pan, or use Ctrl + scroll to zoom.</p>}
    </div>}
  </section>
}
