import type { NeuronData } from '../services/api'

export interface NodePosition {
  layer: number
  index: number
  x: number
  y: number
  data?: NeuronData
}

export default function Neuron({ node, strength, selected, predicted, pulse, onSelect }: {
  node: NodePosition; strength: number; selected: boolean; predicted: boolean; pulse: boolean; onSelect: () => void
}) {
  const { layer, index, x, y, data } = node
  const opacity = 0.18 + strength * 0.78
  return <g transform={`translate(${x},${y})`} className={`network-neuron ${selected ? 'selected-neuron' : ''}`}
    tabIndex={0} role="button" aria-label={`Layer ${layer}, neuron ${index}`} onClick={onSelect} onKeyDown={event => {
      if (event.key === 'Enter' || event.key === ' ') { event.preventDefault(); onSelect() }
    }}>
    <title>{data ? `Neuron ${index} · activation ${data.activation.toPrecision(4)}` : `Neuron ${index}`}</title>
    <circle r={15} fill="transparent" />
    {(predicted || selected || pulse) && <circle className={pulse ? 'pulse-ring' : 'node-ring'} r={11} />}
    <circle r={layer === 3 ? 6.2 : 6.7} className="node-surface" fill={strength > 0.16 ? '#127cce' : '#11283f'} stroke="#51afff" strokeOpacity={opacity} />
    <circle r={2.5} fill={predicted ? '#a7f4ff' : '#55c9fc'} opacity={opacity} />
    {layer === 3 && <text x={16} y={4} className={predicted ? 'output-label winner-label' : 'output-label'}>{index}</text>}
  </g>
}
