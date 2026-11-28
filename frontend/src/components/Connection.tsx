import { linkHorizontal } from 'd3'
import type { EdgeData } from '../services/api'
import type { NodePosition } from './Neuron'

export interface GraphEdge extends EdgeData {
  from: NodePosition
  to: NodePosition
  measured: boolean
}

const link = linkHorizontal<{ source: [number, number]; target: [number, number] }, [number, number]>()

export function edgePath(edge: GraphEdge, reverse = false) {
  const a: [number, number] = [edge.from.x, edge.from.y]
  const b: [number, number] = [edge.to.x, edge.to.y]
  return link({ source: reverse ? b : a, target: reverse ? a : b }) ?? ''
}

export default function Connection({ edge, emphasized, changed, backward, onSelect }: {
  edge: GraphEdge; emphasized: boolean; changed: boolean; backward: boolean; onSelect: () => void
}) {
  const value = backward && edge.gradient != null ? edge.gradient : edge.weight
  const color = changed ? '#7afbd6' : backward ? value < 0 ? '#b783ff' : '#fca264' : value < 0 ? '#645caa' : '#3488bd'
  const intensity = Math.min(0.45, Math.sqrt(Math.abs(value)) * 0.45)
  return <path d={edgePath(edge)} className="connection" stroke={color} fill="none"
    strokeOpacity={emphasized ? 0.96 : changed ? 0.72 : 0.12 + intensity}
    strokeWidth={emphasized ? 2.1 : changed ? 1.1 : 0.8} onClick={onSelect}>
    <title>{`${edge.source} → ${edge.target}${edge.measured ? ` · weight ${edge.weight.toPrecision(4)}` : ''}`}</title>
  </path>
}
