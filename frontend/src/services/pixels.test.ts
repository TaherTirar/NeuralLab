import { describe, expect, it } from 'vitest'
import { blankPixels, normalizeDrawing } from './pixels'
import { selectionFor, sizes } from './api'

describe('drawing preprocessing', () => {
  it('returns 784 black pixels for a blank transparent canvas', () => {
    expect(normalizeDrawing(new Uint8ClampedArray(32 * 32 * 4), 32, 32)).toEqual(blankPixels())
  })

  it('preserves a non-square aspect ratio and centers off-center ink', () => {
    const rgba = new Uint8ClampedArray(80 * 70 * 4)
    for (let y = 10; y < 50; y++) {
      for (let x = 2; x < 12; x++) rgba[(y * 80 + x) * 4 + 3] = 200
    }
    const pixels = normalizeDrawing(rgba, 80, 70)
    const ink = pixels.flatMap((value, i) => value > 0 ? [{ x: i % 28, y: Math.floor(i / 28) }] : [])
    expect(pixels).toHaveLength(784)
    expect(Math.max(...pixels)).toBeCloseTo(200 / 255)
    expect(new Set(ink.map(p => p.x)).size).toBe(5)
    expect(new Set(ink.map(p => p.y)).size).toBe(20)
    const centerX = ink.reduce((sum, p) => sum + p.x, 0) / ink.length
    const centerY = ink.reduce((sum, p) => sum + p.y, 0) / ink.length
    expect(Math.abs(centerX - 13.5)).toBeLessThanOrEqual(0.5)
    expect(Math.abs(centerY - 13.5)).toBeLessThanOrEqual(0.5)
  })
})

it('selects unique legal neuron indices, retains the focus, and displays every output', () => {
  const pixels = blankPixels()
  pixels[280] = 0.9
  pixels[281] = 0.3
  const sample = selectionFor(pixels, 12, [{ layer: 0, index: 783 }, { layer: 1, index: 127 }])
  expect(sample[0]).toContain(783)
  expect(sample[0]).toContain(280)
  expect(sample[1]).toContain(127)
  sample.forEach((layer, i) => {
    expect(new Set(layer).size).toBe(i === 3 ? 10 : 12)
    expect(layer.every(index => index >= 0 && index < sizes[i])).toBe(true)
  })
  expect(sample[3]).toEqual([0, 1, 2, 3, 4, 5, 6, 7, 8, 9])
})
