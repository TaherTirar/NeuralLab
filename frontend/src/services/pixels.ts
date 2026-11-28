export const side = 28
export const blankPixels = () => Array<number>(side * side).fill(0)

export function normalizeDrawing(rgba: Uint8ClampedArray, width: number, height: number) {
  let left = width, right = -1, top = height, bottom = -1
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      if (rgba[(y * width + x) * 4 + 3] < 24) continue
      left = Math.min(left, x)
      right = Math.max(right, x)
      top = Math.min(top, y)
      bottom = Math.max(bottom, y)
    }
  }
  if (right < 0) return blankPixels()

  const cropWidth = right - left + 1
  const cropHeight = bottom - top + 1
  const scale = 20 / Math.max(cropWidth, cropHeight)
  const w = Math.max(1, Math.round(cropWidth * scale))
  const h = Math.max(1, Math.round(cropHeight * scale))
  const reduced = blankPixels()
  let mass = 0, weightedX = 0, weightedY = 0
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const xStart = left + Math.floor(x * cropWidth / w)
      const xEnd = left + Math.ceil((x + 1) * cropWidth / w)
      const yStart = top + Math.floor(y * cropHeight / h)
      const yEnd = top + Math.ceil((y + 1) * cropHeight / h)
      let alpha = 0
      for (let py = yStart; py < yEnd; py++) {
        for (let px = xStart; px < xEnd; px++) alpha += rgba[(py * width + px) * 4 + 3]
      }
      const value = alpha / (255 * (xEnd - xStart) * (yEnd - yStart))
      reduced[y * side + x] = value
      mass += value
      weightedX += x * value
      weightedY += y * value
    }
  }
  const centered = blankPixels()
  const dx = Math.max(0, Math.min(side - w, Math.round(13.5 - weightedX / mass)))
  const dy = Math.max(0, Math.min(side - h, Math.round(13.5 - weightedY / mass)))
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) centered[(y + dy) * side + x + dx] = reduced[y * side + x]
  }
  return centered
}
