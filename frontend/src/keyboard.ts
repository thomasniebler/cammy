// Virtual keyboard on the table (backend: common/virtual_keyboard.py): state and drawing.

export interface KeyboardStatus {
  state: 'off' | 'placing' | 'checking' | 'typing'
  hint: string
  locked?: boolean // the measured positions cannot be used right now
  progress?: number // 0-1: how long the flat hand has been held
  version: number // changes with the keys
  target?: string // key to tap for the check
  last_key?: string // key tapped just now
  shift?: boolean
}

export interface KeyboardKey {
  id: string
  label: string
  polygon: [number, number][] // corners in picture coordinates (0-1)
}

export const KEYBOARD_OFF: KeyboardStatus = { state: 'off', hint: '', version: 0 }

export type KeyLook = 'target' | 'tapped' | 'held' | 'plain'

export function keyLook(id: string, status: KeyboardStatus): KeyLook {
  if (id === status.last_key) return 'tapped'
  if (id === status.target) return 'target'
  if (id === 'shift' && status.shift) return 'held'
  return 'plain'
}

const COLOURS: Record<KeyLook, { fill: string; stroke: string }> = {
  tapped: { fill: 'rgba(34, 197, 94, 0.65)', stroke: '#22c55e' },
  target: { fill: 'rgba(245, 158, 11, 0.6)', stroke: '#f59e0b' },
  held: { fill: 'rgba(59, 130, 246, 0.55)', stroke: '#3b82f6' },
  plain: { fill: 'rgba(17, 24, 39, 0.35)', stroke: 'rgba(255, 255, 255, 0.85)' },
}

/** Letters as they will be typed. */
export function keyLabel(key: KeyboardKey, shift: boolean | undefined): string {
  return shift && /^\p{Ll}$/u.test(key.label) && key.label !== 'ß' ? key.label.toUpperCase() : key.label
}

export function drawKeyboard(
  ctx: CanvasRenderingContext2D,
  keys: KeyboardKey[],
  status: KeyboardStatus,
  width: number,
  height: number,
) {
  if (status.state === 'off') return
  ctx.save()
  ctx.textAlign = 'center'
  ctx.textBaseline = 'middle'
  ctx.lineWidth = 1.5
  for (const key of keys) {
    const corners = key.polygon.map(([x, y]) => [x * width, y * height])
    const { fill, stroke } = COLOURS[status.locked ? 'plain' : keyLook(key.id, status)]
    ctx.beginPath()
    corners.forEach(([x, y], i) => (i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y)))
    ctx.closePath()
    ctx.fillStyle = fill
    ctx.fill()
    ctx.strokeStyle = stroke
    ctx.stroke()
    const cx = corners.reduce((sum, c) => sum + c[0], 0) / corners.length
    const cy = corners.reduce((sum, c) => sum + c[1], 0) / corners.length
    ctx.font = `${Math.max(11, Math.round(height / 32))}px sans-serif`
    ctx.fillStyle = 'white'
    ctx.fillText(keyLabel(key, status.shift), cx, cy)
  }
  ctx.restore()
}
