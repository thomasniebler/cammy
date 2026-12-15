// State and trail handling for the pointer debug view (issue #9).
// Messages come from the backend as `pointer_debug` over the WebSocket.

export interface PointerDebugMessage {
  type: 'pointer_debug'
  active: boolean
  engaged?: boolean
  raw?: [number, number] | null // measured fingertip (camera coordinates 0-1)
  track?: [number, number] // filtered position
  target?: [number, number] | null // where the cursor is put (track + lookahead)
  status?: 'start' | 'ok' | 'rejected' | 'coast' | ''
  speed?: number
  button?: boolean
}

export interface TrailPoint {
  raw: [number, number] | null
  track: [number, number]
  target: [number, number] | null
  status: string
}

export interface PointerDebugState {
  active: boolean
  engaged: boolean
  speed: number
  button: boolean
  trail: TrailPoint[]
}

export const TRAIL_LENGTH = 45 // 1.5 s at 30 fps

export const emptyPointerDebug: PointerDebugState = {
  active: false,
  engaged: false,
  speed: 0,
  button: false,
  trail: [],
}

export function applyPointerDebug(
  state: PointerDebugState,
  msg: PointerDebugMessage,
): PointerDebugState {
  if (!msg.active || !msg.track) {
    // The track ended: keep the trail so the last moments stay visible, but mark idle
    return { ...state, active: false, speed: 0, button: false }
  }
  const point: TrailPoint = {
    raw: msg.raw ?? null,
    track: msg.track,
    target: msg.target ?? null,
    status: msg.status ?? '',
  }
  // A new track starts: drop the trail of the previous one
  const base = state.active && msg.status !== 'start' ? state.trail : []
  return {
    active: true,
    engaged: !!msg.engaged,
    speed: msg.speed ?? 0,
    button: !!msg.button,
    trail: [...base, point].slice(-TRAIL_LENGTH),
  }
}

export function describeStatus(state: PointerDebugState): string {
  if (!state.active) return 'pointer idle'
  const last = state.trail[state.trail.length - 1]
  const status =
    last?.status === 'rejected'
      ? 'glitch ignored'
      : last?.status === 'coast'
        ? 'coasting (hand lost)'
        : 'tracking'
  return `${status} · ${state.speed.toFixed(2)} frames/s${state.button ? ' · button down' : ''}`
}
