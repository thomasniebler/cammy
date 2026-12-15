import { useCallback, useEffect, useRef, useState } from 'react'

// Gestures the user can teach (backend: LearnedGestures). "unknown" teaches
// "this is no gesture", e.g. a relaxed hand.
export const TEACHABLE: { id: string; label: string }[] = [
  { id: 'pointing', label: '☝️ Pointing' },
  { id: 'ok_sign', label: '👌 Pinch / OK' },
  { id: 'fist', label: '✊ Fist' },
  { id: 'open_palm', label: '🖐 Open palm' },
  { id: 'peace', label: '✌️ Peace' },
  { id: 'thumbs_up', label: '👍 Thumbs up' },
  { id: 'thumbs_down', label: '👎 Thumbs down' },
  { id: 'unknown', label: '🤚 No gesture (relaxed hand)' },
]

interface SamplesStatus {
  samples: Record<string, number>
  active: boolean
  capture: { gesture: string; frames_left: number } | null
}

const FRAMES = 40
const MIN_SAMPLES = 10

export default function TeachGestures() {
  const [status, setStatus] = useState<SamplesStatus | null>(null)
  const [gesture, setGesture] = useState(TEACHABLE[0].id)
  const [error, setError] = useState<string | null>(null)
  const timer = useRef<ReturnType<typeof setInterval> | null>(null)

  const refresh = useCallback(async () => {
    try {
      const res = await fetch('/api/gestures/samples')
      if (!res.ok) throw new Error(String(res.status))
      setStatus(await res.json())
      setError(null)
    } catch {
      setError('Backend not reachable')
    }
  }, [])

  useEffect(() => { refresh() }, [refresh])

  // Poll while a recording runs
  const capturing = status?.capture != null
  useEffect(() => {
    if (!capturing) return
    timer.current = setInterval(refresh, 400)
    return () => { if (timer.current) clearInterval(timer.current) }
  }, [capturing, refresh])

  async function record() {
    setError(null)
    try {
      const res = await fetch(`/api/gestures/samples/${gesture}/capture?frames=${FRAMES}`, { method: 'POST' })
      if (!res.ok) throw new Error(String(res.status))
      await refresh()
    } catch {
      setError('Could not start recording')
    }
  }

  async function clear(id: string) {
    try {
      await fetch(`/api/gestures/samples/${id}`, { method: 'DELETE' })
    } catch { /* API not available */ }
    refresh()
  }

  const counts = status?.samples ?? {}
  const taught = TEACHABLE.filter(g => (counts[g.id] ?? 0) > 0)

  return (
    <div className="card" data-testid="teach-gestures">
      <h2>Teach gestures</h2>
      <p className="empty-hint">
        Hold a gesture in front of the camera and record it for 2 s, moving the hand a little.
        Teach at least two gestures with ≥ {MIN_SAMPLES} frames each and cammy uses your examples
        instead of its built-in rules.
      </p>
      <div className="teach-row">
        <select
          aria-label="Gesture to teach"
          value={gesture}
          onChange={e => setGesture(e.target.value)}
          disabled={capturing}
        >
          {TEACHABLE.map(g => <option key={g.id} value={g.id}>{g.label}</option>)}
        </select>
        <button onClick={record} disabled={capturing}>
          {capturing ? `Recording… ${status?.capture?.frames_left} left` : 'Record 2 s'}
        </button>
      </div>
      {taught.length > 0 && (
        <ul className="teach-list">
          {taught.map(g => (
            <li key={g.id}>
              <span>{g.label}</span>
              <span>{counts[g.id]} frames{counts[g.id] < MIN_SAMPLES ? ' (need more)' : ''}</span>
              <button aria-label={`Clear ${g.label}`} onClick={() => clear(g.id)}>✕</button>
            </li>
          ))}
        </ul>
      )}
      <p className="empty-hint">
        {status?.active ? '🟢 Using your examples' : '⚪ Using built-in rules'}
      </p>
      {error && <p className="form-error">{error}</p>}
    </div>
  )
}
