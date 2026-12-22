import { useEffect, useState } from 'react'
import { KEYBOARD_OFF, KeyboardKey, KeyboardStatus } from './keyboard'

const POLL_MS = 2000

const STEPS: Record<KeyboardStatus['state'], string> = {
  off: 'Closed',
  placing: 'Step 1 of 2: place it',
  checking: 'Step 2 of 2: check it',
  typing: 'Typing',
}

// State of the virtual keyboard: live from the WebSocket (`message`), and polled so that a page
// opened later, or one that missed the closing message, catches up. Keys are fetched when they change.
export function useKeyboard(message: KeyboardStatus | null) {
  const [status, setStatus] = useState<KeyboardStatus>(KEYBOARD_OFF)
  const [keys, setKeys] = useState<{ version: number; keys: KeyboardKey[] }>({ version: 0, keys: [] })
  const [unavailable, setUnavailable] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)

  async function refresh() {
    try {
      const res = await fetch('/api/keyboard')
      if (!res.ok) return
      const { keys: newKeys, unavailable: why, ...rest } = await res.json()
      if (!rest.state) return
      setStatus(rest)
      setKeys({ version: rest.version, keys: newKeys ?? [] })
      setUnavailable(why ?? null)
    } catch { /* API not available */ }
  }

  useEffect(() => {
    refresh()
    const timer = setInterval(refresh, POLL_MS)
    return () => clearInterval(timer)
  }, [])

  useEffect(() => {
    if (!message) return
    setStatus(message)
    if (message.version !== keys.version) refresh()
  }, [message])

  async function send(action: 'start' | 'stop') {
    setError(null)
    try {
      const res = await fetch(`/api/keyboard/${action}`, { method: 'POST' })
      if (!res.ok) {
        const body = await res.json().catch(() => ({}))
        setError(body.detail || 'That did not work.')
      }
    } catch {
      setError('API not available')
    }
    await refresh()
  }

  // Keys of an older placement must not be drawn or tapped
  const current = keys.version === status.version ? keys.keys : []
  return { status, keys: current, unavailable, error, send }
}

export function KeyboardCard({ status, unavailable, error, send }: ReturnType<typeof useKeyboard>) {
  const open = status.state !== 'off'
  return (
    <div className="card">
      <div className="card-header-row">
        <h2>Virtual Keyboard</h2>
        <button
          className="button button-primary btn-sm"
          disabled={!open && unavailable !== null}
          onClick={() => send(open ? 'stop' : 'start')}
        >
          {open ? 'Close' : 'Open'}
        </button>
      </div>
      {open && (
        <p>
          <strong>{STEPS[status.state]}</strong>
          {status.state === 'placing' && !!status.progress && ` — hold… ${Math.round(status.progress * 100)}%`}
        </p>
      )}
      {status.hint && <p className={status.locked ? 'form-error' : 'empty-hint'}>{status.hint}</p>}
      {!open && (
        <p className="empty-hint">
          {unavailable ?? 'Draws a keyboard on your table in the camera picture and types what you tap.'}
        </p>
      )}
      {error && <p className="form-error">{error}</p>}
    </div>
  )
}
