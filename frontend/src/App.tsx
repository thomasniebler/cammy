import { useState, useEffect, useRef, useCallback } from 'react'
import { useWebSocket } from './hooks/useWebSocket'
import Help from './Help'
import { BodyPose, POSE_LABELS, drawSkeleton } from './bodyPose'
import { DepthStatus, describeDepth } from './depth'
import { KeyboardStatus, drawKeyboard } from './keyboard'
import { KeyboardCard, useKeyboard } from './KeyboardCard'
import { StatusCard, noPicture, useBackendStatus } from './Status'
import TeachGestures from './TeachGestures'
import {
  applyPointerDebug,
  describeStatus,
  emptyPointerDebug,
  type PointerDebugMessage,
  type PointerDebugState,
} from './pointerDebug'

interface DetectedFace {
  id: string
  identity: string
  confidence: number
  bbox?: { x: number; y: number; width: number; height: number }
}

interface DetectedHand {
  id: string
  type: string
  confidence: number
  hand: string
  pointer?: { x: number; y: number }
  fingertip?: { x: number; y: number }
  bbox?: { x: number; y: number; width: number; height: number } // normalised 0-1
  position_cm?: number[] // palm in space (x, y, z), only with a second camera
}

interface MonitorInfo {
  supported: boolean
  target: string | null
  active: { name: string; x: number; y: number; width: number; height: number } | null
  monitors: { name: string; x: number; y: number; width: number; height: number; focused: boolean }[]
}

interface Identity {
  name: string
  enrolled: boolean
}

interface Command {
  name: string
  label: string
  type: 'keypress' | 'shell' | 'webhook'
  payload: Record<string, unknown>
  cooldown_ms: number
}

interface GestureMapping {
  gesture: string
  action: string
  label: string
}

interface GestureInfo {
  name: string
  reserved: string | null   // why a mapped command never fires for it right now
  needs?: string | null     // what is missing for the gesture to be detected at all
}

interface LastAction {
  action_name: string
  label: string
  gesture: string
  timestamp: number   // seconds (unix)
  cooldown_ms: number
  result?: string     // "skip": recognised, but nothing could be sent
}

interface BackendMetrics {
  fps: number
  rates?: Record<string, number>
  pipelines?: Record<string, { recent_latency_ms?: number }>
}

type Tab = 'main' | 'overview'

const GESTURE_EMOJI: Record<string, string> = {
  fist: '✊',
  open_palm: '✋',
  thumbs_up: '👍',
  thumbs_down: '👎',
  peace: '✌️',
  pointing: '☝️',
  ok_sign: '👌',
  swipe_left: '⬅️',
  swipe_right: '➡️',
  swipe_up: '⬆️',
  swipe_down: '⬇️',
  grab: '🤏',
  push: '🫸',
  pull: '🫷',
  arms_up: '🙌',
  left_arm_up: '🙋',
  right_arm_up: '🙋',
  t_pose: '🧍',
  lean_left: '↙️',
  lean_right: '↘️',
}

// ── Blank command template ────────────────────────────────────────────────────
function blankCommand(): Omit<Command, 'name'> & { name: string } {
  return { name: '', label: '', type: 'keypress', payload: { key: '' }, cooldown_ms: 1000 }
}

// ── CommandForm ───────────────────────────────────────────────────────────────
function CommandForm({
  initial,
  isNew,
  onSave,
  onCancel,
}: {
  initial: Command
  isNew: boolean
  onSave: (cmd: Command) => void
  onCancel: () => void
}) {
  const [cmd, setCmd] = useState<Command>({ ...initial })

  function setPayloadField(key: string, value: unknown) {
    setCmd(c => ({ ...c, payload: { ...c.payload, [key]: value } }))
  }

  function handleTypeChange(t: Command['type']) {
    const defaults: Record<Command['type'], Record<string, unknown>> = {
      keypress: { key: '' },
      shell:    { command: '' },
      webhook:  { url: '', method: 'POST', body: '{}' },
    }
    setCmd(c => ({ ...c, type: t, payload: defaults[t] }))
  }

  return (
    <div className="cmd-form">
      {isNew && (
        <div className="cmd-form-row">
          <label>ID</label>
          <input
            type="text"
            placeholder="my_command"
            value={cmd.name}
            onChange={e => setCmd(c => ({ ...c, name: e.target.value.replace(/\s/g, '_').toLowerCase() }))}
          />
        </div>
      )}
      <div className="cmd-form-row">
        <label>Label</label>
        <input
          type="text"
          placeholder="My Command"
          value={cmd.label}
          onChange={e => setCmd(c => ({ ...c, label: e.target.value }))}
        />
      </div>
      <div className="cmd-form-row">
        <label>Type</label>
        <select value={cmd.type} onChange={e => handleTypeChange(e.target.value as Command['type'])}>
          <option value="keypress">Keypress</option>
          <option value="shell">Shell</option>
          <option value="webhook">Webhook</option>
        </select>
      </div>

      {cmd.type === 'keypress' && (
        <>
          <div className="cmd-form-row">
            <label>Key</label>
            <input
              type="text"
              placeholder="e.g. play, volumeup, ctrl+c"
              value={String(cmd.payload.key ?? '')}
              onChange={e => setPayloadField('key', e.target.value)}
            />
          </div>
          <div className="cmd-form-row">
            <label>Count</label>
            <input
              type="number"
              min={1}
              max={20}
              value={Number(cmd.payload.count ?? 1)}
              onChange={e => setPayloadField('count', parseInt(e.target.value, 10) || 1)}
            />
          </div>
        </>
      )}

      {cmd.type === 'shell' && (
        <div className="cmd-form-row">
          <label>Command</label>
          <input
            type="text"
            placeholder="e.g. notify-send 'hello'"
            value={String(cmd.payload.command ?? '')}
            onChange={e => setPayloadField('command', e.target.value)}
          />
        </div>
      )}

      {cmd.type === 'webhook' && (
        <>
          <div className="cmd-form-row">
            <label>URL</label>
            <input
              type="text"
              placeholder="https://..."
              value={String(cmd.payload.url ?? '')}
              onChange={e => setPayloadField('url', e.target.value)}
            />
          </div>
          <div className="cmd-form-row">
            <label>Method</label>
            <select
              value={String(cmd.payload.method ?? 'POST')}
              onChange={e => setPayloadField('method', e.target.value)}
            >
              <option>GET</option>
              <option>POST</option>
              <option>PUT</option>
            </select>
          </div>
          <div className="cmd-form-row">
            <label>Body JSON</label>
            <input
              type="text"
              placeholder='{}'
              value={String(cmd.payload.body ?? '{}')}
              onChange={e => setPayloadField('body', e.target.value)}
            />
          </div>
        </>
      )}

      <div className="cmd-form-row">
        <label>Cooldown (ms)</label>
        <input
          type="number"
          min={100}
          step={100}
          value={cmd.cooldown_ms}
          onChange={e => setCmd(c => ({ ...c, cooldown_ms: parseInt(e.target.value, 10) || 1000 }))}
        />
      </div>

      <div className="cmd-form-actions">
        <button className="button button-primary" onClick={() => onSave(cmd)}>Save</button>
        <button className="button button-secondary" onClick={onCancel}>Cancel</button>
      </div>
    </div>
  )
}

// ── CooldownBar ───────────────────────────────────────────────────────────────
function CooldownBar({ lastAction }: { lastAction: LastAction | null }) {
  const [progress, setProgress] = useState(0)  // 0–1, 1 = full (just fired)
  const rafRef = useRef<number>(0)

  useEffect(() => {
    if (!lastAction) { setProgress(0); return }

    function tick() {
      const elapsed = Date.now() / 1000 - lastAction!.timestamp
      const fraction = Math.max(0, 1 - elapsed / (lastAction!.cooldown_ms / 1000))
      setProgress(fraction)
      if (fraction > 0) {
        rafRef.current = requestAnimationFrame(tick)
      }
    }
    rafRef.current = requestAnimationFrame(tick)
    return () => cancelAnimationFrame(rafRef.current)
  }, [lastAction])

  if (!lastAction) {
    return (
      <div className="last-action last-action-empty">
        <span>No action yet</span>
      </div>
    )
  }

  const emoji = GESTURE_EMOJI[lastAction.gesture] ?? '🖐️'
  const ready = progress === 0

  return (
    <div className="last-action">
      <div className="last-action-info">
        <span className="last-action-emoji">{emoji}</span>
        <div>
          <div className="last-action-label">{lastAction.label || lastAction.action_name}</div>
          <div className="last-action-gesture">{lastAction.gesture}</div>
        </div>
        {lastAction.result === 'skip' ? (
          <span className="last-action-status cooling" title="No key backend: start ydotoold">
            ⚠ Not sent
          </span>
        ) : (
          <span className={`last-action-status ${ready ? 'ready' : 'cooling'}`}>
            {ready ? '✓ Ready' : '⏳ Cooling'}
          </span>
        )}
      </div>
      <div className="cooldown-bar-container">
        <div
          className="cooldown-bar"
          style={{ width: `${(progress * 100).toFixed(1)}%` }}
        />
      </div>
    </div>
  )
}

// ── App ───────────────────────────────────────────────────────────────────────
function App() {
  const [activeTab, setActiveTab] = useState<Tab>('main')
  const [faces, setFaces] = useState<DetectedFace[]>([])
  const [hands, setHands] = useState<DetectedHand[]>([])
  const [body, setBody] = useState<BodyPose | null>(null)
  const [keyboardMessage, setKeyboardMessage] = useState<KeyboardStatus | null>(null)
  const keyboard = useKeyboard(keyboardMessage)
  const [depth, setDepth] = useState<DepthStatus | null>(null)
  const [identities, setIdentities] = useState<Identity[]>([])
  const [commands, setCommands] = useState<Command[]>([])
  const [gestureMappings, setGestureMappings] = useState<GestureMapping[]>([])
  const [gestures, setGestures] = useState<GestureInfo[]>([])
  const [keyBackend, setKeyBackend] = useState<string | null | undefined>(undefined)
  const [mappingError, setMappingError] = useState<string | null>(null)
  const [actionsEnabled, setActionsEnabled] = useState(true)
  const [lastAction, setLastAction] = useState<LastAction | null>(null)
  const [cameras, setCameras] = useState<{ index: number; name: string }[]>([])
  const [monitorInfo, setMonitorInfo] = useState<MonitorInfo | null>(null)
  const [monitorError, setMonitorError] = useState<string | null>(null)
  const [currentCamera, setCurrentCamera] = useState<number | null>(null)
  const [cameraError, setCameraError] = useState<string | null>(null)
  const [streamKey, setStreamKey] = useState(0)
  const [frameSize, setFrameSize] = useState({ width: 640, height: 480 })
  const streamImgRef = useRef<HTMLImageElement>(null)
  const [newIdentity, setNewIdentity] = useState('')
  const [identityMsg, setIdentityMsg] = useState<{ ok: boolean; text: string } | null>(null)
  const [enrolling, setEnrolling] = useState(false)
  const [metrics, setMetrics] = useState<BackendMetrics | null>(null)
  const [pointerDebug, setPointerDebug] = useState<PointerDebugState>(emptyPointerDebug)
  const [showPointerDebug, setShowPointerDebug] = useState(true)
  const [pointer, setPointer] = useState<{ engaged: boolean; progress: number } | null>(null)

  // Command editor state
  const [editingCmd, setEditingCmd] = useState<Command | null>(null)
  const [isNewCmd, setIsNewCmd] = useState(false)

  const overlayCanvasRef = useRef<HTMLCanvasElement>(null)

  // What the backend says is not working; the MJPEG <img> does not reconnect by
  // itself, so reload it when the backend or the camera comes back.
  const backendStatus = useBackendStatus()
  const pictureMissing = noPicture(backendStatus)
  const pictureWasMissing = useRef(false)
  useEffect(() => {
    if (pictureWasMissing.current && !pictureMissing) {
      setStreamKey(k => k + 1)
      fetchCameras()
    }
    pictureWasMissing.current = pictureMissing
  }, [pictureMissing])

  const wsUrl = `${window.location.protocol.replace('http', 'ws')}//${window.location.host}/ws`
  const { lastMessage, wsConnected } = useWebSocket(wsUrl)

  // ── WebSocket messages ──────────────────────────────────────────────────────
  useEffect(() => {
    if (!lastMessage) return
    try {
      const data = JSON.parse(lastMessage)
      if (data.type === 'faces' || data.type === 'camera_frame') {
        setFaces(data.faces || [])
      }
      if (data.type === 'gestures' || data.type === 'camera_frame') {
        setHands(data.gestures || [])
        if (data.type === 'gestures') setDepth(data.depth ?? null)
      }
      if (data.type === 'keyboard') setKeyboardMessage(data as KeyboardStatus)
      if (data.type === 'pose') {
        setBody(data.landmarks ? { pose: data.pose ?? null, landmarks: data.landmarks } : null)
      }
      if (data.type === 'pointer_debug') {
        setPointerDebug(prev => applyPointerDebug(prev, data as PointerDebugMessage))
      }
      if (data.type === 'pointer_state') {
        setPointer({ engaged: !!data.engaged, progress: Number(data.progress) || 0 })
      }
      if (data.type === 'action_executed') {
        setLastAction({
          action_name: data.action_name,
          label: data.label,
          gesture: data.gesture,
          timestamp: data.timestamp,
          cooldown_ms: data.cooldown_ms,
          result: data.result,
        })
      }
    } catch {
      // ignore malformed messages
    }
  }, [lastMessage])

  // ── Initial fetches ─────────────────────────────────────────────────────────
  useEffect(() => {
    fetchIdentities()
    fetchCommands()
    fetchGestureMappings()
    fetchCameras()
    fetchMonitors()
    // Monitors come and go (hotplug) and the focus moves: keep the list current
    const t = setInterval(fetchMonitors, 5000)
    return () => clearInterval(t)
  }, [])

  // Track the real frame size of the MJPEG stream so overlay coordinates
  // (backend sends pixels of the source frame) line up with the picture.
  useEffect(() => {
    const t = setInterval(() => {
      const img = streamImgRef.current
      if (img && img.naturalWidth > 0) {
        setFrameSize(prev =>
          prev.width === img.naturalWidth && prev.height === img.naturalHeight
            ? prev
            : { width: img.naturalWidth, height: img.naturalHeight })
      }
    }, 500)
    return () => clearInterval(t)
  }, [])

  // Live speed numbers from the backend
  useEffect(() => {
    let cancelled = false
    async function poll() {
      try {
        const res = await fetch('/api/metrics')
        const data = await res.json()
        if (!cancelled && typeof data.fps === 'number') setMetrics(data)
      } catch { /* API not available */ }
    }
    poll()
    const t = setInterval(poll, 1000)
    return () => { cancelled = true; clearInterval(t) }
  }, [])

  // ── Camera selection ────────────────────────────────────────────────────────
  async function fetchCameras() {
    try {
      const res = await fetch('/api/cameras')
      const data = await res.json()
      setCameras(data.cameras || [])
      setCurrentCamera(data.current ?? null)
    } catch { /* API not available */ }
  }

  // ── Screen (monitor) selection ──────────────────────────────────────────────
  async function fetchMonitors() {
    try {
      const res = await fetch('/api/monitors')
      if (res.ok) setMonitorInfo(await res.json())
    } catch { /* API not available */ }
  }

  async function handleSelectMonitor(target: string) {
    setMonitorError(null)
    try {
      const res = await fetch('/api/monitor', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ target }),
      })
      if (!res.ok) {
        const err = await res.json().catch(() => ({}))
        setMonitorError(err.detail || 'Could not switch screen')
      }
      await fetchMonitors()
    } catch {
      setMonitorError('API not available')
    }
  }

  async function handleSelectCamera(index: number) {
    setCameraError(null)
    try {
      const res = await fetch('/api/camera', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ device_index: index }),
      })
      if (!res.ok) {
        const err = await res.json().catch(() => ({}))
        setCameraError(err.detail || 'Could not switch camera')
      }
      await fetchCameras()
      setStreamKey(k => k + 1) // reconnect MJPEG stream
    } catch {
      setCameraError('API not available')
    }
  }

  // ── Identity enrollment ─────────────────────────────────────────────────────
  async function handleEnrollIdentity() {
    const name = newIdentity.trim()
    if (!name) return
    setEnrolling(true)
    setIdentityMsg(null)
    try {
      const res = await fetch('/api/identities', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ name }),
      })
      const data = await res.json().catch(() => ({}))
      if (res.ok) {
        setIdentityMsg({ ok: true, text: `Enrolled "${name}"` })
        setNewIdentity('')
        await fetchIdentities()
      } else {
        setIdentityMsg({ ok: false, text: data.detail || 'Enrollment failed' })
      }
    } catch {
      setIdentityMsg({ ok: false, text: 'API not available' })
    } finally {
      setEnrolling(false)
    }
  }

  async function fetchIdentities() {
    try {
      const res = await fetch('/api/identities')
      const data = await res.json()
      setIdentities((data.identities || []).map((name: string) => ({ name, enrolled: true })))
    } catch {
      setIdentities([])
    }
  }

  async function fetchCommands() {
    try {
      const res = await fetch('/api/commands')
      const data = await res.json()
      setCommands(data.commands || [])
    } catch {
      setCommands([])
    }
  }

  async function fetchGestureMappings() {
    try {
      const res = await fetch('/api/gestures/mapping')
      const data = await res.json()
      const mappings = data.mappings || {}
      setGestures(Array.isArray(data.gestures) ? data.gestures : [])
      setKeyBackend(data.key_backend)
      setGestureMappings(
        Object.entries(mappings).map(([gesture, val]) => {
          const v = val as { action: string; label: string } | string
          if (typeof v === 'string') return { gesture, action: v, label: v }
          return { gesture, action: v.action, label: v.label }
        })
      )
    } catch {
      // Show nothing rather than made-up mappings that cannot be saved
      setGestureMappings([])
      setGestures([])
      setMappingError('API not available')
    }
  }

  // ── Identities ──────────────────────────────────────────────────────────────
  async function handleDeleteIdentity(name: string) {
    try {
      await fetch(`/api/identities/${encodeURIComponent(name)}`, { method: 'DELETE' })
      setIdentities(prev => prev.filter(i => i.name !== name))
    } catch { /* API not available */ }
  }

  // ── Gesture mapping ─────────────────────────────────────────────────────────
  async function handleMappingChange(gesture: string, action: string) {
    setMappingError(null)
    try {
      // '' = no action: the mapping is removed
      const res = action === ''
        ? await fetch(`/api/gestures/mapping/${encodeURIComponent(gesture)}`, { method: 'DELETE' })
        : await fetch('/api/gestures/mapping', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ gesture, action }),
          })
      if (!res.ok) {
        const err = await res.json().catch(() => ({}))
        setMappingError(err.detail || 'Could not save mapping')
      }
    } catch {
      setMappingError('API not available')
      return
    }
    await fetchGestureMappings()
  }

  // ── Commands CRUD ───────────────────────────────────────────────────────────
  async function handleSaveCommand(cmd: Command) {
    try {
      if (isNewCmd) {
        const res = await fetch('/api/commands', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(cmd),
        })
        if (res.ok) {
          const saved: Command = await res.json()
          setCommands(prev => [...prev, saved])
        }
      } else {
        const { name, ...body } = cmd
        const res = await fetch(`/api/commands/${name}`, {
          method: 'PUT',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(body),
        })
        if (res.ok) {
          const saved: Command = await res.json()
          setCommands(prev => prev.map(c => c.name === saved.name ? saved : c))
        }
      }
    } catch { /* API not available */ }
    setEditingCmd(null)
  }

  async function handleDeleteCommand(name: string) {
    try {
      await fetch(`/api/commands/${name}`, { method: 'DELETE' })
      setCommands(prev => prev.filter(c => c.name !== name))
      // The backend drops the mappings that pointed at this command
      await fetchGestureMappings()
    } catch { /* API not available */ }
  }

  // ── Toggle actions ──────────────────────────────────────────────────────────
  async function toggleActions() {
    const endpoint = actionsEnabled ? '/api/action/disable' : '/api/action/enable'
    try {
      await fetch(endpoint, { method: 'POST' })
      setActionsEnabled(!actionsEnabled)
    } catch { /* API not available */ }
  }

  // ── Canvas overlay ──────────────────────────────────────────────────────────
  const drawDetections = useCallback(() => {
    const canvas = overlayCanvasRef.current
    if (!canvas) return
    const ctx = canvas.getContext('2d')
    if (!ctx) return
    canvas.width = frameSize.width
    canvas.height = frameSize.height
    ctx.clearRect(0, 0, canvas.width, canvas.height)

    faces.forEach(face => {
      if (!face.bbox) return
      const { x, y, width, height } = face.bbox
      ctx.strokeStyle = '#22c55e'
      ctx.lineWidth = 2
      ctx.strokeRect(x, y, width, height)
      ctx.fillStyle = '#22c55e'
      ctx.font = `${Math.max(12, Math.round(canvas.height / 36))}px sans-serif`
      ctx.fillText(`${face.identity ?? 'unknown'} (${(face.confidence * 100).toFixed(0)}%)`, x, y - 5)
    })

    drawSkeleton(ctx, body, canvas.width, canvas.height)
    drawKeyboard(ctx, keyboard.keys, keyboard.status, canvas.width, canvas.height)

    // Square/box around each detected hand (bbox is normalised)
    hands.forEach(hand => {
      if (!hand.bbox) return
      const bx = hand.bbox.x * canvas.width
      const by = hand.bbox.y * canvas.height
      const bw = hand.bbox.width * canvas.width
      const bh = hand.bbox.height * canvas.height
      ctx.strokeStyle = '#06b6d4'
      ctx.lineWidth = 3
      ctx.strokeRect(bx, by, bw, bh)
      ctx.fillStyle = '#06b6d4'
      ctx.font = `${Math.max(12, Math.round(canvas.height / 36))}px sans-serif`
      ctx.fillText(`${hand.hand} ${hand.type}`, bx, Math.max(12, by - 6))
    })

    if (hands.length > 0) {
      const gestureText = hands.map(h => `${h.type} (${(h.confidence * 100).toFixed(0)}%)`).join(', ')
      ctx.fillStyle = 'rgba(0, 0, 0, 0.7)'
      ctx.fillRect(10, canvas.height - 30, Math.min(gestureText.length * 7, 300), 20)
      ctx.fillStyle = 'white'
      ctx.font = '12px sans-serif'
      ctx.fillText(gestureText, 15, canvas.height - 15)
    }

    // Debug overlay: index fingertip of every hand. Red = POINTING (drives the
    // OS cursor); amber = any other gesture. The preview stream is unmirrored,
    // so raw coordinates are used.
    hands.forEach(hand => {
      const pt = hand.pointer ?? hand.fingertip
      if (!pt) return
      const pointing = hand.type === 'pointing'
      const dotX = pt.x * canvas.width
      const dotY = pt.y * canvas.height
      const rgb = pointing ? '239, 68, 68' : '245, 158, 11'

      ctx.beginPath()
      ctx.arc(dotX, dotY, pointing ? 14 : 10, 0, Math.PI * 2)
      ctx.fillStyle = `rgba(${rgb}, 0.25)`
      ctx.fill()

      ctx.beginPath()
      ctx.arc(dotX, dotY, pointing ? 8 : 5, 0, Math.PI * 2)
      ctx.fillStyle = `rgba(${rgb}, 0.95)`
      ctx.fill()
      ctx.strokeStyle = 'white'
      ctx.lineWidth = 2
      ctx.stroke()
    })

    // Pointer debug view (issue #9): measured samples (grey), the tracker's
    // path (blue), the cursor target with lookahead (green); glitches the gate
    // ignored are crossed out in red, frames without a hand are dashed.
    if (showPointerDebug && pointerDebug.trail.length > 0) {
      const W = canvas.width
      const H = canvas.height
      const trail = pointerDebug.trail
      const fade = pointerDebug.active ? 1 : 0.35
      const at = (p: [number, number]) => [p[0] * W, p[1] * H] as const

      // measured fingertip: dots
      trail.forEach((pt, i) => {
        if (!pt.raw) return
        const [rx, ry] = at(pt.raw)
        const age = (i + 1) / trail.length
        if (pt.status === 'rejected') {
          ctx.strokeStyle = `rgba(239, 68, 68, ${fade})`
          ctx.lineWidth = 2
          ctx.beginPath()
          ctx.moveTo(rx - 7, ry - 7); ctx.lineTo(rx + 7, ry + 7)
          ctx.moveTo(rx + 7, ry - 7); ctx.lineTo(rx - 7, ry + 7)
          ctx.stroke()
        } else {
          ctx.fillStyle = `rgba(156, 163, 175, ${(0.15 + 0.6 * age) * fade})`
          ctx.beginPath()
          ctx.arc(rx, ry, 3, 0, Math.PI * 2)
          ctx.fill()
        }
      })

      // tracker path
      ctx.lineWidth = 2.5
      for (let i = 1; i < trail.length; i++) {
        const [ax, ay] = at(trail[i - 1].track)
        const [bx, by] = at(trail[i].track)
        const coasting = trail[i].status === 'coast'
        ctx.setLineDash(coasting ? [4, 4] : [])
        ctx.strokeStyle = `rgba(59, 130, 246, ${(0.2 + 0.8 * (i / trail.length)) * fade})`
        ctx.beginPath()
        ctx.moveTo(ax, ay)
        ctx.lineTo(bx, by)
        ctx.stroke()
      }
      ctx.setLineDash([])

      // cursor target = tracker position + lookahead
      const last = trail[trail.length - 1]
      if (last.target) {
        const [tx, ty] = at(last.target)
        const [px, py] = at(last.track)
        ctx.strokeStyle = `rgba(34, 197, 94, ${fade})`
        ctx.lineWidth = 2
        ctx.beginPath()
        ctx.moveTo(px, py)
        ctx.lineTo(tx, ty)
        ctx.stroke()
        ctx.beginPath()
        ctx.arc(tx, ty, pointerDebug.button ? 12 : 9, 0, Math.PI * 2)
        ctx.stroke()
        if (pointerDebug.button) {
          ctx.fillStyle = 'rgba(34, 197, 94, 0.35)'
          ctx.fill()
        }
      }
    }
  }, [faces, hands, body, frameSize, pointerDebug, showPointerDebug, keyboard.keys, keyboard.status])

  useEffect(() => { drawDetections() }, [drawDetections])

  // ── Render ──────────────────────────────────────────────────────────────────
  return (
    <div className="app">
      <header>
        <h1>Cammy</h1>
        <div style={{ display: 'flex', alignItems: 'center', gap: '1rem' }}>
          <div className="status">
            <div className={`status-dot ${wsConnected ? 'status-connected' : 'status-disconnected'}`} />
            <span>{wsConnected ? 'Connected' : 'Disconnected'}</span>
          </div>
          <nav className="nav-tabs">
            <button className={activeTab === 'main' ? 'active' : ''} onClick={() => setActiveTab('main')}>Main</button>
            <button className={activeTab === 'overview' ? 'active' : ''} onClick={() => setActiveTab('overview')}>Help</button>
          </nav>
        </div>
      </header>

      {activeTab === 'main' && (
        <div className="main-content">
          {/* ── Camera ── */}
          <div className="camera-column">
          <div className="card camera-container" style={{ aspectRatio: `${frameSize.width} / ${frameSize.height}` }}>
            <img ref={streamImgRef} key={streamKey} src={`/api/video/stream?k=${streamKey}`} alt="Camera feed" />
            <canvas ref={overlayCanvasRef} className="camera-overlay" />
            {noPicture(backendStatus) && (
              <div className="camera-empty">No camera picture. See "Not working" below.</div>
            )}
          </div>
          <StatusCard status={backendStatus} />
          <div className="card camera-select">
            <label htmlFor="camera-select">Camera</label>
            <select
              id="camera-select"
              value={currentCamera ?? ''}
              onChange={e => handleSelectCamera(Number(e.target.value))}
            >
              {cameras.map(c => (
                <option key={c.index} value={c.index}>{c.name}</option>
              ))}
            </select>
            {cameraError && <p className="form-error">{cameraError}</p>}
            {monitorInfo?.supported && monitorInfo.monitors.length > 0 && (
              <>
                <label htmlFor="monitor-select">Screen</label>
                <select
                  id="monitor-select"
                  value={monitorInfo.target ?? 'focused'}
                  onChange={e => handleSelectMonitor(e.target.value)}
                >
                  <option value="focused">Focused monitor (follows focus)</option>
                  {(monitorInfo.monitors.length > 1 || monitorInfo.target === 'all') && (
                    <option value="all">All monitors</option>
                  )}
                  {monitorInfo.monitors.map(m => (
                    <option key={m.name} value={m.name}>{m.name} ({m.width}×{m.height})</option>
                  ))}
                  {/* A configured monitor that is unplugged stays configured (it resumes when it
                      returns): keep showing it instead of silently displaying "Focused monitor" */}
                  {monitorInfo.target && monitorInfo.target !== 'focused' && monitorInfo.target !== 'all'
                    && !monitorInfo.monitors.some(m => m.name === monitorInfo.target) && (
                    <option value={monitorInfo.target} disabled>{monitorInfo.target} (not connected)</option>
                  )}
                </select>
                {monitorError && <p className="form-error">{monitorError}</p>}
              </>
            )}
            <label className="debug-toggle">
              <input
                type="checkbox"
                checked={showPointerDebug}
                onChange={e => setShowPointerDebug(e.target.checked)}
              />{' '}
              Pointer debug: <span className="debug-legend">
                <span style={{ color: '#9ca3af' }}>● measured</span>{' '}
                <span style={{ color: '#3b82f6' }}>━ tracked</span>{' '}
                <span style={{ color: '#22c55e' }}>◯ cursor target</span>{' '}
                <span style={{ color: '#ef4444' }}>✕ glitch ignored</span>
              </span>
            </label>
            <p className="empty-hint debug-line">{describeStatus(pointerDebug)}</p>
            <p className="empty-hint debug-line">
              {hands.length === 0
                ? 'Debug: no hand detected'
                : 'Debug: ' + hands.map(h => `${h.type}${h.fingertip ? ` tip=(${h.fingertip.x.toFixed(2)}, ${h.fingertip.y.toFixed(2)})` : ''}`).join(' | ')}
            </p>
          </div>
          </div>

          {/* ── Sidebar ── */}
          <div className="sidebar">

            <TeachGestures />

            {/* Last Action */}
            <div className="card">
              <h2>Last Action</h2>
              <CooldownBar lastAction={lastAction} />
            </div>

            {/* Virtual keyboard */}
            <KeyboardCard {...keyboard} />

            {/* Commands */}
            <div className="card">
              <div className="card-header-row">
                <h2>Commands</h2>
                {!editingCmd && (
                  <button
                    className="button button-primary btn-sm"
                    onClick={() => { setEditingCmd(blankCommand() as Command); setIsNewCmd(true) }}
                  >
                    + New
                  </button>
                )}
              </div>

              {editingCmd && isNewCmd && (
                <CommandForm
                  initial={editingCmd}
                  isNew
                  onSave={handleSaveCommand}
                  onCancel={() => setEditingCmd(null)}
                />
              )}

              <div className="cmd-list">
                {commands.length === 0 && <p className="empty-hint">No commands yet. Create one with "+ New", then map it to a gesture.</p>}
                {commands.map(cmd => (
                  <div key={cmd.name} className="cmd-item">
                    {editingCmd?.name === cmd.name && !isNewCmd ? (
                      <CommandForm
                        initial={cmd}
                        isNew={false}
                        onSave={handleSaveCommand}
                        onCancel={() => setEditingCmd(null)}
                      />
                    ) : (
                      <div className="cmd-item-row">
                        <div>
                          <span className="cmd-label">{cmd.label || cmd.name}</span>
                          <span className="cmd-type">{cmd.type}</span>
                        </div>
                        <div className="cmd-item-actions">
                          <button
                            className="btn-icon"
                            title="Edit"
                            onClick={() => { setEditingCmd(cmd); setIsNewCmd(false) }}
                          >✏️</button>
                          <button
                            className="btn-icon btn-danger"
                            title="Delete"
                            onClick={() => handleDeleteCommand(cmd.name)}
                          >🗑️</button>
                        </div>
                      </div>
                    )}
                  </div>
                ))}
              </div>
            </div>

            {/* Gesture Mappings */}
            <div className="card">
              <h2>Gesture Mappings</h2>
              <div className="gesture-mapping">
                {(gestures.length > 0
                  ? gestures
                  : gestureMappings.map(m => ({ name: m.gesture, reserved: null, needs: null }))
                ).map(g => {
                  const mapped = gestureMappings.find(m => m.gesture === g.name)
                  return (
                    <div key={g.name} className="mapping-item">
                      <span>
                        {GESTURE_EMOJI[g.name] ?? '🤚'} {g.name}
                        {g.reserved && (
                          <small className="mapping-reserved" title="A mapped command does not fire while the pointer uses this gesture">
                            {' '}in use: {g.reserved}
                          </small>
                        )}
                        {g.needs && <small className="mapping-reserved"> needs {g.needs}</small>}
                      </span>
                      <select
                        aria-label={`Command for ${g.name}`}
                        value={mapped?.action ?? ''}
                        onChange={(e) => handleMappingChange(g.name, e.target.value)}
                      >
                        <option value="">— no action —</option>
                        {commands.map(cmd => (
                          <option key={cmd.name} value={cmd.name}>{cmd.label || cmd.name}</option>
                        ))}
                      </select>
                    </div>
                  )
                })}
              </div>
              {mappingError && <p className="form-error">{mappingError}</p>}
              {keyBackend === null && (
                <p className="form-error">
                  Key presses cannot be sent: no key backend. Start ydotoold (or install pyautogui on X11).
                </p>
              )}
            </div>

            {/* Identities */}
            <div className="card">
              <h2>Identities</h2>
              <div className="identity-list">
                {identities.length === 0 ? (
                  <p className="empty-hint">No identities enrolled</p>
                ) : (
                  identities.map(identity => (
                    <div key={identity.name} className="identity-item">
                      <span>{identity.name}</span>
                      <button onClick={() => handleDeleteIdentity(identity.name)}>Delete</button>
                    </div>
                  ))
                )}
              </div>
              <form
                className="identity-form"
                onSubmit={e => { e.preventDefault(); handleEnrollIdentity() }}
              >
                <input
                  type="text"
                  placeholder="Name, then face the camera"
                  value={newIdentity}
                  onChange={e => setNewIdentity(e.target.value)}
                />
                <button type="submit" disabled={enrolling || !newIdentity.trim()}>
                  {enrolling ? 'Enrolling…' : 'Enroll from camera'}
                </button>
              </form>
              {identityMsg && (
                <p className={identityMsg.ok ? 'form-ok' : 'form-error'}>{identityMsg.text}</p>
              )}
            </div>

            {/* Metrics */}
            <div className="card">
              <h2>Metrics</h2>
              <div className="metrics">
                <div className="metric-row"><span>Faces</span><span>{faces.length}</span></div>
                <div className="metric-row"><span>Hands</span><span>{hands.length}</span></div>
                {body && (
                  <div className="metric-row">
                    <span>Body pose</span>
                    <span>{body.pose ? POSE_LABELS[body.pose] ?? body.pose : 'none'}</span>
                  </div>
                )}
                {depth && (
                  <div className="metric-row">
                    <span>Hand distance</span>
                    <span>{describeDepth(depth, hands)}</span>
                  </div>
                )}
                <div className="metric-row"><span>Backend</span><span>{wsConnected ? '🟢' : '🔴'}</span></div>
                {pointer && (
                  <div className="metric-row">
                    <span>Pointer control</span>
                    <span>
                      {pointer.engaged
                        ? '🖐️ engaged'
                        : pointer.progress > 0
                          ? `✋ hold… ${Math.round(pointer.progress * 100)}%`
                          : '⏸ idle (hold open palm)'}
                    </span>
                  </div>
                )}
                {metrics && (
                  <>
                    <div className="metric-row"><span>Camera fps</span><span>{metrics.fps.toFixed(1)}</span></div>
                    <div className="metric-row"><span>Hand tracking fps</span><span>{(metrics.rates?.hand ?? 0).toFixed(1)}</span></div>
                    <div className="metric-row"><span>Capture → reaction</span><span>{(metrics.pipelines?.hand_end_to_end?.recent_latency_ms ?? 0).toFixed(0)} ms</span></div>
                  </>
                )}
              </div>
            </div>

            {/* Toggle actions */}
            <div className="card">
              <button
                className={`button ${actionsEnabled ? 'button-secondary' : 'button-primary'}`}
                onClick={toggleActions}
                style={{ width: '100%' }}
              >
                {actionsEnabled ? 'Disable Actions' : 'Enable Actions'}
              </button>
            </div>
          </div>
        </div>
      )}

      {activeTab === 'overview' && (
        <div className="doc-content">
          <Help />
          <div className="card">
            <button className="button button-secondary" onClick={() => setActiveTab('main')}>
              Back to Main
            </button>
          </div>
        </div>
      )}
    </div>
  )
}

export default App
