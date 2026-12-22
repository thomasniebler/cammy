import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'

import App from './App'

// No real WebSocket in tests
vi.mock('./hooks/useWebSocket', () => ({
  useWebSocket: () => ({ lastMessage: null, wsConnected: true }),
}))

type Handler = (init?: RequestInit) => { status?: number; body?: unknown } | Promise<never>

const CAMERAS = {
  current: 0,
  cameras: [
    { index: 0, name: 'Cam A (/dev/video0)' },
    { index: 2, name: 'Cam B (/dev/video2)' },
  ],
}

let identities: string[]
let handlers: Record<string, Handler>
let calls: { url: string; method: string; body?: string }[]

function installFetch() {
  calls = []
  globalThis.fetch = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = String(input)
    const method = init?.method ?? 'GET'
    calls.push({ url, method, body: init?.body as string | undefined })
    const key = `${method} ${url}`
    const handler = handlers[key]
    if (!handler) return new Response(JSON.stringify({}), { status: 200 })
    const out = await handler(init)
    return new Response(JSON.stringify(out.body ?? {}), { status: out.status ?? 200 })
  }) as unknown as typeof fetch
}

beforeEach(() => {
  // jsdom has no canvas; App draws detection overlays on one
  HTMLCanvasElement.prototype.getContext = (() =>
    new Proxy({}, { get: () => () => undefined, set: () => true })) as never
  identities = []
  handlers = {
    'GET /api/cameras': () => ({ body: CAMERAS }),
    'GET /api/identities': () => ({ body: { identities } }),
    'GET /api/commands': () => ({ body: { commands: [] } }),
    'GET /api/gestures/mapping': () => ({ body: { mappings: [] } }),
  }
  installFetch()
})

afterEach(() => cleanup())

const cameraSelect = () => screen.getByLabelText('Camera') as HTMLSelectElement
const streamSrc = () => (screen.getByAltText('Camera feed') as HTMLImageElement).getAttribute('src')

describe('camera selection', () => {
  it('lists cameras and selects the current one (fetchCameras)', async () => {
    render(<App />)
    await waitFor(() => expect(cameraSelect().options.length).toBe(2))
    expect(cameraSelect().value).toBe('0')
    expect(screen.getByText('Cam B (/dev/video2)')).toBeTruthy()
  })

  it('survives an unreachable API when listing cameras', async () => {
    handlers['GET /api/cameras'] = () => Promise.reject(new Error('down')) as never
    render(<App />)
    await waitFor(() => expect(calls.some(c => c.url === '/api/cameras')).toBe(true))
    expect(cameraSelect().options.length).toBe(0)
  })

  it('POSTs the chosen device, refreshes the list and reconnects the stream', async () => {
    handlers['POST /api/camera'] = () => {
      handlers['GET /api/cameras'] = () => ({ body: { ...CAMERAS, current: 2 } })
      return { body: { status: 'ok', current: 2 } }
    }
    render(<App />)
    await waitFor(() => expect(cameraSelect().options.length).toBe(2))
    expect(streamSrc()).toBe('/api/video/stream?k=0')

    fireEvent.change(cameraSelect(), { target: { value: '2' } })

    await waitFor(() => expect(streamSrc()).toBe('/api/video/stream?k=1'))
    const post = calls.find(c => c.method === 'POST' && c.url === '/api/camera')!
    expect(JSON.parse(post.body!)).toEqual({ device_index: 2 })
    await waitFor(() => expect(cameraSelect().value).toBe('2'))
  })

  it('shows the server error when the camera cannot be opened', async () => {
    handlers['POST /api/camera'] = () => ({ status: 422, body: { detail: 'Cannot open camera 2' } })
    render(<App />)
    await waitFor(() => expect(cameraSelect().options.length).toBe(2))

    fireEvent.change(cameraSelect(), { target: { value: '2' } })

    expect(await screen.findByText('Cannot open camera 2')).toBeTruthy()
    // still reconnects so the picture shows whichever camera the server kept
    await waitFor(() => expect(streamSrc()).toBe('/api/video/stream?k=1'))
  })

  it('shows "API not available" when the switch request fails', async () => {
    handlers['POST /api/camera'] = () => Promise.reject(new Error('down')) as never
    render(<App />)
    await waitFor(() => expect(cameraSelect().options.length).toBe(2))

    fireEvent.change(cameraSelect(), { target: { value: '2' } })

    expect(await screen.findByText('API not available')).toBeTruthy()
  })
})

describe('identity enrollment', () => {
  const nameInput = () => screen.getByPlaceholderText('Name, then face the camera') as HTMLInputElement
  const enrollButton = () => screen.getByRole('button', { name: /Enroll from camera/ }) as HTMLButtonElement

  it('disables enrolling for a blank name', async () => {
    render(<App />)
    await waitFor(() => expect(cameraSelect().options.length).toBe(2))
    expect(enrollButton().disabled).toBe(true)
    fireEvent.change(nameInput(), { target: { value: '   ' } })
    expect(enrollButton().disabled).toBe(true)
    fireEvent.change(nameInput(), { target: { value: 'Alice' } })
    expect(enrollButton().disabled).toBe(false)
  })

  it('enrolls, reports success, clears the input and refreshes identities', async () => {
    handlers['POST /api/identities'] = () => {
      identities = ['Alice']
      return { body: { status: 'ok', name: 'Alice' } }
    }
    render(<App />)
    await waitFor(() => expect(cameraSelect().options.length).toBe(2))

    fireEvent.change(nameInput(), { target: { value: ' Alice ' } })
    fireEvent.click(enrollButton())

    expect(await screen.findByText('Enrolled "Alice"')).toBeTruthy()
    const post = calls.find(c => c.method === 'POST' && c.url === '/api/identities')!
    expect(JSON.parse(post.body!)).toEqual({ name: 'Alice' }) // trimmed
    expect(nameInput().value).toBe('')
    expect(await screen.findByText('Alice')).toBeTruthy() // list refreshed
  })

  it('shows the server error and keeps the name when enrollment fails', async () => {
    handlers['POST /api/identities'] = () => ({ status: 422, body: { detail: 'Could not enroll: no face detected' } })
    render(<App />)
    await waitFor(() => expect(cameraSelect().options.length).toBe(2))

    fireEvent.change(nameInput(), { target: { value: 'Bob' } })
    fireEvent.click(enrollButton())

    expect(await screen.findByText('Could not enroll: no face detected')).toBeTruthy()
    expect(nameInput().value).toBe('Bob')
  })

  it('shows "API not available" when the request itself fails', async () => {
    handlers['POST /api/identities'] = () => Promise.reject(new Error('down')) as never
    render(<App />)
    await waitFor(() => expect(cameraSelect().options.length).toBe(2))

    fireEvent.change(nameInput(), { target: { value: 'Bob' } })
    fireEvent.click(enrollButton())

    expect(await screen.findByText('API not available')).toBeTruthy()
    expect(enrollButton().disabled).toBe(false) // enrolling flag reset
  })
})

describe('metrics', () => {
  it('shows live speed numbers from /api/metrics', async () => {
    handlers['GET /api/metrics'] = () => ({
      body: {
        fps: 29.9,
        rates: { hand: 29.7 },
        pipelines: { hand_end_to_end: { recent_latency_ms: 41.4 } },
      },
    })
    render(<App />)
    await waitFor(() => expect(screen.getByText('29.7')).toBeTruthy())
    expect(screen.getByText('29.9')).toBeTruthy()
    expect(screen.getByText('41 ms')).toBeTruthy()
  })
})

const MONITORS = {
  supported: true,
  target: 'focused',
  active: { name: 'eDP-1', x: 0, y: 0, width: 1920, height: 1200 },
  monitors: [
    { name: 'eDP-1', x: 0, y: 0, width: 1920, height: 1200, focused: true },
    { name: 'DP-1', x: 1920, y: 0, width: 1920, height: 1080, focused: false },
  ],
}
const monitorSelect = () => screen.getByLabelText('Screen') as HTMLSelectElement

describe('screen selection', () => {
  it('lists focused / all / each monitor and shows the current target', async () => {
    handlers['GET /api/monitors'] = () => ({ body: MONITORS })
    render(<App />)
    await waitFor(() => expect(monitorSelect().options.length).toBe(4))
    expect(monitorSelect().value).toBe('focused')
    expect(screen.getByText('DP-1 (1920×1080)')).toBeTruthy()
    expect(screen.getByText('All monitors')).toBeTruthy()
  })

  it('keeps showing a configured monitor that is unplugged', async () => {
    handlers['GET /api/monitors'] = () => ({
      body: { ...MONITORS, target: 'HDMI-A-1', monitors: [MONITORS.monitors[0]] },
    })
    render(<App />)
    await waitFor(() => expect(monitorSelect().value).toBe('HDMI-A-1'))
    expect(screen.getByText('HDMI-A-1 (not connected)')).toBeTruthy()
  })

  it('keeps the "all" option while it is the target, even with one monitor left', async () => {
    handlers['GET /api/monitors'] = () => ({
      body: { ...MONITORS, target: 'all', monitors: [MONITORS.monitors[0]] },
    })
    render(<App />)
    await waitFor(() => expect(monitorSelect().value).toBe('all'))
  })

  it('is hidden when the backend has no monitor support', async () => {
    handlers['GET /api/monitors'] = () => ({
      body: { supported: false, target: null, active: null, monitors: [] },
    })
    render(<App />)
    await waitFor(() => expect(calls.some(c => c.url === '/api/monitors')).toBe(true))
    expect(screen.queryByLabelText('Screen')).toBeNull()
  })

  it('POSTs the chosen target and shows the new value', async () => {
    handlers['GET /api/monitors'] = () => ({ body: MONITORS })
    handlers['POST /api/monitor'] = () => {
      handlers['GET /api/monitors'] = () => ({ body: { ...MONITORS, target: 'all' } })
      return { body: { status: 'ok', target: 'all' } }
    }
    render(<App />)
    await waitFor(() => expect(monitorSelect().options.length).toBe(4))

    fireEvent.change(monitorSelect(), { target: { value: 'all' } })

    await waitFor(() => expect(monitorSelect().value).toBe('all'))
    const post = calls.find(c => c.method === 'POST' && c.url === '/api/monitor')!
    expect(JSON.parse(post.body!)).toEqual({ target: 'all' })
  })

  it('shows the server error for a rejected target', async () => {
    handlers['GET /api/monitors'] = () => ({ body: MONITORS })
    handlers['POST /api/monitor'] = () => ({ status: 422, body: { detail: "Unknown monitor target 'x'" } })
    render(<App />)
    await waitFor(() => expect(monitorSelect().options.length).toBe(4))
    fireEvent.change(monitorSelect(), { target: { value: 'DP-1' } })
    expect(await screen.findByText("Unknown monitor target 'x'")).toBeTruthy()
  })
})

describe('gesture mappings', () => {
  const COMMANDS = [
    { name: 'volume_up', label: 'Volume Up', type: 'keypress', payload: { key: 'volumeup' }, cooldown_ms: 500 },
    { name: 'mute', label: 'Mute', type: 'keypress', payload: { key: 'volumemute' }, cooldown_ms: 500 },
  ]
  let mappings: Record<string, { action: string; label: string }>

  beforeEach(() => {
    mappings = { thumbs_up: { action: 'volume_up', label: 'Volume Up' } }
    handlers['GET /api/commands'] = () => ({ body: { commands: COMMANDS } })
    handlers['GET /api/gestures/mapping'] = () => ({
      body: {
        mappings,
        gestures: [
          { name: 'thumbs_up', reserved: null },
          { name: 'thumbs_down', reserved: null },
          { name: 'fist', reserved: 'takes / releases pointer control' },
        ],
        key_backend: 'ydotool',
      },
    })
  })

  const select = (gesture: string) =>
    screen.getByLabelText(`Command for ${gesture}`) as HTMLSelectElement

  it('lists every gesture, mapped or not, and marks reserved ones', async () => {
    render(<App />)
    await waitFor(() => expect(select('thumbs_up').value).toBe('volume_up'))
    expect(select('thumbs_down').value).toBe('')
    expect(select('fist').value).toBe('')
    expect(screen.getByText(/in use: takes \/ releases pointer control/)).toBeTruthy()
  })

  it('maps an unmapped gesture (the case that used to be impossible)', async () => {
    handlers['POST /api/gestures/mapping'] = () => {
      mappings.thumbs_down = { action: 'mute', label: 'Mute' }
      return { body: { status: 'ok' } }
    }
    render(<App />)
    await waitFor(() => expect(select('thumbs_down')).toBeTruthy())
    fireEvent.change(select('thumbs_down'), { target: { value: 'mute' } })
    await waitFor(() => expect(select('thumbs_down').value).toBe('mute'))
    const post = calls.find(c => c.method === 'POST' && c.url === '/api/gestures/mapping')
    expect(JSON.parse(post!.body!)).toEqual({ gesture: 'thumbs_down', action: 'mute' })
  })

  it('removes a mapping with "no action" and keeps the gesture listed', async () => {
    handlers['DELETE /api/gestures/mapping/thumbs_up'] = () => {
      delete mappings.thumbs_up
      return { body: { status: 'ok' } }
    }
    render(<App />)
    await waitFor(() => expect(select('thumbs_up').value).toBe('volume_up'))
    fireEvent.change(select('thumbs_up'), { target: { value: '' } })
    await waitFor(() => expect(select('thumbs_up').value).toBe(''))
    expect(calls.some(c => c.method === 'DELETE' && c.url === '/api/gestures/mapping/thumbs_up')).toBe(true)
  })

  it('shows the server error when a mapping is rejected', async () => {
    handlers['POST /api/gestures/mapping'] = () => ({ status: 400, body: { detail: 'Unknown command: mute' } })
    render(<App />)
    await waitFor(() => expect(select('thumbs_down')).toBeTruthy())
    fireEvent.change(select('thumbs_down'), { target: { value: 'mute' } })
    await waitFor(() => expect(screen.getByText('Unknown command: mute')).toBeTruthy())
    expect(select('thumbs_down').value).toBe('')
  })

  it('warns when key presses cannot be sent', async () => {
    handlers['GET /api/gestures/mapping'] = () => ({
      body: { mappings: {}, gestures: [{ name: 'thumbs_up', reserved: null }], key_backend: null },
    })
    render(<App />)
    await waitFor(() => expect(screen.getByText(/Key presses cannot be sent/)).toBeTruthy())
  })
})

describe('status: what is not working', () => {
  it('shows nothing when the backend reports no problems', async () => {
    handlers['GET /api/status'] = () => ({ body: { ok: true, problems: [] } })
    render(<App />)
    await waitFor(() => expect(calls.some(c => c.url === '/api/status')).toBe(true))
    expect(screen.queryByRole('alert')).toBeNull()
    expect(screen.queryByText(/No camera picture/)).toBeNull()
  })

  it('lists the problems the backend reports, with their fix', async () => {
    handlers['GET /api/status'] = () => ({
      body: {
        ok: false,
        problems: [
          { id: 'camera', message: 'Camera 0 delivers no picture.', fix: 'Choose another camera.', severity: 'error' },
          { id: 'keys', message: 'Key presses cannot be sent.', fix: 'Start ydotoold.', severity: 'warning' },
        ],
      },
    })
    render(<App />)
    expect(await screen.findByText('Camera 0 delivers no picture.')).toBeTruthy()
    expect(screen.getByText('Start ydotoold.')).toBeTruthy()
    expect(screen.getByText(/No camera picture/)).toBeTruthy()
  })

  it('says so when the backend does not answer', async () => {
    handlers['GET /api/status'] = () => Promise.reject(new Error('down')) as never
    render(<App />)
    expect(await screen.findByText('The backend does not answer.')).toBeTruthy()
    expect(screen.getByText(/task install-backend/)).toBeTruthy()
  })

  it('treats an API error (old backend, proxy error) as not answering', async () => {
    handlers['GET /api/status'] = () => ({ status: 500 })
    render(<App />)
    expect(await screen.findByText('The backend does not answer.')).toBeTruthy()
  })
})

describe('help tab', () => {
  it('explains the pointer gestures', async () => {
    render(<App />)
    fireEvent.click(screen.getByText('Help'))
    expect(screen.getByText('What Cammy does')).toBeTruthy()
    expect(screen.getByText('Take control of the pointer')).toBeTruthy()
    expect(screen.getAllByText('user manual')[0].getAttribute('href')).toMatch(/docs\/MANUAL\.md$/)
  })
})

describe('gesture kinds in the mapping list', () => {
  it('lists motion gestures and body poses the backend reports', async () => {
    handlers['GET /api/gestures/mapping'] = () => ({
      body: {
        mappings: [],
        gestures: [
          { name: 'thumbs_up', reserved: null },
          { name: 'swipe_left', reserved: null },
          { name: 'arms_up', reserved: null },
          { name: 'push', reserved: null, needs: 'a second camera' },
        ],
        key_backend: 'ydotool',
      },
    })
    render(<App />)
    expect(await screen.findByLabelText('Command for swipe_left')).toBeTruthy()
    expect(screen.getByText('needs a second camera')).toBeTruthy()
    expect(screen.getByLabelText('Command for arms_up')).toBeTruthy()
  })
})
