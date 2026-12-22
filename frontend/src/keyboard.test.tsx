import { afterEach, describe, expect, it, vi } from 'vitest'
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { KeyboardKey, KeyboardStatus, drawKeyboard, keyLabel, keyLook } from './keyboard'
import { KeyboardCard, useKeyboard } from './KeyboardCard'

const status = (extra: Partial<KeyboardStatus>): KeyboardStatus =>
  ({ state: 'typing', hint: '', version: 1, ...extra })
const key = (id: string): KeyboardKey => ({ id, label: id, polygon: [[0, 0], [0.1, 0], [0.1, 0.1], [0, 0.1]] })

describe('keys', () => {
  it('shows the key to tap, the key just tapped and a held shift', () => {
    expect(keyLook('g', status({ target: 'g' }))).toBe('target')
    expect(keyLook('g', status({ target: 'g', last_key: 'g' }))).toBe('tapped')
    expect(keyLook('shift', status({ shift: true }))).toBe('held')
    expect(keyLook('a', status({ target: 'g' }))).toBe('plain')
  })

  it('labels letters as they will be typed', () => {
    expect(keyLabel(key('ä'), true)).toBe('Ä')
    expect(keyLabel(key('a'), false)).toBe('a')
    expect(keyLabel(key('ß'), true)).toBe('ß')
  })

  it('draws every key in canvas pixels, and nothing when closed', () => {
    const texts: unknown[][] = []
    const ctx = new Proxy({}, {
      get: (_t, name) => (...args: unknown[]) => { if (name === 'fillText') texts.push(args) },
      set: () => true,
    }) as CanvasRenderingContext2D
    drawKeyboard(ctx, [key('a')], status({ state: 'off' }), 640, 480)
    expect(texts).toEqual([])
    drawKeyboard(ctx, [key('a')], status({}), 640, 480)
    expect(texts).toEqual([['a', 32, 24]])
  })
})

describe('KeyboardCard', () => {
  afterEach(() => cleanup())

  function Card({ message = null }: { message?: KeyboardStatus | null }) {
    const keyboard = useKeyboard(message)
    return <><KeyboardCard {...keyboard} /><output>{keyboard.keys.map(k => k.id).join('')}</output></>
  }

  function serve(body: object, start: { status: number; body: object } = { status: 200, body: {} }) {
    const calls: string[] = []
    globalThis.fetch = vi.fn(async (url: string) => {
      calls.push(url)
      return url.endsWith('/start')
        ? new Response(JSON.stringify(start.body), { status: start.status })
        : new Response(JSON.stringify(body), { status: 200 })
    }) as unknown as typeof fetch
    return calls
  }

  it('says why it cannot be opened', async () => {
    serve({ state: 'off', hint: '', keys: [], version: 1, unavailable: 'needs a second camera' })
    render(<Card />)
    expect(await screen.findByText('needs a second camera')).toBeTruthy()
    expect((screen.getByText('Open') as HTMLButtonElement).disabled).toBe(true)
  })

  it('opens, and shows an error of the backend', async () => {
    const calls = serve({ state: 'off', hint: '', keys: [], version: 1, unavailable: null },
      { status: 409, body: { detail: 'Actions are disabled.' } })
    render(<Card />)
    fireEvent.click(await screen.findByText('Open'))
    expect(await screen.findByText('Actions are disabled.')).toBeTruthy()
    expect(calls).toContain('/api/keyboard/start')
  })

  it('fetches the keys of a new placement and never shows old ones', async () => {
    serve({ state: 'checking', hint: 'tap', keys: [key('a')], version: 2, unavailable: null })
    const { rerender } = render(<Card message={status({ state: 'checking', version: 2 })} />)
    await waitFor(() => expect(screen.getByRole('status').textContent).toBe('a'))
    serve({}, undefined)
    rerender(<Card message={status({ state: 'placing', version: 3, progress: 0.4 })} />)
    expect(screen.getByRole('status').textContent).toBe('')
    expect(screen.getByText(/hold… 40%/)).toBeTruthy()
  })
})
