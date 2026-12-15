import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'

import TeachGestures from './TeachGestures'

let status: { samples: Record<string, number>; active: boolean; capture: unknown }
let calls: { url: string; method: string }[]

beforeEach(() => {
  status = { samples: {}, active: false, capture: null }
  calls = []
  globalThis.fetch = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = String(input)
    const method = init?.method ?? 'GET'
    calls.push({ url, method })
    if (method === 'POST' && url.includes('/capture')) {
      status = { ...status, capture: { gesture: 'fist', frames_left: 40 } }
      return new Response('{}', { status: 202 })
    }
    if (method === 'DELETE') {
      status = { samples: {}, active: false, capture: null }
      return new Response('{}', { status: 200 })
    }
    return new Response(JSON.stringify(status), { status: 200 })
  }) as unknown as typeof fetch
})

afterEach(() => cleanup())

describe('TeachGestures', () => {
  it('shows the classifier in use and the taught gestures', async () => {
    status = { samples: { fist: 40, pointing: 5 }, active: true, capture: null }
    render(<TeachGestures />)
    expect(await screen.findByText(/Using your examples/)).toBeTruthy()
    expect(screen.getByText('40 frames')).toBeTruthy()
    expect(screen.getByText('5 frames (need more)')).toBeTruthy()
  })

  it('starts a recording for the selected gesture', async () => {
    render(<TeachGestures />)
    await screen.findByText(/Using built-in rules/)
    fireEvent.change(screen.getByLabelText('Gesture to teach'), { target: { value: 'fist' } })
    fireEvent.click(screen.getByText('Record 2 s'))
    await waitFor(() =>
      expect(calls.some(c => c.method === 'POST' && c.url === '/api/gestures/samples/fist/capture?frames=40')).toBe(true),
    )
    expect(await screen.findByText(/Recording… 40 left/)).toBeTruthy()
  })

  it('clears the examples of a gesture', async () => {
    status = { samples: { fist: 40 }, active: false, capture: null }
    render(<TeachGestures />)
    fireEvent.click(await screen.findByLabelText('Clear ✊ Fist'))
    await waitFor(() =>
      expect(calls.some(c => c.method === 'DELETE' && c.url === '/api/gestures/samples/fist')).toBe(true),
    )
  })

  it('reports an unreachable backend', async () => {
    globalThis.fetch = vi.fn(async () => { throw new Error('down') }) as unknown as typeof fetch
    render(<TeachGestures />)
    expect(await screen.findByText('Backend not reachable')).toBeTruthy()
  })
})
