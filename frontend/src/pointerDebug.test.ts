import { describe, expect, it } from 'vitest'

import {
  TRAIL_LENGTH,
  applyPointerDebug,
  describeStatus,
  emptyPointerDebug,
  type PointerDebugMessage,
} from './pointerDebug'

const msg = (over: Partial<PointerDebugMessage> = {}): PointerDebugMessage => ({
  type: 'pointer_debug',
  active: true,
  engaged: true,
  raw: [0.4, 0.4],
  track: [0.41, 0.4],
  target: [0.42, 0.4],
  status: 'ok',
  speed: 0.5,
  button: false,
  ...over,
})

describe('pointer debug state', () => {
  it('collects a trail while the pointer is active', () => {
    let s = emptyPointerDebug
    s = applyPointerDebug(s, msg({ status: 'start' }))
    s = applyPointerDebug(s, msg())
    s = applyPointerDebug(s, msg())
    expect(s.active).toBe(true)
    expect(s.trail).toHaveLength(3)
  })

  it('caps the trail length', () => {
    let s = emptyPointerDebug
    for (let i = 0; i < TRAIL_LENGTH + 20; i++) s = applyPointerDebug(s, msg())
    expect(s.trail).toHaveLength(TRAIL_LENGTH)
  })

  it('starts a fresh trail when a new track starts', () => {
    let s = emptyPointerDebug
    for (let i = 0; i < 5; i++) s = applyPointerDebug(s, msg())
    s = applyPointerDebug(s, msg({ status: 'start' }))
    expect(s.trail).toHaveLength(1)
  })

  it('goes idle but keeps the last trail when the track ends', () => {
    let s = emptyPointerDebug
    for (let i = 0; i < 4; i++) s = applyPointerDebug(s, msg())
    s = applyPointerDebug(s, { type: 'pointer_debug', active: false })
    expect(s.active).toBe(false)
    expect(s.trail).toHaveLength(4)
  })

  it('keeps raw null for coasting frames and describes the status', () => {
    let s = applyPointerDebug(emptyPointerDebug, msg({ raw: null, status: 'coast' }))
    expect(s.trail[0].raw).toBeNull()
    expect(describeStatus(s)).toContain('coasting')
    s = applyPointerDebug(s, msg({ status: 'rejected' }))
    expect(describeStatus(s)).toContain('glitch ignored')
    s = applyPointerDebug(s, msg({ button: true }))
    expect(describeStatus(s)).toContain('button down')
    expect(describeStatus(emptyPointerDebug)).toBe('pointer idle')
  })
})
