import { describe, expect, it } from 'vitest'
import { describeDepth } from './depth'

describe('describeDepth', () => {
  it('asks to move the hand while calibrating', () => {
    expect(describeDepth({ calibrated: false, progress: 0.4 }, [])).toMatch(/^calibrating 40 %/)
  })

  it('keeps the progress inside 0-100', () => {
    expect(describeDepth({ calibrated: false, progress: 1.7 }, [])).toMatch(/^calibrating 100 %/)
  })

  it('shows how far each hand is from the camera', () => {
    const hands = [{ position_cm: [3, -2, 54.4] }, {}, { position_cm: [10, 0, 71.6] }]
    expect(describeDepth({ calibrated: true, progress: 1 }, hands)).toBe('54 cm, 72 cm')
  })

  it('says so when no hand is seen by both cameras', () => {
    expect(describeDepth({ calibrated: true, progress: 1 }, [{}])).toBe('no hand in both cameras')
  })
})
