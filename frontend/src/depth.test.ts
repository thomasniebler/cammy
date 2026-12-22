import { describe, expect, it } from 'vitest'
import { describeDepth } from './depth'

describe('describeDepth', () => {
  it('asks to move the hand while calibrating', () => {
    expect(describeDepth({ calibrated: false, progress: 0.4 }, [])).toMatch(/^calibrating 40 %/)
  })

  it('keeps the progress inside 0-100', () => {
    expect(describeDepth({ calibrated: false, progress: -0.2 }, [])).toMatch(/^calibrating 0 %/)
  })

  it('shows how far each hand is from the camera', () => {
    const hands = [{ position_cm: [3, -2, 54.4] }, {}, { position_cm: [10, 0, 71.6] }]
    expect(describeDepth({ calibrated: true, progress: 1 }, hands)).toBe('54 cm, 72 cm')
  })

  it('says so when all the movement gave no calibration', () => {
    expect(describeDepth({ calibrated: false, progress: 1 }, [])).toMatch(/^no calibration found yet/)
  })

  it('shows why depth is locked instead of a wrong distance', () => {
    const status = { calibrated: true, progress: 1, trusted: false, locked: 'your palm measures 17 cm.' }
    expect(describeDepth(status, [{ position_cm: [0, 0, 100] }])).toBe('🔒 locked: your palm measures 17 cm.')
  })

  it('says that a new calibration is still being checked', () => {
    const status = { calibrated: true, progress: 1, trusted: false }
    expect(describeDepth(status, [{ position_cm: [0, 0, 60] }])).toMatch(/^60 cm \(checking/)
  })

  it('says so when no hand is seen by both cameras', () => {
    expect(describeDepth({ calibrated: true, progress: 1 }, [{}])).toBe('no hand in both cameras')
  })
})
