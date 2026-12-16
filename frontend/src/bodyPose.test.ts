import { describe, expect, it } from 'vitest'

import { SKELETON, skeletonLines } from './bodyPose'

function landmarks(visible: number[]) {
  return Array.from({ length: 33 }, (_, i) => [i / 100, i / 50, visible.includes(i) ? 1 : 0])
}

describe('skeletonLines', () => {
  it('draws only between landmarks that are both seen', () => {
    const lines = skeletonLines(landmarks([11, 12, 13]), 200, 100)
    // shoulders, and left shoulder to left elbow; the wrist (15) is not seen
    expect(lines).toEqual([
      [22, 22, 24, 24],
      [22, 22, 26, 26],
    ])
  })

  it('is empty without landmarks', () => {
    expect(skeletonLines(undefined, 200, 100)).toEqual([])
  })

  it('draws the whole skeleton when everything is seen', () => {
    const all = Array.from({ length: 33 }, (_, i) => i)
    expect(skeletonLines(landmarks(all), 1, 1).length).toBe(SKELETON.length)
  })
})
