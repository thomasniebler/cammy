// Hand positions in space from two cameras (backend: stereo_pipeline.py)

/** State of the two cameras' self-calibration, sent with every "gestures" message. */
export interface DepthStatus {
  calibrated: boolean
  progress: number // 0-1: how much of the hand movement needed for a calibration was seen
  fov_degrees?: number
  error_px?: number
}

/** What the Metrics card says about the distance of the hands. */
export function describeDepth(
  status: DepthStatus,
  hands: { position_cm?: number[] }[],
): string {
  if (!status.calibrated) {
    const percent = Math.round(Math.min(1, Math.max(0, status.progress)) * 100)
    return `calibrating ${percent} % — move one hand slowly around the picture, near and far`
  }
  const distances = hands
    .filter(h => h.position_cm && h.position_cm.length === 3)
    .map(h => `${Math.round(h.position_cm![2])} cm`)
  return distances.length ? distances.join(', ') : 'no hand in both cameras'
}
