// Hand positions in space from two cameras (backend: stereo_pipeline.py)

/** State of the two cameras' self-calibration, sent with every "gestures" message. */
export interface DepthStatus {
  calibrated: boolean
  progress: number // 0-1: how much of the hand movement needed for a calibration was seen
  fov_degrees?: number
  error_px?: number
  trusted?: boolean // the measured hand is plausible, so push and pull work
  locked?: string // why it is not plausible
}

/** What the Metrics card says about the distance of the hands. */
export function describeDepth(
  status: DepthStatus,
  hands: { position_cm?: number[] }[],
): string {
  if (!status.calibrated) {
    if (status.progress >= 1) {
      return 'no calibration found yet — keep moving one hand slowly; both cameras must be the same model'
    }
    const percent = Math.round(Math.min(1, Math.max(0, status.progress)) * 100)
    return `calibrating ${percent} % — move one hand slowly around the picture, near and far`
  }
  if (status.locked) return `🔒 locked: ${status.locked}`
  const distances = hands
    .filter(h => h.position_cm && h.position_cm.length === 3)
    .map(h => `${Math.round(h.position_cm![2])} cm`)
  if (!distances.length) return 'no hand in both cameras'
  const checking = status.trusted === false ? ' (checking — hold one hand still)' : ''
  return distances.join(', ') + checking
}
