// Body pose from the backend ("pose" WebSocket messages): skeleton drawing and labels.

export interface BodyPose {
  // Pose being held right now, null for none
  pose: string | null
  // 33 MediaPipe pose landmarks as [x, y, visibility] in picture coordinates (0-1)
  landmarks?: number[][]
}

export const POSE_LABELS: Record<string, string> = {
  arms_up: '🙌 Both arms up',
  left_arm_up: '🙋 Left arm up',
  right_arm_up: '🙋 Right arm up',
  t_pose: '🧍 T-pose',
  lean_left: '↙️ Leaning left',
  lean_right: '↘️ Leaning right',
}

// Landmark pairs of a simple skeleton (same as common/body_pose.py SKELETON)
export const SKELETON: [number, number][] = [
  [11, 12], [11, 13], [13, 15], [12, 14], [14, 16],
  [11, 23], [12, 24], [23, 24], [23, 25], [25, 27], [24, 26], [26, 28],
]

const MIN_VISIBILITY = 0.5

// Lines between landmarks that are both seen, in canvas pixels
export function skeletonLines(landmarks: number[][] | undefined, width: number, height: number): number[][] {
  if (!landmarks) return []
  const seen = (i: number) => landmarks[i] !== undefined && (landmarks[i][2] ?? 1) >= MIN_VISIBILITY
  return SKELETON.filter(([a, b]) => seen(a) && seen(b)).map(([a, b]) => [
    landmarks[a][0] * width, landmarks[a][1] * height,
    landmarks[b][0] * width, landmarks[b][1] * height,
  ])
}

export function drawSkeleton(ctx: CanvasRenderingContext2D, body: BodyPose | null, width: number, height: number) {
  if (!body) return
  ctx.strokeStyle = body.pose ? '#f59e0b' : 'rgba(245, 158, 11, 0.55)'
  ctx.lineWidth = body.pose ? 4 : 2
  for (const [x0, y0, x1, y1] of skeletonLines(body.landmarks, width, height)) {
    ctx.beginPath()
    ctx.moveTo(x0, y0)
    ctx.lineTo(x1, y1)
    ctx.stroke()
  }
}
