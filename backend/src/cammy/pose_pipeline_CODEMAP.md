# Pose Pipeline Module CODEMAP

## Overview

Detects the body of one person with MediaPipe and reports the pose it shows (both arms up, one
arm up, T-pose, leaning). A pose that was held long enough runs the command mapped to it.

## Directory

```
src/cammy/pose_pipeline.py        MediaPipe detector + pipeline
src/cammy/common/body_pose.py     classification and hold time (pure, no MediaPipe)
```

## Dependencies

- `mediapipe` (optional) and the model `~/.config/cammy/models/pose_landmarker_lite.task`
  (`task download-models`)
- `opencv-python`, `numpy`

## Public API

| Name | Description |
|------|-------------|
| `create_pose_pipeline(metrics, min_confidence, hold_s)` | Factory |
| `PosePipeline.process(frame, now=None)` | `DetectedPose` or `None` when nobody is seen |
| `PosePipeline.problem` | `(what is wrong, how to fix it)` when detection is off, else `None` |
| `PoseDetector.detect(frame)` | 33 landmarks as `[x, y, visibility]`, or `None` |
| `classify_pose(landmarks)` (`common/body_pose.py`) | Pose of one frame, or `None` |
| `PoseHold.update(pose, now)` (`common/body_pose.py`) | The pose on the frame it has been held long enough |

## Data Flow

```
[Frame] ─▶ PoseDetector.detect()          MediaPipe PoseLandmarker, VIDEO mode, one person
              │ 33 landmarks [x, y, visibility]
              ▼
           classify_pose()                 distances in shoulder widths; unseen landmarks do not count
              │ ARMS_UP / LEFT_ARM_UP / RIGHT_ARM_UP / T_POSE / LEAN_LEFT / LEAN_RIGHT / None
              ▼
           PoseHold.update()               held for hold_s (0.5 s); short dropouts tolerated
              │
              ▼
           DetectedPose(pose=held pose, started=pose on its first counting frame, landmarks)
```

`CammyApp._pose_processing_loop()` (main.py) runs this in its own thread at `performance.pose_fps`
(default 10), calls `ActionExecutor.trigger(pose.started)` and broadcasts
`{"type": "pose", "pose": name | null, "landmarks": [...]}` over the WebSocket. The thread is not
started when `detection.pose_enabled` is false or the detector has a problem.

## Poses

| Pose | Rule |
|------|------|
| `arms_up` | both wrists more than 0.5 shoulder widths above the nose |
| `left_arm_up` / `right_arm_up` | one wrist above the head (the person's own left/right) |
| `t_pose` | both wrists and elbows within 0.4 shoulder widths of shoulder height, wrists at least 1 shoulder width out |
| `lean_left` / `lean_right` | shoulder line tilted by 15° or more (the lower shoulder names the side) |

Priority: `arms_up`, `t_pose`, one arm up, leaning.

## Error Handling

- No MediaPipe or no model file: `problem` is set, `detect()` returns `None`, `GET /api/status`
  reports "Body pose detection is off" as a warning
- A failing frame is logged by the loop, which pauses for a second

## Metrics Tracked

- `pose_detection` latency, `pose` rate

## Notes for Future Agents

- To add a pose: add it to `GestureType` and `POSE_GESTURES` (common/types.py), a rule in
  `classify_pose()`, a label in `frontend/src/bodyPose.ts`, tests in `tests/test_body_pose.py`
- Poses are dispatched without the engage gate (`ActionExecutor.trigger`): nothing is mapped by
  default and a pose has to be held
- Body movements over time (not built) would follow `common/motion.py`
