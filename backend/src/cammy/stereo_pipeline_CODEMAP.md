# Stereo Pipeline Module CODEMAP

## Overview

Gives each hand of the first camera a position in space (cm) with the help of a second
camera. The two cameras calibrate themselves on the hand they both see; nobody has to hold up
a chessboard. Positions that pass a plausibility check on the hand itself also give push and
pull. Runs only when `camera.second_device_index` is set.

## Directory

```
src/cammy/stereo_pipeline.py      second-camera hands, pairing, calibration file, position
src/cammy/common/stereo.py        the geometry: estimate, triangulate, online calibrator (no MediaPipe)
src/cammy/common/depth_trust.py   is the measured hand plausible? (size, same near and far, noise)
src/cammy/common/depth_motion.py  push and pull from positions in cm
```

## Dependencies

- `opencv-python`, `numpy` (essential matrix, triangulation)
- A hand detector for the second camera, passed in by `main.py` (`HandDetector` from
  `hand_pipeline.py`; this module does not import it)

## Public API

| Name | Description |
|------|-------------|
| `create_stereo_pipeline(detector, baseline_cm, fov_degrees, calibration_file, depth_gestures, push_min_distance_cm)` | Factory |
| `StereoPipeline.process_second(frame, timestamp)` | Detect the hands in a picture of the second camera (second-camera thread) |
| `StereoPipeline.locate(hands, timestamp, aspect)` | Set `DetectedHand.position_cm`, and `motion` for push / pull, in place (hand thread) |
| `StereoPipeline.status()` | `{calibrated, progress, fov_degrees?, error_px?, trusted?, locked?}` for the UI |
| `StereoPipeline.depth_problem` | Why nothing may act on the positions `(what, fix)`; `None` = fine or not judged yet |
| `StereoPipeline.lock_reason` | Why nothing may act on depth right now, `None` = it may (virtual keyboard) |
| `StereoPipeline.hold_calibration(hold)` | Keep the calibration while something rests on it |
| `StereoPipeline.problem` | The detector's `(what is wrong, how to fix it)`, else `None` |
| `estimate_calibration(a, b, baseline_cm, aspect, fov_guess)` (`common/stereo.py`) | `StereoCalibration` from landmark pairs, or `None` |
| `StereoCalibration.triangulate(a, b)` / `.error_of(a, b)` | Points in cm / distance from the calibration in pixels |
| `StereoCalibrator.add(a, b)` / `.calibration` / `.progress` | Online calibration with drift detection |

## Data Flow

```
second camera ─▶ process_second()         HandDetector on its own thread, performance.depth_fps
                    │ last two pictures' hands, with capture time
                    ▼
first camera ─▶ HandPipeline.process() ─▶ locate(hands, capture time)
                    │
                    ├─ _second_at()        second camera's hands carried on to the first camera's
                    │                      capture time (linear, from its last two pictures)
                    ├─ _pair()             which hand is which: one each; else left/right (both beyond
                    │                      doubt, so they also show a moved camera); else by the calibration
                    ├─ StereoCalibrator.add()   only pairs beyond doubt, of a slow hand, close in time
                    │     ├─ keeps frames per cell (place in the picture x hand size)
                    │     ├─ estimate when the hand has been around: two halves must agree
                    │     └─ recent pairs far off the calibration: a camera moved, start over
                    ├─ StereoCalibration.triangulate()  palm (wrist + finger bases) ─▶ position_cm
                    ├─ DepthTrust.add()     slow hands only: palm size per distance, noise of the distance
                    └─ DepthMotionDetector.update()   only while trusted ─▶ motion = PUSH / PULL
```

## Coordinates

Landmarks are 0-1 picture coordinates. `position_cm` is in the first camera's frame: x to the
right, y down, z away from the camera, as that camera sees it.

## Calibration

`estimate_calibration` starts from OpenCV's five-point essential matrix (RANSAC) and refines
rotation, offset direction and field of view by Levenberg-Marquardt on the Sampson distance,
dropping outliers. The length of the offset is the measured `camera.baseline_cm`. On its own
the five-point result is far too rough (about 20 % depth error at 2 px noise in simulation,
about 1 % after refinement).

Assumed: both cameras have the same field of view and aspect ratio, little lens distortion,
the optical centre in the middle of the picture.

The calibration is saved to `~/.config/cammy/stereo.json` (with the baseline it was made
for) and restored at start; if it no longer fits it is dropped like after a moved camera.
Dropping a calibration also deletes the file.

## Trust

A new or restored calibration is untrusted until 20 slow hand measurements pass
`DepthTrust`: palm 6.5-12 cm, the same within 20 % at every distance seen in the last minute,
noise under 3 cm. **Anything that acts on depth must check `DepthTrust.trusted`.** A palm that
measures differently near and far for `REDO_AFTER_S` throws the calibration away, at most
`MAX_REDOS` times in a row. With a facing palm the measured size depends on the baseline and the
camera angles but not on the field of view, so a wrong field of view goes unnoticed.

## Constants

In `common/stereo.py`: `MIN_CELLS` / `MIN_COLUMNS` / `MIN_ROWS` / `MIN_SIZES` (how much the hand
has to move before an estimate), `MAX_ROTATION_DIFFERENCE` and friends (agreement of the two
halves), `DRIFT_WINDOW` / `DRIFT_MIN_PX` / `DRIFT_FACTOR` (moved camera), `MAX_ERROR_PX`.
In `stereo_pipeline.py`: `MAX_FRAME_GAP_S`, `MAX_CALIBRATION_GAP_S`, `MAX_CALIBRATION_SPEED`,
`MAX_PAIR_ERROR_PX`.

## Tests

`tests/test_stereo.py`: two simulated cameras (`Rig`) and a wandering hand; no MediaPipe needed.
`tests/test_depth_gestures.py`: trust, push and pull, also through two simulated cameras with
real frame rates and a hand of real proportions (`tests/sim_hands.py`).
