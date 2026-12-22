# Hand Pipeline Module CODEMAP

## Overview

This module handles hand landmark detection and gesture classification using MediaPipe.

## Directory

```
src/cammy/hand_pipeline.py
```

## Dependencies

- `mediapipe` (optional)
- `numpy`
- `dataclasses` (stdlib)

## Public API

### Functions

| Function | Description | Returns |
|----------|-------------|--------|
| `create_hand_pipeline(max_hands, min_confidence, metrics, min_detection_confidence, min_tracking_confidence)` | Factory to create pipeline | `HandPipeline` |

### Classes

| Class | Description |
|-------|-------------|
| `HandPipeline` | Combined detection + classification |
| `HandDetector` | Detect hands and landmarks |
| `GestureClassifier` | Classify gestures from landmarks |
| `LearnedGestures` (`common/learned_gestures.py`) | User-taught gestures: kNN on a position/scale/rotation-free hand shape, stored in gesture_samples.json; preferred over the rules when two gestures are taught |
| `PinchTracker` (`common/pinch.py`) | Thumb-index pinch from landmarks with hysteresis; the pipeline reports a pinch as OK_SIGN |
| `GestureStabilizer` | Debounce per-frame gesture labels (needs 3 consecutive frames to switch; keeps state through short hand loss) |

## Data Flow

```
[Frame]
     │
     ▼
[HandDetector.detect()]   ← MediaPipe VIDEO mode: tracks hands across frames,
     │                           palm detection only when tracking is lost
     ▼ (21 landmarks per hand)
[GestureClassifier.classify()]
     │
     ▼
[DetectedHand] + gesture type
```

## Gesture Types Supported

| Gesture | Fingers Extended | Confidence |
|---------|-----------------|------------|
| FIST | 0 | 0.85 |
| OPEN_PALM | 5 | 0.85 |
| PEACE | 2 (index + middle) | 0.80 |
| POINTING | 1 (index) | 0.75 |
| THUMBS_UP | 1 (thumb up) | 0.80 |
| THUMBS_DOWN | 1 (thumb down) | 0.80 |

## Usage

```python
from cammy.hand_pipeline import HandPipeline, create_hand_pipeline

# Create pipeline
pipeline = create_hand_pipeline(max_hands=2)

# Process a frame
hands = pipeline.process(frame)
for hand in hands:
    print(f"{hand.hand_type}: {hand.gesture} ({hand.gesture_confidence})")
```

## Internal Structure

```
HandPipeline
├── _detector: HandDetector
├── _classifier: GestureClassifier
├── _input_queue: ThreadSafeQueue
├── _output_queue: ThreadSafeQueue
└── process(frame) → List[DetectedHand]

HandDetector
├── _detector: mp.solutions.hands.Hands
├── _drawing: mp.solutions.drawing_utils
└── detect(frame) → List[landmarks, hand_type]

GestureClassifier
├── _recognizer: mp.tasks.vision.GestureRecognizer (optional)
├── classify(landmarks, hand_type) → gesture
└── _classify_rule_based(landmarks) → gesture (fallback)
```

## Error Handling

- No MediaPipe: Returns empty hand list
- Gesture init failure: Falls back to rule-based
- Low confidence: Filters out with threshold. POINTING/OK_SIGN (mouse gestures, classifier confidence 0.75/0.70) use a lower floor, `MOUSE_GESTURE_MIN_CONFIDENCE` (0.65), so they pass the default 0.80 threshold

## Metrics Tracked

- Hand detection latency

## Why detection is off

`HandDetector.problem` / `HandPipeline.problem` is `(what is wrong, how to fix it)` when no hands
can be detected (mediapipe missing, model file missing, init failed), else `None`.

## Motion gestures

`common/motion.py` (`MotionDetector`) looks at each hand over time, keyed by the hand id:
swipes (open hand: rest → fast stroke in one direction → rest, user's directions, mirrored
picture) and grab (open hand → fist). `HandPipeline.process(frame, now)` feeds it the palm centre
and the gesture (unknown when below the confidence threshold) and puts a completed motion in
`DetectedHand.motion`; such a hand is reported even when its shape is unknown in that frame.
`HandPipeline.report_all` reports every hand of unknown shape (set while the virtual keyboard is open).
Config: `detection.motion_gestures`, `detection.swipe_min_distance`.

## Hand identity

`common/hand_tracker.py` (`HandTracker`) gives every physical hand an id (`hand-1`, ...) by
matching palm centres between frames. The id is the key for the stabilizer and the pinch
tracker and is sent as `DetectedHand.id`; it survives a few dropped frames and does not
depend on MediaPipe's left/right label, which can flip.

## Notes for Future Agents

- To add custom gestures: Train MLP on landmark data
- To improve classification: Add temporal smoothing (gesture shouldn't flicker)
- To detect pinch gesture: Calculate distance between thumb and index tip
- To support left-hand users: Add config option to mirror