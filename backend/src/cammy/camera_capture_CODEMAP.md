# Camera Capture Module CODEMAP

## Overview

This module handles video frame capture from camera devices with threading support for continuous, non-blocking frame reading.

## Directory

```
src/cammy/camera_capture.py
```

## Dependencies

- `cv2` (opencv-python)
- `numpy`
- `threading` (stdlib)
- `time` (stdlib)
- `dataclasses` (stdlib)

## Public API

### Functions

| Function | Description | Returns |
|----------|-------------|--------|
| `get_available_cameras()` | Discover available camera devices | `List[CameraInfo]` |
| `list_camera_devices()` | List capture-capable cameras (Linux: reads `/sys/class/video4linux`, no device opened; falls back to `get_available_cameras()`) | `List[CameraInfo]` |
| `apply_framerate_policy(device_index, keep_framerate)` | Set V4L2 `exposure_dynamic_framerate` via ioctl so auto exposure cannot lower the fps (Linux only) | `bool` |
| `create_camera_capture(device_index, target_fps)` | Factory to create CameraCapture | `CameraCapture` |

### Classes

| Class | Description |
|-------|-------------|
| `CameraCapture` | Main interface for camera capture |
| `CameraReader` | Thread-based frame reader |

`CameraCapture.set_device(index)` stops capture, switches the device and restarts; if the new camera does not open within 3 s it reverts to the previous one and returns `False`. `CameraCapture.device_index` is the current device.

| Class (cont.) | Description |
|-------|-------------|
| `CameraInfo` | Camera device information |
| `CameraFrame` | Wrapped frame with metadata |

## Internal Structure

```
CameraCapture
├── _reader: CameraReader (thread)
├── _frame_queue: ThreadSafeQueue
├── _metrics: SystemMetrics
└── _config: CameraConfig

CameraReader (threading.Thread)
├── run() → captures frames continuously (paced by the camera, no extra sleep)
├── _latest_frame + _frame_ready (Condition) → newest frame, shared by all consumers
├── wait_for_frame(after_timestamp, timeout) → blocks until a newer frame exists
├── _frame_queue → legacy output queue (keeps only the newest frames)
└── _cap → cv2.VideoCapture (width/height/fps from CameraConfig)
```

## Data Flow

```
[Camera Device]
     │
     ▼ (cv2.VideoCapture)
[CameraReader Thread]
     │
     ▼ (latest frame + Condition)
[CameraCapture.get_fresh_frame(after_timestamp)]
     │
     ▼
[Face loop]  [Hand loop]   ← each gets the newest frame; nobody consumes it
```

Consumers pass the timestamp of the frame they processed last. They never share
a queue (that made face and hand loops take frames from each other) and never
work through a backlog. `get_frame()` (queue based, consuming) is kept for
compatibility only.

```
```

## Usage

```python
from cammy.camera_capture import CameraCapture, create_camera_capture

# Method 1: Direct usage
capture = create_camera_capture(device_index=0, target_fps=30)
capture.start()

# Get frames
last = 0.0
while True:
    frame = capture.get_fresh_frame(last, timeout=1.0)
    if frame:
        last = frame.timestamp
        process(frame.frame)

capture.stop()

# Method 2: With custom config
from cammy.common import CameraConfig
config = CameraConfig(device_index=0, width=1280, height=720, fps=30)
capture = CameraCapture(config)
capture.start()
```

## Error Handling

- Camera device not found: Logs error, sets `_error` attribute
- Frame read failure: Logs warning, retries
- Queue full: Drops frame, logs debug

## Metrics Tracked

- Capture FPS (moving average)
- Capture latency

## Thread Safety

- CameraReader is a daemon thread
- Frame queue is thread-safe (ThreadSafeQueue)
- CameraCapture methods are thread-safe for start/stop

## Notes for Future Agents

- When modifying frame processing, add preprocessing to CameraCapture or create a separate preprocessor module
- To add camera settings (brightness, contrast), add to CameraConfig and apply in CameraReader.run()
- Camera switching is implemented by `CameraCapture.set_device()` (exposed as `POST /api/camera`)