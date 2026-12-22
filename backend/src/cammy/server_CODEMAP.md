# Server Module CODEMAP

## Overview

This module handles WebSocket and REST API communication with the frontend.

## Directory

```
src/cammy/server.py
```

## Dependencies

- `websockets` (optional)
- `fastapi` (optional)
- `uvicorn` (optional)
- `json`, `queue` (stdlib)
- `threading` (stdlib)

## Public API

### Functions

| Function | Description | Returns |
|----------|-------------|--------|
| `create_server(host, ws_port, rest_port)` | Factory to create server | `CammyServer` |

### Classes

| Class | Description |
|-------|-------------|
| `CammyServer` | Combined server manager |
| `WebSocketServer` | Real-time streaming server |
| `RestAPI` | Configuration REST API |
| `ClientInfo` | Connected client information |

## REST API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/health` | Health check |
| GET | `/config` | Get configuration |
| POST | `/config` | Update configuration |
| GET | `/identities` | List identities |
| POST | `/identities` | Enroll the face in the latest camera frame under `name` (validated: letters/digits/space/`_.-`, max 64; 400 invalid, 422 no face) |
| GET | `/cameras` | List cameras and the current device index |
| POST | `/camera` | Switch camera `{device_index}` (422 if it cannot be opened) |
| DELETE | `/identities/{name}` | Delete identity |
| GET | `/metrics` | Live metrics: camera `fps`, `rates` (hand/face frames per second), per-stage latency incl. `hand_end_to_end` (capture → reaction) |
| GET | `/gestures/mapping` | `mappings` (gesture → command), `gestures` (every mappable gesture with `reserved`: why a mapped command cannot fire for it right now, or null), `key_backend` |
| POST | `/gestures/mapping` | Set gesture mapping (400 for an unknown gesture or command) |
| DELETE | `/gestures/mapping/{gesture}` | Remove a gesture's mapping |
| GET | `/monitors` | Monitor discovery: `{supported, target, active: {name,x,y,width,height}, monitors: [...]}`; `supported` is false (empty list) without the Hyprland backend; refreshes the layout |
| POST | `/monitor` | Select the screen area the camera maps onto `{target}`: `focused`, `all` or a monitor name; applied at once and persisted as `action.pointer_monitor` (422 for an unknown target or when unsupported, nothing persisted) |
| GET | `/action/status` | Switches and pointer state: `{enabled, mouse_control, engaged, button_down}` (used by `cammy-ctl`) |
| POST | `/action/enable`, `/action/disable` | Gesture/pointer control on / off; disable is the kill switch (releases a held button, drops the engaged pointer) |
| GET | `/gestures/samples` | Taught gesture samples per gesture, whether the learned classifier is `active`, and a running `capture` |
| POST | `/gestures/samples/{gesture}/capture` | Start recording the next frames of the first hand as examples of `gesture` (202; 422 unknown gesture / no hand pipeline) |
| DELETE | `/gestures/samples/{gesture}` | Forget the examples of `gesture` |

## WebSocket Protocol

### Client → Server

```json
{"type": "ping"}
{"type": "subscribe", "subscriptions": ["frames", "faces"]}
{"type": "unsubscribe", "subscriptions": ["gestures"]}
```

### Server → Client

```json
{
  "type": "camera_frame",
  "version": "1.0",
  "timestamp": 1699999999999,
  "faces": [{"id": "...", "identity": "alice", "confidence": 0.92}],
  "gestures": [{"type": "fist", "confidence": 0.85, "hand": "right"}]
}
```

With a second camera (`stereo_pipeline.py`) the `gestures` message carries the state of the
calibration, and each hand both cameras see its position:

```json
{
  "type": "gestures",
  "gestures": [{"type": "open_palm", "hand": "right", "position_cm": [3.1, -4.0, 54.2]}],
  "depth": {"calibrated": true, "progress": 1.0, "fov_degrees": 66.1, "error_px": 1.8}
}
```

`GET /api/status` reports a second camera without a picture as the warning `depth`.

## Usage

```python
from cammy.server import create_server

# Create and start server
server = create_server(host="0.0.0.0", ws_port=50765, rest_port=50800)
server.set_dependencies(
    config_manager=cm,
    identity_store=store,
    face_pipeline=fp,
    action_executor=ae,
    hand_pipeline=hp,      # gesture sample endpoints (LearnedGestures lives in the hand pipeline)
)

# Start async
asyncio.run(server.start())

# Broadcast data
server.broadcast({"type": "camera_frame", "faces": [], "gestures": []})

# Stop
asyncio.run(server.stop())
```

## Internal Structure

```
CammyServer
├── _ws_server: WebSocketServer
├── _rest_api: RestAPI
├── broadcast(data)
├── start()
└── stop()

WebSocketServer
├── _clients: Dict[client_id, ClientInfo]
├── _message_queue: Queue
├── _handle_client(websocket)
├── _broadcast_loop()
├── broadcast(data)
└── get_client_count()

RestAPI
├── _app: FastAPI
├── _config_manager
├── _identity_store
├── _face_pipeline
├── _action_executor
└── create_app()
```

## Error Handling

- Missing websockets: Logs warning, WebSocket features disabled
- Missing FastAPI: Logs warning, REST features disabled
- Client disconnect: Automatic cleanup
- Message queue full: Drop oldest message

## Thread Safety

- WebSocket clients dict protected by lock
- Broadcast uses thread-safe queue

## Notes for Future Agents

- To add authentication: Add JWT validation in _handle_client
- To add TLS: Wrap websocket with ssl context
- To scale: Add Redis pub/sub for multi-process broadcasting
- To add compression: Enable websockets per-message deflate
## Body pose messages

`broadcast_pose(pose)` sends `{"type": "pose", "pose": name | null, "landmarks": [[x, y, v] × 33]}`
(no `landmarks` when nobody is seen). The frontend draws the skeleton (`frontend/src/bodyPose.ts`).

## Status (`GET /api/status`)

`RestAPI.find_problems()` collects the state of the camera (age of the newest frame), hand
detection (`HandPipeline.problem`), the pointer and key backends and the WebSocket package and
passes it to `common/diagnostics.py` (`find_problems`, pure). The answer is
`{"ok": bool, "problems": [{id, message, fix, severity}]}`; the web UI shows it as the
"Not working" card and `CammyApp.start()` logs the same lines. Without fastapi/uvicorn the
server logs that the web UI will stay empty.

## Virtual keyboard (`/api/keyboard`)

`set_dependencies(keyboard=...)` takes the `VirtualKeyboard` (`common/virtual_keyboard.py`; `None`
without a second camera). `GET /api/keyboard` answers its state, the keys as polygons in the camera
picture and `unavailable` (why it cannot be opened, else `null`). `POST /api/keyboard/start` finds
the keyboard layout and begins with placing, or answers 409 with the reason;
`POST /api/keyboard/stop` closes it. While it is open `CammyApp` broadcasts its state with every
picture as the WebSocket message `keyboard`, and once more when it closes.
