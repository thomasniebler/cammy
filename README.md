# Cammy 🎥🤚

Real-time face detection/recognition and hand gesture recognition with a React configuration UI.
Gestures trigger fully customisable commands — keypress, shell scripts, or webhooks.

---

## What it does

- **Mouse pointer by hand**: the index finger moves the pointer, a pinch clicks and drags, the peace gesture scrolls
- **Motion gestures and body poses**: swipes, grab, arms up, T-pose, leaning, each mappable to a command
- **Push and pull** (with a second camera): the cameras calibrate themselves on your hand and check that it measures like one
- **Virtual keyboard** (with a second camera): drawn on your table in the camera picture, typed on with the index fingers
- **Commands on gestures**: key presses, shell commands or web requests, assigned per gesture in the web UI
- **Teachable gestures**: record your own examples when a gesture is recognised badly
- **Face labels** (optional): enrolled faces are named in the camera picture
- **Kill switch**: `cammy-ctl disable` from a hotkey or status bar

Built for Hyprland/Wayland (pointer through the Hyprland socket, clicks and keys through `ydotool`); on X11 it falls back to pyautogui.

**Documentation:** [Guide](docs/GUIDE.md) (what it can do and how to use it) · [Quickstart](docs/QUICKSTART.md) · [Configuration](docs/CONFIGURATION.md)

---

## Gestures

The pointer only reacts after you take control with an open palm.

| Gesture | What happens |
|---------|--------------|
| 🖐 Open palm, held | Take control of the pointer |
| ☝️ Pointing | Move the pointer |
| 👌 Pinch | Click (short) or drag (held) |
| ✌️ Peace, moved up/down | Scroll |
| ✊ Fist, held | Give control back |
| 👍 Thumbs up, 👎 thumbs down, swipes, grab, push, pull, body poses | Nothing until you map a command to them |

---

## Quick start

### Prerequisites

- Python ≥ 3.10 with [uv](https://github.com/astral-sh/uv)
- Node.js ≥ 18
- [Task](https://taskfile.dev)
- A webcam
- For clicks and key presses on Wayland: `ydotool` with a running `ydotoold`

### Install & run

```bash
git clone https://github.com/thomasniebler/cammy.git
cd cammy

task install        # backend with hand detection and web API, hand model, frontend
task dev-backend    # terminal 1
task dev-frontend   # terminal 2
```

Then open **http://localhost:5173**. If the page stays empty, its "Not working" card and the
backend log say what is missing.

### Without Task

```bash
cd backend
uv sync --extra dev --extra hand --extra server --extra action
curl -L --create-dirs -o ~/.config/cammy/models/hand_landmarker.task \
  https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task
uv run --extra hand --extra server --extra action python -m cammy.main

# second terminal
cd frontend
npm install
npm run dev
```

A plain `uv sync` installs neither hand detection nor the web API.

---

## Architecture

```
Browser (React/Vite :5173)
  │  /api/*  →  FastAPI :50800
  │  /ws     →  WebSocket :50765
  │  /api/video/stream  →  MJPEG stream
  │
Backend (Python)
  ├── camera_capture.py   Webcam frames (OpenCV)
  ├── face_pipeline.py    Face detection + recognition (MediaPipe + DeepFace)
  ├── hand_pipeline.py    Hand gesture classification (MediaPipe Tasks API)
  ├── pose_pipeline.py    Body pose detection (MediaPipe Tasks API)
  ├── action_executor.py  Pointer control and command dispatch (keypress / shell / webhook)
  ├── server.py           FastAPI REST + WebSocket server
  └── common/
        ├── commands.py   CommandDef + CommandsManager (persisted to ~/.config/cammy/commands.json)
        ├── config.py     CammyConfig (persisted to ~/.config/cammy/config.json)
        └── types.py      Shared dataclasses & enums
```

---

## Custom commands

In the **Commands** panel you can create three types of commands:

| Type | What it does | Key fields |
|------|-------------|-----------|
| `keypress` | Presses a key via ydotool (needs `ydotoold`), else pyautogui | `key` (e.g. `play`, `volumeup`, `ctrl+shift+t`), `count` |
| `shell` | Runs a shell command | `command` (e.g. `notify-send hi`) |
| `webhook` | HTTP request | `url`, `method` (GET/POST/PUT), `body` JSON |

Each command has a **cooldown (ms)** — the minimum time between two consecutive triggers.

---

## REST API reference

| Method | Path | Description |
|--------|------|-------------|
| GET | `/api/commands` | List all commands |
| POST | `/api/commands` | Create a command |
| PUT | `/api/commands/{name}` | Update a command |
| DELETE | `/api/commands/{name}` | Delete a command |
| GET | `/api/gestures/mapping` | Get gesture→command mappings |
| POST | `/api/gestures/mapping` | Set a gesture→command mapping |
| GET | `/api/identities` | List enrolled face identities |
| DELETE | `/api/identities/{name}` | Delete a face identity |
| DELETE | `/api/gestures/mapping/{gesture}` | Remove a mapping |
| GET | `/api/status` | What is not working, and how to fix it |
| GET/POST | `/api/action/status`, `/api/action/enable`, `/api/action/disable` | Kill switch |
| GET | `/api/config` | Get configuration |
| POST | `/api/config` | Update configuration |
| GET | `/api/video/stream` | MJPEG camera stream |

---

## Configuration

Config file: `~/.config/cammy/config.json`

All settings and their defaults are in [docs/CONFIGURATION.md](docs/CONFIGURATION.md); commands and gesture mappings are in `~/.config/cammy/commands.json`.

---

## Development

```bash
task test    # backend (pytest) and frontend (vitest)
task lint    # ruff check
```

---

## Dependencies

| Extra | Packages | Needed for |
|-------|----------|------------|
| (core) | `numpy<2`, `opencv-python` | Camera capture |
| `hand` | `mediapipe` | Hand detection (the main function) |
| `server` | `fastapi`, `uvicorn`, `websockets` | Web UI |
| `action` | `pyautogui`, `requests` | Pointer and keys on X11, webhooks |
| `face` | `deepface`, `tf-keras` | Face recognition (large) |
| `dev` | `pytest`, `ruff`, `httpx` | Tests and linting |

---

## License

MIT
