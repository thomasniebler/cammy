# Quickstart

From a fresh clone to moving the mouse pointer with your hand.

## What you need

- Linux with a webcam (built for Hyprland/Wayland; X11 works through pyautogui)
- Python 3.10 or newer with [uv](https://github.com/astral-sh/uv)
- Node.js 18 or newer
- [Task](https://taskfile.dev)
- `ydotool` with a running `ydotoold`, for clicks, scrolling and key presses on Wayland
- `xkbcli` (part of libxkbcommon), so key presses match your keyboard layout

## 1. Install

```bash
git clone https://github.com/thomasniebler/cammy.git
cd cammy
task install
```

This installs the backend with hand detection, the web API and the action
backends, downloads the MediaPipe models to `~/.config/cammy/models/`, and
installs the frontend.

A plain `uv sync` is not enough: it installs neither hand detection nor the web
API, and the web page then stays empty.

Face recognition is optional and a large download: `task install-face`.

## 2. Start

```bash
task dev-backend     # terminal 1
task dev-frontend    # terminal 2
```

The backend log ends with `Cammy started successfully`. If it says
`Cammy started with N problem(s)`, the lines above name each problem and its fix.

Open http://localhost:5173. You should see the camera picture. If not, a
**Not working** card under the picture says why.

## 3. Move the pointer

1. Hold an open palm 🖐 towards the camera for half a second. "Pointer control"
   under Metrics changes to "engaged".
2. Point ☝️: the pointer follows your index fingertip.
3. Pinch 👌 thumb and index finger to click; keep pinching to drag.
4. Make a fist ✊ to give control back.

## 4. Run a command with a gesture

1. In the **Commands** card press **+ New**, choose the type `keypress` and
   enter a key such as `volumemute`.
2. In the **Gesture Mappings** card choose that command for 👍 thumbs up.
3. Show a thumbs up. The **Last Action** card shows the command and its cooldown.

A second camera gives each hand a distance in centimetres and adds push and pull; that is set up in the
[guide](GUIDE.md#two-cameras-where-a-hand-is-in-space).

Thumbs up, thumbs down, the motion gestures (swipes, grab) and the body poses are free by
default; the
[guide](GUIDE.md#running-commands-with-gestures) explains why and how to change it.

## Troubleshooting

| Problem | Fix |
|---|---|
| Web page empty, "The backend does not answer." | Start the backend; if it runs, `task install-backend` |
| "Camera N delivers no picture." | Choose another camera in the list under the picture; close programs using it |
| Camera permission denied | Add your user to the `video` group: `sudo usermod -aG video $USER`, then log in again |
| "Hand detection is off" | `task download-models` or `task install-backend`, as the card says |
| Pointer moves but does not click | Start `ydotoold` |
| A key command types the wrong character | Install `xkbcli`, or set `action.keyboard_layout` (for example `"de"`); see the [guide](GUIDE.md#running-commands-with-gestures) |
| Low frame rate in dim light | `camera.keep_framerate` is on by default; add light or see [configuration](CONFIGURATION.md) |

More in the [guide](GUIDE.md#when-something-does-not-work).

## Next

- [Guide](GUIDE.md): everything Cammy can do
- [Configuration](CONFIGURATION.md): every setting
- `task test`: run the tests
