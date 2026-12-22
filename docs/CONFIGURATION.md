# Configuration Guide

Customize Cammy to fit your needs.

## Configuration File

Configuration is stored at: `~/.config/cammy/config.json`

### Full Configuration Example

```json
{
  "performance": {
    "tier": "auto",
    "target_fps": 15,
    "face_fps": 5,
    "frame_skip": 1,
    "detection_resolution": [320, 240],
    "parallel_processing": true
  },
  "detection": {
    "face_similarity_threshold": 0.65,
    "gesture_confidence_threshold": 0.80,
    "min_detection_confidence": 0.5,
    "min_tracking_confidence": 0.5,
    "max_faces": 5,
    "max_hands": 2
  },
  "action": {
    "cooldown_ms": 1000,
    "enabled": true
  },
  "server": {
    "host": "127.0.0.1",
    "port": 50765,
    "ws_heartbeat_interval": 30
  },
  "camera": {
    "device_index": 0,
    "width": 640,
    "height": 480,
    "fps": 30,
    "auto_exposure": true,
    "keep_framerate": true,
    "second_device_index": null,
    "baseline_cm": 20.0,
    "fov_degrees": 65.0
  }
}
```

### When the file has a mistake

Cammy starts anyway and says what is wrong in the **Not working** card and in
the backend log:

- **Not valid JSON** (a missing quote, a comma too many): all settings are at
  their defaults. The message names the line.
- **A setting that does not exist, or a value of the wrong type:** only that one
  is ignored, the others are used.

Saving a setting on the web page writes the file again. If it had a mistake,
your version is kept beside it as `config.json.broken`.

### Speed-related settings

- `camera.fps`, `camera.width`, `camera.height` set the capture mode. Hand tracking
  runs on every captured frame, so `camera.fps` is the tracking rate.
- `camera.keep_framerate` (default `true`): with auto exposure, webcams drop from
  30 to 10 fps in dim light. This keeps the frame rate and gives a darker image
  instead (Linux/V4L2 only; the camera remembers the setting). Set it to `false`
  to get the camera's own behaviour back. Good light on your hands beats both.
- `action.screen_feedback` (default `top-right`): a small on-screen indicator of
  the pointer state, drawn as an overlay layer surface (wlr-layer-shell, so
  Hyprland, sway, ...) that takes **no input and no focus**: clicks go straight
  through. It shows a progress ring while the engage palm is held, "Pointer on"
  (green) once engaged, "Button down" (red) during a press or drag, "Point a
  finger" (orange) when engaged but no pointing hand is seen, and flashes
  "Pointer off" on release; when idle it is hidden. Positions: `top-right`,
  `top-left`, `bottom-right`, `bottom-left`, `top`, `bottom`; `off` disables it.
  It runs as a helper process under the *system* Python (needs PyGObject, GTK 3
  and gtk-layer-shell, e.g. Debian/Ubuntu `python3-gi gir1.2-gtklayershell-0.1`)
  and switches itself off, with a log line, if those or Wayland are missing.
- `action.pointer_monitor` (default `focused`, Hyprland only): the screen area the
  camera frame maps onto: `focused` (the focused monitor, follows focus), `all`
  (every monitor as one area: the bounding box of the layout, so with monitors
  of different sizes the camera corners can land in an empty gap, where the
  compositor clamps the cursor) or a monitor name such as `DP-1`. A named
  monitor that is unplugged falls back to the focused one and is used again
  when it returns. The layout (hotplug, resolution/scale/rotation changes,
  focus) is re-read every 2 s while running. Switch it in the UI under the
  camera picker ("Screen") or via `POST /api/monitor {"target": ...}`
  (`GET /api/monitors` lists them); `$CAMMY_MONITOR` overrides the config.
- `action.pointer_margin` (default `0.12`): border of the camera frame the finger
  pointer ignores on each side. The hand is tracked badly at the frame edge, so the
  screen edges are reached from inside the frame. `0` uses the whole frame.
- `action.pointer_lookahead_ms` (default `20`): the cursor is placed this far ahead of
  the tracked fingertip, cancelling camera-to-cursor delay. `0` = off; above ~40 ms
  the cursor gets jittery. The fingertip goes through a Kalman tracker
  (`common/trajectory.py`) that ignores single glitch frames and keeps gliding
  along the finger's path for up to 0.3 s when the hand is lost.
- `action.tracker` (default `{}`): overrides for the fingertip tracker parameters
  (`meas_noise`, `accel_rest`, `accel_move`, `still_speed`, `move_speed`,
  `gate_dist`, ...). Don't write it by hand: record a session and run
  `task tune-pointer -- run.csv` (add `--write-config` to store the result). The
  tool replays the recording through the tracker, scores jitter at rest and lag in
  motion against a non-causal smoothing of the same data, and searches for better
  parameters. It needs a minute or two of steady pointing to say anything useful.
- **Pointer debug view** (UI, below the camera, on by default): over the camera
  preview it draws the measured fingertip samples (grey dots), the tracker's path
  (blue; dashed while coasting after the hand was lost), the cursor target with
  lookahead (green circle, filled while the mouse button is down) and glitch
  samples the outlier gate ignored (red crosses), plus a status line with the
  finger speed. The backend sends `pointer_debug` messages over the WebSocket
  while the pointer is in use.
- **Teach gestures** (UI, "Teach gestures" card): the built-in rules misread some
  hands (a finger pointing at the camera, a tilted hand). Pick a gesture, hold it in
  front of the camera, press *Record 2 s* and move the hand a little; do this for
  at least two gestures (>= 10 frames each) and cammy classifies by comparing the
  hand shape with *your* examples (k nearest neighbours on a shape that ignores
  position, size and rotation in the image). Shapes unlike anything taught fall
  back to the built-in rules. Teach "No gesture (relaxed hand)" so a resting hand
  does not get forced into a gesture. Examples are stored in
  `~/.config/cammy/gesture_samples.json`; the REST API is
  `GET /api/gestures/samples`, `POST /api/gestures/samples/{gesture}/capture?frames=40`
  and `DELETE /api/gestures/samples/{gesture}`.
- `detection.low_light_boost` (default `auto`): brightens dark frames *before hand
  detection* (gamma towards a target brightness plus local contrast on the
  luminance, ~3 ms per frame); the preview and recordings keep the raw image.
  `auto` only acts when the scene is dark, `on` always, `off` never. This is what
  keeps tracking working with `camera.keep_framerate`, which trades brightness
  for frame rate. On recorded footage darkened to a quarter, hands were found in
  140/400 frames without it and 368/400 with it (0 vs 371 at an eighth). Face
  recognition is not affected (enrolled faces were captured unprocessed).
- `CAMMY_POINTER_LOG=/path/file.csv` (environment variable): record the raw
  fingertip stream (`t,x,y`; empty x/y = finger not seen) for offline tuning.
  With `CAMMY_RECORD_VIDEO=1` as well, the camera frames are saved next to it
  (`run.mp4` and `run.frames.csv` with gesture and fingertip per frame, same
  clock). The video shows your face and room: only enable it when you want it.
- `action.require_engage` (default `true`): the pointer only works while *engaged*.
  Hold `action.engage_gesture` (default `open_palm`) for `action.engage_hold_ms`
  (500) to take over the mouse; hold `action.disengage_gesture` (`fist`) or leave
  the camera for `action.engage_lost_timeout_s` (3) to release it. The two gestures
  are reserved for this and do not trigger their mapped actions (by default
  open palm = play, fist = pause); pick other gestures here if you need those, or
  set `require_engage` to `false` to get the old always-on behaviour.
- `action.pointer_mode` (default `absolute`): `absolute` puts the cursor where the
  finger is in the camera frame. `relative` works like a touchpad: the cursor moves
  by the finger's movement, scaled by `action.pointer_gain_min` (default `0.6`,
  slow movements, precise) up to `action.pointer_gain_max` (`2.5`, fast flicks that
  cross the screen). Lifting the hand away and pointing again (or re-engaging)
  continues from where the cursor really is, so you can reposition your hand like
  lifting a finger off a touchpad. The backend must be restarted after changing it.
- **Pinch = left mouse button.** Touch thumb tip to index tip (measured relative to
  hand size, with separate close/open thresholds so it does not flicker): a short
  pinch clicks, a held pinch drags, and parting the fingers releases. The button
  goes down where the cursor was `action.press_lag_ms` (default `150`) ago, since
  the fingertip moves while the fingers close, and the cursor stays put while the
  press settles. The button is always released if the hand is lost for 0.3 s,
  pointer control is released, or it is disabled.
- **Scroll.** Hold `action.scroll_gesture` (default `peace`, i.e. index and middle
  finger up) and move the hand up/down. `action.scroll_gain` is wheel steps per
  camera-frame height (default `30`, negative inverts the direction). The gesture
  is then reserved for scrolling; set `scroll_gesture` to `""` to keep its mapped
  action (default: next track).
- `performance.face_process` (default `true`): face recognition runs in its own
  process, at low priority (`performance.face_nice`, default `15`) and with few
  threads (`performance.face_threads`, default `2`). Face embedding (200-300 ms)
  competes with hand tracking for the CPU: measured on recorded footage, hand
  tracking latency while recognising was +22 ms median / +35 ms p95 with
  recognition in a thread, and only +5 / +12 ms in the low-priority process.
  A child that dies or hangs is restarted; `false` runs it in a thread again.
  Enrolled identities are shared through the identity files, so enrolment and
  listing work as before.
- `performance.face_fps` caps face recognition (default 5 per second, `0` = every
  frame) so it does not take CPU away from hand tracking.
- Live numbers: `curl http://localhost:50800/api/metrics` (`hand_end_to_end` is the
  time from capture to reaction in milliseconds).


## Performance Settings

### `performance.tier`

| Value | Description | Use Case |
|-------|-------------|----------|
| `auto` | Automatically adjust | Default |
| `high` | Maximum quality, lower FPS | Desktop with GPU |
| `medium` | Balanced | Most laptops |
| `low` | Maximum FPS, lower quality | Older hardware |

### `performance.target_fps`

Target frames per second (1-60). Lower values reduce CPU usage.

### `performance.detection_resolution`

Resolution for detection model `[width, height]`. Lower = faster but less accurate.

## Detection Settings

### `detection.face_similarity_threshold`

Threshold for face matching (0.0-1.0):

- **Lower (0.5)** - More matches, including false positives
- **Default (0.65)** - Balanced
- **Higher (0.8)** - Strict matching, more "unknown"

### `detection.gesture_confidence_threshold`

Minimum confidence for gesture recognition (0.0-1.0).

### `detection.max_faces` / `max_hands`

Maximum number of faces/hands to track simultaneously.

## Camera Settings

### `camera.device_index`

Camera device to use:

- `0` - Default camera
- `1`, `2` - Additional cameras

List available cameras:

```bash
python -c "from cammy.camera_capture import get_available_cameras; print(get_available_cameras())"
```

## Gesture Mappings

Customize which gesture triggers which action via the web interface or REST API.

### Commands

There are no built-in commands and no default mappings: a gesture does nothing
until you create a command and map it. Commands and mappings are stored in
`~/.config/cammy/commands.json`. See
[Running commands with gestures](GUIDE.md#running-commands-with-gestures) for
the command types.

### Set via REST API

```bash
# Get current mappings
curl http://localhost:50800/api/gestures/mapping

# Map a gesture to a command you created (here one named "volume_mute")
curl -X POST http://localhost:50800/api/gestures/mapping \
  -H "Content-Type: application/json" \
  -d '{"gesture": "thumbs_down", "action": "volume_mute"}'

# Remove a mapping (the gesture then triggers nothing)
curl -X DELETE http://localhost:50800/api/gestures/mapping/thumbs_down
```

The GET answer also lists every mappable gesture under `gestures`. A gesture with a
`reserved` reason is used by the pointer (pointing, pinch, the engage/disengage and scroll
gestures): a command mapped to it does not fire while mouse control is on. With the default
settings `thumbs_up`, `thumbs_down`, the motion gestures, push, pull and the body poses are free.
A gesture with a `needs` text (push and pull without a second camera) cannot be detected right now.

### Second camera (`camera.second_device_index`, `baseline_cm`, `fov_degrees`)

A second camera beside the first gives each hand a position in space; see the
[guide](GUIDE.md#two-cameras-where-a-hand-is-in-space).

- `camera.second_device_index` (default `null` = no second camera): its device index.
- `camera.baseline_cm` (default `20`): distance between the two lenses. Measure it.
- `camera.fov_degrees` (default `65`): the horizontal field of view the
  self-calibration starts from. It finds the real value itself.
- `performance.depth_fps` (default `15`): how often the second camera's hands
  are detected.

- `detection.depth_gestures` (default `true`): detect push and pull.
- `detection.push_min_distance_cm` (default `10`): how far the hand has to travel for one.

- `action.keyboard_key_cm` (default `3.0`): wanted size of a key of the
  [virtual keyboard](GUIDE.md#virtual-keyboard).

Push and pull are locked while the measured hand is implausible; see the
[guide](GUIDE.md#when-depth-is-locked).

The second camera uses the first one's `width`, `height` and `fps`. The
calibration is stored in `~/.config/cammy/stereo.json`; delete the file to
start over.

## Motion gestures

`detection.motion_gestures` (default `true`) switches swipes and grab on.
`detection.swipe_min_distance` (default `0.2`) is how far a swipe has to
travel, as a share of the picture. See the [guide](GUIDE.md#motion-gestures).

## Body poses

`detection.pose_enabled` (default `true`) switches body pose detection on.
`detection.pose_hold_ms` (default `500`) is how long a pose has to be held,
`performance.pose_fps` (default `10`) how often the body is looked at. See the
[guide](GUIDE.md#body-poses).

## Keyboard layout for key presses

`action.keyboard_layout` (default `"auto"`) decides which physical key is
pressed for a character such as `z` or `ä`. `"auto"` uses the layout in use
(Hyprland, then `$XKB_DEFAULT_LAYOUT`, `localectl`, then the locale); set
`"de"` or `"de:nodeadkeys"` (layout:variant) to fix it. Named keys such as
`volumeup`, `f5` or `ctrl` do not depend on the layout.

## Webhook Actions

Trigger HTTP endpoints with gestures:

```json
{
  "action_type": "webhook",
  "action_name": "my_webhook",
  "payload": {
    "url": "http://localhost:8080/trigger",
    "method": "POST",
    "body": {"event": "gesture", "action": "play"}
  }
}
```

## Shell Actions

Execute shell commands:

```json
{
  "action_type": "shell",
  "action_name": "my_command",
  "payload": {
    "command": "open -a Safari",
    "shell": true
  }
}
```

## Identity Management

### Enroll New Identity via API

```bash
# Note: Requires a frame with a face
curl -X POST http://localhost:50800/api/identities \
  -H "Content-Type: application/json" \
  -d '{"name": "alice", "metadata": {"note": "coworker"}}'
```

### Delete Identity

```bash
curl -X DELETE http://localhost:50800/api/identities/alice
```

### List Identities

```bash
curl http://localhost:50800/api/identities
```

## Reset Configuration

To reset all settings to defaults:

```bash
rm ~/.config/cammy/config.json
# Restart Cammy to regenerate defaults
```


## Running as a service, and the kill switch

`deploy/install.sh` installs `~/.config/systemd/user/cammy.service` (it does not
start or enable it unless you pass `--enable`, and it never edits your Hyprland
or waybar config; it prints the snippets for you to paste):

```bash
deploy/install.sh --enable          # install, start at login, start now
journalctl --user -u cammy -f       # logs
deploy/install.sh --uninstall       # stop, disable, remove
```

The service needs the session environment (`WAYLAND_DISPLAY`,
`HYPRLAND_INSTANCE_SIGNATURE`); the printed Hyprland snippet imports it with
`exec-once = systemctl --user import-environment ...`. Settings such as
`CAMMY_API_PORT=8010` go in `~/.config/cammy/service.env`. The unit restarts the
backend on failure, but gives up after 5 failures in 2 minutes.

`cammy-ctl` (`backend/src/cammy/ctl.py`, standard library only, so it runs with
the system Python in ~100 ms) controls a running backend through the REST API
(`--port`, `$CAMMY_API_PORT`, default 50800):

| command | what it does |
|---|---|
| `status` | prints the state; exit 0 enabled, 1 disabled, 2 offline |
| `keyboard` | opens the virtual keyboard, or closes it when it is open; exit 3 with the reason if it cannot |
| `enable` / `disable` / `toggle` | gesture and pointer control on/off. **`disable` is the kill switch**: it releases a held button, drops the engaged pointer and ignores the engage gesture until enabled again |
| `stop` | panic: disable, then stop the backend (the systemd unit, or SIGTERM for a hand-started one) |
| `waybar` | one JSON line for a waybar custom module (`engaged` / `enabled` / `disabled` / `offline`) |

`deploy/hyprland-snippet.conf` has the binds (`SUPER+SHIFT+Escape` toggles,
`SUPER+CTRL+SHIFT+Escape` stops) and `deploy/waybar-module.jsonc` +
`deploy/waybar-style.css` a status-bar toggle (click toggles, right-click stops).
The API also has `GET /api/action/status` and `POST /api/action/enable|disable`.
