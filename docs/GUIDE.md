# Cammy guide

Cammy watches your hand through a webcam. Your index finger moves the mouse
pointer, a pinch clicks and drags, and other gestures run commands you choose.
A web page shows the camera picture and lets you configure everything.

This guide describes every feature, its limits and its settings. To install
Cammy and set it up step by step, follow the [user manual](MANUAL.md); every
setting is listed in the [configuration reference](CONFIGURATION.md).

## What works today

| Feature | Status |
|---|---|
| Move the mouse pointer with the index finger | Works on Hyprland; on X11 through pyautogui |
| Click and drag with a pinch | Works, needs `ydotoold` on Hyprland |
| Scroll with the peace gesture | Works, needs `ydotoold` on Hyprland |
| Run a command on a gesture (key press, shell command, web request) | Works |
| Teach your own examples of a gesture | Works |
| Recognise faces and label them in the picture | Works when the `face` extra is installed; labels only |
| On-screen indicator of the pointer state | Hyprland/Wayland only |
| Kill switch from a hotkey or status bar (`cammy-ctl`) | Works |
| Motion gestures: swipe in four directions, grab | Works; not yet tried on real hands, thresholds may need tuning |
| Body poses: both arms up, one arm up, T-pose, leaning | Works; checked on one photo, not on live video |
| Body movements (as opposed to held poses) | Not built yet |
| Two cameras: where a hand is in space, in cm | Built; checked on simulated cameras only, never on real ones |
| Depth gestures: push, pull (two cameras) | Built; checked on simulated cameras and hands only |
| Virtual keyboard on the table (two cameras) | Built; checked on simulated cameras and hands only |

## Using the pointer

The pointer only reacts after you take control. Normal hand movement in front
of the camera does nothing until then.

| Gesture | What happens |
|---|---|
| 🖐 Open palm, held 0.5 s | Take control of the pointer |
| ☝️ Pointing | The pointer follows your index fingertip |
| 👌 Pinch (thumb tip to index tip) | Short pinch: left click. Held pinch: drag |
| ✌️ Peace, moved up or down | Scroll |
| ✊ Fist, held 0.3 s | Give control back |
| No hand in view for 3 s | Control is given back automatically |

Things to know:

- **The picture is mirrored.** Moving your hand to the right moves the pointer
  to the right.
- **The outer 12 % of the picture is unused**, because hands are tracked badly
  at the edge. You reach the screen edges from inside the picture.
- **One hand drives the pointer.** With two hands in view, the other hand does
  not move it.
- **Absolute or relative.** By default the pointer is where your finger is in
  the picture. With `action.pointer_mode = "relative"` it moves like a
  touchpad: slow movement is precise, fast movement covers the screen.
- **Several monitors.** The Screen list on the web page chooses whether the
  picture maps onto the focused monitor, one named monitor, or all of them.
- To use the pointer without taking control first, set
  `action.require_engage` to `false`.

## Motion gestures

Motion gestures are movements, not hand shapes. They do nothing until you
choose a command for them in the **Gesture Mappings** card, and like the
pointer they only count while you have control.

| Gesture | How |
|---|---|
| ⬅️ ➡️ ⬆️ ⬇️ Swipe left / right / up / down | Hold the open hand still, move it quickly in one direction, stop |
| 🤏 Grab | Close the open hand to a fist |

Things to know:

- **Directions are yours**, as with the pointer: a swipe to your right is
  "swipe right".
- **A swipe starts from rest and ends inside the picture.** Raising a hand into
  view, dropping it out of view or moving it slowly is not a swipe. The way back
  after a swipe is ignored for 0.6 s.
- **A swipe has to cover 20 % of the picture.** If ordinary movement triggers
  swipes, raise `detection.swipe_min_distance`; if swipes are missed, lower it.
- **Grab and giving control back share the fist.** A fist held for 0.3 s gives
  pointer control back, so open the hand again right after a grab to keep it,
  or choose another `action.disengage_gesture`.
- `detection.motion_gestures = false` switches them off.

## Body poses

Cammy also watches your upper body and draws it as an orange skeleton in the
camera picture. A pose counts after you hold it for half a second. Poses do
nothing until you choose a command for them in the **Gesture Mappings** card.

| Pose | How |
|---|---|
| 🙌 Both arms up | Both wrists above your head |
| 🙋 Left arm up / right arm up | One wrist above your head |
| 🧍 T-pose | Both arms stretched out sideways at shoulder height |
| ↙️ ↘️ Leaning left / right | Shoulders tilted by 15° or more |

Things to know:

- **Left and right are your own**, not the picture's.
- **Poses work without pointer control.** Unlike hand gestures they do not need
  the open palm first; nothing is mapped to them by default.
- **A pose runs its command once**, when it starts to count. Leave the pose and
  take it again to run it again.
- **Your shoulders must be visible.** A wrist or elbow outside the picture
  does not count, so the T-pose needs some distance to the camera.
- **One person.** With several people in view, MediaPipe picks one.
- **Cost:** about 20 ms of CPU per frame at 10 frames per second. On the
  4-core test machine hand tracking went from 26 to 25 frames per second.
  `detection.pose_enabled = false` switches it off; `performance.pose_fps`
  sets the rate and `detection.pose_hold_ms` the hold time.

## Two cameras: where a hand is in space

With a second camera beside the first, Cammy works out where each hand is in
space: how far to the right, how far down and how far away from the first
camera, in centimetres. It is shown in the **Metrics** card ("Hand distance"),
sent with every hand (`position_cm`), and makes [push and pull](#push-and-pull)
possible.

Set it up in `~/.config/cammy/config.json` while the backend is stopped (step by
step in the [manual](MANUAL.md#7-set-up-the-second-camera)):

```json
"camera": { "device_index": 0, "second_device_index": 2, "baseline_cm": 20 }
```

`baseline_cm` is the distance between the two lenses. Measure it: an error of
10 % there is an error of 10 % in every distance.

**The cameras calibrate themselves on your hand.** There is no chessboard and
no setup step. Show one hand to both cameras and move it slowly around the
picture: left, right, up, down, nearer and further away. "Hand distance" counts
up to 100 % and then shows centimetres. The calibration also finds the
cameras' field of view. It is kept in `~/.config/cammy/stereo.json` for the
next start.

**When a camera is moved**, the hands stop fitting the calibration. Cammy
notices that within about a second of seeing a hand, drops the calibration and
starts a new one; move your hand around again.

Things to know:

- **Both cameras must be the same model** at the same resolution, and should
  look roughly the same way. Different lenses give wrong distances.
- **A hand needs to be seen by both cameras.** At the edge of one picture it
  has no position.
- **Fast movement is less exact.** The two cameras do not take their pictures
  at the same moment; Cammy corrects for that, but only roughly.
- **Cost:** the second camera's hands are detected `performance.depth_fps`
  (default 15) times a second. With simulated cameras on the 4-core test
  machine hand tracking stayed at 24 frames per second.
- **Accuracy is not measured on real cameras yet.** With simulated cameras
  and 1.5 pixels of noise, a hand at 60 cm is placed within about 1 cm. Real
  hand landmarks are noisier, and differently wrong in each camera.

### Push and pull

| Gesture | How |
|---|---|
| 🫸 Push | Hold the open hand still, move it quickly towards the camera, stop |
| 🫷 Pull | The same, away from the camera |

They follow the rules of the [motion gestures](#motion-gestures): they only
count while you have control, do nothing until you map a command to them, and
the way back is ignored for 0.6 s (rest longer, and the way back is a gesture
of its own). The hand has to travel 10 cm (`detection.push_min_distance_cm`),
more when the measured distance is noisy, and mostly straight towards or away
from the camera. `detection.depth_gestures = false` switches them off.

### When depth is locked

Two cameras can fit together perfectly and still measure wrong centimetres.
Cammy therefore checks every calibration on your hand while it runs, and
**nothing acts on depth until that check passes** (about a second of a calm
hand in both pictures). It locks again when the check fails later. "Hand
distance" then shows a 🔒 with the reason, and the **Not working** card says
what to do:

| Check | Usual cause when it fails |
|---|---|
| The palm (wrist to finger bases) measures 6.5 to 12 cm | `camera.baseline_cm` is wrong; the message suggests a value |
| It measures the same near and far, within 20 % | Different camera models, or a bad calibration; Cammy redoes it up to twice by itself |
| The distance jumps by less than 3 cm from picture to picture | Dim light, hand too far away, cameras too close together |

The check cannot see a `baseline_cm` that is off by less than hands differ
from each other, about a quarter. Such an error only makes push and pull
need a little more or less movement.

## Virtual keyboard

With two cameras that look down on a table, Cammy draws a keyboard onto the
table in the camera picture, and a tap of an index finger types into whatever
window has the focus. Keep the web page in view: the keyboard is only visible
there.

Open it with **Open** in the **Virtual Keyboard** card, or with
`cammy-ctl keyboard` (which a hotkey or a gesture's shell command can run).

1. **Place it.** Lay one hand flat on the table, fingers stretched, in the
   middle of both pictures, and hold it still for 1.5 s. The keyboard appears
   around it, with "up" where your fingers point.
2. **Check it.** Tap the five highlighted keys with an index finger. Nothing is
   typed yet: this shows that Cammy reads your taps correctly and teaches it how
   high your fingertip is when it touches the table. After more than three
   wrong keys it starts over.
3. **Type.** Lift the finger about 3 cm between two taps. ⇧ counts for the next key.

Things to know:

- **Index fingers only**, one or both hands. This is for short texts, not for
  touch typing.
- **While it is open, your hands do nothing else**: no pointer, no gestures.
  Body poses still work.
- **It stops by itself** when that is safer: it pauses while
  [depth is locked](#when-depth-is-locked), has to be placed again when a
  camera was moved, refuses a table where the fingertip height is too noisy
  (light!), and closes after 60 s without a hand. `cammy-ctl disable` closes it too.
- **Keys follow your keyboard layout** (QWERTZ, QWERTY or AZERTY). Characters
  such as `ä` need `xkbcli`, as with [key commands](#running-commands-with-gestures).
- **Keys are 3 cm wide**, less (down to 2.2 cm) if the keyboard would not fit
  into both pictures. `action.keyboard_key_cm` changes that.
- **Not tried on real cameras yet.** With simulated ones (60 cm above the
  table, 0.7 pixels of noise, 30 frames per second) about 99 of 100 taps gave
  the right key when the finger lifted 3 cm, and about 90 of 100 when it lifted
  only 2 cm. Below 20 hand tracking frames per second errors increase.

## Running commands with gestures

A command is one of three things:

| Type | What it does | Fields |
|---|---|---|
| `keypress` | Presses a key or a combination | `key` (`volumeup`, `ctrl+shift+t`), `count` |
| `shell` | Runs a shell command | `command` (`notify-send hi`) |
| `webhook` | Sends a web request | `url`, `method`, `body` |

Cammy starts without any command and without any mapping. Create commands in
the **Commands** card, then pick one per gesture in the **Gesture Mappings** card. "— no action —" removes a mapping. Each command has
a cooldown, the shortest time between two runs.

Earlier versions started with seven media commands and five mappings. On its
first start this version removes those from `~/.config/cammy/commands.json`
once, as far as they are untouched: a command you changed, created or mapped
to a gesture yourself stays, and so do the mappings to it.

Cammy recognises seven hand shapes (fist, open palm, thumbs up, thumbs down,
peace, pointing and pinch), five [motion gestures](#motion-gestures), [push and
pull](#push-and-pull) with a second camera, and six [body poses](#body-poses). The
pointer uses five of the shapes, and those are marked "in use" in the mappings
list. **With the default settings 👍 thumbs up, 👎 thumbs down, the motion
gestures, push, pull and the body poses are free for commands.** To free more:

| To free | Change |
|---|---|
| ✌️ Peace | `action.scroll_gesture` to `""` (no scrolling) |
| 🖐 Open palm and ✊ fist | `action.require_engage` to `false`, or other `engage_gesture` / `disengage_gesture` |

Key presses go through `ydotool` when `ydotoold` runs, otherwise through
pyautogui (X11 only). Characters follow the keyboard layout in use: `z`, `ä` or
`-` press whichever key types that character on your layout, adding Shift or
AltGr when needed. The layout is taken from Hyprland, then `$XKB_DEFAULT_LAYOUT`,
`localectl` and the locale; `action.keyboard_layout` (for example `"de"`)
overrides it. This needs `xkbcli` (part of libxkbcommon); without it only the
Y/Z swap of QWERTZ layouts is applied. When a key could not be sent, the Last Action card says "Not sent".

## The web page

Open http://localhost:5173 while the backend and the frontend are running.

| Card | What it is for |
|---|---|
| Camera picture | Live picture with detected hands, faces, the body skeleton and the pointer track |
| Not working | Appears only when something is missing; says what and how to fix it |
| Camera / Screen | Which camera to use and which monitor the pointer covers |
| Teach gestures | Record your own examples when a gesture is recognised badly |
| Virtual Keyboard | Open and close the [keyboard on the table](#virtual-keyboard); says what to do next |
| Last Action | The command that ran last and its cooldown |
| Commands | Create, edit and delete commands |
| Gesture Mappings | Choose the command for each gesture |
| Identities | Name the faces Cammy should recognise |
| Metrics | Frame rates, the current body pose, the distance of the hands (with a second camera) and the time from camera frame to reaction |
| Disable Actions | Switches all gesture control off |

The **Help** tab has a short version of this guide and links to the
[user manual](MANUAL.md).

## Teaching gestures

When a gesture is recognised badly for your hand or camera angle, record your
own examples: choose the gesture in the **Teach gestures** card, hold it in
front of the camera and press **Record 2 s**, moving the hand a little.

Cammy uses your examples instead of its built-in rules once at least two
gestures have 10 or more frames each. "No gesture (relaxed hand)" teaches what
should not count as a gesture. Examples are stored in
`~/.config/cammy/gesture_samples.json`.

## Faces

With the `face` extra installed (`task install-face`), Cammy detects faces and
labels the ones you enrolled in the **Identities** card. Recognition runs in a
separate low-priority process so it does not slow hand tracking down.

Identities are labels only: no gesture or command depends on who is in the
picture.

## Switching it off quickly

`cammy-ctl` controls a running backend from a shell, a hotkey or a status bar.

| Command | What it does |
|---|---|
| `cammy-ctl disable` | Kill switch: releases a held mouse button, drops pointer control, ignores gestures |
| `cammy-ctl enable` / `toggle` | Turn gesture control back on / flip it |
| `cammy-ctl keyboard` | Open or close the [virtual keyboard](#virtual-keyboard) |
| `cammy-ctl status` | Print the state |
| `cammy-ctl stop` | Disable, then stop the backend |
| `cammy-ctl waybar` | One JSON line for a waybar module |

`deploy/install.sh` installs a systemd user service and prints Hyprland key
binds and a waybar module; see
[Running as a service](CONFIGURATION.md#running-as-a-service-and-the-kill-switch).

## When something does not work

The web page shows a **Not working** card with the cause and the fix. The same
lines are in the backend log at start-up. The usual causes:

| What you see | Cause | Fix |
|---|---|---|
| "The backend does not answer." | Backend not running, or installed without the web API | `task dev-backend`; if it runs, `task install-backend` |
| "Camera N delivers no picture." | Wrong camera, or another program uses it | Choose another camera in the list; close video calls |
| "Problem in config.json: …" | A typing mistake in the file, or a setting that does not exist | Correct what the message names and restart the backend; see the [configuration](CONFIGURATION.md#when-the-file-has-a-mistake) |
| "Hand detection is off: the model file … is missing." | The MediaPipe model was not downloaded | `task download-models` |
| "Hand detection is off: the 'mediapipe' package is not installed." | Backend installed without the `hand` extra | `task install-backend` |
| "Body pose detection is off: the model file … is missing." | The pose model was not downloaded | `task download-models` |
| "The pointer moves but cannot click or scroll." | `ydotoold` is not running | Start `ydotoold` |
| "Depth gestures are locked: …" | The two cameras measure your hand implausibly | See [When depth is locked](#when-depth-is-locked) |
| "Key presses cannot be sent" | Neither `ydotoold` nor pyautogui | Start `ydotoold` |
| Low frame rate in dim light | The camera exposes longer | Add light; see `camera.keep_framerate` in the [configuration](CONFIGURATION.md) |
| "Camera N" cannot be opened: permission denied | Your user may not use cameras | `sudo usermod -aG video $USER`, then log in again |
| A key command types the wrong character | `xkbcli` is missing or the layout was not detected | Install `xkbcli`, or set `action.keyboard_layout` (for example `"de"`) |
| A gesture does nothing | It is "in use" by the pointer, or actions are disabled | See [Running commands](#running-commands-with-gestures); `cammy-ctl status` |
| Pointer is jittery or lags | Tracker constants do not fit your camera | Record a run and tune it, see below |

`GET /api/status` returns the same list as JSON.

## Tuning the pointer

Set `CAMMY_POINTER_LOG=/path/run.csv` before starting the backend to record the
fingertip samples of a session. Then:

```bash
task tune-pointer -- /path/run.csv --write-config
```

The tool replays the recording through the tracker, searches for constants
with less jitter and lag, and writes them to `action.tracker` in the config.
`CAMMY_RECORD_VIDEO=1` also records the camera frames next to the CSV; the
video shows your face and room and is only written when you ask for it.

## Where things are stored

| Path | Content |
|---|---|
| `~/.config/cammy/config.json` | Settings |
| `~/.config/cammy/commands.json` | Commands and gesture mappings |
| `~/.config/cammy/gesture_samples.json` | Taught gesture examples |
| `~/.config/cammy/stereo.json` | Calibration of the two cameras (delete it to calibrate again) |
| `~/.config/cammy/models/` | MediaPipe model files |
| `~/.config/cammy/service.env` | Environment for the systemd service |

## How it is built

```
Webcam ─▶ camera_capture ─┬─▶ hand_pipeline ─▶ action_executor ─▶ pointer, keys, commands
                          ├─▶ pose_pipeline ──▶ action_executor (held poses)
                          └─▶ face_process (own process) ─▶ labels
                                   │
              server (REST on 50800, WebSocket on 50765) ◀─▶ web page (5173)
```

Each backend module has a `*_CODEMAP.md` next to it in `backend/src/cammy/`.
