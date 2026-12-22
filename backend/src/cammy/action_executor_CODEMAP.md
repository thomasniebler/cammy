# Action Executor Module CODEMAP

## Overview

This module handles gesture-to-action mapping and action execution (keyboard, webhook, shell, mouse control).

## Directory

```
src/cammy/action_executor.py
```

## Dependencies

- `pyautogui` (optional) — keyboard presses and mouse control
- `requests` (optional)
- `subprocess` (stdlib)
- `threading` (stdlib)
- `time` (stdlib)

## Public API

### Functions

| Function | Description | Returns |
|----------|-------------|--------|
| `create_action_executor(mapping, cooldown_ms, commands_manager, mouse_control_enabled)` | Factory to create executor | `ActionExecutor` |

### Classes

| Class | Description |
|-------|-------------|
| `ActionExecutor` | Main executor with debouncing and mouse control |
| `ActionMapper` | Maps gestures to actions |
| `KeyPressAction` | Execute keyboard presses |
| `WebhookAction` | Execute HTTP webhooks |
| `ShellAction` | Execute shell commands |
| `MouseControlAction` | Move cursor and click via finger pointer tracking |

## Data Flow

```
[DetectedHand list]
     │
     ▼ ActionExecutor._update_engagement()  ── EngageGate (common/engage.py)
     │     palm held 0.5 s → engaged; fist held 0.3 s (or no hand for 3 s) → released
     │     pointer_state {engaged, progress} → callback (WebSocket); repeated every 1 s and
     │     when a hold is cancelled, so a UI that (re)connects catches up
     │
     ├─ engage/release gestures are reserved: never dispatched as mapped actions
     │
     ├─ (only while engaged, or always without a gate)
     │     POINTING gesture → MouseControlAction.move(landmark[8].x, .y)
     │     OK_SIGN gesture  → pinch: press() on the first frame (cursor position from
     │                        press_lag_ms ago, then a short settle hold), the button stays down
     │                        while pinching (= drag); release() when the pinch ends
     │     scroll gesture (peace) → _scroll(): vertical hand movement → wheel steps
     │     ActionExecutor._release_if_lost(): releases the button when the pinch is over, the
     │                        hand is gone (0.3 s grace), control is released or actions are
     │                        disabled; a failed release keeps the held state and is retried
     │     (OK_SIGN comes from PinchTracker in hand_pipeline, with hysteresis, not from the raw label)
     │
     └─ other gestures ──▶ ActionMapper.get_action()
                               │
                               ▼ (check cooldown)
                          ActionExecutor._take_cooldown()
                               │
                               ▼ (execute)
                          KeyPressAction / WebhookAction / ShellAction
                               │
                               ▼
                          [Action executed]
```

## Default Gesture Mappings

| Gesture | Action | Default Cooldown |
|---------|--------|------------------|
| FIST | media_pause | 1000ms |
| OPEN_PALM | media_play | 1000ms |
| THUMBS_UP | volume_up | 1000ms |
| THUMBS_DOWN | volume_down | 1000ms |
| PEACE | media_next | 1000ms |
| POINTING | *mouse move* (built-in) | continuous |
| OK_SIGN | *pinch: press / drag / release* (built-in) | none |

## Mouse Control

Backends (in order of preference): `HyprlandPointer` on Hyprland/Wayland, else `pyautogui` on X11. Hyprland wins even if pyautogui imports (XWayland only reaches X11 windows). `HyprlandPointer` (moves via the Hyprland IPC socket `dispatch movecursor`, clicks via `ydotool`; needs `ydotoold`). The camera maps onto one monitor: `$CAMMY_MONITOR` or the monitor focused at startup.

`MouseControlAction` runs the raw fingertip through a **Kalman tracker** (`common/trajectory.py`,
`FingerTracker`) before mapping it to screen coordinates: a constant-velocity model whose
acceleration noise is small while the finger rests (no jitter) and large while it moves (no lag).

- **Margin** (`margin`, default 0.12): the outer border of the camera frame is unused, so the screen
  edges are reachable although the hand is tracked badly at the frame edge.
- **Distance gate**: a measurement far from the prediction is ignored as a glitch; consecutive
  outliers that agree (same place, or the same direction at believable speed) are accepted as a real
  jump or fast sweep and restart the track with the speed they show.
- **Coasting**: when the finger is not seen for a frame, the track advances along its velocity (fading
  over ~0.15 s) instead of freezing; `ActionExecutor._pointer_lost()` coasts for a 0.3 s grace period,
  only a longer gap resets the tracker.
- **Lookahead** (`lookahead_ms`, default 20): the cursor aims slightly ahead of the track, faded by
  speed so a resting finger adds no jitter.
- **X axis is mirrored** (`screen_x = (1 − norm_x) × screen_width`) to match the typical
  mirrored/selfie camera preview shown in the UI.
- `reset_smoothing()` resets the tracker; the `tracker_params` override its constants.
- Opt-in recorder: `CAMMY_POINTER_LOG=/path.csv` writes the pointer samples (plus an MP4 and a frames
  CSV next to it, size capped).

Mouse control can be toggled:
```python
executor.enable_mouse_control()
executor.disable_mouse_control()
executor.mouse_control_enabled  # bool property
```

## Usage

```python
from cammy.action_executor import ActionExecutor, create_action_executor
from cammy.common import GestureType, DetectedHand

# Create executor (mouse control on by default)
executor = create_action_executor()

# Execute based on detected hands
actions = executor.execute([hand])

for action in actions:
    print(f"Executed: {action.action_name}")

# Disable mouse control if needed
executor.disable_mouse_control()

# Customize mapping
executor.mapper.set_mapping(GestureType.THUMBS_UP, "volume_up")
```

## Internal Structure

```
ActionExecutor
├── _mapper: ActionMapper
├── _key_press: KeyPressAction
├── _webhook: WebhookAction
├── _shell: ShellAction
├── _mouse_control: MouseControlAction
├── _mouse_enabled: bool
├── _last_action_time: Dict[action_name, timestamp]
├── _enabled: bool
└── execute(hands) → List[Action]

ActionMapper
├── _mapping: Dict[GestureType, action_name]
├── _action_configs: Dict[action_name, ActionConfig]
├── set_mapping(gesture, action_name)
└── get_action(gesture) → ActionConfig

MouseControlAction
├── _tracker: FingerTracker  # Kalman track (position, velocity), gate, coast, lookahead
├── move(norm_x, norm_y, timestamp=None) → ActionResult
├── click() → ActionResult
└── reset_smoothing()

KeyPressAction
└── execute(payload) → ActionResult

WebhookAction
└── execute(payload) → ActionResult

ShellAction
└── execute(payload) → ActionResult
```

## Error Handling

- Missing pyautogui: Skips key and mouse actions (returns SKIP)
- Missing requests: Skips webhook actions
- Shell timeout: Fails after 10s
- Action failure: Logs error, continues

## Thread Safety

- ActionExecutor uses threading.Lock for debounce tracking

## Notes for Future Agents

- POINTING and OK_SIGN gestures are reserved for mouse control; custom mappings for
  these gestures are silently bypassed when mouse control is enabled.
- To add new action types: Add to ActionType enum and add handler
- To add action sequences: Create composite actions in payload
- To add conditional actions: Add condition field to ActionConfig
## Slow actions

Shell commands and webhooks run on a small thread pool (`ActionExecutor._slow_actions`),
not on the hand-tracking thread that calls `execute()`. They are reported as executed
once dispatched; failures are logged by the handler. An action that is still queued or
running is not started again (no backlog when a command is slower than its cooldown), and
a queued action is dropped if actions get disabled before it starts.

## On-screen feedback (`screen_feedback.py`, `overlay/hud.py`)
`ActionExecutor.add_on_action_executed(cb)` chains a second listener after the WebSocket
broadcast. `ScreenFeedback.handle()` turns `pointer_state` / `pointer_debug` messages into a
display state (`FeedbackState`) and writes changes as JSON lines to the HUD helper
(`overlay/hud.py`, system Python + GTK 3 + gtk-layer-shell, click-through overlay).

## Monitor mapping (HyprlandPointer)
`choose_region(monitors, target)` (pure) picks origin/size for `focused` / `all` / a name;
`refresh(now)` re-reads `j/monitors` over the IPC socket at most every 2 s and reports a
change; `set_target()` applies at once. `MouseControlAction.monitor_info()/set_monitor()`
back `GET /api/monitors` and `POST /api/monitor` (persisted as `action.pointer_monitor`).

## Kill switch
`ActionExecutor.disable()` releases a held button, resets the tracker, resets the engage gate and
notifies the HUD/UI; a disabled executor does not run the engage gate. `status()` backs
`GET /api/action/status`, which `ctl.py` (cammy-ctl) uses (`status|enable|disable|toggle|stop|waybar`).

Every change of the mapped area bumps `HyprlandPointer.region_generation`; the hand thread
compares it in `MouseControlAction._sync_region()` (start of each move) and then forgets the
relative cursor and the cached last pixel, whoever triggered the refresh (UI polling included).

## Single pointer hand
`ActionExecutor._select_pointer_hand()` picks the one hand (POINTING or pinching) that drives the
pointer: the one nearest to the tracked fingertip, or the most confident when nothing is tracked.
It runs first in `execute()`; the other hands neither move the cursor nor keep the button down
(`_release_if_lost` looks at the selected hand's gesture only). `MouseControlAction.tracker_params`
(from `action.tracker`, written by `tools/tune_pointer.py --write-config`) overrides the
`FingerTracker` constants.

a queued action is dropped if actions get disabled before it starts. `ActionExecutor.shutdown()`
(called by `CammyApp.stop()`) disables actions, cancels queued ones and refuses new ones.

## Relative pointer mode (`action.pointer_mode = "relative"`)
`MouseControlAction._move_relative()` moves the cursor by the finger's movement instead of putting
it where the finger is, like a touchpad: gain from `_gain(speed)` (`pointer_gain_min` at rest to
`pointer_gain_max` from `RELATIVE_FAST_SPEED`, smoothstep). The state is `_rel_pos` (cursor, screen
pixels) and `_rel_prev` (last finger sample); both are dropped by `reset_smoothing()` / a changed
screen area, and the next sample re-reads the real cursor (`_read_cursor`: Hyprland `j/cursorpos`
or pyautogui) and seeds `_cursor` and `_history` from it without sending a move. While a press
settles the cursor holds still and the held position is still appended to `_history`, so a quick
second pinch (lag-compensated by `press_lag_ms`) lands on the true trajectory.

## Pointer debug messages (`pointer_debug`)
`MouseControlAction.debug_state()` returns the tracker's view in camera coordinates: `raw` (measured
fingertip, None while coasting), `track` (filtered), `target` (where the cursor is aimed, with
lookahead), `status` (`start`/`ok`/`rejected`/`coast`), `speed` and `button`. After every frame
`ActionExecutor._emit_pointer_debug()` sends it through the executor callback (WebSocket) as
`{"type": "pointer_debug", "active": true, "engaged": ..., ...}` while the pointer is in use, and
exactly one `{"type": "pointer_debug", "active": false}` when the track ends (also on the no-hands
early return). The frontend draws it as an overlay (`frontend/src/pointerDebug.ts`); the on-screen
HUD uses the same messages (`screen_feedback.py`).

## Key presses

`KeyPressAction` sends keys through `YdotoolKeyboard` (ydotool/uinput, needs `ydotoold`; works
on Wayland and X11) and falls back to `pyautogui`. Key names and `+` combinations
(`ctrl+shift+t`) are translated in `common/keys.py`. Without any backend the action returns
`SKIP`; the `action_executed` message then carries `"result": "skip"` so the UI can say the
key was not sent. `ActionExecutor.key_backend` names the backend in use.

Single characters in a key name follow the keyboard layout in use
(`common/keyboard_layout.py`): `detect_layout()` asks Hyprland (`j/devices`), then
`$XKB_DEFAULT_LAYOUT`, `localectl` and the locale; `load_keymap()` reads the layout through
`xkbcli compile-keymap`; `LayoutKeys.codes_for()` returns the key code, with shift or AltGr when
the character needs it. `action.keyboard_layout` overrides the detection.

## Motion gestures

`execute()` dispatches `DetectedHand.motion` (swipe, grab) through the same mapping, cooldown and
notification as a hand shape (`_dispatch_mapped`), before the hand's shape is looked at. With an
engage gate they only count while engaged (`_motion_allowed`).

`ActionExecutor.trigger(gesture)` runs the command mapped to an event that is not tied to a hand
(a body pose from `pose_pipeline.py`): same mapping, cooldown and notification, no engage gate.

## Reserved gestures

`ActionExecutor.reserved_gestures()` lists the gestures the pointer takes before the
gesture → command mapping is consulted (pointing, pinch, engage/disengage, scroll), with a
reason each. `ActionMapper.remove_mapping()` unmaps a gesture. `CommandsManager` starts
without commands and mappings. The ones older versions started with
(`FORMER_DEFAULT_COMMANDS`, `FORMER_DEFAULT_GESTURE_MAPPINGS`) are removed from an existing
`commands.json` once, as far as the user did not change or map them; the file then carries
`"former_defaults_removed": true`.

## Virtual keyboard

`ActionExecutor.type_key(combo)` presses a key of the virtual keyboard through `KeyPressAction`,
without mapping or cooldown; `False` when actions are disabled or the key could not be sent. While
the keyboard is open `CammyApp` calls `execute([])`, so the hands neither point nor trigger commands.
