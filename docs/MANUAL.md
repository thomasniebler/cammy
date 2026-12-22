# Cammy user manual

Step by step from a fresh clone to typing on a virtual keyboard. Each part
builds on the one before and ends with what you should see, so you can stop
wherever you have what you need.

| Part | Afterwards you can | Needs |
|---|---|---|
| [1. Install](#1-install) | start Cammy | |
| [2. Start and check the picture](#2-start-and-check-the-picture) | see yourself with your hand drawn in | a webcam |
| [3. Move the pointer](#3-move-the-pointer) | point, click, drag, scroll | |
| [4. Run a command with a gesture](#4-run-a-command-with-a-gesture) | mute the sound with a thumbs up | |
| [5. Motion gestures](#5-motion-gestures) | swipe and grab | |
| [6. Body poses](#6-body-poses) | use your arms | |
| [7. Set up the second camera](#7-set-up-the-second-camera) | see how far away your hand is | a second webcam |
| [8. Push and pull](#8-push-and-pull) | push and pull | part 7 |
| [9. Virtual keyboard](#9-virtual-keyboard) | type on the table | part 7 |
| [10. Every day](#10-every-day) | switch it off fast, start it at login | |

This manual says what to do. What each feature does exactly, its limits and
its settings are in the [guide](GUIDE.md).

**Not tried on real hardware yet:** parts 7 to 9 have only been tested with
simulated cameras and hands, and the thresholds of part 5 may need tuning. If a
step there does not work as described, the fault may be Cammy's, not yours.

## 1. Install

You need:

- Linux with a webcam (built for Hyprland/Wayland; X11 works through pyautogui)
- Python 3.10 or newer with [uv](https://github.com/astral-sh/uv)
- Node.js 18 or newer
- [Task](https://taskfile.dev)
- `ydotool` with a running `ydotoold`, for clicks, scrolling and key presses on Wayland
- `xkbcli` (part of libxkbcommon), so key presses match your keyboard layout

```bash
git clone https://github.com/thomasniebler/cammy.git
cd cammy
task install
```

This installs the backend and the web page and downloads the detection models
to `~/.config/cammy/models/`. A plain `uv sync` is not enough: it installs
neither hand detection nor the web API.

Face labels are optional and a large download: `task install-face`.

## 2. Start and check the picture

1. Start the backend and leave it running: `task dev-backend`
2. In a second terminal, start the web page: `task dev-frontend`
3. Open http://localhost:5173.
4. If the picture comes from the wrong camera, choose another one in the
   **Camera** list under the picture.
5. Hold a hand into the picture.

**You should see** "Connected" at the top right, the camera picture, and your
hand drawn into it. The backend log says `Cammy started successfully`.

**If not:** a **Not working** card under the picture names the cause and the
fix. The log says `Cammy started with N problem(s)` and names the same ones
above that line. More causes are in the
[guide](GUIDE.md#when-something-does-not-work).

Good light on your hands helps more than any setting.

## 3. Move the pointer

1. Hold an open palm 🖐 towards the camera for half a second. "Pointer control"
   in the **Metrics** card changes to "engaged".
2. Point ☝️. The pointer follows your index fingertip.
3. Pinch 👌 thumb and index finger briefly to click. Keep pinching and move to
   drag.
4. Show ✌️ and move the hand up or down to scroll.
5. Make a fist ✊ and hold it to give control back. Taking the hand out of view
   for 3 seconds does the same.

**You should see** the pointer move only between steps 1 and 5. Before and
after that your hands do nothing, so you can move normally.

**If the pointer moves but does not click,** `ydotoold` is not running.
With several monitors, choose in the **Screen** list which one the pointer covers.

More: [Using the pointer](GUIDE.md#using-the-pointer).

## 4. Run a command with a gesture

Cammy starts without any command. As an example, a thumbs up mutes the sound:

1. In the **Commands** card press **+ New**.
2. Enter the ID `mute` and the label `Mute`, leave the type on **Keypress** and
   enter the key `volumemute`. Press **Save**.
3. In the **Gesture Mappings** card find `thumbs_up` and choose **Mute**.
4. Show a thumbs up 👍. This works with or without pointer control.

**You should see** "Mute" in the **Last Action** card, and the sound is off. Do
it again to turn it back on.

**If nothing happens,** check that your hand is drawn into the picture. Gestures marked "in use" in the list belong to the pointer and run no command.
If a gesture is recognised badly, [teach it](GUIDE.md#teaching-gestures).

To remove a mapping choose **— no action —**. Commands can also run a shell
command or send a web request:
[Running commands with gestures](GUIDE.md#running-commands-with-gestures).

## 5. Motion gestures

1. Choose a command for `swipe_left` in the **Gesture Mappings** card.
2. Take control with an open palm.
3. Hold the open hand still, move it quickly to your left, and stop while it is
   still in the picture.

**You should see** the command in the **Last Action** card.

**If it is missed,** make the movement longer and start from rest. The other
directions work the same way; for a grab 🤏, close the open hand to a fist and
open it again right away, because a fist that stays closed gives control back.

More: [Motion gestures](GUIDE.md#motion-gestures).

## 6. Body poses

1. Sit or stand so that your shoulders are in the picture. An orange skeleton
   is drawn over you.
2. Choose a command for `arms_up` in the **Gesture Mappings** card.
3. Raise both hands above your head and hold them there for half a second.

**You should see** the pose under "Body pose" in the **Metrics** card, and the
command in the **Last Action** card. Poses need no open palm first.

All poses: [Body poses](GUIDE.md#body-poses).

## 7. Set up the second camera

1. **Place the cameras** side by side, looking the same way, about 20 cm apart.
   Fix them so that they cannot shift. They must be the same model.
2. **Measure the distance between the two lenses** in centimetres.
3. **Find the camera numbers.** The **Camera** list shows a device after each
   name: `/dev/video2` is number 2.
4. **Stop the backend** (Ctrl+C). While it runs, it can overwrite what you edit
   next.
5. **Edit `~/.config/cammy/config.json`.** If the file does not exist, create it
   with this content. If it does, change these three values in its `camera`
   section and leave the rest:

   ```json
   {
     "camera": { "device_index": 0, "second_device_index": 2, "baseline_cm": 20 }
   }
   ```

   `device_index` is the camera whose picture you see, `second_device_index` the
   other one, and `baseline_cm` the distance you measured.
6. **Check the file:** `python3 -m json.tool ~/.config/cammy/config.json`. With a
   typing mistake in it, Cammy starts with default settings and does not say so.
7. **Start the backend** again: `task dev-backend`
8. **Calibrate.** Show one hand to both cameras and move it slowly around the
   picture: left, right, up, down, nearer and further away. "Hand distance" in
   the **Metrics** card counts up while you do.
9. **Hold the hand still** for about a second, so that Cammy can check the
   result.

**You should see** "Hand distance" in centimetres, roughly what a tape measure
says.

**If it stops counting,** the second camera does not see your hand. The page
only shows the first camera's picture, so turn the second one until it counts.
**If it shows a 🔒,** the measurement is not plausible and nothing acts on it;
the text says why, most often a wrong `baseline_cm`. See
[When depth is locked](GUIDE.md#when-depth-is-locked).

You do this once. The calibration is kept, and starts again by itself when a
camera was moved.

More: [Two cameras](GUIDE.md#two-cameras-where-a-hand-is-in-space).

## 8. Push and pull

1. Choose commands for `push` and `pull` in the **Gesture Mappings** card.
2. Take control with an open palm.
3. Hold the open hand still, move it quickly 10 cm or more towards the camera,
   and stop. That is a push 🫸. The same away from the camera is a pull 🫷.

**You should see** the command in the **Last Action** card.

**If not,** look at "Hand distance": without centimetres there, or with a 🔒,
push and pull are off.

More: [Push and pull](GUIDE.md#push-and-pull).

## 9. Virtual keyboard

The keyboard is drawn on your table, but only in the camera picture on the web
page. Keep the page in view while you type.

1. **Point both cameras down at the table.** About 60 cm away is what was
   simulated. Moving them starts the calibration again, so repeat steps 8 and 9
   of [part 7](#7-set-up-the-second-camera).
2. Press **Open** in the **Virtual Keyboard** card.
3. **Place it.** Lay one hand flat on the table in the middle of the picture,
   fingers stretched, and hold it still for 1.5 seconds. The keys appear around
   it.
4. **Check it.** Tap the highlighted key with an index finger, five times in
   all. Nothing is typed yet.
5. **Click into the window you want to type in,** with your real mouse: while
   the keyboard is open, your hands do not move the pointer.
6. **Type** with your index fingers. Lift the finger about 3 cm between taps.
7. Press **Close** when you are done. After 60 seconds without a hand it closes
   by itself.

**You should see** the letters in the window you clicked into.

**If it starts over during the check,** Cammy reads your taps wrongly: use
more light and lift the finger higher. The card always says what to do next.

More: [Virtual keyboard](GUIDE.md#virtual-keyboard).

## 10. Every day

**Switch it off at once:** press **Disable Actions** on the web page, or run this
in the `cammy` folder. It uses the system Python and needs nothing installed.

```bash
python3 backend/src/cammy/ctl.py disable    # and: enable, toggle, status, stop
```

Put it on a hotkey, because that also works when the pointer is out of hand.

**Start it at login:** `deploy/install.sh --enable` installs the backend as a
service and prints the hotkeys for Hyprland, ready to paste. The web page is not
part of the service; start it with `task dev-frontend` when you want to change
something or use the virtual keyboard. Details:
[Running as a service](CONFIGURATION.md#running-as-a-service-and-the-kill-switch).

**Update:** `git pull`, then `task install`, then restart the backend.

**Look something up:** the **Help** tab on the web page has the gestures at a
glance, the [guide](GUIDE.md) every feature, and
[configuration](CONFIGURATION.md) every setting.
