"""What keeps Cammy from working, in words a user can act on.

The backend starts even when optional parts are missing (no hand detection, no
camera picture, no way to press keys). This module turns the state of those
parts into a list of problems for the web UI and the start-up log.

CODEMAP:
- Problem: one thing that does not work, and how to fix it
- find_problems(): pure check of the given state
- problems_to_dict(): JSON form for GET /api/status
"""

from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Tuple

# A camera that is open delivers frames continuously; older than this = no picture
STALE_FRAME_S = 2.0


@dataclass
class Problem:
    """One thing that does not work."""

    id: str
    message: str
    fix: str
    # "error": the main function is unusable; "warning": a part is missing
    severity: str = "warning"


def find_problems(
    camera_index: Optional[int],
    frame_age_s: Optional[float],
    hand_problem: Optional[Tuple[str, str]],
    key_backend: Optional[str],
    pointer_backend: Optional[str],
    pointer_can_click: bool,
    websocket_available: bool,
    pose_problem: Optional[Tuple[str, str]] = None,
    depth_problem: Optional[Tuple[str, str]] = None,
    depth_lock: Optional[Tuple[str, str]] = None,
    config_problem: Optional[Tuple[str, str]] = None,
) -> List[Problem]:
    """Problems for the given state, most important first.

    Args:
        camera_index: Selected camera, None when there is no camera object
        frame_age_s: Age of the newest camera frame, None when there is none
        hand_problem: (what is wrong, how to fix it) when hand detection is off
        key_backend: "ydotool", "pyautogui" or None
        pointer_backend: "hyprland", "pyautogui" or None
        pointer_can_click: False when the pointer can move but not click
        websocket_available: False when live updates cannot be sent
        pose_problem: (what is wrong, how to fix it) when body pose detection is
            switched on but off
        depth_problem: (what is wrong, how to fix it) when a second camera is
            configured but gives no hand positions
        depth_lock: (what is wrong, how to fix it) when the hand positions are
            measured but implausible, so nothing acts on them
        config_problem: (what is wrong, how to fix it) when config.json could not
            be read completely
    """
    problems: List[Problem] = []

    if config_problem:  # first: it can be the cause of the others
        problems.append(
            Problem("config", f"Problem in config.json: {config_problem[0]}", config_problem[1])
        )

    if camera_index is None or frame_age_s is None or frame_age_s > STALE_FRAME_S:
        which = "The camera" if camera_index is None else f"Camera {camera_index}"
        problems.append(
            Problem(
                "camera",
                f"{which} delivers no picture.",
                "Choose another camera in the list below, and check that no other "
                "program (video call, browser tab) is using it.",
                "error",
            )
        )

    if hand_problem:
        problems.append(
            Problem(
                "hand_detection",
                f"Hand detection is off: {hand_problem[0]}",
                hand_problem[1],
                "error",
            )
        )

    if pose_problem:
        problems.append(
            Problem("pose_detection", f"Body pose detection is off: {pose_problem[0]}", pose_problem[1])
        )

    if depth_problem:
        problems.append(
            Problem("depth", f"Hand positions in space are off: {depth_problem[0]}", depth_problem[1])
        )

    if depth_lock and not depth_problem:
        problems.append(
            Problem("depth_lock", f"Depth gestures are locked: {depth_lock[0]}", depth_lock[1])
        )

    if not websocket_available:
        problems.append(
            Problem(
                "live_updates",
                "Live updates are off: the 'websockets' package is not installed.",
                "Run `task install-backend` and restart the backend.",
                "error",
            )
        )

    if pointer_backend is None:
        problems.append(
            Problem(
                "pointer",
                "The mouse pointer cannot be moved.",
                "On Hyprland start Cammy inside the session; elsewhere install the "
                "'action' extra (pyautogui, X11 only).",
            )
        )
    elif not pointer_can_click:
        problems.append(
            Problem(
                "pointer_click",
                "The pointer moves but cannot click or scroll.",
                "Install ydotool and start its daemon: `ydotoold`.",
            )
        )

    if key_backend is None:
        problems.append(
            Problem(
                "keys",
                "Key presses cannot be sent, so key commands do nothing.",
                "Install ydotool and start its daemon (`ydotoold`), or install the "
                "'action' extra (pyautogui, X11 only).",
            )
        )

    return problems


def problems_to_dict(problems: List[Problem]) -> Dict[str, Any]:
    """JSON body for GET /api/status."""
    return {
        "ok": not any(p.severity == "error" for p in problems),
        "problems": [asdict(p) for p in problems],
    }
