"""Main entry point for Cammy system.

This module orchestrates:
- Camera capture
- Face detection/recognition
- Hand gesture detection
- Action execution
- WebSocket streaming

CODEMAP:
- main(): Entry point
- CammyApp: Main application class
"""

import asyncio
import signal
import sys
import threading
import os
import time
from pathlib import Path
from typing import Any, Optional, List

from .camera_capture import CameraCapture, create_camera_capture
from .face_pipeline import FacePipeline, create_face_pipeline
from .face_process import FaceProcess
from .screen_feedback import ScreenFeedback
from .hand_pipeline import HandDetector, HandPipeline, create_hand_pipeline
from .pose_pipeline import PosePipeline, create_pose_pipeline
from .stereo_pipeline import StereoPipeline, create_stereo_pipeline
from .action_executor import ActionExecutor, create_action_executor
from .server import CammyServer, create_server

from .common.logging import setup_logger
from .common.config import CammyConfig, ConfigManager, get_config_manager
from .common.queue import ThreadSafeQueue, PipelineQueue
from .common.metrics import SystemMetrics
from .common.types import DetectedHand, GestureType, PipelineResult
from .common.commands import CommandsManager
from .common.recorder import SessionRecorder
from .common.engage import EngageGate
from .common.virtual_keyboard import VirtualKeyboard
from .common.lowlight import LowLightEnhancer


logger = setup_logger(__name__)


class CammyApp:
    """Main application class orchestrating all components."""

    def __init__(self, config: Optional[CammyConfig] = None):
        """Initialize the application.

        Args:
            config: Configuration (loads from default if not provided)
        """
        self._config = config or get_config_manager().load()
        self._metrics = SystemMetrics()

        self._camera: Optional[CameraCapture] = None
        self._face_pipeline: Optional[Any] = None  # FacePipeline or FaceProcess
        self._feedback: Optional[ScreenFeedback] = None
        self._hand_pipeline: Optional[HandPipeline] = None
        self._pose_pipeline: Optional[PosePipeline] = None
        self._stereo_pipeline: Optional[StereoPipeline] = None
        self._second_camera: Optional[CameraCapture] = None
        self._keyboard: Optional[VirtualKeyboard] = None
        self._keyboard_was_active = False
        self._action_executor: Optional[ActionExecutor] = None
        self._server: Optional[CammyServer] = None
        self._commands_manager: Optional[CommandsManager] = None
        # Opt-in: CAMMY_POINTER_LOG=<csv> and CAMMY_RECORD_VIDEO=1 (see common/recorder.py)
        self._recorder: Optional[SessionRecorder] = None
        self._lowlight = LowLightEnhancer(self._config.detection.low_light_boost)
        pointer_log = os.environ.get("CAMMY_POINTER_LOG")
        if pointer_log and os.environ.get("CAMMY_RECORD_VIDEO") == "1":
            self._recorder = SessionRecorder(pointer_log, fps=self._config.camera.fps)

        self._running = False
        self._threads: List[threading.Thread] = []

        logger.info("CammyApp initialized")

    def _scroll_gesture(self) -> Optional[GestureType]:
        name = self._config.action.scroll_gesture
        try:
            return GestureType(name) if name else None
        except ValueError:
            logger.warning(f"Invalid scroll gesture in config: {name!r}; scrolling is off")
            return None

    def _make_engage_gate(self) -> Optional[EngageGate]:
        action = self._config.action
        if not action.require_engage:
            return None
        try:
            return EngageGate(
                engage_gesture=GestureType(action.engage_gesture),
                disengage_gesture=GestureType(action.disengage_gesture),
                engage_hold_s=action.engage_hold_ms / 1000.0,
                lost_timeout_s=action.engage_lost_timeout_s,
            )
        except ValueError as e:
            logger.warning(f"Invalid engage gesture in config ({e}); pointer is always on")
            return None

    def start(self) -> None:
        """Start all components."""
        logger.info("Starting Cammy...")

        # Initialize camera
        # Capture at the camera's own rate; performance.target_fps is not a
        # capture setting and would throttle hand tracking to 15 fps.
        self._camera = create_camera_capture(
            device_index=self._config.camera.device_index,
            target_fps=self._config.camera.fps,
            width=self._config.camera.width,
            height=self._config.camera.height,
            metrics=self._metrics,
            keep_framerate=self._config.camera.keep_framerate,
        )

        # Initialize commands manager (persisted user-defined commands)
        self._commands_manager = CommandsManager()

        # Initialize pipelines
        perf = self._config.performance
        if perf.face_process:
            self._face_pipeline = FaceProcess(
                threshold=self._config.detection.face_similarity_threshold,
                max_faces=self._config.detection.max_faces,
                nice=perf.face_nice,
                threads=perf.face_threads,
            )
        else:
            self._face_pipeline = create_face_pipeline(
                threshold=self._config.detection.face_similarity_threshold,
                max_faces=self._config.detection.max_faces,
                metrics=self._metrics,
            )

        self._hand_pipeline = create_hand_pipeline(
            max_hands=self._config.detection.max_hands,
            min_confidence=self._config.detection.gesture_confidence_threshold,
            metrics=self._metrics,
            min_detection_confidence=self._config.detection.min_detection_confidence,
            min_tracking_confidence=self._config.detection.min_tracking_confidence,
            motion_gestures=self._config.detection.motion_gestures,
            swipe_min_distance=self._config.detection.swipe_min_distance,
        )

        # Body poses are optional: no pipeline (and no thread) when switched off
        self._pose_pipeline = None
        if self._config.detection.pose_enabled:
            self._pose_pipeline = create_pose_pipeline(
                metrics=self._metrics,
                min_confidence=self._config.detection.min_detection_confidence,
                hold_s=self._config.detection.pose_hold_ms / 1000.0,
            )

        # A second camera gives the hands a position in space
        second_index = self._config.camera.second_device_index
        if second_index is not None:
            self._second_camera = create_camera_capture(
                device_index=second_index,
                target_fps=self._config.camera.fps,
                width=self._config.camera.width,
                height=self._config.camera.height,
                keep_framerate=self._config.camera.keep_framerate,
            )
            self._stereo_pipeline = create_stereo_pipeline(
                HandDetector(
                    max_hands=self._config.detection.max_hands,
                    min_detection_confidence=self._config.detection.min_detection_confidence,
                    min_tracking_confidence=self._config.detection.min_tracking_confidence,
                ),
                baseline_cm=self._config.camera.baseline_cm,
                fov_degrees=self._config.camera.fov_degrees,
                depth_gestures=self._config.detection.depth_gestures,
                push_min_distance_cm=self._config.detection.push_min_distance_cm,
            )

        if self._stereo_pipeline is not None:
            self._keyboard = VirtualKeyboard(key_cm=self._config.action.keyboard_key_cm)

        self._action_executor = create_action_executor(
            cooldown_ms=self._config.action.cooldown_ms,
            pointer_margin=self._config.action.pointer_margin,
            pointer_lookahead_ms=self._config.action.pointer_lookahead_ms,
            engage_gate=self._make_engage_gate(),
            press_lag_ms=self._config.action.press_lag_ms,
            pointer_mode=self._config.action.pointer_mode,
            pointer_monitor=self._config.action.pointer_monitor,
            pointer_gain_min=self._config.action.pointer_gain_min,
            pointer_gain_max=self._config.action.pointer_gain_max,
            tracker_params=self._config.action.tracker,
            scroll_gesture=self._scroll_gesture(),
            scroll_gain=self._config.action.scroll_gain,
            keyboard_layout=self._config.action.keyboard_layout,
            commands_manager=self._commands_manager,
        )

        # Initialize server
        self._server = create_server(
            host=self._config.server.host,
            ws_port=self._config.server.port,
        )

        # Wire dependencies into REST API (also wires action_executed callback)
        self._server.set_dependencies(
            config_manager=get_config_manager(),
            identity_store=self._face_pipeline.identity_store,
            face_pipeline=self._face_pipeline,
            action_executor=self._action_executor,
            camera=self._camera,
            commands_manager=self._commands_manager,
            metrics=self._metrics,
            hand_pipeline=self._hand_pipeline,
            pose_pipeline=self._pose_pipeline,
            stereo_pipeline=self._stereo_pipeline,
            second_camera=self._second_camera,
            keyboard=self._keyboard,
        )

        # On-screen feedback (HUD); off without Wayland/GTK, or when configured off
        feedback_position = self._config.action.screen_feedback
        if feedback_position and feedback_position != "off":
            self._feedback = ScreenFeedback(feedback_position)
            if self._feedback.enabled:
                self._action_executor.add_on_action_executed(self._feedback.handle)

        # Start components
        self._camera.start()
        if self._second_camera is not None:
            self._second_camera.start()
        self._server.start(start_rest=True)

        self._running = True

        # Start processing threads
        self._start_processing_threads()

        # The backend runs without its optional parts; say so instead of a bare "started"
        # (not the cameras: they are still opening)
        problems = [p for p in self._server.find_problems() if p.id not in ("camera", "depth")]
        for problem in problems:
            logger.warning(f"{problem.message} {problem.fix}")
        logger.info("Cammy started" + (f" with {len(problems)} problem(s), see above" if problems else " successfully"))

    def _start_processing_threads(self) -> None:
        """Start the processing threads."""
        # Thread for face processing
        face_thread = threading.Thread(
            target=self._face_processing_loop,
            daemon=True,
            name="FaceProcessor",
        )
        face_thread.start()
        self._threads.append(face_thread)

        # Thread for hand processing
        hand_thread = threading.Thread(
            target=self._hand_processing_loop,
            daemon=True,
            name="HandProcessor",
        )
        hand_thread.start()
        self._threads.append(hand_thread)

        if self._pose_pipeline is not None and self._pose_pipeline.problem is None:
            pose_thread = threading.Thread(
                target=self._pose_processing_loop,
                daemon=True,
                name="PoseProcessor",
            )
            pose_thread.start()
            self._threads.append(pose_thread)

        if self._stereo_pipeline is not None and self._stereo_pipeline.problem is None:
            second_thread = threading.Thread(
                target=self._second_camera_loop,
                daemon=True,
                name="SecondCamera",
            )
            second_thread.start()
            self._threads.append(second_thread)

        logger.info(f"Started {len(self._threads)} processing threads")

    def _second_camera_loop(self) -> None:
        """Look for hands in the second camera's pictures, at its own capped rate."""
        logger.info("Second camera thread started")
        last_timestamp = 0.0
        depth_fps = self._config.performance.depth_fps
        min_interval = 1.0 / depth_fps if depth_fps > 0 else 0.0
        lowlight = LowLightEnhancer(self._config.detection.low_light_boost)

        while self._running:
            if not self._second_camera.is_running():
                time.sleep(0.1)
                continue

            frame = self._second_camera.get_fresh_frame(last_timestamp, timeout=1.0)
            if frame is None:
                continue
            last_timestamp = frame.timestamp
            started = time.perf_counter()

            try:
                self._stereo_pipeline.process_second(lowlight.process(frame.frame), frame.timestamp)
            except Exception as e:
                logger.warning(f"Hand detection on the second camera failed: {e}")
                time.sleep(1.0)
                continue
            self._metrics.record_rate("depth")

            # Tapping is over in a few pictures: the keyboard needs all of them
            if self._keyboard is not None and self._keyboard.active:
                continue
            spare = min_interval - (time.perf_counter() - started)
            if spare > 0:
                time.sleep(spare)

    def _run_keyboard(self, hands: List[DetectedHand], timestamp: float) -> bool:
        """Feed the virtual keyboard and press what was tapped.

        Returns:
            Whether the keyboard has the hands: they then control nothing else.
        """
        keyboard, stereo = self._keyboard, self._stereo_pipeline
        if keyboard is None:
            return False
        if keyboard.active:
            executor = self._action_executor
            if not self._config.action.enabled or not executor.is_enabled:
                keyboard.stop()  # the kill switch ends typing as well
            else:
                for combo in keyboard.update(hands, stereo.calibration, stereo.lock_reason, timestamp):
                    if not executor.type_key(combo):
                        logger.warning(f"Virtual keyboard: {combo!r} could not be sent")
                        keyboard.not_sent(combo)
        active = keyboard.active
        stereo.hold_calibration(active and keyboard.plane is not None)
        self._hand_pipeline.report_all = active
        if self._server and self._server.is_running and (active or self._keyboard_was_active):
            self._server.broadcast({"type": "keyboard", **keyboard.status()})
        self._keyboard_was_active = active
        return active

    def _pose_processing_loop(self) -> None:
        """Process frames for body pose detection, at its own capped rate."""
        logger.info("Pose processing thread started")
        last_timestamp = 0.0
        pose_fps = self._config.performance.pose_fps
        min_interval = 1.0 / pose_fps if pose_fps > 0 else 0.0

        while self._running:
            if not self._camera or not self._camera.is_running():
                time.sleep(0.1)
                continue

            frame = self._camera.get_fresh_frame(last_timestamp, timeout=1.0)
            if frame is None:
                continue
            last_timestamp = frame.timestamp
            started = time.perf_counter()

            try:
                pose = self._pose_pipeline.process(frame.frame)
            except Exception as e:
                logger.warning(f"Pose detection failed: {e}")
                time.sleep(1.0)
                continue
            self._metrics.record_rate("pose")

            # A pose that was just held long enough runs its command once
            if pose is not None and pose.started is not None:
                if self._action_executor and self._config.action.enabled:
                    self._action_executor.trigger(pose.started)

            if self._server and self._server.is_running:
                self._server.broadcast_pose(pose)

            # Leave the CPU to hand tracking between passes
            spare = min_interval - (time.perf_counter() - started)
            if spare > 0:
                time.sleep(spare)

    def _face_processing_loop(self) -> None:
        """Process frames for face detection."""
        logger.info("Face processing thread started")
        last_timestamp = 0.0
        face_fps = self._config.performance.face_fps
        min_interval = 1.0 / face_fps if face_fps > 0 else 0.0

        while self._running:
            if not self._camera or not self._camera.is_running():
                time.sleep(0.1)
                continue

            # Newest frame only; frames are shared with the hand thread
            frame = self._camera.get_fresh_frame(last_timestamp, timeout=1.0)
            if frame is None:
                continue
            last_timestamp = frame.timestamp
            started = time.perf_counter()

            # Process frame
            faces = self._face_pipeline.process(frame.frame)
            self._metrics.record_rate("face")
            latency = getattr(self._face_pipeline, "last_latency_ms", 0.0)
            if latency:  # measured in the child process
                self._metrics.record_pipeline_latency("face_recognition", latency)

            # Broadcast to server
            if self._server and self._server.is_running:
                self._server.broadcast_faces(faces)

            # Leave the CPU to hand tracking between face passes
            spare = min_interval - (time.perf_counter() - started)
            if spare > 0:
                time.sleep(spare)

    def _idle_tick(self) -> None:
        """No frame arrived (camera stalled or gone): let the executor run its loss handling.

        A pinch whose hand is not seen for 0.3 s releases the mouse button; that timeout is only
        checked in execute(), so without frames a held button would stay down indefinitely.
        """
        if self._action_executor and self._config.action.enabled:
            try:
                self._action_executor.execute([])
            except Exception as e:
                logger.warning(f"Idle tick failed: {e}")

    def _hand_processing_loop(self) -> None:
        """Process frames for hand gesture detection."""
        logger.info("Hand processing thread started")
        last_timestamp = 0.0

        while self._running:
            if not self._camera or not self._camera.is_running():
                self._idle_tick()
                time.sleep(0.1)
                continue

            # Always the newest frame: never work through a backlog
            frame = self._camera.get_fresh_frame(last_timestamp, timeout=1.0)
            if frame is None:
                self._idle_tick()
                continue
            last_timestamp = frame.timestamp

            # Process frame
            frame_clock = time.monotonic()
            # Detectors get a brightened copy in the dark; recordings keep the raw frame
            hands = self._hand_pipeline.process(self._lowlight.process(frame.frame))

            # With a second camera: where each hand is in space
            depth = None
            if self._stereo_pipeline is not None:
                try:
                    height, width = frame.frame.shape[:2]
                    self._stereo_pipeline.locate(hands, frame.timestamp, width / height)
                    depth = self._stereo_pipeline.status()
                except Exception as e:
                    logger.warning(f"Locating the hands in space failed: {e}")

            if self._recorder:
                first = hands[0] if hands else None
                tip = first.landmarks[8][:2] if first and first.landmarks else None
                self._recorder.write_frame(
                    frame.frame, frame_clock, first.gesture.value if first else "", tip
                )

            # While the virtual keyboard is open, the hands type and do nothing else
            typing = False
            try:
                typing = self._run_keyboard(hands, frame.timestamp)
            except Exception as e:
                logger.warning(f"Virtual keyboard failed, closing it: {e}")
                self._keyboard.stop()

            # Execute actions
            if self._action_executor and self._config.action.enabled:
                actions = self._action_executor.execute([] if typing else hands)
                if actions:
                    logger.debug(f"Executed {len(actions)} actions")

            # Capture -> reaction, the number that matters for "feels instant"
            self._metrics.record_rate("hand")
            self._metrics.record_pipeline_latency(
                "hand_end_to_end", (time.time() - frame.timestamp) * 1000
            )

            # Broadcast to server
            if self._server and self._server.is_running:
                self._server.broadcast_gestures(hands, depth)

    def stop(self) -> None:
        """Stop all components."""
        logger.info("Stopping Cammy...")

        self._running = False

        # Stop threads
        for thread in self._threads:
            thread.join(timeout=2.0)

        # Stop components
        if self._action_executor:
            # No shell command or webhook may still fire after "stopped"
            self._action_executor.shutdown()

        if self._camera:
            self._camera.stop()

        if self._server:
            self._server.stop()

        if self._feedback:
            self._feedback.close()
        if self._face_pipeline:
            self._face_pipeline.close()

        if self._hand_pipeline:
            self._hand_pipeline.close()
        if self._pose_pipeline:
            self._pose_pipeline.close()
        if self._second_camera:
            self._second_camera.stop()
        if self._stereo_pipeline:
            self._stereo_pipeline.close()

        if self._recorder:
            self._recorder.close()

        logger.info("Cammy stopped")

    def is_running(self) -> bool:
        """Check if application is running."""
        return self._running

    @property
    def metrics(self) -> SystemMetrics:
        """Get system metrics."""
        return self._metrics


def main():
    """Main entry point."""
    # Load configuration
    config_manager = get_config_manager()
    config = config_manager.load()

    # Create application
    app = CammyApp(config)

    # Setup signal handlers
    def signal_handler(sig, frame):
        logger.info("Received shutdown signal")
        app.stop()
        sys.exit(0)

    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

    try:
        app.start()
    except Exception as e:
        logger.error(f"Failed to start: {e}")
        app.stop()
        sys.exit(1)

    # Keep running
    while app.is_running():
        time.sleep(1)


if __name__ == "__main__":
    main()
