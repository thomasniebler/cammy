"""Cammy - Real-time face and gesture recognition system."""

__version__ = "0.1.0"

# Public names are resolved on first use (PEP 562): importing any submodule, such as the
# lightweight cammy.ctl control CLI, must not load OpenCV, MediaPipe, TensorFlow and the server.
_EXPORTS = {
    "CameraCapture": ".camera_capture",
    "create_camera_capture": ".camera_capture",
    "FacePipeline": ".face_pipeline",
    "create_face_pipeline": ".face_pipeline",
    "HandPipeline": ".hand_pipeline",
    "create_hand_pipeline": ".hand_pipeline",
    "ActionExecutor": ".action_executor",
    "create_action_executor": ".action_executor",
    "CammyServer": ".server",
    "create_server": ".server",
    "CammyConfig": ".common",
    "ConfigManager": ".common",
    "get_config_manager": ".common",
    "SystemMetrics": ".common",
    "ThreadSafeQueue": ".common",
    "PipelineQueue": ".common",
    "DetectedFace": ".common",
    "DetectedHand": ".common",
    "Action": ".common",
    "GestureType": ".common",
    "ActionType": ".common",
}


def __getattr__(name):
    module = _EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module 'cammy' has no attribute {name!r}")
    import importlib

    value = getattr(importlib.import_module(module, __name__), name)
    globals()[name] = value  # resolved once
    return value


def __dir__():
    return sorted(list(globals()) + list(_EXPORTS))


__all__ = [
    # Version
    "__version__",
    # Camera
    "CameraCapture",
    "create_camera_capture",
    # Face
    "FacePipeline",
    "create_face_pipeline",
    # Hand
    "HandPipeline",
    "create_hand_pipeline",
    # Action
    "ActionExecutor",
    "create_action_executor",
    # Server
    "CammyServer",
    "create_server",
    # Common
    "CammyConfig",
    "ConfigManager",
    "get_config_manager",
    "SystemMetrics",
    "ThreadSafeQueue",
    "PipelineQueue",
    "DetectedFace",
    "DetectedHand",
    "Action",
    "GestureType",
    "ActionType",
]
