"""
hand_tracker.py
===============
Camera stream, MediaPipe hand detection, and optical-flow tracking utilities.

Contains:
  - MediaPipe API auto-detection (legacy solutions vs Tasks API 0.10+)
  - HandDetectorBase / LegacyDetector / TasksDetector — unified detection adapters
  - FlowLandmark — lightweight landmark container for optical-flow frames
  - CameraStream — threaded camera capture
  - Helpers: open_camera, rate_limit, validate_camera_access, ensure_model

The detector adapter pattern allows the camera loop to use a single code path
regardless of which MediaPipe API version is installed.
"""

from __future__ import annotations

import logging
import os
import sys
import threading
import time
import urllib.request
from typing import List, Optional

import cv2
import numpy as np

log = logging.getLogger("gesture_engine")


# ===========================================================================
# ── MediaPipe API Detection ───────────────────────────────────────────────
# ===========================================================================

try:
    import mediapipe as mp

    if hasattr(mp, "solutions") and hasattr(mp.solutions, "hands"):
        _USE_TASKS_API = False
        _hands_mod = mp.solutions.hands
        API_LABEL = "legacy solutions API"
    else:
        raise AttributeError("solutions namespace missing")

except AttributeError:
    try:
        import mediapipe as mp
        _USE_TASKS_API = True
        API_LABEL = "Tasks API (0.10+)"
    except ImportError as exc:
        raise SystemExit(
            f"mediapipe import failed: {exc}\n"
            "Install with:  pip install mediapipe"
        ) from exc

except ModuleNotFoundError as exc:
    raise SystemExit(
        f"mediapipe is not installed: {exc}\n"
        "Install with:  pip install mediapipe"
    ) from exc


# ===========================================================================
# ── Tasks API model ───────────────────────────────────────────────────────
# ===========================================================================

_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)
_MODEL_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "hand_landmarker.task"
)


def ensure_model() -> None:
    """Download the hand landmarker model if not present."""
    if os.path.exists(_MODEL_PATH):
        return
    log.info("Downloading hand_landmarker.task (~6 MB) …")
    try:
        urllib.request.urlretrieve(_MODEL_URL, _MODEL_PATH)
        log.info("Model saved to: %s", _MODEL_PATH)
    except Exception as exc:
        raise SystemExit(
            f"Model download failed: {exc}\n"
            f"Download manually from:\n  {_MODEL_URL}\n"
            f"and place it next to gesture_engine.py as 'hand_landmarker.task'."
        ) from exc


# ===========================================================================
# ── Optical Flow Config ───────────────────────────────────────────────────
# ===========================================================================

LK_PARAMS = dict(
    winSize=(21, 21),  # Expanded window to catch fast swipes
    maxLevel=2,
    criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03)
)


# ===========================================================================
# ── FlowLandmark ──────────────────────────────────────────────────────────
# ===========================================================================

class FlowLandmark:
    """Lightweight landmark container for optical-flow interpolated frames."""
    __slots__ = ['x', 'y']
    def __init__(self, x: float, y: float):
        self.x = x
        self.y = y


# ===========================================================================
# ── Hand Detector Adapters ────────────────────────────────────────────────
# ===========================================================================

class HandDetectorBase:
    """
    Abstract hand detection backend.

    Subclasses wrap either the legacy mp.solutions.hands API or the
    Tasks API (mediapipe ≥ 0.10) behind a unified .detect() interface.
    """

    def detect(self, rgb_frame, timestamp_ms: Optional[int] = None):
        """
        Run hand detection on an RGB frame.

        Returns
        -------
        list[list[landmark]]  — one inner list per detected hand, each
                                containing objects with .x / .y attributes.
        None                  — if no hands were detected.
        """
        raise NotImplementedError

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def close(self) -> None:
        pass


class LegacyDetector(HandDetectorBase):
    """MediaPipe solutions API (< 0.10) hand detector."""

    def __init__(
        self,
        model_complexity: int,
        detect_conf: float,
        track_conf: float,
        max_hands: int = 4,
    ):
        self._hands = _hands_mod.Hands(
            static_image_mode=False,
            max_num_hands=max_hands,
            model_complexity=model_complexity,
            min_detection_confidence=detect_conf,
            min_tracking_confidence=track_conf,
        )

    def detect(self, rgb_frame, timestamp_ms: Optional[int] = None):
        results = self._hands.process(rgb_frame)
        if results.multi_hand_landmarks:
            return [list(hlms.landmark) for hlms in results.multi_hand_landmarks]
        return None

    def close(self) -> None:
        self._hands.close()


class TasksDetector(HandDetectorBase):
    """MediaPipe Tasks API (≥ 0.10) hand detector."""

    def __init__(
        self,
        model_path: str,
        detect_conf: float,
        presence_conf: float,
        track_conf: float,
        max_hands: int = 4,
    ):
        from mediapipe.tasks import python as _mp_python
        from mediapipe.tasks.python import vision as _mp_vision

        ensure_model()

        base_opts = _mp_python.BaseOptions(
            model_asset_path=model_path,
            num_threads=2,
        )
        options = _mp_vision.HandLandmarkerOptions(
            base_options=base_opts,
            running_mode=_mp_vision.RunningMode.VIDEO,
            num_hands=max_hands,
            min_hand_detection_confidence=detect_conf,
            min_hand_presence_confidence=presence_conf,
            min_tracking_confidence=track_conf,
        )
        self._landmarker = _mp_vision.HandLandmarker.create_from_options(options)

    def detect(self, rgb_frame, timestamp_ms: Optional[int] = None):
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        ts_ms = timestamp_ms if timestamp_ms is not None else int(time.perf_counter() * 1000)
        result = self._landmarker.detect_for_video(mp_image, ts_ms)
        if result.hand_landmarks:
            return list(result.hand_landmarks)
        return None

    def close(self) -> None:
        self._landmarker.close()


def create_detector(
    model_path: str,
    model_complexity: int,
    detect_conf: float,
    track_conf: float,
    presence_conf: float,
    max_hands: int = 4,
) -> HandDetectorBase:
    """
    Factory: create the correct detector based on the installed MediaPipe API.
    """
    if _USE_TASKS_API:
        return TasksDetector(model_path, detect_conf, presence_conf, track_conf, max_hands)
    else:
        return LegacyDetector(model_complexity, detect_conf, track_conf, max_hands)


# ===========================================================================
# ── Camera Stream ─────────────────────────────────────────────────────────
# ===========================================================================

class CameraStream:
    """Background thread for grabbing frames from the camera."""

    def __init__(
        self,
        camera_index: int,
        width: int,
        height: int,
        fps: int,
        stop_event: threading.Event,
    ) -> None:
        self.camera_index = camera_index
        self.width = width
        self.height = height
        self.fps = fps
        self.stop_event = stop_event
        self.cap = None
        self.frame = None
        self.ret = False
        self.stopped = False
        self.lock = threading.Lock()

    def start(self) -> bool:
        log.info("Opening webcam (index=%d) …", self.camera_index)
        backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_V4L2
        self.cap = cv2.VideoCapture(self.camera_index, backend)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH,  self.width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self.cap.set(cv2.CAP_PROP_FPS,          self.fps)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE,   1)
        # Request MJPEG from the camera driver — delivers compressed frames over
        # USB, cutting bandwidth ~10× vs raw YUYV and reducing decode CPU on the Pi.
        # Falls back silently to YUYV if the camera doesn't support MJPEG.
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))

        if not self.cap.isOpened():
            log.error("Cannot open webcam index=%d.", self.camera_index)
            self.stop_event.set()
            return False

        log.info(
            "Webcam ready: %dx%d @ %.0f fps",
            self.cap.get(cv2.CAP_PROP_FRAME_WIDTH),
            self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT),
            self.cap.get(cv2.CAP_PROP_FPS),
        )

        self.ret, frame = self.cap.read()
        if self.ret:
            self.frame = frame.copy()
        threading.Thread(target=self.update, daemon=True).start()
        return True

    def update(self) -> None:
        while not self.stopped and not self.stop_event.is_set():
            if self.cap is not None:
                ret, frame = self.cap.read()
                with self.lock:
                    self.ret = ret
                    if ret:
                        self.frame = frame.copy()
                if not ret:
                    time.sleep(0.01)
                else:
                    time.sleep(0.001)

    def read(self):
        with self.lock:
            if not self.ret or getattr(self, 'frame', None) is None:
                return False, None
            return self.ret, self.frame.copy()

    def release(self) -> None:
        self.stopped = True
        if self.cap is not None:
            self.cap.release()


# ===========================================================================
# ── Camera Helpers ────────────────────────────────────────────────────────
# ===========================================================================

def open_camera(
    camera_index: int,
    width: int,
    height: int,
    fps: int,
    stop_event: threading.Event,
) -> Optional[CameraStream]:
    """Open a camera stream. Returns None if the camera cannot be opened."""
    stream = CameraStream(camera_index, width, height, fps, stop_event)
    if stream.start():
        return stream
    return None


def rate_limit(frame_interval: float, last_ts: float) -> None:
    """Sleep until the next frame deadline. Pure sleep — no spin-wait."""
    remaining = frame_interval - (time.perf_counter() - last_ts)
    if remaining > 0.001:          # only sleep if there's meaningful time left
        time.sleep(remaining)


def validate_camera_access(camera_index: int) -> bool:
    """
    Test camera access at startup.
    Provides helpful error messages for permission issues.
    """
    log.info(f"Checking camera access ({camera_index})...")
    try:
        cap = cv2.VideoCapture(camera_index)
        if not cap.isOpened():
            log.error(
                "❌ Camera not accessible. On Linux, run:\n"
                "   sudo usermod -aG video $USER\n"
                "   # Then log out and back in for changes to take effect"
            )
            return False
        ret, frame = cap.read()
        cap.release()
        if not ret:
            log.error("❌ Camera found but cannot read frames. Check drivers/permissions.")
            return False
        log.info(f"✓ Camera accessible ({frame.shape})")
        return True
    except Exception as e:
        log.error(f"❌ Camera check failed: {e}")
        return False
