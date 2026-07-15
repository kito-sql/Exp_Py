"""
gesture_engine.py
=================
Background gesture-detection engine for a Raspberry Pi kiosk.

- Captures frames from the default webcam using OpenCV.
- Uses MediaPipe Hands to track a single hand (supports tilted / downward palms).
- Applies One Euro Filter smoothing to eliminate jitter.
- Detects CLICK (dwell-to-click) and SWIPE_LEFT/SWIPE_RIGHT gestures.
- Broadcasts real-time JSON (cursor + all 21 landmarks) over WebSocket (localhost:8765).
  The overlay.py process reads this to render the hand skeleton over the kiosk UI.

No GUI / cv2.imshow — fully headless.

Dependencies:
    pip install opencv-python mediapipe websockets

Usage:
    python main.py        # recommended entry point
    python gesture_engine.py   # also works (calls main() directly)
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import platform
import subprocess
import threading
import time
import sys
from collections import deque
from typing import List, Optional

import cv2
cv2.setNumThreads(2)
import numpy as np
import websockets

import depth_metrics
from one_euro_filter import SimpleEMA, OneEuroFilter
from zone_manager import ZoneManager
from hand_tracker import (
    FlowLandmark, CameraStream, create_detector,
    open_camera, rate_limit, validate_camera_access,
    LK_PARAMS, API_LABEL, _MODEL_PATH,
)

# ===========================================================================
# ── Logging ───────────────────────────────────────────────────────────────
# ===========================================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("gesture_engine")
log.info("MediaPipe: %s", API_LABEL)

# ===========================================================================
# ── pynput — OS mouse control (optional) ─────────────────────────────────
# ===========================================================================

class AsyncMouse:
    def __init__(self):
        self.x = -1
        self.y = -1
        self._lock = threading.Lock()
        self._new_data = threading.Event()
        self._proc = None
        try:
            if platform.system() != "Windows":
                self._proc = subprocess.Popen(["xdotool", "-"], stdin=subprocess.PIPE, text=True)
                threading.Thread(target=self._loop, daemon=True).start()
        except Exception as e:
            log.warning(f"Failed to start xdotool subprocess: {e}")

    def set_position(self, x: int, y: int) -> None:
        if self._proc is None:
            return
        with self._lock:
            self.x, self.y = x, y
        self._new_data.set()

    def _loop(self) -> None:
        while True:
            self._new_data.wait()
            self._new_data.clear()
            with self._lock:
                x, y = self.x, self.y
            try:
                if self._proc and self._proc.stdin:
                    self._proc.stdin.write(f"mousemove {x} {y}\n")
                    self._proc.stdin.flush()
            except Exception:
                pass

async_mouse = AsyncMouse()

# ===========================================================================
# ── CONFIGURATION ─────────────────────────────────────────────────────────
# ===========================================================================

# ── Camera Hardware ─────────────────────────────────────────────────────────
CAMERA_INDEX:  int = 0
CAMERA_WIDTH:  int = 640
CAMERA_HEIGHT: int = 480
TARGET_FPS:    int = 60
CAMERA_ROTATION: int = 0

# ── Cursor Smoothing — One Euro Filter ────────────────────────────────────────
# Adaptive low-pass filter: still positions get heavy smoothing, fast
# movements pass through with minimal lag.
# Ref: Casiez et al., "1€ Filter", CHI 2012.
#
# Tuned for Index Finger Tip (LM8).
#
#   OEF_MIN_CUTOFF  — Hz. Lower → smoother at rest, less micro-jitter.
#   OEF_BETA        — speed coeff. Higher → snappier tracking on fast moves.
#
# Fix 5: Reduced OEF_BETA from 5.0 → 3.5 to reduce jitter at rest
OEF_MIN_CUTOFF: float = 0.4   # lower = highly stable at rest (great for dwell aiming)
OEF_BETA:       float = 3.5   # balanced: responsive to fast moves, stable at rest
OEF_D_CUTOFF:   float = 1.0   # Hz — derivative filter (rarely needs changing)

# ── Pointing Mode Stabilization ───────────────────────────────────────────
# When the index finger is extended and other fingers are curled, the cursor
# tip (LM 8) is the noisiest landmark due to angular amplification from the
# palm→finger chain. Two mechanisms combine to fix this:
#
# 1. GEOMETRIC ANCHOR BLEND: cursor reads from a weighted point between the
#    fingertip (LM 8) and the index MCP knuckle (LM 5). This is a small
#    bias correction — NOT the primary stabilizer. It targets specifically
#    joint-angle jitter, where LM 8 moves relative to LM 5. Whole-hand
#    translation (both points move together) passes through at full gain.
#    NOTE: this intentionally reduces fingertip aiming precision by ~12%
#    in exchange for eliminating ~80% of rest-state jitter.
#    alpha=1.0 → pure tip (no change), alpha=0.0 → pure knuckle.
#
# 2. OEF RETUNE: the primary stabilization. Pointing-specific min_cutoff
#    and beta are used instead of the default values, applied with a slow
#    EMA gate to prevent the filter params themselves from oscillating.
#
POINTING_ANCHOR_ALPHA: float   = 0.88   # small geometric bias: tip-weighted, not knuckle-heavy
POINTING_OEF_MIN_CUTOFF: float = 0.35   # lower rest cutoff → more aggressive jitter suppression
POINTING_OEF_BETA: float       = 4.5    # speed coeff for pointing mode

# ── Pointing-Mode Hysteresis ──────────────────────────────────────────────
# Fix 8: Reduced hysteresis for snappier mode transitions
POINTING_ENTER_FRAMES: int = 3    # was 5 — faster enter
POINTING_EXIT_FRAMES:  int = 5    # was 8 — faster exit
POINTING_BLEND_FRAMES: int = 10   # smooth transition

# ── Overlay landmark smoothing ────────────────────────────────────────────
# Fix 9: Slightly more filtered (was 0.15) — less micro-jitter
LM_EMA_ALPHA: float = 0.12

# ── Dwell-to-Click Detection ──────────────────────────────────────────────
DWELL_DURATION_S: float  = 1.2    # seconds of stillness required
DWELL_RADIUS_PX: int     = 30     # max pixel drift before resetting the timer
DWELL_COOLDOWN_S: float  = 1.5    # seconds to wait after a click before accepting another

# ── Swipe Detection ────────────────────────────────────────────────────────
SWIPE_HISTORY_LEN: int          = 10
SWIPE_VELOCITY_THRESHOLD: float = 0.018
SWIPE_COOLDOWN_FRAMES: int      = 20
MISS_TOLERANCE_FRAMES: int      = 10     # ~330ms at 30fps grace period for continuity

# ── Hand Detection Sensitivity ────────────────────────────────────────────
DETECT_CONFIDENCE: float   = 0.50
TRACK_CONFIDENCE: float    = 0.40   # lower to hold lock longer, prevent expensive redetects
PRESENCE_CONFIDENCE: float = 0.40   # Tasks API equivalent of TRACK_CONFIDENCE

# ── Landmark Confidence Filtering (Fix 4) ─────────────────────────────────
LANDMARK_CONFIDENCE_THRESHOLD: float = 0.5

# ── WebSocket ──────────────────────────────────────────────────────────────
WS_HOST: str = "localhost"
WS_PORT: int = 8765

# ── Pseudo-3D Physical Mapping ─────────────────────────────────────────────
REFERENCE_SIZE: float = 0.15   # baseline palm metric at comfortable distance
Z_MIN: float          = 0.4    # nearest zoom bound
Z_MAX: float          = 2.5    # furthest zoom bound
# Fix 9: More responsive depth metric (was 0.05)
SIZE_EMA_ALPHA: float = 0.08

# ── Model complexity (legacy solutions API only) ───────────────────────────
MODEL_COMPLEXITY: int = 1   # full model for better closed-fist detection

# ── Motion-Adaptive Frame Skipping ─────────────────────────────────────────
MOTION_THRESHOLD: float   = 3.5
ACTIVE_SKIP_TARGET: int   = 4
DWELL_SKIP_TARGET: int    = 8

# ── Optical Flow Drift Prevention (Fix 3) ─────────────────────────────────
# Force MediaPipe re-detect every N frames to prevent drift accumulation
FLOW_MAX_AGE_FRAMES: int  = 60   # ~2 seconds at 30fps

# ── Tier 1: Presence Gate & Idle Mode ──────────────────────────────────────
IDLE_FPS: int = 8
GATE_RESOLUTION = (160, 120)
GATE_DIFF_THRESH: int = 25
GATE_PIXEL_THRESH: int = 500
IDLE_TIMEOUT_S: float = 1.0
SAFETY_NET_INTERVAL: float = 2.0

# ── System Mouse Control ──────────────────────────────────────────────────
ENABLE_SYSTEM_MOUSE: bool = True

# ===========================================================================
# ── Display Manager Instance ──────────────────────────────────────────────
# ===========================================================================

display_manager = ZoneManager(CAMERA_WIDTH, CAMERA_HEIGHT)


# ===========================================================================
# ── Shared State ──────────────────────────────────────────────────────────
# ===========================================================================

class GestureState:
    """Thread-safe gesture state container."""
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._hand_detected = False
        self._gesture = "NONE"
        self._cursor_state = "MOVE"
        self._landmarks = []
        self._dwell_progress = 0.0
        self._cursor_x = 0
        self._cursor_y = 0
        self._hand_size = 1.0
        self._depth_z = 1.0
        self._is_pointing = False

    @property
    def hand_detected(self) -> bool:
        with self._lock: return self._hand_detected

    @hand_detected.setter
    def hand_detected(self, value: bool) -> None:
        with self._lock: self._hand_detected = value

    @property
    def gesture(self) -> str:
        with self._lock: return self._gesture

    @gesture.setter
    def gesture(self, value: str) -> None:
        with self._lock: self._gesture = value

    @property
    def state(self) -> str:
        with self._lock: return self._cursor_state

    @state.setter
    def state(self, value: str) -> None:
        with self._lock: self._cursor_state = value

    @property
    def x(self) -> int:
        with self._lock: return self._cursor_x

    @x.setter
    def x(self, value: int) -> None:
        with self._lock: self._cursor_x = value

    @property
    def y(self) -> int:
        with self._lock: return self._cursor_y

    @y.setter
    def y(self, value: int) -> None:
        with self._lock: self._cursor_y = value

    @property
    def dwell_progress(self) -> float:
        with self._lock: return self._dwell_progress

    @dwell_progress.setter
    def dwell_progress(self, value: float) -> None:
        with self._lock: self._dwell_progress = value

    @property
    def landmarks(self) -> List[List[float]]:
        with self._lock: return list(self._landmarks)

    @landmarks.setter
    def landmarks(self, value: List[List[float]]) -> None:
        with self._lock: self._landmarks = value

    def snapshot(self) -> dict:
        """Get all state in single atomic operation."""
        with self._lock:
            return {
                'hand_detected': self._hand_detected,
                'gesture': self._gesture,
                'state': self._cursor_state,
                'landmarks': list(self._landmarks),
                'dwell_progress': self._dwell_progress,
                'x': self._cursor_x,
                'y': self._cursor_y,
                'hand_size': self._hand_size,
                'depth_z': self._depth_z,
                'is_pointing': self._is_pointing,
            }

    def update(
        self,
        x: int,
        y: int,
        state: str,
        gesture: str,
        hand_detected: bool = False,
        dwell_progress: float = 0.0,
        landmarks: Optional[List[List[float]]] = None,
        hand_size: float = 1.0,
        depth_z: float = 1.0,
        is_pointing: bool = False,
    ) -> None:
        with self._lock:
            self._cursor_x = x
            self._cursor_y = y
            self._cursor_state = state
            self._gesture = gesture
            self._hand_detected = hand_detected
            self._dwell_progress = dwell_progress
            self._landmarks = landmarks if landmarks is not None else []
            self._hand_size = hand_size
            self._depth_z = depth_z
            self._is_pointing = is_pointing

    def to_json(self) -> str:
        d = self.snapshot()
        d['dwell_progress'] = round(d['dwell_progress'], 3)
        with self._lock:
            # Broadcast the complete camera→screen mapping contract so that
            # overlay.py (and any future renderer) never needs to recompute
            # geometry itself.
            dm_snap = display_manager.get_snapshot()
            d['active_x_min']  = dm_snap['active_x_min']
            d['active_x_max']  = dm_snap['active_x_max']
            d['active_y_min']  = dm_snap['active_y_min']
            d['active_y_max']  = dm_snap['active_y_max']
            d['screen_width']  = dm_snap['target_width']
            d['screen_height'] = dm_snap['target_height']
            d['scale_x']       = dm_snap['scale_x']
            d['scale_y']       = dm_snap['scale_y']
            d['depth_z']       = self._depth_z
            d['camera_width']  = CAMERA_WIDTH
            d['camera_height'] = CAMERA_HEIGHT
            d['cam_aspect']    = round(CAMERA_WIDTH / CAMERA_HEIGHT, 4) if CAMERA_HEIGHT else 1.333
            d['rotation']      = 0  # Force 0 so overlay.py doesn't swap camera aspect ratio
            d['is_pointing'] = self._is_pointing
            # Legacy keys — kept so overlay.py has a safe fallback before the
            # first scale_x/scale_y arrives (uses window size as approximation).
            d['display_w'] = display_manager.target_width
            d['display_h'] = display_manager.target_height
            return json.dumps(d, separators=(",", ":"))


# ===========================================================================
# ── Gesture Processor ─────────────────────────────────────────────────────
# ===========================================================================

class GestureProcessor:
    """Stateful per-frame gesture interpreter."""

    def __init__(self, state: GestureState) -> None:
        self._state = state
        self._last_ts = 0.0

        # Adaptive cursor smoothing
        self._filter_x = OneEuroFilter(TARGET_FPS)
        self._filter_y = OneEuroFilter(TARGET_FPS)

        self._prev_screen_x: Optional[int] = None
        self._prev_screen_y: Optional[int] = None

        self._lm_filters = None  # populated on first frame

        # ── Pre-allocated numpy buffers ────────────────────────────────
        # Avoids ~120 heap allocations/second from np.array() and np.zeros_like()
        # in the per-frame hot path.
        self._raw_lm_buf      = np.zeros((21, 2), dtype=np.float32)
        self._filtered_lm_buf = np.zeros((21, 2), dtype=np.float32)

        # Depth size metric filter
        self._size_filter = depth_metrics.EMAFilter(alpha=SIZE_EMA_ALPHA)

        # Dwell-to-click state
        self._dwell_origin_x: Optional[int] = None
        self._dwell_origin_y: Optional[int] = None
        self._dwell_start_ts: float         = 0.0
        self._dwell_cooldown_until: float   = 0.0

        # Swipe detection
        self._x_history: deque[float] = deque(maxlen=SWIPE_HISTORY_LEN)
        self._swipe_cooldown: int     = 0

        self._mouse = async_mouse
        self._prev_cursor_state: str = "MOVE"

        # Auto-Calibration for REFERENCE_SIZE
        self._ref_size: float = REFERENCE_SIZE
        self._calibrating: bool = True
        self._calibration_start_ts: float = 0.0
        self._calibration_samples: List[float] = []

        # Dedicated depth_z smoother
        self._depth_z_ema = SimpleEMA(alpha=0.08)  # very smooth skeleton scaling

        # ── Pointing-Mode State Machine ───────────────────────────────────
        self.is_pointing: bool = False
        self._point_enter_ctr: int = 0
        self._point_exit_ctr:  int = 0
        self._point_blend: float = 0.0

        # Separate slow EMA for OEF parameter tuning only.
        self._oef_depth_ema = SimpleEMA(alpha=0.03)

        # Cached OEF blend state
        self._last_oef_depth_z: float   = -1.0
        self._last_point_blend: float   = -1.0
        self._cached_lm_min_cutoff: float = OEF_MIN_CUTOFF
        self._cached_lm_beta: float       = OEF_BETA

    @staticmethod
    def _is_pointing_raw(raw_lm_np: np.ndarray) -> bool:
        """
        Rotation-invariant pointing detection using joint-distance ratios.

        Y-only comparisons (tip.y < pip.y) break when the hand is tilted
        sideways or downward relative to the camera. Instead, we compare the
        distance each fingertip is from the wrist vs. its MCP knuckle's distance
        from the wrist — a ratio that is stable under any in-plane rotation.

        A finger is EXTENDED when its tip is farther from the wrist than its
        MCP knuckle (ratio > 1.0 with a tolerance margin).
        A finger is CURLED  when its tip is closer to the wrist than its MCP.
        """
        wrist = raw_lm_np[0]

        def tip_mcp_ratio(tip_idx: int, mcp_idx: int) -> float:
            d_tip = float(np.linalg.norm(raw_lm_np[tip_idx] - wrist))
            d_mcp = float(np.linalg.norm(raw_lm_np[mcp_idx] - wrist))
            return d_tip / max(d_mcp, 1e-6)

        # Index extended: tip farther from wrist than MCP (ratio > 1.15 headroom)
        index_ext   = tip_mcp_ratio(8,  5) > 1.15

        # Other fingers curled: tip closer to wrist than MCP (ratio < 0.95)
        middle_curl = tip_mcp_ratio(12, 9)  < 0.95
        ring_curl   = tip_mcp_ratio(16, 13) < 0.95
        pinky_curl  = tip_mcp_ratio(20, 17) < 0.95
        curled_count = sum([middle_curl, ring_curl, pinky_curl])

        # Require index extended AND at least 2 other fingers curled
        return index_ext and curled_count >= 2

    def process(self, lms) -> None:
        """
        lms — iterable of 21 landmark objects with .x / .y (normalised 0-1).
              Works with both NormalizedLandmarkList.landmark (legacy)
              and list[NormalizedLandmark] (Tasks API).
        """
        now = time.perf_counter()

        # ── 1. Extract Landmarks ─────────────────────────────────────────
        # Fill the pre-allocated buffer in-place (avoids ~60 numpy allocs/sec).
        raw_lm_np = self._raw_lm_buf
        for _i, _lm in enumerate(lms):
            raw_lm_np[_i, 0] = _lm.x
            raw_lm_np[_i, 1] = _lm.y

        # ── Pointing-Mode Detection + Hysteresis ─────────────────────────
        is_raw = self._is_pointing_raw(raw_lm_np)
        if is_raw:
            self._point_enter_ctr += 1
            self._point_exit_ctr   = 0
        else:
            self._point_exit_ctr  += 1
            self._point_enter_ctr  = 0

        if not self.is_pointing and self._point_enter_ctr >= POINTING_ENTER_FRAMES:
            self.is_pointing = True
            log.debug("Pointing mode: ENTER")
        elif self.is_pointing and self._point_exit_ctr >= POINTING_EXIT_FRAMES:
            self.is_pointing = False
            log.debug("Pointing mode: EXIT")

        # Advance blend scalar toward target
        blend_target = 1.0 if self.is_pointing else 0.0
        blend_step   = 1.0 / max(1, POINTING_BLEND_FRAMES)
        if self._point_blend < blend_target:
            self._point_blend = min(blend_target, self._point_blend + blend_step)
        elif self._point_blend > blend_target:
            self._point_blend = max(blend_target, self._point_blend - blend_step)

        # ── Cursor Anchor ───────────────────────────────────────────────
        eff_alpha = POINTING_ANCHOR_ALPHA * self._point_blend + 1.0 * (1.0 - self._point_blend)
        raw_x = float(eff_alpha * raw_lm_np[8, 0] + (1.0 - eff_alpha) * raw_lm_np[5, 0])
        raw_y = float(eff_alpha * raw_lm_np[8, 1] + (1.0 - eff_alpha) * raw_lm_np[5, 1])

        def clamp(v: float, lo: float = 0.0, hi: float = 1.0) -> float:
            return max(lo, min(hi, v))

        s_raw = depth_metrics.get_rigid_palm_metric(raw_lm_np)
        s = max(self._size_filter.filter(s_raw), 0.001)

        if self._calibrating:
            if self._calibration_start_ts == 0.0:
                self._calibration_start_ts = now
                log.info("Starting hand depth calibration...")

            self._calibration_samples.append(s)

            if now - self._calibration_start_ts > 1.5:  # 1.5s calibration window
                self._ref_size = sum(self._calibration_samples) / len(self._calibration_samples)
                self._calibrating = False
                log.info(f"Calibration complete. New REFERENCE_SIZE: {self._ref_size:.4f}")

        # Compute the depth ratio for skeleton scaling in overlay
        raw_depth_z = s / max(0.001, self._ref_size)
        depth_z = max(0.5, min(2.0, self._depth_z_ema.update(raw_depth_z)))

        # ── Depth-adaptive One Euro Filter tuning ─────────────────────
        oef_depth_z  = max(0.5, min(2.0, self._oef_depth_ema.update(raw_depth_z)))
        depth_factor = max(1.0, math.sqrt(oef_depth_z))

        # Blend OEF params between default and pointing-specific
        target_min_cutoff = (POINTING_OEF_MIN_CUTOFF * self._point_blend
                             + OEF_MIN_CUTOFF         * (1.0 - self._point_blend))
        target_beta       = (POINTING_OEF_BETA * self._point_blend
                             + OEF_BETA        * (1.0 - self._point_blend))

        _depth_changed = abs(oef_depth_z - self._last_oef_depth_z) > 0.01
        _blend_changed = abs(self._point_blend - self._last_point_blend) > 0.005
        if _depth_changed or _blend_changed:
            self._filter_x._min_cutoff = target_min_cutoff * depth_factor
            self._filter_y._min_cutoff = target_min_cutoff * depth_factor
            self._filter_x._beta       = target_beta / depth_factor
            self._filter_y._beta       = target_beta / depth_factor
            self._cached_lm_min_cutoff = target_min_cutoff * depth_factor
            self._cached_lm_beta       = target_beta / depth_factor
            self._last_oef_depth_z     = oef_depth_z
            self._last_point_blend     = self._point_blend

        # ── 2. One Euro Filter — adaptive smooth cursor ─────────────────
        dt      = (now - self._last_ts) if self._last_ts > 0 else None
        self._last_ts = now
        smooth_x = self._filter_x.filter(raw_x, dt)
        smooth_y = self._filter_y.filter(raw_y, dt)

        if self._calibrating:
            display_manager.get_depth_adjusted_bounds(s, REFERENCE_SIZE)
            return

        # ── 3. Normalised → screen pixels (mirror X) ─────────────────────
        dm_snap = display_manager.get_depth_adjusted_bounds(s, self._ref_size)
        active_x_min = dm_snap['active_x_min']
        active_x_max = dm_snap['active_x_max']
        active_y_min = dm_snap['active_y_min']
        active_y_max = dm_snap['active_y_max']
        target_width = dm_snap['target_width']
        target_height = dm_snap['target_height']

        mapped_x = clamp((smooth_x - active_x_min) / (active_x_max - active_x_min)) if (active_x_max - active_x_min) != 0 else 0.5
        mapped_y = clamp((smooth_y - active_y_min) / (active_y_max - active_y_min)) if (active_y_max - active_y_min) != 0 else 0.5

        def apply_edge_acceleration(val: float, power: float = 1.0) -> float:
            nx = (val - 0.5) * 2.0
            nx = math.copysign(abs(nx) ** power, nx)
            return (nx / 2.0) + 0.5

        mapped_x = apply_edge_acceleration(mapped_x)
        mapped_y = apply_edge_acceleration(mapped_y)

        screen_x = max(0, min(target_width  - 1, int((1.0 - mapped_x) * target_width)))
        screen_y = max(0, min(target_height - 1, int(mapped_y * target_height)))

        # ── Cursor Dead-Zone (Stabilization) ──────────────────────────
        if self._prev_screen_x is not None and self._prev_screen_y is not None:
            dist = math.hypot(screen_x - self._prev_screen_x, screen_y - self._prev_screen_y)
            DEAD_ZONE_PX = 4.0
            if dist < DEAD_ZONE_PX:
                screen_x = self._prev_screen_x
                screen_y = self._prev_screen_y

        self._prev_screen_x = screen_x
        self._prev_screen_y = screen_y

        # ── 4. Dwell-to-click detection ───────────────────────────────
        in_cooldown = now < self._dwell_cooldown_until

        if in_cooldown:
            dwell_progress = 0.0
            cursor_state   = "MOVE"
            self._dwell_origin_x = screen_x
            self._dwell_origin_y = screen_y
            self._dwell_start_ts = now
        else:
            if self._dwell_origin_x is None:
                self._dwell_origin_x = screen_x
                self._dwell_origin_y = screen_y
                self._dwell_start_ts = now
            else:
                drift = math.hypot(
                    screen_x - self._dwell_origin_x,
                    screen_y - self._dwell_origin_y,
                )
                edge_factor = max(abs(mapped_x - 0.5), abs(mapped_y - 0.5)) * 2.0
                dynamic_radius = DWELL_RADIUS_PX + (DWELL_RADIUS_PX * 1.5 * edge_factor)

                if drift > dynamic_radius:
                    self._dwell_origin_x = screen_x
                    self._dwell_origin_y = screen_y
                    self._dwell_start_ts = now

            elapsed        = now - self._dwell_start_ts
            dwell_progress = min(1.0, elapsed / DWELL_DURATION_S)

            if dwell_progress >= 1.0:
                cursor_state             = "CLICK"
                self._dwell_cooldown_until = now + DWELL_COOLDOWN_S
                self._dwell_origin_x = None
                log.info("Dwell click fired at (%d, %d)", screen_x, screen_y)
            else:
                cursor_state = "MOVE"

        # Swipe history
        self._x_history.append(smooth_x)
        gesture = "NONE"

        if self._swipe_cooldown > 0:
            self._swipe_cooldown -= 1
        elif len(self._x_history) == SWIPE_HISTORY_LEN:
            dx       = self._x_history[-1] - self._x_history[0]
            velocity = dx / SWIPE_HISTORY_LEN
            if abs(velocity) > SWIPE_VELOCITY_THRESHOLD:
                gesture = "SWIPE_RIGHT" if velocity < 0 else "SWIPE_LEFT"
                self._swipe_cooldown = SWIPE_COOLDOWN_FRAMES
                self._dwell_origin_x = None
                log.info("Gesture: %s  (vel=%.4f)", gesture, velocity)

        # ── 6. Per-landmark One Euro Filter for smooth overlay dots ────
        if self._lm_filters is None:
            self._lm_filters = []
            for i in range(21):
                self._lm_filters.append((
                    OneEuroFilter(TARGET_FPS, min_cutoff=OEF_MIN_CUTOFF, beta=OEF_BETA, d_cutoff=1.0),
                    OneEuroFilter(TARGET_FPS, min_cutoff=OEF_MIN_CUTOFF, beta=OEF_BETA, d_cutoff=1.0)
                ))

        if _depth_changed or _blend_changed:
            _lmc = self._cached_lm_min_cutoff
            _lmb = self._cached_lm_beta
            for i in range(21):
                self._lm_filters[i][0]._min_cutoff = _lmc
                self._lm_filters[i][0]._beta       = _lmb
                self._lm_filters[i][1]._min_cutoff = _lmc
                self._lm_filters[i][1]._beta       = _lmb

        filtered_lm_np = self._filtered_lm_buf
        for i in range(21):
            filtered_lm_np[i, 0] = self._lm_filters[i][0].filter(raw_lm_np[i, 0], dt)
            filtered_lm_np[i, 1] = self._lm_filters[i][1].filter(raw_lm_np[i, 1], dt)

        # Fix 7: Clamp all landmarks to [0.0, 1.0] before publishing
        np.clip(filtered_lm_np, 0.0, 1.0, out=filtered_lm_np)

        publish_lm = filtered_lm_np.tolist()

        # ── 7. Publish ────────────────────────────────────────────────
        self._state.update(
            screen_x, screen_y, cursor_state, gesture,
            hand_detected=True,
            dwell_progress=dwell_progress,
            landmarks=publish_lm,
            hand_size=s,
            depth_z=depth_z,
            is_pointing=self.is_pointing,
        )

        # ── 8. OS mouse control (xdotool) ──────────────────────────────
        if self._mouse is not None:
            self._mouse.set_position(screen_x, screen_y)
            if cursor_state == "CLICK" and self._prev_cursor_state != "CLICK":
                def _inject_click():
                    try:
                        if not hasattr(self, "_cached_screenflex_wins"):
                            r = subprocess.run(["xdotool", "search", "--name", "Screenflex"],
                                               capture_output=True, text=True, timeout=3)
                            self._cached_screenflex_wins = [w for w in r.stdout.strip().split() if w.isdigit()]

                        wins = self._cached_screenflex_wins
                        success = False

                        if wins:
                            for wid in wins:
                                res = subprocess.run(["xdotool", "click", "--window", wid, "1"],
                                                     capture_output=True, timeout=3)
                                if res.returncode == 0:
                                    success = True

                            if not success:
                                delattr(self, "_cached_screenflex_wins")
                                log.warning("Cached Screenflex windows invalid, cache cleared.")
                        else:
                            res = subprocess.run(["xdotool", "click", "1"],
                                                 capture_output=True, timeout=3)
                            if res.returncode != 0 and hasattr(self, "_cached_screenflex_wins"):
                                delattr(self, "_cached_screenflex_wins")

                        log.info("OS click injected at (%d, %d)", screen_x, screen_y)
                    except Exception as e:
                        log.warning("Click injection failed: %s", e)
                        if hasattr(self, "_cached_screenflex_wins"):
                            delattr(self, "_cached_screenflex_wins")

                threading.Thread(target=_inject_click, daemon=True).start()

        self._prev_cursor_state = cursor_state

    def reset(self) -> None:
        """Called when no hand is detected — clears transient state."""
        self._filter_x.reset()
        self._filter_y.reset()
        self._last_ts        = 0.0
        self._lm_filters         = None
        self._prev_screen_x      = None
        self._prev_screen_y      = None
        self._dwell_origin_x = None
        self._dwell_origin_y = None
        self._x_history.clear()
        self._swipe_cooldown     = 0
        self._prev_cursor_state  = "MOVE"
        self.is_pointing      = False
        self._point_enter_ctr = 0
        self._point_exit_ctr  = 0
        self._point_blend     = 0.0
        self._state.update(
            self._state.x, self._state.y, "MOVE", "NONE",
            hand_detected=False,
            dwell_progress=0.0,
            landmarks=[],
            hand_size=1.0,
            depth_z=1.0,
            is_pointing=False,
        )


# ===========================================================================
# ── Unified Camera Loop ──────────────────────────────────────────────────
# ===========================================================================
# Fix 7b: Merged _camera_loop_legacy() and _camera_loop_tasks() into a single
# camera_loop() that uses the detector adapter pattern from hand_tracker.py.

def camera_loop(
    shared_state: GestureState, stop_event: threading.Event
) -> None:
    """Unified camera loop — works with both legacy and Tasks API detectors."""
    detector = create_detector(
        model_path=_MODEL_PATH,
        model_complexity=MODEL_COMPLEXITY,
        detect_conf=DETECT_CONFIDENCE,
        track_conf=TRACK_CONFIDENCE,
        presence_conf=PRESENCE_CONFIDENCE,
        max_hands=4,
    )
    processor = GestureProcessor(shared_state)

    with detector:
        cap = None
        reconnect_attempt = 0
        max_reconnect_attempts = 5
        reconnect_delay = 2.0
        frame_interval = 1.0 / TARGET_FPS
        last_ts  = 0.0
        skip_ctr = 0
        flow_age = 0        # Fix 3: track optical flow age for drift prevention
        miss_streak = 0
        prev_gray = None
        prev_pts = None
        geometry_poll_ctr = 0
        read_fail_count = 0

        pipeline_mode = "ACTIVE"
        prev_gate_gray = None
        last_hand_seen_time = time.perf_counter()
        last_mp_time = 0.0

        while not stop_event.is_set():
            try:
                if cap is None:
                    log.info(f"Opening camera {CAMERA_INDEX}...")
                    cap = open_camera(CAMERA_INDEX, CAMERA_WIDTH, CAMERA_HEIGHT, TARGET_FPS, stop_event)
                    if cap is None:
                        raise RuntimeError(f"Camera {CAMERA_INDEX} not available")
                    log.info("Camera opened successfully")
                    reconnect_attempt = 0
                    read_fail_count = 0

                    with shared_state._lock:
                        shared_state._hand_detected = False
                        shared_state._gesture = "NONE"

                current_fps = IDLE_FPS if pipeline_mode == "IDLE" else TARGET_FPS
                frame_interval = 1.0 / current_fps
                rate_limit(frame_interval, last_ts)

                ret, frame = cap.read()
                if not ret or frame is None:
                    read_fail_count += 1
                    if read_fail_count > 10:
                        raise RuntimeError(
                            f"Camera returned {read_fail_count} consecutive "
                            "bad frames — likely disconnected"
                        )
                    continue
                read_fail_count = 0

                # Windows-only dev convenience: cheap poll for geometry updates
                geometry_poll_ctr += 1
                if geometry_poll_ctr >= TARGET_FPS * 2:
                    geometry_poll_ctr = 0
                    display_manager.update()

                now = time.perf_counter()
                last_ts = now

                # Convert frame to grayscale ONCE
                curr_gray_full = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

                # --- Tier 1: Presence Gate ---
                small_gray = cv2.resize(curr_gray_full, GATE_RESOLUTION)
                gate_active = True
                if prev_gate_gray is not None:
                    diff = cv2.absdiff(prev_gate_gray, small_gray)
                    _, thresh = cv2.threshold(diff, GATE_DIFF_THRESH, 255, cv2.THRESH_BINARY)
                    changed_pixels = cv2.countNonZero(thresh)
                    gate_active = (changed_pixels > GATE_PIXEL_THRESH)
                prev_gate_gray = small_gray

                # --- Tier 2: Idle Mode Logic ---
                if pipeline_mode == "IDLE":
                    if not gate_active and (now - last_mp_time) <= SAFETY_NET_INTERVAL:
                        continue
                    skip_ctr = 0

                current_skip_target = DWELL_SKIP_TARGET
                skip_ctr += 1
                flow_age += 1  # Fix 3: increment flow age

                # --- Optical Flow ---
                flow_successful = False
                if prev_gray is not None and prev_pts is not None:
                    # Fix 3: Force re-detect if flow has been running too long
                    if flow_age > FLOW_MAX_AGE_FRAMES:
                        pass  # fall through to MediaPipe re-detection
                    else:
                        curr_pts, status, err = cv2.calcOpticalFlowPyrLK(
                            prev_gray, curr_gray_full, prev_pts, None, **LK_PARAMS
                        )

                        valid_points = status is not None and np.sum(status) >= 10
                        if valid_points and skip_ctr <= DWELL_SKIP_TARGET:
                            status_mask = (status == 1).flatten()
                            deltas = curr_pts[status_mask] - prev_pts[status_mask]

                            if len(deltas) > 0:
                                dx, dy = np.median(deltas, axis=0)[0]

                                # Adaptive motion check
                                motion = math.hypot(dx, dy)
                                if motion > MOTION_THRESHOLD:
                                    current_skip_target = ACTIVE_SKIP_TARGET

                                if skip_ctr < current_skip_target:
                                    rigid_pts = prev_pts + np.array([[[dx, dy]]], dtype=np.float32)

                                    prev_gray = curr_gray_full
                                    prev_pts = rigid_pts

                                    h, w = frame.shape[:2]
                                    flow_lms = [
                                        FlowLandmark(float(pt[0][0]) / w, float(pt[0][1]) / h)
                                        for pt in rigid_pts
                                    ]
                                    processor.process(flow_lms)
                                    miss_streak = 0
                                    flow_successful = True

                if flow_successful:
                    last_hand_seen_time = now
                    continue

                # --- Full MediaPipe Inference ---
                skip_ctr = 0
                flow_age = 0  # Fix 3: reset flow age on MediaPipe re-detection

                frame.flags.writeable = False

                # Downscale and crop for MediaPipe to reduce overhead
                h, w = frame.shape[:2]
                roi_x0, roi_y0, roi_x1, roi_y1 = 0, 0, w, h

                if prev_pts is not None:
                    # Fix 6: Use ALL 21 landmarks for ROI (not just palm 6)
                    all_pts = prev_pts[:, 0, :]
                    min_x, max_x = np.min(all_pts[:, 0]), np.max(all_pts[:, 0])
                    min_y, max_y = np.min(all_pts[:, 1]), np.max(all_pts[:, 1])
                    # Fix 6: Larger margins (was 1.5/60, now 2.0/80)
                    margin_x = max((max_x - min_x) * 2.0, 80.0)
                    margin_y = max((max_y - min_y) * 2.0, 80.0)

                    roi_x0 = max(0, int(min_x - margin_x))
                    roi_y0 = max(0, int(min_y - margin_y))
                    roi_x1 = min(w, int(max_x + margin_x))
                    roi_y1 = min(h, int(max_y + margin_y))

                    if (roi_x1 - roi_x0) < 50 or (roi_y1 - roi_y0) < 50:
                        roi_x0, roi_y0, roi_x1, roi_y1 = 0, 0, w, h

                roi_frame = frame[roi_y0:roi_y1, roi_x0:roi_x1]
                roi_h, roi_w = roi_frame.shape[:2]

                scale = 480.0 / max(roi_h, roi_w)
                if scale < 1.0:
                    small_frame = cv2.resize(roi_frame, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
                    rgb = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)
                else:
                    rgb = cv2.cvtColor(roi_frame, cv2.COLOR_BGR2RGB)

                last_mp_time = now
                frame.flags.writeable = True

                # Unified detection call — works for both legacy and Tasks API
                hands = detector.detect(rgb, int(now * 1000))

                if hands:
                    last_hand_seen_time = now
                    if pipeline_mode == "IDLE":
                        log.info("Hand detected! Waking up to ACTIVE mode (%.0f fps).", TARGET_FPS)
                        pipeline_mode = "ACTIVE"

                    miss_streak = 0
                    best_hand_lm = None
                    best_size = -1

                    # Closest Hand Lock: select hand with largest bounding box
                    for hand_lms in hands:
                        _xy = np.array([[lm.x, lm.y] for lm in hand_lms], dtype=np.float32)
                        _mn = _xy.min(axis=0)
                        _mx = _xy.max(axis=0)
                        size = (_mx[0] - _mn[0]) * (_mx[1] - _mn[1])
                        if size > best_size:
                            best_size = size
                            best_hand_lm = hand_lms

                    if best_hand_lm is None:
                        miss_streak += 1
                        if miss_streak >= MISS_TOLERANCE_FRAMES:
                            processor.reset()
                            prev_pts = None
                            prev_gray = None
                        continue

                    # Fix 4: Landmark confidence filtering (Tasks API only)
                    if hasattr(best_hand_lm[0], 'presence'):
                        confident_count = sum(
                            1 for lm in best_hand_lm
                            if lm.presence >= LANDMARK_CONFIDENCE_THRESHOLD
                        )
                        if confident_count < 15:
                            miss_streak += 1
                            if miss_streak >= MISS_TOLERANCE_FRAMES:
                                processor.reset()
                                prev_pts = None
                                prev_gray = None
                            continue

                    lm_list = best_hand_lm
                    pts = np.zeros((21, 1, 2), dtype=np.float32)
                    full_lms = []

                    for i, lm in enumerate(lm_list):
                        full_x = (lm.x * roi_w) + roi_x0
                        full_y = (lm.y * roi_h) + roi_y0
                        pts[i, 0, 0] = full_x
                        pts[i, 0, 1] = full_y
                        full_lms.append(FlowLandmark(full_x / w, full_y / h))

                    # Store for optical flow
                    prev_gray = curr_gray_full
                    prev_pts = pts

                    processor.process(full_lms)
                else:
                    miss_streak += 1
                    if miss_streak >= MISS_TOLERANCE_FRAMES:
                        processor.reset()

                    prev_pts = None
                    prev_gray = None

                    if (now - last_hand_seen_time) >= IDLE_TIMEOUT_S and not gate_active:
                        if pipeline_mode == "ACTIVE":
                            log.info(
                                "No hand/motion detected for %.1fs. "
                                "Dropping to IDLE mode (%d fps).",
                                IDLE_TIMEOUT_S, IDLE_FPS,
                            )
                            pipeline_mode = "IDLE"

            except Exception as e:
                log.error(f"Camera error: {e}")
                if cap is not None:
                    try:
                        cap.release()
                    except Exception:
                        pass
                    cap = None

                reconnect_attempt += 1
                if reconnect_attempt > max_reconnect_attempts:
                    log.critical(
                        f"Camera reconnection failed after "
                        f"{max_reconnect_attempts} attempts."
                    )
                    log.critical("Giving up. Check camera hardware/permissions.")
                    stop_event.set()
                    break

                wait_time = reconnect_delay * (2 ** min(reconnect_attempt - 1, 3))
                log.info(f"Retrying camera in {wait_time:.1f}s (attempt {reconnect_attempt})")
                time.sleep(wait_time)

    if cap is not None:
        cap.release()
    log.info("Camera loop stopped.")


# ===========================================================================
# ── WebSocket server ──────────────────────────────────────────────────────
# ===========================================================================

_connected_clients: set = set()


async def ws_handler(websocket) -> None:
    log.info("Client connected: %s", websocket.remote_address)
    _connected_clients.add(websocket)
    try:
        # overlay.py pushes {"type": "geometry", "width": W, "height": H}
        async for raw in websocket:
            try:
                msg = json.loads(raw)
            except json.JSONDecodeError:
                continue
            if msg.get("type") == "geometry":
                try:
                    w = int(msg["width"])
                    h = int(msg["height"])
                except (KeyError, TypeError, ValueError):
                    continue
                if display_manager.set_external_geometry(w, h):
                    log.info("Geometry received from overlay.py: %dx%d", w, h)
    finally:
        _connected_clients.discard(websocket)
        log.info("Client disconnected: %s", websocket.remote_address)


async def broadcast_loop(
    shared_state: GestureState, stop_event: threading.Event
) -> None:
    interval = 1.0 / TARGET_FPS
    loop = asyncio.get_running_loop()

    while not stop_event.is_set():
        start = loop.time()

        if _connected_clients:
            payload = shared_state.to_json()
            await asyncio.gather(
                *[_send_safe(ws, payload) for ws in list(_connected_clients)],
                return_exceptions=True,
            )

        elapsed = loop.time() - start
        await asyncio.sleep(max(0.0, interval - elapsed))


async def _send_safe(ws, payload: str) -> None:
    try:
        await ws.send(payload)
    except Exception:
        pass


async def run_server(
    shared_state: GestureState, stop_event: threading.Event
) -> None:
    log.info("WebSocket server starting on ws://%s:%d", WS_HOST, WS_PORT)
    async with websockets.serve(ws_handler, WS_HOST, WS_PORT):
        log.info("WebSocket server ready.")
        await broadcast_loop(shared_state, stop_event)


# ===========================================================================
# ── Entry Point ───────────────────────────────────────────────────────────
# ===========================================================================

def main() -> None:
    log.info("Starting engine. Camera and display will initialize shortly.")

    # Validate camera BEFORE spinning up threads
    if not validate_camera_access(CAMERA_INDEX):
        raise SystemExit("Camera initialization failed")

    shared_state = GestureState()
    stop_event   = threading.Event()

    # ── Camera thread ──────────────────────────────────────────────────
    cam_thread = threading.Thread(
        target=camera_loop,
        args=(shared_state, stop_event),
        name="CameraThread",
        daemon=True,
    )
    cam_thread.start()

    # ── WebSocket server on a dedicated background thread ─────────────
    def _run_ws() -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            loop.run_until_complete(run_server(shared_state, stop_event))
        except Exception:
            pass
        finally:
            loop.close()

    ws_thread = threading.Thread(target=_run_ws, name="WSThread", daemon=True)
    ws_thread.start()

    # ── Headless: overlay.py handles the fullscreen skeleton display ────
    log.info("Running headless — overlay.py provides the skeleton display. Press Ctrl+C to stop.")
    try:
        ws_thread.join()
    except KeyboardInterrupt:
        log.info("Shutdown requested (Ctrl+C).")

    # ── Cleanup ──────────────────────────────────────────────────────────
    stop_event.set()
    cam_thread.join(timeout=3.0)
    log.info("Engine stopped cleanly.")


if __name__ == "__main__":
    main()