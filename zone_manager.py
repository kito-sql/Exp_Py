"""
zone_manager.py
===============
Display geometry management for the gesture engine.

Contains:
  - Zone dataclass — a display zone with tracking bounds
  - ZoneManager (formerly DisplayManager) — centralized geometry manager
  - _detect_linux_geometry() — xrandr display auto-detection

Handles display orientation detection, camera-to-screen coordinate mapping,
and dynamic depth-adjusted tracking bounds.
"""

from __future__ import annotations

import logging
import os
import platform
import subprocess
import threading
from dataclasses import dataclass

from one_euro_filter import SimpleEMA

log = logging.getLogger("gesture_engine")


# ── Display Orientation / Auto-Detection ──────────────────────────────────────
# Fallback orientation if dynamic OS detection fails.
DISPLAY_ORIENTATION: str = "portrait"
_BASE_SHORT: int = 1080
_BASE_LONG:  int = 1920

# ── Camera Ergonomic Margins (Phase 2) ──────────────────────────────────────
# Defines the maximum percentage of the camera's field of view to use for
# cursor movement (0.0 to 1.0).
# - A smaller number means a FASTER cursor (less hand movement required).
# - A larger number means a SLOWER, more precise cursor.
# - Do NOT use 1.0, or you will have to reach the extreme edges of the camera
#   where hand tracking is unreliable. A value of 0.80 leaves a 10% deadzone
#   on each side.

CAMERA_MARGINS = {
    "landscape": {
        "x": 0.60,  # 60% of width (requires less physical horizontal sweep)
        "y": 0.45   # 45% of height (comfortable vertical reach)
    },
    "portrait": {
        "x": 0.40,  # 40% of width (lighter movement horizontally)
        "y": 0.60   # 60% of height (safe cushion for reaching top/bottom)
    }
}


# ===========================================================================
# ── Display Geometry ──────────────────────────────────────────────────────
# ===========================================================================

@dataclass
class Zone:
    """A display zone with tracking bounds."""
    x_min: float = 0.0
    x_max: float = 1.0
    y_min: float = 0.0
    y_max: float = 1.0


def _detect_linux_geometry() -> tuple:
    """
    Parse ``xrandr --verbose`` to get the connected display's active resolution
    AND rotation.  Returns (width, height, rotation_degrees) on success,
    or (0, 0, 0) on failure.

    xrandr --verbose reports the active mode dimensions ALREADY swapped when
    the display is rotated (e.g. a 1920x1080 panel in "left" rotation appears
    as 1080x1920).  The rotation keyword is on the same "connected" line:
        HDMI-1 connected primary 720x1280+0+0 (0x45) left (...)

    Rotation keyword  → angle
        normal        →   0
        left          →  90   (CCW from panel default → content rotated 90 CW)
        inverted      → 180
        right         → -90   (CW from panel default → content rotated 90 CCW)

    Works on DietPi / Raspberry Pi OS with X11 or XWayland.
    """
    if platform.system() == "Windows":
        return 0, 0, 0
    try:
        env = dict(os.environ)
        env.setdefault("DISPLAY", ":0")
        r = subprocess.run(
            ["xrandr", "--verbose"],
            capture_output=True, text=True, timeout=3, env=env,
        )
        _ROTATION_MAP = {
            "normal":   0,
            "left":    90,
            "inverted": 180,
            "right":   -90,
        }
        for line in r.stdout.splitlines():
            if " connected" not in line:
                continue
            # Parse geometry token: "720x1280+0+0" or "1280x720+0+0"
            w, h = 0, 0
            for token in line.split():
                if "x" in token and "+" in token:
                    res = token.split("+")[0]
                    parts = res.split("x")
                    if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
                        w, h = int(parts[0]), int(parts[1])
                        break
            # Parse rotation keyword on the same line
            rotation = 0
            for kw, angle in _ROTATION_MAP.items():
                # Match whole word only — "normal" must not match "(normal"
                if f" {kw} " in f" {line} ":
                    rotation = angle
                    break
            if w > 0 and h > 0:
                return w, h, rotation
    except Exception:
        pass
    return 0, 0, 0


class ZoneManager:
    """
    Centralized geometry manager (formerly DisplayManager).

    Geometry source of truth (in priority order):
      1. overlay.py pushes Qt-verified geometry via set_external_geometry()
         (authoritative on all platforms).  Rotation is re-detected from xrandr
         on every geometry push so live display-rotation changes are handled.
      2. On Linux, _detect_linux_geometry() queries xrandr at startup for both
         resolution AND rotation so the engine starts correctly.
      3. On Windows, update() polls via GetSystemMetrics for local dev/testing.
         Rotation is always 0 on Windows (dev machines are not rotated).
      4. DISPLAY_ORIENTATION / _BASE_* constants are the last-resort fallback.
    """
    def __init__(self, camera_width: int, camera_height: int):
        self._lock = threading.Lock()
        self._camera_width = camera_width
        self._camera_height = camera_height
        self.rotation: int = 0   # degrees: 0, 90, -90, or 180 — auto-detected

        # ── Step 1: static fallback (safe non-zero placeholder) ────────────
        if DISPLAY_ORIENTATION == "portrait":
            self.target_width, self.target_height = _BASE_SHORT, _BASE_LONG
            self.rotation = 90
        else:
            self.target_width, self.target_height = _BASE_LONG, _BASE_SHORT
            self.rotation = 0

        # ── Step 2: Linux auto-detection via xrandr ───────────────────────────
        # xrandr --verbose returns ALREADY-SWAPPED dimensions when the display
        # is rotated (e.g. "720x1280" for a 1280x720 panel rotated "left").
        # We take those swapped dimensions directly as target_width/height, and
        # store the rotation angle so GestureProcessor can rotate camera coords.
        if platform.system() != "Windows":
            xr_w, xr_h, xr_rot = _detect_linux_geometry()
            if xr_w > 0 and xr_h > 0:
                self.target_width  = xr_w
                self.target_height = xr_h
                self.rotation      = xr_rot
                log.info(
                    "Display detected via xrandr: %dx%d  rotation=%d°",
                    xr_w, xr_h, xr_rot,
                )
            else:
                log.warning(
                    "xrandr detection failed — using static fallback %dx%d. "
                    "overlay.py will push the correct geometry on connect.",
                    self.target_width, self.target_height,
                )

        self.active_x_min: float = 0.0
        self.active_x_max: float = 1.0
        self.active_y_min: float = 0.0
        self.active_y_max: float = 1.0
        self.scale_x: float = 0.0
        self.scale_y: float = 0.0
        self._base_ax_range: float = 1.0
        self._base_ay_range: float = 1.0

        # Fix 10: More responsive bound EMA (was 0.25, now 0.15)
        self._bound_emas = {
            'xmin': SimpleEMA(0.15),
            'xmax': SimpleEMA(0.15),
            'ymin': SimpleEMA(0.15),
            'ymax': SimpleEMA(0.15),
        }
        self._recompute_margins()

    def _recompute_margins(self) -> None:
        """Shared math: derive symmetric active-region bounds from the
        current target_width/target_height. Called any time geometry changes,
        from whichever source (Windows polling or overlay.py's push)."""
        if self.target_width == 0 or self.target_height == 0:
            return

        orientation = "landscape" if self.target_width > self.target_height else "portrait"
        margins = CAMERA_MARGINS.get(orientation, CAMERA_MARGINS["landscape"])

        _ax_range = margins["x"]

        # ── DYNAMIC ASPECT RATIO ADAPTATION ──
        # Computes Y margin to perfectly match the display's aspect ratio.
        # This guarantees 1:1 physical-to-screen movement (isotropic scaling)
        # without stretching, on any display or orientation.
        _ay_range = (_ax_range * self._camera_width * self.target_height) / (self._camera_height * self.target_width)

        # If the requested Y margin exceeds the camera's FOV (e.g. very tall screen),
        # clamp it and shrink the X margin instead to maintain perfect proportions.
        if _ay_range > 0.95:
            _ay_range = 0.95
            _ax_range = (_ay_range * self._camera_height * self.target_width) / (self._camera_width * self.target_height)

        # Bounds are always derived symmetrically from the margin — the
        # margin is a WIDTH around center, never a raw max. Keeping this in
        # one helper prevents the classic bug where a margin value gets used
        # directly as a one-sided max, silently pushing the whole deadzone
        # onto one edge.
        with self._lock:
            self._base_ax_range = _ax_range
            self._base_ay_range = _ay_range
            self.active_x_min = round((1.0 - _ax_range) / 2, 4)
            self.active_x_max = round(1.0 - self.active_x_min, 4)
            self.active_y_min = round((1.0 - _ay_range) / 2, 4)
            self.active_y_max = round(1.0 - self.active_y_min, 4)

            self.scale_x = round(self.target_width  / _ax_range, 2) if _ax_range else 0.0
            self.scale_y = round(self.target_height / _ay_range, 2) if _ay_range else 0.0

        log.info(f"Geometry Update: {orientation.upper()} {self.target_width}x{self.target_height}")
        log.info(f" -> Camera Size: {self._camera_width}x{self._camera_height}")
        log.info(f" -> Active Margins: X={_ax_range:.2f}, Y={_ay_range:.2f}")
        log.info(f" -> Active Min/Max: X[{self.active_x_min:.3f}, {self.active_x_max:.3f}], Y[{self.active_y_min:.3f}, {self.active_y_max:.3f}]")
        log.info(f" -> Engine Scales: scale_x={self.scale_x}, scale_y={self.scale_y}")

    def get_snapshot(self) -> dict:
        with self._lock:
            return {
                'active_x_min': self.active_x_min,
                'active_x_max': self.active_x_max,
                'active_y_min': self.active_y_min,
                'active_y_max': self.active_y_max,
                'target_width': self.target_width,
                'target_height': self.target_height,
                'scale_x': self.scale_x,
                'scale_y': self.scale_y,
                'rotation': self.rotation
            }

    def get_depth_adjusted_bounds(self, hand_size: float, ref_size: float) -> dict:
        """
        Dynamically adjusts the active tracking bounds based on hand depth.
        Window always centered at (0.5, 0.5) — no recentering drift.
        Bounds are smoothed via EMA to prevent jitter.
        """
        with self._lock:
            # Flip the z-ratio: close (large size) = large z, far (small size) = small z
            z = hand_size / max(0.001, ref_size)

            # Lock tracking window size (do not scale with depth 'z').
            # Prevents rubber-banding and erratic sensitivity when hand closes (z drops falsely).
            ax = self._base_ax_range
            ay = self._base_ay_range

            # Fixed center at (0.5, 0.5) — no rubber-band recentering
            raw_xmin = 0.5 - ax / 2.0
            raw_xmax = 0.5 + ax / 2.0
            raw_ymin = 0.5 - ay / 2.0
            raw_ymax = 0.5 + ay / 2.0

            # Bounds Smoothing / Hysteresis
            return {
                'active_x_min': self._bound_emas['xmin'].update(raw_xmin),
                'active_x_max': self._bound_emas['xmax'].update(raw_xmax),
                'active_y_min': self._bound_emas['ymin'].update(raw_ymin),
                'active_y_max': self._bound_emas['ymax'].update(raw_ymax),
                'target_width': self.target_width,
                'target_height': self.target_height
            }

    def set_external_geometry(self, w: int, h: int) -> bool:
        """
        Authoritative geometry push from overlay.py (Qt-verified — correct on
        Linux/X11/Wayland). This is the PRIMARY path on the Raspberry Pi kiosk.

        Also re-queries xrandr for the current rotation so that a live display
        rotation (e.g. user rotates the screen while the kiosk is running) is
        picked up immediately without restarting the engine.

        Returns True if geometry or rotation actually changed.
        """
        if w <= 0 or h <= 0:
            return False

        # Re-detect rotation from the live xrandr state every time the overlay
        # pushes geometry (i.e. on connect and on every screen-geometry change).
        # This is cheap (one subprocess call) and is the single place where
        # rotation can be updated at runtime without a restart.
        new_rotation = self.rotation
        if platform.system() != "Windows":
            _, _, xr_rot = _detect_linux_geometry()
            new_rotation = xr_rot

            # Wayland (e.g. Raspberry Pi OS Bookworm) often reports rotation=0
            # via xrandr even when physically rotated. If the overlay pushes a
            # portrait geometry but xrandr says 0, infer 90 degrees.
            if new_rotation == 0 and h > w:
                new_rotation = 90

        changed = False
        with self._lock:
            if w != self.target_width or h != self.target_height or new_rotation != self.rotation:
                changed = True

                if new_rotation != self.rotation:
                    log.info("Display rotation changed: %d°", new_rotation)

                self.target_width  = w
                self.target_height = h
                self.rotation      = new_rotation

        if changed:
            self._recompute_margins()
        return changed

    def update(self) -> bool:
        """
        Windows-only convenience path (e.g. local dev/testing off-Pi).
        Returns True if geometry changed. Guaranteed no-op on any non-Windows
        platform — it will NOT overwrite geometry pushed by overlay.py with
        a hardcoded fallback; it simply does nothing.
        """
        if platform.system() != "Windows":
            return False

        with self._lock:
            prev_w, prev_h = self.target_width, self.target_height

        w, h = 0, 0
        try:
            import ctypes
            user32 = ctypes.windll.user32
            # SM_CXSCREEN / SM_CYSCREEN — the PRIMARY monitor only.
            # (Deliberately not SM_CXVIRTUALSCREEN/SM_CYVIRTUALSCREEN: on a
            # multi-monitor dev box those report the bounding box of ALL
            # monitors combined, which inflates target_width and reproduces
            # this exact "can't reach the true right edge" bug on Windows too.)
            w = user32.GetSystemMetrics(0)
            h = user32.GetSystemMetrics(1)
        except Exception:
            pass

        if w == 0 or h == 0:
            # Detection failed this cycle — keep the last known-good geometry
            # rather than resetting to a static, possibly-wrong fallback.
            return False

        new_rotation = 90 if h > w else 0

        with self._lock:
            if w == prev_w and h == prev_h and new_rotation == self.rotation:
                return False

            self.target_width = w
            self.target_height = h
            self.rotation = new_rotation
        self._recompute_margins()
        return True
