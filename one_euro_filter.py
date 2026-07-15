"""
one_euro_filter.py
==================
Adaptive low-pass filtering utilities for smooth cursor/landmark input.

Contains:
  - SimpleEMA: basic exponential moving average
  - OneEuroFilter: speed-adaptive low-pass filter (Casiez et al., CHI 2012)

These are pure math utilities with no external dependencies beyond the
standard library.
"""

from __future__ import annotations

import math
from typing import Optional


class SimpleEMA:
    """Exponential Moving Average — single scalar."""
    def __init__(self, alpha: float):
        self.alpha = alpha
        self.val = None

    def update(self, new_val: float) -> float:
        if self.val is None:
            self.val = new_val
        else:
            self.val = self.alpha * new_val + (1.0 - self.alpha) * self.val
        return self.val


class OneEuroFilter:
    """
    Adaptive low-pass filter for smooth pointer / cursor input.

    Slow or stationary input is heavily smoothed (removes jitter).
    Fast input passes through with minimal added lag.

    Parameters
    ----------
    freq        Nominal input sample rate in Hz (e.g. TARGET_FPS).
    min_cutoff  Minimum cutoff frequency (Hz).  Lower → smoother at rest.
    beta        Speed coefficient.  Higher → quicker response to fast motion.
    d_cutoff    Cutoff for the derivative estimate (usually 1.0 Hz).

    Reference: Géry Casiez et al., "1€ Filter: A Simple Speed-based Low-pass
               Filter for Noisy Input in Interactive Systems", CHI 2012.
    """

    def __init__(
        self,
        freq:       float,
        min_cutoff: float = 1.0,
        beta:       float = 0.007,
        d_cutoff:   float = 1.0,
    ) -> None:
        self._freq       = freq
        self._min_cutoff = min_cutoff
        self._beta       = beta
        self._d_cutoff   = d_cutoff
        self._x:  Optional[float] = None   # last filtered value
        self._dx: float           = 0.0    # last filtered derivative

    @staticmethod
    def _alpha(cutoff: float, freq: float) -> float:
        """First-order low-pass coefficient for the given cutoff frequency."""
        tau = 1.0 / (2.0 * math.pi * cutoff)
        te  = 1.0 / freq
        return 1.0 / (1.0 + tau / te)

    def filter(self, x: float, dt: Optional[float] = None) -> float:
        """
        Filter a new sample.

        Parameters
        ----------
        x   Raw (noisy) sample.
        dt  Seconds since the last sample.  None → use constructor freq.
        """
        freq = (1.0 / dt) if (dt and dt > 0) else self._freq

        if self._x is None:          # bootstrap
            self._x = x
            return x

        # Filtered derivative
        dx_raw   = (x - self._x) * freq
        alpha_d  = self._alpha(self._d_cutoff, freq)
        self._dx = self._dx + alpha_d * (dx_raw - self._dx)

        # Adaptive cutoff: faster motion → higher cutoff → less lag
        cutoff = self._min_cutoff + self._beta * abs(self._dx)

        # Filtered signal
        alpha   = self._alpha(cutoff, freq)
        self._x = self._x + alpha * (x - self._x)
        return self._x

    def reset(self) -> None:
        """Reset to uninitialised state (call when tracking is lost)."""
        self._x  = None
        self._dx = 0.0
