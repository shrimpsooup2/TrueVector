"""Precision Touchpad settings (Windows 11 24H2+) and the overall-speed suggestion.

Raw Accel cannot touch Precision Touchpad motion (Windows synthesizes the cursor moves itself), so
trackpad profiles correct only the overall speed, through the touchpad cursor-speed setting
(SPI_GET/SETTOUCHPADPARAMETERS, ``cursorSpeed`` 1-20). Directional bias is measured and shown only.
"""

from __future__ import annotations

import ctypes
import math
from ctypes import wintypes
from dataclasses import dataclass

import numpy as np

SPI_GETTOUCHPADPARAMETERS = 0x00AE
SPI_SETTOUCHPADPARAMETERS = 0x00AF
SPIF_UPDATEINIFILE_SENDCHANGE = 0x01 | 0x02

MIN_SPEED, MAX_SPEED = 1, 20
# Relative cursor gain per speed step. Windows does not document the touchpad curve; this is the
# pointer-speed table (SPI_SETMOUSESPEED). Suggestions are iterative (measure -> step -> measure),
# so an imprecise table slows convergence but does not bias the end point.
SPEED_GAIN = {1: 1 / 32, 2: 1 / 16, 3: 1 / 8, 4: 2 / 8, 5: 3 / 8, 6: 4 / 8, 7: 5 / 8, 8: 6 / 8, 9: 7 / 8, 10: 1.0,
              **{k: 1.0 + 0.25 * (k - 10) for k in range(11, 21)}}

# Primary submovements of well-tuned aimed movements land slightly short of the target (they are
# planned to undershoot; Meyer et al. 1988, Elliott et al. 2001). Gains below this mean the cursor
# is too slow, above it too fast.
REFERENCE_GAIN = 0.95
MAX_STEP_RATIO = 1.25     # per suggestion
MIN_RECORDS = 16

_STATUS_PRESENT, _STATUS_ENABLED, _STATUS_ACTIVE = 1 << 0, 1 << 3, 1 << 4


class TOUCHPAD_PARAMETERS(ctypes.Structure):
    _fields_ = [("versionNumber", wintypes.UINT), ("maxSupportedContacts", wintypes.UINT),
                ("legacyTouchpadFeatures", ctypes.c_int), ("status", wintypes.UINT), ("settings", wintypes.UINT),
                ("sensitivityLevel", ctypes.c_int), ("cursorSpeed", wintypes.UINT),
                ("feedbackIntensity", wintypes.UINT), ("clickForceSensitivity", wintypes.UINT),
                ("rightClickZoneWidth", wintypes.UINT), ("rightClickZoneHeight", wintypes.UINT)]


_spi = ctypes.WinDLL("user32", use_last_error=True).SystemParametersInfoW
_spi.argtypes = [wintypes.UINT, wintypes.UINT, ctypes.c_void_p, wintypes.UINT]
_spi.restype = wintypes.BOOL


@dataclass(frozen=True)
class TouchpadState:
    present: bool
    enabled: bool
    active: bool
    speed: int


def _get() -> TOUCHPAD_PARAMETERS | None:
    tp = TOUCHPAD_PARAMETERS(versionNumber=1)
    if not _spi(SPI_GETTOUCHPADPARAMETERS, ctypes.sizeof(tp), ctypes.byref(tp), 0):
        return None
    return tp


def state() -> TouchpadState | None:
    """Current touchpad status, or None when Windows has no touchpad settings API (pre-24H2)."""
    tp = _get()
    if tp is None:
        return None
    return TouchpadState(bool(tp.status & _STATUS_PRESENT), bool(tp.status & _STATUS_ENABLED),
                         bool(tp.status & _STATUS_ACTIVE), int(tp.cursorSpeed))


def set_speed(speed: int) -> None:
    """Set the touchpad cursor speed (persisted, like changing it in Settings)."""
    if not MIN_SPEED <= speed <= MAX_SPEED:
        raise ValueError(f"Touchpad speed must be {MIN_SPEED}-{MAX_SPEED}.")
    tp = _get()
    if tp is None:
        raise OSError("This Windows version has no touchpad settings API (needs Windows 11 24H2).")
    tp.cursorSpeed = speed
    if not _spi(SPI_SETTOUCHPADPARAMETERS, ctypes.sizeof(tp), ctypes.byref(tp), SPIF_UPDATEINIFILE_SENDCHANGE):
        raise OSError(f"Setting the touchpad speed failed ({ctypes.get_last_error()}).")


def primary_gain(P: np.ndarray, Q: np.ndarray, w: np.ndarray) -> float | None:
    """Weighted median of the primary-submovement gain along the target direction, (P·Q)/|Q|²."""
    P, Q, w = np.asarray(P, float), np.asarray(Q, float), np.asarray(w, float)
    if len(P) < MIN_RECORDS:
        return None
    g = (P * Q).sum(1) / (Q * Q).sum(1)
    order = np.argsort(g)
    cw = np.cumsum(w[order])
    return float(g[order][np.searchsorted(cw, 0.5 * cw[-1])])


def suggest_speed(current: int, gain: float) -> int:
    """Touchpad speed that moves the measured primary gain toward REFERENCE_GAIN. One suggestion
    changes the cursor gain by at most MAX_STEP_RATIO, or by one step where steps are coarser."""
    current = min(MAX_SPEED, max(MIN_SPEED, int(current)))
    base = SPEED_GAIN[current]
    want = base * REFERENCE_GAIN / gain
    allowed = [k for k in SPEED_GAIN
               if abs(k - current) <= 1 or 1 / MAX_STEP_RATIO - 1e-9 <= SPEED_GAIN[k] / base <= MAX_STEP_RATIO + 1e-9]
    return min(allowed, key=lambda k: (abs(math.log(SPEED_GAIN[k] / want)), abs(k - current)))
