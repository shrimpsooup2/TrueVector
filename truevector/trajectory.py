"""Aimed-movement feature extraction, shared by calibration, live learning and synthetic training.

A movement is a packet stream (times + count deltas, output space) that starts at rest and ends
with a click, plus a reference vector (the target, or the final click position). Features describe
the trajectory in the reference frame (u: along, v: perpendicular, both / |ref|) resampled on
normalized time between movement onset and click, so they are invariant to direction, amplitude
and polling rate. The model predicts the endpoint of the *primary* (ballistic) submovement in that
frame: (gain along reference, perpendicular error).
"""

from __future__ import annotations

import math

import numpy as np

K = 48
N_FEAT = 2 * K + 2
MIN_DURATION = 0.06


def frame(ref: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    d = float(math.hypot(ref[0], ref[1]))
    u = np.asarray(ref, dtype=np.float64) / d
    return d, u, np.array([-u[1], u[0]])


def to_frame(x: np.ndarray, y: np.ndarray, ref) -> tuple[np.ndarray, np.ndarray]:
    d, u, v = frame(ref)
    return (x * u[0] + y * u[1]) / d, (x * v[0] + y * v[1]) / d


def from_frame(gain: np.ndarray, perp: np.ndarray, refs: np.ndarray) -> np.ndarray:
    """(N,) frame coordinates + (N,2) reference vectors -> (N,2) output-space vectors."""
    refs = np.asarray(refs, dtype=np.float64)
    perp_dir = np.stack([-refs[:, 1], refs[:, 0]], axis=1)
    return refs * gain[:, None] + perp_dir * perp[:, None]


def onset(t: np.ndarray, u: np.ndarray) -> tuple[np.ndarray, int]:
    """Onset index (last sample still within 1% of the reference before the path first passes 5%)
    and the sample times, with the onset sample re-stamped if it is stale.

    The start state is stamped when the pointer was last seen at rest (e.g. the previous click),
    which can be long before it starts moving. A packet carries at most one polling interval of
    motion, so if the next packet arrives much later than the typical interval, the pointer was
    still at rest until one interval before it."""
    crossed = np.nonzero(u >= 0.05)[0]
    if len(crossed) == 0:
        return t, 0
    before = np.nonzero(u[: crossed[0]] <= 0.01)[0]
    i0 = int(before[-1]) if len(before) else 0
    gaps = np.diff(t[i0 + 1:])
    step = max(float(np.median(gaps)) if len(gaps) else 0.0, 0.0005)
    if t[i0 + 1] - t[i0] > 2 * step:
        t = t.copy()
        t[i0] = t[i0 + 1] - step
    return t, i0


def features(t: np.ndarray, x: np.ndarray, y: np.ndarray, t_end: float, ref) -> np.ndarray | None:
    """t, x, y: sample times and *cumulative* positions, first sample = start state (0, 0).

    Returns float32[N_FEAT] or None if the movement is unusable.
    """
    if len(t) < 3:
        return None
    d = math.hypot(ref[0], ref[1])
    if d <= 0:
        return None
    u, v = to_frame(x, y, ref)
    t, i0 = onset(np.asarray(t, dtype=np.float64), u)
    t0 = t[i0]
    dur = t_end - t0
    if dur < MIN_DURATION:
        return None
    grid = np.linspace(t0, t_end, K)
    # positions are step functions of packet arrival; linear interpolation between packets
    fu = np.interp(grid, t, u)
    fv = np.interp(grid, t, v)
    out = np.empty(N_FEAT, dtype=np.float32)
    out[:K] = fu
    out[K:2 * K] = fv
    out[2 * K] = math.log(dur / 0.3)
    out[2 * K + 1] = math.log10(d) - 2.5
    return out


def heuristic_primary(t: np.ndarray, x: np.ndarray, y: np.ndarray, t_end: float, ref) -> tuple[float, float]:
    """Classic velocity-threshold segmentation: end of primary = first time after peak speed where
    speed drops below 10% of peak or reaches a local minimum. Baseline for the learned model."""
    u, v = to_frame(x, y, ref)
    t, i0 = onset(np.asarray(t, dtype=np.float64), u)
    grid = np.arange(t[i0], t_end, 0.002)
    if len(grid) < 5:
        return float(u[-1]), float(v[-1])
    gu, gv = np.interp(grid, t, u), np.interp(grid, t, v)
    sp = np.hypot(np.gradient(gu), np.gradient(gv))
    sp = np.convolve(sp, np.ones(7) / 7, mode="same")
    pk = int(np.argmax(sp))
    for i in range(pk + 1, len(sp) - 1):
        if sp[i] < 0.1 * sp[pk] or (sp[i] <= sp[i - 1] and sp[i] < sp[i + 1]):
            return float(gu[i]), float(gv[i])
    return float(gu[-1]), float(gv[-1])
