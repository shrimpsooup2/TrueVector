"""Synthetic aimed movements for training FlickNet.

Model: superposition of minimum-jerk submovements (Flash & Hogan; Meyer et al.'s optimized
submovement model). A primary ballistic submovement with gain/direction error is followed by
0-3 overlapping corrective submovements, physiological tremor, a dwell before the click, then
sampled like a real mouse (polling rate jitter, integer counts, no zero packets).
Ground truth is the primary submovement endpoint.
"""

from __future__ import annotations

import math

import numpy as np

from . import trajectory

POLL_RATES = np.array([125, 250, 500, 1000, 1000, 1000, 2000, 4000, 8000])


def _minjerk(t: np.ndarray, start: float, dur: float) -> np.ndarray:
    tau = np.clip((t - start) / dur, 0.0, 1.0)
    return tau ** 3 * (10 - 15 * tau + 6 * tau * tau)


def movement(rng: np.random.Generator):
    """Returns (packet_times, dx, dy, t_click, target, primary_vector)."""
    dist = math.exp(rng.uniform(math.log(60), math.log(6000)))
    ang = rng.uniform(-math.pi, math.pi)
    tgt = np.array([math.cos(ang), math.sin(ang)]) * dist
    perp = np.array([-tgt[1], tgt[0]]) / dist

    gain = float(np.clip(rng.normal(0.93, 0.11), 0.5, 1.4))
    err = float(rng.normal(0.0, 0.06))
    primary = tgt * gain + perp * dist * err

    rt = rng.uniform(0.0, 0.25)
    d1 = rng.uniform(0.11, 0.42) * (0.75 + 0.25 * math.log10(dist) / 3.8)
    subs = [(rt, d1, primary)]
    planned = primary.copy()
    for _ in range(rng.choice(4, p=[0.15, 0.4, 0.3, 0.15])):
        start_prev, dur_prev, _ = subs[-1]
        rem = tgt - planned
        if np.hypot(*rem) < 0.004 * dist:
            break
        vec = rem * rng.uniform(0.75, 1.08) + rng.normal(0, 0.03 * np.hypot(*rem) + 0.004 * dist, 2)
        start = start_prev + dur_prev * rng.uniform(0.4, 1.1)
        subs.append((start, rng.uniform(0.07, 0.22), vec))
        planned = planned + vec

    end = max(s + d for s, d, _ in subs)
    t_click = end + rng.uniform(0.015, 0.2)

    rate = rng.choice(POLL_RATES)
    n = int(t_click * rate) + 2
    ts = np.cumsum(rng.normal(1.0 / rate, 0.12 / rate, n).clip(0.3 / rate))
    ts = ts[ts < t_click]
    pos = np.zeros((len(ts), 2))
    for s, d, vec in subs:
        pos += _minjerk(ts, s, d)[:, None] * vec
    trem_f = rng.uniform(7, 12)
    trem_a = rng.uniform(0, 0.004) * dist + rng.uniform(0, 1.5)
    ph = rng.uniform(0, 2 * math.pi, 2)
    pos += trem_a * np.stack([np.sin(2 * math.pi * trem_f * ts + ph[0]),
                              np.sin(2 * math.pi * trem_f * ts + ph[1])], axis=1)

    q = np.floor(pos).astype(np.int64)
    dq = np.diff(np.vstack([[0, 0], q]), axis=0)
    keep = np.any(dq != 0, axis=1)
    return ts[keep], dq[keep, 0], dq[keep, 1], t_click, tgt, primary


def sample(rng: np.random.Generator):
    """One training example: (features, label[2], heuristic[2]) or None if unusable."""
    ts, dx, dy, t_click, tgt, primary = movement(rng)
    if len(ts) < 3:
        return None
    t = np.concatenate([[0.0], ts])
    x = np.concatenate([[0], np.cumsum(dx)]).astype(np.float64)
    y = np.concatenate([[0], np.cumsum(dy)]).astype(np.float64)
    # calibration uses the true target; live learning only knows where the click landed
    ref = tgt if rng.random() < 0.5 else np.array([x[-1], y[-1]])
    if math.hypot(*ref) < 30:
        return None
    f = trajectory.features(t, x, y, t_click, ref)
    if f is None:
        return None
    g, e = trajectory.to_frame(np.array([primary[0]]), np.array([primary[1]]), ref)
    h = trajectory.heuristic_primary(t, x, y, t_click, ref)
    return f, np.array([g[0], e[0]], dtype=np.float32), np.array(h, dtype=np.float32)


def dataset(n: int, seed: int):
    rng = np.random.default_rng(seed)
    X, Y, H = [], [], []
    while len(X) < n:
        s = sample(rng)
        if s is not None:
            X.append(s[0])
            Y.append(s[1])
            H.append(s[2])
    return np.stack(X), np.stack(Y), np.stack(H)
