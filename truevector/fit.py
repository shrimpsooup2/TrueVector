"""Fit Raw Accel directional parameters from aimed-movement records.

Each record holds, in *physical* counts (Raw Accel transform in effect at the time inverted):
  P - endpoint of the primary (ballistic) submovement
  Q - the movement that would have landed exactly on the target
Records are transform-independent, so data from different calibrations and live learning mix.

Goal: T_new(P) ≈ T_base(Q) - the user's directional motor distortion is undone relative to
the profile baseline. T is the Raw Accel family (rotation, then per-half-axis gains).
Gains come from inverse regression (P on target, because the noise is in the hand, not the
target), with a shrinkage prior toward the baseline and Huber reweighting. Only *relative*
directional gain is changed: the result is anchored to the most precise direction (like
PureVector making weaker directions behave like the strongest) or to the mean gain.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .rawaccel import Directional, _rot, forward

AXES = ("right", "left", "down", "up")
SECTOR_NAMES = ("right", "up-right", "up", "up-left", "left", "down-left", "down", "down-right")


@dataclass
class SectorStat:
    name: str
    angle: float          # math convention, degrees CCW from right, up = 90
    n: int
    gain: float           # mean along-target ratio of the primary submovement
    gain_sd: float
    angle_err: float      # mean signed angular error, degrees (positive = CCW)
    under: float          # fraction < 0.95
    perfect: float        # fraction within ±5 %
    over: float           # fraction > 1.05


@dataclass
class FitResult:
    params: Directional
    base: Directional
    n: int
    anchor: str
    before: list[SectorStat] = field(default_factory=list)
    after: list[SectorStat] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def spread(self, which: str = "before") -> float:
        """Max-min of sector mean gains: how uneven directions are."""
        g = [s.gain for s in getattr(self, which) if s.n >= 3]
        return max(g) - min(g) if g else 0.0


def sector_stats(out: np.ndarray, Y: np.ndarray) -> list[SectorStat]:
    yy = (Y * Y).sum(1)
    ratio = (out * Y).sum(1) / yy
    cross = Y[:, 0] * out[:, 1] - Y[:, 1] * out[:, 0]
    # screen y points down; negate for math-convention angles
    err = -np.degrees(np.arctan2(cross, (out * Y).sum(1)))
    ang = np.degrees(np.arctan2(-Y[:, 1], Y[:, 0])) % 360
    sector = np.round(ang / 45).astype(int) % 8
    stats = []
    for k in range(8):
        m = sector == k
        r = ratio[m]
        n = int(m.sum())
        stats.append(SectorStat(
            SECTOR_NAMES[k], k * 45.0, n,
            float(r.mean()) if n else math.nan, float(r.std()) if n else math.nan,
            float(err[m].mean()) if n else math.nan,
            float((r < 0.95).mean()) if n else 0.0,
            float((np.abs(r - 1) <= 0.05).mean()) if n else 0.0,
            float((r > 1.05).mean()) if n else 0.0))
    return stats


def _axis_masks(Y: np.ndarray) -> dict[str, np.ndarray]:
    return {"right": Y[:, 0] > 0, "left": Y[:, 0] < 0, "down": Y[:, 1] > 0, "up": Y[:, 1] < 0}


def _fit_gains(P, Y, wn, theta, base_gains, prior):
    r = _rot(P, theta)
    masks = _axis_masks(Y)
    gains = {}
    for ax in AXES:
        c = 0 if ax in ("right", "left") else 1
        m = masks[ax]
        num = (wn[m] * r[m, c] * Y[m, c]).sum() + prior / base_gains[ax]
        den = (wn[m] * Y[m, c] ** 2).sum() + prior
        gains[ax] = den / num if num > 0 else base_gains[ax]
    return gains


def fit(P: np.ndarray, Q: np.ndarray, w: np.ndarray, base: Directional, anchor: str = "strongest",
        prior: float = 6.0, max_ratio_change: float = 0.25, max_rotation: float = 10.0) -> FitResult:
    P, Q, w = np.asarray(P, float), np.asarray(Q, float), np.asarray(w, float)
    Y = forward(Q, base)
    yy = (Y * Y).sum(1)
    ok = (yy > 0) & np.isfinite(P).all(1) & np.isfinite(yy)
    P, Y, w, yy = P[ok], Y[ok], w[ok], yy[ok]
    if len(P) < 16:
        raise ValueError(f"Need at least 16 usable movements, got {len(P)}.")

    base_gains = base.axis_gains()
    thetas = np.arange(-max_rotation, max_rotation + 1e-9, 0.1)
    robust = np.ones(len(P))
    best = None
    for _ in range(3):
        wn = w * robust / yy
        best = None
        for th in thetas:
            g = _fit_gains(P, Y, wn, th, base_gains, prior)
            out = forward(P, Directional.from_axis_gains(g, th))
            res = (wn * ((out - Y) ** 2).sum(1)).sum()
            if best is None or res < best[0]:
                best = (res, th, g)
        _, th, g = best
        out = forward(P, Directional.from_axis_gains(g, th))
        rel = np.sqrt(((out - Y) ** 2).sum(1) / yy)
        robust = np.minimum(1.0, 0.15 / np.maximum(rel, 1e-9))
    _, th, g = best

    # anchor: keep overall sensitivity, only redistribute it across directions
    before_out = forward(P, base)
    ratio = (before_out * Y).sum(1) / yy
    unit = Y / np.sqrt(yy)[:, None]
    axis_vec = {"right": (1, 0), "left": (-1, 0), "down": (0, 1), "up": (0, -1)}
    sd = {}
    for ax, v in axis_vec.items():
        m = unit @ np.array(v, float) > math.cos(math.radians(45))
        if m.sum() >= 5:
            sd[ax] = float(np.std(ratio[m]) / max(np.mean(ratio[m]), 1e-6))
    if anchor == "strongest" and sd:
        anchor_ax = min(sd, key=sd.get)
        scale = base_gains[anchor_ax] / g[anchor_ax]
        anchor_name = anchor_ax
    else:
        scale = math.exp(np.mean([math.log(base_gains[a] / g[a]) for a in AXES]))
        anchor_name = "mean"
    g = {a: v * scale for a, v in g.items()}

    lo, hi = 1 / (1 + max_ratio_change), 1 + max_ratio_change
    d = Directional.from_axis_gains(g, th)
    d = Directional(
        s=float(d.s),
        yx=float(np.clip(d.yx, base.yx * lo, base.yx * hi)),
        lr=float(np.clip(d.lr, base.lr * lo, base.lr * hi)),
        ud=float(np.clip(d.ud, base.ud * lo, base.ud * hi)),
        rotation=round(float(np.clip(d.rotation, base.rotation - max_rotation, base.rotation + max_rotation)), 3),
    )
    warnings = []
    if d.rotation in (base.rotation - max_rotation, base.rotation + max_rotation):
        warnings.append("Rotation hit its limit; check that the mouse is held straight.")

    return FitResult(
        params=d, base=base, n=len(P), anchor=anchor_name,
        before=sector_stats(before_out, Y), after=sector_stats(forward(P, d), Y), warnings=warnings)


def step_toward(cur: Directional, target: Directional, max_ratio_step: float, max_rot_step: float) -> Directional:
    """Bounded move from ``cur`` toward ``target`` (used by live auto-apply)."""
    def lim(a, b):
        return float(np.clip(b, a / (1 + max_ratio_step), a * (1 + max_ratio_step)))
    return Directional(
        s=lim(cur.s, target.s), yx=lim(cur.yx, target.yx), lr=lim(cur.lr, target.lr), ud=lim(cur.ud, target.ud),
        rotation=float(np.clip(target.rotation, cur.rotation - max_rot_step, cur.rotation + max_rot_step)))


def significant_change(a: Directional, b: Directional, ratio_tol: float = 0.015, rot_tol: float = 0.4) -> bool:
    return (any(abs(math.log(getattr(b, k) / getattr(a, k))) > ratio_tol for k in ("s", "yx", "lr", "ud"))
            or abs(a.rotation - b.rotation) > rot_tol)
