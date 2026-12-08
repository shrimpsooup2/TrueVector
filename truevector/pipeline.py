"""Glue: movements -> primary endpoints (FlickNet) -> physical records -> fit -> Raw Accel / touchpad."""

from __future__ import annotations

import gzip
import json
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import touchpad, trajectory
from .fit import FitResult, fit
from .rawaccel import Directional, RawAccel, RawAccelError, directional_of, inverse, with_directional
from .store import Profile, Store


@dataclass
class Movement:
    """One aimed movement in output counts. t/x/y start with the (0, 0) rest sample."""
    t: np.ndarray
    x: np.ndarray
    y: np.ndarray
    t_end: float
    ref: np.ndarray


def desktop_movement(t, x, y, t_end: float, target, counts) -> Movement | None:
    """Movement measured in cursor pixels (what the user sees on the desktop), rescaled to the
    output counts the device produced. Windows pointer ballistics (Enhance Pointer Precision, the
    touchpad curve) scale each packet's magnitude but keep its direction, so one scalar per
    movement converts pixels to counts without changing any directional ratio.

    t/x/y start with the (0, 0) rest sample; ``target`` is the target center relative to the start
    (pixels); ``counts`` the summed device counts of the movement."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    disp, c = math.hypot(x[-1], y[-1]), math.hypot(*counts)
    if disp < 1 or c < 1:
        return None
    k = c / disp
    return Movement(np.asarray(t, float), x * k, y * k, t_end, np.asarray(target, float) * k)


def primary_endpoints(model, moves: list[Movement]) -> tuple[np.ndarray, np.ndarray]:
    """Output-space primary submovement vectors (N,2) and validity mask (len(moves),)."""
    feats, ok = [], np.zeros(len(moves), bool)
    for i, m in enumerate(moves):
        f = trajectory.features(m.t, m.x, m.y, m.t_end, m.ref)
        if f is not None:
            feats.append(f)
            ok[i] = True
    if not feats:
        return np.zeros((0, 2)), ok
    valid = [m for m, k in zip(moves, ok) if k]
    if model is not None:
        ge = model.predict(np.stack(feats)).astype(np.float64)
    else:
        ge = np.array([trajectory.heuristic_primary(m.t, m.x, m.y, m.t_end, m.ref) for m in valid])
    refs = np.array([m.ref for m in valid], float)
    return trajectory.from_frame(ge[:, 0], ge[:, 1], refs), ok


def records(model, moves: list[Movement], targets: np.ndarray, d: Directional) -> tuple[np.ndarray, np.ndarray]:
    """Physical-count (P, Q) records. ``targets`` are output-space ideal vectors per movement."""
    prim, ok = primary_endpoints(model, moves)
    return inverse(prim, d), inverse(np.asarray(targets, float).reshape(-1, 2)[ok], d)


# ---- calibration sessions (written by trainer.py)

def load_session(path: Path) -> dict:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return json.load(f)


def session_moves(session: dict) -> tuple[list[Movement], np.ndarray]:
    if session.get("kind") == "desktop":
        return _desktop_session_moves(session)
    # center targets reached after a timeout can be right next to the crosshair: not a flick
    min_counts = 0.5 * session["min_counts"]
    moves, targets = [], []
    for tr in session["trials"]:
        if not tr["hit"] or len(tr["t"]) < 2 or np.hypot(*tr["target"]) < min_counts:
            continue
        t = np.concatenate([[0.0], tr["t"]])
        x = np.concatenate([[0.0], np.cumsum(tr["dx"])])
        y = np.concatenate([[0.0], np.cumsum(tr["dy"])])
        tgt = np.array(tr["target"], float)
        moves.append(Movement(t, x, y, tr["t_click"], tgt))
        targets.append(tgt)
    return moves, np.array(targets).reshape(-1, 2)


def _desktop_session_moves(session: dict) -> tuple[list[Movement], np.ndarray]:
    min_px = 0.5 * session["min_px"]
    moves = []
    for tr in session["trials"]:
        if not tr["hit"] or len(tr["t"]) < 2 or np.hypot(*tr["target"]) < min_px:
            continue
        m = desktop_movement(np.concatenate([[0.0], tr["t"]]), np.concatenate([[0.0], tr["x"]]),
                             np.concatenate([[0.0], tr["y"]]), tr["t_click"], tr["target"],
                             (sum(tr["dx"]), sum(tr["dy"])))
        if m is not None:
            moves.append(m)
    return moves, np.array([m.ref for m in moves]).reshape(-1, 2)


def import_session(store: Store, profile: Profile, path: Path, model) -> int:
    session = load_session(path)
    moves, targets = session_moves(session)
    P, Q = records(model, moves, targets, Directional.from_dict(session["directional"]))
    store.append_records(profile.slug, "cal", P, Q, ts=session.get("ts"))
    return len(P)


# ---- Raw Accel

def rawaccel(store: Store) -> RawAccel | None:
    d = store.config.get("rawaccel_dir")
    if d and RawAccel(d).valid:
        return RawAccel(d)
    return None


class TransformCache:
    """Directional transform currently in effect (from Raw Accel settings.json), refreshed on change."""

    def __init__(self, store: Store):
        self.store = store
        self._key = None
        self._value = Directional()

    def get(self, profile: Profile) -> Directional:
        ra = rawaccel(self.store)
        if ra is None or profile.is_trackpad:   # Raw Accel never sees Precision Touchpad motion
            return Directional()
        key = (str(ra.settings_path), os.path.getmtime(ra.settings_path), profile.rawaccel_profile)
        if key != self._key:
            try:
                self._value = directional_of(ra.profile(profile.rawaccel_profile))
            except RawAccelError:
                self._value = Directional()
            self._key = key
        return self._value


def capture_baseline(store: Store, profile: Profile) -> None:
    """Snapshot the target Raw Accel profile as this profile's baseline and reset the correction."""
    ra = rawaccel(store)
    if ra is None:
        raise RawAccelError("Raw Accel folder is not set.")
    snap = ra.profile(profile.rawaccel_profile)
    profile.rawaccel_profile = snap.get("name")
    profile.baseline = snap
    profile.base = directional_of(snap).to_dict()
    profile.current = profile.base
    store.save(profile)


def analyze(store: Store, profile: Profile, src: str | None = None) -> FitResult:
    P, Q, w, s = store.load_records(profile.slug)
    if src is not None:
        P, Q, w = P[s == src], Q[s == src], w[s == src]
    return fit(P, Q, w, profile.base_d, anchor=profile.anchor)


def apply(store: Store, profile: Profile, params: Directional, source: str, n: int = 0) -> None:
    """Write baseline + params into the Raw Accel profile and activate it in the driver."""
    ra = rawaccel(store)
    if ra is None:
        raise RawAccelError("Raw Accel folder is not set.")
    if profile.baseline is None:
        capture_baseline(store, profile)
    ra.apply_profile(with_directional(profile.baseline, params), store.backups_dir)
    profile.current = params.to_dict()
    profile.history.append({"ts": time.time(), "source": source, "n": n, "params": params.to_dict()})
    profile.history = profile.history[-200:]
    store.save(profile)
    store.set_active(profile.slug)


# ---- trackpad (Windows touchpad cursor speed; no directional correction possible)

@dataclass
class SpeedSuggestion:
    gain: float         # measured median primary-submovement gain
    current: int        # touchpad cursor speed now
    suggested: int
    n: int


def touchpad_changed_at(profile: Profile) -> float:
    """When TrueVector last set this profile's touchpad speed (0 if never)."""
    return max((h["ts"] for h in profile.history if "touchpad_speed" in h), default=0.0)


def suggest_touchpad_speed(store: Store, profile: Profile) -> SpeedSuggestion | None:
    """Speed suggestion from the movements made at the current speed. None when there are too few
    of them or Windows exposes no touchpad settings."""
    st = touchpad.state()
    if st is None:
        return None
    P, Q, w, _ = store.load_records(profile.slug, since=touchpad_changed_at(profile))
    gain = touchpad.primary_gain(P, Q, w)
    if gain is None:
        return None
    return SpeedSuggestion(gain, st.speed, touchpad.suggest_speed(st.speed, gain), len(P))


def apply_touchpad(store: Store, profile: Profile, speed: int, source: str, n: int = 0) -> None:
    """Set the Windows touchpad cursor speed for this trackpad profile and make it active."""
    st = touchpad.state()
    if st is None:
        raise OSError("This Windows version has no touchpad settings API (needs Windows 11 24H2).")
    if profile.touchpad_base is None:
        profile.touchpad_base = st.speed
    touchpad.set_speed(speed)
    profile.touchpad_speed = speed
    profile.history.append({"ts": time.time(), "source": source, "n": n, "touchpad_speed": speed})
    profile.history = profile.history[-200:]
    store.save(profile)
    store.set_active(profile.slug)


def restore_touchpad(store: Store, profile: Profile) -> None:
    """Put back the touchpad speed Windows had before TrueVector first changed it."""
    if profile.touchpad_base is None:
        return
    apply_touchpad(store, profile, profile.touchpad_base, "restore")
