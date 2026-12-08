"""Background learning from everyday mouse use.

Every left click that ends a clean aimed movement (from rest, 0.12-1.6 s, mostly straight, no
button held) is treated as an aimed movement whose intended endpoint is the click position.
FlickNet estimates the primary submovement; the record is stored in physical counts. After enough
new movements the profile is refit and, when auto-apply is on, nudged toward the fit in small,
rate-limited steps while the mouse is idle. Only movement vectors are stored: no window titles,
screen positions or timestamps finer than the record time.
"""

from __future__ import annotations

import math
import threading
import time
import traceback
from dataclasses import dataclass, field

import numpy as np

from . import pipeline
from .fit import significant_change, step_toward
from .rawaccel import Directional
from .rawinput import BTN_ANY_DOWN, BTN_ANY_UP, BTN_LEFT_DOWN, Packet, RawInputListener
from .store import Store

GAP = 0.08                 # s without motion that separates movements
MIN_DUR, MAX_DUR = 0.12, 1.6
MAX_DWELL = 0.3            # s between last motion and the click
MIN_CM = 0.6
MIN_EFFICIENCY = 0.6
BATCH = 16
FLUSH_SECONDS = 30
AUTO_MIN_NEW = 100
AUTO_MIN_INTERVAL = 20 * 60
IDLE_BEFORE_APPLY = 3.0
STEP_RATIO, STEP_ROT = 0.03, 1.0
DEADBAND_RATIO, DEADBAND_ROT = 0.02, 0.5


@dataclass
class _DeviceState:
    t: list = field(default_factory=list)
    x: list = field(default_factory=list)
    y: list = field(default_factory=list)
    last_move: float = -1e9
    held: int = 0
    dirty: bool = True      # segment invalid until the mouse has rested for GAP


class Segmenter:
    """Turns a raw packet stream into click-terminated aimed movements (output counts)."""

    def __init__(self, min_counts: float):
        self.min_counts = min_counts
        self.devices: dict[int, _DeviceState] = {}

    def feed(self, p: Packet) -> pipeline.Movement | None:
        s = self.devices.setdefault(p.device, _DeviceState())
        out = None
        if p.dx or p.dy:
            if p.t - s.last_move >= GAP:
                rest = p.t - min(GAP, 0.008)
                s.t, s.x, s.y = [rest], [0.0], [0.0]
                s.dirty = s.held != 0
            s.t.append(p.t)
            s.x.append(s.x[-1] + p.dx)
            s.y.append(s.y[-1] + p.dy)
            s.last_move = p.t
            if s.held:
                s.dirty = True
        if p.buttons & BTN_LEFT_DOWN and s.held == 0:
            out = self._evaluate(s, p.t)
            s.dirty = True
        if p.buttons & BTN_ANY_DOWN:
            s.held += bin(p.buttons & BTN_ANY_DOWN).count("1")
        if p.buttons & BTN_ANY_UP:
            s.held = max(0, s.held - bin(p.buttons & BTN_ANY_UP).count("1"))
        return out

    def _evaluate(self, s: _DeviceState, t_click: float) -> pipeline.Movement | None:
        if s.dirty or len(s.t) < 4 or t_click - s.last_move > MAX_DWELL:
            return None
        dur = t_click - s.t[0]
        if not (MIN_DUR <= dur <= MAX_DUR):
            return None
        x, y = np.array(s.x), np.array(s.y)
        disp = math.hypot(x[-1], y[-1])
        if disp < self.min_counts:
            return None
        path = np.hypot(np.diff(x), np.diff(y)).sum()
        if disp / path < MIN_EFFICIENCY:
            return None
        t = np.array(s.t) - s.t[0]
        return pipeline.Movement(t, x, y, t_click - s.t[0], np.array([x[-1], y[-1]]))


class Learner:
    def __init__(self, store: Store, model, on_update=None, log=print):
        self.store = store
        self.model = model
        self.on_update = on_update or (lambda: None)
        self.log = log
        self.paused = False
        self.listener: RawInputListener | None = None
        self.transform = pipeline.TransformCache(store)
        self._pending: list[tuple[pipeline.Movement, Directional]] = []
        self._last_flush = time.monotonic()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, name="learner", daemon=True)
        self._slug = None
        self._segmenter: Segmenter | None = None
        self.accepted = 0

    def start(self) -> None:
        self.listener = RawInputListener().start()
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(3)
        if self.listener:
            self.listener.stop()

    def _profile(self):
        p = self.store.load(self.store.active_slug)
        if p.slug != self._slug:
            # profile switched: movements in flight belong to the old one
            self._flush()
            self._slug = p.slug
            self._segmenter = None
        if self._segmenter is None:
            self._segmenter = Segmenter(MIN_CM / 2.54 * p.dpi * p.current_d.s)
        return p

    def _loop(self) -> None:
        last_profile_check = 0.0
        profile = None
        while not self._stop.wait(0.05):
            try:
                packets = self.listener.drain()
                now = time.monotonic()
                if profile is None or now - last_profile_check > 2:
                    profile = self._profile()
                    last_profile_check = now
                if self.paused or not profile.learning:
                    continue
                d = self.transform.get(profile)
                for p in packets:
                    mv = self._segmenter.feed(p)
                    if mv is not None:
                        self._pending.append((mv, d))
                if len(self._pending) >= BATCH or (self._pending and now - self._last_flush > FLUSH_SECONDS):
                    self._flush()
                    profile = self._profile()
                if profile.auto_apply:
                    self._maybe_auto_apply(profile)
            except Exception:
                self.log("learner error:\n" + traceback.format_exc())
                time.sleep(5)

    def _flush(self) -> None:
        self._last_flush = time.monotonic()
        if not self._pending or self._slug is None:
            self._pending.clear()
            return
        pending, self._pending = self._pending, []
        P_all, Q_all = [], []
        # group by transform so each batch is a single inference call
        for d in {d for _, d in pending}:
            moves = [m for m, dd in pending if dd == d]
            P, Q = pipeline.records(self.model, moves, np.array([m.ref for m in moves]), d)
            P_all.append(P)
            Q_all.append(Q)
        P, Q = np.concatenate(P_all), np.concatenate(Q_all)
        self.store.append_records(self._slug, "live", P, Q)
        with self.store.lock:
            prof = self.store.load(self._slug)
            prof.live_since_fit += len(P)
            self.store.save(prof)
        self.accepted += len(P)
        self.on_update()

    def _maybe_auto_apply(self, profile) -> None:
        if profile.live_since_fit < AUTO_MIN_NEW or time.time() - profile.last_auto_apply < AUTO_MIN_INTERVAL:
            return
        if time.perf_counter() - self.listener.last_input < IDLE_BEFORE_APPLY:
            return
        ra = pipeline.rawaccel(self.store)
        if ra is None or not ra.can_apply:
            return
        profile.last_auto_apply = time.time()   # cached copy in _loop: no re-trigger before the next reload
        profile.live_since_fit = 0
        with self.store.lock:
            fresh = self.store.load(profile.slug)
            fresh.last_auto_apply, fresh.live_since_fit = profile.last_auto_apply, 0
            self.store.save(fresh)
        profile = fresh
        try:
            res = pipeline.analyze(self.store, profile)
        except ValueError:
            return
        cur = profile.current_d
        new = step_toward(cur, res.params, STEP_RATIO, STEP_ROT)
        if significant_change(cur, res.params, DEADBAND_RATIO, DEADBAND_ROT) and significant_change(cur, new, 1e-4, 1e-3):
            pipeline.apply(self.store, profile, new, "auto", res.n)
            self.log(f"auto-applied {new}")
            self.on_update()
