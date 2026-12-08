"""Background learning from everyday mouse and trackpad use.

Every left click that ends a clean aimed movement (from rest, 0.12-1.6 s, mostly straight, no
button held) is treated as an aimed movement whose intended endpoint is the click position.
FlickNet estimates the primary submovement; the record is stored in physical counts. After enough
new movements the profile is refit and, when auto-apply is on, nudged toward the fit in small,
rate-limited steps while the pointer is idle. Only movement vectors are stored: no window titles,
screen positions or timestamps finer than the record time.

Packets are routed by device: Precision Touchpad motion (``hDevice == 0``) feeds the active
trackpad profile, everything else the active mouse profile. Game profiles measure device counts
(what a raw-input game sees); work and trackpad profiles measure the cursor in pixels, i.e. after
Windows pointer speed / Enhance Pointer Precision / the touchpad curve, and skip clicks at the
screen edge, where the border rather than the hand stopped the cursor.
"""

from __future__ import annotations

import math
import threading
import time
import traceback
from dataclasses import dataclass, field

import numpy as np

from . import pipeline, touchpad
from .fit import significant_change, step_toward
from .rawaccel import Directional
from .rawinput import BTN_ANY_DOWN, BTN_ANY_UP, BTN_LEFT_DOWN, Packet, RawInputListener, is_touchpad, near_screen_edge
from .store import Profile, Store

GAP = 0.08                 # s without motion that separates movements
MIN_DUR, MAX_DUR = 0.12, 1.6
MAX_DWELL = 0.3            # s between last motion and the click
MIN_CM = 0.6               # game: smallest movement, cm of hand travel
MIN_PX = 48                # work/trackpad: smallest cursor movement, pixels
MIN_EFFICIENCY = 0.6
TRACKPAD_REST = 0.3        # trackpad: a shorter pause is a finger lift inside one movement
TRACKPAD_MAX_DUR = 2.5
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
    counts: list = field(default_factory=lambda: [0, 0])
    origin: tuple | None = None
    last_move: float = -1e9
    held: int = 0
    dirty: bool = True      # segment invalid until the pointer has rested


class Segmenter:
    """Turns a raw packet stream into click-terminated aimed movements.

    ``pixels=False``: positions are device output counts. ``pixels=True``: positions are the cursor
    in pixels (rescaled to counts per movement, see pipeline.desktop_movement); motion from any
    other device in the middle of a movement then invalidates it. A movement must start after at
    least ``min_rest`` s without motion."""

    def __init__(self, min_dist: float, pixels: bool = False, min_rest: float = GAP, max_dur: float = MAX_DUR):
        self.min_dist = min_dist
        self.pixels = pixels
        self.min_rest = min_rest
        self.max_dur = max_dur
        self.devices: dict[int, _DeviceState] = {}
        self._pos: tuple[int, int] | None = None    # cursor after the previous packet of any device

    def other_motion(self, p: Packet) -> None:
        """A packet this segmenter does not measure (e.g. the other device type) moved the cursor."""
        if (p.dx or p.dy) and self.pixels:
            for s in self.devices.values():
                s.dirty = True
        self._pos = (p.x, p.y)

    def feed(self, p: Packet) -> pipeline.Movement | None:
        s = self.devices.setdefault(p.device, _DeviceState())
        out = None
        if p.dx or p.dy:
            if self.pixels:
                for dev, other in self.devices.items():
                    if dev != p.device:
                        other.dirty = True
            if p.t - s.last_move >= GAP:
                rest = p.t - min(GAP, 0.008)
                s.t, s.x, s.y, s.counts = [rest], [0.0], [0.0], [0, 0]
                s.origin = self._pos
                s.dirty = s.held != 0 or p.t - s.last_move < self.min_rest or (self.pixels and s.origin is None)
            s.t.append(p.t)
            s.counts[0] += p.dx
            s.counts[1] += p.dy
            if self.pixels:
                if s.origin is not None:
                    s.x.append(float(p.x - s.origin[0]))
                    s.y.append(float(p.y - s.origin[1]))
            else:
                s.x.append(s.x[-1] + p.dx)
                s.y.append(s.y[-1] + p.dy)
            s.last_move = p.t
            if s.held:
                s.dirty = True
        if p.buttons & BTN_LEFT_DOWN and s.held == 0:
            out = self._evaluate(s, p)
            s.dirty = True
        if p.buttons & BTN_ANY_DOWN:
            s.held += bin(p.buttons & BTN_ANY_DOWN).count("1")
        if p.buttons & BTN_ANY_UP:
            s.held = max(0, s.held - bin(p.buttons & BTN_ANY_UP).count("1"))
        self._pos = (p.x, p.y)
        return out

    def _evaluate(self, s: _DeviceState, click: Packet) -> pipeline.Movement | None:
        t_click = click.t
        if s.dirty or len(s.t) < 4 or t_click - s.last_move > MAX_DWELL:
            return None
        dur = t_click - s.t[0]
        if not (MIN_DUR <= dur <= self.max_dur):
            return None
        x, y = np.array(s.x), np.array(s.y)
        disp = math.hypot(x[-1], y[-1])
        if disp < self.min_dist:
            return None
        path = np.hypot(np.diff(x), np.diff(y)).sum()
        if disp / path < MIN_EFFICIENCY:
            return None
        t = np.array(s.t) - s.t[0]
        if self.pixels:
            if near_screen_edge(click.x, click.y):
                return None
            return pipeline.desktop_movement(t, x, y, dur, (x[-1], y[-1]), s.counts)
        return pipeline.Movement(t, x, y, dur, np.array([x[-1], y[-1]]))


def segmenter_for(p: Profile) -> Segmenter:
    if p.is_trackpad:
        return Segmenter(MIN_PX, pixels=True, min_rest=TRACKPAD_REST, max_dur=TRACKPAD_MAX_DUR)
    if p.mode == "work":
        return Segmenter(MIN_PX, pixels=True)
    return Segmenter(MIN_CM / 2.54 * p.dpi * p.current_d.s)


@dataclass
class _Route:
    profile: Profile
    segmenter: Segmenter


class Learner:
    def __init__(self, store: Store, model, on_update=None, log=print):
        self.store = store
        self.model = model
        self.on_update = on_update or (lambda: None)
        self.log = log
        self.paused = False
        self.listener: RawInputListener | None = None
        self.transform = pipeline.TransformCache(store)
        self._pending: list[tuple[str, pipeline.Movement, Directional]] = []
        self._last_flush = time.monotonic()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, name="learner", daemon=True)
        self._routes: dict[str, _Route] = {}     # "mouse" / "trackpad" -> active profile
        self.accepted = 0

    def start(self) -> None:
        self.listener = RawInputListener().start()
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(3)
        if self.listener:
            self.listener.stop()

    def _refresh_routes(self) -> None:
        tp = self.store.active_touchpad_slug
        active = {"mouse": self.store.load(self.store.active_slug), "trackpad": self.store.load(tp) if tp else None}
        for kind, prof in active.items():
            route = self._routes.get(kind)
            if route is not None and (prof is None or (prof.slug, prof.mode) != (route.profile.slug, route.profile.mode)):
                # profile switched: movements in flight belong to the old one
                self._flush()
                route = None
            if prof is None:
                self._routes.pop(kind, None)
            elif route is None:
                self._routes[kind] = _Route(prof, segmenter_for(prof))
            else:
                route.profile = prof

    def _loop(self) -> None:
        last_profile_check = -1e9
        while not self._stop.wait(0.05):
            try:
                packets = self.listener.drain()
                now = time.monotonic()
                if now - last_profile_check > 2:
                    self._refresh_routes()
                    last_profile_check = now
                if self.paused:
                    continue
                self._feed(packets)
                if len(self._pending) >= BATCH or (self._pending and now - self._last_flush > FLUSH_SECONDS):
                    self._flush()
                    self._refresh_routes()
                for route in list(self._routes.values()):
                    if route.profile.learning and route.profile.auto_apply:
                        self._maybe_auto_apply(route)
            except Exception:
                self.log("learner error:\n" + traceback.format_exc())
                time.sleep(5)

    def _feed(self, packets: list[Packet]) -> None:
        mouse, pad = self._routes.get("mouse"), self._routes.get("trackpad")
        for p in packets:
            route, other = (pad, mouse) if is_touchpad(p.device) else (mouse, pad)
            if other is not None:
                other.segmenter.other_motion(p)
            if route is None:
                continue
            if not route.profile.learning:
                route.segmenter.other_motion(p)
                continue
            mv = route.segmenter.feed(p)
            if mv is not None:
                self._pending.append((route.profile.slug, mv, self.transform.get(route.profile)))

    def _flush(self) -> None:
        self._last_flush = time.monotonic()
        if not self._pending:
            return
        pending, self._pending = self._pending, []
        # group by profile and transform so each batch is a single inference call
        for slug, d in {(s, d) for s, _, d in pending}:
            moves = [m for s, m, dd in pending if s == slug and dd == d]
            P, Q = pipeline.records(self.model, moves, np.array([m.ref for m in moves]), d)
            self.store.append_records(slug, "live", P, Q)
            with self.store.lock:
                prof = self.store.load(slug)
                prof.live_since_fit += len(P)
                self.store.save(prof)
            self.accepted += len(P)
        self.on_update()

    def _maybe_auto_apply(self, route: _Route) -> None:
        profile = route.profile
        if profile.live_since_fit < AUTO_MIN_NEW or time.time() - profile.last_auto_apply < AUTO_MIN_INTERVAL:
            return
        if time.perf_counter() - self.listener.last_input < IDLE_BEFORE_APPLY:
            return
        if not profile.is_trackpad:
            ra = pipeline.rawaccel(self.store)
            if ra is None or not ra.can_apply:
                return
        elif touchpad.state() is None:
            return
        profile.last_auto_apply = time.time()   # cached copy in the route: no re-trigger before the next reload
        profile.live_since_fit = 0
        with self.store.lock:
            fresh = self.store.load(profile.slug)
            fresh.last_auto_apply, fresh.live_since_fit = profile.last_auto_apply, 0
            self.store.save(fresh)
        profile = fresh
        if profile.is_trackpad:
            sug = pipeline.suggest_touchpad_speed(self.store, profile)
            if sug is not None and sug.suggested != sug.current:
                pipeline.apply_touchpad(self.store, profile, sug.suggested, "auto", sug.n)
                self.log(f"auto-applied touchpad speed {sug.current} -> {sug.suggested}")
                self.on_update()
            return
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
