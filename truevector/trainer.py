"""Calibration aim trainer (fullscreen pygame), SpiderShot-style.

Targets alternate between the screen center and a peripheral position in one of 16 directions
(least-sampled first, ±5° jitter). The crosshair moves like the user's game: output counts are
turned into view degrees with the profile's in-game sensitivity (cm/360) and into pixels with the
game's horizontal FOV, so target distances are on-screen flicks of the size the user makes in game.
The crosshair is driven by WM_INPUT counts *after* Raw Accel, so the trainer sees exactly what
games see. Every target-acquisition movement that ends in a hit is saved with its full trajectory.
"""

from __future__ import annotations

import ctypes
import gzip
import json
import math
import random
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

from .rawaccel import Directional
from .rawinput import BTN_LEFT_DOWN, RawInputListener

TIMEOUT = 3.0
N_DIRS = 16
BG = (14, 16, 22)
FG = (230, 232, 238)
ACCENT = (255, 196, 0)
MUTED = (120, 126, 140)

MAX_REACH = 0.42      # farthest target, fraction of the short screen side
MIN_REACH = 0.15      # nearest target, fraction of the farthest

# game -> (yaw degrees per count at sensitivity 1, horizontal FOV at 16:9 or None if user-set)
GAMES = {
    "Counter-Strike 2": (0.022, 106.26),
    "Valorant": (0.07, 103.0),
    "Overwatch 2": (0.0066, 103.0),
    "Apex Legends": (0.022, None),
    "Call of Duty (MW 2019+)": (0.0066, None),
}


def counts_per_cm(dpi: float, s_base: float) -> float:
    """Raw Accel output counts per cm of hand travel at the baseline sensitivity."""
    return dpi / 2.54 * (s_base if s_base > 0 else 1.0)


def degrees_per_count(cm360: float, dpi: float, s_base: float) -> float:
    return 360.0 / (cm360 * counts_per_cm(dpi, s_base))


def cm360_from_game(sens: float, yaw: float, dpi: float, s_base: float) -> float:
    return 360.0 / (sens * yaw) / counts_per_cm(dpi, s_base)


def px_per_degree(width: int, hfov: float) -> float:
    """Screen pixels per degree of view rotation at the crosshair (perspective projection)."""
    return (width / 2) / math.tan(math.radians(hfov) / 2) * math.pi / 180


@dataclass
class Trial:
    t0: float
    start: tuple[float, float]
    target: tuple[float, float]       # absolute position, counts
    t: list = field(default_factory=list)
    dx: list = field(default_factory=list)
    dy: list = field(default_factory=list)
    hit: bool = False
    t_click: float = 0.0
    misses: int = 0
    clamped: bool = False

    def to_dict(self) -> dict:
        return {"target": [self.target[0] - self.start[0], self.target[1] - self.start[1]],
                "t": [round(v, 5) for v in self.t], "dx": self.dx, "dy": self.dy,
                "hit": self.hit and not self.clamped, "t_click": round(self.t_click, 5), "misses": self.misses}


def _take_foreground(hwnd: int) -> None:
    """Bring our window to the foreground so Esc and the mouse grab work even when the launching
    process wasn't foreground (Windows' foreground lock otherwise leaves it behind other windows)."""
    from ctypes import wintypes
    u, k = ctypes.WinDLL("user32"), ctypes.WinDLL("kernel32")
    u.GetForegroundWindow.restype = wintypes.HWND
    u.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.c_void_p]
    for fn in (u.BringWindowToTop, u.SetForegroundWindow, u.SetFocus):
        fn.argtypes = [wintypes.HWND]
    fg = u.GetForegroundWindow()
    if fg == hwnd:
        return
    me = k.GetCurrentThreadId()
    other = u.GetWindowThreadProcessId(fg, None) if fg else 0
    attached = bool(other and other != me and u.AttachThreadInput(me, other, True))
    try:
        u.BringWindowToTop(hwnd)
        u.SetForegroundWindow(hwnd)
        u.SetFocus(hwnd)
    finally:
        if attached:
            u.AttachThreadInput(me, other, False)


def run(dpi: int, d: Directional, deg_per_count: float, fov: float, rounds: int, round_seconds: float,
        out: Path) -> int:
    """Run the trainer; writes the session to ``out``. Returns the number of hit trials.

    ``deg_per_count`` is the game's view rotation per output count; ``fov`` its horizontal FOV."""
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except (AttributeError, OSError):
        pass
    sys.setswitchinterval(0.0005)  # let the raw-input thread timestamp packets promptly

    import os
    os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
    import pygame

    pygame.init()
    screen = pygame.display.set_mode((0, 0), pygame.FULLSCREEN)
    pygame.display.set_caption("TrueVector calibration")
    W, H = screen.get_size()
    pygame.mouse.set_visible(False)
    try:
        _take_foreground(pygame.display.get_wm_info()["window"])
    except (KeyError, OSError, AttributeError):
        pass
    pygame.event.set_grab(True)
    font = pygame.font.Font(None, max(22, H // 36))
    big = pygame.font.Font(None, max(40, H // 14))
    clock = pygame.time.Clock()

    ppc = px_per_degree(W, fov) * deg_per_count       # pixels per output count, as in game
    max_c = MAX_REACH * min(W, H) / ppc
    min_c = MIN_REACH * max_c
    radius_px = max(10, int(0.028 * min(W, H)))
    radius_c = radius_px / ppc
    lim_x, lim_y = (W / 2 - 2) / ppc, (H / 2 - 2) / ppc

    listener = RawInputListener().start()
    dir_counts = [0] * N_DIRS
    trials: list[Trial] = []
    cx = cy = 0.0
    session = {"version": 2, "ts": time.time(), "dpi": dpi, "directional": d.to_dict(), "ppc": ppc,
               "screen": [W, H], "deg_per_count": deg_per_count, "fov": fov, "min_counts": min_c,
               "trials": []}

    def next_target(at_center: bool) -> tuple[float, float]:
        if at_center:
            return 0.0, 0.0
        low = min(dir_counts)
        k = random.choice([i for i, c in enumerate(dir_counts) if c == low])
        dir_counts[k] += 1
        a = math.radians(k * 360 / N_DIRS + random.uniform(-5, 5))
        r = random.uniform(min_c, max_c)
        return r * math.cos(a), -r * math.sin(a)   # screen y points down

    def to_px(x, y):
        return int(W / 2 + x * ppc), int(H / 2 + y * ppc)

    def draw_crosshair():
        px, py = to_px(cx, cy)
        pygame.draw.line(screen, FG, (px - 9, py), (px + 9, py), 2)
        pygame.draw.line(screen, FG, (px, py - 9), (px, py + 9), 2)

    def save():
        session["trials"] = [t.to_dict() for t in trials]
        out.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(out, "wt", encoding="utf-8") as f:
            json.dump(session, f)

    aborted = False
    try:
        for rnd in range(rounds):
            # ---- pause screen: wait for a click
            waiting = True
            while waiting:
                for e in pygame.event.get():
                    if e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE:
                        raise KeyboardInterrupt
                for p in listener.drain():
                    cx = max(-lim_x, min(lim_x, cx + p.dx))
                    cy = max(-lim_y, min(lim_y, cy + p.dy))
                    if p.buttons & BTN_LEFT_DOWN:
                        waiting = False
                screen.fill(BG)
                title = big.render(f"Round {rnd + 1} of {rounds}", True, FG)
                screen.blit(title, title.get_rect(center=(W // 2, H // 2 - H // 10)))
                lines = ["Click each yellow target as fast and accurately as you can.",
                         "Use your normal grip and aim like you do in game.",
                         "Click to start   ·   Esc to cancel"]
                for i, s in enumerate(lines):
                    img = font.render(s, True, MUTED)
                    screen.blit(img, img.get_rect(center=(W // 2, H // 2 + i * font.get_linesize() * 1.4)))
                draw_crosshair()
                pygame.display.flip()
                clock.tick(240)

            end_time = time.perf_counter() + round_seconds
            at_center = True
            now = time.perf_counter()
            trial = Trial(now, (cx, cy), next_target(at_center))
            hits = misses = 0
            while time.perf_counter() < end_time:
                for e in pygame.event.get():
                    if e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE:
                        raise KeyboardInterrupt
                for p in listener.drain():
                    if p.t < trial.t0:
                        continue
                    nx, ny = cx + p.dx, cy + p.dy
                    cx, cy = max(-lim_x, min(lim_x, nx)), max(-lim_y, min(lim_y, ny))
                    if (cx, cy) != (nx, ny):
                        trial.clamped = True
                    if p.dx or p.dy:
                        trial.t.append(p.t - trial.t0)
                        trial.dx.append(p.dx)
                        trial.dy.append(p.dy)
                    if p.buttons & BTN_LEFT_DOWN:
                        if math.hypot(cx - trial.target[0], cy - trial.target[1]) <= radius_c:
                            trial.hit, trial.t_click = True, p.t - trial.t0
                            trials.append(trial)
                            hits += 1
                            at_center = not at_center
                            trial = Trial(p.t, (cx, cy), next_target(at_center))
                        else:
                            trial.misses += 1
                            misses += 1
                now = time.perf_counter()
                if now - trial.t0 > TIMEOUT:
                    trials.append(trial)
                    at_center = not at_center
                    trial = Trial(now, (cx, cy), next_target(at_center))

                screen.fill(BG)
                tx, ty = to_px(*trial.target)
                pygame.draw.circle(screen, ACCENT, (tx, ty), radius_px)
                pygame.draw.circle(screen, BG, (tx, ty), max(2, radius_px // 4))
                left = max(0.0, end_time - now)
                acc = hits / max(1, hits + misses)
                hud = font.render(f"Round {rnd + 1}/{rounds}   {left:4.1f}s   hits {hits}   accuracy {acc:.0%}",
                                  True, MUTED)
                screen.blit(hud, (20, 16))
                draw_crosshair()
                pygame.display.flip()
                clock.tick(360)
    except KeyboardInterrupt:
        aborted = True
    finally:
        listener.stop()
        pygame.event.set_grab(False)
        pygame.quit()
        session["aborted"] = aborted
        save()
    return sum(1 for t in trials if t.hit and not t.clamped)
