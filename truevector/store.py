"""Persistent state under %APPDATA%/TrueVector (override with TRUEVECTOR_HOME).

config.json                       {rawaccel_dir, active_profile (mouse), active_touchpad}
profiles/<slug>/profile.json      settings, Raw Accel baseline snapshot, current params, history
profiles/<slug>/movements.jsonl   {ts, src: cal|live, p, q} physical-count vectors only
profiles/<slug>/sessions/         raw calibration sessions (gzip JSON)
backups/                          settings.json copies taken before every write
"""

from __future__ import annotations

import json
import os
import re
import shutil
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from .rawaccel import Directional

HALF_LIFE_DAYS = 14.0
MAX_AGE_DAYS = 60.0
MAX_RECORDS = 20_000
CAL_WEIGHT = 2.0


def app_dir() -> Path:
    base = os.environ.get("TRUEVECTOR_HOME") or str(Path(os.environ.get("APPDATA", Path.home())) / "TrueVector")
    p = Path(base)
    p.mkdir(parents=True, exist_ok=True)
    return p


def _write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(tmp, path)


MODES = ("game", "work")
DEVICES = ("mouse", "trackpad")


@dataclass
class Profile:
    name: str
    slug: str = ""
    mode: str = "game"                      # game: in-game aim trainer; work: desktop pointer
    device: str = "mouse"                   # mouse: Raw Accel; trackpad: Windows touchpad speed only
    rawaccel_profile: str | None = None
    dpi: int = 800
    cm360: float = 35.0                     # in-game cm/360 at the baseline Raw Accel settings
    fov: float = 103.0                      # in-game horizontal FOV (degrees)
    anchor: str = "strongest"
    rounds: int = 5
    round_seconds: int = 60
    learning: bool = True
    auto_apply: bool = True
    baseline: dict | None = None            # snapshot of the Raw Accel profile (non-directional settings)
    base: dict = field(default_factory=lambda: Directional().to_dict())     # directional part of baseline
    current: dict = field(default_factory=lambda: Directional().to_dict())  # params TrueVector applies
    history: list = field(default_factory=list)
    last_auto_apply: float = 0.0
    live_since_fit: int = 0
    touchpad_speed: int | None = None       # cursor speed this (trackpad) profile applies
    touchpad_base: int | None = None        # Windows touchpad speed before TrueVector changed it

    @property
    def is_trackpad(self) -> bool:
        return self.device == "trackpad"

    @property
    def is_game(self) -> bool:
        return self.mode == "game" and not self.is_trackpad

    @property
    def label(self) -> str:
        kind = "trackpad" if self.is_trackpad else f"{self.mode} · mouse"
        return f"{self.name} ({kind})"

    @property
    def base_d(self) -> Directional:
        return Directional.from_dict(self.base)

    @property
    def current_d(self) -> Directional:
        return Directional.from_dict(self.current)

    @staticmethod
    def from_dict(d: dict) -> "Profile":
        known = Profile.__dataclass_fields__.keys()
        return Profile(**{k: v for k, v in d.items() if k in known})


def slugify(name: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
    return s or "profile"


class Store:
    def __init__(self, root: Path | None = None):
        self.root = root or app_dir()
        self.profiles_dir = self.root / "profiles"
        self.backups_dir = self.root / "backups"
        self.config_path = self.root / "config.json"
        self.lock = threading.RLock()
        self.config = {"rawaccel_dir": None, "active_profile": None, "active_touchpad": None}
        if self.config_path.is_file():
            self.config.update(json.loads(self.config_path.read_text(encoding="utf-8")))
        if all(p.is_trackpad for p in self.list_profiles()):
            self.create(self._free_name("Default"))

    # ---- config
    def save_config(self) -> None:
        with self.lock:
            _write_json(self.config_path, self.config)

    @property
    def active_slug(self) -> str:
        """Active mouse profile (game or work): the one whose settings are in Raw Accel."""
        slugs = [p.slug for p in self.list_profiles() if not p.is_trackpad]
        a = self.config.get("active_profile")
        return a if a in slugs else slugs[0]

    @property
    def active_touchpad_slug(self) -> str | None:
        """Active trackpad profile, if the user activated one."""
        a = self.config.get("active_touchpad")
        return a if a in [p.slug for p in self.list_profiles() if p.is_trackpad] else None

    def set_active(self, slug: str) -> None:
        key = "active_touchpad" if self.load(slug).is_trackpad else "active_profile"
        self.config[key] = slug
        self.save_config()

    def deactivate_touchpad(self) -> None:
        self.config["active_touchpad"] = None
        self.save_config()

    # ---- profiles
    def _dir(self, slug: str) -> Path:
        return self.profiles_dir / slug

    def list_profiles(self) -> list[Profile]:
        out = []
        if self.profiles_dir.is_dir():
            for d in sorted(self.profiles_dir.iterdir()):
                if (d / "profile.json").is_file():
                    out.append(self.load(d.name))
        return out

    def load(self, slug: str) -> Profile:
        with self.lock:
            p = Profile.from_dict(json.loads((self._dir(slug) / "profile.json").read_text(encoding="utf-8")))
        p.slug = slug
        return p

    def save(self, p: Profile) -> None:
        with self.lock:
            _write_json(self._dir(p.slug) / "profile.json", asdict(p))

    def _unique_slug(self, name: str) -> str:
        base = slugify(name)
        slug, i = base, 2
        while self._dir(slug).exists():
            slug, i = f"{base}-{i}", i + 1
        return slug

    def _check_name(self, name: str, except_slug: str | None = None) -> str:
        name = name.strip()
        if not name:
            raise ValueError("Profile name cannot be empty.")
        if any(p.name.casefold() == name.casefold() for p in self.list_profiles() if p.slug != except_slug):
            raise ValueError(f"A profile named '{name}' already exists.")
        return name

    def _free_name(self, name: str) -> str:
        taken = {p.name.casefold() for p in self.list_profiles()}
        out, i = name, 2
        while out.casefold() in taken:
            out, i = f"{name} {i}", i + 1
        return out

    def create(self, name: str, copy_from: str | None = None, mode: str = "game", device: str = "mouse") -> Profile:
        """New profile; a copy keeps the source's mode and device."""
        if mode not in MODES or device not in DEVICES:
            raise ValueError(f"Unknown profile type {mode}/{device}.")
        with self.lock:
            name = self._check_name(name)
            slug = self._unique_slug(name)
            if copy_from:
                shutil.copytree(self._dir(copy_from), self._dir(slug))
                p = self.load(slug)
                p.name, p.slug = name, slug
            else:
                p = Profile(name=name, slug=slug, mode="work" if device == "trackpad" else mode, device=device)
            self.save(p)
            return p

    def rename(self, slug: str, name: str) -> None:
        with self.lock:
            p = self.load(slug)
            p.name = self._check_name(name, except_slug=slug)
            self.save(p)

    def delete(self, slug: str) -> None:
        with self.lock:
            p = self.load(slug)
            if not p.is_trackpad and sum(not q.is_trackpad for q in self.list_profiles()) <= 1:
                raise ValueError("Cannot delete the last mouse profile.")
            shutil.rmtree(self._dir(slug))
            for key in ("active_profile", "active_touchpad"):
                if self.config.get(key) == slug:
                    self.config[key] = None
            self.save_config()

    def sessions_dir(self, slug: str) -> Path:
        d = self._dir(slug) / "sessions"
        d.mkdir(parents=True, exist_ok=True)
        return d

    # ---- movement records
    def append_records(self, slug: str, src: str, P: np.ndarray, Q: np.ndarray, ts: float | None = None) -> None:
        ts = time.time() if ts is None else ts
        lines = [json.dumps({"ts": round(ts, 1), "src": src,
                             "p": [round(float(p[0]), 2), round(float(p[1]), 2)],
                             "q": [round(float(q[0]), 2), round(float(q[1]), 2)]})
                 for p, q in zip(P, Q)]
        if not lines:
            return
        with self.lock:
            path = self._dir(slug) / "movements.jsonl"
            with path.open("a", encoding="utf-8") as f:
                f.write("\n".join(lines) + "\n")

    def load_records(self, slug: str, now: float | None = None, since: float = 0.0):
        """Returns (P, Q, weight, src) with recency/source weighting for records newer than ``since``;
        prunes old records on disk."""
        now = time.time() if now is None else now
        path = self._dir(slug) / "movements.jsonl"
        with self.lock:
            if not path.is_file():
                return np.zeros((0, 2)), np.zeros((0, 2)), np.zeros(0), np.zeros(0, dtype="<U4")
            recs = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
            keep = [r for r in recs if now - r["ts"] < MAX_AGE_DAYS * 86400][-MAX_RECORDS:]
            if len(keep) != len(recs):
                tmp = path.with_suffix(".tmp")
                tmp.write_text("".join(json.dumps(r) + "\n" for r in keep), encoding="utf-8")
                os.replace(tmp, path)
        keep = [r for r in keep if r["ts"] >= since]
        if not keep:
            return np.zeros((0, 2)), np.zeros((0, 2)), np.zeros(0), np.zeros(0, dtype="<U4")
        P = np.array([r["p"] for r in keep], float)
        Q = np.array([r["q"] for r in keep], float)
        src = np.array([r["src"] for r in keep])
        age = (now - np.array([r["ts"] for r in keep])) / 86400
        w = np.where(src == "cal", CAL_WEIGHT, 1.0) * 0.5 ** (age / HALF_LIFE_DAYS)
        return P, Q, w, src

    def record_counts(self, slug: str) -> dict[str, int]:
        path = self._dir(slug) / "movements.jsonl"
        counts = {"cal": 0, "live": 0}
        if path.is_file():
            with self.lock:
                for line in path.read_text(encoding="utf-8").splitlines():
                    if '"src": "cal"' in line:
                        counts["cal"] += 1
                    elif line.strip():
                        counts["live"] += 1
        return counts

    def clear_records(self, slug: str, src: str | None = None) -> None:
        path = self._dir(slug) / "movements.jsonl"
        with self.lock:
            if not path.is_file():
                return
            if src is None:
                path.unlink()
                return
            keep = [ln for ln in path.read_text(encoding="utf-8").splitlines()
                    if ln.strip() and json.loads(ln)["src"] != src]
            path.write_text("".join(ln + "\n" for ln in keep), encoding="utf-8")
