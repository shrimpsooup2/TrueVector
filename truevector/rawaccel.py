"""Raw Accel integration: settings.json I/O, writer.exe, and the driver's directional transform.

The transform mirrors ``rawaccel::modifier::modify`` (common/rawaccel.hpp, v1.6/v1.7):
rotate -> (speed-dependent accel, uniform in whole mode) -> scale by sens/Output DPI,
Y additionally by Y/X ratio -> X<0 by L/R ratio -> Y<0 (up) by U/D ratio.
Acceleration is a direction-independent scalar in whole mode, so it cancels out of
directional calibration and is ignored here.
"""

from __future__ import annotations

import copy
import json
import math
import os
import shutil
import subprocess
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

# key -> (json name, scale of json value relative to our unitless gain)
KEYS_V17 = {
    "s": ("Output DPI", 1000.0),
    "yx": ("Y/X output DPI ratio (vertical sens multiplier)", 1.0),
    "lr": ("L/R output DPI ratio (left sens multiplier)", 1.0),
    "ud": ("U/D output DPI ratio (up sens multiplier)", 1.0),
    "rotation": ("Degrees of rotation", 1.0),
}
KEYS_V16 = {
    "s": ("Sensitivity multiplier", 1.0),
    "yx": ("Y/X sensitivity ratio (vertical sens multiplier)", 1.0),
    "lr": ("L/R sensitivity ratio (left sens multiplier)", 1.0),
    "ud": ("U/D sensitivity ratio (up sens multiplier)", 1.0),
    "rotation": ("Degrees of rotation", 1.0),
}

ACCEL_X_KEY = "Whole or horizontal accel parameters"
SPEED_KEY = "Input speed calculation parameters"
WHOLE_KEY = "Whole/combined accel (set false for 'by component' mode)"
DOMAIN_KEY = "Stretches domain for horizontal vs vertical inputs"
RANGE_KEY = "Stretches accel range for horizontal vs vertical inputs"
SNAP_KEY = "Degrees of angle snapping"


class RawAccelError(RuntimeError):
    pass


@dataclass(frozen=True)
class Directional:
    """Directional part of a Raw Accel profile. ``s`` is unitless (Output DPI / 1000)."""

    s: float = 1.0
    yx: float = 1.0
    lr: float = 1.0
    ud: float = 1.0
    rotation: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_dict(d: dict | None) -> "Directional":
        if not d:
            return Directional()
        return Directional(**{k: float(d[k]) for k in ("s", "yx", "lr", "ud", "rotation")})

    def axis_gains(self) -> dict[str, float]:
        """Output gain for movement purely right/left/down/up (screen coords, y down)."""
        return {
            "right": self.s,
            "left": self.s * self.lr,
            "down": self.s * self.yx,
            "up": self.s * self.yx * self.ud,
        }

    @staticmethod
    def from_axis_gains(g: dict[str, float], rotation: float) -> "Directional":
        s = g["right"]
        return Directional(
            s=s,
            yx=g["down"] / s,
            lr=g["left"] / s,
            ud=g["up"] / g["down"],
            rotation=rotation,
        )


def _rot(points: np.ndarray, degrees: float) -> np.ndarray:
    if degrees == 0:
        return points
    c, s = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
    x, y = points[..., 0], points[..., 1]
    return np.stack([x * c - y * s, x * s + y * c], axis=-1)


def forward(points: np.ndarray, d: Directional) -> np.ndarray:
    """Physical counts -> output counts, exactly in driver order."""
    p = _rot(np.asarray(points, dtype=np.float64), d.rotation)
    x = p[..., 0] * d.s
    y = p[..., 1] * d.s * d.yx
    x = np.where(x < 0, x * d.lr, x)
    y = np.where(y < 0, y * d.ud, y)
    return np.stack([x, y], axis=-1)


def inverse(points: np.ndarray, d: Directional) -> np.ndarray:
    """Output counts -> physical counts. Scales are positive, so signs are preserved."""
    o = np.asarray(points, dtype=np.float64)
    x = o[..., 0] / (d.s * np.where(o[..., 0] < 0, d.lr, 1.0))
    y = o[..., 1] / (d.s * d.yx * np.where(o[..., 1] < 0, d.ud, 1.0))
    return _rot(np.stack([x, y], axis=-1), -d.rotation)


def _keys_for(profile: dict) -> dict:
    if KEYS_V17["s"][0] in profile:
        return KEYS_V17
    if KEYS_V16["s"][0] in profile:
        return KEYS_V16
    raise RawAccelError("Unrecognized Raw Accel profile format (need Raw Accel 1.6 or newer).")


def directional_of(profile: dict) -> Directional:
    keys = _keys_for(profile)
    defaults = Directional()
    return Directional(**{k: float(profile.get(name, getattr(defaults, k) * scale)) / scale
                          for k, (name, scale) in keys.items()})


def with_directional(profile: dict, d: Directional) -> dict:
    out = copy.deepcopy(profile)
    for k, (name, scale) in _keys_for(profile).items():
        v = getattr(d, k) * scale
        out[name] = round(v, 3) if k in ("s", "rotation") else round(v, 5)
    return out


def profile_warnings(profile: dict) -> list[str]:
    """Settings that make the directional model approximate."""
    warns = []
    speed = profile.get(SPEED_KEY, {})
    whole = speed.get(WHOLE_KEY, profile.get(WHOLE_KEY, True))
    if not whole:
        warns.append("By-component accel mode: per-axis accel curves differ, directional fit is approximate.")
    for key in (DOMAIN_KEY, RANGE_KEY):
        w = profile.get(key)
        if isinstance(w, dict) and abs(float(w.get("x", 1)) - float(w.get("y", 1))) > 1e-9:
            warns.append(f"Anisotropic '{key}' is set; directional fit is approximate.")
    if float(profile.get(SNAP_KEY, 0) or 0) != 0:
        warns.append("Angle snapping is enabled; near-axis directions are distorted.")
    return warns


class RawAccel:
    def __init__(self, directory: str | os.PathLike):
        self.dir = Path(directory)
        self.settings_path = self.dir / "settings.json"
        self.writer_path = self.dir / "writer.exe"

    @property
    def valid(self) -> bool:
        return self.settings_path.is_file()

    @property
    def can_apply(self) -> bool:
        return self.valid and self.writer_path.is_file()

    def load(self) -> dict:
        try:
            # Newtonsoft writes a UTF-8 BOM
            return json.loads(self.settings_path.read_text(encoding="utf-8-sig"))
        except FileNotFoundError:
            raise RawAccelError(f"{self.settings_path} not found. Open Raw Accel once and press Apply.") from None
        except json.JSONDecodeError as e:
            raise RawAccelError(f"settings.json is not valid JSON: {e}") from None

    def profile_names(self) -> list[str]:
        return [p.get("name", "default") for p in self.load().get("profiles", [])]

    def profile(self, name: str | None) -> dict:
        profiles = self.load().get("profiles", [])
        if not profiles:
            raise RawAccelError("settings.json has no profiles.")
        if name is None:
            return profiles[0]
        for p in profiles:
            if p.get("name") == name:
                return p
        raise RawAccelError(f"Raw Accel profile '{name}' not found.")

    def apply_profile(self, profile: dict, backup_dir: Path) -> None:
        """Replace the profile with the same name in settings.json and push it to the driver."""
        if not self.writer_path.is_file():
            raise RawAccelError(f"writer.exe not found in {self.dir}")
        settings = self.load()
        profiles = settings.setdefault("profiles", [])
        for i, p in enumerate(profiles):
            if p.get("name") == profile.get("name"):
                profiles[i] = profile
                break
        else:
            profiles.append(profile)

        backup_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(self.settings_path, backup_dir / f"settings-{time.strftime('%Y%m%d-%H%M%S')}.json")
        tmp = self.settings_path.with_suffix(".truevector.tmp")
        tmp.write_text(json.dumps(settings, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, self.settings_path)
        self.activate()

    def activate(self) -> None:
        if not self.writer_path.is_file():
            raise RawAccelError(f"writer.exe not found in {self.dir}")
        r = subprocess.run(
            [str(self.writer_path), str(self.settings_path)],
            cwd=self.dir,
            timeout=300,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if r.returncode != 0:
            raise RawAccelError(f"writer.exe failed (exit {r.returncode}); the driver may not be installed.")


def detect_install() -> Path | None:
    """Find a Raw Accel folder: running rawaccel.exe first, then common unzip locations."""
    try:
        r = subprocess.run(
            ["powershell", "-NoProfile", "-Command",
             "(Get-Process rawaccel -ErrorAction SilentlyContinue | Select-Object -First 1).Path"],
            capture_output=True, text=True, timeout=15,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        path = r.stdout.strip()
        if path and (Path(path).parent / "writer.exe").is_file():
            return Path(path).parent
    except (OSError, subprocess.SubprocessError):
        pass

    home = Path.home()
    roots = [home / "Downloads", home / "Desktop", home / "Documents", home,
             Path(os.environ.get("ProgramFiles", r"C:\Program Files")),
             Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")), Path("C:/")]
    for root in roots:
        found = _find_writer(root, depth=3)
        if found:
            return found
    return None


def _find_writer(root: Path, depth: int) -> Path | None:
    try:
        if (root / "writer.exe").is_file() and (root / "rawaccel.exe").is_file():
            return root
        if depth == 0:
            return None
        for child in root.iterdir():
            if child.is_dir() and not child.name.startswith((".", "$")) and child.name not in ("Windows", "AppData"):
                hit = _find_writer(child, depth - 1)
                if hit:
                    return hit
    except OSError:
        pass
    return None
