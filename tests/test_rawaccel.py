import json

import numpy as np
import pytest

from truevector.rawaccel import (Directional, RawAccel, RawAccelError, directional_of, forward, inverse,
                                 with_directional)


def settings_v17():
    accel = {"mode": "noaccel", "Gain / Velocity": True, "Offset": 0.0, "Cap mode": "output",
             "Input cap": 15.0, "Output cap": 1.5, "Acceleration": 0.005, "Decay rate": 0.1,
             "Growth rate": 1.0, "Motivity": 1.5, "Exponent classic": 2.0, "Scale": 1.0,
             "Exponent power": 0.05, "Limit": 1.5, "Midpoint": 5.0, "Smooth": 0.5,
             "Cap / Jump": {"x": 15.0, "y": 1.5}, "Data": []}
    profile = {
        "name": "default",
        "Whole or horizontal accel parameters": accel,
        "Vertical accel parameters": dict(accel),
        "Input speed calculation parameters": {
            "Whole/combined accel (set false for 'by component' mode)": True,
            "lp_norm": 2.0, "Input Smoothing Halflife": 0.0,
        },
        "Output DPI": 1000.0,
        "Y/X output DPI ratio (vertical sens multiplier)": 1.0,
        "L/R output DPI ratio (left sens multiplier)": 1.0,
        "U/D output DPI ratio (up sens multiplier)": 1.0,
        "Degrees of rotation": 0.0,
        "Degrees of angle snapping": 0.0,
        "Input Speed Cap": 0.0,
        "Stretches domain for horizontal vs vertical inputs": {"x": 1.0, "y": 1.0},
        "Stretches accel range for horizontal vs vertical inputs": {"x": 1.0, "y": 1.0},
    }
    game = dict(profile, name="game", **{"Output DPI": 800.0})
    return {"### Accel modes ###": "...", "### Cap modes ###": "...", "version": "1.7.1",
            "defaultDeviceConfig": {"disable": False, "DPI (normalizes input speed unit: counts/ms -> in/s)": 0,
                                    "Polling rate Hz (keep at 0 for automatic adjustment)": 0},
            "profiles": [profile, game], "devices": [{"name": "mouse", "profile": "game", "id": "HID#1"}]}


def test_round_trip_random():
    rng = np.random.default_rng(0)
    pts = rng.normal(0, 300, (500, 2))
    d = Directional(s=1.3, yx=1.07, lr=0.94, ud=1.11, rotation=-4.2)
    np.testing.assert_allclose(inverse(forward(pts, d), d), pts, atol=1e-9)


def test_driver_order_left_up_gets_lr_and_ud():
    d = Directional(s=2.0, yx=1.5, lr=0.8, ud=1.2, rotation=0)
    out = forward(np.array([[-10.0, -10.0], [10.0, 10.0]]), d)
    np.testing.assert_allclose(out[0], [-10 * 2 * 0.8, -10 * 2 * 1.5 * 1.2])
    np.testing.assert_allclose(out[1], [20, 30])


def test_rotation_is_applied_before_sign_split():
    # (1, 0) rotated by +90 deg becomes (0, 1): down, so U/D must not apply but Y/X must
    d = Directional(yx=1.5, ud=3.0, lr=5.0, rotation=90)
    np.testing.assert_allclose(forward(np.array([[1.0, 0.0]]), d), [[0.0, 1.5]], atol=1e-12)


def test_with_directional_v17_preserves_everything_else():
    s = settings_v17()
    prof = s["profiles"][1]
    d = Directional(s=0.85, yx=1.04, lr=0.97, ud=1.02, rotation=2.5)
    out = with_directional(prof, d)
    assert out["Output DPI"] == 850.0
    assert out["U/D output DPI ratio (up sens multiplier)"] == 1.02
    assert directional_of(out) == d
    changed = {k for k in out if out[k] != prof[k]}
    assert changed == {"Output DPI", "Y/X output DPI ratio (vertical sens multiplier)",
                       "L/R output DPI ratio (left sens multiplier)", "U/D output DPI ratio (up sens multiplier)",
                       "Degrees of rotation"}
    assert prof["Output DPI"] == 800.0   # input not mutated


def test_v16_sensitivity_keys():
    prof = {"name": "x", "Sensitivity multiplier": 1.5, "Y/X sensitivity ratio (vertical sens multiplier)": 1.1,
            "Degrees of rotation": 1.0}
    d = directional_of(prof)
    assert d == Directional(s=1.5, yx=1.1, lr=1.0, ud=1.0, rotation=1.0)
    assert with_directional(prof, Directional(s=2.0))["Sensitivity multiplier"] == 2.0


def test_apply_without_writer_leaves_settings_untouched(tmp_path):
    (tmp_path / "settings.json").write_text(json.dumps(settings_v17()), encoding="utf-8-sig")
    ra = RawAccel(tmp_path)
    before = (tmp_path / "settings.json").read_bytes()
    prof = with_directional(ra.profile("game"), Directional(s=0.9))
    with pytest.raises(RawAccelError, match="writer.exe"):
        ra.apply_profile(prof, tmp_path / "backups")
    assert (tmp_path / "settings.json").read_bytes() == before
    assert ra.profile_names() == ["default", "game"]


def test_apply_replaces_only_target_profile_and_backs_up(tmp_path, monkeypatch):
    s = settings_v17()
    (tmp_path / "settings.json").write_text(json.dumps(s), encoding="utf-8-sig")
    (tmp_path / "writer.exe").write_bytes(b"")
    ra = RawAccel(tmp_path)
    monkeypatch.setattr(RawAccel, "activate", lambda self: None)
    ra.apply_profile(with_directional(ra.profile("game"), Directional(s=0.9, lr=0.95)), tmp_path / "backups")
    new = ra.load()
    assert new["profiles"][0] == s["profiles"][0]
    assert new["devices"] == s["devices"] and new["defaultDeviceConfig"] == s["defaultDeviceConfig"]
    assert new["profiles"][1]["Output DPI"] == 900.0
    assert new["profiles"][1]["L/R output DPI ratio (left sens multiplier)"] == 0.95
    backups = list((tmp_path / "backups").iterdir())
    assert len(backups) == 1 and json.loads(backups[0].read_text(encoding="utf-8-sig")) == s
