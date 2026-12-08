import time

import numpy as np
import pytest

from truevector import pipeline, touchpad
from truevector.learner import Learner, Segmenter
from truevector.rawinput import BTN_LEFT_DOWN, BTN_LEFT_UP, Packet
from truevector.store import Store

from test_learner import flick


def cursor_flick(t0, device, start, dx, dy, px_per_count=2.0):
    """Packets of a flick that also move the cursor (screen pixels), preceded by a resting packet
    so the segmenter knows where the cursor started."""
    pk = [Packet(t0 - 0.5, device, 0, 0, 0, *start)]
    cx, cy = 0, 0
    for p in flick(t0, dx, dy):
        cx, cy = cx + p.dx, cy + p.dy
        pk.append(Packet(p.t, device, p.dx, p.dy, 0, round(start[0] + cx * px_per_count),
                         round(start[1] + cy * px_per_count)))
    return pk


def click_at(t, device, x, y):
    return [Packet(t, device, 0, 0, BTN_LEFT_DOWN, x, y), Packet(t + 0.05, device, 0, 0, BTN_LEFT_UP, x, y)]


def run(seg, packets):
    return [m for p in packets if (m := seg.feed(p)) is not None]


def test_pixel_segmenter_reports_movement_in_device_counts():
    seg = Segmenter(48, pixels=True)
    pk = cursor_flick(1.0, 7, (400, 300), 150, -50)
    moves = run(seg, pk + click_at(1.4, 7, pk[-1].x, pk[-1].y))
    assert len(moves) == 1
    np.testing.assert_allclose(moves[0].ref, [150, -50], atol=2)


def test_pixel_segmenter_rejects_movement_another_device_touched():
    seg = Segmenter(48, pixels=True)
    pk = cursor_flick(1.0, 7, (400, 300), 150, 0)
    mid = len(pk) // 2
    seg_input = pk[:mid]
    for p in seg_input:
        seg.feed(p)
    seg.other_motion(Packet(pk[mid].t, 0, 3, 0, 0, pk[mid].x + 6, pk[mid].y))
    assert run(seg, pk[mid:] + click_at(1.4, 7, pk[-1].x, pk[-1].y)) == []


def test_pixel_segmenter_rejects_click_stopped_by_screen_edge():
    # the primary monitor's top edge is y=0; the cursor gets pinned there
    seg = Segmenter(48, pixels=True)
    pk = cursor_flick(1.0, 7, (400, 300), 0, -150)
    assert pk[-1].y == 0
    assert run(seg, pk + click_at(1.4, 7, pk[-1].x, 0)) == []


def test_desktop_session_moves_scale_targets_to_counts():
    t = [0.01 * i for i in range(1, 31)]
    trial = {"x": list(np.linspace(0, 200, 31)[1:]), "y": [0.0] * 30, "dx": [10] * 10, "dy": [0] * 10,
             "t": t, "target": [210, 0], "hit": True, "t_click": 0.4}
    session = {"kind": "desktop", "min_px": 48, "trials": [trial, dict(trial, hit=False)]}
    moves, targets = pipeline.session_moves(session)
    assert len(moves) == 1
    np.testing.assert_allclose(targets[0], [105, 0])   # 200 px for 100 counts -> 0.5 counts/px
    np.testing.assert_allclose(moves[0].x[-1], 100)


def test_learner_routes_touchpad_packets_to_trackpad_profile(tmp_path):
    store = Store(tmp_path)
    pad = store.create("Laptop", device="trackpad")
    store.set_active(pad.slug)
    learner = Learner(store, None)
    learner._refresh_routes()
    pk = cursor_flick(1.0, 0, (400, 300), 150, 40)
    learner._feed(pk + click_at(1.4, 0, pk[-1].x, pk[-1].y))
    learner._feed(flick(3.0, 600, 0) + [Packet(3.4, 7, 0, 0, BTN_LEFT_DOWN), Packet(3.45, 7, 0, 0, BTN_LEFT_UP)])
    assert [slug for slug, _, _ in learner._pending] == [pad.slug, store.active_slug]


def test_store_keeps_separate_active_profiles_per_device(tmp_path):
    store = Store(tmp_path)
    mouse = store.active_slug
    work = store.create("Office", mode="work")
    pad = store.create("Laptop", mode="game", device="trackpad")
    assert store.load(pad.slug).mode == "work"
    assert store.active_touchpad_slug is None
    store.set_active(pad.slug)
    store.set_active(work.slug)
    assert (store.active_slug, store.active_touchpad_slug) == (work.slug, pad.slug)
    store.delete(pad.slug)
    assert store.active_touchpad_slug is None
    store.delete(work.slug)
    with pytest.raises(ValueError):
        store.delete(mouse)
    with pytest.raises(ValueError):
        store.create("Bad", device="pen")


def test_primary_gain_is_weighted_median():
    Q = np.tile([[100.0, 0.0]], (20, 1))
    gains = np.r_[np.full(10, 0.8), np.full(10, 1.2)]
    P = Q * gains[:, None]
    w = np.r_[np.full(10, 1.0), np.full(10, 3.0)]
    assert touchpad.primary_gain(P, Q, w) == pytest.approx(1.2)
    assert touchpad.primary_gain(P[:15], Q[:15], w[:15]) is None


def test_suggest_speed_moves_one_limited_step_toward_reference():
    assert touchpad.suggest_speed(10, touchpad.REFERENCE_GAIN) == 10
    assert touchpad.suggest_speed(10, 0.5) == 11          # too slow: faster, at most x1.25
    assert touchpad.suggest_speed(10, 1.6) == 9           # too fast: slower, at most /1.25
    assert touchpad.suggest_speed(20, 0.5) == 20
    assert touchpad.suggest_speed(1, 2.0) == 1


def test_touchpad_suggestion_ignores_movements_made_at_an_older_speed(tmp_path, monkeypatch):
    monkeypatch.setattr(touchpad, "state", lambda: touchpad.TouchpadState(True, True, True, 10))
    store = Store(tmp_path)
    pad = store.create("Laptop", device="trackpad")
    Q = np.tile([[100.0, 0.0]], (30, 1))
    now = 1_000_000.0
    store.append_records(pad.slug, "live", Q * 0.5, Q, ts=now - 3600)        # before the speed change
    store.append_records(pad.slug, "live", Q[:20] * touchpad.REFERENCE_GAIN, Q[:20], ts=now - 60)
    pad.history.append({"ts": now - 600, "source": "manual", "n": 30, "touchpad_speed": 10})
    store.save(pad)
    monkeypatch.setattr(time, "time", lambda: now)
    sug = pipeline.suggest_touchpad_speed(store, pad)
    assert (sug.n, sug.suggested) == (20, 10)
