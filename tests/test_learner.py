import numpy as np

from truevector.learner import Segmenter
from truevector.rawinput import BTN_LEFT_DOWN, BTN_LEFT_UP, Packet


def flick(t0, dx_total, dy_total, dur=0.3, rate=1000):
    """Min-jerk movement as integer-count packets starting at t0."""
    ts = t0 + np.arange(1, int(dur * rate) + 1) / rate
    tau = (ts - t0) / dur
    s = tau ** 3 * (10 - 15 * tau + 6 * tau ** 2)
    pos = np.floor(np.stack([s * dx_total, s * dy_total], 1)).astype(int)
    d = np.diff(np.vstack([[0, 0], pos]), axis=0)
    return [Packet(t, 7, int(a), int(b), 0) for t, (a, b) in zip(ts, d) if a or b]


def click(t, device=7):
    return [Packet(t, device, 0, 0, BTN_LEFT_DOWN), Packet(t + 0.05, device, 0, 0, BTN_LEFT_UP)]


def run(seg, packets):
    return [m for p in packets if (m := seg.feed(p)) is not None]


def test_extracts_click_terminated_movement():
    seg = Segmenter(min_counts=100)
    moves = run(seg, flick(1.0, 400, -150) + click(1.4))
    assert len(moves) == 1
    m = moves[0]
    np.testing.assert_allclose(m.ref, [400, -150], atol=1)
    assert m.x[0] == 0 and m.y[0] == 0
    assert 0.35 < m.t_end < 0.45


def test_rejects_drag():
    seg = Segmenter(min_counts=100)
    pk = [Packet(0.95, 7, 0, 0, BTN_LEFT_DOWN)] + flick(1.0, 400, 0) + [Packet(1.35, 7, 0, 0, BTN_LEFT_UP)]
    assert run(seg, pk + click(1.4)) == []


def test_rejects_long_dwell_small_and_wandering_moves():
    seg = Segmenter(min_counts=100)
    assert run(seg, flick(1.0, 400, 0) + click(1.8)) == []           # clicked long after stopping
    assert run(seg, flick(3.0, 40, 0) + click(3.4)) == []            # too small
    there = flick(5.0, 400, 0)
    back = [Packet(p.t + 0.3, 7, -p.dx, -p.dy, 0) for p in flick(5.0, 380, 20)]
    assert run(seg, there + back + click(5.65)) == []                 # inefficient path


def test_devices_are_segmented_independently():
    seg = Segmenter(min_counts=100)
    a = flick(1.0, 400, 0)
    b = [Packet(p.t + 0.0005, 9, 3, 0, 0) for p in a[::40]]   # second device jiggling meanwhile
    pk = sorted(a + b, key=lambda p: p.t) + click(1.4)
    assert len(run(seg, pk)) == 1
