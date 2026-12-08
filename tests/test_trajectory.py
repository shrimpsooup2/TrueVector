import numpy as np
import pytest

from truevector import trajectory


def coarse_stroke(rest, amp=80, dur=0.3, rate=1000):
    """Minimum-jerk stroke of few counts (first packet already >1% of the reach), preceded by the
    start state stamped ``rest`` seconds before motion; only packets that move are reported."""
    tau = np.arange(1, int(dur * rate) + 1) / (dur * rate)
    c = np.round(amp * tau ** 3 * (10 - 15 * tau + 6 * tau ** 2))
    keep = np.diff(np.r_[0.0, c]) != 0
    t = np.r_[0.0, rest + tau[keep] * dur]
    x = np.r_[0.0, c[keep]]
    return t, x, np.zeros_like(x), rest + dur + 0.07, np.array([amp, 0.0])


@pytest.mark.parametrize("rest", [0.05, 0.15, 0.4])
def test_idle_time_before_the_first_packet_does_not_change_the_movement(rest):
    t, x, y, t_end, ref = coarse_stroke(0.0)
    ts, xs, ys, t_ends, _ = coarse_stroke(rest)
    np.testing.assert_allclose(trajectory.features(ts, xs, ys, t_ends, ref),
                               trajectory.features(t + rest, x, y, t_end + rest, ref), atol=1e-3)
    assert trajectory.heuristic_primary(ts, xs, ys, t_ends, ref) == pytest.approx(
        trajectory.heuristic_primary(t + rest, x, y, t_end + rest, ref), abs=0.02)
