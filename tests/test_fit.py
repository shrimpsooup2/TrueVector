import numpy as np

from truevector.fit import fit, step_toward
from truevector.rawaccel import Directional, forward, inverse


def simulate(true: Directional, base: Directional, n=600, noise=0.06, seed=1):
    """User whose primary flicks need ``true`` to land where ``base`` would put the target."""
    rng = np.random.default_rng(seed)
    a = rng.uniform(-np.pi, np.pi, n)
    r = rng.uniform(200, 2000, n)
    Q = np.stack([np.cos(a), np.sin(a)], 1) * r[:, None]
    P = inverse(forward(Q, base), true)
    P *= rng.normal(1, noise, (n, 1))
    P += rng.normal(0, noise / 2, (n, 2)) * r[:, None]
    return P, Q, np.ones(n)


def test_recovers_directional_distortion_relative_to_base():
    base = Directional(s=1.2, yx=1.05, lr=1.0, ud=1.0, rotation=1.0)
    true = Directional(s=1.3, yx=1.12, lr=0.92, ud=1.07, rotation=-2.5)
    P, Q, w = simulate(true, base)
    res = fit(P, Q, w, base, anchor="mean")
    assert abs(res.params.yx - true.yx) < 0.015
    assert abs(res.params.lr - true.lr) < 0.015
    assert abs(res.params.ud - true.ud) < 0.015
    assert abs(res.params.rotation - true.rotation) < 0.4
    assert res.spread("after") < res.spread("before") / 3


def test_anchor_keeps_overall_sensitivity():
    base = Directional(s=1.0)
    true = Directional(s=1.25, lr=0.9)   # user undershoots everywhere + extra on the left
    P, Q, w = simulate(true, base, noise=0.03)
    res = fit(P, Q, w, base, anchor="mean")
    gains = res.params.axis_gains()
    geo = np.exp(np.mean(np.log(list(gains.values()))))
    assert abs(geo - 1.0) < 1e-6
    assert abs(res.params.lr - 0.9) < 0.015


def test_outliers_do_not_drag_fit():
    base = Directional()
    true = Directional(ud=1.1)
    P, Q, w = simulate(true, base, noise=0.03)
    P[:30] *= 2.5   # wild overshoots / misdetections
    res = fit(P, Q, w, base, anchor="mean")
    assert abs(res.params.ud - 1.1) < 0.02


def test_ratio_change_is_clamped():
    base = Directional()
    P, Q, w = simulate(Directional(yx=1.8), base, noise=0.02)
    res = fit(P, Q, w, base, anchor="mean", max_ratio_change=0.25)
    assert res.params.yx <= 1.25 + 1e-9


def test_step_toward_limits_each_update():
    cur = Directional(yx=1.0, lr=1.0, rotation=0)
    new = step_toward(cur, Directional(yx=1.2, lr=0.9, rotation=5), 0.03, 1.0)
    assert new.yx == 1.03 and abs(new.lr - 1 / 1.03) < 1e-12 and new.rotation == 1.0
