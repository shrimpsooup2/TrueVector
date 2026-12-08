import math

import pytest

from truevector import trainer


@pytest.mark.parametrize("game, sens, dpi, cm360", [
    ("Valorant", 0.35, 800, 46.65),
    ("Counter-Strike 2", 1.0, 800, 51.95),
    ("Overwatch 2", 5.0, 800, 34.64),
])
def test_cm360_matches_published_values(game, sens, dpi, cm360):
    yaw, _ = trainer.GAMES[game]
    assert trainer.cm360_from_game(sens, yaw, dpi, 1.0) == pytest.approx(cm360, abs=0.01)


def test_raw_accel_baseline_sensitivity_shortens_cm360():
    yaw, _ = trainer.GAMES["Valorant"]
    assert trainer.cm360_from_game(0.35, yaw, 800, 2.0) == pytest.approx(
        trainer.cm360_from_game(0.35, yaw, 800, 1.0) / 2)


def test_trainer_rotation_reproduces_cm360():
    """Moving the hand exactly cm360 must rotate the view a full 360 degrees."""
    dpc = trainer.degrees_per_count(40.0, 1600, 0.8)
    counts = 40.0 * trainer.counts_per_cm(1600, 0.8)
    assert counts * dpc == pytest.approx(360.0)


def test_px_per_degree_at_crosshair():
    # 90° hFOV: half-width spans tan(45°)=1 rad of projection plane
    assert trainer.px_per_degree(1920, 90.0) == pytest.approx(960 * math.pi / 180)
