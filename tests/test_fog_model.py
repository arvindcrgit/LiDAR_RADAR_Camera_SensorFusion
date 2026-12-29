import numpy as np
import pytest

from fit_fog import fit_threshold, usable_range
from fog_analysis import BINS
from fog_model import attenuation, fit_attenuation, light_left, survives_fog, visibility


def test_visibility_is_where_five_percent_is_left():
    # one way only, light_left counts the way back too
    alpha = attenuation(35)
    assert np.sqrt(light_left(35, alpha)) == pytest.approx(0.05)
    assert visibility(alpha) == pytest.approx(35)


def test_fit_finds_the_attenuation_again():
    distance = np.arange(3, 16) + 0.5
    clear = np.full(13, 2000.0)
    fog = 0.6 * clear * np.exp(-2 * 0.08 * distance)
    alpha, _ = fit_attenuation(distance, clear, fog, np.ones(13))
    assert alpha == pytest.approx(0.08)


def test_thicker_fog_never_shows_more_points():
    rng = np.random.default_rng(0)
    distance, strength = rng.uniform(2, 30, 500), rng.uniform(0, 100, 500)
    seen = [survives_fog(distance, strength, attenuation(v), 0.02).sum() for v in (200, 50, 20)]
    assert seen[0] > seen[1] > seen[2]


def test_usable_range_stops_when_points_go_missing():
    clear = np.full(10, 100.0)
    fog = np.array([0, 0, 0, 100, 95, 85, 50, 90, 0, 0], dtype=float)
    assert usable_range(clear, fog) == slice(3, 6)


def test_threshold_is_recovered():
    rng = np.random.default_rng(1)
    distance, strength = rng.uniform(2, 30, 5000), rng.uniform(1, 100, 5000)
    seen = survives_fog(distance, strength, 0.08, 0.03)
    measured = np.histogram(distance[seen], BINS)[0]
    _, threshold, _ = fit_threshold(distance, strength, 1, measured, 0.08)
    assert threshold == pytest.approx(0.03, rel=0.1)
