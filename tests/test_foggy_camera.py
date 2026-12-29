import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from foggy_camera import FOG_COLOUR, add_fog, fill_depth
from fog_model import attenuation


def test_far_things_turn_into_fog_colour():
    image = np.zeros((2, 2, 3), np.uint8)
    depth = np.array([[0.0, 0.0], [5000.0, 5000.0]], np.float32)
    foggy = add_fog(image, depth, attenuation(50))
    assert (foggy[0] == 0).all()
    assert (foggy[1] == FOG_COLOUR).all()


def test_five_percent_of_the_picture_is_left_at_the_visibility():
    image = np.full((1, 1, 3), 10, np.uint8)
    foggy = add_fog(image, np.full((1, 1), 50.0, np.float32), attenuation(50))
    assert foggy[0, 0, 0] == round(10 * 0.05 + FOG_COLOUR * 0.95)


def test_every_pixel_gets_a_distance():
    rng = np.random.default_rng(0)
    pixels = rng.uniform([0, 60], [200, 120], (400, 2))
    depth = fill_depth(pixels, rng.uniform(5, 40, 400), 120, 200)
    assert depth.shape == (120, 200)
    assert np.isfinite(depth).all()
    assert depth.min() >= 4.9 and depth.max() <= 40.1
