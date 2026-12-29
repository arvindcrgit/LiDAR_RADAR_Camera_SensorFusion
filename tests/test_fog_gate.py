import numpy as np
import pytest

import fog_on_kitti
from fake_street import CAR_SIZE, hit_box, make_streets
from fog_gate import failures, measure


def test_ray_hits_the_back_of_a_car_ahead():
    car = {"dimensions": CAR_SIZE, "location": np.array([0, 1.65, 20.0]), "rotation_y": np.pi / 2}
    rays = np.array([[0, 0.05, 1.0], [0.5, 0.05, 1.0]])
    distance = hit_box(rays, car)
    assert distance[0] == pytest.approx(20 - 4.2 / 2)
    assert np.isinf(distance[1])


def test_streets_are_the_same_every_time():
    first, _ = make_streets(1)
    second, _ = make_streets(1)
    assert np.array_equal(first[0]["points"], second[0]["points"])


def test_one_car_less_is_tolerated_but_not_two():
    assert failures({"no fog": 9}, {"no fog": 10}) == []
    assert failures({"no fog": 8}, {"no fog": 10}) == ["no fog"]


# The very first bug of this project: width and length mixed up
def test_gate_notices_swapped_width_and_length(monkeypatch):
    good, _ = measure(2)
    box_test = fog_on_kitti.check_points_in_box
    monkeypatch.setattr(fog_on_kitti, "check_points_in_box",
                        lambda points, size, *rest: box_test(points, size[[0, 2, 1]], *rest))
    broken, _ = measure(2)
    assert "no fog" in failures(broken, good)
