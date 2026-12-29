import numpy as np

from fog_on_kitti import count_found, is_found

CAR = {"dimensions": np.array([1.5, 1.6, 4.0]), "location": np.array([0.0, 1.7, 20.0]), "rotation_y": 0.0}


def points_on_car(n=50):
    rng = np.random.default_rng(0)
    return np.array([0, 0.95, 20]) + rng.uniform([-1.4, -0.7, -0.7], [1.4, 0.7, 0.7], (n, 3))


def test_car_with_good_points_is_found():
    assert is_found(points_on_car(), CAR)


def test_too_few_points_is_not_a_car():
    assert not is_found(points_on_car(4), CAR)


def test_points_behind_the_car_do_not_count():
    assert not is_found(points_on_car() + [0, 0, 10], CAR)


def test_car_disappears_when_fog_gets_thick():
    points = points_on_car()
    distance = np.linalg.norm(points, axis=1)
    cars = [(points, distance, np.full(len(points), 30.0), CAR)]
    assert count_found(cars, 1000, 0.045) == 1
    assert count_found(cars, 20, 0.045) == 0
