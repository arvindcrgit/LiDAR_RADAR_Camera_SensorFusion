import numpy as np
import pytest

from distance import measured_distance, nearest_edge_distance

CAR = np.array([1.5, 1.6, 4.0])  # height, width, length
LOCATION = np.array([2.0, 1.7, 20.0])


def test_car_driving_ahead_of_us():
    # we see the back, half a length closer than the centre
    assert nearest_edge_distance(CAR, LOCATION, -np.pi / 2) == pytest.approx(18.0)


def test_car_crossing_the_road():
    # we see the side, half a width closer
    assert nearest_edge_distance(CAR, LOCATION, 0.0) == pytest.approx(19.2)


def test_turned_car_matches_its_closest_corner():
    angle = 0.6
    corners = [LOCATION[2] - x * np.sin(angle) + z * np.cos(angle)
               for x in (-2.0, 2.0) for z in (-0.8, 0.8)]
    assert nearest_edge_distance(CAR, LOCATION, angle) == pytest.approx(min(corners))


def test_one_stray_point_does_not_change_the_distance():
    points = np.zeros((100, 3))
    points[:, 2] = 18.0
    points[0, 2] = 5.0
    assert measured_distance(points) == pytest.approx(18.0)
