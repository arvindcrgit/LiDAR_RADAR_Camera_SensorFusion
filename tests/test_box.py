"""Tests for check_points_in_box, using boxes whose answer we can work out by hand.

KITTI camera frame: X = right, Y = down, Z = forward.
`location` is the centre of the BOTTOM face, so the box spans Y from -h to 0.
`dimensions` is (height, width, length).
At rotation_y = 0 the car's length points along X.
"""
import numpy as np
import pytest

from task2_step4_gt_evaluate import check_points_in_box

DIMS = np.array([1.5, 1.6, 4.0])  # height, width, length of a typical car
LOC = np.array([2.0, 1.7, 20.0])  # 20 m ahead, 2 m to the right


def inside(offset, rotation_y):
    """Is the point at LOC + offset inside the box? No tolerance."""
    point = (LOC + np.array(offset))[None, :]
    return bool(check_points_in_box(point, DIMS, LOC, rotation_y, tolerance=0.0)[0])


@pytest.mark.parametrize("rotation_y", [0.0, 0.7, np.pi / 2, -2.0])
def test_middle_of_car_is_inside(rotation_y):
    assert inside([0, -0.75, 0], rotation_y)


def test_height_goes_up_from_the_bottom_face():
    assert inside([0, -1.4, 0], 0.0)
    assert not inside([0, -1.6, 0], 0.0)
    assert not inside([0, 0.1, 0], 0.0)


def test_length_is_along_x_when_rotation_is_zero():
    assert inside([1.8, -0.75, 0], 0.0)      # near the bumper
    assert not inside([0, -0.75, 1.8], 0.0)  # 1 m beyond the door


def test_length_is_along_z_when_turned_90_degrees():
    assert inside([0, -0.75, 1.8], np.pi / 2)
    assert not inside([1.8, -0.75, 0], np.pi / 2)


def test_rotation_direction():
    # rotation_y turns the car's +X axis towards -Z.
    c, s = np.cos(np.pi / 4), np.sin(np.pi / 4)
    assert inside([1.8 * c, -0.75, -1.8 * s], np.pi / 4)
    assert not inside([1.8 * c, -0.75, 1.8 * s], np.pi / 4)
