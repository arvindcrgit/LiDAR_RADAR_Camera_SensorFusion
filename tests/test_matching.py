"""Tests for matching.py, using boxes small enough to check by hand."""
import numpy as np
import pytest

from matching import find_best_match, iou, mask_to_box

A = np.array([0.0, 0.0, 10.0, 10.0])  # area 100


def test_mask_to_box():
    mask = np.zeros((20, 30))
    mask[5:9, 10:16] = 1
    assert mask_to_box(mask).tolist() == [10, 5, 15, 8]
    assert mask_to_box(np.zeros((20, 30))) is None


def test_identical_boxes_have_iou_one():
    assert iou(A, A) == pytest.approx(1.0)


def test_half_shifted_box():
    # Overlap 5 x 10 = 50, union 100 + 100 - 50 = 150
    assert iou(A, np.array([5.0, 0.0, 15.0, 10.0])) == pytest.approx(1 / 3)


def test_box_inside_another():
    assert iou(A, np.array([0.0, 0.0, 5.0, 5.0])) == pytest.approx(0.25)


@pytest.mark.parametrize("other", [
    [20.0, 0.0, 30.0, 10.0],   # to the right
    [0.0, 20.0, 10.0, 30.0],   # below
    [20.0, 20.0, 30.0, 30.0],  # both: two negative sides must not give a positive area
])
def test_separate_boxes_have_iou_zero(other):
    assert iou(A, np.array(other)) == 0.0


def test_picks_the_overlapping_car_not_the_one_at_the_same_distance():
    # Two parked cars, both 20 m away, on opposite sides of the road.
    left = {"name": "left", "bbox": np.array([100.0, 150.0, 200.0, 220.0]), "true_distance": 20.0}
    right = {"name": "right", "bbox": np.array([800.0, 150.0, 900.0, 220.0]), "true_distance": 20.0}
    detection = np.array([805.0, 152.0, 898.0, 221.0])
    assert find_best_match(detection, [left, right])["name"] == "right"
    assert find_best_match(detection, [right, left])["name"] == "right"


def test_no_match_when_overlap_is_too_small():
    assert find_best_match(A, [{"bbox": np.array([8.0, 8.0, 18.0, 18.0])}]) is None
    assert find_best_match(A, []) is None
