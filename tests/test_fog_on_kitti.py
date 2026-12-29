import numpy as np

from fog_on_kitti import count_found, is_found, seen_in_fog

CAR = {"dimensions": np.array([1.5, 1.6, 4.0]), "location": np.array([0.0, 1.7, 20.0]), "rotation_y": 0.0}


ALL = np.ones(50, bool)


def points_on_car(n=50):
    rng = np.random.default_rng(0)
    return np.array([0, 0.95, 20]) + rng.uniform([-1.4, -0.7, -0.7], [1.4, 0.7, 0.7], (n, 3))


def test_car_with_good_points_is_found():
    assert is_found(points_on_car(), ALL, CAR)


def test_too_few_points_is_not_a_car():
    assert not is_found(points_on_car(4), ALL[:4], CAR)


def test_points_behind_the_car_do_not_count():
    assert not is_found(points_on_car() + [0, 0, 10], ALL, CAR)


def scene_with_one_car():
    points = points_on_car()
    return {"a": {
        "labels": [CAR | {"bbox": np.array([10.0, 10.0, 60.0, 40.0])}],
        "pixels": np.tile([30, 20], (len(points), 1)),
        "points": points,
        "distance": np.linalg.norm(points, axis=1),
        "strength": np.full(len(points), 30.0),
    }}


def car_mask():
    mask = np.zeros((50, 100), bool)
    mask[10:41, 10:61] = True
    return mask


def test_car_disappears_when_fog_gets_thick():
    scenes, masks = scene_with_one_car(), {"a": [car_mask()]}
    assert count_found(scenes, masks, seen_in_fog(scenes, 1000, 0.045)) == 1
    assert count_found(scenes, masks, seen_in_fog(scenes, 20, 0.045)) == 0


def test_car_marked_twice_counts_once():
    scenes = scene_with_one_car()
    assert count_found(scenes, {"a": [car_mask(), car_mask()]}, seen_in_fog(scenes, 1000, 0.045)) == 1


def test_car_the_camera_misses_is_not_found():
    scenes = scene_with_one_car()
    assert count_found(scenes, {"a": []}, seen_in_fog(scenes, 1000, 0.045)) == 0
