import numpy as np

from bleed_out import largest_group, on_inner_part, remove_bleed_out


def test_largest_group_ignores_the_background():
    rng = np.random.default_rng(0)
    car = rng.uniform(-0.5, 0.5, (60, 3)) + [0, 0, 15]
    wall = rng.uniform(-0.5, 0.5, (20, 3)) + [0, 0, 25]
    group = largest_group(np.vstack([car, wall]), 0.8)
    assert group[:60].all() and not group[60:].any()


def test_scattered_background_loses_even_when_it_is_the_majority():
    # frame 006291: only a third of the points were on the car
    rng = np.random.default_rng(1)
    car = rng.uniform(-0.5, 0.5, (30, 3)) + [0, 0, 5]
    street = np.column_stack([rng.uniform(-20, 20, 60), np.zeros(60), np.linspace(10, 70, 60)])
    keep = remove_bleed_out(np.vstack([car, street]), np.ones(90, bool))
    assert keep[:30].all() and not keep[30:].any()


def test_edge_of_the_mask_is_not_inner():
    mask = np.zeros((60, 120), bool)
    mask[10:50, 10:110] = True
    rows, columns = np.array([30, 11]), np.array([60, 11])
    assert on_inner_part(mask, rows, columns).tolist() == [True, False]


def test_tiny_car_still_keeps_its_points():
    points = np.array([[0, 0, 40.0], [0.2, 0, 40], [0.4, 0, 40]])
    assert remove_bleed_out(points, np.zeros(3, bool)).all()
