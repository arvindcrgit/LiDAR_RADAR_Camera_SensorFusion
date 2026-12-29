# Computer-made streets for the CI check. KITTI is too big for that and its
# licence doesn't belong in this repo. No YOLO either: the masks are drawn
# from the scene, a bit too large on purpose, like real ones.
import cv2
import numpy as np

WIDTH, HEIGHT = 1242, 375
FOCAL, CENTRE_X, CENTRE_Y = 721.0, 609.0, 172.0
ROAD = 1.65  # the camera is this far above the road, Y points down
CAR_SIZE = np.array([1.5, 1.7, 4.2])  # height, width, length
SEE_THROUGH = 0.3  # share of laser beams that go through a car window


def place_cars(rng):
    cars = []
    for distance in (11, 16, 22, 28, 35, 43):
        side = rng.choice([-1, 1]) * rng.uniform(1.5, 4)
        cars.append({
            "dimensions": CAR_SIZE,
            "location": np.array([side, ROAD, distance + rng.uniform(-1, 1)]),
            "rotation_y": rng.choice([-np.pi / 2, np.pi / 2]) + rng.uniform(-0.3, 0.3),
            "strength": rng.uniform(15, 90),
        })
    return cars


# How far along each ray the box is hit, inf if it is missed
def hit_box(rays, car):
    height, width, length = car["dimensions"]
    c, s = np.cos(car["rotation_y"]), np.sin(car["rotation_y"])
    to_car = np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]])
    start = to_car @ (-car["location"])
    direction = rays @ to_car.T
    direction = np.where(np.abs(direction) < 1e-9, 1e-9, direction)
    low = np.array([-length / 2, -height, -width / 2])
    high = np.array([length / 2, 0, width / 2])
    a, b = (low - start) / direction, (high - start) / direction
    enter, leave = np.minimum(a, b).max(axis=1), np.maximum(a, b).min(axis=1)
    return np.where((enter < leave) & (enter > 0), enter, np.inf)


def hit_background(rays):
    with np.errstate(divide="ignore"):
        road = np.where(rays[:, 1] > 1e-6, ROAD / rays[:, 1], np.inf)
        houses = 9 / np.maximum(np.abs(rays[:, 0]), 1e-9)
        end_of_street = 70 / rays[:, 2]
    return np.minimum(np.minimum(road, houses), end_of_street)


def draw_masks(cars):
    u, v = np.meshgrid(np.arange(WIDTH) + 0.5, np.arange(HEIGHT) + 0.5)
    rays = np.column_stack([((u - CENTRE_X) / FOCAL).ravel(), ((v - CENTRE_Y) / FOCAL).ravel(), np.ones(u.size)])
    hits = np.array([hit_box(rays, car) for car in cars])
    front = np.where(np.isinf(hits.min(axis=0)), -1, hits.argmin(axis=0)).reshape(HEIGHT, WIDTH)

    masks = []
    for i, car in enumerate(cars):
        mask = front == i
        rows, columns = np.where(mask)
        if len(rows) < 100:  # hidden behind another car
            continue
        car["bbox"] = np.array([columns.min(), rows.min(), columns.max(), rows.max()], dtype=float)
        size = 2 * max(1, round(0.03 * np.ptp(columns))) + 1
        masks.append(cv2.dilate(mask.astype(np.uint8), np.ones((size, size), np.uint8)) > 0)
    return masks


def scan(cars, rng):
    up = np.radians(np.linspace(-24.8, 2, 64))
    sideways = np.radians(np.arange(-40, 40, 0.25))
    up, sideways = (a.ravel() for a in np.meshgrid(up, sideways))
    rays = np.column_stack([np.cos(up) * np.sin(sideways), -np.sin(up), np.cos(up) * np.cos(sideways)])

    distance = hit_background(rays)
    strength = rng.uniform(5, 60, len(rays))
    for car in cars:
        hit = hit_box(rays, car)
        window = rays[:, 1] * hit < car["location"][1] - 0.9
        hit[window & (rng.random(len(rays)) < SEE_THROUGH)] = np.inf
        closer = hit < distance
        distance[closer] = hit[closer]
        strength[closer] = car["strength"] * rng.uniform(0.6, 1.4, closer.sum())

    points = rays * (distance + rng.normal(0, 0.02, len(rays)))[:, None]
    pixels = np.column_stack([points[:, 0] / points[:, 2] * FOCAL + CENTRE_X,
                              points[:, 1] / points[:, 2] * FOCAL + CENTRE_Y]).astype(int)
    visible = ((pixels >= 0) & (pixels < [WIDTH, HEIGHT])).all(axis=1)
    return pixels[visible], points[visible], strength[visible]


def make_streets(count):
    scenes, masks = {}, {}
    for seed in range(count):
        rng = np.random.default_rng(seed)
        cars = place_cars(rng)
        masks[seed] = draw_masks(cars)
        pixels, points, strength = scan(cars, rng)
        scenes[seed] = {"labels": [car for car in cars if "bbox" in car], "pixels": pixels, "points": points,
                        "distance": np.linalg.norm(points, axis=1), "strength": strength}
    return scenes, masks
