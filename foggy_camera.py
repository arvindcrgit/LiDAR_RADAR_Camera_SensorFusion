# Puts fog into the KITTI camera pictures and runs YOLO on them.
import pickle
from pathlib import Path

import cv2
import numpy as np

from fog_model import attenuation
from task2_step4_gt_evaluate import project_lidar_to_camera_3d, read_kitti_calib

DATA = Path("data/kitti")
OUT = Path("results/fog/pictures")
VISIBILITY = [20, 34, 50, 75, 100, 150, 200, 300]
SKY_DISTANCE = 500
FOG_COLOUR = 210  # light grey, like an overcast sky


# Fog needs a distance for every pixel, but the lidar only hits some of them.
# The gaps take the distance of the closest pixel that was hit.
def fill_depth(pixels, distance, height, width):
    depth = np.full((height, width), np.inf, np.float32)
    columns, rows = pixels.astype(int).T
    np.minimum.at(depth, (rows, columns), distance)

    empty = np.isinf(depth).astype(np.uint8)
    _, nearest = cv2.distanceTransformWithLabels(empty, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    lookup = np.zeros(nearest.max() + 1, np.float32)
    lookup[nearest[empty == 0]] = depth[empty == 0]
    filled = lookup[nearest]

    # the laser goes through car windows, this closes the far away holes it leaves
    filled = cv2.morphologyEx(filled, cv2.MORPH_OPEN, np.ones((21, 21), np.uint8))

    # The lidar doesn't look up. Continue each column with what it saw last,
    # averaged sideways so trees and houses don't get hard edges.
    top = int(np.percentile(rows, 0.5)) + 5
    last_seen = cv2.GaussianBlur(filled[top:top + 1], (0, 0), 40)
    fade = np.linspace(0, 1, 30, dtype=np.float32)[:, None]
    start = max(top - 30, 0)
    filled[:start] = last_seen
    band = filled[start:top]
    band[:] = last_seen + (filled[top] - last_seen) * fade[-len(band):]
    return cv2.GaussianBlur(filled, (0, 0), 3)


# Bright, not reddish and connected to the top edge is almost always sky.
# White walls would match the colour too, but most of them don't touch the edge.
def find_sky(image, last_row):
    blue, _, red = cv2.split(image.astype(np.int16))
    sky = ((blue > 170) & (blue >= red - 5)).astype(np.uint8)
    sky[last_row:] = 0
    sky = cv2.morphologyEx(sky, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    _, areas = cv2.connectedComponents(sky)
    sky = (sky == 1) & np.isin(areas, np.unique(areas[0]))
    return cv2.GaussianBlur(sky.astype(np.float32), (0, 0), 2)


# The light of the scene fades and the grey of the fog takes its place.
# Only one way this time: the camera sends nothing out.
def add_fog(image, depth, alpha):
    left = np.exp(-alpha * depth)[..., None]
    return (image * left + FOG_COLOUR * (1 - left)).round().astype(np.uint8)


def find_cars(model, image):
    height, width = image.shape[:2]
    result = model(image, verbose=False)[0]
    if result.masks is None:
        return []
    # packed into bits, otherwise the file gets 360 MB big
    return [np.packbits(cv2.resize(mask.cpu().numpy(), (width, height), interpolation=cv2.INTER_NEAREST) > 0.5, axis=1)
            for mask, box in zip(result.masks.data, result.boxes) if int(box.cls[0]) == 2]


if __name__ == "__main__":
    from ultralytics import YOLO

    OUT.mkdir(parents=True, exist_ok=True)
    model = YOLO("yolo26m-seg.pt")
    masks = {visibility: {} for visibility in VISIBILITY}

    for path in sorted((DATA / "data_object_image_2/training/image_2").glob("*.png")):
        frame = path.stem
        image = cv2.imread(str(path))
        height, width = image.shape[:2]
        calib = read_kitti_calib(DATA / f"data_object_calib/training/calib/{frame}.txt")
        pixels, points = project_lidar_to_camera_3d(
            DATA / f"data_object_velodyne/training/velodyne/{frame}.bin", calib, width, height)
        depth = fill_depth(pixels, np.linalg.norm(points, axis=1), height, width)
        sky = find_sky(image, height // 3)
        depth = depth * (1 - sky) + SKY_DISTANCE * sky

        for visibility in VISIBILITY:
            foggy = add_fog(image, depth, attenuation(visibility))
            cv2.imwrite(str(OUT / f"{frame}_{visibility:03d}m.jpg"), foggy)
            masks[visibility][frame] = find_cars(model, foggy)
        print(frame, [len(masks[v][frame]) for v in VISIBILITY], flush=True)

    with open("saved_fog_masks.pkl", "wb") as f:
        pickle.dump(masks, f)
    print("Pictures saved in", OUT)
