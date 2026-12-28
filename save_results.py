# Saves pictures and numbers worth keeping into results/task2/.
# Run task2_step1_yolodetection.py first, it creates the masks.
import csv
import pickle
from pathlib import Path

import cv2
import numpy as np

from distance import measured_distance, nearest_edge_distance
from matching import find_best_match, mask_to_box
from task2_step4_gt_evaluate import (
    check_points_in_box, project_lidar_to_camera_3d, read_kitti_calib, read_kitti_labels)

DATA = Path("data/kitti")
OUT = Path("results/task2")

# OpenCV wants blue, green, red. Blue and orange also work for colour-blind people.
INSIDE = (255, 160, 40)
OUTSIDE = (0, 110, 255)


# same limits as in step 4: half a car's width, height and length around the median
def remove_bleed_out(points):
    distance = np.abs(points - np.median(points, axis=0))
    return (distance < [1.5, 1.0, 3.0]).all(axis=1)


def add_title(image, text):
    bar = np.full((44, image.shape[1], 3), 25, np.uint8)
    cv2.putText(bar, text, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2, cv2.LINE_AA)
    return np.vstack([bar, image])


def draw(image, pixels, inside):
    for (u, v), ok in zip(pixels, inside):
        cv2.circle(image, (int(u), int(v)), 2, INSIDE if ok else OUTSIDE, -1, cv2.LINE_AA)


def process_frame(image_path, masks):
    frame = image_path.stem
    image = cv2.imread(str(image_path))
    height, width = image.shape[:2]
    calib = read_kitti_calib(DATA / f"data_object_calib/training/calib/{frame}.txt")
    labels = read_kitti_labels(DATA / f"data_object_label_2/training/label_2/{frame}.txt")
    pixels, points = project_lidar_to_camera_3d(
        DATA / f"data_object_velodyne/training/velodyne/{frame}.bin", calib, width, height)
    columns, rows = pixels.astype(int).T

    before, after = image.copy(), image.copy()
    cars = []
    for mask in masks:
        on_car = mask[rows, columns] > 0.5
        box = mask_to_box(mask)
        car = find_best_match(box, labels) if box is not None else None
        if car is None or not on_car.any():
            continue

        car_points, car_pixels = points[on_car], pixels[on_car]
        inside = check_points_in_box(car_points, car["dimensions"], car["location"], car["rotation_y"])
        keep = remove_bleed_out(car_points)
        if not keep.any():
            continue

        draw(before, car_pixels, inside)
        draw(after, car_pixels[keep], inside[keep])
        measured = measured_distance(car_points[keep])
        true = nearest_edge_distance(car["dimensions"], car["location"], car["rotation_y"])
        cars.append({
            "frame": frame,
            "true_distance_m": round(float(true), 2),
            "measured_distance_m": round(float(measured), 2),
            "error_m": round(float(measured - true), 2),
            "points_before": len(inside),
            "inside_before": round(float(inside.mean()), 3),
            "points_after": int(keep.sum()),
            "inside_after": round(float(inside[keep].mean()), 3),
        })

    if cars:
        cv2.imwrite(str(OUT / f"{frame}.png"), np.vstack([
            add_title(before, "Before filtering    blue = on the car, orange = bleed-out"),
            add_title(after, "After filtering"),
        ]))
    return cars


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    with open("saved_car_masks.pkl", "rb") as f:
        all_masks = {Path(path).stem: masks for path, masks in pickle.load(f).items()}

    cars = []
    for image_path in sorted((DATA / "data_object_image_2/training/image_2").glob("*.png")):
        cars += process_frame(image_path, all_masks.get(image_path.stem, []))

    with open(OUT / "cars.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=cars[0].keys())
        writer.writeheader()
        writer.writerows(cars)

    before = np.mean([c["inside_before"] for c in cars])
    after = np.mean([c["inside_after"] for c in cars])
    errors = np.abs([c["error_m"] for c in cars])
    summary = (f"Cars: {len(cars)}\n"
               f"Average share of points on the car before filtering: {before:.1%}\n"
               f"Average share of points on the car after filtering:  {after:.1%}\n"
               f"Distance error, typical car (median): {np.median(errors):.2f} m\n"
               f"Distance error, average:              {errors.mean():.2f} m\n"
               f"Cars within 0.5 m: {np.sum(errors <= 0.5)} of {len(errors)}\n")
    (OUT / "summary.txt").write_text(summary)
    print(summary + f"Saved in {OUT}")
