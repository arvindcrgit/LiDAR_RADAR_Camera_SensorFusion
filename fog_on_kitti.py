# At what visibility does the car detector stop working?
# Puts the fog from fit_fog.py into the KITTI scans. The camera images stay
# clear, so this only shows what fog does to the lidar half.
import csv
import json
import pickle
from pathlib import Path

import numpy as np

from bleed_out import remove_bleed_out
from fog_model import attenuation, received_light, survives_fog
from matching import find_best_match, mask_to_box
from task2_step4_gt_evaluate import (
    check_points_in_box, project_lidar_to_camera_3d, read_kitti_calib, read_kitti_labels)

DATA = Path("data/kitti")
OUT = Path("results/fog")
FOG_MODEL = Path("results/task1/fog_model.json")
VISIBILITY = [20, 34, 50, 75, 100, 150, 200, 300]  # metres, 34 is the fog in our room
MIN_POINTS = 5


# Found means: most of the points we kept really are on that car
def is_found(points, car):
    if len(points) < MIN_POINTS:
        return False
    kept = points[remove_bleed_out(points)]
    if len(kept) == 0:
        return False
    return check_points_in_box(kept, car["dimensions"], car["location"], car["rotation_y"]).mean() > 0.5


def load_cars():
    with open("saved_car_masks.pkl", "rb") as f:
        all_masks = {Path(path).stem: masks for path, masks in pickle.load(f).items()}

    cars, light = [], []
    for frame, masks in all_masks.items():
        if not masks:
            continue
        height, width = masks[0].shape
        calib = read_kitti_calib(DATA / f"data_object_calib/training/calib/{frame}.txt")
        labels = read_kitti_labels(DATA / f"data_object_label_2/training/label_2/{frame}.txt")
        pixels, points, strength = project_lidar_to_camera_3d(
            DATA / f"data_object_velodyne/training/velodyne/{frame}.bin", calib, width, height, True)
        columns, rows = pixels.astype(int).T
        distance = np.linalg.norm(points, axis=1)
        strength = strength * 255  # KITTI stores 0 to 1, our Velodyne 0 to 255
        light.append(received_light(distance, strength, 0))

        for mask in masks:
            box = mask_to_box(mask)
            car = find_best_match(box, labels) if box is not None else None
            if car is not None:
                on_car = mask[rows, columns] > 0.5
                cars.append((points[on_car], distance[on_car], strength[on_car], car))
    return cars, np.concatenate(light)


def count_found(cars, visibility_m, threshold):
    alpha = attenuation(visibility_m)
    return sum(is_found(points[survives_fog(distance, strength, alpha, threshold)], car)
               for points, distance, strength, car in cars)


def plot(rows, clear, total):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x = [r[0] for r in rows]
    weak = [100 * r[1] / total for r in rows]
    strong = [100 * r[2] / total for r in rows]

    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.axhline(100 * clear / total, color="#666666", lw=1, ls=(0, (4, 3)))
    ax.text(20, 100 * clear / total + 1.5, "No fog", color="#666666", va="bottom")
    ax.fill_between(x, weak, strong, color="#257de0", alpha=0.1, lw=0)
    ax.plot(x, strong, color="#257de0", lw=2, marker="o", ms=6, label="KITTI lidar at its most sensitive")
    ax.plot(x, weak, color="#f47230", lw=2, marker="o", ms=6, label="Lidar as sensitive as our Velodyne Puck")
    ax.set_xscale("log")
    ax.set_xticks(x, [str(v) for v in x])
    ax.minorticks_off()
    ax.set_ylim(0, 105)
    ax.set_xlabel("Visibility (m), thicker fog to the left", color="#666666")
    ax.set_ylabel("Cars located correctly (%)", color="#666666")
    ax.grid(axis="y", color="#e7e7e7", lw=0.8)
    ax.tick_params(colors="#666666", length=0)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#c9c9c9")
    ax.legend(frameon=False, loc="lower right")
    ax.set_title("How much fog can the detector take?", loc="left", fontweight="bold", color="#191919")
    fig.tight_layout()
    fig.savefig(OUT / "detector_in_fog.png", dpi=160)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    cars, light = load_cars()

    # We don't know how sensitive KITTI's lidar would be in fog, so try both ends:
    # as weak as our Puck, or able to see the faintest echoes in the KITTI data.
    weak = json.loads(FOG_MODEL.read_text())["threshold"]
    strong = np.percentile(light, 1)

    clear = sum(is_found(points, car) for points, _, _, car in cars)
    rows = [(v, count_found(cars, v, weak), count_found(cars, v, strong)) for v in VISIBILITY]

    print(f"{len(cars)} cars, {clear} located correctly without fog\n")
    print(f"{'visibility':>10}{'like our Puck':>16}{'most sensitive':>17}")
    for v, a, b in rows:
        print(f"{v:>8} m{a:>10} {a / len(cars):>4.0%}{b:>11} {b / len(cars):>4.0%}")

    with open(OUT / "detector_in_fog.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["visibility_m", "found_like_our_puck", "found_most_sensitive", "cars"])
        writer.writerows([*r, len(cars)] for r in rows)
    plot(rows, clear, len(cars))
    print(f"\nSaved in {OUT}")
