# At what visibility does the car detector stop working?
# Puts the fog from fit_fog.py into the KITTI scans. Run foggy_camera.py first,
# it does the same for the pictures.
import csv
import json
import pickle
import struct
from pathlib import Path

import numpy as np

from bleed_out import on_inner_part, remove_bleed_out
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
def is_found(points, inner, car):
    if len(points) < MIN_POINTS:
        return False
    kept = points[remove_bleed_out(points, inner)]
    if len(kept) == 0:
        return False
    return check_points_in_box(kept, car["dimensions"], car["location"], car["rotation_y"]).mean() > 0.5


def load_scenes(data=DATA):
    scenes = {}
    for path in sorted((data / "data_object_image_2/training/image_2").glob("*.png")):
        frame = path.stem
        with open(path, "rb") as f:
            width, height = struct.unpack(">II", f.read(24)[16:])  # PNG header
        calib = read_kitti_calib(data / f"data_object_calib/training/calib/{frame}.txt")
        pixels, points, strength = project_lidar_to_camera_3d(
            data / f"data_object_velodyne/training/velodyne/{frame}.bin", calib, width, height, True)
        scenes[frame] = {
            "width": width,
            "labels": read_kitti_labels(data / f"data_object_label_2/training/label_2/{frame}.txt"),
            "pixels": pixels.astype(int),
            "points": points,
            "distance": np.linalg.norm(points, axis=1),
            "strength": strength * 255,  # KITTI stores 0 to 1, our Velodyne 0 to 255
        }
    return scenes


def load_clear_masks(path="saved_car_masks.pkl"):
    with open(path, "rb") as f:
        return {Path(name).stem: [m > 0.5 for m in masks] for name, masks in pickle.load(f).items()}


def load_foggy_masks(scenes):
    with open("saved_fog_masks.pkl", "rb") as f:
        packed = pickle.load(f)
    return {visibility: {frame: [np.unpackbits(m, axis=1, count=scenes[frame]["width"]).astype(bool) for m in masks]
                         for frame, masks in frames.items()}
            for visibility, frames in packed.items()}


# The fair question is what fog does to cars YOLO can see at all,
# so keep only the labels it finds in the clear pictures.
def keep_visible_labels(scenes, clear):
    for frame, scene in scenes.items():
        boxes = [mask_to_box(m) for m in clear.get(frame, [])]
        matches = [find_best_match(b, scene["labels"]) for b in boxes if b is not None]
        visible = {id(car) for car in matches if car is not None}
        scene["labels"] = [car for car in scene["labels"] if id(car) in visible]


# Every labelled car counts once, even if YOLO marks it twice
def count_found(scenes, masks, seen):
    found = 0
    for frame, scene in scenes.items():
        columns, rows = scene["pixels"].T
        cars = set()
        for mask in masks.get(frame, []):
            box = mask_to_box(mask)
            car = find_best_match(box, scene["labels"]) if box is not None else None
            if car is None:
                continue
            use = mask[rows, columns] & seen[frame]
            if is_found(scene["points"][use], on_inner_part(mask, rows, columns)[use], car):
                cars.add(id(car))
        found += len(cars)
    return found


def seen_in_fog(scenes, visibility_m, threshold):
    return {frame: survives_fog(s["distance"], s["strength"], attenuation(visibility_m), threshold)
            for frame, s in scenes.items()}


def plot(rows, clear, total):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x = [r["visibility_m"] for r in rows]
    weak = [100 * r["both_like_puck"] / total for r in rows]
    strong = [100 * r["both_most_sensitive"] / total for r in rows]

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
    scenes = load_scenes()
    clear_masks, foggy_masks = load_clear_masks(), load_foggy_masks(scenes)
    keep_visible_labels(scenes, clear_masks)
    total = sum(len(s["labels"]) for s in scenes.values())
    everything = {frame: np.ones(len(s["points"]), bool) for frame, s in scenes.items()}

    # We don't know how sensitive KITTI's lidar would be in fog, so try both ends:
    # as weak as our Puck, or able to see the faintest echoes in the KITTI data.
    weak = json.loads(FOG_MODEL.read_text())["threshold"]
    light = np.concatenate([received_light(s["distance"], s["strength"], 0) for s in scenes.values()])
    strong = np.percentile(light, 1)

    clear = count_found(scenes, clear_masks, everything)
    rows = []
    for v in VISIBILITY:
        seen_weak = seen_in_fog(scenes, v, weak)
        seen_strong = seen_in_fog(scenes, v, strong)
        rows.append({
            "visibility_m": v,
            "camera_only": count_found(scenes, foggy_masks[v], everything),
            "lidar_only_like_puck": count_found(scenes, clear_masks, seen_weak),
            "lidar_only_most_sensitive": count_found(scenes, clear_masks, seen_strong),
            "both_like_puck": count_found(scenes, foggy_masks[v], seen_weak),
            "both_most_sensitive": count_found(scenes, foggy_masks[v], seen_strong),
        })

    print(f"{total} cars, {clear} located correctly without fog\n")
    print("Cars located when fog hits ...")
    print(f"{'visibility':>10}{'camera only':>13}{'lidar only':>14}{'both':>13}")
    for r in rows:
        lidar = f"{r['lidar_only_like_puck']} to {r['lidar_only_most_sensitive']}"
        both = f"{r['both_like_puck']} to {r['both_most_sensitive']}"
        print(f"{r['visibility_m']:>8} m{r['camera_only']:>13}{lidar:>14}{both:>13}")

    with open(OUT / "detector_in_fog.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    plot(rows, clear, total)
    print(f"\nSaved in {OUT}")
