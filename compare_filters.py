# Does the new bleed-out filter really work better than the first one?
# Tested on the 20 course scenes and on 60 others it was not tuned for.
import pickle
from pathlib import Path

import numpy as np

from bleed_out import around_median, on_inner_part, remove_bleed_out
from distance import measured_distance, nearest_edge_distance
from fog_on_kitti import MIN_POINTS, keep_visible_labels, load_clear_masks, load_scenes
from matching import find_best_match, mask_to_box
from task2_step4_gt_evaluate import check_points_in_box

SETS = {"course scenes": (Path("data/kitti"), Path("saved_car_masks.pkl")),
        "other scenes": (Path("data/kitti_extra"), Path("saved_extra_masks.pkl"))}
FILTERS = {"no filter": lambda points, inner: np.ones(len(points), bool),
           "around median": around_median,
           "inner part + group": remove_bleed_out}


def run_yolo(data, masks_file):
    from task2_step1_yolodetection import process_kitti_image_folder
    masks = process_kitti_image_folder(data / "data_object_image_2/training/image_2")
    masks = {path: [m > 0.5 for m in found] for path, found in masks.items()}  # 4x smaller file
    with open(masks_file, "wb") as f:
        pickle.dump(masks, f)


def collect_cars(scenes, masks):
    cars = []
    for frame, scene in scenes.items():
        columns, rows = scene["pixels"].T
        done = set()
        for mask in masks.get(frame, []):
            box = mask_to_box(mask)
            car = find_best_match(box, scene["labels"]) if box is not None else None
            if car is None or id(car) in done:
                continue
            done.add(id(car))
            on_car = mask[rows, columns]
            cars.append((scene["points"][on_car], on_inner_part(mask, rows, columns)[on_car], car))
    return cars


def score(cars, bleed_out_filter):
    located, errors = 0, []
    for points, inner, car in cars:
        if len(points) < MIN_POINTS:
            continue
        kept = points[bleed_out_filter(points, inner)]
        if len(kept) == 0:
            continue
        box = car["dimensions"], car["location"], car["rotation_y"]
        located += check_points_in_box(kept, *box).mean() > 0.5
        errors.append(abs(measured_distance(kept) - nearest_edge_distance(*box)))
    errors = np.array(errors)
    return located, np.sum(errors <= 0.5), np.mean(errors)


if __name__ == "__main__":
    for name, (data, masks_file) in SETS.items():
        if not data.exists():
            print(f"\nSkipping {name}, run download_extra_scenes.py first")
            continue
        if not masks_file.exists():
            run_yolo(data, masks_file)
        scenes, masks = load_scenes(data), load_clear_masks(masks_file)
        keep_visible_labels(scenes, masks)
        cars = collect_cars(scenes, masks)

        print(f"\n{name}: {len(cars)} cars")
        print(f"{'filter':<20}{'located':>9}{'within 0.5 m':>14}{'mean error':>12}")
        for label, bleed_out_filter in FILTERS.items():
            located, close, error = score(cars, bleed_out_filter)
            print(f"{label:<20}{located:>9}{close:>14}{error:>10.2f} m")
