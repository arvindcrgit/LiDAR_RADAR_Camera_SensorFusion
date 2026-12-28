# Boxes are [x_min, y_min, x_max, y_max] in pixels.
import numpy as np


def mask_to_box(mask):
    ys, xs = np.where(mask > 0.5)
    if len(xs) == 0:
        return None
    return np.array([xs.min(), ys.min(), xs.max(), ys.max()], dtype=float)


def iou(box_a, box_b):
    left = max(box_a[0], box_b[0])
    top = max(box_a[1], box_b[1])
    right = min(box_a[2], box_b[2])
    bottom = min(box_a[3], box_b[3])

    # without this, two negative sides would multiply to a positive area
    if right <= left or bottom <= top:
        return 0.0

    intersection = (right - left) * (bottom - top)
    area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
    area_b = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])

    # the shared part is in both areas, so take it out once
    return intersection / (area_a + area_b - intersection)


# I used to match by distance only, which mixed up cars that were
# equally far away on opposite sides of the road.
def find_best_match(detected_box, gt_cars, min_iou=0.5):
    best_car = None
    best_iou = 0.0

    for car in gt_cars:
        overlap = iou(detected_box, car["bbox"])
        if overlap > best_iou:
            best_iou = overlap
            best_car = car

    # YOLO also finds cars that KITTI never labelled, those should stay unmatched
    if best_iou >= min_iou:
        return best_car
    return None