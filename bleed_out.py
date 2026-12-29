import cv2
import numpy as np


# The edge of a YOLO mask is where most of the background gets in,
# so mark the points that are a bit further inside.
def on_inner_part(mask, rows, columns):
    width = np.any(mask, axis=0).sum()
    size = 2 * max(1, round(0.04 * width)) + 1
    inner = cv2.erode(mask.astype(np.uint8), np.ones((size, size), np.uint8))
    return inner[rows, columns] > 0


# Points closer than max_gap belong together. Returns the biggest group.
def largest_group(points, max_gap):
    offset = points[:, None] - points[None]
    close = (offset ** 2).sum(axis=2) < max_gap ** 2
    left = np.ones(len(points), bool)
    best = np.zeros(len(points), bool)
    while left.any():
        group = np.zeros(len(points), bool)
        new = group.copy()
        new[left.argmax()] = True
        while new.any():
            group |= new
            new = close[new].any(axis=0) & ~group
        left &= ~group
        if group.sum() > best.sum():
            best = group
    return best


def remove_bleed_out(points, inner):
    # far away cars can be so small that nothing is left inside
    if inner.sum() < 5:
        inner = np.ones(len(points), bool)
    candidates = np.flatnonzero(inner)
    # the laser beams spread out, so far away points are further apart
    max_gap = 0.4 + 0.02 * np.median(np.linalg.norm(points, axis=1))
    keep = np.zeros(len(points), bool)
    keep[candidates[largest_group(points[candidates], max_gap)]] = True
    return keep


# My first filter: half a car's width, height and length around the median.
# Fails when most of the points are not on the car.
def around_median(points, inner=None):
    distance = np.abs(points - np.median(points, axis=0))
    return (distance < [1.5, 1.0, 3.0]).all(axis=1)
