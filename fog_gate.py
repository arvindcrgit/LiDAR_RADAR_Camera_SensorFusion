# Runs on GitHub after every push: drives the detector through made-up streets
# in thicker and thicker fog, and fails if it finds fewer cars than before.
#
#   python fog_gate.py            check against fog_gate.json
#   python fog_gate.py --update   accept the current result as the new limit
import json
import os
import sys
from pathlib import Path

import numpy as np

from fake_street import make_streets
from fog_on_kitti import count_found, seen_in_fog

LIMITS = Path("fog_gate.json")
STREETS = 6
ALLOWED_LOSS = 1  # one car can flip because of rounding on another computer

# Sensitivity of the Velodyne Puck in our fog recording, from fit_fog.py,
# and of the KITTI lidar at its best, from fog_on_kitti.py
PUCK, KITTI = 0.045, 0.00013
CASES = {"no fog": None,
         "100 m, KITTI lidar": (100, KITTI),
         "34 m, KITTI lidar": (34, KITTI),
         "100 m, Puck": (100, PUCK),
         "50 m, Puck": (50, PUCK),
         "34 m, Puck": (34, PUCK)}


def measure(streets):
    scenes, masks = make_streets(streets)
    found = {}
    for name, fog in CASES.items():
        if fog is None:
            seen = {i: np.ones(len(s["points"]), bool) for i, s in scenes.items()}
        else:
            seen = seen_in_fog(scenes, *fog)
        found[name] = count_found(scenes, masks, seen)
    return found, sum(len(s["labels"]) for s in scenes.values())


def failures(found, limits):
    return [name for name in limits if found[name] < limits[name] - ALLOWED_LOSS]


def report(found, limits, total):
    lines = [f"### Fog check, {total} cars", "",
             "| Visibility | Found | Before | |", "|---|---|---|---|"]
    failed = failures(found, limits)
    for name, before in limits.items():
        lines.append(f"| {name} | {found[name]} | {before} | {'**worse**' if name in failed else 'ok'} |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    found, total = measure(STREETS)
    if "--update" in sys.argv:
        LIMITS.write_text(json.dumps(found, indent=2) + "\n")
        print(f"New limits saved in {LIMITS}")

    limits = json.loads(LIMITS.read_text())
    text = report(found, limits, total)
    print(text)
    if "GITHUB_STEP_SUMMARY" in os.environ:
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as f:
            f.write(text)

    failed = failures(found, limits)
    if failed:
        sys.exit("The detector got worse: " + "; ".join(failed))
