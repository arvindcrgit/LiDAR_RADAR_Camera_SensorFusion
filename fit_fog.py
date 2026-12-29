# How thick was the fog in the room, and can a simple model predict
# what the Velodyne lost? Run fog_analysis.py first.
import csv
import json

import numpy as np

from fog_analysis import BINS, DATA, OUT, RECORDINGS, read_frame
from fog_model import fit_attenuation, survives_fog, visibility

EVERY = 10  # every 10th frame is plenty, the scene hardly changes


def load_by_distance(sensor):
    with open(OUT / "by_distance.csv") as f:
        rows = [r for r in csv.DictReader(f) if r["sensor"] == sensor]
    return {key: np.array([float(r[key]) for r in rows]) for key in rows[0] if key != "sensor"}


# Only distances where the sensor still sees nearly everything. Further out the
# weak echoes are gone and the average of the rest looks too strong.
def usable_range(points_clear, points_fog, first=3, keep=0.8):
    last = first
    while last < len(points_clear) and points_fog[last] >= keep * points_clear[last] > 0:
        last += 1
    return slice(first, last)


def load_velodyne(folder):
    frames = [read_frame(p) for p in sorted(folder.glob("*.csv"))[::EVERY]]
    points = np.concatenate(frames)
    distance = np.linalg.norm(points[:, :3], axis=1)
    beyond = distance >= 2
    return distance[beyond], points[beyond, 3], len(frames)


def fit_threshold(distance, strength, frames, measured, alpha):
    best = None
    for threshold in np.geomspace(1e-4, 1, 200):
        seen = survives_fog(distance, strength, alpha, threshold)
        predicted = np.histogram(distance[seen], BINS)[0] / frames
        miss = np.abs(predicted - measured)[2:].sum()
        if best is None or miss < best[0]:
            best = miss, threshold, predicted
    return best


def plot(clear, fog, predicted, filename):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 4.8))
    middle = (BINS[:-1] + BINS[1:])[2:] / 2
    ax.plot(middle, clear[2:], color="#257de0", lw=2, label="Clear, measured")
    ax.plot(middle, fog[2:], color="#f47230", lw=2, label="Fog, measured")
    ax.plot(middle, predicted[2:], color="#191919", lw=2, ls=(0, (2, 2)), label="Fog, predicted by the model")
    ax.set_xlabel("Distance (m)", color="#666666")
    ax.set_ylabel("Velodyne points per frame and metre", color="#666666")
    ax.set_xlim(2, BINS[-1])
    ax.set_ylim(bottom=0)
    ax.grid(axis="y", color="#e7e7e7", lw=0.8)
    ax.tick_params(colors="#666666", length=0)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#c9c9c9")
    ax.legend(frameon=False)
    ax.set_title("Can the model predict what the fog takes away?", loc="left", fontweight="bold", color="#191919")
    fig.tight_layout()
    fig.savefig(OUT / filename, dpi=160)


if __name__ == "__main__":
    # The Blickfeld keeps its weak echoes, so it is the better sensor to measure the fog
    b = load_by_distance("blickfeld")
    use = usable_range(b["points_clear"], b["points_fog"])
    distance = b["from_m"][use] + 0.5
    alpha, error = fit_attenuation(distance, b["strength_clear"][use], b["strength_fog"][use],
                                   np.sqrt(b["points_clear"][use]))
    print(f"Fitted from {distance[0]:.1f} to {distance[-1]:.1f} m")
    print(f"Attenuation: {alpha:.3f} +- {error:.3f} per metre")
    print(f"Visibility in the room: {visibility(alpha):.0f} m "
          f"({visibility(alpha + error):.0f} to {visibility(alpha - error):.0f} m)")

    v = load_by_distance("velodyne")
    distance, strength, frames = load_velodyne(DATA / RECORDINGS["clear"] / "velodyne")
    miss, threshold, predicted = fit_threshold(distance, strength, frames, v["points_fog"], alpha)

    lost = (v["points_clear"] - v["points_fog"])[2:].sum()
    print(f"\nVelodyne beyond 2 m, points per frame")
    print(f"  clear:           {v['points_clear'][2:].sum():6.0f}")
    print(f"  fog, measured:   {v['points_fog'][2:].sum():6.0f}")
    print(f"  fog, predicted:  {predicted[2:].sum():6.0f}")
    print(f"  wrong per metre, added up: {miss:.0f} points ({miss / lost:.0%} of what the fog removed)")

    model = {"attenuation": round(float(alpha), 4), "visibility_m": round(float(visibility(alpha)), 1),
             "threshold": round(float(threshold), 5)}
    (OUT / "fog_model.json").write_text(json.dumps(model, indent=2) + "\n")
    print(f"\n{model}")

    plot(v["points_clear"], v["points_fog"], predicted, "model_vs_measured.png")
    print(f"Saved in {OUT}")
