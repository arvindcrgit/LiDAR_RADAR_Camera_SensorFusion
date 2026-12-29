# Task 1: what does fog do to each sensor?
# Compares the clear and the foggy recording, frame by frame.
import csv
from pathlib import Path

import numpy as np

DATA = Path("data/rwu/csv")
OUT = Path("results/task1")
RECORDINGS = {"clear": "c_building_pedestrian_clear_anon",
              "fog": "c_building_pedestrian_fog_anon"}

# Column that holds the echo strength. The radar has the Doppler speed in
# column 3, so its strength is one column further.
STRENGTH = {"velodyne": 3, "blickfeld": 3, "radar": 4}

BINS = np.arange(0, 31, 1.0)  # metres
NEAR = 2.0


def read_frame(path):
    # an empty file is a frame without any detection, not an error
    if path.stat().st_size == 0:
        return np.empty((0, 6))
    return np.loadtxt(path, ndmin=2)


def analyse(folder, strength_column):
    files = sorted(folder.glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"No CSV files in {folder}")

    counts, near, far = [], [], []
    points_per_bin = np.zeros(len(BINS) - 1)
    strength_per_bin = np.zeros(len(BINS) - 1)
    strength_sum = 0.0

    for path in files:
        points = read_frame(path)
        distance = np.linalg.norm(points[:, :3], axis=1)
        strength = points[:, strength_column]

        counts.append(len(points))
        near.append(np.sum(distance < NEAR))
        if len(points):
            far.append(np.percentile(distance, 99))
        strength_sum += strength.sum()
        points_per_bin += np.histogram(distance, BINS)[0]
        strength_per_bin += np.histogram(distance, BINS, weights=strength)[0]

    # average strength needs a few points per bin, otherwise it is just noise
    enough = points_per_bin >= 50
    mean_strength = np.full(len(points_per_bin), np.nan)
    mean_strength[enough] = strength_per_bin[enough] / points_per_bin[enough]

    return {
        "frames": len(files),
        "points": np.mean(counts),
        "near": np.mean(near),
        # the Velodyne sees the robot's surroundings within 2 m in any weather,
        # which hides how much it loses further away
        "beyond": np.mean(counts) - np.mean(near),
        # 99th percentile, because a single stray echo would decide the maximum
        "range": np.mean(far) if far else 0.0,
        "strength": strength_sum / max(sum(counts), 1),
        # per frame, so recordings of different length stay comparable
        "points_per_bin": points_per_bin / len(files),
        "strength_per_bin": mean_strength,
    }


def velodyne_lines(folder):
    lines = np.zeros(16)
    files = sorted(folder.glob("*.csv"))
    for path in files:
        points = read_frame(path)
        lines += np.bincount(points[:, 4].astype(int), minlength=16)[:16]
    return lines / len(files)


def change(clear, fog):
    return (fog - clear) / clear if clear else float("nan")


def plot(results, key, title, ylabel, filename):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), facecolor="#ffffff")
    middle = (BINS[:-1] + BINS[1:]) / 2
    for ax, (sensor, r) in zip(axes, results.items()):
        ax.plot(middle, r["clear"][key], color="#257de0", lw=2, label="Clear")
        ax.plot(middle, r["fog"][key], color="#f47230", lw=2, label="Fog")
        ax.set_title(sensor.capitalize(), loc="left", fontsize=12, color="#191919")
        ax.set_xlabel("Distance (m)", color="#666666")
        ax.set_ylim(bottom=0)
        ax.set_xlim(0, BINS[-1])
        ax.set_facecolor("#ffffff")
        ax.grid(axis="y", color="#e7e7e7", lw=0.8)
        ax.tick_params(colors="#666666", length=0)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#c9c9c9")
    axes[0].set_ylabel(ylabel, color="#666666")
    axes[0].legend(frameon=False)
    fig.suptitle(title, x=0.01, ha="left", fontsize=14, fontweight="bold", color="#191919")
    fig.tight_layout()
    fig.savefig(OUT / filename, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    results = {}
    for sensor, column in STRENGTH.items():
        print(f"Reading {sensor} ...", flush=True)
        results[sensor] = {name: analyse(DATA / folder / sensor, column)
                           for name, folder in RECORDINGS.items()}

    rows = []
    for sensor, r in results.items():
        for measure in ("points", "near", "beyond", "range", "strength"):
            clear, fog = r["clear"][measure], r["fog"][measure]
            rows.append([sensor, measure, f"{clear:.2f}", f"{fog:.2f}", f"{change(clear, fog):+.0%}"])

    print(f"\n{'sensor':<11}{'measure':<10}{'clear':>10}{'fog':>10}{'change':>9}")
    for row in rows:
        print(f"{row[0]:<11}{row[1]:<10}{row[2]:>10}{row[3]:>10}{row[4]:>9}")

    print("\nVelodyne points per scan line and frame (line: clear -> fog)")
    clear_lines = velodyne_lines(DATA / RECORDINGS["clear"] / "velodyne")
    fog_lines = velodyne_lines(DATA / RECORDINGS["fog"] / "velodyne")
    for line, (c, f) in enumerate(zip(clear_lines, fog_lines)):
        print(f"{line:>4}: {c:7.0f} -> {f:7.0f}  {change(c, f):+.0%}")

    with open(OUT / "fog_summary.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["sensor", "measure", "clear", "fog", "change"])
        writer.writerows(rows)

    with open(OUT / "by_distance.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["sensor", "from_m", "points_clear", "points_fog", "strength_clear", "strength_fog"])
        for sensor, r in results.items():
            for i, start in enumerate(BINS[:-1]):
                values = [r[name][key][i] for key in ("points_per_bin", "strength_per_bin")
                          for name in ("clear", "fog")]
                writer.writerow([sensor, int(start)] + [f"{v:.2f}" for v in values])

    plot(results, "points_per_bin", "Where each sensor still sees something",
         "Points per frame and metre", "points_by_distance.png")
    plot(results, "strength_per_bin", "How strong the echoes are",
         "Average echo strength (sensor units)", "strength_by_distance.png")
    print(f"\nSaved in {OUT}")
