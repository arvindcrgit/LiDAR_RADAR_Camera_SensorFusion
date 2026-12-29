# Lidar and camera car detection in fog

[![CI](https://github.com/arvindcrgit/lidar-camera-fusion-in-fog/actions/workflows/ci.yml/badge.svg)](https://github.com/arvindcrgit/lidar-camera-fusion-in-fog/actions/workflows/ci.yml)

How many cars does a camera and lidar detector still locate when fog comes in?

I measured what real fog does to three sensors, turned the measurement into a small fog model, and used that model to put fog into KITTI street scenes. A CI check now fails when a code change makes the detector worse in fog.

This started as a hands-on project in the Lidar and Radar Systems course at RWU (Ravensburg-Weingarten University). The fog model, the fog tests on KITTI and the CI check are my additions.

![Cars located in one KITTI street as simulated fog gets thicker](docs/fog_animation.gif)

Top: the camera picture. Bottom: the lidar points from above. The animation assumes a lidar as sensitive as the Velodyne Puck I measured, which is the worse of my two cases.

## How it works

```mermaid
flowchart LR
    A[Real fog recordings] --> B[Fog model]
    B --> C[Foggy KITTI pictures<br/>and lidar scans]
    C --> D[YOLO marks the cars]
    C --> E[Lidar points projected<br/>into the picture]
    D --> F[Lidar points of each car]
    E --> F
    F --> G[Background points removed]
    G --> H[3D position and distance]
```

1. YOLO26 marks the pixels of every car in the camera picture.
2. The KITTI calibration tells which pixel each lidar point belongs to. The points inside a mask belong to that car.
3. A filter removes points that hit the background instead of the car.
4. The 5th percentile of the remaining points gives the distance.
5. The KITTI labels are only used at the end, to check the result.

## Results

### Real fog, measured

The same room at RWU, recorded in clear air and again after a fog machine had filled it, 500 frames each.

| Sensor | Points | Range | Signal strength |
|---|---|---|---|
| Velodyne Puck lidar | -17% (-41% beyond 2 m) | 24.3 → 11.8 m | -7% |
| Blickfeld lidar | -12% | 25.7 → 19.2 m | -85% |
| Radar | -4% | 36.0 → 35.0 m | -1% |

Range is the distance that 99% of the points stay within. The -7% for the Velodyne looks harmless because of its many strong points closer than 2 m. Beyond 2 m, its signal is 71% weaker. The fitted model gives a visibility of about 34 m.

The radar hardly notices the fog because its waves are millimetres long, hundreds of times longer than a fog droplet is wide. The lidar light has a wavelength of only 0.0009 mm, so the droplets scatter it strongly.

![Points per metre for each sensor, in clear air and in fog](docs/points_by_distance.png)

The Velodyne sees nothing beyond 17 m in the fog. The radar curves stay together.

![Echo strength per metre for each sensor, in clear air and in fog](docs/strength_by_distance.png)

The Blickfeld keeps most of its points, but their echoes are much weaker.

### Clear weather on KITTI

The 20 course scenes contain 98 labelled cars. YOLO finds 79 of them.

| Of these 79 cars | |
|---|---|
| Located correctly in 3D | 72 |
| Distance error, median | 0.11 m |
| Distance error, mean | 0.60 m |
| Lidar points really on the car, before the filter | 76% |
| Lidar points really on the car, after the filter | 91% |

A car counts as located when at least 5 lidar points fall into its mask and more than half of the filtered points lie inside the labelled 3D box. The mean error is much larger than the median because of ten cars that are more than 0.5 m off, some by several metres. Nine of them are largely hidden or cut off by the edge of the picture.

I built the filter on those 20 scenes, so I also tested it on 60 others (204 cars):

| Filter | Located | Within 0.5 m | Mean distance error |
|---|---|---|---|
| None | 188 | 149 | 2.24 m |
| Points near the median distance | 193 | 175 | 0.85 m |
| Inner part of the mask, largest group | **197** | **183** | **0.66 m** |

![Lidar points on a car before and after filtering](docs/bleed_out_006374.png)

One of the course scenes. Blue points are on the car, orange points hit something else.

### Simulated fog on KITTI

How many of the 79 cars are still located. Without fog it is 72.

| Visibility | Both in fog | Only the camera | Only the lidar |
|---|---|---|---|
| 100 m | 47 to 66 | 71 | 47 to 67 |
| 75 m | 42 to 65 | 69 | 42 to 66 |
| 50 m | 31 to 61 | 63 | 31 to 63 |
| 34 m | 18 to 57 | 57 | 19 to 61 |
| 20 m | 14 to 36 | 36 | 15 to 47 |

The low number assumes a lidar as sensitive as the Puck I measured. The high number assumes the most sensitive lidar that still fits the KITTI data. From 75 m visibility upwards, the lidar loses more cars than the camera, even in its best case. In thicker fog it depends on how sensitive the lidar is.

![Share of cars located at different visibilities](docs/detector_in_fog.png)

The shaded area is what I don't know about the KITTI lidar.

## How the fog model works

Fog weakens light a little on every metre. Lidar light travels to the car and back, so it is weakened twice:

    received = strength / R² · exp(-2 · α · R)

The point is lost when `received` drops below what the sensor can detect. The Blickfeld recordings give α = 0.087 per metre, and the Velodyne recordings give the detection limit. Added up over every metre, the prediction misses the real fog recording by 11% of the points that the fog removed. The camera only sees light going one way, so its pictures fade with `exp(-α · R)`.

![Velodyne points per metre: measured in clear air, measured in fog, and predicted](docs/model_vs_measured.png)

The dashed line is what the model makes of the clear recording. Its detection limit was tuned to match the fog recording.

## The fog check in CI

`fog_gate.py` runs the box matching, the filter and the 3D box test on made-up street scenes, with and without fog. It needs no dataset and no GPU. If a case locates more than one car less than `fog_gate.json` says, the build fails.

I tested it by swapping car width and length on purpose. The located cars fell from 28 to 14 without fog, and every fog level got worse too. The build turned red. YOLO itself is not part of this check.

## Run it

```bash
git clone https://github.com/arvindcrgit/lidar-camera-fusion-in-fog.git
cd lidar-camera-fusion-in-fog
python3 -m venv ~/lrs-env
source ~/lrs-env/bin/activate
pip install numpy matplotlib opencv-python ultralytics pytest

python -m pytest
python fog_gate.py
```

The last two need no data. The rest does:

- `data/kitti`: KITTI object data, with `data_object_image_2`, `data_object_velodyne`, `data_object_calib` and `data_object_label_2`
- `data/rwu`: the RWU fog recordings, which are course material and not included

Run them in this order, because later scripts use the results of earlier ones:

```bash
python fog_analysis.py                  # real fog, results/task1
python fit_fog.py                       # fits the fog model
python task2_step1_yolodetection.py     # YOLO masks for the KITTI pictures
python save_results.py                  # clear weather, results/task2
python foggy_camera.py                  # fog in the pictures, runs YOLO again
python fog_on_kitti.py                  # detector in fog, results/fog
python make_animation.py                # one scene driving into the fog
python download_extra_scenes.py         # 60 more KITTI scenes
python compare_filters.py               # filter comparison
```

## Where to find what

| File | What it does |
|---|---|
| `fog_analysis.py` | Compares the three sensors in clear air and fog |
| `fit_fog.py`, `fog_model.py` | Fit the fog model, and hold its formulas |
| `task2_step1_yolodetection.py` | Finds the cars with YOLO and saves their masks |
| `task2_step2_...`, `task2_step3_...` | Draw the projected lidar points, and save the points of each car |
| `task2_step4_gt_evaluate.py` | Projection, reading the labels, and the 3D box test |
| `matching.py`, `bleed_out.py`, `distance.py` | Match cars with labels, remove background points, measure distance |
| `save_results.py` | The full evaluation in clear weather |
| `foggy_camera.py`, `fog_on_kitti.py` | Put fog into pictures and lidar scans, and test the detector |
| `fake_street.py`, `fog_gate.py` | The fog check for CI |

## What to keep in mind

- The street fog is simulated. Only the RWU recordings contain real fog, and that came from a fog machine.
- The 72 of 79 leaves out the 19 labelled cars that YOLO did not find.
- The camera fog has not been compared with real foggy pictures.
- The fog model comes from one recording with one fog density. Its detection limit was tuned on that same recording.
- The model removes lidar points but does not add the false ones that fog reflects back.
- The fog results use 20 scenes, so small differences mean little.

## Data

Street scenes are from the [KITTI Vision Benchmark Suite](https://www.cvlibs.net/datasets/kitti/) (Geiger, Lenz and Urtasun, CVPR 2012), licensed CC BY-NC-SA 3.0. The animation and the before and after picture are made from KITTI scenes, so the same licence applies to them. The fog recordings are from RWU and Prof. Stefan Elser's course.
