# Lidar and camera car detection in fog

[![CI](https://github.com/arvindcrgit/lidar-camera-fusion-in-fog/actions/workflows/ci.yml/badge.svg)](https://github.com/arvindcrgit/lidar-camera-fusion-in-fog/actions/workflows/ci.yml)

How many cars does a camera and lidar detector still locate when fog comes in?

I measured what real fog does to three sensors, turned the measurement into a small fog model, and used that model to put fog into KITTI street scenes. A CI check now fails when a code change makes the detector worse in fog.

This started as a hands-on project in the Lidar and Radar Systems course at RWU (Ravensburg-Weingarten University). The fog model, the fog tests on KITTI and the CI check are my additions.

![Cars located in one KITTI street as simulated fog gets thicker](docs/fog_animation.gif)

## Results

**Real fog, measured.** The same scene recorded in clear air and in fog, 500 frames each.

| Sensor | Points | Range | Signal strength |
|---|---|---|---|
| Velodyne Puck lidar | -17% (-41% beyond 2 m) | 24.3 → 11.8 m | -7% |
| Blickfeld lidar | -12% | 25.7 → 19.2 m | -85% |
| Radar | -4% | 36 → 35 m | -1% |

Range is the distance that 99% of the points stay within. The -7% for the Velodyne looks harmless because of its many strong points closer than 2 m. Beyond 2 m, its signal is 71% weaker. The fitted model gives a visibility of about 34 m.

**Clear weather on KITTI.** YOLO26 finds the cars in the picture, and the lidar points inside each mask give the distance. Masks also catch points from the background, so I filter those out. On 60 scenes I had not used while building the filter (204 cars):

| Filter | Located | Within 0.5 m | Mean distance error |
|---|---|---|---|
| None | 188 | 149 | 2.24 m |
| Points near the median distance | 193 | 175 | 0.85 m |
| Inner part of the mask, largest group | **197** | **183** | **0.66 m** |

**Simulated fog on KITTI.** Cars located correctly, on the 20 course scenes. KITTI labels 98 cars there, and YOLO finds 79 of them in clear pictures. The table counts only these 79. Without fog, 72 of them are located.

| Visibility | Camera and lidar in fog | Only the camera in fog |
|---|---|---|
| 100 m | 47 to 66 | 71 |
| 50 m | 31 to 61 | 63 |
| 34 m | 18 to 57 | 57 |
| 20 m | 14 to 36 | 36 |

The low number assumes a lidar as sensitive as the Puck I measured. The high number assumes the most sensitive lidar that still fits the KITTI data. From 75 m visibility upwards, the lidar loses more cars than the camera, even in its best case.

## How the fog model works

Fog weakens light a little on every metre. Lidar light travels to the car and back, so it is weakened twice:

    received = strength / R² · exp(-2 · α · R)

The point is lost when `received` drops below what the sensor can detect. The Blickfeld recordings give α = 0.087 per metre, and the Velodyne recordings give the detection limit. The camera only sees light going one way, so its pictures fade with `exp(-α · R)`.

## The fog check in CI

`fog_gate.py` runs the box matching, the filter and the distance step on made-up street scenes, with and without fog. It needs no dataset and no GPU. If fewer cars are located than `fog_gate.json` allows, the build fails.

I tested it by swapping car width and length on purpose. Every fog level dropped below its limit and the build turned red. YOLO itself is not part of this check.

## Run it

```bash
python3 -m venv ~/lrs-env
source ~/lrs-env/bin/activate
pip install numpy matplotlib opencv-python ultralytics pytest

python -m pytest
python fog_gate.py
```

These two need no data. The rest does:

- `data/kitti`: KITTI object data, with `data_object_image_2`, `data_object_velodyne`, `data_object_calib` and `data_object_label_2`
- `data/rwu`: the RWU fog recordings, which are course material and not included

```bash
python save_results.py             # clear weather, results/task2
python fog_analysis.py             # real fog, results/task1
python fit_fog.py                  # fits the fog model
python foggy_camera.py             # fog in the pictures
python fog_on_kitti.py             # detector in fog, results/fog
python download_extra_scenes.py    # 60 more KITTI scenes
python compare_filters.py          # filter comparison
python make_animation.py           # one scene driving into the fog
```

## What to keep in mind

- The street fog is simulated. Only the RWU recordings contain real fog.
- The camera fog has not been compared with real foggy pictures.
- The fog model comes from one recording with one fog density. Its detection limit was tuned on that same recording.
- The model removes lidar points but does not add the false ones that fog reflects back.
- The fog results use 20 scenes, so small differences mean little.

## Data

Street scenes are from the [KITTI Vision Benchmark Suite](https://www.cvlibs.net/datasets/kitti/) (Geiger, Lenz and Urtasun, CVPR 2012), licensed CC BY-NC-SA 3.0. The fog recordings are from RWU and Prof. Stefan Elser's course.
