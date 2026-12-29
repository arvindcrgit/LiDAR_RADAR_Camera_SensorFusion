# Drives one KITTI scene into the fog and shows which cars the detector loses.
# Uses the sensitivity of our own Velodyne Puck, the worse of the two cases.
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from bleed_out import on_inner_part
from fog_on_kitti import (DATA, FOG_MODEL, is_found, keep_visible_labels, load_clear_masks, load_scenes, seen_in_fog)
from fog_model import attenuation
from foggy_camera import SKY_DISTANCE, add_fog, fill_depth, find_cars, find_sky
from matching import find_best_match, mask_to_box

FRAME = "006211"
OUT = Path("results/fog/fog_animation.gif")
WIDTH, CAMERA, MAP, BAR = 1000, 302, 300, 52
METRES = 60  # how far the map shows
BLUE, ORANGE = (37, 125, 224), (244, 114, 48)
INK, GREY, PAPER = (25, 25, 25), (102, 102, 102), (255, 255, 255)


def font(size, bold=False):
    from matplotlib import font_manager
    weight = "bold" if bold else "normal"
    return ImageFont.truetype(font_manager.findfont(font_manager.FontProperties(weight=weight)), size)


# seen from above, driving to the right
def on_map(points):
    scale = WIDTH / METRES
    return np.column_stack([points[:, 2] * scale, MAP / 2 + points[:, 0] * scale])


def car_corners(car):
    _, width, length = car["dimensions"]
    c, s = np.cos(car["rotation_y"]), np.sin(car["rotation_y"])
    x = np.array([1, 1, -1, -1]) * length / 2
    z = np.array([1, -1, -1, 1]) * width / 2
    return np.column_stack([c * x + s * z, np.zeros(4), -s * x + c * z]) + car["location"]


def located_cars(scene, masks, seen):
    columns, rows = scene["pixels"].T
    located = set()
    for mask in masks:
        box = mask_to_box(mask)
        car = find_best_match(box, scene["labels"]) if box is not None else None
        if car is not None:
            use = mask[rows, columns] & seen
            if is_found(scene["points"][use], on_inner_part(mask, rows, columns)[use], car):
                located.add(id(car))
    return located


def draw(image, scene, seen, located, visibility):
    page = Image.new("RGB", (WIDTH, BAR + CAMERA + MAP), PAPER)
    height, width = image.shape[:2]
    page.paste(Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)).resize((WIDTH, CAMERA)), (0, BAR))
    pen = ImageDraw.Draw(page)

    title = "No fog" if visibility is None else f"Visibility {visibility:.0f} m"
    pen.text((14, 11), title, INK, font(24, True))
    pen.text((WIDTH - 14, 11), f"{len(located)} of {len(scene['labels'])} cars located", INK, font(24), anchor="ra")

    # drawn separately, so cars beside the map don't end up in the picture
    street = Image.new("RGB", (WIDTH, MAP), PAPER)
    map_pen = ImageDraw.Draw(street)
    dots = on_map(scene["points"][seen])
    map_pen.point([tuple(dot) for dot in dots], (150, 150, 150))

    for car in scene["labels"]:
        colour = BLUE if id(car) in located else ORANGE
        x1, y1, x2, y2 = car["bbox"] * np.tile([WIDTH / width, CAMERA / height], 2)
        pen.rectangle([x1, y1 + BAR, x2, y2 + BAR], outline=colour, width=3)
        map_pen.polygon([tuple(corner) for corner in on_map(car_corners(car))], outline=colour, width=3)
    page.paste(street, (0, BAR + CAMERA))

    y = BAR + CAMERA + MAP - 28
    pen.rectangle([0, y - 4, WIDTH, y + 28], fill=PAPER)
    x = 14
    for colour, text in ((BLUE, "located"), (ORANGE, "lost")):
        pen.rectangle([x, y + 4, x + 14, y + 18], outline=colour, width=3)
        pen.text((x + 22, y + 1), text, INK, font(15))
        x += 105
    pen.text((WIDTH - 14, y + 1), "KITTI scene, simulated fog. Below: lidar points from above", GREY, font(15), anchor="ra")
    return page


if __name__ == "__main__":
    from ultralytics import YOLO

    model = YOLO("yolo26m-seg.pt")
    scenes, clear_masks = load_scenes(), load_clear_masks()
    keep_visible_labels(scenes, clear_masks)
    scene = scenes[FRAME]
    threshold = json.loads(FOG_MODEL.read_text())["threshold"]

    image = cv2.imread(str(DATA / f"data_object_image_2/training/image_2/{FRAME}.png"))
    height, width = image.shape[:2]
    sky = find_sky(image, height // 3)
    depth = fill_depth(scene["pixels"], scene["distance"], height, width) * (1 - sky) + SKY_DISTANCE * sky

    everything = np.ones(len(scene["points"]), bool)
    pages = [draw(image, scene, everything, located_cars(scene, clear_masks[FRAME], everything), None)]
    for visibility in np.geomspace(300, 20, 28):
        foggy = add_fog(image, depth, attenuation(visibility))
        masks = [np.unpackbits(m, axis=1, count=width).astype(bool) for m in find_cars(model, foggy)]
        seen = seen_in_fog({FRAME: scene}, visibility, threshold)[FRAME]
        located = located_cars(scene, masks, seen)
        print(f"{visibility:4.0f} m: {len(located)}")
        pages.append(draw(foggy, scene, seen, located, visibility))

    OUT.parent.mkdir(parents=True, exist_ok=True)
    pages = [p.quantize(128, dither=Image.Dither.NONE) for p in pages]
    pages[0].save(OUT, save_all=True, append_images=pages[1:], loop=0,
                  duration=[1500] + [180] * (len(pages) - 2) + [2000])
    print(f"Saved {OUT}")
