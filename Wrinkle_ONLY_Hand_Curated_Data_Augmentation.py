'''
Wrinkle Ridge Custom Dataset Augmentation

This script created a new dataset from manually labeled wrinkle ridges, adding augmentation versions to selected chips.
The possible augmentations performed are: 
- Horizontal flipping
- Vertical flipping
- 90/180/270 degree rotations
- Brightness adjustments
- Contrast adjustments
This additionally generates a preview of the OBB labels on all origional and augmentated chips for final confirmation
before running them through the model for training. 

Alexis Willson
December 2026
Queen's Univeristy
'''

from pathlib import Path
from shutil import copy2
import random

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance

# SETTINGS.

SRC_ROOT = Path(r"C:\Users\vrl3\Documents\DL-Geodynamics\2013_Dataset\obb_chips\labelstudio_wrinkle_only_split_3116")
OUT_ROOT = Path(r"C:\Users\vrl3\Documents\DL-Geodynamics\2013_Dataset\obb_chips\labelstudio_wrinkle_only_split_3116_augmented_safe")

SPLITS_TO_AUGMENT = ["train", "val"]

AUGMENT_FRACTION_BY_SPLIT = {
    "train": 0.75,
    "val": 0.50,
}
# This is the fraction of original images in each split to create one augmented copy from

RANDOM_SEED = 42

# Augmentation toggles
ENABLE_HFLIP = True
ENABLE_VFLIP = True
ENABLE_ROT90 = True
ENABLE_ROT180 = True
ENABLE_ROT270 = True
ENABLE_BRIGHTNESS = True
ENABLE_CONTRAST = True

# Augmentation parameter ranges
BRIGHTNESS_RANGE = (0.85, 1.15)
CONTRAST_RANGE = (0.85, 1.15)

ONE_RANDOM_RECIPE_PER_IMAGE = True # If False, multiple enabled transforms can be chained in one recipe

CLASS_ID_TO_NAME = {
    0: "wrinkle_ridge",
}

# PATH STRUCTURE.

SRC_IMAGE_DIR = SRC_ROOT / "images"
SRC_LABEL_DIR = SRC_ROOT / "labels"

OUT_IMAGE_DIR = OUT_ROOT / "images"
OUT_LABEL_DIR = OUT_ROOT / "labels"
OUT_ANNOTATED_DIR = OUT_ROOT / "annotated"

# HELPERS.

def ensure_dirs():
    for split in ["train", "val", "test"]:
        (OUT_IMAGE_DIR / split).mkdir(parents=True, exist_ok=True)
        (OUT_LABEL_DIR / split).mkdir(parents=True, exist_ok=True)
        (OUT_ANNOTATED_DIR / split).mkdir(parents=True, exist_ok=True)


def parse_obb_label_file(label_path):
    entries = []
    if not label_path.exists():
        return entries

    for line in label_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue

        parts = line.split()
        if len(parts) != 9:
            continue

        class_id = int(parts[0])
        coords = list(map(float, parts[1:]))

        entries.append({
            "class_id": class_id,
            "corners": coords,
        })

    return entries


def write_obb_label_file(label_path, entries):
    lines = []
    for e in entries:
        coords_text = " ".join(f"{v:.6f}" for v in e["corners"])
        lines.append(f"{e['class_id']} {coords_text}")
    label_path.write_text("\n".join(lines), encoding="utf-8")


def normalized_to_pixel_points(corners, width, height):
    pts = np.array(corners, dtype=np.float32).reshape(4, 2)
    pts[:, 0] *= width
    pts[:, 1] *= height
    return pts


def pixel_to_normalized_points(points, width, height):
    pts = np.array(points, dtype=np.float32)
    pts[:, 0] /= width
    pts[:, 1] /= height
    return pts.reshape(-1).tolist()


def clip_points(points, width, height):
    pts = np.array(points, dtype=np.float32).copy()
    pts[:, 0] = np.clip(pts[:, 0], 0, width)
    pts[:, 1] = np.clip(pts[:, 1], 0, height)
    return pts


def flip_entries_horizontal(entries, width, height):
    new_entries = []
    for e in entries:
        pts = normalized_to_pixel_points(e["corners"], width, height)
        pts[:, 0] = width - pts[:, 0]
        pts = clip_points(pts, width, height)
        new_entries.append({
            "class_id": e["class_id"],
            "corners": pixel_to_normalized_points(pts, width, height),
        })
    return new_entries


def flip_entries_vertical(entries, width, height):
    new_entries = []
    for e in entries:
        pts = normalized_to_pixel_points(e["corners"], width, height)
        pts[:, 1] = height - pts[:, 1]
        pts = clip_points(pts, width, height)
        new_entries.append({
            "class_id": e["class_id"],
            "corners": pixel_to_normalized_points(pts, width, height),
        })
    return new_entries


def rotate_entries_90(entries, width, height):
    """
    Rotates 90 degrees clockwise.
    """
    new_entries = []
    for e in entries:
        pts = normalized_to_pixel_points(e["corners"], width, height)

        x = pts[:, 0].copy()
        y = pts[:, 1].copy()

        pts[:, 0] = height - y
        pts[:, 1] = x

        pts = clip_points(pts, width, height)
        new_entries.append({
            "class_id": e["class_id"],
            "corners": pixel_to_normalized_points(pts, width, height),
        })
    return new_entries


def rotate_entries_180(entries, width, height):
    new_entries = []
    for e in entries:
        pts = normalized_to_pixel_points(e["corners"], width, height)

        pts[:, 0] = width - pts[:, 0]
        pts[:, 1] = height - pts[:, 1]

        pts = clip_points(pts, width, height)
        new_entries.append({
            "class_id": e["class_id"],
            "corners": pixel_to_normalized_points(pts, width, height),
        })
    return new_entries


def rotate_entries_270(entries, width, height):
    """
    Rotates 270 degrees clockwise.
    """
    new_entries = []
    for e in entries:
        pts = normalized_to_pixel_points(e["corners"], width, height)

        x = pts[:, 0].copy()
        y = pts[:, 1].copy()

        pts[:, 0] = y
        pts[:, 1] = width - x

        pts = clip_points(pts, width, height)
        new_entries.append({
            "class_id": e["class_id"],
            "corners": pixel_to_normalized_points(pts, width, height),
        })
    return new_entries


def draw_annotated_preview(image_path, label_entries, output_path):
    with Image.open(image_path) as img:
        img = img.convert("RGB")
        draw = ImageDraw.Draw(img)
        w, h = img.size

        color = (255, 80, 80)

        for e in label_entries:
            class_id = e["class_id"]
            class_name = CLASS_ID_TO_NAME.get(class_id, str(class_id))

            pts = normalized_to_pixel_points(e["corners"], w, h)
            pts_list = [tuple(map(float, p)) for p in pts]

            draw.line(pts_list + [pts_list[0]], fill=color, width=2)

            xs = [p[0] for p in pts_list]
            ys = [p[1] for p in pts_list]
            text_x = min(xs)
            text_y = min(ys) - 12
            if text_y < 0:
                text_y = min(ys) + 4

            try:
                bbox = draw.textbbox((text_x, text_y), class_name)
                draw.rectangle(bbox, fill=(0, 0, 0))
            except Exception:
                draw.rectangle(
                    [text_x, text_y, text_x + 8 * len(class_name), text_y + 12],
                    fill=(0, 0, 0)
                )

            draw.text((text_x, text_y), class_name, fill=color)

        img.save(output_path)


def choose_augmentation_recipe(rng):
    options = []

    if ENABLE_HFLIP:
        options.append("hflip")
    if ENABLE_VFLIP:
        options.append("vflip")
    if ENABLE_ROT90:
        options.append("rot90")
    if ENABLE_ROT180:
        options.append("rot180")
    if ENABLE_ROT270:
        options.append("rot270")
    if ENABLE_BRIGHTNESS:
        options.append("brightness")
    if ENABLE_CONTRAST:
        options.append("contrast")

    if not options:
        return []

    if ONE_RANDOM_RECIPE_PER_IMAGE:
        return [rng.choice(options)]

    recipe = []
    for op in options:
        if rng.random() < 0.5:
            recipe.append(op)

    if not recipe:
        recipe = [rng.choice(options)]

    return recipe


def apply_recipe(image, entries, recipe, rng):
    img = image.copy().convert("RGB")
    new_entries = [dict(e) for e in entries]
    width, height = img.size

    suffix_parts = []

    for op in recipe:
        if op == "hflip":
            img = img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            new_entries = flip_entries_horizontal(new_entries, width, height)
            suffix_parts.append("hflip")

        elif op == "vflip":
            img = img.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
            new_entries = flip_entries_vertical(new_entries, width, height)
            suffix_parts.append("vflip")

        elif op == "rot90":
            img = img.transpose(Image.Transpose.ROTATE_270)
            new_entries = rotate_entries_90(new_entries, width, height)
            suffix_parts.append("rot90")

        elif op == "rot180":
            img = img.transpose(Image.Transpose.ROTATE_180)
            new_entries = rotate_entries_180(new_entries, width, height)
            suffix_parts.append("rot180")

        elif op == "rot270":
            img = img.transpose(Image.Transpose.ROTATE_90)
            new_entries = rotate_entries_270(new_entries, width, height)
            suffix_parts.append("rot270")

        elif op == "brightness":
            factor = rng.uniform(*BRIGHTNESS_RANGE)
            img = ImageEnhance.Brightness(img).enhance(factor)
            suffix_parts.append(f"b{factor:.2f}".replace(".", "p"))

        elif op == "contrast":
            factor = rng.uniform(*CONTRAST_RANGE)
            img = ImageEnhance.Contrast(img).enhance(factor)
            suffix_parts.append(f"c{factor:.2f}".replace(".", "p"))

    return img, new_entries, "_".join(suffix_parts)

# COPYING ORIGINAL DATASET. 

ensure_dirs()

for split in ["train", "val", "test"]:
    src_img_dir = SRC_IMAGE_DIR / split
    src_lbl_dir = SRC_LABEL_DIR / split
    dst_img_dir = OUT_IMAGE_DIR / split
    dst_lbl_dir = OUT_LABEL_DIR / split
    dst_ann_dir = OUT_ANNOTATED_DIR / split

    if not src_img_dir.exists():
        raise FileNotFoundError(f"Missing source image folder: {src_img_dir}")
    if not src_lbl_dir.exists():
        raise FileNotFoundError(f"Missing source label folder: {src_lbl_dir}")

    for img_path in src_img_dir.glob("*.*"):
        if img_path.is_file():
            copy2(img_path, dst_img_dir / img_path.name)

    for lbl_path in src_lbl_dir.glob("*.txt"):
        if lbl_path.is_file():
            copy2(lbl_path, dst_lbl_dir / lbl_path.name)

    # Annotated previews for original files
    for img_path in dst_img_dir.glob("*.*"):
        lbl_path = dst_lbl_dir / f"{img_path.stem}.txt"
        entries = parse_obb_label_file(lbl_path)
        draw_annotated_preview(img_path, entries, dst_ann_dir / img_path.name)


# AUGMENTING TRAIN AND VAL. 

rng = random.Random(RANDOM_SEED)

augmented_counts = {"train": 0, "val": 0}

for split in SPLITS_TO_AUGMENT:
    src_img_dir = SRC_IMAGE_DIR / split
    src_lbl_dir = SRC_LABEL_DIR / split

    out_img_dir = OUT_IMAGE_DIR / split
    out_lbl_dir = OUT_LABEL_DIR / split
    out_ann_dir = OUT_ANNOTATED_DIR / split

    image_paths = sorted([p for p in src_img_dir.glob("*.*") if p.is_file()])
    n_to_augment = int(round(AUGMENT_FRACTION_BY_SPLIT[split] * len(image_paths)))

    selected = image_paths.copy()
    rng.shuffle(selected)
    selected = selected[:n_to_augment]

    print(f"Augmenting {len(selected)} images in {split}...")

    for idx, img_path in enumerate(selected):
        lbl_path = src_lbl_dir / f"{img_path.stem}.txt"
        entries = parse_obb_label_file(lbl_path)

        with Image.open(img_path) as img:
            recipe = choose_augmentation_recipe(rng)
            aug_img, aug_entries, suffix = apply_recipe(img, entries, recipe, rng)

        new_name = f"{img_path.stem}_aug_{idx:05d}_{suffix}{img_path.suffix}"
        out_img_path = out_img_dir / new_name
        out_lbl_path = out_lbl_dir / f"{Path(new_name).stem}.txt"
        out_ann_path = out_ann_dir / new_name

        aug_img.save(out_img_path)
        write_obb_label_file(out_lbl_path, aug_entries)
        draw_annotated_preview(out_img_path, aug_entries, out_ann_path)

        augmented_counts[split] += 1

# WRITING YAML FOR YOLO MODEL TRAINING. 

data_yaml = OUT_ROOT / "data.yaml"
data_yaml.write_text(
    f"""path: {OUT_ROOT}
train: images/train
val: images/val
test: images/test

nc: 1
names:
  0: wrinkle_ridge
""",
    encoding="utf-8"
)

# REPORTING COMPLETION.

print("\nFinished.")
print(f"Output dataset: {OUT_ROOT}")
print(f"Train augmentations added: {augmented_counts['train']}")
print(f"Val augmentations added: {augmented_counts['val']}")
print(f"Images folder: {OUT_IMAGE_DIR}")
print(f"Labels folder: {OUT_LABEL_DIR}")
print(f"Annotated folder: {OUT_ANNOTATED_DIR}")
print(f"Data YAML: {data_yaml}")
