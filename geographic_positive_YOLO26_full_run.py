'''
Training and Validation of Lunar Split Dataset on YOLO26-OBB

Includes final preprocessing that converts the basemap chips from greyscale to RGB. Creates the yaml file. 
Trains on yolo26n-obb and validates. Exports metrics, loss, weights, best/worst models for test use.

Alexis Willson
October 2026
Queen's University
'''

from pathlib import Path
from shutil import copy2

from PIL import Image
from ultralytics import YOLO
from ultralytics.models.yolo.detect import DetectionTrainer 
import torch
import numpy as np


# SETTING DATASET AND MODEL.


ORIG_DATASET_ROOT = (r"C:\Users\vrl3\Documents\DL-Geodynamics\2013_Dataset\obb_chips\labelstudio_wrinkle_only_split_3116_augmented_safe")

RGB_DATASET_ROOT = (r"C:\Users\vrl3\Documents\DL-Geodynamics\2013_Dataset\obb_chips\labelstudio_wrinkle_only_split_3116_augmented_safe_RGB")

ORIG_DATA_YAML = (r"C:\Users\vrl3\Documents\DL-Geodynamics\2013_Dataset\obb_chips\labelstudio_wrinkle_only_split_3116_augmented_safe\data.yaml")
RGB_DATA_YAML = (r"C:\Users\vrl3\Documents\DL-Geodynamics\2013_Dataset\obb_chips\labelstudio_wrinkle_only_split_3116_augmented_safe_RGB\data.yaml")

MODEL_NAME = "yolo26s-obb.pt"


# TRAINING PARAMETERS.


IMAGE_SIZE = 1024 #usually 640
EPOCHS = 300
BATCH_SIZE = 16
WORKERS = 4

if torch.backends.mps.is_available():
    DEVICE = "mps"
elif torch.cuda.is_available():
    DEVICE = 0
else:
    DEVICE = "cpu"

SEED = 999
DETERMINISTIC = False

TRAIN_PROJECT = (r"runs\lunar_obb")
TRAIN_NAME = "hand_curated_only_split_wrinkle_ONLY_augmented_safe_3116_RGB_seed999_cVariance_1024res"

CONVERT_IMAGES_TO_RGB = True
OVERWRITE_RGB_IMAGES = True   # Set True to recreate RGB files



# CHECKING ORIGINAL DATASET.


#if not ORIG_DATA_YAML.exists():
#    raise FileNotFoundError(
#        f"Original dataset configuration not found: {ORIG_DATA_YAML}"
#    )


# CREATING RGB DATASET COPY.


def convert_dataset_to_rgb(src_root: Path, dst_root: Path, overwrite: bool = False):
    """
    Convert all dataset images to RGB and copy labels/YAML structure.
    """
    for split in ["train", "val", "test"]:
        src_img_dir = Path(src_root) / "images" / split
        dst_img_dir = Path(dst_root) / "images" / split
        src_lbl_dir = Path(src_root) / "labels" / split
        dst_lbl_dir = Path(dst_root) / "labels" / split

        if not src_img_dir.exists():
            raise FileNotFoundError(f"Missing image split folder: {src_img_dir}")
        if not src_lbl_dir.exists():
            raise FileNotFoundError(f"Missing label split folder: {src_lbl_dir}")

        dst_img_dir.mkdir(parents=True, exist_ok=True)
        dst_lbl_dir.mkdir(parents=True, exist_ok=True)

        # Convert images to RGB
        for img_path in src_img_dir.glob("*.*"):
            if img_path.name == ".DS_Store":
                continue

            dst_img_path = Path(dst_img_dir) / img_path.name

            if dst_img_path.exists() and not overwrite:
                continue

            with Image.open(img_path) as img:
                rgb_img = img.convert("RGB")
                rgb_img.save(dst_img_path)

        # Copy label files unchanged
        for lbl_path in src_lbl_dir.glob("*.txt"):
            dst_lbl_path = Path(dst_lbl_dir) / lbl_path.name

            if dst_lbl_path.exists() and not overwrite:
                continue

            copy2(lbl_path, dst_lbl_path)

    # Writing new data.yaml for RGB dataset
    yaml_text = f"""path: {dst_root}
train: images/train
val: images/val
test: images/test

names:
  0: wrinkle_ridge
"""
    dst_yaml = Path(dst_root) / "data.yaml"
    dst_yaml.write_text(yaml_text, encoding="utf-8")
    return dst_yaml


if CONVERT_IMAGES_TO_RGB:
    print("Converting dataset images to RGB...")
    RGB_DATA_YAML = convert_dataset_to_rgb(
        src_root=ORIG_DATASET_ROOT,
        dst_root=RGB_DATASET_ROOT,
        overwrite=OVERWRITE_RGB_IMAGES,
    )
    print(f"RGB dataset ready at: {RGB_DATASET_ROOT}")
else:
    if not RGB_DATA_YAML.exists():
        raise FileNotFoundError(
            f"RGB dataset YAML not found: {RGB_DATA_YAML}"
        )



# LOADING MODEL.

print(f"Training dataset: {RGB_DATA_YAML}")

model = YOLO(MODEL_NAME)


# TRAINING MODEL ON RGB DATASET.


results = model.train(
    data=str(RGB_DATA_YAML),
    imgsz=IMAGE_SIZE,
    epochs=EPOCHS,
    batch=BATCH_SIZE,
    workers=WORKERS,
    device=DEVICE,
    seed=SEED,
    deterministic=DETERMINISTIC,
    project=TRAIN_PROJECT,
    name=TRAIN_NAME,
    patience=50
)


# REPORTING RESULTS LOCATION.


print("\nTraining finished.")
print(f"Results saved to: {results.save_dir}")
print(f"Trained on RGB dataset: {RGB_DATA_YAML}")

# Validation on best weights

best_weights = Path(results.save_dir) / "weights" / "best.pt"
best_model = YOLO(best_weights)

conf_values = [0.001, 0.01, 0.1, 0.25, 0.5]
val_results = []

print("\nRunning validation on best weights at multiple confidence thresholds...\n")

for conf in conf_values:
    print(f"\n--- Validation on val split with conf={conf} ---")
    metrics = best_model.val(data=str(RGB_DATA_YAML), conf=conf)

    # store a compact summary
    val_results.append({
        "conf": conf,
        "P": metrics.box.mp,
        "R": metrics.box.mr,
        "mAP50": metrics.box.map50,
        "mAP50-95": metrics.box.map,
    })

print("\n--- Validation on test split with default conf ---")
test_metrics = best_model.val(data=str(RGB_DATA_YAML), split="test")

print("\nSummary of validation metrics by confidence threshold:")
for r in val_results:
    print(
        f"conf={r['conf']}: "
        f"P={r['P']:.4f}, "
        f"R={r['R']:.4f}, "
        f"mAP50={r['mAP50']:.4f}, "
        f"mAP50-95={r['mAP50-95']:.4f}"
    )

print("\nTest split metrics:")
print(
    f"P={test_metrics.box.mp:.4f}, "
    f"R={test_metrics.box.mr:.4f}, "
    f"mAP50={test_metrics.box.map50:.4f}, "
    f"mAP50-95={test_metrics.box.map:.4f}"
)