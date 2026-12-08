'''
YOLO26 OBB Test Run

Runs the split test data on the newly derived YOLO26 trained model from previous script and saved labeled outputs.

This script is used individually on each of the three temporal bin basemaps to output OBB prediction wrinkle ridges.

Alexis Willson
October 2026
Queen's Univeristy
'''

from pathlib import Path
from ultralytics import YOLO
import torch


# SETTINGS.


DATASET_ROOT = (r"C:\Users\vrl3\Documents\DL-Geodynamics\2013_Dataset\obb_chips\labelstudio_wrinkle_only_split_3116_augmented_safe_RGB")

DATA_YAML = (r"C:\Users\vrl3\Documents\DL-Geodynamics\2013_Dataset\obb_chips\labelstudio_wrinkle_only_split_3116_augmented_safe_RGB\data.yaml")

TEST_IMAGES = (r"C:\Users\vrl3\Documents\DL-Geodynamics\2013_Dataset\obb_chips\labelstudio_wrinkle_only_split_3116_augmented_safe_RGB\images\test")

MODEL_PATH = (r"C:\Users\vrl3\Documents\DL-Geodynamics\Scripts\runs\obb\runs\lunar_obb\hand_curated_only_split_wrinkle_ONLY_augmented_safe_3116_RGB_seed123_cVariance_1024res\weights\best.pt")

OUTPUT_PROJECT = (r"C:\Users\vrl3\Documents\DL-Geodynamics\Scripts\runs\obb\runs\lunar_obb\hand_curated_only_split_wrinkle_ONLY_augmented_safe_3116_RGB_seed123_cVariance_1024res_test_predictions")
OUTPUT_NAME = "test_c0.001"

IMAGE_SIZE = 640
CONF = 0.001 # Source paper uses 0.001 threshold 

SAVE_TXT = True
SAVE_CONF = True
RUN_VAL = True

if torch.backends.mps.is_available():
    DEVICE = "mps"
elif torch.cuda.is_available():
    DEVICE = 0
else:
    DEVICE = "cpu"

# LOADING MODEL.

model = YOLO(MODEL_PATH)

# RUNNING INFERENCE ON TEST IMAGES.

print("\nRunning inference on test images...")

results = model.predict(
    source=str(TEST_IMAGES),
    imgsz=IMAGE_SIZE,
    conf=CONF,
    device=DEVICE,
    save=True,
    save_txt=SAVE_TXT,
    save_conf=SAVE_CONF,
    project=OUTPUT_PROJECT,
    name=OUTPUT_NAME,
)

print("\nInference complete.")
print(
    f"Saved prediction images and labels to: "
    f"{Path(OUTPUT_PROJECT) / OUTPUT_NAME}"
)

# FORMAL EVALUATION ON TEST SPLIT.

if RUN_VAL:
    print("\nRunning formal evaluation on test split...")

    metrics = model.val(
        data=str(DATA_YAML),
        split="test",
        imgsz=IMAGE_SIZE,
        device=DEVICE,
        plots=True,
        project=OUTPUT_PROJECT,
        name=f"{OUTPUT_NAME}_val",
    )

    print("\nEvaluation complete.")
    print(metrics)
