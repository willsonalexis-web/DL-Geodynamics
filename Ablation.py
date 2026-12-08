'''
Full Ablation

This script runs a full ablation of custom augmented data for YOLO26-OBB wrinkle ridge detection. 

Goal: Every design choice justified by removing it; results in a dedicated ablation table.

Experiments:
    Baseline: all offline augmentations enabled
    Seven leave-one-out offline augmentation variants
    No offline augmentation

Each experiment:
    Requested input resolutions: 640, 1024
    Training seed: 123

Total: 9 configurations × 2 resolutions × 1 seed = 18 runs.

Alexis Willson
October 2026
Queen's Univeristy
'''

from pathlib import Path
import csv
import gc
import json
import traceback

import numpy as np
import torch
import ultralytics
from ultralytics import YOLO

# Import the previous combined augmentation/training script.
import lunar_augmentation_training as pipeline

# PATHS.

# Original, Un-augmented dataset.
SOURCE_DATASET = Path(
    r"C:\Users\vrl3\Documents\DL-Geodynamics\2013_Dataset\obb_chips"
    r"\labelstudio_wrinkle_only_split_3116"
)

# A dedicated folder for prepared datasets and training results.
ABLATION_ROOT = Path(
    r"C:\Users\vrl3\Documents\DL-Geodynamics\Output"
    r"\Augmentation_Ablation_Seed123"
)

MODEL_WEIGHTS = "yolo26s-obb.pt"

# TRAINING SETTINGS.

REQUESTED_IMAGE_SIZES = [640, 1024]
TRAINING_SEEDS = [123]

EPOCHS = 300
BATCH_SIZE = 16
WORKERS = 4
PATIENCE = 50
DETERMINISTIC = True
OPTIMIZER = "AdamW"
LEARNING_RATE = 0.001
FINAL_LR_FRACTION = 0.01
EVALUATION_CONFIDENCE = 0.001
EVALUATION_NMS_IOU = 0.7

OFFLINE_AUGMENTATION_SEED = 42 # Generates each offline dataset using the SAME augmentation seed.
OFFLINE_AUGMENT_FRACTION = 0.75

SAVE_ANNOTATED_PREVIEWS = True

SKIP_COMPLETED_RUNS = True # If True, successful runs already listed in the CSV are skipped.

CONTINUE_ON_ERROR = True # Continues with later experiments if one run fails.

# ONLINE AUGMENTATION CONTROLS.

ONLINE_SETTINGS = {
    "mosaic": 0.0,
    "mixup": 0.0,
    "copy_paste": 0.0,

    "degrees": 0.0,
    "translate": 0.0,
    "scale": 0.0,
    "shear": 0.0,
    "perspective": 0.0,

    "fliplr": 0.0,
    "flipud": 0.0,

    "hsv_h": 0.0,
    "hsv_s": 0.0,
    "hsv_v": 0.0,
}

# ABLATION CONFIGURATIONS.

OPERATION_FLAGS = {
    "hflip": "ENABLE_HFLIP",
    "vflip": "ENABLE_VFLIP",
    "rot90": "ENABLE_ROT90",
    "rot180": "ENABLE_ROT180",
    "rot270": "ENABLE_ROT270",
    "brightness": "ENABLE_BRIGHTNESS",
    "contrast": "ENABLE_CONTRAST",
}


def build_experiments():
    all_enabled = {
        operation: True
        for operation in OPERATION_FLAGS
    }

    experiments = [
        {
            "name": "all_augmentations",
            "enabled": all_enabled.copy(),
            "fraction": OFFLINE_AUGMENT_FRACTION,
        }
    ]

    for operation in OPERATION_FLAGS:
        enabled = all_enabled.copy()
        enabled[operation] = False

        experiments.append({
            "name": f"without_{operation}",
            "enabled": enabled,
            "fraction": OFFLINE_AUGMENT_FRACTION,
        })

    experiments.append({
        "name": "no_offline_augmentation",
        "enabled": {
            operation: False
            for operation in OPERATION_FLAGS
        },
        "fraction": 0.0,
    })

    return experiments

# OUTPUT SETTINGS.

DATASET_ROOT = ABLATION_ROOT / "datasets"
TRAIN_ROOT = ABLATION_ROOT / "training"

SUMMARY_CSV = ABLATION_ROOT / "ablation_results.csv"
GROUP_SUMMARY_CSV = ABLATION_ROOT / "ablation_mean_std.csv"
ERROR_LOG = ABLATION_ROOT / "ablation_errors.txt"

RESULT_FIELDS = [
    "experiment",
    "requested_imgsz",
    "actual_train_imgsz",
    "seed",

    "train_original_images",
    "train_augmented_images",
    "train_total_images",

    "val_precision",
    "val_recall",
    "val_mAP50",
    "val_mAP50_95",

    "test_precision",
    "test_recall",
    "test_mAP50",
    "test_mAP50_95",

    "epochs_completed",
    "best_weights",
    "run_directory",
    "dataset_yaml",
    "ultralytics_version",
]

# DATASET PREPARATION.

def configure_pipeline(experiment, output_directory):
    """
    Configures the imported augmentation functions.
    """
    pipeline.SRC_ROOT = SOURCE_DATASET
    pipeline.DATASET_OUT_ROOT = output_directory

    pipeline.SPLITS_TO_AUGMENT = ["train"]
    pipeline.AUGMENT_FRACTION_BY_SPLIT = {
        "train": experiment["fraction"],
    }

    pipeline.AUGMENTATION_SEED = OFFLINE_AUGMENTATION_SEED

    pipeline.ONE_RANDOM_RECIPE_PER_IMAGE = True
    pipeline.SAVE_ANNOTATED_PREVIEWS = SAVE_ANNOTATED_PREVIEWS

    pipeline.BRIGHTNESS_RANGE = (0.85, 1.15)
    pipeline.CONTRAST_RANGE = (0.85, 1.15)

    for operation, variable_name in OPERATION_FLAGS.items():
        setattr(
            pipeline,
            variable_name,
            experiment["enabled"][operation],
        )


def prepare_experiment_dataset(experiment):
    output_directory = DATASET_ROOT / experiment["name"]

    configure_pipeline(experiment, output_directory)

    expected_settings = {
        "source_dataset": str(SOURCE_DATASET.resolve()),
        "enabled": experiment["enabled"],
        "fraction": experiment["fraction"],
        "augmentation_seed": OFFLINE_AUGMENTATION_SEED,
        "brightness_range": [0.85, 1.15],
        "contrast_range": [0.85, 1.15],
        "one_random_transform": True,
        "splits_to_augment": ["train"],
    }

    marker_path = output_directory / "ablation_dataset_settings.json"
    yaml_path = output_directory / "data.yaml"

    if output_directory.exists():
        if not marker_path.is_file() or not yaml_path.is_file():
            raise RuntimeError(
                f"Existing dataset is incomplete or unverified:\n"
                f"{output_directory}\n"
                "Use a new ABLATION_ROOT or remove the incomplete "
                "experiment dataset after inspecting it."
            )

        saved_settings = json.loads(
            marker_path.read_text(encoding="utf-8")
        )

        if saved_settings != expected_settings:
            raise RuntimeError(
                f"Dataset settings changed for {experiment['name']}.\n"
                "Use a new ABLATION_ROOT to avoid mixing experiments."
            )

        print(f"Reusing dataset: {output_directory}")

    else:
        yaml_path = pipeline.prepare_dataset()

        marker_path.write_text(
            json.dumps(expected_settings, indent=2),
            encoding="utf-8",
        )

    manifest_path = output_directory / "augmentation_manifest.csv" # Counts original and augmented train images from the manifest.

    with manifest_path.open(
        "r", newline="", encoding="utf-8-sig"
    ) as file:
        manifest_rows = list(csv.DictReader(file))

    originals = 0
    augmented = 0

    for row in manifest_rows:
        if row["split"] != "train":
            continue

        if row["augmented"].strip().lower() == "true":
            augmented += 1
        else:
            originals += 1

    return yaml_path, originals, augmented

# RESULTS AND RESTART HELPERS.

def read_saved_results():
    if not SUMMARY_CSV.is_file():
        return []

    with SUMMARY_CSV.open(
        "r", newline="", encoding="utf-8-sig"
    ) as file:
        reader = csv.DictReader(file)

        if reader.fieldnames != RESULT_FIELDS:
            raise RuntimeError(
                "Existing results CSV has different columns. "
                "Use a new ABLATION_ROOT."
            )

        return list(reader)


def run_key(experiment_name, image_size, seed):
    return (
        str(experiment_name),
        str(image_size),
        str(seed),
    )


def append_result(record):
    needs_header = (
        not SUMMARY_CSV.exists()
        or SUMMARY_CSV.stat().st_size == 0
    )

    with SUMMARY_CSV.open(
        "a", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=RESULT_FIELDS,
        )

        if needs_header:
            writer.writeheader()

        writer.writerow(record)


def count_completed_epochs(run_directory):
    results_path = run_directory / "results.csv"

    if not results_path.is_file():
        return ""

    with results_path.open(
        "r", newline="", encoding="utf-8-sig"
    ) as file:
        return sum(1 for _ in csv.DictReader(file))


def release_memory():
    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if torch.backends.mps.is_available():
        torch.mps.empty_cache()

# TRAIN AND EVALUATE ONE RUN.

def train_one_run(
    experiment,
    data_yaml,
    requested_size,
    seed,
    original_count,
    augmented_count,
):
    device = pipeline.select_device()

    run_name = (
        f"{experiment['name']}"
        f"_img{requested_size}"
        f"_seed{seed}"
    )

    print("\n" + "=" * 75)
    print(f"RUN: {run_name}")
    print(f"Dataset: {data_yaml}")
    print(f"Device: {device}")
    print("=" * 75)

    model = YOLO(MODEL_WEIGHTS)

    model.train(
        data=str(data_yaml),
        imgsz=requested_size,
        epochs=EPOCHS,
        batch=BATCH_SIZE,
        workers=WORKERS,
        device=device,

        seed=seed,
        deterministic=DETERMINISTIC,

        optimizer=OPTIMIZER,
        lr0=LEARNING_RATE,
        lrf=FINAL_LR_FRACTION,

        patience=PATIENCE,
        project=str(TRAIN_ROOT),
        name=run_name,

        # Avoid overwriting an interrupted run's outputs.
        exist_ok=False,
        plots=True,

        **ONLINE_SETTINGS,
    )

    # Read the actual directory and image size from the trainer.
    run_directory = Path(model.trainer.save_dir)

    actual_size = model.trainer.args.imgsz
    if isinstance(actual_size, (tuple, list)):
        actual_size = "x".join(map(str, actual_size))

    best_weights = run_directory / "weights" / "best.pt"

    if not best_weights.is_file():
        raise FileNotFoundError(
            f"Best weights not found: {best_weights}"
        )

    epochs_completed = count_completed_epochs(run_directory)

    del model
    release_memory()

    best_model = YOLO(str(best_weights))

    metric_results = {}

    for split in ("val", "test"):
        metrics = best_model.val(
            data=str(data_yaml),
            split=split,

            # Use the same effective input size as training.
            imgsz=int(actual_size)
            if str(actual_size).isdigit()
            else requested_size,

            batch=BATCH_SIZE,
            workers=WORKERS,
            device=device,

            conf=EVALUATION_CONFIDENCE,
            iou=EVALUATION_NMS_IOU,

            project=str(run_directory / "evaluation"),
            name=split,
            plots=True,
        )

        metric_results[split] = {
            "precision": float(metrics.box.mp),
            "recall": float(metrics.box.mr),
            "mAP50": float(metrics.box.map50),
            "mAP50_95": float(metrics.box.map),
        }

    record = {
        "experiment": experiment["name"],
        "requested_imgsz": requested_size,
        "actual_train_imgsz": actual_size,
        "seed": seed,

        "train_original_images": original_count,
        "train_augmented_images": augmented_count,
        "train_total_images": original_count + augmented_count,

        "epochs_completed": epochs_completed,
        "best_weights": str(best_weights),
        "run_directory": str(run_directory),
        "dataset_yaml": str(data_yaml),
        "ultralytics_version": ultralytics.__version__,
    }

    for split, values in metric_results.items():
        for metric_name, value in values.items():
            record[f"{split}_{metric_name}"] = value

    append_result(record)

    print(
        f"\nCompleted: {run_name}\n"
        f"Requested size: {requested_size}; "
        f"actual training size: {actual_size}\n"
        f"Test mAP50: {record['test_mAP50']:.4f}\n"
        f"Test mAP50–95: {record['test_mAP50_95']:.4f}"
    )

    del best_model
    release_memory()

# SUMMARIZE MEAN AND STANDARD DEVIATION ACROSS SEEDS.

def create_group_summary():
    rows = read_saved_results()

    # Retain the latest entry if a run was deliberately repeated.
    unique_rows = {}

    for row in rows:
        key = run_key(
            row["experiment"],
            row["requested_imgsz"],
            row["seed"],
        )
        unique_rows[key] = row

    groups = {}

    for row in unique_rows.values():
        key = (
            row["experiment"],
            row["requested_imgsz"],
        )
        groups.setdefault(key, []).append(row)

    metric_columns = [
        "val_precision",
        "val_recall",
        "val_mAP50",
        "val_mAP50_95",

        "test_precision",
        "test_recall",
        "test_mAP50",
        "test_mAP50_95",
    ]

    fields = [
        "experiment",
        "requested_imgsz",
        "actual_train_imgsz",
        "completed_seeds",
        "number_of_seeds",
    ]

    for metric in metric_columns:
        fields.extend([
            f"{metric}_mean",
            f"{metric}_std",
        ])

    summary_rows = []

    for (experiment_name, requested_size), group in sorted(groups.items()):
        record = {
            "experiment": experiment_name,
            "requested_imgsz": requested_size,
            "actual_train_imgsz": ";".join(sorted({
                row["actual_train_imgsz"]
                for row in group
            })),
            "completed_seeds": ";".join(
                sorted(
                    [row["seed"] for row in group],
                    key=int,
                )
            ),
            "number_of_seeds": len(group),
        }

        for metric in metric_columns:
            values = np.array(
                [float(row[metric]) for row in group],
                dtype=float,
            )

            record[f"{metric}_mean"] = float(values.mean())

            # Sample standard deviation; undefined for one seed.
            record[f"{metric}_std"] = (
                float(values.std(ddof=1))
                if len(values) > 1
                else ""
            )

        summary_rows.append(record)

    with GROUP_SUMMARY_CSV.open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(summary_rows)

    print("\nMEAN TEST mAP50–95 ACROSS COMPLETED SEEDS")
    print("-" * 75)

    for row in summary_rows:
        mean = row["test_mAP50_95_mean"]
        std = row["test_mAP50_95_std"]

        std_text = (
            f"{std:.4f}"
            if std != ""
            else "undefined"
        )

        print(
            f"{row['experiment']:28s} | "
            f"requested size {row['requested_imgsz']:>4s} | "
            f"{mean:.4f} ± {std_text} | "
            f"n={row['number_of_seeds']}"
        )

    print(f"\nPer-run results: {SUMMARY_CSV}")
    print(f"Mean/std results: {GROUP_SUMMARY_CSV}")

# RUN ALL EXPERIMENTS.

def main():
    if not SOURCE_DATASET.is_dir():
        raise FileNotFoundError(
            f"Source dataset not found: {SOURCE_DATASET}"
        )

    ABLATION_ROOT.mkdir(parents=True, exist_ok=True)
    DATASET_ROOT.mkdir(parents=True, exist_ok=True)
    TRAIN_ROOT.mkdir(parents=True, exist_ok=True)

    experiments = build_experiments()

    # Record the experiment setup and prevent accidental mixing of different settings inside one output folder.
    experiment_settings = {
        "source_dataset": str(SOURCE_DATASET.resolve()),
        "model_weights": str(MODEL_WEIGHTS),
        "experiments": experiments,
        "requested_sizes": REQUESTED_IMAGE_SIZES,
        "training_seeds": TRAINING_SEEDS,
        "offline_seed": OFFLINE_AUGMENTATION_SEED,
        "epochs": EPOCHS,
        "batch": BATCH_SIZE,
        "patience": PATIENCE,
        "deterministic": DETERMINISTIC,
        "optimizer": OPTIMIZER,
        "lr0": LEARNING_RATE,
        "lrf": FINAL_LR_FRACTION,
        "online_settings": ONLINE_SETTINGS,
        "eval_conf": EVALUATION_CONFIDENCE,
        "eval_nms_iou": EVALUATION_NMS_IOU,
        "ultralytics_version": ultralytics.__version__,
    }

    settings_path = ABLATION_ROOT / "experiment_settings.json"

    if settings_path.is_file():
        previous_settings = json.loads(
            settings_path.read_text(encoding="utf-8")
        )

        if previous_settings != experiment_settings:
            raise RuntimeError(
                "Experiment settings differ from those saved in this "
                "ABLATION_ROOT. Use a new output root."
            )
    else:
        settings_path.write_text(
            json.dumps(experiment_settings, indent=2),
            encoding="utf-8",
        )

    saved_rows = read_saved_results()

    completed = {
        run_key(
            row["experiment"],
            row["requested_imgsz"],
            row["seed"],
        )
        for row in saved_rows
    }

    total_runs = (
        len(experiments)
        * len(REQUESTED_IMAGE_SIZES)
        * len(TRAINING_SEEDS)
    )

    print(f"Configurations: {len(experiments)}")
    print(f"Requested input sizes: {REQUESTED_IMAGE_SIZES}")
    print(f"Training seeds: {TRAINING_SEEDS}")
    print(f"Total planned training runs: {total_runs}")

    for experiment in experiments:
        data_yaml, originals, augmented = (
            prepare_experiment_dataset(experiment)
        )

        for requested_size in REQUESTED_IMAGE_SIZES:
            for seed in TRAINING_SEEDS:
                key = run_key(
                    experiment["name"],
                    requested_size,
                    seed,
                )

                if SKIP_COMPLETED_RUNS and key in completed:
                    print(f"Skipping completed run: {key}")
                    continue

                try:
                    train_one_run(
                        experiment,
                        data_yaml,
                        requested_size,
                        seed,
                        originals,
                        augmented,
                    )

                    completed.add(key)

                    # Update summary after every successful run.
                    create_group_summary()

                except Exception:
                    error_text = (
                        f"\nFAILED RUN: {key}\n"
                        f"{traceback.format_exc()}\n"
                    )

                    print(error_text)

                    with ERROR_LOG.open(
                        "a", encoding="utf-8"
                    ) as file:
                        file.write(error_text)

                    release_memory()

                    if not CONTINUE_ON_ERROR:
                        raise

    create_group_summary()

    print("\nAblation automation finished.")
    print(f"Output folder: {ABLATION_ROOT}")


if __name__ == "__main__":
    main()
