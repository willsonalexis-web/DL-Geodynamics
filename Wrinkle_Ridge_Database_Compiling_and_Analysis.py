'''
Wrinkle Ridge OBB Feature Database Compiling & Analysis

This script compiles all detected wrinkle ridged into a Wrinkle Ridge Feature Database, then performs spatial and
temporal analyses. More specifically, it: 

1. Compiles OBB features across all detected basemap temporal bins, indexing each one with relevant 
information such as orientation angle, OBB coordinates, source chip coordinates, source basemap, etc. 

2. Creates three side-by-side rose diagrams of wrinkle ridge orientations across the three basemaps. 

3. Maps all wrinkle ridges onto their respective basemaps. 

4. Saves a .txt with summary statistics including number of wrinkle ridges and their average orientation from each
temporal bin, and how they change across the three bins. 

Alexis Willson
December 2026
Queen's Univeristy
'''

from pathlib import Path
from collections import defaultdict
import csv
import math
import re

import cv2
import numpy as np
import matplotlib.pyplot as plt
import rasterio

from PIL import Image, ImageDraw
from pyproj import CRS, Transformer
from matplotlib.collections import LineCollection
from rasterio.enums import Resampling

# PATH SETTINGS.

BASEMAPS = [
    {
        "id": 1,
        "prediction_folder": Path(
            r"C:\Users\vrl3\Documents\DL-Geodynamics\Scripts"
            r"\runs\obb\predict-DB1-c0.1"
        ),
        "footprint_csv": Path(
            r"C:\Users\vrl3\Documents\DL-Geodynamics\Scripts"
            r"\label_fix_pre_augment_pole_omittance_chip_coverage.csv"
        ),
    },
    {
        "id": 2,
        "prediction_folder": Path(
            r"C:\Users\vrl3\Documents\DL-Geodynamics\Scripts"
            r"\runs\obb\predict-4-c0.01"
        ),
        "footprint_csv": Path(
            r"C:\Users\vrl3\Documents\DL-Geodynamics\Scripts"
            r"\label_fix_pre_augment_pole_omittance_chip_coverage.csv"
        ),
    },
    {
        "id": 3,
        "prediction_folder": Path(
            r"C:\Users\vrl3\Documents\DL-Geodynamics\Scripts"
            r"\runs\obb\predict-DB3-b1.6-c0.01"
        ),
        "footprint_csv": Path(
            r"C:\Users\vrl3\Documents\DL-Geodynamics\Scripts"
            r"\label_fix_pre_augment_pole_omittance_chip_coverage.csv"
        ),
    },
]

OUTPUT_FOLDER = Path(
    r"C:\Users\vrl3\Documents\DL-Geodynamics\Output\Analysis"
)

DATABASE_NAME = "Wrinkle_Ridge_Feature_Database.csv"
LABEL_SUBFOLDER = "labels"

FULL_BASEMAP_TIFS = {
    1: Path(
        r"C:\Users\vrl3\Documents\DL-Geodynamics\Input"
        r"\Lunar_LRO_LROC-WAC_Mosaic_global_100m_June2013.tif"
    ),
    2: Path(
        r"C:\Users\vrl3\Documents\DL-Geodynamics\Input"
        r"\Lunar_Clementine_UVVIS_WarpMosaic_5Bands_200m.tif"
        r"_grayscale_RGB_band1.tif"
    ),
    3: Path(
        r"C:\Users\vrl3\Documents\DL-Geodynamics\Input"
        r"\Hapke_Revamped.tif"
    ),
}

# VISUALIZATION SETTINGS.

TEMPORAL_COLORS = {
    1: "red",
    2: "green",
    3: "blue",
}

TEMPORAL_NAMES = {
    1: "Temporal bin 1",
    2: "Temporal bin 2",
    3: "Temporal bin 3",
}

ROSE_BIN_WIDTH_DEG = 10
ROSE_USE_COUNTS = False # Where False = percentage of OBB axes and True = raw OBB counts.
FULL_MAP_PREVIEW_MAX_DIMENSION = 4000
FULL_MAP_AXIS_LINEWIDTH = 0.6
FULL_MAP_AXIS_ALPHA = 0.75

# FOOTPRINT CSV COLUMN SETTINGS. 

CSV_IMAGE_COLUMN = "path"
CSV_WIDTH_COLUMN = "chip_width_px"
CSV_HEIGHT_COLUMN = "chip_height_px"
CSV_CRS_COLUMN = "basemap_crs"

CSV_CORNER_X_COLUMNS = [
    "corner1_map_x",
    "corner2_map_x",
    "corner3_map_x",
    "corner4_map_x",
]

CSV_CORNER_Y_COLUMNS = [
    "corner1_map_y",
    "corner2_map_y",
    "corner3_map_y",
    "corner4_map_y",
]

FOOTPRINT_CRS_OVERRIDE = None # Can add a lunar CRS definition if the CSV does not contain one.

# WRINKLE RIDGE FEATURE DATABASE COLUMN LABELS.

COLUMN_RENAMES = {
    "obb_id": "OBB_reference_index",
    "basemap_id": "Basemap",
    "orientation_deg_from_north": "Long_axis_orientation_deg",
    # "chip_image_path": "Image_chip",
    # "obb_corner1_map_x": "Box_corner_1_X",
    # "obb_corner1_map_y": "Box_corner_1_Y",
}

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}

# FILE AND COORDINATE HELPERS.

def chip_key(path_text):
    """
    This matches filenames without extension, ignoring the six-digit
    prefix added during extraction.
    """
    name = str(path_text).replace("\\", "/").rsplit("/", 1)[-1]
    stem = Path(name).stem.casefold()
    return re.sub(r"^\d{6}_", "", stem)


def read_footprints(csv_path):
    if not csv_path.is_file():
        raise FileNotFoundError(f"Footprint CSV not found: {csv_path}")

    with csv_path.open(
        "r", newline="", encoding="utf-8-sig"
    ) as file:
        reader = csv.DictReader(file)

        required = (
            [CSV_IMAGE_COLUMN]
            + CSV_CORNER_X_COLUMNS
            + CSV_CORNER_Y_COLUMNS
        )

        missing = [
            column
            for column in required
            if column not in (reader.fieldnames or [])
        ]

        if missing:
            raise ValueError(
                f"{csv_path}: missing columns: {', '.join(missing)}"
            )

        rows = list(reader)

    footprints = {}

    for row in rows:
        image_path = row.get(CSV_IMAGE_COLUMN, "").strip()

        if not image_path:
            raise ValueError(
                f"{csv_path}: empty value in {CSV_IMAGE_COLUMN}"
            )

        key = chip_key(image_path)

        if key in footprints:
            raise ValueError(
                f"{csv_path}: duplicate chip filename '{key}'. "
                "Chip filenames must be unique for unambiguous matching."
            )

        footprints[key] = row

    return footprints


def index_images(prediction_folder):
    images = {}

    for path in prediction_folder.rglob("*"):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            images.setdefault(chip_key(path.name), []).append(path)

    return images


def get_chip_dimensions(row, image_paths):
    width_text = row.get(CSV_WIDTH_COLUMN, "").strip()
    height_text = row.get(CSV_HEIGHT_COLUMN, "").strip()

    if width_text and height_text:
        width = int(float(width_text))
        height = int(float(height_text))
    else:
        if len(image_paths) != 1:
            raise ValueError(
                "CSV chip dimensions are missing and there is not "
                "exactly one matching prediction image."
            )

        with Image.open(image_paths[0]) as image:
            width, height = image.size

    if width <= 0 or height <= 0:
        raise ValueError("Chip dimensions must be positive.")

    return width, height


def make_chip_mapping(row):
    """
    Maps normalized chip coordinates onto the four map-coordinate
    footprint corners.

    Footprint order:
        top-left, top-right, bottom-right, bottom-left.
    """
    corners = np.array(
        [
            [float(row[x_column]), float(row[y_column])]
            for x_column, y_column in zip(
                CSV_CORNER_X_COLUMNS,
                CSV_CORNER_Y_COLUMNS,
            )
        ],
        dtype=np.float64,
    )

    if not np.isfinite(corners).all():
        raise ValueError("Footprint has non-finite coordinates.")

    origin = corners[0].copy()

    unit_corners = np.array(
        [[0, 0], [1, 0], [1, 1], [0, 1]],
        dtype=np.float32,
    )

    matrix = cv2.getPerspectiveTransform(
        unit_corners,
        (corners - origin).astype(np.float32),
    )

    if (
        not np.isfinite(matrix).all()
        or np.linalg.matrix_rank(matrix) < 3
    ):
        raise ValueError("Footprint produces an invalid mapping.")

    return corners, matrix, origin


def map_points(points, matrix, origin):
    points = np.asarray(points, dtype=np.float64)

    homogeneous = np.column_stack(
        [points, np.ones(len(points), dtype=np.float64)]
    )

    mapped = homogeneous @ matrix.T
    denominator = mapped[:, 2]

    if np.any(np.abs(denominator) < 1e-12):
        raise ValueError("Invalid chip-to-map coordinate transformation.")

    return mapped[:, :2] / denominator[:, None] + origin


def get_geographic_tools(crs_text, cache):
    """Uses the footprint CRS's own lunar ellipsoid for bearings."""
    if crs_text not in cache:
        crs = CRS.from_user_input(crs_text)
        geographic_crs = crs.geodetic_crs

        if geographic_crs is None:
            raise ValueError(
                "Cannot determine a geographic CRS for north bearings."
            )

        transformer = Transformer.from_crs(
            crs,
            geographic_crs,
            always_xy=True,
        )

        cache[crs_text] = (
            transformer,
            geographic_crs.get_geod(),
        )

    return cache[crs_text]


def long_axis_endpoints(normalized_corners, width, height):
    """
    Returns the central long-axis endpoints in normalized chip
    coordinates, and the long-side length in chip pixels.
    """
    pixel_corners = normalized_corners * np.array([width, height])

    side_01 = np.linalg.norm(pixel_corners[1] - pixel_corners[0])
    side_12 = np.linalg.norm(pixel_corners[2] - pixel_corners[1])

    if max(side_01, side_12) <= 0:
        raise ValueError("Degenerate OBB.")

    if side_01 >= side_12:
        endpoints = np.array([
            (normalized_corners[0] + normalized_corners[3]) / 2,
            (normalized_corners[1] + normalized_corners[2]) / 2,
        ])
    else:
        endpoints = np.array([
            (normalized_corners[0] + normalized_corners[1]) / 2,
            (normalized_corners[3] + normalized_corners[2]) / 2,
        ])

    return endpoints, max(side_01, side_12)


def long_axis_orientation(
    normalized_corners,
    width,
    height,
    matrix,
    origin,
    transformer,
    geod,
):
    endpoints, _ = long_axis_endpoints(
        normalized_corners, width, height
    )

    map_endpoints = map_points(endpoints, matrix, origin)

    longitude, latitude = transformer.transform(
        map_endpoints[:, 0],
        map_endpoints[:, 1],
    )

    azimuth, _, distance = geod.inv(
        longitude[0],
        latitude[0],
        longitude[1],
        latitude[1],
    )

    if not math.isfinite(azimuth) or not math.isfinite(distance):
        raise ValueError("Could not calculate lunar north orientation.")

    if distance <= 0:
        raise ValueError("Long axis has zero geographic length.")

    return azimuth % 180.0

# BUILDING THE OBB DATABASE

def build_fieldnames():
    fields = [
        "obb_id",
        "basemap_id",
        "class_id",
        "confidence",
        "orientation_deg_from_north",
        "chip_image_path",
        "prediction_image_path",
        "label_file_path",
        "label_line_number",
        "chip_width_px",
        "chip_height_px",
        "map_crs",
    ]

    for corner in range(1, 5):
        fields.extend([
            f"obb_corner{corner}_normalized_x",
            f"obb_corner{corner}_normalized_y",
            f"obb_corner{corner}_pixel_x",
            f"obb_corner{corner}_pixel_y",
            f"obb_corner{corner}_map_x",
            f"obb_corner{corner}_map_y",
        ])

    for corner in range(1, 5):
        fields.extend([
            f"chip_corner{corner}_map_x",
            f"chip_corner{corner}_map_y",
        ])

    return fields


def main():
    OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)

    database_path = OUTPUT_FOLDER / DATABASE_NAME

    error_path = database_path.with_name(
        f"{database_path.stem}_errors.csv"
    )

    fields = build_fieldnames()
    output_fields = [
        COLUMN_RENAMES.get(field, field)
        for field in fields
    ]

    if len(output_fields) != len(set(output_fields)):
        raise ValueError("Output column labels must be unique.")

    basemap_ids = [entry["id"] for entry in BASEMAPS]

    if len(basemap_ids) != len(set(basemap_ids)):
        raise ValueError("Basemap IDs must be unique.")

    errors = []
    crs_cache = {}
    total = 0

    with database_path.open(
        "w", newline="", encoding="utf-8"
    ) as output_file:
        writer = csv.DictWriter(
            output_file,
            fieldnames=output_fields,
        )
        writer.writeheader()

        for config in BASEMAPS:
            basemap_id = config["id"]
            prediction_folder = config["prediction_folder"]
            label_folder = prediction_folder / LABEL_SUBFOLDER

            if not prediction_folder.is_dir():
                raise FileNotFoundError(
                    f"Prediction folder not found: {prediction_folder}"
                )

            if not label_folder.is_dir():
                raise FileNotFoundError(
                    f"Label folder not found: {label_folder}"
                )

            footprints = read_footprints(config["footprint_csv"])
            image_index = index_images(prediction_folder)

            label_files = sorted(
                path
                for path in label_folder.rglob("*")
                if path.is_file()
                and path.suffix.lower() == ".txt"
            )

            basemap_count = 0

            for label_path in label_files:
                try:
                    key = chip_key(label_path.name)

                    if key not in footprints:
                        raise ValueError(
                            "No matching chip filename in footprint CSV."
                        )

                    footprint_row = footprints[key]
                    image_paths = image_index.get(key, [])

                    width, height = get_chip_dimensions(
                        footprint_row, image_paths
                    )

                    chip_corners, matrix, origin = make_chip_mapping(
                        footprint_row
                    )

                    crs_text = (
                        FOOTPRINT_CRS_OVERRIDE
                        or footprint_row.get(CSV_CRS_COLUMN, "").strip()
                    )

                    if not crs_text:
                        raise ValueError(
                            "Footprint CRS is missing. Supply it in the "
                            "CSV or set FOOTPRINT_CRS_OVERRIDE."
                        )

                    transformer, geod = get_geographic_tools(
                        crs_text, crs_cache
                    )

                    lines = label_path.read_text(
                        encoding="utf-8-sig"
                    ).splitlines()

                except Exception as exc:
                    errors.append({
                        "basemap_id": basemap_id,
                        "label_file": str(label_path),
                        "line_number": "",
                        "reason": str(exc),
                    })
                    continue

                for line_number, line in enumerate(lines, start=1):
                    if not line.strip():
                        continue

                    try:
                        values = line.split()

                        if len(values) not in (9, 10):
                            raise ValueError(
                                "Expected class + 8 normalized corner "
                                "coordinates + optional confidence."
                            )

                        class_value = float(values[0])

                        if not class_value.is_integer():
                            raise ValueError(
                                "Class ID must be an integer."
                            )

                        class_id = int(class_value)

                        normalized = np.array(
                            [float(value) for value in values[1:9]],
                            dtype=np.float64,
                        ).reshape(4, 2)

                        if not np.isfinite(normalized).all():
                            raise ValueError(
                                "OBB coordinates are not finite."
                            )

                        confidence = (
                            float(values[9])
                            if len(values) == 10
                            else ""
                        )

                        pixel_corners = normalized * np.array(
                            [width, height]
                        )

                        map_corners = map_points(
                            normalized, matrix, origin
                        )

                        orientation = long_axis_orientation(
                            normalized,
                            width,
                            height,
                            matrix,
                            origin,
                            transformer,
                            geod,
                        )

                        obb_id = (
                            f"BM{basemap_id}_"
                            f"{label_path.relative_to(label_folder).as_posix()}"
                            f"_L{line_number}"
                        )

                        record = {
                            "obb_id": obb_id,
                            "basemap_id": basemap_id,
                            "class_id": class_id,
                            "confidence": confidence,
                            "orientation_deg_from_north": orientation,
                            "chip_image_path": footprint_row[
                                CSV_IMAGE_COLUMN
                            ],
                            "prediction_image_path": (
                                str(image_paths[0])
                                if len(image_paths) == 1
                                else ""
                            ),
                            "label_file_path": str(label_path),
                            "label_line_number": line_number,
                            "chip_width_px": width,
                            "chip_height_px": height,
                            "map_crs": crs_text,
                        }

                        for i in range(4):
                            corner = i + 1

                            record.update({
                                f"obb_corner{corner}_normalized_x":
                                    normalized[i, 0],
                                f"obb_corner{corner}_normalized_y":
                                    normalized[i, 1],
                                f"obb_corner{corner}_pixel_x":
                                    pixel_corners[i, 0],
                                f"obb_corner{corner}_pixel_y":
                                    pixel_corners[i, 1],
                                f"obb_corner{corner}_map_x":
                                    map_corners[i, 0],
                                f"obb_corner{corner}_map_y":
                                    map_corners[i, 1],
                                f"chip_corner{corner}_map_x":
                                    chip_corners[i, 0],
                                f"chip_corner{corner}_map_y":
                                    chip_corners[i, 1],
                            })

                        writer.writerow({
                            COLUMN_RENAMES.get(field, field):
                                record[field]
                            for field in fields
                        })

                        basemap_count += 1
                        total += 1

                    except Exception as exc:
                        errors.append({
                            "basemap_id": basemap_id,
                            "label_file": str(label_path),
                            "line_number": line_number,
                            "reason": str(exc),
                        })

            print(
                f"Basemap {basemap_id}: recorded {basemap_count} "
                f"OBBs from {len(label_files)} label files."
            )

    with error_path.open(
        "w", newline="", encoding="utf-8"
    ) as error_file:
        writer = csv.DictWriter(
            error_file,
            fieldnames=[
                "basemap_id",
                "label_file",
                "line_number",
                "reason",
            ],
        )
        writer.writeheader()
        writer.writerows(errors)

    print(f"\nDatabase saved: {database_path}")
    print(f"Total OBBs: {total}")

    if errors:
        print(f"Skipped files/boxes: {len(errors)}")
        print(f"See error report: {error_path}")

# DATABASE READING HELPERS.

def database_value(row, field):
    """Respect renamed database columns."""
    return row[COLUMN_RENAMES.get(field, field)]


def read_orientation_database():
    database_path = OUTPUT_FOLDER / DATABASE_NAME

    with database_path.open(
        "r", newline="", encoding="utf-8-sig"
    ) as file:
        return list(csv.DictReader(file))


def database_obb_corners(row):
    return np.array(
        [
            [
                float(database_value(
                    row, f"obb_corner{i}_normalized_x"
                )),
                float(database_value(
                    row, f"obb_corner{i}_normalized_y"
                )),
            ]
            for i in range(1, 5)
        ],
        dtype=np.float64,
    )


def database_chip_mapping(row):
    footprint_row = {}

    for i in range(4):
        footprint_row[CSV_CORNER_X_COLUMNS[i]] = database_value(
            row, f"chip_corner{i + 1}_map_x"
        )
        footprint_row[CSV_CORNER_Y_COLUMNS[i]] = database_value(
            row, f"chip_corner{i + 1}_map_y"
        )

    return make_chip_mapping(footprint_row)

# ORIENTATION CHECKS ON LABELED CHIP IMAGES. 

def create_orientation_checks():
    check_folder = OUTPUT_FOLDER / "Orientation_Check"
    check_folder.mkdir(parents=True, exist_ok=True)

    groups = defaultdict(list)

    for row in read_orientation_database():
        image_text = database_value(
            row, "prediction_image_path"
        ).strip()

        if not image_text:
            print(
                "Orientation check skipped: no unique prediction image "
                f"for {database_value(row, 'obb_id')}"
            )
            continue

        basemap_id = database_value(row, "basemap_id")
        groups[(basemap_id, image_text)].append(row)

    geographic_cache = {}
    saved = 0

    for (basemap_id, image_text), obbs in groups.items():
        image_path = Path(image_text)

        try:
            if not image_path.is_file():
                raise FileNotFoundError(image_path)

            with Image.open(image_path) as source_image:
                image = source_image.convert("RGB")

            draw = ImageDraw.Draw(image)
            image_width, image_height = image.size

            first_row = obbs[0]
            _, matrix, origin = database_chip_mapping(first_row)
            inverse_matrix = np.linalg.inv(matrix)

            crs_text = database_value(first_row, "map_crs")

            transformer, geod = get_geographic_tools(
                crs_text, geographic_cache
            )

            crs = CRS.from_user_input(crs_text)

            to_map = Transformer.from_crs(
                crs.geodetic_crs,
                crs,
                always_xy=True,
            )

            for row in obbs:
                try:
                    angle = float(database_value(
                        row, "orientation_deg_from_north"
                    ))

                    normalized_corners = database_obb_corners(row)
                    center_normalized = normalized_corners.mean(axis=0)

                    center_map = map_points(
                        [center_normalized], matrix, origin
                    )[0]

                    longitude, latitude = transformer.transform(
                        center_map[0], center_map[1]
                    )

                    probe_distance_m = 10.0

                    lon_a, lat_a, _ = geod.fwd(
                        longitude,
                        latitude,
                        angle + 180.0,
                        probe_distance_m,
                    )

                    lon_b, lat_b, _ = geod.fwd(
                        longitude,
                        latitude,
                        angle,
                        probe_distance_m,
                    )

                    map_x, map_y = to_map.transform(
                        [lon_a, lon_b],
                        [lat_a, lat_b],
                    )

                    map_endpoints = np.column_stack([map_x, map_y])

                    normalized_endpoints = map_points(
                        map_endpoints - origin,
                        inverse_matrix,
                        np.zeros(2),
                    )

                    pixel_endpoints = normalized_endpoints * np.array(
                        [image_width, image_height]
                    )

                    direction = pixel_endpoints[1] - pixel_endpoints[0]
                    magnitude = np.linalg.norm(direction)

                    if not np.isfinite(magnitude) or magnitude <= 0:
                        raise ValueError(
                            "Invalid orientation direction."
                        )

                    direction /= magnitude

                    _, long_side_length = long_axis_endpoints(
                        normalized_corners,
                        image_width,
                        image_height,
                    )

                    line_length = 0.8 * long_side_length

                    center_pixel = center_normalized * np.array(
                        [image_width, image_height]
                    )

                    start = center_pixel - direction * line_length / 2
                    end = center_pixel + direction * line_length / 2

                    draw.line(
                        [tuple(start), tuple(end)],
                        fill="black",
                        width=5,
                    )
                    draw.line(
                        [tuple(start), tuple(end)],
                        fill="cyan",
                        width=3,
                    )

                    cx, cy = center_pixel

                    draw.ellipse(
                        (cx - 2, cy - 2, cx + 2, cy + 2),
                        fill="cyan",
                    )

                    draw.text(
                        (cx + 5, cy + 5),
                        f"{angle:.1f} deg",
                        fill="cyan",
                        stroke_width=1,
                        stroke_fill="black",
                    )

                except Exception as exc:
                    print(
                        f"Orientation check skipped OBB "
                        f"{database_value(row, 'obb_id')}: {exc}"
                    )

            config = next(
                entry
                for entry in BASEMAPS
                if str(entry["id"]) == str(basemap_id)
            )

            relative_path = image_path.relative_to(
                config["prediction_folder"]
            )

            output_path = (
                check_folder
                / f"Basemap_{basemap_id}"
                / relative_path.parent
                / f"{relative_path.stem}_orientation_check.png"
            )

            output_path.parent.mkdir(parents=True, exist_ok=True)
            image.save(output_path)
            saved += 1

        except Exception as exc:
            print(f"Could not visualize {image_path}: {exc}")

    print(
        f"\nSaved {saved} orientation-check images to: {check_folder}"
    )

# AXIAL ORIENTATION STATISTICS.

def axial_statistics(angles):
    """
    Calculates statistics for undirected axes by doubling angles,
    calculating circular statistics, then halving the mean.
    """
    angles = np.asarray(angles, dtype=np.float64)

    if len(angles) == 0:
        return {
            "n": 0,
            "mean": np.nan,
            "resultant": np.nan,
            "std": np.nan,
        }

    doubled = np.deg2rad(2.0 * angles)

    c = np.cos(doubled).mean()
    s = np.sin(doubled).mean()

    resultant = float(np.clip(np.hypot(c, s), 0.0, 1.0))

    if resultant < 1e-10:
        mean = np.nan
        std = np.inf
    else:
        mean = float(
            (np.rad2deg(np.arctan2(s, c)) / 2.0) % 180.0
        )
        std = float(
            np.rad2deg(np.sqrt(-2.0 * np.log(resultant))) / 2.0
        )

    return {
        "n": len(angles),
        "mean": mean,
        "resultant": resultant,
        "std": std,
    }


def axial_difference(angle_b, angle_a):
    """Signed shortest axis difference in [-90, 90)."""
    return (
        np.asarray(angle_b) - angle_a + 90.0
    ) % 180.0 - 90.0


def rose_histogram(angles, edges):
    counts = np.histogram(angles, bins=edges)[0].astype(float)

    if not ROSE_USE_COUNTS and len(angles):
        counts *= 100.0 / len(angles)

    return counts


def histogram_difference(hist_a, hist_b):
    """Total variation distance between normalized histograms."""
    if hist_a.sum() == 0 or hist_b.sum() == 0:
        return np.nan

    return float(
        0.5 * np.abs(
            hist_a / hist_a.sum()
            - hist_b / hist_b.sum()
        ).sum()
    )


def format_number(value):
    return f"{value:.2f}" if np.isfinite(value) else "undefined"

# TEMPORAL ROSE DIAGRAMS AND FORMATTED TXT SUMMARY.

def make_temporal_rose_diagrams():
    angles_by_bin = {1: [], 2: [], 3: []}

    for row in read_orientation_database():
        bin_id = int(database_value(row, "basemap_id"))
        angle = float(database_value(
            row, "orientation_deg_from_north"
        ))

        if bin_id in angles_by_bin and np.isfinite(angle):
            angles_by_bin[bin_id].append(angle % 180.0)

    angles_by_bin = {
        key: np.asarray(values, dtype=np.float64)
        for key, values in angles_by_bin.items()
    }

    # ROSE DIAGRAM APPEARANCE

    RADIAL_MAXIMUM = 25
    RADIAL_TICKS = [5, 10, 15, 20, 25]

    BLACK_OUTLINE_WIDTH = 1.2
    CENTER_DOT_SIZE = 1

    RADIAL_LABEL_POSITION = 112.5

    if ROSE_BIN_WIDTH_DEG <= 0:
        raise ValueError("ROSE_BIN_WIDTH_DEG must be positive.")

    number_of_bins = round(180.0 / ROSE_BIN_WIDTH_DEG)

    if (
        number_of_bins < 1
        or not np.isclose(
            number_of_bins * ROSE_BIN_WIDTH_DEG, 180.0
        )
    ):
        raise ValueError(
            "ROSE_BIN_WIDTH_DEG must divide evenly into 180."
        )

    edges = np.linspace(0.0, 180.0, number_of_bins + 1)
    centers = (edges[:-1] + edges[1:]) / 2.0

    theta = np.deg2rad(
        np.concatenate([centers, centers + 180.0])
    )
    bar_width = np.deg2rad(ROSE_BIN_WIDTH_DEG)

    histograms = {}
    statistics = {}

    for bin_id, angles in angles_by_bin.items():
        histograms[bin_id] = rose_histogram(angles, edges)
        statistics[bin_id] = axial_statistics(angles)

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(17, 6),
        subplot_kw={"projection": "polar"},
    )

    for ax, bin_id in zip(axes, (1, 2, 3)):
        histogram = histograms[bin_id]
        stats = statistics[bin_id]

        ax.set_theta_zero_location("N")
        ax.set_theta_direction(-1)

        ax.set_ylim(0, RADIAL_MAXIMUM)
        ax.set_yticks(RADIAL_TICKS)
        ax.set_yticklabels([
            str(value) for value in RADIAL_TICKS
        ])
        ax.set_rlabel_position(RADIAL_LABEL_POSITION)

        ax.set_axisbelow(True)
        ax.grid(
            color="black",
            linewidth=0.6,
            alpha=0.35,
        )

        ax.spines["polar"].set_color("black")
        ax.spines["polar"].set_linewidth(BLACK_OUTLINE_WIDTH)

        ax.bar(
            theta,
            np.tile(histogram, 2),
            width=bar_width,
            bottom=0,
            color=TEMPORAL_COLORS[bin_id],
            edgecolor="black",
            linewidth=BLACK_OUTLINE_WIDTH,
            alpha=1.0,
            antialiased=False,
            zorder=3,
        )

        for label in ax.get_yticklabels():
            label.set_rotation(0)
            label.set_horizontalalignment("center")
            label.set_verticalalignment("center")
            label.set_zorder(6)
            label.set_bbox({
                "facecolor": "white",
                "edgecolor": "none",
                "alpha": 1.0,
                "pad": 1,
            })

        ax.scatter(
            [0.5],
            [0.5],
            s=CENTER_DOT_SIZE,
            color="black",
            edgecolors="black",
            transform=ax.transAxes,
            zorder=10,
            clip_on=False,
        )

        ax.set_title(
            f"{TEMPORAL_NAMES[bin_id]}\n"
            f"N = {stats['n']} | "
            f"Mean axis = {format_number(stats['mean'])}°",
            pad=25,
        )

        if histogram.max() > RADIAL_MAXIMUM:
            print(
                f"Warning: {TEMPORAL_NAMES[bin_id]} has petals "
                f"above {RADIAL_MAXIMUM}; these are clipped."
            )

    units = (
        "OBB counts"
        if ROSE_USE_COUNTS
        else "percentage of OBB axes"
    )

    fig.suptitle(
        "Wrinkle-ridge axial orientations",
        fontsize=15,
    )

    fig.text(
        0.5,
        0.025,
        f"Radial scale: {units}, maximum {RADIAL_MAXIMUM}. "
        "Opposite petals repeat the same undirected ridge axes.",
        ha="center",
        fontsize=10,
    )

    fig.tight_layout(rect=[0, 0.08, 1, 0.92])

    figure_path = OUTPUT_FOLDER / "Rose_Diagrams_Temporal.png"
    fig.savefig(figure_path, dpi=300, facecolor="white")
    plt.close(fig)

    print(f"Saved rose diagrams: {figure_path}")

    # FORMATTED TXT ANALYSIS SUMMARY.

    report = [
        "WRINKLE RIDGE ANALYSIS",
        "",
        "=======================",
        "",
        "",
        "SPATIAL SUMMARY",
        "",
    ]

    for bin_id in (1, 2, 3):
        stats = statistics[bin_id]

        report.extend([
            f"In Temporal Bin {bin_id}:",
            "",
            (
                f"N={stats['n']}, "
                f"mean={format_number(stats['mean'])}°, "
                f"R={format_number(stats['resultant'])}, "
                f"axial circular SD={format_number(stats['std'])}°"
            ),
            "",
        ])

    report.extend([
        "",
        "TEMPORAL SUMMARY",
        "",
        "Changes between temporal bins have been observed as so:",
        "",
    ])

    for bin_a, bin_b in [(1, 2), (2, 3), (1, 3)]:
        stats_a = statistics[bin_a]
        stats_b = statistics[bin_b]

        mean_change = axial_difference(
            stats_b["mean"],
            stats_a["mean"],
        )

        distribution_change = histogram_difference(
            histograms[bin_a],
            histograms[bin_b],
        )

        report.extend([
            (
                f"{bin_a} → {bin_b}: "
                f"OBB count change={stats_b['n'] - stats_a['n']:+d}, "
                f"signed mean-axis change={format_number(mean_change)}°, "
                f"distribution TV distance="
                f"{format_number(distribution_change)}"
            ),
            "",
        ])

    report.extend([
        "",
        "INTERPRETATION NOTES",
        "",
        "Angles are axial, meaning 0° and 180° represent the same axis.",
        "",
        "Means use doubled-angle circular statistics.",
        "",
        (
            "R measures concentration where 0 = dispersed and "
            "1 = aligned, meaning a low R makes the mean axis "
            "less informative."
        ),
        "",
        (
            "Positive mean-axis changes are clockwise, using the "
            "shortest axial difference in the range [-90°, 90°)."
        ),
        "",
        (
            "TV distance is recorded where 0 = identical binned "
            "distributions and 1 = completely non-overlapping "
            "binned distributions."
        ),
    ])

    report_text = "\n".join(report) + "\n"

    print("\n" + report_text)

    report_path = OUTPUT_FOLDER / "Analysis_Summary.txt"
    report_path.write_text(
        report_text,
        encoding="utf-8",
    )

    print(f"Saved statistics: {report_path}")

# LONG-AXIS OVERLAYS ON FULL BASEMAPS.

def create_full_basemap_axis_plots():
    """
    Draws complete central long axes from OBB geometry.

    Geographic placement uses each chip's recorded footprint
    and the destination basemap's CRS and georeferencing.
    """
    rows_by_bin = defaultdict(list)

    for row in read_orientation_database():
        bin_id = int(database_value(row, "basemap_id"))
        rows_by_bin[bin_id].append(row)

    output_directory = OUTPUT_FOLDER / "Full_Basemap_Axes"
    output_directory.mkdir(parents=True, exist_ok=True)

    for bin_id in (1, 2, 3):
        basemap_path = FULL_BASEMAP_TIFS[bin_id]

        if not basemap_path.is_file():
            print(
                f"Full-basemap plot skipped for bin {bin_id}: "
                f"TIFF not found: {basemap_path}"
            )
            continue

        try:
            with rasterio.open(basemap_path) as dataset:
                if dataset.crs is None:
                    raise ValueError("Full basemap has no CRS.")

                scale = min(
                    1.0,
                    FULL_MAP_PREVIEW_MAX_DIMENSION
                    / max(dataset.width, dataset.height),
                )

                preview_width = max(
                    1, round(dataset.width * scale)
                )
                preview_height = max(
                    1, round(dataset.height * scale)
                )

                preview = dataset.read(
                    1,
                    out_shape=(preview_height, preview_width),
                    masked=True,
                    resampling=Resampling.nearest,
                )

                inverse_transform = ~dataset.transform
                transformer_cache = {}
                segments = []
                skipped = 0

                for row in rows_by_bin[bin_id]:
                    try:
                        normalized_corners = database_obb_corners(row)

                        width = float(database_value(
                            row, "chip_width_px"
                        ))
                        height = float(database_value(
                            row, "chip_height_px"
                        ))

                        normalized_endpoints, _ = long_axis_endpoints(
                            normalized_corners,
                            width,
                            height,
                        )

                        _, matrix, origin = database_chip_mapping(row)

                        map_endpoints = map_points(
                            normalized_endpoints,
                            matrix,
                            origin,
                        )

                        source_crs = database_value(row, "map_crs")

                        if source_crs not in transformer_cache:
                            transformer_cache[source_crs] = (
                                Transformer.from_crs(
                                    CRS.from_user_input(source_crs),
                                    CRS.from_user_input(dataset.crs),
                                    always_xy=True,
                                )
                            )

                        transformer = transformer_cache[source_crs]

                        map_x, map_y = transformer.transform(
                            map_endpoints[:, 0],
                            map_endpoints[:, 1],
                        )

                        basemap_pixels = np.array([
                            inverse_transform * (x, y)
                            for x, y in zip(map_x, map_y)
                        ])

                        if not np.isfinite(basemap_pixels).all():
                            raise ValueError(
                                "Non-finite basemap coordinates."
                            )

                        cols = basemap_pixels[:, 0]
                        pixel_rows = basemap_pixels[:, 1]

                        if (
                            cols.max() < 0
                            or cols.min() > dataset.width
                            or pixel_rows.max() < 0
                            or pixel_rows.min() > dataset.height
                        ):
                            raise ValueError(
                                "Axis is outside the full-basemap extent."
                            )

                        segments.append(basemap_pixels)

                    except Exception as exc:
                        skipped += 1

                        if skipped <= 5:
                            print(
                                f"Bin {bin_id}: skipped axis "
                                f"{database_value(row, 'obb_id')}: {exc}"
                            )

                fig, ax = plt.subplots(figsize=(18, 10))

                ax.imshow(
                    preview,
                    cmap="gray",
                    origin="upper",
                    interpolation="nearest",
                    extent=(
                        0,
                        dataset.width,
                        dataset.height,
                        0,
                    ),
                )

                if segments:
                    collection = LineCollection(
                        segments,
                        colors=TEMPORAL_COLORS[bin_id],
                        linewidths=FULL_MAP_AXIS_LINEWIDTH,
                        alpha=FULL_MAP_AXIS_ALPHA,
                        label="OBB central long axes",
                    )

                    ax.add_collection(collection)
                    ax.legend(loc="upper right")

                ax.set_xlim(0, dataset.width)
                ax.set_ylim(dataset.height, 0)

                ax.set_title(
                    f"{TEMPORAL_NAMES[bin_id]} — wrinkle-ridge long axes\n"
                    f"{len(segments)} axes plotted; {skipped} skipped"
                )

                ax.set_xlabel("Full basemap pixel column")
                ax.set_ylabel("Full basemap pixel row")

                fig.tight_layout()

                output_path = (
                    output_directory
                    / f"Basemap_{bin_id}_Long_Axes.png"
                )

                fig.savefig(output_path, dpi=250)
                plt.close(fig)

                print(
                    f"Saved full-basemap axis plot: {output_path}"
                )

        except Exception as exc:
            print(
                f"Could not plot full basemap {bin_id}: {exc}"
            )

# RUNNING THE COMPLETE ANALYSIS. 

if __name__ == "__main__":
    # Builds the OBB feature database.
    main()

    # Draws recorded orientations on individual labeled chips.
    create_orientation_checks()

    # Creates rose diagrams and the formatted TXT summary.
    make_temporal_rose_diagrams()

    # Draws long axes on the three full basemaps.
    create_full_basemap_axis_plots()
