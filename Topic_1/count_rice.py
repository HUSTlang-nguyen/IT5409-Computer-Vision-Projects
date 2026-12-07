"""Count visible rice grains in one image."""

import argparse
from dataclasses import dataclass
from pathlib import Path

import cv2 as cv
import numpy as np

MEDIAN_SIZE = 3
COLUMN_PERCENTILE = 35
COLUMN_SIGMA = 2
BACKGROUND_SIZE = 29
PEAK_SIZE = 25
CONTRAST_SIGMA = 12.5
BORDER_AREA = 30
INTERIOR_AREA = 115
MERGE_AREA = 740
CORE_SIZE = 9
CORE_AREA = 16


@dataclass
class Detection:
    gray: np.ndarray
    denoised: np.ndarray
    corrected: np.ndarray
    contrast: np.ndarray
    binary: np.ndarray
    labels: np.ndarray
    centers: np.ndarray
    threshold: int
    candidate_count: int

    @property
    def count(self) -> int:
        return len(self.centers)


def decode(content: bytes) -> np.ndarray:
    image = cv.imdecode(np.frombuffer(content, dtype=np.uint8), cv.IMREAD_COLOR)
    if image is None:
        raise ValueError("Could not decode the image.")
    return cv.cvtColor(image, cv.COLOR_BGR2GRAY)


def ellipse(size: int) -> np.ndarray:
    return cv.getStructuringElement(cv.MORPH_ELLIPSE, (size, size))


def split_component(component: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    # Erosion can separate narrow contacts between adjacent grains.
    padded = np.pad(component, CORE_SIZE // 2)
    core_mask = cv.erode(padded, ellipse(CORE_SIZE))
    crop = CORE_SIZE // 2
    core_mask = core_mask[crop:-crop, crop:-crop]
    _, core_labels, stats, centers = cv.connectedComponentsWithStats(core_mask)
    kept = np.flatnonzero(stats[1:, cv.CC_STAT_AREA] >= CORE_AREA) + 1
    if len(kept) < 2:
        return component, np.empty((0, 2))

    # No pixel can be assigned beyond the maximum distance to any nearest core.
    retained = np.uint8(~np.isin(core_labels, kept))
    nearest = cv.distanceTransform(retained, cv.DIST_L2, cv.DIST_MASK_PRECISE)
    margin = int(np.ceil(nearest[component != 0].max()))
    height, width = component.shape
    best_distance = np.full(component.shape, np.inf, dtype=np.float32)
    split_labels = np.zeros(component.shape, dtype=np.int32)
    for index, label in enumerate(kept, 1):
        x, y, w, h, _ = stats[label]
        region = np.s_[max(0, y - margin):min(height, y + h + margin),
                       max(0, x - margin):min(width, x + w + margin)]
        other_pixels = np.uint8(core_labels[region] != label)
        distance = cv.distanceTransform(other_pixels, cv.DIST_L2, cv.DIST_MASK_PRECISE)
        closer = (component[region] != 0) & (distance < best_distance[region])
        np.copyto(best_distance[region], distance, where=closer)
        np.copyto(split_labels[region], index, where=closer)
    return split_labels, centers[kept]


def detect(gray: np.ndarray) -> Detection:
    denoised = cv.medianBlur(gray, MEDIAN_SIZE)
    column_profile = np.percentile(denoised, COLUMN_PERCENTILE, axis=0).astype(np.float32)
    column_profile = cv.GaussianBlur(column_profile[None, :], (0, 1), COLUMN_SIGMA)
    corrected = denoised.astype(np.float32) - column_profile
    background = cv.morphologyEx(corrected, cv.MORPH_OPEN, ellipse(BACKGROUND_SIZE))
    bright_objects = corrected - background
    local_peak = cv.dilate(bright_objects, ellipse(PEAK_SIZE))
    scale = cv.GaussianBlur(local_peak, (0, 0), CONTRAST_SIGMA)
    contrast = np.uint8(np.clip(bright_objects / np.maximum(scale, 4), 0, 1) * 255)
    threshold, binary = cv.threshold(contrast, 0, 255, cv.THRESH_BINARY | cv.THRESH_OTSU)
    mask = cv.morphologyEx(binary, cv.MORPH_OPEN, ellipse(3))
    _, components, stats, centroids = cv.connectedComponentsWithStats(mask, connectivity=8)

    height, width = gray.shape
    labels = np.zeros_like(components)
    centers = []
    candidate_count = 0
    for label, (x, y, w, h, area) in enumerate(stats[1:], 1):
        boundary_distance = min(x, y, width - x - w, height - y - h)
        min_area = BORDER_AREA if boundary_distance == 0 else INTERIOR_AREA
        if area < min_area or max(w, h) < 7:
            continue

        candidate_count += 1
        region = np.s_[y:y + h, x:x + w]
        component = np.uint8(components[region] == label)
        instances = component
        points = np.array([centroids[label]])
        if area > MERGE_AREA:
            split_labels, core_centers = split_component(component)
            if len(core_centers):
                instances = split_labels
                points = core_centers + (x, y)
        instance_labels = np.add(instances, len(centers), dtype=labels.dtype)
        labels[region] += np.where(instances, instance_labels, 0)
        centers.extend(points)

    return Detection(gray, denoised, corrected, contrast, binary, labels,
                     np.array(centers).reshape(-1, 2), int(threshold), candidate_count)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    args = parser.parse_args()
    try:
        print(detect(decode(args.image.read_bytes())).count)
    except (OSError, ValueError, cv.error) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
