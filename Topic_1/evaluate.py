"""Reproduce the report figures and counts from the images in data/."""

import csv
from pathlib import Path

import cv2 as cv
import numpy as np

from count_rice import Detection, detect
from preprocess import decode

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"
INPUTS = {
    "original": "1_wIXlvBeAFtNVgJd49VObgQ.png",
    "salt_pepper": "1_wIXlvBeAFtNVgJd49VObgQ.png_Salt_Pepper_Noise1.png",
    "dark": "1_zd6ypc20QAIFMzrbCmJRMg.png",
    "sinus": "1_wIXlvBeAFtNVgJd49VObgQ_sinus.png",
}


def match(reference: np.ndarray, predicted: np.ndarray) -> tuple[set[int], set[int]]:
    distances = np.linalg.norm(reference[:, None] - predicted[None, :], axis=2)
    pairs = np.argwhere(distances <= 12)
    order = np.argsort(distances[pairs[:, 0], pairs[:, 1]], kind="stable")
    found_reference, found_predicted = set(), set()
    for ref, pred in pairs[order]:
        if ref not in found_reference and pred not in found_predicted:
            found_reference.add(ref)
            found_predicted.add(pred)
    return found_reference, found_predicted


def comparison(
    result: Detection, reference: np.ndarray, found_reference: set[int], found_predicted: set[int]
) -> np.ndarray:
    gray = cv.normalize(result.gray, None, 0, 245, cv.NORM_MINMAX)
    overlay = cv.cvtColor(gray, cv.COLOR_GRAY2BGR)
    for index, center in enumerate(result.centers):
        color = (122, 235, 96) if index in found_predicted else (84, 210, 255)
        contours, _ = cv.findContours(
            np.uint8(result.labels == index + 1), cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE
        )
        cv.drawContours(overlay, contours, -1, color, 1, cv.LINE_AA)
        cv.circle(overlay, tuple(np.rint(center).astype(int)), 2, color, -1, cv.LINE_AA)
    for index, center in enumerate(reference):
        if index not in found_reference:
            cv.drawMarker(overlay, tuple(np.rint(center).astype(int)), (165, 92, 255),
                          cv.MARKER_TILTED_CROSS, 11, 2, cv.LINE_AA)
    return overlay


def save_stages(result: Detection, overlay: np.ndarray, destination: Path) -> None:
    prep = result.preparation
    corrected = cv.normalize(prep.corrected, None, 0, 255, cv.NORM_MINMAX, cv.CV_8U)
    tiles = (
        ("01  Grayscale", result.gray),
        ("02  Median 3 x 3", prep.denoised),
        ("03  After periodic background check", corrected),
        ("04  Foreground contrast", prep.enhanced),
        (f"05  Otsu mask (T = {result.threshold})", result.binary),
        (f"06  Labeled grains (N = {result.count})", overlay),
    )
    tile_width, tile_height = 360, 396
    canvas = np.full((2 * tile_height, 3 * tile_width, 3), (27, 31, 36), dtype=np.uint8)
    for index, (label, frame) in enumerate(tiles):
        x, y = index % 3 * tile_width, index // 3 * tile_height
        tile = cv.resize(frame, (344, 344), interpolation=cv.INTER_AREA)
        if tile.ndim == 2:
            tile = cv.cvtColor(tile, cv.COLOR_GRAY2BGR)
        canvas[y + 8:y + 352, x + 8:x + 352] = tile
        cv.putText(canvas, label, (x + 10, y + 378), cv.FONT_HERSHEY_SIMPLEX, 0.53,
                   (237, 238, 240), 1, cv.LINE_AA)
    destination.write_bytes(cv.imencode(".png", canvas)[1].tobytes())


def synthetic_scenes():
    """Create independent layouts and exact masks for controlled noise checks."""
    cases = (
        ("clean", (384, 512), None, False),
        ("horizontal", (440, 594), 90, False),
        ("diagonal_mixed", (512, 704), 33, True),
        ("reverse_diagonal_mixed", (672, 500), -42, True),
    )
    for index, (name, (height, width), angle, mixed) in enumerate(cases):
        rng = np.random.default_rng(1202 + index)
        side = min(height, width)
        target = np.zeros((height, width), dtype=np.uint8)
        centers = []
        for y in np.linspace(0.14, 0.86, 5) * height:
            for x in np.linspace(0.12, 0.88, 6) * width:
                center = tuple(np.rint([x, y] + rng.uniform(-0.026, 0.026, 2) * side).astype(int))
                major = round(rng.uniform(0.027, 0.044) * side)
                minor = round(rng.uniform(0.013, 0.018) * side)
                cv.ellipse(target, center, (major, minor), float(rng.uniform(0, 180)), 0, 360, 1, -1)
                centers.append(center)

        yy, xx = np.ogrid[:height, :width]
        image = 92 + 70 * target + (14 * xx / width - 14 * yy / height)
        if angle is not None:
            theta = np.deg2rad(angle)
            projection = (np.cos(theta) * xx + np.sin(theta) * yy) / side
            image += 44 * np.sin(2 * np.pi * (8.3 * projection + 0.22))
        if mixed:
            image += rng.normal(0, 4, image.shape)
            impulse = rng.random(image.shape)
            image[impulse < 0.025] = 0
            image[impulse > 0.975] = 255
        yield name, np.uint8(np.clip(image, 0, 255)), target.astype(bool), np.array(centers)


def mask_iou(mask: np.ndarray, target: np.ndarray) -> float:
    foreground = mask != 0
    return np.count_nonzero(foreground & target) / np.count_nonzero(foreground | target)


def evaluate_synthetic() -> list[tuple]:
    rows = []
    for name, image, target, centers in synthetic_scenes():
        _, raw = cv.threshold(image, 0, 255, cv.THRESH_BINARY | cv.THRESH_OTSU)
        result = detect(image)
        matched, _ = match(centers, result.centers)
        rows.append((name, len(centers), result.count, len(matched),
                     f"{mask_iou(raw, target):.4f}", f"{mask_iou(result.binary, target):.4f}",
                     result.preparation.frequency is not None))
    return rows


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    images = {name: decode((DATA / filename).read_bytes()) for name, filename in INPUTS.items()}

    # The dark variant has a zero background and clearly separated grains.
    # This reference is used for scoring only, after detecting each image independently.
    _, _, stats, centers = cv.connectedComponentsWithStats(np.uint8(images["dark"] > 0))
    reference = centers[1:][stats[1:, cv.CC_STAT_AREA] >= 20]

    with (RESULTS / "counts.csv").open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow(("variant", "file", "reference", "count", "unsplit", "otsu_threshold",
                         "matched", "extra", "missed"))
        for name, image in images.items():
            result = detect(image)
            found_ref, found_pred = match(reference, result.centers)
            extra = result.count - len(found_pred)
            missed = len(reference) - len(found_ref)
            writer.writerow((name, INPUTS[name], len(reference), result.count, result.candidate_count,
                             result.threshold, len(found_pred), extra, missed))
            save_stages(result, comparison(result, reference, found_ref, found_pred), RESULTS / f"{name}.png")
            print(f"{name:12} {result.count:3}/{len(reference)}   extra={extra} missed={missed}")

    with (RESULTS / "synthetic_counts.csv").open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow(("scenario", "reference", "count", "matched", "raw_otsu_iou",
                         "preprocessed_otsu_iou", "periodic_component_detected"))
        writer.writerows(evaluate_synthetic())


if __name__ == "__main__":
    main()
