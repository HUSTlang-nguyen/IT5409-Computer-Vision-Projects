"""Prepare one image or a directory of images for foreground segmentation."""

import argparse
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Literal

import cv2 as cv
import numpy as np

Foreground = Literal["bright", "dark"]
IMAGE_SUFFIXES = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}
MAX_WORK_SIDE = 768
REFERENCE_SIDE = 461


@dataclass
class Preprocessing:
    denoised: np.ndarray
    corrected: np.ndarray
    background: np.ndarray
    enhanced: np.ndarray
    frequency: tuple[float, float] | None


def decode(content: bytes) -> np.ndarray:
    image = cv.imdecode(np.frombuffer(content, dtype=np.uint8), cv.IMREAD_COLOR)
    if image is None:
        raise ValueError("Could not decode the image.")
    return cv.cvtColor(image, cv.COLOR_BGR2GRAY)


def ellipse(size: int) -> np.ndarray:
    return cv.getStructuringElement(cv.MORPH_ELLIPSE, (size, size))


def peak_offset(values: np.ndarray) -> float:
    left, center, right = np.log(np.maximum(values, 1))
    curvature = left - 2 * center + right
    if curvature >= 0:
        return 0.0
    return float(np.clip((left - right) / (2 * curvature), -0.5, 0.5))


def remove_periodic_background(
    image: np.ndarray,
) -> tuple[np.ndarray, tuple[float, float] | None]:
    height, width = image.shape
    side = min(image.shape)
    if side < 16:
        return image, None

    window = np.hanning(height)[:, None] * np.hanning(width)
    centered = (image - np.median(image)) * window
    spectrum = np.abs(np.fft.rfft2(centered, s=(2 * height, 2 * width), axes=(0, 1)))
    ys = np.fft.fftfreq(2 * height)
    xs = np.fft.rfftfreq(2 * width)
    cycles = np.hypot(ys[:, None], xs) * side
    band = (cycles >= 4) & (cycles <= 40)
    row, col = np.unravel_index(np.argmax(np.where(band, spectrum, 0)), spectrum.shape)
    strength = spectrum[row, col]
    amplitude = 2 * strength / window.sum()
    spectral_floor = max(1, np.percentile(spectrum[band], 98))
    if amplitude < 3 or strength < 6 * spectral_floor:
        return image, None

    # Refine the frequency between bins before fitting the spatial sinusoid.
    row_offsets = (row + np.array([-1, 0, 1])) % len(ys)
    fy = ys[row] + peak_offset(spectrum[row_offsets, col]) / (2 * height)
    fx = xs[col]
    if 0 < col < len(xs) - 1:
        fx += peak_offset(spectrum[row, col - 1:col + 2]) / (2 * width)

    y, x = np.ogrid[:height, :width]
    phase = 2 * np.pi * (fx * x + fy * y)
    sine, cosine = np.sin(phase), np.cos(phase)
    sample = np.s_[::3, ::3]
    sampled = image[sample]
    # A planar trend is included in the fit and preserved in the output.
    design = np.column_stack((
        np.ones(sampled.size),
        np.broadcast_to(x / width, image.shape)[sample].ravel(),
        np.broadcast_to(y / height, image.shape)[sample].ravel(),
        cosine[sample].ravel(),
        sine[sample].ravel(),
    ))
    values = sampled.ravel()
    weights = np.ones(values.size)
    for _ in range(5):
        coefficients = np.linalg.lstsq(design * weights[:, None], values * weights, rcond=None)[0]
        residuals = values - design @ coefficients
        deviation = np.median(np.abs(residuals - np.median(residuals)))
        weights = np.sqrt(np.minimum(1, max(2, 1.5 * deviation) / np.maximum(np.abs(residuals), 1e-6)))
    correction = coefficients[3] * cosine + coefficients[4] * sine
    return (image - correction).astype(np.float32), (float(fx), float(fy))


def preprocess(gray: np.ndarray, *, foreground: Foreground = "bright") -> Preprocessing:
    """Return a contrast image at the input size plus diagnostic work images."""
    if gray.ndim != 2 or gray.dtype != np.uint8 or not gray.size:
        raise ValueError("Expected a non-empty uint8 grayscale image.")
    if foreground not in ("bright", "dark"):
        raise ValueError("Foreground must be bright or dark.")

    height, width = gray.shape
    ratio = min(1, MAX_WORK_SIDE / max(gray.shape))
    work = gray
    if ratio < 1:
        size = (max(1, round(width * ratio)), max(1, round(height * ratio)))
        work = cv.resize(gray, size, interpolation=cv.INTER_AREA)

    oriented = cv.bitwise_not(work) if foreground == "dark" else work
    denoised = cv.medianBlur(oriented, 3)
    corrected, frequency = remove_periodic_background(denoised.astype(np.float32))
    scale = min(work.shape) / REFERENCE_SIDE
    background_size = max(3, round(29 * scale) | 1)
    local_size = max(3, round(25 * scale) | 1)
    background = cv.morphologyEx(corrected, cv.MORPH_OPEN, ellipse(background_size))
    residual = np.maximum(corrected - background, 0)
    local_peak = cv.dilate(residual, ellipse(local_size))
    local_scale = cv.GaussianBlur(local_peak, (0, 0), max(0.5, 12.5 * scale))
    noise_floor = np.percentile(residual, 70)
    normalized = (residual - noise_floor) / np.maximum(local_scale - noise_floor, 4)
    enhanced = np.uint8(np.clip(normalized, 0, 1) * 255)
    if ratio < 1:
        enhanced = cv.resize(enhanced, (width, height), interpolation=cv.INTER_LINEAR)
    return Preprocessing(denoised, corrected, background, enhanced, frequency)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Image file or directory of images")
    parser.add_argument("output", type=Path, help="Separate directory for the processed PNGs")
    parser.add_argument("--foreground", choices=("bright", "dark"), default="bright")
    args = parser.parse_args()
    try:
        if args.source.is_dir():
            if args.source.resolve() == args.output.resolve():
                raise ValueError("Use a separate output directory to preserve the source images.")
            sources = sorted(
                path for path in args.source.iterdir() if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
            )
        else:
            sources = [args.source]
        if not sources:
            raise ValueError("No supported image files found.")
        targets = [args.output / path.with_suffix(".png").name for path in sources]
        if len({path.name.casefold() for path in targets}) != len(targets):
            raise ValueError("Input files must have distinct names before their extensions.")
        if {path.resolve() for path in sources} & {path.resolve() for path in targets}:
            raise ValueError("Use a separate output directory to preserve the source images.")

        args.output.mkdir(parents=True, exist_ok=True)
        for source, target in zip(sources, targets):
            result = preprocess(decode(source.read_bytes()), foreground=args.foreground)
            ok, encoded = cv.imencode(".png", result.enhanced)
            if not ok:
                raise OSError(f"Could not encode {target}.")
            stream = NamedTemporaryFile(dir=target.parent, suffix=".tmp", delete=False)
            temporary = Path(stream.name)
            try:
                with stream:
                    stream.write(encoded.tobytes())
                temporary.replace(target)
            finally:
                temporary.unlink(missing_ok=True)
            print(target)
    except (OSError, ValueError, cv.error) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
