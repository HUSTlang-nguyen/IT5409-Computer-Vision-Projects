"""Evaluate the rice counter on a fixed GinJinn2 Seeds v1 sample."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
from random import Random
from statistics import mean

from count_rice import decode, detect

RESULTS = Path(__file__).resolve().parent / "results" / "ginjinn2_counts.csv"
PER_GROUP = 8
SEED = 1202


def select_sample(annotations: dict) -> list[tuple[str, int, str, int]]:
    images = {image["id"]: image["file_name"] for image in annotations["images"]}
    categories = {category["id"] for category in annotations["categories"]}
    counts = Counter()
    for box in annotations["annotations"]:
        if box.get("iscrowd", 0):
            continue
        image_id = box["image_id"]
        _, _, width, height = box["bbox"]
        if image_id not in images or box["category_id"] not in categories or min(width, height) <= 0:
            raise ValueError(f"Invalid COCO annotation: {box['id']}")
        counts[image_id] += 1

    ordered = sorted(counts, key=lambda image_id: (counts[image_id], image_id))
    groups = ("low", "medium", "high")
    if len(ordered) < PER_GROUP * len(groups):
        raise ValueError("Expected at least 24 images with seed annotations.")

    rng = Random(SEED)
    selected = []
    for i, group in enumerate(groups):
        start = i * len(ordered) // len(groups)
        stop = (i + 1) * len(ordered) // len(groups)
        for image_id in sorted(rng.sample(ordered[start:stop], PER_GROUP)):
            selected.append((group, image_id, images[image_id], counts[image_id]))
    return selected


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="Folder containing images/ and annotations.json")
    parser.add_argument("--foreground", choices=("bright", "dark"), default="dark")
    args = parser.parse_args()

    try:
        annotations = json.loads((args.dataset / "annotations.json").read_text(encoding="utf-8"))
        images = (args.dataset / "images").resolve()
        rows = []
        for group, image_id, filename, reference in select_sample(annotations):
            image = (images / filename).resolve()
            if not image.is_relative_to(images):
                raise ValueError(f"Image is outside the images folder: {filename}")
            count = detect(decode(image.read_bytes()), foreground=args.foreground).count
            rows.append((group, image_id, filename, reference, count, abs(count - reference)))

        RESULTS.parent.mkdir(parents=True, exist_ok=True)
        with RESULTS.open("w", newline="", encoding="utf-8") as output:
            writer = csv.writer(output)
            writer.writerow(("density", "image_id", "file", "reference", "count", "absolute_error"))
            writer.writerows(rows)
        print(f"{len(rows)} images | MAE: {mean(row[-1] for row in rows):.2f} seeds/image")
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
