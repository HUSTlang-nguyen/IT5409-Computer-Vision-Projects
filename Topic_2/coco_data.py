"""Deterministic multi-object subset of COCO 2017 validation images."""

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
from pathlib import Path
from random import Random
import shutil
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import ZipFile

DATA = Path(__file__).resolve().parent / "data"
ANNOTATIONS = DATA / "instances_val2017.json"
IMAGES = DATA / "val2017"
COCO_URL = "https://s3.amazonaws.com/images.cocodataset.org"
GALLERY_SIZE = 384
QUERY_SIZE = 96
SEED = 28


@dataclass(frozen=True)
class Sample:
    image_id: int
    filename: str
    labels: frozenset[str]


def relevance(left: Sample, right: Sample) -> tuple[float, bool]:
    shared = len(left.labels & right.labels)
    overlap = shared / len(left.labels | right.labels)
    return overlap, shared >= 2 and overlap >= 0.5


def read_annotations() -> dict:
    if not ANNOTATIONS.is_file():
        print("Downloading the official COCO 2017 annotations (253 MB)...", flush=True)
        DATA.mkdir(parents=True, exist_ok=True)
        url = f"{COCO_URL}/annotations/annotations_trainval2017.zip"
        with TemporaryDirectory(dir=DATA) as temp:
            archive = Path(temp) / "annotations.zip"
            with urlopen(url, timeout=60) as response, archive.open("wb") as stream:
                shutil.copyfileobj(response, stream)
            with ZipFile(archive) as source:
                extracted = Path(temp) / ANNOTATIONS.name
                extracted.write_bytes(source.read(f"annotations/{ANNOTATIONS.name}"))
            extracted.replace(ANNOTATIONS)
    return json.loads(ANNOTATIONS.read_bytes())


def split() -> tuple[list[Sample], list[Sample]]:
    info = read_annotations()
    categories = {entry["id"]: entry["name"] for entry in info["categories"]}
    image_labels = defaultdict(set)
    for annotation in info["annotations"]:
        if not annotation["iscrowd"]:
            image_labels[annotation["image_id"]].add(categories[annotation["category_id"]])
    candidates = [
        Sample(row["id"], row["file_name"], frozenset(image_labels[row["id"]]))
        for row in sorted(info["images"], key=lambda image: image["id"])
        if len(image_labels[row["id"]]) >= 2
    ]
    Random(SEED).shuffle(candidates)
    gallery = candidates[:GALLERY_SIZE]
    queries = []
    for item in candidates[GALLERY_SIZE:]:
        if sum(relevance(item, stored)[1] for stored in gallery) >= 2:
            queries.append(item)
            if len(queries) == QUERY_SIZE:
                break
    if len(queries) != QUERY_SIZE:
        raise ValueError("The COCO annotations did not yield enough eligible query images.")
    return gallery, queries


def image_path(sample: Sample) -> Path:
    return IMAGES / sample.filename


def fetch_image(sample: Sample) -> None:
    path = image_path(sample)
    url = f"{COCO_URL}/val2017/{sample.filename}"
    for attempt in range(3):
        try:
            with urlopen(url, timeout=30) as response:
                content = response.read()
            if not content.startswith(b"\xff\xd8") or not content.endswith(b"\xff\xd9"):
                raise ValueError("Invalid or incomplete JPEG data.")
            partial = path.with_suffix(".part")
            partial.write_bytes(content)
            partial.replace(path)
            return
        except (OSError, ValueError) as exc:
            if attempt == 2:
                raise RuntimeError(f"Could not download COCO image {sample.filename}.") from exc


def prepare_images(samples: list[Sample]) -> None:
    missing = [sample for sample in samples if not image_path(sample).is_file()]
    if missing:
        print(f"Downloading {len(missing)} COCO validation images...", flush=True)
        IMAGES.mkdir(parents=True, exist_ok=True)
        with ThreadPoolExecutor(max_workers=12) as pool:
            list(pool.map(fetch_image, missing))
