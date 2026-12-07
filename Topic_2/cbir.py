"""Search multi-object COCO images using DINOv2-S/14 embeddings."""

import argparse
import csv
from hashlib import sha256
from pathlib import Path
from time import perf_counter_ns
from urllib.request import urlopen

import cv2 as cv
import numpy as np
import onnxruntime as ort

from coco_data import Sample, image_path, prepare_images, relevance, split

ROOT = Path(__file__).resolve().parent
INDEX = ROOT / "data" / "index.npz"
MODEL = ROOT / "data" / "dinov2-small.onnx"
RESULTS = ROOT / "results"
MODEL_URL = "https://huggingface.co/Xenova/dinov2-small/resolve/c2bb04a/onnx/model.onnx?download=true"
MODEL_SHA256 = "83141175ec78b4ff9a2bb58a4c7c264ba0054d1c2e122e5a8114b79a8d4179ea"
INDEX_VERSION = f"{MODEL_SHA256}:cls-avgpatch-rgb224-v1"
K_VALUES = (1, 5, 10)
IMAGE_SIZE = 224
EMBEDDING_SIZE = 768
BATCH_SIZE = 8
CLS_WEIGHT = 0.65
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def download(path: Path, url: str, expected_sha256: str) -> Path:
    if path.is_file():
        return path
    print(f"Downloading {path.name}...", flush=True)
    with urlopen(url, timeout=60) as response:
        content = response.read()
    if sha256(content).hexdigest() != expected_sha256:
        raise ValueError(f"{path.name} did not match the expected SHA-256.")
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".part")
    partial.write_bytes(content)
    partial.replace(path)
    return path


def decode(content: bytes) -> np.ndarray:
    image = cv.imdecode(np.frombuffer(content, dtype=np.uint8), cv.IMREAD_COLOR)
    if image is None:
        raise ValueError("Could not decode the image.")
    return cv.cvtColor(image, cv.COLOR_BGR2RGB)


def read_image(sample: Sample) -> np.ndarray:
    return decode(image_path(sample).read_bytes())


def preprocess(image: np.ndarray) -> np.ndarray:
    height, width = image.shape[:2]
    scale = IMAGE_SIZE / max(height, width)
    width, height = max(1, round(width * scale)), max(1, round(height * scale))
    interpolation = cv.INTER_AREA if scale < 1 else cv.INTER_CUBIC
    resized = cv.resize(image, (width, height), interpolation=interpolation)
    canvas = np.zeros((IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.uint8)
    x, y = (IMAGE_SIZE - width) // 2, (IMAGE_SIZE - height) // 2
    canvas[y:y + height, x:x + width] = resized
    normalized = (canvas.astype(np.float32) / 255 - IMAGENET_MEAN) / IMAGENET_STD
    return normalized.transpose(2, 0, 1)


class DinoEncoder:
    def __init__(self) -> None:
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(download(MODEL, MODEL_URL, MODEL_SHA256)),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )

    def encode(self, images: list[np.ndarray]) -> np.ndarray:
        batch = np.ascontiguousarray(np.stack([preprocess(image) for image in images]))
        tokens = self.session.run(["last_hidden_state"], {"pixel_values": batch})[0]
        cls, patches = tokens[:, 0, :], tokens[:, 1:, :].mean(axis=1)
        cls /= np.maximum(np.linalg.norm(cls, axis=1, keepdims=True), 1e-12)
        patches /= np.maximum(np.linalg.norm(patches, axis=1, keepdims=True), 1e-12)
        return np.concatenate((np.float32(CLS_WEIGHT ** 0.5) * cls,
                               np.float32((1 - CLS_WEIGHT) ** 0.5) * patches), axis=1)


def build_index(gallery: list[Sample], encoder: DinoEncoder) -> np.ndarray:
    prepare_images(gallery)
    features = np.empty((len(gallery), EMBEDDING_SIZE), dtype=np.float32)
    print(f"Extracting DINOv2 embeddings for {len(gallery)} gallery images...", flush=True)
    for start in range(0, len(gallery), BATCH_SIZE):
        items = gallery[start:start + BATCH_SIZE]
        features[start:start + len(items)] = encoder.encode([read_image(sample) for sample in items])
    INDEX.parent.mkdir(parents=True, exist_ok=True)
    partial = INDEX.with_suffix(".part.npz")
    np.savez_compressed(
        partial,
        ids=np.array([sample.image_id for sample in gallery]),
        features=features,
        version=np.array(INDEX_VERSION),
    )
    partial.replace(INDEX)
    return features


def gallery_features(gallery: list[Sample], encoder: DinoEncoder) -> np.ndarray:
    try:
        with np.load(INDEX, allow_pickle=False) as index:
            features = index["features"]
            if (
                index["version"].item() == INDEX_VERSION
                and np.array_equal(index["ids"], [sample.image_id for sample in gallery])
                and features.shape == (len(gallery), EMBEDDING_SIZE)
                and features.dtype == np.float32
            ):
                return features
    except (OSError, KeyError, ValueError):
        pass
    return build_index(gallery, encoder)


class Search:
    def __init__(self, features: np.ndarray):
        self.features = features

    def rank(self, feature: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        if not 1 <= k <= len(self.features):
            raise ValueError(f"K must be between 1 and {len(self.features)}.")
        scores = cv.gemm(self.features, feature[:, None], 1, None, 0).ravel()
        # Sorting stably gives a deterministic order even when two scores tie.
        indices = np.argsort(-scores, kind="stable")[:k]
        return indices, scores[indices]


def contact_sheet(
    query: np.ndarray,
    query_caption: tuple[str, str],
    matches: list[tuple[np.ndarray, tuple[str, str], tuple[int, int, int]]],
    destination: Path,
) -> None:
    tiles = [(query, query_caption, (228, 158, 62)), *matches]
    columns = min(len(tiles), 6)
    rows = (len(tiles) + columns - 1) // columns
    tile_width, tile_height, photo_size = 172, 196, 152
    canvas = np.full((rows * tile_height, columns * tile_width, 3), (28, 32, 38), dtype=np.uint8)
    for position, (image, caption, color) in enumerate(tiles):
        x, y = position % columns * tile_width, position // columns * tile_height
        scale = photo_size / max(image.shape[:2])
        width, height = max(1, round(image.shape[1] * scale)), max(1, round(image.shape[0] * scale))
        thumbnail = cv.resize(image, (width, height), interpolation=cv.INTER_AREA)
        left, top = x + 9 + (photo_size - width) // 2, y + 6 + (photo_size - height) // 2
        canvas[top:top + height, left:left + width] = cv.cvtColor(thumbnail, cv.COLOR_RGB2BGR)
        cv.rectangle(canvas, (x + 8, y + 5), (x + 9 + photo_size, y + 6 + photo_size), color, 1)
        for offset, label in enumerate(caption):
            cv.putText(canvas, label, (x + 9, y + 173 + offset * 14), cv.FONT_HERSHEY_SIMPLEX, 0.35,
                       (232, 232, 232), 1, cv.LINE_AA)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(cv.imencode(".png", canvas)[1].tobytes())


def evaluate(
    queries: list[Sample], gallery: list[Sample], engine: Search, encoder: DinoEncoder
) -> None:
    prepare_images(gallery + queries)
    max_k = max(K_VALUES)
    ranks = np.arange(1, max_k + 1)
    discounts = 1 / np.log2(ranks + 1)
    results = {k: [] for k in K_VALUES}
    examples = []
    timings = []
    warmup = read_image(queries[0])
    engine.rank(encoder.encode([warmup])[0], max_k)
    print(f"Evaluating {len(queries)} held-out images...", flush=True)

    RESULTS.mkdir(parents=True, exist_ok=True)
    with (RESULTS / "per_query.csv").open("w", newline="", encoding="utf-8") as detail:
        writer = csv.writer(detail)
        writer.writerow(("query", "k", "relevant", "relevant_in_gallery", "precision", "ap",
                         "ndcg", "feature_ms", "search_ms"))
        for query in queries:
            image = read_image(query)
            started = perf_counter_ns()
            feature = encoder.encode([image])[0]
            encoded = perf_counter_ns()
            indices, _ = engine.rank(feature, max_k)
            searched = perf_counter_ns()
            feature_ms = (encoded - started) / 1e6
            search_ms = (searched - encoded) / 1e6
            timings.append((feature_ms, search_ms))

            overlaps, strictly_relevant = map(np.asarray, zip(*(relevance(query, item) for item in gallery)))
            relevant = strictly_relevant[indices]
            correct = np.cumsum(relevant)
            precision = correct / ranks
            precision_at_hits = np.cumsum(precision * relevant)
            total_relevant = int(np.count_nonzero(strictly_relevant))
            dcg = np.cumsum(overlaps[indices] * discounts)
            ideal_dcg = np.cumsum(np.sort(overlaps)[::-1][:max_k] * discounts)
            examples.append((int(correct[-1]), query, indices))
            for k in K_VALUES:
                p_at_k = precision[k - 1]
                ap_at_k = precision_at_hits[k - 1] / min(k, total_relevant)
                ndcg_at_k = dcg[k - 1] / ideal_dcg[k - 1]
                results[k].append((p_at_k, ap_at_k, ndcg_at_k))
                writer.writerow((query.filename, k, correct[k - 1], total_relevant, p_at_k, ap_at_k,
                                 ndcg_at_k, f"{feature_ms:.6f}", f"{search_ms:.6f}"))

    feature_ms, search_ms = np.mean(timings, axis=0)
    total_ms = np.sum(timings, axis=1)
    with (RESULTS / "metrics.csv").open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow(("method", "k", "queries", "precision", "map", "ndcg", "feature_ms_mean",
                         "search_ms_mean", "total_ms_mean", "total_ms_p95"))
        for k, scores in results.items():
            precision, mean_ap, ndcg = np.mean(scores, axis=0)
            writer.writerow(("dinov2_small_cls_patch", k, len(queries), precision, mean_ap, ndcg,
                             feature_ms, search_ms, np.mean(total_ms), np.percentile(total_ms, 95)))
            print(f"K={k:2}: P@K={precision:.2%}, mAP@K={mean_ap:.2%}, nDCG@K={ndcg:.2%}")
    print(f"Mean: {np.mean(total_ms):.3f} ms/query | p95: {np.percentile(total_ms, 95):.3f} ms")

    best = max(examples, key=lambda item: item[0])
    worst = min(examples, key=lambda item: item[0])
    for example, (hits, query, indices) in (("best", best), ("worst", worst)):
        preview(read_image(query), [gallery[i] for i in indices],
                RESULTS / f"{example}_k{max_k}.png", query)
        print(f"{example}: {query.filename}, {hits}/{max_k}")


def retrieve(
    image: np.ndarray,
    k: int,
    gallery: list[Sample],
    engine: Search,
    encoder: DinoEncoder,
    exclude: Sample | None = None,
) -> list[tuple[Sample, float]]:
    skip = exclude in gallery
    max_k = len(gallery) - int(skip)
    if not 1 <= k <= max_k:
        raise ValueError(f"K must be between 1 and {max_k}.")
    indices, scores = engine.rank(encoder.encode([image])[0], k + int(skip))
    return [(gallery[i], float(score)) for i, score in zip(indices, scores) if gallery[i] != exclude][:k]


def preview(
    image: np.ndarray, matches: list[Sample], destination: Path, query: Sample | None = None
) -> None:
    prepare_images(matches)
    tiles = []
    for rank, result in enumerate(matches, 1):
        color = (228, 158, 62)
        label = f"{rank}: {result.image_id:012}"
        if query is not None:
            overlap, relevant = relevance(query, result)
            color = (102, 202, 115) if relevant else (97, 98, 245)
            label += f"  J={overlap:.2f}"
        tiles.append((read_image(result), (label, label_text(result)), color))
    query_caption = ("Query", "") if query is None else (f"Q: {query.image_id:012}", label_text(query))
    contact_sheet(image, query_caption, tiles, destination)


def label_text(sample: Sample) -> str:
    labels = ", ".join(sorted(sample.labels))
    return labels if len(labels) <= 28 else labels[:25] + "..."


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("build", help="Download the dataset and build the gallery index")
    commands.add_parser("evaluate", help="Measure precision and query time at K = 1, 5, 10")
    query = commands.add_parser("query", help="Search using a file path or a COCO image filename")
    query.add_argument("image")
    query.add_argument("-k", type=int, default=10)
    args = parser.parse_args()
    cv.setNumThreads(1)
    try:
        gallery, queries = split()
        encoder = DinoEncoder()
        if args.command == "build":
            build_index(gallery, encoder)
            print(f"{len(gallery)} gallery images, {len(queries)} query images")
            return
        engine = Search(gallery_features(gallery, encoder))
        if args.command == "evaluate":
            evaluate(queries, gallery, engine, encoder)
            return
        path = Path(args.image)
        sample = next((item for item in gallery + queries if item.filename == args.image), None)
        if path.is_file():
            image = decode(path.read_bytes())
            sample = None
        elif sample:
            prepare_images([sample])
            image = read_image(sample)
        else:
            raise FileNotFoundError(f"Image not found: {args.image}")
        matches = retrieve(image, args.k, gallery, engine, encoder, exclude=sample)
        for rank, (result, score) in enumerate(matches, 1):
            print(f"{rank:2}. {result.filename:16} {score:.5f}  {', '.join(sorted(result.labels))}")
        preview(image, [result for result, _ in matches], RESULTS / "query.png", sample)
    except (OSError, RuntimeError, ValueError, cv.error) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
