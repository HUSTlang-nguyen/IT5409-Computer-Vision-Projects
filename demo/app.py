"""Local browser demo for the two IT5409 assignments."""

import argparse
from base64 import b64encode
from functools import cache
from pathlib import Path
import sys
from threading import Lock

import cv2 as cv
from flask import Flask, abort, jsonify, request, send_file, url_for
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "Topic_1"), str(ROOT / "Topic_2")]

import cbir
import coco_data
from count_rice import detect
from evaluate import DATA, INPUTS, synthetic_scenes
from preprocess import decode as decode_gray


app = Flask(__name__, static_folder="web", static_url_path="/assets")
app.config.update(MAX_CONTENT_LENGTH=12 * 1024 * 1024, TRUSTED_HOSTS=["localhost", "127.0.0.1"])
cv.setNumThreads(1)

RICE_SAMPLES = {
    "sinus": "Sọc sinus",
    "original": "Ảnh gốc",
    "salt_pepper": "Nhiễu muối tiêu",
    "dark": "Ảnh thiếu sáng",
    "clean": "Tự sinh · Sạch",
    "horizontal": "Tự sinh · Sọc ngang",
    "diagonal_mixed": "Tự sinh · Sọc chéo và nhiễu",
    "reverse_diagonal_mixed": "Tự sinh · Sọc chéo ngược và nhiễu",
}
QUERY_SAMPLES = {
    "000000051976.jpg": "Người và ván lướt sóng",
    "000000377239.jpg": "Người, ô, túi xách và chai",
    "000000144706.jpg": "Ví dụ từ tập truy vấn COCO",
}
MODEL_LOCK = Lock()
MAX_RESULTS = 20


@cache
def synthetic_frames():
    return {name: image for name, image, _, _ in synthetic_scenes()}


@cache
def coco_split():
    gallery, queries = coco_data.split()
    return gallery, {sample.filename: sample for sample in gallery + queries}


@cache
def retrieval_engine(model):
    gallery, _ = coco_split()
    encoder = cbir.DinoEncoder(model)
    return encoder, cbir.Search(cbir.gallery_features(gallery, encoder))


def png_bytes(image):
    success, encoded = cv.imencode(".png", image)
    if not success:
        abort(500, description="Không thể tạo ảnh xem trước.")
    return encoded.tobytes()


def data_image(image):
    height, width = image.shape[:2]
    scale = 720 / max(height, width)
    if scale < 1:
        image = cv.resize(image, (max(1, round(width * scale)), max(1, round(height * scale))),
                          interpolation=cv.INTER_AREA)
    return "data:image/png;base64," + b64encode(png_bytes(image)).decode("ascii")


def uploaded_image(decode):
    content = request.get_data(cache=False)
    if not content:
        abort(400, description="Chọn ảnh mẫu hoặc tải một ảnh lên.")
    try:
        image = decode(content)
    except (cv.error, ValueError):
        abort(400, description="Không đọc được ảnh. Hãy dùng tệp PNG, JPG hoặc WebP.")
    if image.shape[0] * image.shape[1] > 8_000_000:
        abort(400, description="Ảnh vượt 8 megapixel. Hãy giảm kích thước ảnh và thử lại.")
    return image


def rice_image(name):
    if name not in RICE_SAMPLES:
        abort(404, description="Ảnh gạo mẫu không tồn tại.")
    if name in INPUTS:
        return (DATA / INPUTS[name]).read_bytes()
    return png_bytes(synthetic_frames()[name])


def mark_grains(result):
    overlay = cv.cvtColor(result.gray, cv.COLOR_GRAY2BGR)
    labels = result.labels
    boundaries = np.zeros_like(labels, dtype=bool)
    boundaries[1:, :] |= labels[1:, :] != labels[:-1, :]
    boundaries[:-1, :] |= labels[1:, :] != labels[:-1, :]
    boundaries[:, 1:] |= labels[:, 1:] != labels[:, :-1]
    boundaries[:, :-1] |= labels[:, 1:] != labels[:, :-1]
    overlay[boundaries & (labels > 0)] = (95, 233, 193)
    for x, y in np.rint(result.centers).astype(int):
        cv.circle(overlay, (x, y), 2, (95, 233, 193), -1, cv.LINE_AA)
    return overlay


@app.get("/")
def index():
    return app.send_static_file("index.html")


@app.get("/api/samples")
def samples():
    return {
        "rice": [{"id": name, "label": label, "image": url_for("rice_media", name=name)}
                 for name, label in RICE_SAMPLES.items()],
        "search": [{"id": name, "label": label, "image": url_for("coco_media", name=name)}
                   for name, label in QUERY_SAMPLES.items()],
    }


@app.get("/api/coco")
def coco_catalogue():
    gallery, images = coco_split()
    stored = {sample.image_id for sample in gallery}
    return {
        "images": [
            {
                "id": sample.filename,
                "image": url_for("coco_media", name=sample.filename),
                "labels": sorted(sample.labels),
                "split": "gallery" if sample.image_id in stored else "query",
            }
            for sample in sorted(images.values(), key=lambda item: item.image_id)
        ],
    }


@app.get("/media/rice/<name>")
def rice_media(name):
    return rice_image(name), 200, {"Content-Type": "image/png"}


@app.get("/media/coco/<name>")
def coco_media(name):
    _, images = coco_split()
    sample = images.get(name)
    if sample is None:
        abort(404, description="Ảnh không nằm trong tập COCO của đồ án.")
    coco_data.prepare_images([sample])
    return send_file(coco_data.image_path(sample), mimetype="image/jpeg")


@app.post("/api/rice")
def rice():
    sample = request.args.get("sample")
    polarity = request.args.get("foreground", "bright")
    if polarity not in ("bright", "dark"):
        abort(400, description="Cực tính hạt không hợp lệ.")
    image = decode_gray(rice_image(sample)) if sample else uploaded_image(decode_gray)
    result = detect(image, foreground=polarity)
    prep = result.preparation
    corrected = cv.normalize(prep.corrected, None, 0, 255, cv.NORM_MINMAX, cv.CV_8U)
    stages = {
        "original": result.gray,
        "median": prep.denoised,
        "fft": corrected,
        "contrast": prep.enhanced,
        "mask": result.binary,
        "count": mark_grains(result),
    }
    return {
        "count": result.count,
        "threshold": result.threshold,
        "periodic": prep.frequency is not None,
        "width": image.shape[1],
        "height": image.shape[0],
        "stages": {name: data_image(stage) for name, stage in stages.items()},
    }


@app.post("/api/search")
def search():
    model = request.args.get("model", cbir.BASE_MODEL_NAME)
    if model not in (cbir.BASE_MODEL_NAME, cbir.SMALL_MODEL_NAME):
        abort(400, description="Mô hình không hợp lệ.")
    k = request.args.get("k", type=int) if "k" in request.args else 5
    if k is None or not 1 <= k <= MAX_RESULTS:
        abort(400, description=f"Chọn từ 1 đến {MAX_RESULTS} kết quả.")

    name = request.args.get("sample")
    gallery, images = coco_split()
    query = images.get(name)
    if name and query is None:
        abort(404, description="Ảnh truy vấn mẫu không tồn tại.")
    if query is None:
        image = uploaded_image(cbir.decode)
    else:
        coco_data.prepare_images([query])
        image = cbir.read_image(query)
    with MODEL_LOCK:
        encoder, engine = retrieval_engine(model)
    matches = cbir.retrieve(image, k, gallery, engine, encoder, exclude=query)
    rows = []
    for item, score in matches:
        overlap, relevant = coco_data.relevance(query, item) if query else (None, None)
        rows.append({
            "name": item.filename,
            "image": url_for("coco_media", name=item.filename),
            "labels": sorted(item.labels),
            "score": score,
            "jaccard": overlap,
            "relevant": relevant,
        })
    return {
        "results": rows,
        "query_labels": sorted(query.labels) if query else [],
        "dimensions": encoder.embedding_size,
    }


@app.errorhandler(400)
@app.errorhandler(404)
def bad_request(error):
    return jsonify(error=error.description), error.code


@app.errorhandler(413)
def too_large(error):
    return jsonify(error="Tệp ảnh vượt dung lượng 12 MiB."), error.code


@app.errorhandler(500)
def server_error(error):
    message = getattr(error, "original_exception", None)
    if message:
        return jsonify(error="Không xử lý được ảnh. Kiểm tra dữ liệu và trọng số trong cửa sổ chạy demo."), 500
    return jsonify(error=error.description), 500


if __name__ == "__main__":
    arguments = argparse.ArgumentParser(description=__doc__)
    arguments.add_argument("--port", type=int, default=8765)
    app.run(host="127.0.0.1", port=arguments.parse_args().port)
