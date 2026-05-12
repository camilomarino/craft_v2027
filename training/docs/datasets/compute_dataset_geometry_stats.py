from __future__ import annotations

import json
import pickle
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import scipy.io as sio

from training.common.eval_datasets import load_eval_samples
from training.phase6.datasets.ddi100 import ddi_text_mask_box_stem, ddi_yx_to_xy

REPO_ROOT = Path(__file__).resolve().parents[3]
RAW_ROOT = REPO_ROOT / "data" / "raw"
BERRUTTI_ROOT = Path("/home/camilo.marino/berrutti_dataset_v3")
TRAIN_FRAME_SIZE = 768
SAMPLE_LIMIT = 50


@dataclass(frozen=True)
class GeometryStats:
    dataset: str
    split: str
    images: int
    images_with_boxes: int
    boxes: int
    mean_height: float
    median_height: float
    mean_area_percent: float


def _sample_evenly(items: list, limit: int = SAMPLE_LIMIT) -> list:
    if len(items) <= limit:
        return items
    indices = np.linspace(0, len(items) - 1, limit, dtype=np.int64)
    return [items[int(index)] for index in indices]


def _image_shape(path: Path) -> tuple[int, int]:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(path)
    height, width = image.shape[:2]
    return height, width


def _polygon_height_at_768(points: np.ndarray, image_shape: tuple[int, int]) -> float:
    height, _width = image_shape
    polygon = np.asarray(points, dtype=np.float32)
    return float((polygon[:, 1].max() - polygon[:, 1].min()) * TRAIN_FRAME_SIZE / height)


def _polygon_area_percent_at_768(points: np.ndarray, image_shape: tuple[int, int]) -> float:
    height, width = image_shape
    polygon = np.asarray(points, dtype=np.float32)
    area = abs(float(cv2.contourArea(polygon)))
    # Square resize to the 768 training frame multiplies area by sx * sy.
    scaled_area = area * (TRAIN_FRAME_SIZE / width) * (TRAIN_FRAME_SIZE / height)
    return 100.0 * scaled_area / float(TRAIN_FRAME_SIZE * TRAIN_FRAME_SIZE)


def _stats_from_samples(
    dataset: str,
    split: str,
    samples: list[tuple[Path, list[np.ndarray]]],
) -> GeometryStats:
    heights: list[float] = []
    area_per_image: list[float] = []
    images_with_boxes = 0
    boxes = 0
    for image_path, polygons in samples:
        shape = _image_shape(image_path)
        boxes += len(polygons)
        images_with_boxes += int(bool(polygons))
        heights.extend(_polygon_height_at_768(polygon, shape) for polygon in polygons)
        # This is sum-of-box-area percentage, not exact union. Overlap is usually small
        # enough for this to be a useful signal-density diagnostic.
        area_per_image.append(
            sum(_polygon_area_percent_at_768(polygon, shape) for polygon in polygons)
        )
    return GeometryStats(
        dataset=dataset,
        split=split,
        images=len(samples),
        images_with_boxes=images_with_boxes,
        boxes=boxes,
        mean_height=float(np.mean(heights)) if heights else 0.0,
        median_height=float(np.median(heights)) if heights else 0.0,
        mean_area_percent=float(np.mean(area_per_image)) if area_per_image else 0.0,
    )


def _boxes_to_polygons(boxes: np.ndarray) -> list[np.ndarray]:
    boxes = np.asarray(boxes, dtype=np.float32)
    if boxes.ndim == 2:
        boxes = boxes[:, :, None]
    return [
        np.stack((boxes[0, :, index], boxes[1, :, index]), axis=1).astype(np.float32)
        for index in range(boxes.shape[2])
    ]


def _synthtext_stats() -> GeometryStats:
    mat = sio.loadmat(RAW_ROOT / "synthtext" / "SynthText" / "gt.mat")
    indices = _sample_evenly(list(range(len(mat["imnames"][0]))))
    samples = []
    for index in indices:
        rel_path = mat["imnames"][0][index][0]
        image_path = RAW_ROOT / "synthtext" / "SynthText" / rel_path
        if image_path.exists():
            samples.append((image_path, _boxes_to_polygons(mat["wordBB"][0][index])))
    return _stats_from_samples("SynthText", "train sample", samples)


def _eval_dataset_stats(dataset: str, root: Path, split: str) -> GeometryStats:
    eval_samples = load_eval_samples(dataset, root=root, split=split, max_samples=SAMPLE_LIMIT)
    samples = [
        (
            sample.image_path,
            [np.asarray(annotation.points, dtype=np.float32) for annotation in sample.annotations if not annotation.ignore],
        )
        for sample in eval_samples
    ]
    display = {
        "icdar2013": "ICDAR2013",
        "icdar2015": "ICDAR2015",
        "icdar2017_mlt": "ICDAR2017-MLT",
        "msra_td500": "MSRA-TD500",
        "totaltext": "Total-Text",
        "ctw1500": "CTW1500",
        "berrutti": "Berrutti",
    }.get(dataset, dataset)
    return _stats_from_samples(display, split, samples)


def _ddi100_stats() -> GeometryStats:
    image_paths = _sample_evenly(sorted((RAW_ROOT / "ddi100" / "books").glob("**/gen_masks/*_0.png")))
    samples = []
    for image_path in image_paths:
        box_path = image_path.parent.parent / "gen_boxes" / f"{ddi_text_mask_box_stem(image_path)}.pickle"
        if not box_path.exists():
            continue
        with box_path.open("rb") as handle:
            words = pickle.load(handle)
        polygons = [
            ddi_yx_to_xy(word["box"])
            for word in words
            if isinstance(word, dict) and "box" in word
        ]
        samples.append((image_path, polygons))
    return _stats_from_samples("DDI-100", "train sample", samples)


def main() -> int:
    stats = [
        _synthtext_stats(),
        _eval_dataset_stats("icdar2013", RAW_ROOT / "icdar2013", "train"),
        _eval_dataset_stats("icdar2015", RAW_ROOT / "icdar2015", "train"),
        _eval_dataset_stats("icdar2017_mlt", RAW_ROOT / "icdar2017_mlt", "train"),
        _eval_dataset_stats("msra_td500", RAW_ROOT / "msra_td500", "train"),
        _eval_dataset_stats("totaltext", RAW_ROOT / "totaltext", "train"),
        _eval_dataset_stats("ctw1500", RAW_ROOT / "ctw1500", "train"),
        _ddi100_stats(),
        _eval_dataset_stats("berrutti", BERRUTTI_ROOT, "all"),
    ]
    print("| Dataset | Split/sample | Images measured | Images with boxes | Boxes | Mean bbox height @768 (px) | Median bbox height @768 (px) | Mean bbox area / image |")
    print("|---|---|---:|---:|---:|---:|---:|---:|")
    for item in stats:
        print(
            f"| `{item.dataset}` | {item.split} | {item.images} | {item.images_with_boxes} | "
            f"{item.boxes} | {item.mean_height:.1f} | {item.median_height:.1f} | "
            f"{item.mean_area_percent:.2f}% |"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
