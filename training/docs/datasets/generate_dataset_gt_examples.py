from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable

import cv2
import numpy as np
import scipy.io as sio

from training.common.eval_datasets import (
    _parse_icdar2013_line,
    _parse_icdar2017_mlt_line,
    _parse_icdar_quad_line,
    _parse_msra_td500_line,
    _parse_polygon_line,
    _parse_totaltext_content,
)
from training.phase6.datasets.ddi100 import ddi_text_mask_box_stem
from training.phase6.datasets.ddi100 import ddi_yx_to_xy


REPO_ROOT = Path(__file__).resolve().parents[3]
RAW_ROOT = REPO_ROOT / "data" / "raw"
ASSET_ROOT = REPO_ROOT / "training" / "docs" / "assets" / "dataset_gt_examples"
BERRUTTI_ROOT = Path("/home/camilo.marino/berrutti_dataset_v3")
TRAIN_FRAME_SIZE = 768
STATS_SAMPLE_LIMIT = 50


@dataclass(frozen=True)
class OverlayLayer:
    polygons: list[np.ndarray]
    color: tuple[int, int, int]
    fill_alpha: float = 0.18


@dataclass(frozen=True)
class OverlaySpec:
    name: str
    image_path: Path
    layers: list[OverlayLayer]


@dataclass(frozen=True)
class DatasetGeometryStats:
    dataset: str
    split: str
    images: int
    images_with_boxes: int
    boxes: int
    mean_bbox_height_px_at_768: float
    median_bbox_height_px_at_768: float
    mean_bbox_area_percent_at_768: float


def _read_rgb(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def _write_rgb(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(path), bgr)


def _scale_image_and_layers(
    image: np.ndarray,
    layers: list[OverlayLayer],
    *,
    max_width: int = 1280,
) -> tuple[np.ndarray, list[OverlayLayer]]:
    if image.shape[1] <= max_width:
        return image, layers
    scale = max_width / float(image.shape[1])
    resized = cv2.resize(
        image,
        (int(round(image.shape[1] * scale)), int(round(image.shape[0] * scale))),
        interpolation=cv2.INTER_AREA,
    )
    scaled_layers = [
        OverlayLayer(
            polygons=[polygon.astype(np.float32) * scale for polygon in layer.polygons],
            color=layer.color,
            fill_alpha=layer.fill_alpha,
        )
        for layer in layers
    ]
    return resized, scaled_layers


def _draw_overlay(
    image: np.ndarray,
    layers: list[OverlayLayer],
    *,
    title: str,
) -> np.ndarray:
    canvas = image.copy()
    for layer in layers:
        overlay = canvas.copy()
        for polygon in layer.polygons:
            pts = np.round(polygon).astype(np.int32).reshape(-1, 1, 2)
            cv2.fillPoly(overlay, [pts], color=layer.color)
            cv2.polylines(canvas, [pts], isClosed=True, color=layer.color, thickness=2)
        canvas = cv2.addWeighted(
            overlay,
            layer.fill_alpha,
            canvas,
            1.0 - layer.fill_alpha,
            0.0,
        )
    cv2.rectangle(canvas, (12, 12), (12 + 12 * len(title), 44), (0, 0, 0), -1)
    cv2.putText(
        canvas,
        title,
        (18, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return canvas


def _load_polygons_from_gt(gt_path: Path, parser_kind: str) -> list[np.ndarray]:
    text = gt_path.read_text(encoding="utf-8")
    lines = [line for line in text.splitlines() if line.strip()]

    if parser_kind == "icdar2013":
        return [_parse_icdar2013_line(line).points for line in lines]
    if parser_kind == "icdar2015":
        return [_parse_icdar_quad_line(line).points for line in lines]
    if parser_kind == "icdar2017_mlt":
        return [_parse_icdar2017_mlt_line(line).points for line in lines]
    if parser_kind == "msra_td500":
        return [_parse_msra_td500_line(line).points for line in lines]
    if parser_kind == "totaltext":
        return [annotation.points for annotation in _parse_totaltext_content(text)]
    if parser_kind == "ctw1500":
        return [_parse_polygon_line(line).points for line in lines]
    raise ValueError(parser_kind)


def _sample_evenly(items: list, limit: int = STATS_SAMPLE_LIMIT) -> list:
    if len(items) <= limit:
        return items
    indices = np.linspace(0, len(items) - 1, limit, dtype=np.int64)
    return [items[int(index)] for index in indices]


def _polygon_height_after_square_resize(
    polygon: np.ndarray,
    image_shape: tuple[int, int],
    *,
    output_size: int = TRAIN_FRAME_SIZE,
) -> float:
    height, _width = image_shape
    scale_y = output_size / float(height)
    pts = np.asarray(polygon, dtype=np.float32)
    return float((pts[:, 1].max() - pts[:, 1].min()) * scale_y)


def _polygon_area_fraction_after_square_resize(
    polygons: list[np.ndarray],
    image_shape: tuple[int, int],
    *,
    output_size: int = TRAIN_FRAME_SIZE,
) -> float:
    if not polygons:
        return 0.0
    height, width = image_shape
    scale = np.asarray(
        [output_size / float(width), output_size / float(height)],
        dtype=np.float32,
    )
    mask = np.zeros((output_size, output_size), dtype=np.uint8)
    for polygon in polygons:
        pts = np.round(np.asarray(polygon, dtype=np.float32) * scale).astype(np.int32)
        if len(pts) >= 3:
            cv2.fillPoly(mask, [pts.reshape(-1, 1, 2)], 1)
    return float(mask.mean())


def _geometry_stats_from_samples(
    dataset: str,
    split: str,
    samples: Iterable[tuple[Path, list[np.ndarray]]],
) -> DatasetGeometryStats:
    image_count = 0
    images_with_boxes = 0
    box_count = 0
    heights: list[float] = []
    area_fractions: list[float] = []
    for image_path, polygons in samples:
        image = _read_rgb(image_path)
        image_shape = image.shape[:2]
        image_count += 1
        box_count += len(polygons)
        if polygons:
            images_with_boxes += 1
        heights.extend(
            _polygon_height_after_square_resize(polygon, image_shape)
            for polygon in polygons
        )
        area_fractions.append(
            _polygon_area_fraction_after_square_resize(polygons, image_shape)
        )
    return DatasetGeometryStats(
        dataset=dataset,
        split=split,
        images=image_count,
        images_with_boxes=images_with_boxes,
        boxes=box_count,
        mean_bbox_height_px_at_768=float(np.mean(heights)) if heights else 0.0,
        median_bbox_height_px_at_768=float(np.median(heights)) if heights else 0.0,
        mean_bbox_area_percent_at_768=100.0 * float(np.mean(area_fractions))
        if area_fractions
        else 0.0,
    )


def _stats_for_file_dataset(
    *,
    dataset_name: str,
    split: str,
    image_dir: Path,
    gt_dir: Path,
    parser_kind: str,
    gt_name: Callable[[Path], str],
) -> DatasetGeometryStats:
    image_paths = [
        path
        for path in sorted(image_dir.iterdir())
        if path.suffix.lower() in {".jpg", ".jpeg", ".png"}
        and (gt_dir / gt_name(path)).exists()
    ]
    image_paths = _sample_evenly(image_paths)
    samples = [
        (image_path, _load_polygons_from_gt(gt_dir / gt_name(image_path), parser_kind))
        for image_path in image_paths
    ]
    return _geometry_stats_from_samples(dataset_name, split, samples)


def _gt_name(prefix: str, suffix: str = ".txt") -> Callable[[Path], str]:
    return lambda image_path: f"{prefix}{image_path.stem}{suffix}"


def _find_specs(
    *,
    dataset_name: str,
    image_dir: Path,
    gt_dir: Path,
    parser_kind: str,
    gt_name: Callable[[Path], str],
    color: tuple[int, int, int],
    preferred: tuple[str, ...] = (),
) -> list[OverlaySpec]:
    image_candidates = [image_dir / name for name in preferred]
    image_candidates.extend(
        path
        for path in sorted(image_dir.iterdir())
        if path.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )
    specs: list[OverlaySpec] = []
    seen: set[Path] = set()
    for image_path in image_candidates:
        if image_path in seen or not image_path.exists():
            continue
        seen.add(image_path)
        gt_path = gt_dir / gt_name(image_path)
        if not gt_path.exists():
            continue
        polygons = _load_polygons_from_gt(gt_path, parser_kind)
        if not polygons:
            continue
        specs.append(
            OverlaySpec(
                name=dataset_name,
                image_path=image_path,
                layers=[OverlayLayer(polygons=polygons, color=color)],
            )
        )
        if len(specs) == 2:
            return specs
    raise FileNotFoundError(f"Could not find two examples for {dataset_name}.")


def _boxes_to_polygons(boxes: np.ndarray) -> list[np.ndarray]:
    boxes = np.asarray(boxes, dtype=np.float32)
    if boxes.ndim == 2:
        boxes = boxes[:, :, None]
    polygons = []
    for index in range(boxes.shape[2]):
        polygon = np.stack((boxes[0, :, index], boxes[1, :, index]), axis=1)
        polygons.append(polygon.astype(np.float32))
    return polygons


def _load_synthtext_specs() -> list[OverlaySpec]:
    mat = sio.loadmat(RAW_ROOT / "synthtext" / "SynthText" / "gt.mat")
    preferred = ["8/ballet_106_0.jpg", "1/ant+hill_100_0.jpg"]
    imnames = mat["imnames"][0]
    selected: list[tuple[int, str]] = []
    for target in preferred:
        for index, value in enumerate(imnames):
            if value[0] == target:
                selected.append((index, target))
                break
    if len(selected) < 2:
        for index, value in enumerate(imnames):
            target = value[0]
            if target.startswith("._"):
                continue
            if (RAW_ROOT / "synthtext" / "SynthText" / target).exists():
                selected.append((index, target))
            if len(selected) == 2:
                break

    specs = []
    for index, target in selected[:2]:
        specs.append(
            OverlaySpec(
                name="synthtext",
                image_path=RAW_ROOT / "synthtext" / "SynthText" / target,
                layers=[
                    OverlayLayer(
                        polygons=_boxes_to_polygons(mat["wordBB"][0][index]),
                        color=(255, 120, 80),
                        fill_alpha=0.14,
                    ),
                    OverlayLayer(
                        polygons=_boxes_to_polygons(mat["charBB"][0][index]),
                        color=(80, 220, 255),
                        fill_alpha=0.08,
                    ),
                ],
            )
        )
    return specs


def _load_ddi100_specs() -> list[OverlaySpec]:
    specs = []
    image_paths = sorted((RAW_ROOT / "ddi100" / "books").glob("**/gen_masks/*_0.png"))
    for image_path in image_paths:
        box_path = (
            image_path.parent.parent
            / "gen_boxes"
            / f"{ddi_text_mask_box_stem(image_path)}.pickle"
        )
        if not box_path.exists():
            continue
        with box_path.open("rb") as handle:
            words = pickle.load(handle)
        word_polygons: list[np.ndarray] = []
        char_polygons: list[np.ndarray] = []
        for word in words:
            if "box" in word:
                word_polygons.append(ddi_yx_to_xy(word["box"]))
            for char in word.get("chars", []):
                if "box" in char:
                    char_polygons.append(ddi_yx_to_xy(char["box"]))
        if not char_polygons:
            continue
        specs.append(
            OverlaySpec(
                name="ddi100",
                image_path=image_path,
                layers=[
                    OverlayLayer(word_polygons, color=(255, 180, 40), fill_alpha=0.10),
                    OverlayLayer(char_polygons, color=(80, 220, 255), fill_alpha=0.06),
                ],
            )
        )
        if len(specs) == 2:
            return specs
    raise FileNotFoundError("Could not find two DDI-100 examples.")


def _load_berrutti_specs() -> list[OverlaySpec]:
    specs = []
    image_dir = BERRUTTI_ROOT / "images"
    gt_path = BERRUTTI_ROOT / "bounding_boxes_lines" / "bounding_boxes_lines_via2.json"
    import json

    payload = json.loads(gt_path.read_text(encoding="utf-8"))
    records = payload.get("_via_img_metadata", payload)
    for key in sorted(records):
        record = records[key]
        if not isinstance(record, dict):
            continue
        image_path = image_dir / str(record.get("filename", ""))
        if not image_path.exists():
            continue
        polygons = _berrutti_record_polygons(record)
        if not polygons:
            continue
        specs.append(
            OverlaySpec(
                name="berrutti",
                image_path=image_path,
                layers=[OverlayLayer(polygons, color=(255, 80, 220), fill_alpha=0.14)],
            )
        )
        if len(specs) == 2:
            return specs
    raise FileNotFoundError("Could not find two Berrutti examples.")


def _berrutti_record_polygons(record: dict) -> list[np.ndarray]:
    regions = record.get("regions", [])
    region_iter = regions.values() if isinstance(regions, dict) else regions
    polygons: list[np.ndarray] = []
    for region in region_iter:
        if not isinstance(region, dict):
            continue
        shape = region.get("shape_attributes", {})
        if not isinstance(shape, dict):
            continue
        if {"x", "y", "width", "height"}.issubset(shape):
            x = float(shape["x"])
            y = float(shape["y"])
            width = float(shape["width"])
            height = float(shape["height"])
            polygons.append(
                np.asarray(
                    [
                        [x, y],
                        [x + width, y],
                        [x + width, y + height],
                        [x, y + height],
                    ],
                    dtype=np.float32,
                )
            )
        elif "all_points_x" in shape and "all_points_y" in shape:
            xs = np.asarray(shape["all_points_x"], dtype=np.float32)
            ys = np.asarray(shape["all_points_y"], dtype=np.float32)
            if len(xs) >= 3 and len(xs) == len(ys):
                polygons.append(np.stack([xs, ys], axis=1).astype(np.float32))
    return polygons


def _stats_for_synthtext() -> DatasetGeometryStats:
    mat = sio.loadmat(RAW_ROOT / "synthtext" / "SynthText" / "gt.mat")
    indices = _sample_evenly(list(range(len(mat["imnames"][0]))))
    samples = []
    for index in indices:
        rel_path = mat["imnames"][0][index][0]
        image_path = RAW_ROOT / "synthtext" / "SynthText" / rel_path
        if not image_path.exists():
            continue
        samples.append((image_path, _boxes_to_polygons(mat["wordBB"][0][index])))
    return _geometry_stats_from_samples("SynthText", "train sample", samples)


def _stats_for_ddi100() -> DatasetGeometryStats:
    image_paths = sorted((RAW_ROOT / "ddi100" / "books").glob("**/gen_masks/*_0.png"))
    image_paths = _sample_evenly(image_paths)
    samples = []
    for image_path in image_paths:
        box_path = (
            image_path.parent.parent
            / "gen_boxes"
            / f"{ddi_text_mask_box_stem(image_path)}.pickle"
        )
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
    return _geometry_stats_from_samples("DDI-100", "train sample", samples)


def _stats_for_berrutti() -> DatasetGeometryStats:
    import json

    image_dir = BERRUTTI_ROOT / "images"
    gt_path = BERRUTTI_ROOT / "bounding_boxes_lines" / "bounding_boxes_lines_via2.json"
    payload = json.loads(gt_path.read_text(encoding="utf-8"))
    records = payload.get("_via_img_metadata", payload)
    samples = []
    for key in sorted(records):
        record = records[key]
        if not isinstance(record, dict):
            continue
        image_path = image_dir / str(record.get("filename", ""))
        if image_path.exists():
            samples.append((image_path, _berrutti_record_polygons(record)))
    return _geometry_stats_from_samples("Berrutti", "all", samples)


def compute_geometry_stats() -> list[DatasetGeometryStats]:
    return [
        _stats_for_synthtext(),
        _stats_for_file_dataset(
            dataset_name="ICDAR2013",
            split="train",
            image_dir=RAW_ROOT / "icdar2013" / "Challenge2_Training_Task12_Images",
            gt_dir=RAW_ROOT / "icdar2013" / "Challenge2_Training_Task1_GT",
            parser_kind="icdar2013",
            gt_name=lambda path: f"gt_{path.stem}.txt",
        ),
        _stats_for_file_dataset(
            dataset_name="ICDAR2015",
            split="train",
            image_dir=RAW_ROOT / "icdar2015" / "ch4_training_images",
            gt_dir=RAW_ROOT / "icdar2015" / "ch4_training_localization_transcription_gt",
            parser_kind="icdar2015",
            gt_name=lambda path: f"gt_{path.stem}.txt",
        ),
        _stats_for_file_dataset(
            dataset_name="ICDAR2017-MLT",
            split="train",
            image_dir=RAW_ROOT / "icdar2017_mlt" / "train_images",
            gt_dir=RAW_ROOT / "icdar2017_mlt" / "train_gts",
            parser_kind="icdar2017_mlt",
            gt_name=lambda path: f"gt_{path.stem}.txt",
        ),
        _stats_for_file_dataset(
            dataset_name="MSRA-TD500",
            split="train",
            image_dir=RAW_ROOT / "msra_td500" / "train_images",
            gt_dir=RAW_ROOT / "msra_td500" / "train_gts",
            parser_kind="msra_td500",
            gt_name=lambda path: f"{path.stem}.gt",
        ),
        _stats_for_file_dataset(
            dataset_name="Total-Text",
            split="train",
            image_dir=RAW_ROOT / "totaltext" / "train_images",
            gt_dir=RAW_ROOT / "totaltext" / "train_gts",
            parser_kind="totaltext",
            gt_name=lambda path: f"poly_gt_{path.stem}.txt",
        ),
        _stats_for_file_dataset(
            dataset_name="CTW1500",
            split="train",
            image_dir=RAW_ROOT / "ctw1500" / "train_images",
            gt_dir=RAW_ROOT / "ctw1500" / "train_gts",
            parser_kind="ctw1500",
            gt_name=lambda path: f"gt_{path.stem}.txt",
        ),
        _stats_for_ddi100(),
        _stats_for_berrutti(),
    ]


def format_geometry_stats_markdown(stats: list[DatasetGeometryStats]) -> str:
    lines = [
        "| Dataset | Split/sample | Images measured | Images with boxes | Boxes | Mean bbox height @768 (px) | Median bbox height @768 (px) | Mean image area covered by bboxes |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for item in stats:
        lines.append(
            "| "
            f"`{item.dataset}` | {item.split} | {item.images} | "
            f"{item.images_with_boxes} | {item.boxes} | "
            f"{item.mean_bbox_height_px_at_768:.1f} | "
            f"{item.median_bbox_height_px_at_768:.1f} | "
            f"{item.mean_bbox_area_percent_at_768:.2f}% |"
        )
    return "\n".join(lines)


def generate() -> None:
    specs = []
    specs.extend(_load_synthtext_specs())
    specs.extend(
        _find_specs(
            dataset_name="icdar2013",
            image_dir=RAW_ROOT / "icdar2013" / "Challenge2_Training_Task12_Images",
            gt_dir=RAW_ROOT / "icdar2013" / "Challenge2_Training_Task1_GT",
            parser_kind="icdar2013",
            gt_name=lambda path: f"gt_{path.stem}.txt",
            color=(255, 80, 80),
            preferred=("100.jpg", "101.jpg"),
        )
    )
    specs.extend(
        _find_specs(
            dataset_name="icdar2015",
            image_dir=RAW_ROOT / "icdar2015" / "ch4_training_images",
            gt_dir=RAW_ROOT / "icdar2015" / "ch4_training_localization_transcription_gt",
            parser_kind="icdar2015",
            gt_name=lambda path: f"gt_{path.stem}.txt",
            color=(255, 160, 40),
            preferred=("img_48.jpg", "img_100.jpg"),
        )
    )
    specs.extend(
        _find_specs(
            dataset_name="icdar2017_mlt",
            image_dir=RAW_ROOT / "icdar2017_mlt" / "train_images",
            gt_dir=RAW_ROOT / "icdar2017_mlt" / "train_gts",
            parser_kind="icdar2017_mlt",
            gt_name=lambda path: f"gt_{path.stem}.txt",
            color=(255, 220, 40),
            preferred=("img_3253.jpg", "img_3254.jpg"),
        )
    )
    specs.extend(
        _find_specs(
            dataset_name="msra_td500",
            image_dir=RAW_ROOT / "msra_td500" / "train_images",
            gt_dir=RAW_ROOT / "msra_td500" / "train_gts",
            parser_kind="msra_td500",
            gt_name=lambda path: f"{path.stem}.gt",
            color=(40, 210, 255),
            preferred=("IMG_1832.JPG", "IMG_1833.JPG"),
        )
    )
    specs.extend(
        _find_specs(
            dataset_name="totaltext",
            image_dir=RAW_ROOT / "totaltext" / "train_images",
            gt_dir=RAW_ROOT / "totaltext" / "train_gts",
            parser_kind="totaltext",
            gt_name=lambda path: f"poly_gt_{path.stem}.txt",
            color=(80, 220, 120),
            preferred=("img940.jpg", "img941.jpg"),
        )
    )
    specs.extend(
        _find_specs(
            dataset_name="ctw1500",
            image_dir=RAW_ROOT / "ctw1500" / "train_images",
            gt_dir=RAW_ROOT / "ctw1500" / "train_gts",
            parser_kind="ctw1500",
            gt_name=lambda path: f"gt_{path.stem}.txt",
            color=(200, 120, 255),
            preferred=("0056.jpg", "0057.jpg"),
        )
    )
    specs.extend(_load_ddi100_specs())
    specs.extend(_load_berrutti_specs())

    counts: dict[str, int] = {}
    for spec in specs:
        counts[spec.name] = counts.get(spec.name, 0) + 1
        image = _read_rgb(spec.image_path)
        image, layers = _scale_image_and_layers(image, spec.layers)
        index = counts[spec.name]
        overlay = _draw_overlay(
            image,
            layers,
            title=f"{spec.name} #{index}",
        )
        _write_rgb(ASSET_ROOT / f"{spec.name}_{index:02d}.png", overlay)


if __name__ == "__main__":
    generate()
