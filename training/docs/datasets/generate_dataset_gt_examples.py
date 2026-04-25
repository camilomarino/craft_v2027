from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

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


REPO_ROOT = Path(__file__).resolve().parents[3]
ASSET_ROOT = REPO_ROOT / "training" / "docs" / "assets" / "dataset_gt_examples"


@dataclass(frozen=True)
class OverlaySpec:
    name: str
    image_path: Path
    gt_path: Path | None = None
    parser_kind: str | None = None


def _read_rgb(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def _write_rgb(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(path), bgr)


def _scale_image_and_points(
    image: np.ndarray,
    polygons: list[np.ndarray],
    *,
    max_width: int = 1280,
) -> tuple[np.ndarray, list[np.ndarray]]:
    if image.shape[1] <= max_width:
        return image, polygons
    scale = max_width / float(image.shape[1])
    resized = cv2.resize(
        image,
        (int(round(image.shape[1] * scale)), int(round(image.shape[0] * scale))),
        interpolation=cv2.INTER_AREA,
    )
    scaled_polygons = [polygon.astype(np.float32) * scale for polygon in polygons]
    return resized, scaled_polygons


def _draw_overlay(
    image: np.ndarray,
    polygons: list[np.ndarray],
    *,
    color: tuple[int, int, int],
    title: str,
    fill_alpha: float = 0.18,
) -> np.ndarray:
    canvas = image.copy()
    overlay = image.copy()

    for polygon in polygons:
        pts = np.round(polygon).astype(np.int32).reshape(-1, 1, 2)
        cv2.fillPoly(overlay, [pts], color=color)
        cv2.polylines(canvas, [pts], isClosed=True, color=color, thickness=2)

    canvas = cv2.addWeighted(overlay, fill_alpha, canvas, 1.0 - fill_alpha, 0.0)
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


def _load_synthtext_boxes() -> tuple[np.ndarray, list[np.ndarray], list[np.ndarray]]:
    mat = sio.loadmat(REPO_ROOT / "data" / "raw" / "synthtext" / "SynthText" / "gt.mat")
    target = "8/ballet_106_0.jpg"
    imnames = mat["imnames"][0]
    sample_index = next(
        index for index, value in enumerate(imnames) if value[0] == target
    )
    image = _read_rgb(REPO_ROOT / "data" / "raw" / "synthtext" / "SynthText" / target)
    word_bb = mat["wordBB"][0][sample_index]
    char_bb = mat["charBB"][0][sample_index]

    def _boxes_to_polygons(boxes: np.ndarray) -> list[np.ndarray]:
        polygons = []
        for index in range(boxes.shape[2]):
            polygon = np.stack((boxes[0, :, index], boxes[1, :, index]), axis=1)
            polygons.append(polygon.astype(np.float32))
        return polygons

    return image, _boxes_to_polygons(word_bb), _boxes_to_polygons(char_bb)


def generate() -> None:
    specs = [
        OverlaySpec(
            name="icdar2013",
            image_path=REPO_ROOT / "data" / "raw" / "icdar2013" / "Challenge2_Training_Task12_Images" / "100.jpg",
            gt_path=REPO_ROOT / "data" / "raw" / "icdar2013" / "Challenge2_Training_Task1_GT" / "gt_100.txt",
            parser_kind="icdar2013",
        ),
        OverlaySpec(
            name="icdar2015",
            image_path=REPO_ROOT / "data" / "raw" / "icdar2015" / "ch4_training_images" / "img_48.jpg",
            gt_path=REPO_ROOT / "data" / "raw" / "icdar2015" / "ch4_training_localization_transcription_gt" / "gt_img_48.txt",
            parser_kind="icdar2015",
        ),
        OverlaySpec(
            name="icdar2017_mlt",
            image_path=REPO_ROOT / "data" / "raw" / "icdar2017_mlt" / "train_images" / "img_3253.jpg",
            gt_path=REPO_ROOT / "data" / "raw" / "icdar2017_mlt" / "train_gts" / "gt_img_3253.txt",
            parser_kind="icdar2017_mlt",
        ),
        OverlaySpec(
            name="msra_td500",
            image_path=REPO_ROOT / "data" / "raw" / "msra_td500" / "train_images" / "IMG_1832.JPG",
            gt_path=REPO_ROOT / "data" / "raw" / "msra_td500" / "train_gts" / "IMG_1832.gt",
            parser_kind="msra_td500",
        ),
        OverlaySpec(
            name="totaltext",
            image_path=REPO_ROOT / "data" / "raw" / "totaltext" / "train_images" / "img940.jpg",
            gt_path=REPO_ROOT / "data" / "raw" / "totaltext" / "train_gts" / "poly_gt_img940.txt",
            parser_kind="totaltext",
        ),
        OverlaySpec(
            name="ctw1500",
            image_path=REPO_ROOT / "data" / "raw" / "ctw1500" / "train_images" / "0056.jpg",
            gt_path=REPO_ROOT / "data" / "raw" / "ctw1500" / "train_gts" / "gt_0056.txt",
            parser_kind="ctw1500",
        ),
    ]

    color_map = {
        "icdar2013": (255, 80, 80),
        "icdar2015": (255, 160, 40),
        "icdar2017_mlt": (255, 220, 40),
        "msra_td500": (40, 210, 255),
        "totaltext": (80, 220, 120),
        "ctw1500": (200, 120, 255),
    }

    for spec in specs:
        image = _read_rgb(spec.image_path)
        polygons = _load_polygons_from_gt(spec.gt_path, spec.parser_kind)
        image, polygons = _scale_image_and_points(image, polygons)
        overlay = _draw_overlay(
            image,
            polygons,
            color=color_map[spec.name],
            title=spec.name,
        )
        _write_rgb(ASSET_ROOT / f"{spec.name}.png", overlay)

    synth_image, word_polygons, char_polygons = _load_synthtext_boxes()
    synth_image, word_polygons = _scale_image_and_points(synth_image, word_polygons)
    _, char_polygons = _scale_image_and_points(synth_image, char_polygons)
    synth_word = _draw_overlay(
        synth_image,
        word_polygons,
        color=(255, 120, 80),
        title="synthtext wordBB",
    )
    synth_char = _draw_overlay(
        synth_image,
        char_polygons,
        color=(80, 220, 255),
        title="synthtext charBB",
        fill_alpha=0.10,
    )
    _write_rgb(ASSET_ROOT / "synthtext_word.png", synth_word)
    _write_rgb(ASSET_ROOT / "synthtext_char.png", synth_char)


if __name__ == "__main__":
    generate()
