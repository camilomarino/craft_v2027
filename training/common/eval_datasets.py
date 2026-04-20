from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any, Callable

import numpy as np

from .evaluation import EvalAnnotation, EvalSample

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".gif"}


def _read_lines(annotation_path: Path) -> list[str]:
    return [
        line
        for line in annotation_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _split_csv(line: str) -> list[str]:
    return [part.strip() for part in line.encode("utf-8").decode("utf-8-sig").split(",")]


def _to_float(value: str) -> float:
    return float(value.strip().strip('"').strip("'"))


def _to_int(value: str) -> int:
    return int(round(_to_float(value)))


def _polygon_annotation(
    points: np.ndarray,
    *,
    text: str = "",
    ignore: bool = False,
) -> EvalAnnotation:
    return EvalAnnotation(points=points.astype(np.float32), text=text, ignore=ignore)


def _parse_icdar2013_line(line: str) -> EvalAnnotation:
    try:
        parts = _split_csv(line)
        coords = np.asarray([_to_int(parts[idx]) for idx in range(4)], dtype=np.float32)
        text = ",".join(parts[4:]).strip().strip('"')
    except (IndexError, ValueError):
        parts = [part for part in re.split(r"\s+", line.encode("utf-8").decode("utf-8-sig").strip()) if part]
        coords = np.asarray([_to_int(parts[idx]) for idx in range(4)], dtype=np.float32)
        text = " ".join(parts[4:]).strip().strip('"')
    x_min, y_min, x_max, y_max = coords.tolist()
    points = np.asarray(
        [
            [x_min, y_min],
            [x_max, y_min],
            [x_max, y_max],
            [x_min, y_max],
        ],
        dtype=np.float32,
    )
    return _polygon_annotation(points, text=text, ignore=text in {"###", ""})


def _parse_icdar_quad_line(line: str) -> EvalAnnotation:
    parts = _split_csv(line)
    coords = np.asarray([_to_int(parts[idx]) for idx in range(8)], dtype=np.float32)
    text = ",".join(parts[8:]).strip()
    return _polygon_annotation(
        coords.reshape(4, 2),
        text=text,
        ignore=text in {"###", ""},
    )


def _parse_icdar2017_mlt_line(line: str) -> EvalAnnotation:
    parts = _split_csv(line)
    coords = np.asarray([_to_int(parts[idx]) for idx in range(8)], dtype=np.float32)
    if len(parts) >= 10:
        text = ",".join(parts[9:]).strip()
    elif len(parts) == 9:
        text = parts[8].strip()
    else:
        text = ""
    return _polygon_annotation(
        coords.reshape(4, 2),
        text=text,
        ignore=text in {"###", ""},
    )


def _rotated_rect_to_polygon(
    x_center: float,
    y_center: float,
    width: float,
    height: float,
    angle_radians: float,
) -> np.ndarray:
    half_w = width / 2.0
    half_h = height / 2.0
    corners = np.asarray(
        [
            [-half_w, -half_h],
            [half_w, -half_h],
            [half_w, half_h],
            [-half_w, half_h],
        ],
        dtype=np.float32,
    )
    cos_theta = math.cos(angle_radians)
    sin_theta = math.sin(angle_radians)
    rotation = np.asarray(
        [[cos_theta, -sin_theta], [sin_theta, cos_theta]],
        dtype=np.float32,
    )
    rotated = corners @ rotation.T
    rotated[:, 0] += x_center
    rotated[:, 1] += y_center
    return rotated


def _parse_msra_td500_line(line: str) -> EvalAnnotation:
    tokens = [token for token in re.split(r"[\s,]+", line.strip()) if token]
    numeric_tokens = []
    for token in tokens:
        try:
            numeric_tokens.append(float(token))
        except ValueError:
            continue
    if len(numeric_tokens) < 5:
        raise ValueError(f"Could not parse MSRA-TD500 annotation line: {line}")
    x_top_left, y_top_left, width, height, angle = numeric_tokens[-5:]
    x_center = x_top_left + (width / 2.0)
    y_center = y_top_left + (height / 2.0)
    points = _rotated_rect_to_polygon(x_center, y_center, width, height, angle)
    return _polygon_annotation(points, text="", ignore=False)


def _parse_polygon_line(line: str) -> EvalAnnotation:
    parts = _split_csv(line)
    numeric_values: list[float] = []
    split_index = len(parts)
    for idx, part in enumerate(parts):
        try:
            numeric_values.append(_to_float(part))
        except ValueError:
            split_index = idx
            break
    if len(numeric_values) < 8 or len(numeric_values) % 2 != 0:
        raise ValueError(f"Could not parse polygon annotation line: {line}")
    points = np.asarray(numeric_values, dtype=np.float32).reshape(-1, 2)
    text = ",".join(parts[split_index:]).strip() if split_index < len(parts) else ""
    return _polygon_annotation(points, text=text, ignore=text in {"###", ""})


def _parse_totaltext_line(line: str) -> EvalAnnotation:
    try:
        return _parse_polygon_line(line)
    except ValueError:
        pass

    legacy_match = re.search(
        r"x:\s*\[\[([^\]]+)\]\],\s*y:\s*\[\[([^\]]+)\]\].*transcriptions:\s*\[u'([^']*)'\]",
        line,
    )
    if legacy_match is None:
        raise ValueError(f"Could not parse Total-Text annotation line: {line}")

    x_values = [float(token) for token in legacy_match.group(1).split()]
    y_values = [float(token) for token in legacy_match.group(2).split()]
    if len(x_values) != len(y_values) or len(x_values) < 3:
        raise ValueError(f"Invalid Total-Text polygon coordinates: {line}")
    points = np.asarray(list(zip(x_values, y_values)), dtype=np.float32)
    text = legacy_match.group(3).strip()
    return _polygon_annotation(points, text=text, ignore=text in {"###", "", "#"})


def _parse_totaltext_content(content: str) -> list[EvalAnnotation]:
    matches = re.finditer(
        r"x:\s*\[\[([^\]]+)\]\],\s*y:\s*\[\[([^\]]+)\]\],\s*ornt:\s*\[u'([^']*)'\],\s*transcriptions:\s*\[u'([^']*)'\]",
        content,
        re.MULTILINE | re.DOTALL,
    )
    annotations = []
    for match in matches:
        x_values = [float(token) for token in match.group(1).split()]
        y_values = [float(token) for token in match.group(2).split()]
        text = match.group(4).strip()
        ignore = text in {"###", "", "#"}
        min_vertices = 1 if ignore else 3
        if len(x_values) != len(y_values) or len(x_values) < min_vertices:
            raise ValueError(f"Invalid Total-Text polygon coordinates: {match.group(0)}")
        points = np.asarray(list(zip(x_values, y_values)), dtype=np.float32)
        annotations.append(_polygon_annotation(points, text=text, ignore=ignore))
    if annotations:
        return annotations
    return [_parse_totaltext_line(line) for line in _read_lines_from_text(content)]


def _read_lines_from_text(content: str) -> list[str]:
    return [line for line in content.splitlines() if line.strip()]


def _iter_image_files(image_dir: Path) -> list[Path]:
    return sorted(
        path
        for path in image_dir.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )


def _find_gt_path(gt_dir: Path, image_stem: str, candidates: tuple[str, ...]) -> Path | None:
    for pattern in candidates:
        candidate = gt_dir / pattern.format(stem=image_stem)
        if candidate.exists():
            return candidate
    return None


def _build_eval_samples(
    *,
    dataset_name: str,
    image_dir: Path,
    gt_dir: Path,
    split: str,
    gt_candidates: tuple[str, ...],
    annotation_parser: Callable[[str], EvalAnnotation],
) -> list[EvalSample]:
    samples: list[EvalSample] = []
    for image_path in _iter_image_files(image_dir):
        gt_path = _find_gt_path(gt_dir, image_path.stem, gt_candidates)
        if gt_path is None:
            continue
        annotations = [annotation_parser(line) for line in _read_lines(gt_path)]
        samples.append(
            EvalSample(
                image_path=image_path,
                annotations=annotations,
                sample_id=image_path.stem,
                raw={"split": split, "dataset_name": dataset_name},
            )
        )
    return samples


def load_icdar2013_eval_samples(
    root: str | Path,
    *,
    split: str = "test",
) -> list[EvalSample]:
    base = Path(root)
    if split == "train":
        image_dir = base / "Challenge2_Training_Task12_Images"
        gt_dir = base / "Challenge2_Training_Task1_GT"
    else:
        image_dir = base / "Challenge2_Test_Task12_Images"
        gt_dir = base / "Challenge2_Test_Task1_GT"
    return _build_eval_samples(
        dataset_name="icdar2013",
        image_dir=image_dir,
        gt_dir=gt_dir,
        split=split,
        gt_candidates=("gt_{stem}.txt", "{stem}.txt"),
        annotation_parser=_parse_icdar2013_line,
    )


def load_icdar2015_eval_samples(
    root: str | Path,
    *,
    split: str = "test",
) -> list[EvalSample]:
    base = Path(root)
    if split == "train":
        image_dir = base / "ch4_training_images"
        gt_dir = base / "ch4_training_localization_transcription_gt"
    else:
        image_dir = base / "ch4_test_images"
        gt_dir = base / "ch4_test_localization_transcription_gt"
    return _build_eval_samples(
        dataset_name="icdar2015",
        image_dir=image_dir,
        gt_dir=gt_dir,
        split=split,
        gt_candidates=("gt_{stem}.txt", "{stem}.txt"),
        annotation_parser=_parse_icdar_quad_line,
    )


def load_icdar2017_mlt_eval_samples(
    root: str | Path,
    *,
    split: str = "test",
) -> list[EvalSample]:
    base = Path(root)
    image_dir = base / f"{split}_images"
    gt_dir = base / f"{split}_gts"
    return _build_eval_samples(
        dataset_name="icdar2017_mlt",
        image_dir=image_dir,
        gt_dir=gt_dir,
        split=split,
        gt_candidates=("gt_{stem}.txt", "{stem}.txt"),
        annotation_parser=_parse_icdar2017_mlt_line,
    )


def load_msra_td500_eval_samples(
    root: str | Path,
    *,
    split: str = "test",
) -> list[EvalSample]:
    base = Path(root)
    return _build_eval_samples(
        dataset_name="msra_td500",
        image_dir=base / f"{split}_images",
        gt_dir=base / f"{split}_gts",
        split=split,
        gt_candidates=("{stem}.gt", "gt_{stem}.txt", "{stem}.txt"),
        annotation_parser=_parse_msra_td500_line,
    )


def load_totaltext_eval_samples(
    root: str | Path,
    *,
    split: str = "test",
) -> list[EvalSample]:
    base = Path(root)
    image_dir = base / f"{split}_images"
    gt_dir = base / f"{split}_gts"
    samples: list[EvalSample] = []
    for image_path in _iter_image_files(image_dir):
        gt_path = _find_gt_path(
            gt_dir,
            image_path.stem,
            ("poly_gt_{stem}.txt", "gt_{stem}.txt", "{stem}.txt"),
        )
        if gt_path is None:
            continue
        content = gt_path.read_text(encoding="utf-8")
        annotations = _parse_totaltext_content(content)
        samples.append(
            EvalSample(
                image_path=image_path,
                annotations=annotations,
                sample_id=image_path.stem,
                raw={"split": split, "dataset_name": "totaltext"},
            )
        )
    return samples


def load_ctw1500_eval_samples(
    root: str | Path,
    *,
    split: str = "test",
) -> list[EvalSample]:
    base = Path(root)
    return _build_eval_samples(
        dataset_name="ctw1500",
        image_dir=base / f"{split}_images",
        gt_dir=base / f"{split}_gts",
        split=split,
        gt_candidates=("gt_{stem}.txt", "{stem}.txt"),
        annotation_parser=_parse_polygon_line,
    )


EVAL_DATASET_LOADERS: dict[str, Any] = {
    "ctw1500": load_ctw1500_eval_samples,
    "custom_data": load_icdar2015_eval_samples,
    "icdar2013": load_icdar2013_eval_samples,
    "icdar2015": load_icdar2015_eval_samples,
    "icdar2017_mlt": load_icdar2017_mlt_eval_samples,
    "msra_td500": load_msra_td500_eval_samples,
    "totaltext": load_totaltext_eval_samples,
}


def load_eval_samples(
    dataset_name: str,
    *,
    root: str | Path,
    split: str = "test",
) -> list[EvalSample]:
    try:
        loader = EVAL_DATASET_LOADERS[dataset_name]
    except KeyError as exc:
        known = ", ".join(sorted(EVAL_DATASET_LOADERS))
        raise ValueError(
            f"Unknown eval dataset '{dataset_name}'. Known datasets: {known}"
        ) from exc
    return loader(root, split=split)
