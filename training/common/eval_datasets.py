from __future__ import annotations

import json
import math
import pickle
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


def _order_xy_quad(points: np.ndarray) -> np.ndarray:
    pts = np.asarray(points, dtype=np.float32).reshape(4, 2)
    center = pts.mean(axis=0)
    angles = np.arctan2(pts[:, 1] - center[1], pts[:, 0] - center[0])
    ordered = pts[np.argsort(angles)].astype(np.float32)
    start = int(np.argmin(ordered.sum(axis=1)))
    ordered = np.roll(ordered, -start, axis=0)
    if ordered[1, 0] < ordered[-1, 0]:
        ordered = np.concatenate([ordered[:1], ordered[:0:-1]], axis=0)
    return ordered.astype(np.float32)


def _ddi_yx_to_xy(points: Any) -> np.ndarray:
    pts = np.asarray(points, dtype=np.float32).reshape(-1, 2)
    if pts.shape[0] != 4:
        raise ValueError(f"Expected a 4-point DDI box, got shape {pts.shape}.")
    return _order_xy_quad(pts[:, [1, 0]])


def _ddi_word_polygon_from_chars(char_boxes: list[np.ndarray]) -> np.ndarray:
    points = np.concatenate(char_boxes, axis=0)
    x_min, y_min = points.min(axis=0)
    x_max, y_max = points.max(axis=0)
    return np.asarray(
        [[x_min, y_min], [x_max, y_min], [x_max, y_max], [x_min, y_max]],
        dtype=np.float32,
    )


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


def _normalize_synthtext_image_name(raw_name: Any) -> str:
    if isinstance(raw_name, bytes):
        return raw_name.decode("utf-8")
    if isinstance(raw_name, np.ndarray):
        if raw_name.size == 0:
            return ""
        return _normalize_synthtext_image_name(raw_name.flat[0])
    return str(raw_name)


def _normalize_synthtext_text(raw_text: Any) -> str:
    if isinstance(raw_text, bytes):
        return raw_text.decode("utf-8")
    if isinstance(raw_text, np.ndarray):
        if raw_text.size == 0:
            return ""
        return _normalize_synthtext_text(raw_text.flat[0])
    return str(raw_text)


def _flatten_synthtext_words(raw_words: Any) -> list[str]:
    words: list[str] = []
    for entry in np.ravel(raw_words):
        text = _normalize_synthtext_text(entry)
        parts = re.split(r" \n|\n |\n| ", text.strip())
        words.extend(part for part in parts if part)
    return words


def _synthtext_word_boxes_to_polygons(raw_boxes: Any) -> np.ndarray:
    boxes = np.asarray(raw_boxes, dtype=np.float32)
    if boxes.ndim == 3:
        return boxes.transpose((2, 1, 0))
    if boxes.ndim == 2:
        return np.expand_dims(boxes, axis=0).transpose((0, 2, 1))
    raise ValueError(f"Unexpected SynthText word box shape: {boxes.shape}")


def load_synthtext_eval_samples(
    root: str | Path,
    *,
    split: str = "test",
) -> list[EvalSample]:
    from scipy import io as scio

    base = Path(root)
    gt_path = base / "gt.mat"
    gt = scio.loadmat(gt_path)
    image_names = gt["imnames"][0]
    image_words = gt["txt"][0]
    image_boxes = gt["wordBB"][0]

    if split in {"test", "val", "validation"}:
        limit = min(len(image_boxes), 100)
    elif split in {"train", "full", "all"}:
        limit = len(image_boxes)
    else:
        raise ValueError(
            "Unknown SynthText split "
            f"'{split}'. Expected one of: test, val, validation, train, full, all."
        )

    samples: list[EvalSample] = []
    for index in range(limit):
        relative_image_name = _normalize_synthtext_image_name(image_names[index])
        image_path = base / relative_image_name
        polygons = _synthtext_word_boxes_to_polygons(image_boxes[index])
        words = _flatten_synthtext_words(image_words[index])
        if len(words) < len(polygons):
            words.extend([""] * (len(polygons) - len(words)))
        elif len(words) > len(polygons):
            words = words[: len(polygons)]

        annotations = [
            _polygon_annotation(polygon, text=words[word_index], ignore=False)
            for word_index, polygon in enumerate(polygons)
        ]
        samples.append(
            EvalSample(
                image_path=image_path,
                annotations=annotations,
                sample_id=relative_image_name,
                raw={"split": split, "dataset_name": "synthtext"},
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


def load_ddi100_eval_samples(
    root: str | Path,
    *,
    split: str = "test",
    max_samples: int = 0,
) -> list[EvalSample]:
    base = Path(root)
    books_root = base / "books"
    split_ids: dict[str, set[str]] | None = None
    if split not in {"all", "all_discovered", "*", ""}:
        split_file = base / f"{split}.pickle"
        with open(split_file, "rb") as handle:
            payload = pickle.load(handle)
        split_ids = {
            f"{book_index:02d}": {str(page_id) for page_id in page_ids}
            for book_index, page_ids in enumerate(payload, start=1)
        }

    samples: list[EvalSample] = []
    for mask_path in books_root.glob("**/gen_masks/*_0.png"):
        parts = mask_path.parts
        book_id = parts[parts.index("books") + 1]
        image_stem = "_".join(mask_path.stem.split("_")[:-1])
        page_id = image_stem.split("_")[0]
        if split_ids is not None and page_id not in split_ids.get(book_id, set()):
            continue
        book_dir = mask_path.parents[1]
        image_path = book_dir / "gen_imgs" / f"{image_stem}.png"
        box_path = book_dir / "gen_boxes" / f"{image_stem}.pickle"
        if not image_path.exists() or not box_path.exists():
            continue
        with open(box_path, "rb") as handle:
            boxes = pickle.load(handle)
        annotations: list[EvalAnnotation] = []
        for word_info in boxes:
            char_boxes = [
                _ddi_yx_to_xy(char_info["box"])
                for char_info in list(word_info.get("chars", []))
                if "box" in char_info
            ]
            if not char_boxes:
                continue
            text = str(word_info.get("text", ""))
            annotations.append(
                _polygon_annotation(
                    _ddi_word_polygon_from_chars(char_boxes),
                    text=text,
                    ignore=text in {"###", ""},
                )
            )
        samples.append(
            EvalSample(
                image_path=image_path,
                annotations=annotations,
                sample_id=f"{book_id}/{image_stem}",
                raw={"split": split, "dataset_name": "ddi100", "mask_path": str(mask_path)},
            )
        )
        if max_samples > 0 and len(samples) >= max_samples:
            break
    return samples


def load_berrutti_eval_samples(
    root: str | Path,
    *,
    split: str = "all",
) -> list[EvalSample]:
    """Load Berrutti line-level VIA annotations.

    The Berrutti release in this environment stores one image folder plus a VIA2
    JSON whose regions are line-level rectangles. This loader intentionally
    exposes those rectangles as evaluation polygons; it does not create word- or
    character-level targets.
    """

    base = Path(root)
    if split not in {"all", "test", "full", ""}:
        raise ValueError(
            "Unknown Berrutti split "
            f"'{split}'. Expected one of: all, test, full."
        )

    image_dir = base / "images"
    gt_path = base / "bounding_boxes_lines" / "bounding_boxes_lines_via2.json"
    payload = json.loads(gt_path.read_text(encoding="utf-8"))
    records = payload.get("_via_img_metadata", payload)
    if not isinstance(records, dict):
        raise ValueError(f"Unexpected Berrutti VIA payload in {gt_path}")

    samples: list[EvalSample] = []
    for key in sorted(records):
        record = records[key]
        if not isinstance(record, dict):
            continue
        filename = str(record.get("filename", ""))
        if not filename:
            continue
        image_path = image_dir / filename
        if not image_path.exists():
            continue
        regions = record.get("regions", [])
        region_iter = regions.values() if isinstance(regions, dict) else regions
        annotations: list[EvalAnnotation] = []
        for region in region_iter:
            if not isinstance(region, dict):
                continue
            shape = region.get("shape_attributes", {})
            attrs = region.get("region_attributes", {})
            if not isinstance(shape, dict):
                continue
            text = ""
            if isinstance(attrs, dict):
                text = str(attrs.get("text", ""))
            if {"x", "y", "width", "height"}.issubset(shape):
                x = float(shape["x"])
                y = float(shape["y"])
                width = float(shape["width"])
                height = float(shape["height"])
                points = np.asarray(
                    [
                        [x, y],
                        [x + width, y],
                        [x + width, y + height],
                        [x, y + height],
                    ],
                    dtype=np.float32,
                )
            elif "all_points_x" in shape and "all_points_y" in shape:
                xs = np.asarray(shape["all_points_x"], dtype=np.float32)
                ys = np.asarray(shape["all_points_y"], dtype=np.float32)
                if len(xs) < 3 or len(xs) != len(ys):
                    continue
                points = np.stack([xs, ys], axis=1)
            else:
                continue
            annotations.append(
                _polygon_annotation(points, text=text, ignore=text in {"###", ""})
            )
        samples.append(
            EvalSample(
                image_path=image_path,
                annotations=annotations,
                sample_id=image_path.stem,
                raw={"split": split or "all", "dataset_name": "berrutti"},
            )
        )
    return samples


EVAL_DATASET_LOADERS: dict[str, Any] = {
    "berruti": load_berrutti_eval_samples,
    "berrutti": load_berrutti_eval_samples,
    "ctw1500": load_ctw1500_eval_samples,
    "custom_data": load_icdar2015_eval_samples,
    "ddi100": load_ddi100_eval_samples,
    "icdar2013": load_icdar2013_eval_samples,
    "icdar2015": load_icdar2015_eval_samples,
    "icdar2017_mlt": load_icdar2017_mlt_eval_samples,
    "msra_td500": load_msra_td500_eval_samples,
    "synthtext": load_synthtext_eval_samples,
    "totaltext": load_totaltext_eval_samples,
}


def load_eval_samples(
    dataset_name: str,
    *,
    root: str | Path,
    split: str = "test",
    max_samples: int = 0,
) -> list[EvalSample]:
    try:
        loader = EVAL_DATASET_LOADERS[dataset_name]
    except KeyError as exc:
        known = ", ".join(sorted(EVAL_DATASET_LOADERS))
        raise ValueError(
            f"Unknown eval dataset '{dataset_name}'. Known datasets: {known}"
        ) from exc
    if dataset_name == "ddi100":
        return loader(root, split=split, max_samples=max_samples)
    samples = loader(root, split=split)
    if max_samples > 0:
        return samples[:max_samples]
    return samples
