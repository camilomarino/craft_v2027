from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import cv2
import numpy as np
from scipy import ndimage


@dataclass(frozen=True)
class HeatmapWordPostprocessConfig:
    text_threshold: float = 0.7
    link_threshold: float = 0.4
    low_text: float = 0.4
    min_component_size: int = 10
    output_stride: int = 2
    poly: bool = False


def resolve_heatmap_postprocess_config(
    model: Any, outputs: Any | None = None
) -> HeatmapWordPostprocessConfig:
    config = getattr(model, "postprocess_config", HeatmapWordPostprocessConfig())
    resolved = HeatmapWordPostprocessConfig(
        text_threshold=float(getattr(config, "text_threshold", 0.7)),
        link_threshold=float(getattr(config, "link_threshold", 0.4)),
        low_text=float(getattr(config, "low_text", 0.4)),
        min_component_size=int(getattr(config, "min_component_size", 10)),
        output_stride=int(getattr(config, "output_stride", 2)),
        poly=bool(getattr(config, "poly", False)),
    )
    if outputs is not None and hasattr(outputs, "metadata"):
        stride = outputs.metadata.get("output_stride")
        if stride is not None:
            resolved = replace(resolved, output_stride=int(stride))
    return resolved


def group_word_boxes_from_heatmaps(
    char_heatmap: np.ndarray,
    affinity_heatmap: np.ndarray,
    *,
    config: HeatmapWordPostprocessConfig,
    sample_index: int,
) -> list[dict[str, Any]]:
    _, text_score = cv2.threshold(char_heatmap, config.low_text, 1, 0)
    _, link_score = cv2.threshold(affinity_heatmap, config.link_threshold, 1, 0)
    text_score_comb = np.clip(text_score + link_score, 0, 1)
    labels, component_count = ndimage.label(text_score_comb.astype(np.uint8))

    predictions: list[dict[str, Any]] = []
    for component_idx in range(1, component_count + 1):
        component_mask = labels == component_idx
        size = int(component_mask.sum())
        if size < config.min_component_size:
            continue
        if float(char_heatmap[component_mask].max(initial=0.0)) < config.text_threshold:
            continue

        segmap = np.zeros(char_heatmap.shape, dtype=np.uint8)
        segmap[component_mask] = 255
        segmap[np.logical_and(link_score == 1, text_score == 0)] = 0

        ys, xs = np.where(component_mask)
        x = int(xs.min())
        y = int(ys.min())
        w = int(xs.max()) - x + 1
        h = int(ys.max()) - y + 1
        niter = int(np.sqrt(size * min(w, h) / (w * h)) * 2)
        sx = max(x - niter, 0)
        ex = min(x + w + niter + 1, int(char_heatmap.shape[1]))
        sy = max(y - niter, 0)
        ey = min(y + h + niter + 1, int(char_heatmap.shape[0]))
        kernel = cv2.getStructuringElement(
            cv2.MORPH_RECT,
            (1 + niter, 1 + niter),
        )
        segmap[sy:ey, sx:ex] = cv2.dilate(
            segmap[sy:ey, sx:ex],
            kernel,
            iterations=1,
        )

        np_contours = (
            np.roll(np.array(np.where(segmap != 0)), 1, axis=0)
            .transpose()
            .reshape(-1, 2)
        )
        rectangle = cv2.minAreaRect(np_contours)
        box = cv2.boxPoints(rectangle)

        width = np.linalg.norm(box[0] - box[1])
        height = np.linalg.norm(box[1] - box[2])
        box_ratio = max(width, height) / (min(width, height) + 1e-5)
        if abs(1 - box_ratio) <= 0.1:
            left = min(np_contours[:, 0])
            right = max(np_contours[:, 0])
            top = min(np_contours[:, 1])
            bottom = max(np_contours[:, 1])
            box = np.array(
                [[left, top], [right, top], [right, bottom], [left, bottom]],
                dtype=np.float32,
            )

        startidx = box.sum(axis=1).argmin()
        box = np.roll(box, 4 - startidx, 0).astype(np.float32)
        box *= float(config.output_stride)
        predictions.append(
            {
                "box": box,
                "score": float(char_heatmap[component_mask].max()),
                "raw": {
                    "sample_index": sample_index,
                    "source": "common_heatmap_grouping",
                },
            }
        )

    return predictions
