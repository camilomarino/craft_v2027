from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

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
    text_mask = char_heatmap >= config.low_text
    affinity_mask = affinity_heatmap >= config.link_threshold
    combined = np.logical_or(text_mask, affinity_mask)

    labels, component_count = ndimage.label(combined.astype(np.uint8))
    predictions: list[dict[str, Any]] = []
    for component_idx in range(1, component_count + 1):
        mask = labels == component_idx
        if int(mask.sum()) < config.min_component_size:
            continue
        if float(char_heatmap[mask].max(initial=0.0)) < config.text_threshold:
            continue

        ys, xs = np.where(mask)
        y_min = int(ys.min()) * config.output_stride
        y_max = (int(ys.max()) + 1) * config.output_stride
        x_min = int(xs.min()) * config.output_stride
        x_max = (int(xs.max()) + 1) * config.output_stride
        box = np.array(
            [[x_min, y_min], [x_max, y_min], [x_max, y_max], [x_min, y_max]],
            dtype=np.float32,
        )
        predictions.append(
            {
                "box": box,
                "score": float(char_heatmap[mask].max()),
                "raw": {
                    "sample_index": sample_index,
                    "source": "common_heatmap_grouping",
                },
            }
        )

    return predictions
