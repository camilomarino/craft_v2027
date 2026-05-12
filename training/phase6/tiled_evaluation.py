from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
import torch

from training.common.evaluation import (
    EvalSample,
    PolygonIoUEvaluator,
    annotations_to_dicts,
    load_rgb_image,
)
from training.common.interfaces import DetectorModel, ModelBatch, ModelOutputs, WordBoxPrediction
from training.common.postprocessing import (
    group_word_boxes_from_heatmaps,
    resolve_heatmap_postprocess_config,
)


@dataclass(frozen=True)
class TiledEvalConfig:
    enabled: bool = False
    tile_source_size: int = 768
    tile_input_size: int = 768
    overlap: float = 0.5
    tile_batch_size: int = 4
    pad_value: int = 255


def tiled_eval_config_from_mapping(config: Any | None) -> TiledEvalConfig | None:
    if config is None:
        return None
    if isinstance(config, dict):
        get = config.get
    elif hasattr(config, "get"):
        get = config.get
    else:
        get = lambda key, default=None: getattr(config, key, default)
    if not bool(get("enabled", False)):
        return None
    return TiledEvalConfig(
        enabled=True,
        tile_source_size=int(get("tile_source_size", 768)),
        tile_input_size=int(get("tile_input_size", 768)),
        overlap=float(get("overlap", 0.5)),
        tile_batch_size=max(1, int(get("tile_batch_size", 4))),
        pad_value=int(get("pad_value", 255)),
    )


def _axis_starts(length: int, tile_size: int, stride: int) -> list[int]:
    if length <= tile_size:
        return [0]
    starts = list(range(0, max(length - tile_size + 1, 1), stride))
    last = length - tile_size
    if not starts or starts[-1] != last:
        starts.append(last)
    return sorted(set(int(value) for value in starts))


def iter_tile_bounds(
    image_height: int,
    image_width: int,
    *,
    tile_size: int,
    overlap: float,
) -> list[tuple[int, int, int, int]]:
    overlap = min(max(float(overlap), 0.0), 0.95)
    stride = max(1, int(round(tile_size * (1.0 - overlap))))
    xs = _axis_starts(image_width, tile_size, stride)
    ys = _axis_starts(image_height, tile_size, stride)
    return [
        (x0, y0, min(x0 + tile_size, image_width), min(y0 + tile_size, image_height))
        for y0 in ys
        for x0 in xs
    ]


def _tile_image(
    image: np.ndarray,
    bounds: tuple[int, int, int, int],
    *,
    tile_size: int,
    pad_value: int,
) -> np.ndarray:
    x0, y0, x1, y1 = bounds
    tile = np.full((tile_size, tile_size, 3), pad_value, dtype=image.dtype)
    crop = image[y0:y1, x0:x1]
    tile[: crop.shape[0], : crop.shape[1]] = crop
    return tile


def _blend_window(height: int, width: int) -> np.ndarray:
    if height <= 1 or width <= 1:
        return np.ones((height, width), dtype=np.float32)
    wy = np.hanning(height).astype(np.float32)
    wx = np.hanning(width).astype(np.float32)
    window = np.outer(wy, wx)
    return np.maximum(window, 0.05).astype(np.float32)


def _run_tile_batch(
    model: DetectorModel,
    prepared_batches: list[ModelBatch],
) -> ModelOutputs:
    images = torch.cat([batch.images for batch in prepared_batches], dim=0)
    metadata = [item for batch in prepared_batches for item in batch.metadata]
    return model.forward_eval(ModelBatch(images=images, metadata=metadata))


def predict_image_word_boxes_tiled(
    model: DetectorModel,
    image: np.ndarray,
    *,
    device: torch.device | str | None = None,
    tiling: TiledEvalConfig,
) -> tuple[list[WordBoxPrediction], ModelOutputs, dict[str, Any]]:
    if not tiling.enabled:
        raise ValueError("Tiled eval config must be enabled.")
    tile_size = int(tiling.tile_source_size)
    input_size = int(tiling.tile_input_size)
    if tile_size <= 0 or input_size <= 0:
        raise ValueError("tile_source_size and tile_input_size must be positive.")

    image_h, image_w = image.shape[:2]
    global_h = int(np.ceil(image_h / 2.0))
    global_w = int(np.ceil(image_w / 2.0))
    char_sum = np.zeros((global_h, global_w), dtype=np.float32)
    link_sum = np.zeros((global_h, global_w), dtype=np.float32)
    weight_sum = np.zeros((global_h, global_w), dtype=np.float32)

    bounds_list = iter_tile_bounds(
        image_h,
        image_w,
        tile_size=tile_size,
        overlap=tiling.overlap,
    )
    prepared_batches: list[ModelBatch] = []
    prepared_bounds: list[tuple[int, int, int, int]] = []
    tile_mag_ratio = float(input_size) / float(tile_size)

    def flush() -> None:
        nonlocal prepared_batches, prepared_bounds
        if not prepared_batches:
            return
        outputs = _run_tile_batch(model, prepared_batches)
        char = outputs.char_heatmap.detach().cpu().float().numpy()[:, 0]
        link = outputs.affinity_heatmap.detach().cpu().float().numpy()[:, 0]
        for sample_index, bounds in enumerate(prepared_bounds):
            x0, y0, x1, y1 = bounds
            local_w = int(np.ceil(tile_size / 2.0))
            local_h = int(np.ceil(tile_size / 2.0))
            valid_w = int(np.ceil((x1 - x0) / 2.0))
            valid_h = int(np.ceil((y1 - y0) / 2.0))
            char_local = cv2.resize(
                char[sample_index],
                (local_w, local_h),
                interpolation=cv2.INTER_LINEAR,
            )[:valid_h, :valid_w]
            link_local = cv2.resize(
                link[sample_index],
                (local_w, local_h),
                interpolation=cv2.INTER_LINEAR,
            )[:valid_h, :valid_w]
            window = _blend_window(valid_h, valid_w)
            gx0 = int(x0 // 2)
            gy0 = int(y0 // 2)
            gx1 = min(gx0 + valid_w, global_w)
            gy1 = min(gy0 + valid_h, global_h)
            region_h = gy1 - gy0
            region_w = gx1 - gx0
            if region_h <= 0 or region_w <= 0:
                continue
            char_sum[gy0:gy1, gx0:gx1] += char_local[:region_h, :region_w] * window[:region_h, :region_w]
            link_sum[gy0:gy1, gx0:gx1] += link_local[:region_h, :region_w] * window[:region_h, :region_w]
            weight_sum[gy0:gy1, gx0:gx1] += window[:region_h, :region_w]
        prepared_batches = []
        prepared_bounds = []

    with torch.no_grad():
        for bounds in bounds_list:
            tile = _tile_image(
                image,
                bounds,
                tile_size=tile_size,
                pad_value=tiling.pad_value,
            )
            batch, _info = model.prepare_eval_batch(
                tile,
                device=device,
                canvas_size=input_size,
                mag_ratio=tile_mag_ratio,
            )
            prepared_batches.append(batch)
            prepared_bounds.append(bounds)
            if len(prepared_batches) >= tiling.tile_batch_size:
                flush()
        flush()

    weights = np.maximum(weight_sum, 1e-6)
    fused_char = char_sum / weights
    fused_link = link_sum / weights

    postprocess_config = resolve_heatmap_postprocess_config(model)
    predictions_raw = group_word_boxes_from_heatmaps(
        fused_char,
        fused_link,
        config=postprocess_config,
        sample_index=0,
    )
    predictions = [
        WordBoxPrediction(
            box=prediction["box"],
            score=prediction["score"],
            raw={
                **prediction["raw"],
                "source": "phase6_tiled_heatmap_fusion",
                "tile_count": len(bounds_list),
            },
        )
        for prediction in predictions_raw
    ]
    outputs = ModelOutputs(
        char_heatmap=torch.from_numpy(fused_char[None, None]),
        affinity_heatmap=torch.from_numpy(fused_link[None, None]),
        metadata={"output_stride": postprocess_config.output_stride},
    )
    info = {
        "tile_count": len(bounds_list),
        "tile_source_size": tile_size,
        "tile_input_size": input_size,
        "overlap": float(tiling.overlap),
    }
    return predictions, outputs, info


def evaluate_samples_tiled(
    model: DetectorModel,
    samples: list[EvalSample],
    *,
    device: torch.device | str | None = None,
    tiling: TiledEvalConfig,
    evaluator: PolygonIoUEvaluator | None = None,
) -> dict[str, float]:
    evaluator = evaluator or PolygonIoUEvaluator()
    results = []
    for sample in samples:
        image = load_rgb_image(sample.image_path)
        predictions, _outputs, _info = predict_image_word_boxes_tiled(
            model,
            image,
            device=device,
            tiling=tiling,
        )
        gt = annotations_to_dicts(sample.annotations)
        pred = [
            {
                "points": np.asarray(prediction.box),
                "text": prediction.text or "###",
                "ignore": False,
            }
            for prediction in predictions
        ]
        results.append(evaluator.evaluate_image(gt, pred))
    return evaluator.combine_results(results)
