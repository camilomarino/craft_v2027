from __future__ import annotations

import bisect
import io
import itertools
import math
import os
import pickle
import random
import re
import sys
from collections import Counter
from copy import deepcopy
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from training.common import load_icdar2015_eval_samples
from training.common.interfaces import DatasetAdapter, DetectionTarget, ModelBatch
from training.phase3.datasets.async_icdar import AsyncPseudoLabelIcdarDataset
from training.phase3.paths import craft_root

_CRAFT_ROOT = craft_root()
if str(_CRAFT_ROOT) not in sys.path:
    sys.path.insert(0, str(_CRAFT_ROOT))

from data.dataset import CustomDataset, SynthTextDataSet
from data import imgproc
from data.gaussian import GaussianBuilder
from data.imgaug import random_horizontal_flip, random_rotate, random_scale


_INTERPOLATION_BY_NAME = {
    "area": cv2.INTER_AREA,
    "linear": cv2.INTER_LINEAR,
    "bilinear": cv2.INTER_LINEAR,
    "nearest": cv2.INTER_NEAREST,
}


def _stack_target(
    samples: list[dict[str, Any]],
    key: str,
) -> torch.Tensor:
    tensors = [sample[key] for sample in samples]
    return torch.stack(tensors, dim=0)


def _cfg_get(config: Any, key: str, default: Any = None) -> Any:
    if config is None:
        return default
    if isinstance(config, dict):
        return config.get(key, default)
    if hasattr(config, "get"):
        value = config.get(key)
        return default if value is None else value
    return getattr(config, key, default)


def _as_float_range(value: Any, default: tuple[float, float]) -> tuple[float, float]:
    if value is None:
        return default
    if isinstance(value, (int, float)):
        scalar = float(value)
        return scalar, scalar
    values = list(value)
    if len(values) != 2:
        raise ValueError("Augmentation ranges must contain exactly two values.")
    low, high = float(values[0]), float(values[1])
    if low > high:
        low, high = high, low
    return low, high


def _sample_float_range(value: Any, default: tuple[float, float]) -> float:
    low, high = _as_float_range(value, default)
    if low == high:
        return low
    return float(torch.empty((), dtype=torch.float32).uniform_(low, high).item())


def _sample_choice(values: Any, default: int) -> int:
    if values is None:
        return int(default)
    candidates = [int(value) for value in values]
    if not candidates:
        return int(default)
    index = int(torch.randint(len(candidates), size=()).item())
    return candidates[index]


def _should_apply(config: Any, *, default_probability: float) -> bool:
    probability = float(_cfg_get(config, "probability", default_probability))
    if probability <= 0.0:
        return False
    if probability >= 1.0:
        return True
    return bool(torch.rand(()) < probability)


def _channel_values(
    values: Any | None,
    *,
    device: torch.device,
    dtype: torch.dtype,
    default: tuple[float, float, float],
) -> torch.Tensor:
    resolved = default if values is None else values
    return torch.as_tensor(resolved, device=device, dtype=dtype).view(-1, 1, 1)


def _denormalize_image(
    image: torch.Tensor,
    *,
    mean: Any | None,
    variance: Any | None,
) -> torch.Tensor:
    mean_tensor = _channel_values(
        mean,
        device=image.device,
        dtype=image.dtype,
        default=(0.485, 0.456, 0.406),
    )
    variance_tensor = _channel_values(
        variance,
        device=image.device,
        dtype=image.dtype,
        default=(0.229, 0.224, 0.225),
    )
    return (image * variance_tensor + mean_tensor).clamp(0.0, 1.0)


def _normalize_image(
    image: torch.Tensor,
    *,
    mean: Any | None,
    variance: Any | None,
) -> torch.Tensor:
    mean_tensor = _channel_values(
        mean,
        device=image.device,
        dtype=image.dtype,
        default=(0.485, 0.456, 0.406),
    )
    variance_tensor = _channel_values(
        variance,
        device=image.device,
        dtype=image.dtype,
        default=(0.229, 0.224, 0.225),
    )
    return (image - mean_tensor) / variance_tensor


def _apply_gamma(
    image: torch.Tensor,
    config: Any,
    *,
    mean: Any | None,
    variance: Any | None,
) -> torch.Tensor:
    if not _should_apply(config, default_probability=0.0):
        return image
    gamma = max(_sample_float_range(_cfg_get(config, "range"), (1.0, 1.0)), 1e-6)
    denormalized = _denormalize_image(image, mean=mean, variance=variance)
    adjusted = denormalized.pow(gamma)
    return _normalize_image(adjusted, mean=mean, variance=variance)


def _apply_jpeg(
    image: torch.Tensor,
    config: Any,
    *,
    mean: Any | None,
    variance: Any | None,
) -> torch.Tensor:
    if not _should_apply(config, default_probability=0.0):
        return image

    quality = int(round(_sample_float_range(_cfg_get(config, "quality_range"), (75, 95))))
    quality = max(1, min(100, quality))
    denormalized = _denormalize_image(image, mean=mean, variance=variance)
    array = (
        denormalized.detach()
        .mul(255.0)
        .round()
        .byte()
        .permute(1, 2, 0)
        .cpu()
        .numpy()
    )
    with io.BytesIO() as buffer:
        Image.fromarray(array, mode="RGB").save(buffer, format="JPEG", quality=quality)
        buffer.seek(0)
        jpeg_array = np.asarray(Image.open(buffer).convert("RGB")).copy()
    restored = (
        torch.from_numpy(jpeg_array)
        .to(device=image.device, dtype=image.dtype)
        .permute(2, 0, 1)
        .div(255.0)
    )
    return _normalize_image(restored, mean=mean, variance=variance)


def _apply_blur(image: torch.Tensor, config: Any) -> torch.Tensor:
    if not _should_apply(config, default_probability=0.0):
        return image
    kernel = _sample_choice(_cfg_get(config, "kernel_choices"), default=3)
    if kernel <= 1:
        return image
    if kernel % 2 == 0:
        kernel += 1
    padding = kernel // 2
    return torch.nn.functional.avg_pool2d(
        image.unsqueeze(0),
        kernel_size=kernel,
        stride=1,
        padding=padding,
    ).squeeze(0)


def _apply_downscale(image: torch.Tensor, config: Any) -> torch.Tensor:
    if not _should_apply(config, default_probability=0.0):
        return image
    factor = _sample_float_range(_cfg_get(config, "scale_range"), (1.0, 1.0))
    if factor <= 0.0 or factor >= 1.0:
        return image
    height, width = image.shape[-2:]
    new_h = max(1, int(height * factor))
    new_w = max(1, int(width * factor))
    resized = torch.nn.functional.interpolate(
        image.unsqueeze(0),
        size=(new_h, new_w),
        mode="bilinear",
        align_corners=False,
    )
    return torch.nn.functional.interpolate(
        resized,
        size=(height, width),
        mode="bilinear",
        align_corners=False,
    ).squeeze(0)


def _apply_gaussian_noise(image: torch.Tensor, config: Any) -> torch.Tensor:
    if not _should_apply(config, default_probability=0.0):
        return image
    std = _sample_float_range(_cfg_get(config, "std_range"), (0.0, 0.0))
    if std <= 0.0:
        return image
    return image + torch.randn_like(image) * std


def _apply_image_only_augmentations(
    image: torch.Tensor,
    config: Any | None,
    *,
    mean: Any | None = None,
    variance: Any | None = None,
) -> torch.Tensor:
    if config is None:
        return image

    augmented = image.clone()

    augmented = _apply_gamma(
        augmented,
        _cfg_get(config, "gamma"),
        mean=mean,
        variance=variance,
    )
    augmented = _apply_jpeg(
        augmented,
        _cfg_get(config, "jpeg"),
        mean=mean,
        variance=variance,
    )
    augmented = _apply_gaussian_noise(
        augmented,
        _cfg_get(
            config,
            "gaussian_noise",
            {
                "probability": 1.0
                if float(_cfg_get(config, "gaussian_noise_std", 0.0)) > 0.0
                else 0.0,
                "std_range": [
                    float(_cfg_get(config, "gaussian_noise_std", 0.0)),
                    float(_cfg_get(config, "gaussian_noise_std", 0.0)),
                ],
            },
        ),
    )
    augmented = _apply_blur(
        augmented,
        _cfg_get(
            config,
            "blur",
            {
                "probability": 1.0
                if int(_cfg_get(config, "avg_blur_kernel", 0)) > 1
                else 0.0,
                "kernel_choices": [int(_cfg_get(config, "avg_blur_kernel", 0))],
            },
        ),
    )
    augmented = _apply_downscale(
        augmented,
        _cfg_get(
            config,
            "downscale",
            {
                "probability": 1.0
                if 0.0 < float(_cfg_get(config, "downscale_factor", 1.0)) < 1.0
                else 0.0,
                "scale_range": [
                    float(_cfg_get(config, "downscale_factor", 1.0)),
                    float(_cfg_get(config, "downscale_factor", 1.0)),
                ],
            },
        ),
    )

    return augmented.clamp_(-10.0, 10.0)


def _resize_config(data: Any) -> Any | None:
    resize = getattr(data, "resize", None)
    if resize is not None:
        return resize
    resize_mode = getattr(data, "resize_mode", None)
    if resize_mode is None:
        return None
    return {"mode": resize_mode}


def _resize_mode(resize_config: Any | None) -> str:
    if resize_config is None:
        return "legacy"
    return str(_cfg_get(resize_config, "mode", "legacy")).lower()


def _mean_rgb_pad_value(mean: Any | None) -> list[int]:
    values = [0.485, 0.456, 0.406] if mean is None else list(mean)
    return [
        int(round(float(value) * 255.0)) if float(value) <= 1.0 else int(round(value))
        for value in values
    ]


def _image_pad_value(resize_config: Any | None, mean: Any | None) -> Any:
    value = _cfg_get(resize_config, "pad_image_value", "mean")
    if isinstance(value, str):
        if value.lower() == "mean":
            return _mean_rgb_pad_value(mean)
        if value.lower() == "zero":
            return 0
        raise ValueError(f"Unsupported pad_image_value: {value}")
    return value


def _resolve_interpolation(
    resize_config: Any | None,
    key: str,
    *,
    downscale: bool,
    default: str,
) -> int:
    value = str(_cfg_get(resize_config, key, default)).lower()
    if value == "auto":
        return cv2.INTER_AREA if downscale else cv2.INTER_LINEAR
    if value not in _INTERPOLATION_BY_NAME:
        raise ValueError(f"Unsupported interpolation mode: {value}")
    return _INTERPOLATION_BY_NAME[value]


def _full_crop_area(image: np.ndarray) -> tuple[int, int, int, int]:
    height, width = image.shape[:2]
    return 0, 0, int(height), int(width)


def _random_synth_crop_area(image: np.ndarray) -> tuple[int, int, int, int]:
    height, width = image.shape[:2]
    crop_size = int(min(height, width))
    if crop_size <= 0:
        return _full_crop_area(image)
    top = random.randint(0, height - crop_size) if height > crop_size else 0
    left = random.randint(0, width - crop_size) if width > crop_size else 0
    return top, left, crop_size, crop_size


def _random_fixed_crop_area(
    image: np.ndarray,
    size: int,
) -> tuple[int, int, int, int]:
    height, width = image.shape[:2]
    crop_h = min(int(size), int(height))
    crop_w = min(int(size), int(width))
    top = random.randint(0, height - crop_h) if height > crop_h else 0
    left = random.randint(0, width - crop_w) if width > crop_w else 0
    return top, left, crop_h, crop_w


def _random_resized_crop_area(
    image: np.ndarray,
    scale: Any,
    ratio: Any,
) -> tuple[int, int, int, int]:
    height, width = image.shape[:2]
    area = float(height * width)
    scale_min, scale_max = _as_float_range(scale, (0.08, 1.0))
    ratio_min, ratio_max = _as_float_range(ratio, (3.0 / 4.0, 4.0 / 3.0))
    log_ratio_min = math.log(ratio_min)
    log_ratio_max = math.log(ratio_max)

    for _ in range(10):
        target_area = area * random.uniform(scale_min, scale_max)
        aspect_ratio = math.exp(random.uniform(log_ratio_min, log_ratio_max))
        crop_w = int(round(math.sqrt(target_area * aspect_ratio)))
        crop_h = int(round(math.sqrt(target_area / aspect_ratio)))
        if 0 < crop_w <= width and 0 < crop_h <= height:
            top = random.randint(0, height - crop_h) if height > crop_h else 0
            left = random.randint(0, width - crop_w) if width > crop_w else 0
            return top, left, crop_h, crop_w

    in_ratio = float(width) / float(height) if height else 1.0
    if in_ratio < ratio_min:
        crop_w = width
        crop_h = int(round(crop_w / ratio_min))
    elif in_ratio > ratio_max:
        crop_h = height
        crop_w = int(round(crop_h * ratio_max))
    else:
        crop_h = height
        crop_w = width
    crop_h = min(crop_h, height)
    crop_w = min(crop_w, width)
    top = (height - crop_h) // 2
    left = (width - crop_w) // 2
    return top, left, crop_h, crop_w


def _phase3_crop_area(
    image: np.ndarray,
    crop_config: Any,
    output_size: int,
    pre_crop_area: Any | None,
) -> tuple[int, int, int, int]:
    if pre_crop_area is not None and len(pre_crop_area) > 0:
        top, left, height, width = pre_crop_area
        return int(top), int(left), int(height), int(width)

    version = str(_cfg_get(crop_config, "version", "random_resize_crop"))
    if version == "random_resize_crop_synth":
        return _random_synth_crop_area(image)
    if version == "random_resize_crop":
        threshold = float(_cfg_get(crop_config, "rnd_threshold", 1.0))
        if random.random() < threshold:
            return _random_resized_crop_area(
                image,
                _cfg_get(crop_config, "scale", (0.08, 1.0)),
                _cfg_get(crop_config, "ratio", (3.0 / 4.0, 4.0 / 3.0)),
            )
        return _full_crop_area(image)
    if version == "random_crop":
        return _random_fixed_crop_area(image, output_size)
    raise ValueError(f"Unsupported phase3 crop version for keep_ratio_pad: {version}")


def _crop_targets(
    targets: list[np.ndarray],
    crop_area: tuple[int, int, int, int],
) -> list[np.ndarray]:
    top, left, height, width = crop_area
    return [
        target[top : top + height, left : left + width].copy()
        for target in targets
    ]


def _fill_canvas(
    shape: tuple[int, ...],
    dtype: np.dtype,
    pad_value: Any,
) -> np.ndarray:
    canvas = np.empty(shape, dtype=dtype)
    canvas[...] = np.asarray(pad_value, dtype=dtype)
    return canvas


def _resize_one_keep_ratio_pad(
    array: np.ndarray,
    *,
    output_size: int,
    interpolation: int,
    pad_value: Any,
    top: int,
    left: int,
    resized_h: int,
    resized_w: int,
) -> np.ndarray:
    resized = cv2.resize(
        array,
        (resized_w, resized_h),
        interpolation=interpolation,
    )
    canvas = _fill_canvas(
        (output_size, output_size, *array.shape[2:]),
        array.dtype,
        pad_value,
    )
    canvas[top : top + resized_h, left : left + resized_w] = resized
    return canvas


def _resize_targets_keep_ratio_pad(
    targets: list[np.ndarray],
    *,
    output_size: int,
    mean: Any | None,
    resize_config: Any | None,
) -> list[np.ndarray]:
    image = targets[0]
    height, width = image.shape[:2]
    if height <= 0 or width <= 0:
        raise ValueError("Cannot resize an empty training sample.")
    scale = min(float(output_size) / float(height), float(output_size) / float(width))
    resized_h = max(1, min(output_size, int(round(height * scale))))
    resized_w = max(1, min(output_size, int(round(width * scale))))
    top = (output_size - resized_h) // 2
    left = (output_size - resized_w) // 2
    downscale = scale < 1.0

    image_interpolation = _resolve_interpolation(
        resize_config,
        "image_interpolation",
        downscale=downscale,
        default="auto",
    )
    heatmap_interpolation = _resolve_interpolation(
        resize_config,
        "heatmap_interpolation",
        downscale=downscale,
        default="auto",
    )
    mask_interpolation = _resolve_interpolation(
        resize_config,
        "mask_interpolation",
        downscale=downscale,
        default="nearest",
    )
    image_pad = _image_pad_value(resize_config, mean)
    mask_pad = float(_cfg_get(resize_config, "pad_confidence_value", 0.0))

    image_out = _resize_one_keep_ratio_pad(
        targets[0],
        output_size=output_size,
        interpolation=image_interpolation,
        pad_value=image_pad,
        top=top,
        left=left,
        resized_h=resized_h,
        resized_w=resized_w,
    )
    region_out = _resize_one_keep_ratio_pad(
        targets[1],
        output_size=output_size,
        interpolation=heatmap_interpolation,
        pad_value=0.0,
        top=top,
        left=left,
        resized_h=resized_h,
        resized_w=resized_w,
    )
    affinity_out = _resize_one_keep_ratio_pad(
        targets[2],
        output_size=output_size,
        interpolation=heatmap_interpolation,
        pad_value=0.0,
        top=top,
        left=left,
        resized_h=resized_h,
        resized_w=resized_w,
    )
    confidence_out = _resize_one_keep_ratio_pad(
        targets[3],
        output_size=output_size,
        interpolation=mask_interpolation,
        pad_value=mask_pad,
        top=top,
        left=left,
        resized_h=resized_h,
        resized_w=resized_w,
    )
    return [image_out, region_out, affinity_out, confidence_out]


class Phase3AspectResizeMixin:
    _phase3_resize_config: Any | None

    def resize_to_half(self, ground_truth, interpolation):
        resize_config = getattr(self, "_phase3_resize_config", None)
        if _resize_mode(resize_config) == "keep_ratio_pad":
            interpolation = (
                cv2.INTER_NEAREST
                if interpolation == cv2.INTER_NEAREST
                else cv2.INTER_AREA
            )
        return cv2.resize(
            ground_truth,
            (self.output_size // 2, self.output_size // 2),
            interpolation=interpolation,
        )

    def augment_image(
        self,
        image,
        region_score,
        affinity_score,
        confidence_mask,
        word_level_char_bbox,
    ):
        resize_config = getattr(self, "_phase3_resize_config", None)
        if _resize_mode(resize_config) != "keep_ratio_pad":
            return super().augment_image(
                image,
                region_score,
                affinity_score,
                confidence_mask,
                word_level_char_bbox,
            )

        augment_targets = [image, region_score, affinity_score, confidence_mask]

        if self.aug.random_scale.option:
            augment_targets, word_level_char_bbox = random_scale(
                augment_targets,
                word_level_char_bbox,
                self.aug.random_scale.range,
            )

        if self.aug.random_rotate.option:
            augment_targets = random_rotate(
                augment_targets,
                self.aug.random_rotate.max_angle,
            )

        if self.aug.random_crop.option:
            pre_crop_area = self.pre_crop_area if len(self.pre_crop_area) > 0 else None
            crop_area = _phase3_crop_area(
                augment_targets[0],
                self.aug.random_crop,
                int(self.output_size),
                pre_crop_area,
            )
            augment_targets = _crop_targets(augment_targets, crop_area)

        augment_targets = _resize_targets_keep_ratio_pad(
            augment_targets,
            output_size=int(self.output_size),
            mean=self.mean,
            resize_config=resize_config,
        )

        if self.aug.random_horizontal_flip.option:
            augment_targets = random_horizontal_flip(augment_targets)

        if self.aug.random_colorjitter.option:
            image, region_score, affinity_score, confidence_mask = augment_targets
            image = Image.fromarray(image)
            image = transforms.ColorJitter(
                brightness=self.aug.random_colorjitter.brightness,
                contrast=self.aug.random_colorjitter.contrast,
                saturation=self.aug.random_colorjitter.saturation,
                hue=self.aug.random_colorjitter.hue,
            )(image)
        else:
            image, region_score, affinity_score, confidence_mask = augment_targets

        return np.array(image), region_score, affinity_score, confidence_mask


class Phase3SynthTextDataSet(Phase3AspectResizeMixin, SynthTextDataSet):
    def __init__(self, *args, resize_config: Any | None = None, **kwargs) -> None:
        self._phase3_resize_config = resize_config
        super().__init__(*args, **kwargs)


class Phase3CustomDataset(Phase3AspectResizeMixin, CustomDataset):
    def __init__(self, *args, resize_config: Any | None = None, **kwargs) -> None:
        self._phase3_resize_config = resize_config
        super().__init__(*args, **kwargs)


class Phase3AsyncPseudoLabelIcdarDataset(
    Phase3AspectResizeMixin,
    AsyncPseudoLabelIcdarDataset,
):
    def __init__(self, *args, resize_config: Any | None = None, **kwargs) -> None:
        self._phase3_resize_config = resize_config
        super().__init__(*args, **kwargs)


def _cfg_bool(config: Any, key: str, default: bool = False) -> bool:
    return bool(_cfg_get(config, key, default))


def _cfg_int(config: Any, key: str, default: int) -> int:
    return int(_cfg_get(config, key, default))


def _split_words(text_items: Any) -> list[str]:
    words = [re.split(" \n|\n |\n| ", str(word).strip()) for word in text_items]
    return [
        word
        for word in itertools.chain.from_iterable(words)
        if len(word) > 0
    ]


def _word_bbox_from_char_boxes(char_boxes: np.ndarray) -> np.ndarray:
    if len(char_boxes) == 0:
        return np.zeros((4, 2), dtype=np.float32)
    return np.asarray(
        [
            char_boxes[0][0],
            char_boxes[-1][1],
            char_boxes[-1][2],
            char_boxes[0][3],
        ],
        dtype=np.float32,
    )


def _load_icdar_word_boxes(path: Path, do_not_care_label: set[str]) -> tuple[np.ndarray, list[str]]:
    word_bboxes = []
    words = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            box_info = line.strip().encode("utf-8").decode("utf-8-sig").split(",")
            if len(box_info) < 9:
                continue
            box_points = [int(box_info[i]) for i in range(8)]
            word = ",".join(box_info[8:])
            if word in do_not_care_label:
                continue
            word_bboxes.append(np.array(box_points, np.float32).reshape(4, 2))
            words.append(word)
    if not word_bboxes:
        return np.zeros((0, 4, 2), dtype=np.float32), []
    return np.asarray(word_bboxes, dtype=np.float32), words


def _word_crop_transform(
    image: np.ndarray,
    word_bbox: np.ndarray,
    word: str,
) -> tuple[np.ndarray, np.ndarray, bool]:
    width = max(
        int(np.linalg.norm(word_bbox[0] - word_bbox[1])),
        int(np.linalg.norm(word_bbox[2] - word_bbox[3])),
    )
    height = max(
        int(np.linalg.norm(word_bbox[0] - word_bbox[3])),
        int(np.linalg.norm(word_bbox[1] - word_bbox[2])),
    )
    width = max(width, 1)
    height = max(height, 1)
    word_ratio = float(height) / float(width)
    char_count = max(len(word), 1)
    one_char_ratio = min(height, width) / (max(height, width) / char_count)

    if word_ratio > 2 or (word_ratio > 1.6 and one_char_ratio > 2.4):
        horizontal_text_bool = False
        long_side = height
        short_side = width
        dst = np.array(
            [
                [long_side, 0],
                [long_side, short_side],
                [0, short_side],
                [0, 0],
            ],
            dtype=np.float32,
        )
    else:
        horizontal_text_bool = True
        long_side = width
        short_side = height
        dst = np.array(
            [
                [0, 0],
                [long_side, 0],
                [long_side, short_side],
                [0, short_side],
            ],
            dtype=np.float32,
        )
    matrix = cv2.getPerspectiveTransform(
        np.asarray(word_bbox, dtype=np.float32),
        dst,
    )
    warped = cv2.warpPerspective(
        image,
        matrix,
        (max(long_side, 1), max(short_side, 1)),
        flags=cv2.INTER_LINEAR,
    )
    return warped, matrix, horizontal_text_bool


def _transform_char_boxes(char_boxes: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    transformed = []
    for box in char_boxes:
        projected = cv2.perspectiveTransform(
            np.asarray(box, dtype=np.float32)[None, :, :],
            matrix,
        )[0]
        transformed.append(projected)
    if not transformed:
        return np.zeros((0, 4, 2), dtype=np.float32)
    return np.asarray(transformed, dtype=np.float32)


def _scale_word_crop(
    image: np.ndarray,
    char_boxes: np.ndarray,
    *,
    target_height: int,
    max_width: int,
) -> tuple[np.ndarray, np.ndarray, float]:
    height, width = image.shape[:2]
    if height <= 0 or width <= 0:
        raise ValueError("Cannot build a word crop from an empty image.")
    scale = float(target_height) / float(height)
    if width * scale > max_width:
        scale = float(max_width) / float(width)
    resized_h = max(1, int(round(height * scale)))
    resized_w = max(1, int(round(width * scale)))
    interpolation = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(
        image,
        (resized_w, resized_h),
        interpolation=interpolation,
    )
    return resized, char_boxes * scale, scale


def _pad_word_targets(
    image: np.ndarray,
    region_score: np.ndarray,
    affinity_score: np.ndarray,
    confidence_mask: np.ndarray,
    *,
    target_height: int,
    max_width: int,
    mean: Any | None,
    random_horizontal_offset: bool = False,
    supervise_padding: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    height, width = image.shape[:2]
    top = max((target_height - height) // 2, 0)
    copy_h = min(height, target_height)
    copy_w = min(width, max_width)
    max_left = max(max_width - copy_w, 0)
    left = random.randint(0, max_left) if random_horizontal_offset and max_left > 0 else 0
    image_canvas = _fill_canvas(
        (target_height, max_width, 3),
        image.dtype,
        _mean_rgb_pad_value(mean),
    )
    region_canvas = _fill_canvas(
        (target_height, max_width),
        region_score.dtype,
        0.0,
    )
    affinity_canvas = _fill_canvas(
        (target_height, max_width),
        affinity_score.dtype,
        0.0,
    )
    confidence_canvas = _fill_canvas(
        (target_height, max_width),
        confidence_mask.dtype,
        1.0 if supervise_padding else 0.0,
    )
    image_canvas[top : top + copy_h, left : left + copy_w] = image[:copy_h, :copy_w]
    region_canvas[top : top + copy_h, left : left + copy_w] = region_score[:copy_h, :copy_w]
    affinity_canvas[top : top + copy_h, left : left + copy_w] = affinity_score[:copy_h, :copy_w]
    confidence_canvas[top : top + copy_h, left : left + copy_w] = confidence_mask[:copy_h, :copy_w]
    return image_canvas, region_canvas, affinity_canvas, confidence_canvas


def _build_word_crop_arrays(
    *,
    image: np.ndarray,
    word_bbox: np.ndarray,
    char_boxes: np.ndarray,
    word: str,
    gaussian_builder: GaussianBuilder,
    target_height: int,
    max_width: int,
    mean: Any | None,
    random_horizontal_offset: bool = False,
    supervise_padding: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    word_image, matrix, horizontal_text_bool = _word_crop_transform(
        image,
        word_bbox,
        word,
    )
    transformed_boxes = _transform_char_boxes(char_boxes, matrix)
    word_image, transformed_boxes, _scale = _scale_word_crop(
        word_image,
        transformed_boxes,
        target_height=target_height,
        max_width=max_width,
    )
    crop_h, crop_w = word_image.shape[:2]
    region_score = gaussian_builder.generate_region(
        crop_h,
        crop_w,
        [transformed_boxes],
        [horizontal_text_bool],
    )
    affinity_score, _all_affinity = gaussian_builder.generate_affinity(
        crop_h,
        crop_w,
        [transformed_boxes],
        [horizontal_text_bool],
    )
    confidence_mask = np.ones((crop_h, crop_w), dtype=np.float32)
    return _pad_word_targets(
        word_image,
        region_score,
        affinity_score,
        confidence_mask,
        target_height=target_height,
        max_width=max_width,
        mean=mean,
        random_horizontal_offset=random_horizontal_offset,
        supervise_padding=supervise_padding,
    )


class Phase3WordCropDataset(Dataset):
    dataset_name: str

    def __init__(
        self,
        *,
        output_size: int,
        mean: Any,
        variance: Any,
        gauss_init_size: int,
        gauss_sigma: float,
        enlarge_region: Any,
        enlarge_affinity: Any,
        word_crops: Any,
    ) -> None:
        self.output_size = int(output_size)
        self.mean = mean
        self.variance = variance
        self.target_height = _cfg_int(word_crops, "target_height", 128)
        self.max_width = _cfg_int(word_crops, "max_width", 512)
        self.min_confidence = float(_cfg_get(word_crops, "min_confidence", 1.0))
        self.random_horizontal_offset = _cfg_bool(
            word_crops,
            "random_horizontal_offset",
            False,
        )
        self.supervise_padding = _cfg_bool(
            word_crops,
            "supervise_padding",
            False,
        )
        self.blank_probability = max(
            0.0,
            min(float(_cfg_get(word_crops, "blank_probability", 0.0)), 1.0),
        )
        self.blank_image_value = str(_cfg_get(word_crops, "blank_image_value", "zero"))
        cache_dir = _cfg_get(word_crops, "cache_dir", None)
        self.cache_enabled = bool(cache_dir)
        self.cache_dir = Path(str(cache_dir)) if cache_dir else Path()
        self.max_retries = _cfg_int(word_crops, "max_retries", 32)
        self.gaussian_builder = GaussianBuilder(
            gauss_init_size,
            gauss_sigma,
            enlarge_region,
            enlarge_affinity,
        )

    def _cache_path(self, key: str, version: str) -> Path:
        safe_key = re.sub(r"[^A-Za-z0-9_.-]+", "_", key)
        safe_version = re.sub(r"[^A-Za-z0-9_.-]+", "_", version)
        return self._cache_base_dir() / f"{safe_key}_{safe_version}.pkl"

    def _cache_base_dir(self) -> Path:
        return (
            self.cache_dir
            / self.dataset_name
            / (
                f"h{self.target_height}_w{self.max_width}"
                f"_pad{int(self.supervise_padding)}"
                f"_off{int(self.random_horizontal_offset)}"
            )
        )

    def _manifest_dir(self) -> Path:
        return self._cache_base_dir() / "manifest"

    def _load_cache_payload(
        self,
        path: Path,
    ) -> tuple[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray], dict[str, Any]] | None:
        if not self.cache_enabled or not path.exists():
            return None
        try:
            if path.suffix == ".npz":
                with np.load(path) as data:
                    return (
                        (
                            data["image"],
                            data["region_score"],
                            data["affinity_score"],
                            data["confidence_mask"],
                        ),
                        {},
                    )
            with path.open("rb") as handle:
                payload = pickle.load(handle)
            if isinstance(payload, dict):
                return (
                    (
                        payload["image"],
                        payload["region_score"],
                        payload["affinity_score"],
                        payload["confidence_mask"],
                    ),
                    dict(payload.get("metadata", {})),
                )
            image, region_score, affinity_score, confidence_mask = payload
            return (image, region_score, affinity_score, confidence_mask), {}
        except Exception:
            return None

    def _load_cache(self, path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
        payload = self._load_cache_payload(path)
        if payload is None:
            return None
        arrays, _metadata = payload
        return arrays

    def _write_cache(
        self,
        path: Path,
        arrays: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
        *,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        if not self.cache_enabled:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = path.with_suffix(f".tmp.{os.getpid()}.pkl")
        image, region_score, affinity_score, confidence_mask = arrays
        payload = {
            "image": image,
            "region_score": region_score,
            "affinity_score": affinity_score,
            "confidence_mask": confidence_mask,
            "metadata": dict(metadata or {}),
        }
        with tmp_path.open("wb") as handle:
            pickle.dump(payload, handle, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp_path, path)

    def _to_sample(
        self,
        arrays: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
        *,
        index: int,
        metadata: dict[str, Any],
    ) -> dict[str, Any]:
        image, region_score, affinity_score, confidence_mask = arrays
        region_score = cv2.resize(
            region_score,
            (self.max_width // 2, self.target_height // 2),
            interpolation=cv2.INTER_AREA,
        )
        affinity_score = cv2.resize(
            affinity_score,
            (self.max_width // 2, self.target_height // 2),
            interpolation=cv2.INTER_AREA,
        )
        confidence_mask = cv2.resize(
            confidence_mask,
            (self.max_width // 2, self.target_height // 2),
            interpolation=cv2.INTER_NEAREST,
        )
        image = imgproc.normalizeMeanVariance(
            np.array(image),
            mean=self.mean,
            variance=self.variance,
        )
        image = image.transpose(2, 0, 1)
        item_metadata = {
            "dataset_name": self.dataset_name,
            "sample_index": int(index),
            "output_size": int(self.output_size),
            "word_crop": True,
            "word_crop_height": int(self.target_height),
            "word_crop_width": int(self.max_width),
        }
        item_metadata.update(metadata)
        return {
            "image": torch.as_tensor(image, dtype=torch.float32),
            "char_heatmap": torch.as_tensor(region_score, dtype=torch.float32),
            "affinity_heatmap": torch.as_tensor(affinity_score, dtype=torch.float32),
            "confidence_mask": torch.as_tensor(confidence_mask, dtype=torch.float32),
            "metadata": item_metadata,
        }

    def _dummy_sample(self, index: int) -> dict[str, Any]:
        image = _fill_canvas(
            (self.target_height, self.max_width, 3),
            np.dtype("uint8"),
            _mean_rgb_pad_value(self.mean),
        )
        zeros = np.zeros((self.target_height, self.max_width), dtype=np.float32)
        return self._to_sample(
            (image, zeros, zeros, zeros),
            index=index,
            metadata={"word_crop_valid": False},
        )

    def _blank_negative_sample(self, index: int) -> dict[str, Any]:
        if self.blank_image_value == "mean":
            image = _fill_canvas(
                (self.target_height, self.max_width, 3),
                np.dtype("uint8"),
                _mean_rgb_pad_value(self.mean),
            )
        elif self.blank_image_value == "zero":
            image = np.zeros((self.target_height, self.max_width, 3), dtype=np.uint8)
        else:
            raise ValueError(
                "word_crops.blank_image_value must be either 'zero' or 'mean'."
            )
        zeros = np.zeros((self.target_height, self.max_width), dtype=np.float32)
        confidence = np.ones((self.target_height, self.max_width), dtype=np.float32)
        return self._to_sample(
            (image, zeros, zeros, confidence),
            index=index,
            metadata={
                "word_crop_valid": False,
                "word_crop_blank": True,
                "word_crop_confidence": 1.0,
            },
        )

    def _should_emit_blank_negative(self) -> bool:
        return self.blank_probability > 0.0 and random.random() < self.blank_probability


class Phase3SynthTextWordCropDataset(Phase3WordCropDataset):
    dataset_name = "synthtext_word"

    def __init__(
        self,
        *,
        data: Any,
        word_crops: Any,
    ) -> None:
        super().__init__(
            output_size=data.output_size,
            mean=data.mean,
            variance=data.variance,
            gauss_init_size=data.gauss_init_size,
            gauss_sigma=data.gauss_sigma,
            enlarge_region=data.enlarge_region,
            enlarge_affinity=data.enlarge_affinity,
            word_crops=word_crops,
        )
        self.data_dir = Path(str(data.root))
        self.sample = int(getattr(data, "sample", -1))
        self._dataset = SynthTextDataSet(
            data_dir=data.root,
            aug=data.aug,
            vis_test_dir="",
            vis_opt=False,
            sample=getattr(data, "sample", -1),
            output_size=data.output_size,
            saved_gt_dir=getattr(data, "saved_gt_dir", None),
            mean=data.mean,
            variance=data.variance,
            gauss_init_size=data.gauss_init_size,
            gauss_sigma=data.gauss_sigma,
            enlarge_region=data.enlarge_region,
            enlarge_affinity=data.enlarge_affinity,
        )
        self._image_indices = (
            list(self._dataset.idx)
            if self._dataset.sample != -1
            else list(range(len(self._dataset.img_names)))
        )
        self._word_counts = [
            len(_split_words(self._dataset.img_words[index]))
            for index in self._image_indices
        ]
        self._prefix_counts = list(itertools.accumulate(self._word_counts))
        self._total_words = self._prefix_counts[-1] if self._prefix_counts else 0

    def __len__(self) -> int:
        return max(int(self._total_words), 1)

    def _locate(self, index: int) -> tuple[int, int]:
        if self._total_words <= 0:
            return 0, 0
        word_index = int(index) % int(self._total_words)
        image_pos = bisect.bisect_right(self._prefix_counts, word_index)
        previous = self._prefix_counts[image_pos - 1] if image_pos > 0 else 0
        return self._image_indices[image_pos], word_index - previous

    def _build_arrays(
        self,
        image_index: int,
        word_offset: int,
    ) -> tuple[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray], dict[str, Any]]:
        image_path = self.data_dir / self._dataset.img_names[image_index][0]
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        all_char_bbox = self._dataset.char_bbox[image_index].transpose((2, 1, 0))
        words = _split_words(self._dataset.img_words[image_index])
        char_offset = sum(len(word) for word in words[:word_offset])
        word = words[word_offset]
        char_boxes = np.asarray(
            all_char_bbox[char_offset : char_offset + len(word)],
            dtype=np.float32,
        )
        word_bbox = _word_bbox_from_char_boxes(char_boxes)
        arrays = _build_word_crop_arrays(
            image=image,
            word_bbox=word_bbox,
            char_boxes=char_boxes,
            word=word,
            gaussian_builder=self.gaussian_builder,
            target_height=self.target_height,
            max_width=self.max_width,
            mean=self.mean,
            random_horizontal_offset=self.random_horizontal_offset,
            supervise_padding=self.supervise_padding,
        )
        return arrays, {
            "source_image_index": int(image_index),
            "word_index": int(word_offset),
            "word": word,
            "word_crop_valid": True,
            "word_crop_confidence": 1.0,
        }

    def __getitem__(self, index: int) -> dict[str, Any]:
        if self._total_words <= 0:
            return self._dummy_sample(index)
        if self._should_emit_blank_negative():
            return self._blank_negative_sample(index)
        image_index, word_offset = self._locate(index)
        cache_key = f"img{image_index}_word{word_offset}"
        cache_path = self._cache_path(cache_key, "gt")
        payload = self._load_cache_payload(cache_path)
        metadata: dict[str, Any]
        if payload is None:
            arrays, metadata = self._build_arrays(image_index, word_offset)
            self._write_cache(cache_path, arrays, metadata=metadata)
        else:
            arrays, metadata = payload
            if not metadata:
                metadata = {
                    "source_image_index": int(image_index),
                    "word_index": int(word_offset),
                    "word_crop_valid": True,
                    "word_crop_confidence": 1.0,
                }
        return self._to_sample(arrays, index=index, metadata=metadata)


class Phase3IcdarWordCropDataset(Phase3WordCropDataset):
    dataset_name = "icdar2015_word"

    def __init__(
        self,
        *,
        data: Any,
        word_crops: Any,
    ) -> None:
        super().__init__(
            output_size=data.output_size,
            mean=data.mean,
            variance=data.variance,
            gauss_init_size=data.gauss_init_size,
            gauss_sigma=data.gauss_sigma,
            enlarge_region=data.enlarge_region,
            enlarge_affinity=data.enlarge_affinity,
            word_crops=word_crops,
        )
        self.data_dir = Path(str(data.root))
        self.img_dir = self.data_dir / "ch4_training_images"
        self.gt_dir = self.data_dir / "ch4_training_localization_transcription_gt"
        self.cache_source_dir = Path(str(data.pseudo_cache.cache_dir))
        self.do_not_care_label = set(getattr(data, "do_not_care_label", ["###", ""]))
        self.img_names = os.listdir(self.img_dir)
        self._image_indices = list(range(len(self.img_names)))
        if getattr(data, "sample", -1) != -1:
            random.seed(0)
            self._image_indices = random.sample(
                range(len(self.img_names)),
                int(data.sample),
            )
        self._candidates: list[tuple[int, int]] = []
        for image_index in self._image_indices:
            img_name = self.img_names[image_index]
            gt_path = self.gt_dir / f"gt_{Path(img_name).stem}.txt"
            _bboxes, words = _load_icdar_word_boxes(gt_path, self.do_not_care_label)
            self._candidates.extend((image_index, word_index) for word_index in range(len(words)))
        self._candidate_positions = {
            candidate: position for position, candidate in enumerate(self._candidates)
        }
        self._manifest_candidates: list[dict[str, Any]] = []
        self._manifest_positions: list[int] = []
        self._manifest_refresh_interval = _cfg_int(
            word_crops,
            "manifest_refresh_interval",
            64,
        )
        self._manifest_access_count = 0
        self._refresh_manifest_candidates(force=True)

    def __len__(self) -> int:
        return max(len(self._candidates), 1)

    def _cache_entry_path(self, image_index: int) -> Path:
        return self.cache_source_dir / f"{image_index:06d}.pkl"

    def _read_pseudo_entry(self, image_index: int) -> dict[str, Any] | None:
        import pickle

        path = self._cache_entry_path(image_index)
        if not path.exists():
            return None
        try:
            with path.open("rb") as handle:
                return pickle.load(handle)
        except Exception:
            return None

    def _raw_sample(self, image_index: int) -> tuple[np.ndarray, np.ndarray, list[str]]:
        img_name = self.img_names[image_index]
        image = cv2.imread(str(self.img_dir / img_name), cv2.IMREAD_COLOR)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        gt_path = self.gt_dir / f"gt_{Path(img_name).stem}.txt"
        word_bboxes, words = _load_icdar_word_boxes(gt_path, self.do_not_care_label)
        return image, word_bboxes, words

    def _try_build_arrays(
        self,
        image_index: int,
        word_index: int,
    ) -> tuple[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray], dict[str, Any]] | None:
        entry = self._read_pseudo_entry(image_index)
        if entry is None:
            return None
        confidence_values = [float(value) for value in entry.get("confidence_values", [])]
        if word_index >= len(confidence_values):
            return None
        confidence = confidence_values[word_index]
        if confidence < self.min_confidence:
            return None
        image, word_bboxes, words = self._raw_sample(image_index)
        if word_index >= len(word_bboxes):
            return None
        word_level_char_bbox = entry.get("word_level_char_bbox", [])
        if word_index >= len(word_level_char_bbox):
            return None
        char_boxes = np.asarray(
            word_level_char_bbox[word_index],
            dtype=np.float32,
        )
        if len(char_boxes) == 0:
            return None
        cached_words = entry.get("do_care_words", words)
        word = (
            str(cached_words[word_index])
            if word_index < len(cached_words)
            else str(words[word_index])
        )
        version = int(entry.get("version", 0))
        cache_key = f"img{image_index}_word{word_index}"
        cache_path = self._cache_path(cache_key, f"v{version}")
        arrays = self._load_cache(cache_path)
        metadata = {
            "source_image_index": int(image_index),
            "word_index": int(word_index),
            "word": word,
            "word_crop_valid": True,
            "word_crop_confidence": float(confidence),
            "pseudo_cache_version": version,
            "char_boxes": char_boxes.copy(),
            "word_bbox": np.asarray(word_bboxes[word_index], dtype=np.float32),
        }
        if arrays is not None:
            return arrays, metadata
        arrays = _build_word_crop_arrays(
            image=image,
            word_bbox=np.asarray(word_bboxes[word_index], dtype=np.float32),
            char_boxes=char_boxes,
            word=word,
            gaussian_builder=self.gaussian_builder,
            target_height=self.target_height,
            max_width=self.max_width,
            mean=self.mean,
            random_horizontal_offset=self.random_horizontal_offset,
            supervise_padding=self.supervise_padding,
        )
        self._write_cache(cache_path, arrays, metadata=metadata)
        return arrays, metadata

    def _read_manifest_file(self, path: Path) -> list[dict[str, Any]]:
        try:
            with path.open("rb") as handle:
                entries = pickle.load(handle)
        except Exception:
            return []
        if not isinstance(entries, list):
            return []
        valid_entries = []
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            confidence = float(entry.get("word_crop_confidence", 0.0))
            if confidence < self.min_confidence:
                continue
            image_index = int(entry.get("source_image_index", -1))
            word_index = int(entry.get("word_index", -1))
            position = self._candidate_positions.get((image_index, word_index))
            if position is None:
                continue
            cache_path = Path(str(entry.get("cache_path", "")))
            if not cache_path.exists():
                continue
            item = dict(entry)
            item["_candidate_position"] = int(position)
            valid_entries.append(item)
        return valid_entries

    def _refresh_manifest_candidates(self, *, force: bool = False) -> None:
        if not self.cache_enabled:
            return
        self._manifest_access_count += 1
        if (
            not force
            and self._manifest_candidates
            and self._manifest_refresh_interval > 0
            and self._manifest_access_count % self._manifest_refresh_interval != 0
        ):
            return
        manifest_dir = self._manifest_dir()
        if not manifest_dir.exists():
            self._manifest_candidates = []
            return
        candidates: list[dict[str, Any]] = []
        for path in sorted(manifest_dir.glob("*.pkl")):
            candidates.extend(self._read_manifest_file(path))
        candidates.sort(key=lambda entry: int(entry["_candidate_position"]))
        self._manifest_candidates = candidates
        self._manifest_positions = [
            int(entry["_candidate_position"]) for entry in candidates
        ]

    def _nearest_manifest_entry(self, index: int) -> dict[str, Any] | None:
        if not self._manifest_candidates or not self._manifest_positions:
            return None
        target = int(index) % max(len(self._candidates), 1)
        insert_at = bisect.bisect_left(self._manifest_positions, target)
        candidate_positions = []
        if insert_at < len(self._manifest_positions):
            candidate_positions.append(insert_at)
        if insert_at > 0:
            candidate_positions.append(insert_at - 1)
        if not candidate_positions:
            candidate_positions.append(0)

        total = max(len(self._candidates), 1)

        def circular_distance(position_index: int) -> int:
            position = self._manifest_positions[position_index]
            forward = (position - target) % total
            backward = (target - position) % total
            return min(forward, backward)

        best_index = min(candidate_positions, key=circular_distance)
        return self._manifest_candidates[best_index]

    def _sample_from_manifest(
        self,
        entry: dict[str, Any],
        *,
        index: int,
    ) -> dict[str, Any] | None:
        cache_path = Path(str(entry.get("cache_path", "")))
        arrays = self._load_cache(cache_path)
        metadata = dict(entry)
        if arrays is not None:
            return self._to_sample(arrays, index=index, metadata=metadata)

        image_index = int(entry.get("source_image_index", -1))
        word_index = int(entry.get("word_index", -1))
        if image_index < 0 or word_index < 0:
            return None
        built = self._try_build_arrays(image_index, word_index)
        if built is None:
            return None
        arrays, fallback_metadata = built
        fallback_metadata.update(metadata)
        return self._to_sample(arrays, index=index, metadata=fallback_metadata)

    def __getitem__(self, index: int) -> dict[str, Any]:
        self._refresh_manifest_candidates()
        if self._should_emit_blank_negative():
            return self._blank_negative_sample(index)
        if self._manifest_candidates:
            entry = self._nearest_manifest_entry(index)
            if entry is None:
                return self._dummy_sample(index)
            sample = self._sample_from_manifest(entry, index=index)
            if sample is not None:
                return sample
        if not self._candidates:
            return self._dummy_sample(index)
        start = int(index) % len(self._candidates)
        for retry in range(max(self.max_retries, 1)):
            candidate_index = (start + retry) % len(self._candidates)
            image_index, word_index = self._candidates[candidate_index]
            built = self._try_build_arrays(image_index, word_index)
            if built is not None:
                arrays, metadata = built
                return self._to_sample(arrays, index=index, metadata=metadata)
        return self._dummy_sample(index)


class Phase3WeightedWordCropDataset(Dataset):
    def __init__(
        self,
        datasets: list[Dataset],
        weights: list[float] | None = None,
    ) -> None:
        self.datasets = [dataset for dataset in datasets if len(dataset) > 0]
        if not self.datasets:
            raise ValueError("At least one word-crop dataset is required.")
        if weights is None:
            weights = [1.0 for _ in self.datasets]
        if len(weights) != len(self.datasets):
            raise ValueError("Word-crop source weights must match dataset count.")
        self.weights = [max(float(weight), 0.0) for weight in weights]
        if sum(self.weights) <= 0.0:
            self.weights = [1.0 for _ in self.datasets]
        self._concat_len = sum(len(dataset) for dataset in self.datasets)

    def __len__(self) -> int:
        return max(self._concat_len, 1)

    def __getitem__(self, index: int) -> dict[str, Any]:
        dataset = random.choices(self.datasets, weights=self.weights, k=1)[0]
        return dataset[random.randrange(len(dataset))]


class LegacyCraftTrainDataset(Dataset):
    def __init__(
        self,
        legacy_dataset: Dataset,
        dataset_name: str,
        image_aug: Any | None = None,
        mean: Any | None = None,
        variance: Any | None = None,
    ) -> None:
        self.legacy_dataset = legacy_dataset
        self.dataset_name = dataset_name
        self.image_aug = image_aug
        self.mean = mean
        self.variance = variance

    def __len__(self) -> int:
        return len(self.legacy_dataset)

    def __getitem__(self, index: int) -> dict[str, Any]:
        image, region, affinity, confidence = self.legacy_dataset[index]
        image_tensor = torch.as_tensor(image, dtype=torch.float32)
        image_tensor = _apply_image_only_augmentations(
            image_tensor,
            self.image_aug,
            mean=self.mean,
            variance=self.variance,
        )
        return {
            "image": image_tensor,
            "char_heatmap": torch.as_tensor(region, dtype=torch.float32),
            "affinity_heatmap": torch.as_tensor(affinity, dtype=torch.float32),
            "confidence_mask": torch.as_tensor(confidence, dtype=torch.float32),
            "metadata": {
                "dataset_name": self.dataset_name,
                "sample_index": index,
                "output_size": int(getattr(self.legacy_dataset, "output_size", 0)),
            },
        }

    def __getattr__(self, name: str) -> Any:
        return getattr(self.legacy_dataset, name)


def _shared_dataset_kwargs(data: Any) -> dict[str, Any]:
    return {
        "output_size": data.output_size,
        "saved_gt_dir": getattr(data, "saved_gt_dir", None),
        "mean": data.mean,
        "variance": data.variance,
        "gauss_init_size": data.gauss_init_size,
        "gauss_sigma": data.gauss_sigma,
        "enlarge_region": data.enlarge_region,
        "enlarge_affinity": data.enlarge_affinity,
    }


def build_synthtext_train_dataset(
    config: Any,
    *,
    data: Any | None = None,
) -> Dataset:
    data = data or config.data
    legacy_dataset = Phase3SynthTextDataSet(
        data_dir=data.root,
        aug=data.aug,
        vis_test_dir=config.runtime.vis_test_dir,
        vis_opt=data.vis_opt,
        sample=data.sample,
        resize_config=_resize_config(data),
        **_shared_dataset_kwargs(data),
    )
    return LegacyCraftTrainDataset(
        legacy_dataset,
        dataset_name="synthtext",
        image_aug=getattr(data, "image_aug", None),
        mean=getattr(data, "mean", None),
        variance=getattr(data, "variance", None),
    )


def build_icdar2015_train_dataset(config: Any) -> Dataset:
    data = config.data
    dataset_cls = Phase3CustomDataset
    pseudo_cache = getattr(data, "pseudo_cache", None)
    if pseudo_cache is not None and _word_crop_enabled(config):
        pseudo_cache = deepcopy(dict(pseudo_cache))
        word_crops = config.train.get("word_crops")
        pseudo_cache["word_crop_cache_enabled"] = True
        pseudo_cache["word_crop_cache_dir"] = _cfg_get(
            word_crops,
            "cache_dir",
            Path(str(_cfg_get(pseudo_cache, "cache_dir", ""))).parent / "word_crop_cache",
        )
        pseudo_cache["word_crop_target_height"] = _cfg_int(
            word_crops,
            "target_height",
            128,
        )
        pseudo_cache["word_crop_max_width"] = _cfg_int(
            word_crops,
            "max_width",
            512,
        )
        pseudo_cache["word_crop_min_confidence"] = float(
            _cfg_get(word_crops, "min_confidence", 1.0)
        )
        pseudo_cache["word_crop_random_horizontal_offset"] = _cfg_bool(
            word_crops,
            "random_horizontal_offset",
            False,
        )
        pseudo_cache["word_crop_supervise_padding"] = _cfg_bool(
            word_crops,
            "supervise_padding",
            False,
        )
    dataset_kwargs = {
        "data_dir": data.root,
        "aug": data.aug,
        "vis_test_dir": config.runtime.vis_test_dir,
        "vis_opt": data.vis_opt,
        "sample": data.sample,
        "resize_config": _resize_config(data),
        "watershed_param": data.watershed,
        "pseudo_vis_opt": data.pseudo_vis_opt,
        "do_not_care_label": data.do_not_care_label,
        **_shared_dataset_kwargs(data),
    }
    if _cfg_bool(pseudo_cache, "enabled", False):
        dataset_cls = Phase3AsyncPseudoLabelIcdarDataset
        dataset_kwargs["pseudo_cache"] = pseudo_cache
    legacy_dataset = dataset_cls(**dataset_kwargs)
    return LegacyCraftTrainDataset(
        legacy_dataset,
        dataset_name="icdar2015",
        image_aug=getattr(data, "image_aug", None),
        mean=getattr(data, "mean", None),
        variance=getattr(data, "variance", None),
    )


def resolve_mixed_synthtext_data(config: Any) -> Any | None:
    data = config.data
    if not bool(getattr(data, "use_synthtext", False)):
        return None

    synth_data = deepcopy(dict(getattr(data, "synthtext", {})))
    synth_data.setdefault("root", data.root)
    synth_data.setdefault("saved_gt_dir", getattr(data, "saved_gt_dir", None))
    synth_data.setdefault("output_size", data.output_size)
    synth_data.setdefault("mean", data.mean)
    synth_data.setdefault("variance", data.variance)
    synth_data.setdefault("gauss_init_size", data.gauss_init_size)
    synth_data.setdefault("gauss_sigma", data.gauss_sigma)
    synth_data.setdefault("enlarge_region", data.enlarge_region)
    synth_data.setdefault("enlarge_affinity", data.enlarge_affinity)
    synth_data.setdefault("vis_opt", False)
    synth_data.setdefault("sample", -1)
    synth_data.setdefault("image_aug", None)
    synth_data.setdefault("aug", data.aug)
    synth_data.setdefault("resize", getattr(data, "resize", None))
    synth_data.setdefault("resize_mode", getattr(data, "resize_mode", None))
    return type(config)(synth_data)


def _word_crop_enabled(config: Any) -> bool:
    return _cfg_bool(config.train.get("word_crops"), "enabled", False)


def _word_crop_sources(word_crops: Any) -> set[str]:
    sources = _cfg_get(word_crops, "sources", ["auto"])
    if isinstance(sources, str):
        sources = [sources]
    return {str(source) for source in sources}


def _word_source_weight(word_crops: Any, name: str, default: float = 1.0) -> float:
    weights = _cfg_get(word_crops, "source_weights", {})
    if isinstance(weights, dict):
        if name in weights:
            return float(weights[name])
        short_name = name.removesuffix("_word")
        if short_name in weights:
            return float(weights[short_name])
    return default


def _synthtext_word_crop_config(word_crops: Any) -> Any:
    if bool(_cfg_get(word_crops, "cache_synthtext", False)):
        return word_crops
    config = deepcopy(dict(word_crops))
    config["cache_dir"] = None
    return config


def build_word_crop_train_dataset(config: Any) -> Dataset | None:
    word_crops = config.train.get("word_crops")
    if not _word_crop_enabled(config):
        return None

    dataset_name = str(config.data.dataset_name)
    sources = _word_crop_sources(word_crops)
    auto_sources = "auto" in sources
    datasets: list[Dataset] = []
    weights: list[float] = []

    def add_synthtext(data: Any) -> None:
        dataset = Phase3SynthTextWordCropDataset(
            data=data,
            word_crops=_synthtext_word_crop_config(word_crops),
        )
        datasets.append(dataset)
        weights.append(_word_source_weight(word_crops, dataset.dataset_name))

    def add_icdar(data: Any) -> None:
        dataset = Phase3IcdarWordCropDataset(data=data, word_crops=word_crops)
        datasets.append(dataset)
        weights.append(_word_source_weight(word_crops, dataset.dataset_name))

    if dataset_name == "synthtext" and (auto_sources or "synthtext" in sources):
        add_synthtext(config.data)
    if dataset_name == "icdar2015":
        if auto_sources or "icdar2015" in sources or "primary" in sources:
            add_icdar(config.data)
        synth_data = resolve_mixed_synthtext_data(config)
        if synth_data is not None and (auto_sources or "synthtext" in sources):
            add_synthtext(synth_data)

    if not datasets:
        return None
    if len(datasets) == 1:
        return datasets[0]
    return Phase3WeightedWordCropDataset(datasets, weights=weights)


class SynthTextAdapter(DatasetAdapter):
    dataset_name = "synthtext"

    def validate_layout(self, root: Path) -> list[str]:
        problems = []
        if not (root / "gt.mat").exists():
            problems.append(f"Missing SynthText ground truth: {root / 'gt.mat'}")
        return problems

    def build_train_dataset(self, config: Any) -> Dataset:
        return build_synthtext_train_dataset(config)

    def build_eval_dataset(self, config: Any) -> Any:
        raise NotImplementedError("SynthText eval is not part of the phase-2 path.")

    def collate_batch(self, samples: list[dict[str, Any]]) -> ModelBatch:
        return build_dense_heatmap_batch(samples)


class Icdar2015Adapter(DatasetAdapter):
    dataset_name = "icdar2015"

    def validate_layout(self, root: Path) -> list[str]:
        required = (
            "ch4_training_images",
            "ch4_training_localization_transcription_gt",
            "ch4_test_images",
            "ch4_test_localization_transcription_gt",
        )
        return [
            f"Missing ICDAR2015 directory: {root / name}"
            for name in required
            if not (root / name).exists()
        ]

    def build_train_dataset(self, config: Any) -> Dataset:
        return build_icdar2015_train_dataset(config)

    def build_eval_dataset(self, config: Any) -> list[EvalSample]:
        split = getattr(config.eval, "split", "test")
        return load_icdar2015_eval_samples(config.eval.root, split=split)

    def collate_batch(self, samples: list[dict[str, Any]]) -> ModelBatch:
        return build_dense_heatmap_batch(samples)


def build_dense_heatmap_batch(samples: list[dict[str, Any]]) -> ModelBatch:
    images = _stack_target(samples, "image")
    char_heatmap = _stack_target(samples, "char_heatmap")
    affinity_heatmap = _stack_target(samples, "affinity_heatmap")
    confidence_mask = _stack_target(samples, "confidence_mask")
    metadata = [sample["metadata"] for sample in samples]
    source_dataset = [
        str(sample_metadata.get("dataset_name", "unknown"))
        for sample_metadata in metadata
    ]
    output_size_counts = dict(
        Counter(
            int(sample_metadata.get("output_size", 0))
            for sample_metadata in metadata
        )
    )
    source_is_synthtext = torch.tensor(
        [name == "synthtext" for name in source_dataset],
        dtype=torch.bool,
    )
    source_is_icdar2015 = torch.tensor(
        [name == "icdar2015" for name in source_dataset],
        dtype=torch.bool,
    )

    if images.ndim != 4:
        raise ValueError(f"Expected batched images [B,C,H,W], got shape {images.shape}")
    if (
        char_heatmap.ndim != 3
        or affinity_heatmap.ndim != 3
        or confidence_mask.ndim != 3
    ):
        raise ValueError("Dense heatmaps and masks must stack to [B,H,W].")
    if not torch.isfinite(images).all():
        raise ValueError("Image batch contains non-finite values.")
    if (
        not torch.isfinite(char_heatmap).all()
        or not torch.isfinite(affinity_heatmap).all()
    ):
        raise ValueError("Target heatmaps contain non-finite values.")
    if not torch.isfinite(confidence_mask).all():
        raise ValueError("Confidence masks contain non-finite values.")
    if (
        char_heatmap.shape != affinity_heatmap.shape
        or char_heatmap.shape != confidence_mask.shape
    ):
        raise ValueError("Dense target tensors must share the same [B,H,W] shape.")
    if images.shape[0] != char_heatmap.shape[0]:
        raise ValueError("Image batch size and target batch size must match.")

    targets = [
        DetectionTarget(
            labels={
                "char_heatmap": char_heatmap,
                "affinity_heatmap": affinity_heatmap,
            },
            masks={
                "confidence_mask": confidence_mask,
                "source_is_synthtext": source_is_synthtext,
                "source_is_icdar2015": source_is_icdar2015,
            },
            metadata={
                "target_format": "craft_dense_heatmaps",
                "source_dataset": source_dataset,
                "source_dataset_counts": dict(Counter(source_dataset)),
                "output_size_counts": output_size_counts,
            },
        )
    ]
    return ModelBatch(images=images, targets=targets, metadata=metadata)


DATASET_ADAPTERS: dict[str, type[DatasetAdapter]] = {
    "synthtext": SynthTextAdapter,
    "icdar2015": Icdar2015Adapter,
}
