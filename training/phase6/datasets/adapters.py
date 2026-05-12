from __future__ import annotations

import io
import sys
from collections import Counter
from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from training.common import load_eval_samples, load_icdar2015_eval_samples
from training.common.interfaces import DatasetAdapter, DetectionTarget, ModelBatch
from training.phase6.datasets.async_icdar import AsyncPseudoLabelIcdarDataset
from training.phase6.datasets.ddi100 import Ddi100Dataset
from training.phase6.datasets.real_mix import (
    AsyncPseudoLabelRealMixDataset,
    RealMixPseudoLabelDataset,
    StaticPseudoLabelRealMixDataset,
)
from training.phase6.paths import craft_root

_CRAFT_ROOT = craft_root()
if str(_CRAFT_ROOT) not in sys.path:
    sys.path.insert(0, str(_CRAFT_ROOT))

from data.dataset import CustomDataset, SynthTextDataSet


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
        if hasattr(self.legacy_dataset, "sample_metadata"):
            metadata = self.legacy_dataset.sample_metadata(index)
        else:
            metadata = {
                "dataset_name": self.dataset_name,
                "sample_index": index,
            }
        metadata.setdefault("dataset_name", self.dataset_name)
        metadata.setdefault("sample_index", index)
        return {
            "image": image_tensor,
            "char_heatmap": torch.as_tensor(region, dtype=torch.float32),
            "affinity_heatmap": torch.as_tensor(affinity, dtype=torch.float32),
            "confidence_mask": torch.as_tensor(confidence, dtype=torch.float32),
            "metadata": metadata,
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


def _section_with_common_defaults(data: Any, section_name: str) -> Any:
    section = dict(getattr(data, section_name, {}))
    for key in (
        "output_size",
        "mean",
        "variance",
        "gauss_init_size",
        "gauss_sigma",
        "enlarge_region",
        "enlarge_affinity",
        "vis_opt",
        "sample",
        "image_aug",
        "aug",
    ):
        if key not in section and key in data:
            section[key] = data[key]
    return type(data)(section)


def build_synthtext_train_dataset(
    config: Any,
    *,
    data: Any | None = None,
) -> Dataset:
    data = data or config.data
    legacy_dataset = SynthTextDataSet(
        data_dir=data.root,
        aug=data.aug,
        vis_test_dir=config.runtime.vis_test_dir,
        vis_opt=data.vis_opt,
        sample=data.sample,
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
    dataset_cls = CustomDataset
    dataset_kwargs = {
        "data_dir": data.root,
        "aug": data.aug,
        "vis_test_dir": config.runtime.vis_test_dir,
        "vis_opt": data.vis_opt,
        "sample": data.sample,
        "watershed_param": data.watershed,
        "pseudo_vis_opt": data.pseudo_vis_opt,
        "do_not_care_label": data.do_not_care_label,
        **_shared_dataset_kwargs(data),
    }
    if bool(getattr(getattr(data, "pseudo_cache", {}), "enabled", False)):
        dataset_cls = AsyncPseudoLabelIcdarDataset
        dataset_kwargs["pseudo_cache"] = data.pseudo_cache
    legacy_dataset = dataset_cls(**dataset_kwargs)
    return LegacyCraftTrainDataset(
        legacy_dataset,
        dataset_name="icdar2015",
        image_aug=getattr(data, "image_aug", None),
        mean=getattr(data, "mean", None),
        variance=getattr(data, "variance", None),
    )


def build_ddi100_train_dataset(config: Any, *, data: Any | None = None) -> Dataset:
    data = data or config.data
    legacy_dataset = Ddi100Dataset(
        data_dir=data.root,
        aug=data.aug,
        vis_test_dir=config.runtime.vis_test_dir,
        vis_opt=data.vis_opt,
        sample=data.sample,
        split=str(getattr(data, "split", "train")),
        dataset_name=str(getattr(data, "dataset_name", "ddi100")),
        resize=getattr(data, "resize", None),
        tiling=getattr(data, "tiling", None),
        **_shared_dataset_kwargs(data),
    )
    return LegacyCraftTrainDataset(
        legacy_dataset,
        dataset_name=str(getattr(data, "dataset_name", "ddi100")),
        image_aug=getattr(data, "image_aug", None),
        mean=getattr(data, "mean", None),
        variance=getattr(data, "variance", None),
    )


def _real_dataset_items(data: Any) -> list[Any]:
    items = data.get("real_datasets", None)
    if items is None:
        items = data.get("datasets", None)
    if items is None:
        return []
    return list(items)


def build_real_mix_train_dataset(config: Any, *, data: Any | None = None) -> Dataset:
    data = data or config.data
    samples = []
    for item in _real_dataset_items(data):
        if not bool(_cfg_get(item, "enabled", True)):
            continue
        name = str(_cfg_get(item, "name", ""))
        root = _cfg_get(item, "root", None)
        split = str(_cfg_get(item, "split", "train"))
        if not name or root is None:
            raise ValueError("Each real_mix dataset entry requires name and root.")
        loaded = load_eval_samples(name, root=root, split=split)
        limit = int(_cfg_get(item, "sample", -1))
        if limit > 0:
            loaded = loaded[:limit]
        repeat = max(int(_cfg_get(item, "repeat", 1)), 1)
        for _ in range(repeat):
            samples.extend(loaded)
    if not samples:
        raise ValueError("real_mix did not load any training samples.")

    dataset_cls = RealMixPseudoLabelDataset
    dataset_kwargs = {
        "samples": samples,
        "dataset_name": "real_mix",
        "data_dir": data.root,
        "aug": data.aug,
        "vis_test_dir": config.runtime.vis_test_dir,
        "vis_opt": data.vis_opt,
        "sample": data.sample,
        "watershed_param": data.watershed,
        "pseudo_vis_opt": data.pseudo_vis_opt,
        "do_not_care_label": data.do_not_care_label,
        **_shared_dataset_kwargs(data),
    }
    if bool(getattr(getattr(data, "pseudo_cache", {}), "enabled", False)):
        dataset_cls = AsyncPseudoLabelRealMixDataset
        dataset_kwargs["pseudo_cache"] = data.pseudo_cache
    return LegacyCraftTrainDataset(
        dataset_cls(**dataset_kwargs),
        dataset_name="real_mix",
        image_aug=getattr(data, "image_aug", None),
        mean=getattr(data, "mean", None),
        variance=getattr(data, "variance", None),
    )


def build_static_real_mix_train_dataset(
    config: Any,
    *,
    data: Any | None = None,
) -> Dataset:
    data = data or config.data
    samples = []
    for item in _real_dataset_items(data):
        if not bool(_cfg_get(item, "enabled", True)):
            continue
        name = str(_cfg_get(item, "name", ""))
        root = _cfg_get(item, "root", None)
        split = str(_cfg_get(item, "split", "train"))
        if not name or root is None:
            raise ValueError("Each static real_mix dataset entry requires name and root.")
        loaded = load_eval_samples(name, root=root, split=split)
        limit = int(_cfg_get(item, "sample", -1))
        if limit > 0:
            loaded = loaded[:limit]
        repeat = max(int(_cfg_get(item, "repeat", 1)), 1)
        for _ in range(repeat):
            samples.extend(loaded)
    if not samples:
        raise ValueError("static real_mix did not load any training samples.")

    dataset_kwargs = {
        "samples": samples,
        "dataset_name": "real_mix_static",
        "data_dir": data.root,
        "aug": data.aug,
        "vis_test_dir": config.runtime.vis_test_dir,
        "vis_opt": data.vis_opt,
        "sample": data.sample,
        "watershed_param": data.watershed,
        "pseudo_vis_opt": data.pseudo_vis_opt,
        "do_not_care_label": data.do_not_care_label,
        "pseudo_cache": data.pseudo_cache,
        **_shared_dataset_kwargs(data),
    }
    return LegacyCraftTrainDataset(
        StaticPseudoLabelRealMixDataset(**dataset_kwargs),
        dataset_name="real_mix_static",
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
    return type(config)(synth_data)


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
        raise NotImplementedError("SynthText eval is not part of the phase-6 path.")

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


class Ddi100Adapter(DatasetAdapter):
    dataset_name = "ddi100"

    def validate_layout(self, root: Path) -> list[str]:
        required = ("books", "train.pickle", "test.pickle")
        return [
            f"Missing DDI-100 path: {root / name}"
            for name in required
            if not (root / name).exists()
        ]

    def build_train_dataset(self, config: Any) -> Dataset:
        return build_ddi100_train_dataset(config)

    def build_eval_dataset(self, config: Any) -> list[Any]:
        split = getattr(config.eval, "split", "test")
        return load_eval_samples(
            "ddi100",
            root=config.eval.root,
            split=split,
            max_samples=int(config.eval.get("max_samples_for_loader", 0) or 0),
        )

    def collate_batch(self, samples: list[dict[str, Any]]) -> ModelBatch:
        return build_dense_heatmap_batch(samples)


class DdiStaticMixAdapter(DatasetAdapter):
    dataset_name = "ddi_static_mix"

    def validate_layout(self, root: Path) -> list[str]:
        return [] if root.exists() else [f"Missing data root: {root}"]

    def build_train_dataset(self, config: Any) -> Dataset:
        ddi_data = _section_with_common_defaults(config.data, "ddi100")
        return build_ddi100_train_dataset(config, data=ddi_data)

    def build_eval_dataset(self, config: Any) -> list[Any]:
        split = getattr(config.eval, "split", "test")
        return load_eval_samples(
            str(config.eval.dataset_name),
            root=config.eval.root,
            split=split,
        )

    def collate_batch(self, samples: list[dict[str, Any]]) -> ModelBatch:
        return build_dense_heatmap_batch(samples)


class BerruttiAdapter(DatasetAdapter):
    dataset_name = "berrutti"

    def validate_layout(self, root: Path) -> list[str]:
        required = (
            root / "images",
            root / "bounding_boxes_lines" / "bounding_boxes_lines_via2.json",
        )
        return [f"Missing Berrutti path: {path}" for path in required if not path.exists()]

    def build_train_dataset(self, config: Any) -> Dataset:
        raise NotImplementedError("Berrutti is evaluation-only in phase 6.")

    def build_eval_dataset(self, config: Any) -> list[Any]:
        split = getattr(config.eval, "split", "all")
        return load_eval_samples(
            "berrutti",
            root=config.eval.root,
            split=split,
            max_samples=int(config.eval.get("max_samples_for_loader", 0) or 0),
        )

    def collate_batch(self, samples: list[dict[str, Any]]) -> ModelBatch:
        return build_dense_heatmap_batch(samples)


class RealMixAdapter(DatasetAdapter):
    dataset_name = "real_mix"

    def validate_layout(self, root: Path) -> list[str]:
        return [] if root.exists() else [f"Missing data root: {root}"]

    def build_train_dataset(self, config: Any) -> Dataset:
        return build_real_mix_train_dataset(config)

    def build_eval_dataset(self, config: Any) -> list[Any]:
        split = getattr(config.eval, "split", "test")
        return load_eval_samples(
            str(config.eval.dataset_name),
            root=config.eval.root,
            split=split,
        )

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
    source_is_synthtext = torch.tensor(
        [name == "synthtext" for name in source_dataset],
        dtype=torch.bool,
    )
    source_is_icdar2015 = torch.tensor(
        [name == "icdar2015" for name in source_dataset],
        dtype=torch.bool,
    )
    source_is_ddi100 = torch.tensor(
        [name in {"ddi100", "ddi100_full"} for name in source_dataset],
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
                "source_is_ddi100": source_is_ddi100,
            },
            metadata={
                "target_format": "craft_dense_heatmaps",
                "source_dataset": source_dataset,
                "source_dataset_counts": dict(Counter(source_dataset)),
            },
        )
    ]
    return ModelBatch(images=images, targets=targets, metadata=metadata)


DATASET_ADAPTERS: dict[str, type[DatasetAdapter]] = {
    "berruti": BerruttiAdapter,
    "berrutti": BerruttiAdapter,
    "synthtext": SynthTextAdapter,
    "icdar2015": Icdar2015Adapter,
    "ddi100": Ddi100Adapter,
    "ddi_static_mix": DdiStaticMixAdapter,
    "real_mix": RealMixAdapter,
}
