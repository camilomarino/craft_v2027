from __future__ import annotations

import sys
from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from training.common import load_icdar2015_eval_samples
from training.common.interfaces import DatasetAdapter, DetectionTarget, ModelBatch
from training.craft_modern.datasets.async_icdar import AsyncPseudoLabelIcdarDataset
from training.craft_modern.paths import craft_root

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


def _apply_image_only_augmentations(
    image: torch.Tensor, config: Any | None
) -> torch.Tensor:
    if config is None:
        return image

    augmented = image.clone()
    if bool(getattr(config, "gaussian_noise_std", 0.0)):
        augmented = augmented + torch.randn_like(augmented) * float(
            config.gaussian_noise_std
        )

    blur_kernel = int(getattr(config, "avg_blur_kernel", 0))
    if blur_kernel > 1:
        if blur_kernel % 2 == 0:
            blur_kernel += 1
        padding = blur_kernel // 2
        augmented = torch.nn.functional.avg_pool2d(
            augmented.unsqueeze(0),
            kernel_size=blur_kernel,
            stride=1,
            padding=padding,
        ).squeeze(0)

    downscale = float(getattr(config, "downscale_factor", 1.0))
    if 0 < downscale < 1.0:
        height, width = augmented.shape[-2:]
        new_h = max(1, int(height * downscale))
        new_w = max(1, int(width * downscale))
        augmented = torch.nn.functional.interpolate(
            augmented.unsqueeze(0),
            size=(new_h, new_w),
            mode="bilinear",
            align_corners=False,
        )
        augmented = torch.nn.functional.interpolate(
            augmented,
            size=(height, width),
            mode="bilinear",
            align_corners=False,
        ).squeeze(0)

    return augmented.clamp_(-10.0, 10.0)


class LegacyCraftTrainDataset(Dataset):
    def __init__(
        self,
        legacy_dataset: Dataset,
        dataset_name: str,
        image_aug: Any | None = None,
    ) -> None:
        self.legacy_dataset = legacy_dataset
        self.dataset_name = dataset_name
        self.image_aug = image_aug

    def __len__(self) -> int:
        return len(self.legacy_dataset)

    def __getitem__(self, index: int) -> dict[str, Any]:
        image, region, affinity, confidence = self.legacy_dataset[index]
        image_tensor = torch.as_tensor(image, dtype=torch.float32)
        image_tensor = _apply_image_only_augmentations(image_tensor, self.image_aug)
        return {
            "image": image_tensor,
            "char_heatmap": torch.as_tensor(region, dtype=torch.float32),
            "affinity_heatmap": torch.as_tensor(affinity, dtype=torch.float32),
            "confidence_mask": torch.as_tensor(confidence, dtype=torch.float32),
            "metadata": {
                "dataset_name": self.dataset_name,
                "sample_index": index,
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
            masks={"confidence_mask": confidence_mask},
            metadata={"target_format": "craft_dense_heatmaps"},
        )
    ]
    metadata = [sample["metadata"] for sample in samples]
    return ModelBatch(images=images, targets=targets, metadata=metadata)


DATASET_ADAPTERS: dict[str, type[DatasetAdapter]] = {
    "synthtext": SynthTextAdapter,
    "icdar2015": Icdar2015Adapter,
}
