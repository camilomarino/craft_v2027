from __future__ import annotations

import hashlib
import json
import os
import pickle
import random
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from training.phase6.paths import craft_root

_CRAFT_ROOT = craft_root()
if str(_CRAFT_ROOT) not in sys.path:
    sys.path.insert(0, str(_CRAFT_ROOT))

from data.dataset import CraftBaseDataset


def _cfg_get(config: Any, key: str, default: Any = None) -> Any:
    if config is None:
        return default
    if isinstance(config, dict):
        return config.get(key, default)
    if hasattr(config, "get"):
        value = config.get(key)
        return default if value is None else value
    return getattr(config, key, default)


def ddi_text_mask_box_stem(mask_path: Path) -> str:
    stem = mask_path.stem
    if not stem.endswith("_0"):
        raise ValueError(f"Expected a DDI text mask ending in '_0.png', got {mask_path}.")
    return stem[:-2]


def _order_xy_quad(points: np.ndarray) -> np.ndarray:
    pts = np.asarray(points, dtype=np.float32).reshape(4, 2)
    center = pts.mean(axis=0)
    angles = np.arctan2(pts[:, 1] - center[1], pts[:, 0] - center[0])
    ordered = pts[np.argsort(angles)].astype(np.float32)

    start = int(np.argmin(ordered.sum(axis=1)))
    ordered = np.roll(ordered, -start, axis=0)

    # After rotating to top-left, keep a clockwise TL,TR,BR,BL order. DDI
    # stores corners in a crossing order for many boxes, which breaks polygon
    # drawing and gaussian target generation if preserved as-is.
    if ordered[1, 0] < ordered[-1, 0]:
        ordered = np.concatenate([ordered[:1], ordered[:0:-1]], axis=0)
    return ordered.astype(np.float32)


def ddi_yx_to_xy(points: Any) -> np.ndarray:
    pts = np.asarray(points, dtype=np.float32).reshape(-1, 2)
    if pts.shape[0] != 4:
        raise ValueError(f"Expected a 4-point DDI box, got shape {pts.shape}.")
    return _order_xy_quad(pts[:, [1, 0]])


class Ddi100Dataset(CraftBaseDataset):
    def __init__(
        self,
        *,
        output_size: int,
        data_dir: str,
        saved_gt_dir: str | None,
        mean: Any,
        variance: Any,
        gauss_init_size: int,
        gauss_sigma: float,
        enlarge_region: Any,
        enlarge_affinity: Any,
        aug: Any,
        vis_test_dir: str,
        vis_opt: bool,
        sample: int,
        split: str = "train",
        dataset_name: str = "ddi100",
        resize: Any | None = None,
        tiling: Any | None = None,
    ) -> None:
        super().__init__(
            output_size,
            data_dir,
            saved_gt_dir,
            mean,
            variance,
            gauss_init_size,
            gauss_sigma,
            enlarge_region,
            enlarge_affinity,
            aug,
            vis_test_dir,
            vis_opt,
            sample,
        )
        self.root = Path(data_dir)
        self.split = str(split).lower()
        self.dataset_name = str(dataset_name)
        self.resize = resize
        self.resize_keep_aspect = bool(_cfg_get(resize, "keep_aspect", False))
        self.resize_pad_value = int(_cfg_get(resize, "pad_value", 255))
        self._cache_signature_params = {
            "gauss_init_size": gauss_init_size,
            "gauss_sigma": gauss_sigma,
            "enlarge_region": list(enlarge_region),
            "enlarge_affinity": list(enlarge_affinity),
        }
        self.tiling = tiling
        self.tiling_enabled = bool(_cfg_get(tiling, "enabled", False))
        self.tile_source_size = int(_cfg_get(tiling, "tile_source_size", output_size))
        self.tiles_per_image_epoch = max(
            1,
            int(_cfg_get(tiling, "tiles_per_image_epoch", 1)),
        )
        self.tile_max_retries = max(1, int(_cfg_get(tiling, "max_retries", 20)))
        self.tile_pad_value = int(_cfg_get(tiling, "pad_value", 255))
        self._last_tile_metadata: dict[int, dict[str, Any]] = {}
        self.samples = self._discover_samples()
        if not self.samples:
            raise FileNotFoundError(f"No DDI-100 samples found under {self.root}.")
        self.img_names = [str(item["image_path"].relative_to(self.root)) for item in self.samples]
        self.init_sample_index()
        self.vis_index = list(range(1000))

    def init_sample_index(self):
        if self.sample != -1:
            random.seed(0)
            self.idx = random.sample(range(0, len(self)), min(self.sample, len(self)))

    def __len__(self) -> int:
        base_len = len(self.samples)
        if self.tiling_enabled:
            base_len *= self.tiles_per_image_epoch
        if self.sample != -1 and self.idx is not None:
            return len(self.idx)
        return base_len

    def _sample_index_for_request(self, index: int) -> int:
        if not self.samples:
            raise IndexError("DDI-100 dataset is empty.")
        return int(index) % len(self.samples)

    def sample_metadata(self, index: int) -> dict[str, Any]:
        if self.sample != -1 and self.idx is not None:
            index = self.idx[index]
        sample_index = self._sample_index_for_request(index)
        sample = self.samples[sample_index]
        metadata = {
            "dataset_name": self.dataset_name,
            "sample_index": sample_index,
            "sample_id": sample["sample_id"],
            "image_path": str(sample["image_path"]),
            "mask_path": str(sample.get("mask_path", "")),
            "box_path": str(sample["box_path"]),
        }
        if self.tiling_enabled:
            metadata.update(
                {
                    "tiling_enabled": True,
                    "virtual_sample_index": int(index),
                    "tile_source_size": self.tile_source_size,
                }
            )
            metadata.update(self._last_tile_metadata.get(int(index), {}))
        return metadata

    def _discover_samples(self) -> list[dict[str, Any]]:
        books_root = self.root / "books"
        if not books_root.exists():
            return []
        samples: list[dict[str, Any]] = []
        for mask_path in sorted(books_root.glob("**/gen_masks/*_0.png")):
            book_dir = mask_path.parents[1]
            text_mask_stem = ddi_text_mask_box_stem(mask_path)
            image_stem = "_".join(mask_path.stem.split("_")[:-1])
            image_path = book_dir / "gen_imgs" / f"{image_stem}.png"
            box_path = book_dir / "gen_boxes" / f"{text_mask_stem}.pickle"
            if not box_path.exists():
                continue
            if not image_path.exists():
                continue
            samples.append(
                {
                    "sample_id": f"{book_dir.name}/{mask_path.stem}",
                    "book_id": book_dir.name,
                    "image_path": image_path,
                    "mask_path": mask_path,
                    "box_path": box_path,
                }
            )
        split_ids = self._load_split_ids()
        if split_ids is None:
            return samples
        filtered = [
            sample
            for sample in samples
            if self._sample_matches_split(sample, split_ids)
        ]
        return filtered

    def _load_split_ids(self) -> dict[str, set[str]] | None:
        if self.split in {"all", "all_discovered", "*", ""}:
            return None
        split_file = self.root / f"{self.split}.pickle"
        if not split_file.exists():
            return None
        try:
            with open(split_file, "rb") as handle:
                payload = pickle.load(handle)
        except Exception:
            return None
        if not isinstance(payload, (list, tuple)):
            raise ValueError(f"Unexpected DDI split payload in {split_file}: {type(payload)!r}")
        split_ids: dict[str, set[str]] = {}
        for book_index, page_ids in enumerate(payload, start=1):
            book_id = f"{book_index:02d}"
            values: set[str] = set()
            if isinstance(page_ids, (list, tuple, set)):
                iterable = page_ids
            else:
                iterable = [page_ids]
            for page_id in iterable:
                text = str(page_id)
                values.add(text)
                values.add(Path(text).stem)
            split_ids[book_id] = values
        return split_ids

    def _sample_matches_split(self, sample: dict[str, Any], split_ids: dict[str, set[str]]) -> bool:
        image_path = Path(sample["image_path"])
        page_id = image_path.stem.split("_")[0]
        return page_id in split_ids.get(str(sample["book_id"]), set())

    def make_gt_score(self, index: int):
        if self.tiling_enabled:
            (
                image,
                region_score,
                affinity_score,
                confidence_mask,
                word_level_char_bbox,
                words,
            ) = self._make_tiled_gt_score(index)
            return (
                image,
                region_score,
                affinity_score,
                confidence_mask,
                word_level_char_bbox,
                [],
                words,
            )

        sample = self.samples[index]
        image = cv2.imread(str(sample["image_path"]), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(f"Unable to read DDI-100 image: {sample['image_path']}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        img_h, img_w = image.shape[:2]

        with open(sample["box_path"], "rb") as handle:
            boxes = pickle.load(handle)

        confidence_mask = np.ones((img_h, img_w), dtype=np.float32)
        word_level_char_bbox: list[np.ndarray] = []
        words: list[str] = []
        horizontal_text_bools: list[bool] = []

        for word_info in boxes:
            chars = list(word_info.get("chars", []))
            if not chars:
                continue
            char_boxes = []
            text_parts = []
            for char_info in chars:
                char_boxes.append(ddi_yx_to_xy(char_info["box"]))
                text_parts.append(str(char_info.get("text", "")))
            if not char_boxes:
                continue
            word_level_char_bbox.append(np.asarray(char_boxes, dtype=np.float32))
            words.append(str(word_info.get("text", "")) or "".join(text_parts))
            horizontal_text_bools.append(True)

        if word_level_char_bbox:
            region_score = self.gaussian_builder.generate_region(
                img_h,
                img_w,
                word_level_char_bbox,
                horizontal_text_bools=horizontal_text_bools,
            )
            affinity_score, all_affinity_bbox = self.gaussian_builder.generate_affinity(
                img_h,
                img_w,
                word_level_char_bbox,
                horizontal_text_bools=horizontal_text_bools,
            )
        else:
            region_score = np.zeros((img_h, img_w), dtype=np.float32)
            affinity_score = np.zeros((img_h, img_w), dtype=np.float32)
            all_affinity_bbox = []

        random_crop_cfg = _cfg_get(self.aug, "random_crop", None)
        if self.resize_keep_aspect or not bool(_cfg_get(random_crop_cfg, "option", False)):
            image, region_score, affinity_score, confidence_mask = (
                self._resize_scores_to_output(
                    image,
                    region_score,
                    affinity_score,
                    confidence_mask,
                )
            )

        return (
            image,
            region_score,
            affinity_score,
            confidence_mask,
            word_level_char_bbox,
            all_affinity_bbox,
            words,
        )

    def load_saved_gt_score(self, index: int):
        if self.tiling_enabled:
            return self._make_tiled_gt_score(index)

        sample = self.samples[index]
        image, word_level_char_bbox, words = self._load_image_and_char_boxes(sample)
        img_h, img_w = image.shape[:2]
        cache_path = self._cache_path(sample)

        scores = None
        if cache_path.exists():
            try:
                scores = np.load(cache_path, mmap_mode="r")
                if scores.shape != (3, self.output_size, self.output_size):
                    scores = None
            except Exception:
                scores = None

        if scores is None:
            region_score, affinity_score, confidence_mask = self._build_dense_scores(
                img_h,
                img_w,
                word_level_char_bbox,
            )
            image, region_score, affinity_score, confidence_mask = self._resize_scores_to_output(
                image,
                region_score,
                affinity_score,
                confidence_mask,
            )
            scores_to_save = np.stack(
                [region_score, affinity_score, confidence_mask],
                axis=0,
            )
            scores_to_save = np.clip(np.rint(scores_to_save * 255.0), 0, 255).astype(np.uint8)
            self._write_cache(cache_path, scores_to_save, sample)
            scores = scores_to_save
        else:
            image = self._resize_image_to_output(image)

        return (
            image,
            np.asarray(scores[0], dtype=np.float32) / 255.0,
            np.asarray(scores[1], dtype=np.float32) / 255.0,
            np.asarray(scores[2], dtype=np.float32) / 255.0,
            word_level_char_bbox,
            words,
        )

    def _load_image_and_char_boxes(
        self,
        sample: dict[str, Any],
    ) -> tuple[np.ndarray, list[np.ndarray], list[str]]:
        image = cv2.imread(str(sample["image_path"]), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(f"Unable to read DDI-100 image: {sample['image_path']}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        with open(sample["box_path"], "rb") as handle:
            boxes = pickle.load(handle)

        word_level_char_bbox: list[np.ndarray] = []
        words: list[str] = []
        for word_info in boxes:
            chars = list(word_info.get("chars", []))
            if not chars:
                continue
            char_boxes = []
            text_parts = []
            for char_info in chars:
                char_boxes.append(ddi_yx_to_xy(char_info["box"]))
                text_parts.append(str(char_info.get("text", "")))
            if not char_boxes:
                continue
            word_level_char_bbox.append(np.asarray(char_boxes, dtype=np.float32))
            words.append(str(word_info.get("text", "")) or "".join(text_parts))
        return image, word_level_char_bbox, words

    def _tile_bounds_for_anchor(
        self,
        *,
        img_h: int,
        img_w: int,
        anchor_bbox: np.ndarray,
    ) -> tuple[int, int, int, int]:
        tile_size = int(self.tile_source_size)
        points = np.asarray(anchor_bbox, dtype=np.float32).reshape(-1, 2)
        center_x = float(points[:, 0].mean())
        center_y = float(points[:, 1].mean())
        jitter = float(tile_size) * 0.25
        center_x += random.uniform(-jitter, jitter)
        center_y += random.uniform(-jitter, jitter)
        max_x0 = max(img_w - tile_size, 0)
        max_y0 = max(img_h - tile_size, 0)
        x0 = int(round(center_x - tile_size / 2.0))
        y0 = int(round(center_y - tile_size / 2.0))
        x0 = max(0, min(x0, max_x0))
        y0 = max(0, min(y0, max_y0))
        return x0, y0, min(x0 + tile_size, img_w), min(y0 + tile_size, img_h)

    def _filter_char_boxes_to_tile(
        self,
        word_level_char_bbox: list[np.ndarray],
        words: list[str],
        *,
        x0: int,
        y0: int,
    ) -> tuple[list[np.ndarray], list[str]]:
        x1 = x0 + int(self.tile_source_size)
        y1 = y0 + int(self.tile_source_size)
        selected_boxes: list[np.ndarray] = []
        selected_words: list[str] = []
        for word_bbox, word in zip(word_level_char_bbox, words):
            points = np.asarray(word_bbox, dtype=np.float32).reshape(-1, 2)
            inside = (
                (points[:, 0] >= x0)
                & (points[:, 0] < x1)
                & (points[:, 1] >= y0)
                & (points[:, 1] < y1)
            )
            if not bool(inside.all()):
                continue
            translated = np.asarray(word_bbox, dtype=np.float32).copy()
            translated[:, :, 0] -= float(x0)
            translated[:, :, 1] -= float(y0)
            selected_boxes.append(translated)
            selected_words.append(word)
        return selected_boxes, selected_words

    def _make_tiled_gt_score(
        self,
        index: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[np.ndarray], list[str]]:
        sample_index = self._sample_index_for_request(index)
        sample = self.samples[sample_index]
        image, word_level_char_bbox, words = self._load_image_and_char_boxes(sample)
        img_h, img_w = image.shape[:2]
        tile_size = int(self.tile_source_size)

        candidate_indices = list(range(len(word_level_char_bbox)))
        selected_boxes: list[np.ndarray] = []
        selected_words: list[str] = []
        x0 = y0 = x1 = y1 = 0

        for _ in range(self.tile_max_retries):
            if candidate_indices:
                anchor_index = random.choice(candidate_indices)
                anchor_bbox = word_level_char_bbox[anchor_index]
            else:
                anchor_bbox = np.asarray(
                    [[[0.0, 0.0], [img_w, 0.0], [img_w, img_h], [0.0, img_h]]],
                    dtype=np.float32,
                )
            x0, y0, x1, y1 = self._tile_bounds_for_anchor(
                img_h=img_h,
                img_w=img_w,
                anchor_bbox=anchor_bbox,
            )
            selected_boxes, selected_words = self._filter_char_boxes_to_tile(
                word_level_char_bbox,
                words,
                x0=x0,
                y0=y0,
            )
            if selected_boxes:
                break

        tile_image = np.full(
            (tile_size, tile_size, 3),
            self.tile_pad_value,
            dtype=image.dtype,
        )
        crop = image[y0:y1, x0:x1]
        tile_image[: crop.shape[0], : crop.shape[1]] = crop

        region_score, affinity_score, confidence_mask = self._build_dense_scores(
            tile_size,
            tile_size,
            selected_boxes,
        )
        image_out, region_out, affinity_out, confidence_out = self._resize_scores_to_output(
            tile_image,
            region_score,
            affinity_score,
            confidence_mask,
        )

        if selected_boxes:
            heights = [
                float(np.asarray(word).reshape(-1, 2)[:, 1].max() - np.asarray(word).reshape(-1, 2)[:, 1].min())
                * float(self.output_size)
                / float(tile_size)
                for word in selected_boxes
            ]
            effective_target_height = float(np.mean(heights))
        else:
            effective_target_height = 0.0
        self._last_tile_metadata[int(index)] = {
            "tile_origin_xy": (int(x0), int(y0)),
            "tile_bounds_xyxy": (int(x0), int(y0), int(x1), int(y1)),
            "tile_word_count": len(selected_boxes),
            "effective_target_height": effective_target_height,
        }

        return (
            image_out,
            region_out,
            affinity_out,
            confidence_out,
            selected_boxes,
            selected_words,
        )

    def _build_dense_scores(
        self,
        img_h: int,
        img_w: int,
        word_level_char_bbox: list[np.ndarray],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        confidence_mask = np.ones((img_h, img_w), dtype=np.float32)
        if not word_level_char_bbox:
            return (
                np.zeros((img_h, img_w), dtype=np.float32),
                np.zeros((img_h, img_w), dtype=np.float32),
                confidence_mask,
            )
        horizontal_text_bools = [True for _ in word_level_char_bbox]
        region_score = self.gaussian_builder.generate_region(
            img_h,
            img_w,
            word_level_char_bbox,
            horizontal_text_bools=horizontal_text_bools,
        )
        affinity_score, _all_affinity_bbox = self.gaussian_builder.generate_affinity(
            img_h,
            img_w,
            word_level_char_bbox,
            horizontal_text_bools=horizontal_text_bools,
        )
        return region_score, affinity_score, confidence_mask

    def _resize_scores_to_output(
        self,
        image: np.ndarray,
        region_score: np.ndarray,
        affinity_score: np.ndarray,
        confidence_mask: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if self.resize_keep_aspect:
            return self._resize_scores_to_output_keep_aspect(
                image,
                region_score,
                affinity_score,
                confidence_mask,
            )
        size = (self.output_size, self.output_size)
        return (
            cv2.resize(image, size, interpolation=cv2.INTER_CUBIC),
            cv2.resize(region_score, size, interpolation=cv2.INTER_CUBIC),
            cv2.resize(affinity_score, size, interpolation=cv2.INTER_CUBIC),
            cv2.resize(confidence_mask, size, interpolation=cv2.INTER_NEAREST),
        )

    def _resize_shape_keep_aspect(self, image: np.ndarray) -> tuple[int, int]:
        img_h, img_w = image.shape[:2]
        scale = min(
            float(self.output_size) / max(float(img_w), 1.0),
            float(self.output_size) / max(float(img_h), 1.0),
        )
        new_w = max(1, min(self.output_size, int(round(float(img_w) * scale))))
        new_h = max(1, min(self.output_size, int(round(float(img_h) * scale))))
        return new_h, new_w

    def _resize_image_to_output(self, image: np.ndarray) -> np.ndarray:
        if not self.resize_keep_aspect:
            return cv2.resize(
                image,
                (self.output_size, self.output_size),
                interpolation=cv2.INTER_CUBIC,
            )
        new_h, new_w = self._resize_shape_keep_aspect(image)
        resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
        canvas = np.full(
            (self.output_size, self.output_size, 3),
            self.resize_pad_value,
            dtype=image.dtype,
        )
        canvas[:new_h, :new_w] = resized
        return canvas

    def _resize_scores_to_output_keep_aspect(
        self,
        image: np.ndarray,
        region_score: np.ndarray,
        affinity_score: np.ndarray,
        confidence_mask: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        new_h, new_w = self._resize_shape_keep_aspect(image)
        image_out = np.full(
            (self.output_size, self.output_size, 3),
            self.resize_pad_value,
            dtype=image.dtype,
        )
        region_out = np.zeros((self.output_size, self.output_size), dtype=np.float32)
        affinity_out = np.zeros((self.output_size, self.output_size), dtype=np.float32)
        confidence_out = np.ones((self.output_size, self.output_size), dtype=np.float32)

        image_resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
        region_resized = cv2.resize(
            region_score,
            (new_w, new_h),
            interpolation=cv2.INTER_CUBIC,
        )
        affinity_resized = cv2.resize(
            affinity_score,
            (new_w, new_h),
            interpolation=cv2.INTER_CUBIC,
        )
        confidence_resized = cv2.resize(
            confidence_mask,
            (new_w, new_h),
            interpolation=cv2.INTER_NEAREST,
        )

        image_out[:new_h, :new_w] = image_resized
        region_out[:new_h, :new_w] = region_resized
        affinity_out[:new_h, :new_w] = affinity_resized
        confidence_out[:new_h, :new_w] = confidence_resized
        return image_out, region_out, affinity_out, confidence_out

    def _cache_path(self, sample: dict[str, Any]) -> Path:
        cache_root = Path(str(self.saved_gt_dir)) / self._cache_version()
        cache_identity_path = Path(sample.get("mask_path", sample["image_path"]))
        cache_rel = str(cache_identity_path.relative_to(self.root))
        digest = hashlib.sha1(cache_rel.encode("utf-8")).hexdigest()
        return cache_root / digest[:2] / f"{digest}.npy"

    def _cache_version(self) -> str:
        signature = {
            "format": "ddi_dense_targets_final_npy_uint8",
            "version": 2,
            "output_size": self.output_size,
            "resize_keep_aspect": self.resize_keep_aspect,
            "resize_pad_value": self.resize_pad_value,
            **self._cache_signature_params,
        }
        encoded = json.dumps(signature, sort_keys=True, default=str).encode("utf-8")
        return "v1_" + hashlib.sha1(encoded).hexdigest()[:12]

    def _write_cache(
        self,
        cache_path: Path,
        scores: np.ndarray,
        sample: dict[str, Any],
    ) -> None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = cache_path.with_name(f"{cache_path.name}.{os.getpid()}.tmp")
        with open(tmp_path, "wb") as handle:
            np.save(handle, scores, allow_pickle=False)
        try:
            os.replace(tmp_path, cache_path)
        except FileExistsError:
            tmp_path.unlink(missing_ok=True)
