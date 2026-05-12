from __future__ import annotations

import unittest
import pickle
import tempfile
from pathlib import Path

import cv2
import numpy as np
import torch

from training.phase6.config.load_config import load_config
from training.phase6.config.load_config import ConfigNode
from training.phase6.datasets.ddi100 import ddi_yx_to_xy
from training.phase6.datasets.adapters import DATASET_ADAPTERS
from training.phase6.datasets.ddi100 import Ddi100Dataset
from training.phase6.datasets.real_mix import StaticPseudoLabelRealMixDataset
from training.phase6.losses import SourceDatasetWeightedLoss
from training.phase6.runner import Phase6CraftRunner
from training.phase6.tiled_evaluation import TiledEvalConfig, evaluate_samples_tiled
from training.common.eval_datasets import load_ddi100_eval_samples
from training.common.evaluation import EvalAnnotation, EvalSample
from training.common.interfaces import ModelBatch, ModelOutputs
from training.common.postprocessing import HeatmapWordPostprocessConfig


class FakeTiledDetector(torch.nn.Module):
    model_name = "fake_tiled_detector"

    def __init__(self) -> None:
        super().__init__()
        self.postprocess_config = HeatmapWordPostprocessConfig(
            text_threshold=0.5,
            link_threshold=0.2,
            low_text=0.2,
            min_component_size=2,
            output_stride=2,
        )

    def prepare_eval_batch(
        self,
        image,
        *,
        device=None,
        canvas_size=64,
        mag_ratio=1.0,
    ):
        del image, mag_ratio
        tensor = torch.zeros((1, 3, canvas_size, canvas_size), dtype=torch.float32)
        if device is not None:
            tensor = tensor.to(device)
        heatmap_size = canvas_size // 2
        return (
            ModelBatch(
                images=tensor,
                metadata=[{"heatmap_height": heatmap_size, "heatmap_width": heatmap_size}],
            ),
            None,
        )

    def forward_eval(self, batch: ModelBatch) -> ModelOutputs:
        batch_size = batch.images.shape[0]
        heatmap_size = batch.images.shape[-1] // 2
        char = torch.zeros(
            (batch_size, 1, heatmap_size, heatmap_size),
            dtype=batch.images.dtype,
            device=batch.images.device,
        )
        link = torch.zeros_like(char)
        center = heatmap_size // 2
        char[:, :, center - 3 : center + 3, center - 8 : center + 8] = 1.0
        link[:, :, center - 2 : center + 2, center - 6 : center + 6] = 1.0
        return ModelOutputs(char_heatmap=char.half(), affinity_heatmap=link.half())

    def forward_train(self, batch: ModelBatch) -> ModelOutputs:
        return self.forward_eval(batch)


class Phase6Tests(unittest.TestCase):
    def test_ddi100_adapter_is_registered(self) -> None:
        self.assertIn("ddi100", DATASET_ADAPTERS)

    def test_berrutti_eval_adapter_is_registered(self) -> None:
        self.assertIn("berrutti", DATASET_ADAPTERS)
        self.assertIn("berruti", DATASET_ADAPTERS)

    def test_ddi_static_mix_adapter_is_registered(self) -> None:
        self.assertIn("ddi_static_mix", DATASET_ADAPTERS)

    def test_ddi_box_conversion_swaps_yx_to_xy_and_orders_quad(self) -> None:
        yx_box = np.asarray([[20, 10], [10, 10], [20, 40], [10, 40]], dtype=np.float32)
        xy_box = ddi_yx_to_xy(yx_box)

        np.testing.assert_array_equal(
            xy_box,
            np.asarray([[10, 10], [40, 10], [40, 20], [10, 20]], dtype=np.float32),
        )

    def test_ddi_synth_configs_load(self) -> None:
        smoke = load_config("ddi_synth_smoke")
        full = load_config("ddi_synth_full")

        self.assertEqual(smoke["data"]["dataset_name"], "ddi100")
        self.assertEqual(full["data"]["dataset_name"], "ddi100")
        self.assertEqual(full["data"]["split"], "all")
        self.assertTrue(full["data"]["use_synthtext"])
        self.assertEqual(full["train"]["real_batch_size"], 16)
        self.assertEqual(full["train"]["synth_batch_size"], 4)

    def test_ddi_static_mix_configs_load(self) -> None:
        smoke = load_config("ddi_static_mix_smoke")
        full = load_config("ddi_static_mix_full")

        self.assertEqual(smoke["data"]["dataset_name"], "ddi_static_mix")
        self.assertEqual(full["data"]["dataset_name"], "ddi_static_mix")
        self.assertEqual(full["data"]["ddi100"]["split"], "train")
        self.assertEqual(full["train"]["ddi_batch_size"], 8)
        self.assertEqual(full["train"]["icdar2015_batch_size"], 6)
        self.assertEqual(full["train"]["rest_real_batch_size"], 3)
        self.assertEqual(full["train"]["synth_batch_size"], 3)
        self.assertEqual(full["train"]["criterion"], "maploss_v2")
        self.assertEqual(full["train"]["neg_rto"], 0.3)
        self.assertEqual(full["train"]["n_min_neg"], 5000)
        self.assertTrue(full["train"]["loss"]["source_dataset_weighting"]["enabled"])
        self.assertEqual(
            full["train"]["loss"]["source_dataset_weighting"]["groups"][0]["weight"],
            0.40,
        )
        self.assertTrue(full["data"]["ddi100"]["tiling"]["enabled"])
        self.assertEqual(full["data"]["ddi100"]["tiling"]["tile_source_size"], 736)
        self.assertEqual(full["train"]["scheduler"], "legacy_step_decay")
        self.assertFalse(full["train"]["refresh_teacher_from_student"])
        self.assertEqual(full["train"]["teacher_update_policy"], "static_prefill")
        self.assertTrue(
            full["data"]["real_mix"]["pseudo_cache"]["require_prefilled_cache"]
        )
        self.assertEqual(
            full["eval"]["additional_datasets"][0]["dataset_name"],
            "ddi100",
        )
        self.assertEqual(full["eval"]["additional_datasets"][0]["split"], "test")
        self.assertTrue(full["eval"]["additional_datasets"][0]["tiling"]["enabled"])
        self.assertEqual(
            full["eval"]["additional_datasets"][0]["tiling"]["tile_source_size"],
            736,
        )
        self.assertEqual(
            full["eval"]["additional_datasets"][1]["dataset_name"],
            "berrutti",
        )
        self.assertEqual(full["eval"]["additional_datasets"][1]["split"], "all")
        self.assertTrue(full["eval"]["additional_datasets"][1]["fast"]["enabled"])
        self.assertTrue(full["eval"]["additional_datasets"][1]["tiling"]["enabled"])
        self.assertEqual(
            full["eval"]["additional_datasets"][1]["tiling"]["tile_source_size"],
            1568,
        )

    def test_ddi_static_mix_dual_ddi_configs_load(self) -> None:
        smoke = load_config("ddi_static_mix_dual_ddi_smoke")
        full = load_config("ddi_static_mix_dual_ddi_full")
        icdar_heavy = load_config("ddi_static_mix_dual_ddi_icdar_heavy_full")

        self.assertEqual(smoke["data"]["dataset_name"], "ddi_static_mix")
        self.assertEqual(full["data"]["dataset_name"], "ddi_static_mix")
        self.assertEqual(full["train"]["ddi_batch_size"], 3)
        self.assertEqual(full["train"]["ddi_full_batch_size"], 1)
        self.assertEqual(full["train"]["ddi_full_step_fraction"], 0.15)
        self.assertEqual(full["data"]["ddi100"]["dataset_name"], "ddi100")
        self.assertEqual(full["data"]["ddi100_full"]["dataset_name"], "ddi100_full")
        self.assertFalse(full["data"]["ddi100_full"]["tiling"]["enabled"])
        self.assertTrue(full["data"]["ddi100_full"]["resize"]["keep_aspect"])
        self.assertEqual(full["data"]["ddi100_full"]["output_size"], 2560)
        self.assertEqual(icdar_heavy["train"]["icdar2015_batch_size"], 11)
        self.assertEqual(icdar_heavy["train"]["icdar2017_batch_size"], 6)
        self.assertEqual(icdar_heavy["train"]["synth_batch_size"], 1)
        groups = icdar_heavy["train"]["loss"]["source_dataset_weighting"]["groups"]
        self.assertEqual(groups[0]["name"], "icdar2015")
        self.assertEqual(groups[0]["weight"], 0.58)
        self.assertEqual(groups[1]["name"], "icdar2017_mlt")
        self.assertEqual(groups[1]["weight"], 0.30)

    def test_ddi_static_mix_builds_source_weighted_criterion(self) -> None:
        config = ConfigNode(load_config("ddi_static_mix_smoke"))
        criterion = Phase6CraftRunner()._build_criterion(config)

        self.assertIsInstance(criterion, SourceDatasetWeightedLoss)
        self.assertEqual(
            [group.name for group in criterion.groups],
            ["ddi100", "icdar2015", "rest"],
        )

    def test_ddi_static_mix_dual_ddi_builds_source_weighted_criterion(self) -> None:
        config = ConfigNode(load_config("ddi_static_mix_dual_ddi_smoke"))
        criterion = Phase6CraftRunner()._build_criterion(config)

        self.assertIsInstance(criterion, SourceDatasetWeightedLoss)
        self.assertEqual(
            [group.name for group in criterion.groups],
            ["ddi100_local", "ddi100_full", "icdar2015", "rest", "synthtext"],
        )
        self.assertTrue(Phase6CraftRunner()._use_static_mix_ddi_full_step(config, 1))
        self.assertFalse(Phase6CraftRunner()._use_static_mix_ddi_full_step(config, 0))

    def test_ddi_dataset_generates_dense_targets(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            book = root / "books" / "01"
            image_dir = book / "gen_imgs"
            mask_dir = book / "gen_masks"
            box_dir = book / "gen_boxes"
            image_dir.mkdir(parents=True)
            mask_dir.mkdir()
            box_dir.mkdir()
            image = np.full((64, 64, 3), 255, dtype=np.uint8)
            mask = np.full((64, 64, 3), 127, dtype=np.uint8)
            cv2.imwrite(str(image_dir / "page_0.png"), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
            cv2.imwrite(str(mask_dir / "page_0_0.png"), cv2.cvtColor(mask, cv2.COLOR_RGB2BGR))
            boxes = [
                {
                    "text": "ab",
                    "box": np.asarray([[10, 10], [10, 30], [25, 30], [25, 10]], dtype=np.float32),
                    "chars": [
                        {
                            "text": "a",
                            "box": np.asarray([[10, 10], [10, 18], [25, 18], [25, 10]], dtype=np.float32),
                        },
                        {
                            "text": "b",
                            "box": np.asarray([[10, 20], [10, 30], [25, 30], [25, 20]], dtype=np.float32),
                        },
                    ],
                }
            ]
            with open(box_dir / "page_0.pickle", "wb") as handle:
                pickle.dump(boxes, handle)
            with open(root / "train.pickle", "wb") as handle:
                pickle.dump([["does_not_match_the_image_path"]], handle)

            aug = ConfigNode(
                {
                    "random_scale": {"option": False, "range": [1.0, 1.0]},
                    "random_rotate": {"option": False, "max_angle": 0},
                    "random_crop": {
                        "option": True,
                        "version": "random_resize_crop_synth",
                        "rnd_threshold": 1.0,
                    },
                    "random_horizontal_flip": {"option": False},
                    "random_colorjitter": {
                        "option": False,
                        "brightness": 0.0,
                        "contrast": 0.0,
                        "saturation": 0.0,
                        "hue": 0.0,
                    },
                }
            )
            dataset = Ddi100Dataset(
                output_size=64,
                data_dir=str(root),
                saved_gt_dir=str(root / "cache"),
                mean=[0.485, 0.456, 0.406],
                variance=[0.229, 0.224, 0.225],
                gauss_init_size=50,
                gauss_sigma=10,
                enlarge_region=[0.5, 0.5],
                enlarge_affinity=[0.5, 0.5],
                aug=aug,
                vis_test_dir=str(root / "vis"),
                vis_opt=False,
                sample=-1,
                split="all",
            )

            self.assertEqual(len(dataset.samples), 1)
            image_tensor, region, affinity, confidence = dataset[0]
            cache_files = list((root / "cache").glob("**/*.npy"))

        self.assertEqual(image_tensor.shape, (3, 64, 64))
        self.assertEqual(region.shape, (32, 32))
        self.assertEqual(affinity.shape, (32, 32))
        self.assertEqual(confidence.shape, (32, 32))
        self.assertGreater(float(region.max()), 0.0)
        self.assertEqual(len(cache_files), 1)

    def test_ddi_dataset_generates_dynamic_tiles_before_resize(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            book = root / "books" / "01"
            image_dir = book / "gen_imgs"
            mask_dir = book / "gen_masks"
            box_dir = book / "gen_boxes"
            image_dir.mkdir(parents=True)
            mask_dir.mkdir()
            box_dir.mkdir()
            image = np.full((80, 80, 3), 255, dtype=np.uint8)
            cv2.imwrite(str(image_dir / "page_0.png"), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
            cv2.imwrite(str(mask_dir / "page_0_0.png"), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
            boxes = [
                {
                    "text": "ab",
                    "chars": [
                        {
                            "text": "a",
                            "box": np.asarray([[20, 20], [20, 28], [35, 28], [35, 20]], dtype=np.float32),
                        },
                        {
                            "text": "b",
                            "box": np.asarray([[20, 30], [20, 40], [35, 40], [35, 30]], dtype=np.float32),
                        },
                    ],
                }
            ]
            with open(box_dir / "page_0.pickle", "wb") as handle:
                pickle.dump(boxes, handle)

            aug = ConfigNode(
                {
                    "random_scale": {"option": False, "range": [1.0, 1.0]},
                    "random_rotate": {"option": False, "max_angle": 0},
                    "random_crop": {"option": False, "version": "random_crop"},
                    "random_horizontal_flip": {"option": False},
                    "random_colorjitter": {
                        "option": False,
                        "brightness": 0.0,
                        "contrast": 0.0,
                        "saturation": 0.0,
                        "hue": 0.0,
                    },
                }
            )
            dataset = Ddi100Dataset(
                output_size=64,
                data_dir=str(root),
                saved_gt_dir=str(root / "cache"),
                mean=[0.485, 0.456, 0.406],
                variance=[0.229, 0.224, 0.225],
                gauss_init_size=50,
                gauss_sigma=10,
                enlarge_region=[0.5, 0.5],
                enlarge_affinity=[0.5, 0.5],
                aug=aug,
                vis_test_dir=str(root / "vis"),
                vis_opt=False,
                sample=-1,
                split="all",
                tiling=ConfigNode(
                    {
                        "enabled": True,
                        "tile_source_size": 32,
                        "tiles_per_image_epoch": 3,
                        "max_retries": 10,
                        "pad_value": 255,
                    }
                ),
            )

            image_tensor, region, affinity, confidence = dataset[0]
            metadata = dataset.sample_metadata(0)

        self.assertEqual(len(dataset), 3)
        self.assertEqual(image_tensor.shape, (3, 64, 64))
        self.assertEqual(region.shape, (32, 32))
        self.assertEqual(affinity.shape, (32, 32))
        self.assertEqual(confidence.shape, (32, 32))
        self.assertGreater(float(region.max()), 0.0)
        self.assertTrue(metadata["tiling_enabled"])
        self.assertGreater(metadata["effective_target_height"], 0.0)

    def test_ddi_dataset_full_page_resize_preserves_aspect_and_source(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            book = root / "books" / "01"
            image_dir = book / "gen_imgs"
            mask_dir = book / "gen_masks"
            box_dir = book / "gen_boxes"
            image_dir.mkdir(parents=True)
            mask_dir.mkdir()
            box_dir.mkdir()
            image = np.full((40, 80, 3), 255, dtype=np.uint8)
            cv2.imwrite(str(image_dir / "page_0.png"), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
            cv2.imwrite(str(mask_dir / "page_0_0.png"), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
            boxes = [
                {
                    "text": "a",
                    "chars": [
                        {
                            "text": "a",
                            "box": np.asarray([[10, 10], [10, 30], [20, 30], [20, 10]], dtype=np.float32),
                        }
                    ],
                }
            ]
            with open(box_dir / "page_0.pickle", "wb") as handle:
                pickle.dump(boxes, handle)
            aug = ConfigNode(
                {
                    "random_scale": {"option": False, "range": [1.0, 1.0]},
                    "random_rotate": {"option": False, "max_angle": 0},
                    "random_crop": {"option": False, "version": "random_crop"},
                    "random_horizontal_flip": {"option": False},
                    "random_colorjitter": {
                        "option": False,
                        "brightness": 0.0,
                        "contrast": 0.0,
                        "saturation": 0.0,
                        "hue": 0.0,
                    },
                }
            )
            dataset = Ddi100Dataset(
                output_size=64,
                data_dir=str(root),
                saved_gt_dir=None,
                mean=[0.485, 0.456, 0.406],
                variance=[0.229, 0.224, 0.225],
                gauss_init_size=50,
                gauss_sigma=10,
                enlarge_region=[0.5, 0.5],
                enlarge_affinity=[0.5, 0.5],
                aug=aug,
                vis_test_dir=str(root / "vis"),
                vis_opt=False,
                sample=-1,
                split="all",
                dataset_name="ddi100_full",
                resize=ConfigNode({"keep_aspect": True, "pad_value": 255}),
            )

            image_tensor, region, affinity, confidence = dataset[0]
            metadata = dataset.sample_metadata(0)

        self.assertEqual(metadata["dataset_name"], "ddi100_full")
        self.assertEqual(image_tensor.shape, (3, 64, 64))
        self.assertEqual(region.shape, (32, 32))
        self.assertEqual(affinity.shape, (32, 32))
        self.assertEqual(confidence.shape, (32, 32))
        self.assertGreater(float(region.max()), 0.0)

    def test_tiled_eval_runs_heatmap_fusion_path(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            image_path = root / "sample.png"
            image = np.full((80, 80, 3), 255, dtype=np.uint8)
            cv2.imwrite(str(image_path), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
            sample = EvalSample(
                image_path=image_path,
                sample_id="sample",
                annotations=[
                    EvalAnnotation(
                        points=np.asarray(
                            [[24, 24], [56, 24], [56, 40], [24, 40]],
                            dtype=np.float32,
                        ),
                        text="test",
                        ignore=False,
                    )
                ],
            )

            metrics = evaluate_samples_tiled(
                FakeTiledDetector(),
                [sample],
                device="cpu",
                tiling=TiledEvalConfig(
                    enabled=True,
                    tile_source_size=64,
                    tile_input_size=64,
                    overlap=0.5,
                    tile_batch_size=2,
                ),
            )

        self.assertIn("precision", metrics)
        self.assertIn("recall", metrics)
        self.assertIn("hmean", metrics)

    def test_ddi_dataset_respects_book_page_split(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            for book_id, page_stem in (("01", "10_0"), ("02", "20_0")):
                book = root / "books" / book_id
                image_dir = book / "gen_imgs"
                mask_dir = book / "gen_masks"
                box_dir = book / "gen_boxes"
                image_dir.mkdir(parents=True)
                mask_dir.mkdir()
                box_dir.mkdir()
                image = np.full((32, 32, 3), 255, dtype=np.uint8)
                cv2.imwrite(str(image_dir / f"{page_stem}.png"), image)
                cv2.imwrite(str(mask_dir / f"{page_stem}_0.png"), image)
                boxes = [
                    {
                        "text": "x",
                        "chars": [
                            {
                                "text": "x",
                                "box": np.asarray(
                                    [[5, 5], [5, 15], [15, 15], [15, 5]],
                                    dtype=np.float32,
                                ),
                            }
                        ],
                    }
                ]
                with open(box_dir / f"{page_stem}.pickle", "wb") as handle:
                    pickle.dump(boxes, handle)
            with open(root / "train.pickle", "wb") as handle:
                pickle.dump([["10"], ["not_20"]], handle)
            with open(root / "test.pickle", "wb") as handle:
                pickle.dump([["not_10"], ["20"]], handle)

            aug = ConfigNode(
                {
                    "random_scale": {"option": False, "range": [1.0, 1.0]},
                    "random_rotate": {"option": False, "max_angle": 0},
                    "random_crop": {
                        "option": True,
                        "version": "random_resize_crop_synth",
                        "rnd_threshold": 1.0,
                    },
                    "random_horizontal_flip": {"option": False},
                    "random_colorjitter": {
                        "option": False,
                        "brightness": 0.0,
                        "contrast": 0.0,
                        "saturation": 0.0,
                        "hue": 0.0,
                    },
                }
            )
            kwargs = dict(
                output_size=32,
                data_dir=str(root),
                saved_gt_dir=str(root / "cache"),
                mean=[0.485, 0.456, 0.406],
                variance=[0.229, 0.224, 0.225],
                gauss_init_size=20,
                gauss_sigma=5,
                enlarge_region=[0.5, 0.5],
                enlarge_affinity=[0.5, 0.5],
                aug=aug,
                vis_test_dir=str(root / "vis"),
                vis_opt=False,
                sample=-1,
            )
            train_dataset = Ddi100Dataset(**kwargs, split="train")
            test_samples = load_ddi100_eval_samples(root, split="test")

        self.assertEqual([sample["sample_id"] for sample in train_dataset.samples], ["01/10_0_0"])
        self.assertEqual([sample.sample_id for sample in test_samples], ["02/20_0"])

    def test_static_real_mix_requires_prefilled_cache(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            image_path = root / "sample.png"
            image = np.full((64, 64, 3), 255, dtype=np.uint8)
            cv2.imwrite(str(image_path), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
            aug = ConfigNode(
                {
                    "random_scale": {"option": False, "range": [1.0, 1.0]},
                    "random_rotate": {"option": False, "max_angle": 0},
                    "random_crop": {
                        "option": True,
                        "version": "random_resize_crop_synth",
                        "rnd_threshold": 1.0,
                    },
                    "random_horizontal_flip": {"option": False},
                    "random_colorjitter": {
                        "option": False,
                        "brightness": 0.0,
                        "contrast": 0.0,
                        "saturation": 0.0,
                        "hue": 0.0,
                    },
                }
            )
            sample = EvalSample(
                image_path=image_path,
                sample_id="sample",
                raw={"dataset_name": "icdar2015"},
                annotations=[
                    EvalAnnotation(
                        points=np.asarray(
                            [[10, 10], [40, 10], [40, 25], [10, 25]],
                            dtype=np.float32,
                        ),
                        text="test",
                        ignore=False,
                    )
                ],
            )
            dataset = StaticPseudoLabelRealMixDataset(
                samples=[sample],
                dataset_name="real_mix_static",
                output_size=64,
                data_dir=str(root),
                saved_gt_dir=None,
                mean=[0.485, 0.456, 0.406],
                variance=[0.229, 0.224, 0.225],
                gauss_init_size=50,
                gauss_sigma=10,
                enlarge_region=[0.5, 0.5],
                enlarge_affinity=[0.5, 0.5],
                aug=aug,
                vis_test_dir=str(root / "vis"),
                vis_opt=False,
                sample=-1,
                watershed_param=ConfigNode(
                    {"version": "skimage", "sure_fg_th": 0.75, "sure_bg_th": 0.05}
                ),
                pseudo_vis_opt=False,
                do_not_care_label=["###", ""],
                pseudo_cache={
                    "enabled": True,
                    "cache_dir": str(root / "cache"),
                    "async_updates": False,
                    "prefill_before_training": True,
                    "require_prefilled_cache": True,
                },
            )

            with self.assertRaisesRegex(RuntimeError, "Missing static pseudo-label"):
                dataset[0]

    def test_source_balanced_loss_preserves_configured_group_weights(self) -> None:
        class MeanTargetLoss(torch.nn.Module):
            def forward(
                self,
                region_scores_label,
                affinity_scores_label,
                region_scores_pre,
                affinity_scores_pre,
                mask,
                neg_rto,
                n_min_neg,
            ):
                del affinity_scores_label, region_scores_pre, affinity_scores_pre
                del mask, neg_rto, n_min_neg
                return region_scores_label.mean()

        config = {
            "enabled": True,
            "strict": True,
            "groups": [
                {"name": "ddi100", "datasets": ["ddi100"], "weight": 0.40},
                {"name": "icdar2015", "datasets": ["icdar2015"], "weight": 0.30},
                {"name": "rest", "datasets": ["__other__"], "weight": 0.30},
            ],
        }
        loss_fn = SourceDatasetWeightedLoss.from_config(MeanTargetLoss(), config)
        labels = torch.tensor([10.0, 20.0, 30.0, 40.0]).view(4, 1, 1)

        loss = loss_fn(
            labels,
            labels,
            torch.zeros_like(labels),
            torch.zeros_like(labels),
            torch.ones_like(labels),
            0.3,
            10,
            source_dataset=["ddi100", "icdar2015", "synthtext", "totaltext"],
        )

        self.assertAlmostEqual(float(loss), 20.5)
        self.assertAlmostEqual(
            float(loss_fn.last_source_losses["ddi100_weight"]),
            0.40,
        )
        self.assertAlmostEqual(
            float(loss_fn.last_source_losses["icdar2015_weight"]),
            0.30,
        )
        self.assertAlmostEqual(
            float(loss_fn.last_source_losses["rest_weight"]),
            0.30,
        )


if __name__ == "__main__":
    unittest.main()
