from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch

from training.common import (
    build_model_from_family,
    build_training_scheduler,
    load_model_for_eval,
)
from training.common.interfaces import DetectorModel
from training.phase4 import Phase4CraftRunner
from training.phase4.config.load_config import ConfigNode, load_config
from training.phase4.models import ConvNextPhase4Model
from training.phase4.train import build_model


class CraftModernPhase4Tests(unittest.TestCase):
    def test_phase4_config_resolves_own_training_root(self) -> None:
        config = ConfigNode(load_config("synth_smoke"))
        self.assertIn("/training/phase4", config.runtime.vis_test_dir)
        self.assertIn("/training/phase4/exp/synth_smoke", config.train.run_metadata_path)
        self.assertEqual(config.data.dataset_name, "synthtext")
        self.assertFalse(config.model.use_hf_backbone)
        self.assertEqual(config.model.encoder_dims, [16, 32, 64, 128])
        self.assertEqual(config.train.layer_decay, 1.0)

    def test_phase4_full_configs_keep_phase2_recipe_shape(self) -> None:
        synth = ConfigNode(load_config("synth_full"))
        icdar = ConfigNode(load_config("icdar2015_full"))

        self.assertTrue(synth.model.use_hf_backbone)
        self.assertEqual(synth.model.pretrained_name, "facebook/convnextv2-tiny-22k-224")
        self.assertEqual(synth.train.batch_size, 12)
        self.assertEqual(synth.train.criterion, "maploss_v3")
        self.assertTrue(synth.train.backbone_lr_ramp.enabled)
        self.assertEqual(synth.train.backbone_lr_ramp.start_scale, 0.1)
        self.assertEqual(synth.train.backbone_lr_ramp.end_step, 750)
        self.assertNotIn("word_crops", synth.train)
        self.assertNotIn("multiscale", synth.train)

        self.assertTrue(icdar.model.use_hf_backbone)
        self.assertIsNone(icdar.model.pretrained_name)
        self.assertEqual(icdar.train.real_batch_size, 16)
        self.assertEqual(icdar.train.synth_batch_size, 4)
        self.assertEqual(icdar.train.criterion, "maploss_v2")
        self.assertEqual(icdar.train.teacher_refresh_interval, 250)
        self.assertTrue(icdar.train.refresh_teacher_from_student)
        self.assertTrue(icdar.train.backbone_lr_ramp.enabled)
        self.assertEqual(icdar.train.backbone_lr_ramp.start_scale, 0.1)
        self.assertEqual(icdar.train.backbone_lr_ramp.end_step, 750)
        self.assertNotIn("word_crops", icdar.train)
        self.assertNotIn("multiscale", icdar.train)
        self.assertIn(
            "/training/phase4/exp/synth_full/best_checkpoint.pth",
            icdar.train.init_checkpoint_path,
        )

    def test_build_phase4_model_from_smoke_config(self) -> None:
        model = build_model(ConfigNode(load_config("synth_smoke")))
        self.assertIsInstance(model, DetectorModel)
        self.assertIsInstance(model, ConvNextPhase4Model)
        self.assertEqual(model.model_name, "craft_phase4_convnext")
        batch = model.build_batch(torch.randn(1, 3, 64, 64))
        outputs = model.forward_train(batch)
        self.assertEqual(outputs.char_heatmap.shape, (1, 1, 32, 32))

    def test_phase4_is_registered_in_common_model_loader(self) -> None:
        config = ConfigNode(load_config("synth_smoke"))
        model = build_model_from_family("craft_phase4_convnext", config)
        self.assertEqual(model.model_name, "craft_phase4_convnext")

    def test_phase4_checkpoint_loads_through_common_model_loader(self) -> None:
        config = ConfigNode(load_config("synth_smoke"))
        model = build_model(config)
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "checkpoint.pth"
            model.save_checkpoint(path, step=3)
            loaded = load_model_for_eval(
                "craft_phase4_convnext",
                config=config,
                checkpoint_path=str(path),
                map_location="cpu",
                device="cpu",
            )
        self.assertEqual(loaded.model_name, "craft_phase4_convnext")

    def test_phase4_runner_is_phase2_recipe_runner(self) -> None:
        runner = Phase4CraftRunner()
        self.assertEqual(runner.runner_name, "phase4_convnext_phase2_recipe")
        self.assertFalse(hasattr(runner, "_make_word_crop_loader"))
        self.assertFalse(hasattr(runner, "_multiscale_specs"))

    def test_phase4_backbone_lr_ramp_only_scales_backbone(self) -> None:
        raw_config = load_config("synth_smoke")
        raw_config["train"]["lr"] = 1.0e-4
        raw_config["train"]["warmup_steps"] = 0
        raw_config["train"]["backbone_lr_scale"] = 0.5
        raw_config["train"]["head_lr_scale"] = 1.0
        raw_config["train"]["backbone_lr_ramp"] = {
            "enabled": True,
            "start_scale": 0.1,
            "end_step": 750,
        }
        config = ConfigNode(raw_config)
        model = build_model(config)
        runner = Phase4CraftRunner()
        optimizer = torch.optim.AdamW(
            runner._parameter_groups(model, config),
            lr=float(config.train.lr),
            weight_decay=float(config.train.weight_decay),
        )
        scheduler = build_training_scheduler(optimizer, config)

        runner._apply_backbone_lr_ramp(optimizer, scheduler, config, step=0)
        backbone_lrs = [
            float(group["lr"])
            for group in optimizer.param_groups
            if group.get("phase4_lr_role") == "backbone"
        ]
        head_lrs = [
            float(group["lr"])
            for group in optimizer.param_groups
            if group.get("phase4_lr_role") == "head"
        ]
        self.assertTrue(backbone_lrs)
        self.assertTrue(head_lrs)
        for lr in backbone_lrs:
            self.assertAlmostEqual(lr, 1.0e-5)
        for lr in head_lrs:
            self.assertAlmostEqual(lr, 1.0e-4)

        runner._apply_backbone_lr_ramp(optimizer, scheduler, config, step=750)
        for group in optimizer.param_groups:
            if group.get("phase4_lr_role") == "backbone":
                self.assertAlmostEqual(float(group["lr"]), 5.0e-5)
            if group.get("phase4_lr_role") == "head":
                self.assertAlmostEqual(float(group["lr"]), 1.0e-4)


if __name__ == "__main__":
    unittest.main()
