from __future__ import annotations

import unittest

from training.craft_modern.config.load_config import ConfigNode, load_config


class CraftModernConfigTests(unittest.TestCase):
    def test_load_config_resolves_modern_training_root(self) -> None:
        config = ConfigNode(load_config("phase2/synth_smoke"))
        self.assertIn("/training/craft_modern", config.runtime.vis_test_dir)
        self.assertIn("/data/raw/synthtext/SynthText", config.data.root)
        self.assertEqual(config.train.backbone_lr_scale, 0.5)
        self.assertEqual(config.train.seed, 1337)
        self.assertTrue(config.train.deterministic)
        self.assertTrue(config.train.deterministic_warn_only)
        self.assertEqual(config.eval.fast.enabled, False)

    def test_synth_full_config_uses_lightweight_defaults(self) -> None:
        config = ConfigNode(load_config("phase2/synth_full"))
        self.assertEqual(config.data.dataset_name, "synthtext")
        self.assertFalse(config.train.use_ema)
        self.assertFalse(config.train.deterministic)
        self.assertFalse(config.train.deterministic_warn_only)
        self.assertTrue(config.train.cudnn_benchmark)
        self.assertEqual(config.train.save_every_n_steps, 5000)
        self.assertFalse(config.eval.enabled)

    def test_icdar_full_config_uses_sparse_lightweight_eval(self) -> None:
        config = ConfigNode(load_config("phase2/icdar2015_full"))
        self.assertEqual(config.data.dataset_name, "icdar2015")
        self.assertFalse(config.train.use_ema)
        self.assertFalse(config.train.deterministic)
        self.assertFalse(config.train.deterministic_warn_only)
        self.assertTrue(config.train.cudnn_benchmark)
        self.assertEqual(config.train.save_every_n_steps, 2000)
        self.assertFalse(config.eval.fast.enabled)
        self.assertTrue(config.eval.full.enabled)
        self.assertEqual(config.eval.full.interval, 2000)

    def test_icdar_smoke_config_uses_icdar_dataset(self) -> None:
        config = ConfigNode(load_config("phase2/icdar2015_smoke"))
        self.assertEqual(config.data.dataset_name, "icdar2015")
        self.assertIn("/data/raw/icdar2015", config.data.root)
        self.assertEqual(config.distill.mode, "none")
        self.assertIn(
            "/training/craft_modern/exp/phase2/icdar2015_smoke",
            config.train.run_metadata_path,
        )

    def test_synth_resume_safe_config_points_to_resume_checkpoint(self) -> None:
        config = ConfigNode(load_config("phase2/synth_resume_safe"))
        self.assertEqual(config.data.dataset_name, "synthtext")
        self.assertIn(
            "/training/craft_modern/exp/phase2/synth_full/last_checkpoint_step900.pth",
            config.train.resume_checkpoint,
        )
        self.assertFalse(config.train.pin_memory)
        self.assertEqual(config.train.save_every_n_steps, 1000)
        self.assertFalse(config.train.keep_step_checkpoints)
