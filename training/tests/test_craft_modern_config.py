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

    def test_icdar_smoke_config_uses_icdar_dataset(self) -> None:
        config = ConfigNode(load_config("phase2/icdar2015_smoke"))
        self.assertEqual(config.data.dataset_name, "icdar2015")
        self.assertIn("/data/raw/icdar2015", config.data.root)
        self.assertEqual(config.distill.mode, "none")
        self.assertIn(
            "/training/craft_modern/exp/phase2/icdar2015_smoke",
            config.train.run_metadata_path,
        )
