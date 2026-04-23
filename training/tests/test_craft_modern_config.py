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
        self.assertTrue(config.train.use_ema)
        self.assertEqual(config.train.batch_size, 12)
        self.assertEqual(config.train.num_workers, 8)
        self.assertTrue(config.train.persistent_workers)
        self.assertEqual(config.train.prefetch_factor, 1)
        self.assertEqual(config.train.gradient_accumulation_steps, 1)
        self.assertTrue(config.train.shuffle)
        self.assertFalse(config.train.pin_memory)
        self.assertFalse(config.train.deterministic)
        self.assertFalse(config.train.deterministic_warn_only)
        self.assertTrue(config.train.cudnn_benchmark)
        self.assertEqual(config.train.save_every_n_steps, 250)
        self.assertTrue(config.eval.enabled)
        self.assertTrue(config.eval.fast.enabled)
        self.assertTrue(config.eval.full.enabled)
        self.assertEqual(config.eval.fast.interval, 250)
        self.assertEqual(config.eval.fast.max_samples, 25)

    def test_icdar_full_config_uses_sparse_lightweight_eval(self) -> None:
        config = ConfigNode(load_config("phase2/icdar2015_full"))
        self.assertEqual(config.data.dataset_name, "icdar2015")
        self.assertTrue(config.train.use_ema)
        self.assertEqual(config.train.batch_size, 16)
        self.assertEqual(config.train.num_workers, 0)
        self.assertEqual(config.train.real_num_workers, 4)
        self.assertEqual(config.train.synth_num_workers, 8)
        self.assertTrue(config.train.persistent_workers)
        self.assertEqual(config.train.prefetch_factor, 1)
        self.assertTrue(config.train.shuffle)
        self.assertFalse(config.train.deterministic)
        self.assertFalse(config.train.deterministic_warn_only)
        self.assertTrue(config.train.cudnn_benchmark)
        self.assertEqual(config.train.save_every_n_steps, 2000)
        self.assertTrue(config.train.keep_step_checkpoints)
        self.assertEqual(config.train.log_every_n_steps, 25)
        self.assertEqual(config.train.teacher_refresh_interval, 250)
        self.assertFalse(config.eval.fast.enabled)
        self.assertTrue(config.eval.full.enabled)
        self.assertEqual(config.eval.full.interval, 1000)
        self.assertEqual(config.distill.mode, "heatmap")
        self.assertTrue(config.data.use_synthtext)
        self.assertEqual(config.data.synth_ratio, 5)
        self.assertEqual(config.data.image_aug.gaussian_noise_std, 0.0)
        self.assertEqual(config.data.image_aug.avg_blur_kernel, 0)
        self.assertEqual(config.data.image_aug.downscale_factor, 1.0)
        self.assertTrue(config.data.pseudo_cache.enabled)
        self.assertIn(
            "/training/craft_modern/exp/phase2/icdar2015_full/pseudo_cache",
            config.data.pseudo_cache.cache_dir,
        )
        self.assertIn("/data/raw/synthtext/SynthText", config.data.synthtext.root)
        self.assertIn(
            "/training/craft/exp/baseline/syn_train_baseline/CRAFT_clr_amp_50000.pth",
            config.train.teacher_checkpoint_path,
        )

    def test_icdar_smoke_config_uses_icdar_dataset(self) -> None:
        config = ConfigNode(load_config("phase2/icdar2015_smoke"))
        self.assertEqual(config.data.dataset_name, "icdar2015")
        self.assertIn("/data/raw/icdar2015", config.data.root)
        self.assertEqual(config.distill.mode, "none")
        self.assertEqual(config.train.max_steps, 1)
        self.assertEqual(config.data.sample, 2)
        self.assertTrue(config.train.shuffle)
        self.assertEqual(config.train.log_every_n_steps, 1)
        self.assertEqual(config.train.teacher_refresh_interval, 1)
        self.assertTrue(config.data.use_synthtext)
        self.assertEqual(config.data.synthtext.sample, 2)
        self.assertIn(
            "/training/craft/exp/baseline/syn_train_baseline/CRAFT_clr_amp_50000.pth",
            config.train.teacher_checkpoint_path,
        )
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
        self.assertTrue(config.train.use_ema)
        self.assertEqual(config.train.batch_size, 12)
        self.assertEqual(config.train.num_workers, 8)
        self.assertEqual(config.train.gradient_accumulation_steps, 1)
        self.assertTrue(config.train.shuffle)
        self.assertFalse(config.train.pin_memory)
        self.assertEqual(config.train.save_every_n_steps, 1000)
        self.assertFalse(config.train.keep_step_checkpoints)
