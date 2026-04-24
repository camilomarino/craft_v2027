from __future__ import annotations

import unittest

from training.phase2.config.load_config import ConfigNode
from training.phase2.config.load_config import load_config as load_phase2_config
from training.phase3.config.load_config import load_config as load_phase3_config


class CraftModernConfigTests(unittest.TestCase):
    def test_load_config_resolves_modern_training_root(self) -> None:
        config = ConfigNode(load_phase2_config("synth_smoke"))
        self.assertIn("/training/phase2", config.runtime.vis_test_dir)
        self.assertIn("/data/raw/synthtext/SynthText", config.data.root)
        self.assertEqual(config.train.backbone_lr_scale, 0.5)
        self.assertEqual(config.train.seed, 1337)
        self.assertTrue(config.train.deterministic)
        self.assertTrue(config.train.deterministic_warn_only)
        self.assertEqual(config.eval.fast.enabled, False)

    def test_synth_full_config_uses_lightweight_defaults(self) -> None:
        config = ConfigNode(load_phase2_config("synth_full"))
        self.assertEqual(config.data.dataset_name, "synthtext")
        self.assertTrue(config.model.pretrained)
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
        self.assertEqual(config.train.amp_init_scale, 256.0)
        self.assertEqual(config.train.save_every_n_steps, 250)
        self.assertTrue(config.eval.enabled)
        self.assertTrue(config.eval.fast.enabled)
        self.assertTrue(config.eval.full.enabled)
        self.assertEqual(config.eval.fast.interval, 250)
        self.assertEqual(config.eval.fast.max_samples, 25)
        self.assertEqual(config.data.image_aug.jpeg.probability, 0.25)
        self.assertEqual(config.data.image_aug.blur.kernel_choices, [3, 5])
        self.assertEqual(config.data.image_aug.downscale.scale_range, [0.55, 0.95])

    def test_icdar_full_config_uses_sparse_lightweight_eval(self) -> None:
        config = ConfigNode(load_phase2_config("icdar2015_full"))
        self.assertEqual(config.data.dataset_name, "icdar2015")
        self.assertTrue(config.train.use_ema)
        self.assertEqual(config.train.batch_size, 16)
        self.assertEqual(config.train.real_batch_size, 16)
        self.assertEqual(config.train.synth_batch_size, 4)
        self.assertEqual(config.train.num_workers, 0)
        self.assertEqual(config.train.real_num_workers, 4)
        self.assertEqual(config.train.synth_num_workers, 8)
        self.assertTrue(config.train.persistent_workers)
        self.assertEqual(config.train.prefetch_factor, 1)
        self.assertTrue(config.train.shuffle)
        self.assertFalse(config.train.deterministic)
        self.assertFalse(config.train.deterministic_warn_only)
        self.assertTrue(config.train.cudnn_benchmark)
        self.assertEqual(config.train.amp_init_scale, 256.0)
        self.assertEqual(config.train.save_every_n_steps, 250)
        self.assertTrue(config.train.keep_step_checkpoints)
        self.assertEqual(config.train.log_every_n_steps, 25)
        self.assertEqual(config.train.teacher_refresh_interval, 150)
        self.assertTrue(config.train.refresh_teacher_from_student)
        self.assertFalse(config.eval.fast.enabled)
        self.assertTrue(config.eval.full.enabled)
        self.assertEqual(config.eval.full.interval, 1000)
        self.assertTrue(config.data.use_synthtext)
        self.assertEqual(config.data.synth_ratio, 5)
        self.assertEqual(config.data.image_aug.jpeg.probability, 0.15)
        self.assertEqual(config.data.image_aug.blur.kernel_choices, [3])
        self.assertEqual(config.data.synthtext.image_aug.jpeg.probability, 0.20)
        self.assertTrue(config.data.pseudo_cache.enabled)
        self.assertIn(
            "/training/phase2/exp/icdar2015_full/pseudo_cache",
            config.data.pseudo_cache.cache_dir,
        )
        self.assertIn("/data/raw/synthtext/SynthText", config.data.synthtext.root)
        self.assertIsNone(config.train.teacher_checkpoint_path)

    def test_icdar_smoke_config_uses_icdar_dataset(self) -> None:
        config = ConfigNode(load_phase2_config("icdar2015_smoke"))
        self.assertEqual(config.data.dataset_name, "icdar2015")
        self.assertIn("/data/raw/icdar2015", config.data.root)
        self.assertEqual(config.train.max_steps, 1)
        self.assertEqual(config.data.sample, 2)
        self.assertTrue(config.train.shuffle)
        self.assertEqual(config.train.log_every_n_steps, 1)
        self.assertEqual(config.train.teacher_refresh_interval, 1)
        self.assertTrue(config.train.refresh_teacher_from_student)
        self.assertEqual(config.train.real_batch_size, 1)
        self.assertEqual(config.train.synth_batch_size, 1)
        self.assertTrue(config.data.use_synthtext)
        self.assertEqual(config.data.synthtext.sample, 2)
        self.assertIsNone(config.train.teacher_checkpoint_path)
        self.assertIn(
            "/training/phase2/exp/icdar2015_smoke",
            config.train.run_metadata_path,
        )

    def test_phase3_synth_full_uses_convnextv2_pretrained_backbone(self) -> None:
        config = ConfigNode(load_phase3_config("synth_full"))
        self.assertEqual(config.data.dataset_name, "synthtext")
        self.assertTrue(config.model.use_hf_backbone)
        self.assertEqual(
            config.model.pretrained_name,
            "facebook/convnextv2-tiny-22k-224",
        )
        self.assertEqual(config.model.encoder_dims, [96, 192, 384, 768])
        self.assertEqual(config.model.decoder_channels, [256, 192, 128, 64, 32])
        self.assertEqual(config.model.pyramid_channels, 96)
        self.assertEqual(config.model.detail_channels, 32)
        self.assertEqual(config.model.head_channels, 32)
        self.assertEqual(config.model.decoder_norm, "groupnorm")
        self.assertEqual(config.train.backbone_lr_scale, 0.1)
        self.assertEqual(config.train.layer_decay, 0.8)
        self.assertTrue(config.train.freeze_backbone)
        self.assertEqual(config.train.freeze_backbone_steps, 1000)
        self.assertEqual(config.train.criterion, "maploss_v4")
        self.assertEqual(config.train.loss.loss_type, "mse_smooth_l1")
        self.assertEqual(config.train.loss.char_weight, 1.0)
        self.assertEqual(config.train.loss.affinity_weight, 1.0)
        self.assertIsNone(config.train.init_checkpoint_path)
        self.assertIn("/training/phase3/exp/synth_full", config.train.log_path)

    def test_phase3_icdar_full_uses_refreshing_convnext_teacher(self) -> None:
        config = ConfigNode(load_phase3_config("icdar2015_full"))
        self.assertEqual(config.data.dataset_name, "icdar2015")
        self.assertTrue(config.model.use_hf_backbone)
        self.assertIsNone(config.model.pretrained_name)
        self.assertEqual(config.model.pyramid_channels, 96)
        self.assertEqual(config.train.backbone_lr_scale, 0.1)
        self.assertEqual(config.train.layer_decay, 0.8)
        self.assertEqual(config.train.real_batch_size, 16)
        self.assertEqual(config.train.synth_batch_size, 4)
        self.assertEqual(config.train.teacher_refresh_interval, 150)
        self.assertTrue(config.train.refresh_teacher_from_student)
        self.assertEqual(config.train.criterion, "maploss_v4")
        self.assertEqual(config.train.loss.char_weight, 1.0)
        self.assertEqual(config.train.loss.affinity_weight, 0.5)
        self.assertIn(
            "/training/phase3/exp/synth_full/best_checkpoint.pth",
            config.train.init_checkpoint_path,
        )
        self.assertIsNone(config.train.teacher_checkpoint_path)
        self.assertTrue(config.data.pseudo_cache.enabled)

    def test_synth_resume_safe_config_points_to_resume_checkpoint(self) -> None:
        config = ConfigNode(load_phase2_config("synth_resume_safe"))
        self.assertEqual(config.data.dataset_name, "synthtext")
        self.assertIn(
            "/training/phase2/exp/synth_full/last_checkpoint_step900.pth",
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
