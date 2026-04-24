from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from training.common import build_model_from_family, load_model_for_eval
from training.common.interfaces import DetectorModel
from training.phase3.config.load_config import ConfigNode, load_config
from training.phase3.models import ConvNextCraftModel
from training.phase3.train import build_model


def _tiny_phase3_config() -> ConfigNode:
    return ConfigNode(load_config("phase3/synth_smoke"))


class CraftModernPhase3Tests(unittest.TestCase):
    def test_phase3_config_resolves_convnext_defaults(self) -> None:
        config = _tiny_phase3_config()
        self.assertEqual(config.model.use_hf_backbone, False)
        self.assertEqual(config.model.encoder_dims, [16, 32, 64, 128])
        self.assertEqual(config.model.decoder_channels, [64, 48, 32, 24, 16])
        self.assertEqual(config.model.pyramid_channels, 24)
        self.assertEqual(config.model.detail_channels, 16)
        self.assertEqual(config.model.head_channels, 16)
        self.assertEqual(config.model.decoder_norm, "groupnorm")
        self.assertEqual(config.train.layer_decay, 0.8)
        self.assertIn("/training/phase3/exp", config.train.log_path)

    def test_build_phase3_model_from_smoke_config(self) -> None:
        model = build_model(_tiny_phase3_config())
        self.assertIsInstance(model, DetectorModel)
        self.assertEqual(model.model_name, "craft_phase3_convnext")

    def test_common_loader_builds_phase3_model(self) -> None:
        model = build_model_from_family("craft_phase3_convnext", _tiny_phase3_config())
        self.assertIsInstance(model, ConvNextCraftModel)

    def test_forward_outputs_dense_heatmaps_at_stride_two(self) -> None:
        model = build_model(_tiny_phase3_config())
        batch = ConvNextCraftModel.build_batch(torch.randn(2, 3, 64, 64))
        outputs = model.forward_train(batch)
        self.assertEqual(outputs.char_heatmap.shape, (2, 1, 32, 32))
        self.assertEqual(outputs.affinity_heatmap.shape, (2, 1, 32, 32))
        self.assertEqual(outputs.features["decoder"].shape[-2:], (32, 32))
        self.assertEqual(outputs.metadata["output_stride"], 2)

    def test_decoder_uses_groupnorm_and_small_heatmap_head_init(self) -> None:
        model = build_model(_tiny_phase3_config())
        group_norms = [
            module for module in model.decoder.modules() if isinstance(module, torch.nn.GroupNorm)
        ]
        self.assertGreater(len(group_norms), 0)
        final_conv = model.decoder.conv_cls[-1]
        self.assertIsInstance(final_conv, torch.nn.Conv2d)
        self.assertEqual(final_conv.weight.shape[0], 2)
        self.assertLess(float(final_conv.weight.detach().std()), 0.03)

    def test_parameter_groups_apply_layerwise_lr_decay(self) -> None:
        config = _tiny_phase3_config()
        model = build_model(config)
        groups = model.build_parameter_groups(config)
        lrs = sorted({round(float(group["lr"]), 12) for group in groups})
        head_lr = round(float(config.train.lr) * float(config.train.head_lr_scale), 12)
        max_backbone_lr = round(
            float(config.train.lr) * float(config.train.backbone_lr_scale),
            12,
        )
        self.assertIn(head_lr, lrs)
        self.assertIn(max_backbone_lr, lrs)
        self.assertLess(min(lrs), max_backbone_lr)
        self.assertGreaterEqual(len(lrs), 4)

    def test_compute_loss_uses_dense_targets(self) -> None:
        model = build_model(_tiny_phase3_config())
        images = torch.randn(1, 3, 64, 64)
        target = torch.zeros(1, 32, 32)
        mask = torch.ones(1, 32, 32)
        batch = ConvNextCraftModel.build_batch(
            images,
            char_heatmap=target,
            affinity_heatmap=target,
            confidence_mask=mask,
        )
        outputs = model.forward_train(batch)

        def criterion(
            target_char,
            target_affinity,
            pred_char,
            pred_affinity,
            confidence_mask,
            neg_rto,
            n_min_neg,
        ):
            del neg_rto, n_min_neg
            return (
                ((pred_char - target_char) ** 2)
                + ((pred_affinity - target_affinity) ** 2)
            ).mul(confidence_mask).mean()

        loss = model.compute_loss(
            outputs,
            batch,
            criterion,
            neg_rto=1.0,
            n_min_neg=1000,
        )
        self.assertTrue(torch.isfinite(loss))
        self.assertIn("total", outputs.losses)

    def test_checkpoint_round_trip(self) -> None:
        model = build_model(_tiny_phase3_config())
        with tempfile.TemporaryDirectory() as tmpdir:
            checkpoint_path = Path(tmpdir) / "phase3.pth"
            model.save_checkpoint(checkpoint_path, step=7)
            restored = build_model(_tiny_phase3_config())
            checkpoint = restored.load_from_checkpoint(checkpoint_path, map_location="cpu")
        self.assertEqual(checkpoint["model_family"], "craft_phase3_convnext")
        self.assertEqual(checkpoint["step"], 7)

    def test_load_model_for_eval_restores_phase3_checkpoint(self) -> None:
        model = build_model(_tiny_phase3_config())
        with tempfile.TemporaryDirectory() as tmpdir:
            checkpoint_path = Path(tmpdir) / "phase3_eval.pth"
            model.save_checkpoint(checkpoint_path, step=3)
            restored = load_model_for_eval(
                "craft_phase3_convnext",
                config=_tiny_phase3_config(),
                checkpoint_path=str(checkpoint_path),
                map_location="cpu",
                strict=True,
                device=torch.device("cpu"),
            )
        self.assertEqual(restored.model_name, "craft_phase3_convnext")
        self.assertEqual(next(restored.parameters()).device.type, "cpu")

    def test_prepare_eval_batch_matches_stride_two_metadata(self) -> None:
        model = build_model(_tiny_phase3_config())
        image = np.zeros((32, 48, 3), dtype=np.uint8)
        batch, info = model.prepare_eval_batch(
            image,
            device=torch.device("cpu"),
            canvas_size=64,
            mag_ratio=1.0,
        )
        self.assertEqual(batch.images.shape[0], 1)
        self.assertEqual(info.heatmap_height, batch.metadata[0]["heatmap_height"])
        self.assertEqual(info.heatmap_width, batch.metadata[0]["heatmap_width"])


if __name__ == "__main__":
    unittest.main()
