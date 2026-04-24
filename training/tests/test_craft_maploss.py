from __future__ import annotations

import unittest

import torch

from training.craft.loss.mseloss import Maploss_v4


class CraftMaplossTests(unittest.TestCase):
    def test_maploss_v4_returns_finite_loss(self) -> None:
        criterion = Maploss_v4(
            loss_type="mse_smooth_l1",
            char_weight=1.0,
            affinity_weight=0.5,
        )
        target = torch.zeros((2, 8, 8), dtype=torch.float32)
        target[:, 2:4, 2:4] = 1.0
        pred = torch.randn((2, 8, 8), dtype=torch.float32) * 0.01
        mask = torch.ones((2, 8, 8), dtype=torch.float32)
        loss = criterion(target, target, pred, pred, mask, 1.0, 8)
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(float(loss), 0.0)

    def test_maploss_v4_affinity_weight_changes_loss(self) -> None:
        target = torch.zeros((1, 8, 8), dtype=torch.float32)
        target[:, 2:4, 2:4] = 1.0
        pred_region = torch.zeros((1, 8, 8), dtype=torch.float32)
        pred_affinity = torch.ones((1, 8, 8), dtype=torch.float32)
        mask = torch.ones((1, 8, 8), dtype=torch.float32)
        full_affinity = Maploss_v4(affinity_weight=1.0)
        half_affinity = Maploss_v4(affinity_weight=0.5)
        full_loss = full_affinity(
            target,
            target,
            pred_region,
            pred_affinity,
            mask,
            1.0,
            8,
        )
        half_loss = half_affinity(
            target,
            target,
            pred_region,
            pred_affinity,
            mask,
            1.0,
            8,
        )
        self.assertLess(float(half_loss), float(full_loss))

    def test_maploss_v4_rejects_unknown_loss_type(self) -> None:
        criterion = Maploss_v4(loss_type="not_a_loss")
        target = torch.zeros((1, 4, 4), dtype=torch.float32)
        with self.assertRaises(ValueError):
            criterion(target, target, target, target, target + 1.0, 1.0, 4)


if __name__ == "__main__":
    unittest.main()
