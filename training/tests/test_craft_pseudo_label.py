from __future__ import annotations

import unittest

import numpy as np
import torch

from training.common.interfaces import ModelBatch, ModelOutputs
from training.craft.data.pseudo_label.make_charbox import PseudoCharBoxBuilder


class _DummyPseudoLabelNet(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(1))
        self.amp = False

    def forward_eval(self, batch: ModelBatch) -> ModelOutputs:
        batch_size, _channels, height, width = batch.images.shape
        char = torch.ones((batch_size, 1, height, width), device=batch.images.device)
        affinity = torch.zeros_like(char)
        return ModelOutputs(char_heatmap=char, affinity_heatmap=affinity)

    def get_char_heatmap(self, outputs: ModelOutputs) -> torch.Tensor:
        return outputs.char_heatmap

    def get_affinity_heatmap(self, outputs: ModelOutputs) -> torch.Tensor:
        return outputs.affinity_heatmap


class CraftPseudoLabelTests(unittest.TestCase):
    def test_inference_word_box_uses_teacher_device_without_forcing_cuda(self) -> None:
        builder = PseudoCharBoxBuilder(
            watershed_param={"version": "skimage"},
            vis_test_dir=".",
            pseudo_vis_opt=False,
            gaussian_builder=None,
        )
        net = _DummyPseudoLabelNet()
        word_image = np.zeros((16, 32, 3), dtype=np.uint8)

        scores = builder.inference_word_box(net, gpu=0, word_image=word_image)

        self.assertEqual(scores.device.type, "cpu")
        self.assertEqual(scores.shape, (1, 16, 32, 2))

