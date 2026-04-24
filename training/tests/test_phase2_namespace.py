from __future__ import annotations

import unittest

from training.common import build_model_from_family
from training.phase2.config.load_config import ConfigNode, load_config
from training.phase2 import CraftPhase2Model, Phase2CraftRunner
from training.phase2.eval import parse_override_assignment
from training.phase2.train import build_model


class CraftModernPhase2NamespaceTests(unittest.TestCase):
    def test_phase2_namespace_exports_model_and_runner(self) -> None:
        self.assertEqual(CraftPhase2Model.model_name, "craft_phase2")
        self.assertEqual(Phase2CraftRunner.runner_name, "phase2_craft")

    def test_phase2_train_entrypoint_builds_phase2_model(self) -> None:
        config = ConfigNode(load_config("phase2/synth_smoke"))
        model = build_model(config)
        self.assertIsInstance(model, CraftPhase2Model)

    def test_common_loader_uses_phase2_model_family(self) -> None:
        config = ConfigNode(load_config("phase2/synth_smoke"))
        model = build_model_from_family("craft_phase2", config)
        self.assertIsInstance(model, CraftPhase2Model)

    def test_phase2_eval_entrypoint_keeps_override_parser(self) -> None:
        path, value = parse_override_assignment("eval.dataset_name=icdar2015")
        self.assertEqual(path, ["eval", "dataset_name"])
        self.assertEqual(value, "icdar2015")


if __name__ == "__main__":
    unittest.main()
