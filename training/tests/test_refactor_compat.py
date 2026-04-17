from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from training.craft.config.load_config import ConfigNode, DotDict
from training.craft.data import imgproc
from training.craft.utils import inference_boxes
from training.craft.utils.util import copy_state_dict, copyStateDict


class RefactorCompatibilityTests(unittest.TestCase):
    def test_config_node_preserves_dotdict_behavior(self) -> None:
        payload = {"train": {"batch_size": 4}, "value": 7}

        legacy = DotDict(payload)
        modern = ConfigNode(payload)

        self.assertEqual(legacy.train.batch_size, modern.train.batch_size)
        self.assertEqual(legacy["train.batch_size"], modern["train.batch_size"])
        self.assertEqual(legacy.get("train.batch_size"), modern.get("train.batch_size"))

    def test_copy_state_dict_alias_matches_legacy_helper(self) -> None:
        state = {"module.layer.weight": 1, "module.layer.bias": 2}
        self.assertEqual(copyStateDict(state), copy_state_dict(state))

    def test_imgproc_aliases_match_new_names(self) -> None:
        image = np.zeros((4, 4, 3), dtype=np.uint8)
        normalized_legacy = imgproc.normalizeMeanVariance(image)
        normalized_modern = imgproc.normalize_mean_variance(image)
        self.assertTrue(np.array_equal(normalized_legacy, normalized_modern))

        heatmap = np.zeros((4, 4), dtype=np.float32)
        self.assertTrue(
            np.array_equal(
                imgproc.cvt2HeatmapImg(heatmap), imgproc.heatmap_to_image(heatmap)
            )
        )

    def test_inference_box_aliases_match_modern_names(self) -> None:
        rotated_legacy = inference_boxes.rotatePoint(0, 0, 1, 0, 0.0)
        rotated_modern = inference_boxes.rotate_point(0, 0, 1, 0, 0.0)
        self.assertEqual(rotated_legacy, rotated_modern)

        shape_legacy = inference_boxes.addRotatedShape(0, 0, 2, 2, 0.0)
        shape_modern = inference_boxes.add_rotated_shape(0, 0, 2, 2, 0.0)
        self.assertEqual(shape_legacy, shape_modern)

    def test_xml_parsing_alias_matches_modern_parser(self) -> None:
        xml_body = """
        <annotation>
          <object>
            <name>word</name>
            <bndbox>
              <xmin>1</xmin><ymin>2</ymin><xmax>3</xmax><ymax>4</ymax>
            </bndbox>
          </object>
        </annotation>
        """.strip()
        with tempfile.TemporaryDirectory() as tmpdir:
            xml_path = Path(tmpdir) / "sample.xml"
            xml_path.write_text(xml_body, encoding="utf-8")
            legacy = inference_boxes.xml_parsing(xml_path)
            modern = inference_boxes.parse_xml_annotations(xml_path)
        self.assertEqual(legacy[0]["text"], modern[0]["text"])
        self.assertTrue(np.array_equal(legacy[0]["points"], modern[0]["points"]))


if __name__ == "__main__":
    unittest.main()
