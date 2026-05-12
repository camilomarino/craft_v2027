from __future__ import annotations

import sys
import unittest
import warnings
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
CRAFT_ROOT = REPO_ROOT / "training" / "craft"
if str(CRAFT_ROOT) not in sys.path:
    sys.path.insert(0, str(CRAFT_ROOT))

from data.gaussian import GaussianBuilder
from data.boxEnlarge import enlargebox


class LegacyGaussianTests(unittest.TestCase):
    def test_enlargebox_handles_parallel_diagonals_without_runtime_warning(self) -> None:
        degenerate_bbox = np.array(
            [[10, 10], [20, 10], [30, 10], [40, 10]], dtype=np.float32
        )

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", RuntimeWarning)
            enlarged = enlargebox(
                degenerate_bbox,
                h=64,
                w=64,
                enlarge_size=[0.5, 0.5],
                horizontal_text_bool=True,
            )

        self.assertFalse(
            any("invalid value encountered" in str(item.message) for item in caught)
        )
        self.assertTrue(np.all(np.isfinite(enlarged)))

    def test_degenerate_bbox_is_skipped_without_error(self) -> None:
        builder = GaussianBuilder(200, 40, [0.5, 0.5], [0.5, 0.5])
        score_map = np.zeros((64, 64), dtype=np.float32)
        degenerate_bbox = np.array(
            [[10, 10], [10, 20], [10, 30], [10, 40]], dtype=np.float32
        )

        updated = builder.add_gaussian_map_to_score_map(
            score_map.copy(),
            degenerate_bbox,
            [0.5, 0.5],
            horizontal_text_bool=True,
            map_type="affinity",
        )

        self.assertTrue(np.array_equal(updated, score_map))

    def test_valid_bbox_updates_score_map(self) -> None:
        builder = GaussianBuilder(200, 40, [0.5, 0.5], [0.5, 0.5])
        score_map = np.zeros((64, 64), dtype=np.float32)
        valid_bbox = np.array(
            [[10, 10], [20, 10], [20, 20], [10, 20]], dtype=np.float32
        )

        updated = builder.add_gaussian_map_to_score_map(
            score_map.copy(),
            valid_bbox,
            [0.5, 0.5],
            horizontal_text_bool=True,
            map_type="region",
        )

        self.assertGreater(float(updated.sum()), 0.0)
