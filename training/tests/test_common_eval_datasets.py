from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy import io as scio

from training.common import load_eval_samples


class CommonEvalDatasetTests(unittest.TestCase):
    def _touch_image(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"fake")

    def _write_synthtext_mat(self, root: Path, image_names: list[str]) -> None:
        imnames = np.empty((1, len(image_names)), dtype=object)
        txt = np.empty((1, len(image_names)), dtype=object)
        word_bb = np.empty((1, len(image_names)), dtype=object)
        for index, image_name in enumerate(image_names):
            imnames[0, index] = np.asarray([image_name], dtype=object)
            txt[0, index] = np.asarray(["HELLO"], dtype=object)
            word_bb[0, index] = np.asarray(
                [[[1.0], [11.0], [11.0], [1.0]], [[2.0], [2.0], [12.0], [12.0]]],
                dtype=np.float32,
            )
        scio.savemat(root / "gt.mat", {"imnames": imnames, "txt": txt, "wordBB": word_bb})

    def test_load_eval_samples_reads_icdar2013_annotations(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            image_dir = root / "Challenge2_Test_Task12_Images"
            gt_dir = root / "Challenge2_Test_Task1_GT"
            self._touch_image(image_dir / "img_1.jpg")
            gt_dir.mkdir(parents=True)
            (gt_dir / "gt_img_1.txt").write_text(
                '1,2,11,12,"HELLO"\n3,4,13,14,"###"\n',
                encoding="utf-8",
            )

            samples = load_eval_samples("icdar2013", root=root, split="test")

        self.assertEqual(len(samples), 1)
        self.assertEqual(len(samples[0].annotations), 2)
        self.assertEqual(samples[0].annotations[0].text, "HELLO")
        self.assertTrue(samples[0].annotations[1].ignore)

    def test_load_eval_samples_reads_icdar2013_space_separated_annotations(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            image_dir = root / "Challenge2_Test_Task12_Images"
            gt_dir = root / "Challenge2_Test_Task1_GT"
            self._touch_image(image_dir / "100.jpg")
            gt_dir.mkdir(parents=True)
            (gt_dir / "gt_100.txt").write_text(
                '101 147 587 371 "HEALTH"\n',
                encoding="utf-8",
            )

            samples = load_eval_samples("icdar2013", root=root, split="test")

        self.assertEqual(len(samples), 1)
        self.assertEqual(len(samples[0].annotations), 1)
        self.assertEqual(samples[0].annotations[0].text, "HEALTH")
        self.assertEqual(samples[0].annotations[0].points.tolist(), [[101.0, 147.0], [587.0, 147.0], [587.0, 371.0], [101.0, 371.0]])

    def test_load_eval_samples_reads_icdar2015_annotations(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            image_dir = root / "ch4_test_images"
            gt_dir = root / "ch4_test_localization_transcription_gt"
            self._touch_image(image_dir / "img_1.jpg")
            gt_dir.mkdir(parents=True)
            (gt_dir / "gt_img_1.txt").write_text(
                "1,2,3,4,5,6,7,8,HELLO\n9,10,11,12,13,14,15,16,###\n",
                encoding="utf-8",
            )

            samples = load_eval_samples("icdar2015", root=root, split="test")

        self.assertEqual(len(samples), 1)
        self.assertEqual(len(samples[0].annotations), 2)
        self.assertFalse(samples[0].annotations[0].ignore)
        self.assertTrue(samples[0].annotations[1].ignore)

    def test_load_eval_samples_reads_icdar2017_mlt_annotations(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            image_dir = root / "test_images"
            gt_dir = root / "test_gts"
            self._touch_image(image_dir / "img_1.jpg")
            gt_dir.mkdir(parents=True)
            (gt_dir / "gt_img_1.txt").write_text(
                "1,2,3,4,5,6,7,8,Latin,HELLO\n"
                "11,12,13,14,15,16,17,18,Latin,###\n",
                encoding="utf-8",
            )

            samples = load_eval_samples("icdar2017_mlt", root=root, split="test")

        self.assertEqual(len(samples), 1)
        self.assertEqual(samples[0].annotations[0].text, "HELLO")
        self.assertTrue(samples[0].annotations[1].ignore)

    def test_load_eval_samples_reads_msra_td500_annotations(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            image_dir = root / "test_images"
            gt_dir = root / "test_gts"
            self._touch_image(image_dir / "img_1.jpg")
            gt_dir.mkdir(parents=True)
            (gt_dir / "img_1.gt").write_text("0 0 100 60 40 20 0.0\n", encoding="utf-8")

            samples = load_eval_samples("msra_td500", root=root, split="test")

        self.assertEqual(len(samples), 1)
        self.assertEqual(len(samples[0].annotations), 1)
        self.assertEqual(samples[0].annotations[0].points.shape, (4, 2))
        self.assertEqual(samples[0].annotations[0].points.tolist(), [[100.0, 60.0], [140.0, 60.0], [140.0, 80.0], [100.0, 80.0]])

    def test_load_eval_samples_reads_totaltext_annotations(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            image_dir = root / "test_images"
            gt_dir = root / "test_gts"
            self._touch_image(image_dir / "img_1.jpg")
            gt_dir.mkdir(parents=True)
            (gt_dir / "poly_gt_img_1.txt").write_text(
                "1,2,3,4,5,6,7,8,HELLO\n9,10,11,12,13,14,15,16,###\n",
                encoding="utf-8",
            )

            samples = load_eval_samples("totaltext", root=root, split="test")

        self.assertEqual(len(samples), 1)
        self.assertEqual(len(samples[0].annotations), 2)
        self.assertEqual(samples[0].annotations[0].points.shape, (4, 2))
        self.assertTrue(samples[0].annotations[1].ignore)

    def test_load_eval_samples_reads_totaltext_legacy_annotations(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            image_dir = root / "test_images"
            gt_dir = root / "test_gts"
            self._touch_image(image_dir / "img1.jpg")
            gt_dir.mkdir(parents=True)
            (gt_dir / "poly_gt_img1.txt").write_text(
                "x: [[206 251 386 542]], y: [[633 811 931 946]], "
                "ornt: [u'c'], transcriptions: [u'PETROSAINS']\n",
                encoding="utf-8",
            )

            samples = load_eval_samples("totaltext", root=root, split="test")

        self.assertEqual(len(samples), 1)
        self.assertEqual(len(samples[0].annotations), 1)
        self.assertEqual(samples[0].annotations[0].points.shape, (4, 2))
        self.assertEqual(samples[0].annotations[0].text, "PETROSAINS")

    def test_load_eval_samples_reads_totaltext_legacy_ignore_triangle(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            image_dir = root / "test_images"
            gt_dir = root / "test_gts"
            self._touch_image(image_dir / "img2.jpg")
            gt_dir.mkdir(parents=True)
            (gt_dir / "poly_gt_img2.txt").write_text(
                "x: [[2807 2849 2852]], y: [[1049 1052 1085]], "
                "ornt: [u'#'], transcriptions: [u'#']\n",
                encoding="utf-8",
            )

            samples = load_eval_samples("totaltext", root=root, split="test")

        self.assertEqual(len(samples), 1)
        self.assertEqual(len(samples[0].annotations), 1)
        self.assertEqual(samples[0].annotations[0].points.shape, (3, 2))
        self.assertTrue(samples[0].annotations[0].ignore)

    def test_load_eval_samples_reads_totaltext_legacy_ignore_single_point(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            image_dir = root / "test_images"
            gt_dir = root / "test_gts"
            self._touch_image(image_dir / "img3.jpg")
            gt_dir.mkdir(parents=True)
            (gt_dir / "poly_gt_img3.txt").write_text(
                "x: [[5]], y: [[340]], ornt: [u'#'], transcriptions: [u'#']\n",
                encoding="utf-8",
            )

            samples = load_eval_samples("totaltext", root=root, split="test")

        self.assertEqual(len(samples), 1)
        self.assertEqual(len(samples[0].annotations), 1)
        self.assertEqual(samples[0].annotations[0].points.shape, (1, 2))
        self.assertTrue(samples[0].annotations[0].ignore)

    def test_load_eval_samples_reads_totaltext_legacy_multiline_annotation(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            image_dir = root / "test_images"
            gt_dir = root / "test_gts"
            self._touch_image(image_dir / "img551.jpg")
            gt_dir.mkdir(parents=True)
            (gt_dir / "poly_gt_img551.txt").write_text(
                "x: [[2203 2263 2499 2627 2867 3075 3210 3263 3474 3331 3071 2803 2439 2275\n"
                "  2067 1983]], y: [[2082 2362 2546 2538 2526 2458 2290 2058 1882 1682 1642 1654 1778 1882\n"
                "  1966 2086]], ornt: [u'c'], transcriptions: [u'RIKSDAGENS']\n",
                encoding="utf-8",
            )

            samples = load_eval_samples("totaltext", root=root, split="test")

        self.assertEqual(len(samples), 1)
        self.assertEqual(len(samples[0].annotations), 1)
        self.assertEqual(samples[0].annotations[0].points.shape, (16, 2))
        self.assertEqual(samples[0].annotations[0].text, "RIKSDAGENS")

    def test_load_eval_samples_reads_ctw1500_annotations(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            image_dir = root / "test_images"
            gt_dir = root / "test_gts"
            self._touch_image(image_dir / "img_1.jpg")
            gt_dir.mkdir(parents=True)
            (gt_dir / "gt_img_1.txt").write_text(
                "1,2,3,4,5,6,7,8,9,10,11,12,HELLO\n",
                encoding="utf-8",
            )

            samples = load_eval_samples("ctw1500", root=root, split="test")

        self.assertEqual(len(samples), 1)
        self.assertEqual(len(samples[0].annotations), 1)
        self.assertEqual(samples[0].annotations[0].points.shape, (6, 2))

    def test_load_eval_samples_reads_synthtext_annotations(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            self._touch_image(root / "img_1.jpg")
            self._write_synthtext_mat(root, ["img_1.jpg"])

            samples = load_eval_samples("synthtext", root=root, split="test")

        self.assertEqual(len(samples), 1)
        self.assertEqual(samples[0].sample_id, "img_1.jpg")
        self.assertEqual(len(samples[0].annotations), 1)
        self.assertEqual(samples[0].annotations[0].text, "HELLO")
        self.assertFalse(samples[0].annotations[0].ignore)
        self.assertEqual(
            samples[0].annotations[0].points.tolist(),
            [[1.0, 2.0], [11.0, 2.0], [11.0, 12.0], [1.0, 12.0]],
        )

    def test_load_eval_samples_reads_berrutti_line_annotations(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            self._touch_image(root / "images" / "page_1.png")
            gt_dir = root / "bounding_boxes_lines"
            gt_dir.mkdir(parents=True)
            (gt_dir / "bounding_boxes_lines_via2.json").write_text(
                json.dumps(
                    {
                        "_via_img_metadata": {
                            "page_1": {
                                "filename": "page_1.png",
                                "regions": [
                                    {
                                        "shape_attributes": {
                                            "name": "rect",
                                            "x": 10,
                                            "y": 20,
                                            "width": 100,
                                            "height": 30,
                                        },
                                        "region_attributes": {"text": "HELLO WORLD"},
                                    },
                                    {
                                        "shape_attributes": {
                                            "name": "polygon",
                                            "all_points_x": [1, 11, 10, 2],
                                            "all_points_y": [2, 3, 12, 13],
                                        },
                                        "region_attributes": {"text": "###"},
                                    },
                                ],
                            }
                        }
                    }
                ),
                encoding="utf-8",
            )

            samples = load_eval_samples("berrutti", root=root, split="all")
            alias_samples = load_eval_samples("berruti", root=root, split="all")

        self.assertEqual(len(samples), 1)
        self.assertEqual(len(alias_samples), 1)
        self.assertEqual(samples[0].sample_id, "page_1")
        self.assertEqual(samples[0].raw["dataset_name"], "berrutti")
        self.assertEqual(len(samples[0].annotations), 2)
        self.assertEqual(samples[0].annotations[0].text, "HELLO WORLD")
        self.assertEqual(
            samples[0].annotations[0].points.tolist(),
            [[10.0, 20.0], [110.0, 20.0], [110.0, 50.0], [10.0, 50.0]],
        )
        self.assertTrue(samples[0].annotations[1].ignore)

    def test_load_eval_samples_limits_synthtext_test_split_to_legacy_window(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            image_names = [f"img_{index}.jpg" for index in range(101)]
            for image_name in image_names:
                self._touch_image(root / image_name)
            self._write_synthtext_mat(root, image_names)

            test_samples = load_eval_samples("synthtext", root=root, split="test")
            full_samples = load_eval_samples("synthtext", root=root, split="full")

        self.assertEqual(len(test_samples), 100)
        self.assertEqual(len(full_samples), 101)

    def test_custom_data_alias_still_maps_to_icdar2015(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            image_dir = root / "ch4_test_images"
            gt_dir = root / "ch4_test_localization_transcription_gt"
            self._touch_image(image_dir / "img_1.jpg")
            gt_dir.mkdir(parents=True)
            (gt_dir / "gt_img_1.txt").write_text(
                "1,2,3,4,5,6,7,8,HELLO\n",
                encoding="utf-8",
            )

            samples = load_eval_samples("custom_data", root=root, split="test")

        self.assertEqual(len(samples), 1)
        self.assertEqual(samples[0].raw["dataset_name"], "icdar2015")
