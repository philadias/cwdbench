"""Offline checks for the new-site annotation workflow."""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import bench
from configs import paths
from configs.models import DETECTORS
from data_preparation.annotation import prelabel

BOX = [[7, 4], [78, 12], [76, 25], [5, 17]]


class AnnotationTests(unittest.TestCase):
    def test_unlabeled_tile_with_and_without_detections(self):
        doc = prelabel.box_document("new.png", (100, 80), [(BOX, .25), (BOX, .24)], .25, "model")
        self.assertEqual((doc["imageWidth"], doc["imageHeight"]), (100, 80))
        self.assertEqual(doc["imagePath"], "new.png")
        self.assertIsNone(doc["imageData"])
        self.assertEqual(len(doc["shapes"]), 1)
        self.assertEqual(doc["shapes"][0]["shape_type"], "oriented_rectangle")
        self.assertEqual(doc["shapes"][0]["points"], BOX)
        self.assertIn("confidence=0.250000", doc["shapes"][0]["description"])
        self.assertEqual(prelabel.box_document("empty.png", (64, 64), [], .25, "model")["shapes"], [])

    def test_reviewed_boxes_and_fragmented_masks(self):
        doc = prelabel.box_document("new.png", (100, 80), [(BOX, .8), (BOX, .7)], .25, "model")
        doc["shapes"][1].update(label="cwd", group_id=None, description="corrected")
        prompts = prelabel.prepare_prompts(doc)
        self.assertEqual([s["group_id"] for s in prompts], [0, 1])
        self.assertTrue(all(s["label"] == "obb_ref" for s in prompts))
        self.assertEqual(prompts[1]["description"], "corrected")
        fragments = prelabel.mask_shapes([BOX, BOX[:3]], 1, .8, .12, True)
        self.assertEqual(len(fragments), 2)
        self.assertTrue(all(s["group_id"] == 1 and s["flags"]["low_quality"] for s in fragments))
        doc["shapes"].extend(fragments)
        self.assertEqual(prelabel.prompt_boxes(doc), prompts)
        with self.assertRaisesRegex(ValueError, "already contains masks"):
            prelabel.prepare_prompts(doc)

    def test_skip_bad_images_and_unrelated_shapes(self):
        doc = prelabel.box_document("field.png", (100, 80), [(BOX, .7)], .25, "model")
        doc["shapes"].append({"label": "bad_chm", "shape_type": "polygon", "points": BOX})
        self.assertEqual(len(prelabel.prompt_boxes(doc)), 1)
        doc["shapes"].append({"label": "bad_image", "shape_type": "polygon", "points": BOX})
        self.assertEqual(prelabel.prompt_boxes(doc), [])

    def test_fresh_output_preserves_reviewed_data(self):
        paths.WORK.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=paths.WORK) as directory:
            out = Path(directory)
            self.assertEqual(prelabel.fresh_output(out), out)
            (out / "manual.json").write_text("original")
            with self.assertRaisesRegex(ValueError, "preserve existing"):
                prelabel.fresh_output(out)
            self.assertEqual((out / "manual.json").read_text(), "original")
        with self.assertRaisesRegex(ValueError, "outside assets"):
            prelabel.fresh_output(paths.ASSETS / "new")

    def test_default_checkpoints_for_every_paper_detector(self):
        files = json.loads((paths.ASSETS / "manifests/weights.json").read_text())
        for key in DETECTORS:
            for seed in range(5):
                path = prelabel.checkpoint_for(key, seed)
                self.assertIn(path.relative_to(paths.WEIGHT_ROOT).as_posix(), files)

    def dry_run(self, *args):
        output = io.StringIO()
        with patch.object(sys, "argv", ["bench.py", "--dry-run", *args]), contextlib.redirect_stdout(output):
            bench.main()
        return output.getvalue()

    def test_prediction_then_sam_or_stop_for_review(self):
        command = ("prelabel", "--tiles-dir", "work/site/images", "--out", "work/site/labels")
        both = self.dry_run(*command, "--device", "cpu").splitlines()
        self.assertEqual(len(both), 2)
        self.assertIn("data_preparation.annotation.prelabel", both[0])
        self.assertIn("yolo11n/seed_0/best.pt", both[0])
        self.assertIn("data_preparation.sam_masks.annotations --include-boxes", both[1])
        self.assertIn("labels/boxes", both[1])
        self.assertIn("labels/review", both[1])
        one = self.dry_run(*command, "--boxes-only", "--model", "o2", "--seed", "3")
        self.assertIn("o2/seed_3/epoch_72.pth", one)
        self.assertNotIn("sam_masks", one)

    def test_two_overlay_sources(self):
        line = self.dry_run("labelme", "--tiles-dir", "work/labels/review",
                            "--chm-dir", "work/lidar", "--chm-dir2", "work/dsmdtm")
        self.assertIn("annotation.labelme_chm", line)
        self.assertIn("work/lidar", line)
        self.assertIn("work/dsmdtm", line)
        self.assertIn("work/labels/review", line)
